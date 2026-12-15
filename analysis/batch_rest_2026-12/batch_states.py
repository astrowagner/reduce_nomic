#!/usr/bin/env python3
"""List the November 2026 batch's night-sides still to reduce, with their time estimates.

Usage: batch_states.py ARCHIVE PLAN_CSV LOG_CSV PREFLIGHT_CSV OUT_DIR [--id-prefix P]

For every row of the batch plan, tells the state ``tools/batch_reduce.py`` would find in the
row's output folder, by the same rule: ``done`` when ``<night>_<side>_summary.json`` exists,
``partial`` when another of the run's products exists (``pipeline.planned_outputs``), ``todo``
when none does; ``missing folder`` when the night folder does not exist. A night given by its
name before the 2026-11-20 renaming is resolved through ``<ARCHIVE>/folder_name_map.csv``, as
``names.resolve`` does. The rows to do whose id starts with ``--id-prefix`` are listed in plan
order (the plan's order, by UT date), for ``batch_reduce.py --only``.

The preflight's time range of each row is scaled by the ratio of logged to estimated minutes of
the rows already done (main rows with exit 0, each at its latest attempt): the median ratio gives
the calibrated total, the 25th and 75th percentiles its range. Only the standard library is used,
so the script runs on any Python 3.8 or later; ``planned_outputs`` and ``resolve`` are copied
from the package, and ``tests/test_batch_rest.py`` checks the copies against it.

Parameters
----------
ARCHIVE : str
    Archive root; night folders are ``ARCHIVE/<night>``.
PLAN_CSV : str
    The plan, columns ``id``, ``night``, ``side``, ``out``, ``set``, ``note``.
LOG_CSV : str
    The batch log, columns ``id``, ``night``, ``side``, ``out``, ``start``, ``end``,
    ``minutes``, ``exit``, ``log``; may be missing (no row run yet).
PREFLIGHT_CSV : str
    The preflight table, with columns ``folder``, ``side``, ``n_science``, ``scratch_gb``,
    ``minutes_low`` and ``minutes_high`` (minutes for one night-side at 64 workers).
OUT_DIR : str
    Existing folder for the two files written; neither may exist yet.
--id-prefix : str, default "main_"
    Only rows whose id starts with this are listed to do; the sky tests' ids start with
    ``sky_``.

Outputs
-------
OUT_DIR/states.csv
    One row per plan row, in plan order: ``id``, ``night`` (current folder name), ``side``,
    ``out``, ``state``, ``last_exit`` (the latest logged attempt's exit, empty when never run),
    ``n_science``, ``scratch_gb``, ``minutes_low``, ``minutes_high`` (from the preflight, empty
    when it has no row) and ``minutes_logged`` (the latest exit-0 attempt's minutes).
OUT_DIR/todo_ids.txt
    The ids to do that start with ``--id-prefix``, one per line, in plan order.
Standard output
    Counts by state, the rows to do with their estimates, the calibration and the totals.
Exit status
    0, or 1 with a message when an input is missing or an output exists.
"""
import argparse
import csv
import os
import statistics
import sys
from typing import Dict, List, Optional, Tuple

#: Columns of OUT_DIR/states.csv.
STATE_FIELDS = ["id", "night", "side", "out", "state", "last_exit", "n_science", "scratch_gb",
                "minutes_low", "minutes_high", "minutes_logged"]


def planned_outputs(pre: str) -> List[str]:
    """List the product file names one run writes (a copy of ``pipeline.planned_outputs``).

    Parameters
    ----------
    pre : str
        Product prefix ``<night>_<side>``.

    Returns
    -------
    names : list of str
        The badmap, the summary and, for chops 1 and 2, the cubes, PSFs, angles, coadds and frame
        tags; a run refuses to start when any of them exists.
    """
    return [f"{pre}_badmap.fits", f"{pre}_summary.json"] + [
        f"{pre}_{name}" for cn in (1, 2) for name in (
            f"cube{cn}_align_cen_clean_bin.fits", f"cube{cn}_align_cen_clean_median_PSF.fits",
            f"cube{cn}_align_cen_median_PSF.fits", f"angles{cn}_clean_bin.fits",
            f"angles{cn}_clean_bin.csv", f"coadds{cn}_clean_bin.csv",
            f"cube{cn}_align_cen_bin.fits", f"angles{cn}_bin.fits", f"frametags{cn}_bin.fits",
            f"frametags{cn}_bin.csv", f"coadds{cn}_bin.csv")]


def resolve(archive: str, name: str) -> str:
    """Return a night folder's current name, given its current or old name (as ``names.resolve``).

    Parameters
    ----------
    archive : str
        Archive root, which may hold ``folder_name_map.csv`` (columns ``old_name``, ``new_name``).
    name : str
        Folder name, current or from before the renaming.

    Returns
    -------
    folder : str
        The current name; a name the map does not list, or any name without a map, unchanged.
    """
    path = os.path.join(archive, "folder_name_map.csv")
    if not os.path.exists(path):
        return name
    with open(path, newline="") as fh:
        new_of = {r["old_name"]: r["new_name"] for r in csv.DictReader(fh)}
    if name in set(new_of.values()):
        return name
    return new_of.get(name, name)


def run_state(night_dir: str, out_dir: str, night: str, side: str) -> str:
    """Tell a row's state from its output folder, by ``batch_reduce.run_state``'s rule.

    Parameters
    ----------
    night_dir : str
        The night folder.
    out_dir : str
        The row's output folder.
    night : str
        Current night folder name, the products' prefix.
    side : str
        ``left`` or ``right``.

    Returns
    -------
    state : str
        ``missing folder``, ``done``, ``partial`` or ``todo``.
    """
    if not os.path.isdir(night_dir):
        return "missing folder"
    pre = f"{night}_{side}"
    if os.path.exists(os.path.join(out_dir, f"{pre}_summary.json")):
        return "done"
    if any(os.path.exists(os.path.join(out_dir, f)) for f in planned_outputs(pre)):
        return "partial"
    return "todo"


def read_csv(path: str) -> List[Dict[str, str]]:
    """Read a CSV file with a header into a list of rows.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    rows : list of dict
        One dict per row, keyed by the header's names.
    """
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def latest_attempts(log_rows: List[Dict[str, str]]) -> Tuple[Dict[str, str], Dict[str, float]]:
    """Find each id's latest logged exit and its latest successful run time.

    Parameters
    ----------
    log_rows : list of dict
        The batch log's rows, in the order written.

    Returns
    -------
    last_exit : dict of str to str
        The exit of each id's last row.
    minutes_ok : dict of str to float
        The minutes of each id's last row with exit 0.
    """
    last_exit, minutes_ok = {}, {}
    for r in log_rows:
        last_exit[r["id"]] = r["exit"]
        if r["exit"] == "0" and r.get("minutes"):
            minutes_ok[r["id"]] = float(r["minutes"])
    return last_exit, minutes_ok


def calibration(rows: List[Dict[str, str]], prefix: str) -> Optional[Tuple[float, float, float, int]]:
    """Ratio of logged to estimated minutes over the rows done.

    Parameters
    ----------
    rows : list of dict
        Rows of ``states.csv`` (strings), with ``minutes_logged`` and the preflight's range.
    prefix : str
        Only ids starting with this count.

    Returns
    -------
    ratios : tuple or None
        25th percentile, median and 75th percentile of ``minutes_logged / m``, where m is the
        middle of the preflight's range, and the number of rows used; None when no row has both.
    """
    r = [float(x["minutes_logged"]) / ((float(x["minutes_low"]) + float(x["minutes_high"])) / 2)
         for x in rows if x["id"].startswith(prefix) and x["minutes_logged"] and x["minutes_low"]
         and float(x["minutes_low"]) + float(x["minutes_high"]) > 0]
    if not r:
        return None
    if len(r) == 1:
        return r[0], r[0], r[0], 1
    q = statistics.quantiles(r, n=4, method="inclusive")
    return q[0], statistics.median(r), q[2], len(r)


def main(argv: Optional[List[str]] = None) -> int:
    """Write the states and the ids to do; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; default ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0; errors exit with status 1 and a message.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("archive")
    ap.add_argument("plan_csv")
    ap.add_argument("log_csv")
    ap.add_argument("preflight_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--id-prefix", default="main_")
    a = ap.parse_args(argv)
    for p in (a.plan_csv, a.preflight_csv):
        if not os.path.isfile(p):
            sys.exit(f"{p} does not exist")
    if not os.path.isdir(a.out_dir):
        sys.exit(f"{a.out_dir} is not a folder")
    out_states = os.path.join(a.out_dir, "states.csv")
    out_ids = os.path.join(a.out_dir, "todo_ids.txt")
    for p in (out_states, out_ids):
        if os.path.exists(p):
            sys.exit(f"{p} exists")
    plan = read_csv(a.plan_csv)
    last_exit, minutes_ok = latest_attempts(read_csv(a.log_csv) if os.path.exists(a.log_csv) else [])
    pre = {(r["folder"], r["side"]): r for r in read_csv(a.preflight_csv)}
    rows = []
    for p in plan:
        night = resolve(a.archive, p["night"])
        out = p.get("out") or "reduced_py"
        f = pre.get((night, p["side"]), {})
        rows.append({
            "id": p["id"], "night": night, "side": p["side"], "out": out,
            "state": run_state(os.path.join(a.archive, night), os.path.join(a.archive, night, out), night, p["side"]),
            "last_exit": last_exit.get(p["id"], ""), "n_science": f.get("n_science", ""),
            "scratch_gb": f.get("scratch_gb", ""), "minutes_low": f.get("minutes_low", ""),
            "minutes_high": f.get("minutes_high", ""),
            "minutes_logged": f"{minutes_ok[p['id']]:.1f}" if p["id"] in minutes_ok else ""})
    todo = [r for r in rows if r["state"] == "todo" and r["id"].startswith(a.id_prefix)]
    with open(out_states, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(out_ids, "x") as fh:
        fh.writelines(f"{r['id']}\n" for r in todo)
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print(f"{len(rows)} plan rows: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    for r in rows:
        if r["state"] in ("partial", "missing folder"):
            print(f"  {r['state']}: {r['id']} ({r['night']} {r['side']}, {r['out']}; last exit {r['last_exit'] or '-'})")
    print(f"{len(todo)} to do with ids starting {a.id_prefix!r}, in plan order (written to {out_ids}):")
    lo = hi = mid = 0.0
    no_est = []
    for r in todo:
        if r["minutes_low"]:
            lo += float(r["minutes_low"])
            hi += float(r["minutes_high"])
            mid += (float(r["minutes_low"]) + float(r["minutes_high"])) / 2
            est = f"{r['n_science']:>7s} frames, scratch {float(r['scratch_gb']):5.0f} GB, {r['minutes_low']}-{r['minutes_high']} min"
        else:
            no_est.append(r["id"])
            est = "no preflight row"
        print(f"  {r['id']:42s} {est}")
    cal = calibration(rows, a.id_prefix)
    print(f"preflight total: {lo / 60:.1f}-{hi / 60:.1f} h" + (f" (no estimate for {len(no_est)})" if no_est else ""))
    if cal:
        q1, med, q3, n = cal
        print(f"logged / estimated minutes over {n} rows done: median {med:.2f} (25-75 %: {q1:.2f}-{q3:.2f})")
        print(f"calibrated total: {mid * med / 60:.1f} h (25-75 %: {mid * q1 / 60:.1f}-{mid * q3 / 60:.1f} h)")
    big = [float(r["scratch_gb"]) for r in todo if r["scratch_gb"]]
    if big:
        print(f"largest scratch among them: {max(big):.0f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
