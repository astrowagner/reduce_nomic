"""Tabulate where the NOMIC archive's reprocessing stands: port products per night-side, KLIP-TPE runs per folder.

For each main row of the port batch's plan (``_batch/2026-11/plan.csv``) this reads the night-side's
``reduced_py/<night>_<side>_summary.json`` and its binned angle files, and for every folder of the archive
its ``klip_tpe/`` input sets and runs.  A run has finished when its ``final_results.json`` is there.

Usage
-----
python archive_status.py ARCHIVE OUT_CSV [--min-final 50]

Parameters
----------
ARCHIVE : str
    The NOMIC archive (on patrick ``/mnt/RAID64TB/NOMIC``; ``~/mnt/NOMIC`` in the device sandbox).
OUT_CSV : str
    New CSV file for the night-side table; it must not exist.
--min-final : int, default 50
    A chop that keeps fewer bins than this after the IDL clean is called thin; one that keeps none is
    called empty.

Returns
-------
None
    Writes OUT_CSV, one row per main plan row: ``id``, ``night``, ``side``, ``summary`` (yes or no),
    per chop ``binned_A``, ``final_A``, ``binned_B``, ``final_B`` (bins made, and kept by the IDL clean),
    ``rot_all_deg`` (the span of the binned angles over both chops), ``rot_clean_deg`` (the span of the
    summary's clean ``angle_range`` over both chops), ``state`` (usable, thin, empty or missing), and the
    folder's ``klip_tpe_inputs`` and ``klip_tpe_done`` / ``klip_tpe_unfinished`` (run tags, ``;``-joined).
    Prints the same per row, then every folder with a ``klip_tpe/`` folder and its input sets and runs,
    and the plan's sky-test rows with whether each has a summary.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from astropy.io import fits


def angle_span(paths):
    """Return the span of the angles in some binned angle files.

    Parameters
    ----------
    paths : list of str
        FITS files of angles, degrees.

    Returns
    -------
    span : float
        Largest less smallest angle over all the files, degrees; NaN when no file is there.
    """
    vals = [np.asarray(fits.getdata(p), float).ravel() for p in paths if os.path.exists(p)]
    if not vals:
        return float("nan")
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    return float(v.max() - v.min()) if v.size else float("nan")


def klip_tpe_state(folder):
    """List a folder's KLIP-TPE input sets and runs.

    Parameters
    ----------
    folder : str
        An archive folder.

    Returns
    -------
    inputs, done, unfinished : list of str
        The tags of ``klip_tpe/inputs_<tag>/``, and of ``klip_tpe/run_<tag>/`` with and without
        ``final_results.json``.
    """
    k = os.path.join(folder, "klip_tpe")
    inputs = sorted(os.path.basename(p)[len("inputs_"):] for p in glob.glob(os.path.join(k, "inputs_*")) if os.path.isdir(p))
    runs = sorted(p for p in glob.glob(os.path.join(k, "run_*")) if os.path.isdir(p))
    done = [os.path.basename(p)[len("run_"):] for p in runs if os.path.exists(os.path.join(p, "final_results.json"))]
    unfinished = [os.path.basename(p)[len("run_"):] for p in runs if not os.path.exists(os.path.join(p, "final_results.json"))]
    return inputs, done, unfinished


def main(argv=None):
    """Read the plan, the summaries and the KLIP-TPE folders; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes OUT_CSV and prints the tables.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("archive")
    ap.add_argument("out_csv")
    ap.add_argument("--min-final", type=int, default=50)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_csv):
        ap.error(f"{a.out_csv} exists")
    with open(os.path.join(a.archive, "_batch", "2026-11", "plan.csv")) as f:
        plan = list(csv.DictReader(f))
    rows = []
    for r in plan:
        if not r["id"].startswith("main_"):
            continue
        night, side = r["night"], r["side"]
        red = os.path.join(a.archive, night, "reduced_py")
        sp = os.path.join(red, f"{night}_{side}_summary.json")
        row = {"id": r["id"], "night": night, "side": side, "summary": "no"}
        if os.path.exists(sp):
            with open(sp) as f:
                d = json.load(f)
            row["summary"] = "yes"
            clean = []
            for cn, ch in (("1", "A"), ("2", "B")):
                c = (d.get("cubes") or {}).get(cn) or {}
                row[f"binned_{ch}"] = c.get("binned", 0)
                row[f"final_{ch}"] = c.get("final", 0)
                if c.get("angle_range"):
                    clean += [float(x) for x in c["angle_range"]]
            row["rot_clean_deg"] = round(max(clean) - min(clean), 1) if clean else float("nan")
            row["rot_all_deg"] = round(angle_span([os.path.join(red, f"{night}_{side}_angles{cn}_bin.fits")
                                                   for cn in (1, 2)]), 1)
            finals = [row["final_A"], row["final_B"]]
            row["state"] = ("empty" if min(finals) == 0 else "thin" if min(finals) < a.min_final else "usable")
        else:
            row["state"] = "missing"
        inputs, done, unfinished = klip_tpe_state(os.path.join(a.archive, night))
        row["klip_tpe_inputs"], row["klip_tpe_done"], row["klip_tpe_unfinished"] = (";".join(inputs), ";".join(done),
                                                                                    ";".join(unfinished))
        rows.append(row)
    cols = ["id", "night", "side", "summary", "binned_A", "final_A", "binned_B", "final_B", "rot_all_deg",
            "rot_clean_deg", "state", "klip_tpe_inputs", "klip_tpe_done", "klip_tpe_unfinished"]
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})
    print(f"# {len(rows)} main plan rows; final = bins the IDL clean keeps; rotation in degrees (all bins / clean bins)")
    for row in rows:
        print(f"{row['night']:22s} {row['side']:5s} {row['state']:7s} "
              f"A {row.get('final_A', '-')!s:>4}/{row.get('binned_A', '-')!s:<4} B {row.get('final_B', '-')!s:>4}/{row.get('binned_B', '-')!s:<4} "
              f"rot {row.get('rot_all_deg', '-')!s:>6} / {row.get('rot_clean_deg', '-')!s:<6} "
              f"done: {row['klip_tpe_done'] or '-'}")
    print("# folders with klip_tpe/")
    for k in sorted(glob.glob(os.path.join(a.archive, "*", "klip_tpe"))):
        folder = os.path.dirname(k)
        inputs, done, unfinished = klip_tpe_state(folder)
        print(f"{os.path.basename(folder):40s} inputs: {' '.join(inputs) or '-'} | done: {' '.join(done) or '-'} | "
              f"unfinished: {' '.join(unfinished) or '-'}")
    print("# sky-test rows")
    for r in plan:
        if r["id"].startswith("sky_"):
            out = os.path.join(a.archive, r["night"], r["out"])
            has = bool(glob.glob(os.path.join(out, "*_summary.json")))
            print(f"{r['id']:45s} summary: {'yes' if has else 'no'}")


if __name__ == "__main__":
    main()
