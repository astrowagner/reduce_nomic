"""Read each annulus' winning KLIP parameters from finished KLIP-TPE runs, checked across five records.

The final grid names each annulus' winner in ``final_grid/winners.txt``.  klip-tpe records that
trial's chops and per-chop parameters four more times, in files written at different stages: the
final grid's ``final_grid/election.json``, the search's ``results.jsonl``, the stitch's
``klip_stitched_params.txt`` and the trial's own ``annulusNN/evalNNNN_setup.txt``.  This script
reads the winner from each, requires every record to agree, and writes one CSV row per run,
annulus and partition (chop).  It also gives each annulus' inner and outer radius in pixels, from
``run_setup.txt``'s ``ann_edges``, checked against the election's tile, the stitch's record and
the setup file.

Usage
-----
python3 -I -B winning_parameters.py [--show-root MOUNT=ROOT] OUT_CSV LABEL=RUN_DIR [LABEL=RUN_DIR ...]

Parameters
----------
OUT_CSV : str
    New CSV file; it must not exist.  The check report goes beside it, as OUT_CSV with
    ``_check.txt`` in place of ``.csv``, and must not exist either.
LABEL=RUN_DIR : str
    A run's label for the CSV (``idl_port``, ``pynomic``) and its run folder.
--show-root MOUNT=ROOT : str, optional
    Name run folders under MOUNT as under ROOT in the check report, for runs read through a
    mount of the archive (``$HOME/mnt/NOMIC=/mnt/RAID64TB/NOMIC``).  Reading is unchanged.

Returns
-------
None
    Writes OUT_CSV and the check report, prints the report, and exits 1 if a record is missing
    or disagrees.

Notes
-----
Trials are numbered from 1 in the CSV (``trial`` is the 0-based ``index`` of ``results.jsonl``
and ``election.json`` plus 1), as ``evalNNNN_setup.txt`` and the Procyon_4 reports number them.
The two text files print rounded values; a value agrees with one of them when it lies within half
a unit of the last printed digit.  ``no_cut`` marks a frame-selection triplet at the search's
no-cut values (``corr_thresh`` at its lower bound, ``noise_max`` and ``coronoise_max`` at their
upper bounds, from ``run_setup.txt``), where klip-tpe's frame-selection guard records every cut
that would remove no frame.
"""
import csv
import glob
import json
import math
import os
import re
import sys

#: The per-partition KLIP parameters of the production search space, in the order of the CSV.
PARAMS = ("bin", "filter", "angsep", "anglemax", "k_klip", "n_ang", "corr_thresh", "noise_max",
          "coronoise_max")
#: Parameters linked across the partitions in these runs (``link_params`` of ``run_setup.txt``).
LINKED = ("bin", "filter", "angsep", "anglemax")
#: Partitions of the Procyon_4 sets and the chop each holds.
CHOPS = {"left_A": "A", "left_B": "B"}
FIELDS = ("run", "annulus", "inner_px", "outer_px", "trial", "kind", "search_trial", "changed", "partition",
          "chop", "kept") + PARAMS + ("no_cut", "records")


def printed_match(value, text):
    """Return whether a value agrees with its printed, rounded form.

    Parameters
    ----------
    value : float
        The full-precision value.
    text : str
        Its printed form, such as ``0.07527``, ``35`` or ``5.000E-04``.

    Returns
    -------
    bool
        True when ``value`` lies within half a unit of the last printed digit of ``text``.
    """
    t = text.strip().lower()
    mant, _, exp = t.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    tol = 0.5 * 10.0 ** ((int(exp) if exp else 0) - dec)
    return abs(float(value) - float(t)) <= tol * (1 + 1e-9) + 1e-12


def same(a, b):
    """Return whether two parameter values from JSON records are equal.

    Parameters
    ----------
    a, b : float, int or bool
        The two values.

    Returns
    -------
    bool
        True for equal values, floats within a relative 1e-12.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def read_winners_txt(path):
    """Read the final grid's winner of each annulus.

    Parameters
    ----------
    path : str
        ``final_grid/winners.txt``.

    Returns
    -------
    dict of int to int
        Annulus (from 1) to the winner's 0-based evaluation index.
    """
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            out[int(parts[0])] = int(parts[2])
    return out


def read_election(path):
    """Read each annulus' start and winner from the final grid's election record.

    Parameters
    ----------
    path : str
        ``final_grid/election.json``.

    Returns
    -------
    dict of int to dict
        Annulus (from 1) to ``index`` (the winner's 0-based evaluation index), ``kind`` ("winner"
        for the search's own winner, "validation" for another validation trial),
        ``start_index`` (the search's winner, where the final grid started), ``changed`` and
        ``config`` (the winner's ``params``, ``per_partition`` and ``selected``) and ``tile_px``
        (the annulus' inner and outer radius in pixels, or None if not recorded).
    """
    with open(path, encoding="utf-8") as f:
        e = json.load(f)
    out = {}
    for a, rec in e["annuli"].items():
        w = rec["winner"]
        out[int(a)] = {"index": int(w["eval_index"]), "kind": w["kind"],
                       "start_index": int(rec["start"]["eval_index"]), "changed": bool(rec["changed"]),
                       "config": w["config"], "tile_px": rec.get("tile_px")}
    return out


def read_results_records(path, wanted):
    """Collect the search's records of some trials.

    Parameters
    ----------
    path : str
        ``results.jsonl``, one JSON record per line, each starting with its 0-based ``annulus``
        and ``index``.
    wanted : set of tuple of 2 int
        The ``(annulus, index)`` pairs to collect, both from 0.

    Returns
    -------
    dict of tuple to list of dict
        Each wanted pair to its records, in file order; a trial logged twice has two.
    """
    pat = re.compile(r'^\{"annulus": (\d+), "index": (\d+),')
    out = {k: [] for k in wanted}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pat.match(line)
            if m and (int(m.group(1)), int(m.group(2))) in out:
                out[(int(m.group(1)), int(m.group(2)))].append(json.loads(line))
    return out


def read_table_block(lines, start):
    """Read a whitespace table: a header line, then rows up to a blank line.

    Parameters
    ----------
    lines : list of str
        The file's lines.
    start : int
        Index of the header line.

    Returns
    -------
    list of dict of str to str
        One dict per row, keyed by the header's column names.
    """
    names = lines[start].split()
    rows = []
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith("#"):
            break
        rows.append(dict(zip(names, line.split())))
    return rows


def read_stitched_params(path):
    """Read the stitch's record of the parameters of each annulus.

    Parameters
    ----------
    path : str
        ``klip_stitched_params.txt``.

    Returns
    -------
    dict of int to dict
        Annulus (from 1) to ``partitions`` (list of the kept partitions), ``inner_px`` and
        ``outer_px`` (the annulus' radii as printed) and ``per_partition`` (partition to its printed
        parameters, as text).
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    top = next(i for i, l in enumerate(lines) if l.split()[:2] == ["ann", "inner_px"])
    per = next(i for i, l in enumerate(lines) if l.split()[:2] == ["ann", "partition"])
    out = {}
    for row in read_table_block(lines, top):
        out[int(row["ann"])] = {"partitions": row["partitions"].split(","), "inner_px": row["inner_px"],
                                "outer_px": row["outer_px"], "per_partition": {}}
    for row in read_table_block(lines, per):
        out[int(row["ann"])]["per_partition"][row["partition"]] = row
    return out


def read_setup_file(path):
    """Read a trial's own setup file.

    Parameters
    ----------
    path : str
        ``annulusNN/evalNNNN_setup.txt``.

    Returns
    -------
    step : int
        The trial's number, from 1.
    partitions : list of str
        The partitions the trial keeps (its ``nights`` line).
    per_partition : dict of str to dict of str to str
        Each kept partition's printed parameters, as text.
    radii : list of str
        The annulus' inner and outer radius as printed on the ``inrad/outrad`` line, in pixels.
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = {}
    for l in lines:
        if ":" in l and not l.startswith("#"):
            k, _, v = l.partition(":")
            head.setdefault(k.strip(), v.strip())
    hdr = next(i for i, l in enumerate(lines) if l.split()[:2] == ["partition", "k_klip"])
    rows = read_table_block(lines, hdr)
    radii = re.findall(r"[-\d.]+", head.get("inrad/outrad", ""))[:2]
    return int(head["step"]), [p for p in re.split(r"[,\s]+", head["nights"]) if p], \
        {r["partition"]: r for r in rows}, radii


def read_ann_edges(path):
    """Read the annulus edges of a run.

    Parameters
    ----------
    path : str
        ``run_setup.txt``.

    Returns
    -------
    list of float
        The edges in pixels, from the ``ann_edges`` line; annulus a (from 1) runs from edge a - 1
        to edge a.

    Raises
    ------
    ValueError
        If the file has no ``ann_edges`` line.
    """
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.split(":")[0].strip() == "ann_edges":
                return [float(v) for v in re.findall(r"[-\d.]+", line.partition(":")[2])]
    raise ValueError("no ann_edges in %s" % path)


def read_cut_bounds(path):
    """Read the search's bounds of the three frame-selection thresholds.

    Parameters
    ----------
    path : str
        ``run_setup.txt``.

    Returns
    -------
    dict of str to dict of str to tuple of 2 float
        Partition to ``corr_thresh``, ``noise_max`` and ``coronoise_max`` to their (lower,
        upper) bounds.
    """
    pat = re.compile(r"^\s*(corr_thresh|noise_max|coronoise_max)_(\S+?)\s*:\s*\[([-\d.]+),\s*([-\d.]+)\]")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = pat.match(line)
            if m:
                out.setdefault(m.group(2), {})[m.group(1)] = (float(m.group(3)), float(m.group(4)))
    return out


def setup_path(run_dir, annulus, trial):
    """Find a trial's setup file.

    Parameters
    ----------
    run_dir : str
        The run folder.
    annulus : int
        Annulus, from 1.
    trial : int
        Trial, from 1.

    Returns
    -------
    str or None
        The path, or None if no such file exists.
    """
    d = os.path.join(run_dir, "annulus%02d" % annulus)
    for name in ("eval%04d_setup.txt" % trial, "eval%d_setup.txt" % trial):
        if os.path.isfile(os.path.join(d, name)):
            return os.path.join(d, name)
    hits = glob.glob(os.path.join(d, "eval*%d_setup.txt" % trial))
    hits = [h for h in hits if re.fullmatch(r"eval0*%d_setup\.txt" % trial, os.path.basename(h))]
    return hits[0] if len(hits) == 1 else None


def run_winners(label, run_dir, shown=None):
    """Read one run's winners from all five records and check that they agree.

    Parameters
    ----------
    label : str
        The run's label for the CSV.
    run_dir : str
        The run folder.
    shown : str, optional
        The run folder's name in the report; None prints ``run_dir``.

    Returns
    -------
    rows : list of dict
        One row per annulus and partition, keyed by :data:`FIELDS`.
    report : list of str
        One line per annulus saying what was checked, and a line per disagreement.
    problems : int
        Number of missing records and disagreements.
    """
    fg = os.path.join(run_dir, "final_grid")
    winners = read_winners_txt(os.path.join(fg, "winners.txt"))
    election = read_election(os.path.join(fg, "election.json"))
    stitched = read_stitched_params(os.path.join(run_dir, "klip_stitched_params.txt"))
    bounds = read_cut_bounds(os.path.join(run_dir, "run_setup.txt"))
    edges = read_ann_edges(os.path.join(run_dir, "run_setup.txt"))
    wanted = {(a - 1, i) for a, i in winners.items()}
    records = read_results_records(os.path.join(run_dir, "results.jsonl"), wanted)
    rows, report, problems = [], ["run %s: %s" % (label, shown or run_dir)], 0

    def bad(msg):
        nonlocal problems
        problems += 1
        report.append("    DISAGREES: " + msg)

    for a in sorted(winners):
        idx = winners[a]
        el = election.get(a)
        if el is None:
            bad("annulus %d missing from election.json" % a)
            continue
        if el["index"] != idx:
            bad("annulus %d: winners.txt index %d, election.json %d" % (a, idx, el["index"]))
        cfg = el["config"]
        sel, per = list(cfg["selected"]), cfg["per_partition"]
        inner, outer = (edges[a - 1], edges[a]) if a < len(edges) else (float("nan"), float("nan"))
        if not a < len(edges):
            bad("annulus %d has no edges in run_setup.txt" % a)
        if el["tile_px"] is not None and not (same(el["tile_px"][0], inner) and same(el["tile_px"][1], outer)):
            bad("annulus %d: election.json tile %s, ann_edges %s-%s" % (a, el["tile_px"], inner, outer))
        recs = records.get((a - 1, idx), [])
        if not recs:
            bad("annulus %d: no results.jsonl record of index %d" % (a, idx))
        for r in recs:
            rc = r["config"]
            if list(rc["selected"]) != sel:
                bad("annulus %d: results.jsonl keeps %s, election.json %s" % (a, rc["selected"], sel))
            for p in per:
                for k in PARAMS:
                    if not same(rc["per_partition"][p][k], per[p][k]):
                        bad("annulus %d %s %s: results.jsonl %r, election.json %r"
                            % (a, p, k, rc["per_partition"][p][k], per[p][k]))
            for p in sel:
                k_used = (r.get("k_used") or {}).get(p)
                if k_used is None or int(k_used) != int(per[p]["k_klip"]):
                    bad("annulus %d %s: k_used %r, k_klip %r" % (a, p, k_used, per[p]["k_klip"]))
        for k in LINKED:
            vals = [per[p][k] for p in per]
            if not all(same(vals[0], v) for v in vals[1:]):
                bad("annulus %d: linked %s differs between partitions: %s" % (a, k, vals))
        st = stitched.get(a)
        if st is None:
            bad("annulus %d missing from klip_stitched_params.txt" % a)
        else:
            if st["partitions"] != sel:
                bad("annulus %d: klip_stitched_params.txt keeps %s, election.json %s" % (a, st["partitions"], sel))
            if not (printed_match(inner, st["inner_px"]) and printed_match(outer, st["outer_px"])):
                bad("annulus %d: klip_stitched_params.txt radii %s-%s, ann_edges %s-%s"
                    % (a, st["inner_px"], st["outer_px"], inner, outer))
            for p in sel:
                row = st["per_partition"].get(p)
                if row is None:
                    bad("annulus %d: %s missing from klip_stitched_params.txt" % (a, p))
                    continue
                for k in PARAMS:
                    if not printed_match(per[p][k], row[k]):
                        bad("annulus %d %s %s: klip_stitched_params.txt %s, election.json %r" % (a, p, k, row[k], per[p][k]))
        sp = setup_path(run_dir, a, idx + 1)
        if sp is None:
            bad("annulus %d: no setup file of trial %d" % (a, idx + 1))
        else:
            step, parts, rows_s, radii = read_setup_file(sp)
            if len(radii) != 2 or not (printed_match(inner, radii[0]) and printed_match(outer, radii[1])):
                bad("annulus %d: %s radii %s, ann_edges %s-%s" % (a, os.path.basename(sp), radii, inner, outer))
            if step != idx + 1:
                bad("annulus %d: %s is step %d" % (a, os.path.basename(sp), step))
            if parts != sel:
                bad("annulus %d: %s keeps %s, election.json %s" % (a, os.path.basename(sp), parts, sel))
            for p in sel:
                row = rows_s.get(p)
                if row is None:
                    bad("annulus %d: %s missing from %s" % (a, p, os.path.basename(sp)))
                    continue
                for k in PARAMS:
                    if not printed_match(per[p][k], row[k]):
                        bad("annulus %d %s %s: %s %s, election.json %r" % (a, p, k, os.path.basename(sp), row[k], per[p][k]))
        changed = "; the final grid replaced the search's winner, trial %d" % (el["start_index"] + 1) \
            if el["changed"] else ""
        report.append("  annulus %d (%g-%g px): trial %d (%s%s), chops %s; compared winners.txt, "
                      "election.json, %d results.jsonl record(s), klip_stitched_params.txt and %s"
                      % (a, inner, outer, idx + 1, el["kind"], changed, " + ".join(CHOPS.get(p, p) for p in sel),
                         len(recs), os.path.basename(sp) if sp else "no setup file"))
        for p in sorted(per):
            v = per[p]
            b = bounds.get(p, {})
            kept = p in sel
            no_cut = ""
            if kept and all(k in b for k in ("corr_thresh", "noise_max", "coronoise_max")):
                no_cut = int(same(v["corr_thresh"], b["corr_thresh"][0]) and same(v["noise_max"], b["noise_max"][1])
                             and same(v["coronoise_max"], b["coronoise_max"][1]))
            rows.append(dict({"run": label, "annulus": a, "inner_px": inner, "outer_px": outer,
                              "trial": idx + 1, "kind": el["kind"],
                              "search_trial": el["start_index"] + 1, "changed": int(el["changed"]),
                              "partition": p, "chop": CHOPS.get(p, p), "kept": int(kept),
                              "no_cut": no_cut, "records": len(recs)},
                             **{k: v[k] for k in PARAMS}))
    return rows, report, problems


def main(argv=None):
    """Write the CSV and the check report; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        An optional ``--show-root MOUNT=ROOT``, OUT_CSV and one or more LABEL=RUN_DIR; defaults
        to ``sys.argv[1:]``.

    Returns
    -------
    None
        Exits 1 if a record is missing or disagrees, 2 on bad arguments.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    mount = root = None
    if argv[:1] == ["--show-root"] and len(argv) > 1 and "=" in argv[1]:
        mount, _, root = argv[1].partition("=")
        mount = mount.rstrip("/")
        argv = argv[2:]
    if len(argv) < 2 or not argv[0].endswith(".csv") or not all("=" in a for a in argv[1:]):
        print(__doc__)
        sys.exit(2)
    out_csv = argv[0]
    out_txt = out_csv[:-4] + "_check.txt"
    for p in (out_csv, out_txt):
        if os.path.exists(p):
            sys.exit("refusing to overwrite %s" % p)
    all_rows, lines, problems = [], [], 0
    for arg in argv[1:]:
        label, _, run_dir = arg.partition("=")
        shown = None
        if mount and (run_dir == mount or run_dir.startswith(mount + "/")):
            shown = root.rstrip("/") + run_dir[len(mount):]
        rows, rep, n = run_winners(label, run_dir, shown)
        all_rows += rows
        lines += rep
        problems += n
    lines.append("all records agree" if problems == 0 else "%d disagreement(s) or missing record(s)" % problems)
    with open(out_csv, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    with open(out_txt, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
