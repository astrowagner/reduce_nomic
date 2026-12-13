"""Write one run's trials and per-annulus search figures as two small tables for the report's figures.

Reads a finished KLIP-TPE run's ``results.jsonl`` with ``trial_costs.read_records`` (the
last record of each trial counts, as in the earlier cost reports) and each annulus'
``annulus_done.json``.

Usage
-----
python3 -I -B extract_trials.py RUN_DIR OUT_PREFIX

Parameters
----------
RUN_DIR : str
    The run folder, holding ``results.jsonl`` and ``annulusNN/annulus_done.json``.
OUT_PREFIX : str
    Path prefix of the two tables; neither may exist.

Returns
-------
None
    Writes ``OUT_PREFIX_trials.csv`` (one row per scored trial: ``annulus`` counted
    from 1, ``index`` counted from 0, ``phase``, ``score``, ``reduce_s``, ``bin`` and
    ``chops``, which is ``A``, ``B`` or ``AB`` for the partitions the reduction used)
    and ``OUT_PREFIX_annuli.csv`` (one row per annulus: ``search_h``, the search's
    hours; ``trials``; ``median_reduce_s``; ``winner_index``, ``winner_bin`` and
    ``winner_chops`` of the search's winner). Prints the row counts.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from trial_costs import read_records  # noqa: E402

import numpy as np  # noqa: E402


def chops(parts):
    """Name the chop positions a reduction used.

    Parameters
    ----------
    parts : tuple of str
        Partition names, e.g. ``("left_A", "left_B")``.

    Returns
    -------
    str
        ``A``, ``B`` or ``AB`` from the partitions' last letters, sorted; empty if
        none.
    """
    return "".join(sorted(p.rsplit("_", 1)[-1] for p in parts))


def main(argv=None):
    """Write both tables; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        RUN_DIR and OUT_PREFIX; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the two CSV files [only if absent].
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        sys.exit(__doc__)
    run, prefix = argv
    out_t, out_a = prefix + "_trials.csv", prefix + "_annuli.csv"
    for p in (out_t, out_a):
        if os.path.exists(p):
            sys.exit("exists: " + p)
    trials = read_records(os.path.join(run, "results.jsonl"))
    with open(out_t, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["annulus", "index", "phase", "score", "reduce_s", "bin", "chops"])
        n = 0
        for a in sorted(trials):
            for r in trials[a]:
                w.writerow([a + 1, r["index"], r["phase"], "%.5f" % r["score"],
                            "" if not np.isfinite(r["reduce_s"]) else "%.3f" % r["reduce_s"],
                            "" if r["bin"] is None else int(round(float(r["bin"]))), chops(r["parts"])])
                n += 1
    with open(out_a, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["annulus", "search_h", "trials", "median_reduce_s", "winner_index", "winner_bin", "winner_chops"])
        for a in sorted(trials):
            done = json.load(open(os.path.join(run, "annulus%02d" % (a + 1), "annulus_done.json")))
            by_index = {r["index"]: r for r in trials[a]}
            win = by_index.get(int(done["winner_index"]))
            rs = np.array([r["reduce_s"] for r in trials[a]], float)
            w.writerow([a + 1, "%.3f" % (float(done["card"]["search_s"]) / 3600.0), len(trials[a]),
                        "%.2f" % np.nanmedian(rs), int(done["winner_index"]),
                        "" if win is None or win["bin"] is None else int(round(float(win["bin"]))),
                        "" if win is None else chops(win["parts"])])
    print("%s: %d trials; %s: %d annuli" % (out_t, n, out_a, len(trials)))


if __name__ == "__main__":
    main()
