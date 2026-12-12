#!/usr/bin/env python3
"""Tabulate, for each klip-tpe run and annulus, what its trials cost and which temporal binning its search chose.

Kevin, 2026-12-11: the Procyon_4 run on pyNOMIC's frames ran much faster than the one on our frames, with the same
set-up and the same frames. A reduction's cost grows with the number of frames KLIP works on, and the search's
``bin`` parameter averages that many consecutive frames of the cube first, so a trial at bin b works on about
n_frames / b frames. This reads each run's ``results.jsonl`` (the last record of a trial counting) and, where an
annulus is done, ``annulusNN/annulus_done.json`` and ``final_setup.txt``, and reports per annulus:

- the trials, the search's hours, and the reductions' seconds (median, 90th percentile, sum);
- the share of trials at each binning (1, 2-4, 5-9, 10 and more), the median bin of the M best trials, and the share
  of trials that used both partitions;
- the score at light (bin <= 4) and heavy (bin >= 10) binning: trials, median and maximum, over all trials and over
  the random warm-up trials alone, whose parameters both runs draw the same way;
- the winner's eval, bin, partitions, per-partition k and n_ang, and validated score on fresh draws.

Usage: trial_costs.py RUN_DIR [RUN_DIR ...] [--labels NAME ...] [--top M] [--out PREFIX]

Returns
-------
stdout
    The report, one block per run.
<PREFIX>_<YYYYmmdd_HHMMSS>.txt : file
    The same report [--out]; ``_2``, ``_3`` and so on follow the time when an earlier report has the name.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_annulus import read_setup, unique_name  # noqa: E402

BIN_CLASSES = (("1", 1, 1), ("2-4", 2, 4), ("5-9", 5, 9), (">=10", 10, 10 ** 9))


def read_records(path):
    """Read a run's ``results.jsonl`` into one record per trial.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.

    Returns
    -------
    trials : dict of int to list of dict
        For each annulus (counted from 0) its trials in index order, the last record of a trial counting. Each is a
        dict with ``index``, ``phase`` (``seed``, ``warmup``, ``explore``, ``local`` or ``tpe``), ``score``,
        ``reduce_s``, ``t`` (dispatch time, Unix seconds, or None), ``bin`` (the linked temporal binning) and
        ``parts`` (sorted tuple of the partitions the reduction used). Records without a score are left out.
    """
    last = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("score") is None:
                continue
            meta = r.get("meta") or {}
            params = (r.get("config") or {}).get("params") or {}
            last[(int(r["annulus"]), int(r["index"]))] = {
                "index": int(r["index"]), "phase": r.get("phase"), "score": float(r["score"]),
                "reduce_s": float(r["reduce_s"]) if r.get("reduce_s") is not None else np.nan,
                "t": meta.get("t_dispatch"), "bin": params.get("bin"),
                "parts": tuple(sorted((r.get("k_used") or {}).keys()))}
    trials = {}
    for (a, _), rec in sorted(last.items()):
        trials.setdefault(a, []).append(rec)
    return trials


def annulus_block(recs, ann_dir, top):
    """Summarize one annulus of one run.

    Parameters
    ----------
    recs : list of dict
        The annulus' trials, as ``read_records`` gives them.
    ann_dir : str
        The annulus folder (``annulusNN``); its ``annulus_done.json`` and ``final_setup.txt`` are read when present.
    top : int
        How many of the best trials give the median bin of the best.

    Returns
    -------
    row : dict
        ``n``, ``hours`` (the search's from ``annulus_done.json``, or the span of dispatch times so far),
        ``done`` (bool), ``red_med``, ``red_p90``, ``red_sum_h`` (reduction seconds' median and 90th percentile, and
        their sum in hours), ``bin_frac`` (share of trials in each of ``BIN_CLASSES``), ``bin_top`` (median bin of
        the ``top`` best), ``both`` (share of trials that used two or more partitions), ``light`` and ``heavy``
        (``(n, median score, max score)`` at bin <= 4 and bin >= 10), ``light_w`` and ``heavy_w`` (the same over
        the warm-up trials alone), and ``winner`` (a one-line description, or "running").
    """
    done_path = os.path.join(ann_dir, "annulus_done.json")
    done = os.path.exists(done_path)
    red = np.array([r["reduce_s"] for r in recs], dtype=float)
    bins = np.array([r["bin"] if r["bin"] is not None else np.nan for r in recs], dtype=float)
    if done:
        with open(done_path) as f:
            hours = json.load(f)["card"]["search_s"] / 3600.0
    else:
        ts = [r["t"] for r in recs if r["t"] is not None]
        hours = (max(ts) - min(ts)) / 3600.0 if ts else np.nan
    frac = [float(np.mean((bins >= lo) & (bins <= hi))) for _, lo, hi in BIN_CLASSES]
    best = sorted(recs, key=lambda r: -r["score"])[:top]
    cls = {}
    warm = np.array([r["phase"] == "warmup" for r in recs])
    for name, keep in (("light", bins <= 4), ("heavy", bins >= 10), ("light_w", (bins <= 4) & warm),
                       ("heavy_w", (bins >= 10) & warm)):
        s = np.array([r["score"] for r, k in zip(recs, keep) if k])
        cls[name] = (len(s), float(np.median(s)), float(s.max())) if len(s) else (0, np.nan, np.nan)
    winner = "running"
    if done and os.path.exists(os.path.join(ann_dir, "final_setup.txt")):
        head, parts = read_setup(os.path.join(ann_dir, "final_setup.txt"))
        used = [p for p in head.get("nights", "").split(",") if p]
        pp = "; ".join(f"{p} k {parts.get(p, {}).get('k_klip', '?')} n_ang {parts.get(p, {}).get('n_ang', '?')}"
                       for p in used)
        b = parts.get(used[0], {}).get("bin", head.get("bin", "?")) if used else head.get("bin", "?")
        winner = (f"eval {head.get('step', '?')}, bin {b}, {pp}; validated {head.get('median_SNR', '?')} "
                  f"on fresh draws")
    return {"n": len(recs), "hours": hours, "done": done, "red_med": float(np.nanmedian(red)),
            "red_p90": float(np.nanpercentile(red, 90)), "red_sum_h": float(np.nansum(red)) / 3600.0,
            "bin_frac": frac, "bin_top": float(np.nanmedian([r["bin"] for r in best if r["bin"] is not None])),
            "both": float(np.mean([len(r["parts"]) >= 2 for r in recs])), "light": cls["light"],
            "heavy": cls["heavy"], "light_w": cls["light_w"], "heavy_w": cls["heavy_w"], "winner": winner}


def report(runs, labels, top):
    """Write the report for several runs.

    Parameters
    ----------
    runs : list of str
        The run folders, each holding ``results.jsonl`` and ``annulusNN/``.
    labels : list of str
        A short name for each run.
    top : int
        How many of each annulus' best trials give the median bin of the best.

    Returns
    -------
    text : str
        The report.
    """
    out = []
    for lab, run in zip(labels, runs):
        trials = read_records(os.path.join(run, "results.jsonl"))
        out.append(f"{lab}: {run}")
        out.append(f"{'ann':>5s}{'trials':>8s}{'hours':>8s}{'red med s':>11s}{'red p90 s':>11s}{'red sum h':>11s}"
                   + "".join(f"{'bin ' + n:>9s}" for n, _, _ in BIN_CLASSES)
                   + f"{'best ' + str(top) + ' bin':>14s}{'both parts':>12s}")
        rows = {}
        for a in sorted(trials):
            row = annulus_block(trials[a], os.path.join(run, f"annulus{a + 1:02d}"), top)
            rows[a] = row
            hrs = f"{row['hours']:.2f}{' ' if row['done'] else '*'}"
            out.append(f"{a + 1:5d}{row['n']:8d}{hrs:>8s}{row['red_med']:11.2f}{row['red_p90']:11.1f}"
                       f"{row['red_sum_h']:11.2f}" + "".join(f"{100 * x:8.0f}%" for x in row["bin_frac"])
                       + f"{row['bin_top']:14.0f}{100 * row['both']:11.0f}%")
        out.append(f"{'ann':>5s}{'bin<=4 n':>10s}{'median':>8s}{'max':>8s}{'bin>=10 n':>12s}{'median':>8s}{'max':>8s}"
                   "   (score)")
        for a, row in rows.items():
            (n1, m1, x1), (n2, m2, x2) = row["light"], row["heavy"]
            out.append(f"{a + 1:5d}{n1:10d}{m1:8.2f}{x1:8.2f}{n2:12d}{m2:8.2f}{x2:8.2f}")
        out.append(f"{'ann':>5s}{'bin<=4 n':>10s}{'median':>8s}{'max':>8s}{'bin>=10 n':>12s}{'median':>8s}{'max':>8s}"
                   "   (score, random warm-up trials only)")
        for a, row in rows.items():
            (n1, m1, x1), (n2, m2, x2) = row["light_w"], row["heavy_w"]
            out.append(f"{a + 1:5d}{n1:10d}{m1:8.2f}{x1:8.2f}{n2:12d}{m2:8.2f}{x2:8.2f}")
        for a, row in rows.items():
            out.append(f"  annulus {a + 1} winner: {row['winner']}")
        out.append("  (* the annulus is still running: hours are the span of its trials' dispatch times so far; "
                   "bin shares are in %)")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    """Parse the command line, write the report to stdout and, with ``--out``, to a new file.

    Parameters
    ----------
    argv : list of str or None, default None
        The arguments; None reads ``sys.argv``.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="the run folders")
    ap.add_argument("--labels", nargs="+", default=None, help="a short name for each run (default: folder names)")
    ap.add_argument("--top", type=int, default=100, help="how many best trials give the median bin (default 100)")
    ap.add_argument("--out", default=None, help="also write the report to <OUT>_<time>.txt")
    a = ap.parse_args(argv)
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    if len(labels) != len(a.runs):
        ap.error("give one label per run")
    text = report(a.runs, labels, a.top)
    sys.stdout.write(text)
    if a.out:
        path = unique_name(a.out, ".txt")
        with open(path, "x") as f:
            f.write(text)
        sys.stdout.write(f"report: {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
