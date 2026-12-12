#!/usr/bin/env python3
"""Compare one finished annulus of two klip-tpe runs: the validated winner, its contrast, its parameters and lanes.

Kevin and Vivek, 2026-12-11: the same KLIP-TPE set-up runs on our Procyon_4 frames and on pyNOMIC's frames of the
same night, binned from the same frames. This puts one annulus of the two runs side by side once both have
finished it. It reads only the files a finished annulus leaves, so it can run while the runs go on:

- ``annulusNN/annulus_done.json``: the winner's trial index (counted from 0), the annulus' times and the lanes;
- ``annulusNN/final_setup.txt``: the winner's validated score on fresh draws, its partitions and its parameters;
- ``annulusNN/valid_candNN_setup.txt``: each validated candidate's score on its own draws;
- ``annulusNN/contrast_grid.txt`` and ``contrast_curve.txt``: the injection-recovery limits, the
  injection-calibrated curve and the KLIP-FM cross-check;
- ``results.jsonl``: each trial's score and the partitions its reduction used (``k_used``), the last record of a
  trial counting.

Usage: compare_annulus.py RUN_DIR_1 RUN_DIR_2 --annulus N [--labels NAME1 NAME2] [--split ARCSEC] [--top M]
       [--out PREFIX]

Returns
-------
stdout
    The report: the winners; each run's lanes; the injection-recovery limits; the injection-calibrated curve and
    the KLIP-FM cross-check at the separations both runs have, with run 2's contrast over run 1's, summarized
    inside and outside ``--split``; the winners' per-partition parameters; and the search's scores by the set of
    partitions a trial used, with the sets of the M best trials.
<PREFIX>_<YYYYmmdd_HHMMSS>.txt : file
    The same report [--out]; ``_2``, ``_3`` and so on follow the time when an earlier report has the name.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import numpy as np


def read_setup(path):
    """Read a klip-tpe step setup file (``final_setup.txt`` or ``valid_candNN_setup.txt``).

    Parameters
    ----------
    path : str
        The setup file.

    Returns
    -------
    head : dict of str to str
        Each ``key : value`` line before the injected sources, e.g. ``step``, ``nights``, ``median_SNR``,
        ``search_score``.
    parts : dict of str to dict of str to str
        The PER-PARTITION block: for each partition its parameters (``k_klip``, ``bin``, ``n_ang``, ``filter``,
        ``angsep``, ``anglemax``, ``corr_thresh``, ``noise_max``, ``coronoise_max``) as written; empty if the file
        has no such block.
    """
    head, parts, cols, in_block = {}, {}, None, False
    with open(path) as f:
        for line in f:
            s = line.rstrip("\n")
            if s.startswith("# PER-PARTITION"):
                in_block = True
                continue
            if in_block:
                words = s.split()
                if not words or s.lstrip().startswith("per-partition combine"):
                    in_block = False
                    continue
                if words[0] == "partition":
                    cols = words[1:]
                elif cols is not None and len(words) == len(cols) + 1:
                    parts[words[0]] = dict(zip(cols, words[1:]))
                continue
            if s.startswith("#") or " : " not in s and ": " not in s:
                continue
            key, _, value = s.partition(":")
            if key.strip() and not key.startswith(" "):
                head[key.strip()] = value.strip()
    return head, parts


def read_curves(path):
    """Read the three curves of an annulus' ``contrast_curve.txt``.

    Parameters
    ----------
    path : str
        The annulus' ``contrast_curve.txt``.

    Returns
    -------
    curves : dict of str to ndarray, shape (m, 2)
        ``"calibrated"`` (the injection-calibrated 5-sigma curve), ``"fm"`` (the KLIP-FM cross-check) and
        ``"recovery"`` (the injection-recovery limits), each with columns separation (arcsec) and 5-sigma contrast,
        where the file has them; m is that curve's number of separations.
    """
    curves, key = {}, None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                low = s.lower()
                if "injection-calibrated" in low:
                    key = "calibrated"
                elif "klip-fm cross-check" in low:
                    key = "fm"
                elif "injection-recovery" in low:
                    key = "recovery"
                continue
            if key is not None:
                a, b = s.split()[:2]
                curves.setdefault(key, []).append((float(a), float(b)))
    return {k: np.array(v, dtype=float) for k, v in curves.items()}


def read_grid(path):
    """Read an annulus' ``contrast_grid.txt``, the injection-recovery limits by separation.

    Parameters
    ----------
    path : str
        The annulus' ``contrast_grid.txt``.

    Returns
    -------
    rows : list of dict of str to float
        One per separation, keyed by the file's column names (``sep_arcsec``, ``contrast_median``, ``p16``,
        ``p84``, ``n_settled``, ``n_tested``, ``n_blocked``, ``median_settled``); NaN where the file has nan.
    """
    rows, cols = [], None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("# sep_arcsec"):
                cols = s[1:].split()
            elif s and not s.startswith("#") and cols:
                rows.append(dict(zip(cols, (float(w) for w in s.split()))))
    return rows


def read_trials(path, annulus0):
    """Read one annulus' trials from a run's ``results.jsonl``.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.
    annulus0 : int
        The annulus, counted from 0 as the records count it.

    Returns
    -------
    trials : dict of int to tuple
        For each trial index (counted from 0) its last record's ``(score, parts)``: the score, and the sorted tuple
        of the partitions its reduction used (the keys of ``k_used``). Records without a score are left out.
    """
    trials = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("annulus") != annulus0 or r.get("score") is None:
                continue
            trials[int(r["index"])] = (float(r["score"]), tuple(sorted((r.get("k_used") or {}).keys())))
    return trials


def ratio_summary(c1, c2, split):
    """Match two curves by separation and summarize run 2's contrast over run 1's inside and outside a split.

    Parameters
    ----------
    c1, c2 : ndarray, shape (m, 2)
        The two runs' curves: separation (arcsec) and 5-sigma contrast; m may differ between them.
    split : float
        Separation (arcsec) dividing the inner from the outer part.

    Returns
    -------
    rows : list of tuple
        ``(sep, contrast1, contrast2, contrast2 / contrast1)`` at each separation both curves have (to 1e-4
        arcsec), in order.
    parts : dict of str to tuple
        ``"inner"`` (separation < ``split``) and ``"outer"``: ``(n, median ratio, min ratio, max ratio)``, or
        ``(0, nan, nan, nan)`` with no separation there.
    """
    d2 = {round(s, 4): c for s, c in c2}
    rows = [(s, c, d2[round(s, 4)], d2[round(s, 4)] / c) for s, c in c1 if round(s, 4) in d2 and c > 0]
    parts = {}
    for name, keep in (("inner", lambda s: s < split), ("outer", lambda s: s >= split)):
        r = np.array([x[3] for x in rows if keep(x[0])])
        parts[name] = (len(r), float(np.median(r)), float(r.min()), float(r.max())) if len(r) else (0, np.nan,
                                                                                                   np.nan, np.nan)
    return rows, parts


def unique_name(prefix, ext):
    """Name a new report file from a prefix and the local time, never an existing one.

    Parameters
    ----------
    prefix : str
        Path prefix of the report.
    ext : str
        File extension, with its dot.

    Returns
    -------
    path : str
        ``<prefix>_<YYYYmmdd_HHMMSS><ext>``, with ``_2``, ``_3`` and so on after the time when that file exists.
    """
    base = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}"
    path, k = base + ext, 2
    while os.path.exists(path):
        path, k = f"{base}_{k}{ext}", k + 1
    return path


def report(runs, labels, annulus, split, top):
    """Write the comparison of one annulus of two runs.

    Parameters
    ----------
    runs : list of str
        The two run folders (each holding ``results.jsonl`` and ``annulusNN/``).
    labels : list of str
        A short name for each run, used as column heads.
    annulus : int
        The annulus, counted from 1 as the log and the folders count it.
    split : float
        Separation (arcsec) dividing the curves' inner from their outer part in the ratio summaries.
    top : int
        How many of each run's best trials to describe by the partitions they used.

    Returns
    -------
    text : str
        The report.
    """
    out = []
    w = max(12, *(len(x) for x in labels))
    ann = [os.path.join(r, f"annulus{annulus:02d}") for r in runs]
    done = [json.load(open(os.path.join(a, "annulus_done.json"))) for a in ann]
    final = [read_setup(os.path.join(a, "final_setup.txt")) for a in ann]
    trials = [read_trials(os.path.join(r, "results.jsonl"), annulus - 1) for r in runs]
    out.append(f"annulus {annulus}")
    for lab, r in zip(labels, runs):
        out.append(f"  {lab}: {r}")

    # the winners
    rows = []
    for d, (head, _), tr, a in zip(done, final, trials, ann):
        win = int(d["winner_index"]) + 1
        cands = sorted(f for f in os.listdir(a) if f.startswith("valid_cand") and f.endswith("_setup.txt"))
        elected, n_c = "-", len(cands)
        for c in cands:
            h, _ = read_setup(os.path.join(a, c))
            if h.get("step") == str(win):
                elected = h.get("median_SNR", "-")
        rec = tr.get(win - 1)
        rows.append([str(win), f"{rec[0]:.3f}" if rec else "-", elected, head.get("median_SNR", "-"),
                     head.get("search_score", "-"), str(n_c), head.get("nights", "-"),
                     f"{d['card']['search_s'] / 3600:.2f}", f"{d['elapsed_s'] / 3600:.2f}"])
    names = ["winner eval", "its search score", "elected at (own draws)", "median on fresh draws",
             "the search's best", "candidates validated", "partitions used", "search (h)", "elapsed_s (h)"]
    out.append("")
    out.append("the winners (annulus_done.json, final_setup.txt, valid_cand*_setup.txt, results.jsonl)")
    out.append(f"  {'':24s}" + "".join(f"{x:>{w + 2}s}" for x in labels))
    for i, n in enumerate(names):
        out.append(f"  {n:24s}" + "".join(f"{row[i]:>{w + 2}s}" for row in rows))

    # the lanes
    out.append("")
    out.append("the lanes over the search (annulus_done.json)")
    lane_rows = []
    for d in done:
        cards = sum(d["card"]["lanes"]["cards"])
        n = cards + d["card"]["lanes"]["cpu"]
        m = d["main"]
        lane_rows.append([f"{cards} of {n} ({100.0 * cards / n:.0f} %)", f"{100 * d['card']['busy_fraction']:.0f} %",
                          f"{100 * d['cpu']['busy_fraction']:.0f} %", f"{100 * d['cpu']['idle_dry_fraction']:.0f} %",
                          f"{100 * m['busy_fraction']:.0f} %", f"{sum(m['step_s'].values()):.3f} s",
                          f"{m['rest_s']['best']:.3f} s"])
    for i, n in enumerate(["trials the card scored", "card busy", "CPU workers busy", "CPU workers dry",
                           "main process busy", "main process a trial", "a new best's images, preview"]):
        out.append(f"  {n:30s}" + "".join(f"{row[i]:>{w + 8}s}" for row in lane_rows))

    # the injection-recovery limits
    out.append("")
    out.append("injection-recovery 5-sigma contrast (contrast_grid.txt): median [p16, p84], settled/tested, "
               "blocked, median of the settled")
    for lab, a in zip(labels, ann):
        for g in read_grid(os.path.join(a, "contrast_grid.txt")):
            out.append(f"  {lab:{w}s}  {g['sep_arcsec']:.4f}\"  {g['contrast_median']:.3e} [{g['p16']:.3e}, "
                       f"{g['p84']:.3e}]  {g['n_settled']:.0f}/{g['n_tested']:.0f}  blocked {g['n_blocked']:.0f}"
                       f"  settled {g['median_settled']:.3e}")

    # the curves
    curves = [read_curves(os.path.join(a, "contrast_curve.txt")) for a in ann]
    for key, title in (("calibrated", "injection-calibrated 5-sigma curve"), ("fm", "KLIP-FM cross-check")):
        if key not in curves[0] or key not in curves[1]:
            out.append("")
            out.append(f"{title}: not in both runs")
            continue
        rows_c, parts = ratio_summary(curves[0][key], curves[1][key], split)
        out.append("")
        out.append(f"{title} (contrast_curve.txt), at the separations both have; ratio = {labels[1]} / {labels[0]}")
        out.append(f"  {'sep':>7s}  {labels[0]:>{w}s}  {labels[1]:>{w}s}  {'ratio':>6s}")
        for s, c1, c2, r in rows_c:
            out.append(f"  {s:7.4f}  {c1:>{w}.3e}  {c2:>{w}.3e}  {r:6.2f}")
        for name in ("inner", "outer"):
            n, med, lo, hi = parts[name]
            side = f"< {split}\"" if name == "inner" else f">= {split}\""
            out.append(f"  {side:>8s}: {n} separations, ratio median {med:.2f}, range {lo:.2f}-{hi:.2f}")

    # the winners' parameters
    out.append("")
    out.append("the winners' parameters, by partition (final_setup.txt PER-PARTITION block; '-' = partition unused)")
    pnames = sorted(set(final[0][1]) | set(final[1][1]))
    heads = [f"{lab}:{p}" for lab in labels for p in pnames]
    params = []
    for _, parts in final:
        for p in pnames:
            params += [k for k in parts.get(p, {}) if k not in params]
    wc = max(14, *(len(h) for h in heads))
    out.append(f"  {'':14s}" + "".join(f"{h:>{wc + 2}s}" for h in heads))
    for k in params:
        out.append(f"  {k:14s}" + "".join(f"{final[i][1].get(p, {}).get(k, '-'):>{wc + 2}s}"
                                           for i in range(2) for p in pnames))

    # the search's use of the partitions
    out.append("")
    out.append(f"the search's trials by the partitions their reduction used (results.jsonl; score median, 90th "
               f"percentile, max), and the partitions of the {top} best")
    for lab, tr in zip(labels, trials):
        by = {}
        for score, parts in tr.values():
            by.setdefault(parts, []).append(score)
        for parts in sorted(by, key=lambda p: (len(p), p)):
            s = np.array(by[parts])
            out.append(f"  {lab:{w}s}  {','.join(parts) or '(none)':24s}  n {len(s):5d}  median {np.median(s):6.2f}"
                       f"  p90 {np.percentile(s, 90):6.2f}  max {s.max():6.2f}")
        best = sorted(tr.values(), key=lambda x: -x[0])[:top]
        comp = Counter(",".join(p) or "(none)" for _, p in best)
        out.append(f"  {lab:{w}s}  the {len(best)} best: " + "; ".join(f"{k} {v}" for k, v in comp.most_common()))
    return "\n".join(out) + "\n"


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
    ap.add_argument("runs", nargs=2, help="the two run folders")
    ap.add_argument("--annulus", type=int, required=True, help="the annulus, counted from 1")
    ap.add_argument("--labels", nargs=2, default=None, help="a short name for each run (default: the folders' names)")
    ap.add_argument("--split", type=float, default=0.40, help="separation (arcsec) dividing inner from outer "
                                                              "in the curves' ratio summaries (default 0.40)")
    ap.add_argument("--top", type=int, default=100, help="how many best trials to describe (default 100)")
    ap.add_argument("--out", default=None, help="also write the report to <OUT>_<time>.txt")
    a = ap.parse_args(argv)
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    text = report(a.runs, labels, a.annulus, a.split, a.top)
    sys.stdout.write(text)
    if a.out:
        path = unique_name(a.out, ".txt")
        with open(path, "x") as f:
            f.write(text)
        sys.stdout.write(f"report: {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
