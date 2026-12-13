#!/usr/bin/env python3
"""Put the final contrast curves of two finished klip-tpe runs side by side, with their final-grid elections.

Kevin and Vivek, 2026-12-11: the same KLIP-TPE set-up ran on our Procyon_4 frames and on pyNOMIC's frames of the
same night, binned from the same frames. Each finished run writes, at its folder's top, ``contrast_curve.txt``, whose
first section is the final-image injection-recovery S/N = 5 contrast curve measured on the stitch of the elected
winners, and ``final_grid/winners.txt`` and ``election.txt``, which say which annuli's winners the final grid
replaced. This reads both runs' files and reports:

- each run's injection contrast per annulus and annulus edges, from the curve file's header;
- the two curves at the separations both have, with run 2's contrast over run 1's, and each separation's settled and
  tested position angles;
- the ratio's median and range over each annulus' band of separations and over the whole curve;
- each run's final winners and the election's replacements.

Usage: compare_final_curves.py RUN_DIR_1 RUN_DIR_2 [--labels NAME1 NAME2] [--pixscale ARCSEC] [--out PREFIX]

Returns
-------
stdout
    The report.
<PREFIX>_<YYYYmmdd_HHMMSS>.txt : file
    The same report [--out]; ``_2``, ``_3`` and so on follow the time when an earlier report has the name.
"""
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_annulus import unique_name  # noqa: E402


def read_final_curve(path):
    """Read a run's final ``contrast_curve.txt``.

    Parameters
    ----------
    path : str
        The run's ``contrast_curve.txt`` (the final image's curve, at the run folder's top).

    Returns
    -------
    curve : ndarray, shape (m, 2)
        The first section's separation (arcsec) and S/N = 5 contrast; m is its number of separations.
    settled : dict of float to tuple of int
        For each separation, rounded to 1e-3 arcsec, ``(n_settled, n_tested, n_laid_out)`` position angles, from the
        header's table; empty if the file has none.
    edges_px : list of float
        The annulus edges (px) from the header, or an empty list.
    contrasts : list of float
        The injection contrast per annulus from the header, or an empty list.
    """
    rows, settled, edges_px, contrasts = [], {}, [], []
    section = None
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s[1:].strip()
                if "annulus edges (px) =" in body:
                    edges_px = [float(x) for x in body.split("=", 1)[1].split(",")]
                elif body.startswith("injection contrast per annulus ="):
                    contrasts = [float(x) for x in body.split("=", 1)[1].split(",")]
                elif body.startswith("separation_arcsec") and "contrast_snr5" in body and section is None:
                    section = "curve"
                    continue
                elif section == "curve":
                    section = "done"
                words = body.split()
                if len(words) == 4 and re.fullmatch(r"[0-9.]+", words[0]) and all(w.isdigit() for w in words[1:]):
                    settled[round(float(words[0]), 3)] = tuple(int(w) for w in words[1:])
                continue
            if section == "curve":
                a, b = s.split()[:2]
                rows.append((float(a), float(b)))
    return np.array(rows, dtype=float).reshape(-1, 2), settled, edges_px, contrasts


def read_election(run):
    """Read a run's final-grid winners and the election's replacements.

    Parameters
    ----------
    run : str
        The run folder, holding ``final_grid/winners.txt`` and ``final_grid/election.txt``.

    Returns
    -------
    winners : list of str
        Each annulus' winner line from ``winners.txt``, without its run path: annulus, evaluation counted from 0 and
        the file's comment, e.g. ``3 4643 # run_pipeline_test validation, changed``.
    changes : list of str
        The election's lines that replace a winner (``... replaces ...``), and its closing ``changed no winner`` line
        if there is one.
    """
    winners, changes = [], []
    wpath = os.path.join(run, "final_grid", "winners.txt")
    epath = os.path.join(run, "final_grid", "election.txt")
    if os.path.exists(wpath):
        with open(wpath) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                words = line.split()
                comment = line.split("#", 1)[1].strip() if "#" in line else ""
                winners.append(f"{words[0]} {words[2]} # {comment}")
    if os.path.exists(epath):
        sweep = ""
        with open(epath) as f:
            for line in f:
                if line.startswith("#"):
                    continue  # the header explains the rule, "a finalist replaces the winner when ..."
                if line.startswith("== sweep"):
                    sweep = line.strip("= \n")
                elif " replaces " in line:
                    changes.append(f"{sweep}: {line.strip()}")
                elif "changed no winner" in line:
                    changes.append(line.strip())
    return winners, changes


def band_summary(rows, edges_arcsec):
    """Summarize the ratio over each annulus' band of separations and over the whole curve.

    Parameters
    ----------
    rows : list of tuple
        ``(sep, contrast1, contrast2, ratio)`` at the separations both curves have.
    edges_arcsec : list of float
        The annulus edges (arcsec); n_annuli + 1 values, or an empty list for the whole curve only.

    Returns
    -------
    lines : list of tuple
        ``(name, n, median ratio, min ratio, max ratio)`` for each annulus with separations in its band, then
        ``"all"``.
    """
    out = []
    seps = np.array([r[0] for r in rows])
    ratio = np.array([r[3] for r in rows])
    for i in range(len(edges_arcsec) - 1):
        keep = (seps >= edges_arcsec[i]) & (seps < edges_arcsec[i + 1])
        if keep.any():
            r = ratio[keep]
            out.append((f"annulus {i + 1}", int(keep.sum()), float(np.median(r)), float(r.min()), float(r.max())))
    if len(ratio):
        out.append(("all", len(ratio), float(np.median(ratio)), float(ratio.min()), float(ratio.max())))
    return out


def report(runs, labels, pixscale):
    """Write the comparison of the two runs' final curves and elections.

    Parameters
    ----------
    runs : list of str
        The two run folders.
    labels : list of str
        A short name for each run.
    pixscale : float
        Plate scale (arcsec per px) that turns the header's annulus edges into separations.

    Returns
    -------
    text : str
        The report.
    """
    out = [f"final curves: ratio = {labels[1]} / {labels[0]}"]
    data = []
    for lab, run in zip(labels, runs):
        curve, settled, edges_px, contrasts = read_final_curve(os.path.join(run, "contrast_curve.txt"))
        data.append((curve, settled, edges_px))
        out.append(f"  {lab}: {run}")
        out.append(f"    injection contrast per annulus: {', '.join(f'{c:.3e}' for c in contrasts) or '-'}")
    edges = [e * pixscale for e in (data[0][2] or data[1][2])]
    if edges:
        out.append(f"  annulus edges: {', '.join(f'{e:.2f}' for e in edges)} arcsec (at {pixscale} arcsec/px)")
    d2 = {round(s, 3): c for s, c in data[1][0]}
    rows = [(s, c, d2[round(s, 3)], d2[round(s, 3)] / c) for s, c in data[0][0] if round(s, 3) in d2 and c > 0]
    w = max(12, *(len(x) for x in labels))
    out.append("")
    out.append(f"  {'sep':>6s}  {labels[0]:>{w}s}  {labels[1]:>{w}s}  {'ratio':>6s}  {'settled/tested':>16s}")
    for s, c1, c2, r in rows:
        st = [data[k][1].get(round(s, 3)) for k in (0, 1)]
        st_txt = " ".join(f"{x[0]}/{x[1]}" if x else "-" for x in st)
        out.append(f"  {s:6.3f}  {c1:>{w}.3e}  {c2:>{w}.3e}  {r:6.2f}  {st_txt:>16s}")
    out.append("")
    out.append("  ratio by band: separations, median, range")
    for name, n, med, lo, hi in band_summary(rows, edges):
        out.append(f"    {name:10s} {n:3d}  {med:5.2f}  {lo:.2f}-{hi:.2f}")
    for lab, run in zip(labels, runs):
        winners, changes = read_election(run)
        out.append("")
        out.append(f"  {lab}: final winners (annulus, eval counted from 0, note), and the election's changes")
        out.extend(f"    {x}" for x in winners or ["(no final_grid/winners.txt)"])
        out.extend(f"    {x}" for x in changes or ["(no replacement)"])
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
    ap.add_argument("runs", nargs=2, help="the two finished run folders")
    ap.add_argument("--labels", nargs=2, default=None, help="a short name for each run (default: folder names)")
    ap.add_argument("--pixscale", type=float, default=0.0179,
                    help="plate scale in arcsec per px for the annulus edges (default 0.0179, NOMIC's)")
    ap.add_argument("--out", default=None, help="also write the report to <OUT>_<time>.txt")
    a = ap.parse_args(argv)
    labels = a.labels or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    text = report(a.runs, labels, a.pixscale)
    sys.stdout.write(text)
    if a.out:
        path = unique_name(a.out, ".txt")
        with open(path, "x") as f:
            f.write(text)
        sys.stdout.write(f"report: {path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
