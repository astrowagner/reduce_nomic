#!/usr/bin/env python3
"""Draw several KLIP-TPE runs' final-image contrast curves in one boxed plot, styled by epoch.

Each run is drawn at its final-image grid's separations, the median over position angle in its
``final_grid/curve.txt``, in its color and in one of three styles, so that runs of up to three
epochs can share the plot: ``solid`` (a solid line with filled circles, as
``plot_procyon_curves.py`` draws a run), ``dotted`` (a dotted line with open circles) or ``dashed``
(a dashed line with filled circles). Another marker can replace the circles, to set apart a run
that covers other separations of the same data set with another setup, or a third epoch. The axes,
fonts and sizes are those of
``plot_procyon_curves.py``: a closed box with inward major and minor ticks on all four sides, the
projected separation in au on the top axis, and a frameless two-column legend filled column by
column in the order the runs are given.

usage: python analysis/procyon7-8_2026-11/plot_tpe_epochs.py OUT_PNG --run LABEL COLOR STYLE RUN_DIR
       [--run ...] [--title TITLE] [--distance-pc D] [--xlim A B] [--ylim A B] [--pdf OUT_PDF]
       [--csv OUT_CSV]

Parameters
----------
OUT_PNG : str
    PNG to write.
--run LABEL COLOR STYLE RUN_DIR : str, repeatable
    A finished KLIP-TPE run: its legend label, its color (hex), its style and its directory,
    holding ``final_grid/curve.txt``. The style is ``solid``, ``dotted`` or ``dashed``, optionally
    followed by ``:`` and a matplotlib marker to draw in place of the circles (``dotted:D``, open
    diamonds; ``dashed:s``, filled squares).
--title : str, default "Procyon at S/N 5: KLIP-TPE Final Images, Dec 2021 and Feb 2022"
    The plot's title.
--distance-pc : float, default 3.51
    The star's distance, in pc, for the projected separation on the top axis.
--xlim : float float, default 0.3 5.6
    Angular separation range, in arcsec. Points outside it are not drawn.
--ylim : float float, optional
    Contrast range; by default 0.7 times the smallest and 1.4 times the largest value drawn.
--pdf : str, optional
    A vector copy of the figure, written without a creation date so reruns are byte-identical.
--csv : str, optional
    The plotted values, one row per run and separation.

Returns
-------
OUT_PNG : file
    The figure, 200 dpi.
OUT_PDF : file
    The same figure as PDF [--pdf].
OUT_CSV : file
    Columns ``curve`` (the label), ``separation_arcsec``, ``contrast`` and ``source`` (the run's
    ``curve.txt``, as its last three folders and ``final_grid/curve.txt``) [--csv].
stdout : text
    The plotted values per run, and the files written.
"""
import argparse
import csv
import os
import sys
from typing import List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.markers import MarkerStyle  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "procyon3-4_2026-11"))
from plot_procyon_curves import DPI, FIGSIZE, MARKER, RUN_LW, apply_box_style, read_final_curve  # noqa: E402

#: per style: the line style, the marker face color (None: the run's color) and the marker edge
#: width (pt); the dotted style's dots are round caps of zero-length dashes, 2.2 line widths apart,
#: and the dashed style's dashes 3.2 line widths long with gaps of 1.8
STYLES = {"solid": ("-", None, 1.0), "dotted": ((0, (0.1, 2.2)), "white", 1.2),
          "dashed": ((0, (3.2, 1.8)), None, 1.0)}


def parse_style(style: str) -> Tuple[str, str]:
    """Split a run's style into its name and its marker.

    Parameters
    ----------
    style : str
        ``solid``, ``dotted`` or ``dashed``, optionally followed by ``:`` and a matplotlib marker,
        e.g. ``dotted:D``.

    Returns
    -------
    name : str
        The style's name, a key of `STYLES`.
    marker : str
        The marker, ``o`` (circles) when none is given.

    Raises
    ------
    SystemExit
        If the name is not a key of `STYLES` or the marker is not one matplotlib knows.
    """
    name, _, marker = style.partition(":")
    if name not in STYLES:
        raise SystemExit(f"unknown style {name!r} in {style!r}; use {' or '.join(STYLES)}")
    marker = marker or "o"
    try:
        MarkerStyle(marker)
    except ValueError:
        raise SystemExit(f"unknown marker {marker!r} in {style!r}")
    return name, marker


def source_of(run_dir: str) -> str:
    """Name a run's curve file by its last three folders.

    Parameters
    ----------
    run_dir : str
        The run directory, e.g. ``.../Procyon_20220219/klip_tpe/run_adi6B``.

    Returns
    -------
    source : str
        For example ``Procyon_20220219/klip_tpe/run_adi6B/final_grid/curve.txt``.
    """
    parts = os.path.normpath(os.path.abspath(run_dir)).split(os.sep)[-3:]
    return "/".join(parts + ["final_grid", "curve.txt"])


def plot(out_png: str, runs: Sequence[Tuple[str, str, str, str]], title: str, distance_pc: float,
         xlim: Tuple[float, float], ylim: Optional[Tuple[float, float]] = None, out_pdf: Optional[str] = None,
         out_csv: Optional[str] = None) -> List[Tuple[str, float, float, str]]:
    """Draw the runs' curves and write the figure (and the table of plotted values).

    Parameters
    ----------
    out_png : str
        PNG to write.
    runs : sequence of (str, str, str, str)
        Label, color, style (a key of `STYLES`, optionally with a marker; see `parse_style`) and
        directory of each run, in legend order.
    title : str
        The plot's title.
    distance_pc : float
        The star's distance, in pc, for the top axis.
    xlim : (float, float)
        Angular separation range, in arcsec.
    ylim : (float, float) or None, default None
        Contrast range; None takes 0.7 times the smallest and 1.4 times the largest value drawn.
    out_pdf : str or None, default None
        PDF copy to write, without a creation date.
    out_csv : str or None, default None
        Table of the plotted values to write.

    Returns
    -------
    rows : list of (str, float, float, str)
        Label, separation (arcsec), contrast and source of every plotted point; also written to
        `out_csv` when given.
    """
    # the rc settings of plot_procyon_curves.py's figures
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 10, "axes.linewidth": 1.0, "legend.frameon": False,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})
    curves = []
    for label, color, style, run_dir in runs:
        sep, c = read_final_curve(run_dir)
        keep = (sep >= xlim[0]) & (sep <= xlim[1])
        curves.append((label, color, style, source_of(run_dir), sep[keep], c[keep]))
    vals = np.concatenate([cu[5] for cu in curves])
    ylim = tuple(ylim) if ylim else (0.7 * float(vals.min()), 1.4 * float(vals.max()))
    fig, ax = plt.subplots(figsize=FIGSIZE, constrained_layout=True)
    rows: List[Tuple[str, float, float, str]] = []
    for label, color, style, src, sep, c in curves:
        name, marker = parse_style(style)
        ls, face, mew = STYLES[name]
        ax.plot(sep, c, linestyle=ls, marker=marker, color=color, lw=RUN_LW, ms=MARKER, mfc=face or color, mec=color,
                mew=mew, dash_capstyle="round", label=label, zorder=3 if name == "solid" else 2)
        rows += [(label, float(s), float(v), src) for s, v in zip(sep, c)]
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Angular Separation (arcsec)", fontsize=11)
    ax.set_ylabel("Contrast at S/N 5", fontsize=11)
    top = ax.secondary_xaxis("top", functions=(lambda x: x * distance_pc, lambda au: au / distance_pc))
    top.set_xlabel(f"Projected Separation (au) at {distance_pc:g} pc", fontsize=11)
    apply_box_style(ax, top)
    # major ticks every 0.5 arcsec, minor every 0.1 arcsec
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.1))
    fig.suptitle(title, fontsize=12)
    # column-major legend: with the runs given epoch by epoch, each epoch fills one column
    ax.legend(loc="upper right", ncol=2, fontsize=9, handlelength=2.6, columnspacing=1.4)
    fig.savefig(out_png, dpi=DPI)
    if out_pdf:
        fig.savefig(out_pdf, metadata={"CreationDate": None})
    plt.close(fig)
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["curve", "separation_arcsec", "contrast", "source"])
            for label, s, v, src in rows:
                w.writerow([label, f"{s:.4f}", f"{v:.4e}", src])
    return rows


def main(argv=None) -> None:
    """Parse the command line, draw the figure and print the plotted values.

    Parameters
    ----------
    argv : list of str or None, default None
        Command-line arguments; None reads ``sys.argv[1:]``.

    Returns
    -------
    None
        The figure and table go to the files named; the plotted values to standard output.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_png")
    ap.add_argument("--run", nargs=4, action="append", metavar=("LABEL", "COLOR", "STYLE", "RUN_DIR"), default=[])
    ap.add_argument("--title", default="Procyon at S/N 5: KLIP-TPE Final Images, Dec 2021 and Feb 2022")
    ap.add_argument("--distance-pc", type=float, default=3.51)
    ap.add_argument("--xlim", type=float, nargs=2, default=(0.3, 5.6))
    ap.add_argument("--ylim", type=float, nargs=2, default=None)
    ap.add_argument("--pdf", default=None)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args(argv)
    if not a.run:
        raise SystemExit("give at least one --run")
    for _, _, style, _ in a.run:
        parse_style(style)
    rows = plot(a.out_png, a.run, a.title, a.distance_pc, tuple(a.xlim), a.ylim, a.pdf, a.csv)
    for label in dict.fromkeys(r[0] for r in rows):
        print(f"{label}: " + ", ".join(f'{s:.2f}" {v:.3g}' for lab, s, v, _ in rows if lab == label))
    print(f"wrote {a.out_png}" + (f", {a.pdf}" if a.pdf else "") + (f", {a.csv}" if a.csv else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
