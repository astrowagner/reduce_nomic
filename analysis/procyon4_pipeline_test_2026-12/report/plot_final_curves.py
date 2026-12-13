"""Draw the Procyon_4 pipeline test's two final contrast curves and their ratio.

Each run's final ``contrast_curve.txt`` opens with the 5-sigma contrast of the
final-image injection-recovery grid on the stitch of the elected winners: the
median over the position angles that settled at each separation. This script
draws both curves over separation, with the six annuli's edges, above their
ratio pyNOMIC / ours, in which a value above 1 means our frames reach deeper.

Usage
-----
python3 plot_final_curves.py OURS_CURVE PYNOMIC_CURVE OUT_PNG

Parameters
----------
OURS_CURVE : str
    ``contrast_curve.txt`` of the run on the reduce_nomic frames.
PYNOMIC_CURVE : str
    ``contrast_curve.txt`` of the run on pyNOMIC's frames of the same night.
OUT_PNG : str
    Path of the figure to write; it must not exist.

Returns
-------
None
    Writes OUT_PNG at 400 dpi [only if absent] and prints the median ratio
    inside and beyond 1.5 arcsec.

Notes
-----
The figure in the Dec 13, 2026 report was drawn by the same code in a recorded
analysis cell, with the plotting helpers of the figure-style skill; this script
reproduces it with plain matplotlib.
"""
import os
import re
import sys

import numpy as np

#: Annulus edges of the Procyon_4 set-up, arcsec (0, 39.11, ..., 307.26 px at 0.0179 arcsec/px).
EDGES = (0.0, 0.70, 1.50, 2.50, 3.50, 4.50, 5.50)


def read_final_curve(path):
    """Read the final curve and its settled counts from a ``contrast_curve.txt``.

    Parameters
    ----------
    path : str
        A run's final ``contrast_curve.txt``, as klip-tpe writes it.

    Returns
    -------
    curve : ndarray, shape (n, 2)
        Separation (arcsec) and 5-sigma contrast for each of the n separations
        of the first section, the final-image injection-recovery curve.
    settled : dict
        Separation (arcsec) to (settled, tested, laid out) position angles,
        from the section headed ``sep_arcsec n_settled n_tested n_laid_out``;
        empty if the file has no such section.
    """
    rows, settled = [], {}
    state = "before"  # before the curve, in it, or after it
    in_counts = False
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s.startswith("#") and "sep_arcsec" in s and "n_settled" in s:
                in_counts = True
                continue
            if in_counts:
                m = re.match(r"^#\s+(\d+\.\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$", s)
                if m:
                    settled[float(m.group(1))] = tuple(int(m.group(i)) for i in (2, 3, 4))
                    continue
                in_counts = False
            if state == "before":
                if s.startswith("#") and "separation_arcsec" in s and "contrast_snr5" in s:
                    state = "in"
                continue
            if state == "in":
                if not s or s.startswith("#"):
                    if rows:
                        state = "after"
                    continue
                p = s.split()
                rows.append((float(p[0]), float(p[1])))
    return np.array(rows, dtype=float).reshape(-1, 2), settled


def draw(sep, ours, pynomic, out_png):
    """Draw both final curves and their ratio, and write the figure.

    Parameters
    ----------
    sep : ndarray, shape (n,)
        Separations, arcsec, shared by both curves.
    ours : ndarray, shape (n,)
        5-sigma contrast of the run on the reduce_nomic frames.
    pynomic : ndarray, shape (n,)
        5-sigma contrast of the run on pyNOMIC's frames.
    out_png : str
        Path of the PNG to write; it must not exist.

    Returns
    -------
    None
        Writes ``out_png`` [only if absent].
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator

    if os.path.exists(out_png):
        raise FileExistsError(out_png)
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    ratio = pynomic / ours
    xlo, xhi = 0.25, 5.55
    col_ours, col_py = plt.cm.viridis(0.12), plt.cm.viridis(0.68)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.9), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.1, 1.0], hspace=0.08))
    for ax in (ax1, ax2):
        for e in EDGES[1:-1]:
            ax.axvline(e, color="0.72", lw=0.8, ls=":", zorder=0)
    ax1.plot(sep, ours, "-o", color=col_ours, ms=4, lw=1.5, label="Ours (reduce_nomic frames)", zorder=3)
    ax1.plot(sep, pynomic, "--s", color=col_py, ms=4, lw=1.5, label="pyNOMIC frames", zorder=2)
    ax1.set_yscale("log")
    ax1.set_ylim(2.2e-5, 4.0e-4)
    ax1.yaxis.set_major_locator(FixedLocator([3e-5, 1e-4, 3e-4]))
    ax1.yaxis.set_major_formatter(FixedFormatter(["3×10⁻⁵", "10⁻⁴", "3×10⁻⁴"]))
    ax1.yaxis.set_minor_locator(FixedLocator([4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5, 2e-4]))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylabel("5σ Contrast")
    ax1.legend(loc="upper right", handlelength=2.6)
    centers = [(max(EDGES[i], xlo) + min(EDGES[i + 1], xhi)) / 2 for i in range(6)]
    top = ax1.secondary_xaxis("top")
    top.set_xticks(centers)
    top.set_xticklabels(["%d" % (i + 1) for i in range(6)])
    top.tick_params(length=0, labelsize=7, colors="0.35")
    top.set_xlabel("Annulus", fontsize=7, color="0.35", labelpad=2)
    ax2.plot(sep, ratio, "-D", color="0.2", ms=3.5, lw=1.2, zorder=3)
    ax2.axhline(1.0, color="0.45", lw=0.9, zorder=1)
    ax2.set_yscale("log")
    ax2.set_ylim(0.6, 2.6)
    ax2.yaxis.set_major_locator(FixedLocator([0.7, 1.0, 1.5, 2.0]))
    ax2.yaxis.set_major_formatter(FixedFormatter(["0.7", "1", "1.5", "2"]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_ylabel("Ratio,\npyNOMIC / Ours")
    ax2.set_xlabel("Separation (arcsec)")
    ax2.set_xlim(xlo, xhi)
    ax2.text(0.985, 0.93, "↑ ours deeper", transform=ax2.transAxes, ha="right", va="top", fontsize=7, color="0.35")
    ax2.text(0.985, 0.07, "↓ pyNOMIC deeper", transform=ax2.transAxes, ha="right", va="bottom", fontsize=7, color="0.35")
    for ax, letter in ((ax1, "a"), (ax2, "b")):
        ax.text(-0.12, 1.0, letter, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, fontweight="bold")
    fig.savefig(out_png)
    plt.close(fig)


def main(argv=None):
    """Read both curves, check that they share separations, and draw the figure.

    Parameters
    ----------
    argv : list of str, optional
        OURS_CURVE, PYNOMIC_CURVE and OUT_PNG; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the figure and prints the median ratios.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        sys.exit(__doc__)
    ours, _ = read_final_curve(argv[0])
    pyn, _ = read_final_curve(argv[1])
    if ours.shape != pyn.shape or not np.array_equal(ours[:, 0], pyn[:, 0]):
        sys.exit("the two curves do not share their separations")
    sep, ratio = ours[:, 0], pyn[:, 1] / ours[:, 1]
    draw(sep, ours[:, 1], pyn[:, 1], argv[2])
    print("median ratio pyNOMIC/ours: inside 1.5\" %.3f, beyond %.3f, all %.3f"
          % (np.median(ratio[sep < 1.5]), np.median(ratio[sep > 1.5]), np.median(ratio)))


if __name__ == "__main__":
    main()
