"""Draw the four figures of the Procyon_4 pipeline-test manuscript.

The manuscript is set in the AASTeX two-column layout: Figure 1 spans the text width
(7.10 in) and Figures 2 to 4 fit one column (3.35 in). The frames of reduce_nomic, our
Python port of the IDL reduction, are labeled "IDL port".

- Figure 1: both runs' final stitches, clean and with the validation sources injected, as
  images over the IDL port's clean radial robust σ (row a) and as klip-tpe's S/N maps
  (row b).
- Figure 2: both final contrast curves and their ratio.
- Figure 3: the search time and the median reduction time per annulus.
- Figure 4: annulus 1's trial scores by the chops used, and annulus 2's warm-up scores by
  temporal bin.

Usage
-----
python3 plot_manuscript_figures.py IDL_PORT_RUN PYNOMIC_RUN DATA_DIR OUT_DIR

Parameters
----------
IDL_PORT_RUN : str
    Run folder on the IDL port's frames, holding ``klip_stitched.fits``,
    ``klip_stitched_inj.fits``, ``klip_stitched_snr.fits``, ``klip_stitched_snr_inj.fits``
    and ``contrast_curve.txt``.
PYNOMIC_RUN : str
    The same for the run on pyNOMIC's frames.
DATA_DIR : str
    Folder with ``ours_trials.csv``, ``ours_annuli.csv``, ``pynomic_trials.csv`` and
    ``pynomic_annuli.csv`` from ``extract_trials.py``, where "ours" is the IDL port.
OUT_DIR : str
    Folder for the four PDF files; none of them may exist.

Returns
-------
None
    Writes ``fig1_final_stitches.pdf``, ``fig2_final_curves.pdf``, ``fig3_run_time.pdf``
    and ``fig4_chops_binning.pdf`` to OUT_DIR, and prints the clean stitches' residual
    ratio by annulus and the final curves' median ratios.

Notes
-----
The manuscript's figures were drawn by these functions in recorded analysis cells, after
the figure-style helpers had set the same text sizes; ``setup_style`` sets them with plain
matplotlib. Images are north up, east left (see ``plot_report_v2_figures.py``).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plot_final_curves import read_final_curve  # noqa: E402
from plot_report_v2_figures import EDGES, PIX, injected_sources, radial_sigma, read_csv, read_fits  # noqa: E402

#: Run keys in drawing order.
RUNS = ("idl_port", "pynomic")
#: Legend labels of the runs.
LABEL = {"idl_port": "IDL port", "pynomic": "pyNOMIC"}
#: Title-case names of the runs, for panel titles.
TITLE = {"idl_port": "IDL Port", "pynomic": "pyNOMIC"}
#: File prefix of each run's tables in DATA_DIR.
PREFIX = {"idl_port": "ours", "pynomic": "pynomic"}
#: The four stitched products of a run folder.
STITCHES = ("klip_stitched", "klip_stitched_inj", "klip_stitched_snr", "klip_stitched_snr_inj")
#: Text width and column width of the AASTeX two-column layout, inches.
TEXT_W, COLUMN_W = 7.10, 3.35
#: Output file names, Figures 1 to 4.
NAMES = ("fig1_final_stitches.pdf", "fig2_final_curves.pdf", "fig3_run_time.pdf", "fig4_chops_binning.pdf")


def colors():
    """Return the runs' colors, viridis at 0.12 (IDL port) and 0.68 (pyNOMIC).

    Returns
    -------
    dict
        Run key to RGBA tuple.
    """
    import matplotlib.pyplot as plt
    return {"idl_port": plt.cm.viridis(0.12), "pynomic": plt.cm.viridis(0.68)}


def setup_style():
    """Set matplotlib for the manuscript's figures and return pyplot.

    Returns
    -------
    module
        ``matplotlib.pyplot``, with the Agg backend, text at 8 pt (titles, axis labels) and
        7 pt (legends, notes, ticks), 0.6 pt axes and outward 3 pt ticks, closed boxes,
        frameless legends, the figure size kept as set (a standard bounding box, so the files
        have exactly the layout's widths) and Type 42 fonts: the settings of the recorded
        cells.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": True, "axes.spines.right": True, "axes.spines.left": True, "axes.spines.bottom": True,
        "axes.grid": False, "legend.frameon": False, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.labelweight": "normal", "lines.linewidth": 1.5, "patch.linewidth": 0.6,
        "savefig.bbox": "standard", "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def letter(fig, ax, text, x=0.012, pad=0.004):
    """Write a bold panel letter at the figure's left edge, level with an axes' top, at 9 pt.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure, its margins already set.
    ax : matplotlib.axes.Axes
        The panel the letter names.
    text : str
        The letter.
    x : float, default 0.012
        Horizontal position, figure fraction.
    pad : float, default 0.004
        Height of the letter's baseline above the axes' top, figure fraction.

    Returns
    -------
    None
        Adds the text to ``fig``.
    """
    fig.text(x, ax.get_position().y1 + pad, text, fontsize=9, fontweight="bold", ha="left", va="bottom")


def load_stitches(runs):
    """Read both runs' four stitched products.

    Parameters
    ----------
    runs : dict
        Run key (``"idl_port"``, ``"pynomic"``) to run folder.

    Returns
    -------
    dict
        (run key, product name) to (header dict, image of shape (ny, nx)), where ny = nx =
        660 for these runs.
    """
    return {(r, n): read_fits(os.path.join(d, n + ".fits")) for r, d in runs.items() for n in STITCHES}


def residual_ratios(imgs):
    """Compare the clean stitches' robust σ annulus by annulus.

    Parameters
    ----------
    imgs : dict
        Output of :func:`load_stitches`.

    Returns
    -------
    list of float
        For each of the 6 annuli, 1.4826 × the median absolute deviation of pyNOMIC's clean
        stitch over the IDL port's, finite pixels only.
    """
    data = imgs[("idl_port", "klip_stitched")][1]
    ny, nx = data.shape
    yy, xx = np.indices((ny, nx))
    rr = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0) * PIX
    out = []
    for i in range(6):
        m = (rr >= EDGES[i]) & (rr < EDGES[i + 1])
        s = []
        for r in RUNS:
            v = imgs[(r, "klip_stitched")][1][m]
            v = v[np.isfinite(v)]
            s.append(1.4826 * np.median(np.abs(v - np.median(v))))
        out.append(s[1] / s[0])
    return out


def draw_stitches(imgs):
    """Draw Figure 1: the clean and injected final stitches of both runs.

    Parameters
    ----------
    imgs : dict
        Output of :func:`load_stitches`.

    Returns
    -------
    matplotlib.figure.Figure
        Two rows of four panels at the text width: row a the images over the IDL port's
        clean radial robust σ (inferno, −2.5 to 6), row b the S/N maps (inferno, −3 to 8);
        circles of 0.36″ mark the injected sources.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    ny, nx = imgs[("idl_port", "klip_stitched")][1].shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    sig = radial_sigma(imgs[("idl_port", "klip_stitched")][1], cx, cy)
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("0.12")
    lim = 5.65
    ext = [(-0.5 - cx) * PIX, (nx - 0.5 - cx) * PIX, (-0.5 - cy) * PIX, (ny - 0.5 - cy) * PIX]
    panels = [(r, "%s: %s" % (TITLE[r], kind), "klip_stitched" + sfx, "klip_stitched_snr" + sfx, bool(sfx))
              for r in RUNS for kind, sfx in (("Clean", ""), ("Injected", "_inj"))]
    fig = plt.figure(figsize=(TEXT_W, 3.95))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.055], wspace=0.06, hspace=0.07,
                          left=0.077, right=0.918, bottom=0.115, top=0.93)
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(4)] for i in range(2)])
    ims = [None, None]
    for j, (run, title, f_img, f_snr, inj) in enumerate(panels):
        for i, (data, vmin, vmax) in enumerate(((imgs[(run, f_img)][1] / sig, -2.5, 6.0),
                                                (imgs[(run, f_snr)][1], -3.0, 8.0))):
            ax = axes[i, j]
            ims[i] = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=ext,
                               interpolation="nearest")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xticks([-4, -2, 0, 2, 4])
            ax.set_yticks([-4, -2, 0, 2, 4])
            if inj:
                rho, pa, _ = injected_sources(imgs[(run, "klip_stitched_inj")][0])
                for xs, ys in zip(-rho * np.sin(np.radians(pa)), rho * np.cos(np.radians(pa))):
                    ax.add_patch(Circle((xs, ys), 0.36, fill=False, lw=0.6, ec="#5fd3e6"))
            if i == 0:
                ax.set_title(title, pad=3, loc="center")
            if j == 0:
                ax.set_ylabel("Offset (arcsec)")
            else:
                ax.tick_params(labelleft=False)
            if i == 1:
                ax.set_xlabel("Offset (arcsec)")
            else:
                ax.tick_params(labelbottom=False)
    ax = axes[0, 0]
    x0, y0, L = 4.3, -4.9, 1.1
    for dx, dy, lab, ha, va, tx, ty in ((0, L, "N", "center", "bottom", x0, y0 + L + 0.15),
                                        (-L, 0, "E", "right", "center", x0 - L - 0.15, y0)):
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="white", mutation_scale=5))
        ax.text(tx, ty, lab, color="white", fontsize=7, ha=ha, va=va)
    cb0 = fig.colorbar(ims[0], cax=fig.add_subplot(gs[0, 4]))
    cb0.set_label("Image / Radial σ")
    cb0.set_ticks([-2, 0, 2, 4, 6])
    cb1 = fig.colorbar(ims[1], cax=fig.add_subplot(gs[1, 4]))
    cb1.set_label("S/N")
    cb1.set_ticks([-2, 0, 2, 4, 6, 8])
    letter(fig, axes[0, 0], "a", x=0.004)
    letter(fig, axes[1, 0], "b", x=0.004)
    return fig


def draw_curves(sep, c_idl, c_pyn):
    """Draw Figure 2: both final contrast curves and their ratio, at the column width.

    Parameters
    ----------
    sep : ndarray, shape (n,)
        Separations, arcsec, shared by both curves; n = 25 here.
    c_idl, c_pyn : ndarray, shape (n,)
        5σ contrast of the run on the IDL port's and on pyNOMIC's frames.

    Returns
    -------
    matplotlib.figure.Figure
        Panel a the two curves (log scale) with dotted annulus edges and the annulus numbers
        along the top; panel b the ratio pyNOMIC / IDL port (log scale).
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    col = colors()
    ratio = c_pyn / c_idl
    xlo, xhi = 0.25, 5.55
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COLUMN_W, 3.75), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.0, 1.0], hspace=0.08))
    fig.subplots_adjust(left=0.235, right=0.97, bottom=0.105, top=0.915)
    for ax in (ax1, ax2):
        for e in EDGES[1:-1]:
            ax.axvline(e, color="0.72", lw=0.7, ls=":", zorder=0)
    ax1.plot(sep, c_idl, "-o", color=col["idl_port"], ms=3, lw=1.2, label=LABEL["idl_port"], zorder=3)
    ax1.plot(sep, c_pyn, "--s", color=col["pynomic"], ms=3, lw=1.2, label=LABEL["pynomic"], zorder=2)
    ax1.set_yscale("log")
    ax1.set_ylim(2.2e-5, 4.0e-4)
    ax1.yaxis.set_major_locator(FixedLocator([3e-5, 1e-4, 3e-4]))
    ax1.yaxis.set_major_formatter(FixedFormatter(["3×10⁻⁵", "10⁻⁴", "3×10⁻⁴"]))
    ax1.yaxis.set_minor_locator(FixedLocator([4e-5, 5e-5, 6e-5, 7e-5, 8e-5, 9e-5, 2e-4]))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylabel("5σ Contrast")
    ax1.legend(loc="upper right", handlelength=2.4)
    centers = [(max(EDGES[i], xlo) + min(EDGES[i + 1], xhi)) / 2 for i in range(6)]
    top = ax1.secondary_xaxis("top")
    top.set_xticks(centers)
    top.set_xticklabels(["%d" % (i + 1) for i in range(6)])
    top.tick_params(length=0, labelsize=7, colors="0.35")
    top.set_xlabel("Annulus", fontsize=7, color="0.35", labelpad=2)
    ax2.plot(sep, ratio, "-D", color="0.2", ms=2.6, lw=1.0, zorder=3)
    ax2.axhline(1.0, color="0.45", lw=0.8, zorder=1)
    ax2.set_yscale("log")
    ax2.set_ylim(0.6, 2.6)
    ax2.yaxis.set_major_locator(FixedLocator([0.7, 1.0, 1.5, 2.0]))
    ax2.yaxis.set_major_formatter(FixedFormatter(["0.7", "1", "1.5", "2"]))
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_ylabel("pyNOMIC /\nIDL Port")
    ax2.set_xlabel("Separation (arcsec)")
    ax2.set_xlim(xlo, xhi)
    ax2.text(0.985, 0.94, "↑ IDL port deeper", transform=ax2.transAxes, ha="right", va="top", fontsize=7,
             color="0.35")
    ax2.text(0.985, 0.06, "↓ pyNOMIC deeper", transform=ax2.transAxes, ha="right", va="bottom", fontsize=7,
             color="0.35")
    fig.align_ylabels([ax1, ax2])
    letter(fig, ax1, "a")
    letter(fig, ax2, "b")
    return fig


def draw_run_time(ann):
    """Draw Figure 3: the search time and the median reduction time per annulus.

    Parameters
    ----------
    ann : dict
        Run key to its rows of ``*_annuli.csv`` (columns ``search_h``, ``median_reduce_s``,
        ``winner_bin``), annuli 1 to 6 in order.

    Returns
    -------
    matplotlib.figure.Figure
        Panel a the search hours as bars, the winner's temporal bin above each bar; panel b
        the median reduction time per trial (log scale).
    """
    import matplotlib.pyplot as plt
    col = colors()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COLUMN_W, 4.05), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.25, 1.0], hspace=0.12))
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.095, top=0.958)
    x = np.arange(1, 7)
    for r, dx, style in (("idl_port", -0.2, "-o"), ("pynomic", 0.2, "--s")):
        h = np.array([float(a["search_h"]) for a in ann[r]])
        a1.bar(x + dx, h, width=0.38, color=col[r], label=LABEL[r], zorder=2)
        for xi, hi, a in zip(x + dx, h, ann[r]):
            a1.text(xi, hi + 0.3, a["winner_bin"], ha="center", va="bottom", fontsize=7, color="0.25")
        a2.plot(x, [float(a["median_reduce_s"]) for a in ann[r]], style, color=col[r], ms=3.5, lw=1.1,
                label=LABEL[r])
    a1.set_ylabel("Search Time (h)")
    a1.set_ylim(0, 19.5)
    a1.text(0.03, 0.95, "Above each bar: the winner's\ntemporal bin", transform=a1.transAxes, ha="left",
            va="top", fontsize=7, color="0.35")
    a2.set_yscale("log")
    a2.set_ylim(0.5, 1000)
    a2.set_yticks([1, 10, 100])
    a2.set_yticklabels(["1", "10", "100"])
    a2.set_ylabel("Median Reduction\nTime per Trial (s)")
    a2.set_xticks(x)
    a2.set_xlabel("Annulus")
    a2.legend(loc="upper left", handlelength=2.2)
    fig.align_ylabels([a1, a2])
    letter(fig, a1, "a")
    letter(fig, a2, "b")
    return fig


def draw_chops_binning(trials):
    """Draw Figure 4: annulus 1's scores by the chops used and annulus 2's warm-up scores by bin.

    Parameters
    ----------
    trials : dict
        Run key to its rows of ``*_trials.csv`` (columns ``annulus``, ``phase``, ``score``,
        ``bin``, ``chops``).

    Returns
    -------
    matplotlib.figure.Figure
        Panel a box plots of annulus 1's scores in three groups by the chops used (boxes 25-75
        %, whiskers 5-95 %, triangles the best trial); panel b annulus 2's warm-up scores
        against temporal bin (log scale), with the medians in six bin classes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    col = colors()
    T = {}
    for r, rows in trials.items():
        T[r] = {"annulus": np.array([int(x["annulus"]) for x in rows]),
                "phase": np.array([x["phase"] for x in rows]),
                "score": np.array([float(x["score"]) for x in rows]),
                "bin": np.array([int(x["bin"]) if x["bin"] else -1 for x in rows]),
                "chops": np.array([x["chops"] for x in rows])}
    fig, (b1, b2) = plt.subplots(2, 1, figsize=(COLUMN_W, 4.7), gridspec_kw=dict(hspace=0.42))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.085, top=0.962)
    groups = [("A", "Chop A alone"), ("B", "Chop B alone"), ("AB", "Both chops")]
    for gi, (g, _) in enumerate(groups):
        for r, dx in (("idl_port", -0.19), ("pynomic", 0.19)):
            t = T[r]
            s = t["score"][(t["annulus"] == 1) & (t["chops"] == g)]
            b1.boxplot([s], positions=[gi + dx], widths=0.32, whis=(5, 95), showfliers=False, patch_artist=True,
                       medianprops=dict(color="black", lw=0.9),
                       boxprops=dict(facecolor=col[r], edgecolor="0.2", lw=0.5),
                       whiskerprops=dict(color="0.3", lw=0.5), capprops=dict(color="0.3", lw=0.5))
            b1.plot([gi + dx], [s.max()], marker="^", ms=3.5, color=col[r], mec="0.2", mew=0.5, zorder=3)
    b1.set_xticks(range(3))
    b1.set_xticklabels([g[1] for g in groups])
    b1.set_xlim(-0.6, 2.6)
    b1.set_ylabel("Trial Score (S/N)")
    b1.set_ylim(-0.8, 18)
    b1.legend(handles=[Patch(facecolor=col["idl_port"], edgecolor="0.2", lw=0.5, label=LABEL["idl_port"]),
                       Patch(facecolor=col["pynomic"], edgecolor="0.2", lw=0.5, label=LABEL["pynomic"]),
                       Line2D([], [], ls="none", marker="^", ms=3.5, color="0.6", mec="0.2", mew=0.5,
                              label="Best trial")], loc="upper left", handlelength=1.2)
    classes = [(1, 1), (2, 4), (5, 9), (10, 19), (20, 39), (40, 1000)]
    rng = np.random.default_rng(1)
    for r, mk in (("idl_port", "o"), ("pynomic", "s")):
        t = T[r]
        w = (t["annulus"] == 2) & (t["phase"] == "warmup")
        bx, sc = t["bin"][w].astype(float), t["score"][w]
        b2.scatter(bx * np.exp(rng.uniform(-0.08, 0.08, bx.size)), sc, s=3, color=col[r], alpha=0.35, lw=0, zorder=2)
        mx, my = [], []
        for lo, hi in classes:
            m = (bx >= lo) & (bx <= hi)
            if m.sum():
                mx.append(np.median(bx[m]))
                my.append(np.median(sc[m]))
        b2.plot(mx, my, "-" + mk, color=col[r], mec="0.15", mew=0.5, ms=4, lw=1.2, zorder=3,
                label=LABEL[r] + ", median")
    b2.set_xscale("log")
    b2.set_xticks([1, 2, 5, 10, 20, 50])
    b2.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    b2.set_xlim(0.8, 60)
    b2.set_ylim(-0.5, 13.5)
    b2.set_xlabel("Temporal Bin (frames averaged)")
    b2.set_ylabel("Trial Score (S/N)")
    b2.legend(loc="upper center", handlelength=1.8, ncol=2, columnspacing=1.0)
    fig.align_ylabels([b1, b2])
    letter(fig, b1, "a")
    letter(fig, b2, "b")
    return fig


def load_tables(data_dir):
    """Read both runs' trial and annulus tables.

    Parameters
    ----------
    data_dir : str
        Folder with the four CSV files of ``extract_trials.py``.

    Returns
    -------
    trials : dict
        Run key to its rows of ``*_trials.csv``.
    ann : dict
        Run key to its rows of ``*_annuli.csv``.
    """
    trials = {r: read_csv(os.path.join(data_dir, PREFIX[r] + "_trials.csv")) for r in RUNS}
    ann = {r: read_csv(os.path.join(data_dir, PREFIX[r] + "_annuli.csv")) for r in RUNS}
    return trials, ann


def main(argv=None):
    """Draw the four figures from the command line.

    Parameters
    ----------
    argv : list of str, optional
        IDL_PORT_RUN, PYNOMIC_RUN, DATA_DIR and OUT_DIR; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the four PDF files and prints the ratios they show.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        sys.exit(__doc__)
    runs = dict(zip(RUNS, argv[:2]))
    data, out = argv[2], argv[3]
    paths = [os.path.join(out, n) for n in NAMES]
    for p in paths:
        if os.path.exists(p):
            sys.exit("exists: " + p)
    plt = setup_style()
    imgs = load_stitches(runs)
    for i, q in enumerate(residual_ratios(imgs)):
        print("annulus %d: clean residual σ pyNOMIC / IDL port = %.2f" % (i + 1, q))
    c_idl, _ = read_final_curve(os.path.join(runs["idl_port"], "contrast_curve.txt"))
    c_pyn, _ = read_final_curve(os.path.join(runs["pynomic"], "contrast_curve.txt"))
    if c_idl.shape != c_pyn.shape or not np.array_equal(c_idl[:, 0], c_pyn[:, 0]):
        sys.exit("the two curves do not share their separations")
    trials, ann = load_tables(data)
    for fig, p in ((draw_stitches(imgs), paths[0]), (draw_curves(c_idl[:, 0], c_idl[:, 1], c_pyn[:, 1]), paths[1]),
                   (draw_run_time(ann), paths[2]), (draw_chops_binning(trials), paths[3])):
        fig.savefig(p)
        plt.close(fig)
    sep, ratio = c_idl[:, 0], c_pyn[:, 1] / c_idl[:, 1]
    print("median ratio pyNOMIC / IDL port: inside 1.5\" %.3f, beyond %.3f, all %.3f"
          % (np.median(ratio[sep < 1.5]), np.median(ratio[sep > 1.5]), np.median(ratio)))
    print("wrote", ", ".join(NAMES))


if __name__ == "__main__":
    main()
