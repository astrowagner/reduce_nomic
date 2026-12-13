"""Draw Figures 1, 3 and 4 of version 2 of the Procyon_4 pipeline-test report.

- Figure 1: both runs' final stitches, clean and with the validation sources
  injected, as images scaled by one radial profile (row a) and as klip-tpe's S/N
  maps (row b).
- Figure 3: the search time and the median reduction time per annulus.
- Figure 4: annulus 1's trial scores by the chops used, and annulus 2's warm-up
  scores by temporal bin.

Figure 2 comes from ``plot_final_curves.py``.

Usage
-----
python3 plot_report_v2_figures.py OURS_RUN PYNOMIC_RUN DATA_DIR OUT_DIR

Parameters
----------
OURS_RUN : str
    Run folder on the reduce_nomic frames, holding ``klip_stitched.fits``,
    ``klip_stitched_inj.fits``, ``klip_stitched_snr.fits`` and
    ``klip_stitched_snr_inj.fits``.
PYNOMIC_RUN : str
    The same for the run on pyNOMIC's frames.
DATA_DIR : str
    Folder with ``ours_trials.csv``, ``ours_annuli.csv``, ``pynomic_trials.csv``
    and ``pynomic_annuli.csv`` from ``extract_trials.py``.
OUT_DIR : str
    Folder for the three PNG files; none of them may exist.

Returns
-------
None
    Writes ``procyon4_final_stitches.png`` (300 dpi), ``procyon4_run_time.png`` and
    ``procyon4_chops_and_binning.png`` (400 dpi) to OUT_DIR, and prints the clean
    stitches' residual ratio by annulus.

Notes
-----
The report's figures were drawn by the same code in recorded analysis cells, with
the figure-style skill's helpers; this script reproduces them with plain
matplotlib. Images are north up, east left: the S/N at the injected sources'
header positions is 12.4 and 15.1 (median) in the two runs' injected maps under
that convention, against 0.7 and 1.0 in the clean maps.
"""
import csv
import os
import sys

import numpy as np

#: Pixel scale, arcsec per pixel.
PIX = 0.0179
#: Annulus edges, arcsec.
EDGES = (0.0, 0.70, 1.50, 2.50, 3.50, 4.50, 5.50)
#: Run labels and colors (viridis at 0.12 and 0.68), shared with ``plot_final_curves.py``.
LABEL = {"ours": "Ours (reduce_nomic frames)", "pynomic": "pyNOMIC frames"}
STITCHES = ("klip_stitched", "klip_stitched_inj", "klip_stitched_snr", "klip_stitched_snr_inj")


def read_fits(path):
    """Read a 2-D float32 FITS primary image without astropy.

    Parameters
    ----------
    path : str
        A FITS file whose primary header has BITPIX = -32 and NAXIS = 2.

    Returns
    -------
    kv : dict
        Header keyword to value string, quotes and comments stripped.
    data : ndarray, shape (ny, nx)
        The image as float64, with ny = NAXIS2 and nx = NAXIS1.
    """
    with open(path, "rb") as f:
        raw = f.read()
    cards, off, end = [], 0, False
    while not end:
        blk = raw[off:off + 2880]
        off += 2880
        if not blk:
            raise ValueError("no END card in " + path)
        for i in range(0, 2880, 80):
            c = blk[i:i + 80].decode("ascii", "replace")
            if c.startswith("END") and not c[3:].strip():
                end = True
                break
            cards.append(c)
    kv = {c[:8].strip(): c[10:].split("/")[0].strip().strip("'").strip() for c in cards if c[8:10] == "= "}
    if int(kv["BITPIX"]) != -32 or int(kv["NAXIS"]) != 2:
        raise ValueError("not a 2-D float32 image: " + path)
    n1, n2 = int(kv["NAXIS1"]), int(kv["NAXIS2"])
    return kv, np.frombuffer(raw[off:off + 4 * n1 * n2], dtype=">f4").reshape(n2, n1).astype(float)


def injected_sources(kv):
    """Read the injected sources from an injected stitch's header.

    Parameters
    ----------
    kv : dict
        Header from :func:`read_fits` with ``INJNSRC`` and ``INJRHOi``, ``INJPAi``,
        ``INJCONi`` for i = 1 ... INJNSRC.

    Returns
    -------
    rho : ndarray, shape (n,)
        Separations, arcsec, for the n = INJNSRC sources.
    pa : ndarray, shape (n,)
        Position angles, deg east of north.
    contrast : ndarray, shape (n,)
        Injected contrasts.
    """
    n = int(kv["INJNSRC"])
    get = lambda key: np.array([float(kv["%s%d" % (key, i)]) for i in range(1, n + 1)])  # noqa: E731
    return get("INJRHO"), get("INJPA"), get("INJCON")


def radial_sigma(img, cx, cy, half=1.5, smooth=7, min_n=30):
    """Map an image's robust σ in rings around a center.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image, NaN outside the data.
    cx, cy : float
        Center, pixels counted from 0.
    half : float, default 1.5
        Half width of each ring, pixels.
    smooth : int, default 7
        Width of the running median over the profile, pixels.
    min_n : int, default 30
        Fewest finite pixels a ring needs; rings with fewer are interpolated.

    Returns
    -------
    ndarray, shape (ny, nx)
        The smoothed profile of 1.4826 × the median absolute deviation, at each
        pixel's radius.
    """
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - cx, yy - cy)
    rmax = int(np.ceil(r.max()))
    prof = np.full(rmax + 1, np.nan)
    for k in range(rmax + 1):
        v = img[(r >= k - half) & (r < k + half)]
        v = v[np.isfinite(v)]
        if v.size >= min_n:
            prof[k] = 1.4826 * np.median(np.abs(v - np.median(v)))
    ok = np.isfinite(prof)
    prof = np.interp(np.arange(rmax + 1), np.flatnonzero(ok), prof[ok])
    sm = np.array([np.median(prof[max(0, k - smooth // 2):k + smooth // 2 + 1]) for k in range(rmax + 1)])
    return np.interp(r, np.arange(rmax + 1), sm)


def read_csv(path):
    """Read a CSV file into a list of dicts.

    Parameters
    ----------
    path : str
        CSV file with a header row.

    Returns
    -------
    list of dict
        One dict per row, values as strings.
    """
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def setup_style():
    """Set matplotlib for the report's figures and return pyplot.

    Returns
    -------
    module
        ``matplotlib.pyplot``, with the Agg backend, font sizes 9 / 8 / 7, outward
        ticks, frameless legends and Type 42 fonts.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 8.5, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def letter(ax, text, dx, dy=1.02):
    """Write a bold panel letter outside an axes' top-left corner.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The panel.
    text : str
        The letter.
    dx, dy : float
        Position in axes fractions; ``dy`` defaults to 1.02.

    Returns
    -------
    None
        Adds the text to ``ax``.
    """
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="left", va="bottom")


def fig_stitches(runs, out_png):
    """Draw Figure 1: the clean and injected final stitches of both runs.

    Parameters
    ----------
    runs : dict
        ``"ours"`` and ``"pynomic"`` to their run folders.
    out_png : str
        PNG to write at 300 dpi; it must not exist.

    Returns
    -------
    None
        Writes ``out_png`` and prints the clean stitches' robust σ ratio
        pyNOMIC / ours by annulus.
    """
    from matplotlib.patches import Circle
    plt = setup_style()
    imgs = {(r, n): read_fits(os.path.join(d, n + ".fits")) for r, d in runs.items() for n in STITCHES}
    ny, nx = imgs[("ours", "klip_stitched")][1].shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    sig = radial_sigma(imgs[("ours", "klip_stitched")][1], cx, cy)
    yy, xx = np.indices((ny, nx))
    rr = np.hypot(xx - cx, yy - cy) * PIX
    for i in range(6):
        m = (rr >= EDGES[i]) & (rr < EDGES[i + 1])
        s = []
        for r in ("ours", "pynomic"):
            v = imgs[(r, "klip_stitched")][1][m]
            v = v[np.isfinite(v)]
            s.append(1.4826 * np.median(np.abs(v - np.median(v))))
        print("annulus %d: clean residual σ pyNOMIC / ours = %.2f" % (i + 1, s[1] / s[0]))
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("0.12")
    lim = 5.65
    ext = [(-0.5 - cx) * PIX, (nx - 0.5 - cx) * PIX, (-0.5 - cy) * PIX, (ny - 0.5 - cy) * PIX]
    panels = [("ours", "Ours: Clean", "klip_stitched", "klip_stitched_snr", False),
              ("ours", "Ours: Injected", "klip_stitched_inj", "klip_stitched_snr_inj", True),
              ("pynomic", "pyNOMIC: Clean", "klip_stitched", "klip_stitched_snr", False),
              ("pynomic", "pyNOMIC: Injected", "klip_stitched_inj", "klip_stitched_snr_inj", True)]
    fig = plt.figure(figsize=(6.5, 3.62))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.06, hspace=0.08,
                          left=0.08, right=0.925, bottom=0.115, top=0.92)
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
                ax.set_title(title, fontsize=8, pad=3)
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
    cb0.set_label("Image / Radial σ", fontsize=8)
    cb0.set_ticks([-2, 0, 2, 4, 6])
    cb1 = fig.colorbar(ims[1], cax=fig.add_subplot(gs[1, 4]))
    cb1.set_label("S/N", fontsize=8)
    cb1.set_ticks([-2, 0, 2, 4, 6, 8])
    letter(axes[0, 0], "a", -0.42)
    letter(axes[1, 0], "b", -0.42)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def fig_run_time(ann, out_png):
    """Draw Figure 3: the search time and the median reduction time per annulus.

    Parameters
    ----------
    ann : dict
        ``"ours"`` and ``"pynomic"`` to their rows of ``*_annuli.csv``.
    out_png : str
        PNG to write at 400 dpi; it must not exist.

    Returns
    -------
    None
        Writes ``out_png``.
    """
    plt = setup_style()
    col = {"ours": plt.cm.viridis(0.12), "pynomic": plt.cm.viridis(0.68)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.55), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.32))
    x = np.arange(1, 7)
    for r, dx in (("ours", -0.2), ("pynomic", 0.2)):
        h = np.array([float(a["search_h"]) for a in ann[r]])
        a1.bar(x + dx, h, width=0.38, color=col[r], label=LABEL[r], zorder=2)
        for xi, hi, a in zip(x + dx, h, ann[r]):
            a1.text(xi, hi + 0.25, a["winner_bin"], ha="center", va="bottom", fontsize=6.5, color="0.25")
        a2.plot(x, [float(a["median_reduce_s"]) for a in ann[r]], "-o" if r == "ours" else "--s", color=col[r],
                ms=4, lw=1.3, label=LABEL[r])
    for ax in (a1, a2):
        ax.set_xticks(x)
        ax.set_xlabel("Annulus")
    a1.set_ylabel("Search Time (h)")
    a1.set_ylim(0, 19.5)
    a1.set_title("Our Bin-1 Annuli Took Most of the Time", loc="left")
    a1.text(0.03, 0.95, "Above each bar: the search\nwinner's temporal bin", transform=a1.transAxes, ha="left",
            va="top", fontsize=6.5, color="0.35")
    a2.set_yscale("log")
    a2.set_ylim(0.5, 1000)
    a2.set_yticks([1, 10, 100])
    a2.set_yticklabels(["1", "10", "100"])
    a2.set_ylabel("Median Reduction Time (s)")
    a2.set_title("Our Annuli 2 and 5: 15 and 177 s a Trial", loc="left")
    a2.legend(loc="upper left", fontsize=6.5, handlelength=2.0)
    letter(a1, "a", -0.16)
    letter(a2, "b", -0.22)
    fig.savefig(out_png, dpi=400)
    plt.close(fig)


def fig_chops_binning(trials, out_png):
    """Draw Figure 4: annulus 1's scores by chops used and annulus 2's warm-up scores by bin.

    Parameters
    ----------
    trials : dict
        ``"ours"`` and ``"pynomic"`` to their rows of ``*_trials.csv``.
    out_png : str
        PNG to write at 400 dpi; it must not exist.

    Returns
    -------
    None
        Writes ``out_png``.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt = setup_style()
    col = {"ours": plt.cm.viridis(0.12), "pynomic": plt.cm.viridis(0.68)}
    T = {}
    for r, rows in trials.items():
        T[r] = {"annulus": np.array([int(x["annulus"]) for x in rows]),
                "phase": np.array([x["phase"] for x in rows]),
                "score": np.array([float(x["score"]) for x in rows]),
                "bin": np.array([int(x["bin"]) if x["bin"] else -1 for x in rows]),
                "chops": np.array([x["chops"] for x in rows])}
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.5, 2.95), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.3))
    groups = [("A", "Chop A\nalone"), ("B", "Chop B\nalone"), ("AB", "Both\nchops")]
    for gi, (g, _) in enumerate(groups):
        for r, dx in (("ours", -0.19), ("pynomic", 0.19)):
            t = T[r]
            s = t["score"][(t["annulus"] == 1) & (t["chops"] == g)]
            b1.boxplot([s], positions=[gi + dx], widths=0.32, whis=(5, 95), showfliers=False, patch_artist=True,
                       medianprops=dict(color="black", lw=1.0),
                       boxprops=dict(facecolor=col[r], edgecolor="0.2", lw=0.6),
                       whiskerprops=dict(color="0.3", lw=0.6), capprops=dict(color="0.3", lw=0.6))
            b1.plot([gi + dx], [s.max()], marker="^", ms=4, color=col[r], mec="0.2", mew=0.5, zorder=3)
    b1.set_xticks(range(3))
    b1.set_xticklabels([g[1] for g in groups])
    b1.set_xlim(-0.6, 2.6)
    b1.set_ylabel("Trial Score (S/N)")
    b1.set_ylim(-0.8, 18)
    b1.set_title("Annulus 1: Our Chop A Alone\nScores Near Zero", loc="left")
    b1.legend(handles=[Patch(facecolor=col["ours"], edgecolor="0.2", lw=0.6, label="Ours"),
                       Patch(facecolor=col["pynomic"], edgecolor="0.2", lw=0.6, label="pyNOMIC"),
                       Line2D([], [], ls="none", marker="^", ms=4, color="0.6", mec="0.2", mew=0.5,
                              label="Best trial")], loc="upper left", handlelength=1.2)
    classes = [(1, 1), (2, 4), (5, 9), (10, 19), (20, 39), (40, 1000)]
    rng = np.random.default_rng(1)
    for r, mk in (("ours", "o"), ("pynomic", "s")):
        t = T[r]
        w = (t["annulus"] == 2) & (t["phase"] == "warmup")
        bx, sc = t["bin"][w].astype(float), t["score"][w]
        b2.scatter(bx * np.exp(rng.uniform(-0.08, 0.08, bx.size)), sc, s=5, color=col[r], alpha=0.35, lw=0, zorder=2)
        mx, my = [], []
        for lo, hi in classes:
            m = (bx >= lo) & (bx <= hi)
            if m.sum():
                mx.append(np.median(bx[m]))
                my.append(np.median(sc[m]))
        b2.plot(mx, my, "-" + mk, color=col[r], mec="0.15", mew=0.6, ms=5, lw=1.4, zorder=3,
                label=("Ours" if r == "ours" else "pyNOMIC") + ", median")
    b2.set_xscale("log")
    b2.set_xticks([1, 2, 5, 10, 20, 50])
    b2.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    b2.set_xlim(0.8, 60)
    b2.set_ylim(-0.5, 13.5)
    b2.set_xlabel("Temporal Bin (frames averaged)")
    b2.set_ylabel("Trial Score (S/N)")
    b2.set_title("Annulus 2: Unbinned pyNOMIC Frames\nScore Low", loc="left")
    b2.legend(loc="upper center", handlelength=1.8, ncol=2, columnspacing=1.0)
    letter(b1, "a", -0.2)
    letter(b2, "b", -0.17)
    fig.savefig(out_png, dpi=400)
    plt.close(fig)


def main(argv=None):
    """Draw the three figures from the command line.

    Parameters
    ----------
    argv : list of str, optional
        OURS_RUN, PYNOMIC_RUN, DATA_DIR and OUT_DIR; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the three PNG files.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        sys.exit(__doc__)
    ours, pyn, data, out = argv
    names = ("procyon4_final_stitches.png", "procyon4_run_time.png", "procyon4_chops_and_binning.png")
    for n in names:
        if os.path.exists(os.path.join(out, n)):
            sys.exit("exists: " + os.path.join(out, n))
    fig_stitches({"ours": ours, "pynomic": pyn}, os.path.join(out, names[0]))
    fig_run_time({r: read_csv(os.path.join(data, r + "_annuli.csv")) for r in ("ours", "pynomic")},
                 os.path.join(out, names[1]))
    fig_chops_binning({r: read_csv(os.path.join(data, r + "_trials.csv")) for r in ("ours", "pynomic")},
                      os.path.join(out, names[2]))
    print("wrote", ", ".join(names))


if __name__ == "__main__":
    main()
