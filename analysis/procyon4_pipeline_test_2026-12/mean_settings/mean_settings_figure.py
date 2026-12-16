"""Draw the mean-setting test's results: each setting's S/N and ring rms, by annulus, for each swap case.

Two rows of four panels, one column per frame set and winners.  Top: the median S/N of each annulus'
injected sources under each setting over their median under ``none``.  Bottom: the clean annulus image's
ring rms (the rms of its azimuthal mean), log scale.  ``temp_spat`` gives the same images as
``spat_temp`` (``checks.txt``) and is drawn under it with a smaller marker.

Usage
-----
python3 mean_settings_figure.py SUMMARY_TXT OUT_PNG

Parameters
----------
SUMMARY_TXT : str
    ``mean_settings_test.py``'s ``summary.txt``.
OUT_PNG : str
    New PNG file for the figure; it must not exist.

Returns
-------
None
    Writes OUT_PNG (7.2 in wide, 400 dpi) and prints the cases and annuli drawn.
"""
import os
import sys

import numpy as np

#: The cases, in the figure's column order, with their panel titles.
CASES = [("idl_frames__idl_winners", "IDL Port Frames, IDL Port Winners"),
         ("idl_frames__pyn_winners", "IDL Port Frames, pyNOMIC Winners"),
         ("pyn_frames__idl_winners", "pyNOMIC Frames, IDL Port Winners"),
         ("pyn_frames__pyn_winners", "pyNOMIC Frames, pyNOMIC Winners")]
#: Each setting's legend label, color (a Viridis fraction, or a color for none and for e9123c2's code, whose
#: both-flags centering is a bug), marker, marker size and fill.
STYLE = {"none": ("None (As Run)", "0.25", "o", 5.0, True),
         "spat": ("Spatial", 0.15, "s", 4.5, True),
         "temp": ("Temporal", 0.45, "D", 4.5, True),
         "spat_temp": ("Both, Either Order", 0.75, "^", 6.0, True),
         "temp_spat": (None, 0.75, "^", 2.5, True),
         "both_e9123c2": ("Both, e9123c2 Code", "#c4352b", "v", 5.0, False)}


def read_summary(path):
    """Read ``summary.txt`` into a dict.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    rows : dict of tuple to dict
        Keyed by ``(case, annulus, setting)``: ``snr`` (median S/N), ``ratio`` (median ratio to
        ``none``), ``ring`` (ring rms) and ``rsd`` (robust standard deviation).
    """
    rows = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            rows[(p[0], int(p[1]), p[2])] = {"snr": float(p[3]), "ratio": float(p[4]), "ring": float(p[5]),
                                            "rsd": float(p[6])}
    return rows


def main(argv):
    """Draw the figure; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the figure.
    """
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    summary, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    set_style()
    fig = draw(read_summary(summary))
    fig.savefig(out)
    plt.close(fig)


def set_style():
    """Set the figure's text sizes, ticks, legend frame and saving.

    Returns
    -------
    None
        Updates ``matplotlib.pyplot.rcParams``.
    """
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.direction": "out",
                         "ytick.direction": "out", "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def draw(rows):
    """Draw the figure.

    Parameters
    ----------
    rows : dict of tuple to dict
        ``read_summary``'s output.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, 7.2 x 3.9 in.
    """
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True)
    for j, (case, title) in enumerate(CASES):
        ann = sorted({a for (c, a, _) in rows if c == case})
        for v, (label, cfrac, mk, ms_, filled) in STYLE.items():
            pts = [(a, rows[(case, a, v)]) for a in ann if (case, a, v) in rows]
            if not pts:
                continue
            x = np.array([a for a, _ in pts], float)
            color = cfrac if isinstance(cfrac, str) else cmap(cfrac)
            kw = dict(marker=mk, ms=ms_, color=color, mfc=color if filled else "white", mec=color, lw=0.8,
                      zorder=3 if v == "temp_spat" else 2)
            axs[0, j].plot(x, [r["ratio"] for _, r in pts], label=label if j == 0 else None, **kw)
            axs[1, j].plot(x, [r["ring"] * 1e6 for _, r in pts], **kw)
        print(f"{case}: annuli {ann}")
        axs[0, j].axhline(1.0, color="0.6", lw=0.6, zorder=1)
        axs[0, j].set_title(title.replace(", ", ",\n"), fontsize=8)
        axs[1, j].set_yscale("log")
        axs[1, j].set_xlabel("Annulus")
        axs[1, j].set_xticks([1, 2, 3, 4])
        for ax in axs[:, j]:
            ax.margins(y=0.08)
            ax.set_xlim(0.5, 4.5)
            for s in ax.spines.values():
                s.set_visible(True)
    ylo = min(ax.get_ylim()[0] for ax in axs[0])
    yhi = max(ax.get_ylim()[1] for ax in axs[0])
    rlo = min(ax.get_ylim()[0] for ax in axs[1])
    rhi = max(ax.get_ylim()[1] for ax in axs[1])
    for ax in axs[0]:
        ax.set_ylim(ylo, yhi)
    for ax in axs[1]:
        ax.set_ylim(rlo, rhi)
    for ax in list(axs[0, 1:]) + list(axs[1, 1:]):
        ax.tick_params(labelleft=False)
    axs[0, 0].set_ylabel("Median S/N Over\nS/N As Run")
    axs[1, 0].set_ylabel("Ring RMS\n(1e-6 of Peak)")
    fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.2, wspace=0.08, hspace=0.12)
    return fig


if __name__ == "__main__":
    main(sys.argv[1:])
