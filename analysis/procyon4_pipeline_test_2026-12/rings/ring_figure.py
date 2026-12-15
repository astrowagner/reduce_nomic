"""Draw the ring test: the four swap-test reductions as run and with ``temp_mean``, and their azimuthal means.

Each image is stitched from ``ring_source_test.py``'s annulus images, every pixel from its own annulus
(as the swap test's "own" stitch), out to the outer edge of the last annulus reduced.  The top row shows
the swap test's four reductions as run, the middle row the same with the references' mean frame
subtracted before KLIP (``temp_mean``), both on one stretch, and the bottom row, under each column,
that reduction's azimuthal mean about the star in 1 px rings, as run and with ``temp_mean``.

Usage
-----
python3 ring_figure.py TEST_DIR OUT_DIR [--rmax PX]

Parameters
----------
TEST_DIR : str
    Output folder of ``ring_source_test.py``.
OUT_DIR : str
    New folder for the figure; it must not exist.
--rmax : float, default 195.53
    Outer radius shown, px.

Returns
-------
None
    Writes ``OUT_DIR/ring_test.png``, ``OUT_DIR/ring_profiles.txt`` (the stitched azimuthal means
    plotted, units of 1e-6 of the stellar peak) and ``OUT_DIR/command.txt``.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

#: The swap test's four reductions: frame set, winners and panel title.
PANELS = [("idl", "idl", "IDL Port Frames, IDL Port Winners"),
          ("idl", "pyn", "IDL Port Frames, pyNOMIC Winners"),
          ("pyn", "idl", "pyNOMIC Frames, IDL Port Winners"),
          ("pyn", "pyn", "pyNOMIC Frames, pyNOMIC Winners")]
#: Annulus edges of both runs, px.
EDGES = [0.0, 39.11, 83.80, 139.66, 195.53, 251.40, 307.26]
#: Plate scale, arcsec per px.
PXSCALE = 0.0179
#: Side of the images, px, and the star's position in them.
SIZE = 430
STAR = (SIZE - 1) / 2.0


def stitch(test_dir, frames, winners, variant, n_ann):
    """Stitch annuli 1 to n_ann of one reduction, each pixel from its own annulus.

    Parameters
    ----------
    test_dir : str
        Output folder of ``ring_source_test.py``.
    frames, winners : {"idl", "pyn"}
        The frame set and the run whose winners reduced it.
    variant : {"as_run", "temp_mean"}
        The reduction's variant.
    n_ann : int
        Number of annuli stitched, from the first.

    Returns
    -------
    img : ndarray, shape (SIZE, SIZE)
        The stitched image, NaN beyond the last annulus, units of the stellar peak.
    """
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot(xx - STAR, yy - STAR)
    img = np.full((SIZE, SIZE), np.nan)
    for k in range(1, n_ann + 1):
        a = np.asarray(fits.getdata(os.path.join(test_dir, "images",
                                                 f"{frames}_frames__{winners}_winners__a{k}__{variant}.fits")), float)
        m = (r >= EDGES[k - 1]) & (r < EDGES[k])
        img[m] = a[m]
    return img


def profile(img, r_max):
    """Return an image's azimuthal mean about the star in 1 px rings.

    Parameters
    ----------
    img : ndarray, shape (SIZE, SIZE)
        The image.
    r_max : float
        Outer edge of the last ring, px.

    Returns
    -------
    r_mid : ndarray, shape (m,)
        Middle radius of each of the m rings, px.
    prof : ndarray, shape (m,)
        Mean of the finite pixels of each ring, NaN where none.
    """
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot(xx - STAR, yy - STAR).ravel()
    edges = np.arange(0.0, r_max + 1.0, 1.0)
    idx = np.digitize(r, edges) - 1
    v = img.ravel()
    ok = np.isfinite(v) & (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[ok], weights=v[ok], minlength=len(edges) - 1)[:len(edges) - 1]
    c = np.bincount(idx[ok], minlength=len(edges) - 1)[:len(edges) - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (edges[:-1] + edges[1:]), np.where(c > 0, s / np.maximum(c, 1), np.nan)


def robust_sigma(a):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    a : ndarray
        The values.

    Returns
    -------
    sigma : float
        The robust standard deviation.
    """
    v = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def make_figure(test_dir, r_max=195.53, sizes=(10, 9, 8)):
    """Build the figure.

    Parameters
    ----------
    test_dir : str
        Output folder of ``ring_source_test.py``.
    r_max : float, default 195.53
        Outer radius shown, px; the annuli stitched are those whose outer edge it reaches.
    sizes : tuple of 3 floats, default (10, 9, 8)
        Font sizes of titles and axis labels, of legends and annotations, and of tick labels, pt.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of str
        The lines of ``ring_profiles.txt``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    plt.rcParams.update({"font.size": sizes[0], "axes.titlesize": sizes[0], "axes.labelsize": sizes[0],
                         "legend.fontsize": sizes[1], "xtick.labelsize": sizes[2], "ytick.labelsize": sizes[2],
                         "axes.titlelocation": "left"})
    n_ann = int(np.searchsorted(np.asarray(EDGES), r_max - 1e-6))
    imgs = {(f, w, v): stitch(test_dir, f, w, v, n_ann) for f, w, _ in PANELS for v in ("as_run", "temp_mean")}
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    r = np.hypot(xx - STAR, yy - STAR)
    first = imgs[(PANELS[0][0], PANELS[0][1], "as_run")]
    wv = robust_sigma(first[(r > 0.7 / PXSCALE) & (r < r_max)])
    norm = AsinhNorm(linear_width=wv, vmin=-5 * wv, vmax=20 * wv)
    ext = [(STAR + 0.5) * PXSCALE, -(SIZE - 0.5 - STAR) * PXSCALE, -(STAR + 0.5) * PXSCALE, (SIZE - 0.5 - STAR) * PXSCALE]
    lim = r_max * PXSCALE
    fig = plt.figure(figsize=(11.0, 9.2))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.06], height_ratios=[1, 1, 0.85],
                          wspace=0.08, hspace=0.32)
    table = ["# azimuthal mean about the star, 1 px rings, 1e-6 of the stellar peak; columns: r (px), then "
             + ", ".join(f"{f}/{w} {v}" for f, w, _ in PANELS for v in ("as_run", "temp_mean"))]
    profs = {}
    for j, (f, w, title) in enumerate(PANELS):
        for i, v in enumerate(("as_run", "temp_mean")):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(imgs[(f, w, v)], origin="lower", cmap="inferno", norm=norm, extent=ext,
                           interpolation="nearest")
            ax.set_xlim(lim, -lim)
            ax.set_ylim(-lim, lim)
            for e in EDGES[1:n_ann]:
                ax.add_patch(plt.Circle((0, 0), e * PXSCALE, fill=False, lw=0.4, ls=":", color="0.75"))
            if i == 0:
                ax.set_title(title.replace(", ", ",\n"), fontsize=sizes[1])
            if j == 0:
                ax.set_ylabel(("As Run" if v == "as_run" else "Reference Mean Subtracted\n(temp_mean)") + "\nDec Offset (arcsec)")
            else:
                ax.set_yticklabels([])
            ax.set_xlabel("RA Offset (arcsec)" if i == 1 else "")
            if i == 0:
                ax.set_xticklabels([])
            for s in ax.spines.values():
                s.set_visible(True)
            rr, p = profile(imgs[(f, w, v)], r_max)
            profs[(f, w, v)] = p
    cax = fig.add_subplot(gs[0:2, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Residual (Stellar Peak)")
    lo, hi = np.inf, -np.inf
    for j, (f, w, title) in enumerate(PANELS):
        ax = fig.add_subplot(gs[2, j])
        for v, ls, col, lab in (("as_run", "-", "#b0306a", "As run"), ("temp_mean", "-", "#2a788e", "Reference mean subtracted")):
            ax.plot(rr * PXSCALE, profs[(f, w, v)] * 1e6, ls, color=col, lw=1.2, label=lab)
            lo, hi = min(lo, np.nanmin(profs[(f, w, v)][rr > 3] * 1e6)), max(hi, np.nanmax(profs[(f, w, v)][rr > 3] * 1e6))
        for e in EDGES[1:n_ann]:
            ax.axvline(e * PXSCALE, color="0.6", lw=0.5, ls=":")
        ax.axhline(0, color="0.3", lw=0.6)
        ax.set_xlim(0, lim)
        ax.set_xlabel("Separation (arcsec)")
        if j == 0:
            ax.set_ylabel("Azimuthal Mean (10$^{-6}$ of Peak)")
        if j == 1:
            ax.legend(loc="lower right", frameon=False)
        for s in ax.spines.values():
            s.set_visible(True)
    pad = 0.08 * (hi - lo)
    for ax in fig.axes[-4:]:
        ax.set_ylim(lo - pad, hi + pad)
    for ax in fig.axes[-3:]:
        ax.set_yticklabels([])
    for k, rv in enumerate(rr):
        if rv > r_max:
            break
        table.append(f"{rv:6.1f} " + " ".join(f"{profs[(f, w, v)][k] * 1e6:8.3f}" for f, w, _ in PANELS
                                              for v in ("as_run", "temp_mean")))
    return fig, table


def main(argv):
    """Draw and save the figure; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("test_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--rmax", type=float, default=195.53)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        sys.exit(f"{a.out_dir} exists")
    os.makedirs(a.out_dir)
    fig, table = make_figure(a.test_dir, a.rmax)
    fig.savefig(os.path.join(a.out_dir, "ring_test.png"), dpi=130, bbox_inches="tight")
    with open(os.path.join(a.out_dir, "ring_profiles.txt"), "w") as f:
        f.write("\n".join(table) + "\n")
    with open(os.path.join(a.out_dir, "command.txt"), "w") as f:
        f.write("python3 ring_figure.py " + " ".join(argv) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
