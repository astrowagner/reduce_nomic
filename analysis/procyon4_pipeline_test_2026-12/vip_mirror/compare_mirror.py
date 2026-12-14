"""Compare KLIP-TPE's and VIP's images of the mirror test, frame set by frame set, and draw them side by side.

Usage
-----
python3 compare_mirror.py --set NAME KLIP_TPE_FITS VIP_FITS KLIP_TPE_NO_SHORT_BIN_FITS [--set ...] --out OUT_DIR

Parameters
----------
--set NAME KLIP_TPE_FITS VIP_FITS KLIP_TPE_NO_SHORT_BIN_FITS : str
    A frame set: a short name (underscores print as spaces), KLIP-TPE's image (``klip_tpe_mirror.py``),
    VIP's (``vip_check.py``) and KLIP-TPE's without the short last bin, all shape (ny, nx), NaN outside
    the annuli.  Repeat per set; each set is a row of the figure.
--out OUT_DIR : str
    New folder for the outputs; it must not exist.

Returns
-------
None
    Writes to OUT_DIR: ``mirror_comparison.png`` (rows: sets; columns: KLIP-TPE, VIP, KLIP-TPE minus
    VIP, KLIP-TPE without the short bin; every panel divided by the radial robust sigma of its row's
    KLIP-TPE image without the short bin, one color scale) and ``mirror_comparison.txt`` (per set and
    annulus: KLIP-TPE's and VIP's robust sigmas, the rms of their difference over the rms of
    KLIP-TPE's image, their correlation and largest difference, and the large-scale sigma (after a
    25 px boxcar) of KLIP-TPE's image with and without the short bin, over the annulus less 2 px at
    each edge, where rotating a zone's edge mixes in what lies outside it).  Prints the statistics.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_setup as ms  # noqa: E402

#: Pixels left out at each annulus edge in the statistics.
EDGE_PX = 2.0


def robust_sigma(v):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    v : ndarray
        The values.

    Returns
    -------
    sigma : float
        The robust standard deviation.
    """
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def radial_sigma(img, step=2.0):
    """Return a map of the robust sigma in rings about (nx/2, ny/2).

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image.
    step : float, default 2.0
        Ring width, px.

    Returns
    -------
    sig : ndarray, shape (ny, nx)
        Each pixel's ring's robust sigma, NaN where the ring has no finite pixel.
    """
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ring = (np.hypot(xx - nx / 2.0, yy - ny / 2.0) / step).astype(int)
    sig = np.full(img.shape, np.nan)
    for i in np.unique(ring[np.isfinite(img)]):
        m = ring == i
        sig[m] = robust_sigma(img[m])
    return sig


def large_scale_sigma(img, inner, outer, w=25):
    """Return the standard deviation of an annulus' w px boxcar average, its large-scale structure.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN outside the annuli.
    inner, outer : float
        The annulus' radii about (nx/2, ny/2), px; the boxcar averages only its finite pixels.
    w : int, default 25
        Boxcar width, px.

    Returns
    -------
    sigma : float
        Over the annulus less 2 px at each edge.
    """
    from numpy.lib.stride_tricks import sliding_window_view as sw
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - nx / 2.0, yy - ny / 2.0)
    z = np.where((r >= inner) & (r < outer), img, np.nan)
    p = w // 2
    num = sw(np.pad(np.nan_to_num(z), p), (w, w)).sum(axis=(2, 3))
    den = sw(np.pad(np.isfinite(z).astype(float), p), (w, w)).sum(axis=(2, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(den > 0, num / den, np.nan)
    m = (r >= inner + EDGE_PX) & (r < outer - EDGE_PX) & np.isfinite(z)
    return float(np.nanstd(avg[m]))


def main(argv=None):
    """Compare and draw; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the outputs listed in the module docstring.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", nargs=4, action="append", required=True,
                    metavar=("NAME", "KLIP_TPE", "VIP", "KLIP_TPE_NO_SHORT_BIN"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    os.makedirs(a.out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = ["# per set and annulus (2 px left out at each edge): robust sigma of KLIP-TPE's and VIP's images, "
             "rms of KLIP-TPE minus VIP over rms of KLIP-TPE's image, correlation, largest |difference|, and the "
             "large-scale sigma (25 px boxcar) of KLIP-TPE's image with and without the short last bin"]
    rows = []
    for name, kpath, vpath, npath in a.set:
        k = np.asarray(fits.getdata(kpath), float)
        v = np.asarray(fits.getdata(vpath), float)
        n = np.asarray(fits.getdata(npath), float)
        ny, nx = k.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        r = np.hypot(xx - nx / 2.0, yy - ny / 2.0)
        for ann, inner, outer, _, _ in ms.ANNULI:
            m = (r >= inner + EDGE_PX) & (r < outer - EDGE_PX) & np.isfinite(k) & np.isfinite(v)
            d = k[m] - v[m]
            lines.append(f"{name:10s} {ann} ({inner:.0f}-{outer:.0f} px)  sigma KLIP-TPE {robust_sigma(k[m]):.3e}  "
                         f"VIP {robust_sigma(v[m]):.3e}  rms diff/rms {np.sqrt(np.mean(d ** 2)) / np.sqrt(np.mean(k[m] ** 2)):.3f}  "
                         f"corr {np.corrcoef(k[m], v[m])[0, 1]:.4f}  max|diff| {np.abs(d).max():.2e}  "
                         f"large-scale {large_scale_sigma(k, inner, outer):.2e} (no short bin "
                         f"{large_scale_sigma(n, inner, outer):.2e})  ({m.sum()} px)")
        rows.append((name, k, v, n, radial_sigma(n)))
    open(os.path.join(a.out, "mirror_comparison.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    ext = 150 * ms.PXSCALE
    fig, axes = plt.subplots(len(rows), 4, figsize=(14.0, 3.5 * len(rows) + 0.4), squeeze=False)
    for i, (name, k, v, n, sig) in enumerate(rows):
        label = name.replace("_", " ")
        panels = ((k, "KLIP-TPE"), (v, "VIP"), (k - v, "KLIP-TPE Minus VIP"), (n, "KLIP-TPE, No Short Last Bin"))
        for j, (img, what) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(img / sig, origin="lower", cmap="inferno", vmin=-3, vmax=6,
                           extent=[-ext, ext, -ext, ext], interpolation="nearest")
            ax.set_title(f"{label} Frames\n{what}", fontsize=10)
            ax.set_xlabel("Offset (arcsec)")
            if j == 0:
                ax.set_ylabel("Offset (arcsec)")
            for side in ax.spines.values():
                side.set_visible(True)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Image / Radial Robust Sigma Without the Short Bin")
    fig.savefig(os.path.join(a.out, "mirror_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
