"""Draw final images side by side, each scaled to its own pixel scatter, to see the rings at 1.5-2.5".

A quick look: each image is shown over the cut, raw and smoothed by a FWHM Gaussian, with a symmetric
stretch of plus or minus ``k`` times its robust standard deviation over 1.5-2.5", and circles at 1.5" and
2.5".  The colormap is Viridis.

Usage
-----
python quicklook_rings.py OUT_PNG LABEL=IMAGE [LABEL=IMAGE ...] [--k 3] [--fwhm 15.65]

Parameters
----------
OUT_PNG : str
    New PNG file; it must not exist.
LABEL=IMAGE : str
    A panel title and the path of a final image (FITS, the star at ((nx-1)/2, (ny-1)/2)).
--k : float, default 3
    Half-width of the stretch, in robust standard deviations.
--fwhm : float, default 15.65
    FWHM of the smoothing Gaussian, px.

Returns
-------
None
    Writes OUT_PNG: two rows (raw, smoothed) of one panel per image.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import mirror_rings as mr  # noqa: E402

#: 1.5" and 2.5" in px.
R_IN, R_OUT = 83.80, 139.66


def smooth_finite(img, fwhm):
    """Smooth an image with a Gaussian, ignoring non-finite pixels.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image.
    fwhm : float
        FWHM of the Gaussian, px.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        The smoothed image, NaN where the input is not finite.
    """
    a = np.asarray(img, float)
    ok = np.isfinite(a)
    s = fwhm / 2.3548
    num = ndimage.gaussian_filter(np.where(ok, a, 0.0), s)
    den = ndimage.gaussian_filter(ok.astype(float), s)
    out = num / np.where(den > 0, den, np.nan)
    out[~ok] = np.nan
    return out


def main(argv=None):
    """Draw the panels; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes OUT_PNG.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_png")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--fwhm", type=float, default=15.65)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_png):
        ap.error(f"{a.out_png} exists")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(a.images)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.0), squeeze=False)
    for j, item in enumerate(a.images):
        lab, path = item.split("=", 1)
        img = np.asarray(fits.getdata(path), float)
        ny, nx = img.shape
        c = ((nx - 1) / 2.0, (ny - 1) / 2.0)
        for i, (im, tag) in enumerate(((img, "Raw"), (smooth_finite(img, a.fwhm), "Smoothed"))):
            _, sd = mr.ring_measures(im, R_IN, R_OUT)
            ax = axes[i, j]
            ax.imshow(im, origin="lower", cmap="viridis", vmin=-a.k * sd, vmax=a.k * sd)
            for r in (R_IN, R_OUT):
                ax.add_patch(plt.Circle(c, r, fill=False, color="w", lw=0.6, ls="--"))
            ax.set_title(f"{lab}\n{tag}, ±{a.k:g} SD = {a.k * sd:.1e}", fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
    fig.tight_layout()
    fig.savefig(a.out_png, dpi=150)


if __name__ == "__main__":
    main()
