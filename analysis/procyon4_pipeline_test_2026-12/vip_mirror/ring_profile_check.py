"""Split the ring rms of final images into a smooth radial trend and true rings.

The ring rms (``mirror_rings.ring_measures``) counts every departure of the azimuthal mean from zero, so a
smooth offset or slope across the annulus counts as much as rings.  This measures, over the same annulus,
the azimuthal mean's level, the rms left after a straight line in radius is fit and removed, and the rms of
its structure finer than a running mean, so ring-like structure can be told from a trend.

Usage
-----
python ring_profile_check.py OUT_CSV LABEL=IMAGE [LABEL=IMAGE ...] [--r-in 83.80] [--r-out 139.66]
    [--smooth 15]

Parameters
----------
OUT_CSV : str
    New CSV file for the azimuthal-mean profiles, one column per image; it must not exist.
LABEL=IMAGE : str
    A label and the path of a final image (FITS, the star at ((nx-1)/2, (ny-1)/2)).
--r-in, --r-out : float, default 83.80 and 139.66
    The annulus, px (1.50-2.50" at 0.0179"/px); 2 px are left off each edge, as in ``ring_measures``.
--smooth : int, default 15
    Width of the running mean, px of radius, about one FWHM.

Returns
-------
None
    Writes OUT_CSV (radius in px, then each image's azimuthal mean in units of the stellar peak, over
    40 px to ``r_out``) and prints per image: the ring rms, the azimuthal mean's level, the rms after the
    straight-line fit, the rms of the structure finer than ``smooth``, the number of sign changes of the
    trend-removed profile, and the robust standard deviation of the pixels, all over the annulus less 2 px
    at each edge.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import mirror_rings as mr  # noqa: E402
import ring_tools as rt  # noqa: E402


def profile_split(img, r_in, r_out, smooth=15, edge=mr.EDGE_PX):
    """Split an image's azimuthal mean over an annulus into level, trend and finer structure.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, the star at ((nx-1)/2, (ny-1)/2).
    r_in, r_out : float
        The annulus, px.
    smooth : int, default 15
        Width of the running mean, px of radius.
    edge : float, default mirror_rings.EDGE_PX
        Pixels left out at each edge.

    Returns
    -------
    out : dict
        ``ring_rms`` and ``robust_sd`` as in ``mirror_rings.ring_measures``; ``level``, the azimuthal mean's
        mean; ``detrended_rms``, its rms after a least-squares straight line in radius is removed;
        ``fine_rms``, the rms of the azimuthal mean less its running mean of width ``smooth`` (computed over
        the whole profile, then taken over the annulus); ``sign_changes``, the number of sign changes of the
        trend-removed profile; ``r`` and ``p``, the radii (px) and azimuthal mean from 40 px to ``r_out``.
    """
    a = np.asarray(img, float)
    c = ((a.shape[1] - 1) / 2.0, (a.shape[0] - 1) / 2.0)
    rr, p = rt.radial_profile(a, c, r_out + 1.0)
    ring, rsd = mr.ring_measures(a, r_in, r_out, edge=edge)
    core = (rr > r_in + edge) & (rr < r_out - edge) & np.isfinite(p)
    x, y = rr[core], p[core]
    fit = np.polyval(np.polyfit(x, y, 1), x)
    d = y - fit
    ok = np.isfinite(p)
    run = np.full_like(p, np.nan)
    k = np.ones(smooth) / smooth
    run[ok] = np.convolve(np.where(ok, p, 0.0)[ok], k, mode="same")
    fine = (p - run)[core]
    keep = rr >= 40
    return dict(ring_rms=ring, robust_sd=rsd, level=float(np.mean(y)), detrended_rms=float(np.sqrt(np.mean(d ** 2))),
                fine_rms=float(np.sqrt(np.nanmean(fine ** 2))), sign_changes=int(np.sum(np.diff(np.sign(d)) != 0)),
                r=rr[keep], p=p[keep])


def main(argv=None):
    """Measure each image and write the profiles; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes OUT_CSV and prints the table.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_csv")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--r-in", type=float, default=83.80)
    ap.add_argument("--r-out", type=float, default=139.66)
    ap.add_argument("--smooth", type=int, default=15)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_csv):
        ap.error(f"{a.out_csv} exists")
    rows, cols, labels = [], [], []
    print("# units of the stellar peak; annulus less 2 px at each edge")
    print(f"# {'label':34s} {'ring_rms':>9s} {'level':>10s} {'detrended':>9s} {'fine':>9s} {'signs':>5s} "
          f"{'robust_sd':>9s} {'detr/sd':>7s}")
    for item in a.images:
        lab, path = item.split("=", 1)
        s = profile_split(fits.getdata(path), a.r_in, a.r_out, smooth=a.smooth)
        print(f"  {lab:34s} {s['ring_rms']:9.3e} {s['level']:+10.3e} {s['detrended_rms']:9.3e} {s['fine_rms']:9.3e} "
              f"{s['sign_changes']:5d} {s['robust_sd']:9.3e} {s['detrended_rms'] / s['robust_sd']:7.3f}")
        labels.append(lab)
        cols.append(s["p"])
        r = s["r"]
    with open(a.out_csv, "w") as f:
        f.write("radius_px," + ",".join(labels) + "\n")
        for i in range(len(r)):
            f.write(f"{r[i]:.1f}," + ",".join(f"{col[i]:.6e}" for col in cols) + "\n")


if __name__ == "__main__":
    main()
