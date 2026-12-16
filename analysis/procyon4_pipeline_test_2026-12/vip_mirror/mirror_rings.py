"""Measure the rings of the mirror test's images with and without a mean subtraction, annulus by annulus.

For each pair of images of one frame set (the mirror test's output without a mean subtraction and with
one, from ``run_mirror.sh``), and each of the mirror test's annuli (``mirror_setup.ANNULI``), the ring rms
(the rms of the azimuthal mean in 1 px rings about the star) and the robust standard deviation of the
pixels, over the annulus less ``EDGE_PX`` at each edge.

Usage
-----
python3 mirror_rings.py --pair LABEL BEFORE_FITS AFTER_FITS [--pair ...] --out OUT_FILE

Parameters
----------
--pair LABEL BEFORE_FITS AFTER_FITS : str
    A label, and the image without the mean subtraction and with it (FITS, shape (ny, nx), the star at
    ((nx-1)/2, (ny-1)/2), NaN outside the annuli).  Repeat per pair.
--out OUT_FILE : str
    New text file for the table; it must not exist.

Returns
-------
None
    Writes OUT_FILE: per pair and annulus, the ring rms and robust standard deviation before and after
    (units of the images, the stellar peak) and the ratios after / before.  Prints the table.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import mirror_setup as ms  # noqa: E402
import ring_tools as rt  # noqa: E402

#: Pixels left out at each annulus edge, as in ``compare_mirror.py``.
EDGE_PX = 2.0


def ring_measures(img, r_in, r_out, edge=EDGE_PX):
    """Return an image's ring rms and robust standard deviation over an annulus.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, the star at ((nx-1)/2, (ny-1)/2).
    r_in, r_out : float
        The annulus, px.
    edge : float, default EDGE_PX
        Pixels left out at each edge.

    Returns
    -------
    ring_rms : float
        Root mean square of the azimuthal mean (1 px rings) over ``r_in + edge`` to ``r_out - edge``.
    robust_sd : float
        1.4826 times the median absolute deviation of the finite pixels there.
    """
    a = np.asarray(img, float)
    c = ((a.shape[1] - 1) / 2.0, (a.shape[0] - 1) / 2.0)
    rr, p = rt.radial_profile(a, c, r_out + 1.0)
    core = (rr > r_in + edge) & (rr < r_out - edge) & np.isfinite(p)
    ring = float(np.sqrt(np.mean(p[core] ** 2))) if core.any() else float("nan")
    m = rt.annulus_mask(a.shape, c, r_in + edge, r_out - edge) & np.isfinite(a)
    v = a[m]
    rsd = float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")
    return ring, rsd


def main(argv=None):
    """Measure each pair; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes and prints the table.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("LABEL", "BEFORE", "AFTER"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    lines = [f"# ring rms: rms of the azimuthal mean (1 px rings about the star); robust sd: 1.4826 MAD; over each "
             f"annulus less {EDGE_PX:g} px at each edge; units of the stellar peak",
             "# pair                         annulus  inner-outer[px]  ring_before  ring_after  ratio   "
             "rsd_before   rsd_after  ratio"]
    for label, before, after in a.pair:
        b = fits.getdata(before)
        f = fits.getdata(after)
        for name, inner, outer, _, _ in ms.ANNULI:
            rb, sb = ring_measures(b, inner, outer)
            ra, sa = ring_measures(f, inner, outer)
            lines.append(f"{label:30s} {name:9s} {inner:6.1f}-{outer:6.1f}   {rb:10.3e}  {ra:10.3e}  {ra / rb:5.2f}   "
                         f"{sb:10.3e}  {sa:10.3e}  {sa / sb:5.2f}")
    with open(a.out, "w") as fo:
        fo.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
