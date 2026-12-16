"""Find masked disks and off-beam features in the mirror test's frame cuts.

Vivek masks the off-axis PSF in his frames with a disk of 28 px radius centered on it.  This looks in each
frame cut for such a mask, as a connected region where most frames are exactly 0 or NaN, and lists the mean
frame's strongest negative and positive features away from the star, so the mask's place can be set against
the zones where the rings are measured.

Usage
-----
VIP_PYTHON offbeam_mask_check.py INPUT_DIR OUT_FILE [--sets pyNOMIC,IDL_port] [--chops A,B]
    [--pattern {set}_chop{chop}_cube_crop300.fits] [--min-frac 0.9] [--r-min 40]

Parameters
----------
INPUT_DIR : str
    Folder of frame cuts with the star at each cut's center: the mirror test's ``inputs_crop300``, or the
    ring test's ``inputs_cut430`` with ``--sets pyn,idl --chops A,B --pattern {set}_{chop}_cube_cut430.fits``.
OUT_FILE : str
    New text file for the report; it must not exist.
--sets : str, default "pyNOMIC,IDL_port"
    Frame sets.
--chops : str, default "A,B"
    Chops.
--pattern : str, default "{set}_chop{chop}_cube_crop300.fits"
    Name of each cube, with ``{set}`` and ``{chop}`` filled in.
--min-frac : float, default 0.9
    Fraction of frames that must be exactly 0 or NaN at a pixel for it to count as masked.
--r-min : float, default 40
    Radius from the star, px, inside which the mean frame's features are not listed.

Returns
-------
None
    Writes OUT_FILE, which lists per set and chop: the cube's shape; the number of pixels that are 0 or NaN in
    at least ``min_frac`` of the frames; each such region of at least 20 px (its centroid's offset from the
    star in x and y, px, its separation, px and arcsec, its area and the radius of a disk of that area, px);
    and the mean frame's five most negative and five most positive local extremes beyond ``r_min`` (9 px box
    mean, units of the stellar peak, with offset and separation).  Prints the same.
"""
import argparse
import os

import numpy as np
from astropy.io import fits
from scipy import ndimage

#: Pixel scale, arcsec per px.
PIXSCALE = 0.0179


def extremes(img, star, r_min, n=5, box=9, sign=-1):
    """List the strongest local extremes of one sign in an image, away from the star.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN where there is no data.
    star : tuple of 2 float
        The star's (x, y), px.
    r_min : float
        Radius from the star, px, inside which nothing is listed.
    n : int, default 5
        How many to list.
    box : int, default 9
        Width of the box mean taken first, px.
    sign : {-1, 1}, default -1
        -1 for minima, 1 for maxima.

    Returns
    -------
    rows : list of tuple
        (dx, dy, separation_px, value) for each extreme, strongest first; the value is the box mean.
    """
    ny, nx = img.shape
    y, x = np.mgrid[:ny, :nx]
    r = np.hypot(x - star[0], y - star[1])
    a = np.where(np.isfinite(img), img, 0.0) * sign
    sm = ndimage.uniform_filter(a, size=box, mode="nearest")
    peak = (sm == ndimage.maximum_filter(sm, size=2 * box + 1, mode="nearest")) & (r >= r_min)
    idx = np.argsort(sm[peak])[::-1][:n]
    ys, xs = np.nonzero(peak)
    return [(xs[i] - star[0], ys[i] - star[1], r[ys[i], xs[i]], sign * sm[ys[i], xs[i]]) for i in idx]


def main(argv=None):
    """Check each cut and write the report; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes OUT_FILE.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input_dir")
    ap.add_argument("out_file")
    ap.add_argument("--sets", default="pyNOMIC,IDL_port")
    ap.add_argument("--chops", default="A,B")
    ap.add_argument("--pattern", default="{set}_chop{chop}_cube_crop300.fits")
    ap.add_argument("--min-frac", type=float, default=0.9)
    ap.add_argument("--r-min", type=float, default=40.0)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_file):
        ap.error(f"{a.out_file} exists")
    lines = []
    for s in a.sets.split(","):
        for ch in a.chops.split(","):
            cube = np.asarray(fits.getdata(os.path.join(a.input_dir, a.pattern.format(set=s, chop=ch))), float)
            n, ny, nx = cube.shape
            star = ((nx - 1) / 2.0, (ny - 1) / 2.0)
            bad = (~np.isfinite(cube)) | (cube == 0)
            frac = bad.mean(axis=0)
            m = frac >= a.min_frac
            lab, nlab = ndimage.label(m)
            lines.append(f"{s} chop {ch}: cube {n} x {ny} x {nx}; pixels 0 or NaN in >= {a.min_frac:.0%} of "
                         f"frames: {int(m.sum())}; pixels 0 or NaN in any frame: {int((frac > 0).sum())}")
            for k in range(1, nlab + 1):
                yy, xx = np.nonzero(lab == k)
                if yy.size < 20:
                    continue
                dx, dy = xx.mean() - star[0], yy.mean() - star[1]
                sep = np.hypot(dx, dy)
                lines.append(f"  masked region: centroid dx {dx:+7.1f} dy {dy:+7.1f} px, sep {sep:6.1f} px "
                             f"({sep * PIXSCALE:.2f}\"), area {yy.size} px, equal-area radius "
                             f"{np.sqrt(yy.size / np.pi):.1f} px")
            mean = np.nanmean(np.where(bad, np.nan, cube), axis=0)
            for sign, name in ((-1, "most negative"), (1, "most positive")):
                lines.append(f"  mean frame, {name} (9 px box, beyond {a.r_min:.0f} px):")
                for dx, dy, sep, v in extremes(mean, star, a.r_min, sign=sign):
                    lines.append(f"    dx {dx:+6.0f} dy {dy:+6.0f}  sep {sep:6.1f} px ({sep * PIXSCALE:.2f}\")"
                                 f"  {v:+.2e}")
    text = "\n".join(lines) + "\n"
    with open(a.out_file, "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
