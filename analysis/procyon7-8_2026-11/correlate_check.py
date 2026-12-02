#!/usr/bin/env python3
"""Check that two klip-tpe commits give the same matched-filter maps of real images, to the bit.

klip-tpe ``683f0eb`` makes the matched filter correlate only the box around an image's data
(``metrics.correlate_nonzero``) instead of the whole frame, and says every value is the same sum as
before, to the bit.  This script checks that on reduced images.  ``make`` computes, with the
``klip_tpe`` package of one source tree, each image's S/N map (``products.snr_map``), matched-filter
map (``metrics.matched_filter``) and noise profile (``products.noise_profile``), and writes them to
one ``.npz``.  ``compare`` then compares two such files array by array, byte for byte, so NaN and the
sign of zero count.

Usage
-----
python correlate_check.py make --kt-src DIR --out FILE.npz --fwhm F --rmin R0 --rmax R1 IMAGE.fits ...
python correlate_check.py compare A.npz B.npz

Returns
-------
FILE.npz : file
    From ``make``: for image k (in the order given), ``k_snr``, ``k_mf``, ``k_noise_r`` and
    ``k_noise_sigma``, and ``names``, the images' file names (refused if FILE exists).
stdout
    From ``make``: the klip_tpe package used and one line per image with its :func:`box_fraction`.  From ``compare``: one line per
    array, ``same`` or ``DIFFERENT`` with the number of elements that differ, and a closing count.
    The exit status of ``compare`` is 0 when every array is the same, 1 otherwise.
"""

import argparse
import os
import sys

import numpy as np


def box_fraction(img, kernel_shape):
    """Return the share of an image that ``683f0eb``'s ``correlate_nonzero`` correlates.

    It is the box around the image's nonzero pixels (NaN put to 0), widened by the kernel's reach
    (half its size and one more), over the whole image.  ``correlate_nonzero`` correlates the whole
    image when the box is at least 0.7 of it (``metrics.CORRELATE_WHOLE``), so a smaller share means
    the check ran the box path.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN outside its data.
    kernel_shape : tuple of int
        The kernel's shape ``(ky, kx)``.

    Returns
    -------
    fraction : float
        The box's area over the image's, 0 for an image without data.
    """
    imz = np.where(np.isfinite(img), img, 0.0)
    nz = imz != 0
    rows, cols = np.flatnonzero(nz.any(axis=1)), np.flatnonzero(nz.any(axis=0))
    if rows.size == 0:
        return 0.0
    ny, nx = imz.shape
    hy, hx = kernel_shape[0] // 2 + 1, kernel_shape[1] // 2 + 1
    o0, o1 = max(int(rows[0]) - hy, 0), min(int(rows[-1]) + hy + 1, ny)
    p0, p1 = max(int(cols[0]) - hx, 0), min(int(cols[-1]) + hx + 1, nx)
    return (o1 - o0) * (p1 - p0) / float(ny * nx)


def make(kt_src, images, fwhm, rmin, rmax, out):
    """Compute each image's maps with the klip_tpe package of a source tree and save them.

    Parameters
    ----------
    kt_src : str
        Directory holding the ``klip_tpe`` package, put first on ``sys.path``.
    images : list of str
        FITS files, each a 2-D image with NaN outside its data.
    fwhm : float
        PSF FWHM, in pixels, for the filter's Gaussian kernel.
    rmin, rmax : float
        Separations, in pixels, between which the noise profile is measured.
    out : str
        The ``.npz`` file to write, refused if it exists.

    Returns
    -------
    package : str
        The ``klip_tpe`` package's directory, as imported.
    fractions : list of float
        Each image's :func:`box_fraction` for the Gaussian kernel of ``fwhm``.
    out : file
        The ``.npz`` (see the module doc).
    """
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; not overwritten")
    sys.path.insert(0, os.path.abspath(kt_src))
    from astropy.io import fits
    import klip_tpe
    from klip_tpe import metrics, products
    package = os.path.dirname(os.path.abspath(klip_tpe.__file__))
    if not package.startswith(os.path.abspath(kt_src)):
        raise SystemExit(f"klip_tpe came from {package}, not from {kt_src}")
    arrays = {"names": np.array([os.path.basename(p) for p in images])}
    fractions = []
    for k, path in enumerate(images):
        img = np.asarray(fits.getdata(path), float)
        fractions.append(box_fraction(img, np.shape(metrics.gaussian_kernel(fwhm))))
        arrays[f"{k}_snr"] = np.asarray(products.snr_map(img, fwhm))
        arrays[f"{k}_mf"] = np.asarray(metrics.matched_filter(img, fwhm))
        r, sigma = products.noise_profile(img, fwhm, rmin, rmax)
        arrays[f"{k}_noise_r"], arrays[f"{k}_noise_sigma"] = np.asarray(r), np.asarray(sigma)
    with open(out, "xb") as f:
        np.savez(f, **arrays)
    return package, fractions


def compare(a_path, b_path):
    """Compare two files of maps array by array, byte for byte.

    Parameters
    ----------
    a_path, b_path : str
        The ``.npz`` files written by :func:`make`.

    Returns
    -------
    lines : list of str
        One per array, ``same NAME`` or ``DIFFERENT NAME: ...``, then a count.
    ok : bool
        Whether both files hold the same arrays, each the same in shape, type and bytes.
    """
    a, b = np.load(a_path), np.load(b_path)
    lines, bad = [], 0
    keys = sorted(set(a.files) | set(b.files))
    for key in keys:
        if key not in a.files or key not in b.files:
            lines.append(f"DIFFERENT {key}: only in {'the first' if key in a.files else 'the second'}")
            bad += 1
            continue
        x, y = a[key], b[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            lines.append(f"DIFFERENT {key}: {x.shape} {x.dtype} against {y.shape} {y.dtype}")
            bad += 1
            continue
        if x.dtype.kind in "fc" and x.size:
            # byte for byte, so a NaN equals itself and -0.0 differs from 0.0
            xb = np.ascontiguousarray(x).view(np.uint8).reshape(x.size, -1)
            yb = np.ascontiguousarray(y).view(np.uint8).reshape(y.size, -1)
            n = int(np.count_nonzero(np.any(xb != yb, axis=1)))
        else:
            n = int(np.count_nonzero(x != y))
        if n:
            lines.append(f"DIFFERENT {key}: {n} of {x.size} elements")
            bad += 1
        else:
            lines.append(f"same {key}")
    lines.append(f"{len(keys)} arrays compared, {bad} different or missing")
    return lines, bad == 0


def main(argv=None):
    """Run the script from the command line.

    Parameters
    ----------
    argv : list of str or None, default None
        The arguments, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 on success; for ``compare``, 1 when an array differs or is missing.
    stdout
        As the module doc says.
    FILE.npz : file
        From ``make`` (:func:`make`).
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="compute the maps with one klip_tpe and save them")
    m.add_argument("--kt-src", required=True, help="directory holding the klip_tpe package")
    m.add_argument("--out", required=True, help="the .npz to write (refused if it exists)")
    m.add_argument("--fwhm", type=float, required=True, help="PSF FWHM, pixels")
    m.add_argument("--rmin", type=float, required=True, help="inner separation of the noise profile, pixels")
    m.add_argument("--rmax", type=float, required=True, help="outer separation of the noise profile, pixels")
    m.add_argument("images", nargs="+", help="FITS images")
    c = sub.add_parser("compare", help="compare two files of maps byte for byte")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        package, fractions = make(a.kt_src, a.images, a.fwhm, a.rmin, a.rmax, a.out)
        print(f"klip_tpe from {package}")
        for p, frac in zip(a.images, fractions):
            print(f"  {os.path.basename(p)}: the data's box with the kernel's reach is {100 * frac:.1f} % of the image")
        print(f"wrote {a.out}")
        return 0
    lines, ok = compare(a.a, a.b)
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
