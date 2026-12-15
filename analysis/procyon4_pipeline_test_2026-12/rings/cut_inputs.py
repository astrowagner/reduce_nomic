"""Cut KLIP-TPE input cubes around the star and save their full-frame quality tags, for the ring tests.

The ring tests reduce single annuli with klip-tpe's own reducer in the cloud, on cuts of the cubes the
runs took.  A cut gives the same images in a zone as the full frames when it holds the reducer's crop
window for that zone (``frame_crop``: the zone's outer radius plus the high-pass half-width plus 3 px,
426 px across for annulus 4 with a 25 px high-pass), and when the frame cut uses the tags of the full
frames, which klip-tpe measures out to the frame's edge.  So this script writes, per cube, a cut that
keeps the star at the cut's ``((SIZE-1)/2, (SIZE-1)/2)`` as the full frames keep it at their center,
the full cube's tags (``frame_tags.quality_tags``, klip-tpe's arithmetic), and byte copies of the
angles and the PSF template.  It runs with numpy and astropy alone.

Usage
-----
python3 cut_inputs.py OUT_DIR SIZE NAME CUBE ANGLES PSF [NAME CUBE ANGLES PSF ...]

Parameters
----------
OUT_DIR : str
    Folder for the outputs; it is made if missing, and no output file in it may exist already.
SIZE : int
    Side of the cut, px; it must have the parity of the frames' side, so the star stays at the cut's
    center.
NAME CUBE ANGLES PSF : str
    A short name, a cube (FITS, float32, shape (n, ny, nx), the star at ((nx-1)/2, (ny-1)/2)), its
    angles (FITS, degrees, n values) and its PSF template (FITS).  Repeat per cube.

Returns
-------
None
    Writes, per cube, ``OUT_DIR/<NAME>_cube_cut<SIZE>.fits`` (float32, shape (n, SIZE, SIZE)),
    ``<NAME>_tags.fits`` (shape (3, n): ``corrs``, ``noises``, ``coronoise`` of the full cube),
    ``<NAME>_angles.fits`` and ``<NAME>_psf.fits`` (byte copies), and prints the cut's offset and the
    fraction of finite pixels in 10 px rings from 130 px out.
"""
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from frame_tags import quality_tags


def cut_window(n_full, size):
    """Return the first index of a centered cut along one axis.

    Parameters
    ----------
    n_full : int
        Length of the full axis, px.
    size : int
        Length of the cut, px, with the parity of ``n_full``.

    Returns
    -------
    lo : int
        First index of the cut, so the cut is ``[lo, lo + size)``.
    """
    if size > n_full or (n_full - size) % 2:
        raise ValueError(f"a {size} px cut of a {n_full} px axis must be no longer and of the same parity")
    return (n_full - size) // 2


def finite_profile(cut, r_edges):
    """Return the fraction of finite pixels over the frames in each ring of the cut.

    Parameters
    ----------
    cut : ndarray, shape (n, size, size)
        The cut cube, the star at its center.
    r_edges : ndarray, shape (m + 1,)
        Edges of the m rings, px from the star.

    Returns
    -------
    frac : ndarray, shape (m,)
        Finite fraction in each ring, counting every frame.
    """
    size = cut.shape[1]
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - (size - 1) / 2.0, yy - (size - 1) / 2.0)
    fin = np.isfinite(cut).mean(axis=0)
    return np.array([fin[(r >= a) & (r < b)].mean() for a, b in zip(r_edges[:-1], r_edges[1:])])


def main(argv):
    """Cut each cube and write its tags and copies; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    if len(argv) < 6 or (len(argv) - 2) % 4:
        sys.exit(__doc__.split("Parameters")[0])
    out, size = argv[0], int(argv[1])
    os.makedirs(out, exist_ok=True)
    for name, cube_path, ang_path, psf_path in zip(argv[2::4], argv[3::4], argv[4::4], argv[5::4]):
        dest = {k: os.path.join(out, f"{name}_{k}") for k in (f"cube_cut{size}.fits", "tags.fits",
                                                               "angles.fits", "psf.fits")}
        for p in dest.values():
            if os.path.exists(p):
                sys.exit(f"{p} exists")
        with fits.open(cube_path, memmap=True) as h:
            cube = h[0].data
            if cube.dtype.kind != "f" or cube.dtype.itemsize != 4:
                sys.exit(f"{cube_path}: {cube.dtype}, not float32")
            n, ny, nx = cube.shape
            y0, x0 = cut_window(ny, size), cut_window(nx, size)
            t = quality_tags(cube)
            cut = np.array(cube[:, y0:y0 + size, x0:x0 + size], dtype=np.float32)
        ang = fits.getdata(ang_path)
        if np.size(ang) != n:
            sys.exit(f"{ang_path}: {np.size(ang)} angles for {n} frames")
        hdr = fits.Header()
        hdr["SRCCUBE"] = (os.path.basename(cube_path)[:60], "cube this is cut from")
        hdr["CUTX0"] = (x0, "first column of the cut in the full frame")
        hdr["CUTY0"] = (y0, "first row of the cut in the full frame")
        hdr["STARX"] = ((size - 1) / 2.0, "star x in the cut, px (0-based)")
        hdr["STARY"] = ((size - 1) / 2.0, "star y in the cut, px (0-based)")
        fits.writeto(dest[f"cube_cut{size}.fits"], cut, hdr)
        th = fits.Header()
        th["ROW0"], th["ROW1"], th["ROW2"] = "corrs", "noises", "coronoise"
        th["SRCCUBE"] = (os.path.basename(cube_path)[:60], "full cube the tags are measured on")
        fits.writeto(dest["tags.fits"], np.vstack([t["corrs"], t["noises"], t["coronoise"]]), th)
        shutil.copyfile(ang_path, dest["angles.fits"])
        shutil.copyfile(psf_path, dest["psf.fits"])
        edges = np.arange(130.0, size / 2.0 + 10.0, 10.0)
        frac = finite_profile(cut, edges)
        print(f"{name}: {n} frames, cut [{y0}:{y0 + size}, {x0}:{x0 + size}] of {ny}x{nx}; corrs "
              f"{t['corrs'].min():.4f}-{t['corrs'].max():.4f}, noises {t['noises'].min():.3f}-{t['noises'].max():.3f}, "
              f"coronoise {t['coronoise'].min():.3f}-{t['coronoise'].max():.3f}", flush=True)
        print("  finite fraction by ring: " + ", ".join(f"{a:.0f}-{b:.0f} px {f:.3f}"
                                                         for a, b, f in zip(edges[:-1], edges[1:], frac)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
