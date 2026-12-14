"""Cut the Procyon_4 KLIP-TPE input cubes to 300 x 300 px around the star, for the VIP mirror test.

The cubes the KLIP-TPE runs took are 660 x 660 px with the star at (329.5, 329.5) and no data beyond
about 165 px.  VIP's annular PCA would also reduce the annuli out there, so the mirror test works on
a 300 x 300 px cut, which reaches 150 px from the star along the axes and keeps the star at
(149.5, 149.5), the cut's geometric center, as in the full frames.  The angles are copied unchanged.

Usage
-----
python3 crop_cubes.py OUT_DIR NAME CUBE ANGLES [NAME CUBE ANGLES ...]

Parameters
----------
OUT_DIR : str
    New folder for the outputs; it must not exist.
NAME CUBE ANGLES : str
    A short name, a cube (FITS, shape (n, 660, 660), the star at (329.5, 329.5)) and its angles
    (FITS, degrees, one per frame).  Repeat per cube.

Returns
-------
None
    Writes ``OUT_DIR/<NAME>_cube_crop300.fits`` (float32, shape (n, 300, 300)) and
    ``OUT_DIR/<NAME>_angles.fits`` per cube, and prints each cut's shape and finite fraction.
"""
import os
import sys

import numpy as np
from astropy.io import fits

#: Side of the cut, px.
SIZE = 300


def main(argv):
    """Cut each cube; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the cut cubes and the angles.
    """
    if len(argv) < 4 or (len(argv) - 1) % 3:
        sys.exit(__doc__.split("Parameters")[0])
    out = argv[0]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(out)
    for name, cube_path, ang_path in zip(argv[1::3], argv[2::3], argv[3::3]):
        with fits.open(cube_path, memmap=True) as h:
            n, ny, nx = h[0].data.shape
            if (ny, nx) != (660, 660):
                sys.exit(f"{cube_path}: {ny} x {nx} px, not 660 x 660")
            x0 = int(round((nx - 1) / 2.0 - (SIZE - 1) / 2.0))
            cut = np.array(h[0].data[:, x0:x0 + SIZE, x0:x0 + SIZE], dtype=np.float32)
        ang = np.asarray(fits.getdata(ang_path), float).ravel()
        if ang.size != n:
            sys.exit(f"{ang_path}: {ang.size} angles for {n} frames")
        hdr = fits.Header()
        hdr["CUTFROM"] = os.path.basename(cube_path)[:68]
        hdr["CUTX0"] = (x0, "first column and row in the 660 px frame")
        hdr["STARX"] = ((SIZE - 1) / 2.0, "star x in the cut, px (0-based)")
        hdr["STARY"] = ((SIZE - 1) / 2.0, "star y in the cut, px (0-based)")
        fits.writeto(os.path.join(out, f"{name}_cube_crop{SIZE}.fits"), cut, hdr)
        fits.writeto(os.path.join(out, f"{name}_angles.fits"), ang)
        yy, xx = np.mgrid[0:SIZE, 0:SIZE]
        r = np.hypot(xx - (SIZE - 1) / 2.0, yy - (SIZE - 1) / 2.0)
        fin = np.isfinite(cut[:, r <= 140.5]).mean()
        print(f"{name}: {cut.shape}, cut from column/row {x0}; finite fraction within 140.5 px {fin:.6f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
