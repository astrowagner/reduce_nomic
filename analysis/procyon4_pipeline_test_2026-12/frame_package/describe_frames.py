"""Describe a frame package's cubes and angles: shape, type, star, peak, data extent and angle range.

Usage
-----
python3 describe_frames.py NAME CUBE ANGLES [NAME CUBE ANGLES ...]

Parameters
----------
NAME CUBE ANGLES : str
    A label, a cube (FITS, shape (n, ny, nx)) and its angles (FITS, degrees, one per frame).  Repeat
    per chop.

Returns
-------
None
    Prints, per cube: its shape and type; the median frame's brightest pixel and value, and the
    flux-weighted centroid within 5 px of (nx-1)/2, (ny-1)/2; the radius within which every frame
    holds data at every pixel (r_full); the frames' smallest and largest peaks; and the angles'
    count, first and last values, range and smallest and largest steps.
"""
import sys

import numpy as np
from astropy.io import fits


def main(argv):
    """Print the description; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Prints one block per cube.
    """
    if len(argv) < 3 or len(argv) % 3:
        sys.exit(__doc__.split("Parameters")[0])
    for name, cpath, apath in zip(argv[0::3], argv[1::3], argv[2::3]):
        with fits.open(cpath, memmap=True) as h:
            cube = h[0].data
            n, ny, nx = cube.shape
            dtype = cube.dtype
            cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
            yy, xx = np.mgrid[0:ny, 0:nx]
            r = np.hypot(xx - cx, yy - cy)
            # the radius within which every frame is finite, from the first NaN's radius in any frame
            first_nan = np.inf
            peaks = np.empty(n)
            for i in range(n):
                f = np.asarray(cube[i], float)
                bad = ~np.isfinite(f)
                if bad.any():
                    first_nan = min(first_nan, float(r[bad].min()))
                peaks[i] = np.nanmax(f[r <= 20])
            med = np.nanmedian(np.asarray(cube[::4, int(cy) - 20:int(cy) + 22, int(cx) - 20:int(cx) + 22], float), axis=0)
        iy, ix = np.unravel_index(np.nanargmax(med), med.shape)
        sy, sx = np.mgrid[0:med.shape[0], 0:med.shape[1]]
        y0, x0 = int(cy) - 20, int(cx) - 20
        w = np.where(np.hypot(sx + x0 - cx, sy + y0 - cy) <= 5, np.clip(np.nan_to_num(med), 0, None), 0)
        ang = np.asarray(fits.getdata(apath), float).ravel()
        d = np.diff(ang)
        print(f"{name}: {cpath}")
        print(f"  cube {n} x {ny} x {nx} {dtype}; median of every 4th frame: brightest pixel (x, y) = ({ix + x0}, {iy + y0}) "
              f"at {np.nanmax(med):.4f}; centroid within 5 px of ({cx}, {cy}) = ({(w * (sx + x0)).sum() / w.sum():.3f}, "
              f"{(w * (sy + y0)).sum() / w.sum():.3f})")
        print(f"  every frame finite within r_full = {first_nan:.1f} px of ({cx}, {cy}); frame peaks within 20 px "
              f"{peaks.min():.4f} to {peaks.max():.4f}")
        print(f"  angles {ang.size}: first {ang[0]:.3f}, last {ang[-1]:.3f}, range {ang.min():.3f} to {ang.max():.3f} deg; "
              f"steps {d.min():.4f} to {d.max():.4f} deg", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
