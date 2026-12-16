"""Mask the compact off-star feature in pyNOMIC's frames as Vivek masks his off-axis PSF, for the mirror test.

pyNOMIC's mean frames hold one compact off-star feature inside 1.5-2.5": about +0.1 % of the peak at
1.62", along +y in chop A and -y in chop B (``offbeam_mask_check.py`` with ``--r-min 75``).  Vivek masks
his off-axis PSF with a disk of 28 px radius centered on it.  This finds the feature's center in each
chop's mean frame and writes two masked copies of the frames, ready for ``vip_check.py``: one with the
disk zeroed on the feature, and a control with the same disk zeroed at the same radius 90 degrees away,
which tells the feature's own effect from that of zeroing part of the annulus.

Usage
-----
VIP_PYTHON mask_offaxis_test.py INPUT_DIR OUT_DIR [--set pyNOMIC] [--radius 28]
    [--guess-a -2,90] [--guess-b 2,-90] [--search 12]

Parameters
----------
INPUT_DIR : str
    The mirror test's ``inputs_crop300`` folder (``<set>_chop<C>_cube_crop300.fits`` and
    ``<set>_chop<C>_angles.fits``; the star at (149.5, 149.5)).
OUT_DIR : str
    New folder for the outputs; it must not exist.
--set : str, default "pyNOMIC"
    The frame set to mask.
--radius : float, default 28
    Radius of the zeroed disk, px.
--guess-a, --guess-b : str, defaults "-2,90" and "2,-90"
    The feature's offset from the star in chop A and chop B, px, as "dx,dy".
--search : float, default 12
    Radius around the guess within which the feature is centered, px.

Returns
-------
None
    Writes to OUT_DIR ``<set>_feature_chop<C>_cube_crop300.fits`` (disk zeroed on the feature),
    ``<set>_control_chop<C>_cube_crop300.fits`` (disk zeroed at the same radius, 90 degrees
    counter-clockwise), copies of the angle files under both names, and ``centers.txt``: for each chop
    the feature's center (x, y, px, the cut's pixel grid), its offset and separation from the star, its
    peak in the mean frame (9 px box, units of the stellar peak), and the control disk's center.
    Prints ``centers.txt``.

Notes
-----
The center is the flux-weighted centroid of the mean frame, less its median in an annulus of 15-25 px
about the box-mean peak, over the pixels within 6 px of that peak.
"""
import argparse
import os
import shutil

import numpy as np
from astropy.io import fits
from scipy import ndimage


def feature_center(mean, star, guess, search=12.0, box=9):
    """Center the compact feature near a guessed offset in a mean frame.

    Parameters
    ----------
    mean : ndarray, shape (ny, nx)
        The mean frame.
    star : tuple of 2 float
        The star's (x, y), px.
    guess : tuple of 2 float
        The feature's guessed offset (dx, dy) from the star, px.
    search : float, default 12.0
        Radius around the guess searched for the box-mean peak, px.
    box : int, default 9
        Width of the box mean, px.

    Returns
    -------
    center : tuple of 2 float
        The feature's (x, y), px.
    peak : float
        The box-mean peak, units of the stellar peak.
    """
    ny, nx = mean.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    g = (star[0] + guess[0], star[1] + guess[1])
    sm = ndimage.uniform_filter(np.nan_to_num(mean), size=box, mode="nearest")
    win = np.hypot(xx - g[0], yy - g[1]) <= search
    i = np.argmax(np.where(win, sm, -np.inf))
    py, px = np.unravel_index(i, sm.shape)
    r = np.hypot(xx - px, yy - py)
    bg = np.nanmedian(mean[(r >= 15) & (r <= 25)])
    w = np.clip(mean - bg, 0, None) * (r <= 6)
    cx = float(np.sum(w * xx) / np.sum(w))
    cy = float(np.sum(w * yy) / np.sum(w))
    return (cx, cy), float(sm[py, px])


def zero_disk(cube, center, radius):
    """Return a copy of a cube with a disk set to zero in every frame.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The frames.
    center : tuple of 2 float
        The disk's (x, y), px.
    radius : float
        The disk's radius, px.

    Returns
    -------
    out : ndarray, shape (n, ny, nx)
        The frames with the disk's pixels zero, float32.
    """
    n, ny, nx = cube.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    disk = np.hypot(xx - center[0], yy - center[1]) <= radius
    out = np.array(cube, dtype=np.float32, copy=True)
    out[:, disk] = 0.0
    return out


def main(argv=None):
    """Center the feature and write the masked frames; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--set", default="pyNOMIC")
    ap.add_argument("--radius", type=float, default=28.0)
    ap.add_argument("--guess-a", default="-2,90")
    ap.add_argument("--guess-b", default="2,-90")
    ap.add_argument("--search", type=float, default=12.0)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        ap.error(f"{a.out_dir} exists")
    os.makedirs(a.out_dir)
    lines = [f"# {a.set}: feature centers (cut's pixel grid, star at the cut's center); disk radius {a.radius:g} px"]
    for ch, guess in (("A", a.guess_a), ("B", a.guess_b)):
        gdx, gdy = (float(v) for v in guess.split(","))
        cube = np.asarray(fits.getdata(os.path.join(a.input_dir, f"{a.set}_chop{ch}_cube_crop300.fits")), float)
        n, ny, nx = cube.shape
        star = ((nx - 1) / 2.0, (ny - 1) / 2.0)
        (cx, cy), peak = feature_center(np.nanmean(cube, axis=0), star, (gdx, gdy), a.search)
        dx, dy = cx - star[0], cy - star[1]
        sep = float(np.hypot(dx, dy))
        ctrl = (star[0] - dy, star[1] + dx)
        lines.append(f"chop {ch}: feature x {cx:.2f} y {cy:.2f}, offset dx {dx:+.2f} dy {dy:+.2f}, sep {sep:.2f} px "
                     f"({sep * 0.0179:.3f}\"), box-mean peak {peak:+.3e}; control x {ctrl[0]:.2f} y {ctrl[1]:.2f}")
        for tag, c in (("feature", (cx, cy)), ("control", ctrl)):
            fits.writeto(os.path.join(a.out_dir, f"{a.set}_{tag}_chop{ch}_cube_crop300.fits"), zero_disk(cube, c, a.radius))
            shutil.copyfile(os.path.join(a.input_dir, f"{a.set}_chop{ch}_angles.fits"),
                            os.path.join(a.out_dir, f"{a.set}_{tag}_chop{ch}_angles.fits"))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out_dir, "centers.txt"), "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
