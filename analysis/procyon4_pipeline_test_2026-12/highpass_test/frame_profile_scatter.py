"""Measure how much each frame set's azimuthally averaged radial profile changes from frame to frame.

Concentric rings that survive KLIP and derotation come from changes of the stellar profile that the
references do not follow: a ring is azimuthally symmetric, so field rotation cannot average it away.
This script measures those changes directly, in the frames, before any PSF subtraction.  For each
cube it takes every frame's mean in 2 px rings around the star (after an optional high-pass, which
keeps the ring-scale part), subtracts the median profile over the frames, and reports two scatters
per annulus: about the median (all changes, slow drifts included) and between consecutive frames
divided by the square root of 2 (the frame-to-frame part, which nearby references cannot follow).
It also reports the mean profile minus the median profile, which a minority of frames with a ring
of their own pushes away from zero: references taken from the other frames cannot model such a
ring, so it survives KLIP in those frames and enters the average.

Usage
-----
python3 frame_profile_scatter.py --cube NAME CUBE ANGLES [--cube ...] [--highpass W] [--half PX]

Parameters
----------
--cube NAME CUBE ANGLES : str
    A label, a cube (FITS, shape (n, ny, nx), the star at ((nx-1)/2, (ny-1)/2), frames in time
    order) and its angles (read only to check the frame count).  Repeat per cube.
--highpass : int, default 25
    Boxcar width of the high-pass applied to each frame first, px; 0 for none.
--half : int, default 160
    Half-size of the square cut around the star, px.
--zones : float list, default 39.11 83.80 139.66
    Annulus edges, px.

Returns
-------
None
    Prints, per cube and annulus, the median over the annulus' rings of the scatter about the median
    profile and of the frame-to-frame scatter, the rms over the rings of the mean profile minus the
    median profile, and the 95th percentile over frames of each frame's rms deviation from the median
    profile divided by the median of that deviation, all but the last in the cube's units (the
    Procyon_4 sets are peak-scaled, so in units of the star's peak).

Notes
-----
Needs numpy and astropy, and the cut and high-pass of ``highpass_structure_test.py``, which must sit
beside this script.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from highpass_structure_test import highpass, read_angles, read_crop  # noqa: E402


def ring_profiles(cube, step=2.0):
    """Return every frame's mean in rings around the star.

    Parameters
    ----------
    cube : ndarray, shape (n, s, s)
        The frames, the star at the center.
    step : float, default 2.0
        Ring width, px.

    Returns
    -------
    radii : ndarray, shape (m,)
        Each ring's inner radius, px.
    profiles : ndarray, shape (n, m)
        Each frame's mean in each ring, finite pixels only.
    """
    s = cube.shape[-1]
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    ring = (np.hypot(xx - c, yy - c) / step).astype(int).ravel()
    m = ring.max() + 1
    prof = np.empty((cube.shape[0], m))
    for i, f in enumerate(cube.reshape(cube.shape[0], -1)):
        fin = np.isfinite(f)
        num = np.bincount(ring[fin], weights=f[fin], minlength=m)
        den = np.bincount(ring[fin], minlength=m)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof[i] = num / den
    return np.arange(m) * step, prof


def scatters(radii, prof, rin, rout):
    """Return the profile's scatter about its median and between consecutive frames in an annulus.

    Parameters
    ----------
    radii : ndarray, shape (m,)
        Rings' inner radii, px.
    prof : ndarray, shape (n, m)
        Frames' ring means.
    rin, rout : float
        The annulus' edges, px.

    Returns
    -------
    about_median : float
        Median over the annulus' rings of the frames' rms about the median profile.
    frame_to_frame : float
        Median over the rings of the rms of consecutive frames' differences over the square root of 2.
    mean_minus_median : float
        Rms over the rings of the mean profile minus the median profile.
    tail : float
        The 95th percentile over frames of a frame's rms deviation from the median profile (over the
        rings), divided by the median over frames of that deviation; near 1.5 to 2 for Gaussian scatter,
        infinite when more than half the frames equal the median profile.
    """
    sel = (radii >= rin) & (radii + 2.0 <= rout)
    p = prof[:, sel]
    med = np.median(p, axis=0)
    dev = p - med
    about = np.sqrt(np.mean(dev ** 2, axis=0))
    f2f = np.sqrt(np.mean(np.diff(p, axis=0) ** 2, axis=0)) / np.sqrt(2.0)
    mmm = np.sqrt(np.mean((p.mean(axis=0) - med) ** 2))
    per_frame = np.sqrt(np.mean(dev ** 2, axis=1))
    mid = np.median(per_frame)
    tail = np.percentile(per_frame, 95) / mid if mid > 0 else np.inf
    return float(np.median(about)), float(np.median(f2f)), float(mmm), float(tail)


def main(argv=None):
    """Print the scatters; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Prints one line per cube and annulus.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cube", nargs=3, action="append", required=True, metavar=("NAME", "CUBE", "ANGLES"))
    ap.add_argument("--highpass", type=int, default=25)
    ap.add_argument("--half", type=int, default=160)
    ap.add_argument("--zones", type=float, nargs="+", default=[39.11, 83.80, 139.66])
    a = ap.parse_args(argv)
    print(f"# high-pass {a.highpass} px; per annulus: median over 2 px rings of the rms about the median profile "
          f"and of the consecutive-frame difference over sqrt(2); rms over the rings of the mean profile minus "
          f"the median profile; 95th percentile over median of the frames' rms deviation from the median profile")
    for name, path, angles in a.cube:
        cube = read_crop(path, a.half)
        if cube.shape[0] != read_angles(angles).size:
            ap.error(f"{path}: frames and angles differ in number")
        radii, prof = ring_profiles(highpass(cube, a.highpass))
        for rin, rout in zip(a.zones[:-1], a.zones[1:]):
            about, f2f, mmm, tail = scatters(radii, prof, rin, rout)
            print(f"{name:14s} {rin:7.2f}-{rout:7.2f} px  about median {about:.3e}  frame to frame {f2f:.3e}  "
                  f"mean-median {mmm:.3e}  tail {tail:.2f}  ({cube.shape[0]} frames)", flush=True)


if __name__ == "__main__":
    main()
