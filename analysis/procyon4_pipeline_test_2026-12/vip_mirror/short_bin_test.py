"""Measure what KLIP-TPE's short last temporal bin does to annulus 2 of the Procyon_4 pyNOMIC winner.

The pyNOMIC run's annulus-2 winner bins 16 frames.  Its 388 frames make 24 full bins and a short
25th bin of 4 frames.  This script reduces annulus 2 with KLIP-TPE's own reducer (bin 16 inside
klip-tpe, the winner's least and most rotation, KL modes and sectors, no high-pass, no frame cut)
on three frame ranges: all 388 frames (25 bins), the first 384 (24 full bins) and frames 4-387
(24 full bins, the last frames inside one), each with the plain mean of the frames and, on
pyNOMIC's frames, with KLIP-TPE's noise-weighted combination (``nwadi``, the runs' default) too.

Usage
-----
python3 short_bin_test.py INPUT_DIR OUT_FILE [--bin-tail {keep,fold}]

Parameters
----------
INPUT_DIR : str
    The 300 x 300 px cuts of ``crop_cubes.py``: ``<SET>_chop<A|B>_cube_crop300.fits`` and
    ``<SET>_chop<A|B>_angles.fits`` for SET pyNOMIC and IDL_port.
OUT_FILE : str
    The table to write; it must not exist.
--bin-tail : {"keep", "fold"}, default "keep"
    What KLIP-TPE does with a last bin of fewer than half ``bin`` frames: "keep" leaves it a bin of its
    own (every klip-tpe before c05592e, and the reducer's default after it); "fold" joins it to the bin
    before where the angle limit allows, else splits the two bins' frames evenly (klip-tpe c05592e or
    later, ``klip.bin_groups(..., tail="fold")``).  "keep" sends no ``bin_tail`` in the request.

Returns
-------
None
    Writes OUT_FILE, one line per frame set, combination and frame range: the robust sigma of the
    image over 41-82 px and the standard deviation of its 25 px boxcar average there (sigma_LS), in
    units of the stellar peak, and the bins per chop.  Prints the table.

Notes
-----
Needs klip-tpe importable (a checkout on ``PYTHONPATH``: e9123c2 for the first table, c05592e or later
for ``--bin-tail fold``).  The annulus is 39.11-83.80 px
about (nx/2, ny/2), as in the run; 2 px at each edge are left out of the statistics.
"""
import os
import sys

import numpy as np
from astropy.io import fits

#: The pyNOMIC run's annulus-2 winner, without its frame cut: (inner px, outer px, bin, least rotation
#: in lambda/D, most rotation in deg, {partition: (KL modes, sectors)}).
WINNER = (39.11, 83.80, 16, 0.039936476287383206, 51.0, {"left_A": (19, 1), "left_B": (9, 3)})
#: FWHM of the PSF, px.
FWHM_PX = 15.653


def large_scale_sigma(img, inner, outer, w=25):
    """Return the standard deviation of an annulus' w px boxcar average.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN outside the zone.
    inner, outer : float
        The annulus' radii about (nx/2, ny/2), px.
    w : int, default 25
        Boxcar width, px.

    Returns
    -------
    sigma : float
        Over the annulus less 2 px at each edge.
    """
    from numpy.lib.stride_tricks import sliding_window_view as sw
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - nx / 2.0, yy - ny / 2.0)
    z = np.where((r >= inner) & (r <= outer), img, np.nan)
    p = w // 2
    num = sw(np.pad(np.nan_to_num(z), p), (w, w)).sum(axis=(2, 3))
    den = sw(np.pad(np.isfinite(z).astype(float), p), (w, w)).sum(axis=(2, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(den > 0, num / den, np.nan)
    m = (r >= inner + 2) & (r <= outer - 2) & np.isfinite(z)
    return float(np.nanstd(avg[m]))


def robust_sigma(img, inner, outer):
    """Return 1.4826 times the median absolute deviation over an annulus less 2 px at each edge.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image.
    inner, outer : float
        The annulus' radii about (nx/2, ny/2), px.

    Returns
    -------
    sigma : float
        The robust standard deviation.
    """
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - nx / 2.0, yy - ny / 2.0)
    v = img[(r >= inner + 2) & (r <= outer - 2) & np.isfinite(img)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main(argv):
    """Reduce and tabulate; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes OUT_FILE.
    """
    tail = "keep"
    if len(argv) == 4 and argv[2] == "--bin-tail" and argv[3] in ("keep", "fold"):
        tail = argv[3]
        argv = argv[:2]
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    ind, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    from klip_tpe.instruments.generic import load_cube, make_reducer
    from klip_tpe.klip import bin_groups
    from klip_tpe.space import Config
    inner, outer, b, angsep, amax, parts = WINNER
    yy, xx = np.mgrid[0:61, 0:61]
    psf = np.exp(-4.0 * np.log(2.0) * ((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / FWHM_PX ** 2)
    lines = ["# annulus 2 (39.11-83.80 px) with the pyNOMIC winner's bin 16, rotations, KL modes and sectors; "
             f"no frame cut, no high-pass; bin_tail {tail}",
             "# frames  combination  frame range           bins/chop  robust sigma  sigma_LS (25 px boxcar)"]
    for s, combs in (("pyNOMIC", ("mean", "nwadi")), ("IDL_port", ("mean",))):
        data = {p: (np.asarray(fits.getdata(os.path.join(ind, f"{s}_chop{c}_cube_crop300.fits")), np.float32),
                    np.asarray(fits.getdata(os.path.join(ind, f"{s}_chop{c}_angles.fits")), float))
                for p, c in (("left_A", "A"), ("left_B", "B"))}
        for comb in combs:
            common = {"inrad": inner, "outrad": outer, "bin": b, "filter": 0, "angsep": angsep, "anglemax": amax,
                      "spat_mean": False, "temp_mean": False, "comb_type": comb, "corr_thresh": 0.0,
                      "noise_max": 3.0, "coronoise_max": 3.0, "fast": False}
            if tail != "keep":
                common["bin_tail"] = tail
            per = {p: dict(common, k_klip=k, n_ang=n) for p, (k, n) in parts.items()}
            for label, sl in (("all 388 frames", slice(0, 388)), ("first 384 frames", slice(0, 384)),
                              ("frames 4-387", slice(4, 388))):
                ds = {p: load_cube(cu[sl], an[sl], psf, name=p, tags=None) for p, (cu, an) in data.items()}
                red = make_reducer(ds, 0.0179, 11.1e-6, 8.4, fwhm_px=FWHM_PX, weighting="equal", max_workers=2,
                                   pool="threads", n_min_ref=10, log=lambda x: None)
                ev = red.reduce_config(Config(params=dict(common), per_partition=per, selected=list(per),
                                              x=np.zeros(0)), None, False, "short_bin_test")
                img = np.asarray(ev.image, float)
                ang = data["left_A"][1][sl]
                dth = np.degrees(0.5 * 1.028 * 15.2271 / outer)
                grp = bin_groups(ang, b, dth) if tail == "keep" else bin_groups(ang, b, dth, tail)
                nb = int(grp.max()) + 1
                lines.append(f"{s:9s} {comb:11s}  {label:20s}  {nb:9d}  {robust_sigma(img, inner, outer):12.3e}  "
                             f"{large_scale_sigma(img, inner, outer):12.3e}")
                print(lines[-1], flush=True)
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
