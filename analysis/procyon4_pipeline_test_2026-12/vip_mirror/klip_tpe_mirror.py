"""Reduce binned two-chop frames with KLIP-TPE's own reducer under the mirror test's simple setup.

The mirror image of the VIP setup described to Vivek, made by KLIP-TPE's reducer
(``klip_tpe.instruments.generic.make_reducer``, ``PartitionedReducer.reduce_config``) on the binned
frames ``vip_check.py`` wrote, so that the two post-processings start from the same numbers.  Each
annulus is one reduction of both chops with the parameters of ``mirror_setup.py``: bin 1 (the frames
are binned already), no high-pass, no frame cut (no quality tags), no mean subtraction unless asked, every other
frame a reference (least rotation as the pyNOMIC winners, most rotation 360 deg), each chop's KL
modes and sectors, the frames' plain mean (``comb_type`` "mean") and the chops' equal-weight mean.

Usage
-----
python3 klip_tpe_mirror.py --set NAME BINNED_A BINNED_B ANGLES_A ANGLES_B [--set ...] --out OUT_DIR
    [--temp-mean] [--spat-mean]

Parameters
----------
--set NAME BINNED_A BINNED_B ANGLES_A ANGLES_B : str
    A frame set: a short name, the chop A and chop B binned cubes (FITS, shape (m, ny, nx), the star at
    ((nx-1)/2, (ny-1)/2)) and their angles (FITS, degrees).  Repeat per set.
--out OUT_DIR : str
    New folder for the outputs; it must not exist.
--temp-mean : flag
    Subtract the references' mean frame first (``temp_mean``).
--spat-mean : flag
    Subtract each frame's own mean over the zone first (``spat_mean``).

Returns
-------
None
    Writes ``<NAME>_klip_tpe.fits`` per set (NaN outside the annuli) and ``versions.txt`` (with the mean
    flags) to OUT_DIR.

Notes
-----
Needs klip-tpe importable (run from its e9123c2 checkout with ``PYTHONPATH``, the version of the
Procyon_4 pipeline-test runs).
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_setup as ms  # noqa: E402
from vip_check import annulus_mask  # noqa: E402

#: The chops' partition names.
PARTS = {"A": "left_A", "B": "left_B"}


def reduce_set(cube_a, cube_b, ang_a, ang_b, spat_mean=False, temp_mean=False):
    """Reduce one frame set's annuli with KLIP-TPE's reducer.

    Parameters
    ----------
    cube_a, cube_b : ndarray, shape (m, ny, nx)
        The chops' binned frames.
    ang_a, ang_b : ndarray, shape (m,)
        Their angles, degrees.
    spat_mean, temp_mean : bool, default False
        KLIP-TPE's mean flags.

    Returns
    -------
    image : ndarray, shape (ny, nx)
        The chops' mean, NaN outside the annuli.
    """
    from klip_tpe.instruments.generic import load_cube, make_reducer
    from klip_tpe.space import Config
    # klip-tpe's datasets need a PSF template for their injection model; no source is injected here,
    # so a Gaussian of the runs' FWHM serves
    yy, xx = np.mgrid[0:61, 0:61]
    psf = np.exp(-4.0 * np.log(2.0) * ((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / ms.FWHM_PX ** 2)
    ds = {PARTS["A"]: load_cube(cube_a, ang_a, psf, name=PARTS["A"], tags=None),
          PARTS["B"]: load_cube(cube_b, ang_b, psf, name=PARTS["B"], tags=None)}
    red = make_reducer(ds, ms.PXSCALE, 11.1e-6, 8.4, fwhm_px=ms.FWHM_PX, weighting="equal", max_workers=2,
                       pool="threads", n_min_ref=10, log=lambda s: None)
    ny, nx = cube_a.shape[1:]
    image = np.full((ny, nx), np.nan)
    for name, inner, outer, angsep, chops in ms.ANNULI:
        common = {"inrad": inner, "outrad": outer - 1e-3, "bin": 1, "filter": 0, "angsep": angsep,
                  "anglemax": 360.0, "spat_mean": bool(spat_mean), "temp_mean": bool(temp_mean), "comb_type": "mean",
                  "corr_thresh": 0.0, "noise_max": 3.0, "coronoise_max": 3.0, "fast": False}
        per = {PARTS[c]: dict(common, k_klip=k, n_ang=n) for c, (k, n) in chops.items()}
        cfg = Config(params=dict(common), per_partition=per, selected=list(per), x=np.zeros(0))
        ev = red.reduce_config(cfg, None, False, f"mirror_{name.replace(' ', '')}")
        m = annulus_mask((ny, nx), inner, outer)
        image[m] = np.asarray(ev.image)[m]
    return image


def main(argv=None):
    """Reduce each set; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the outputs listed in the module docstring.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", nargs=5, action="append", required=True,
                    metavar=("NAME", "BINNED_A", "BINNED_B", "ANGLES_A", "ANGLES_B"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--temp-mean", action="store_true")
    ap.add_argument("--spat-mean", action="store_true")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    os.makedirs(a.out)
    import klip_tpe
    with open(os.path.join(a.out, "versions.txt"), "w") as f:
        f.write(f"klip_tpe from {os.path.dirname(klip_tpe.__file__)}\nnumpy {np.__version__}\n"
                f"spat_mean {a.spat_mean}\ntemp_mean {a.temp_mean}\n")
    for name, ca, cb, aa, ab in a.set:
        arrays = [np.asarray(fits.getdata(p), np.float32) for p in (ca, cb)]
        angles = [np.asarray(fits.getdata(p), float).ravel() for p in (aa, ab)]
        img = reduce_set(arrays[0], arrays[1], angles[0], angles[1], a.spat_mean, a.temp_mean)
        fits.writeto(os.path.join(a.out, f"{name}_klip_tpe.fits"), img.astype(np.float32))
        print(f"{name}: reduced, {arrays[0].shape[0]} and {arrays[1].shape[0]} binned frames", flush=True)


if __name__ == "__main__":
    main()
