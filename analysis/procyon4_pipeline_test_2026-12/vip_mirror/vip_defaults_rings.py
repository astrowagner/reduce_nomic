"""Measure the rings at 1.5-2.5" in VIP reductions with VIP's defaults, and with one default changed at a time.

Vivek reduced his frames with VIP's defaults and sees no rings, where the runs' parameters (and the mirror
test's VIP reductions with them) do.  This reduces one chop of the mirror test's 300 px cuts (388 frames,
no binning) with VIP 2.1.2 and measures, over 1.5-2.5", the ring rms (the rms of the azimuthal mean in 1 px
rings about the star) and the robust standard deviation of the pixels.  Variants:

* ``annular_defaults``: ``pca_annular`` with its defaults (``ncomp`` 1, ``asize`` 4 px, ``fwhm`` 4 px,
  ``delta_rot`` (0.1, 1), ``n_segments`` 1, ``scaling`` None, ``max_frames_lib`` 200, median combination);
* ``annular_k20``: the same with ``ncomp`` 20, about the KL modes of the runs' winners at 1.5-2.5";
* ``annular_hp25``: the same after a 25 px box high-pass of each frame, as the IDL port winners' filter;
* ``annular_temp_mean``: the same with ``scaling='temp-mean'``;
* ``fullframe_defaults``: full-frame ``pca`` with its defaults (``ncomp`` 1, median combination).

Every variant derotates about the star (``cxy``) and starts its annuli at 80 px (``radius_int``), which
leaves the annuli measured unchanged and skips those inside.

Usage
-----
VIP_PYTHON vip_defaults_rings.py INPUT_DIR OUT_DIR [--sets pyNOMIC,IDL_port] [--chops A]
    [--variants annular_defaults,annular_k20,annular_hp25,annular_temp_mean,fullframe_defaults]

Parameters
----------
INPUT_DIR : str
    The mirror test's ``inputs_crop300`` folder (``<set>_chop<C>_cube_crop300.fits`` and
    ``<set>_chop<C>_angles.fits``; the star at (149.5, 149.5)).
OUT_DIR : str
    New folder for the outputs; it must not exist.
--sets : str, default "pyNOMIC,IDL_port"
    Frame sets.
--chops : str, default "A"
    Chops, each reduced alone.
--variants : str, default all five
    Variants, from the list above.

Returns
-------
None
    Writes to OUT_DIR ``<set>_chop<C>_<variant>.fits`` (the final image, float32), ``summary.txt`` (per set,
    chop and variant: ring rms and robust standard deviation over 1.5-2.5" with 2 px left off each edge, in
    units of the stellar peak, their ratio, and the seconds the reduction took), ``versions.txt`` and
    ``command.txt``.  Prints each summary line.
"""
import argparse
import os
import sys
import time

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import mirror_rings as mr  # noqa: E402

#: The annulus measured, px (1.50-2.50").
R_IN, R_OUT = 83.80, 139.66
#: First radius reduced, px.
RADIUS_INT = 80
#: Width of the box high-pass, px.
HP_BOX = 25
#: Variants, in order.
VARIANTS = ("annular_defaults", "annular_k20", "annular_hp25", "annular_temp_mean", "fullframe_defaults")


def highpass_box(cube, size=HP_BOX):
    """Subtract from each frame its mean over a square box.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The frames.
    size : int, default HP_BOX
        Width of the box, px.

    Returns
    -------
    out : ndarray, shape (n, ny, nx)
        The high-passed frames, float64.
    """
    from scipy import ndimage
    c = np.asarray(cube, float)
    return c - ndimage.uniform_filter(c, size=(1, size, size), mode="nearest")


def reduce_variant(vip, cube, angles, variant, star):
    """Reduce one chop's frames with one variant.

    Parameters
    ----------
    vip : module
        ``vip_hci``.
    cube : ndarray, shape (n, ny, nx)
        The frames, the star at ``star``.
    angles : ndarray, shape (n,)
        Their parallactic angles, degrees, as given.
    variant : str
        One of ``VARIANTS``.
    star : tuple of 2 float
        The star's (x, y), px.

    Returns
    -------
    image : ndarray, shape (ny, nx)
        The final image.
    """
    if variant == "fullframe_defaults":
        return np.asarray(vip.psfsub.pca(np.asarray(cube, float), angles, ncomp=1, verbose=False, cxy=star), float)
    kw = dict(radius_int=RADIUS_INT, verbose=False, nproc=2, cxy=star)
    c = np.asarray(cube, float)
    if variant == "annular_k20":
        kw["ncomp"] = 20
    elif variant == "annular_hp25":
        c = highpass_box(c)
    elif variant == "annular_temp_mean":
        kw["scaling"] = "temp-mean"
    elif variant != "annular_defaults":
        raise ValueError(variant)
    return np.asarray(vip.psfsub.pca_annular(c, angles, **kw), float)


def main(argv=None):
    """Reduce and measure; see the module docstring.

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
    ap.add_argument("--sets", default="pyNOMIC,IDL_port")
    ap.add_argument("--chops", default="A")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args(argv)
    variants = a.variants.split(",")
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        ap.error(f"unknown variants {bad}")
    if os.path.exists(a.out_dir):
        ap.error(f"{a.out_dir} exists")
    import vip_hci as vip
    import scipy
    os.makedirs(a.out_dir)
    with open(os.path.join(a.out_dir, "command.txt"), "w") as f:
        f.write(" ".join([sys.executable, os.path.abspath(__file__)] + sys.argv[1:]) + "\n")
    with open(os.path.join(a.out_dir, "versions.txt"), "w") as f:
        f.write(f"vip_hci {vip.__version__}\nnumpy {np.__version__}\nscipy {scipy.__version__}\n")
    lines = ["# ring rms and robust sd over 1.50-2.50\" (2 px off each edge), units of the stellar peak",
             "# set       chop  variant               ring_rms   robust_sd  ring/sd  seconds"]
    for s in a.sets.split(","):
        for ch in a.chops.split(","):
            cube = np.asarray(fits.getdata(os.path.join(a.input_dir, f"{s}_chop{ch}_cube_crop300.fits")), float)
            ang = np.asarray(fits.getdata(os.path.join(a.input_dir, f"{s}_chop{ch}_angles.fits")), float)
            star = ((cube.shape[2] - 1) / 2.0, (cube.shape[1] - 1) / 2.0)
            for v in variants:
                t0 = time.time()
                img = reduce_variant(vip, cube, ang, v, star)
                dt = time.time() - t0
                ring, rsd = mr.ring_measures(img, R_IN, R_OUT)
                fits.writeto(os.path.join(a.out_dir, f"{s}_chop{ch}_{v}.fits"), img.astype(np.float32))
                lines.append(f"{s:10s} {ch:>4s}  {v:20s}  {ring:9.3e}  {rsd:9.3e}  {ring / rsd:7.3f}  {dt:7.1f}")
                print(lines[-1], flush=True)
                with open(os.path.join(a.out_dir, "summary.txt"), "w") as f:
                    f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
