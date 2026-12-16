"""Reduce two-chop frame sets with VIP's annular PCA under the mirror test's simple setup.

This is the setup described to Vivek for his own VIP run, carried out here so that it can be
checked against KLIP-TPE's reducer on the same binned frames (``klip_tpe_mirror.py``).  Each chop is
binned with ``vip_hci.preproc.cube_subsample`` (mean, 16 frames) and the frames it leaves over
averaged into a short last bin, as KLIP-TPE does (``--drop-short-bin`` leaves them out, as
``cube_subsample`` alone does), each annulus reduced with
``vip_hci.psfsub.pca_annular`` (``scaling=None`` unless ``--scaling`` says otherwise, every other frame a
reference, the residual frames turned about the star with bilinear interpolation and averaged), and the
chops averaged.  The parameters are those of ``mirror_setup.py``.

Usage
-----
python3 vip_check.py --set NAME CUBE_A CUBE_B ANGLES_A ANGLES_B [--set ...] --out OUT_DIR [--drop-short-bin]
    [--scaling {none,temp-mean,spat-mean}]

Parameters
----------
--set NAME CUBE_A CUBE_B ANGLES_A ANGLES_B : str
    A frame set: a short name, the chop A and chop B cubes (FITS, shape (n, ny, nx), ny and nx even,
    the star at ((nx-1)/2, (ny-1)/2), frames in time order) and their angles (FITS, degrees, one per
    frame, turning each frame counter-clockwise to north up).  Repeat per set.
--out OUT_DIR : str
    New folder for the outputs; it must not exist.
--drop-short-bin : flag
    Leave out the frames after the last full bin, in place of averaging them into a short last bin.
--scaling : {"none", "temp-mean", "spat-mean"}, default "none"
    ``pca_annular``'s ``scaling``: "temp-mean" subtracts each pixel's mean over all the chop's binned
    frames from each sector before the references are chosen, "spat-mean" each frame's mean over the
    sector.

Returns
-------
None
    Writes to OUT_DIR, per set: ``<NAME>_binned_chopA.fits`` and ``_chopB.fits`` (the binned frames,
    shape (m, ny, nx) with m = ceil(n / 16), or n // 16 with ``--drop-short-bin``),
    ``<NAME>_binned_angles_chopA.fits`` and ``_chopB.fits``,
    ``<NAME>_vip_chopA.fits`` and ``_chopB.fits`` (each chop's image, NaN outside the annuli) and
    ``<NAME>_vip.fits`` (the chops' mean); and ``versions.txt`` (with the scaling).
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_setup as ms  # noqa: E402


def annulus_mask(shape, inner, outer):
    """Return the pixels of an annulus about (nx/2, ny/2), VIP's and KLIP-TPE's zone center.

    Parameters
    ----------
    shape : tuple of int
        (ny, nx).
    inner, outer : float
        Radii, px; ``inner <= r < outer``.

    Returns
    -------
    mask : ndarray of bool, shape (ny, nx)
        True inside the annulus.
    """
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - nx / 2.0, yy - ny / 2.0)
    return (r >= inner) & (r < outer)


def reduce_chop(cube, angles, chop, short_bin=True, scaling=None):
    """Bin one chop and reduce each annulus with VIP.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The chop's frames.
    angles : ndarray, shape (n,)
        Their angles, degrees.
    chop : {"A", "B"}
        Which chop, for its KL modes and sectors.
    short_bin : bool, default True
        Whether the frames after the last full bin make a short last bin (their mean and their
        angles' mean), as in KLIP-TPE.
    scaling : {None, "temp-mean", "spat-mean"}, default None
        ``pca_annular``'s ``scaling``.

    Returns
    -------
    binned : ndarray, shape (m, ny, nx)
        The binned frames, m = ceil(n / 16) with ``short_bin``, else n // 16.
    bangles : ndarray, shape (m,)
        Their angles.
    image : ndarray, shape (ny, nx)
        The chop's image, NaN outside the annuli.
    """
    import vip_hci as vip
    binned, bangles = vip.preproc.cube_subsample(cube, ms.BIN, mode="mean", parallactic=angles, verbose=False)
    left = cube.shape[0] - binned.shape[0] * ms.BIN
    if short_bin and left:
        binned = np.concatenate([binned, cube[-left:].mean(axis=0)[None]])
        bangles = np.append(bangles, np.mean(angles[-left:]))
    # the float32 values KLIP-TPE reads back, so that both reductions start from the same numbers
    binned = binned.astype(np.float32).astype(float)
    ny, nx = binned.shape[1:]
    star = ((nx - 1) / 2.0, (ny - 1) / 2.0)
    image = np.full((ny, nx), np.nan)
    for name, inner, outer, angsep, chops in ms.ANNULI:
        k, nseg = chops[chop]
        frame = vip.psfsub.pca_annular(
            binned, bangles, radius_int=int(inner), asize=int(outer - inner), fwhm=ms.FWHM_PX,
            n_segments=nseg, theta_init=0, delta_rot=ms.vip_delta_rot(inner, outer, angsep), ncomp=k,
            scaling=scaling, svd_mode="lapack", min_frames_lib=2, max_frames_lib=1000,
            imlib="skimage", interpolation="bilinear", collapse="mean", verbose=False, nproc=1, cxy=star)
        m = annulus_mask((ny, nx), inner, outer)
        image[m] = frame[m]
    return binned, bangles, image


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
                    metavar=("NAME", "CUBE_A", "CUBE_B", "ANGLES_A", "ANGLES_B"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-short-bin", action="store_true")
    ap.add_argument("--scaling", choices=("none", "temp-mean", "spat-mean"), default="none")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    os.makedirs(a.out)
    import vip_hci
    import skimage
    with open(os.path.join(a.out, "versions.txt"), "w") as f:
        f.write(f"vip_hci {vip_hci.__version__}\nnumpy {np.__version__}\nscikit-image {skimage.__version__}\n"
                f"scaling {a.scaling}\n")
    for name, cube_a, cube_b, ang_a, ang_b in a.set:
        imgs = []
        for chop, cpath, apath in (("A", cube_a, ang_a), ("B", cube_b, ang_b)):
            cube = np.asarray(fits.getdata(cpath), float)
            ang = np.asarray(fits.getdata(apath), float).ravel()
            if cube.shape[0] != ang.size or cube.shape[1] % 2 or cube.shape[2] % 2:
                ap.error(f"{cpath}: {cube.shape} with {ang.size} angles (frames must match, sides be even)")
            binned, bangles, img = reduce_chop(cube, ang, chop, short_bin=not a.drop_short_bin,
                                               scaling=None if a.scaling == "none" else a.scaling)
            fits.writeto(os.path.join(a.out, f"{name}_binned_chop{chop}.fits"), binned.astype(np.float32))
            fits.writeto(os.path.join(a.out, f"{name}_binned_angles_chop{chop}.fits"), np.asarray(bangles, float))
            fits.writeto(os.path.join(a.out, f"{name}_vip_chop{chop}.fits"), img.astype(np.float32))
            imgs.append(img)
            print(f"{name} chop {chop}: {cube.shape[0]} frames binned to {binned.shape[0]}", flush=True)
        fits.writeto(os.path.join(a.out, f"{name}_vip.fits"), (0.5 * (imgs[0] + imgs[1])).astype(np.float32))


if __name__ == "__main__":
    main()
