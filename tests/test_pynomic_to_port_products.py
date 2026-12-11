"""Tests of analysis/procyon4_pipeline_test_2026-12/pynomic_to_port_products.py on a synthetic pyNOMIC folder."""
import importlib.util
import json
import os
import sys
from pathlib import PosixPath

import numpy as np
import pytest
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12", "pynomic_to_port_products.py")


def load_module():
    """Import the converter script as a module.

    Returns
    -------
    module : module
        ``pynomic_to_port_products``.
    """
    spec = importlib.util.spec_from_file_location("pynomic_to_port_products", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod                # so that its worker function pickles by name
    spec.loader.exec_module(mod)
    return mod


def make_pynomic(root, n=60, shape=(120, 124), fwhm=6.0, seed=5, swap_one=False):
    """Write a synthetic pyNOMIC output folder: aligned frames and the two npz files the converter reads.

    Parameters
    ----------
    root : str
        Folder to create.
    n : int, default 60
        Number of chop-subtracted frames, alternating CHOP_B and CHOP_A in time.
    shape : tuple of int, default (120, 124)
        (ny, nx) of each aligned frame; the star sits at ((nx - 1) / 2, (ny - 1) / 2).
    fwhm : float, default 6.0
        Star FWHM, pixels.
    seed : int, default 5
        Random seed of the noise.
    swap_one : bool, default False
        Give the chop-correction list a different frame number at one place, for the mismatch check.

    Returns
    -------
    angles : ndarray, shape (n,)
        The parallactic angle of each frame, degrees, in time order.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "aligned_cubic"))
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    sd = fwhm / 2.3548
    nums = 1000 + np.arange(n) * 2
    angles = np.linspace(-10, 20, n)
    labels = np.array(["CHOP_B" if i % 2 == 0 else "CHOP_A" for i in range(n)])
    for i, k in enumerate(nums):
        img = rng.normal(0, 5, shape) + 5000 * np.exp(-0.5 * ((xx - (nx - 1) / 2) ** 2 + (yy - (ny - 1) / 2) ** 2) / sd ** 2)
        img[:6, :] = np.nan                       # an edge past the detector, as in pyNOMIC's frames
        fits.PrimaryHDU(img).writeto(os.path.join(root, "aligned_cubic", f"aligned_n_230101_{k:06d}.fits"))
    al = np.empty(n, dtype=object)
    cc = np.empty(n, dtype=object)
    for i, k in enumerate(nums):
        al[i] = PosixPath("aligned") / f"aligned_n_230101_{k:06d}.fits"
        kk = k + 1 if (swap_one and i == n // 2) else k
        cc[i] = PosixPath("coadd") / f"n_230101_{kk:06d}.fits"
    head = np.zeros((27, n))
    head[1], head[2], head[9], head[10] = angles, 2459570.5 + np.arange(n) * 1e-5, 0.0823788, 2
    np.savez(os.path.join(root, "procyon_NOMIC_aligned_cubic.npz"), al, np.zeros((n, 2)), np.zeros((n, 7)),
             np.array(shape), np.array(1.0))
    np.savez(os.path.join(root, "procyon_NOMIC_chop_correction.npz"), cc, labels, head)
    return angles


SETS = ["radius=64", "frame_limit=20", "prebin=5", "pre_corr_thresh_1=0.5", "pre_corr_thresh_2=0.5",
        "corr_thresh_1=0.5", "corr_thresh_2=0.5", "pre_noise_thresh_1=3", "pre_noise_thresh_2=3", "noise_thresh_1=3",
        "noise_thresh_2=3", "pre_peak_thresh_1=0.5", "pre_peak_thresh_2=0.5", "peak_thresh_1=0.5", "peak_thresh_2=0.5"]


def test_pickled_strings_and_meta(tmp_path):
    """The file lists come out of the pickles in order, and a list that names other frames is refused."""
    mod = load_module()
    root = str(tmp_path / "py")
    angles = make_pynomic(root)
    meta = mod.read_meta(root)
    assert len(meta["files"]) == 60 and os.path.basename(meta["files"][0]) == "aligned_n_230101_001000.fits"
    assert np.allclose(meta["angles"], angles) and np.allclose(meta["exptimes"], 0.1647576)
    assert meta["chops"][:2].tolist() == ["CHOP_B", "CHOP_A"]
    bad = str(tmp_path / "bad")
    make_pynomic(bad, swap_one=True)
    with pytest.raises(SystemExit, match="not the same frames"):
        mod.read_meta(bad)


def test_convert_synthetic(tmp_path):
    """The products have the port's names, shape and center; counts and angles follow the chunks and pre-bins."""
    mod = load_module()
    root, archive = str(tmp_path / "py"), str(tmp_path / "archive")
    angles = make_pynomic(root)
    os.makedirs(archive)
    args = [root, archive, "Fake_pyNOMIC", "--settings-night", "Fake_1", "--workers", "2", "--commit", "test"]
    for s in SETS:
        args += ["--set", s]
    assert mod.main(args) == 0
    red = os.path.join(archive, "Fake_pyNOMIC", "reduced_py")
    summary = json.load(open(os.path.join(red, "Fake_pyNOMIC_left_summary.json")))
    assert summary["n_frames"] == 60 and summary["placement_dy_dx"] == [4, 2] and summary["chunks"] == 3
    for cn, start in ((1, 1), (2, 0)):              # chop A holds the odd rows, chop B the even ones
        every = fits.getdata(os.path.join(red, f"Fake_pyNOMIC_left_cube{cn}_align_cen_bin.fits"))
        head = fits.getheader(os.path.join(red, f"Fake_pyNOMIC_left_cube{cn}_align_cen_bin.fits"))
        ang = fits.getdata(os.path.join(red, f"Fake_pyNOMIC_left_angles{cn}_bin.fits"))
        psf = fits.getdata(os.path.join(red, f"Fake_pyNOMIC_left_cube{cn}_align_cen_clean_median_PSF.fits"))
        v = summary["cubes"][str(cn)]
        assert v["frames_in"] == 30 and v["pre_clean_bad"] == 0
        assert every.shape == (6, 128, 128) == (v["binned"], 128, 128)   # 3 chunks x 10 frames, bins of 5
        assert head["XCEN"] == 63.5 and head["YCEN"] == 63.5
        rows = np.arange(start, 60, 2)                                 # this chop's rows in time order
        expect = [angles[rows[i:i + 5]].mean() for i in range(0, 30, 5)]
        assert np.allclose(ang, expect)
        from reduce_nomic import idl
        xc, yc = idl.cntrd(np.nan_to_num(psf.astype(float)), 63, 63, 6.0)
        assert abs(xc - 63.5) < 0.2 and abs(yc - 63.5) < 0.2
        assert np.isclose(np.nanmax(every[0]), 1.0)
        assert np.isclose(v["exptime_all_s"], 30 * 0.1647576)
        assert all(abs(c[0] - 63.5) < 0.05 and abs(c[1] - 63.5) < 0.05 for c in v["centers"])  # measured, not applied
    with pytest.raises(SystemExit, match="already exist"):
        mod.main(args)
