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


def make_record(root, pre, n=60, per_chunk=10, per_bin=4):
    """Write a port frame record and summary that cover make_pynomic's frames, as rerun_port_record_frames.sh would.

    Parameters
    ----------
    root : str
        Folder to create, the port reduction's reduced_py.
    pre : str
        The products' prefix, <night>_<side>.
    n : int, default 60
        make_pynomic's frame count: frame 1000 + 2 i, chop B for even i, chop A for odd i.
    per_chunk : int, default 10
        Frames of one chop position per port chunk.
    per_bin : int, default 4
        Kept frames per bin.

    Returns
    -------
    expect : dict of int to list of list of int
        For each chop position, each bin's frame numbers that pyNOMIC has, in order.
    """
    os.makedirs(root)
    reject = {1: {3, 14, 25}, 2: {0, 21}}
    clean_bad = {1: [1], 2: []}
    expect, binned = {}, {}
    for cn in (1, 2):
        nums = [1000 + 2 * i for i in range(n) if (i % 2 == 1) == (cn == 1)]
        rows, b, expect[cn] = [], -1, []
        extra = [5000] if cn == 1 else [6000]            # a frame pyNOMIC lacks: rejected in A, kept in B
        allnums = nums[:12] + extra + nums[12:]
        for pos, num in enumerate(allnums):
            c, i = divmod(pos, per_chunk)
            kept = int(not (pos in reject[cn] or num == 5000))
            rows.append({"row": 2 * pos + (cn == 2), "chunk": c, "index": i, "frame_first": num, "frame_last": num + 1,
                         "inum": f"{num + 2:06d}", "kept": kept})
        for c in sorted({r["chunk"] for r in rows}):
            k = 0
            for r in rows:
                if r["chunk"] == c and r["kept"]:
                    if k % per_bin == 0:
                        b += 1
                        expect[cn].append([])
                    r["bin"] = b
                    if r["frame_first"] != 6000:
                        expect[cn][-1].append(r["frame_first"])
                    k += 1
        binned[cn] = b + 1
        with open(os.path.join(root, f"{pre}_frames{cn}.csv"), "w") as fh:
            fh.write("row,chunk,index,frame_first,frame_last,inum,coadd,angle,exptime,kept,bin,corr,noise,peak\n")
            for r in rows:
                fh.write(f"{r['row']},{r['chunk']},{r['index']},{r['frame_first']},{r['frame_last']},{r['inum']},2,0.0,"
                         f"0.16,{r['kept']},{r.get('bin', -1)},1.0,1.0,1.0\n")
    with open(os.path.join(root, f"{pre}_summary.json"), "w") as fh:
        json.dump({"cubes": {str(cn): {"binned": binned[cn], "clean_bad": clean_bad[cn]} for cn in (1, 2)}}, fh)
    return expect


def test_same_frames_as_port(tmp_path):
    mod = load_module()
    from reduce_nomic import binning
    from reduce_nomic.angles import mean_angle
    root = str(tmp_path / "Fake_pyNOMIC_test")
    angles = make_pynomic(root)
    port = str(tmp_path / "port" / "reduced_py")
    expect = make_record(port, "Fake_1_left")
    archive = str(tmp_path / "NOMIC")
    os.makedirs(archive)
    args = [root, archive, "Fake_same", "--settings-night", "Fake_1", "--workers", "2", "--commit", "test",
            "--same-frames-as", port, "--min-matched", "0.9"]
    for s in SETS:
        args += ["--set", s]
    assert mod.main(args) == 0
    red = os.path.join(archive, "Fake_same", "reduced_py")
    summ = json.load(open(os.path.join(red, "Fake_same_left_summary.json")))
    sf = summ["same_frames"]
    assert sf["match_key"] == "frame_first" and sf["match_counts"]["frame_first"] == 60
    assert sf["match_counts"]["inum"] < 60
    num_angle = {1000 + 2 * i: angles[i] for i in range(60)}
    for cn in (1, 2):
        v, st = summ["cubes"][str(cn)], sf["cubes"][str(cn)]
        assert st["bins"] == v["binned"] == len(expect[cn])
        assert v["clean_bad"] == ([1] if cn == 1 else []) and v["final"] == v["binned"] - (cn == 1)
        assert st["unmatched_kept"] == ([] if cn == 1 else [6000])
        assert st["pynomic_frames_not_in_record"] == 0
        assert v["pre_clean_bad"] == (4 if cn == 1 else 3)    # rejected rows, and the kept frame pyNOMIC lacks
        ang = fits.getdata(os.path.join(red, f"Fake_same_left_angles{cn}_bin.fits"))
        for b, nums in enumerate(expect[cn]):
            assert abs(ang[b] - mean_angle([num_angle[k] for k in nums])) < 1e-9
        every = fits.getdata(os.path.join(red, f"Fake_same_left_cube{cn}_align_cen_bin.fits"))
        clean = fits.getdata(os.path.join(red, f"Fake_same_left_cube{cn}_align_cen_clean_bin.fits"))
        keep = [b for b in range(every.shape[0]) if not (cn == 1 and b == 1)]
        assert np.array_equal(every[keep], clean, equal_nan=True)
    # one bin's frame, as the port bins: the IDL median of its placed, peak-scaled frames
    st = {"radius": 64, "pre_peak_scale": 1, "prebin": 5, "prebin_type": "median"}
    meta = mod.read_meta(root)
    rec = mod.read_frame_record(os.path.join(port, "Fake_1_left_frames1.csv"))
    key, where, _ = mod.match_frames({1: rec, 2: mod.read_frame_record(os.path.join(port, "Fake_1_left_frames2.csv"))},
                                     meta["frames"], meta["chops"])
    tasks, _ = mod.same_frame_tasks(rec, 1, where[1], meta, st, 4, 2, 0.9)
    res = mod.same_frames_chunk(tasks[0])
    files = [os.path.join(root, "aligned_cubic", f"aligned_n_230101_{k:06d}.fits") for k in expect[1][0]]
    cube = np.full((len(files), 128, 128), np.nan, np.float32)
    for j, f in enumerate(files):
        cube[j, 4:124, 2:126] = fits.getdata(f)
    cube /= np.nanmax(cube, axis=(1, 2))[:, None, None]
    assert res["bins"][0] == 0 and np.array_equal(res["binned"][0], binning.median_rows(cube, np.arange(len(files))).astype(np.float32),
                                                  equal_nan=True)
