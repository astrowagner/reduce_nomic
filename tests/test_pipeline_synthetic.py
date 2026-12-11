"""End-to-end test of the pipeline on a synthetic night with a chopping star."""
import json
import os

import numpy as np
from astropy.io import fits

from reduce_nomic import idl
from reduce_nomic.config import load_settings
from reduce_nomic.pipeline import reduce


def make_night(root, n=240, period=6, star=((150.3, 192.6), (152.1, 320.4)), fwhm=15.0, seed=3):
    """Write a synthetic NOMIC night and a master bad-pixel map under ``root``.

    Parameters
    ----------
    root : str
        Archive root to create.
    n : int, default 240
        Number of raw frames.
    period : int, default 6
        Frames per chop position.
    star : tuple of tuple of float, default ((150.3, 192.6), (152.1, 320.4))
        ``(x, y)`` of the star in chop A and chop B, in detector pixels, mid-channel so that the
        NaN channel edges stay clear of the core.
    fwhm : float, default 15.0
        Star FWHM in pixels.
    seed : int, default 3
        Random seed of the noise.

    Returns
    -------
    angles : ndarray, shape (n,)
        The parallactic angle written to each frame, in degrees.
    """
    rng = np.random.default_rng(seed)
    raw = os.path.join(root, "Fake_1", "raw")
    os.makedirs(raw)
    os.makedirs(os.path.join(root, "calib"))
    bad = np.ones((512, 512), np.float32)
    bad[rng.integers(70, 512, 40), rng.integers(0, 512, 40)] = 0
    fits.PrimaryHDU(bad).writeto(os.path.join(root, "calib", "master_badmap_2022.fits"))
    yy, xx = np.mgrid[0:512, 0:512]
    sd = fwhm / 2.3548
    angles = np.linspace(-20, 25, n)
    for i in range(n):
        x0, y0 = star[(i // period) % 2]
        img = 9000 + 3 * xx / 512 + rng.normal(0, 20, (512, 512))
        img += 30000 * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / sd ** 2)
        h = fits.Header()
        h["LBT_PARA"] = float(angles[i])
        h["EXPTIME"] = 0.0824
        h["DATE-OBS"] = "2023-01-01"
        h["TIME-END"] = f"05:{i // 60:02d}:{i % 60:02d}.000"
        h["OBJNAME"] = "fake star"
        fits.PrimaryHDU(img.astype(np.float32), header=h).writeto(os.path.join(raw, f"n_230101_{i:06d}.fits"))
    return angles


def test_synthetic_night(tmp_path):
    """Reduce a synthetic night and check the products: centering, peak, angles, and the frame tags."""
    root = str(tmp_path / "archive")
    make_night(root)
    st = load_settings("Fake_1", nights_json=str(tmp_path / "none.json"), overrides={
        "archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0,
        "pre_corr_thresh_1": 0.5, "pre_corr_thresh_2": 0.5, "corr_thresh_1": 0.5, "corr_thresh_2": 0.5,
        "pre_noise_thresh_1": 3, "pre_noise_thresh_2": 3, "noise_thresh_1": 3, "noise_thresh_2": 3,
        "pre_peak_thresh_1": 0.5, "pre_peak_thresh_2": 0.5, "peak_thresh_1": 0.5, "peak_thresh_2": 0.5})
    out = str(tmp_path / "out")
    summary = reduce(st, "left", workers=2, out_dir=out)
    for cn in (1, 2):
        cube = fits.getdata(os.path.join(out, f"Fake_1_left_cube{cn}_align_cen_clean_bin.fits"))
        ang = fits.getdata(os.path.join(out, f"Fake_1_left_angles{cn}_clean_bin.fits"))
        psf = fits.getdata(os.path.join(out, f"Fake_1_left_cube{cn}_align_cen_clean_median_PSF.fits"))
        assert cube.shape[1:] == (1000, 1000) and cube.shape[0] == ang.size >= 2
        assert np.all(np.diff(ang) > 0)
        xc, yc = idl.cntrd(np.nan_to_num(psf.astype(float)), 499, 499, 15.0)
        assert abs(xc - 499.5) < 0.3 and abs(yc - 499.5) < 0.3, (xc, yc)
        assert np.isclose(np.nanmax(psf), 1.0, atol=0.05)
    assert summary["cubes"][1]["final"] >= 2
    assert json.load(open(os.path.join(out, "Fake_1_left_summary.json")))["n_raw"] == 240
    from astropy.table import Table
    for cn in (1, 2):
        every = fits.getdata(os.path.join(out, f"Fake_1_left_cube{cn}_align_cen_bin.fits"))
        clean = fits.getdata(os.path.join(out, f"Fake_1_left_cube{cn}_align_cen_clean_bin.fits"))
        ang = fits.getdata(os.path.join(out, f"Fake_1_left_angles{cn}_bin.fits"))
        tags = Table.read(os.path.join(out, f"Fake_1_left_frametags{cn}_bin.fits"))
        csv_rows = open(os.path.join(out, f"Fake_1_left_frametags{cn}_bin.csv")).read().splitlines()
        assert every.shape[0] == ang.size == len(tags) == len(csv_rows) - 1 == summary["cubes"][cn]["binned"]
        assert csv_rows[0].split(",")[:6] == ["frame", "angle_deg", "exptime_s", "corrs", "noises", "coronoise"]
        keep = np.asarray(tags["idl_clean_keep"], bool)
        assert keep.sum() == clean.shape[0]
        assert np.array_equal(every[keep], clean, equal_nan=True)
        assert np.all((tags["corrs"] > 0) & (tags["corrs"] <= 1.0001))
        assert np.isclose(np.median(tags["noises"]), 1.0) and np.isclose(np.median(tags["coronoise"]), 1.0)
        assert np.allclose(tags["angle_deg"], ang)


def test_synthetic_night_display_and_refusal(tmp_path, monkeypatch):
    """Check that the display writes its PNG and GIF and that a second run refuses to overwrite outputs."""
    monkeypatch.delenv("DISPLAY", raising=False)
    root = str(tmp_path / "archive")
    make_night(root, n=120)
    over = {"archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0, "display": True,
            "pre_corr_thresh_1": 0.5, "pre_corr_thresh_2": 0.5, "corr_thresh_1": 0.5, "corr_thresh_2": 0.5,
            "pre_noise_thresh_1": 3, "pre_noise_thresh_2": 3, "noise_thresh_1": 3, "noise_thresh_2": 3,
            "pre_peak_thresh_1": 0.5, "pre_peak_thresh_2": 0.5, "peak_thresh_1": 0.5, "peak_thresh_2": 0.5}
    st = load_settings("Fake_1", nights_json=str(tmp_path / "none.json"), overrides=over)
    out = str(tmp_path / "out")
    reduce(st, "left", workers=2, out_dir=out)
    png = os.path.join(out, "Fake_1_left_display.png")
    assert os.path.getsize(png) > 10000
    from PIL import Image
    with Image.open(os.path.join(out, "Fake_1_left_display.gif")) as gif:
        assert getattr(gif, "n_frames", 1) >= 2 and gif.size[0] == 900
    import pytest
    with pytest.raises(FileExistsError):
        reduce(st, "left", workers=2, out_dir=out)


def test_work_lock_refuses_second_run(tmp_path):
    """Check that a run refuses to start while another holds the work folder's lock."""
    import fcntl
    import pytest
    root = str(tmp_path / "archive")
    make_night(root, n=60)
    work = tmp_path / "work"
    work.mkdir()
    held = open(work / "lock", "a")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    st = load_settings("Fake_1", nights_json=str(tmp_path / "none.json"), overrides={"archive": root, "obj": "fakestar"})
    with pytest.raises(RuntimeError, match="another run"):
        reduce(st, "left", workers=1, out_dir=str(tmp_path / "out"), work_dir=str(work))


def test_display_changes_no_product(tmp_path, monkeypatch):
    """Check that the products are bit-identical with and without the live display."""
    import glob
    monkeypatch.delenv("DISPLAY", raising=False)
    root = str(tmp_path / "archive")
    make_night(root, n=240)
    outs = {}
    for disp in (False, True):
        over = {"archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0, "display": disp}
        for cn in (1, 2):
            for pre in ("pre_", ""):
                over.update({f"{pre}corr_thresh_{cn}": 0.5, f"{pre}noise_thresh_{cn}": 3, f"{pre}peak_thresh_{cn}": 0.5})
        st = load_settings("Fake_1", nights_json=str(tmp_path / "none.json"), overrides=over)
        outs[disp] = str(tmp_path / f"out_display_{disp}")
        reduce(st, "left", workers=2, out_dir=outs[disp])
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(outs[False], "*.fits")))
    # badmap, and per chop: the clean cube, two median PSFs and clean angles (the IDL products),
    # and every binned frame's cube, angles and frame tags
    assert len(names) == 15
    for name in names:
        a = fits.getdata(os.path.join(outs[False], name))
        b = fits.getdata(os.path.join(outs[True], name))
        if a.dtype.names:                                  # a table (the frame tags)
            assert a.dtype.names == b.dtype.names and len(a) == len(b), name
            for col in a.dtype.names:
                assert np.array_equal(a[col], b[col], equal_nan=a[col].dtype.kind == "f"), (name, col)
        else:
            assert a.shape == b.shape and np.array_equal(a, b, equal_nan=True), name
    for f in glob.glob(os.path.join(outs[False], "*.csv")):
        assert open(f).read() == open(os.path.join(outs[True], os.path.basename(f))).read(), f


def test_record_frames_changes_no_product(tmp_path):
    """Check that the frame record changes no product and agrees with the bins: counts, angles and exposures."""
    import csv
    import hashlib
    from reduce_nomic.angles import mean_angle
    from reduce_nomic.pipeline import planned_outputs
    root = str(tmp_path / "archive")
    make_night(root, n=240)
    outs = {}
    for rec in (False, True):
        over = {"archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0, "record_frames": rec}
        for cn in (1, 2):
            for pre in ("pre_", ""):
                over.update({f"{pre}corr_thresh_{cn}": 0.5, f"{pre}noise_thresh_{cn}": 3, f"{pre}peak_thresh_{cn}": 0.5})
        over["pre_noise_thresh_1"] = 1.0005        # a tight pre-clean noise cut, so that some frames are rejected
        st = load_settings("Fake_1", nights_json=str(tmp_path / "none.json"), overrides=over)
        outs[rec] = str(tmp_path / f"out_record_{rec}")
        reduce(st, "left", workers=2, out_dir=outs[rec])
    for name in planned_outputs("Fake_1_left"):
        a, b = (os.path.join(outs[k], name) for k in (False, True))
        if name.endswith("summary.json"):
            sa, sb = json.load(open(a)), json.load(open(b))
            sa.pop("elapsed_s"), sb.pop("elapsed_s")
            assert sa == sb
        else:
            assert hashlib.sha256(open(a, "rb").read()).digest() == hashlib.sha256(open(b, "rb").read()).digest(), name
    assert not os.path.exists(os.path.join(outs[False], "Fake_1_left_frames1.csv"))
    summary = json.load(open(os.path.join(outs[True], "Fake_1_left_summary.json")))
    for cn in (1, 2):
        rows = list(csv.DictReader(open(os.path.join(outs[True], f"Fake_1_left_frames{cn}.csv"))))
        v = summary["cubes"][str(cn)]
        assert len(rows) == v["frames_in"]
        kept = [r for r in rows if r["kept"] == "1"]
        assert len(kept) == v["frames_in"] - v["pre_clean_bad"] and (cn == 2 or v["pre_clean_bad"] > 0)
        assert all(int(r["frame_first"]) <= int(r["frame_last"]) for r in rows)
        assert [int(r["row"]) for r in rows] == sorted(int(r["row"]) for r in rows)
        bins = sorted({int(r["bin"]) for r in kept})
        assert bins == list(range(v["binned"])) and all(r["bin"] == "-1" for r in rows if r["kept"] == "0")
        ang = fits.getdata(os.path.join(outs[True], f"Fake_1_left_angles{cn}_bin.fits"))
        tags = list(csv.DictReader(open(os.path.join(outs[True], f"Fake_1_left_frametags{cn}_bin.csv"))))
        for b in bins:
            grp = [r for r in kept if int(r["bin"]) == b]
            assert abs(mean_angle([float(r["angle"]) for r in grp]) - ang[b]) < 1e-9
            assert abs(sum(float(r["exptime"]) for r in grp) - float(tags[b]["exptime_s"])) < 1e-9
