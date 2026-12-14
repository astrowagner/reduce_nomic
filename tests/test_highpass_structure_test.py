"""Tests for the Procyon_4 high-pass structure test, ``highpass_structure_test.py``, and its frame-level check, ``frame_profile_scatter.py``.

Both scripts live in ``analysis/procyon4_pipeline_test_2026-12/highpass_test/``.  Their pieces are
checked against direct computations, and a small synthetic run checks the test's outputs and
``--reuse``.
"""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12", "highpass_test"))

import highpass_structure_test as hst  # noqa: E402


def test_box_sum_and_highpass_match_direct_sums():
    """The boxcar sums equal direct sums with zeros beyond the edges, and the high-pass subtracts their mean."""
    rng = np.random.default_rng(0)
    img = rng.normal(size=(23, 19))
    w, h = 5, 2
    pad = np.pad(img, h)
    direct = np.array([[pad[i:i + w, j:j + w].sum() for j in range(19)] for i in range(23)])
    assert np.allclose(hst.box_sum(img, w), direct)
    hp = hst.highpass(img, 4)                       # 4 is raised to 5
    inner = (img - direct / 25.0)[h:-h, h:-h]
    assert np.allclose(hp[h:-h, h:-h], inner, atol=1e-5) and np.all(hp[:h] == 0) and np.all(hp[:, -h:] == 0)
    assert np.array_equal(hst.highpass(img, 1), img.astype(np.float32))


def test_bin_groups_close_on_count_and_angle():
    """A bin closes at the frame count or when the angle span would pass the limit."""
    ang = np.array([0.0, 0.1, 0.2, 0.3, 5.0, 5.1, 5.2])
    assert hst.bin_groups(ang, 3, 1.0).tolist() == [0, 0, 0, 1, 2, 2, 2]
    assert hst.bin_groups(ang, 1, 1.0).tolist() == list(range(7))


def test_klip_sector_is_the_projection_on_the_references_modes():
    """Each residual is the frame minus its projection on its references' first k right singular vectors."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 300)) + 2 * rng.normal(size=(1, 300))
    ang = np.linspace(0, 60, 40)
    res = hst.klip_sector(x, ang, 4, 30.0, 3.0)
    for i in (0, 17, 39):
        d = np.abs(ang - ang[i])
        ref = np.flatnonzero((d >= 3.0) & (d <= 30.0) & (np.arange(40) != i))
        assert ref.size >= 10
        vt = np.linalg.svd(x[ref], full_matrices=False)[2][:4]
        assert np.allclose(res[i], x[i] - (x[i] @ vt.T) @ vt, atol=1e-9)


def test_klip_sector_drops_frames_with_few_references_unless_too_many_would_go():
    """A frame with fewer than 10 references comes out NaN, unless that would leave too few frames."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 50))
    ang = np.r_[np.linspace(0, 10, 38), 100.0, 101.0]          # the last two have 1 reference each
    res = hst.klip_sector(x, ang, 3, 30.0, 0.0)
    assert np.isnan(res[-1]).all() and np.isnan(res[-2]).all() and np.isfinite(res[:38]).all()
    res = hst.klip_sector(x[:12], np.r_[np.linspace(0, 5, 6), np.linspace(90, 95, 6)], 3, 30.0, 0.0)
    assert np.isfinite(res).all()                               # dropping all 12 would leave none


def test_rotation_turns_counter_clockwise():
    """A point to the right of the center lands above it after 90 degrees."""
    img = np.zeros((21, 21))
    img[10, 15] = 1.0
    out = hst.rotate_ccw(img, 90.0)
    assert np.unravel_index(np.nanargmax(out), out.shape) == (15, 10)


def test_variants_read_presets_and_widths():
    """A variant is a preset with its own filter, or with the width given after :hp."""
    zones, label = hst.parse_variant("pynomic_winners:hp25")
    assert [z[3] for z in zones] == [25, 25] and label.endswith("25 px High-Pass")
    zones, label = hst.parse_variant("idl_port_winners")
    assert [z[2] for z in zones] == [1, 23] and label == "IDL Port's Winners"
    with pytest.raises(ValueError):
        hst.parse_variant("pynomic_winners:25")
    with pytest.raises(ValueError):
        hst.parse_variant("other")


def test_presets_match_the_winning_parameters_csv():
    """The presets hold the winners of annuli 2 and 3 as the short report's Table 3 gives them."""
    csv_path = os.path.join(HERE, "data", "winning_parameters_20261214b.csv")
    if not os.path.exists(csv_path):
        pytest.skip("the winning-parameters CSV is not in tests/data")
    import csv
    rows = {(r["run"], int(r["annulus"]), r["chop"]): r for r in csv.DictReader(open(csv_path))}
    for preset, run in (("pynomic_winners", "pynomic"), ("idl_port_winners", "idl_port")):
        for ann, z in zip((2, 3), hst.PRESETS[preset]):
            a, b = rows[(run, ann, "A")], rows[(run, ann, "B")]
            assert (z[0], z[1]) == (float(a["inner_px"]), float(a["outer_px"]))
            assert (z[2], z[3], z[5]) == (int(float(a["bin"])), int(float(a["filter"])), int(float(a["anglemax"])))
            assert z[4] == pytest.approx(float(a["angsep"]))
            assert z[6] == (int(float(a["k_klip"])), int(float(b["k_klip"])))
            assert z[7] == (int(float(a["n_ang"])), int(float(b["n_ang"])))


def test_small_synthetic_run_writes_its_outputs_and_reuses_them(tmp_path):
    """A run on small synthetic cubes writes every image, its record, the statistics and the figure."""
    pytest.importorskip("astropy")
    pytest.importorskip("matplotlib")
    from astropy.io import fits
    rng = np.random.default_rng(2)
    n, s = 30, 320
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    halo = np.exp(-np.hypot(xx - c, yy - c) / 40.0)
    paths = []
    for chop in ("A", "B"):
        cube = (halo[None] * (1 + 0.05 * rng.normal(size=(n, 1, 1))) + 1e-3 * rng.normal(size=(n, s, s))).astype(np.float32)
        ang = np.linspace(-27.0, 54.0, n)
        pc, pa = tmp_path / f"cube{chop}.fits", tmp_path / f"ang{chop}.fits"
        fits.writeto(pc, cube)
        fits.writeto(pa, ang)
        paths += [str(pc), str(pa)]
    args = ["--set", "syn", paths[0], paths[2], paths[1], paths[3], "--out", str(tmp_path / "out"),
            "--variant", "pynomic_winners", "--variant", "idl_port_winners:hp0"]
    hst.main(args)
    out = tmp_path / "out"
    for stem in ("syn__pynomic_winners", "syn__idl_port_winners_hp0"):
        assert (out / f"{stem}.fits").exists()
        rec = json.loads((out / f"{stem}.json").read_text())
        assert len(rec["bins"]) == 2
    assert (out / "highpass_test.png").exists() and len((out / "highpass_test_stats.txt").read_text().splitlines()) == 5
    hst.main(["--set", "syn", "missing_a.fits", "missing_b.fits", "x", "y", "--out", str(tmp_path / "again"),
              "--variant", "pynomic_winners", "--variant", "idl_port_winners:hp0", "--reuse", str(out)])
    a = fits.getdata(out / "syn__pynomic_winners.fits")
    b = fits.getdata(tmp_path / "again" / "syn__pynomic_winners.fits")
    assert np.array_equal(a, b, equal_nan=True)


def test_frame_profile_scatter_sees_a_changing_ring():
    """A ring whose brightness changes from frame to frame shows in both scatters; a fixed one does not."""
    import frame_profile_scatter as fps
    s = 120
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.hypot(xx - c, yy - c)
    ring = np.exp(-(r - 50.0) ** 2 / 8.0)
    amp = np.r_[np.ones(10), 1 + 0.1 * (-1) ** np.arange(10)]
    radii, prof = fps.ring_profiles(ring[None] * amp[:, None, None])
    about, f2f, mmm, tail = fps.scatters(radii, prof[:10], 46.0, 54.0)
    assert about < 1e-12 and f2f < 1e-12 and mmm < 1e-12
    about, f2f, mmm, tail = fps.scatters(radii, prof[10:], 46.0, 54.0)
    assert about > 0.01 and f2f > 0.01


def test_frame_profile_scatter_mean_minus_median_sees_a_minority_ring():
    """A ring in 2 of 20 frames moves the mean profile off the median by about a tenth of the ring."""
    import frame_profile_scatter as fps
    s = 120
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    ring = np.exp(-(np.hypot(xx - c, yy - c) - 50.0) ** 2 / 8.0)
    amp = np.zeros(20)
    amp[[3, 11]] = 1.0
    radii, prof = fps.ring_profiles(ring[None] * amp[:, None, None])
    sel = (radii >= 46.0) & (radii + 2.0 <= 54.0)
    expect = np.sqrt(np.mean((prof[:, sel].mean(axis=0)) ** 2))
    about, f2f, mmm, tail = fps.scatters(radii, prof, 46.0, 54.0)
    assert np.isclose(mmm, expect) and 0.05 < mmm / np.abs(prof[3, sel]).max() < 0.15
