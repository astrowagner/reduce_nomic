"""Tests of the ring-test helpers: profiles, requests, static parts, chop measures, tags and cuts.

Run with ``python3 -m pytest tests`` from the ``rings`` folder, with klip-tpe ``e9123c2`` on the path
for the tests that compare with it.
"""
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import cut_inputs  # noqa: E402
import frame_tags  # noqa: E402
import ring_source_test as rst  # noqa: E402
import ring_tools as rt  # noqa: E402


def test_radial_profile_of_radius_image():
    """The azimuthal mean of an image of the radius is each ring's mean radius."""
    n = 101
    yy, xx = np.mgrid[0:n, 0:n]
    c = (50.0, 50.0)
    img = np.hypot(xx - c[0], yy - c[1])
    rr, p = rt.radial_profile(img, c, 45.0)
    # each ring's mean is the mean radius of the pixel centers in it
    expect = np.array([img[(img >= a - 0.5) & (img < a + 0.5)].mean() for a in rr])
    assert np.allclose(p, expect, rtol=0, atol=1e-12)


def test_radial_profile_skips_nan_and_profiles_a_cube():
    """NaN pixels are left out, and a cube gives one profile per frame."""
    img = np.ones((3, 41, 41))
    img[1] *= 2.0
    img[:, 20, 30] = np.nan
    rr, p = rt.radial_profile(img, (20.0, 20.0), 15.0)
    assert p.shape == (3, len(rr))
    assert np.allclose(p[0, 1:], 1.0) and np.allclose(p[1, 1:], 2.0)


def _setup(edge_padding="all"):
    """Return a minimal run set-up with the request settings."""
    return {"config": {"ann_edges": [0.0, 39.11, 83.8, 139.66], "edge_padding": edge_padding,
                       "klip_eig_cut": "relative", "klip_nan_fit": "masked", "nw_var": "data",
                       "frame_crop": True, "ee_aperture": "exact", "inject_interp": None}}


def test_request_config_sets_zone_pads_and_mods():
    """The request carries the annulus' zone, both pads under "all", the run's settings and a test's mods."""
    pytest.importorskip("klip_tpe")
    cfg = {"params": {"bin": 23, "filter": 25, "width": 9}, "x": [0.0],
           "per_partition": {"left_A": {"k_klip": 8}, "left_B": {"k_klip": 14}}, "selected": ["left_B", "left_A"]}
    c = rt.request_config(cfg, _setup(), 2, {"temp_mean": True})
    assert c.params["inrad"] == 83.8 and c.params["outrad"] == 139.66 and "width" not in c.params
    assert c.params["pad_in"] and c.params["pad_out"] and c.params["klip_nan_fit"] == "masked"
    assert all(d["temp_mean"] and d["inrad"] == 83.8 for d in c.per_partition.values())
    assert c.per_partition["left_A"]["k_klip"] == 8 and c.selected == ["left_A", "left_B"]


def test_request_config_between_pads_only_shared_edges():
    """Under "between", the innermost edge and the outermost edge are not padded."""
    pytest.importorskip("klip_tpe")
    cfg = {"params": {}, "x": [0.0], "per_partition": {"left_A": {}}, "selected": ["left_A"]}
    c0 = rt.request_config(cfg, _setup("between"), 0)
    c2 = rt.request_config(cfg, _setup("between"), 2)
    assert (c0.params["pad_in"], c0.params["pad_out"]) == (False, True)
    assert (c2.params["pad_in"], c2.params["pad_out"]) == (True, False)


def test_final_config_takes_the_final_grid_where_it_changed():
    """The final-image grid's configuration replaces the winner's only where it changed."""
    res = {"annuli": [{"winner_config": "w0", "final_grid": {"changed": False, "config": None}},
                      {"winner_config": "w1", "final_grid": {"changed": True, "config": "g1"}}]}
    assert rt.final_config(res, 0) == "w0" and rt.final_config(res, 1) == "g1"


def test_check_against_stitch_of_itself(tmp_path):
    """A cut of a stitched image matches the stitch exactly."""
    rng = np.random.default_rng(1)
    full = rng.normal(size=(60, 60)).astype(np.float32)
    p = tmp_path / "s.fits"
    fits.writeto(p, full)
    st = rt.check_against_stitch(full[10:50, 10:50], str(p), 3.0, 18.0, size=40)
    assert st["n"] > 0 and st["max_abs"] == 0.0 and st["n_nan_mismatch"] == 0


def test_static_parts_split_ring_and_blob():
    """A static ring stays in the ring part and a static blob in the rest."""
    n = 81
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - 40.0, yy - 40.0)
    ring = np.exp(-0.5 * ((r - 20.0) / 4.0) ** 2)
    blob = np.exp(-0.5 * ((xx - 40.0) ** 2 + (yy - 70.0) ** 2) / 2.0 ** 2)
    cube = np.repeat((ring + blob)[None], 4, axis=0).astype(np.float32)
    mean, ring_part = rst.static_parts(cube)
    rest = mean - ring_part
    # 1 px rings sampled by pixel centers leave a few percent of a ring 4 px wide on its flanks
    assert np.max(np.abs(rest[r < 25])) < 0.04
    assert rest[70, 40] > 0.8


def test_chop_measures_of_a_known_capture():
    """Static rms, ring rms, noise, their ratio and the share left come out as built."""
    rng = np.random.default_rng(2)
    nb, n = 40, 121
    yy, xx = np.mgrid[0:n, 0:n]
    zc = (60.0, 60.0)
    r = np.hypot(xx - zc[0], yy - zc[1])
    S = 0.5 * np.cos(r / 3.0)
    b = S[None] + rng.normal(scale=1.0, size=(nb, n, n))
    res = 0.2 * np.repeat(S[None], nb, axis=0)
    cap = {"bcube": b.astype(np.float32), "res": res.astype(np.float32), "zone": (20.0, 55.0, zc)}
    out = rst.chop_measures(cap)
    zone = (r >= 20.0) & (r < 55.0)
    # the mean over bins keeps 1/nb of the noise variance
    expect_static = np.sqrt(np.mean(S[zone] ** 2) + 1.0 / nb)
    assert out["bins"] == nb
    assert abs(out["noise"] - 1.0) < 0.02
    assert abs(out["static"] / expect_static - 1.0) < 0.02
    assert abs(out["left"] - 0.2) < 0.01
    assert abs(out["ratio"] - out["noise"] ** 2 / (nb * out["static"] ** 2)) < 1e-12


def test_frame_tags_match_klip_tpe():
    """The tags equal klip-tpe's own, NaN corners included."""
    gen = pytest.importorskip("klip_tpe.instruments.generic")
    rng = np.random.default_rng(3)
    n, s = 15, 70
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.hypot(xx - 34.5, yy - 34.5)
    cube = (np.exp(-r ** 2 / 30.0)[None] * rng.uniform(0.9, 1.1, (n, 1, 1))
            + 0.01 * rng.normal(size=(n, s, s))).astype(np.float32)
    cube[:, r > 32] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a, b = frame_tags.quality_tags(cube), gen.quality_tags(cube)
    for k in ("corrs", "noises", "coronoise"):
        assert np.array_equal(a[k], b[k])


def test_cut_window_keeps_the_center_and_refuses_parity():
    """A cut keeps the star at its center and needs the frame's parity."""
    assert cut_inputs.cut_window(660, 430) == 115
    with pytest.raises(ValueError):
        cut_inputs.cut_window(660, 431)


def test_band_floor_sees_a_ring_the_ring_apertures_do_not():
    """A purely radial pattern leaves the aperture ring flat but spreads the band's pixels."""
    import ring_band_floor as rbf
    yy, xx = np.mgrid[0:rbf.SIZE, 0:rbf.SIZE]
    r = np.hypot(xx - rbf.STAR, yy - rbf.STAR)
    img = np.sin(2 * np.pi * r / 26.0)
    sr, sb = rbf.sigmas(img, 110.0)
    assert sr < 0.05 * sb
    rng = np.random.default_rng(4)
    noise = rbf.matched_filter(rng.normal(size=(rbf.SIZE, rbf.SIZE)))
    sr2, sb2 = rbf.sigmas(noise, 110.0)
    assert 0.5 < sb2 / sr2 < 2.0
