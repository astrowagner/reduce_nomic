"""Tests of the mean-setting test's helpers: the report and grid readers, the options and the clean measures.

The reductions themselves need klip-tpe and the cuts, and are checked against the swap test's reports by
``validate_scorer.py``.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis",
                    "procyon4_pipeline_test_2026-12", "mean_settings")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import score_tools as st  # noqa: E402
import mean_settings_test as mst  # noqa: E402

REPORT = """# klip_tpe.verify -- 2026-12-14T17:25:35
   rho=0.420" PA=64.7  c= 5.000E-04  | S/N=11.11  FAP=  1.86E-04  | STIM=nan  STIM-FAP=nan  | a1
       subset S/N  comb=11.11  1st=nan  2nd=11.43  even=11.43  odd=nan
   rho=1.020" PA=8.5  c= 1.685E-04  | S/N=-0.79  FAP=  7.07E-07  | STIM=3.95  STIM-FAP=  4.69E-02  | a2
   rho=4.817" PA=3.2  c= 5.895E-05  | S/N=nan  FAP=  2.18E-11  | STIM=0.17  STIM-FAP=  4.73E-01  | a6
"""


def test_report_reader(tmp_path):
    p = tmp_path / "r.txt"
    p.write_text(REPORT)
    d = st.read_report_snr(str(p))
    assert d[(0.42, 64.7)] == pytest.approx(11.11)
    assert d[(1.02, 8.5)] == pytest.approx(-0.79)
    assert np.isnan(d[(4.817, 3.2)])
    assert len(d) == 3
    assert st.key((0.4199999, 64.70001, 5e-4)) == (0.42, 64.7)


def test_grid_reader(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("# a\n# rho PA c\n0.420  64.7  5.000E-04\n1.020 8.5 1.685E-04  # note\n\n")
    assert st.read_grid(str(p)) == [(0.42, 64.7, 5e-4), (1.02, 8.5, 1.685e-4)]


def test_options():
    pos, o = mst.parse_opts(["a", "b", "c", "d", "e", "--annuli", "2,3", "--variants", "none,temp", "--cases",
                             "pyn:idl", "--no-clean"])
    assert pos == ["a", "b", "c", "d", "e"]
    assert o == {"annuli": [2, 3], "variants": ["none", "temp"], "cases": [("pyn", "idl")], "clean": False}
    with pytest.raises(SystemExit):
        mst.parse_opts(["a", "--variants", "both"])
    with pytest.raises(SystemExit):
        mst.parse_opts(["a", "--annuli", "5"])


def test_clean_measures():
    n = 101
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - 50.0, yy - 50.0)
    img = np.where((r >= 20) & (r < 40), 0.5, np.nan)     # a flat ring of 0.5: ring rms 0.5, scatter 0
    ring, rsd = mst.clean_measures(img, 20.0, 40.0)
    assert ring == pytest.approx(0.5)
    assert rsd == pytest.approx(0.0)
    rng = np.random.default_rng(1)
    img2 = np.where((r >= 20) & (r < 40), rng.normal(0, 2.0, (n, n)), np.nan)
    ring2, rsd2 = mst.clean_measures(img2, 20.0, 40.0)
    assert rsd2 == pytest.approx(2.0, rel=0.1)
    assert ring2 < 0.6                                     # the azimuthal mean of noise is small


def test_image_checks():
    n = 101
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - 50.0, yy - 50.0)
    ring = (r >= 20) & (r < 40)
    rng = np.random.default_rng(2)
    none = np.where(ring, rng.normal(0, 1.0, (n, n)), np.nan)
    st_img = none - 0.1                                    # a constant offset: rel rms 0.1 / rms(none)
    ts_img = st_img + 1e-9
    old = st_img - 0.5
    c = mst.image_checks({"none": none, "spat_temp": st_img, "temp_spat": ts_img, "both_e9123c2": old}, 20.0, 40.0)
    base = float(np.sqrt(np.nanmean(none[ring] ** 2)))
    ref = float(np.sqrt(np.nanmean(st_img[ring] ** 2)))
    assert c["rel_rms_spat_temp"] == pytest.approx(0.1 / base)
    assert c["order_max"] == pytest.approx(1e-9 / ref, rel=1e-3)
    assert c["old_both_max"] == pytest.approx(0.5 / ref)
    assert set(c) == {"rel_rms_spat_temp", "rel_rms_temp_spat", "rel_rms_both_e9123c2", "order_max", "old_both_max"}


def test_variants_cover_the_five_settings_and_the_old_both():
    assert set(mst.VARIANTS) == {"none", "spat", "temp", "spat_temp", "temp_spat", "both_e9123c2"}
    assert mst.VARIANTS["spat_temp"][1] == "spat_temp" and mst.VARIANTS["temp_spat"][1] == "temp_spat"
    assert mst.VARIANTS["both_e9123c2"] == ({"spat_mean": True, "temp_mean": True}, None)


def test_summary_table_and_figure_reader(tmp_path):
    import summary_table as smt
    lines = ["# a", "# b", "# case ann setting median ratio ring rsd seconds"]
    for v, snr, ratio in (("none", 10.0, 1.0), ("spat", 9.0, 0.9), ("temp", 12.0, 1.2), ("spat_temp", 11.0, 1.1),
                          ("temp_spat", 11.0, 1.1), ("both_e9123c2", 0.5, 0.05)):
        lines.append(f"pyn_frames__idl_winners    3  {v:12s}  {snr:10.3f}  {ratio:17.3f}   2.000e-06   9.000e-06       1.0")
    s = tmp_path / "summary.txt"
    s.write_text("\n".join(lines) + "\n")
    out = tmp_path / "table.md"
    smt.main([str(s), str(out)])
    text = out.read_text()
    assert "| pyNOMIC Frames, IDL Port Winners | 3 (6) | 10.0 | 9.0 (0.90) | 12.0 (1.20) | 11.0 (1.10) | 0.5 (0.05) |" in text
    assert "- Temporal: 1.200 [1.200, 1.200], n = 1" in text
    with pytest.raises(SystemExit):
        smt.main([str(s), str(out)])                       # refuses to overwrite
