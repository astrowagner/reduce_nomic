"""Tests of the IDL contrast readers (analysis/procyon4_2026-11/idl_sav.py for save files,
idl_curve_pdf.gray_table for PDFs) and of the four scripts that use them: idl_curves_compare.py,
idl_curve_summary.py, idl_pa_scatter.py and pa_measurements_table.py.

A stand-in for ``scipy.io.readsav`` gives the arrays, so the layouts the IDL predecessor's
``contrastcurve_nomic.pro`` leaves (every position angle, the first k after an early stop, one
position angle) are checked without the archive's files. In the fake arrays a contrast encodes its
place, ``1e-4 * (1 + i) + 1e-6 * j`` for row i and separation j, so a transposed array would show.
A stand-in for ``idl_curve_pdf.read_curves`` gives gray curves that lack points at their ends, as
the plot leaves them where a test was not recovered or failed.
"""
import csv
import os
import sys

import numpy as np
import pytest

pytest.importorskip("pymupdf")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis", "procyon4_2026-11"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "procyon3-4_2026-11"))
import idl_curve_summary  # noqa: E402
import idl_curves_compare  # noqa: E402
import idl_pa_scatter  # noqa: E402
import idl_sav  # noqa: E402
import pa_measurements_table as pmt  # noqa: E402
from idl_curve_pdf import gray_table  # noqa: E402

#: numbers of position angles set up for and of separations in the fake files (as in Procyon_8's)
N_PA, N_SEP = 20, 18
#: the fake files' position angles (degrees) and separations (arcsec)
PAS = np.arange(N_PA) * 18.0
SEPS = np.linspace(0.4, 5.5, N_SEP)


def _grid(k):
    """Return k rows of contrasts that encode their place.

    Parameters
    ----------
    k : int
        Number of rows (position angles measured).

    Returns
    -------
    curves : ndarray, shape (k, N_SEP)
        ``1e-4 * (1 + i) + 1e-6 * j`` at row i and separation j.
    """
    i, j = np.meshgrid(np.arange(k), np.arange(N_SEP), indexing="ij")
    return 1e-4 * (1 + i) + 1e-6 * j


def _fake(monkeypatch, curves, pas=PAS, seps=SEPS, threshold=5.0):
    """Make idl_sav read the given arrays for any path.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The test's monkeypatch fixture.
    curves : ndarray
        The ``curves`` the fake file holds, in the shape readsav would return.
    pas : ndarray, default PAS
        The fake file's ``pas``.
    seps : ndarray, default SEPS
        The fake file's ``separations``.
    threshold : float or None, default 5.0
        The fake file's ``threshold``; None leaves it out.

    Returns
    -------
    None
        ``idl_sav.readsav`` is replaced for the test.
    """
    s = {"curves": np.asarray(curves), "pas": np.asarray(pas), "separations": np.asarray(seps)}
    if threshold is not None:
        s["threshold"] = threshold
    monkeypatch.setattr(idl_sav, "readsav", lambda path, python_dict=True: dict(s))


def test_every_position_angle_is_read_as_saved(monkeypatch):
    _fake(monkeypatch, _grid(N_PA))
    c, pa, sep, thr = idl_sav.read_contrast_sav("x.sav")
    assert c.shape == (N_PA, N_SEP) and pa.size == N_PA and sep.size == N_SEP and thr == 5.0
    assert np.array_equal(c, _grid(N_PA))


def test_an_early_stop_keeps_the_first_rows(monkeypatch):
    _fake(monkeypatch, _grid(6))
    c, pa, _, _ = idl_sav.read_contrast_sav("x.sav")
    assert c.shape == (6, N_SEP) and pa.size == N_PA
    assert np.array_equal(c, _grid(6))


def test_a_square_array_is_not_transposed(monkeypatch):
    # 18 of 20 position angles at 18 separations, as Procyon_8's Dec 2024 file
    _fake(monkeypatch, _grid(N_SEP))
    c, _, _, _ = idl_sav.read_contrast_sav("x.sav")
    assert c[3, 5] == pytest.approx(1e-4 * 4 + 1e-6 * 5)
    assert np.array_equal(c, _grid(N_SEP))


def test_a_full_array_saved_the_other_way_round_is_turned(monkeypatch):
    _fake(monkeypatch, _grid(N_PA).T)
    c, _, _, _ = idl_sav.read_contrast_sav("x.sav")
    assert np.array_equal(c, _grid(N_PA))


def test_one_position_angle_is_one_row(monkeypatch):
    _fake(monkeypatch, _grid(1)[0])
    c, _, _, _ = idl_sav.read_contrast_sav("x.sav")
    assert c.shape == (1, N_SEP)


@pytest.mark.parametrize("shape", [(7, 5), (N_PA + 1, N_SEP), (N_SEP, 6)])
def test_a_layout_that_does_not_fit_is_refused(monkeypatch, shape):
    _fake(monkeypatch, np.ones(shape))
    with pytest.raises(SystemExit, match="is not k <="):
        idl_sav.read_contrast_sav("x.sav")


def test_a_missing_threshold_is_nan(monkeypatch):
    _fake(monkeypatch, _grid(N_PA), threshold=None)
    assert np.isnan(idl_sav.read_contrast_sav("x.sav")[3])


def test_compare_averages_the_rows_saved_and_counts_the_setup(monkeypatch, tmp_path, capsys):
    c = _grid(6)
    c[2, 0], c[4, 0] = 0.0, np.nan   # a failed test and one not recovered at the first separation
    _fake(monkeypatch, c)
    curve, counts = idl_curves_compare.load("x.sav")
    assert len(curve) == N_SEP
    s0 = round(float(SEPS[0]), 2)
    assert curve[s0] == pytest.approx(np.mean(c[[0, 1, 3, 5], 0]))
    assert counts[s0] == (4, N_PA)
    assert counts[round(float(SEPS[1]), 2)] == (6, N_PA)
    out = tmp_path / "t.csv"
    assert idl_curves_compare.main([str(out), "5", "part:5:x.sav"]) == 0
    printed = capsys.readouterr().out
    assert "[4/20]" in printed and "[6/20]" in printed
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == N_SEP and float(rows[0]["part"]) == pytest.approx(curve[s0], rel=1e-3)


def test_summary_says_how_many_rows_were_saved(monkeypatch, capsys):
    c = _grid(6)
    c[:, -1] = np.nan
    _fake(monkeypatch, c)
    assert idl_curve_summary.main(["x.sav"]) == 0
    printed = capsys.readouterr().out
    assert "20 position angles 0-342 deg (the first 6 saved)" in printed
    assert "finite at 6 of 20 position angles" in printed
    assert "no finite value at the 6 position angles saved" in printed


def test_scatter_uses_the_rows_saved_and_names_the_clipped_angle(monkeypatch):
    c = _grid(6)
    # row 4 is an outlier, but with six values it lies only 2.68 standard deviations (ddof 0, its own
    # included) from the median, so a 3-sigma clip would keep it; 1.5 clips it
    c[:, 0] = [1.0e-4, 1.1e-4, 0.9e-4, 1.05e-4, 5.0e-3, 0.95e-4]
    _fake(monkeypatch, c)
    stats, n_pa, note, clipped = idl_pa_scatter.scatter_sav("x.sav", clip=1.5)
    assert n_pa == N_PA and note == "save file, the first 6 of 20 position angles saved"
    s0 = round(float(SEPS[0]), 2)
    mean_all, mean, sd, n, nc = stats[s0]
    assert mean_all == pytest.approx(np.mean(c[:, 0])) and (n, nc) == (5, 1)
    assert clipped == [f"{SEPS[0]:.2f}\": clipped 5.000e-03 (position angle {PAS[4]:g})"]
    _fake(monkeypatch, _grid(N_PA))
    assert idl_pa_scatter.scatter_sav("x.sav")[2] == "save file, 20 position angles"


def test_measurement_table_lists_only_the_rows_saved(monkeypatch):
    _fake(monkeypatch, _grid(6))
    c, pas, seps = pmt.read_sav("x.sav")
    assert c.shape == (6, N_SEP) and np.array_equal(pas, PAS[:6]) and seps.size == N_SEP


#: three position angles at four separations, as a PDF drawn at test 12 of 12 (the last position angle
#: under way) draws them: no point where a test was not recovered or failed, so curve 1 lacks its ends
RAGGED = [[(0.4, 1e-3), (0.5, 5e-4), (1.0, 2e-4), (2.0, 1e-4)],
          [(0.5, 6e-4), (1.0, 3e-4)],
          [(0.4, 3e-3), (0.5, 7e-4), (1.0, 4e-4), (2.0, 2e-4)]]
#: its black line: the mean of the first two curves' points
RAGGED_BLACK = [(0.4, 1e-3), (0.5, 5.5e-4), (1.0, 2.5e-4), (2.0, 1e-4)]


def _pdf(gray, black, title):
    """Return a stand-in for idl_curve_pdf.read_curves that gives fixed curves.

    Parameters
    ----------
    gray : list of list of (float, float)
        The gray curves in drawing order: (separation in arcsec, contrast).
    black : list of (float, float)
        The black line.
    title : str
        The plot title, with the test counter.

    Returns
    -------
    read_curves : callable
        Takes a path and returns ``{"pa": gray, "mean": black, "title": title, "info": {}}``.
    """
    return lambda path: {"pa": gray, "mean": black, "title": title, "info": {}}


def test_gray_table_puts_ragged_curves_on_one_grid():
    seps, vals, n_done, counter = gray_table(_pdf(RAGGED, RAGGED_BLACK, "Test 12 / 12 -- SNR = 4.8")(""))
    assert seps == [0.4, 0.5, 1.0, 2.0] and n_done == 2 and counter == "test 12 of 12"
    assert np.isnan(vals[1, 0]) and np.isnan(vals[1, 3]) and vals[1, 1] == 6e-4 and vals[2, 3] == 2e-4
    assert gray_table(_pdf(RAGGED, RAGGED_BLACK, "")(""))[2:] == (3, "no test counter")
    with pytest.raises(SystemExit, match="does not match"):
        gray_table(_pdf(RAGGED, RAGGED_BLACK, "Test 12 / 15")(""))
    with pytest.raises(SystemExit, match="two points at one separation"):
        gray_table(_pdf([[(0.4, 1e-3), (0.4, 2e-3)]], [], "")(""))


def test_scatter_compare_and_measurements_read_a_ragged_pdf(monkeypatch, tmp_path):
    fake = _pdf(RAGGED, RAGGED_BLACK, "Test 12 / 12 -- SNR = 4.8")
    monkeypatch.setattr(idl_pa_scatter, "read_curves", fake)
    stats, n_pa, note, clipped = idl_pa_scatter.scatter_pdf("x.pdf")
    assert n_pa == 3 and "the first 2 of 3 position angles complete" in note and clipped == []
    assert stats[0.4][3] == 1 and stats[2.0][3] == 1 and stats[0.5] == pytest.approx((5.5e-4, 5.5e-4,
                                                                                       np.std([5e-4, 6e-4], ddof=1), 2, 0))
    monkeypatch.setattr(idl_curves_compare, "read_curves", fake)
    curve, counts = idl_curves_compare.load("x.pdf")
    assert curve == {s: v for s, v in RAGGED_BLACK}
    assert counts == {0.4: (1, 3), 0.5: (2, 3), 1.0: (2, 3), 2.0: (1, 3)}
    # a PDF whose curves cannot be counted keeps its black line, without counts
    monkeypatch.setattr(idl_curves_compare, "read_curves", _pdf(RAGGED, RAGGED_BLACK, "Test 12 / 15"))
    assert idl_curves_compare.load("x.pdf") == ({s: v for s, v in RAGGED_BLACK}, {})
    monkeypatch.setattr(pmt, "read_curves", fake)
    rows = pmt.idl_rows("P", "w", str(tmp_path / "w.pdf"), str(tmp_path))
    st = {(r["separation_arcsec"], r["position_index"]): r["status"] for r in rows}
    assert len(rows) == 12 and st[("0.40", "1")] == "no point drawn (not recovered or failed)"
    assert st[("0.50", "1")] == "measured" and st[("0.40", "2")] == "unfinished"
