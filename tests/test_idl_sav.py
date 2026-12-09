"""Tests of the IDL contrast save-file reader (analysis/procyon4_2026-11/idl_sav.py) and of the
four scripts that use it: idl_curves_compare.py, idl_curve_summary.py, idl_pa_scatter.py and
pa_measurements_table.py.

A stand-in for ``scipy.io.readsav`` gives the arrays, so the layouts the IDL predecessor's
``contrastcurve_nomic.pro`` leaves (every position angle, the first k after an early stop, one
position angle) are checked without the archive's files. In the fake arrays a contrast encodes its
place, ``1e-4 * (1 + i) + 1e-6 * j`` for row i and separation j, so a transposed array would show.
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
