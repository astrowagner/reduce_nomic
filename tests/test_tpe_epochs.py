"""Tests of analysis/procyon7-8_2026-11/plot_tpe_epochs.py, the KLIP-TPE curves of two epochs in one plot.

Synthetic ``final_grid/curve.txt`` files stand in for the runs, so the table of plotted values, the
curve-file names, the separation range and the style check are checked without the archive.
"""
import csv
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis", "procyon7-8_2026-11"))
import plot_tpe_epochs as pte  # noqa: E402


def _run(base, night, run, rows):
    """Write a run's ``final_grid/curve.txt``.

    Parameters
    ----------
    base : pathlib.Path
        The archive to write under.
    night : str
        The night folder, e.g. ``Procyon_20211219``.
    run : str
        The run folder, e.g. ``run_adi3ann5``.
    rows : list of (float, float)
        Separation (arcsec) and median contrast of each grid point.

    Returns
    -------
    run_dir : str
        The run directory, ``base/night/klip_tpe/run``.
    """
    grid = base / night / "klip_tpe" / run / "final_grid"
    grid.mkdir(parents=True)
    lines = ["# sep_arcsec   contrast_median"] + [f"    {s:.4f}     {c:.4e}" for s, c in rows]
    (grid / "curve.txt").write_text("\n".join(lines) + "\n")
    return str(grid.parent)


def test_two_epochs_write_the_table_and_figure(tmp_path, capsys):
    old = _run(tmp_path, "Procyon_20211219", "run_a", [(0.35, 2e-3), (1.10, 1e-4), (2.40, 6e-5)])
    new = _run(tmp_path, "Procyon_20220218", "run_b", [(0.35, 6e-4), (1.10, 8e-5), (5.40, 6e-5), (5.80, 7e-5)])
    out = tmp_path / "f.png"
    pte.main([str(out), "--run", "Old", "#eb6834", "dotted", old, "--run", "New", "#eb6834", "solid", new,
              "--csv", str(tmp_path / "f.csv"), "--pdf", str(tmp_path / "f.pdf")])
    assert out.stat().st_size > 0 and (tmp_path / "f.pdf").stat().st_size > 0
    with open(tmp_path / "f.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["curve", "separation_arcsec", "contrast", "source"]
    # 5.80" lies outside the default 0.3-5.6" and is not drawn
    assert [r["curve"] for r in rows] == ["Old"] * 3 + ["New"] * 3
    assert rows[0]["source"] == "Procyon_20211219/klip_tpe/run_a/final_grid/curve.txt"
    assert float(rows[3]["contrast"]) == pytest.approx(6e-4) and rows[5]["separation_arcsec"] == "5.4000"
    printed = capsys.readouterr().out
    assert 'Old: 0.35" 0.002, 1.10" 0.0001, 2.40" 6e-05' in printed and "wrote " in printed


def test_unknown_style_and_no_run_are_refused(tmp_path):
    run = _run(tmp_path, "Procyon_20220218", "run_b", [(0.35, 6e-4)])
    with pytest.raises(SystemExit, match="unknown style"):
        pte.main([str(tmp_path / "f.png"), "--run", "New", "#eb6834", "dashed", run])
    with pytest.raises(SystemExit, match="unknown marker"):
        pte.main([str(tmp_path / "f.png"), "--run", "New", "#eb6834", "dotted:Q", run])
    with pytest.raises(SystemExit, match="at least one --run"):
        pte.main([str(tmp_path / "f.png")])


def test_a_marker_sets_apart_a_second_run_of_a_data_set(tmp_path):
    assert pte.parse_style("dotted") == ("dotted", "o") and pte.parse_style("dotted:D") == ("dotted", "D")
    inner = _run(tmp_path, "Procyon_20211219-20211220", "run_a", [(0.35, 7e-4), (2.40, 4e-5)])
    outer = _run(tmp_path, "Procyon_20211219-20211220", "run_c", [(4.60, 3.3e-5), (5.40, 3.0e-5)])
    pte.main([str(tmp_path / "f.png"), "--run", "Joint", "#1a1a1a", "dotted", inner,
              "--run", "Joint, outer", "#1a1a1a", "dotted:D", outer, "--csv", str(tmp_path / "f.csv")])
    with open(tmp_path / "f.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["curve"] for r in rows] == ["Joint", "Joint", "Joint, outer", "Joint, outer"]
    assert rows[2]["source"] == "Procyon_20211219-20211220/klip_tpe/run_c/final_grid/curve.txt"
