"""Tests of ``analysis/batch_rest_2026-12/scan_products.py`` on a synthetic archive."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis",
                                "batch_rest_2026-12"))
import scan_products as sp  # noqa: E402


def _night(root, name, cubes, positions=4, replaced=1):
    d = root / name.rsplit("_", 1)[0] / "reduced_py"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}_summary.json").write_text(json.dumps({
        "positions": [[[1, 2], [3, 4]]] * positions, "positions_replaced": [[0, 1]] * replaced, "cubes": cubes}))


def test_scan_flags_empty_chops(tmp_path, capsys):
    _night(tmp_path, "Good_20230101_left", {"1": {"frames_in": 100, "pre_clean_bad": 1, "binned": 99,
                                                  "clean_bad": [3], "final": 98},
                                            "2": {"frames_in": 100, "pre_clean_bad": 0, "binned": 100,
                                                  "clean_bad": [], "final": 100}})
    _night(tmp_path, "Faint_20230101_left", {"1": {"frames_in": 100, "pre_clean_bad": 100, "binned": 0,
                                                   "clean_bad": [], "final": 0},
                                             "2": {"frames_in": 100, "pre_clean_bad": 40, "binned": 60,
                                                   "clean_bad": [1, 2], "final": 58}})
    rows = sp.scan(str(tmp_path))
    assert [(r["name"], r["chop"], r["final"], r["clean_bad"]) for r in rows] == [
        ("Faint_20230101_left", "1", 0, 0), ("Faint_20230101_left", "2", 58, 2),
        ("Good_20230101_left", "1", 98, 1), ("Good_20230101_left", "2", 100, 0)]
    assert rows[0]["replaced"] == "1/8"
    sp.main([str(tmp_path), "--min-final", "60"])
    out = capsys.readouterr().out
    assert "# flagged (1): Faint_20230101_left" in out
    assert out.count("FLAG") == 3                          # the header's word and two flagged chops
