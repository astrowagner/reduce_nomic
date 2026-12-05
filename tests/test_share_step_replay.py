"""Tests of analysis/procyon7-8_2026-11/share_step_replay.py's helpers on synthetic lines."""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "share_step_replay", os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "share_step_replay.py"))
ssr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ssr)

T0 = 1796180000.0
SIDE = {"jobs": 20, "busy_s": 400.0, "workers": 48, "cost": 3000.0, "cost_busy_s": 380.0, "cost_jobs": 19}


def test_side_tuple_takes_cost_or_jobs():
    assert ssr.side_tuple(SIDE, "cost") == (3000.0, 380.0, 48, 19)
    assert ssr.side_tuple(SIDE, "jobs") == (20.0, 400.0, 48, 20)
    assert ssr.side_tuple(None, "cost") is None


def test_read_scores_and_span(tmp_path):
    recs = [{"annulus": 2, "index": 0, "meta": {"t_dispatch": T0}, "wall_s": 5.0},          # before a restart
            {"annulus": 2, "index": 0, "meta": {"t_dispatch": T0 + 100}, "wall_s": 10.0},
            {"annulus": 2, "index": 1, "meta": {"t_dispatch": T0 + 100}, "wall_s": 30.0},
            {"annulus": 2, "index": 2, "meta": {"t_dispatch": T0 + 100, "failed": True}, "wall_s": 1.0},
            {"annulus": 2, "index": 3, "meta": {"t_dispatch": T0 + 120}, "wall_s": 80.0},
            {"annulus": 1, "index": 0, "meta": {"t_dispatch": T0}, "wall_s": 1.0}]
    p = tmp_path / "results.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs) + "{broken\n")
    scored = ssr.read_scores(str(p), 3)
    assert scored == pytest.approx([T0 + 110, T0 + 130, T0 + 200])
    assert ssr.span_of({"after_trials": 3, "trials": 2}, scored) == pytest.approx(90.0)
    assert ssr.span_of({"after_trials": 3, "trials": 3}, scored) is None          # no trial before the stretch
    assert ssr.span_of({"after_trials": 3, "trials": 2, "span_s": 42.0}, scored) == 42.0


def test_step_flags_follow_load_and_busy():
    card_full = {"busy_s": 95.0, "workers": 1}
    card_half = {"busy_s": 50.0, "workers": 1}
    e = {"cpu": {"load": 0.3}, "cards": [card_full, card_half, None]}
    flags, busy = ssr.step_flags(e, 100.0, 0.8, 0.9)
    assert flags == [True, False, False]
    assert busy[:2] == pytest.approx([0.95, 0.5]) and busy[2] is None
    flags, _ = ssr.step_flags(dict(e, cpu={"load": 0.85}), 100.0, 0.8, 0.9)
    assert flags == [False, False, False]                                         # the CPU workers had no room
    flags, _ = ssr.step_flags(e, None, 0.8, 0.9)
    assert flags == [False, False, False]                                         # no span, no busy fraction
