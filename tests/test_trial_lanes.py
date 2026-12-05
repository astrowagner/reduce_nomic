"""Tests of analysis/procyon7-8_2026-11/trial_lanes.py on a synthetic results.jsonl."""
import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "trial_lanes", os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "trial_lanes.py"))
tl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tl)

T0 = 1796180000.0


def _rec(index, lane, t0, reduce_s, wall_s, annulus=5, bin_=1, failed=False):
    """Return one evaluation's record as KLIP-TPE writes it, with only the fields the script reads.

    Parameters
    ----------
    index : int
        The evaluation's index in its annulus.
    lane : int or None
        ``meta.trial_card``: -1 for the CPU workers, k for card k, None to leave it out.
    t0 : float
        ``meta.t_dispatch``, Unix seconds.
    reduce_s, wall_s : float
        Seconds from dispatch to reduced and to scored.
    annulus : int, default 5
        The annulus, counted from 0 as the file counts it.
    bin_ : int, default 1
        The configuration's ``bin``.
    failed : bool, default False
        ``meta.failed``.

    Returns
    -------
    rec : dict
        The record.
    """
    meta = {"failed": failed, "t_dispatch": t0}
    if lane is not None:
        meta["trial_card"] = lane
    return {"annulus": annulus, "index": index, "config": {"params": {"bin": bin_}},
            "meta": meta, "reduce_s": reduce_s, "wall_s": wall_s}


@pytest.fixture
def run_dir(tmp_path):
    """Write a run folder whose ``results.jsonl`` holds annulus 6's trials and lines to skip.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    run_dir : str
        The run folder.
    results.jsonl : file
        Four kept trials of annulus 6 (two on the card, two on the CPU workers), one failed, one without
        a lane, one of annulus 5 and one line that does not parse.
    """
    recs = [_rec(0, 0, T0, 300.0, 310.0),             # card, dispatched first, slow
            _rec(1, -1, T0 + 10, 40.0, 300.0),        # CPU, reduced early, waits for the first
            _rec(2, -1, T0 + 20, 60.0, 305.0, bin_=3),
            _rec(3, 0, T0 + 4000, 100.0, 120.0),      # card, in a later stretch
            _rec(4, -1, T0 + 30, 10.0, 20.0, failed=True),
            _rec(5, None, T0 + 40, 10.0, 20.0),
            _rec(0, -1, T0 - 100, 10.0, 20.0, annulus=4)]
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.write("{not json\n")
    return str(tmp_path)


def test_read_trials_keeps_whole_trials_of_the_annulus(run_dir):
    trials, skipped = tl.read_trials(os.path.join(run_dir, "results.jsonl"), 6)
    assert [t["index"] for t in trials] == [0, 1, 2, 3]
    assert [t["lane"] for t in trials] == [0, -1, -1, 0]
    assert skipped == {"unparsable": 1, "failed": 1, "incomplete": 1}
    assert trials[1]["reduced"] == pytest.approx(T0 + 50.0)
    assert trials[1]["scored"] == pytest.approx(T0 + 310.0)


def test_in_flight_counts_lanes_and_waiting(run_dir):
    trials, _ = tl.read_trials(os.path.join(run_dir, "results.jsonl"), 6)
    n, by_lane, waiting = tl.in_flight(trials, T0 + 100.0)
    assert n == 3
    assert by_lane == {0: 1, -1: 2}
    assert waiting == 2                    # both CPU trials reduced, the card trial not yet


def test_report_and_main(run_dir, tmp_path, capsys):
    text = tl.report(run_dir, 6, stretch_s=1800.0, last=10)
    lines = text.splitlines()
    rows = [ln for ln in lines if ln.split()[2:3] in (["card"], ["CPU"])]
    assert len(rows) == 3                  # stretch 1: card and CPU; stretch 2: card
    cpu = next(ln for ln in rows if " CPU " in ln)
    assert cpu.split()[3] == "2"           # two CPU trials in the first stretch
    assert "50.0" in cpu                   # their median reduce_s
    out = tmp_path / "report.txt"
    assert tl.main([run_dir, "--annulus", "6", "--out", str(out)]) == 0
    assert out.read_text() == capsys.readouterr().out
    assert tl.main([run_dir, "--annulus", "6", "--out", str(out)]) == 1


def test_share_stretches_time_each_line_since_the_restart(tmp_path):
    from datetime import datetime, timedelta, timezone
    mst = timezone(timedelta(hours=-7))
    recs = [_rec(0, -1, T0, 5.0, 10.0), _rec(1, 0, T0, 15.0, 20.0),           # before a re-calibration
            _rec(0, -1, T0 + 50, 40.0, 50.0), _rec(1, 0, T0 + 60, 80.0, 90.0),
            _rec(2, 0, T0 + 70, 120.0, 130.0), _rec(3, -1, T0 + 80, 200.0, 220.0)]
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    trials, _ = tl.read_trials(str(tmp_path / "results.jsonl"), 6)
    assert [t["index"] for t in tl.since_start(trials)] == [0, 1, 2, 3]
    when = datetime.fromtimestamp(T0 + 201, tz=mst).strftime("%Y-%m-%dT%H:%M:%S%z")
    good = {"annulus": 6, "place": "whole", "after_trials": 3, "trials": 2, "previous": [50.0], "shares": [60.0],
            "cpu": {"busy_s": 48.0, "workers": 48, "load": 0.5, "carried": True, "trials": 1, "mean_s": 20.0},
            "cards": [{"busy_s": 50.0, "workers": 1, "trials": 1, "mean_s": 40.0}], "time": when}
    entries = [dict(good, annulus=5), dict(good, after_trials=5), dict(good, after_trials=1, trials=1), good]
    rows = tl.share_stretches(trials, entries, 6)
    assert len(rows) == 1
    r = rows[0]
    assert r["span_s"] == pytest.approx(100.0)            # scores at T0+200 less T0+100
    assert r["per_h"] == pytest.approx(72.0)
    assert r["card_busy"] == pytest.approx(0.5)
    assert r["cpu_busy"] == pytest.approx(0.01)
    assert r["lag_s"] == pytest.approx(1.0)
    with open(tmp_path / "card_shares.jsonl", "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    text = tl.report(str(tmp_path), 6, shares=True)
    assert "card_shares.jsonl stretches" in text
    block = text.split("card_shares.jsonl stretches")[1].split("re-balance inputs")[0]
    row = [ln for ln in block.splitlines()[2:] if ln.strip()][-1].split()
    assert row[1:4] == ["3", "2", "100"] and row[-1] == "1"


def test_share_inputs_list_each_lines_own_numbers(tmp_path):
    from datetime import datetime, timedelta, timezone
    mst = timezone(timedelta(hours=-7))
    when = datetime.fromtimestamp(T0 + 500, tz=mst).strftime("%Y-%m-%dT%H:%M:%S%z")
    new = {"annulus": 6, "place": "whole", "after_trials": 4, "trials": 4, "previous": [31.2], "shares": [32.8],
           "balanced": [34.56], "span_s": 1823.0, "time": when, "units": "cost",
           "cpu": {"busy_s": 90.0, "workers": 48, "load": 0.9979, "carried": False, "measured": 175.9,
                   "rate": 175.9, "cost": 3000.0, "trials": 3, "mean_s": 20.0},
           "cards": [{"busy": 0.6141, "busy_s": 50.0, "workers": 1, "rate": 92.9, "stepped": False,
                      "cost": 1000.0, "trials": 1, "mean_s": 40.0}]}
    old = {"annulus": 6, "place": "whole", "after_trials": 8, "trials": 4, "previous": [32.8], "shares": [40.0],
           "cpu": {"busy_s": 90.0, "workers": 48, "load": 0.5, "carried": True, "trials": 3},
           "cards": [{"busy_s": 50.0, "workers": 1, "trials": 1}]}             # written before be41609
    entries = [dict(new, annulus=5), dict(new, place="split"), new, old]
    rows = tl.share_inputs(entries, 6)
    assert [r["after"] for r in rows] == [4, 8]
    r = rows[0]
    assert r["time"] == pytest.approx(T0 + 500)
    assert r["cost_per_trial"] == pytest.approx(1000.0)                    # (1000 + 3000) / (1 + 3)
    assert (r["card_rate"], r["cpu_rate"], r["measured"]) == (92.9, 175.9, 175.9)
    assert (r["busy"], r["balanced"], r["stepped"], r["carried"]) == (0.6141, 34.56, False, False)
    o = rows[1]
    assert (o["time"], o["stepped"], o["cost_per_trial"], o["balanced"], o["busy"]) == (None,) * 5
    with open(tmp_path / "results.jsonl", "w") as f:
        for rec in (_rec(0, -1, T0, 5.0, 10.0), _rec(1, 0, T0 + 5, 15.0, 20.0)):
            f.write(json.dumps(rec) + "\n")
    with open(tmp_path / "card_shares.jsonl", "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    text = tl.report(str(tmp_path), 6, shares=True)
    block = text.split("re-balance inputs")[1]
    lines = [ln for ln in block.splitlines()[2:] if ln.strip()]
    assert len(lines) == 2
    assert lines[0].split()[1:] == ["4", "1823", "92.9", "175.9", "175.9", "False", "100", "%", "61", "%",
                                    "34.6", "31.2", "->", "32.8", "False", "1000"]
    old_row = lines[1].split()
    assert old_row[0] == "-" and old_row[1] == "8" and old_row[6] == "True" and old_row[-2:] == ["-", "-"]


def test_report_leaves_out_a_middle_after_the_last_score(tmp_path):
    recs = [_rec(0, 0, T0, 100.0, 110.0), _rec(1, -1, T0 + 10, 20.0, 120.0)]   # both scored within 2 min
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    text = tl.report(str(tmp_path), 6, stretch_s=1800.0)
    block = text.split("in flight at each stretch's middle")[1].split("each lane's latest")[0]
    rows = [ln for ln in block.splitlines()[2:] if ln.strip()]
    assert rows == []                      # the one stretch's middle comes after the last score
