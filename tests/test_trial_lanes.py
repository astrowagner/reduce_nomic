"""Tests of analysis/procyon7-8_2026-11/trial_lanes.py on a synthetic results.jsonl."""
import importlib.util
import json
import os
from datetime import datetime

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "trial_lanes", os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "trial_lanes.py"))
tl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tl)

T0 = 1796180000.0


def _rec(index, lane, t0, reduce_s, wall_s, annulus=5, bin_=1, failed=False, parts=None, selected=None):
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
    parts : dict of str to int, or None, default None
        Each partition's bin, written as ``config.per_partition``; None writes none.
    selected : list of str or None, default None
        ``config.selected``, the partitions the trial uses; None writes none.

    Returns
    -------
    rec : dict
        The record.
    """
    meta = {"failed": failed, "t_dispatch": t0}
    if lane is not None:
        meta["trial_card"] = lane
    config = {"params": {"bin": bin_}}
    if parts is not None:
        config["per_partition"] = {p: {"bin": b} for p, b in parts.items()}
    if selected is not None:
        config["selected"] = list(selected)
    return {"annulus": annulus, "index": index, "config": config,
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


def test_read_trials_keeps_the_selected_partitions_bins(tmp_path):
    recs = [_rec(0, -1, T0, 5.0, 10.0, bin_=1, parts={"A": 2, "B": 1}, selected=["A"]),
            _rec(1, -1, T0, 5.0, 10.0, bin_=1, parts={"A": 2, "B": 1}, selected=["A", "B"]),
            _rec(2, -1, T0, 5.0, 10.0, bin_=3, parts={"A": 2, "B": 1}),               # no selection: all
            _rec(3, -1, T0, 5.0, 10.0, bin_=4)]                                     # no partitions
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    trials, _ = tl.read_trials(str(tmp_path / "results.jsonl"), 6)
    assert [t["bins"] for t in trials] == [(2,), (1, 2), (1, 2), (4,)]
    assert [tl.bin_label(b) for b in [(1, 1, 1), (2,), (1, 2), (), (4, 4)]] == ["1", "2", "x", "x", "x"]


def _cost_side(trials, jobs, busy_s, cost, load=None):
    """Return one side of a ``card_shares.jsonl`` line, with only the counts the costs read.

    Parameters
    ----------
    trials, jobs : int
        The side's trials and jobs.
    busy_s, cost : float
        Its busy seconds (all of them with a cost) and estimated cost.
    load : float or None, default None
        The CPU workers' load; None leaves it out, as on a card.

    Returns
    -------
    side : dict
        The side.
    """
    side = {"trials": trials, "jobs": jobs, "busy_s": busy_s, "cost": cost, "cost_busy_s": busy_s,
            "cost_jobs": jobs, "workers": 1 if load is None else 48}
    if load is not None:
        side["load"] = load
    return side


def test_stretch_costs_and_pooled_costs(tmp_path):
    lanes = [0, -1, -1, 0, -1, -1]
    parts = [{"A": 1, "B": 1}, {"A": 1}, {"A": 2}, {"A": 1, "B": 1}, {"A": 2, "B": 2}, {"A": 2}]
    recs = [_rec(i, lanes[i], T0 + 10 * i, 50.0, 100.0 + 10 * i, parts=parts[i]) for i in range(6)]
    with open(tmp_path / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    trials, _ = tl.read_trials(str(tmp_path / "results.jsonl"), 6)
    e1 = {"annulus": 6, "place": "whole", "after_trials": 3, "trials": 3,
          "cards": [_cost_side(1, 10, 50.0, 5000.0)], "cpu": _cost_side(2, 20, 400.0, 4000.0, load=0.9)}
    e2 = {"annulus": 6, "place": "whole", "after_trials": 6, "trials": 3,
          "cards": [_cost_side(1, 12, 60.0, 6000.0)], "cpu": _cost_side(2, 24, 480.0, 4800.0, load=0.5)}
    entries = [dict(e1, annulus=5), dict(e1, place="split"), e1, e2]
    rows = tl.stretch_costs(trials, entries, 6)
    assert [r["after"] for r in rows] == [3, 6]
    r1, r2 = rows
    assert r1["end"] == pytest.approx(T0 + 140.0)
    assert (r1["card"]["records"], r1["card"]["s_trial"], r1["card"]["s_job"], r1["card"]["s_kcost"]) == (1, 50.0, 5.0, 10.0)
    assert (r1["cpu"]["records"], r1["cpu"]["s_trial"], r1["cpu"]["s_job"], r1["cpu"]["s_kcost"]) == (2, 200.0, 20.0, 100.0)
    assert r1["card"]["bins"] == {"1": 1} and r1["cpu"]["bins"] == {"1": 1, "2": 1}
    assert r2["cpu"]["bins"] == {"2": 2} and r2["load"] == 0.5
    assert [r["after"] for r in tl.stretch_costs(trials, entries, 6, since=T0 + 150.0)] == [6]
    pools = tl.pooled_costs(rows)
    assert [(p["lane"], p["bin"], p["load"]) for p in pools] == [
        ("card", "all", "any"), ("card", "1", "any"), ("cpu", "all", "full"), ("cpu", "all", "light"),
        ("cpu", "2", "light")]
    card, cpu = pools[1], pools[4]
    assert (pools[2]["trials"], pools[2]["s_trial"], pools[2]["s_kcost"]) == (2, 200.0, 100.0)  # mixed bins: all only
    assert (card["stretches"], card["trials"], card["jobs"]) == (2, 2, 22)
    assert (card["s_trial"], card["s_job"], card["s_kcost"]) == (55.0, 5.0, 10.0)
    assert (cpu["stretches"], cpu["s_trial"], cpu["s_job"], cpu["s_kcost"]) == (1, 240.0, 20.0, 100.0)
    bad = dict(e2, cards=[_cost_side(2, 12, 60.0, 6000.0)])           # the line counts 2 card trials, the records 1
    assert [p["stretches"] for p in tl.pooled_costs(tl.stretch_costs(trials, [e1, bad], 6))
            if p["lane"] == "card"] == [1, 1]
    with open(tmp_path / "card_shares.jsonl", "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    text = tl.report(str(tmp_path), 6, costs=True)
    block = text.split("lane costs per card_shares.jsonl stretch")[1].split("trials by bins")[0]
    lines = [ln for ln in block.splitlines()[2:] if ln.strip()]
    assert len(lines) == 2
    card_part, cpu_part = lines[0].split("|")[1].split(), lines[0].split("|")[2].split()
    assert card_part == ["1", "1", "10", "50.0", "5.0", "10.00", "1/0/0"]
    assert cpu_part == ["2", "2", "20", "200.0", "20.0", "100.00", "1/1/0"]
    assert "trials by bins over these stretches: card 1: 2, 2: 0, x: 0; CPU 1: 1, 2: 3, x: 0" in text
    pooled = [ln.split() for ln in text.split("pooled by lane")[1].splitlines()[2:] if ln.strip()]
    assert pooled == [["card", "all", "any", "2", "2", "22", "55.0", "5.00", "10.00"],
                      ["card", "1", "any", "2", "2", "22", "55.0", "5.00", "10.00"],
                      ["cpu", "all", "full", "1", "2", "20", "200.0", "20.00", "100.00"],
                      ["cpu", "all", "light", "1", "2", "24", "240.0", "20.00", "100.00"],
                      ["cpu", "2", "light", "1", "2", "24", "240.0", "20.00", "100.00"]]
    out = tmp_path / "costs.txt"
    when = datetime.fromtimestamp(T0 + 150.0).strftime("%Y-%m-%dT%H:%M")
    assert tl.main([str(tmp_path), "--annulus", "6", "--costs", "--since", when, "--out", str(out)]) == 0
    assert "since " + datetime.fromtimestamp(T0 + 150.0).strftime("%m-%d %H:%M") in out.read_text()


def test_lane_lines_and_summary_for_a_card_on_the_side(tmp_path):
    mst = __import__("datetime").timezone(__import__("datetime").timedelta(hours=-7))

    def line(after, span, cpu, card, at, annulus=6):
        """Return one card_lanes.jsonl line with a CPU lane and card 0."""
        return {"annulus": annulus, "after_trials": after, "span_s": span,
                "time": datetime.fromtimestamp(T0 + at, tz=mst).strftime("%Y-%m-%dT%H:%M:%S%z"),
                "lanes": [{"card": -1, "trials": cpu[0], "per_hour": cpu[1], "busy": cpu[2]},
                          {"card": 0, "trials": card[0], "per_hour": card[1], "busy": card[2]}]}

    entries = [line(25, 100.0, (25, 900.0, 0.5), (0, 0.0, 1.0), 100),
               line(50, 300.0, (18, 216.0, 0.9), (7, 84.0, 0.8), 400),
               line(75, 0.0, (25, 0.0, 0.0), (0, 0.0, 0.0), 410),          # no span: left out
               line(25, 50.0, (20, 1440.0, 0.7), (5, 360.0, 0.6), 500, annulus=5)]
    rows = tl.lane_lines(entries, 6)
    assert [r["after"] for r in rows] == [25, 50]
    assert rows[1]["lanes"][0] == {"trials": 7, "per_hour": 84.0, "busy": 0.8}
    assert [r["after"] for r in tl.lane_lines(entries, 6, since=T0 + 200)] == [50]
    s = tl.lane_summary(rows)
    assert (s["span_s"], s["trials"]) == (400.0, 50)
    assert s["per_hour"] == pytest.approx(450.0)
    assert s["lanes"][-1]["trials"] == 43 and s["lanes"][0]["trials"] == 7
    assert s["lanes"][0]["share"] == pytest.approx(0.14)
    assert s["lanes"][-1]["busy"] == pytest.approx((0.5 * 100 + 0.9 * 300) / 400)
    assert s["lanes"][0]["busy"] == pytest.approx((1.0 * 100 + 0.8 * 300) / 400)
    assert tl.lane_summary([]) == {"span_s": 0, "trials": 0, "per_hour": None, "lanes": {}}
    with open(tmp_path / "results.jsonl", "w") as f:
        for rec in (_rec(0, -1, T0, 5.0, 10.0), _rec(1, 0, T0 + 5, 15.0, 20.0)):
            f.write(json.dumps(rec) + "\n")
    with open(tmp_path / "card_lanes.jsonl", "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    text = tl.report(str(tmp_path), 6, card_lanes=True)
    block = text.split("card_lanes.jsonl lines since")[1]
    rows_txt = [ln for ln in block.split("summed over")[0].splitlines()[2:] if ln.strip()]
    assert len(rows_txt) == 2
    assert rows_txt[1].split("|")[1].split() == ["18", "216", "90", "%"]
    assert rows_txt[1].split("|")[2].split() == ["7", "84", "80", "%"]
    assert "summed over these 2 lines (0.11 h): 50 trials, 450 an hour" in text
    assert "CPU         43 trials  (86.0 % of them), 387 an hour, busy 80 % weighted by the spans" in text
    assert "card 0       7 trials  (14.0 % of them), 63 an hour, busy 85 % weighted by the spans" in text
