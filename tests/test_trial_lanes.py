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
