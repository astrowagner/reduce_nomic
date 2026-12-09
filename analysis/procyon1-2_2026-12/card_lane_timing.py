#!/usr/bin/env python3
"""Time each lane's trials of a klip-tpe search from its ``results.jsonl``, the cards' handoffs included.

Under ``--gpu-place side`` each card has a lane of its own beside the CPU workers'.  A record gives its lane
(``meta.trial_card``, -1 for the CPU workers), when its reductions were dispatched (``meta.t_dispatch``), the
seconds to its last reduction back (``reduce_s``) and to its score (``wall_s``), and its jobs' seconds by where
they ran (``meta.job`` and ``meta.job_clean``, under ``cpu``, ``card`` and ``card1``), as the workers timed them.
On a card, consecutive trials whose later one was dispatched before the earlier came back ran back to back with
work queued, so the interval between their returns, less the later trial's card seconds, is time the card spent
outside its jobs with the trial waiting: the jobs' handoffs between the main process and the card's worker.

Usage: card_lane_timing.py RESULTS_JSONL --annulus N [--split T ...] [--before S] [--skip S]

Returns
-------
stdout
    For each period (before the first ``--split``, limited to its last ``--before`` seconds; between splits;
    after the last) and each lane: trials, trials an hour, card seconds and CPU worker-seconds a trial, the
    median and 90th percentile of dispatch to last job back and of back to scored; for a card's lane, the trials
    run back to back, their median interval, card seconds and seconds outside the card's jobs (a trial's and a
    job's), and the card's seconds over the period.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd


def read_trials(path, annulus):
    """Read one annulus' search trials from a run's ``results.jsonl``.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.
    annulus : int
        The annulus, counted from 1 as the log counts them (the records count from 0).

    Returns
    -------
    trials : pandas.DataFrame
        One row per trial with times, sorted by dispatch: ``lane`` (-1 for the CPU workers), ``t0`` (dispatch,
        Unix seconds), ``red`` and ``wall`` (seconds to the last job back and to the score), ``t_back`` and
        ``t_scored``, ``card_jobs`` and ``card_s`` (its jobs on a card and their seconds), ``cpu_jobs`` and
        ``cpu_s`` (on the CPU workers, worker-seconds).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("annulus") != annulus - 1 or r.get("phase") == "seed":
                continue
            m = r.get("meta") or {}
            parts = [m.get("job") or {}, m.get("job_clean") or {}]
            rows.append(dict(
                lane=m.get("trial_card", -1), t0=m.get("t_dispatch"), wall=r.get("wall_s"), red=r.get("reduce_s"),
                card_jobs=sum((d.get(k) or {}).get("jobs", 0) for d in parts for k in d if k.startswith("card")),
                card_s=sum((d.get(k) or {}).get("s", 0.0) for d in parts for k in d if k.startswith("card")),
                cpu_jobs=sum((d.get("cpu") or {}).get("jobs", 0) for d in parts),
                cpu_s=sum((d.get("cpu") or {}).get("s", 0.0) for d in parts)))
    d = pd.DataFrame(rows).dropna(subset=["t0", "wall", "red"]).sort_values("t0").reset_index(drop=True)
    d["t_back"] = d.t0 + d.red
    d["t_scored"] = d.t0 + d.wall
    return d


def lane_lines(g, label):
    """Describe one lane's trials in one period.

    Parameters
    ----------
    g : pandas.DataFrame
        The lane's rows of :func:`read_trials` in the period.
    label : str
        The lane's name.

    Returns
    -------
    lines : list of str
        One line for the lane, and one more for a card's back-to-back trials.
    """
    span_h = (g.t_scored.max() - g.t0.min()) / 3600.0
    wait = g.wall - g.red
    out = [f"  {label}: {len(g)} trials, {len(g) / span_h:.0f} an hour; card s a trial {g.card_s.median():.2f}, "
           f"CPU worker-s a trial {g.cpu_s.median():.2f}; dispatch to last job back {g.red.median():.2f} s "
           f"(90 % {g.red.quantile(0.9):.2f}), back to scored {wait.median():.2f} s (90 % {wait.quantile(0.9):.2f})"]
    if label.startswith("card") and len(g) > 5:
        g = g.sort_values("t_back")
        prev = g.t_back.shift(1)
        b2b = g.t0 < prev
        gap = (g.t_back - prev)[b2b]
        dts = g.card_s[b2b]
        jobs = max(float(g.card_jobs.median()), 1.0)
        busy = g.card_s.sum() / (g.t_back.max() - g.t0.min())
        out.append(f"      back to back {int(b2b.sum())} of {len(g)}: {gap.median():.2f} s between returns, "
                   f"{dts.median():.2f} s of it card time, {(gap - dts).median():.2f} s outside the card's jobs "
                   f"({(gap - dts).median() / jobs * 1e3:.0f} ms a job, {jobs:.0f} jobs a trial); "
                   f"card seconds over the period {busy:.2f}")
    return out


def main(argv=None):
    """Print the lanes' timing for each period.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", help="the run's results.jsonl")
    ap.add_argument("--annulus", type=int, required=True, help="annulus, counted from 1")
    ap.add_argument("--split", type=float, nargs="*", default=[],
                    help="Unix times between periods, such as a resume's start")
    ap.add_argument("--before", type=float, default=3600.0,
                    help="seconds of the first period kept, counted back from the first split (default 3600)")
    ap.add_argument("--skip", type=float, default=60.0,
                    help="seconds after each split left out, a resume's start (default 60)")
    a = ap.parse_args(argv)
    d = read_trials(a.results, a.annulus)
    edges = [-np.inf] + sorted(a.split) + [np.inf]
    print(f"annulus {a.annulus}: {len(d)} trials with times")
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(lo):
            sub = d[(d.t0 < hi) & (d.t0 >= (hi - a.before if np.isfinite(hi) else -np.inf))]
        else:
            sub = d[(d.t0 >= lo + a.skip) & (d.t0 < hi)]
        if sub.empty:
            continue
        t1 = pd.Timestamp(sub.t0.min(), unit="s", tz="UTC").tz_convert("America/Phoenix")
        t2 = pd.Timestamp(sub.t_scored.max(), unit="s", tz="UTC").tz_convert("America/Phoenix")
        total_h = (sub.t_scored.max() - sub.t0.min()) / 3600.0
        print(f"\n{t1:%Y-%m-%d %H:%M}-{t2:%H:%M} MST: {len(sub)} trials, {len(sub) / total_h:.0f} an hour")
        for lane in sorted(sub.lane.unique()):
            for line in lane_lines(sub[sub.lane == lane], "CPU workers" if lane < 0 else f"card {int(lane)}"):
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
