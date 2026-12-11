#!/usr/bin/env python3
"""Measure how long a klip-tpe search stops scoring after each new best, and how often its cards run dry.

At each new best the runner makes the best's images and, with ``fm_preview`` on (the default), one extra clean
KLIP-FM reduction for the live window (``Runner._set_best_images``), in the main process and on the CPU workers
only, since during a search no reduction goes to a card with a worker free.  Until it is done no trial is scored
or handed out, so the lanes run dry once their queued trials are done.  The time from a new best's score to the
next trial's score measures that stop; the lane records' ``idle_dry`` measures the cards' share of the time they
sat with no trial to run.  A run's resumes split it into periods with their own settings.

Usage: new_best_stalls.py RESULTS_JSONL CARD_LANES_JSONL [--resume T ...] [--label NAME ...] [--tz TZ]

Returns
-------
stdout
    For each annulus and period: its new bests (trials whose score tops every earlier one in the annulus, the
    seed included, a re-run after a resume not), the minutes from each to the next score (median, maximum and
    sum, a gap holding a resume left out) and the median gap between scores; each new best of the last annulus
    with its time and phase, and for one run again after a resume the minutes from the re-run's score to the next;
    and, from the lane records, the CPU workers' busy fraction and the cards' busy and dry fractions,
    span-weighted, a record holding a resume left out.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd


def read_records(path):
    """Read every trial record of a run's ``results.jsonl``.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.

    Returns
    -------
    records : pandas.DataFrame
        One row per record with times: ``ann`` (the annulus counted from 0, as the records count them), ``index``
        (the trial's number in its annulus), ``phase``, ``score``, ``t0`` (dispatch, Unix seconds), ``wall``
        (seconds to the score) and ``ts`` (the score's time).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                m = r.get("meta") or {}
                rows.append(dict(ann=r.get("annulus"), index=r.get("index"), phase=r.get("phase"), score=r.get("score"),
                                 t0=m.get("t_dispatch"), wall=r.get("wall_s")))
    d = pd.DataFrame(rows).dropna(subset=["t0", "wall"])
    d["ts"] = d.t0 + d.wall
    return d


def read_lanes(path):
    """Read a run's lane records from ``card_lanes.jsonl``.

    Parameters
    ----------
    path : str
        The run's ``card_lanes.jsonl``, one record a stretch of 25 trials.

    Returns
    -------
    lanes : pandas.DataFrame
        One row per record: ``ann`` (counted from 1, as the log counts them), ``t_start`` and ``t_end`` (Unix
        seconds), ``span`` (s), the CPU workers' busy fraction ``cpu_busy``, and for each card C its busy
        fraction ``cardC_busy`` and the fraction of the span it sat with no trial to run, ``cardC_dry`` (NaN where
        a record has none).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                row = dict(ann=r["annulus"], span=r["span_s"], t_end=pd.Timestamp(r["time"]).timestamp())
                for x in r["lanes"]:
                    key = "cpu" if x["card"] < 0 else f"card{x['card']}"
                    row[f"{key}_busy"] = x["busy"]
                    if x["card"] >= 0:
                        row[f"{key}_dry"] = x.get("idle_dry", np.nan)
                rows.append(row)
    lanes = pd.DataFrame(rows)
    lanes["t_start"] = lanes.t_end - lanes.span
    return lanes


def period_of(t, resumes, labels):
    """Name the period a time falls in, the periods being split by the resumes.

    Parameters
    ----------
    t : float
        Unix seconds.
    resumes : list of float
        The resumed processes' starts, Unix seconds, in order.
    labels : list of str
        One name per period, ``len(resumes) + 1`` of them.

    Returns
    -------
    label : str
        The period's name.
    """
    return labels[int(np.searchsorted(resumes, t, side="right"))]


def holds_resume(lo, hi, resumes):
    """Tell whether an interval holds a resume.

    Parameters
    ----------
    lo, hi : float
        The interval's start and end, Unix seconds.
    resumes : list of float
        The resumed processes' starts, Unix seconds.

    Returns
    -------
    holds : bool
        True if a resume falls in (lo, hi].
    """
    return any(lo < r <= hi for r in resumes)


def new_bests(d, resumes, labels, tz):
    """Find each annulus' new bests and the minutes from each to the next trial's score.

    Parameters
    ----------
    d : pandas.DataFrame
        The records of :func:`read_records`.
    resumes : list of float
        The resumed processes' starts, Unix seconds.
    labels : list of str
        One name per period between the resumes.
    tz : str
        IANA time zone for the clock times.

    Returns
    -------
    bests : pandas.DataFrame
        One row per new best: ``ann`` (counted from 1), ``eval`` (counted from 1, as the log counts them),
        ``phase``, ``score``, ``at`` (the score's clock time), ``period``, ``gap_min`` (minutes to the next score,
        NaN for the last), ``holds_resume`` (whether that gap holds a resume), and for a new best run again after a
        resume (a second record of its index), ``rerun_at`` and ``rerun_gap_min``, the re-run's score time and the
        minutes from it to the next score (empty and NaN otherwise); ``med_gap_s`` is the annulus' median gap
        between scores in seconds, gaps holding a resume left out.
    """
    out = []
    for a, s in d.groupby("ann"):
        first = s.sort_values(["index", "t0"]).drop_duplicates("index")
        before = first.score.fillna(-np.inf).cummax().shift(1, fill_value=-np.inf)
        nb = first[first.score.fillna(-np.inf) > before]
        ts = np.sort(s.ts.values)
        gaps = np.diff(ts)
        keep = np.array([not holds_resume(lo, hi, resumes) for lo, hi in zip(ts[:-1], ts[1:])], dtype=bool)
        med = float(np.median(gaps[keep])) if keep.any() else np.nan
        clock = lambda t: pd.Timestamp(t, unit="s", tz="UTC").tz_convert(tz).strftime("%m-%d %H:%M")
        for _, r in nb.iterrows():
            later = ts[ts > r.ts]
            nxt = later[0] if len(later) else np.nan
            again = s[(s["index"] == r["index"]) & (s.t0 > r.t0)]
            rerun_at, rerun_gap = "", np.nan
            if len(again):
                t_again = again.ts.min()
                after = ts[ts > t_again]
                rerun_at = clock(t_again)
                rerun_gap = (after[0] - t_again) / 60.0 if len(after) else np.nan
            out.append(dict(ann=int(a) + 1, eval=int(r["index"]) + 1, phase=r.phase, score=r.score, at=clock(r.ts),
                            period=period_of(r.ts, resumes, labels),
                            gap_min=(nxt - r.ts) / 60.0 if np.isfinite(nxt) else np.nan,
                            holds_resume=bool(np.isfinite(nxt) and holds_resume(r.ts, nxt, resumes)),
                            rerun_at=rerun_at, rerun_gap_min=rerun_gap, med_gap_s=med))
    return pd.DataFrame(out)


def main(argv=None):
    """Print each annulus' new-best stops and its cards' dry time, by period.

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
    ap.add_argument("lanes", help="the run's card_lanes.jsonl")
    ap.add_argument("--resume", type=float, nargs="*", default=[], help="the resumed processes' starts, Unix seconds")
    ap.add_argument("--label", nargs="*", default=None,
                    help="a name for each period between the resumes, one more than the resumes (default period 1, 2, ...)")
    ap.add_argument("--tz", default="America/Phoenix", help="time zone for clock times (default America/Phoenix)")
    a = ap.parse_args(argv)
    resumes = sorted(a.resume)
    labels = a.label or [f"period {i + 1}" for i in range(len(resumes) + 1)]
    if len(labels) != len(resumes) + 1:
        ap.error("give one --label more than --resume times")
    d, lanes = read_records(a.results), read_lanes(a.lanes)
    nb = new_bests(d, resumes, labels, a.tz)
    print("new bests by annulus and period, and the minutes from each to the next score:")
    for (ann, per), g in nb.groupby(["ann", "period"], sort=False):
        gg = g[~g.holds_resume & g.gap_min.notna()]
        stats = (f"median {gg.gap_min.median():.1f}, max {gg.gap_min.max():.1f}, sum {gg.gap_min.sum():.0f}"
                 if len(gg) else "none measured yet")
        print(f"  annulus {ann}, {per}: {len(g)} new bests; minutes to the next score: {stats} "
              f"(median gap between scores {g.med_gap_s.iloc[0]:.1f} s)")
    last = nb.ann.max()
    print(f"\nannulus {last}'s new bests:")
    print(nb[nb.ann == last][["eval", "phase", "score", "at", "period", "gap_min", "holds_resume", "rerun_at",
                               "rerun_gap_min"]].to_string(index=False, float_format=lambda v: f"{v:.2f}", na_rep="-"))
    lanes["period"] = [period_of(t, resumes, labels) for t in lanes.t_start]
    lanes = lanes[[not holds_resume(lo, hi, resumes) for lo, hi in zip(lanes.t_start, lanes.t_end)]]
    cards = sorted(c[:-5] for c in lanes.columns if c.startswith("card") and c.endswith("_busy"))
    print("\nlane records by annulus and period (span-weighted, a record holding a resume left out):")
    for (ann, per), g in lanes.groupby(["ann", "period"], sort=False):
        w = g.span
        busy = " / ".join(f"{np.average(g[c + '_busy'].fillna(0), weights=w):.0%}" for c in cards)
        dry = " / ".join(f"{np.average(g[c + '_dry'].fillna(0), weights=w):.0%}" for c in cards)
        print(f"  annulus {ann}, {per}: {len(g)} records over {w.sum() / 3600:.2f} h; CPU workers busy "
              f"{np.average(g.cpu_busy, weights=w):.0%}; cards busy {busy}; cards dry {dry}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
