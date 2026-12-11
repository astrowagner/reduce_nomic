#!/usr/bin/env python3
"""Compare a klip-tpe search's speed before a pause and after its resume with other settings.

A run stopped mid-annulus and resumed with a different worker budget (here the cards carrying the search while
the CPU workers shrink to a few) keeps writing the same ``results.jsonl`` and ``card_lanes.jsonl``.  The
annulus' trials an hour are counted three ways in a window just before the pause and in the time since the
resume: (A) trials dispatched in the window over the time from the first dispatch to the last score, as
``card_lane_timing.py`` counts them; (B) trials scored in the window over its length; (C) the run's own lane
records, each the last 25 trials, over their summed spans.  The search's own trend at the old settings shows in
trials scored each clock hour, by lane and by phase, since its trials grow costlier as TPE settles.

Each lane's cost in a window comes from the trials of count (A): jobs a trial, the seconds a trial and a job as
the workers timed them (a CPU worker process' seconds, or a card's), and the wait from a trial's last job back to
its score, which grows while the main process is busy elsewhere, as when it makes a new best's images on the CPU
workers.  The window's new bests (trials whose score tops every earlier one in the annulus) are counted too.
Given each period's CPU worker budget (``--cores``, the cores the log's ``parallel:`` line gives) and threads a
job (``--threads``), one card is also put in cores two ways: a card's trials an hour over the CPU lane's trials
an hour per core, and a CPU trial's core-seconds (worker seconds times threads a job) over a card trial's seconds.

Usage: speed_before_after_resume.py RESULTS_JSONL CARD_LANES_JSONL --annulus N --resume T
       [--since T2] [--before S] [--n-iter N] [--cores C_BEFORE C_AFTER] [--threads T_BEFORE T_AFTER] [--tz TZ]

Returns
-------
stdout
    Each annulus' trials, clock span, trials an hour and minutes from the last annulus' last score to its first
    dispatch (the last annulus' steps after its search and this one's setup); annulus N's trials scored each clock
    hour by lane and by phase; the trials an hour before and after counted three ways, by lane, with the CPU
    workers' and cards' busy fractions and the cards' fraction run dry; each lane's jobs and seconds a trial,
    seconds a job and wait from last job back to score; the window's new bests and trials that waited over 60 s
    to be scored; one card in cores [--cores and --threads given]; and the hours left in annulus N at each speed
    [--n-iter given].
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
        (the trial's number in its annulus), ``phase``, ``score``, ``lane`` (-1 for the CPU workers, else the card),
        ``t0`` (dispatch, Unix seconds), ``red`` (seconds to the last job back), ``wall`` (seconds to the score),
        ``ts`` (the score's time), and the trial's jobs and their seconds as the workers timed them, ``cpu_jobs``
        and ``cpu_s`` on the CPU workers, ``card_jobs`` and ``card_s`` on a card (``meta.job`` and ``meta.job_clean``
        together).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            parts = [m.get("job") or {}, m.get("job_clean") or {}]
            rows.append(dict(ann=r.get("annulus"), index=r.get("index"), phase=r.get("phase"), score=r.get("score"),
                             lane=m.get("trial_card", -1), t0=m.get("t_dispatch"), red=r.get("reduce_s"),
                             wall=r.get("wall_s"),
                             cpu_jobs=sum((p.get("cpu") or {}).get("jobs", 0) for p in parts),
                             cpu_s=sum((p.get("cpu") or {}).get("s", 0.0) for p in parts),
                             card_jobs=sum((p.get(k) or {}).get("jobs", 0) for p in parts for k in p if k.startswith("card")),
                             card_s=sum((p.get(k) or {}).get("s", 0.0) for p in parts for k in p if k.startswith("card"))))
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
        One row per record: ``ann`` (counted from 1, as the log counts them), ``t_end`` and ``t_start`` (Unix
        seconds), ``span`` (s), ``trials`` (all lanes), and for each lane L in ``cpu``, ``card0``, ``card1``
        its trials ``L_n`` and busy fraction ``L_busy``, and for a card the fraction of the span it sat with no
        trial to run, ``L_dry`` (the record's ``idle_dry``; NaN where a record has none).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            row = dict(ann=r["annulus"], span=r["span_s"], t_end=pd.Timestamp(r["time"]).timestamp(),
                       trials=sum(x["trials"] for x in r["lanes"]))
            for x in r["lanes"]:
                key = "cpu" if x["card"] < 0 else f"card{x['card']}"
                row[f"{key}_n"], row[f"{key}_busy"] = x["trials"], x["busy"]
                if x["card"] >= 0:
                    row[f"{key}_dry"] = x.get("idle_dry", np.nan)
            rows.append(row)
    lanes = pd.DataFrame(rows)
    lanes["t_start"] = lanes.t_end - lanes.span
    return lanes


def clock(t, tz):
    """Format a Unix time as month-day hour:minute in a time zone.

    Parameters
    ----------
    t : float
        Unix seconds.
    tz : str
        IANA time zone, such as ``America/Phoenix``.

    Returns
    -------
    text : str
        The time as ``MM-DD HH:MM``.
    """
    return pd.Timestamp(t, unit="s", tz="UTC").tz_convert(tz).strftime("%m-%d %H:%M")


def annulus_spans(d, tz):
    """Describe each annulus' search: its trials, clock span, speed and gap after the annulus before it.

    Parameters
    ----------
    d : pandas.DataFrame
        The records of :func:`read_records`.
    tz : str
        IANA time zone for the clock times.

    Returns
    -------
    lines : list of str
        One line per annulus, counted from 1.
    """
    lines, prev = [], None
    for a, s in d.groupby("ann"):
        t1, t2, n = s.t0.min(), s.ts.max(), s["index"].nunique()
        gap = "" if prev is None else f"; {(t1 - prev) / 60:.1f} min after the last annulus' last score"
        lines.append(f"  annulus {a + 1}: {n} trials, {clock(t1, tz)} to {clock(t2, tz)}, {(t2 - t1) / 3600:.2f} h, "
                     f"{n / ((t2 - t1) / 3600):.0f} an hour{gap}")
        prev = t2
    return lines


def hourly(d, annulus, tz):
    """Count an annulus' trials scored in each clock hour, by lane and by phase.

    Parameters
    ----------
    d : pandas.DataFrame
        The records of :func:`read_records`.
    annulus : int
        The annulus, counted from 1.
    tz : str
        IANA time zone for the hours.

    Returns
    -------
    table : pandas.DataFrame
        One row per clock hour: trials by lane (``CPU``, ``card 0``, ...), ``all``, and trials by phase.
    """
    a = d[(d.ann == annulus - 1) & (d.phase != "seed")].copy()
    a["hour"] = pd.to_datetime(a.ts, unit="s", utc=True).dt.tz_convert(tz).dt.strftime("%m-%d %H:00")
    by_lane = a.pivot_table(index="hour", columns="lane", values="index", aggfunc="count", fill_value=0)
    by_lane.columns = ["CPU" if c < 0 else f"card {int(c)}" for c in by_lane.columns]
    by_lane["all"] = by_lane.sum(axis=1)
    by_phase = a.pivot_table(index="hour", columns="phase", values="index", aggfunc="count", fill_value=0)
    return pd.concat([by_lane, by_phase], axis=1)


def window_lines(d, lanes, annulus, lo, hi, label, tz, cores=None, threads=None):
    """Count an annulus' trials an hour in one window three ways, with each lane's share and cost.

    Parameters
    ----------
    d : pandas.DataFrame
        The records of :func:`read_records`.
    lanes : pandas.DataFrame
        The lane records of :func:`read_lanes`.
    annulus : int
        The annulus, counted from 1.
    lo, hi : float
        The window's start and end, Unix seconds; a start before the annulus' first dispatch moves to it.
    label : str
        The window's name.
    tz : str
        IANA time zone for the clock times.
    cores : float or None, default None
        The CPU workers' budget in cores in the window, as the log's ``parallel:`` line gives it; with
        ``threads``, one card is put in cores. None leaves that out.
    threads : float or None, default None
        Threads a CPU job in the window, the ``parallel:`` line's base (a long job may get more).

    Returns
    -------
    lines : list of str
        The window's counts (A), (B) and (C), described in the module's doc; the CPU workers' and the cards'
        busy fractions and the cards' fraction run dry; each lane's trials an hour, median jobs a trial, median and
        mean seconds a trial, seconds a job, and median and 90th percentile wait from last job back to score over
        count (A)'s trials; the new bests scored in the window and the trials that waited over 60 s to be scored;
        and one card in cores two ways [cores and threads given].
    rate_b : float
        Trials scored an hour in the window, count (B).
    """
    a = d[(d.ann == annulus - 1) & (d.phase != "seed")]
    lo = max(lo, a.t0.min())
    disp = a[(a.t0 >= lo) & (a.ts <= hi)]
    span_a = (disp.ts.max() - disp.t0.min()) / 3600.0
    rate_a = len(disp) / span_a
    n_b = int(((a.ts > lo) & (a.ts <= hi)).sum())
    rate_b = n_b / ((hi - lo) / 3600.0)
    s = lanes[(lanes.ann == annulus) & (lanes.t_start >= lo - 1) & (lanes.t_end <= hi + 1)]
    h = s.span.sum() / 3600.0
    cards = sorted(c[:-2] for c in s.columns if c.startswith("card") and c.endswith("_n"))
    per_lane = ", ".join([f"CPU {s.cpu_n.sum() / h:.0f}"] + [f"{c.replace('card', 'card ')} {s[c + '_n'].sum() / h:.0f}"
                                                            for c in cards])
    busy = " / ".join(f"{np.average(s[c + '_busy'], weights=s.span):.0%}" for c in cards)
    dry = " / ".join(f"{np.average(s[c + '_dry'].fillna(0.0), weights=s.span):.0%}" if c + "_dry" in s else "-"
                     for c in cards)
    cpu_busy = np.average(s.cpu_busy, weights=s.span)
    card_s = " / ".join(f"{(s[c + '_busy'] * s.span).sum() / s[c + '_n'].sum():.1f}" for c in cards)
    lines = [f"  {label}, {clock(lo, tz)} to {clock(hi, tz)}:",
             f"    (A) {len(disp)} trials dispatched, first dispatch to last score: {rate_a:.0f} an hour",
             f"    (B) {n_b} trials scored in the window's {(hi - lo) / 3600:.2f} h: {rate_b:.0f} an hour",
             f"    (C) {len(s)} lane records, {int(s.trials.sum())} trials in {h:.2f} h: {s.trials.sum() / h:.0f} an hour "
             f"({per_lane}); CPU workers busy {cpu_busy:.0%}, cards busy {busy}, cards run dry {dry}, "
             f"card s a trial {card_s}",
             "    cost of (A)'s trials, as the workers timed their jobs, and the wait from last job back to score:"]
    cpu = disp[disp.lane < 0]
    wait = disp.wall - disp.red
    lines.append(f"      CPU workers: {len(cpu)} trials, {len(cpu) / span_a:.0f} an hour; {cpu.cpu_jobs.median():.0f} jobs a "
                 f"trial; worker s a trial median {cpu.cpu_s.median():.0f}, mean {cpu.cpu_s.mean():.0f}; "
                 f"worker s a job {cpu.cpu_s.sum() / cpu.cpu_jobs.sum():.1f}; wait median {wait[disp.lane < 0].median():.1f} s, "
                 f"90 % {wait[disp.lane < 0].quantile(0.9):.1f} s")
    for card in sorted(disp.lane[disp.lane >= 0].unique()):
        g = disp[disp.lane == card]
        lines.append(f"      card {int(card)}: {len(g)} trials, {len(g) / span_a:.0f} an hour; {g.card_jobs.median():.0f} jobs "
                     f"a trial; card s a trial median {g.card_s.median():.1f}, mean {g.card_s.mean():.1f}; card s a job "
                     f"{g.card_s.sum() / g.card_jobs.sum():.2f}; wait median {wait[disp.lane == card].median():.1f} s, "
                     f"90 % {wait[disp.lane == card].quantile(0.9):.1f} s")
    first = d[d.ann == annulus - 1].sort_values(["index", "t0"]).drop_duplicates("index")  # the seed counts, a re-run not
    best = first.score.fillna(-np.inf).cummax().shift(1, fill_value=-np.inf)
    new_best = first[first.score.fillna(-np.inf) > best]
    nb = new_best[(new_best.ts > lo) & (new_best.ts <= hi)]
    lines.append(f"    new bests scored in the window: {len(nb)}"
                 + (f" (evaluations {', '.join(str(int(i) + 1) for i in nb['index'])})" if 0 < len(nb) <= 12 else "")
                 + f"; trials that waited over 60 s to be scored: {int((wait > 60).sum())} of {len(disp)}")
    if cores and threads:
        on_card = disp[disp.lane >= 0]
        per_card = len(on_card) / span_a / max(on_card.lane.nunique(), 1)
        per_core = len(cpu) / span_a / cores
        core_s = threads * cpu.cpu_s.mean()
        lines.append(f"      one card in cores: {per_card:.0f} trials an hour a card over {per_core:.2f} a core of "
                     f"{cores:.0f} = {per_card / per_core:.0f}; a CPU trial's {core_s:.0f} core s ({threads:.0f} threads "
                     f"a job) over a card trial's {on_card.card_s.mean():.1f} s = {core_s / on_card.card_s.mean():.0f}")
    return lines, rate_b


def main(argv=None):
    """Print the speed and each lane's cost before the pause and since the resume, and the hours left in the annulus.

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
    ap.add_argument("--annulus", type=int, required=True, help="annulus, counted from 1")
    ap.add_argument("--resume", type=float, required=True, help="the resumed process' start, Unix seconds")
    ap.add_argument("--since", type=float, default=None,
                    help="start of the window after the resume, Unix seconds, to leave out a stall after it "
                         "(default the first dispatch after --resume)")
    ap.add_argument("--before", type=float, default=3000.0,
                    help="seconds of the old settings kept, back from the pause's last score (default 3000)")
    ap.add_argument("--n-iter", type=int, default=None,
                    help="the annulus' evaluations in all, its seed included as the log counts them, for the hours left")
    ap.add_argument("--cores", type=float, nargs=2, default=(None, None), metavar=("BEFORE", "AFTER"),
                    help="the CPU workers' budget in cores before the pause and since the resume (the log's parallel: lines)")
    ap.add_argument("--threads", type=float, nargs=2, default=(None, None), metavar=("BEFORE", "AFTER"),
                    help="threads a CPU job before the pause and since the resume (the parallel: lines' base)")
    ap.add_argument("--tz", default="America/Phoenix", help="time zone for clock times (default America/Phoenix)")
    a = ap.parse_args(argv)
    d, lanes = read_records(a.results), read_lanes(a.lanes)
    ann = d[(d.ann == a.annulus - 1) & (d.phase != "seed")]
    paused = ann[ann.ts < a.resume].ts.max()
    first_after = ann[ann.t0 >= a.resume].t0.min()
    print("each annulus' search:")
    print("\n".join(annulus_spans(d, a.tz)))
    print(f"\nannulus {a.annulus}, trials scored each clock hour ({a.tz}), by lane and by phase:")
    print(hourly(d, a.annulus, a.tz).to_string())
    print(f"\npaused after the score at {clock(paused, a.tz)}; resumed process started {clock(a.resume, a.tz)}, "
          f"first dispatch {clock(first_after, a.tz)} ({(first_after - a.resume) / 60:.1f} min of setup)")
    lb, rb = window_lines(d, lanes, a.annulus, paused - a.before, paused, "before the pause", a.tz,
                          a.cores[0], a.threads[0])
    since = first_after if a.since is None else a.since
    la, ra = window_lines(d, lanes, a.annulus, since, ann.ts.max(), "since the resume", a.tz,
                          a.cores[1], a.threads[1])
    print("\n".join(lb + la))
    print(f"  since the resume over before the pause, count (B): {ra / rb:.2f}")
    if a.n_iter:
        left = a.n_iter - d[d.ann == a.annulus - 1]["index"].nunique()
        print(f"\nannulus {a.annulus}: {left} trials left of {a.n_iter} at the last score; {left / ra:.1f} h at "
              f"{ra:.0f} an hour, {left / rb:.1f} h at {rb:.0f} an hour")
    return 0


if __name__ == "__main__":
    sys.exit(main())
