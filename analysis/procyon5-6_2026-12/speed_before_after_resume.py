#!/usr/bin/env python3
"""Compare a klip-tpe search's speed before a pause and after its resume with other settings.

A run stopped mid-annulus and resumed with a different worker budget (here the cards carrying the search while
the CPU workers shrink to a few) keeps writing the same ``results.jsonl`` and ``card_lanes.jsonl``.  The
annulus' trials an hour are counted three ways in a window just before the pause and in the time since the
resume: (A) trials dispatched in the window over the time from the first dispatch to the last score, as
``card_lane_timing.py`` counts them; (B) trials scored in the window over its length; (C) the run's own lane
records, each the last 25 trials, over their summed spans.  The search's own trend at the old settings shows in
trials scored each clock hour, by lane and by phase, since its trials grow costlier as TPE settles.

Usage: speed_before_after_resume.py RESULTS_JSONL CARD_LANES_JSONL --annulus N --resume T
       [--before S] [--n-iter N] [--tz TZ]

Returns
-------
stdout
    Each annulus' trials, clock span, trials an hour and minutes from the last annulus' last score to its first
    dispatch (the last annulus' steps after its search and this one's setup); annulus N's trials scored each clock
    hour by lane and by phase; the trials an hour before and after counted three ways, by lane, with the cards'
    busy fraction and card seconds a trial; and the hours left in annulus N at each speed.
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
        (the trial's number in its annulus), ``phase``, ``lane`` (-1 for the CPU workers, else the card),
        ``t0`` (dispatch, Unix seconds), ``wall`` (seconds to the score) and ``ts`` (the score's time).
    """
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("meta") or {}
            rows.append(dict(ann=r.get("annulus"), index=r.get("index"), phase=r.get("phase"),
                             lane=m.get("trial_card", -1), t0=m.get("t_dispatch"), wall=r.get("wall_s")))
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
        its trials ``L_n`` and busy fraction ``L_busy``.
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


def window_lines(d, lanes, annulus, lo, hi, label, tz):
    """Count an annulus' trials an hour in one window three ways, with each lane's share.

    Parameters
    ----------
    d : pandas.DataFrame
        The records of :func:`read_records`.
    lanes : pandas.DataFrame
        The lane records of :func:`read_lanes`.
    annulus : int
        The annulus, counted from 1.
    lo, hi : float
        The window's start and end, Unix seconds.
    label : str
        The window's name.
    tz : str
        IANA time zone for the clock times.

    Returns
    -------
    lines : list of str
        The window's counts (A), (B) and (C), described in the module's doc.
    rate_b : float
        Trials scored an hour in the window, count (B).
    """
    a = d[(d.ann == annulus - 1) & (d.phase != "seed")]
    disp = a[(a.t0 >= lo) & (a.ts <= hi)]
    rate_a = len(disp) / ((disp.ts.max() - disp.t0.min()) / 3600.0)
    n_b = int(((a.ts > lo) & (a.ts <= hi)).sum())
    rate_b = n_b / ((hi - lo) / 3600.0)
    s = lanes[(lanes.ann == annulus) & (lanes.t_start >= lo - 1) & (lanes.t_end <= hi + 1)]
    h = s.span.sum() / 3600.0
    cards = sorted(c[:-2] for c in s.columns if c.startswith("card") and c.endswith("_n"))
    per_lane = ", ".join([f"CPU {s.cpu_n.sum() / h:.0f}"] + [f"{c.replace('card', 'card ')} {s[c + '_n'].sum() / h:.0f}"
                                                            for c in cards])
    busy = " / ".join(f"{np.average(s[c + '_busy'], weights=s.span):.0%}" for c in cards)
    card_s = " / ".join(f"{(s[c + '_busy'] * s.span).sum() / s[c + '_n'].sum():.1f}" for c in cards)
    return [f"  {label}, {clock(lo, tz)} to {clock(hi, tz)}:",
            f"    (A) {len(disp)} trials dispatched, first dispatch to last score: {rate_a:.0f} an hour",
            f"    (B) {n_b} trials scored in the window's {(hi - lo) / 3600:.2f} h: {rate_b:.0f} an hour",
            f"    (C) {len(s)} lane records, {int(s.trials.sum())} trials in {h:.2f} h: {s.trials.sum() / h:.0f} an hour "
            f"({per_lane}); cards busy {busy}, card s a trial {card_s}"], rate_b


def main(argv=None):
    """Print the speed before the pause and since the resume, and the hours left in the annulus.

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
    ap.add_argument("--before", type=float, default=3000.0,
                    help="seconds of the old settings kept, back from the pause's last score (default 3000)")
    ap.add_argument("--n-iter", type=int, default=None,
                    help="the annulus' evaluations in all, its seed included as the log counts them, for the hours left")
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
    lb, rb = window_lines(d, lanes, a.annulus, paused - a.before, paused, "before the pause", a.tz)
    la, ra = window_lines(d, lanes, a.annulus, first_after, ann.ts.max(), "since the resume", a.tz)
    print("\n".join(lb + la))
    print(f"  since the resume over before the pause, count (B): {ra / rb:.2f}")
    if a.n_iter:
        left = a.n_iter - d[d.ann == a.annulus - 1]["index"].nunique()
        print(f"\nannulus {a.annulus}: {left} trials left of {a.n_iter} at the last score; {left / ra:.1f} h at "
              f"{ra:.0f} an hour, {left / rb:.1f} h at {rb:.0f} an hour")
    return 0


if __name__ == "__main__":
    sys.exit(main())
