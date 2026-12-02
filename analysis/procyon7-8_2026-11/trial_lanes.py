#!/usr/bin/env python3
"""Time a KLIP-TPE run's whole trials by where they ran, the card or the CPU workers.

Under ``--gpu-place whole`` each trial runs wholly on a card or on the CPU workers, and its record in
``results.jsonl`` says which (``meta.trial_card``: -1 for the CPU workers, k for card k).  This script
streams the records of one annulus and, over stretches of finish time, prints per lane: the trials
finished, the median and mean seconds from dispatch to reduced (``reduce_s``) and from dispatch to scored
(``wall_s``), and the median ``bin``.  It also prints the trials in flight at each stretch's middle
(dispatched and not yet scored), how many of them were on each lane, and how many had been reduced and
waited for the search to take them, which takes trials in the order they went out.

A trial is dispatched at ``meta.t_dispatch``, reduced at ``t_dispatch + reduce_s`` and scored at
``t_dispatch + wall_s``.  Failed trials and records without these fields are skipped and counted.  The
run may still be writing; lines that do not parse are skipped and counted.

The file name leaves out "klip_tpe" on purpose: KLIP-TPE's liveness scan counts as one of a run's
processes any process whose command line holds "klip_tpe" or "klip-tpe" together with the run's folder
name.  Give the run folder as a relative path from its parent for the same reason.

Usage
-----
python trial_lanes.py RUN_DIR --annulus A [--stretch S] [--last N] [--out FILE]

Returns
-------
stdout
    The report: a table with one row per stretch and lane, then the in-flight counts per stretch, then
    the medians over the last N trials of each lane.
FILE : file
    The same report, when ``--out`` is given (refused if FILE exists).
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime


def read_trials(path, annulus):
    """Read one annulus' whole trials from a run's ``results.jsonl``, streaming.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.
    annulus : int
        The annulus, counted from 1, as the log counts it.

    Returns
    -------
    trials : list of dict
        One per trial kept, in file order: ``index``, ``lane`` (-1 for the CPU workers, k for card k),
        ``t0`` (dispatch, Unix seconds), ``reduced`` and ``scored`` (Unix seconds), ``reduce_s``,
        ``wall_s`` and ``bin`` (None when the configuration has none).
    skipped : dict of str to int
        Lines left out: ``unparsable``, ``failed`` and ``incomplete`` (no lane, dispatch time or times).
    """
    trials, skipped = [], {"unparsable": 0, "failed": 0, "incomplete": 0}
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                skipped["unparsable"] += 1
                continue
            if rec.get("annulus") != annulus - 1:
                continue
            meta = rec.get("meta") or {}
            if meta.get("failed"):
                skipped["failed"] += 1
                continue
            lane, t0 = meta.get("trial_card"), meta.get("t_dispatch")
            red, wall = rec.get("reduce_s"), rec.get("wall_s")
            if lane is None or t0 is None or red is None or wall is None:
                skipped["incomplete"] += 1
                continue
            params = (rec.get("config") or {}).get("params") or {}
            trials.append({"index": rec.get("index"), "lane": int(lane), "t0": float(t0),
                           "reduced": float(t0) + float(red), "scored": float(t0) + float(wall),
                           "reduce_s": float(red), "wall_s": float(wall), "bin": params.get("bin")})
    return trials, skipped


def lane_name(lane):
    """Return a lane's name for the report.

    Parameters
    ----------
    lane : int
        -1 for the CPU workers, k for card k.

    Returns
    -------
    name : str
        ``"CPU"`` or ``"card k"``.
    """
    return "CPU" if lane < 0 else f"card {lane}"


def _med(values):
    """Return the median of the values, None when there are none.

    Parameters
    ----------
    values : list of float
        The values.

    Returns
    -------
    median : float or None
        Their median.
    """
    return statistics.median(values) if values else None


def _mean(values):
    """Return the mean of the values, None when there are none.

    Parameters
    ----------
    values : list of float
        The values.

    Returns
    -------
    mean : float or None
        Their mean.
    """
    return statistics.fmean(values) if values else None


def _fmt(x, spec):
    """Format a number, or a dash for None.

    Parameters
    ----------
    x : float or None
        The number.
    spec : str
        Its format, such as ``"7.1f"``.

    Returns
    -------
    text : str
        The number formatted, or a dash right-aligned to the format's width.
    """
    if x is None:
        width = int("".join(ch for ch in spec.split(".")[0] if ch.isdigit()) or 1)
        return "-".rjust(width)
    return format(x, spec)


def stretches(trials, stretch_s):
    """Group trials by the stretch of finish time they were scored in.

    Parameters
    ----------
    trials : list of dict
        The trials (:func:`read_trials`).
    stretch_s : float
        The length of a stretch, in seconds, counted from the first trial's score.

    Returns
    -------
    groups : list of tuple of (float, float, list of dict)
        Each stretch's start and end (Unix seconds) and its trials, the stretches with none left out.
    """
    if not trials:
        return []
    t_first = min(t["scored"] for t in trials)
    by = {}
    for t in trials:
        by.setdefault(int((t["scored"] - t_first) // stretch_s), []).append(t)
    return [(t_first + k * stretch_s, t_first + (k + 1) * stretch_s, by[k]) for k in sorted(by)]


def in_flight(trials, t):
    """Count the trials in flight at a moment, by lane, and those reduced and waiting to be taken.

    Parameters
    ----------
    trials : list of dict
        The trials (:func:`read_trials`).
    t : float
        The moment, Unix seconds.

    Returns
    -------
    total : int
        Trials dispatched at or before ``t`` and scored after it.
    by_lane : dict of int to int
        Of those, the number on each lane.
    waiting : int
        Of those, the ones reduced at or before ``t``, waiting for the search to take them.
    """
    live = [x for x in trials if x["t0"] <= t < x["scored"]]
    by_lane = {}
    for x in live:
        by_lane[x["lane"]] = by_lane.get(x["lane"], 0) + 1
    return len(live), by_lane, sum(1 for x in live if x["reduced"] <= t)


def report(run_dir, annulus, stretch_s=1800.0, last=100):
    """Write the report of one annulus' lanes.

    Parameters
    ----------
    run_dir : str
        The run folder.
    annulus : int
        The annulus, counted from 1.
    stretch_s : float, default 1800.0
        The length of a stretch of finish time, in seconds.
    last : int, default 100
        The number of each lane's latest trials the closing medians are taken over.

    Returns
    -------
    text : str
        The report.
    """
    trials, skipped = read_trials(os.path.join(run_dir, "results.jsonl"), annulus)
    out = [f"Whole trials by lane: {os.path.basename(os.path.normpath(run_dir))}, annulus {annulus}",
           f"{len(trials)} trials kept; left out: " + ", ".join(f"{v} {k}" for k, v in skipped.items()),
           "times in seconds from dispatch; reduced = all of the trial's reductions back, "
           "scored = taken by the search",
           ""]
    if not trials:
        return "\n".join(out) + "\n"
    lanes = sorted({t["lane"] for t in trials})
    out.append("stretch (local, by score)  lane     trials  reduce med  mean   scored med  mean   bin med")
    groups = stretches(trials, stretch_s)
    for a, b, grp in groups:
        when = f"{datetime.fromtimestamp(a):%m-%d %H:%M}-{datetime.fromtimestamp(b):%H:%M}"
        for lane in lanes:
            g = [t for t in grp if t["lane"] == lane]
            if not g:
                continue
            bins = [t["bin"] for t in g if t["bin"] is not None]
            out.append(f"{when:<26} {lane_name(lane):<8} {len(g):>6}  "
                       f"{_fmt(_med([t['reduce_s'] for t in g]), '10.1f')} {_fmt(_mean([t['reduce_s'] for t in g]), '6.1f')}"
                       f"   {_fmt(_med([t['wall_s'] for t in g]), '10.1f')} {_fmt(_mean([t['wall_s'] for t in g]), '6.1f')}"
                       f"   {_fmt(_med(bins), '7.0f')}")
    out += ["", "in flight at each stretch's middle (dispatched, not yet scored)",
            "middle (local)   in flight  " + "  ".join(f"{lane_name(lane):>7}" for lane in lanes)
            + "  reduced, waiting"]
    for a, b, _ in groups:
        mid = 0.5 * (a + b)
        n, by_lane, waiting = in_flight(trials, mid)
        out.append(f"{datetime.fromtimestamp(mid):%m-%d %H:%M}      {n:>9}  "
                   + "  ".join(f"{by_lane.get(lane, 0):>7}" for lane in lanes) + f"  {waiting:>16}")
    out += ["", f"each lane's latest {last} trials (by score)"]
    for lane in lanes:
        g = sorted((t for t in trials if t["lane"] == lane), key=lambda t: t["scored"])[-last:]
        out.append(f"  {lane_name(lane):<8} {len(g):>4} trials: reduce median {_fmt(_med([t['reduce_s'] for t in g]), '.1f')} s, "
                   f"scored median {_fmt(_med([t['wall_s'] for t in g]), '.1f')} s, "
                   f"bin median {_fmt(_med([t['bin'] for t in g if t['bin'] is not None]), '.0f')}")
    return "\n".join(out) + "\n"


def main(argv=None):
    """Run the script from the command line.

    Parameters
    ----------
    argv : list of str or None, default None
        The arguments, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 on success, 1 when ``--out`` names a file that exists.
    stdout
        The report (:func:`report`).
    FILE : file
        The report, when ``--out`` is given.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", help="the run folder (relative to its parent, see the module doc)")
    ap.add_argument("--annulus", type=int, required=True, help="the annulus, counted from 1")
    ap.add_argument("--stretch", type=float, default=1800.0, help="seconds of finish time per stretch (1800)")
    ap.add_argument("--last", type=int, default=100, help="each lane's latest trials for the medians (100)")
    ap.add_argument("--out", default=None, help="also write the report here (refused if it exists)")
    a = ap.parse_args(argv)
    if a.out and os.path.exists(a.out):
        print(f"{a.out} exists; not overwritten", file=sys.stderr)
        return 1
    text = report(a.run_dir, a.annulus, a.stretch, a.last)
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
