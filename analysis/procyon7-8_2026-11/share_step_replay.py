#!/usr/bin/env python3
"""Replay a run's whole-trial share lines through a klip-tpe's balance, with and without the full-card step.

Each line of ``card_shares.jsonl`` that changed a share under whole trials holds the stretch's counts: each
side's work (estimated cost or jobs), busy seconds, workers and jobs, the CPU workers' load and the rate taken
for them (carried or not), and each card's part of its trials' work (``passed``).  This script feeds those
counts to ``klip_tpe.parallel.card_balance_whole`` of a given source tree, from the line's ``previous`` share.

- **Without the step** the result should be the line's own ``shares``: that checks the replay's inputs, and,
  with a newer tree, that its balance is unchanged where the step does not apply.
- **With the step** (klip-tpe ``be41609`` and later), each card is marked as ``Runner._card_adapt_whole``
  marks it: the CPU workers' load under ``runner.CARD_FULL_LOAD`` and the card busy at least
  ``runner.CARD_SATURATED`` of the stretch.  The result is what that line would have set had the rule been in
  the run, from the same counts.  Later lines would have seen other counts, so this is one step at a time,
  not a run replayed.

A card's busy fraction is its ``busy_s`` over its workers times the stretch's span.  The span is the line's
``span_s`` where it has one (``be41609`` and later), else it is taken from ``results.jsonl`` as
``trial_lanes.py --shares`` takes it: from the score of the trial before the stretch to the score of its last
trial, counting trials since the annulus last started.

Usage
-----
python share_step_replay.py RUN_DIR --annulus A --kt-src DIR [--out FILE]

Returns
-------
stdout
    One row per line: its time, ``after_trials``, the share before, the logged share, the replayed share
    without the step (and whether it matches), the CPU workers' load, the card's busy fraction, and, where the
    tree has the step, the share with it and whether it stepped; then the counts of lines matched and stepped.
FILE : file
    The same, when ``--out`` is given (refused if it exists).
"""

import argparse
import json
import os
import sys


def read_scores(path, annulus):
    """Return the score times of an annulus' trials since it last started, in the order the search took them.

    Parameters
    ----------
    path : str
        The run's ``results.jsonl``.
    annulus : int
        The annulus, counted from 1.

    Returns
    -------
    scored : list of float
        Each kept trial's ``meta.t_dispatch + wall_s`` (Unix seconds), from the last record with index 0 on;
        failed trials and records without those fields are left out.
    """
    recs = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("annulus") != annulus - 1:
                continue
            m = r.get("meta") or {}
            if m.get("failed") or m.get("t_dispatch") is None or r.get("wall_s") is None:
                continue
            recs.append((r.get("index"), float(m["t_dispatch"]) + float(r["wall_s"])))
    starts = [k for k, (i, _) in enumerate(recs) if i == 0]
    return [s for _, s in (recs[starts[-1]:] if starts else recs)]


def side_tuple(side, units):
    """Return a side's counts as ``card_balance_whole`` takes them.

    Parameters
    ----------
    side : dict or None
        The CPU workers' or a card's entry of a line.
    units : str
        The line's ``units``, ``"cost"`` or ``"jobs"``.

    Returns
    -------
    counts : tuple of (float, float, int, int) or None
        The work, the busy seconds, the workers and the jobs measured, None for a card out of the run.
    """
    if side is None:
        return None
    if units == "cost":
        return float(side["cost"]), float(side["cost_busy_s"]), int(side["workers"]), int(side["cost_jobs"])
    return float(side["jobs"]), float(side["busy_s"]), int(side["workers"]), int(side["jobs"])


def span_of(entry, scored):
    """Return a line's stretch in seconds.

    Parameters
    ----------
    entry : dict
        The line.
    scored : list of float
        The annulus' score times (:func:`read_scores`).

    Returns
    -------
    span : float or None
        The line's ``span_s`` if it has one, else the time from the score before its stretch to its last score,
        None when the trials do not cover it.
    """
    if entry.get("span_s"):
        return float(entry["span_s"])
    a, n = entry.get("after_trials"), entry.get("trials")
    if not a or not n or a > len(scored) or a - n < 1:
        return None
    span = scored[a - 1] - scored[a - n - 1]
    return span if span > 0 else None


def step_flags(entry, span, full_load, saturated):
    """Return each card's step mark, as ``Runner._card_adapt_whole`` sets it.

    Parameters
    ----------
    entry : dict
        The line.
    span : float or None
        Its stretch, seconds (:func:`span_of`).
    full_load : float
        ``runner.CARD_FULL_LOAD``, the CPU workers' load under which they have room.
    saturated : float
        ``runner.CARD_SATURATED``, the part of the stretch a card must have been busy.

    Returns
    -------
    flags : list of bool
        One per card: the CPU load under ``full_load`` and the card busy at least ``saturated``.
    busy : list of float or None
        Each card's busy fraction, None for a card out of the run or without a span.
    """
    load = (entry.get("cpu") or {}).get("load")
    low = load is not None and float(load) < full_load
    busy = [None if c is None or not span else float(c["busy_s"]) / (max(int(c["workers"]), 1) * span)
            for c in entry.get("cards") or []]
    return [bool(low and b is not None and b >= saturated) for b in busy], busy


def replay(run_dir, annulus, kt_src):
    """Replay the annulus' whole-trial lines with a source tree's balance.

    Parameters
    ----------
    run_dir : str
        The run folder.
    annulus : int
        The annulus, counted from 1.
    kt_src : str
        Directory holding the ``klip_tpe`` package, put first on ``sys.path``.

    Returns
    -------
    text : str
        The report (see the module doc).
    """
    sys.path.insert(0, os.path.abspath(kt_src))
    from klip_tpe import parallel, runner
    has_step = hasattr(parallel, "CARD_SHARE_STEP") and hasattr(runner, "CARD_SATURATED")
    scored = read_scores(os.path.join(run_dir, "results.jsonl"), annulus)
    lines = []
    with open(os.path.join(run_dir, "card_shares.jsonl")) as f:
        for ln in f:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if e.get("annulus") == annulus and e.get("place") == "whole":
                lines.append(e)
    out = [f"klip_tpe from {os.path.dirname(os.path.abspath(parallel.__file__))}; "
           f"step {'present' if has_step else 'absent'}"
           + (f" (CARD_FULL_LOAD {runner.CARD_FULL_LOAD}, CARD_SATURATED {runner.CARD_SATURATED}, "
              f"CARD_SHARE_STEP {parallel.CARD_SHARE_STEP})" if has_step else ""),
           f"{len(lines)} whole-trial lines of annulus {annulus}",
           "time      after  before  logged  replayed  match  CPU load  card busy" + ("  with step  stepped" if has_step
                                                                                    else "")]
    n_match = n_step = 0
    for e in lines:
        units = e.get("units", "cost")
        cpu = side_tuple(e["cpu"], units)
        cards = [side_tuple(c, units) for c in e.get("cards") or []]
        passed = [None if c is None else c.get("passed") for c in e.get("cards") or []]
        rate = float(e["cpu"]["rate"]) if e["cpu"].get("carried") else None
        prev = [float(v) for v in e["previous"]]
        new, _ = parallel.card_balance_whole(cpu, cards, prev, passed, cpu_rate=rate)
        match = new is not None and [round(v, 1) for v in new] == [round(float(v), 1) for v in e["shares"]]
        n_match += bool(match)
        span = span_of(e, scored)
        load = e["cpu"].get("load")
        row = (f"{e['time'][11:16]}  {e['after_trials']:>6}  {prev[0]:6.1f}  {float(e['shares'][0]):6.1f}  "
               f"{'-' if new is None else format(new[0], '8.1f'):>8}  {'yes' if match else 'NO':>5}  "
               f"{'-' if load is None else format(100 * float(load), '6.0f') + ' %':>8}")
        if has_step:
            flags, busy = step_flags(e, span, runner.CARD_FULL_LOAD, runner.CARD_SATURATED)
            b0 = busy[0] if busy else None
            row += f"  {'-' if b0 is None else format(100 * b0, '7.0f') + ' %':>9}"
            new2, meas = parallel.card_balance_whole(cpu, cards, prev, passed, cpu_rate=rate,
                                                     step_down=flags if any(flags) else None)
            stepped = bool((meas.get("stepped") or [False])[0])
            n_step += stepped
            row += f"  {'-' if new2 is None else format(new2[0], '9.1f'):>9}  {'yes' if stepped else 'no':>7}"
        out.append(row)
    out.append(f"{n_match} of {len(lines)} lines replayed to their logged share without the step"
               + (f"; {n_step} would have stepped" if has_step else ""))
    return "\n".join(out) + "\n"


def main(argv=None):
    """Run the replay from the command line.

    Parameters
    ----------
    argv : list of str or None, default None
        The arguments, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 on success, 1 when ``--out`` names a file that exists.
    stdout
        The report (:func:`replay`).
    FILE : file
        The report, when ``--out`` is given.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--annulus", type=int, required=True, help="the annulus, counted from 1")
    ap.add_argument("--kt-src", required=True, help="directory holding the klip_tpe package")
    ap.add_argument("--out", default=None, help="also write the report here (refused if it exists)")
    a = ap.parse_args(argv)
    if a.out and os.path.exists(a.out):
        print(f"{a.out} exists; not overwritten", file=sys.stderr)
        return 1
    text = replay(a.run_dir, a.annulus, a.kt_src)
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
