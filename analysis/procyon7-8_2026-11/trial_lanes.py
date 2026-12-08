#!/usr/bin/env python3
"""Time a KLIP-TPE run's whole trials by where they ran, the card or the CPU workers.

Under ``--gpu-place whole`` each trial runs wholly on a card or on the CPU workers, and its record in
``results.jsonl`` says which (``meta.trial_card``: -1 for the CPU workers, k for card k).  This script
streams the records of one annulus and, over stretches of finish time, prints per lane: the trials
finished, the median and mean seconds from dispatch to reduced (``reduce_s``) and from dispatch to scored
(``wall_s``), and the median ``bin``.  It also prints the trials in flight at each stretch's middle
(dispatched and not yet scored), how many of them were on each lane, and how many had been reduced and
waited for the search to take them, which takes trials in the order they went out.  A middle after the
last score is left out, since the records do not say what was in flight then.

A trial is dispatched at ``meta.t_dispatch``, reduced at ``t_dispatch + reduce_s`` and scored at
``t_dispatch + wall_s``.  Failed trials and records without these fields are skipped and counted.  The
run may still be writing; lines that do not parse are skipped and counted.

With ``--shares``, it also times each stretch of ``card_shares.jsonl``.  KLIP-TPE writes a line there only
when a re-balance changes the share, and each line's counts cover only its last ``trials`` trials, so the
time between two lines can span stretches that were not written.  Here a stretch's span is taken from
``results.jsonl`` instead: from the score of the trial before the stretch to the score of its last trial,
the trials counted in the order the search took them since the annulus last started (a re-calibration
starts it again at index 0).  Over that span it prints the trials an hour, the card's and the CPU
workers' busy fractions from the line's ``busy_s``, the CPU workers' load as KLIP-TPE measured it, whether
their rate was carried, and the share before and after.  A last column gives the line's own time less
the stretch's last score, a few seconds when the trials line up with the line's count.  A second table
then lists each line's own numbers, the ones the re-balance used: the card's and the CPU workers' rates
(the CPU workers' measured over the stretch, and the one used, which differs when it was carried), the
card's busy fraction over the line's own span (the one the full-card step of klip-tpe be41609 reads), the
balanced share, the share before and after, whether it was stepped, and the cost per trial.

With ``--costs``, it gives each lane's costs over each stretch of ``card_shares.jsonl`` from the line's own
counts: the first card's seconds and the CPU workers' worker-seconds per trial, per job and per 1,000
estimated cost units, with the CPU workers' load and the bins of each lane's trials in the records.  It
then counts each lane's trials by bins, and pools all the stretches, and those whose lane ran trials
of one bin only, by lane, bin and (for the CPU workers) load at or above 80 %.  ``--since`` leaves
out stretches that end before a local time.

With ``--lanes``, for a run with its cards on the side (klip-tpe ``--gpu-place side``), it lists
``card_lanes.jsonl``: each lane's trials, pace and busy fraction every 25 trials, as KLIP-TPE logged them,
then sums them over the lines kept, each lane's busy fraction weighted by the lines' spans.  ``--since``
leaves out lines written before a local time.

The file name leaves out "klip_tpe" on purpose: KLIP-TPE's liveness scan counts as one of a run's
processes any process whose command line holds "klip_tpe" or "klip-tpe" together with the run's folder
name.  Give the run folder as a relative path from its parent for the same reason.

Usage
-----
python trial_lanes.py RUN_DIR --annulus A [--stretch S] [--last N] [--shares] [--costs] [--lanes]
[--since YYYY-MM-DDTHH:MM] [--out FILE]

Returns
-------
stdout
    The report: a table with one row per stretch and lane, then the in-flight counts per stretch, then
    the medians over the last N trials of each lane, then, with ``--shares``, two tables with one row per
    line of ``card_shares.jsonl`` for the annulus: its stretch timed by the scores, then its own numbers.
    With ``--costs``, a table of each lane's costs per stretch and the pooled costs by lane and bin.
    With ``--lanes``, the lines of ``card_lanes.jsonl`` and their sums.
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
        ``wall_s``, ``bin`` (the configuration's, None when it has none) and ``bins`` (the bins of the
        partitions the trial selected, sorted, from ``config.per_partition``; the configuration's one
        bin when it has no partitions; empty when neither gives one).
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
            config = rec.get("config") or {}
            params = config.get("params") or {}
            parts = config.get("per_partition") or {}
            chosen = config.get("selected") or list(parts)
            bins = tuple(sorted(int(parts[p]["bin"]) for p in chosen
                                if isinstance(parts.get(p), dict) and parts[p].get("bin") is not None))
            if not bins and params.get("bin") is not None:
                bins = (int(params["bin"]),)
            trials.append({"index": rec.get("index"), "lane": int(lane), "t0": float(t0),
                           "reduced": float(t0) + float(red), "scored": float(t0) + float(wall),
                           "reduce_s": float(red), "wall_s": float(wall), "bin": params.get("bin"),
                           "bins": bins})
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


def since_start(trials):
    """Return the trials since the annulus last started, the order the search took them.

    Parameters
    ----------
    trials : list of dict
        The trials (:func:`read_trials`), in file order, which is the order the search took them.

    Returns
    -------
    trials : list of dict
        Those from the last one with index 0 on, all of them when none has index 0.
    """
    starts = [k for k, t in enumerate(trials) if t["index"] == 0]
    return trials[starts[-1]:] if starts else list(trials)


def share_stretches(trials, entries, annulus):
    """Time each stretch of the annulus' ``card_shares.jsonl`` lines by the trials' scores.

    Parameters
    ----------
    trials : list of dict
        The trials (:func:`read_trials`), in the order the search took them.
    entries : list of dict
        The lines of ``card_shares.jsonl``, in file order.
    annulus : int
        The annulus, counted from 1.

    Returns
    -------
    rows : list of dict
        One per line of the annulus whose stretch the trials cover: ``after`` (``after_trials``),
        ``n`` (``trials``), ``end`` (Unix seconds of the stretch's last score), ``span_s``, ``per_h``
        (trials an hour), ``card_busy`` (the cards' ``busy_s`` over their workers times the span),
        ``cpu_busy`` (the CPU workers' ``busy_s`` over their number times the span), ``load``,
        ``carried``, ``previous`` and ``share`` (the first card's percent), ``card_trials`` and
        ``cpu_trials``, ``card_mean_s`` and ``cpu_mean_s`` (their mean ``reduce_s``, KLIP-TPE's
        ``mean_s``), and ``lag_s``, the line's ``time`` less ``end``, None when the line has no time.
    """
    run = since_start(trials)
    rows = []
    for e in entries:
        if e.get("annulus") != annulus or e.get("place") != "whole":
            continue
        a, n = e.get("after_trials"), e.get("trials")
        if not a or not n or a > len(run) or a - n < 1:
            continue
        span = run[a - 1]["scored"] - run[a - n - 1]["scored"]
        if not span > 0:
            continue
        cpu = e.get("cpu") or {}
        cards = [c for c in (e.get("cards") or []) if c]
        try:
            lag = datetime.strptime(e["time"], "%Y-%m-%dT%H:%M:%S%z").timestamp() - run[a - 1]["scored"]
        except (KeyError, TypeError, ValueError):
            lag = None
        card_w = sum(int(c.get("workers") or 0) for c in cards)
        rows.append({"after": a, "n": n, "end": run[a - 1]["scored"], "span_s": span, "per_h": 3600.0 * n / span,
                     "card_busy": (sum(float(c.get("busy_s") or 0.0) for c in cards) / (card_w * span)
                                   if card_w else None),
                     "cpu_busy": (float(cpu.get("busy_s") or 0.0) / (int(cpu["workers"]) * span)
                                  if cpu.get("workers") else None),
                     "load": cpu.get("load"), "carried": cpu.get("carried"),
                     "previous": (e.get("previous") or [None])[0], "share": (e.get("shares") or [None])[0],
                     "card_trials": sum(int(c.get("trials") or 0) for c in cards), "cpu_trials": cpu.get("trials"),
                     "card_mean_s": cards[0].get("mean_s") if cards else None, "cpu_mean_s": cpu.get("mean_s"),
                     "lag_s": lag})
    return rows


def share_inputs(entries, annulus):
    """List the numbers behind each of the annulus' ``card_shares.jsonl`` lines, as KLIP-TPE logged them.

    Parameters
    ----------
    entries : list of dict
        The lines of ``card_shares.jsonl``, in file order.
    annulus : int
        The annulus, counted from 1.

    Returns
    -------
    rows : list of dict
        One per whole-trial line of the annulus, in file order: ``time`` (Unix seconds of the line's
        ``time``, None when it has none), ``after`` (``after_trials``), ``span_s`` (the line's own span),
        ``card_rate`` (the first card's ``rate``), ``cpu_rate`` (the CPU workers' ``rate``, the one the
        re-balance used), ``measured`` (their rate measured over this stretch), ``carried``, ``load``,
        ``busy`` (the first card's ``busy``, its ``busy_s`` over the line's span, which the full-card step
        reads), ``balanced``, ``previous`` and ``share`` (the first card's percents), ``stepped`` (whether
        the first card's share was stepped down; None on lines written before klip-tpe be41609) and
        ``cost_per_trial`` (all of the line's ``cost`` over all of its ``trials``, cards and CPU workers
        together; None when a side lacks a cost or no trial is counted).
    """
    rows = []
    for e in entries:
        if e.get("annulus") != annulus or e.get("place") != "whole":
            continue
        cpu = e.get("cpu") or {}
        cards = [c for c in (e.get("cards") or []) if c]
        card = cards[0] if cards else {}
        try:
            when = datetime.strptime(e["time"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except (KeyError, TypeError, ValueError):
            when = None
        sides = cards + ([cpu] if cpu else [])
        costs = [s.get("cost") for s in sides]
        n = sum(int(s.get("trials") or 0) for s in sides)
        per_trial = (sum(float(c) for c in costs) / n
                     if sides and n and all(isinstance(c, (int, float)) for c in costs) else None)
        rows.append({"time": when, "after": e.get("after_trials"), "span_s": e.get("span_s"),
                     "card_rate": card.get("rate"), "cpu_rate": cpu.get("rate"), "measured": cpu.get("measured"),
                     "carried": cpu.get("carried"), "load": cpu.get("load"), "busy": card.get("busy"),
                     "balanced": (e.get("balanced") or [None])[0],
                     "previous": (e.get("previous") or [None])[0], "share": (e.get("shares") or [None])[0],
                     "stepped": card.get("stepped"), "cost_per_trial": per_trial})
    return rows


def bin_label(bins):
    """Name a trial's bins for the costs table.

    Parameters
    ----------
    bins : tuple of int
        The bins of the partitions the trial selected (:func:`read_trials`).

    Returns
    -------
    label : str
        ``"1"`` or ``"2"`` when every partition is at that bin, ``"x"`` otherwise (mixed, another bin
        or none known).
    """
    return str(bins[0]) if bins and bins[0] in (1, 2) and all(b == bins[0] for b in bins) else "x"


def stretch_costs(trials, entries, annulus, since=None):
    """Give each lane's costs over each stretch of the annulus' ``card_shares.jsonl`` lines, with its bins.

    A line's counts cover its last ``trials`` trials, which are the stretch's trials in the order the
    search took them since the annulus last started (:func:`since_start`).  For the first card (lane 0)
    and the CPU workers it gives the line's own trials, jobs, busy seconds and estimated cost, the
    seconds per trial, per job and per 1,000 cost units derived from them, and the bins of the lane's
    trials in the records.  On a card the busy seconds are the card's; on the CPU workers they are
    worker-seconds, counted from each job's sending to its result.

    Parameters
    ----------
    trials : list of dict
        The trials (:func:`read_trials`), in the order the search took them.
    entries : list of dict
        The lines of ``card_shares.jsonl``, in file order.
    annulus : int
        The annulus, counted from 1.
    since : float or None, default None
        Unix seconds; stretches whose last score comes earlier are left out.  None keeps them all.

    Returns
    -------
    rows : list of dict
        One per whole-trial line of the annulus whose trials the records cover: ``after``, ``n``,
        ``end`` (Unix seconds of the stretch's last score), ``load`` (the CPU workers' load), and for
        each of ``"card"`` and ``"cpu"`` a dict with ``trials`` (the line's count), ``records`` (the
        lane's trials among the stretch's records), ``jobs``, ``busy_s``, ``cost``, ``cost_busy_s``
        (the busy seconds of the jobs with a cost), ``s_trial``, ``s_job``, ``s_kcost`` (busy seconds
        per 1,000 cost units, over the jobs with a cost) and ``bins`` (a dict of :func:`bin_label` to
        the number of the lane's trials with it).  A number the line lacks, or one that would divide
        by zero, is None.
    """
    run = since_start(trials)
    rows = []
    for e in entries:
        if e.get("annulus") != annulus or e.get("place") != "whole":
            continue
        a, n = e.get("after_trials"), e.get("trials")
        if not a or not n or a > len(run) or a - n < 0:
            continue
        grp, end = run[a - n:a], run[a - 1]["scored"]
        if since is not None and end < since:
            continue
        cpu = e.get("cpu") or {}
        cards = [c for c in (e.get("cards") or []) if c]
        row = {"after": a, "n": n, "end": end, "load": cpu.get("load")}
        for name, side, mine in (("card", cards[0] if cards else {}, lambda lane: lane == 0),
                                 ("cpu", cpu, lambda lane: lane < 0)):
            g = [t for t in grp if mine(t["lane"])]
            bins = {}
            for t in g:
                lab = bin_label(t.get("bins") or ())
                bins[lab] = bins.get(lab, 0) + 1
            k, jobs, busy = side.get("trials"), side.get("jobs"), side.get("busy_s")
            cost, cost_busy = side.get("cost"), side.get("cost_busy_s")
            row[name] = {"trials": k, "records": len(g), "jobs": jobs, "busy_s": busy, "cost": cost,
                         "cost_busy_s": cost_busy,
                         "s_trial": busy / k if busy is not None and k else None,
                         "s_job": busy / jobs if busy is not None and jobs else None,
                         "s_kcost": 1000.0 * cost_busy / cost if cost_busy is not None and cost else None,
                         "bins": bins}
        rows.append(row)
    return rows


def pooled_costs(rows, full_load=0.8):
    """Pool the stretches by lane, the CPU workers' load and bin: all of them, and those of one bin only.

    Parameters
    ----------
    rows : list of dict
        The stretches (:func:`stretch_costs`).
    full_load : float, default 0.8
        The CPU workers' load from which a stretch counts as at full load, as KLIP-TPE's 80 % rule has it.

    Returns
    -------
    pools : list of dict
        One per lane (``"card"``, ``"cpu"``), bin (``"all"``, ``"1"``, ``"2"``) and load (``"full"``,
        ``"light"``, ``"any"`` for the card) that has stretches: ``lane``, ``bin``, ``load``,
        ``stretches``, ``trials``, ``jobs``, ``s_trial``, ``s_job`` and ``s_kcost``, from the summed
        counts.  A stretch counts when the lane's records match the line's trials and every count it
        needs is there; under bin ``"1"`` or ``"2"`` only when all of the lane's trials carry that bin.
    """
    sums = {}
    for r in rows:
        for lane in ("card", "cpu"):
            s = r[lane]
            if not s["trials"] or s["records"] != s["trials"] or None in (s["jobs"], s["busy_s"]):
                continue
            labs = ["all"]
            if len(s["bins"]) == 1 and next(iter(s["bins"])) != "x":
                labs.append(next(iter(s["bins"])))
            load = "any" if lane == "card" else (
                "full" if r["load"] is not None and r["load"] >= full_load else "light")
            for lab in labs:
                p = sums.setdefault((lane, lab, load), {"stretches": 0, "trials": 0, "jobs": 0, "busy_s": 0.0,
                                                         "cost": 0.0, "cost_busy_s": 0.0, "costed": True})
                p["stretches"] += 1
                p["trials"] += s["trials"]
                p["jobs"] += s["jobs"]
                p["busy_s"] += s["busy_s"]
                if s["cost"] and s["cost_busy_s"] is not None:
                    p["cost"] += s["cost"]
                    p["cost_busy_s"] += s["cost_busy_s"]
                else:
                    p["costed"] = False
    pools = []
    for (lane, lab, load), p in sorted(sums.items(), key=lambda kv: (kv[0][0], kv[0][1] != "all", kv[0][1], kv[0][2])):
        pools.append({"lane": lane, "bin": lab, "load": load, "stretches": p["stretches"], "trials": p["trials"],
                      "jobs": p["jobs"], "s_trial": p["busy_s"] / p["trials"],
                      "s_job": p["busy_s"] / p["jobs"] if p["jobs"] else None,
                      "s_kcost": 1000.0 * p["cost_busy_s"] / p["cost"] if p["costed"] and p["cost"] else None})
    return pools


def lane_lines(entries, annulus, since=None):
    """List the annulus' ``card_lanes.jsonl`` lines, a card-on-the-side run's pace by lane every 25 trials.

    Parameters
    ----------
    entries : list of dict
        The lines of ``card_lanes.jsonl``, in file order.
    annulus : int
        The annulus, counted from 1.
    since : float or None, default None
        Unix seconds; lines written earlier are left out.  None keeps them all.

    Returns
    -------
    rows : list of dict
        One per line of the annulus with a span, in file order: ``time`` (Unix seconds of the line's
        ``time``, None when it has none), ``after`` (``after_trials``), ``span_s`` and ``lanes``, a dict from
        the lane (-1 for the CPU workers, k for card k) to its ``trials``, ``per_hour`` and ``busy`` (the
        lane's busy fraction over the span, as KLIP-TPE logged them).
    """
    rows = []
    for e in entries:
        if e.get("annulus") != annulus or not e.get("span_s"):
            continue
        try:
            when = datetime.strptime(e["time"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
        except (KeyError, TypeError, ValueError):
            when = None
        if since is not None and (when is None or when < since):
            continue
        lanes = {}
        for ln in e.get("lanes") or []:
            if isinstance(ln, dict) and ln.get("card") is not None:
                lanes[int(ln["card"])] = {"trials": ln.get("trials"), "per_hour": ln.get("per_hour"),
                                          "busy": ln.get("busy")}
        rows.append({"time": when, "after": e.get("after_trials"), "span_s": float(e["span_s"]), "lanes": lanes})
    return rows


def lane_summary(rows):
    """Sum the lanes' lines: each lane's trials, pace and busy fraction over their spans.

    Parameters
    ----------
    rows : list of dict
        The lines (:func:`lane_lines`).

    Returns
    -------
    summary : dict
        ``span_s`` (the lines' spans summed), ``trials`` (all lanes' trials), ``per_hour`` (those over the
        spans) and ``lanes``, a dict from the lane to its ``trials``, ``share`` (of all the trials),
        ``per_hour`` and ``busy`` (its busy fractions weighted by the spans, over the lines that give one).
        Empty dicts and zeros when there are no rows.
    """
    span = sum(r["span_s"] for r in rows)
    lanes = {}
    for r in rows:
        for lane, v in r["lanes"].items():
            s = lanes.setdefault(lane, {"trials": 0, "busy_w": 0.0, "busy_span": 0.0})
            s["trials"] += int(v.get("trials") or 0)
            if v.get("busy") is not None:
                s["busy_w"] += float(v["busy"]) * r["span_s"]
                s["busy_span"] += r["span_s"]
    total = sum(s["trials"] for s in lanes.values())
    out = {}
    for lane, s in sorted(lanes.items()):
        out[lane] = {"trials": s["trials"], "share": s["trials"] / total if total else None,
                     "per_hour": 3600.0 * s["trials"] / span if span else None,
                     "busy": s["busy_w"] / s["busy_span"] if s["busy_span"] else None}
    return {"span_s": span, "trials": total, "per_hour": 3600.0 * total / span if span else None, "lanes": out}


def report(run_dir, annulus, stretch_s=1800.0, last=100, shares=False, costs=False, since=None, card_lanes=False):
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
    shares : bool, default False
        Whether to add the stretches of ``card_shares.jsonl`` (:func:`share_stretches`) and each line's
        own numbers (:func:`share_inputs`).
    costs : bool, default False
        Whether to add each lane's costs per stretch of ``card_shares.jsonl`` with its trials' bins
        (:func:`stretch_costs`), then those pooled by lane, bin and load (:func:`pooled_costs`).
    since : float or None, default None
        Unix seconds; the costs leave out stretches whose last score comes earlier, and the lanes' table
        lines written earlier.  None keeps them all.
    card_lanes : bool, default False
        Whether to add a card-on-the-side run's ``card_lanes.jsonl`` lines (:func:`lane_lines`) and their
        sums (:func:`lane_summary`).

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
    out += ["", "in flight at each stretch's middle (dispatched, not yet scored), up to the last score",
            "middle (local)   in flight  " + "  ".join(f"{lane_name(lane):>7}" for lane in lanes)
            + "  reduced, waiting"]
    t_last = max(t["scored"] for t in trials)
    for a, b, _ in groups:
        mid = 0.5 * (a + b)
        if mid > t_last:
            continue                       # the records end before it: nothing known in flight
        n, by_lane, waiting = in_flight(trials, mid)
        out.append(f"{datetime.fromtimestamp(mid):%m-%d %H:%M}      {n:>9}  "
                   + "  ".join(f"{by_lane.get(lane, 0):>7}" for lane in lanes) + f"  {waiting:>16}")
    out += ["", f"each lane's latest {last} trials (by score)"]
    for lane in lanes:
        g = sorted((t for t in trials if t["lane"] == lane), key=lambda t: t["scored"])[-last:]
        out.append(f"  {lane_name(lane):<8} {len(g):>4} trials: reduce median {_fmt(_med([t['reduce_s'] for t in g]), '.1f')} s, "
                   f"scored median {_fmt(_med([t['wall_s'] for t in g]), '.1f')} s, "
                   f"bin median {_fmt(_med([t['bin'] for t in g if t['bin'] is not None]), '.0f')}")
    entries, bad = [], 0
    if shares or costs:
        with open(os.path.join(run_dir, "card_shares.jsonl")) as f:
            for line in f:
                try:
                    entries.append(json.loads(line))
                except ValueError:
                    bad += 1
    if shares:
        rows = share_stretches(trials, entries, annulus)
        out += ["", f"card_shares.jsonl stretches, timed by the trials' scores ({bad} unparsable lines)",
                "end (local)  after   n  span s  trials/h  card busy  CPU busy  CPU load  carried  "
                "share before -> after  card n  mean s  CPU n  mean s  lag s"]
        for r in rows:
            out.append(f"{datetime.fromtimestamp(r['end']):%H:%M:%S}  {r['after']:>6} {r['n']:>3} {r['span_s']:>7.0f}"
                       f"  {r['per_h']:>8.0f}  {_fmt(None if r['card_busy'] is None else 100 * r['card_busy'], '8.0f')} %"
                       f"  {_fmt(None if r['cpu_busy'] is None else 100 * r['cpu_busy'], '6.0f')} %"
                       f"  {_fmt(None if r['load'] is None else 100 * r['load'], '6.0f')} %  {str(r['carried']):>7}"
                       f"  {_fmt(r['previous'], '12.1f')} -> {_fmt(r['share'], '5.1f')}"
                       f"  {r['card_trials']:>6} {_fmt(r['card_mean_s'], '7.1f')}  {_fmt(r['cpu_trials'], '5.0f')}"
                       f" {_fmt(r['cpu_mean_s'], '7.1f')}  {_fmt(r['lag_s'], '5.0f')}")
        out += ["", "re-balance inputs per card_shares.jsonl line, as KLIP-TPE logged them: rates in its cost "
                "units a second, card busy its own (busy_s over the line's span s), as the full-card step reads it",
                f"{'time (local)':<12}  {'after':>6}  {'span s':>6}  {'card rate':>9}  {'CPU rate':>8}  {'measured':>8}"
                f"  {'carried':>7}  {'CPU load':>8}  {'card busy':>9}  {'balanced':>8}  {'share before -> after':>21}"
                f"  {'stepped':>7}  {'cost/trial':>10}"]
        for r in share_inputs(entries, annulus):
            when = "-" if r["time"] is None else f"{datetime.fromtimestamp(r['time']):%H:%M:%S}"
            out.append(f"{when:<12}  {_fmt(r['after'], '6.0f')}  {_fmt(r['span_s'], '6.0f')}"
                       f"  {_fmt(r['card_rate'], '9.1f')}  {_fmt(r['cpu_rate'], '8.1f')}  {_fmt(r['measured'], '8.1f')}"
                       f"  {'-' if r['carried'] is None else str(r['carried']):>7}"
                       f"  {_fmt(None if r['load'] is None else 100 * r['load'], '6.0f')} %"
                       f"  {_fmt(None if r['busy'] is None else 100 * r['busy'], '7.0f')} %"
                       f"  {_fmt(r['balanced'], '8.1f')}  {_fmt(r['previous'], '12.1f')} -> {_fmt(r['share'], '5.1f')}"
                       f"  {'-' if r['stepped'] is None else str(r['stepped']):>7}"
                       f"  {_fmt(r['cost_per_trial'], '10.0f')}")
    if costs:
        rows = stretch_costs(trials, entries, annulus, since)
        start = "the annulus' start" if since is None else f"{datetime.fromtimestamp(since):%m-%d %H:%M}"
        lane_head = (f"{'n':>3} {'rec':>3} {'jobs':>5} {'s/trial':>8} {'s/job':>6} {'s/kcost':>7} {'bins 1/2/x':>10}")
        out += ["", f"lane costs per card_shares.jsonl stretch since {start} ({bad} unparsable lines): the line's own "
                "counts; s = a card's own seconds, or the CPU workers' worker-seconds from each job's sending to its "
                "result; kcost = 1,000 estimated cost units; rec = the lane's trials in the records; bins of those "
                "trials (x = mixed or another)",
                f"{'end (local)':<11}  {'after':>6}  {'CPU load':>8}  | card {lane_head}  | CPU {lane_head}"]

        def lane_cols(s):
            """Format one lane's columns of a costs row.

            Parameters
            ----------
            s : dict
                The lane's numbers (:func:`stretch_costs`).

            Returns
            -------
            text : str
                Its trials, records, jobs, seconds per trial, per job and per 1,000 cost units, and bins.
            """
            b = s["bins"]
            return (f"{_fmt(s['trials'], '3.0f')} {s['records']:>3} {_fmt(s['jobs'], '5.0f')} {_fmt(s['s_trial'], '8.1f')}"
                    f" {_fmt(s['s_job'], '6.1f')} {_fmt(s['s_kcost'], '7.2f')}"
                    f" {str(b.get('1', 0)) + '/' + str(b.get('2', 0)) + '/' + str(b.get('x', 0)):>10}")

        for r in rows:
            out.append(f"{datetime.fromtimestamp(r['end']):%m-%d %H:%M}  {r['after']:>6}"
                       f"  {_fmt(None if r['load'] is None else 100 * r['load'], '6.0f')} %"
                       f"  |      {lane_cols(r['card'])}  |     {lane_cols(r['cpu'])}")
        tally = {lane: {} for lane in ("card", "cpu")}
        for r in rows:
            for lane in tally:
                for lab, k in r[lane]["bins"].items():
                    tally[lane][lab] = tally[lane].get(lab, 0) + k
        out += ["", "trials by bins over these stretches: "
                + "; ".join(f"{'card' if lane == 'card' else 'CPU'} " + ", ".join(
                    f"{lab}: {tally[lane].get(lab, 0)}" for lab in ("1", "2", "x")) for lane in tally)]
        out += ["", "pooled by lane, CPU load (full at 80 % or more) and bin: all the stretches, then those whose "
                "lane ran trials of one bin only; a stretch counts when its records match the line's count",
                "lane  bin  CPU load  stretches  trials   jobs   s/trial    s/job  s/kcost"]
        for p in pooled_costs(rows):
            out.append(f"{p['lane']:<4}  {p['bin']:>3}  {p['load']:>8}  {p['stretches']:>9}  {p['trials']:>6}"
                       f"  {p['jobs']:>5}  {_fmt(p['s_trial'], '8.1f')}  {_fmt(p['s_job'], '7.2f')}"
                       f"  {_fmt(p['s_kcost'], '7.2f')}")
    if card_lanes:
        entries_l, bad_l = [], 0
        with open(os.path.join(run_dir, "card_lanes.jsonl")) as f:
            for line in f:
                try:
                    entries_l.append(json.loads(line))
                except ValueError:
                    bad_l += 1
        rows = lane_lines(entries_l, annulus, since)
        names = sorted({k for r in rows for k in r["lanes"]})
        label = {k: "CPU" if k < 0 else f"card {k}" for k in names}
        start = "the annulus' start" if since is None else f"{datetime.fromtimestamp(since):%m-%d %H:%M}"
        out += ["", f"card_lanes.jsonl lines since {start} ({bad_l} unparsable): each lane's trials, pace and "
                "busy fraction over the line's span, as KLIP-TPE logged them",
                f"{'time (local)':<14}  {'after':>6}  {'span s':>6}" + "".join(
                    f"  | {label[k]:<6} {'n':>3} {'per h':>7} {'busy':>6}" for k in names)]
        for r in rows:
            when = "-" if r["time"] is None else f"{datetime.fromtimestamp(r['time']):%m-%d %H:%M:%S}"
            cols = ""
            for k in names:
                v = r["lanes"].get(k, {})
                busy = v.get("busy")
                cols += (f"  | {'':<6} {_fmt(v.get('trials'), '3.0f')} {_fmt(v.get('per_hour'), '7.0f')}"
                         f" {_fmt(None if busy is None else 100 * busy, '4.0f')} %")
            out.append(f"{when:<14}  {_fmt(r['after'], '6.0f')}  {_fmt(r['span_s'], '6.0f')}{cols}")
        s = lane_summary(rows)
        out += ["", f"summed over these {len(rows)} lines ({s['span_s'] / 3600:.2f} h): {s['trials']} trials, "
                f"{_fmt(s['per_hour'], '.0f').strip()} an hour"]
        for k, v in s["lanes"].items():
            out.append(f"  {label[k]:<6}  {v['trials']:>6} trials  ({_fmt(None if v['share'] is None else 100 * v['share'], '.1f').strip()} %"
                       f" of them), {_fmt(v['per_hour'], '.0f').strip()} an hour, busy "
                       f"{_fmt(None if v['busy'] is None else 100 * v['busy'], '.0f').strip()} % weighted by the spans")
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
    ap.add_argument("--shares", action="store_true",
                    help="also time each stretch of card_shares.jsonl by the trials' scores")
    ap.add_argument("--costs", action="store_true",
                    help="also give each lane's seconds per trial, job and 1,000 cost units per stretch, with bins")
    ap.add_argument("--lanes", action="store_true",
                    help="also list card_lanes.jsonl (a card-on-the-side run) and sum each lane's pace and busy fraction")
    ap.add_argument("--since", default=None,
                    help="local time YYYY-MM-DDTHH:MM; the costs and the lanes leave out what ends earlier")
    ap.add_argument("--out", default=None, help="also write the report here (refused if it exists)")
    a = ap.parse_args(argv)
    if a.out and os.path.exists(a.out):
        print(f"{a.out} exists; not overwritten", file=sys.stderr)
        return 1
    since = None if a.since is None else datetime.strptime(a.since, "%Y-%m-%dT%H:%M").timestamp()
    text = report(a.run_dir, a.annulus, a.stretch, a.last, a.shares, a.costs, since, a.lanes)
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "x") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
