#!/usr/bin/env python3
"""Settle a run script's cards and workers with a klip-tpe tree's own CLI code, as on patrick.

A vetting helper.  It reads a run script's captured command line (``parse_check.py``'s argument file, the
wrapper's ``--`` and all), appends any extra arguments, parses it with ``klip_tpe.cli._build_parser`` from
``--kt-src``, points ``--run-dir`` at a scratch folder holding the given ``card.json`` (or none, for a new
run), and calls ``cli._card_for_run`` (without writing ``card.json``) and ``cli._resolve_workers``.  The
container has no card or CuPy, so patrick is stood in for: ``cli._auto_card_share`` answers as where a card
and CuPy are present, and ``parallel.resolve_workers("auto")`` returns ``--auto-workers``.

Usage: sim_card_for_run.py --kt-src DIR --parse-check FILE ARGS_FILE [--card-json FILE]
       [--auto-workers N] [--extra ARG ...]

Returns
-------
stdout
    One ``name: value`` line for each settled card setting (``gpu_share``, ``gpu_place``, ``gpu_queue``,
    ``gpu_adapt``, ``gpu_workers``, ``gpu_device``, ``gpu_rule``, ``gpu_share_before``) and ``workers``,
    the CPU workers' thread budget, with the log lines the two functions print.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile


def main(argv=None):
    """Run the settling and print it.

    Parameters
    ----------
    argv : list of str or None, default None
        This script's command line without its name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kt-src", required=True, help="directory holding the klip_tpe package")
    ap.add_argument("--parse-check", required=True, help="reduce_nomic's parse_check.py, for its readers")
    ap.add_argument("--card-json", default=None, help="the run's card.json; none for a new run")
    ap.add_argument("--auto-workers", type=int, default=96, help="what --workers auto resolves to (96)")
    ap.add_argument("args_file", help="the captured command line, NUL-separated")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="arguments appended to it")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.path.abspath(a.kt_src))
    spec = importlib.util.spec_from_file_location("parse_check", a.parse_check)
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    from klip_tpe import cli, parallel
    cli._auto_card_share = (lambda place="split": cli.AUTO_TRIAL_SHARE if place in ("whole", "side")
                            else cli.AUTO_CARD_SHARE)
    parallel.resolve_workers = (lambda s: a.auto_workers if s is None or str(s).strip().lower() in ("", "auto")
                                else int(s))
    _, rest = pc.split_wrapper(pc.read_argv(a.args_file))
    rest = list(rest) + list(a.extra)
    ns = cli._build_parser().parse_args(rest)
    ns._argv = rest
    tmp = tempfile.mkdtemp(prefix="sim_card_")
    try:
        if a.card_json:
            shutil.copy(a.card_json, os.path.join(tmp, "card.json"))
        ns.run_dir = tmp
        cli._card_for_run(ns, record=False)
        ns.workers = cli._resolve_workers(ns)
        for k in ("gpu_share", "gpu_place", "gpu_queue", "gpu_adapt", "gpu_workers", "gpu_device", "gpu_rule",
                  "gpu_share_before", "workers"):
            print(f"{k}: {json.dumps(getattr(ns, k, None))}")
    finally:
        shutil.rmtree(tmp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
