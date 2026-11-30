#!/usr/bin/env python3
"""Check that klip-tpe's extend finishes an annulus whose search was interrupted, as annB's was.

klip-tpe's own tests extend finished runs only (``tests/test_runner_features.py``). annB was stopped
mid-search with 16 trials in flight, so this builds klip-tpe's synthetic run (``tests/conftest.py``) with
one annulus of 12 evaluations and 4 trials in flight, stops it with KeyboardInterrupt after K recorded
evaluations (an ``on_eval`` callback, the way a Ctrl-C reaches the main thread), and extends it in two
ways, each in a fresh copy:

- ``continue``: to K + 3 evaluations, more than it has, so the search goes on and then validates;
- ``validate``: to K - 1, fewer than it has, so it validates the evaluations as they are.

Each case passes when the annulus ends done, ``final_results.json`` is written, and the annulus holds the
evaluations expected: the target for ``continue`` (the prior best re-scored first, as klip-tpe documents),
at least K for ``validate``.

Usage
-----
python3 check_extend_interrupted.py --kt-src DIR --out DIR [--stop-after K]

Parameters
----------
--kt-src : str
    A klip-tpe checkout, holding ``klip_tpe/`` and ``tests/conftest.py``.
--out : str
    A folder that does not exist yet, for the two synthetic runs.
--stop-after : int, default 6
    K, the recorded evaluations after which the search is interrupted, at least 4.

Returns
-------
status : int
    0 when both cases pass, 1 otherwise.
report : text on standard output
    For each case: the evaluations and trials in flight at the stop, the extend's mode line, the
    evaluations after it, whether the annulus is done and whether ``final_results.json`` exists.
run folders : directories
    ``OUT/continue`` and ``OUT/validate``, the synthetic runs as the extend left them.
sys.path : list of str (changed)
    ``--kt-src`` and its ``tests`` folder put first, so ``klip_tpe`` and ``conftest`` import from them.
"""

import argparse
import json
import os
import sys


class StopAfter:
    """A run callback that raises KeyboardInterrupt once a set number of evaluations has been recorded.

    Parameters
    ----------
    k : int
        Recorded evaluations after which it raises.
    """

    def __init__(self, k):
        self.k, self.n = int(k), 0

    def on_eval(self, runner, record, inj, clean, is_best):
        """Count an evaluation, and raise KeyboardInterrupt at the K-th.

        Parameters
        ----------
        runner, record, inj, clean, is_best
            The run callback's arguments (``klip_tpe.runner.RunCallback.on_eval``), unused.

        Returns
        -------
        self.n : int (changed)
            The evaluations counted so far, one more.

        Raises
        ------
        KeyboardInterrupt
            At the K-th evaluation.
        """
        self.n += 1
        if self.n >= self.k:
            raise KeyboardInterrupt


def small_run(build, n_iter):
    """Return the synthetic run's objects for one annulus.

    Parameters
    ----------
    build : callable
        ``build_synthetic_run`` from klip-tpe's ``tests/conftest.py``.
    n_iter : int
        Evaluations of the annulus.

    Returns
    -------
    tuple
        ``(reducer, space, objective, sampler, config)``, with 4 trials in flight.
    """
    from klip_tpe import CalibrationConfig, ValidationConfig
    return build(ann_edges=[8, 30], n_iter=[int(n_iter)], n_init=3, batch=4, param_verify=False, stitch_every=0,
                 calibration=CalibrationConfig(recal_budget=0), validation=ValidationConfig(n_top=2, n_valid=2))


def one_case(build, run_dir, k, target):
    """Run, interrupt and extend one synthetic run.

    Parameters
    ----------
    build : callable
        ``build_synthetic_run``.
    run_dir : str
        The run's folder, created here.
    k : int
        Recorded evaluations after which the search is interrupted.
    target : int
        The extend's new total of evaluations.

    Returns
    -------
    summary : dict
        ``n_stop`` and ``pending_stop`` (evaluations and trials in flight in the checkpoint at the stop),
        ``mode`` (the extend's log line naming its mode, or None), ``n_after``, ``done`` and ``final``.
    run_dir : directory (changed)
        The synthetic run as the extend left it.
    """
    from klip_tpe import Runner

    def quiet(_line):
        return None

    os.makedirs(run_dir)
    red, space, obj, samp, cfg = small_run(build, 12)
    try:
        Runner(red, space, obj, samp, cfg, run_dir, log=quiet, callbacks=[StopAfter(k)]).run()
    except KeyboardInterrupt:
        pass
    else:
        raise SystemExit(f"{run_dir}: the search ran to its end without being interrupted")
    with open(os.path.join(run_dir, "checkpoint.json")) as f:
        ck = json.load(f)
    n_stop, pending_stop = len(ck["history"]["y"]), len(ck.get("pending") or [])
    red, space, obj, samp, cfg = small_run(build, 12)
    logs = []
    r1 = Runner.extend(run_dir, red, obj, samp, [int(target)], log=logs.append)
    with open(os.path.join(run_dir, "checkpoint.json")) as f:
        ck2 = json.load(f)
    mode = next((l.strip() for l in logs if "RE-VALIDATE" in l or "EXTEND" in l), None)
    done = ck2.get("annulus_done")
    return {"n_stop": n_stop, "pending_stop": pending_stop, "mode": mode,
            "n_after": r1.results[0].n_evaluations if r1.results and r1.results[0] is not None else None,
            "done": bool(done[0] if isinstance(done, list) else done),
            "final": os.path.exists(os.path.join(run_dir, "final_results.json"))}


def main(argv=None):
    """Run both cases and report them.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when both cases pass, 1 otherwise.
    report : text on standard output
        One block per case, then PASS or FAIL.
    run folders : directories
        ``OUT/continue`` and ``OUT/validate``.
    """
    ap = argparse.ArgumentParser(description="Check klip-tpe extend on an interrupted annulus.")
    ap.add_argument("--kt-src", required=True, help="a klip-tpe checkout with klip_tpe/ and tests/conftest.py")
    ap.add_argument("--out", required=True, help="a new folder for the two synthetic runs")
    ap.add_argument("--stop-after", type=int, default=6, help="evaluations before the interrupt (default 6)")
    a = ap.parse_args(argv)
    if a.stop_after < 4:
        raise SystemExit("--stop-after must be at least 4")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; give a new folder")
    src = os.path.abspath(a.kt_src)
    sys.path.insert(0, os.path.join(src, "tests"))
    sys.path.insert(0, src)
    from conftest import build_synthetic_run
    k = int(a.stop_after)
    cases = {"continue": k + 3, "validate": k - 1}
    ok = True
    for name, target in cases.items():
        s = one_case(build_synthetic_run, os.path.join(a.out, name), k, target)
        want_n = s["n_after"] == target if name == "continue" else (s["n_after"] or 0) >= s["n_stop"]
        passed = bool(s["done"] and s["final"] and want_n)
        ok = ok and passed
        print(f"{name}: stopped at {s['n_stop']} evaluations with {s['pending_stop']} in flight; extend to {target}: "
              f"{s['mode']!r}; {s['n_after']} evaluations after, annulus done {s['done']}, final_results.json "
              f"{s['final']} -> {'PASS' if passed else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
