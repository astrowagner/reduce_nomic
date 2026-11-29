#!/usr/bin/env python3
"""Write the outerB rerun's scripts as two runs: Procyon B's annulus first, then the two inner annuli.

Kevin, 2026-11-29 12:10 MST: "I want to start with the annulus with Procyon B, and I want to *not*
include it as a known source." klip-tpe searches a run's annuli in order of radius and cannot add
annuli to a finished run, so the rerun becomes two runs on the same inputs:

- ``outerB2_annB``: the annulus with Procyon B alone (4.5-5.5", 251.40-307.26 px), 10,000
  evaluations with 500 warm-up draws, run first;
- ``outerB2_inner``: the two inner annuli (2.5-4.5", 139.66-195.53-251.40 px), 10,000 and 500 each,
  run afterwards.

Both are derived from ``run_outerB2.sh`` (outerB's set-up with its own run folder and no
``--batch``; `make_outerB2_scripts`) with these changes and nothing else:

- the run folder ``run_outerB2`` becomes ``run_outerB2_annB`` or ``run_outerB2_inner``;
- ``--known 4.91 333`` goes, so Procyon B is not a known source: the noise rings no longer leave
  it out, injections may land on it, and the verify no longer measures it as candidate 1;
- ``--ann-edges``, ``--n-iter`` and ``--n-init`` keep only the run's annuli;
- ``--edge-padding all`` pads every annulus edge. A run of one annulus would otherwise pad none
  (klip-tpe's default pads only the edges two annuli share), while the three-annulus layout padded
  the inner edge of Procyon B's annulus, 1.5 FWHM from B; ``all`` keeps that edge padded and pads
  the outermost and innermost edges as well, as the IDL predecessor does;
- the second line, the description, names the run, this script and the changes.

``resume_outerB2.sh`` gives each run's resume script (run folder, and no ``--known``: a resume
reads the rest of the search's configuration from the checkpoint), and ``run_outerB2_smoke.sh``
gives Procyon B's annulus a 10-evaluation smoke test (``smoke_outerB2_annB``). Each change must match
exactly once, or nothing is written.

Usage
-----
python3 make_outerB2_split_scripts.py KLIP_TPE_DIR

Parameters
----------
KLIP_TPE_DIR : str
    The folder holding ``run_outerB2.sh``, ``run_outerB2_smoke.sh`` and ``resume_outerB2.sh``
    (``<archive>/Procyon_20211219-20211220/klip_tpe``).

Returns
-------
run_outerB2_annB.sh, run_outerB2_annB_smoke.sh, resume_outerB2_annB.sh : files
    Procyon B's annulus: the run, its smoke test and its resume, executable.
run_outerB2_inner.sh, resume_outerB2_inner.sh : files
    The two inner annuli: the run and its resume, executable. No script is overwritten.
stdout : text
    Each script's changed lines.
"""

import os
import sys

#: The three-annulus options of run_outerB2.sh, which each run replaces with its own.
ANNULI_ALL = "--ann-edges 139.66 195.53 251.40 307.26 --n-iter 10000 10000 10000 --n-init 500 500 500"

#: The smoke test's annulus in run_outerB2_smoke.sh.
SMOKE_ANNULUS = "--ann-edges 139.66 195.53 --n-iter 10"

#: Each run: its folder tag, its annulus options, the smoke test's annulus (None for no smoke test),
#: and what its description says.
RUNS = {
    "annB": {"annuli": "--ann-edges 251.40 307.26 --n-iter 10000 --n-init 500",
             "smoke": "--ann-edges 251.40 307.26 --n-iter 10",
             "what": "the annulus with Procyon B alone (4.5-5.5\", 251.40-307.26 px), run first"},
    "inner": {"annuli": "--ann-edges 139.66 195.53 251.40 --n-iter 10000 10000 --n-init 500 500",
              "smoke": None,
              "what": "the two inner annuli (2.5-4.5\", 139.66-251.40 px), run after outerB2_annB"},
}

#: What every script of the split says after its run's description.
CHANGES = ("Procyon B not a known source, every annulus edge padded; made by reduce_nomic "
           "analysis/procyon3-4_2026-11/make_outerB2_split_scripts.py from {src}")


def replace_once(text, old, new, where):
    """Return the text with one occurrence of a string replaced, after checking there is exactly one.

    Parameters
    ----------
    text : str
        The text.
    old : str
        The string replaced.
    new : str
        Its replacement.
    where : str
        The script's name, for the error.

    Returns
    -------
    str
        The text with ``old`` replaced by ``new``.

    Raises
    ------
    SystemExit
        If ``old`` occurs other than once.
    """
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{where}: {old!r} occurs {n} times, not once; nothing written")
    return text.replace(old, new)


def describe(text, tag, what, src):
    """Return the script with its second line, the description, rewritten for one run of the split.

    Parameters
    ----------
    text : str
        The script's text.
    tag : str
        The run's tag, a key of `RUNS`.
    what : str or None
        What the run covers (`RUNS`' ``what``), or None to keep the description's own words (the
        smoke test's).
    src : str
        The outerB2 script it comes from.

    Returns
    -------
    str
        The text with the new description.

    Raises
    ------
    SystemExit
        If the second line does not name outerB2.
    """
    lines = text.split("\n")
    head = lines[1].split("; made by", 1)[0]
    if "(outerB2)" not in head:
        raise SystemExit(f"{src}: its description does not name outerB2; nothing written")
    new = f"(outerB2_{tag}): {what}" if what else f"(outerB2_{tag})"
    lines[1] = head.replace("(outerB2)", new) + "; " + CHANGES.format(src=src)
    return "\n".join(lines)


def derive(kind, tag, text):
    """Return one script of the split from its outerB2 script.

    Parameters
    ----------
    kind : {"run", "smoke", "resume"}
        Which script: from ``run_outerB2.sh``, ``run_outerB2_smoke.sh`` or ``resume_outerB2.sh``.
    tag : str
        The run, a key of `RUNS`.
    text : str
        The outerB2 script's text.

    Returns
    -------
    str
        The new script's text.

    Raises
    ------
    SystemExit
        If a change does not match exactly once, or the run has no smoke test.
    """
    run = RUNS[tag]
    src = {"run": "run_outerB2.sh", "smoke": "run_outerB2_smoke.sh", "resume": "resume_outerB2.sh"}[kind]
    out = replace_once(text, " --known 4.91 333", "", src)
    if kind == "smoke":
        if run["smoke"] is None:
            raise SystemExit(f"outerB2_{tag} has no smoke test")
        out = replace_once(out, "/klip_tpe/smoke_outerB2\n", f"/klip_tpe/smoke_outerB2_{tag}\n", src)
        out = replace_once(out, SMOKE_ANNULUS, run["smoke"], src)
    else:
        out = replace_once(out, "/klip_tpe/run_outerB2\n", f"/klip_tpe/run_outerB2_{tag}\n", src)
    if kind == "run":
        out = replace_once(out, ANNULI_ALL, run["annuli"], src)
    if kind in ("run", "smoke"):
        out = replace_once(out, "--min-coverage 0.5 \\\n", "--min-coverage 0.5 --edge-padding all \\\n", src)
    return describe(out, tag, None if kind == "smoke" else run["what"], src)


def plan():
    """Return the scripts to write, in order.

    Returns
    -------
    list of tuple
        ``(kind, tag, source name, new name)`` for each script.
    """
    out = []
    for tag, run in RUNS.items():
        out.append(("run", tag, "run_outerB2.sh", f"run_outerB2_{tag}.sh"))
        if run["smoke"] is not None:
            out.append(("smoke", tag, "run_outerB2_smoke.sh", f"run_outerB2_{tag}_smoke.sh"))
        out.append(("resume", tag, "resume_outerB2.sh", f"resume_outerB2_{tag}.sh"))
    return out


def main(argv=None):
    """Derive every script of the split, then write them all.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The command line; None takes ``sys.argv[1:]``.

    Returns
    -------
    int
        0 once the scripts are written.

    Raises
    ------
    SystemExit
        With the usage, if the folder is not given; if a source script is missing or a new one exists;
        or if a change does not match exactly once.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        raise SystemExit(__doc__.split("Usage")[1].split("Parameters")[0].strip("-\n "))
    folder = args[0]
    texts, derived = {}, []
    for kind, tag, src, dst in plan():
        if src not in texts:
            path = os.path.join(folder, src)
            if not os.path.isfile(path):
                raise SystemExit(f"{path} is missing")
            with open(path) as f:
                texts[src] = f.read()
        if os.path.exists(os.path.join(folder, dst)):
            raise SystemExit(f"{os.path.join(folder, dst)} exists; nothing written")
        derived.append((src, dst, derive(kind, tag, texts[src])))
    for src, dst, text in derived:
        path = os.path.join(folder, dst)
        with open(path, "x") as f:
            f.write(text)
        os.chmod(path, 0o755)
        old, new = texts[src].split("\n"), text.split("\n")
        changed = [(i + 1, a, b) for i, (a, b) in enumerate(zip(old, new)) if a != b]
        print(f"{dst} (from {src}): {len(changed)} lines changed, {len(new)} lines")
        for i, a, b in changed:
            print(f"  line {i}:\n    - {a}\n    + {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
