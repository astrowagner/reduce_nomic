#!/usr/bin/env python3
"""Write the outerB rerun's scripts (outerB2) from outerB's, with their own run folders and no ``--batch``.

The outerB search ran on klip-tpe ``bf99474``. Its rerun takes the edge fixes (``1a42207``,
``cb3e316``), the whole-trial card placement and the automatic trials in flight (``c4c25fa``,
``b0f26a9``), which klip-tpe gives a new run by default. ``run_outerB.sh`` cannot start it as it
is: it refuses a run folder that exists, and it passes ``--batch 16``, which pins 16 trials in
flight over ``--batch auto`` (klip-tpe ``cli._batch_config``; leaving ``--batch`` out gives
``auto``). This script copies ``run_outerB.sh``, ``run_outerB_smoke.sh`` and ``resume_outerB.sh``
to ``run_outerB2.sh``, ``run_outerB2_smoke.sh`` and ``resume_outerB2.sh`` with three changes and
nothing else:

- the run folder ``run_outerB`` becomes ``run_outerB2`` (the smoke test's ``smoke_outerB``,
  ``smoke_outerB2``);
- `` --batch 16`` goes from the run and the smoke test (the resume script has none);
- the second line, the script's description, names the rerun, this script and the reason, in place
  of "made by reduce_nomic tools/klip_tpe_inputs.py".

The inputs (``inputs_outerB/``, with the linked wrapper ``klip_tpe_linked.py``), the annuli, the
evaluations, the seed and every other option stay outerB's. The card's options (``--gpu-share``,
``--gpu-device``, ``--gpu-workers``) and the threads per job are given on the command line, as for
outerB. Each change must match exactly once, or nothing is written.

Usage
-----
python3 make_outerB2_scripts.py KLIP_TPE_DIR

Parameters
----------
KLIP_TPE_DIR : str
    The folder holding outerB's scripts (``<archive>/Procyon_20211219-20211220/klip_tpe``).

Returns
-------
run_outerB2.sh, run_outerB2_smoke.sh, resume_outerB2.sh : files
    The new scripts in ``KLIP_TPE_DIR``, executable; the script refuses to overwrite any of them.
stdout : text
    Each script's changes, line by line.
"""

import os
import sys

#: outerB's scripts and their copies for the rerun.
PAIRS = (("run_outerB.sh", "run_outerB2.sh"), ("run_outerB_smoke.sh", "run_outerB2_smoke.sh"),
         ("resume_outerB.sh", "resume_outerB2.sh"))

#: What each copy says on its second line.
WHY = ("made by reduce_nomic analysis/procyon3-4_2026-11/make_outerB2_scripts.py from {src} (tools/klip_tpe_inputs.py): "
       "outerB's set-up with its own run folder and without --batch, so a new run on klip-tpe acce562 or later "
       "adjusts its trials in flight (--batch auto)")

#: How outerB's scripts end their description, which `WHY` replaces.
MADE_BY = "; made by reduce_nomic tools/klip_tpe_inputs.py"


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
        The file's name, for the error.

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


def derive(src_name, text):
    """Return a rerun script's text from one of outerB's.

    Parameters
    ----------
    src_name : str
        The outerB script's file name, one of `PAIRS`' first names.
    text : str
        Its text.

    Returns
    -------
    str
        The rerun script's text.

    Raises
    ------
    SystemExit
        If a change does not match exactly once.
    """
    if len(text.split("\n")) < 3 or not text.split("\n")[1].startswith("# "):
        raise SystemExit(f"{src_name}: its second line is not a comment; nothing written")
    out = text
    if src_name.startswith("run_outerB_smoke"):
        out = replace_once(out, "/klip_tpe/smoke_outerB\n", "/klip_tpe/smoke_outerB2\n", src_name)
    else:
        out = replace_once(out, "/klip_tpe/run_outerB\n", "/klip_tpe/run_outerB2\n", src_name)
    if src_name.startswith("resume_"):
        if "--batch" in out:
            raise SystemExit(f"{src_name}: unexpected --batch; nothing written")
    else:
        out = replace_once(out, " --batch 16", "", src_name)
    lines = out.split("\n")             # the description last, so its words are not matched above
    desc = lines[1].replace(" (outerB)", " (outerB2)")
    desc = desc[:-len(MADE_BY)] if desc.endswith(MADE_BY) else desc
    lines[1] = desc + "; " + WHY.format(src=src_name)
    return "\n".join(lines)


def main(argv=None):
    """Write the three rerun scripts, after deriving all of them.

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
        With the usage, if the folder is not given or lacks a script; if a rerun script exists; or if a
        change does not match exactly once.
    """
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        raise SystemExit(__doc__.split("Usage")[1].split("Parameters")[0].strip("-\n "))
    folder = args[0]
    out = {}
    for src, dst in PAIRS:
        path = os.path.join(folder, src)
        if not os.path.isfile(path):
            raise SystemExit(f"{path} is missing")
        if os.path.exists(os.path.join(folder, dst)):
            raise SystemExit(f"{os.path.join(folder, dst)} exists; nothing written")
        with open(path) as f:
            out[dst] = (src, f.read())
    derived = {dst: derive(src, text) for dst, (src, text) in out.items()}
    for dst, text in derived.items():
        path = os.path.join(folder, dst)
        with open(path, "x") as f:
            f.write(text)
        os.chmod(path, 0o755)
        old = out[dst][1].split("\n")
        new = text.split("\n")
        changed = [(i + 1, a, b) for i, (a, b) in enumerate(zip(old, new)) if a != b]
        print(f"{dst} (from {out[dst][0]}): {len(changed)} lines changed, {len(new)} lines")
        for i, a, b in changed:
            print(f"  line {i}:\n    - {a}\n    + {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
