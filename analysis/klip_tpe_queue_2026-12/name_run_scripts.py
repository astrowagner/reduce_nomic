"""Write copies of a night's KLIP-TPE run, smoke and resume scripts whose runs carry a name of their own.

usage: python analysis/klip_tpe_queue_2026-12/name_run_scripts.py FOLDER_DIR OLD_TAG NEW_NAME

KLIP-TPE names its live window and every panel title after the run folder (``klip-tpe live --
run_<TAG>``), and tools/klip_tpe_inputs.py names that folder after the input set's tag, so a tag such as
``single_night_four_annuli`` or ``adi6B`` does not say which data set a window shows. Kevin asked
(2026-12-17 13:55 MST) for run and display names that reflect the data set and its folder, such as
``run_Procyon_20230205_four_annuli``.

This writes, beside the scripts of OLD_TAG in ``FOLDER_DIR/klip_tpe/``, ``run_<NEW_NAME>.sh``,
``run_<NEW_NAME>_smoke.sh`` and ``resume_<NEW_NAME>.sh``. Each is its old script with two lines changed
and one added: the ``RUN=`` line ends in ``/klip_tpe/run_<NEW_NAME>`` (``smoke_<NEW_NAME>`` for the
smoke test) instead of ``run_<OLD_TAG>`` (``smoke_<OLD_TAG>``); the header's ``(<OLD_TAG>)`` becomes
``(<NEW_NAME>; input set inputs_<OLD_TAG>)``; and a third line records where the copy came from. The
input set (``inputs_<OLD_TAG>/``) and every other argument stay as they were, so the runs search the same
data with the same settings. The old scripts are left in place; the shell moves them aside.

Parameters
----------
FOLDER_DIR : str
    The data set's folder in the archive, e.g. ``/mnt/RAID64TB/NOMIC/Procyon_20230205``, whose
    ``klip_tpe/`` holds the scripts of OLD_TAG.
OLD_TAG : str
    The input set's tag, as in ``run_<OLD_TAG>.sh``.
NEW_NAME : str
    The run's new name, letters, digits and underscores, normally the folder's name and the set-up,
    e.g. ``Procyon_20230205_four_annuli``.

Returns
-------
FOLDER_DIR/klip_tpe/run_<NEW_NAME>.sh, run_<NEW_NAME>_smoke.sh, resume_<NEW_NAME>.sh : files
    The renamed copies, executable as the originals were.
stdout : text
    One line per file written.
exit status
    0 when all three were written; 1, with nothing written, when a script is missing, a new file or
    folder of NEW_NAME exists, a run or smoke folder of OLD_TAG exists (that name is in use), or a
    script does not have exactly the lines to change; 2 for bad arguments.
"""
import os
import re
import stat
import sys
from datetime import date

NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")


def renamed(text: str, kind: str, old: str, new: str, source: str) -> str:
    """Return one script's text with its run named NEW instead of OLD.

    Parameters
    ----------
    text : str
        The script as tools/klip_tpe_inputs.py wrote it.
    kind : {"run", "smoke", "resume"}
        Which script it is; the smoke test's folder is ``smoke_<name>``, the others' ``run_<name>``.
    old, new : str
        The old tag and the new name.
    source : str
        The old script's file name, recorded in the added line.

    Returns
    -------
    text : str
        The renamed script: the ``RUN=`` line and the header changed, a provenance line added after the
        header, every other line as it was.

    Raises
    ------
    ValueError
        When the script has no header naming ``(<old>)``, or not exactly one ``RUN=`` line ending in the
        old folder's name.
    """
    folder = "smoke" if kind == "smoke" else "run"
    lines = text.splitlines(keepends=True)
    run_idx = [i for i, ln in enumerate(lines)
               if ln.startswith("RUN=") and ln.rstrip("\n").endswith(f"/klip_tpe/{folder}_{old}")]
    if len(run_idx) != 1 or sum(ln.startswith("RUN=") for ln in lines) != 1:
        raise ValueError(f"{source}: expected one RUN= line ending in /klip_tpe/{folder}_{old}")
    if len(lines) < 2 or not lines[1].startswith("# ") or lines[1].count(f"({old})") != 1:
        raise ValueError(f"{source}: its second line is not a header naming ({old})")
    i = run_idx[0]
    body = lines[i].rstrip("\n")
    lines[i] = body[:-len(f"{folder}_{old}")] + f"{folder}_{new}" + lines[i][len(body):]
    lines[1] = lines[1].replace(f"({old})", f"({new}; input set inputs_{old})")
    note = (f"# Named for its data set from {source} by reduce_nomic "
            f"analysis/klip_tpe_queue_2026-12/name_run_scripts.py, {date.today().isoformat()}\n")
    return "".join(lines[:2] + [note] + lines[2:])


def main(argv=None) -> int:
    """Write the three renamed scripts, or none.

    Parameters
    ----------
    argv : list of str or None, default None
        FOLDER_DIR OLD_TAG NEW_NAME; None reads ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when written, 1 when refused, 2 for bad arguments.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 3:
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        print("usage: name_run_scripts.py FOLDER_DIR OLD_TAG NEW_NAME", file=sys.stderr)
        return 2
    folder_dir, old, new = args
    if not (NAME_RE.match(old) and NAME_RE.match(new)) or old == new:
        print(f"OLD_TAG and NEW_NAME must be different and of letters, digits and underscores: {old!r} {new!r}",
              file=sys.stderr)
        return 2
    kt = os.path.join(folder_dir, "klip_tpe")
    plan = [("run", f"run_{old}.sh", f"run_{new}.sh"), ("smoke", f"run_{old}_smoke.sh", f"run_{new}_smoke.sh"),
            ("resume", f"resume_{old}.sh", f"resume_{new}.sh")]
    problems = [f"{os.path.join(kt, s)} is missing" for _, s, _ in plan if not os.path.isfile(os.path.join(kt, s))]
    problems += [f"{os.path.join(kt, d)} exists" for _, _, d in plan if os.path.lexists(os.path.join(kt, d))]
    problems += [f"{os.path.join(kt, d)} exists" for d in (f"run_{new}", f"smoke_{new}", f"run_{old}", f"smoke_{old}")
                 if os.path.lexists(os.path.join(kt, d))]
    if problems:
        print("nothing written:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    out = []
    try:
        for kind, src, dst in plan:
            with open(os.path.join(kt, src)) as fh:
                out.append((src, dst, renamed(fh.read(), kind, old, new, src)))
    except ValueError as e:
        print(f"nothing written: {e}", file=sys.stderr)
        return 1
    for src, dst, text in out:
        path = os.path.join(kt, dst)
        with open(path, "x") as fh:                  # "x": never overwrite
            fh.write(text)
        mode = stat.S_IMODE(os.stat(os.path.join(kt, src)).st_mode)
        os.chmod(path, mode)
        print(f"wrote {path} (from {src})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
