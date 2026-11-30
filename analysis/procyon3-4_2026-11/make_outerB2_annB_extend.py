#!/usr/bin/env python3
"""Write annB's extend script: finish Procyon B's annulus at a set number of evaluations, then validate it.

Kevin, 2026-11-30 16:14 MST: "I stopped the run, let's verify it after 2500 trials instead of 10k". A
resume cannot change a run's evaluations, but ``klip-tpe extend --n-iter N`` reopens a run with N as the
annulus' total (``Runner.extend``). At or below the evaluations the annulus has, it validates them as they
are: the end-of-annulus verify and the run's products. Above, it searches on to N with the contrast held at
the annulus' value, then validates.

The script is ``resume_outerB2_annB.sh`` with these changes and nothing else, each matching exactly once,
or nothing is written:

- ``-- resume`` becomes ``-- extend`` (the linked wrapper takes both, and checks the run's linked bases);
- ``--n-iter N`` goes before the arguments the script is given;
- ``--show`` goes: ``extend`` has no live window, and its parser refuses the option (klip-tpe ``2594b9e``,
  which also has no ``--batch`` on ``extend``; the run's 16 trials in flight come from its checkpoint);
- the second line, the description, says what the extend does and names this script.

Usage
-----
python3 make_outerB2_annB_extend.py KLIP_TPE_DIR [--n-iter N]

Parameters
----------
KLIP_TPE_DIR : str
    The folder holding ``resume_outerB2_annB.sh`` (``<archive>/Procyon_20211219-20211220/klip_tpe``).
--n-iter : int, default 2500
    The annulus' new total of evaluations.

Returns
-------
extend_outerB2_annB.sh : file
    The extend script, executable, beside the resume script. An existing one is not overwritten.
stdout : text
    The script's changed lines.
"""

import argparse
import os
import sys

#: The resume script this one is made from, and the script made.
SOURCE = "resume_outerB2_annB.sh"
TARGET = "extend_outerB2_annB.sh"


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


def derive(text, n_iter):
    """Return the extend script from the resume script's text.

    Parameters
    ----------
    text : str
        ``resume_outerB2_annB.sh``'s text.
    n_iter : int
        The annulus' new total of evaluations, at least 1.

    Returns
    -------
    str
        The extend script's text.

    Raises
    ------
    SystemExit
        If ``n_iter`` is below 1, or a change does not match exactly once.
    """
    if int(n_iter) < 1:
        raise SystemExit(f"--n-iter {n_iter}: the total must be at least 1")
    n = int(n_iter)
    out = replace_once(text, "\n# Resume the KLIP-TPE generic run", "\n# Extend the KLIP-TPE generic run", SOURCE)
    out = replace_once(
        out, "run first from its checkpoint, which holds the search's configuration;",
        f"to {n} evaluations in all from its checkpoint (klip-tpe extend: at or below the evaluations it has, "
        f"they are validated as they are; above, the search goes on to {n}, then validates);", SOURCE)
    out = replace_once(
        out, "make_outerB2_split_scripts.py from resume_outerB2.sh\n",
        "make_outerB2_split_scripts.py from resume_outerB2.sh, and this extend by reduce_nomic "
        f"analysis/procyon3-4_2026-11/make_outerB2_annB_extend.py from {SOURCE}\n", SOURCE)
    out = replace_once(out, "klip_tpe_linked.py --link bin filter angsep anglemax -- resume --instrument generic",
                       "klip_tpe_linked.py --link bin filter angsep anglemax -- extend --instrument generic", SOURCE)
    out = replace_once(out, '--run-dir "${RUN:?}" "$@"\n', f'--run-dir "${{RUN:?}}" --n-iter {n} "$@"\n', SOURCE)
    out = replace_once(out, '--workers "${WORKERS:-auto}" --show \\\n', '--workers "${WORKERS:-auto}" \\\n', SOURCE)
    return out


def changed_lines(old, new):
    """Return the lines of the new script that differ from the old one's, shortened for the terminal.

    Parameters
    ----------
    old, new : str
        The two scripts' texts, with the same number of lines.

    Returns
    -------
    list of str
        One ``N: line`` entry for each changed line, cut at 160 characters.
    """
    return [f"{i + 1}: {b[:160]}" for i, (a, b) in enumerate(zip(old.split("\n"), new.split("\n"))) if a != b]


def main(argv=None):
    """Derive the extend script and write it beside the resume script.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 once the script is written.
    extend_outerB2_annB.sh : file
        Written in ``KLIP_TPE_DIR``, executable (mode 0755). An existing one stops the script first.
    report : text on standard output
        The path written and its changed lines.
    """
    ap = argparse.ArgumentParser(description="Write extend_outerB2_annB.sh from resume_outerB2_annB.sh.")
    ap.add_argument("klip_tpe_dir", help="the folder holding resume_outerB2_annB.sh")
    ap.add_argument("--n-iter", type=int, default=2500, help="the annulus' new total of evaluations (default 2500)")
    a = ap.parse_args(argv)
    src = os.path.join(a.klip_tpe_dir, SOURCE)
    dst = os.path.join(a.klip_tpe_dir, TARGET)
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists; nothing written")
    with open(src) as f:
        old = f.read()
    new = derive(old, a.n_iter)
    with open(dst, "x") as f:
        f.write(new)
    os.chmod(dst, 0o755)
    print(f"wrote {dst}")
    for line in changed_lines(old, new):
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
