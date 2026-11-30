#!/usr/bin/env python3
"""Parse a run script's captured klip-tpe command line with a given klip-tpe's own parser.

The run scripts of the outerB rerun call ``klip_tpe_linked.py --link ... -- <command> ...`` through the
virtual environment's ``python``.  Run with ``KT`` pointing at a stub interpreter that writes its
arguments NUL-separated to ``$ARGS_OUT`` (``printf "%s\\0" "$@" > "$ARGS_OUT"``), a script leaves its
exact command line in a file without starting anything.  This script splits that line at the wrapper's
``--``, appends any extra arguments (the options a resume would be given), parses the rest with
``klip_tpe.cli._build_parser`` from ``--kt-src``, and prints the settings a run depends on, so a new
klip-tpe commit can be checked against the scripts before a run or a resume uses it.

Usage: parse_check.py --kt-src DIR ARGS_FILE [--extra ARG ...]

Returns
-------
stdout
    One ``name: value`` line for the wrapper's linked bases and each setting in :data:`FIELDS` the
    parsed command line holds.  The exit status is 2 when the command line does not parse.
"""
import argparse
import json
import sys

#: settings printed when the parsed command line has them
FIELDS = ("cmd", "run_dir", "workers", "threads_per_job", "batch", "gpu_share", "gpu_place", "gpu_workers",
          "gpu_device", "gpu_adapt_every", "ann_edges", "n_iter", "n_init", "known", "min_coverage",
          "edge_padding", "show")


def read_argv(path):
    """Read a command line captured NUL-separated.

    Parameters
    ----------
    path : str
        File written by the stub interpreter, one argument after another, each ended by a NUL byte.

    Returns
    -------
    argv : list of str
        The arguments, the wrapper script's path first.
    """
    with open(path, "rb") as f:
        raw = f.read()
    return [s.decode() for s in raw.split(b"\0")[:-1]]


def split_wrapper(argv):
    """Split a captured command line into the wrapper's linked bases and klip-tpe's arguments.

    Parameters
    ----------
    argv : list of str
        The captured command line: the wrapper's path, ``--link BASE ...``, ``--`` and klip-tpe's
        arguments.

    Returns
    -------
    link : list of str
        The bases given to ``--link``.
    rest : list of str
        klip-tpe's arguments, its command first.
    """
    if "--" not in argv:
        raise SystemExit("the captured command line has no '--': is it the linked wrapper's?")
    i = argv.index("--")
    own, rest = argv[1:i], argv[i + 1:]
    link = own[own.index("--link") + 1:] if "--link" in own else []
    return link, rest


def parse(kt_src, rest):
    """Parse klip-tpe's arguments with the parser of the klip_tpe package in ``kt_src``.

    Parameters
    ----------
    kt_src : str
        Directory holding the ``klip_tpe`` package.
    rest : list of str
        klip-tpe's arguments, its command first.

    Returns
    -------
    ns : argparse.Namespace
        The parsed command line.
    where : str
        The ``klip_tpe/cli.py`` the parser came from.
    sys.path : list of str (changed)
        ``kt_src`` put first, so this process imports ``klip_tpe`` from it from then on.
    """
    sys.path.insert(0, kt_src)
    from klip_tpe import cli
    return cli._build_parser().parse_args(rest), cli.__file__


def main(argv=None):
    """Read, split, parse and print one captured command line.

    Parameters
    ----------
    argv : list of str or None, default None
        This script's command line without its name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when the command line parsed, 2 when it did not.
    report : text on standard output [status 0]
        The parser's file, the linked bases and one ``name: value`` line for each setting in :data:`FIELDS`
        that the parsed command line holds.
    error : text on standard error [status 2]
        One "does not parse" line, after argparse's own usage and error.
    """
    ap = argparse.ArgumentParser(description="Parse a captured klip-tpe command line with a given klip-tpe.")
    ap.add_argument("--kt-src", required=True, help="directory holding the klip_tpe package to parse with")
    ap.add_argument("args_file", help="the command line captured NUL-separated by the stub interpreter")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="arguments appended to klip-tpe's, such as a resume's options; everything after it")
    a = ap.parse_args(argv)
    link, rest = split_wrapper(read_argv(a.args_file))
    rest = rest + list(a.extra)
    try:
        ns, where = parse(a.kt_src, rest)
    except SystemExit as exc:
        print(f"does not parse (argparse exit {exc.code})", file=sys.stderr)
        return 2
    print(f"parser: {where}")
    print(f"link: {' '.join(link)}")
    for k in FIELDS:
        if hasattr(ns, k):
            print(f"{k}: {json.dumps(getattr(ns, k))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
