"""List each repeated record in klip-tpe runs' results.jsonl, by annulus and index.

Uses the segment and same-trial rules of klip-tpe's own ``scripts/dedup_results.py``, loaded
from the path given, so a repeat here is exactly one that script would drop. Read only.

Usage
-----
python3 -I -B list_repeats.py DEDUP_SCRIPT RUN_DIR [RUN_DIR ...]

Parameters
----------
DEDUP_SCRIPT : str
    klip-tpe's ``scripts/dedup_results.py`` (at d33ebe7, the same as 01775a7's).
RUN_DIR : str
    klip-tpe run directories, each holding ``results.jsonl``.

Returns
-------
None
    Prints, for each run, one line per repeat: its line number in ``results.jsonl`` and that
    of the first record of its index, the annulus, the index, the contrast, whether it holds
    the same trial (point, last draw and contrast), and the score and ``wall_s`` of both.
"""
import importlib.util
import json
import os
import sys


def load_rules(path):
    """Load ``dedup_results.py`` as a module without running its ``main``.

    Parameters
    ----------
    path : str
        Path of the script.

    Returns
    -------
    module
        The script's module, with ``segments`` and ``same_trial``.
    """
    spec = importlib.util.spec_from_file_location("dedup_results", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def repeats(recs, rules):
    """Find the repeated records of one run.

    Parameters
    ----------
    recs : list of dict
        The parsed records of ``results.jsonl``, in file order.
    rules : module
        ``dedup_results.py``, from :func:`load_rules`.

    Returns
    -------
    list of tuple
        (first, repeat) pairs of positions in ``recs``, where ``repeat`` is a later record of
        the same annulus and index within one calibration segment.
    """
    out = []
    for a, b in rules.segments(recs):
        seen = {}
        for j in range(a, b):
            key = (recs[j].get("annulus"), recs[j].get("index"))
            if key in seen:
                out.append((seen[key], j))
            else:
                seen[key] = j
    return out


def main(argv):
    """List the repeats of each run; see the module docstring."""
    if len(argv) < 2:
        sys.exit(__doc__)
    rules = load_rules(argv[0])
    for run in argv[1:]:
        lines = open(os.path.join(run, "results.jsonl")).read().splitlines()
        recs, pos = [], []
        for i, ln in enumerate(lines):
            try:
                recs.append(json.loads(ln))
                pos.append(i + 1)
            except ValueError:
                pass
        pairs = repeats(recs, rules)
        print("%s: %d repeat(s)" % (run, len(pairs)))
        for f, r in pairs:
            a, b = recs[f], recs[r]
            print("  line %d repeats line %d: annulus %s, index %s, contrast %s, %s; score %s / %s, wall_s %s / %s"
                  % (pos[r], pos[f], b.get("annulus"), b.get("index"), b.get("contrast"),
                     "same trial" if rules.same_trial(a, b) else "ANOTHER TRIAL",
                     a.get("score"), b.get("score"), a.get("wall_s"), b.get("wall_s")))


if __name__ == "__main__":
    main(sys.argv[1:])
