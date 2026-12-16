"""List what each port run left in its cubes, from the runs' summaries, and flag the empty ones.

A run can end with exit 0 and still keep no frame: the pre-clean can reject every frame of a chop, or
the IDL clean every bin.  This reads each ``<night>_<side>_summary.json`` under ``reduced_py/`` and prints,
per chop, the frames in, the frames the pre-clean rejected, the bins made, the bins the IDL clean
rejected and the bins kept, with the star positions that the split stage replaced.

Usage
-----
python3 scan_products.py ARCHIVE [--since "YYYY-MM-DD HH:MM:SS"] [--min-final N]

Parameters
----------
ARCHIVE : str
    The NOMIC archive (on patrick ``/mnt/RAID64TB/NOMIC``); summaries are read from
    ``ARCHIVE/<night>/reduced_py/*_summary.json``.
--since : str, default None
    Read only summaries modified after this local time.  None reads all.
--min-final : int, default 50
    A chop that keeps fewer bins than this is flagged.

Returns
-------
None
    Prints one line per run and chop: night-side, chop, frames in, pre-clean rejected, bins, IDL-clean
    rejected, bins kept, positions replaced over positions, and FLAG where the chop keeps fewer than
    ``--min-final`` bins.  Then the flagged night-sides.
"""
import argparse
import datetime
import glob
import json
import os


def scan(archive, since=None):
    """Read the runs' summaries.

    Parameters
    ----------
    archive : str
        The NOMIC archive.
    since : datetime.datetime or None, default None
        Read only summaries modified after this time.

    Returns
    -------
    rows : list of dict
        One per run and chop: ``name``, ``chop``, ``frames_in``, ``pre_clean_bad``, ``binned``,
        ``clean_bad`` (a count), ``final`` and ``replaced`` (positions replaced over positions, a string).
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(archive, "*", "reduced_py", "*_summary.json"))):
        if since is not None and datetime.datetime.fromtimestamp(os.path.getmtime(p)) <= since:
            continue
        with open(p) as f:
            d = json.load(f)
        name = os.path.basename(p)[:-len("_summary.json")]
        rep = f"{len(d.get('positions_replaced') or [])}/{2 * len(d.get('positions') or [])}"
        for chop, c in sorted((d.get("cubes") or {}).items()):
            cb = c.get("clean_bad")
            rows.append({"name": name, "chop": chop, "frames_in": c.get("frames_in"),
                         "pre_clean_bad": c.get("pre_clean_bad"), "binned": c.get("binned"),
                         "clean_bad": len(cb) if isinstance(cb, list) else cb, "final": c.get("final"),
                         "replaced": rep})
    return rows


def main(argv=None):
    """Print the table; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Prints the table and the flagged night-sides.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("archive")
    ap.add_argument("--since", default=None)
    ap.add_argument("--min-final", type=int, default=50)
    a = ap.parse_args(argv)
    since = datetime.datetime.strptime(a.since, "%Y-%m-%d %H:%M:%S") if a.since else None
    rows = scan(a.archive, since)
    print(f"# {len({r['name'] for r in rows})} runs; FLAG: a chop keeps fewer than {a.min_final} bins")
    print(f"{'night-side':34s} {'chop':>4s} {'in':>7s} {'preclean_bad':>12s} {'binned':>6s} {'clean_bad':>9s} "
          f"{'final':>5s} {'replaced':>9s}")
    flagged = []
    for r in rows:
        flag = r["final"] is None or r["final"] < a.min_final
        if flag and r["name"] not in flagged:
            flagged.append(r["name"])
        print(f"{r['name']:34s} {r['chop']:>4s} {r['frames_in']!s:>7s} {r['pre_clean_bad']!s:>12s} {r['binned']!s:>6s} "
              f"{r['clean_bad']!s:>9s} {r['final']!s:>5s} {r['replaced']:>9s}" + ("  FLAG" if flag else ""))
    print(f"# flagged ({len(flagged)}): " + ", ".join(flagged))


if __name__ == "__main__":
    main()
