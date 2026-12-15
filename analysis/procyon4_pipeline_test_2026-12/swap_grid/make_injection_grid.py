"""Write the sources of a KLIP-TPE run's stitched verify as a sources file, for the same injections elsewhere.

``klip-tpe rereduce --verify-sources FILE`` injects the sources listed in FILE, one ``rho PA contrast``
per line.  This script takes them from the injection-calibration block of a run's
``stitched_verify_report.txt``, so that other reductions can inject exactly the sources the run
verified with.

Usage
-----
python3 make_injection_grid.py REPORT OUT_FILE

Parameters
----------
REPORT : str
    A run's ``stitched_verify_report.txt``.
OUT_FILE : str
    The sources file to write; it must not exist.

Returns
-------
None
    Writes OUT_FILE (a comment naming REPORT, then ``rho_arcsec PA_deg contrast`` per source, in the
    report's order) and prints the number of sources.
"""
import os
import re
import sys

#: One source line of the report's injection-calibration block.
SOURCE = re.compile(r'rho=\s*([0-9.]+)"\s+PA=\s*(-?[0-9.]+)\s+c=\s*([0-9.]+E[-+][0-9]+)')


def read_report_sources(path):
    """Return the injected sources listed in a stitched verify report.

    Parameters
    ----------
    path : str
        The report.

    Returns
    -------
    sources : list of tuple of str
        ``(rho, pa, contrast)`` as the report prints them, in its order.

    Raises
    ------
    ValueError
        If the report has no injection-calibration block or no source in it.
    """
    lines = open(path).read().splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if "injection calibration" in ln)
    except StopIteration:
        raise ValueError(f"{path}: no injection-calibration block")
    out = []
    for ln in lines[start + 1:]:
        if ln.startswith("#") and out:
            break
        m = SOURCE.search(ln)
        if m:
            out.append(m.groups())
    if not out:
        raise ValueError(f"{path}: no source in the injection-calibration block")
    return out


def main(argv):
    """Write the sources file; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes OUT_FILE.
    """
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    report, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    src = read_report_sources(report)
    with open(out, "w") as f:
        f.write(f"# injected sources of {os.path.abspath(report)}\n# rho_arcsec  PA_deg  contrast\n")
        for rho, pa, c in src:
            f.write(f"{rho}  {pa}  {c}\n")
    print(f"{len(src)} sources written to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
