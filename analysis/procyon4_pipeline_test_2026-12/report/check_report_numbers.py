"""Cross-check the numbers printed in the Procyon_4 report against their sources.

Reads Table A1 (the final curves, in either version of the report) with exponents
that pdftotext puts on the row's own line or on the line above, and matches rows
by separation.

Two checks, both read-only:

1. Every Appendix A row of the PDF's text (separation, annulus, both 5-sigma
   contrasts, ratio, settled positions) against the report that
   ``compare_final_curves.py`` (reduce_nomic f8332a9) wrote on patrick.
2. Every number typed into the report's prose and Tables 1 and 3-6 (taken from
   the string literals of ``make_report.py``) against the project's two
   Procyon_4 docs, where each number was recorded when it was first computed.

Usage
-----
python3 -I -B check_report_numbers.py REPORT_TEXT FINAL_CURVES_REPORT MAKE_REPORT DOC [DOC ...]

Parameters
----------
REPORT_TEXT : str
    ``pdftotext -layout`` output of the report PDF.
FINAL_CURVES_REPORT : str
    ``final_curves_20261213_072116.txt`` from patrick.
MAKE_REPORT : str
    ``make_report.py`` or ``make_report_v2.py``, whichever built the PDF.
DOC : str
    Local copies of ``claude/procyon4-pipeline-test.md`` and
    ``claude/procyon4-pipeline-test-log.md``.

Returns
-------
None
    Prints each check's result and every typed number not found in the docs;
    exits 1 if any appendix row is missing or disagrees.
"""
import re
import sys

ROW = re.compile(r"^\s+(\d\.\d{3})\s+(\d)\s+(\d\.\d\d) × 10(?:−(\d))?\s+(\d\.\d\d) × 10(?:−(\d))?\s+"
                 r"(\d\.\d\d)\s+(\d+)\s*$")


def appendix_rows(text):
    """Read Table A1 from the PDF text.

    Parameters
    ----------
    text : str
        ``pdftotext -layout`` output of the report.

    Returns
    -------
    dict
        Separation (arcsec) to (annulus, ours, pyNOMIC, ratio, positions),
        with each contrast's exponent taken from its own line or, where
        pdftotext set it above the row, from the line above.
    """
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if "Table A1." in l)
    rows = {}
    for i in range(start, len(lines)):
        m = ROW.match(lines[i])
        if not m:
            continue
        above = re.findall(r"−(\d)", lines[i - 1])
        e1 = m.group(4) or above[0]
        e2 = m.group(6) or above[-1]
        rows[float(m.group(1))] = (int(m.group(2)), float(m.group(3)) * 10 ** -int(e1),
                                   float(m.group(5)) * 10 ** -int(e2), float(m.group(7)), int(m.group(8)))
    return rows


def report_rows(path):
    """Read the curve rows of the compare_final_curves report.

    Parameters
    ----------
    path : str
        ``final_curves_*.txt``.

    Returns
    -------
    dict
        Separation (arcsec) to (ours, pyNOMIC, ratio, settled ours, settled
        pyNOMIC).
    """
    rows = {}
    for l in open(path):
        m = re.match(r"^\s+(\d+\.\d+)\s+(\S+e-\d+)\s+(\S+e-\d+)\s+(\d+\.\d+)\s+(\d+)/(\d+)\s+(\d+)/(\d+)\s*$", l)
        if m:
            rows[float(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)),
                                       int(m.group(5)), int(m.group(7)))
    return rows


def main(argv):
    """Run both checks; see the module docstring."""
    edges = (0.0, 0.70, 1.50, 2.50, 3.50, 4.50, 5.50)
    a, r = appendix_rows(open(argv[0]).read()), report_rows(argv[1])
    bad = []
    for s in sorted(set(a) | set(r)):
        if s not in a or s not in r:
            bad.append((s, "missing"))
            continue
        ann, o, p, q, n = a[s]
        o_r, p_r, q_r, n_o, n_p = r[s]
        ann_true = sum(s >= e for e in edges[:-1])
        if not (ann == ann_true and abs(o - o_r) <= 0.006 * o_r and abs(p - p_r) <= 0.006 * p_r
                and abs(q - q_r) < 0.006 and n == n_o == n_p):
            bad.append((s, a[s], r[s]))
    print("check 1: %d appendix rows, %d report rows, %d missing or differing" % (len(a), len(r), len(bad)))
    for b in bad:
        print("  ", b)

    src = open(argv[2]).read()
    docs = "".join(open(p).read() for p in argv[3:])
    docs_n = docs.replace(",", "")
    nums = set()
    for s in re.findall(r'"([^"\n]*)"', src):
        if s.startswith("#"):  # a color
            continue
        s = re.sub(r"%[.\d]*[dfs]", " ", s)
        for n in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", s):
            n = n.rstrip(".")
            if len(n.replace(",", "").replace(".", "")) >= 2 or "." in n:
                nums.add(n)
    missing = sorted(n for n in nums if n not in docs and n.replace(",", "") not in docs_n)
    print("check 2: %d distinct typed numbers, %d not found in the docs:" % (len(nums), len(missing)), missing)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
