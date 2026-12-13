"""Cross-check the numbers in the Procyon_4 manuscript against their sources.

Two checks, both read-only:

1. Every row of Table 3 in the built ``ms.tex`` (separation, annulus, both 5σ contrasts,
   ratio and settled position angles) against the report that ``compare_final_curves.py``
   wrote on patrick.
2. Every number in the manuscript's text and Tables 1 and 2 against three sources: the
   numbers ``make_manuscript.values`` computes from the two final curves, the project's two
   Procyon_4 docs, and the numbers recomputed for the manuscript (``RECOMPUTED``). It prints
   the numbers none of them holds, for a reader to account for.

Usage
-----
python3 -I -B check_manuscript_numbers.py MS_TEX FINAL_CURVES_REPORT IDL_PORT_CURVE PYNOMIC_CURVE DOC [DOC ...]

Parameters
----------
MS_TEX : str
    The built ``ms.tex``.
FINAL_CURVES_REPORT : str
    ``final_curves_20261213_072116.txt`` from patrick.
IDL_PORT_CURVE, PYNOMIC_CURVE : str
    The two runs' final ``contrast_curve.txt``.
DOC : str
    Local copies of ``claude/procyon4-pipeline-test.md`` and
    ``claude/procyon4-pipeline-test-log.md``.

Returns
-------
None
    Prints each check's result; exits 1 if a Table 3 row is missing or disagrees.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from check_report_numbers import report_rows  # noqa: E402
from make_manuscript import values
from plot_final_curves import read_final_curve

#: Numbers recomputed for the manuscript from the run files, with where they come from.
RECOMPUTED = {
    "0.2": "annulus 2, pyNOMIC trials at bin 1: 0.2 % (trial table)",
    "52": "annulus 2, IDL-port trials at bin 1: 51.6 % (trial table)",
    "96": "annulus 2, pyNOMIC trials at bin 10 or more: 96.0 % (trial table)",
    "1.6": "annulus 1, best IDL-port chop-A-alone score 1.61 (trial table)",
    "7.0": "annulus 1, best pyNOMIC chop-A-alone score 7.02 (trial table)",
    "0.94": "injected contrast ratio, annulus 2: 0.9444 (FITS headers)",
    "1.84": "injected contrast ratio, annulus 3: 1.8390 (FITS headers)",
    "0.77": "injected contrast ratio, annulus 4: 0.7686 (FITS headers)",
    "1.02": "injected contrast ratio, annulus 5: 1.0248 (FITS headers)",
    "1.35": "injected contrast ratio, annulus 6: 1.3507 (FITS headers)",
    "1.2": "clean residual σ ratio, smallest: 1.18 (stitched images)",
    "1.7": "clean residual σ ratio, largest: 1.72 (stitched images)",
    "1.72": "clean residual σ ratio, annulus 2 (stitched images)",
}


def table3_rows(tex):
    """Read Table 3 from the manuscript source.

    Parameters
    ----------
    tex : str
        The built ``ms.tex``.

    Returns
    -------
    dict
        Separation (arcsec) to (annulus, IDL port, pyNOMIC, ratio, settled position angles).
    """
    pat = re.compile(r"^(\d\.\d{3}) & (\d) & \$(\d\.\d\d)\\times10\^\{(-\d+)\}\$ & "
                     r"\$(\d\.\d\d)\\times10\^\{(-\d+)\}\$ & (\d\.\d\d) & (\d+) \\\\$")
    rows = {}
    for line in tex.splitlines():
        m = pat.match(line)
        if m:
            rows[float(m.group(1))] = (int(m.group(2)), float(m.group(3)) * 10 ** int(m.group(4)),
                                       float(m.group(5)) * 10 ** int(m.group(6)), float(m.group(7)),
                                       int(m.group(8)))
    return rows


def prose_numbers(tex):
    """Collect the numbers of the manuscript's text and Tables 1 and 2.

    Parameters
    ----------
    tex : str
        The built ``ms.tex``.

    Returns
    -------
    set of str
        Numbers with at least two digits or a decimal point, taken from the abstract to the
        appendix (or, with none, to Table 3), with the keywords' concept numbers, Table 3,
        comments, URLs, labels and references to sections, figures and tables left out.
    """
    end = tex.index(r"\appendix") if r"\appendix" in tex else tex.index(r"\label{tab:curves}")
    body = tex[tex.index(r"\begin{abstract}"):end]
    body = re.sub(r"\\keywords\{.*?\}\}", " ", body, flags=re.S)  # UAT concept numbers
    body = re.sub(r"(?m)^%.*$", " ", body)
    body = re.sub(r"\\(url|path|label|ref|citep?|citet|includegraphics)(\[[^]]*\])*\{[^}]*\}", " ", body)
    body = re.sub(r"\\farcs|\\fdg", ".", body)
    nums = set()
    for n in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", body):
        n = n.rstrip(".")
        if len(n.replace(",", "").replace(".", "")) >= 2 or "." in n:
            nums.add(n)
    return nums


def main(argv):
    """Run both checks; see the module docstring."""
    tex = open(argv[0], encoding="utf-8").read()
    t3, rep = table3_rows(tex), report_rows(argv[1])
    edges = (0.0, 0.70, 1.50, 2.50, 3.50, 4.50, 5.50)
    bad = []
    for s in sorted(set(t3) | set(rep)):
        if s not in t3 or s not in rep:
            bad.append((s, "missing"))
            continue
        ann, o, p, q, n = t3[s]
        o_r, p_r, q_r, n_o, n_p = rep[s]
        ann_true = sum(s >= e for e in edges[:-1])
        if not (ann == ann_true and abs(o - o_r) <= 0.006 * o_r and abs(p - p_r) <= 0.006 * p_r
                and abs(q - q_r) < 0.006 and n == n_o == n_p):
            bad.append((s, t3[s], rep[s]))
    print("check 1: %d rows in Table 3, %d in the report, %d missing or differing" % (len(t3), len(rep), len(bad)))
    for b in bad:
        print("  ", b)

    c_idl, settled = read_final_curve(argv[2])
    c_pyn, _ = read_final_curve(argv[3])
    v = values(c_idl, c_pyn, settled)
    computed = set()
    for k, t in v.items():
        if k != "ROWS":
            computed.update(n.rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", t.replace("\\farcs", ".")))
    docs = "".join(open(p, encoding="utf-8").read() for p in argv[4:])
    docs_n = docs.replace(",", "")
    nums = prose_numbers(tex)
    left = [n for n in sorted(nums) if n not in computed and n not in RECOMPUTED
            and n not in docs and n.replace(",", "") not in docs_n]
    print("check 2: %d distinct numbers; %d from the curves, %d recomputed, the rest in the docs, except %d:"
          % (len(nums), len(nums & computed), len((nums - computed) & set(RECOMPUTED)), len(left)), left)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
