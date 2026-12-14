"""Cross-check the numbers in the Procyon_4 manuscript or short report against their sources.

Three checks, all read-only:

1. Every row of the final-curves table in the built source (separation, annulus, both 5σ
   contrasts, ratio and settled position angles) against the report that
   ``compare_final_curves.py`` wrote on patrick.
2. Every number in the text and the other tables before the appendix against four sources: the
   numbers ``make_manuscript.values`` computes from the two final curves, the project's two
   Procyon_4 docs, the numbers recomputed for the manuscript (``RECOMPUTED``) and, with
   ``--params``, the winning parameters.  It prints the numbers none of them holds, for a reader
   to account for.
3. With ``--params``, every row of the short report's winning-parameters table against the CSV
   that ``winning_parameters.py`` wrote, read back from the source independently of the code
   that wrote the table.

Usage
-----
python3 -I -B check_manuscript_numbers.py [--params CSV] TEX FINAL_CURVES_REPORT IDL_PORT_CURVE PYNOMIC_CURVE DOC [DOC ...]

Parameters
----------
--params CSV : str, optional
    ``winning_parameters_20261214.csv``, for a source with the winning-parameters table.
TEX : str
    The built ``ms.tex`` or ``report.tex``.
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
    Prints each check's result; exits 1 if a final-curves row or a parameters row is missing or
    disagrees.
"""
import csv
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
    """Read the final-curves table from the built source.

    Parameters
    ----------
    tex : str
        The built ``ms.tex`` or ``report.tex``.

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


def strip_params_table(tex):
    r"""Remove the winning-parameters table from a built source.

    Parameters
    ----------
    tex : str
        The built source.

    Returns
    -------
    str
        The source without the ``deluxetable*`` holding ``\label{tab:params}``, unchanged if it
        has none.
    """
    if r"\label{tab:params}" not in tex:
        return tex
    lab = tex.index(r"\label{tab:params}")
    start = tex.rindex(r"\begin{deluxetable*}", 0, lab)
    end = tex.index(r"\end{deluxetable*}", lab) + len(r"\end{deluxetable*}")
    return tex[:start] + tex[end:]


def prose_numbers(tex):
    """Collect the numbers of the text and of the tables before the appendix.

    Parameters
    ----------
    tex : str
        The built ``ms.tex`` or ``report.tex``.

    Returns
    -------
    set of str
        Numbers with at least two digits or a decimal point, taken from the abstract to the
        appendix (or, with none, to the final-curves table), with the keywords' concept numbers,
        the final-curves and winning-parameters tables, comments, URLs, labels and references to
        sections, figures and tables left out.
    """
    tex = strip_params_table(tex)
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


#: The runs' names in the parameters table and their labels in the CSV.
RUN_LABELS = {"IDL port": "idl_port", "pyNOMIC": "pynomic"}


def params_table_rows(tex):
    """Read the winning-parameters table back from the built source.

    Parameters
    ----------
    tex : str
        The built ``report.tex``.

    Returns
    -------
    list of dict
        One dict per row: ``run`` (the CSV's label), ``annulus``, ``radii`` (the annulus' radii
        cell, carried to the row under it), ``trial``, ``mark`` (whether the trial carries note a)
        and the other cells as text, keyed ``chops``, ``bin``, ``filter``, ``angsep``,
        ``anglemax``, ``k_klip``, ``n_ang``, ``cut_A`` and ``cut_B``.  Empty if the source has no
        such table.
    """
    if r"\label{tab:params}" not in tex:
        return []
    lab = tex.index(r"\label{tab:params}")
    body = tex[tex.index(r"\startdata", lab) + len(r"\startdata"):tex.index(r"\enddata", lab)]
    rows, ann, radii = [], None, None
    for line in body.strip().splitlines():
        cells = [c.strip() for c in line.strip().rstrip("\\").split("&")]
        if len(cells) != 13:
            raise ValueError("parameters row with %d cells: %r" % (len(cells), line))
        ann = int(cells[0]) if cells[0] else ann
        radii = cells[1] if cells[1] else radii
        mark = r"\tablenotemark{a}" in cells[3]
        rows.append({"run": RUN_LABELS[cells[2]], "annulus": ann, "radii": radii,
                     "trial": int(cells[3].replace(r"\tablenotemark{a}", "")), "mark": mark,
                     "chops": cells[4], "bin": cells[5], "filter": cells[6], "angsep": cells[7],
                     "anglemax": cells[8], "k_klip": cells[9], "n_ang": cells[10], "cut_A": cells[11],
                     "cut_B": cells[12]})
    return rows


def check_params(tex, csv_path):
    """Compare every row of the winning-parameters table with the CSV.

    Parameters
    ----------
    tex : str
        The built ``report.tex``.
    csv_path : str
        ``winning_parameters.py``'s CSV.

    Returns
    -------
    n_rows : int
        Rows read from the table.
    bad : list of str
        One entry per disagreement, and one per run and annulus of the CSV that the table lacks.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        recs = {(r["run"], int(r["annulus"]), r["chop"]): r for r in csv.DictReader(f)}
    rows = params_table_rows(tex)
    bad = []

    def near(text, value, tol=0.0051):
        return abs(float(text) - float(value)) <= tol

    seen = set()
    for r in rows:
        key = (r["run"], r["annulus"])
        seen.add(key)
        ch = {c: recs.get(key + (c,)) for c in ("A", "B")}
        if None in ch.values():
            bad.append("%s annulus %d: not in the CSV" % key)
            continue
        kept = [c for c in ("A", "B") if ch[c]["kept"] == "1"]
        w = ch[kept[0]] if kept else ch["A"]
        say = lambda what: bad.append("%s annulus %d: %s" % (key + (what,)))  # noqa: E731
        lo, _, hi = (r["radii"] or "").partition("--")
        if not (lo and hi and near(lo, w["inner_px"], 0.0051) and near(hi, w["outer_px"], 0.0051)):
            say("radii %s, CSV %s-%s" % (r["radii"], w["inner_px"], w["outer_px"]))
        if r["trial"] != int(w["trial"]) or r["mark"] != (w["changed"] == "1"):
            say("trial %d%s, CSV %s (changed %s)" % (r["trial"], "a" if r["mark"] else "", w["trial"], w["changed"]))
        if [c.strip() for c in r["chops"].split(",")] != kept:
            say("chops %s, CSV %s" % (r["chops"], kept))
        for k in ("bin", "anglemax"):
            if int(r[k]) != round(float(w[k])):
                say("%s %s, CSV %s" % (k, r[k], w[k]))
        if (r["filter"] == "none") != (float(w["filter"]) <= 1) or \
                (r["filter"] != "none" and int(r["filter"]) != round(float(w["filter"]))):
            say("filter %s, CSV %s" % (r["filter"], w["filter"]))
        if not near(r["angsep"], w["angsep"]):
            say("angsep %s, CSV %s" % (r["angsep"], w["angsep"]))
        for k in ("k_klip", "n_ang"):
            for c, t in zip(("A", "B"), r[k].split("/")):
                t = t.strip()
                if (t == "--") != (c not in kept) or (t != "--" and int(t) != round(float(ch[c][k]))):
                    say("%s %s %s, CSV %s" % (k, c, t, ch[c][k] if c in kept else "not kept"))
        for c in ("A", "B"):
            t = r["cut_" + c]
            if c not in kept:
                ok = t == "--"
            elif ch[c]["no_cut"] == "1":
                ok = t == "none"
            else:
                vals = [v.strip() for v in t.split(",")]
                ok = len(vals) == 3 and all(near(v, ch[c][k]) for v, k in
                                            zip(vals, ("corr_thresh", "noise_max", "coronoise_max")))
            if not ok:
                say("frame cut %s %r, CSV %s" % (c, t, [ch[c][k] for k in ("corr_thresh", "noise_max", "coronoise_max")]))
    for key in sorted({(k[0], k[1]) for k in recs} - seen):
        bad.append("%s annulus %d: missing from the table" % key)
    return len(rows), bad


def param_numbers(csv_path):
    """List the winning parameters as the text may quote them.

    Parameters
    ----------
    csv_path : str
        ``winning_parameters.py``'s CSV.

    Returns
    -------
    set of str
        Each kept chop's parameters, integers as integers and the rest to two decimals, the
        trials of both winners and replaced search winners, and the annulus radii to two decimals.
    """
    out = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.update((r["trial"], r["search_trial"], "%.2f" % float(r["inner_px"]), "%.2f" % float(r["outer_px"])))
            if r["kept"] != "1":
                continue
            for k in ("bin", "filter", "anglemax", "k_klip", "n_ang"):
                out.add("%d" % round(float(r[k])))
            for k in ("angsep", "corr_thresh", "noise_max", "coronoise_max"):
                out.add("%.2f" % float(r[k]))
    return out


def main(argv):
    """Run the checks; see the module docstring."""
    params = None
    if argv[:1] == ["--params"]:
        params, argv = argv[1], argv[2:]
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
    print("check 1: %d rows in the final-curves table, %d in the report, %d missing or differing"
          % (len(t3), len(rep), len(bad)))
    for b in bad:
        print("  ", b)

    c_idl, settled = read_final_curve(argv[2])
    c_pyn, _ = read_final_curve(argv[3])
    v = values(c_idl, c_pyn, settled)
    computed = set()
    for k, t in v.items():
        if k != "ROWS":
            computed.update(n.rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", t.replace("\\farcs", ".")))
    from_params = param_numbers(params) if params else set()
    docs = "".join(open(p, encoding="utf-8").read() for p in argv[4:])
    docs_n = docs.replace(",", "")
    nums = prose_numbers(tex)
    left = [n for n in sorted(nums) if n not in computed and n not in RECOMPUTED and n not in from_params
            and n not in docs and n.replace(",", "") not in docs_n]
    print("check 2: %d distinct numbers; %d from the curves, %d recomputed, %d among the winning parameters, "
          "the rest in the docs, except %d:"
          % (len(nums), len(nums & computed), len((nums - computed) & set(RECOMPUTED)),
             len((nums - computed - set(RECOMPUTED)) & from_params), len(left)), left)

    bad_p = []
    if params:
        n_rows, bad_p = check_params(tex, params)
        print("check 3: %d rows in the winning-parameters table, %d missing or differing" % (n_rows, len(bad_p)))
        for b in bad_p:
            print("  ", b)
    sys.exit(1 if bad or bad_p else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
