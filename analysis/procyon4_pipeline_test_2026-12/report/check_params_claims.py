"""Check the short report's sentences about the winning parameters against the CSV.

Each sentence of the report's "Winning Parameters" subsection that states a fact about the
winners is tested here on ``winning_parameters.py``'s CSV.

Usage
-----
python3 -I -B check_params_claims.py PARAMS_CSV

Parameters
----------
PARAMS_CSV : str
    ``winning_parameters_20261214.csv``.

Returns
-------
None
    Prints each claim with PASS or FAIL; exits 1 if any fails.
"""
import csv
import sys


def load(path):
    """Read the CSV's kept chops.

    Parameters
    ----------
    path : str
        The CSV.

    Returns
    -------
    dict of tuple to dict
        ``(run, annulus)`` to its kept chops, chop ("A" or "B") to that chop's row, values as
        floats where numeric.
    """
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kept"] != "1":
                continue
            for k in ("bin", "filter", "angsep", "anglemax", "k_klip", "n_ang", "corr_thresh",
                      "noise_max", "coronoise_max"):
                r[k] = float(r[k])
            out.setdefault((r["run"], int(r["annulus"])), {})[r["chop"]] = r
    return out


def claims(w):
    """Evaluate the report's claims.

    Parameters
    ----------
    w : dict
        What :func:`load` returns.

    Returns
    -------
    list of tuple of (str, bool)
        Each claim and whether the CSV bears it out.
    """
    ann = range(1, 7)
    first = {key: next(iter(v.values())) for key, v in w.items()}
    out = [
        ("both runs use bin 1 in annulus 1",
         first[("idl_port", 1)]["bin"] == 1 and first[("pynomic", 1)]["bin"] == 1),
        ("the IDL port uses bin 1 in annuli 1, 2 and 5 and only there",
         [a for a in ann if first[("idl_port", a)]["bin"] == 1] == [1, 2, 5]),
        ("every IDL-port winner uses a 25 px high-pass and angsep 0",
         all(first[("idl_port", a)]["filter"] == 25 and first[("idl_port", a)]["angsep"] == 0 for a in ann)),
        ("pyNOMIC uses no high-pass (filter <= 1) in annuli 2 and 3 and only there",
         [a for a in ann if first[("pynomic", a)]["filter"] <= 1] == [2, 3]),
        ("pyNOMIC's largest angsep rounds to 0.11 lambda/D",
         "%.2f" % max(first[("pynomic", a)]["angsep"] for a in ann) == "0.11"),
        ("both runs cap anglemax at 22 deg in annuli 4 and 5",
         all(first[(r, a)]["anglemax"] == 22 for r in ("idl_port", "pynomic") for a in (4, 5))),
        ("frame cuts appear only in annuli 1-3",
         {a for (r, a), v in w.items() for c in v.values() if c["no_cut"] == "0"} <= {1, 2, 3}),
        ("pyNOMIC's annulus-2 winner cuts both chops at a correlation of 0.85 or more",
         sorted(w[("pynomic", 2)]) == ["A", "B"]
         and all(c["corr_thresh"] >= 0.85 for c in w[("pynomic", 2)].values())),
    ]
    return out


def main(argv=None):
    """Print each claim's result; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        PARAMS_CSV; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Exits 1 if any claim fails, 2 on bad arguments.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print(__doc__)
        sys.exit(2)
    results = claims(load(argv[0]))
    for text, ok in results:
        print("%s  %s" % ("PASS" if ok else "FAIL", text))
    sys.exit(0 if all(ok for _, ok in results) else 1)


if __name__ == "__main__":
    main()
