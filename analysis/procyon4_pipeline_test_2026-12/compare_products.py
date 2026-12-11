#!/usr/bin/env python3
"""Compare two reductions' products of one night and side, file by file.

Kevin, 2026-12-11: pyNOMIC's frames are to be binned exactly as the port's (the same pre-clean rejections, the same
bins and the same IDL clean). Our Procyon_4 reduction is run again with the frame record (``record_frames``), and
this checks that the second run's products are the ones the reduce_nomic KLIP-TPE run uses, so that the record
describes them.

For each of ``pipeline.planned_outputs(PRE)``: the SHA-256 of both files, and for the summary JSON the two
summaries without ``elapsed_s``. Where a FITS file's bytes differ, its data are compared too (NaN where NaN), to
say whether only the header differs.

Usage: PYTHONPATH=CODE python compare_products.py OLD_DIR NEW_DIR PRE [--out PREFIX]

Returns
-------
<PREFIX>_<YYYYmmdd_HHMMSS>.txt and .json : file
    The report and every file's result [--out]; ``_2``, ``_3`` and so on follow the time when an earlier report has
    the name.
stdout
    The report.
exit status
    0 when every product is identical (the summary without its run time), 1 otherwise.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits


def sha256_of(path):
    """Hash a file.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    digest : str
        Its SHA-256, hex.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def compare_one(a, b, name):
    """Compare one product of two reductions.

    Parameters
    ----------
    a, b : str
        The file in the first and in the second reduction.
    name : str
        Its name, for the summary JSON's rule.

    Returns
    -------
    res : dict
        ``name``, ``identical`` (bool), ``how`` (``bytes``, ``summary without elapsed_s``, ``missing`` or what
        differs), and for a FITS file that differs, ``data_equal``.
    """
    if not (os.path.exists(a) and os.path.exists(b)):
        return {"name": name, "identical": False, "how": "missing in " + ("the first" if not os.path.exists(a) else "the second")}
    if name.endswith("_summary.json"):
        sa, sb = json.load(open(a)), json.load(open(b))
        sa.pop("elapsed_s", None)
        sb.pop("elapsed_s", None)
        same = sa == sb
        diff = [] if same else sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
        return {"name": name, "identical": same, "how": "summary without elapsed_s" + ("" if same else f"; differs in {diff}")}
    ha, hb = sha256_of(a), sha256_of(b)
    if ha == hb:
        return {"name": name, "identical": True, "how": "bytes", "sha256": ha}
    res = {"name": name, "identical": False, "how": "bytes differ", "sha256": [ha, hb]}
    if name.endswith(".fits"):
        da, db = fits.getdata(a), fits.getdata(b)
        if da.dtype.names:
            res["data_equal"] = bool(da.dtype.names == db.dtype.names and len(da) == len(db) and all(
                np.array_equal(da[c], db[c], equal_nan=da[c].dtype.kind == "f") for c in da.dtype.names))
        else:
            res["data_equal"] = bool(da.shape == db.shape and np.array_equal(da, db, equal_nan=True))
    return res


def main(argv=None):
    """Compare every planned product of two reductions and write the report.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every product is identical, 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old_dir", help="the first reduction's folder, e.g. <archive>/<night>/reduced_py")
    ap.add_argument("new_dir", help="the second reduction's folder")
    ap.add_argument("pre", help="the products' prefix, <night>_<side>, e.g. Procyon_20211220_left")
    ap.add_argument("--out", default=None, help="prefix of the report files, made unique with the time")
    a = ap.parse_args(argv)
    from reduce_nomic.pipeline import planned_outputs
    results = [compare_one(os.path.join(a.old_dir, n), os.path.join(a.new_dir, n), n) for n in planned_outputs(a.pre)]
    same = all(r["identical"] for r in results)
    lines = [f"Products of {a.pre}: {os.path.abspath(a.old_dir)} against {os.path.abspath(a.new_dir)}, "
             f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')}"]
    for r in results:
        extra = "" if r["identical"] or "data_equal" not in r else f" (data {'equal' if r['data_equal'] else 'differ'})"
        lines.append(f"  {'same' if r['identical'] else 'DIFFERENT'}  {r['name']}: {r['how']}{extra}")
    lines.append(f"\n{sum(r['identical'] for r in results)} of {len(results)} products identical"
                 + ("" if same else "; NOT IDENTICAL"))
    text = "\n".join(lines)
    print(text)
    if a.out:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base, k = f"{a.out}_{stamp}", 1
        while os.path.exists(base + ".txt") or os.path.exists(base + ".json"):    # never over an earlier report
            k += 1
            base = f"{a.out}_{stamp}_{k}"
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        with open(base + ".txt", "x") as fh:
            fh.write(text + "\n")
        with open(base + ".json", "x") as fh:
            json.dump({"old": os.path.abspath(a.old_dir), "new": os.path.abspath(a.new_dir), "pre": a.pre,
                       "identical": same, "files": results}, fh, indent=1)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
