#!/usr/bin/env python3
"""Reduce the synthetic test night and write a digest of every product, to show a code change leaves them alone.

The night is ``tests/test_pipeline_synthetic.make_night`` with the settings of ``test_synthetic_night``,
reduced by the ``reduce_nomic`` found first on ``sys.path`` (run it with ``PYTHONPATH`` set to a checkout).
Each FITS and CSV product is hashed by its bytes; the summary is hashed without its ``elapsed_s``, and the
run log is left out, since both hold the time.

Usage: PYTHONPATH=CHECKOUT python products_digest.py OUT_JSON [--work DIR]

Returns
-------
OUT_JSON : file
    ``{"code": <path of the reduce_nomic package used>, "products": {name: sha256}}``.
stdout
    The number of products and the package path.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile


def digest(out_dir):
    """Hash every product of a reduction folder.

    Parameters
    ----------
    out_dir : str
        The reduction's output folder.

    Returns
    -------
    hashes : dict
        File name to SHA-256 of its bytes, for each ``.fits`` and ``.csv``, and for the summary (``*_summary.json``)
        the SHA-256 of its JSON without ``elapsed_s``, written with sorted keys.
    """
    hashes = {}
    for name in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, name)
        if name.endswith((".fits", ".csv")):
            with open(path, "rb") as fh:
                hashes[name] = hashlib.sha256(fh.read()).hexdigest()
        elif name.endswith("_summary.json"):
            with open(path) as fh:
                s = json.load(fh)
            s.pop("elapsed_s", None)
            hashes[name] = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()
    return hashes


def main(argv=None):
    """Reduce the synthetic night with the importable ``reduce_nomic`` and write its products' digest.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_json", help="where to write the digest")
    ap.add_argument("--work", default=None, help="folder for the synthetic archive and products (default a new temporary one)")
    a = ap.parse_args(argv)
    import reduce_nomic
    from reduce_nomic.config import load_settings
    from reduce_nomic.pipeline import reduce
    here = os.path.dirname(os.path.abspath(reduce_nomic.__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "tests"))
    from test_pipeline_synthetic import make_night
    work = a.work or tempfile.mkdtemp(prefix="products_digest_")
    root = os.path.join(work, "archive")
    make_night(root)
    st = load_settings("Fake_1", nights_json=os.path.join(work, "none.json"), overrides={
        "archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0,
        "pre_corr_thresh_1": 0.5, "pre_corr_thresh_2": 0.5, "corr_thresh_1": 0.5, "corr_thresh_2": 0.5,
        "pre_noise_thresh_1": 3, "pre_noise_thresh_2": 3, "noise_thresh_1": 3, "noise_thresh_2": 3,
        "pre_peak_thresh_1": 0.5, "pre_peak_thresh_2": 0.5, "peak_thresh_1": 0.5, "peak_thresh_2": 0.5})
    out = os.path.join(work, "out")
    reduce(st, "left", workers=2, out_dir=out)
    hashes = digest(out)
    with open(a.out_json, "x") as fh:
        json.dump({"code": here, "products": hashes}, fh, indent=1)
    print(f"{len(hashes)} products from {here}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
