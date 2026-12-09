"""Summarize an IDL contrast-curve save file per separation.

usage: python analysis/procyon4_2026-11/idl_curve_summary.py SAV

Reads the ``curves`` (one row per position angle measured, one column per separation),
``separations`` (arcsec), ``pas`` (degrees) and ``threshold`` (S/N) of a ``*_contrast_output.sav``
written by the IDL contrast-curve code (``idl_sav.py``) and prints, per separation, the median,
smallest and largest contrast over the position angles measured and the number of position angles
with a finite value (a position angle off the detector has none), of all the run was set up for.

Parameters
----------
SAV : str
    The IDL save file, e.g. ``Procyon_20211220/IDL/contrast/Procyon_4_contrast_output.sav``.

Returns
-------
stdout : text
    The threshold, the position angles (and how many were saved, if the run stopped early), and
    one line per separation.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idl_sav import read_contrast_sav  # noqa: E402


def main(argv=None) -> int:
    """Print the summary.

    Parameters
    ----------
    argv : list of str or None, default None
        SAV; None reads ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0.
    """
    c, pa, sep, threshold = read_contrast_sav((argv or sys.argv[1:])[0])
    saved = "" if c.shape[0] == pa.size else f" (the first {c.shape[0]} saved)"
    print(f"threshold S/N {threshold:g}; {pa.size} position angles {pa.min():g}-{pa.max():g} deg{saved}")
    for j, r in enumerate(sep):
        v = c[:, j]
        f = np.isfinite(v)
        if not f.any():
            print(f"{r:4.2f}\": no finite value at the {c.shape[0]} position angles saved")
            continue
        print(f"{r:4.2f}\": median {np.median(v[f]):.3g}, min {v[f].min():.3g}, max {v[f].max():.3g}, "
              f"finite at {f.sum()} of {pa.size} position angles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
