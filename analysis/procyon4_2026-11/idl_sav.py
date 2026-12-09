"""Read the contrast save files of the IDL predecessor's contrast-curve code.

A ``*_contrast_output.sav`` holds ``curves``, ``pas``, ``separations`` and ``threshold``. Its
``curves`` has one row per position angle measured, in the order of ``pas``, and one column per
separation. A run stopped early leaves fewer rows than ``pas`` lists: the rows are its first k
position angles. ``read_contrast_sav`` returns the rows in that layout and refuses a file whose
``curves`` cannot be read that way, so a square array (as many rows as separations) is never
transposed by mistake.
"""
from typing import Tuple

import numpy as np
from scipy.io import readsav


def read_contrast_sav(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Read a contrast save file as one row per position angle measured.

    Parameters
    ----------
    path : str
        A ``*_contrast_output.sav`` holding ``curves``, ``pas``, ``separations`` and ``threshold``.

    Returns
    -------
    curves : ndarray, shape (k, n_sep)
        Contrast of each position angle measured (row) at each separation (column), at S/N
        `threshold`, where k is the number of position angles measured and n_sep the number of
        separations. NaN is a test not recovered within the trial cap, 0 a test that failed.
    pas : ndarray, shape (n_pa,)
        Every position angle the run was set up for, in degrees, in the order measured, where
        n_pa >= k; the rows of `curves` are its first k.
    separations : ndarray, shape (n_sep,)
        The separations, in arcsec.
    threshold : float
        The S/N of the contrasts; NaN if the file has none.

    Raises
    ------
    SystemExit
        If ``curves`` is neither k rows of n_sep separations with 1 <= k <= n_pa nor the transpose
        of a full (n_pa, n_sep) array with n_pa != n_sep.

    Notes
    -----
    ``contrastcurve_nomic.pro`` appends the position angle's contrasts to ``curves`` and saves
    inside its loop over position angle (``curves=[ [curves], [contrasts] ]`` then ``save``, before
    ``endfor ;m``), so the file is rewritten after every position angle. ``scipy.io.readsav``
    returns IDL's ``curves[n_sep, k]`` as numpy shape (k, n_sep), and one position angle as shape
    (n_sep,).
    """
    s = readsav(path, python_dict=True)
    sep = np.atleast_1d(np.asarray(s["separations"], float))
    pa = np.atleast_1d(np.asarray(s["pas"], float))
    c = np.atleast_2d(np.asarray(s["curves"], float))
    # a full array saved the other way round is unambiguous only when n_pa != n_sep
    if c.shape[1] != sep.size and c.shape == (sep.size, pa.size):
        c = c.T
    if c.shape[1] != sep.size or not 1 <= c.shape[0] <= pa.size:
        raise SystemExit(f"{path}: curves {c.shape} is not k <= {pa.size} position angles x {sep.size} separations")
    threshold = float(s["threshold"]) if "threshold" in s else float("nan")
    return c, pa, sep, threshold
