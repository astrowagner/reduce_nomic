"""Tests of tools/compare_idl_products.py: the bin-by-bin clean comparison."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from compare_idl_products import paired_clean  # noqa: E402


def test_paired_clean_counts_offset_bins():
    """Count the four cases on bins offset by a fraction of a bin, as after a different pre-clean.

    Port bins sit 0.02 degree from IDL's, so none of the clean angles agree within 0.01 degree,
    while every bin pairs. One IDL bin has no port partner and must not be counted.
    """
    ia = np.arange(10, dtype=float) * 0.2            # IDL bins every 0.2 degree
    pa = ia[:9] + 0.02                                # port lacks the last IDL bin
    icl = ia[[0, 1, 2, 3, 5]]
    pcl = pa[[0, 1, 2, 4, 6]]
    both, neither, ponly, ionly = paired_clean(pa, ia, pcl, icl)
    assert (both, neither, ponly, ionly) == (3, 2, 2, 2)


def test_paired_clean_mutual_nearest_and_tolerance():
    """Pair only mutual nearest bins closer than the tolerance.

    Two port bins near one IDL bin: only the nearer pairs. A port bin 0.08 degree from the nearest
    IDL bin does not pair at the default 0.05 degree.
    """
    ia = np.array([0.0, 1.0])
    pa = np.array([0.01, 0.03, 1.08])
    both, neither, ponly, ionly = paired_clean(pa, ia, pa, ia)
    assert both + neither + ponly + ionly == 1
    assert both == 1
    assert sum(paired_clean(pa, ia, pa, ia, tol=0.1)) == 2


def test_paired_clean_empty_inputs():
    """Return zeros when either version has no bins, and treat an empty clean as keeping nothing."""
    assert paired_clean(np.array([]), np.array([1.0]), np.array([]), np.array([1.0])) == (0, 0, 0, 0)
    assert paired_clean(np.array([1.0]), np.array([1.0]), np.array([]), np.array([1.0])) == (0, 0, 0, 1)
