"""Tests of ``fold_step_check.fold_step``, the dev's short-bin rule as the note states it.

Run with ``python3 -m pytest tests`` from the ``vip_mirror`` folder.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fold_step_check as fsc  # noqa: E402


def _groups(sizes):
    """Return bin numbers for consecutive bins of the given sizes."""
    return np.repeat(np.arange(len(sizes)), sizes)


def test_short_tail_within_the_limit_folds():
    """20 frames spanning 1.9 deg fold under a 5 deg limit."""
    ang = np.arange(36) * 0.1
    step, last, span2, _ = fsc.fold_step(ang, _groups([16, 16, 4]), 16, 5.0)
    assert (step, last) == ("fold", 4) and abs(span2 - 1.9) < 1e-12


def test_too_wide_for_a_fold_but_not_for_halves_splits():
    """20 frames spanning 3.8 deg split into halves of 1.8 deg under a 2 deg limit."""
    ang = np.arange(36) * 0.2
    step, _, span2, halves = fsc.fold_step(ang, _groups([16, 16, 4]), 16, 2.0)
    assert step == "split" and span2 > 2.0 and max(halves) <= 2.0


def test_too_wide_for_both_keeps_the_short_bin():
    """A gap in the sequence that no half bridges keeps the short bin."""
    ang = np.concatenate([np.arange(32) * 0.01, 50.0 + np.arange(4) * 0.01])
    step, last, _, _ = fsc.fold_step(ang, _groups([16, 16, 4]), 16, 1.0)
    assert (step, last) == ("keep", 4)


def test_half_a_bin_or_more_and_bin_one_are_left_alone():
    """A tail of half a bin stays, and bin 1 has no tail."""
    ang = np.arange(40) * 0.1
    assert fsc.fold_step(ang, _groups([16, 16, 8]), 16, 5.0)[0] == "none"
    assert fsc.fold_step(ang, np.arange(40), 1, 5.0)[0] == "none"
