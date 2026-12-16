"""Tests of ``mirror_rings.ring_measures``, the rings of the mirror test's images.

Run with ``python3 -m pytest tests`` from the ``vip_mirror`` folder.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mirror_rings as mr  # noqa: E402


def _r(n=300):
    """Return each pixel's distance from the star at ((n-1)/2, (n-1)/2)."""
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(xx - (n - 1) / 2.0, yy - (n - 1) / 2.0)


def test_a_flat_ring_level_is_all_ring():
    """A constant 0.3 over the annulus: ring rms 0.3, no scatter."""
    r = _r()
    img = np.where((r >= 84) & (r < 140), 0.3, np.nan)
    ring, rsd = mr.ring_measures(img, 84.0, 140.0)
    assert ring == pytest.approx(0.3) and rsd == pytest.approx(0.0)


def test_noise_is_scatter_not_ring():
    """White noise of sigma 1: robust sd near 1, ring rms near 1 / sqrt(pixels per ring)."""
    r = _r()
    rng = np.random.default_rng(3)
    img = np.where((r >= 84) & (r < 140), rng.normal(0.0, 1.0, r.shape), np.nan)
    ring, rsd = mr.ring_measures(img, 84.0, 140.0)
    assert rsd == pytest.approx(1.0, rel=0.05)
    assert ring < 0.1                                     # rings of 530-880 px: about 0.04


def test_edges_are_left_out():
    """A bright 1 px rim at each edge does not reach the measures."""
    r = _r()
    img = np.where((r >= 84) & (r < 140), 0.0, np.nan)
    img[(r >= 84) & (r < 85)] = 100.0
    img[(r >= 139) & (r < 140)] = 100.0
    ring, rsd = mr.ring_measures(img, 84.0, 140.0)
    assert ring == pytest.approx(0.0) and rsd == pytest.approx(0.0)
