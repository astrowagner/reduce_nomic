"""Tests of ``explain_rings_figure``'s helpers: the ring rms and the smoothing inside a mask.

Run with ``python3 -m pytest tests`` from the ``rings`` folder.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pytest.importorskip("klip_tpe")
import explain_rings_figure as erf  # noqa: E402


def _r(n=301):
    """Return each pixel's distance from the center of an n x n image."""
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(xx - (n - 1) / 2.0, yy - (n - 1) / 2.0)


def test_ring_rms_sees_rings_not_noise():
    """A ring pattern of amplitude 1 gives a ring rms near 1/sqrt(2); its own noise far less."""
    r = _r()
    zone = (r >= 84) & (r < 140)
    rings = np.where(zone, np.sin(2 * np.pi * r / 20.0), np.nan)
    assert erf.ring_rms(rings, 84.0, 140.0) == pytest.approx(1 / np.sqrt(2), rel=0.05)
    noise = np.where(zone, np.random.default_rng(4).normal(0, 1.0, r.shape), np.nan)
    assert erf.ring_rms(noise, 84.0, 140.0) < 0.1


def test_smoothing_keeps_a_flat_level_and_the_mask():
    """Inside the mask a constant stays constant up to the edges; outside stays NaN."""
    r = _r()
    img = np.where((r >= 84) & (r < 140), 2.5, np.nan)
    out = erf.smooth_in_mask(img)
    assert np.array_equal(np.isfinite(out), np.isfinite(img))
    assert np.nanmax(np.abs(out - 2.5)) < 1e-9
