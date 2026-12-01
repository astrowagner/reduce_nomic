"""Tests of analysis/procyon3-4_2026-11/position_snr.py on synthetic S/N maps."""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "position_snr", os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "position_snr.py"))
ps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ps)

PX = 0.0179


def _blob(shape, x0, y0, peak=6.0, sigma=6.6):
    """Return a map with a Gaussian blob of the given peak at (x0, y0) on zero.

    Parameters
    ----------
    shape : tuple of 2 ints
        ``(ny, nx)``.
    x0, y0 : float
        The blob's center, pixels.
    peak : float, default 6.0
        Its height.
    sigma : float, default 6.6
        Its sigma, pixels (FWHM 15.5 px).

    Returns
    -------
    img : ndarray, shape (ny, nx)
        The map.
    """
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))


def test_sky_pixel_round_trip_and_convention():
    """North is up and east left: PA 90 lies left of the star, PA 0 above it."""
    shape = (660, 660)
    x, y = ps.sky_to_pixel(1.0, 0.0, shape, PX)
    assert abs(x - 329.5) < 1e-9 and y > 329.5
    x, y = ps.sky_to_pixel(1.0, 90.0, shape, PX)
    assert x < 329.5 and abs(y - 329.5) < 1e-9
    for rho, pa in ((4.91, 333.0), (0.456, 156.0), (2.0, 10.0)):
        rr, pp = ps.pixel_to_sky(*ps.sky_to_pixel(rho, pa, shape, PX), shape, PX)
        assert abs(rr - rho) < 1e-9 and abs((pp - pa + 180) % 360 - 180) < 1e-9


def test_measure_finds_an_offset_peak_with_signed_parts():
    """A blob 2 deg further in PA and 2 px further out is found with those signs and its values."""
    shape = (660, 660)
    rho, pa = 4.91, 333.0
    r_px = rho / PX
    bx, by = ps.sky_to_pixel((r_px + 2.0) * PX, pa + 2.0, shape, PX)
    img = _blob(shape, bx, by)
    img[:5, :5] = np.nan
    m = ps.measure(img, rho, pa, 15.65, PX)
    assert abs(m["peak_x"] - round(bx)) <= 1 and abs(m["peak_y"] - round(by)) <= 1
    assert abs(m["peak"] - 6.0) < 0.1
    assert m["radial_px"] > 1.0 and m["azimuthal_px"] > 8.0          # 2 deg at 274 px is 9.6 px
    assert abs(m["cen_pa"] - (pa + 2.0)) < 0.2 and abs(m["cen_rho"] - (r_px + 2.0) * PX) < 0.01
    x, y = ps.sky_to_pixel(rho, pa, shape, PX)
    assert abs(m["snr_bilinear"] - ps.bilinear(img, x, y)) < 1e-12 and m["snr_bilinear"] < m["peak"]


def test_bilinear_and_empty_search():
    """Bilinear interpolation is exact on a plane; a map with no finite pixel near the position gives no peak."""
    yy, xx = np.mgrid[0:10, 0:10]
    plane = 2.0 * xx + 3.0 * yy
    assert abs(ps.bilinear(plane, 3.25, 4.5) - (2 * 3.25 + 3 * 4.5)) < 1e-12
    img = np.full((660, 660), np.nan)
    img[329, 329] = 1.0
    m = ps.measure(img, 4.91, 333.0, 15.65, PX)
    assert m["peak"] is None and m["offset_px"] is None
