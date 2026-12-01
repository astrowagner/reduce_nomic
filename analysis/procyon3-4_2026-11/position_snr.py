"""Read a KLIP-TPE S/N map at one sky position, and find the nearest peak.

usage: python analysis/procyon3-4_2026-11/position_snr.py SNR_MAP --rho RHO --pa PA
       [--search-fwhm 1.0] [--fwhm 15.65] [--pxscale 0.0179] [--label NAME]

The star sits at ``((nx - 1) / 2, (ny - 1) / 2)``, KLIP-TPE's convention, and position angles are
east of north with north up and east left, so the position (RHO, PA) lies at
``x = xc - r sin(PA)``, ``y = yc + r cos(PA)`` with r = RHO / pxscale (as in snr_map_check.py).
For the position this gives the map's value there (bilinear between the four nearest pixels) and
at the nearest pixel, and within ``--search-fwhm`` FWHM of it the highest pixel, that peak's S/N,
separation and PA, its offset from the position in pixels, in arcsec and split into the radial
and azimuthal parts, and the S/N-weighted centroid of the pixels above half the peak within half a
FWHM of the peak.

Parameters
----------
SNR_MAP : str
    The S/N map, 2-D, NaN where there is no value (``klip_stitched_snr.fits``).
--rho : float
    Separation of the position, arcsec.
--pa : float
    Position angle of the position, degrees east of north.
--search-fwhm : float, default 1.0
    Radius searched for the peak, in FWHM.
--fwhm : float, default 15.65
    PSF FWHM, pixels.
--pxscale : float, default 0.0179
    Pixel scale, arcsec per pixel (NOMIC).
--label : str, default "position"
    Name of the position in the output.

Returns
-------
stdout : text
    The position's pixel, its S/N (bilinear and nearest pixel), and the peak's S/N, place, offset
    and centroid.
"""
import argparse
import sys
from typing import Dict, Optional, Sequence

import numpy as np
from astropy.io import fits


def sky_to_pixel(rho: float, pa: float, shape: Sequence[int], pxscale: float):
    """Return the pixel of a sky position, the star at the array center.

    Parameters
    ----------
    rho : float
        Separation, arcsec.
    pa : float
        Position angle, degrees east of north (north up, east left).
    shape : sequence of 2 ints
        The map's ``(ny, nx)``.
    pxscale : float
        Pixel scale, arcsec per pixel.

    Returns
    -------
    x, y : float
        The position's column and row, pixels.
    """
    ny, nx = int(shape[0]), int(shape[1])
    r = float(rho) / float(pxscale)
    t = np.radians(float(pa))
    return (nx - 1) / 2.0 - r * np.sin(t), (ny - 1) / 2.0 + r * np.cos(t)


def pixel_to_sky(x: float, y: float, shape: Sequence[int], pxscale: float):
    """Return the separation and position angle of a pixel, the star at the array center.

    Parameters
    ----------
    x, y : float
        Column and row, pixels.
    shape : sequence of 2 ints
        The map's ``(ny, nx)``.
    pxscale : float
        Pixel scale, arcsec per pixel.

    Returns
    -------
    rho : float
        Separation, arcsec.
    pa : float
        Position angle, degrees east of north, from 0 to 360.
    """
    ny, nx = int(shape[0]), int(shape[1])
    dx, dy = float(x) - (nx - 1) / 2.0, float(y) - (ny - 1) / 2.0
    return float(np.hypot(dx, dy)) * float(pxscale), float(np.degrees(np.arctan2(-dx, dy)) % 360.0)


def bilinear(img: np.ndarray, x: float, y: float) -> float:
    """Return an image's value at a point between pixels, by bilinear interpolation.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image.
    x, y : float
        The point's column and row, pixels; it must lie inside the image.

    Returns
    -------
    value : float
        The interpolated value, NaN if any of the four pixels is NaN.
    """
    x0, y0 = int(np.floor(x)), int(np.floor(y))
    fx, fy = x - x0, y - y0
    q = img[y0:y0 + 2, x0:x0 + 2].astype(float)
    return float(q[0, 0] * (1 - fx) * (1 - fy) + q[0, 1] * fx * (1 - fy) + q[1, 0] * (1 - fx) * fy + q[1, 1] * fx * fy)


def measure(img: np.ndarray, rho: float, pa: float, fwhm: float, pxscale: float,
            search_fwhm: float = 1.0) -> Dict[str, Optional[float]]:
    """Measure an S/N map at a sky position and find the highest pixel near it.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The S/N map, NaN where there is no value.
    rho : float
        Separation of the position, arcsec.
    pa : float
        Position angle of the position, degrees east of north.
    fwhm : float
        PSF FWHM, pixels.
    pxscale : float
        Pixel scale, arcsec per pixel.
    search_fwhm : float, default 1.0
        Radius searched for the peak, in FWHM.

    Returns
    -------
    out : dict
        ``x``, ``y`` (the position's pixel), ``snr_bilinear``, ``snr_pixel``, and for the peak
        ``peak``, ``peak_x``, ``peak_y``, ``peak_rho``, ``peak_pa``, ``offset_px``,
        ``offset_arcsec``, ``radial_px`` (outward positive), ``azimuthal_px`` (toward larger PA
        positive), ``cen_x``, ``cen_y``, ``cen_rho`` and ``cen_pa`` (the centroid); the peak's
        entries are None when no finite pixel lies within the search radius.
    """
    ny, nx = img.shape
    x, y = sky_to_pixel(rho, pa, img.shape, pxscale)
    out: Dict[str, Optional[float]] = {"x": x, "y": y, "snr_bilinear": bilinear(img, x, y),
                                       "snr_pixel": float(img[int(round(y)), int(round(x))])}
    yy, xx = np.mgrid[0:ny, 0:nx]
    near = (np.hypot(xx - x, yy - y) <= search_fwhm * fwhm) & np.isfinite(img)
    keys = ("peak", "peak_x", "peak_y", "peak_rho", "peak_pa", "offset_px", "offset_arcsec", "radial_px",
            "azimuthal_px", "cen_x", "cen_y", "cen_rho", "cen_pa")
    if not near.any():
        out.update({k: None for k in keys})
        return out
    vals = np.where(near, img, -np.inf)
    py, px = np.unravel_index(int(np.argmax(vals)), img.shape)
    peak = float(img[py, px])
    prho, ppa = pixel_to_sky(px, py, img.shape, pxscale)
    # offset split along the radius through the position (outward) and across it toward larger PA:
    # with north up (+y) and east left (-x), PA grows counterclockwise, along (-uy, ux)
    ux, uy = (x - (nx - 1) / 2.0), (y - (ny - 1) / 2.0)
    norm = float(np.hypot(ux, uy)) or 1.0
    ux, uy = ux / norm, uy / norm
    dx, dy = px - x, py - y
    radial = dx * ux + dy * uy
    azimuthal = dx * (-uy) + dy * ux
    blob = (np.hypot(xx - px, yy - py) <= 0.5 * fwhm) & np.isfinite(img) & (img >= 0.5 * peak)
    w = img[blob]
    cx, cy = float((w * xx[blob]).sum() / w.sum()), float((w * yy[blob]).sum() / w.sum())
    crho, cpa = pixel_to_sky(cx, cy, img.shape, pxscale)
    out.update({"peak": peak, "peak_x": float(px), "peak_y": float(py), "peak_rho": prho, "peak_pa": ppa,
                "offset_px": float(np.hypot(dx, dy)), "offset_arcsec": float(np.hypot(dx, dy)) * pxscale,
                "radial_px": float(radial), "azimuthal_px": float(azimuthal), "cen_x": cx, "cen_y": cy,
                "cen_rho": crho, "cen_pa": cpa})
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the measurement of one position.

    Parameters
    ----------
    argv : sequence of str or None, default None
        Command-line arguments; None reads ``sys.argv``.

    Returns
    -------
    status : int
        0.
    stdout : text
        As the module docstring's Returns lists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("snr_map")
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--pa", type=float, required=True)
    ap.add_argument("--search-fwhm", type=float, default=1.0)
    ap.add_argument("--fwhm", type=float, default=15.65)
    ap.add_argument("--pxscale", type=float, default=0.0179)
    ap.add_argument("--label", default="position")
    a = ap.parse_args(argv)
    img = np.asarray(fits.getdata(a.snr_map), dtype=float)
    m = measure(img, a.rho, a.pa, a.fwhm, a.pxscale, a.search_fwhm)
    print(f"S/N map: {a.snr_map}")
    print(f"{a.label}: {a.rho:.3f}\" PA {a.pa:.1f} deg at pixel ({m['x']:.2f}, {m['y']:.2f}); "
          f"S/N {m['snr_bilinear']:.2f} (bilinear), {m['snr_pixel']:.2f} (nearest pixel)")
    if m["peak"] is None:
        print(f"no finite pixel within {a.search_fwhm:g} FWHM")
        return 0
    print(f"highest pixel within {a.search_fwhm:g} FWHM ({a.search_fwhm * a.fwhm:.1f} px): S/N {m['peak']:.2f} at "
          f"({m['peak_x']:.0f}, {m['peak_y']:.0f}), {m['peak_rho']:.3f}\" PA {m['peak_pa']:.1f} deg; offset "
          f"{m['offset_px']:.1f} px = {m['offset_arcsec']:.3f}\" ({m['radial_px']:+.1f} px radial, "
          f"{m['azimuthal_px']:+.1f} px azimuthal, {m['offset_px'] / a.fwhm:.2f} FWHM)")
    print(f"centroid of the pixels above half the peak within half a FWHM of it: ({m['cen_x']:.2f}, {m['cen_y']:.2f}), "
          f"{m['cen_rho']:.3f}\" PA {m['cen_pa']:.2f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
