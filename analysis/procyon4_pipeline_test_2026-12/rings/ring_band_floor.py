"""Estimate how much the rings raise the radial-band noise floor of the runs' S/N at each source's separation.

The runs score sources with ``mawet_peak_snr`` (klip-tpe ``e9123c2``): the matched-filtered image's
peak less the mean of the ``nap = floor(2 pi r / FWHM)`` apertures on the ring through it, over
``max(sigma_ring, sigma_band)``, where ``sigma_band`` is the standard deviation of the filtered image's
pixels within 0.6 FWHM of that separation.  The mean of the ring takes out an azimuthally symmetric
residual, but the band also spans the rings' radial swing, so strong rings can raise the floor.  This
script estimates both sigmas on the clean annulus images of ``ring_source_test.py``, filtered with a
Gaussian of the PSF's FWHM in place of the runs' measured kernel, with the apertures read as the
filtered image's pixel at each aperture center.

Usage
-----
python3 ring_band_floor.py TEST_DIR OUT_FILE

Parameters
----------
TEST_DIR : str
    Output folder of ``ring_source_test.py``.
OUT_FILE : str
    New text file for the table; it must not exist.

Returns
-------
None
    Writes ``OUT_FILE``: per frame set, winners, variant and separation of the swap test's sources in
    annuli 3 and 4, the ring and band sigmas and their ratio, and prints it.
"""
import os
import sys

import numpy as np
from astropy.io import fits
from scipy import ndimage

#: FWHM of the PSF, px, and the plate scale, arcsec per px.
FWHM = 15.653422865123705
PXSCALE = 0.0179
#: Half width of the radial band, in FWHM, as the runs' metric takes it.
BAND_FWHM = 0.6
#: Separations of the swap test's verify sources, arcsec, by annulus (counted from 1).
SEPS = {3: [1.817, 1.890, 1.963, 2.037, 2.110, 2.183], 4: [2.817, 2.890, 2.963, 3.037, 3.110, 3.183]}
#: Side of the images, px, and the star's position in them.
SIZE = 430
STAR = (SIZE - 1) / 2.0


def sigmas(filtered, r):
    """Return the ring and band standard deviations of a filtered image at one separation.

    Parameters
    ----------
    filtered : ndarray, shape (SIZE, SIZE)
        The matched-filtered image, NaN outside its annulus.
    r : float
        The separation, px.

    Returns
    -------
    sd_ring : float
        Standard deviation (ddof 1) of the filtered image at the ``nap`` aperture centers on the ring,
        bilinearly interpolated, NaN centers left out.
    sd_band : float
        Standard deviation (ddof 1) of the filtered image's finite pixels within ``BAND_FWHM`` FWHM of
        the separation.
    """
    nap = int(np.floor(2 * np.pi * r / FWHM))
    th = 2 * np.pi * np.arange(nap) / nap
    xs, ys = STAR + r * np.cos(th), STAR + r * np.sin(th)
    vals = ndimage.map_coordinates(filtered, [ys, xs], order=1, mode="constant", cval=np.nan)
    vals = vals[np.isfinite(vals)]
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    rr = np.hypot(xx - STAR, yy - STAR)
    band = filtered[(np.abs(rr - r) <= BAND_FWHM * FWHM) & np.isfinite(filtered)]
    return float(np.std(vals, ddof=1)), float(np.std(band, ddof=1))


def matched_filter(img):
    """Filter an image with a Gaussian of the PSF's FWHM, leaving NaN pixels out of the weights.

    Parameters
    ----------
    img : ndarray, shape (SIZE, SIZE)
        The image, NaN outside its annulus.

    Returns
    -------
    filtered : ndarray, shape (SIZE, SIZE)
        The filtered image, NaN where the input is NaN.
    """
    s = FWHM / (2 * np.sqrt(2 * np.log(2)))
    ok = np.isfinite(img)
    num = ndimage.gaussian_filter(np.where(ok, img, 0.0), s, mode="constant")
    den = ndimage.gaussian_filter(ok.astype(float), s, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def main(argv):
    """Write the table; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes ``OUT_FILE``.
    """
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    test_dir, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    lines = ["# per separation: sd_ring and sd_band of the Gaussian-filtered clean annulus image (units of 1e-6 of the",
             "# stellar peak) and band/ring, the factor by which the band floor would lower the S/N where it is above 1",
             "frames  winners  ann  variant    rho(\")  sd_ring  sd_band  band/ring"]
    for f in ("idl", "pyn"):
        for w in ("idl", "pyn"):
            for ann, seps in SEPS.items():
                for v in ("as_run", "temp_mean"):
                    img = np.asarray(fits.getdata(os.path.join(
                        test_dir, "images", f"{f}_frames__{w}_winners__a{ann}__{v}.fits")), float)
                    filt = matched_filter(img)
                    for rho in seps:
                        sr, sb = sigmas(filt, rho / PXSCALE)
                        lines.append(f"{f:6s}  {w:7s}  {ann:3d}  {v:9s}  {rho:6.3f}  {sr*1e6:7.3f}  {sb*1e6:7.3f}  {sb/sr:9.2f}")
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
