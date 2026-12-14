"""The simple setup of the Procyon_4 VIP mirror test: the pyNOMIC winners of annuli 2 and 3, cut to what VIP can do.

KLIP-TPE's winning configuration on pyNOMIC's frames for annuli 2 and 3 (short report v5, Table 3)
is kept where VIP's annular PCA can follow it and simplified where it cannot:

* Binning: the mean of 16 consecutive frames and of their angles, in both annuli, and the last
  388 - 24 x 16 = 4 frames averaged into a short 25th bin, as KLIP-TPE does.  VIP's
  ``cube_subsample`` drops those frames, so the short bin is added by hand.  The winners binned 16
  frames in annulus 2 (the same 25 bins) and up to 33 in annulus 3, where KLIP-TPE closes a bin
  early when its angles span more than 3.2 deg.
* No frame cut (the winners cut frames in annulus 2 on both chops), no high-pass (as the winners),
  no mean subtraction (as the winners).
* References: every other binned frame.  The winners' least rotation, 0.040 and 0.032 lambda/D
  (0.57 and 0.25 deg at the annuli's middle radii), is smaller than the 0.7 deg or more between
  binned frames, so it excludes only the target, here as there.  The winners' most rotation, 51 and
  42 deg, is dropped.
* KL modes and sectors per chop as the winners, except 6 sectors in place of 7 for chop B in
  annulus 3, since VIP's sectors are ceil(360/n) deg wide.
* Annuli 39-84 px and 84-140 px about (nx/2, ny/2), which VIP and KLIP-TPE both take as the zones'
  center; sectors counted counter-clockwise from +x.
* Each residual frame turns counter-clockwise by its angle about the star at ((nx-1)/2, (ny-1)/2),
  bilinear; the frames are averaged, then the two chops with equal weight.

``vip_check.py`` and ``klip_tpe_mirror.py`` take their parameters from here.
"""

#: Frames per bin.
BIN = 16
#: Whether the frames left over after the full bins make a short last bin, as KLIP-TPE's do.
KEEP_SHORT_BIN = True
#: FWHM of the PSF, px (KLIP-TPE runs' value), for VIP's rotation threshold.
FWHM_PX = 15.653
#: lambda/D, px (11.1 um, 8.4 m, 0.0179 arcsec/px).
LAM_OVER_D_PX = 15.2271
#: Pixel scale, arcsec/px.
PXSCALE = 0.0179

#: Annuli: (name, inner px, outer px, least rotation in lambda/D, {chop: (KL modes, sectors)}).
#: The outer edge is exclusive; KLIP-TPE takes it as 0.001 px less, inclusive.
ANNULI = [
    ("annulus 2", 39.0, 84.0, 0.039936476287383206, {"A": (19, 1), "B": (9, 3)}),
    ("annulus 3", 84.0, 140.0, 0.03232236578529604, {"A": (20, 6), "B": (15, 6)}),
]


def least_rotation_deg(inner, outer, angsep_lod):
    """Return KLIP-TPE's least rotation between a frame and its references for an annulus, in degrees.

    Parameters
    ----------
    inner, outer : float
        The annulus' radii, px.
    angsep_lod : float
        The least rotation in lambda/D at the annulus' middle radius.

    Returns
    -------
    deg : float
        The rotation, degrees.
    """
    import math
    return math.degrees(angsep_lod * LAM_OVER_D_PX / (0.5 * (inner + outer)))


def vip_delta_rot(inner, outer, angsep_lod):
    """Return VIP's ``delta_rot`` that gives KLIP-TPE's least rotation for an annulus.

    VIP's threshold is ``2 arctan(delta_rot FWHM / (2 r))`` at the annulus' middle radius r.

    Parameters
    ----------
    inner, outer : float
        The annulus' radii, px.
    angsep_lod : float
        The least rotation in lambda/D at the annulus' middle radius.

    Returns
    -------
    delta_rot : float
        In FWHM.
    """
    import math
    r = 0.5 * (inner + outer)
    return 2.0 * math.tan(math.radians(least_rotation_deg(inner, outer, angsep_lod)) / 2.0) * r / FWHM_PX
