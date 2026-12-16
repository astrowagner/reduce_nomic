"""Compare the static pattern with the frame-to-frame noise in unfiltered frames, band by band.

Without a high-pass or mean subtraction, KLIP or PCA keeps about rho = noise^2 / (M S^2) of a static pattern
S in every residual frame, with M reference frames.  This measures S (the mean frame's rms), its azimuthal
part and the frame-to-frame noise in radial bands of the frames as they are, as VIP's defaults see them,
and gives rho for M = 200, VIP's default ``max_frames_lib``.

Usage
-----
python static_vs_noise.py INPUT_DIR OUT_FILE [--sets pyNOMIC,IDL_port] [--chops A]
    [--bands 83.8-125,125-139.66] [--m-ref 200]

Parameters
----------
INPUT_DIR : str
    The mirror test's ``inputs_crop300`` folder (``<set>_chop<C>_cube_crop300.fits``; the star at the
    cut's center).
OUT_FILE : str
    New text file for the table; it must not exist.
--sets : str, default "pyNOMIC,IDL_port"
    Frame sets.
--chops : str, default "A"
    Chops.
--bands : str, default "83.8-125,125-139.66"
    Radial bands, px, as ``inner-outer`` separated by commas.
--m-ref : int, default 200
    Number of reference frames M in rho.

Returns
-------
None
    Writes OUT_FILE and prints, per set, chop and band, in units of the stellar peak: the static rms (rms
    of the mean frame over the band), the mean frame's mean level, its azimuthal part (rms of the mean
    frame's 1 px azimuthal mean), the
    frame-to-frame noise (rms over frames and pixels of each frame less the mean frame), their ratio, and
    rho.
"""
import argparse
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import ring_tools as rt  # noqa: E402


def band_stats(cube, r_in, r_out, m_ref=200):
    """Measure the static pattern and the frame-to-frame noise over one radial band.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The frames, the star at ((nx-1)/2, (ny-1)/2).
    r_in, r_out : float
        The band, px.
    m_ref : int, default 200
        Number of reference frames M in rho.

    Returns
    -------
    out : dict
        ``static`` (rms of the mean frame), ``level`` (mean of the mean frame), ``azimuthal`` (rms of its
        azimuthal mean in 1 px rings), ``noise`` (rms of the frames less the mean frame), ``ratio``
        (static / noise) and ``rho`` (noise^2 / (m_ref static^2)), all over the band's finite pixels.
    """
    c = np.asarray(cube, float)
    n, ny, nx = c.shape
    ctr = ((nx - 1) / 2.0, (ny - 1) / 2.0)
    m = np.nanmean(c, axis=0)
    mask = rt.annulus_mask((ny, nx), ctr, r_in, r_out) & np.isfinite(m)
    static = float(np.sqrt(np.mean(m[mask] ** 2)))
    rr, p = rt.radial_profile(m, ctr, r_out + 1.0)
    core = (rr > r_in) & (rr < r_out) & np.isfinite(p)
    azim = float(np.sqrt(np.mean(p[core] ** 2)))
    d = c[:, mask] - m[mask][None, :]
    noise = float(np.sqrt(np.nanmean(d ** 2)))
    return dict(static=static, level=float(np.mean(m[mask])), azimuthal=azim, noise=noise, ratio=static / noise,
                rho=noise ** 2 / (m_ref * static ** 2))


def main(argv=None):
    """Measure each set, chop and band; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes OUT_FILE.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input_dir")
    ap.add_argument("out_file")
    ap.add_argument("--sets", default="pyNOMIC,IDL_port")
    ap.add_argument("--chops", default="A")
    ap.add_argument("--bands", default="83.8-125,125-139.66")
    ap.add_argument("--m-ref", type=int, default=200)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_file):
        ap.error(f"{a.out_file} exists")
    bands = [tuple(float(v) for v in b.split("-")) for b in a.bands.split(",")]
    lines = [f"# unfiltered frames; units of the stellar peak; rho for M = {a.m_ref}",
             "# set       chop  band[px]        static     level       azimuthal  noise      static/noise  rho"]
    for s in a.sets.split(","):
        for ch in a.chops.split(","):
            cube = fits.getdata(os.path.join(a.input_dir, f"{s}_chop{ch}_cube_crop300.fits"))
            for r_in, r_out in bands:
                b = band_stats(cube, r_in, r_out, a.m_ref)
                lines.append(f"{s:10s} {ch:>4s}  {r_in:6.1f}-{r_out:6.1f}  {b['static']:9.3e}  {b['level']:+10.3e}  "
                             f"{b['azimuthal']:9.3e}  "
                             f"{b['noise']:9.3e}  {b['ratio']:12.3f}  {b['rho']:.4f}")
    text = "\n".join(lines) + "\n"
    with open(a.out_file, "w") as f:
        f.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
