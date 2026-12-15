"""Compute klip-tpe's frame-quality tags for full KLIP-TPE input cubes, as the runs computed them at load.

klip-tpe's frame cut (``corr_thresh``, ``noise_max``, ``coronoise_max``) acts on three tags per frame
that ``klip_tpe.instruments.generic.quality_tags`` computes from the whole input cube when it is loaded:
the correlation with the median frame and the frame's robust scatter about it, both over 6 px to the
frame's edge, and the frame's own robust scatter at 6-12 px, the last two divided by their median over
frames.  Reductions of a cut of the cubes need the tags of the whole cubes to cut the same frames, so
this script computes them with the same arithmetic as klip-tpe ``e9123c2`` (numpy only, for patrick's
sandbox, which has no klip-tpe) and writes them out.

Usage
-----
python3 frame_tags.py OUT_DIR NAME CUBE [NAME CUBE ...]

Parameters
----------
OUT_DIR : str
    New folder for the outputs; it must not exist.
NAME CUBE : str
    A label and a cube (FITS, shape (n, ny, nx), the star at ((nx-1)/2, (ny-1)/2)).  Repeat per cube.

Returns
-------
None
    Writes ``OUT_DIR/<NAME>_tags.fits``, an array of shape (3, n): the rows are ``corrs``, ``noises`` and
    ``coronoise``, as klip-tpe's ``quality_tags`` returns them, and prints each tag's range.
"""
import os
import sys

import numpy as np
from astropy.io import fits


def median_frame(cube, rows=40):
    """Return the NaN-ignoring median over frames, a block of rows at a time to bound the memory.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The frames (a memory map is fine).
    rows : int, default 40
        Rows per block.

    Returns
    -------
    med : ndarray, shape (ny, nx)
        The median frame, float32.
    """
    ny = cube.shape[1]
    med = np.empty(cube.shape[1:], np.float32)
    for y0 in range(0, ny, rows):
        med[y0:y0 + rows] = np.nanmedian(np.asarray(cube[:, y0:y0 + rows], np.float32), axis=0)
    return med


def quality_tags(cube, r_in=6.0, r_out=None, center=None):
    """Compute the per-frame quality tags, with the arithmetic of klip-tpe ``e9123c2``'s ``quality_tags``.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The n frames, ny by nx pixels each.
    r_in : float, default 6.0
        Inner radius of the annulus the tags are measured in, px.
    r_out : float or None, default None
        Outer radius, px.  None takes ``min(nx, ny)/2 - 2``.
    center : tuple of 2 floats or None, default None
        The star's (x, y).  None takes ``((nx-1)/2, (ny-1)/2)``.

    Returns
    -------
    tags : dict of str to ndarray, shape (n,)
        ``corrs``, the Pearson correlation of each frame with the median frame in the annulus;
        ``noises``, the frame's robust scatter about the median frame there over its median across
        frames; ``coronoise``, the frame's own robust scatter from ``r_in`` to ``max(2 r_in, r_in + 4)``
        over its median across frames.
    """
    n, ny, nx = cube.shape
    cx, cy = center if center is not None else ((nx - 1) / 2.0, (ny - 1) / 2.0)
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - cx, yy - cy)
    r_out = float(r_out) if r_out else min(nx, ny) / 2.0 - 2.0
    ann = (r >= r_in) & (r <= r_out)
    inner = (r >= r_in) & (r <= max(2.0 * r_in, r_in + 4))
    med = median_frame(cube)
    ref = med[ann]
    ref = ref - np.nanmean(ref)
    corrs = np.empty(n)
    noises = np.empty(n)
    coron = np.empty(n)
    for i in range(n):
        f = np.asarray(cube[i], np.float32)
        v = f[ann]
        good = np.isfinite(v) & np.isfinite(ref)
        a, b = v[good] - np.nanmean(v[good]), ref[good]
        den = np.sqrt((a * a).sum() * (b * b).sum())
        corrs[i] = float((a * b).sum() / den) if den > 0 else 1.0
        d = v[good] - ref[good] - np.nanmedian(v[good] - ref[good])
        noises[i] = 1.4826 * np.nanmedian(np.abs(d)) if d.size else np.nan
        w = f[inner]
        coron[i] = 1.4826 * np.nanmedian(np.abs(w - np.nanmedian(w))) if np.isfinite(w).any() else np.nan
    for arr in (noises, coron):
        m = np.nanmedian(arr)
        arr /= m if (np.isfinite(m) and m > 0) else 1.0
        arr[~np.isfinite(arr)] = 1.0
    corrs[~np.isfinite(corrs)] = 1.0
    return {"corrs": corrs, "noises": noises, "coronoise": coron}


def main(argv):
    """Compute and write the tags; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the tag files.
    """
    if len(argv) < 3 or (len(argv) - 1) % 2:
        sys.exit(__doc__.split("Parameters")[0])
    out = argv[0]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(out)
    for name, path in zip(argv[1::2], argv[2::2]):
        with fits.open(path, memmap=True) as h:
            t = quality_tags(h[0].data)
        arr = np.vstack([t["corrs"], t["noises"], t["coronoise"]])
        hdr = fits.Header()
        hdr["ROW0"] = "corrs"
        hdr["ROW1"] = "noises"
        hdr["ROW2"] = "coronoise"
        hdr["CUBE"] = os.path.basename(path)[:68]
        fits.writeto(os.path.join(out, f"{name}_tags.fits"), arr, hdr)
        print(f"{name}: corrs {t['corrs'].min():.4f}-{t['corrs'].max():.4f}, noises {t['noises'].min():.3f}-"
              f"{t['noises'].max():.3f}, coronoise {t['coronoise'].min():.3f}-{t['coronoise'].max():.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
