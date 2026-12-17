"""Cross-check one night's KLIP-TPE input set against the port products it was cut from.

usage: python analysis/procyon4_2026-11/qa_klip_tpe_inputs.py REDUCED_PY INPUTS_DIR PREFIX HALF

For each chop this checks, independently of tools/klip_tpe_inputs.py, that the input cube
``<PREFIX>_cube<n>_all_c<2 HALF>.fits`` is equal, frame by frame and bit for bit (NaN to NaN), to the
centered (2 HALF)² region of the frames of ``<PREFIX>_cube<n>_align_cen_bin.fits`` that the build kept;
that its angles match the kept binned angles; how far the nearest NaN pixel lies from the center; where
the star's flux-weighted centroid falls in the median frame; and that the PSF template is finite and
peaked at its center. A set built without ``--keep-nan`` must also be finite everywhere. It applies to
an input set built with ``--product all``.

The build's ``manifest.json`` in INPUTS_DIR, where present, says whether NaN pixels were kept
(``keep_nan``) and which source frames were left out (each partition's ``dropped_off_center`` and
``dropped_nan`` lists, by index into the source cube). A partition is matched to its chop by the name of
its source cube in ``sources``. Frames merged across an angle wrap (``dropped_wrap_averaged`` not empty)
change the cube, so that chop's equality is reported as not checked and fails. Without a manifest, no NaN
was kept and no frame left out.

Parameters
----------
REDUCED_PY : str
    The night's ``reduced_py`` folder.
INPUTS_DIR : str
    The input set, ``<night>/klip_tpe/inputs_<tag>``.
PREFIX : str
    File prefix of the side, e.g. ``Procyon_20211220_left``.
HALF : int
    Half-width of the cut, pixels (``--half`` of the build).

Returns
-------
stdout : text
    One line per chop: shape and dtype; the share of finite pixels and whether NaN was kept; the
    frames left out; equality with the source region; the largest angle difference (degrees); the
    distance from the center to the nearest NaN pixel, smallest and median over the frames (pixels);
    the centroid of the star in the median frame, its peak looked for within 20 px of the array center
    (pixels); the brightest finite pixel of the median frame farther than 20 px from the center, as a
    fraction of the star's peak, and where it is; and the PSF template's shape, finiteness, peak pixel
    and sum. The median frame is the median over the frames of each pixel's finite values.
exit status
    0 when every check passes on both chops, 1 otherwise.

Notes
-----
2026-12-17: NaN-kept sets and frames left out are handled, the cubes are read memory-mapped and the
median frame is taken in blocks of rows; before, the centroid and the finiteness check failed on any
NaN, equality failed on any frame left out, and a cube of 500 frames of 660 x 660 pixels needed
several GB.
"""
import json
import os
import sys
import warnings

import numpy as np
from astropy.io import fits


def centroid(img: np.ndarray, radius: float = 8.0, search: float = None):
    """Return the flux-weighted centroid of the positive finite pixels within ``radius`` of the peak.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        Image with the star as its brightest finite pixel within ``search``; NaN pixels are ignored.
    radius : float, default 8.0
        Radius around the peak, pixels.
    search : float or None, default None
        Look for the peak only within this many pixels of the array center,
        ``((nx - 1) / 2, (ny - 1) / 2)``; None searches the whole image.

    Returns
    -------
    xc, yc : float
        The centroid, pixels; NaN when the image has no finite positive pixel near its peak.
    """
    fin = np.isfinite(img)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    look = fin if search is None else fin & (
        np.hypot(xx - (img.shape[1] - 1) / 2.0, yy - (img.shape[0] - 1) / 2.0) <= search)
    if not look.any():
        return float("nan"), float("nan")
    iy, ix = np.unravel_index(np.argmax(np.where(look, img, -np.inf)), img.shape)
    m = (np.hypot(xx - ix, yy - iy) < radius) & fin & (np.where(fin, img, 0.0) > 0)
    w = img[m]
    if not w.size:
        return float("nan"), float("nan")
    return float((w * xx[m]).sum() / w.sum()), float((w * yy[m]).sum() / w.sum())


def median_frame(cube, rows: int = 60):
    """Return the NaN-ignoring median frame of a cube and its share of finite pixels, a block of rows at a time.

    Working in blocks keeps the memory to about ``n * rows * nx`` doubles, so a memory-mapped cube of
    500 frames of 660 x 660 pixels needs about 160 MB, not several GB.

    Parameters
    ----------
    cube : ndarray or memmap, shape (n, ny, nx)
        Frames, n of them, each ny by nx pixels.
    rows : int, default 60
        Rows per block.

    Returns
    -------
    med : ndarray, shape (ny, nx)
        Median over the frames of each pixel's finite values, NaN where no frame is finite.
    share : float
        Share of the cube's pixels that are finite.
    """
    n, ny, nx = cube.shape
    med = np.empty((ny, nx), float)
    nfin = 0
    for y0 in range(0, ny, rows):
        blk = np.asarray(cube[:, y0:y0 + rows, :], dtype=float)
        nfin += int(np.isfinite(blk).sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN pixels of the median
            med[y0:y0 + rows] = np.nanmedian(blk, axis=0)
    return med, nfin / float(n * ny * nx)


def nearest_nan(cube: np.ndarray) -> np.ndarray:
    """Return, for each frame, the distance from the array center to its nearest NaN pixel.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        Frames, n of them, each ny by nx pixels.

    Returns
    -------
    dist : ndarray, shape (n,)
        Distance in pixels from ``((nx - 1) / 2, (ny - 1) / 2)`` to the frame's nearest NaN pixel,
        inf for a frame without NaN.
    """
    n, ny, nx = cube.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - (nx - 1) / 2.0, yy - (ny - 1) / 2.0)
    out = np.full(n, np.inf)
    for k in range(n):
        bad = np.isnan(cube[k])
        if bad.any():
            out[k] = float(r[bad].min())
    return out


def read_manifest(inp: str):
    """Read the build's manifest, if there is one.

    Parameters
    ----------
    inp : str
        The input set's folder.

    Returns
    -------
    manifest : dict or None
        The parsed ``manifest.json``, or None when the folder has none.
    """
    path = os.path.join(inp, "manifest.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def dropped_frames(manifest, source_name: str):
    """Return the source-frame indices a build left out of one chop, and whether it merged any.

    Parameters
    ----------
    manifest : dict or None
        The build's manifest, as :func:`read_manifest` gives it.
    source_name : str
        File name of the chop's source cube, ``<PREFIX>_cube<n>_align_cen_bin.fits``.

    Returns
    -------
    dropped : set of int
        Indices into the source cube of the frames left out (``dropped_off_center`` and
        ``dropped_nan``); empty without a manifest or a matching partition.
    merged : bool
        True when the partition merged frames across an angle wrap (``dropped_wrap_averaged`` not
        empty), so its cube is no longer a subset of the source frames.
    """
    if not manifest:
        return set(), False
    for p in manifest.get("partitions", []):
        if source_name in (p.get("sources") or {}):
            idx = set()
            for key in ("dropped_off_center", "dropped_nan"):
                for d in p.get(key) or []:
                    idx.add(int(d["index"]) if isinstance(d, dict) else int(d))
            return idx, bool(p.get("dropped_wrap_averaged"))
    return set(), False


def main(argv=None) -> int:
    """Run the checks on both chops.

    Parameters
    ----------
    argv : list of str or None, default None
        REDUCED_PY INPUTS_DIR PREFIX HALF; None reads ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every check passes, 1 otherwise.
    """
    red, inp, pre, half = (argv or sys.argv[1:])[:4]
    half = int(half)
    manifest = read_manifest(inp)
    keep_nan = bool(manifest.get("keep_nan")) if manifest else False
    ok = True
    for cn in (1, 2):
        ang = np.asarray(fits.getdata(os.path.join(inp, f"{pre}_angles{cn}_all.fits")), float).ravel()
        psf = fits.getdata(os.path.join(inp, f"{pre}_cube{cn}_psf60.fits"))
        sang = np.asarray(fits.getdata(os.path.join(red, f"{pre}_angles{cn}_bin.fits")), float).ravel()
        src_name = f"{pre}_cube{cn}_align_cen_bin.fits"
        drop, merged = dropped_frames(manifest, src_name)
        with fits.open(os.path.join(inp, f"{pre}_cube{cn}_all_c{2 * half}.fits"), memmap=True) as hc, \
                fits.open(os.path.join(red, src_name), memmap=True) as hd:
            cut = hc[0].data
            n, ny, nx = hd[0].data.shape
            cy, cx = ny // 2, nx // 2
            kept = [k for k in range(n) if k not in drop]
            same = (not merged) and len(kept) == cut.shape[0] and all(
                np.array_equal(np.asarray(hd[0].data[k, cy - half:cy + half, cx - half:cx + half]),
                               np.asarray(cut[j]), equal_nan=True) for j, k in enumerate(kept))
            shape, dtype = cut.shape, cut.dtype
            dnan = nearest_nan(cut)
            med, share = median_frame(cut)
        finite_ok = keep_nan or share == 1.0
        dang = float(np.max(np.abs(ang - sang[kept]))) if ang.size == len(kept) and not merged else np.inf
        xc, yc = centroid(med, search=20.0)
        # the brightest finite pixel of the median frame outside 20 px, against the star's peak
        yy, xx = np.mgrid[0:shape[1], 0:shape[2]]
        rr = np.hypot(xx - (shape[2] - 1) / 2.0, yy - (shape[1] - 1) / 2.0)
        outer = np.where((rr > 20.0) & np.isfinite(med), med, -np.inf)
        oiy, oix = np.unravel_index(np.argmax(outer), outer.shape)
        inner = np.where((rr <= 20.0) & np.isfinite(med), med, -np.inf).max()
        far = (f"{outer[oiy, oix] / inner:.3g} of the star's at ({oix}, {oiy})"
               if np.isfinite(outer[oiy, oix]) and np.isfinite(inner) else "none")
        piy, pix = np.unravel_index(np.argmax(psf), psf.shape)
        ok &= finite_ok and same and dang < 1e-9 and bool(np.isfinite(psf).all())
        eq = "not checked (frames merged across a wrap)" if merged else str(same)
        print(f"cube{cn}: {shape} {dtype}; finite share {share:.3f}{' (NaN kept)' if keep_nan else ''}; "
              f"{len(drop)} of {n} source frames left out; equal to the source region {eq}; "
              f"largest angle difference {dang:.2g} deg over {ang.size}; nearest NaN to the center "
              f"{dnan.min():.0f} px (median {np.median(dnan):.0f}); median-frame centroid ({xc:.2f}, {yc:.2f}) "
              f"against the center {(shape[2] - 1) / 2:.1f}, brightest pixel past 20 px {far}; PSF {psf.shape} finite "
              f"{bool(np.isfinite(psf).all())}, peak ({pix}, {piy}), sum {float(psf.sum()):.4g}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
