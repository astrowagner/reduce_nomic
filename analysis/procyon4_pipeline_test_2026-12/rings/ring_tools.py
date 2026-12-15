"""Reduce single annuli of the Procyon_4 pipeline test with klip-tpe's reducer, as the runs reduced them.

The swap test re-reduced each run's final configurations on both frame sets with ``klip-tpe rereduce``
on patrick.  These functions rebuild that reduction for one annulus in the cloud, on cuts of the input
cubes (``cut_inputs.py``), from the two runs' own records: the reducer's defaults in ``run_setup.json``
and each annulus' final configuration in ``final_results.json``.  The request takes the settings the
runner adds to every reduction (:meth:`klip_tpe.runner.Runner._reduce` in klip-tpe ``e9123c2``): the zone
of the run's annulus edges, both of its edges padded under ``edge_padding = "all"``, and the run's
eigenvalue cut, NaN rule, noise-weighting variance, frame crop and aperture.  ``check_against_stitch``
compares an annulus with the same annulus of the swap test's stitched image.

The functions can also capture what goes into and comes out of KLIP in each chop: the prepared frames
(selected, high-passed, binned) and the residual frames before the second high-pass, through
``install_capture``, which wraps each chop's ``_subtract`` on the instance, so the reducer's own code
path, frame crop included, is unchanged.

Notes
-----
In each frame the KLIP zones are centered at ``(nx/2, ny/2)`` while the star sits at
``((nx-1)/2, (ny-1)/2)``, as in the IDL predecessor, and the images are derotated about the star.  The
profiles here are about the star for derotated images and about the zone center for the frames KLIP
works on, where the zone's edges are.
"""
import json
import os
import threading

import numpy as np
from astropy.io import fits

#: The chops, as the runs name their partitions.
PARTS = ("left_A", "left_B")
#: File prefixes of each frame set's chops in the folder of ``cut_inputs.py``.
FRAME_SETS = {"idl": ("idl_A", "idl_B"), "pyn": ("pyn_A", "pyn_B")}
#: Folder name of each frame set and set of winners in the swap test.
SWAP_NAMES = {"idl": "idl_port", "pyn": "pynomic"}
#: Side of the cuts, px.
SIZE = 430

_tl = threading.local()
#: Captured KLIP inputs and outputs, ``{(tag, partition): dict}`` (``install_capture``).
CAPTURE = {}


def load_run(run_dir):
    """Read a run's set-up and final results.

    Parameters
    ----------
    run_dir : str
        Folder holding the run's ``run_setup.json`` and ``final_results.json``.

    Returns
    -------
    setup : dict
        The run's ``run_setup.json``.
    results : dict
        The run's ``final_results.json``.
    """
    with open(os.path.join(run_dir, "run_setup.json")) as f:
        setup = json.load(f)
    with open(os.path.join(run_dir, "final_results.json")) as f:
        results = json.load(f)
    return setup, results


def load_frame_set(input_dir, frames, edit=None):
    """Load one frame set's two chops as klip-tpe datasets, with the full frames' quality tags.

    Parameters
    ----------
    input_dir : str
        Folder of ``cut_inputs.py``'s outputs.
    frames : {"idl", "pyn"}
        The frame set: the IDL port's or pyNOMIC's preprocessing.
    edit : callable or None, default None
        Function that takes a chop's cube, shape (n, SIZE, SIZE), and returns the cube to reduce, as a
        data edit.  None reduces the frames as they are.

    Returns
    -------
    datasets : dict of str to Dataset
        The chops, keyed by partition.
    """
    from klip_tpe.instruments.generic import load_cube
    out = {}
    for pid, pre in zip(PARTS, FRAME_SETS[frames]):
        cube = np.asarray(fits.getdata(os.path.join(input_dir, f"{pre}_cube_cut{SIZE}.fits")), np.float32)
        ang = fits.getdata(os.path.join(input_dir, f"{pre}_angles.fits"))
        psf = fits.getdata(os.path.join(input_dir, f"{pre}_psf.fits"))
        t = np.asarray(fits.getdata(os.path.join(input_dir, f"{pre}_tags.fits")), float)
        tags = {"corrs": t[0].copy(), "noises": t[1].copy(), "coronoise": t[2].copy()}
        if edit is not None:
            cube = np.asarray(edit(cube), np.float32)
        out[pid] = load_cube(cube, ang, psf, name=pid, tags=tags)
    return out


def make_run_reducer(datasets, setup, max_workers=2):
    """Build the reducer a run's ``run_setup.json`` describes, on these datasets.

    Parameters
    ----------
    datasets : dict of str to Dataset
        The chops, keyed by partition (``load_frame_set``).
    setup : dict
        The run's ``run_setup.json``.
    max_workers : int, default 2
        Threads of the reducer.

    Returns
    -------
    reducer : klip_tpe.reducer.PartitionedReducer
        The reducer, with the run's defaults, frame crop, zone padding of 2 px, outer-radius cap,
        weighting and combination of the chops.
    """
    from klip_tpe.instruments.generic import make_reducer
    rd = setup["reducer"]
    part = rd["partitions"][PARTS[0]]
    defaults = dict(part["defaults"])
    red = make_reducer(datasets, float(setup["pxscale"]), float(part["lam_m"]), float(part["diam_m"]),
                       fwhm_px=float(setup["fwhm_px"]), truenorth=float(part["truenorth"]),
                       weighting=str(rd["weighting"]), max_workers=int(max_workers), pool="threads",
                       fast=bool(defaults["fast"]), n_min_ref=int(defaults["n_min_ref"]),
                       outrad_cap=float(part["outrad_cap"]), defaults=defaults, log=lambda s: None)
    red.combine = str(setup["config"]["partition_combine"])
    red.weighting = str(setup["config"]["partition_weighting"] or rd["weighting"])
    return red


def final_config(results, ia):
    """Return an annulus' final configuration, the final-image grid's winner where it changed the validation's.

    Parameters
    ----------
    results : dict
        The run's ``final_results.json``.
    ia : int
        The annulus, counted from 0.

    Returns
    -------
    config : dict
        ``params``, ``per_partition``, ``selected`` and ``x``, as ``Config.to_dict`` writes them.
    """
    a = results["annuli"][ia]
    fg = a.get("final_grid") or {}
    if isinstance(fg, dict) and fg.get("changed") and fg.get("config"):
        return fg["config"]
    return a["winner_config"]


def request_config(config, setup, ia, mods=None):
    """Build the reduction request the runner sends for an annulus' configuration.

    Parameters
    ----------
    config : dict
        The configuration (``final_config``).
    setup : dict
        The run's ``run_setup.json``, whose ``config`` gives the annulus edges and the request settings.
    ia : int
        The annulus, counted from 0.
    mods : dict or None, default None
        Parameters set in the common parameters and in every chop's after the run's, for a test.

    Returns
    -------
    cfg : klip_tpe.space.Config
        The request's configuration.
    """
    from klip_tpe.space import Config
    rc = setup["config"]
    edges = rc["ann_edges"]
    a_in, a_out = float(edges[ia]), float(edges[ia + 1])
    if str(rc["edge_padding"]).lower() == "all":
        pad_in, pad_out = True, True
    else:
        pad_in, pad_out = a_in > float(edges[0]) + 1e-6, ia + 1 < len(edges) - 1
    add = {"inrad": a_in, "outrad": a_out, "pad_in": pad_in, "pad_out": pad_out,
           "klip_eig_cut": str(rc["klip_eig_cut"] or "relative").lower(),
           "klip_nan_fit": str(rc["klip_nan_fit"] or "zero").lower(),
           "nw_var": str(rc["nw_var"] or "all").lower(), "frame_crop": bool(rc["frame_crop"]),
           "ee_aperture": str(rc["ee_aperture"] or "exact").lower()}
    if rc.get("inject_interp"):
        add["inject_interp"] = str(rc["inject_interp"])
    params = dict(config["params"])
    params.pop("width", None)
    params.update(add)
    per = {}
    for pid, d in config["per_partition"].items():
        dd = dict(d)
        dd.pop("width", None)
        dd.update(add)
        per[pid] = dd
    for k, v in (mods or {}).items():
        params[k] = v
        for dd in per.values():
            dd[k] = v
    sel = [p for p in PARTS if p in set(config["selected"])] or list(PARTS)
    return Config(params, per, sel, np.asarray(config["x"], float))


def install_capture(reducer):
    """Record, per reduction and chop, the frames KLIP takes and the residuals it returns.

    Each chop's ``_subtract`` is wrapped on the instance and ``klip_tpe.reducer.klip_annular`` in its
    module, so the reducer's code path, frame crop included, stays the type's own.  ``CAPTURE`` then
    holds, under ``(tag, partition)``, where tag is the chop's request tag (the partitioned reducer
    appends ``_<partition>`` to the tag a reduction is given), ``bcube`` (the prepared frames, shape (nb, my, mx)), ``bang``
    (their angles, degrees), ``res`` (the residual frames before the second high-pass, the shape of
    ``bcube``), ``filt`` (the high-pass width, px), ``post_hp`` (the request's ``post_hp``, default
    True; the second high-pass runs where it is true and ``filt`` > 1) and
    ``zone`` (the KLIP zone's inner and outer radius and its center, in the crop's pixels), where nb is
    the number of bins and my, mx the crop's size.

    Parameters
    ----------
    reducer : klip_tpe.reducer.PartitionedReducer
        The reducer.

    Returns
    -------
    None
        Wraps the reducer's chops and the module's ``klip_annular`` once.
    """
    import klip_tpe.reducer as rmod
    if not getattr(rmod.klip_annular, "_ring_capture", False):
        orig = rmod.klip_annular

        def klip_annular_capture(bcube, bang, kp, *a, **kw):
            """Run klip-tpe's ``klip_annular`` and keep its frames and residuals for the chop being reduced."""
            out = orig(bcube, bang, kp, *a, **kw)
            key = getattr(_tl, "key", None)
            if key is not None:
                CAPTURE.setdefault(key, {}).update(
                    bcube=np.array(bcube, np.float32), bang=np.array(bang, float),
                    res=np.array(out[0], np.float32),
                    zone=(float(kp.inrad), float(kp.outrad),
                          tuple(float(v) for v in (kp.zone_center or ((bcube.shape[2]) / 2.0,
                                                                      (bcube.shape[1]) / 2.0)))))
            return out

        klip_annular_capture._ring_capture = True
        rmod.klip_annular = klip_annular_capture
    for pid, pr in reducer.reducers.items():
        if getattr(pr, "_ring_wrapped", False):
            continue
        bound = pr._subtract

        def wrapped(bcube, bang, kp, p, filt, req, *a, _b=bound, _pid=pid, **kw):
            """Run the chop's own ``_subtract`` with the capture's key set for this thread."""
            key = (str(getattr(req, "tag", "")), _pid)
            _tl.key = key
            CAPTURE.setdefault(key, {}).update(filt=int(filt), post_hp=p.get("post_hp", True))
            try:
                return _b(bcube, bang, kp, p, filt, req, *a, **kw)
            finally:
                _tl.key = None

        pr._subtract = wrapped
        pr._ring_wrapped = True


def radial_profile(img, center, r_max, step=1.0):
    """Return the mean of the finite pixels in rings around a center.

    Parameters
    ----------
    img : ndarray, shape (ny, nx) or (n, ny, nx)
        One image, or n images profiled one by one.
    center : tuple of 2 floats
        The rings' (x, y) center, px.
    r_max : float
        Outer edge of the last ring, px.
    step : float, default 1.0
        Width of the rings, px.

    Returns
    -------
    r_mid : ndarray, shape (m,)
        Middle radius of each of the m rings, px.
    prof : ndarray, shape (m,) or (n, m)
        Mean of each ring, NaN where a ring has no finite pixel.
    """
    a = np.asarray(img, float)
    one = a.ndim == 2
    a = a[None] if one else a
    ny, nx = a.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - center[0], yy - center[1])
    edges = np.arange(0.0, r_max + step, step)
    idx = np.digitize(r.ravel(), edges) - 1
    m = len(edges) - 1
    prof = np.full((a.shape[0], m), np.nan)
    for i in range(a.shape[0]):
        v = a[i].ravel()
        ok = np.isfinite(v) & (idx >= 0) & (idx < m)
        s = np.bincount(idx[ok], weights=v[ok], minlength=m)[:m]
        c = np.bincount(idx[ok], minlength=m)[:m]
        with np.errstate(invalid="ignore", divide="ignore"):
            prof[i] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), (prof[0] if one else prof)


def annulus_mask(shape, center, r_in, r_out):
    """Return the pixels of an annulus, ``r_in <= r < r_out`` from a center.

    Parameters
    ----------
    shape : tuple of 2 ints
        The image's (ny, nx).
    center : tuple of 2 floats
        The (x, y) center, px.
    r_in, r_out : float
        Inner and outer radius, px.

    Returns
    -------
    mask : ndarray of bool, shape (ny, nx)
        True inside the annulus.
    """
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    r = np.hypot(xx - center[0], yy - center[1])
    return (r >= r_in) & (r < r_out)


def check_against_stitch(img, stitch_path, r_in, r_out, size=SIZE):
    """Compare an annulus image from a cut with the same annulus of a stitched full-frame image.

    Parameters
    ----------
    img : ndarray, shape (size, size)
        The annulus image, the star at its center.
    stitch_path : str
        The stitched image (FITS, shape (N, N), the star at its center, N - size even).
    r_in, r_out : float
        The annulus, px from the star.
    size : int, default SIZE
        Side of the cut, px.

    Returns
    -------
    stats : dict
        ``n`` (pixels compared, finite in both), ``max_abs`` (largest difference), ``rms_diff`` and
        ``rms_img`` (root mean squares of the difference and of the stitched pixels), ``n_nan_mismatch``
        (pixels finite in one image only).
    """
    full = np.asarray(fits.getdata(stitch_path), float)
    lo = (full.shape[0] - size) // 2
    ref = full[lo:lo + size, lo:lo + size]
    c = ((size - 1) / 2.0, (size - 1) / 2.0)
    m = annulus_mask(ref.shape, c, r_in, r_out)
    a, b = np.asarray(img, float)[m], ref[m]
    both = np.isfinite(a) & np.isfinite(b)
    d = a[both] - b[both]
    return {"n": int(both.sum()), "max_abs": float(np.max(np.abs(d))) if d.size else float("nan"),
            "rms_diff": float(np.sqrt(np.mean(d * d))) if d.size else float("nan"),
            "rms_img": float(np.sqrt(np.mean(b[both] ** 2))) if d.size else float("nan"),
            "n_nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum())}
