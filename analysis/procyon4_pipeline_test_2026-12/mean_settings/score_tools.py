"""Measure injected sources as the Procyon_4 swap test's verify measured them, on 430 px cuts in the cloud.

The swap test (``swap_grid/run_swap_grid.sh``) re-reduced each run's final configurations on both frame
sets with 28 injected sources and wrote two verify reports per re-reduction: ``stitched_verify_report.txt``
(each source's S/N on the stitched image) and ``tile_verify_report.txt`` (on the stitch with the tile of the
annulus that holds the source put in).  These functions rebuild that measure with klip-tpe's own code:
the run's metric (``mawet_peak``, from ``klip_tpe.instruments.generic.default_config`` with the settings in
``run_setup.json``), its ring rules (``klip_tpe.metrics.ring_rules`` with the verify reading each source at
its given position), the run's coverage mask, and ``klip_tpe.verify.verify_injections`` for Path A.

Notes
-----
The cuts are 430 px on a side, centered on the star, so the rings of annuli 1 to 4 (out to 195.5 px) lie
inside them, and so does every pixel the coverage of those rings depends on, since a frame's turn keeps
each pixel's distance from the star.  Sources of annuli 5 and 6 lie at the cuts' edge or beyond, and
are only kept out of the other sources' rings.
"""
import re

import numpy as np
from astropy.io import fits

#: A source's line in a verify report: rho, PA, contrast and the combined (Path A) S/N.
_ROW = re.compile(r'rho=\s*([0-9.]+)"\s+PA=\s*([0-9.]+)\s+c=\s*([0-9.Ee+-]+)\s*\|\s*S/N=\s*([-0-9.naNinf]+)')


def read_grid(path):
    """Read the swap test's sources.

    Parameters
    ----------
    path : str
        ``grid.txt``: one ``rho_arcsec PA_deg contrast`` per line, ``#`` comments.

    Returns
    -------
    sources : list of tuple of 3 floats
        ``(rho_arcsec, pa_deg, contrast)`` in the file's order.
    """
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.split("#", 1)[0].split()
            if len(ln) >= 3:
                out.append((float(ln[0]), float(ln[1]), float(ln[2])))
    return out


def read_report_snr(path):
    """Read each source's combined S/N from a verify report.

    Parameters
    ----------
    path : str
        ``stitched_verify_report.txt`` or ``tile_verify_report.txt``.

    Returns
    -------
    snr : dict of tuple to float
        The S/N by ``(round(rho, 3), round(pa, 1))``.
    """
    out = {}
    with open(path) as f:
        for ln in f:
            m = _ROW.search(ln)
            if m:
                out[(round(float(m.group(1)), 3), round(float(m.group(2)), 1))] = float(m.group(4))
    return out


def key(src):
    """Return a source's key in ``read_report_snr``'s dict.

    Parameters
    ----------
    src : tuple of floats
        ``(rho_arcsec, pa_deg, ...)``.

    Returns
    -------
    key : tuple of 2 floats
        ``(round(rho, 3), round(pa, 1))``.
    """
    return (round(float(src[0]), 3), round(float(src[1]), 1))


def build_scorer(reducer, setup):
    """Build the run's metric on a reducer, with the verify's ring rules and the run's coverage mask.

    Parameters
    ----------
    reducer : klip_tpe.reducer.PartitionedReducer
        The reducer on the cuts (``rings/ring_tools.make_run_reducer``).
    setup : dict
        The run's ``run_setup.json``, whose ``objective.metric`` and ``config.min_coverage`` are read.

    Returns
    -------
    scorer : dict
        ``fwhm`` (px), ``pxscale`` (arcsec per px), ``rules`` (the ring rules, ``position`` "given"),
        ``excl_fwhm``, ``angle_convention``, ``metric`` (the metric object) and ``coverage`` (the coverage
        map, shape of the reducer's image).
    """
    from klip_tpe.instruments.generic import default_config
    from klip_tpe.metrics import ring_rules
    mm = setup["objective"]["metric"]
    if str(mm["name"]) != "mawet_peak" or mm.get("mf_fwhm") is not None or not mm.get("measured_kernel", False):
        raise ValueError(f"build_scorer covers mawet_peak with the measured kernel only, not {mm}")
    kw = {k: mm[k] for k in ("search_px", "excl_fwhm", "declip_nsig", "band_fwhm", "min_ring", "penalty",
                             "inner_fwhm", "flatten")}
    objective, _ = default_config(reducer, clean_subtract=bool(setup["objective"]["clean_subtract"]),
                                  known=list(mm.get("known") or []), metric="mawet_peak",
                                  declip_isolated=bool(mm["declip_isolated"]), **kw)
    m = objective.metric
    cov = np.asarray(reducer.coverage_map(threads=2), np.float32)
    thr = float(setup["config"].get("min_coverage", 0.5) or 0.0)
    low = (cov <= 0.0) if thr <= 0.0 else (cov < thr)
    m.coverage_mask = low.copy()
    m.pixel_mask = low.copy()
    rules = ring_rules(m)
    rules["position"] = str(setup["config"].get("verify_position", "peak") or "peak").lower()
    return {"fwhm": float(reducer.fwhm), "pxscale": float(reducer.pxscale), "rules": rules,
            "excl_fwhm": float(mm["excl_fwhm"]), "angle_convention": str(getattr(reducer, "angle_convention", "pa")),
            "metric": m, "coverage": cov}


def path_a_rows(img, measure, others, scorer):
    """Return the verify's rows for sources on an image, each source's ring without the other sources.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The injected image, the star at ``((nx-1)/2, (ny-1)/2)``.
    measure : sequence of tuple of 3 floats
        The sources to measure, ``(rho_arcsec, pa_deg, contrast)``.
    others : sequence of tuple of floats
        The image's other sources, ``(rho_arcsec, pa_deg, ...)``, kept out of the rings.
    scorer : dict
        ``build_scorer``'s output.

    Returns
    -------
    rows : list of dict
        ``klip_tpe.verify.verify_injections``'s rows, one per measured source in the order of
        ``measure``, with ``snr`` (Path A) and ``peak`` (the matched-filtered image at the source).
    """
    from klip_tpe.verify import verify_injections
    a = np.asarray(img, float)
    rows, _ = verify_injections(a[None], [tuple(float(v) for v in s) for s in measure], scorer["fwhm"],
                                scorer["pxscale"], known=[(float(s[0]), float(s[1])) for s in others],
                                drift_px=None, excl_fwhm=scorer["excl_fwhm"],
                                angle_convention=scorer["angle_convention"], combined=a, clean=None,
                                sidelobes=None, rules=scorer["rules"])
    return rows


def path_a_snr(img, measure, others, scorer):
    """Return the Path-A S/N of sources on an image, each source's ring without the other sources.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The injected image, the star at ``((nx-1)/2, (ny-1)/2)``.
    measure : sequence of tuple of 3 floats
        The sources to measure, ``(rho_arcsec, pa_deg, contrast)``.
    others : sequence of tuple of floats
        The image's other sources, ``(rho_arcsec, pa_deg, ...)``, kept out of the rings.
    scorer : dict
        ``build_scorer``'s output.

    Returns
    -------
    snr : list of float
        Each measured source's S/N, in the order of ``measure``.
    """
    return [float(r["snr"]) for r in path_a_rows(img, measure, others, scorer)]


def tile_put_in(stitch, tile_img, edges, j):
    """Put an annulus' own pixels into a stitched image on its tile, as the per-tile verify does.

    Parameters
    ----------
    stitch : ndarray, shape (ny, nx)
        The stitched image (a cut of it, centered on the star).
    tile_img : ndarray, shape (ny, nx)
        The annulus' image on the same pixels.
    edges : sequence of float
        The run's annulus edges, px.
    j : int
        The annulus, counted from 0.

    Returns
    -------
    img : ndarray, shape (ny, nx)
        The stitch with the annulus' pixels on its tile (``klip_tpe.stitch.put_tile_in``).
    """
    from klip_tpe.stitch import put_tile_in, tile_index
    tiles = [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]
    idx = tile_index(np.shape(stitch), tiles)
    return put_tile_in(np.asarray(stitch, float), np.asarray(tile_img, float), idx == j)


def cut_center(path, size):
    """Read the central size x size pixels of a FITS image.

    Parameters
    ----------
    path : str
        The image, shape (N, N) with N - size even.
    size : int
        Side of the cut, px.

    Returns
    -------
    cut : ndarray, shape (size, size)
        The cut, float64.
    """
    full = np.asarray(fits.getdata(path), float)
    lo = (full.shape[0] - size) // 2
    if (full.shape[0] - size) % 2:
        raise ValueError(f"{path}: {full.shape[0]} - {size} is odd")
    return full[lo:lo + size, lo:lo + size]
