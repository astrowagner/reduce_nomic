#!/usr/bin/env python3
"""Turn pyNOMIC's aligned frames of a night into the port's binned products, with the port's own steps after centering.

Kevin, 2026-12-11 08:08 MST: "His pre-processed pyNOMIC reduction is in /mnt/RAID64TB/NOMIC/Procyon_4_pyNOMIC_test.
I want to run the same KLIP-TPE optimization setup on those frames, and on our reduce_nomic_py version of Procyon_4."
Asked how pyNOMIC's frames should become KLIP-TPE cubes, he chose "Through our steps after centering": pyNOMIC's
calibration, chop subtraction, alignment and centering stand, and everything after centering is the port's code.

pyNOMIC's ``aligned_cubic/aligned_n_<date>_<frame>.fits`` (one chop-subtracted frame per chop pair, star at the array
center) are read in time order with their chop position, parallactic angle, exposure and COADD from
``procyon_NOMIC_chop_correction.npz``. The rows are split into the port's chunks (``frame_limit`` rows, ``_blocks``);
each chunk's frames of one chop position are placed whole, without interpolation, in the port's
(2 radius)² frame with the star at (radius - 0.5, radius - 0.5), and go through ``pipeline.preclean_and_bin``
(pre-clean, peak scaling, pre-binning); the chunks' results of each chop position go through
``pipeline.write_cube_products`` (median PSF, replacement, IDL clean, peak scaling, every product), with the night's
port settings (``load_settings`` of ``--settings-night``). ``klip_tpe_inputs.py`` then reads them as any port night.

The pickled file lists in pyNOMIC's npz files are read with ``pickletools`` (their strings only; nothing is
unpickled or executed). The meaning of the rows of ``chop_correction``'s header array is inferred from their values
and checked against the port's products of the same night: row 1 the parallactic angle (LBT_PARA, degrees), row 2
the Julian date, row 9 the frame time and row 10 the COADD, their product the effective exposure (0.1648 s, as the
port's EFF_EXPT per segment).

Usage: PYTHONPATH=CODE python pynomic_to_port_products.py PYNOMIC_DIR ARCHIVE OUT_NIGHT --settings-night NIGHT
       [--side left] [--workers 8] [--commit HASH] [--set KEY=JSON ...]

Returns
-------
<ARCHIVE>/<OUT_NIGHT>/reduced_py/<OUT_NIGHT>_<side>_* : files
    The products ``pipeline.write_cube_products`` writes for chops A and B (cubes, angles, frame tags, COADDs,
    median PSFs, their IDL-clean versions), and ``<OUT_NIGHT>_<side>_summary.json``: the source, the settings'
    source, frame counts, chunks, the placement offsets, the star center measured in each chunk's median
    (the port's ``geometry.gauss_center``, recorded, not applied), each chop position's summary, the code and its commit, and the SHA-256
    of the pyNOMIC metadata read.
stdout
    Progress and the counts of each chop position.
"""
import argparse
import hashlib
import json
import os
import pickletools
import re
import sys
import time
import zipfile
from multiprocessing import get_context

import numpy as np
from astropy.io import fits

NAME_RE = re.compile(r"^aligned_n_(\d{6})_(\d+)\.fits$")


def pickled_strings(npz_path, member):
    """List the strings of a pickled object array in an npz file without unpickling it.

    Parameters
    ----------
    npz_path : str
        The npz file.
    member : str
        The array's name in it, such as ``arr_0``.

    Returns
    -------
    strings : list of str
        Every string the pickle stream holds, in order, read with ``pickletools.genops``.
    """
    with zipfile.ZipFile(npz_path) as z:
        raw = z.read(member + ".npy")
    i = raw.index(b"\x80")                      # the pickle stream after the npy header
    return [arg for op, arg, _ in pickletools.genops(raw[i:])
            if isinstance(arg, str) and op.name.endswith("UNICODE")]


def frame_numbers(names, prefix):
    """Pull the raw frame number out of each file name with a given prefix.

    Parameters
    ----------
    names : list of str
        Strings from ``pickled_strings``.
    prefix : str
        The file names' prefix before ``n_<date>_<frame>.fits``, such as ``aligned_`` or the empty string.

    Returns
    -------
    numbers : list of int
        The frame numbers of the strings that are such file names, in order.
    """
    pat = re.compile(r"^" + re.escape(prefix) + r"n_\d{6}_(\d+)\.fits$")
    return [int(m.group(1)) for m in (pat.match(s) for s in names) if m]


def sha256_of(path):
    """Hash a file.

    Parameters
    ----------
    path : str
        The file.

    Returns
    -------
    digest : str
        Its SHA-256, hex.
    """
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_meta(pynomic_dir):
    """Read pyNOMIC's aligned-frame list and each frame's chop position, angle, time, exposure and COADD.

    Parameters
    ----------
    pynomic_dir : str
        pyNOMIC's output folder (``aligned_cubic/``, ``procyon_NOMIC_aligned_cubic.npz``,
        ``procyon_NOMIC_chop_correction.npz``).

    Returns
    -------
    meta : dict
        ``files`` (n aligned FITS paths in time order), ``chops`` (``CHOP_A`` / ``CHOP_B``), ``angles`` (degrees),
        ``jd``, ``exptimes`` (seconds, frame time times COADD), ``coadds``, ``frames`` (raw frame numbers), and
        ``sha256`` of the two npz files, where n is the number of frames.

    Raises
    ------
    SystemExit
        When the lists disagree in length or frames, a frame file is missing, the labels are not chop positions,
        or an angle or exposure is not finite.
    """
    al_npz = os.path.join(pynomic_dir, "procyon_NOMIC_aligned_cubic.npz")
    cc_npz = os.path.join(pynomic_dir, "procyon_NOMIC_chop_correction.npz")
    names = [s for s in pickled_strings(al_npz, "arr_0") if NAME_RE.match(s)]
    al = [int(NAME_RE.match(s).group(2)) for s in names]
    cc = frame_numbers(pickled_strings(cc_npz, "arr_0"), "")
    c = np.load(cc_npz, allow_pickle=False)
    labels, head = c["arr_1"], c["arr_2"]
    if not (len(names) == len(cc) == labels.size == head.shape[1]):
        raise SystemExit(f"lengths differ: {len(names)} aligned, {len(cc)} chop-corrected, {labels.size} labels, "
                         f"{head.shape[1]} header columns")
    if al != cc:
        raise SystemExit("the aligned frames and the chop-corrected frames are not the same frames in the same order")
    if not set(labels.tolist()) <= {"CHOP_A", "CHOP_B"}:
        raise SystemExit(f"labels other than CHOP_A and CHOP_B: {sorted(set(labels.tolist()))}")
    angles, jd, ftime, coadd = head[1], head[2], head[9], head[10]
    exptimes = ftime * coadd
    if not (np.all(np.isfinite(angles)) and np.all(np.isfinite(exptimes)) and np.all(exptimes > 0)):
        raise SystemExit("an angle or exposure is not finite or not positive")
    order = np.argsort(jd, kind="stable")
    files = [os.path.join(pynomic_dir, "aligned_cubic", names[i]) for i in order]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"{len(missing)} aligned frames missing, e.g. {missing[0]}")
    return {"files": files, "chops": labels[order], "angles": angles[order], "jd": jd[order],
            "exptimes": exptimes[order], "coadds": coadd[order], "frames": np.asarray(al)[order],
            "sha256": {os.path.basename(al_npz): sha256_of(al_npz), os.path.basename(cc_npz): sha256_of(cc_npz)}}


def placement(shape, radius):
    """Offsets that put a frame's center on the port's star position without interpolation.

    Parameters
    ----------
    shape : tuple of int
        (ny, nx) of pyNOMIC's frames, the star at ((nx - 1) / 2, (ny - 1) / 2).
    radius : int
        The port's ``radius``: its frames are (2 radius)² with the star at (radius - 0.5, radius - 0.5).

    Returns
    -------
    dy, dx : int
        Where the frame's pixel (0, 0) goes in the port's frame.

    Raises
    ------
    SystemExit
        When the frame is larger than the port's or its size differs from it by an odd number of pixels.
    """
    ny, nx = shape
    n = 2 * radius
    if ny > n or nx > n or (n - ny) % 2 or (n - nx) % 2:
        raise SystemExit(f"a {ny} x {nx} frame cannot be centered in {n} x {n} without interpolation")
    return (n - ny) // 2, (n - nx) // 2


def chunk_task(args):
    """Place one chunk's frames of one chop position in the port's frame and pre-clean and pre-bin them.

    Parameters
    ----------
    args : tuple
        ``(c, cn, files, angles, exptimes, coadds, st, dy, dx)``: chunk index, chop position (1 or 2), the frames'
        paths and their angles, exposures and COADDs (that chop position's rows of the chunk), the settings and
        the placement offsets.

    Returns
    -------
    res : dict
        As ``pipeline._chunk_task`` returns: ``chunk``, ``cn``, ``n_in``, ``bad``, ``shifts`` (empty: no
        alignment here), ``center`` and ``center_gauss`` (the star center the port's ``geometry.gauss_center``
        finds in the median of the placed frames' central 128 x 128 pixels, in the port frame's pixels; recorded,
        not applied; None when the fit fails), ``center_idl`` and ``center_used`` (None), ``dropped`` (None),
        the pre-clean's ``corrs``, ``noises`` and ``peaks``, ``thumb`` (None), ``binned``, ``angles``,
        ``exptimes`` and ``coadds``.
    """
    from reduce_nomic import geometry, pipeline
    c, cn, files, angles, exptimes, coadds, st, dy, dx = args
    r = int(st["radius"])
    cube = np.full((len(files), 2 * r, 2 * r), np.nan, dtype=np.float32)
    for j, f in enumerate(files):
        d = fits.getdata(f)
        cube[j, dy:dy + d.shape[0], dx:dx + d.shape[1]] = d
    center = None
    if len(files):
        med = np.nanmedian(cube[:, r - 64:r + 64, r - 64:r + 64], axis=0).astype(np.float64)
        try:                                    # the port's default estimator, measured only
            xc, yc = geometry.gauss_center(med)
            center = [xc + r - 64, yc + r - 64]
        except RuntimeError:
            center = None
    out = pipeline.preclean_and_bin(cube, np.asarray(angles, float), np.asarray(exptimes, float),
                                    np.asarray(coadds), st, cn)
    res = {"chunk": c, "cn": cn, "n_in": out["n_in"], "bad": out["bad"], "shifts": [], "center": center,
           "center_idl": None, "center_gauss": center, "center_used": None, "dropped": None,
           "corrs": out["corrs"], "noises": out["noises"], "peaks": out["peaks"], "thumb": None}
    res.update(binned=out["binned"], angles=out["angles"], exptimes=out["exptimes"], coadds=out["coadds"])
    return res


def main(argv=None):
    """Convert pyNOMIC's aligned frames of one night into port products and write their summary.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pynomic_dir", help="pyNOMIC's output folder, e.g. /mnt/RAID64TB/NOMIC/Procyon_4_pyNOMIC_test")
    ap.add_argument("archive", help="NOMIC archive root, e.g. /mnt/RAID64TB/NOMIC")
    ap.add_argument("out_night", help="folder of the archive that receives reduced_py/, e.g. Procyon_20211220_pyNOMIC")
    ap.add_argument("--settings-night", required=True, help="the night whose port settings apply, e.g. Procyon_20211220")
    ap.add_argument("--side", default="left", help="the aperture, written into the products (default left)")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (default 8)")
    ap.add_argument("--commit", default="unknown", help="the reduce_nomic commit of the code used, for the summary")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a port setting after the night's (repeatable; for tests), e.g. radius=30")
    a = ap.parse_args(argv)
    import reduce_nomic
    from reduce_nomic import pipeline
    from reduce_nomic.config import load_settings
    for fn in ("preclean_and_bin", "write_cube_products", "planned_outputs", "_blocks"):
        if not hasattr(pipeline, fn):
            raise SystemExit(f"{pipeline.__file__} has no {fn}: run with PYTHONPATH set to a checkout that has it")
    t0 = time.time()
    over = {"archive": a.archive}
    for kv in a.set:
        k, _, v = kv.partition("=")
        over[k] = json.loads(v)
    settings = load_settings(a.settings_night, overrides=over)
    st = dict(settings.values)
    st["side"] = a.side
    st["display"] = False
    out_dir = os.path.join(a.archive, a.out_night, "reduced_py")
    pre = f"{a.out_night}_{a.side}"
    present = [f for f in pipeline.planned_outputs(pre) if os.path.exists(os.path.join(out_dir, f))]
    if present:
        raise SystemExit(f"{len(present)} products already exist in {out_dir} (e.g. {present[0]}); nothing written")
    print(f"code {os.path.dirname(reduce_nomic.__file__)} ({a.commit}); settings {settings.source}", flush=True)
    meta = read_meta(a.pynomic_dir)
    n = len(meta["files"])
    shape = fits.getdata(meta["files"][0]).shape
    dy, dx = placement(shape, int(st["radius"]))
    chunks = pipeline._blocks(n, int(st["frame_limit"]))
    print(f"{n} pyNOMIC frames of {shape[0]} x {shape[1]} px, placed at (y {dy}, x {dx}) in "
          f"{2 * int(st['radius'])} x {2 * int(st['radius'])} px; {len(chunks)} chunks of {int(st['frame_limit'])} rows",
          flush=True)
    tasks = []
    for cn in (1, 2):
        which = "CHOP_A" if cn == 1 else "CHOP_B"
        for c, (lo, hi) in enumerate(chunks):
            rows = [i for i in range(lo, hi) if meta["chops"][i] == which]
            tasks.append((c, cn, [meta["files"][i] for i in rows], meta["angles"][rows], meta["exptimes"][rows],
                          meta["coadds"][rows], st, dy, dx))
    os.makedirs(out_dir, exist_ok=True)
    results = []
    with get_context("fork").Pool(max(1, a.workers)) as pool:     # forked workers, as the port's pools
        for k, res in enumerate(pool.imap_unordered(chunk_task, tasks), 1):
            results.append(res)
            if k % 10 == 0 or k == len(tasks):
                print(f"{time.strftime('%H:%M:%S')} chunks pre-cleaned and pre-binned: {k}/{len(tasks)} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    results.sort(key=lambda r: (r["cn"], r["chunk"]))
    summary = {"night": a.out_night, "night_old": None, "side": a.side, "source": os.path.abspath(a.pynomic_dir),
               "source_kind": "pyNOMIC aligned frames (aligned_cubic/), through the port's steps after centering",
               "settings_source": settings.source, "settings_night": a.settings_night,
               "settings_overrides": {k: v for k, v in over.items() if k != "archive"},
               "code": os.path.dirname(reduce_nomic.__file__), "commit": a.commit, "pynomic_sha256": meta["sha256"],
               "n_frames": n, "frame_shape": list(shape), "placement_dy_dx": [dy, dx], "chunks": len(chunks),
               "frames_first_last": [int(meta["frames"][0]), int(meta["frames"][-1])], "cubes": {}}
    for cn in (1, 2):
        res = [r for r in results if r["cn"] == cn]
        summary["cubes"][cn] = pipeline.write_cube_products(res, cn, st, out_dir, pre, a.side)
        v = summary["cubes"][cn]
        print(f"chop {'AB'[cn - 1]}: {v['frames_in']} frames in, {v['pre_clean_bad']} pre-clean rejected, "
              f"{v['binned']} binned (the IDL clean keeps {v['final']})", flush=True)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, f"{pre}_summary.json"), "x") as fh:
        json.dump(summary, fh, indent=1)
    print(f"done in {summary['elapsed_s']} s: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
