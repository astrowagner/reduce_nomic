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

With ``--same-frames-as DIR`` (Kevin, 2026-12-11 10:33 MST: "I want the pre-clean to reject the same frames for
each if possible", and the PSF template from the same bins as ours), the pre-clean is not run on pyNOMIC's frames:
DIR is a port reduction of the same night made with ``--set record_frames=true`` (rerun_port_record_frames.sh), and
pyNOMIC's frames are matched to its frames by raw frame number and chop position (``match_frames``). Only the frames
its pre-clean kept are binned, each of its bins from the same frames (``same_frame_tasks``, ``same_frames_chunk``),
and its IDL clean's rejections are taken for the clean products and the PSF template
(``pipeline.write_cube_products(clean_bad=...)``).

Usage: PYTHONPATH=CODE python pynomic_to_port_products.py PYNOMIC_DIR ARCHIVE OUT_NIGHT --settings-night NIGHT
       [--side left] [--workers 8] [--commit HASH] [--set KEY=JSON ...]
       [--same-frames-as DIR [--port-pre NIGHT_SIDE] [--min-matched 0.99]]

Returns
-------
<ARCHIVE>/<OUT_NIGHT>/reduced_py/<OUT_NIGHT>_<side>_* : files
    The products ``pipeline.write_cube_products`` writes for chops A and B (cubes, angles, frame tags, COADDs,
    median PSFs, their IDL-clean versions), and ``<OUT_NIGHT>_<side>_summary.json``: the source, the settings'
    source, frame counts, chunks, the placement offsets, the star center measured in each chunk's median
    (the port's ``geometry.gauss_center``, recorded, not applied), each chop position's summary, the code and its commit, and the SHA-256
    of the pyNOMIC metadata read; with ``--same-frames-as``, ``same_frames``: the record's folder, the matching column
    and its counts, and per chop position the port's frames and kept frames, those matched, up to 50 unmatched, the
    bins, the pyNOMIC frames not in the record and the bins the port's IDL clean rejects.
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


KEYS = ("frame_first", "frame_last", "inum")


def read_frame_record(path):
    """Read one chop position's frame record, as ``pipeline.write_frame_records`` writes it.

    Parameters
    ----------
    path : str
        ``<night>_<side>_frames<n>.csv``.

    Returns
    -------
    rows : list of dict
        Per frame: ``row``, ``chunk``, ``index``, ``frame_first``, ``frame_last``, ``kept`` and ``bin`` (int), and
        ``inum`` (int, None when not a number).
    """
    import csv
    out = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            inum = r["inum"].strip()
            out.append({"row": int(r["row"]), "chunk": int(r["chunk"]), "index": int(r["index"]),
                        "frame_first": int(r["frame_first"]), "frame_last": int(r["frame_last"]),
                        "inum": int(inum) if inum.isdigit() else None, "kept": int(r["kept"]), "bin": int(r["bin"])})
    return out


def match_frames(records, frames, chops):
    """Match the port's frames to pyNOMIC's by raw frame number and chop position, with the key that matches most.

    pyNOMIC names each chop-subtracted frame after one raw frame; the port's record gives the first and last raw
    frame of each coadd and its IDL INUM (the next coadd's first frame). The column that matches the most frames is
    taken.

    Parameters
    ----------
    records : dict of int to list of dict
        Each chop position's frame record (``read_frame_record``), keyed 1 (chop A) and 2 (chop B).
    frames : ndarray of int, shape (n,)
        pyNOMIC's frame numbers, where n is its number of frames.
    chops : ndarray of str, shape (n,)
        pyNOMIC's chop labels, ``CHOP_A`` or ``CHOP_B``.

    Returns
    -------
    key : str
        The record's column used: ``frame_first``, ``frame_last`` or ``inum``.
    where : dict of int to dict of int to int
        For each chop position, the pyNOMIC frame index of each matched record row, keyed by ``row``.
    counts : dict of str to int
        Frames matched by each column, both chop positions together.

    Raises
    ------
    SystemExit
        When a pyNOMIC frame number appears twice in one chop position.
    """
    lookup = {}
    for i, (f, c) in enumerate(zip(np.asarray(frames).tolist(), np.asarray(chops).tolist())):
        if (int(f), c) in lookup:
            raise SystemExit(f"pyNOMIC frame {f} ({c}) appears twice")
        lookup[(int(f), c)] = i
    label = {1: "CHOP_A", 2: "CHOP_B"}
    counts = {k: sum(1 for cn, rows in records.items() for r in rows
                     if r[k] is not None and (r[k], label[cn]) in lookup) for k in KEYS}
    key = max(KEYS, key=lambda k: counts[k])
    where = {}
    for cn, rows in records.items():
        where[cn] = {r["row"]: lookup[(r[key], label[cn])] for r in rows
                     if r[key] is not None and (r[key], label[cn]) in lookup}
    return key, where, counts


def same_frame_tasks(rec, cn, where, meta, st, dy, dx, min_matched=0.99):
    """Group the pyNOMIC frames that match the port's kept frames into the port's bins, one task per port chunk.

    Parameters
    ----------
    rec : list of dict
        The chop position's frame record (``read_frame_record``).
    cn : int
        1 for chop A, 2 for chop B.
    where : dict of int to int
        The pyNOMIC frame index of each matched record row (``match_frames``).
    meta : dict
        ``read_meta``'s pyNOMIC frames.
    st : dict
        Settings.
    dy, dx : int
        Placement offsets (``placement``).
    min_matched : float, default 0.99
        Least fraction of the port's kept frames that must be found among pyNOMIC's.

    Returns
    -------
    tasks : list of tuple
        ``(c, cn, groups, n_in, bad, st, dy, dx)`` per port chunk, for ``same_frames_chunk``: ``groups`` holds each
        bin's ``(bin, files, angles, exptimes, coadds)`` in bin order; ``n_in`` is the port's frame count of the
        chunk and ``bad`` the indices of its frames left out (rejected by the port's pre-clean, or not in pyNOMIC's).
    stats : dict
        ``port_frames``, ``port_kept``, ``matched_kept``, ``unmatched_kept`` (up to 50 of their first raw frame
        numbers) and ``bins``.

    Raises
    ------
    SystemExit
        When the record's bins are not 0..B-1 in chunk order, too few kept frames match, or a bin has none.
    """
    kept = [r for r in rec if r["kept"] == 1]
    order = [r["bin"] for r in sorted(kept, key=lambda r: (r["chunk"], r["index"]))]
    bins = sorted(set(order))
    if bins != list(range(len(bins))) or order != sorted(order):
        raise SystemExit(f"chop {cn}: the record's bins are not 0..{len(bins) - 1} in chunk order")
    matched = [r for r in kept if r["row"] in where]
    if len(matched) < min_matched * len(kept):
        raise SystemExit(f"chop {cn}: only {len(matched)} of the port's {len(kept)} kept frames are among pyNOMIC's "
                         f"(at least {min_matched:.0%} needed)")
    by_bin = {}
    for r in sorted(matched, key=lambda r: (r["chunk"], r["index"])):
        by_bin.setdefault(r["bin"], []).append(r)
    empty = [b for b in bins if b not in by_bin]
    if empty:
        raise SystemExit(f"chop {cn}: {len(empty)} bins have none of pyNOMIC's frames, e.g. {empty[:10]}")
    tasks = []
    for c in sorted({r["chunk"] for r in rec}):
        rows_c = [r for r in rec if r["chunk"] == c]
        groups, used = [], set()
        for b in sorted({r["bin"] for r in rows_c if r["kept"] == 1}):
            idx = [where[r["row"]] for r in by_bin[b]]
            used.update(r["row"] for r in by_bin[b])
            groups.append((b, [meta["files"][i] for i in idx], meta["angles"][idx], meta["exptimes"][idx],
                           meta["coadds"][idx]))
        bad = sorted(r["index"] for r in rows_c if r["row"] not in used)
        tasks.append((c, cn, groups, len(rows_c), bad, st, dy, dx))
    stats = {"port_frames": len(rec), "port_kept": len(kept), "matched_kept": len(matched),
             "unmatched_kept": [r["frame_first"] for r in kept if r["row"] not in where][:50], "bins": len(bins)}
    return tasks, stats


def same_frames_chunk(args):
    """Place one port chunk's matched pyNOMIC frames, peak-scale them and bin them in the port's bins.

    Parameters
    ----------
    args : tuple
        ``same_frame_tasks``' ``(c, cn, groups, n_in, bad, st, dy, dx)``.

    Returns
    -------
    res : dict
        As ``chunk_task`` returns, with ``n_in`` and ``bad`` from the port's record (the pre-clean is not run on
        pyNOMIC's frames, so ``corrs``, ``noises`` and ``peaks`` are empty), one binned frame per group in
        ``binned`` (each the IDL median of its frames after ``pre_peak_scale``, ``binning.prebin`` on that group
        alone), its mean angle and summed exposure, the used frames' COADDs, and ``bins``, the port's bin numbers.
    """
    from reduce_nomic import binning, geometry
    c, cn, groups, n_in, bad, st, dy, dx = args
    r = int(st["radius"])
    files = [f for g in groups for f in g[1]]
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
    if st["pre_peak_scale"] and len(files):
        cube /= np.nanmax(cube, axis=(1, 2))[:, None, None]
    out, ang_b, exp_b, coadds, bins = [], [], [], [], []
    k = 0
    for b, fl, a, e, co in groups:
        m = len(fl)
        fb, ab, eb = binning.prebin(cube, np.asarray(a, float), np.asarray(e, float), dict(st, prebin=m),
                                    index=np.arange(k, k + m))
        out.append(fb[0])
        ang_b.append(float(ab[0]))
        exp_b.append(float(eb[0]))
        coadds.extend(np.asarray(co).tolist())
        bins.append(int(b))
        k += m
    return {"chunk": c, "cn": cn, "n_in": int(n_in), "bad": list(bad), "shifts": [], "center": center,
            "center_idl": None, "center_gauss": center, "center_used": None, "dropped": None, "corrs": [],
            "noises": [], "peaks": [], "thumb": None,
            "binned": np.asarray(out, dtype=np.float32) if out else None, "angles": ang_b, "exptimes": exp_b,
            "coadds": coadds, "bins": bins}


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
    ap.add_argument("--same-frames-as", default=None, metavar="DIR",
                    help="a port reduction of the same night with its frame record (<pre>_frames1.csv, _frames2.csv, "
                         "<pre>_summary.json): bin only the frames its pre-clean kept, in its bins, and take its IDL "
                         "clean, instead of running the pre-clean and the clean on pyNOMIC's frames")
    ap.add_argument("--port-pre", default=None, help="that reduction's <night>_<side> (default <settings night>_<side>)")
    ap.add_argument("--min-matched", type=float, default=0.99,
                    help="least fraction of its kept frames that must be among pyNOMIC's (default 0.99)")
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
    tasks, same, clean = [], None, {1: None, 2: None}
    if a.same_frames_as:
        port_pre = a.port_pre or f"{a.settings_night}_{a.side}"
        records = {cn: read_frame_record(os.path.join(a.same_frames_as, f"{port_pre}_frames{cn}.csv")) for cn in (1, 2)}
        port_summary = json.load(open(os.path.join(a.same_frames_as, f"{port_pre}_summary.json")))
        key, where, counts = match_frames(records, meta["frames"], meta["chops"])
        same = {"same_frames_as": os.path.abspath(a.same_frames_as), "port_pre": port_pre, "match_key": key,
                "match_counts": counts, "cubes": {}}
        for cn in (1, 2):
            t, stats = same_frame_tasks(records[cn], cn, where[cn], meta, st, dy, dx, a.min_matched)
            if int(port_summary["cubes"][str(cn)]["binned"]) != stats["bins"]:
                raise SystemExit(f"chop {cn}: the record has {stats['bins']} bins, its summary "
                                 f"{port_summary['cubes'][str(cn)]['binned']}")
            which = "CHOP_A" if cn == 1 else "CHOP_B"
            stats["pynomic_frames_not_in_record"] = int(np.sum(meta["chops"] == which)) - len(where[cn])
            clean[cn] = list(port_summary["cubes"][str(cn)]["clean_bad"])
            stats["clean_bad_from_port"] = len(clean[cn])
            same["cubes"][cn] = stats
            tasks += t
            print(f"chop {'AB'[cn - 1]}: {stats['matched_kept']} of the port's {stats['port_kept']} kept frames matched "
                  f"by {key} into its {stats['bins']} bins; {stats['pynomic_frames_not_in_record']} pyNOMIC frames "
                  f"not in its record; its IDL clean rejects {len(clean[cn])} bins", flush=True)
        work = same_frames_chunk
    else:
        for cn in (1, 2):
            which = "CHOP_A" if cn == 1 else "CHOP_B"
            for c, (lo, hi) in enumerate(chunks):
                rows = [i for i in range(lo, hi) if meta["chops"][i] == which]
                tasks.append((c, cn, [meta["files"][i] for i in rows], meta["angles"][rows], meta["exptimes"][rows],
                              meta["coadds"][rows], st, dy, dx))
        work = chunk_task
    os.makedirs(out_dir, exist_ok=True)
    results = []
    with get_context("fork").Pool(max(1, a.workers)) as pool:     # forked workers, as the port's pools
        for k, res in enumerate(pool.imap_unordered(work, tasks), 1):
            results.append(res)
            if k % 10 == 0 or k == len(tasks):
                print(f"{time.strftime('%H:%M:%S')} chunks {'binned in the port' + chr(39) + 's bins' if same else 'pre-cleaned and pre-binned'}: {k}/{len(tasks)} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    results.sort(key=lambda r: (r["cn"], r["chunk"]))
    summary = {"night": a.out_night, "night_old": None, "side": a.side, "source": os.path.abspath(a.pynomic_dir),
               "source_kind": "pyNOMIC aligned frames (aligned_cubic/), through the port's steps after centering",
               "settings_source": settings.source, "settings_night": a.settings_night,
               "settings_overrides": {k: v for k, v in over.items() if k != "archive"},
               "code": os.path.dirname(reduce_nomic.__file__), "commit": a.commit, "pynomic_sha256": meta["sha256"],
               "n_frames": n, "frame_shape": list(shape), "placement_dy_dx": [dy, dx], "chunks": len(chunks),
               "frames_first_last": [int(meta["frames"][0]), int(meta["frames"][-1])], "same_frames": same,
               "cubes": {}}
    for cn in (1, 2):
        res = [r for r in results if r["cn"] == cn]
        if same is not None:
            got = [b for r in res for b in r["bins"]]
            if got != list(range(same["cubes"][cn]["bins"])):
                raise SystemExit(f"chop {cn}: the binned frames are not the record's bins in order")
        summary["cubes"][cn] = pipeline.write_cube_products(res, cn, st, out_dir, pre, a.side, clean_bad=clean[cn])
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
