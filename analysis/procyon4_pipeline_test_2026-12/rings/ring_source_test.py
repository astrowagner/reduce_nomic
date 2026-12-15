"""Test where the rings of the pyNOMIC reductions come from, annulus by annulus, with klip-tpe's reducer.

The swap test's reductions of pyNOMIC's frames show rings: azimuthal-mean residuals of up to about
1e-5 of the stellar peak, which the IDL port's frames show about ten times weaker.  This script
reduces annuli 1 to 4 of both frame sets with both runs' final configurations, as the swap test did
(``ring_tools``), and again with ``temp_mean`` on, which subtracts the references' mean frame before the
KL modes are formed and projected, where the runs formed the modes from the frames as they are.  For
each chop it also records what KLIP took and returned: the prepared frames' static pattern (their mean
over bins) and its azimuthal-mean part, their bin-to-bin noise, and the share of the static
azimuthal-mean part left in the residuals.  In annulus 3 it also moves the IDL port's static pattern
without its azimuthal mean, mostly the negative beam about 130 to 150 px from the star, from the IDL
port's frames to pyNOMIC's.

Usage
-----
python3 ring_source_test.py INPUT_DIR RUN_IDL RUN_PYN STITCH_DIR OUT_DIR [ANNULI]

Parameters
----------
INPUT_DIR : str
    Folder of ``cut_inputs.py``'s outputs: ``idl_A``, ``idl_B``, ``pyn_A`` and ``pyn_B`` cuts of 430 px with
    the full frames' tags.
RUN_IDL, RUN_PYN : str
    Folders holding the IDL-port run's and the pyNOMIC run's ``run_setup.json`` and
    ``final_results.json``.
STITCH_DIR : str
    The swap test's ``rereductions`` folder, whose ``<frames>_frames__<winners>_winners/klip_stitched.fits``
    the as-run reductions are checked against.
OUT_DIR : str
    New folder for the outputs; it must not exist.
ANNULI : str, default "1,2,3,4"
    Annuli to reduce, counted from 1, comma-separated.

Returns
-------
None
    Writes in ``OUT_DIR``: ``images/<frames>_frames__<winners>_winners__a<k>__<variant>.fits`` (each
    reduction's combined image, float32, 430 x 430 px, the star at (214.5, 214.5)); ``profiles.txt``
    (the azimuthal mean of each image about the star, in 1 px rings, over each annulus);
    ``summary.txt`` (each reduction's ring rms, its check against the swap stitch, and the chops'
    static-pattern and noise measures); ``command.txt``; and prints the summary.
"""
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

import ring_tools as rt

#: Variants of every reduction: the run's request, and with the references' mean frame subtracted.
VARIANTS = {"as_run": None, "temp_mean": {"temp_mean": True}}
#: The 1 px rings kept off each zone edge when the ring rms is measured, px.
EDGE_KEEP = 1.0


def static_parts(cube):
    """Return a cube's mean frame and that frame's azimuthal mean about the star.

    Parameters
    ----------
    cube : ndarray, shape (n, ny, nx)
        The frames, the star at ((nx-1)/2, (ny-1)/2).

    Returns
    -------
    mean : ndarray, shape (ny, nx)
        The mean over frames of the finite pixels.
    ring : ndarray, shape (ny, nx)
        The mean frame's azimuthal mean in 1 px rings about the star, interpolated linearly in radius.
    """
    mean = np.nanmean(cube, axis=0).astype(np.float64)
    c = ((cube.shape[2] - 1) / 2.0, (cube.shape[1] - 1) / 2.0)
    rr, p = rt.radial_profile(mean, c, 0.71 * max(cube.shape[1:]))
    yy, xx = np.mgrid[0:cube.shape[1], 0:cube.shape[2]]
    ok = np.isfinite(p)
    ring = np.interp(np.hypot(xx - c[0], yy - c[1]), rr[ok], p[ok])
    return mean, ring


def shifted_static(datasets, source, sign):
    """Return datasets whose frames gain a signed copy of another frame set's static pattern without its ring part.

    Parameters
    ----------
    datasets : dict of str to Dataset
        The frames to edit, keyed by partition.
    source : dict of str to Dataset
        The frames whose static pattern moves, keyed by partition.
    sign : float
        Factor of the pattern, +1 to add it and -1 to take it out.

    Returns
    -------
    edited : dict of str to Dataset
        The edited frames, with the same angles, PSF templates and tags.
    """
    from klip_tpe.instruments.generic import load_cube
    out = {}
    for pid, d0 in datasets.items():
        mean, ring = static_parts(source[pid].cube)
        cube = (d0.cube + np.float32(sign) * (mean - ring).astype(np.float32)[None]).astype(np.float32)
        out[pid] = load_cube(cube, d0.angles, d0.meta["psf"], name=pid,
                             tags={k: np.asarray(v).copy() for k, v in (d0.tags or {}).items()} or None)
    return out


def chop_measures(cap):
    """Measure a chop's prepared frames and residuals in its KLIP zone.

    Parameters
    ----------
    cap : dict
        One chop's capture (``ring_tools.install_capture``).

    Returns
    -------
    measures : dict
        ``bins`` (the number of binned frames); ``static``, ``static_ring`` and ``noise`` (rms in the
        zone of the frames' mean over bins, of that mean's azimuthal-mean part and of the bin-to-bin
        standard deviation, in units of the stellar peak); ``ratio`` (noise squared over the number of
        bins times the static rms squared); and ``left`` (the share of the static azimuthal-mean part
        that the residuals' mean over targets keeps, fit from 2 px inside the inner edge to the middle
        of the zone).
    """
    b, (r_in, r_out, zc) = np.asarray(cap["bcube"], float), cap["zone"]
    yy, xx = np.mgrid[0:b.shape[1], 0:b.shape[2]]
    r = np.hypot(xx - zc[0], yy - zc[1])
    m = (r >= r_in) & (r < r_out)
    S = np.nanmean(b, 0)
    sig = np.nanstd(b, 0, ddof=1)
    rr, pS = rt.radial_profile(S, zc, r_out + 2.0)
    _, pR = rt.radial_profile(np.nanmean(np.asarray(cap["res"], float), 0), zc, r_out + 2.0)
    ring = np.interp(r, rr[np.isfinite(pS)], pS[np.isfinite(pS)])
    sel = (rr > r_in + 2.0) & (rr < 0.5 * (r_in + r_out)) & np.isfinite(pS) & np.isfinite(pR)
    def rms(img):
        """Return the rms of an image's finite pixels in the zone."""
        return float(np.sqrt(np.nanmean(img[m] ** 2)))

    out = {"bins": int(b.shape[0]), "static": rms(S), "static_ring": rms(ring), "noise": rms(sig)}
    out["ratio"] = out["noise"] ** 2 / (out["bins"] * out["static"] ** 2)
    out["left"] = float(np.sum(pR[sel] * pS[sel]) / np.sum(pS[sel] ** 2)) if sel.any() else float("nan")
    return out


def main(argv):
    """Run the reductions and write the outputs; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    if len(argv) not in (5, 6):
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl, run_pyn, stitch_dir, out = argv[:5]
    annuli = [int(a) for a in (argv[5] if len(argv) > 5 else "1,2,3,4").split(",")]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(os.path.join(out, "images"))
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write("python3 ring_source_test.py " + " ".join(argv) + "\n")
    setups = {"idl": rt.load_run(run_idl), "pyn": rt.load_run(run_pyn)}
    frames = {f: rt.load_frame_set(in_dir, f) for f in ("idl", "pyn")}
    cases = [(f, w, f, None) for f in ("idl", "pyn") for w in ("idl", "pyn")]
    if 3 in annuli:
        frames["pyn+idl_static"] = shifted_static(frames["pyn"], frames["idl"], +1.0)
        frames["idl-own_static"] = shifted_static(frames["idl"], frames["idl"], -1.0)
        cases += [("pyn+idl_static", "idl", "pyn+idl_static", [3]), ("idl-own_static", "idl", "idl-own_static", [3])]
    c = ((rt.SIZE - 1) / 2.0, (rt.SIZE - 1) / 2.0)
    edges = setups["idl"][0]["config"]["ann_edges"]
    prof_lines, sum_lines = [], []
    sum_lines.append("frames          winners  ann  variant     ring_rms    check_max   check_rms    img_rms   chop  bins   static   s_ring    noise   ratio    left")
    for fname, w, label, only in cases:
        red = rt.make_run_reducer(frames[fname], setups[w][0])
        rt.install_capture(red)
        for ia1 in annuli:
            if only is not None and ia1 not in only:
                continue
            ia = ia1 - 1
            r_in, r_out = float(edges[ia]), float(edges[ia + 1])
            for vname, mods in VARIANTS.items():
                tag = f"{label}__{w}__a{ia1}__{vname}"
                cfg = rt.request_config(rt.final_config(setups[w][1], ia), setups[w][0], ia, mods)
                t0 = time.time()
                ev = red.reduce_config(cfg, None, False, tag)
                img = np.asarray(ev.image, np.float32)
                dt = time.time() - t0
                safe = label.replace("+", "_plus_").replace("-", "_minus_")
                hdr = fits.Header()
                hdr["FRAMES"], hdr["WINNERS"], hdr["ANNULUS"], hdr["VARIANT"] = label, w, ia1, vname
                fits.writeto(os.path.join(out, "images", f"{safe}_frames__{w}_winners__a{ia1}__{vname}.fits"), img, hdr)
                rr, p = rt.radial_profile(img, c, r_out + 1.0)
                sel = (rr >= r_in - 1.0) & (rr <= r_out + 1.0)
                prof_lines.append(f"{label} {w} a{ia1} {vname} r " + " ".join(f"{v:.1f}" for v in rr[sel]))
                prof_lines.append(f"{label} {w} a{ia1} {vname} mean " + " ".join(f"{v:.4e}" for v in p[sel]))
                core = (rr > r_in + EDGE_KEEP) & (rr < r_out - EDGE_KEEP)
                ring_rms = float(np.sqrt(np.nanmean(p[core] ** 2)))
                chk = ("", "", "")
                if vname == "as_run" and label in rt.FRAME_SETS:
                    st = rt.check_against_stitch(img, os.path.join(
                        stitch_dir, f"{rt.SWAP_NAMES[label]}_frames__{rt.SWAP_NAMES[w]}_winners", "klip_stitched.fits"),
                        r_in + 1.0, r_out - 1.0)
                    chk = (f"{st['max_abs']:.2e}", f"{st['rms_diff']:.2e}", f"{st['rms_img']:.2e}")
                for pid in rt.PARTS:
                    key = (f"{tag}_{pid}", pid)
                    if key not in rt.CAPTURE or "bcube" not in rt.CAPTURE[key]:
                        continue
                    mm = chop_measures(rt.CAPTURE[key])
                    sum_lines.append(f"{label:15s} {w:7s} {ia1:4d}  {vname:9s} {ring_rms:10.3e} {chk[0]:>11s} {chk[1]:>11s} {chk[2]:>10s}  "
                                     f"{pid[-1]:>4s} {mm['bins']:5d} {mm['static']:8.2e} {mm['static_ring']:8.2e} "
                                     f"{mm['noise']:8.2e} {mm['ratio']:7.4f} {mm['left']:7.3f}")
                    del rt.CAPTURE[key]["bcube"], rt.CAPTURE[key]["res"]
                print(sum_lines[-1] + f"   ({dt:.1f} s)", flush=True)
    with open(os.path.join(out, "profiles.txt"), "w") as f:
        f.write("# azimuthal mean of each combined image about the star, 1 px rings, units of the stellar peak\n")
        f.write("\n".join(prof_lines) + "\n")
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("# ring_rms: rms over the annulus (1 px off each edge) of the image's azimuthal mean, units of the stellar peak\n"
                "# check_max, check_rms, img_rms: as-run image against the swap stitch over the same pixels: largest and rms\n"
                "#   difference, and the stitch's rms\n"
                "# per chop: bins; static, s_ring, noise: rms in the KLIP zone of the prepared frames' mean over bins, of its\n"
                "#   azimuthal-mean part and of their bin-to-bin standard deviation; ratio = noise^2 / (bins static^2);\n"
                "#   left = share of the static azimuthal-mean part kept by the residuals' mean (inner half of the zone)\n")
        f.write("\n".join(sum_lines) + "\n")
    print(json.dumps({"out": out, "reductions": len(prof_lines) // 2}))


if __name__ == "__main__":
    main(sys.argv[1:])
