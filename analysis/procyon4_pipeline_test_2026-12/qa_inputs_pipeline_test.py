#!/usr/bin/env python3
"""Check a KLIP-TPE input set of the Procyon_4 pipeline test before its run starts.

Kevin, 2026-12-11: the same KLIP-TPE set-up on Vivek's pyNOMIC frames of Procyon_4 and on the port's, both runs to
start by themselves once the 5 + 6 run is done (start_pipeline_test.sh). Nobody looks at an input set between its
build and its run, so this looks at it first, and the run starts only when every gate passes.

Gates (a failure stops the run):
  * the manifest's set-up is the 5 + 6 one (half 330, NaN kept, minimum coverage 0.4, annulus 1 at contrast 5e-4,
    bin, filter, angsep and anglemax linked) with partitions left_A and left_B;
  * each partition's cube is (n, 660, 660) with n within ``--frames`` (300 to 450; the port's Procyon_4 has 388), as
    many angles, finite and in time order (no step below -0.05 deg), a field rotation within ``--rotation`` (75 to
    90 deg; Procyon_4 turns 81.5), every pixel within 100 px of the star finite in every frame, and the star within
    ``--center-tol`` of the cut's center (329.5, 329.5) in the median frame;
  * each PSF template is finite with its peak within ``--center-tol`` of its center;
  * with ``--compare``, the other set has the same partitions and each partition's first and last angles agree
    within 1 deg (both sets hold the same night's frames).
The rest is reported only: NaN fractions, PSF peaks and FWHMs, the centers' offsets, and with ``--compare`` the
ratios of frames and FWHMs.

Usage: python qa_inputs_pipeline_test.py SET_DIR [--compare OTHER_SET_DIR] [--archive ARCHIVE]
       [--command-archive PATH] [--center-tol 1.5] [--frames 300 450] [--rotation 75 90] [--out PREFIX]

SET_DIR is an input set, <ARCHIVE>/<FOLDER>/klip_tpe/inputs_<TAG>/ (tools/klip_tpe_inputs.py).

Returns
-------
<PREFIX>_<YYYYmmdd_HHMMSS>.txt and .json : file
    The report, and every number and gate in it [--out]; ``_2``, ``_3`` and so on follow the time when an earlier
    report has the name.
stdout
    The report.
exit status
    0 when every gate passes, 1 when one fails, 2 on a usage error.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

EXPECT = {"half": 330, "keep_nan": True, "min_coverage": 0.4, "use_contrast": [5e-4]}
LINK = ["bin", "filter", "angsep", "anglemax"]
PARTS = ["left_A", "left_B"]


def gauss_fit(img, half=20):
    """Fit a circular Gaussian plus constant to the core of an image.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN pixels left out of the fit.
    half : int, default 20
        Half size of the fitted box around the maximum of the 5-pixel boxcar-smoothed image, pixels; it holds the
        core of a 15-18 px FWHM NOMIC PSF.

    Returns
    -------
    fit : dict
        ``x`` and ``y`` (center, pixels, pixel centers at integers), ``fwhm`` (pixels), ``amp`` and ``offset``, or
        ``error`` (str) when the fit fails.
    """
    from scipy.ndimage import uniform_filter
    from scipy.optimize import curve_fit
    a = np.asarray(img, dtype=np.float64)
    s = uniform_filter(np.nan_to_num(a, nan=0.0), 5)
    iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)
    y0, y1 = max(iy - half, 0), min(iy + half + 1, a.shape[0])
    x0, x1 = max(ix - half, 0), min(ix + half + 1, a.shape[1])
    sub = a[y0:y1, x0:x1]
    ok = np.isfinite(sub)
    if ok.sum() < 20:
        return {"error": "too few finite pixels"}
    gy, gx = np.mgrid[y0:y1, x0:x1]

    def model(xy, amp, xc, yc, sig, off):
        """Circular Gaussian plus constant at the points xy = (x, y)."""
        return amp * np.exp(-((xy[0] - xc) ** 2 + (xy[1] - yc) ** 2) / (2.0 * sig ** 2)) + off

    vals = sub[ok]
    base = float(np.median(vals))
    try:
        p, _ = curve_fit(model, (gx[ok], gy[ok]), vals, p0=(float(vals.max()) - base, ix, iy, 7.0, base),
                         maxfev=20000)
    except (RuntimeError, ValueError) as err:
        return {"error": f"fit failed: {err}"}
    if not np.all(np.isfinite(p)):
        return {"error": "fit not finite"}
    return {"x": float(p[1]), "y": float(p[2]), "fwhm": float(2.3548 * abs(p[3])), "amp": float(p[0]),
            "offset": float(p[4])}


def local_path(p, archive, command_archive):
    """Map a path the manifest gives, as KLIP-TPE will see it, to where this runs.

    Parameters
    ----------
    p : str
        The manifest's path.
    archive : str or None
        The archive root here.
    command_archive : str or None
        The same root in the manifest's paths.

    Returns
    -------
    path : str
        The path here.
    """
    if archive and command_archive and p.startswith(command_archive.rstrip("/") + "/"):
        return os.path.join(archive, p[len(command_archive.rstrip("/")) + 1:])
    return p


def check_partition(q, archive, command_archive, tol, frames=(300, 450), rotation=(75.0, 90.0)):
    """Measure one partition's cube, angles and PSF template and judge its gates.

    Parameters
    ----------
    q : dict
        The partition's manifest entry (``name``, ``cube``, ``angles``, ``psf``, ``frames``).
    archive, command_archive : str or None
        Path mapping (``local_path``).
    tol : float
        Largest offset of the star from the cut's center, and of the PSF template's peak from its center, pixels.
    frames : tuple of int, default (300, 450)
        Fewest and most frames the cube may hold.
    rotation : tuple of float, default (75.0, 90.0)
        Least and most field rotation, last angle less first, degrees.

    Returns
    -------
    res : dict
        ``name``, ``frames``, ``angle_first``, ``angle_last``, ``rotation_deg``, ``worst_step_deg``,
        ``nan_fraction``, ``center`` (the median frame's Gaussian fit), ``center_offset_px``, ``psf`` (the
        template's fit, its ``peak`` and ``shape``), ``psf_offset_px``, and ``gates``: each gate's name and
        whether it passed.
    """
    g = {}
    res = {"name": q["name"], "gates": g}
    with fits.open(local_path(q["cube"], archive, command_archive), memmap=True) as h:
        d = h[0].data
        n, ny, nx = d.shape if d.ndim == 3 else (0, 0, 0)
        g["cube shape (n, 660, 660)"] = bool(d.ndim == 3 and ny == 660 and nx == 660)
        g["frames as the manifest says"] = bool(n == int(q["frames"]))
        g[f"{frames[0]} <= frames <= {frames[1]}"] = bool(frames[0] <= n <= frames[1])
        res["frames"] = int(n)
        if not g["cube shape (n, 660, 660)"]:
            return res
        c = 329.5
        yy, xx = np.mgrid[0:200, 0:200]
        inner = np.hypot(xx - 99.5, yy - 99.5) <= 100.0      # within 100 px of (329.5, 329.5)
        bad_frames, nan_count = 0, 0
        for lo in range(0, n, 50):
            block = np.asarray(d[lo:lo + 50], dtype=np.float32)
            nan_count += int(np.isnan(block).sum())
            core = block[:, 230:430, 230:430]
            bad_frames += int((~np.isfinite(core[:, inner])).any(axis=1).sum())
        res["nan_fraction"] = nan_count / float(n * ny * nx)
        res["frames_with_nan_within_100px"] = bad_frames
        g["no NaN within 100 px of the star"] = bool(bad_frames == 0)
        med = np.nanmedian(np.asarray(d[:, 266:394, 266:394], dtype=np.float32), axis=0)
    fit = gauss_fit(med)
    if "error" not in fit:
        fit["x"] += 266.0
        fit["y"] += 266.0
        res["center_offset_px"] = float(np.hypot(fit["x"] - c, fit["y"] - c))
    res["center"] = fit
    g[f"star within {tol} px of (329.5, 329.5)"] = bool("error" not in fit and res["center_offset_px"] <= tol)
    ang = np.asarray(fits.getdata(local_path(q["angles"], archive, command_archive)), dtype=np.float64).ravel()
    g["one finite angle per frame"] = bool(ang.size == n and np.all(np.isfinite(ang)))
    if ang.size >= 2 and np.all(np.isfinite(ang)):
        steps = np.diff(ang)
        res.update(angle_first=float(ang[0]), angle_last=float(ang[-1]), rotation_deg=float(ang[-1] - ang[0]),
                   worst_step_deg=float(steps.min()))
        g["angles in time order (no step below -0.05 deg)"] = bool(steps.min() > -0.05)
        g[f"field rotation {rotation[0]:g}-{rotation[1]:g} deg"] = bool(rotation[0] <= res["rotation_deg"] <= rotation[1])
    psf = np.asarray(fits.getdata(local_path(q["psf"], archive, command_archive)), dtype=np.float64)
    pf = gauss_fit(psf)
    pf.update(peak=float(np.nanmax(psf)), shape=list(psf.shape))
    res["psf"] = pf
    g["PSF template finite"] = bool(psf.ndim == 2 and np.all(np.isfinite(psf)))
    if "error" not in pf:
        res["psf_offset_px"] = float(np.hypot(pf["x"] - (psf.shape[1] - 1) / 2.0, pf["y"] - (psf.shape[0] - 1) / 2.0))
    g[f"PSF peak within {tol} px of its center"] = bool("error" not in pf and res["psf_offset_px"] <= tol)
    return res


def main(argv=None):
    """Check an input set, and another to compare with, and write the report.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line without the program's name, None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every gate passes, 1 when one fails.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("set_dir", help="the input set, <ARCHIVE>/<FOLDER>/klip_tpe/inputs_<TAG>")
    ap.add_argument("--compare", default=None, help="another input set of the same night, to compare with")
    ap.add_argument("--archive", default=None, help="the archive root here, when the manifests' paths differ")
    ap.add_argument("--command-archive", default=None, help="the archive root in the manifests' paths")
    ap.add_argument("--center-tol", type=float, default=1.5, help="pixels (default 1.5)")
    ap.add_argument("--frames", type=int, nargs=2, default=[300, 450], metavar=("LO", "HI"),
                    help="fewest and most frames a partition may hold (default 300 450)")
    ap.add_argument("--rotation", type=float, nargs=2, default=[75.0, 90.0], metavar=("LO", "HI"),
                    help="least and most field rotation, degrees (default 75 90)")
    ap.add_argument("--out", default=None, help="prefix of the report files, made unique with the time")
    a = ap.parse_args(argv)
    sets = {"set": a.set_dir}
    if a.compare:
        sets["compare"] = a.compare
    report = {"t": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "sets": {}, "gates": {}}
    lines = [f"Input set check, {report['t']}"]
    for key, sd in sets.items():
        man = json.load(open(os.path.join(sd, "manifest.json")))
        r = {"dir": os.path.abspath(sd), "night": man.get("night"), "tag": man.get("tag"), "partitions": {}}
        g = {}
        for k, v in EXPECT.items():
            g[f"manifest {k} = {v}"] = bool(man.get(k) == v)
        g[f"manifest link {' '.join(LINK)}"] = bool(sorted((man.get("link") or {}).get("bases") or []) == sorted(LINK))
        names = [q["name"] for q in man.get("partitions", [])]
        g["partitions left_A and left_B"] = bool(names == PARTS)
        lines.append(f"\n{key}: {r['dir']} (night {r['night']}, tag {r['tag']})")
        for q in man.get("partitions", []):
            pr = check_partition(q, a.archive, a.command_archive, a.center_tol, tuple(a.frames), tuple(a.rotation))
            r["partitions"][q["name"]] = pr
            for gk, ok in pr["gates"].items():
                g[f"{q['name']}: {gk}"] = ok
            ctr, psf = pr.get("center", {}), pr.get("psf", {})
            lines.append(
                f"  {q['name']}: {pr.get('frames')} frames, angles {pr.get('angle_first', float('nan')):.3f} to "
                f"{pr.get('angle_last', float('nan')):.3f} deg (rotation {pr.get('rotation_deg', float('nan')):.2f}, "
                f"worst step {pr.get('worst_step_deg', float('nan')):+.3f}), NaN {pr.get('nan_fraction', float('nan')):.3f}; "
                f"star at ({ctr.get('x', float('nan')):.2f}, {ctr.get('y', float('nan')):.2f}), FWHM "
                f"{ctr.get('fwhm', float('nan')):.2f} px in the median frame; PSF template {psf.get('shape')} peak "
                f"{psf.get('peak', float('nan')):.4f}, FWHM {psf.get('fwhm', float('nan')):.2f} px, offset "
                f"{pr.get('psf_offset_px', float('nan')):.2f} px")
        r["gates"] = g
        report["sets"][key] = r
        for gk, ok in g.items():
            report["gates"][f"{key}: {gk}"] = ok
    if a.compare:
        s, o = report["sets"]["set"]["partitions"], report["sets"]["compare"]["partitions"]
        report["gates"]["compare: same partitions"] = bool(sorted(s) == sorted(o))
        lines.append("\ncompared with the other set:")
        for name in sorted(set(s) & set(o)):
            p, q = s[name], o[name]
            for k in ("angle_first", "angle_last"):
                ok = k in p and k in q and abs(p[k] - q[k]) <= 1.0
                report["gates"][f"compare: {name} {k} within 1 deg"] = bool(ok)
            fr = p.get("frames", 0) / max(q.get("frames", 0), 1)
            fw = p.get("psf", {}).get("fwhm", np.nan) / q.get("psf", {}).get("fwhm", np.nan)
            report.setdefault("compare", {})[name] = {"frames_ratio": fr, "psf_fwhm_ratio": float(fw),
                                                      "angle_first_diff": p.get("angle_first", np.nan) - q.get("angle_first", np.nan),
                                                      "angle_last_diff": p.get("angle_last", np.nan) - q.get("angle_last", np.nan)}
            c = report["compare"][name]
            lines.append(f"  {name}: frames {fr:.3f} times, PSF FWHM {fw:.3f} times the other's; first and last angles "
                         f"{c['angle_first_diff']:+.3f} and {c['angle_last_diff']:+.3f} deg from the other's")
    failed = [k for k, ok in report["gates"].items() if not ok]
    report["passed"] = not failed
    lines.append("")
    lines.append("every gate passed" if not failed else "FAILED: " + "; ".join(failed))
    text = "\n".join(lines)
    print(text)
    if a.out:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        base, k = f"{a.out}_{stamp}", 1
        while os.path.exists(base + ".txt") or os.path.exists(base + ".json"):    # never over an earlier report
            k += 1
            base = f"{a.out}_{stamp}_{k}"
        with open(base + ".txt", "x") as fh:
            fh.write(text + "\n")
        with open(base + ".json", "x") as fh:
            json.dump(report, fh, indent=1, default=float)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
