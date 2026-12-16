"""Measure what the in-house KLIP's mean settings do to the Procyon_4 swap test's sources, annulus by annulus.

Each of the swap test's four re-reductions (each frame set with each run's winners) is rebuilt for annuli
1 to 4 on the 430 px cuts, as in ``validate_scorer.py``: the annulus' final configuration with the run's
request settings and the 28 sources injected, put into the swap stitch on its tile and measured with the
run's own verify (Path A).  Each annulus is reduced under each mean setting, everything else as run:

* ``none``: no mean subtracted, as the runs reduced (both flags fixed off);
* ``spat``: each frame's own zone mean (``spat_mean``);
* ``temp``: the references' mean frame (``temp_mean``);
* ``spat_temp`` and ``temp_spat``: both, in that order, done consistently for the target and the modes
  (the patched copy of ``make_patched_klip.py``, ``MEAN_ORDER``);
* ``both_e9123c2``: both flags as klip-tpe ``e9123c2`` does them, which leaves minus the references'
  zone-mean level in each residual (``MEAN_ORDER`` None).

The clean reduction of each is measured too: the rms of its azimuthal mean over the annulus, one pixel in
from each edge (``ring_rms``, the rings), and the robust standard deviation of its pixels there.

Usage
-----
python3 mean_settings_test.py INPUT_DIR RUN_IDL RUN_PYN SWAP_DIR OUT_DIR [--annuli 1,2,3,4]
    [--variants none,spat,temp,spat_temp,temp_spat,both_e9123c2] [--cases idl:idl,idl:pyn,pyn:idl,pyn:pyn]
    [--no-clean]

Parameters
----------
INPUT_DIR : str
    Folder of ``rings/cut_inputs.py``'s 430 px cuts.
RUN_IDL, RUN_PYN : str
    Folders holding each run's ``run_setup.json`` and ``final_results.json``.
SWAP_DIR : str
    The swap test's ``rereductions`` folder (``grid.txt`` and each re-reduction's ``klip_stitched_inj.fits``).
OUT_DIR : str
    New folder for the outputs; it must not exist.
--annuli : str, default "1,2,3,4"
    Annuli to reduce, counted from 1, within the cuts.
--variants : str, default all six
    Mean settings to reduce, from the list above.
--cases : str, default all four
    Re-reductions, as ``frames:winners`` with each "idl" or "pyn".
--no-clean : flag
    Skip the clean reductions (no ring measures).

Returns
-------
None
    Writes to OUT_DIR:

    * ``sources.txt``: per re-reduction, annulus, setting and source, its S/N, the matched-filtered image's
      value at it (``peak``, units of the stellar peak) and ``peak / snr`` (``peak_per_snr``: the noise,
      together with any offset of the ring's mean);
    * ``summary.txt``: per re-reduction, annulus and setting, the median S/N of the annulus' sources, the
      median of each source's S/N over its S/N with ``none``, the clean image's ring rms and robust
      standard deviation (units of the stellar peak), and the seconds the two reductions took;
    * ``checks.txt``: per re-reduction and annulus, the rms over the annulus of each setting's image minus
      ``none``'s, over the rms of ``none``'s, and the largest absolute difference between ``temp_spat``'s
      and ``spat_temp``'s images and between ``both_e9123c2``'s and ``spat_temp``'s, over the rms of
      ``spat_temp``'s (the clean images, or the injected ones with ``--no-clean``);
    * ``images/<case>__a<n>__<setting>__{inj,clean}.fits``: the annulus images, float32 copies, 430 x 430 px
      (the measures and checks use the reducer's images in float64);
    * ``command.txt``.

    Prints the reducer's image type once, then each summary line as it is made.

Notes
-----
Needs the patched copy of klip-tpe ``e9123c2`` on ``PYTHONPATH`` (``make_patched_klip.py``; with
``MEAN_ORDER`` None it reduces as ``e9123c2``), and ``rings/ring_tools.py`` beside this folder.
"""
import os
import sys
import time

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rings"))
import ring_tools as rt  # noqa: E402
import score_tools as st  # noqa: E402

#: Each setting's flags and the patched module's MEAN_ORDER.
VARIANTS = {
    "none": ({"spat_mean": False, "temp_mean": False}, None),
    "spat": ({"spat_mean": True, "temp_mean": False}, None),
    "temp": ({"spat_mean": False, "temp_mean": True}, None),
    "spat_temp": ({"spat_mean": True, "temp_mean": True}, "spat_temp"),
    "temp_spat": ({"spat_mean": True, "temp_mean": True}, "temp_spat"),
    "both_e9123c2": ({"spat_mean": True, "temp_mean": True}, None),
}
#: Pixels left off each edge of the annulus in the clean image's measures.
EDGE_KEEP = 1.0


def clean_measures(img, r_in, r_out):
    """Return a clean annulus image's ring rms and robust standard deviation.

    Parameters
    ----------
    img : ndarray, shape (n, n)
        The image, the star at its center.
    r_in, r_out : float
        The annulus, px.

    Returns
    -------
    ring_rms : float
        Root mean square of the azimuthal mean (1 px rings) over ``r_in + 1`` to ``r_out - 1`` px.
    robust_sd : float
        1.4826 times the median absolute deviation of the finite pixels there.
    """
    c = ((img.shape[1] - 1) / 2.0, (img.shape[0] - 1) / 2.0)
    rr, p = rt.radial_profile(img, c, r_out + 1.0)
    core = (rr > r_in + EDGE_KEEP) & (rr < r_out - EDGE_KEEP)
    ring = float(np.sqrt(np.nanmean(p[core] ** 2)))
    m = rt.annulus_mask(img.shape, c, r_in + EDGE_KEEP, r_out - EDGE_KEEP) & np.isfinite(img)
    v = img[m]
    rsd = float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")
    return ring, rsd


def image_checks(imgs, r_in, r_out):
    """Compare an annulus' images under the settings.

    Parameters
    ----------
    imgs : dict of str to ndarray, shape (n, n)
        Each setting's image, the star at the center.
    r_in, r_out : float
        The annulus, px.

    Returns
    -------
    checks : dict of str to float
        ``rel_rms_<setting>``: the rms over the annulus' finite pixels of the setting's image minus
        ``none``'s, over the rms of ``none``'s (when both are in ``imgs``); ``order_max``: the largest
        absolute difference between ``temp_spat``'s and ``spat_temp``'s images, and ``old_both_max``
        between ``both_e9123c2``'s and ``spat_temp``'s, each over the rms of ``spat_temp``'s (when the
        pair is in ``imgs``).
    """
    any_img = next(iter(imgs.values()))
    c = ((any_img.shape[1] - 1) / 2.0, (any_img.shape[0] - 1) / 2.0)
    m = rt.annulus_mask(any_img.shape, c, r_in, r_out)
    out = {}

    def rms(a):
        v = a[m & np.isfinite(a)]
        return float(np.sqrt(np.mean(v ** 2))) if v.size else float("nan")

    if "none" in imgs:
        base = rms(imgs["none"])
        for v, a in imgs.items():
            if v != "none":
                out[f"rel_rms_{v}"] = rms(a - imgs["none"]) / base
    if "spat_temp" in imgs:
        ref = rms(imgs["spat_temp"])
        for other, name in (("temp_spat", "order_max"), ("both_e9123c2", "old_both_max")):
            if other in imgs:
                d = (imgs[other] - imgs["spat_temp"])[m]
                d = d[np.isfinite(d)]
                out[name] = float(np.max(np.abs(d))) / ref if d.size else float("nan")
    return out


def parse_opts(argv):
    """Split the command line into the five folders and the options.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    pos : list of str
        The positional arguments.
    opts : dict
        ``annuli`` (list of int), ``variants`` (list of str), ``cases`` (list of tuple of 2 str) and
        ``clean`` (bool).
    """
    opts = {"annuli": [1, 2, 3, 4], "variants": list(VARIANTS),
            "cases": [(f, w) for f in ("idl", "pyn") for w in ("idl", "pyn")], "clean": True}
    pos, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--no-clean":
            opts["clean"] = False
        elif a in ("--annuli", "--variants", "--cases") and i + 1 < len(argv):
            v = argv[i + 1].split(",")
            if a == "--annuli":
                opts["annuli"] = [int(x) for x in v]
            elif a == "--variants":
                bad = [x for x in v if x not in VARIANTS]
                if bad:
                    sys.exit(f"unknown settings {bad}")
                opts["variants"] = v
            else:
                opts["cases"] = [tuple(x.split(":")) for x in v]
                if any(len(c) != 2 or c[0] not in rt.FRAME_SETS or c[1] not in rt.FRAME_SETS for c in opts["cases"]):
                    sys.exit(f"bad --cases {argv[i + 1]}")
            i += 1
        else:
            pos.append(a)
        i += 1
    if any(a < 1 or a > 4 for a in opts["annuli"]):
        sys.exit("--annuli: 1 to 4, the annuli the cuts hold")
    return pos, opts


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
    pos, opts = parse_opts(argv)
    if len(pos) != 5:
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl, run_pyn, swap, out = pos
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    import klip_tpe.klip as kmod
    from klip_tpe.metrics import Source
    if not hasattr(kmod, "MEAN_ORDER"):
        sys.exit("klip_tpe on PYTHONPATH is not the patched copy (make_patched_klip.py)")
    os.makedirs(os.path.join(out, "images"))
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write("python3 mean_settings_test.py " + " ".join(argv) + f"\n# klip_tpe from {kmod.__file__}\n")
    setups = {"idl": rt.load_run(run_idl), "pyn": rt.load_run(run_pyn)}
    grid = st.read_grid(os.path.join(swap, "grid.txt"))
    inj = [Source(float(s[0]), float(s[1]), float(s[2])) for s in grid]
    edges = setups["idl"][0]["config"]["ann_edges"]
    pxs = float(setups["idl"][0]["pxscale"])
    frames = {f: rt.load_frame_set(in_dir, f) for f in sorted({c[0] for c in opts["cases"]})}
    scorers = {}
    src_lines = ["# case                  ann  setting        rho[\"]  PA[deg]      S/N        peak  peak_per_snr"]
    sum_lines = ["# case                  ann  setting       median_SNR  med_ratio_to_none    ring_rms   robust_sd   seconds"]
    chk_lines = ["# case                  ann  check                     value"]
    dtype_said = False
    for f, w in opts["cases"]:
        case = f"{f}_frames__{w}_winners"
        name = f"{rt.SWAP_NAMES[f]}_frames__{rt.SWAP_NAMES[w]}_winners"
        red = rt.make_run_reducer(frames[f], setups[w][0])
        if f not in scorers:
            scorers[f] = st.build_scorer(red, setups[w][0])
        sc = scorers[f]
        stitch = st.cut_center(os.path.join(swap, name, "klip_stitched_inj.fits"), rt.SIZE)
        for a1 in opts["annuli"]:
            ia = a1 - 1
            r_in, r_out = float(edges[ia]), float(edges[ia + 1])
            mine = [s for s in grid if r_in <= s[0] / pxs < r_out]
            rest = [s for s in grid if s not in mine]
            base = None
            imgs = {}
            for v in opts["variants"]:
                mods, order = VARIANTS[v]
                kmod.MEAN_ORDER = order
                cfg = rt.request_config(rt.final_config(setups[w][1], ia), setups[w][0], ia, mods)
                t0 = time.time()
                ev = red.reduce_config(cfg, inj, False, f"{case}__a{a1}__{v}__inj")
                if not dtype_said:
                    print(f"reducer image dtype {np.asarray(ev.image).dtype}", flush=True)
                    dtype_said = True
                img = np.asarray(ev.image, float)
                ring = rsd = float("nan")
                cimg = None
                if opts["clean"]:
                    evc = red.reduce_config(cfg, None, False, f"{case}__a{a1}__{v}__clean")
                    cimg = np.asarray(evc.image, float)
                    ring, rsd = clean_measures(cimg, r_in, r_out)
                dt = time.time() - t0
                kmod.MEAN_ORDER = None
                imgs[v] = cimg if cimg is not None else img
                rows = st.path_a_rows(st.tile_put_in(stitch, img, edges, ia), mine, rest, sc)
                snr = np.array([float(r["snr"]) for r in rows])
                for s, r in zip(mine, rows):
                    pk = float(r.get("peak", float("nan")))
                    nz = pk / float(r["snr"]) if np.isfinite(pk) and float(r["snr"]) != 0 else float("nan")
                    src_lines.append(f"{case:22s} {a1:4d}  {v:12s}  {s[0]:6.3f} {s[1]:7.1f}  {float(r['snr']):8.3f}  "
                                     f"{pk:10.3e}  {nz:10.3e}")
                if v == "none":
                    base = snr
                ratio = float(np.median(snr / base)) if base is not None and base.size == snr.size else float("nan")
                sum_lines.append(f"{case:22s} {a1:4d}  {v:12s}  {float(np.median(snr)):10.3f}  {ratio:17.3f}  "
                                 f"{ring:10.3e}  {rsd:10.3e}  {dt:8.1f}")
                print(sum_lines[-1], flush=True)
                hdr = fits.Header()
                hdr["CASE"], hdr["ANNULUS"], hdr["SETTING"] = case, a1, v
                hdr["MEANORD"] = str(order)
                fits.writeto(os.path.join(out, "images", f"{case}__a{a1}__{v}__inj.fits"), img.astype(np.float32), hdr)
                if cimg is not None:
                    fits.writeto(os.path.join(out, "images", f"{case}__a{a1}__{v}__clean.fits"),
                                 cimg.astype(np.float32), hdr)
            for name, val in image_checks(imgs, r_in, r_out).items():
                chk_lines.append(f"{case:22s} {a1:4d}  {name:24s}  {val:10.3e}")
            with open(os.path.join(out, "checks.txt"), "w") as fo:
                fo.write("# rel_rms_<setting>: rms over the annulus of (setting - none) / rms(none); order_max, old_both_max:\n"
                         "# max |temp_spat - spat_temp|, max |both_e9123c2 - spat_temp|, over rms(spat_temp); "
                         + ("clean" if opts["clean"] else "injected") + " images\n")
                fo.write("\n".join(chk_lines) + "\n")
            with open(os.path.join(out, "sources.txt"), "w") as fo:
                fo.write("\n".join(src_lines) + "\n")
            with open(os.path.join(out, "summary.txt"), "w") as fo:
                fo.write("# S/N: the swap test's verify (Path A) on the swap stitch with the annulus put in; ring_rms, robust_sd: the\n"
                         "# clean annulus image (1 px off each edge), units of the stellar peak; seconds: both reductions\n")
                fo.write("\n".join(sum_lines) + "\n")
    print(f"done: {len(sum_lines) - 1} settings reduced; {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
