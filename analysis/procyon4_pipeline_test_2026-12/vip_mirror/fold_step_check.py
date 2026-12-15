"""Find which step the dev's fold of a short last bin would take for each Procyon_4 winner.

klip-tpe ``c05592e`` folds a last bin of fewer than half ``bin`` frames into the bin before it when the
two bins' frames span no more than the bin's angle limit, splits them into two even bins when the
fold would not fit but each half does, and keeps the short bin otherwise (the dev's note
``claude/note-to-nomic-archive-short-bin-reply.md``).  The dev cannot see the runs' angles, so this
script applies that rule, as the note states it, to each run's winners on the run's own frames: the
frames each chop's frame cut keeps (klip-tpe ``e9123c2``'s ``frame_selection_mask`` on the full
frames' tags), binned by ``bin_groups`` with the limit ``KLIPReducer.dth_max_deg`` at the annulus'
outer radius plus the 2 px pad.  It also covers the VIP mirror test's setup (pyNOMIC frames, bins of
16, no frame cut).  ``c05592e``'s own ``bin_groups(..., tail="fold")`` is the check once it is on
GitHub.

Usage
-----
python3 fold_step_check.py INPUT_DIR RUN_IDL RUN_PYN OUT_FILE

Parameters
----------
INPUT_DIR : str
    Folder of ``rings/cut_inputs.py``'s outputs, with each chop's ``<name>_angles.fits`` and
    ``<name>_tags.fits`` (the full frames' tags).
RUN_IDL, RUN_PYN : str
    Folders holding the IDL-port run's and the pyNOMIC run's ``run_setup.json`` and
    ``final_results.json``.
OUT_FILE : str
    New text file for the table; it must not exist.

Returns
-------
None
    Writes ``OUT_FILE``: per run, annulus and kept chop, the frames kept, the bins and how many closed
    early on the angle limit, the last bin's size, the angle limit and the span of the last two bins'
    frames and of each even half, and the step the rule would take; and prints it.
"""
import json
import os
import sys
import types

import numpy as np
from astropy.io import fits

#: Each run's frame set prefixes in INPUT_DIR, by chop.
FRAMES = {"idl": {"left_A": "idl_A", "left_B": "idl_B"}, "pyn": {"left_A": "pyn_A", "left_B": "pyn_B"}}
#: Zone pad of the runs, px.
ZONE_PAD = 2.0


def fold_step(angles, grp, bin_, dth):
    """Return the step the note's rule takes for the last bin, and the spans it tests.

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles of the kept frames in time order, degrees.
    grp : ndarray of int, shape (n,)
        Each frame's bin from ``bin_groups``.
    bin_ : int
        Frames per bin.
    dth : float
        The bin's angle limit, degrees.

    Returns
    -------
    step : str
        "none" (bin 1, one bin, or a last bin of half ``bin_`` frames or more), "fold", "split" or
        "keep".
    last : int
        Frames in the last bin.
    span2 : float
        Span of the last two bins' frames, degrees (NaN when not tested).
    halves : tuple of 2 floats
        Spans of the two even halves of those frames, degrees (NaN when not tested).
    """
    nan2 = (float("nan"), float("nan"))
    if bin_ <= 1 or grp.max() < 1:
        return "none", int(np.sum(grp == grp.max())), float("nan"), nan2
    last = int(np.sum(grp == grp.max()))
    if last >= 0.5 * bin_:
        return "none", last, float("nan"), nan2
    two = angles[grp >= grp.max() - 1]
    span2 = float(np.ptp(two))
    h = two.size // 2
    halves = (float(np.ptp(two[:h])), float(np.ptp(two[h:])))
    if span2 <= dth:
        return "fold", last, span2, halves
    if max(halves) <= dth:
        return "split", last, span2, halves
    return "keep", last, span2, halves


def main(argv):
    """Write the table; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes ``OUT_FILE``.
    """
    if len(argv) != 4:
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl, run_pyn, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    from klip_tpe.klip import bin_groups, frame_selection_mask
    from klip_tpe.reducer import KLIPReducer
    lines = ["# step the dev's rule takes for each winner's last bin, on the run's own frames (and the VIP mirror setup);",
             "# angles in degrees; dth = KLIPReducer.dth_max_deg at the outer radius + 2 px; early = bins closed by dth",
             "run      ann  chop  bin  k_klip  kept  bins  early  last   dth    span2   half1   half2   step"]
    for run, rdir in (("idl", run_idl), ("pyn", run_pyn)):
        with open(os.path.join(rdir, "run_setup.json")) as f:
            setup = json.load(f)
        with open(os.path.join(rdir, "final_results.json")) as f:
            res = json.load(f)
        part = setup["reducer"]["partitions"]["left_A"]
        lod = (float(part["lam_m"]) / float(part["diam_m"])) * 206265.0 / float(setup["pxscale"])
        red = types.SimpleNamespace(lam_over_d_px=lod)
        edges = setup["config"]["ann_edges"]
        cap = float(part["outrad_cap"])
        for ia, a in enumerate(res["annuli"]):
            fg = a.get("final_grid") or {}
            cfg = fg["config"] if (isinstance(fg, dict) and fg.get("changed") and fg.get("config")) else a["winner_config"]
            dth = KLIPReducer.dth_max_deg(red, min(float(edges[ia + 1]) + ZONE_PAD, cap))
            for pid in cfg["selected"]:
                p = cfg["per_partition"][pid]
                pre = FRAMES[run][pid]
                ang = np.asarray(fits.getdata(os.path.join(in_dir, f"{pre}_angles.fits")), float)
                t = np.asarray(fits.getdata(os.path.join(in_dir, f"{pre}_tags.fits")), float)
                tags = {"corrs": t[0], "noises": t[1], "coronoise": t[2]}
                b, k = int(p["bin"]), int(p["k_klip"])
                keep = frame_selection_mask(ang.size, tags, p["corr_thresh"], p["noise_max"], p["coronoise_max"], b, k)
                ka = ang[keep]
                grp = bin_groups(ka, b, dth)
                sizes = np.bincount(grp)
                early = int(np.sum(sizes[:-1] < b)) if b > 1 else 0
                step, last, span2, halves = fold_step(ka, grp, b, dth)
                lines.append(f"{run:7s}  {ia + 1:3d}  {pid[-1]:>4s}  {b:3d}  {k:6d}  {int(keep.sum()):4d}  {sizes.size:4d}  {early:5d}"
                             f"  {last:4d}  {dth:5.2f}  {span2:6.2f}  {halves[0]:6.2f}  {halves[1]:6.2f}   {step}")
    # the VIP mirror test's setup: pyNOMIC's frames, bins of 16, no frame cut, annulus 2
    with open(os.path.join(run_pyn, "run_setup.json")) as f:
        setup = json.load(f)
    part = setup["reducer"]["partitions"]["left_A"]
    lod = (float(part["lam_m"]) / float(part["diam_m"])) * 206265.0 / float(setup["pxscale"])
    dth = KLIPReducer.dth_max_deg(types.SimpleNamespace(lam_over_d_px=lod), 83.80 + ZONE_PAD)
    for pid, pre in FRAMES["pyn"].items():
        ang = np.asarray(fits.getdata(os.path.join(in_dir, f"{pre}_angles.fits")), float)
        grp = bin_groups(ang, 16, dth)
        sizes = np.bincount(grp)
        step, last, span2, halves = fold_step(ang, grp, 16, dth)
        lines.append(f"mirror     2  {pid[-1]:>4s}   16       -  {ang.size:4d}  {sizes.size:4d}  {int(np.sum(sizes[:-1] < 16)):5d}"
                     f"  {last:4d}  {dth:5.2f}  {span2:6.2f}  {halves[0]:6.2f}  {halves[1]:6.2f}   {step}")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
