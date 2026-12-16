"""Check fold_step_check.py's predicted fold steps against klip-tpe's own ``bin_groups(..., tail="fold")``.

``fold_step_check.py`` applied the dev's rule for a short last bin, as the dev's note states it, to each
Procyon_4 winner on its own frames, before the code was on GitHub.  Here klip-tpe ``c05592e`` or later
bins the same kept frames twice, under "keep" and under "fold", and the difference between the two
binnings names the step the code took: "none" where they agree, "fold" where the last two bins
become one, "split" where they become two bins of even size.  Each row compares that step with the
predicted one, and checks that every bin of the fold's binning keeps within the angle limit and
holds at most one and a half times ``bin`` frames.

Usage
-----
python3 fold_step_confirm.py INPUT_DIR RUN_IDL RUN_PYN OUT_FILE

Parameters
----------
INPUT_DIR : str
    Folder of ``rings/cut_inputs.py``'s outputs, with each chop's ``<name>_angles.fits`` and
    ``<name>_tags.fits`` (the full frames' tags), as for ``fold_step_check.py``.
RUN_IDL, RUN_PYN : str
    Folders holding the IDL-port run's and the pyNOMIC run's ``run_setup.json`` and
    ``final_results.json``.
OUT_FILE : str
    New text file for the table; it must not exist.

Returns
-------
None
    Writes ``OUT_FILE``: per run, annulus and kept chop (and the VIP mirror setup), the bins under
    "keep" and "fold", the last two bins' sizes under each, the predicted and the coded step, whether
    they agree, the largest bin span under "fold" against the limit, and the largest bin.  The last
    line counts the rows that agree.  Prints the table.

Notes
-----
Needs klip-tpe ``c05592e`` or later on ``PYTHONPATH`` (``bin_groups`` with ``tail``), and
``fold_step_check.py`` beside this script for the prediction, the frame sets and the zone pad.  The
frame cut (``frame_selection_mask``) and the angle limit (``KLIPReducer.dth_max_deg``) are the same in
``e9123c2`` and ``c05592e``.
"""
import json
import os
import sys
import types

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fold_step_check import FRAMES, ZONE_PAD, fold_step  # noqa: E402


def coded_step(keep, fold):
    """Name the step that turned one binning into the other.

    Parameters
    ----------
    keep, fold : ndarray of int, shape (n,)
        Each frame's bin under "keep" and under "fold".

    Returns
    -------
    step : str
        "none" where the two agree, "fold" where the fold has one bin fewer and only the last two
        bins of "keep" became one, "split" where the bin count is the same and only the last two bins
        changed, "other" for any other change.
    """
    if np.array_equal(keep, fold):
        return "none"
    nk, nf = int(keep.max()) + 1, int(fold.max()) + 1
    head = keep < nk - 2
    if not np.array_equal(keep[head], fold[head]):
        return "other"
    tail_f = fold[~head]
    if nf == nk - 1 and np.all(tail_f == nk - 2):
        return "fold"
    if nf == nk and set(np.unique(tail_f)) == {nk - 2, nk - 1}:
        sizes = np.bincount(tail_f - (nk - 2))
        return "split" if abs(int(sizes[0]) - int(sizes[1])) <= 1 else "other"
    return "other"


def bin_stats(angles, grp):
    """Return the largest span of angle and the largest bin over a binning.

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles, degrees.
    grp : ndarray of int, shape (n,)
        Each frame's bin.

    Returns
    -------
    span : float
        The widest bin's span of angle, degrees.
    size : int
        Frames in the largest bin.
    """
    spans = [float(np.ptp(angles[grp == g])) for g in range(int(grp.max()) + 1)]
    return max(spans), int(np.bincount(grp).max())


def last_two(grp):
    """Return the sizes of a binning's last two bins as text.

    Parameters
    ----------
    grp : ndarray of int, shape (n,)
        Each frame's bin.

    Returns
    -------
    text : str
        Such as ``16+4``, or the one size where there is a single bin.
    """
    s = np.bincount(grp)
    return f"{s[-2]}+{s[-1]}" if s.size > 1 else f"{s[-1]}"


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
    import klip_tpe
    from klip_tpe.klip import bin_groups, frame_selection_mask
    from klip_tpe.reducer import KLIPReducer
    lines = [f"# klip-tpe {os.path.dirname(os.path.dirname(os.path.abspath(klip_tpe.__file__)))}; angles in degrees;",
             "# dth = KLIPReducer.dth_max_deg at the outer radius + 2 px; last two = sizes of the last two bins",
             "run      ann  chop  bin  kept  bins_keep  bins_fold  last2_keep  last2_fold  predicted  coded  agree"
             "  max_span_fold    dth  max_bin_fold"]
    rows = []

    def add(run, ann, chop, b, ka, dth):
        """Bin one chop's kept angles both ways and append its row."""
        gk = bin_groups(ka, b, dth)
        gf = bin_groups(ka, b, dth, "fold")
        pred = fold_step(ka, gk, b, dth)[0]
        code = coded_step(gk, gf)
        span, size = bin_stats(ka, gf) if b > 1 else (0.0, 1)
        ok = (pred == code) or (pred == "keep" and code == "none")
        rows.append(ok and span <= dth + 1e-9 and size <= 1.5 * b)
        lines.append(f"{run:7s}  {ann:3d}  {chop:>4s}  {b:3d}  {ka.size:4d}  {int(gk.max()) + 1:9d}  {int(gf.max()) + 1:9d}"
                     f"  {last_two(gk):>10s}  {last_two(gf):>10s}  {pred:>9s}  {code:>5s}  {'yes' if ok else 'NO':>5s}"
                     f"  {span:13.2f}  {dth:5.2f}  {size:12d}")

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
                add(run, ia + 1, pid[-1], b, ang[keep], dth)
    with open(os.path.join(run_pyn, "run_setup.json")) as f:
        setup = json.load(f)
    part = setup["reducer"]["partitions"]["left_A"]
    lod = (float(part["lam_m"]) / float(part["diam_m"])) * 206265.0 / float(setup["pxscale"])
    dth = KLIPReducer.dth_max_deg(types.SimpleNamespace(lam_over_d_px=lod), 83.80 + ZONE_PAD)
    for pid, pre in FRAMES["pyn"].items():
        ang = np.asarray(fits.getdata(os.path.join(in_dir, f"{pre}_angles.fits")), float)
        add("mirror", 2, pid[-1], 16, ang, dth)
    lines.append(f"# {sum(rows)} of {len(rows)} rows agree, with every folded bin within the limit and 1.5 bin")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
