"""List the input frames behind ``explain_rings_figure.py``'s panels 1 and 2, for each frame set.

The figure's panels 1 and 2 show chop A's prepared frames for annulus 3 under the IDL port run's winning
configuration: the frames the winner's frame cut keeps, binned by klip-tpe ``e9123c2``'s ``bin_groups``
with the angle limit at the annulus' outer radius plus 2 px (``KLIPReducer.dth_max_deg``), before the
high-pass.  This repeats that cut and binning and prints how many input frames are kept, the bins they
make, and the frames, times and angles of the middle bin (panel 2's bin).

Usage
-----
python3 which_frames.py INPUT_DIR RUN_IDL [OUT_FILE]

Parameters
----------
INPUT_DIR : str
    Folder of ``cut_inputs.py``'s cuts (``<set>_A_angles.fits`` and ``<set>_A_tags.fits``).
RUN_IDL : str
    The IDL port run's folder (``run_setup.json`` and ``final_results.json``).
OUT_FILE : str, optional
    New text file for the listing; it must not exist.  Printed only when omitted.

Returns
-------
None
    Prints, per frame set ("idl", "pyn"): the input frames, the frames kept, the bins and their sizes,
    and the middle bin's index, input frames (counted from 0 in the 388-frame cube) and parallactic
    angles in degrees.  Writes the same to OUT_FILE when given.
"""
import json
import os
import sys
import types

import numpy as np
from astropy.io import fits

#: Annulus, counted from 0, and chop shown in the figure.
IA, CHOP = 2, "left_A"
#: Pixels added to the annulus' outer radius for the angle limit, as in the reducer's zone.
ZONE_PAD = 2.0


def main(argv):
    """Print the listing; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Prints the listing and writes it to OUT_FILE when given.
    """
    if len(argv) not in (2, 3):
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl = argv[:2]
    out = argv[2] if len(argv) == 3 else None
    if out and os.path.exists(out):
        sys.exit(f"{out} exists")
    from klip_tpe.klip import bin_groups, frame_selection_mask
    from klip_tpe.reducer import KLIPReducer
    with open(os.path.join(run_idl, "run_setup.json")) as f:
        setup = json.load(f)
    with open(os.path.join(run_idl, "final_results.json")) as f:
        res = json.load(f)
    part = setup["reducer"]["partitions"][CHOP]
    lod = (float(part["lam_m"]) / float(part["diam_m"])) * 206265.0 / float(setup["pxscale"])
    edges = setup["config"]["ann_edges"]
    dth = KLIPReducer.dth_max_deg(types.SimpleNamespace(lam_over_d_px=lod),
                                  min(float(edges[IA + 1]) + ZONE_PAD, float(part["outrad_cap"])))
    a = res["annuli"][IA]
    fg = a.get("final_grid") or {}
    cfg = fg["config"] if (isinstance(fg, dict) and fg.get("changed") and fg.get("config")) else a["winner_config"]
    p = cfg["per_partition"][CHOP]
    b, k = int(p["bin"]), int(p["k_klip"])
    lines = [f"# annulus {IA + 1}, chop {CHOP[-1]}, IDL port winner: bin {b}, k {k}, cut corr {p['corr_thresh']}, "
             f"noise {p['noise_max']}, coronoise {p['coronoise_max']}; angle limit {dth:.2f} deg"]
    for s in ("idl", "pyn"):
        ang = np.asarray(fits.getdata(os.path.join(in_dir, f"{s}_A_angles.fits")), float)
        t = np.asarray(fits.getdata(os.path.join(in_dir, f"{s}_A_tags.fits")), float)
        tags = {"corrs": t[0], "noises": t[1], "coronoise": t[2]}
        keep = frame_selection_mask(ang.size, tags, p["corr_thresh"], p["noise_max"], p["coronoise_max"], b, k)
        idx = np.flatnonzero(keep)
        grp = bin_groups(ang[keep], b, dth)
        sizes = np.bincount(grp)
        mid = sizes.size // 2
        mi = idx[grp == mid]
        lines.append(f"{s}: {ang.size} input frames, {idx.size} kept, {sizes.size} bins (sizes {sizes.min()}-{sizes.max()}, "
                     f"median {int(np.median(sizes))}); middle bin {mid} of 0-{sizes.size - 1}: {mi.size} frames, "
                     f"input frames {mi.min()}-{mi.max()}, angles {ang[mi].min():.2f} to {ang[mi].max():.2f} deg "
                     f"(night's range {ang.min():.2f} to {ang.max():.2f})")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if out:
        with open(out, "w") as fo:
            fo.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])
