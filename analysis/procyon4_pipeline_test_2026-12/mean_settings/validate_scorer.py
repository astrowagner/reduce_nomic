"""Check the cloud rebuild of the swap test's verify against the swap test's own reports.

Two checks per swap re-reduction (each frame set with each run's winners), for the 16 sources of annuli 1
to 4, the part of the field the 430 px cuts hold:

* ``stitched``: each source's Path-A S/N on the swap test's own stitched injected image
  (``klip_stitched_inj.fits``, cut to 430 px), measured by ``score_tools.path_a_snr``, against
  ``stitched_verify_report.txt``.  This checks the measure alone.
* ``tile`` (with ``--tiles``): each annulus reduced again in the cloud with the 28 sources injected, as the
  run's final configuration with the run's request settings (``rings/ring_tools``), put into the swap
  stitch on its tile, and measured, against ``tile_verify_report.txt``.  This checks the reduction, the
  injection and the measure together.

Usage
-----
python3 validate_scorer.py INPUT_DIR RUN_IDL RUN_PYN SWAP_DIR OUT_DIR [--tiles]

Parameters
----------
INPUT_DIR : str
    Folder of ``rings/cut_inputs.py``'s 430 px cuts.
RUN_IDL, RUN_PYN : str
    Folders holding each run's ``run_setup.json`` and ``final_results.json``.
SWAP_DIR : str
    The swap test's ``rereductions`` folder: ``grid.txt`` and ``<frames>_frames__<winners>_winners/`` with
    ``klip_stitched_inj.fits``, ``stitched_verify_report.txt`` and ``tile_verify_report.txt``.
OUT_DIR : str
    New folder for the outputs; it must not exist.
--tiles : flag
    Run the tile check too (16 reductions).

Returns
-------
None
    Writes ``OUT_DIR/validate_stitched.txt`` (and ``OUT_DIR/validate_tiles.txt`` with ``--tiles``): one line
    per re-reduction and source, the report's S/N, the rebuilt one and their difference, and a last line
    with the largest difference; ``OUT_DIR/command.txt``.  Prints the summaries.

Notes
-----
Needs klip-tpe ``e9123c2`` (or the patched copy of ``make_patched_klip.py`` with ``MEAN_ORDER`` None) on
``PYTHONPATH``, and ``rings/ring_tools.py`` beside this folder.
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

#: Sources the cuts can measure: those within annuli 1 to 4, arcsec.
RHO_MAX = 3.5


def combos():
    """List the swap test's four re-reductions.

    Returns
    -------
    combos : list of tuple of 2 str
        ``(frames, winners)``, each "idl" or "pyn".
    """
    return [(f, w) for f in ("idl", "pyn") for w in ("idl", "pyn")]


def main(argv):
    """Run the checks; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    tiles = "--tiles" in argv
    argv = [a for a in argv if a != "--tiles"]
    if len(argv) != 5:
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl, run_pyn, swap, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(out)
    with open(os.path.join(out, "command.txt"), "w") as f:
        f.write("python3 validate_scorer.py " + " ".join(sys.argv[1:]) + "\n")
    setups = {"idl": rt.load_run(run_idl), "pyn": rt.load_run(run_pyn)}
    grid = st.read_grid(os.path.join(swap, "grid.txt"))
    near = [s for s in grid if s[0] <= RHO_MAX]
    far = [s for s in grid if s[0] > RHO_MAX]
    edges = setups["idl"][0]["config"]["ann_edges"]
    pxs = float(setups["idl"][0]["pxscale"])
    frames = {f: rt.load_frame_set(in_dir, f) for f in ("idl", "pyn")}
    scorers = {}
    lines_s, lines_t, worst_s, worst_t = [], [], 0.0, 0.0
    for f, w in combos():
        name = f"{rt.SWAP_NAMES[f]}_frames__{rt.SWAP_NAMES[w]}_winners"
        red = rt.make_run_reducer(frames[f], setups[w][0])
        if f not in scorers:
            t0 = time.time()
            scorers[f] = st.build_scorer(red, setups[w][0])
            print(f"scorer for {f} frames in {time.time() - t0:.1f} s", flush=True)
        sc = scorers[f]
        stitch = st.cut_center(os.path.join(swap, name, "klip_stitched_inj.fits"), rt.SIZE)
        rep = st.read_report_snr(os.path.join(swap, name, "stitched_verify_report.txt"))
        mine = st.path_a_snr(stitch, near, far, sc)
        for s, v in zip(near, mine):
            r = rep.get(st.key(s), float("nan"))
            worst_s = max(worst_s, abs(v - r)) if np.isfinite(v - r) else float("inf")
            lines_s.append(f"{name:42s} {s[0]:6.3f} {s[1]:6.1f}  {r:8.3f}  {v:8.3f}  {v - r:+9.2e}")
        if not tiles:
            continue
        trep = st.read_report_snr(os.path.join(swap, name, "tile_verify_report.txt"))
        srcs = __import__("klip_tpe.metrics", fromlist=["Source"]).Source
        inj = [srcs(float(s[0]), float(s[1]), float(s[2])) for s in grid]
        for ia in range(4):
            r_in, r_out = float(edges[ia]), float(edges[ia + 1])
            mine_src = [s for s in grid if r_in <= s[0] / pxs < r_out]
            rest = [s for s in grid if s not in mine_src]
            cfg = rt.request_config(rt.final_config(setups[w][1], ia), setups[w][0], ia)
            t0 = time.time()
            ev = red.reduce_config(cfg, inj, False, f"{name}__a{ia + 1}__inj")
            img = st.tile_put_in(stitch, np.asarray(ev.image, float), edges, ia)
            vals = st.path_a_snr(img, mine_src, rest, sc)
            for s, v in zip(mine_src, vals):
                r = trep.get(st.key(s), float("nan"))
                worst_t = max(worst_t, abs(v - r)) if np.isfinite(v - r) else float("inf")
                lines_t.append(f"{name:42s} a{ia + 1} {s[0]:6.3f} {s[1]:6.1f}  {r:8.3f}  {v:8.3f}  {v - r:+9.2e}")
            print(lines_t[-1] + f"   ({time.time() - t0:.0f} s)", flush=True)
    hdr = "# re-reduction                               rho[\"]  PA[deg]  report    rebuilt   difference"
    with open(os.path.join(out, "validate_stitched.txt"), "w") as fo:
        fo.write("# Path-A S/N on the swap test's stitched injected image (cut to 430 px) against stitched_verify_report.txt\n")
        fo.write(hdr + "\n" + "\n".join(lines_s) + f"\n# largest |difference| {worst_s:.2e} over {len(lines_s)} sources\n")
    print(f"stitched: largest |difference| {worst_s:.2e} over {len(lines_s)} sources", flush=True)
    if tiles:
        with open(os.path.join(out, "validate_tiles.txt"), "w") as fo:
            fo.write("# Path-A S/N of each annulus reduced in the cloud with the 28 sources, put into the swap stitch on its tile,\n"
                     "# against tile_verify_report.txt\n")
            fo.write(hdr.replace("re-reduction  ", "re-reduction ann") + "\n" + "\n".join(lines_t)
                     + f"\n# largest |difference| {worst_t:.2e} over {len(lines_t)} sources\n")
        print(f"tiles: largest |difference| {worst_t:.2e} over {len(lines_t)} sources", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
