#!/usr/bin/env bash
# Check klip-tpe's crop of each reduction's frames to its zone (5ac7396) on NOMIC data.
#
# usage: bash analysis/procyon7-8_2026-11/crop_check.sh KT_SRC RUN_DIR INPUTS OUT LABEL
#
# Reduces outerB annulus 2's winner (zone 195.5-251.4 px of 660 px frames that hold NaN past the
# detector) with the klip_tpe package in KT_SRC under the new rules with coverage weights (masked
# fit, variance over the frames with data), clean and injected, through
# ../procyon3-4_2026-11/edge_fix_prototype.py's reduce step: on the full frames (LABEL_cov; the
# reducer's default leaves frame_crop off) and with frame_crop on (LABEL_covcrop). It then reads
# each partition's crop from the cropped passes' notes and compares every image, partition stack and
# noise map of the two. The rotation is the run's (run_setup.json), scipy for outerB.
#
# Parameters
# ----------
# KT_SRC : str
#     Directory holding the klip_tpe package to check, 5ac7396 or later.
# RUN_DIR : str
#     The finished run (annulus02/annulus_done.json, results.jsonl, run_setup.json).
# INPUTS : str
#     The run's inputs folder (manifest.json, cubes, angles, PSFs).
# OUT : str
#     Folder for the reductions.
# LABEL : str
#     Label prefix of the reductions, letters, digits and '_', such as k5ac7396.
#
# Returns
# -------
# OUT/LABEL_cov_*.fits, OUT/LABEL_covcrop_*.fits, OUT/LABEL_cov*_{clean,inj}_notes.json : file
#     The reductions and their partitions' notes; a reduction whose clean image exists is skipped.
# stdout : text
#     Each cropped pass' crop by partition, then per file pair: the pixels finite in one only, the
#     pixels that differ, and the largest difference in units of the full-frame file's robust sigma
#     (1.4826 times the median absolute deviation of its finite pixels). Exit status 0 when every
#     partition of both cropped passes was cropped, no pass fell back to the full frames, every pair
#     has the same NaN footprint and no pixel differs by more than 1e-4 of the robust sigma; 1
#     otherwise.
set -euo pipefail

if [ "$#" -ne 5 ]; then
    sed -n '2,38p' "$0" >&2
    exit 2
fi
KT_SRC=$1
RUN_DIR=$2
INPUTS=$3
OUT=$4
LABEL=$5
HERE=$(cd "$(dirname "$0")" && pwd)
PROTO="${HERE:?}/../procyon3-4_2026-11/edge_fix_prototype.py"
test -f "${PROTO:?}"
case "${LABEL:?}" in
    *[!A-Za-z0-9_]*) echo "LABEL must be letters, digits and '_'" >&2; exit 2 ;;
esac

red=(reduce --kt-src "${KT_SRC:?}" --run-dir "${RUN_DIR:?}" --annulus 2 --inputs "${INPUTS:?}" --out "${OUT:?}"
     --workers 2 --variant base --inject --combine coverage --param klip_nan_fit=masked --param nw_var=data)
if [ ! -e "${OUT:?}/${LABEL:?}_cov_clean.fits" ]; then
    python3 "${PROTO:?}" "${red[@]}" --label "${LABEL:?}_cov"
fi
if [ ! -e "${OUT:?}/${LABEL:?}_covcrop_clean.fits" ]; then
    python3 "${PROTO:?}" "${red[@]}" --label "${LABEL:?}_covcrop" --param frame_crop=true
fi

python3 - "${OUT:?}" "${LABEL:?}" <<'EOF'
"""Compare the cropped reductions with the full-frame ones; exit 1 on a failed check."""
import json
import os
import sys

import numpy as np
from astropy.io import fits

out, label = sys.argv[1:3]
bad = 0
for tag in ("clean", "inj"):
    notes = json.load(open(os.path.join(out, f"{label}_covcrop_{tag}_notes.json")))
    for pid in sorted(notes):
        crop, note = notes[pid].get("frame_crop"), notes[pid].get("frame_crop_note")
        print(f"crop {tag} {pid}: {crop}" + (f" ({note})" if note else ""))
        bad += crop is None or note is not None
for tag in ("clean", "inj"):
    for suf in ("", "_stack", "_noise", "_noise05"):
        a_path = os.path.join(out, f"{label}_cov_{tag}{suf}.fits")
        b_path = os.path.join(out, f"{label}_covcrop_{tag}{suf}.fits")
        if not (os.path.exists(a_path) and os.path.exists(b_path)):
            print(f"MISSING {os.path.basename(a_path)} or {os.path.basename(b_path)}")
            bad += 1
            continue
        a = fits.getdata(a_path).astype(np.float64)
        b = fits.getdata(b_path).astype(np.float64)
        fa, fb = np.isfinite(a), np.isfinite(b)
        both = fa & fb
        v = a[both]
        sig = 1.4826 * np.median(np.abs(v - np.median(v))) if v.size else float("nan")
        d = np.abs(a[both] - b[both])
        nd = int(np.count_nonzero(d))
        dmax = float(d.max()) if d.size else 0.0
        rel = dmax / sig if sig > 0 else float("inf") if dmax > 0 else 0.0
        ok = a.shape == b.shape and not np.any(fa != fb) and rel <= 1e-4
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {os.path.basename(b_path)}: finite in one only {int(np.count_nonzero(fa != fb))}, "
              f"differ {nd} of {int(both.sum())}, largest {dmax:.3g} = {rel:.2g} robust sigma")
print(f"{bad} failed check(s)")
sys.exit(1 if bad else 0)
EOF
