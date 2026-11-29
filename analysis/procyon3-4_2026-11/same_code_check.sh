#!/usr/bin/env bash
# Usage: same_code_check.sh KT_SRC RUN_DIR INPUTS OUT NEW REF
#
# Check that a klip-tpe commit whose package code should equal an earlier one's gives the same
# images. Reduce outerB annulus 2's winner with the klip_tpe package in KT_SRC under the old rules
# (label NEW_old2: scalar partition weights, zero-filled KLIP fit, variance over all frames, absolute
# eigenvalue cut, whole-aperture stamps) and the new rules with coverage weights (NEW_cov: masked fit,
# variance over the frames with data), clean and injected, through edge_fix_prototype.py's reduce
# step, then compare every image and noise map with REF's (REF_old2_*, REF_cov_*, made by
# edge_fix_runs.sh with the earlier commit) to the bit, NaN included.
#
# Arguments
#   KT_SRC   directory holding the klip_tpe package to check
#   RUN_DIR  the finished run (annulus02/annulus_done.json, results.jsonl, run_setup.json)
#   INPUTS   the run's inputs folder (manifest.json, cubes, angles, PSFs)
#   OUT      the folder holding REF's images; NEW's are written there too
#   NEW      label prefix of the new reductions, such as kd
#   REF      label prefix of the reference reductions, such as kf
#
# Returns
#   OUT/NEW_old2_{clean,inj}*.fits and OUT/NEW_cov_{clean,inj}*.fits (reductions whose clean image
#   exists are skipped), and one line per file pair on stdout ("same" or "DIFFERENT" with the number
#   of pixels that differ). Exit status 0 when every pair is identical, 1 otherwise.
set -euo pipefail

if [ "$#" -ne 6 ]; then
    sed -n '2,24p' "$0" >&2
    exit 2
fi
KT_SRC=$1
RUN_DIR=$2
INPUTS=$3
OUT=$4
NEW=$5
REF=$6
HERE=$(cd "$(dirname "$0")" && pwd)
PROTO="${HERE:?}/edge_fix_prototype.py"

case "${NEW:?}${REF:?}" in
    *[!A-Za-z0-9_]*) echo "NEW and REF must be letters, digits and '_'" >&2; exit 2 ;;
esac
if [ "${NEW:?}" = "${REF:?}" ]; then
    echo "NEW and REF must differ" >&2
    exit 2
fi
for f in "${OUT:?}/${REF:?}_old2_clean.fits" "${OUT:?}/${REF:?}_cov_clean.fits"; do
    [ -f "${f:?}" ] || { echo "${f} is missing: make REF's images first (edge_fix_runs.sh)" >&2; exit 2; }
done

red=(reduce --kt-src "${KT_SRC:?}" --run-dir "${RUN_DIR:?}" --annulus 2 --inputs "${INPUTS:?}" --out "${OUT:?}"
     --workers 2 --variant base --inject)
if [ ! -e "${OUT:?}/${NEW:?}_old2_clean.fits" ]; then
    python3 "${PROTO:?}" "${red[@]}" --label "${NEW:?}_old2" --combine scalar \
        --param klip_eig_cut=absolute --param ee_aperture=whole --param klip_nan_fit=zero --param nw_var=all
fi
if [ ! -e "${OUT:?}/${NEW:?}_cov_clean.fits" ]; then
    python3 "${PROTO:?}" "${red[@]}" --label "${NEW:?}_cov" --combine coverage \
        --param klip_nan_fit=masked --param nw_var=data
fi

python3 - "${OUT:?}" "${NEW:?}" "${REF:?}" <<'EOF'
"""Compare NEW's FITS images with REF's to the bit, NaN included; exit 1 if any pair differs."""
import glob
import os
import sys

import numpy as np
from astropy.io import fits

out, new, ref = sys.argv[1:4]
bad = 0
pairs = 0
for rule in ("old2", "cov"):
    for path in sorted(glob.glob(os.path.join(out, f"{ref}_{rule}_clean*.fits"))
                       + glob.glob(os.path.join(out, f"{ref}_{rule}_inj*.fits"))):
        name = os.path.basename(path)
        if "_inj_r" in name:              # the rotated injections are not part of this check
            continue
        other = os.path.join(out, new + name[len(ref):])
        if not os.path.exists(other):
            print(f"MISSING {os.path.basename(other)} (for {name})")
            bad += 1
            continue
        a = fits.getdata(path)
        b = fits.getdata(other)
        pairs += 1
        if a.shape != b.shape:
            print(f"DIFFERENT {name}: shapes {a.shape} and {b.shape}")
            bad += 1
            continue
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        n = int((~same).sum())
        print(f"{'same' if n == 0 else 'DIFFERENT'} {name} vs {os.path.basename(other)}"
              + ("" if n == 0 else f": {n} pixels differ"))
        bad += n > 0
print(f"{pairs} pairs compared, {bad} different or missing")
sys.exit(1 if bad else 0)
EOF
