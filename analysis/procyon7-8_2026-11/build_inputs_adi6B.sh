#!/usr/bin/env bash
# Build the inputs of the Procyon_7, Procyon_8 and Procyon_7 + 8 KLIP-TPE runs out past Procyon B.
#
# usage: ARCHIVE="$HOME/mnt/NOMIC" COMMAND_ARCHIVE=/mnt/RAID64TB/NOMIC PY="$HOME/venv/bin/python" \
#        bash analysis/procyon7-8_2026-11/build_inputs_adi6B.sh [7 | 8 | 78] ...
#
# Kevin, 2026-11-30 16:14 MST: "move on to Procyon 7, 8, and 7+8, in setups that extend out to
# Procyon B, but limited to 2500 trials after radii larger than 2" in outer extent", with "1.5-2.5
# gets 5000", and Procyon B and the suspected source at 0.456", PA 156 deg left blind. Each run:
#   * six annuli 0-0.70-1.50-2.50-3.5-4.5-5.5" (edges 0, 39.11, 83.80, 139.66, 195.53, 251.40 and
#     307.26 px), with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 evaluations, the first 5 % of
#     each random warm-up draws (500, 500, 250, 125, 125, 125). Procyon B (4.922", PA 333.9 deg on
#     both nights, procyon_b_position.py; 275 px) lies in the sixth, 24 px inside its inner edge;
#   * annulus 1's injections at a fixed 5e-4, as in Procyon_4's and the joint Procyon_3 + 4 runs;
#     every other annulus calibrates its contrast;
#   * no known source (no --known);
#   * every binned frame; bin, filter, angsep and anglemax linked across the partitions; 16 trials
#     in flight;
#   * a 660 px cut of every binned frame, kept with its NaN past the detector's edge (--keep-nan),
#     and every annulus edge padded (--edge-padding all), as the annB run had;
#   * --min-coverage 0.4 (Kevin, 2026-11-30 about 20:00 MST, against outerB's 0.5). The star sat 108-132 px
#     from the detector's edge (finite within that half-width in every frame), so chop B never has
#     data at Procyon B and chop A always does: coverage 0.50 there in all three sets. At 0.5 only
#     18-34 %, 15-28 % and 13-24 % of the circles at 4.5, 5.0 and 5.5" would be usable, at 0.4
#     93-99 %, 78-83 % and 50-71 % (Procyon_7 and Procyon_8; position_coverage.py on these inputs);
#   * for klip-tpe 5ac7396 or later, which crops each reduction's frames to its zone (on for new
#     runs) with the NaN-aware high-pass it turns on for frames with NaN.
# The partitions: Procyon_7 (Procyon_20220218) left_A and left_B; Procyon_8 (Procyon_20220219)
# left_A and left_B; and the joint run's P7_left_A, P7_left_B, P8_left_A and P8_left_B, in the
# combined folder Procyon_20220218-20220219.
#
# Parameters
# ----------
# 7 | 8 | 78 : str, one or more, default 7 8 78
#     The input sets to build: Procyon_7, Procyon_8, the joint Procyon_7 + 8.
# ARCHIVE : environment variable, path
#     NOMIC archive root where this runs (~/mnt/NOMIC in the device sandbox).
# COMMAND_ARCHIVE : environment variable, path, default $ARCHIVE
#     The same root as seen where KLIP-TPE runs (/mnt/RAID64TB/NOMIC on patrick).
# PY : environment variable, path, default python3
#     Python with numpy and astropy.
#
# Returns
# -------
# $ARCHIVE/<FOLDER>/klip_tpe/inputs_adi6B/ : folder
#     Cut cubes, angles, PSF templates, manifest.json and klip_tpe_linked.py (tools/klip_tpe_inputs.py),
#     for FOLDER Procyon_20220218, Procyon_20220219 and Procyon_20220218-20220219.
# $ARCHIVE/<FOLDER>/klip_tpe/run_adi6B.sh, run_adi6B_smoke.sh and resume_adi6B.sh : file
#     The KLIP-TPE command, its 10-evaluation smoke test on the first annulus, and its resume.
# The tool refuses an input set that exists, so a set is built once.
set -euo pipefail

ARCHIVE="${ARCHIVE:?set ARCHIVE to the NOMIC archive root}"
COMMAND_ARCHIVE="${COMMAND_ARCHIVE:-${ARCHIVE}}"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
TOOL="${HERE:?}/../../tools/klip_tpe_inputs.py"
test -f "${TOOL:?}"

common=(--tag adi6B --sides left --half 330 --keep-nan --min-coverage 0.4 --edge-padding all
        --ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26
        --n-iter 10000 10000 5000 2500 2500 2500 --n-init 500 500 250 125 125 125 --use-contrast 5e-4
        --link bin filter angsep anglemax --batch 16 --command-archive "${COMMAND_ARCHIVE:?}")

sets=("$@")
[ "${#sets[@]}" -gt 0 ] || sets=(7 8 78)
for s in "${sets[@]}"; do
    case "${s:?}" in
        7)  "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220218 "${common[@]}" ;;
        8)  "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220219 "${common[@]}" ;;
        78) "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220218 Procyon_20220219 \
                --out-folder Procyon_20220218-20220219 --labels P7 P8 "${common[@]}" ;;
        *)  echo "unknown set ${s}: give 7, 8 or 78" >&2; exit 2 ;;
    esac
done
