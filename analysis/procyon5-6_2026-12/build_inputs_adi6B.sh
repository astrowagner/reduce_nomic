#!/usr/bin/env bash
# Build the inputs of the Procyon_5, Procyon_6 and Procyon_5 + 6 KLIP-TPE runs out past Procyon B.
#
# usage: ARCHIVE="$HOME/mnt/NOMIC" COMMAND_ARCHIVE=/mnt/RAID64TB/NOMIC PY="$HOME/venv/bin/python" \
#        [TAG=adi6B] [USE_CONTRAST=5e-4] bash analysis/procyon5-6_2026-12/build_inputs_adi6B.sh [5 | 6 | 56] ...
#
# Kevin, 2026-12-08 23:24 MST: "let's continue with the rest of the Procyon epochs in order". The
# Jan 15-16 2022 nights get the Feb 2022 set-up (analysis/procyon7-8_2026-11/build_inputs_adi6B.sh,
# Kevin's choices of 2026-11-30), as the Dec 13-14 2021 nights did
# (analysis/procyon1-2_2026-12/build_inputs_adi6B.sh), so the epochs compare like for like. Each run:
#   * six annuli 0-0.70-1.50-2.50-3.5-4.5-5.5" (edges 0, 39.11, 83.80, 139.66, 195.53, 251.40 and
#     307.26 px), with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 evaluations, the first 5 % of
#     each random warm-up draws (500, 500, 250, 125, 125, 125);
#   * annulus 1's injections at a fixed USE_CONTRAST (5e-4 by default, as in Procyon_4's, the joint
#     runs' and the Feb 2022 runs'; Procyon_3 alone needed 1.5e-3, its run adi3ann5c1p5); every other
#     annulus calibrates its contrast;
#   * no known source (no --known): Procyon B and the suspected source at 0.456", PA 156 deg blind;
#   * every binned frame; bin, filter, angsep and anglemax linked across the partitions; 16 trials
#     in flight;
#   * a 660 px cut of every binned frame, kept with its NaN past the detector's edge (--keep-nan),
#     and every annulus edge padded (--edge-padding all);
#   * --min-coverage 0.4 (Kevin's pick for Feb 2022);
#   * for klip-tpe 5ac7396 or later, which crops each reduction's frames to its zone.
# The partitions: Procyon_5 (Procyon_20220115) left_A and left_B; Procyon_6 (Procyon_20220116)
# left_A and left_B; and the joint run's P5_left_A, P5_left_B, P6_left_A and P6_left_B, in the new
# combined folder Procyon_20220115-20220116. Both nights have the left side only.
#
# Parameters
# ----------
# 5 | 6 | 56 : str, one or more, default 5 6 56
#     The input sets to build: Procyon_5, Procyon_6, the joint Procyon_5 + 6.
# ARCHIVE : environment variable, path
#     NOMIC archive root where this runs (~/mnt/NOMIC in the device sandbox).
# COMMAND_ARCHIVE : environment variable, path, default $ARCHIVE
#     The same root as seen where KLIP-TPE runs (/mnt/RAID64TB/NOMIC on patrick).
# PY : environment variable, path, default python3
#     Python with numpy and astropy.
# TAG : environment variable, str, default adi6B
#     The input set's tag: its folder inputs_<TAG>/ and scripts run_<TAG>.sh and the rest.
# USE_CONTRAST : environment variable, float, default 5e-4
#     Annulus 1's fixed injected contrast.
#
# Returns
# -------
# $ARCHIVE/<FOLDER>/klip_tpe/inputs_<TAG>/ : folder
#     Cut cubes, angles, PSF templates, manifest.json and klip_tpe_linked.py (tools/klip_tpe_inputs.py),
#     for FOLDER Procyon_20220115, Procyon_20220116 and Procyon_20220115-20220116.
# $ARCHIVE/<FOLDER>/klip_tpe/run_<TAG>.sh, run_<TAG>_smoke.sh and resume_<TAG>.sh : file
#     The KLIP-TPE command, its 10-evaluation smoke test on the first annulus, and its resume.
# The tool refuses an input set that exists, so a set is built once.
set -euo pipefail

ARCHIVE="${ARCHIVE:?set ARCHIVE to the NOMIC archive root}"
COMMAND_ARCHIVE="${COMMAND_ARCHIVE:-${ARCHIVE}}"
PY="${PY:-python3}"
TAG="${TAG:-adi6B}"
USE_CONTRAST="${USE_CONTRAST:-5e-4}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
TOOL="${HERE:?}/../../tools/klip_tpe_inputs.py"
test -f "${TOOL:?}"
case "${TAG:?}" in
    *[!A-Za-z0-9_]*) echo "TAG must be letters, digits and '_'" >&2; exit 2 ;;
esac

common=(--tag "${TAG:?}" --sides left --half 330 --keep-nan --min-coverage 0.4 --edge-padding all
        --ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26
        --n-iter 10000 10000 5000 2500 2500 2500 --n-init 500 500 250 125 125 125 --use-contrast "${USE_CONTRAST:?}"
        --link bin filter angsep anglemax --batch 16 --command-archive "${COMMAND_ARCHIVE:?}")

sets=("$@")
[ "${#sets[@]}" -gt 0 ] || sets=(5 6 56)
for s in "${sets[@]}"; do
    case "${s:?}" in
        5)  "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220115 "${common[@]}" ;;
        6)  "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220116 "${common[@]}" ;;
        56) "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20220115 Procyon_20220116 \
                --out-folder Procyon_20220115-20220116 --labels P5 P6 "${common[@]}" ;;
        *)  echo "unknown set ${s}: give 5, 6 or 56" >&2; exit 2 ;;
    esac
done
