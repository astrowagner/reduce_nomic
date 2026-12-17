#!/usr/bin/env bash
# Build a KLIP-TPE input set with the Feb 2022 Procyon set-up, six annuli to 5.5" or its first four to 3.5",
# for one night or jointly.
#
# usage: ARCHIVE="$HOME/mnt/NOMIC" COMMAND_ARCHIVE=/mnt/RAID64TB/NOMIC PY="$HOME/venv/bin/python" \
#        TAG=Procyon_20230311_six_annuli USE_CONTRAST=1.5e-3 [ANNULI=4] [OUT_FOLDER=... LABELS="20230201 20230202"] \
#        bash analysis/klip_tpe_queue_2026-12/build_inputs.sh NIGHT [NIGHT ...]
#
# Kevin, 2026-12-17 12:58 MST: "Patrick is idle and I want to continue the processing (with displays)". The
# Procyon epochs continue in order (Kevin, 2026-12-08 23:24 MST) with the set-up of Feb 2022, Dec 2021 and
# Jan 2022 (analysis/procyon7-8_2026-11/build_inputs_adi6B.sh and its successors), so the epochs compare like
# for like:
#   * six annuli 0-0.70-1.50-2.50-3.5-4.5-5.5" (edges 0, 39.11, 83.80, 139.66, 195.53, 251.40 and 307.26 px),
#     with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 evaluations, the first 5 % of each random; or, with
#     ANNULI=4, the first four of them, to 3.5" (edges 0 to 195.53 px), for nights whose frames hold too little
#     past 3.5" (Nov 2022 and Feb 2023: 0-21 % of the 4.0" and 5.0" circles reach coverage 0.4);
#   * annulus 1's injections at a fixed USE_CONTRAST, every other annulus calibrating its own;
#   * no known source; every binned frame of both sides (a side without products is skipped by the tool);
#     bin, filter, angsep and anglemax linked across the partitions; 16 trials in flight;
#   * a 660 px cut of every binned frame, kept with its NaN (--keep-nan), every annulus edge padded,
#     --min-coverage 0.4; the run scripts carry --verify and --show (the live window).
# Kevin, 2026-12-10 02:44 MST, asked for tags he will understand, hence TAG. build_six_annuli.sh, the first
# version of this script, built the six-annulus sets of 2026-12-17.
#
# Parameters
# ----------
# NIGHT : str, one or more
#     Night folders of the archive. More than one makes a joint set, which needs OUT_FOLDER and LABELS.
# ARCHIVE : environment variable, path
#     NOMIC archive root where this runs (~/mnt/NOMIC in the device sandbox).
# COMMAND_ARCHIVE : environment variable, path, default $ARCHIVE
#     The same root as seen where KLIP-TPE runs (/mnt/RAID64TB/NOMIC on patrick).
# PY : environment variable, path, default python3
#     Python with numpy and astropy.
# TAG : environment variable, str
#     The set's tag: inputs_<TAG>/, run_<TAG>.sh, run_<TAG>_smoke.sh and resume_<TAG>.sh. Letters, digits, _.
#     KLIP-TPE names the live window and its panel titles after the run folder, run_<TAG>, so name TAG after
#     the data set's folder and the set-up, e.g. Procyon_20230311_six_annuli (Kevin, 2026-12-17 13:55 MST).
# ANNULI : environment variable, 6 or 4, default 6
#     Six annuli to 5.5", or the first four to 3.5".
# USE_CONTRAST : environment variable, float
#     Annulus 1's fixed injected contrast (5e-4 for Procyon_4 and the Feb 2022 runs; 1.5e-3 for Procyon_3,
#     whose 45 deg of rotation needed it).
# OUT_FOLDER : environment variable, str
#     A joint set's new folder, as NIGHT1-NIGHT2 (only with more than one NIGHT).
# LABELS : environment variable, str
#     A joint set's partition labels, one per NIGHT, space-separated (only with more than one NIGHT).
#
# Returns
# -------
# $ARCHIVE/<FOLDER>/klip_tpe/inputs_<TAG>/ : folder
#     Cut cubes, angles, PSF templates, manifest.json and klip_tpe_linked.py (tools/klip_tpe_inputs.py).
# $ARCHIVE/<FOLDER>/klip_tpe/run_<TAG>.sh, run_<TAG>_smoke.sh and resume_<TAG>.sh : files
#     The KLIP-TPE command, its 10-evaluation smoke test on the first annulus, and its resume.
# The tool refuses a set that exists, so a set is built once.
set -euo pipefail

ARCHIVE="${ARCHIVE:?set ARCHIVE to the NOMIC archive root}"
COMMAND_ARCHIVE="${COMMAND_ARCHIVE:-${ARCHIVE}}"
PY="${PY:-python3}"
TAG="${TAG:?set TAG}"
USE_CONTRAST="${USE_CONTRAST:?set USE_CONTRAST}"
ANNULI="${ANNULI:-6}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
TOOL="${HERE:?}/../../tools/klip_tpe_inputs.py"
test -f "${TOOL:?}"
case "${TAG:?}" in
    *[!A-Za-z0-9_]*) echo "TAG must be letters, digits and '_'" >&2; exit 2 ;;
esac
[[ "${USE_CONTRAST:?}" =~ ^[0-9.]+e-[0-9]+$ ]] || { echo "USE_CONTRAST must look like 5e-4" >&2; exit 2; }
[ "$#" -ge 1 ] || { sed -n '2,/^set -euo/p' "$0" | sed '$d' >&2; exit 2; }

case "${ANNULI:?}" in
    6) annuli=(--ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26
               --n-iter 10000 10000 5000 2500 2500 2500 --n-init 500 500 250 125 125 125) ;;
    4) annuli=(--ann-edges 0 39.11 83.80 139.66 195.53 --n-iter 10000 10000 5000 2500 --n-init 500 500 250 125) ;;
    *) echo "ANNULI is 6 or 4, not ${ANNULI}" >&2; exit 2 ;;
esac
common=(--tag "${TAG:?}" --sides left right --half 330 --keep-nan --min-coverage 0.4 --edge-padding all
        "${annuli[@]}" --use-contrast "${USE_CONTRAST:?}"
        --link bin filter angsep anglemax --batch 16 --command-archive "${COMMAND_ARCHIVE:?}")

if [ "$#" -eq 1 ]; then
    [ -z "${OUT_FOLDER:-}" ] && [ -z "${LABELS:-}" ] || { echo "OUT_FOLDER and LABELS are for joint sets" >&2; exit 2; }
    "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" "$1" "${common[@]}"
else
    OUT_FOLDER="${OUT_FOLDER:?a joint set needs OUT_FOLDER}"
    read -r -a labels <<< "${LABELS:?a joint set needs LABELS}"
    [ "${#labels[@]}" -eq "$#" ] || { echo "LABELS needs one label per NIGHT" >&2; exit 2; }
    "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" "$@" --out-folder "${OUT_FOLDER:?}" --labels "${labels[@]}" "${common[@]}"
fi
