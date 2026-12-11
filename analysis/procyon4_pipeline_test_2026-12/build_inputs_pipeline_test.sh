#!/usr/bin/env bash
# Build the KLIP-TPE inputs of the Procyon_4 pipeline test: our port's frames and Vivek's pyNOMIC frames, set up alike.
#
# usage: ARCHIVE="$HOME/mnt/NOMIC" COMMAND_ARCHIVE=/mnt/RAID64TB/NOMIC PY="$HOME/venv/bin/python" \
#        [TAG=pipeline_test] bash analysis/procyon4_pipeline_test_2026-12/build_inputs_pipeline_test.sh \
#        [reduce_nomic | pynomic | pynomic_sameframes] ...
#
# Kevin, 2026-12-11 08:08 MST: "I want to run the same KLIP-TPE optimization setup on those frames, and on our
# reduce_nomic_py version of Procyon_4". He chose the 5 + 6 set-up for both (analysis/procyon5-6_2026-12/
# build_inputs_adi6B.sh, itself Feb 2022's), so each input set has
#   * six annuli 0-0.70-1.50-2.50-3.5-4.5-5.5" (edges 0, 39.11, 83.80, 139.66, 195.53, 251.40 and 307.26 px), with
#     10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 evaluations, the first 5 % random (500, 500, 250, 125, 125, 125);
#   * annulus 1's injections at a fixed 5e-4, every other annulus calibrating its contrast; no known source;
#   * every binned frame, bin, filter, angsep and anglemax linked across the partitions, 16 trials in flight
#     (the start scripts take --batch auto after them);
#   * a 660 px cut kept with its NaN past the detector's edge, every annulus edge padded, --min-coverage 0.4.
# The input sets: reduce_nomic, the port's Procyon_4 (Procyon_20211220/reduced_py, 2026-11-21); pynomic, Vivek's frames
# through the port's steps after centering (Procyon_20211220_pyNOMIC/reduced_py, prepare_pynomic_products.sh). Each
# has the left side's chops A and B (left_A, left_B).
#
# Parameters
# ----------
# reduce_nomic | pynomic | pynomic_sameframes : str, one or more, default reduce_nomic and pynomic
#     The input sets to build: pynomic_sameframes is Procyon_20211220_pyNOMIC_sameframes, pyNOMIC's frames binned
#     with the port's pre-clean decisions, bins and IDL clean (Kevin, 2026-12-11 10:33 MST).
# ARCHIVE : environment variable, path
#     NOMIC archive root where this runs (~/mnt/NOMIC in the device sandbox).
# COMMAND_ARCHIVE : environment variable, path, default $ARCHIVE
#     The same root as seen where KLIP-TPE runs (/mnt/RAID64TB/NOMIC on patrick).
# PY : environment variable, path, default python3
#     Python with numpy and astropy.
# TAG : environment variable, str, default pipeline_test
#     The input set's tag: its folder inputs_<TAG>/ and scripts run_<TAG>.sh and the rest.
#
# Returns
# -------
# $ARCHIVE/<FOLDER>/klip_tpe/inputs_<TAG>/ : folder
#     Cut cubes, angles, PSF templates, manifest.json and klip_tpe_linked.py (tools/klip_tpe_inputs.py), for FOLDER
#     Procyon_20211220 and Procyon_20211220_pyNOMIC.
# $ARCHIVE/<FOLDER>/klip_tpe/run_<TAG>.sh, run_<TAG>_smoke.sh and resume_<TAG>.sh : file
#     The KLIP-TPE command, its 10-evaluation smoke test on the first annulus, and its resume.
# The tool refuses an input set that exists, so a set is built once.
set -euo pipefail

ARCHIVE="${ARCHIVE:?set ARCHIVE to the NOMIC archive root}"
COMMAND_ARCHIVE="${COMMAND_ARCHIVE:-${ARCHIVE}}"
PY="${PY:-python3}"
TAG="${TAG:-pipeline_test}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
TOOL="${HERE:?}/../../tools/klip_tpe_inputs.py"
test -f "${TOOL:?}"
case "${TAG:?}" in
    *[!A-Za-z0-9_]*) echo "TAG must be letters, digits and '_'" >&2; exit 2 ;;
esac

common=(--tag "${TAG:?}" --sides left --half 330 --keep-nan --min-coverage 0.4 --edge-padding all
        --ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26
        --n-iter 10000 10000 5000 2500 2500 2500 --n-init 500 500 250 125 125 125 --use-contrast 5e-4
        --link bin filter angsep anglemax --batch 16 --command-archive "${COMMAND_ARCHIVE:?}")

sets=("$@")
[ "${#sets[@]}" -gt 0 ] || sets=(reduce_nomic pynomic)
for s in "${sets[@]}"; do
    case "${s:?}" in
        reduce_nomic) "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20211220 "${common[@]}" ;;
        pynomic)      "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20211220_pyNOMIC "${common[@]}" ;;
        pynomic_sameframes)
                      "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}" Procyon_20211220_pyNOMIC_sameframes "${common[@]}" ;;
        *)            echo "unknown set ${s}: give reduce_nomic, pynomic or pynomic_sameframes" >&2; exit 2 ;;
    esac
done
