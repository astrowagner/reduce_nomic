#!/usr/bin/env bash
# Reduce Procyon_4 again with the port, recording each frame's pre-clean decision and bin, and check that the
# products are the ones the reduce_nomic KLIP-TPE run uses.
#
# usage: [PY=...] [WORKERS=46] [NICE=10] bash rerun_port_record_frames.sh [CLI_ARG ...]
#
# Kevin, 2026-12-11 10:33 MST: "I want the pre-clean to reject the same frames for each if possible", and his
# answer that pyNOMIC's PSF template should use the same bins as ours too. Our Nov 21 reduction kept no per-frame
# record, so this runs it again as it was run then (the same command, with --set record_frames=true and its own
# --out and --work), which writes <night>_left_frames1.csv and _frames2.csv beside the products
# (pipeline.frame_records). compare_products.py then checks every product against the Nov 21 ones; only when all
# are identical does the record describe the frames the reduce_nomic run bins, and start_pipeline_test.sh
# pynomic_sameframes uses it. The run is niced, so that the KLIP-TPE runs keep their pace; it starts in DEST, so
# that the code imported is this checkout's (PYTHONPATH), not a reduce_nomic package in the starting folder.
#
# Parameters
# ----------
# PY : environment variable, path, default /home/wagner/venvs/reduce_nomic/bin/python
#     The port's Python.
# WORKERS : environment variable, int, default 46
#     The port's --workers (64 on Nov 21; the products do not depend on it).
# NICE : environment variable, int, default 10
#     Niceness of the run.
# ARCHIVE : environment variable, path, default /mnt/RAID64TB/NOMIC
#     NOMIC archive root.
# NIGHT : environment variable, str, default Procyon_20211220
#     The night.
# DEST : environment variable, path, default $ARCHIVE/_analysis/procyon4_pipeline_test_2026-12/port_rerun_<commit>
#     Folder of this run: reduced_py/ (products and frame record), work/ (memory-mapped intermediates, about 160 GB,
#     which can be deleted after), rerun.log and the comparison's reports.
# CLI_ARG : str, optional
#     Passed on to reduce_nomic.cli after its own arguments (tests give --set and --nights-json).
#
# Returns
# -------
# $DEST/reduced_py/ : folder
#     The products, ${NIGHT}_left_frames1.csv and _frames2.csv, the display's PNG and GIF and the run's log.
# $DEST/compare_<time>.txt and .json : file
#     Every product against $ARCHIVE/$NIGHT/reduced_py.
# $DEST/rerun.log : file
#     This script's output, appended.
# exit status
#     0 when the run finished and every product is identical, 1 otherwise.
set -euo pipefail

PY="${PY:-/home/wagner/venvs/reduce_nomic/bin/python}"
WORKERS="${WORKERS:-46}"
NICE="${NICE:-10}"
ARCHIVE="${ARCHIVE:-/mnt/RAID64TB/NOMIC}"
NIGHT="${NIGHT:-Procyon_20211220}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
CODE="$(cd "${HERE:?}/../.." && pwd)"
COMMIT="unknown"
[ ! -f "${CODE:?}/COMMIT" ] || COMMIT="$(tr -d '[:space:]' < "${CODE:?}/COMMIT")"
DEST="${DEST:-${ARCHIVE}/_analysis/procyon4_pipeline_test_2026-12/port_rerun_${COMMIT:0:7}}"
case "${WORKERS:?}${NICE:?}" in
    *[!0-9]*) echo "WORKERS and NICE must be whole numbers"; exit 1 ;;
esac
[ -x "${PY:?}" ] || { echo "${PY} is not there: set PY to the port's Python"; exit 1; }
[ -d "${ARCHIVE:?}/${NIGHT:?}/reduced_py" ] || { echo "no ${ARCHIVE}/${NIGHT}/reduced_py to compare with"; exit 1; }
[ ! -e "${DEST:?}/reduced_py" ] || { echo "${DEST}/reduced_py exists: give another DEST"; exit 1; }
mkdir -p "${DEST:?}"
cd "${DEST:?}"
LOG="${DEST:?}/rerun.log"
echo "$(date '+%F %T %Z') rerun_port_record_frames.sh: ${NIGHT} left with code ${CODE} (${COMMIT}), ${WORKERS} workers at nice ${NICE}" \
    | tee -a "${LOG:?}"
nice -n "${NICE:?}" env PYTHONPATH="${CODE:?}" PYTHONUNBUFFERED=1 "${PY:?}" -m reduce_nomic.cli "${NIGHT:?}" --side left \
    --workers "${WORKERS:?}" --archive "${ARCHIVE:?}" --out "${DEST:?}/reduced_py" --work "${DEST:?}/work" --display \
    --set record_frames=true "$@" 2>&1 | tee -i -a "${LOG:?}"
for cn in 1 2; do
    [ -s "${DEST:?}/reduced_py/${NIGHT:?}_left_frames${cn:?}.csv" ] \
        || { echo "the run wrote no ${NIGHT}_left_frames${cn}.csv" | tee -a "${LOG:?}"; exit 1; }
done
if ! PYTHONPATH="${CODE:?}" "${PY:?}" "${HERE:?}/compare_products.py" "${ARCHIVE:?}/${NIGHT:?}/reduced_py" \
        "${DEST:?}/reduced_py" "${NIGHT:?}_left" --out "${DEST:?}/compare" 2>&1 | tee -a "${LOG:?}"; then
    echo "$(date '+%F %T %Z') the products differ from ${ARCHIVE}/${NIGHT}/reduced_py: the record does not describe them" \
        | tee -a "${LOG:?}"
    exit 1
fi
echo "$(date '+%F %T %Z') done: every product identical; the frame record is in ${DEST}/reduced_py" | tee -a "${LOG:?}"
