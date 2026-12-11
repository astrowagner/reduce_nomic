#!/usr/bin/env bash
# Turn Vivek's pyNOMIC frames of Procyon_4 into port products, once, on patrick.
#
# usage: [PY=...] [WORKERS=8] [NICE=10] bash analysis/procyon4_pipeline_test_2026-12/prepare_pynomic_products.sh
#        [-- CONVERTER_ARG ...]
#
# Kevin, 2026-12-11 08:08 MST, and his answers to the set-up questions: Vivek's pre-processed pyNOMIC reduction of
# Procyon_4 (/mnt/RAID64TB/NOMIC/Procyon_4_pyNOMIC_test) goes "Through our steps after centering"
# (pynomic_to_port_products.py, beside this script) into Procyon_20211220_pyNOMIC/reduced_py/, with Procyon_4's port
# settings, so that both reductions' KLIP-TPE inputs are built the same way (build_inputs_pipeline_test.sh).
# start_pipeline_test.sh pynomic runs this first; it runs at low priority (nice NICE) with WORKERS processes, so
# that a KLIP-TPE run going at the same time keeps its pace. The code is the checkout this script sits in
# (PYTHONPATH), whatever reduce_nomic PY has installed, and its commit is read from that checkout's COMMIT file.
#
# Parameters
# ----------
# PY : environment variable, path, default /home/wagner/venvs/reduce_nomic/bin/python
#     Python with numpy, scipy and astropy (the port's virtual environment).
# WORKERS : environment variable, int, default 8
#     Worker processes; each holds about 3 GB (a chunk's 500 frames at 1000 x 1000 px).
# NICE : environment variable, int, default 10
#     Niceness of the conversion.
# ARCHIVE : environment variable, path, default /mnt/RAID64TB/NOMIC
#     NOMIC archive root.
# PYNOMIC_DIR : environment variable, path, default $ARCHIVE/Procyon_4_pyNOMIC_test
#     pyNOMIC's output folder.
# OUT_NIGHT : environment variable, str, default Procyon_20211220_pyNOMIC
#     Folder of the archive that receives reduced_py/.
# SETTINGS_NIGHT : environment variable, str, default Procyon_20211220
#     The night whose port settings apply (nights_idl.json: Procyon_4).
# LOG_DIR : environment variable, path, default $ARCHIVE/_analysis/procyon4_pipeline_test_2026-12
#     Folder of the log.
# CONVERTER_ARG : str, optional
#     Passed on to the converter after its own arguments (tests use --set KEY=JSON).
#
# Returns
# -------
# $ARCHIVE/$OUT_NIGHT/reduced_py/ : folder
#     The port's products of chops A and B and ${OUT_NIGHT}_left_summary.json, written last.
# $LOG_DIR/prepare_pynomic_products.log : file
#     The conversion's output, appended.
# exit status
#     The converter's.
set -euo pipefail

PY="${PY:-/home/wagner/venvs/reduce_nomic/bin/python}"
WORKERS="${WORKERS:-8}"
NICE="${NICE:-10}"
ARCHIVE="${ARCHIVE:-/mnt/RAID64TB/NOMIC}"
PYNOMIC_DIR="${PYNOMIC_DIR:-${ARCHIVE}/Procyon_4_pyNOMIC_test}"
OUT_NIGHT="${OUT_NIGHT:-Procyon_20211220_pyNOMIC}"
SETTINGS_NIGHT="${SETTINGS_NIGHT:-Procyon_20211220}"
LOG_DIR="${LOG_DIR:-${ARCHIVE}/_analysis/procyon4_pipeline_test_2026-12}"
[ "${1:-}" != "--" ] || shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
CODE="$(cd "${HERE:?}/../.." && pwd)"
COMMIT="unknown"
[ ! -f "${CODE:?}/COMMIT" ] || COMMIT="$(tr -d '[:space:]' < "${CODE:?}/COMMIT")"
[ -x "${PY:?}" ] || { echo "${PY} is not there: set PY to the port's Python"; exit 1; }
[ -d "${PYNOMIC_DIR:?}/aligned_cubic" ] || { echo "no ${PYNOMIC_DIR}/aligned_cubic"; exit 1; }
case "${WORKERS:?}${NICE:?}" in
    *[!0-9]*) echo "WORKERS and NICE must be whole numbers"; exit 1 ;;
esac
mkdir -p "${LOG_DIR:?}"
LOG="${LOG_DIR:?}/prepare_pynomic_products.log"
echo "$(date '+%F %T %Z') prepare_pynomic_products.sh: code ${CODE} (${COMMIT}), ${WORKERS} workers at nice ${NICE}" \
    | tee -a "${LOG:?}"
nice -n "${NICE:?}" env PYTHONPATH="${CODE:?}" PYTHONUNBUFFERED=1 "${PY:?}" "${HERE:?}/pynomic_to_port_products.py" \
    "${PYNOMIC_DIR:?}" "${ARCHIVE:?}" "${OUT_NIGHT:?}" --settings-night "${SETTINGS_NIGHT:?}" \
    --workers "${WORKERS:?}" --commit "${COMMIT:?}" "$@" 2>&1 | tee -i -a "${LOG:?}"
