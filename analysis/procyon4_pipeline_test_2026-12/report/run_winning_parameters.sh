#!/usr/bin/env bash
# Usage: run_winning_parameters.sh SCRIPT_DIR NOMIC_DIR OUT_CSV
#
# Read each annulus' winning KLIP parameters from the two Procyon_4 pipeline-test runs, on the
# IDL port's frames and on pyNOMIC's frames, with winning_parameters.py, which checks every
# winner across the five records klip-tpe writes for it.  Read-only on the runs.
#
# Arguments
#   SCRIPT_DIR  folder holding winning_parameters.py
#   NOMIC_DIR   the NOMIC archive as this shell sees it: /mnt/RAID64TB/NOMIC on patrick, or a
#               mount of it; the check report names the runs under /mnt/RAID64TB/NOMIC either way
#   OUT_CSV     new CSV to write; it and OUT_CSV's _check.txt must not exist
#
# Output
#   OUT_CSV, one row per run, annulus and chop, and its _check.txt; exits 1 if a record is
#   missing or disagrees.
set -euo pipefail
SCRIPT_DIR="${1:?usage: run_winning_parameters.sh SCRIPT_DIR NOMIC_DIR OUT_CSV}"
NOMIC_DIR="${2:?usage: run_winning_parameters.sh SCRIPT_DIR NOMIC_DIR OUT_CSV}"
OUT_CSV="${3:?usage: run_winning_parameters.sh SCRIPT_DIR NOMIC_DIR OUT_CSV}"
python3 -I -B "${SCRIPT_DIR:?}/winning_parameters.py" --show-root "${NOMIC_DIR:?}=/mnt/RAID64TB/NOMIC" "${OUT_CSV:?}" \
    "idl_port=${NOMIC_DIR:?}/Procyon_20211220/klip_tpe/run_pipeline_test" \
    "pynomic=${NOMIC_DIR:?}/Procyon_20211220_pyNOMIC_sameframes/klip_tpe/run_pipeline_test"
