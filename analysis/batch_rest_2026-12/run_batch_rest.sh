#!/usr/bin/env bash
# Usage: bash run_batch_rest.sh
#        WORKERS=48 bash run_batch_rest.sh     (fewer worker processes per night-side)
#        DRY_RUN=1 bash run_batch_rest.sh      (list the night-sides and their commands; run nothing)
#
# Re-reduce with the port the night-sides of the November 2026 NOMIC batch that are still to do:
# every plan row whose id starts with main_ and whose output folder holds none of its products
# (batch_states.py, beside this script), in plan order (by UT date), one night-side at a time
# through tools/batch_reduce.py. Rows already done, by the batch or outside it, are not started;
# the sky tests (ids sky_*) are left out. Each night-side runs at nice 10 and the lowest
# best-effort disk priority, so a KLIP-TPE run on the same machine keeps the cores it needs.
#
# To stop cleanly once the night-side in progress is done: touch RUN_DIR/STOP_AFTER_CURRENT (the
# folder printed at the start). Ctrl-C stops the night-side in progress, which batch_reduce.py
# records as interrupted, and then this script; that night-side's partial products stay, and the
# batch refuses it until they are moved to the night's _to_delete/ folder. To go on after a stop,
# run this script again: it lists the rows still to do afresh.
#
# Environment
# -----------
# WORKERS : int, default 64
#     Worker processes per night-side (batch_reduce.py --workers).
# DRY_RUN : 0 or 1, default 0
#     1 passes --dry-run to batch_reduce.py: each row's state and command, nothing run or logged
#     in plan_log.csv.
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     Archive root; the batch folder is ARCHIVE/_batch/2026-11.
# REPO : str, default /mnt/RAID64TB/reduce_nomic
#     The reduce_nomic copy whose batch tool runs. It must hold de3202c, the last commit that
#     changed the package, and the interpreter must import this copy's reduce_nomic.
# PY : str, default ~/venvs/reduce_nomic/bin/python
#     Interpreter for batch_states.py, the batch tool and the reductions.
#
# Outputs
# -------
# ARCHIVE/_batch/2026-11/rest_<UTC start>/   (RUN_DIR, made new at every start)
#     states.csv and todo_ids.txt (batch_states.py); launcher.log, this script's and the batch
#     tool's standard output; failed_ids.txt when any night-side failed.
# ARCHIVE/_batch/2026-11/plan_log.csv
#     One row appended per night-side started (by batch_reduce.py).
# ARCHIVE/<night>/reduced_py/
#     Each night-side's products and run log, and with --display its PNG and GIF views.
# Exit status
#     0 when every listed night-side was done (or listed, with DRY_RUN=1); 1 when one failed or the
#     script stopped early.
set -euo pipefail

ARCHIVE="${ARCHIVE:-/mnt/RAID64TB/NOMIC}"
REPO="${REPO:-/mnt/RAID64TB/reduce_nomic}"
PY="${PY:-${HOME:?}/venvs/reduce_nomic/bin/python}"
WORKERS="${WORKERS:-64}"
DRY_RUN="${DRY_RUN:-0}"
NEED=de3202c
BATCH="${ARCHIVE:?}/_batch/2026-11"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"

case "${WORKERS}" in ''|*[!0-9]*|0) echo "WORKERS must be a positive whole number"; exit 1 ;; esac
case "${DRY_RUN}" in 0|1) ;; *) echo "DRY_RUN must be 0 or 1"; exit 1 ;; esac
[ -x "${PY:?}" ] || { echo "no interpreter at ${PY}"; exit 1; }
[ -f "${BATCH:?}/plan.csv" ] || { echo "no plan at ${BATCH}/plan.csv"; exit 1; }
[ -f "${BATCH:?}/preflight.csv" ] || { echo "no preflight at ${BATCH}/preflight.csv"; exit 1; }
[ -f "${REPO:?}/tools/batch_reduce.py" ] || { echo "no batch tool at ${REPO}/tools/batch_reduce.py"; exit 1; }
[ -f "${HERE:?}/batch_states.py" ] || { echo "no batch_states.py beside this script"; exit 1; }
command -v ionice > /dev/null || { echo "ionice (util-linux) is not installed"; exit 1; }
git -C "${REPO:?}" cat-file -e "${NEED:?}^{commit}" 2> /dev/null \
    && git -C "${REPO:?}" merge-base --is-ancestor "${NEED:?}" HEAD \
    || { echo "${REPO} does not hold ${NEED}; update it first: git -C ${REPO} pull --ff-only origin main"; exit 1; }
pkg="$(cd / && "${PY:?}" -c 'import os, reduce_nomic; print(os.path.dirname(os.path.realpath(reduce_nomic.__file__)))')"
[ "${pkg}" = "$(realpath "${REPO:?}/reduce_nomic")" ] \
    || { echo "${PY} imports reduce_nomic from ${pkg}, not from ${REPO}"; exit 1; }

RUN_DIR="${BATCH:?}/rest_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "${RUN_DIR:?}"
LOG="${RUN_DIR:?}/launcher.log"
say() { printf '%s %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*" | tee -i -a "${LOG:?}"; }

say "run_batch_rest.sh: reduce_nomic $(git -C "${REPO:?}" rev-parse --short HEAD) at ${REPO}, ${WORKERS} workers at nice 10, dry run ${DRY_RUN}"
say "to stop once the night-side in progress is done: touch ${RUN_DIR}/STOP_AFTER_CURRENT"
"${PY:?}" "${HERE:?}/batch_states.py" "${ARCHIVE:?}" "${BATCH:?}/plan.csv" "${BATCH:?}/plan_log.csv" \
    "${BATCH:?}/preflight.csv" "${RUN_DIR:?}" --id-prefix main_ 2>&1 | tee -i -a "${LOG:?}"
mapfile -t ids < "${RUN_DIR:?}/todo_ids.txt"
if [ "${#ids[@]}" -eq 0 ]; then
    say "nothing to do"
    exit 0
fi

extra=(--display)
[ "${DRY_RUN}" = 0 ] || extra+=(--dry-run)
stop=0
trap 'stop=1' INT
failed=()
started=0
for id in "${ids[@]}"; do
    if [ -e "${RUN_DIR:?}/STOP_AFTER_CURRENT" ]; then
        say "STOP_AFTER_CURRENT found: stopping before ${id}"
        stop=1
        break
    fi
    started=$((started + 1))
    say "[${started}/${#ids[@]}] ${id}"
    if ! nice -n 10 ionice -c2 -n7 "${PY:?}" "${REPO:?}/tools/batch_reduce.py" "${BATCH:?}/plan.csv" "${ARCHIVE:?}" \
            --work "${BATCH:?}/work" --workers "${WORKERS}" "${extra[@]}" --only "${id}" 2>&1 | tee -i -a "${LOG:?}"; then
        failed+=("${id}")
    fi
    if [ "${stop}" = 1 ]; then
        say "interrupted: stopping after ${id}"
        break
    fi
done
trap - INT

if [ "${#failed[@]}" -gt 0 ]; then
    printf '%s\n' "${failed[@]}" > "${RUN_DIR:?}/failed_ids.txt"
    say "not done: ${failed[*]}"
fi
say "end: ${started} of ${#ids[@]} started, ${#failed[@]} not done"
if [ "${#failed[@]}" -eq 0 ] && [ "${stop}" = 0 ]; then
    exit 0
fi
exit 1
