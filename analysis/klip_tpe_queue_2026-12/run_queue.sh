#!/usr/bin/env bash
# Run KLIP-TPE runs one after another on one card, from a queue file that is read afresh before each run.
#
# Usage: KT=/home/wagner/venvs/klip-tpe-945cbc8/bin/klip-tpe CARD=alice [WORKERS=46] [BATCH=auto] \
#        [EXTRA_ARGS="--score-threads 4"] bash run_queue.sh QUEUE_FILE
#
# Each line of QUEUE_FILE names a run as "FOLDER TAG"; blank lines and lines starting with # are skipped.
# FOLDER is a folder of the archive whose klip_tpe/ holds run_<TAG>.sh, run_<TAG>_smoke.sh and resume_<TAG>.sh
# (made by tools/klip_tpe_inputs.py; their commands carry --show, so each run opens its live window). Before
# each run the queue:
#
# * stops if the file STOP_AFTER_CURRENT is in the queue file's folder (touch it to end the queue once the run
#   in progress has finished; move it away before starting the queue again);
# * reads the queue file again, so that lines can be added while it runs, and takes the first line whose run
#   has not finished (no final_results.json in klip_tpe/run_<TAG>/):
#   - a run folder whose run.lock someone holds (a run started by hand or by another queue): waits until the
#     lock is free, looking every POLL seconds and printing a line every 30 min, then goes on if the run
#     finished and stops if not;
#   - a run folder without final_results.json whose lock nobody holds: stops (resume the run with
#     resume_<TAG>.sh, then start the queue again);
#   - otherwise the smoke test (skipped when klip_tpe/smoke_<TAG>/ is there), then the run, each with
#     --gpu-device <the card's UUID> --batch <BATCH> and EXTRA_ARGS appended and WORKERS in the environment.
#     Their output also
#     goes to smoke_<TAG>.log and run_<TAG>.log beside the scripts. A smoke test or run that fails, or a run
#     that ends without final_results.json, stops the queue;
# * ends when every line's run has finished.
#
# One Ctrl-C stops the run in progress cleanly (klip-tpe keeps its checkpoint) and the queue with it.
#
# Parameters
# ----------
# QUEUE_FILE : path
#     The queue, one "FOLDER TAG" line per run, in the order to run them.
# KT : environment variable, path
#     The klip-tpe executable of the pinned clone's virtual environment.
# CARD : environment variable
#     alice (GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e), kim (GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a), or a
#     card's UUID as nvidia-smi -L shows it.
# WORKERS : environment variable, default 46
#     klip-tpe's worker budget for each run and smoke test: half of patrick's 96 threads, so that two queues
#     can run at once, one per card. A small number, such as 2, leaves the CPU nearly free: with the card
#     on the side (klip-tpe's default placement) the card takes nearly all the trials, and also the jobs of
#     the stages outside the search, which under --gpu-place whole stay on the CPU workers alone.
# BATCH : environment variable, default auto
#     klip-tpe's --batch: the CPU workers' trials in flight, a number or auto (8 to 64, moved every 25
#     trials). 1 keeps a single trial on a small CPU budget, so an annulus' search does not end waiting
#     for many slow CPU trials. The card's lane keeps its own queue (--gpu-queue).
# EXTRA_ARGS : environment variable, default empty
#     Further klip-tpe options for every smoke test and run, split on spaces, such as "--score-threads 4"
#     (at most 4 threads scoring draws at once). Kevin, 2026-12-17 23:14 MST: "resume but only on the
#     cards and with minimal cpu use".
# ARCHIVE : environment variable, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive.
# POLL : environment variable, default 60
#     Seconds between looks at a held run lock.
#
# Returns
# -------
# klip_tpe/smoke_<TAG>/, klip_tpe/run_<TAG>/ : folders
#     Each smoke test and run, in its folder's klip_tpe/.
# klip_tpe/smoke_<TAG>.log, klip_tpe/run_<TAG>.log : files
#     Their terminal output, appended.
# queue.log : file
#     The queue's own lines, appended, beside QUEUE_FILE.
# exit status
#     0 when every run has finished or STOP_AFTER_CURRENT stopped the queue, 1 when the queue stopped on a
#     problem, 2 for bad arguments.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' >&2; exit 2; }
[ "$#" -eq 1 ] || usage
QUEUE="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
[ -f "${QUEUE:?}" ] || { echo "${QUEUE} is not a file" >&2; exit 2; }
QDIR="$(dirname "${QUEUE:?}")"
KT="${KT:?set KT to the klip-tpe executable of the pinned clone}"
CARD="${CARD:?set CARD to alice, kim or a card UUID}"
export KT
export WORKERS="${WORKERS:-46}"
BATCH="${BATCH:-auto}"
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
export PYTHONUNBUFFERED=1
ARCHIVE="${ARCHIVE:-/mnt/RAID64TB/NOMIC}"
POLL="${POLL:-60}"
STOP="${QDIR:?}/STOP_AFTER_CURRENT"
LOG="${QDIR:?}/queue.log"
case "${CARD,,}" in
    alice) UUID=GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e ;;
    kim)   UUID=GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a ;;
    gpu-*) UUID="${CARD}" ;;
    *) echo "CARD is alice, kim or a UUID, not ${CARD}" >&2; exit 2 ;;
esac
[ -x "${KT:?}" ] || { echo "${KT} is not an executable" >&2; exit 2; }
command -v flock > /dev/null || { echo "flock (util-linux) is not installed" >&2; exit 2; }
[[ "${POLL}" =~ ^[0-9]+$ ]] && [ "${POLL}" -ge 1 ] || { echo "POLL must be a whole number of seconds" >&2; exit 2; }

say() { echo "$(date '+%F %T %Z') [${CARD}] $*" | tee -a "${LOG:?}"; }

exec 9> "${QDIR:?}/queue.lock"
flock --nonblock 9 || { echo "another queue holds ${QDIR}/queue.lock; one queue per folder" >&2; exit 1; }

lock_state() {
    # 0 when nobody holds the run's lock (or it has none), 3 while a writer holds it, else flock's error.
    [ -e "${1:?}/run.lock" ] || return 0
    flock --nonblock --shared --conflict-exit-code 3 "${1:?}/run.lock" true
}

next_entry() {
    # Print the first "FOLDER TAG" of the queue whose run has not finished; nothing when all have.
    local folder tag rest
    while read -r folder tag rest; do
        case "${folder}" in ''|'#'*) continue ;; esac
        if [ -z "${tag}" ] || [ -n "${rest}" ]; then
            echo "BAD ${folder} ${tag} ${rest}"; return 0
        fi
        [ -f "${ARCHIVE:?}/${folder}/klip_tpe/run_${tag}/final_results.json" ] && continue
        echo "${folder} ${tag}"; return 0
    done < "${QUEUE:?}"
}

say "queue ${QUEUE}: card ${UUID}, WORKERS=${WORKERS}, BATCH=${BATCH}, EXTRA_ARGS=${EXTRA_ARGS:-}, KT=${KT}"
while true; do
    if [ -e "${STOP:?}" ]; then
        say "${STOP} is there: stopping"
        exit 0
    fi
    entry="$(next_entry)"
    if [ -z "${entry}" ]; then
        say "every run in the queue has finished"
        exit 0
    fi
    case "${entry}" in BAD*) say "a line of the queue is not \"FOLDER TAG\": ${entry#BAD }"; exit 1 ;; esac
    read -r FOLDER TAG <<< "${entry}"
    case "${FOLDER}${TAG}" in *[!A-Za-z0-9_.-]*) say "unexpected characters in ${FOLDER} ${TAG}"; exit 1 ;; esac
    D="${ARCHIVE:?}/${FOLDER:?}/klip_tpe"
    RUN="${D:?}/run_${TAG:?}"
    for s in "run_${TAG}.sh" "run_${TAG}_smoke.sh" "resume_${TAG}.sh"; do
        [ -f "${D:?}/${s:?}" ] || { say "${D}/${s} is not there: stopping"; exit 1; }
    done
    if [ -e "${RUN:?}" ]; then
        st=0; lock_state "${RUN:?}" || st=$?
        case "${st}" in
            0) say "${RUN} is there without final_results.json: resume it with resume_${TAG}.sh, then start the queue again"
               exit 1 ;;
            3) say "${FOLDER} ${TAG} is running elsewhere: waiting for it to end"
               waited=0
               while true; do
                   sleep "${POLL:?}"; waited=$((waited + POLL))
                   st=0; lock_state "${RUN:?}" || st=$?
                   [ "${st}" -eq 3 ] || break
                   if [ $((waited % 1800)) -lt "${POLL}" ]; then say "still waiting for ${FOLDER} ${TAG}"; fi
               done
               [ "${st}" -eq 0 ] || { say "flock could not test ${RUN}/run.lock (status ${st}): stopping"; exit 1; }
               if [ -f "${RUN:?}/final_results.json" ]; then
                   say "${FOLDER} ${TAG} finished elsewhere"
                   continue
               fi
               say "${FOLDER} ${TAG} ended without final_results.json: stopping"
               exit 1 ;;
            *) say "flock could not test ${RUN}/run.lock (status ${st}): stopping"; exit 1 ;;
        esac
    fi
    cd "${D:?}"
    if [ -e "${D:?}/smoke_${TAG:?}" ]; then
        say "${FOLDER} smoke_${TAG} is there: smoke test skipped"
    else
        say "smoke test ${FOLDER} ${TAG}"
        st=0
        bash "${D:?}/run_${TAG:?}_smoke.sh" --gpu-device "${UUID:?}" --batch "${BATCH:?}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -i -a "${D:?}/smoke_${TAG:?}.log" || st=$?
        [ "${st}" -eq 0 ] || { say "smoke test ${FOLDER} ${TAG} failed (status ${st}): stopping"; exit 1; }
    fi
    say "starting ${FOLDER} ${TAG}"
    st=0
    bash "${D:?}/run_${TAG:?}.sh" --gpu-device "${UUID:?}" --batch "${BATCH:?}" ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee -i -a "${D:?}/run_${TAG:?}.log" || st=$?
    if [ "${st}" -ne 0 ] || [ ! -f "${RUN:?}/final_results.json" ]; then
        say "${FOLDER} ${TAG} ended without final_results.json (status ${st}): stopping; resume it with resume_${TAG}.sh"
        exit 1
    fi
    say "${FOLDER} ${TAG} finished"
done
