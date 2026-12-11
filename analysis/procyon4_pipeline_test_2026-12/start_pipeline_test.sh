#!/usr/bin/env bash
# Start one run of the Procyon_4 pipeline test once the 5 + 6 joint run has finished; one terminal for each run.
#
# usage: bash start_pipeline_test.sh pynomic_sameframes   (Vivek's frames, binned as the port bins ours, on Alice)
#        bash start_pipeline_test.sh reduce_nomic         (the port's frames, on Kim)
#        bash start_pipeline_test.sh pynomic              (Vivek's frames through our pre-clean; set aside 10:33 MST)
#
# Kevin, 2026-12-11 08:08 MST: "After this run is done, Vivek and I want to run a test. His pre-processed pyNOMIC
# reduction is in /mnt/RAID64TB/NOMIC/Procyon_4_pyNOMIC_test. I want to run the same KLIP-TPE optimization setup on
# those frames, and on our reduce_nomic_py version of Procyon_4. Please set that up to run once this final grid on 5
# and 6 is done." His choices: pyNOMIC's frames go through the port's steps after centering; the 5 + 6 set-up
# (build_inputs_pipeline_test.sh); both runs at once, a card each and half the CPU each (46 worker threads and the
# card's lane, where the 5 + 6 run has 92 and both cards' lanes). At 10:33 MST: "I want the pre-clean to reject
# the same frames for each if possible", and pyNOMIC's PSF template from the same bins as ours: the set
# pynomic_sameframes bins pyNOMIC's frames with the frame record of a second port reduction of Procyon_4
# (rerun_port_record_frames.sh), its pre-clean decisions, its bins and its IDL clean.
#
# Steps, each skipped when what it makes is there already:
#   1. pynomic only, right away: convert pyNOMIC's frames into port products at low priority
#      (prepare_pynomic_products.sh), Procyon_20211220_pyNOMIC/reduced_py/. pynomic_sameframes: wait until the
#      port's second reduction (PORT_RERUN) has finished and found every product identical to the Nov 21 ones,
#      stopping if it failed, then convert with --same-frames-as into Procyon_20211220_pyNOMIC_sameframes/.
#   2. Build the input set, <FOLDER>/klip_tpe/inputs_pipeline_test/ with run_, run_..._smoke and resume_ scripts
#      (build_inputs_pipeline_test.sh).
#   3. Check it (qa_inputs_pipeline_test.py), against the other set when that one is built; stop on a failed gate.
#   4. Wait until the 5 + 6 run has ended: nobody holds its run lock on two looks POLL seconds apart. Stop, starting
#      nothing, when it ended without final_results.json (stopped or crashed).
#   5. The smoke test (10 evaluations on the first annulus), then the run, each with the card (--gpu-device),
#      --batch auto and WORKERS worker threads, PYTHONUNBUFFERED=1 and tee -i -a into its log in the night's
#      klip_tpe/, so that one Ctrl-C stops it cleanly. A Ctrl-C at any step stops this script.
#
# Parameters
# ----------
# pynomic_sameframes | reduce_nomic | pynomic : str
#     The input set: Procyon_20211220_pyNOMIC_sameframes or Procyon_20211220_pyNOMIC on Alice, or Procyon_20211220
#     on Kim.
# KT : environment variable, path, default /home/wagner/venvs/klip-tpe-f3e28b9/bin/klip-tpe
#     klip-tpe of the virtual environment the runs use (f3e28b9, as the 5 + 6 run).
# PY_PORT : environment variable, path, default /home/wagner/venvs/reduce_nomic/bin/python
#     Python with numpy, scipy and astropy, for the conversion, the input build and the check.
# WORKERS : environment variable, int, default 46
#     The run's worker budget, threads (--workers): half of patrick's 96 cores less the card's lane.
# GPU : environment variable, str, default the set's card
#     The card's UUID: Alice GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e, Kim GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a.
# POLL : environment variable, int, default 60
#     Seconds between looks at the 5 + 6 run.
# CONVERT_WORKERS, NICE : environment variables, int, default 8 and 10
#     The conversion's processes and niceness (step 1).
# QA_OPTS : environment variable, str, default empty
#     More options for the check, such as --center-tol 2 (tests give --frames and --rotation).
# ARCHIVE : environment variable, path, default /mnt/RAID64TB/NOMIC
#     NOMIC archive root.
# WAIT_FOR : environment variable, path, default $ARCHIVE/Procyon_20220115-20220116/klip_tpe/run_adi6B
#     The run to wait for.
# OUT : environment variable, path, default $ARCHIVE/_analysis/procyon4_pipeline_test_2026-12
#     Folder of this script's log, the conversion's log and the check's reports.
# PORT_RERUN : environment variable, path, default $OUT/port_rerun_de3202c
#     The port's second reduction with the frame record (rerun_port_record_frames.sh) [pynomic_sameframes].
# CONVERT_ARGS : environment variable, str, default empty
#     More converter arguments (tests give --set KEY=JSON) [pynomic_sameframes].
#
# Returns
# -------
# $ARCHIVE/<FOLDER>/klip_tpe/run_pipeline_test/ and run_pipeline_test.log : folder, file
#     The run and its log; the smoke test's smoke_pipeline_test/ and smoke_pipeline_test.log beside them.
# $ARCHIVE/<FOLDER>/klip_tpe/inputs_pipeline_test/, run_pipeline_test.sh, run_pipeline_test_smoke.sh and
# resume_pipeline_test.sh : folder, files
#     The input set and its scripts [step 2, when they were not there].
# $ARCHIVE/Procyon_20211220_pyNOMIC/reduced_py/ : folder
#     The pyNOMIC frames' port products [pynomic, step 1].
# $ARCHIVE/Procyon_20211220_pyNOMIC_sameframes/reduced_py/ and $OUT/sameframes/prepare_pynomic_products.log : folder, file
#     The pyNOMIC frames binned as the port's [pynomic_sameframes, step 1].
# $OUT/start_pipeline_test_<set>.log, $OUT/qa_inputs_<set>_<time>.txt and .json : files
#     This script's steps, the build's output, and the check's reports.
# exit status
#     The run's, or 1 when a step stops it, 2 on a usage error.
set -euo pipefail

SET="${1:-}"
case "${SET}" in
    pynomic)      FOLDER=Procyon_20211220_pyNOMIC; OTHER=Procyon_20211220; CARD=Alice
                  GPU="${GPU:-GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e}" ;;
    pynomic_sameframes)
                  FOLDER=Procyon_20211220_pyNOMIC_sameframes; OTHER=Procyon_20211220; CARD=Alice
                  GPU="${GPU:-GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e}" ;;
    reduce_nomic) FOLDER=Procyon_20211220; OTHER=Procyon_20211220_pyNOMIC_sameframes; CARD=Kim
                  GPU="${GPU:-GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a}" ;;
    *) awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; exit 2 ;;
esac
ARCHIVE="${ARCHIVE:-/mnt/RAID64TB/NOMIC}"
KT="${KT:-/home/wagner/venvs/klip-tpe-f3e28b9/bin/klip-tpe}"
PY_PORT="${PY_PORT:-/home/wagner/venvs/reduce_nomic/bin/python}"
WORKERS="${WORKERS:-46}"
POLL="${POLL:-60}"
WAIT_FOR="${WAIT_FOR:-${ARCHIVE}/Procyon_20220115-20220116/klip_tpe/run_adi6B}"
OUT="${OUT:-${ARCHIVE}/_analysis/procyon4_pipeline_test_2026-12}"
PORT_RERUN="${PORT_RERUN:-${OUT}/port_rerun_de3202c}"
TAG=pipeline_test
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
KDIR="${ARCHIVE:?}/${FOLDER:?}/klip_tpe"
SETDIR="${KDIR:?}/inputs_${TAG:?}"
OTHERDIR="${ARCHIVE:?}/${OTHER:?}/klip_tpe/inputs_${TAG:?}"
mkdir -p "${OUT:?}"
WLOG="${OUT:?}/start_pipeline_test_${SET:?}.log"

say() {
    # Print a line with the time and the set, and add it to this script's log.
    echo "$(date '+%F %T') [${SET}] $*" | tee -a "${WLOG:?}"
}

# ---- what every step needs, checked before any wait
case "${WORKERS:?}${POLL:?}" in
    *[!0-9]*) say "WORKERS and POLL must be whole numbers"; exit 1 ;;
esac
command -v flock > /dev/null || { say "flock (util-linux) is not installed"; exit 1; }
[ -x "${KT:?}" ] && [ -x "$(dirname "${KT:?}")/python" ] || { say "KT=${KT} is not a virtual environment's klip-tpe"; exit 1; }
[ -x "${PY_PORT:?}" ] || { say "PY_PORT=${PY_PORT} is not there"; exit 1; }
[ -d "${WAIT_FOR:?}" ] || { say "${WAIT_FOR} is not there"; exit 1; }
[ -e "${WAIT_FOR:?}/run.lock" ] || [ -e "${WAIT_FOR:?}/final_results.json" ] \
    || { say "${WAIT_FOR} has neither run.lock nor final_results.json"; exit 1; }
[ ! -e "${KDIR:?}/run_${TAG:?}" ] || { say "${KDIR}/run_${TAG} exists: resume it with resume_${TAG}.sh"; exit 1; }
if command -v nvidia-smi > /dev/null 2>&1; then
    cards="$(nvidia-smi -L || true)"
    case "${cards}" in
        *"${GPU:?}"*) ;;
        *) say "nvidia-smi does not list ${GPU}"; exit 1 ;;
    esac
fi
say "start: ${FOLDER} on ${CARD} (${GPU}), ${WORKERS} worker threads, klip-tpe ${KT}; waits for ${WAIT_FOR}"

# ---- 1. pyNOMIC's frames into port products
if [ "${SET}" = pynomic ]; then
    SUMMARY="${ARCHIVE:?}/${FOLDER:?}/reduced_py/${FOLDER:?}_left_summary.json"
    if [ -e "${SUMMARY:?}" ]; then
        say "1. port products of pyNOMIC's frames made before (${SUMMARY})"
    else
        say "1. converting pyNOMIC's frames (${CONVERT_WORKERS:-8} processes at nice ${NICE:-10}; log ${OUT}/prepare_pynomic_products.log)"
        if ! PY="${PY_PORT:?}" WORKERS="${CONVERT_WORKERS:-8}" NICE="${NICE:-10}" ARCHIVE="${ARCHIVE:?}" LOG_DIR="${OUT:?}" \
                bash "${HERE:?}/prepare_pynomic_products.sh"; then
            say "the conversion failed (${OUT}/prepare_pynomic_products.log): stopping"; exit 1
        fi
        [ -e "${SUMMARY:?}" ] || { say "the conversion wrote no ${SUMMARY}: stopping"; exit 1; }
    fi
fi

if [ "${SET}" = pynomic_sameframes ]; then
    SUMMARY="${ARCHIVE:?}/${FOLDER:?}/reduced_py/${FOLDER:?}_left_summary.json"
    if [ -e "${SUMMARY:?}" ]; then
        say "1. pyNOMIC's frames binned as the port's, made before (${SUMMARY})"
    else
        [ -d "${PORT_RERUN:?}" ] \
            || { say "no ${PORT_RERUN}: run rerun_port_record_frames.sh first (or set PORT_RERUN)"; exit 1; }
        say "1. waiting for the port's second reduction to finish and compare (${PORT_RERUN}), a look every ${POLL} s"
        looks=0
        while :; do
            reports=("${PORT_RERUN:?}"/compare_*.json)
            [ ! -e "${reports[0]}" ] || break
            if grep -q -e "Traceback" -e "KeyboardInterrupt" -e "the products differ" -e "wrote no" \
                    "${PORT_RERUN:?}/rerun.log" 2> /dev/null; then
                say "the port's second reduction failed (${PORT_RERUN}/rerun.log): stopping"; exit 1
            fi
            if [ $((looks % 10)) -eq 0 ]; then
                last="$(tail -n 1 "${PORT_RERUN:?}/rerun.log" 2> /dev/null | cut -c1-160 || true)"
                say "   the second reduction is going: ${last:-no log yet}"
            fi
            looks=$((looks + 1))
            sleep "${POLL:?}"
        done
        n_rep="${#reports[@]}"
        if ! "${PY_PORT:?}" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["identical"] else 1)' \
                "${reports[$((n_rep - 1))]}"; then
            say "the second reduction's products differ from the Nov 21 ones (${reports[$((n_rep - 1))]}): stopping"; exit 1
        fi
        for cn in 1 2; do
            [ -s "${PORT_RERUN:?}/reduced_py/Procyon_20211220_left_frames${cn:?}.csv" ] \
                || { say "no frame record ${PORT_RERUN}/reduced_py/Procyon_20211220_left_frames${cn}.csv: stopping"; exit 1; }
        done
        say "   every product identical; converting pyNOMIC's frames in the port's bins (${CONVERT_WORKERS:-8} processes at nice ${NICE:-10}; log ${OUT}/sameframes/prepare_pynomic_products.log)"
        read -r -a convert_args <<< "${CONVERT_ARGS:-}"
        if ! PY="${PY_PORT:?}" WORKERS="${CONVERT_WORKERS:-8}" NICE="${NICE:-10}" ARCHIVE="${ARCHIVE:?}" \
                LOG_DIR="${OUT:?}/sameframes" OUT_NIGHT="${FOLDER:?}" \
                bash "${HERE:?}/prepare_pynomic_products.sh" -- --same-frames-as "${PORT_RERUN:?}/reduced_py" \
                "${convert_args[@]}"; then
            say "the conversion failed (${OUT}/sameframes/prepare_pynomic_products.log): stopping"; exit 1
        fi
        [ -e "${SUMMARY:?}" ] || { say "the conversion wrote no ${SUMMARY}: stopping"; exit 1; }
    fi
fi

# ---- 2. the input set
if [ -e "${SETDIR:?}/manifest.json" ] && [ -e "${KDIR:?}/run_${TAG:?}.sh" ] && [ -e "${KDIR:?}/run_${TAG:?}_smoke.sh" ]; then
    say "2. input set built before (${SETDIR})"
elif [ -e "${SETDIR:?}" ] || [ -e "${KDIR:?}/run_${TAG:?}.sh" ]; then
    say "${SETDIR} or its scripts are there without the rest (a build cut short?): move them to _to_delete/ and start again"
    exit 1
else
    say "2. building the input set ${SETDIR}"
    if ! ARCHIVE="${ARCHIVE:?}" COMMAND_ARCHIVE="${ARCHIVE:?}" PY="${PY_PORT:?}" TAG="${TAG:?}" \
            bash "${HERE:?}/build_inputs_pipeline_test.sh" "${SET:?}" 2>&1 | tee -a "${WLOG:?}"; then
        say "the input build failed: stopping"; exit 1
    fi
    [ -e "${SETDIR:?}/manifest.json" ] && [ -e "${KDIR:?}/run_${TAG:?}.sh" ] && [ -e "${KDIR:?}/run_${TAG:?}_smoke.sh" ] \
        || { say "the build wrote no complete input set (a cube with too few frames?): stopping"; exit 1; }
fi

# ---- 3. the check
qa=("${SETDIR:?}" --out "${OUT:?}/qa_inputs_${SET:?}")
if [ -e "${OTHERDIR:?}/manifest.json" ]; then
    qa+=(--compare "${OTHERDIR:?}")
fi
read -r -a qa_opts <<< "${QA_OPTS:-}"
say "3. checking the input set"
if ! "${PY_PORT:?}" "${HERE:?}/qa_inputs_pipeline_test.py" "${qa[@]}" "${qa_opts[@]}" 2>&1 | tee -a "${WLOG:?}"; then
    say "the input set failed a gate (${OUT}/qa_inputs_${SET}_*.txt): not starting"; exit 1
fi

# ---- 4. wait for the 5 + 6 run
lock_state() {
    # 0 when nobody holds the run's lock (or it has none), 3 while a writer holds it, else flock's error.
    [ -e "${WAIT_FOR:?}/run.lock" ] || return 0
    flock --nonblock --shared --conflict-exit-code 3 "${WAIT_FOR:?}/run.lock" true
}
say "4. waiting for the 5 + 6 run to end, a look every ${POLL} s"
free=0
looks=0
while :; do
    set +e
    lock_state
    st=$?
    set -e
    case "${st}" in
        0) free=$((free + 1)) ;;
        3) free=0 ;;
        *) say "flock could not test ${WAIT_FOR}/run.lock (status ${st}): stopping"; exit 1 ;;
    esac
    [ "${free}" -lt 2 ] || break
    if [ "${st}" -eq 3 ] && [ $((looks % 30)) -eq 0 ]; then
        stage="$(grep -o -m 1 '"stage": "[^"]*"' "${WAIT_FOR:?}/heartbeat.json" 2> /dev/null || true)"
        say "   the 5 + 6 run is going: ${stage:-no heartbeat}"
    fi
    looks=$((looks + 1))
    sleep "${POLL:?}"
done
[ -e "${WAIT_FOR:?}/final_results.json" ] \
    || { say "the 5 + 6 run ended without final_results.json (stopped or crashed?): starting nothing"; exit 1; }
say "   the 5 + 6 run has finished"

# ---- 5. smoke test, then the run
cd "${KDIR:?}"
export KT WORKERS
export PYTHONUNBUFFERED=1
extra=(--gpu-device "${GPU:?}" --batch auto)
SMOKE_LOG="smoke_${TAG:?}.log"
RUN_LOG="run_${TAG:?}.log"
if [ -e "smoke_${TAG:?}" ]; then
    if [ -e "${SMOKE_LOG:?}" ] && grep -q '^run complete:' "${SMOKE_LOG:?}"; then
        say "5. smoke test finished before (${KDIR}/smoke_${TAG})"
    else
        say "${KDIR}/smoke_${TAG} is there without a finished smoke test: move it to _to_delete/ and start again"; exit 1
    fi
else
    n0=0
    [ ! -e "${SMOKE_LOG:?}" ] || n0="$(wc -l < "${SMOKE_LOG:?}")"
    say "5. smoke test (log ${KDIR}/${SMOKE_LOG})"
    if ! bash "run_${TAG:?}_smoke.sh" "${extra[@]}" 2>&1 | tee -i -a "${SMOKE_LOG:?}"; then
        say "the smoke test failed (${KDIR}/${SMOKE_LOG}): not starting the run"; exit 1
    fi
    awk -v n0="${n0:?}" 'NR > n0 && /^run complete:/ {f = 1} END {exit !f}' "${SMOKE_LOG:?}" \
        || { say "the smoke test did not finish (${KDIR}/${SMOKE_LOG}): not starting the run"; exit 1; }
fi
[ ! -e "run_${TAG:?}" ] || { say "${KDIR}/run_${TAG} exists: resume it with resume_${TAG}.sh"; exit 1; }
say "   starting the run ${KDIR}/run_${TAG} (log ${KDIR}/${RUN_LOG})"
set +e
bash "run_${TAG:?}.sh" "${extra[@]}" 2>&1 | tee -i -a "${RUN_LOG:?}"
st=$?
set -e
say "   the run ended, status ${st}"
exit "${st}"
