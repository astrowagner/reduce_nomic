#!/usr/bin/env bash
# Check new runs' klip-tpe command lines and the cards and workers they settle to, without running anything.
#
# Usage: [PY=python3] check_run_scripts.sh KT_SRC OUT_DIR SCRIPT [SCRIPT ...] -- [EXTRA_ARG ...]
#
# Each run or smoke script (made by tools/klip_tpe_inputs.py) runs with KT pointing at a stub interpreter,
# which writes its arguments NUL-separated and exits, so the script's exact command line, EXTRA_ARGs included
# (the scripts pass "$@" on), lands in a file and no run starts.  That line is then parsed by KT_SRC's own
# parser (analysis/procyon3-4_2026-11/parse_check.py) and settled as a new run's cards and workers
# (analysis/procyon7-8_2026-11/sim_card_for_run.py, patrick stood in for: a card present and --workers auto
# at 96).  A script refuses to run when its run directory exists, so its paths must not exist where this runs.
#
# Arguments
#   KT_SRC     directory holding the klip_tpe package of the commit the runs will use
#   OUT_DIR    folder for the results, made if missing
#   SCRIPT     run or smoke scripts; each one's files are named <folder>_<script stem>
#   EXTRA_ARG  arguments appended to every command line, as Kevin types them after the script
#
# Environment
#   PY         Python with klip-tpe's dependencies (default python3)
#
# Writes
#   OUT_DIR/<name>.args       the captured command line, NUL-separated
#   OUT_DIR/<name>_parse.txt  the settings it parses to
#   OUT_DIR/<name>_card.txt   the settled cards and workers, or klip-tpe's refusal and the exit status
#   OUT_DIR/stub/             the stub interpreter (python, klip-tpe)
#
# Exit status: 0 when every capture, parse and settling ran, 1 on a usage error, a name in use, a capture that
# wrote nothing or a parse that failed.
set -euo pipefail

if [ "$#" -lt 4 ]; then
    sed -n '2,32p' "$0"
    exit 1
fi
KT_SRC="$1"; OUT="$2"
shift 2
scripts=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    scripts+=("$1"); shift
done
[ "$#" -gt 0 ] && shift          # the "--"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
RN="$(cd "${HERE:?}/../.." && pwd)"
PARSE="${RN:?}/analysis/procyon3-4_2026-11/parse_check.py"
SIM="${RN:?}/analysis/procyon7-8_2026-11/sim_card_for_run.py"
[ -d "${KT_SRC:?}/klip_tpe" ] || { echo "${KT_SRC} holds no klip_tpe package"; exit 1; }
[ "${#scripts[@]}" -gt 0 ] || { echo "no scripts given"; exit 1; }
mkdir -p "${OUT:?}/stub"
printf '#!/usr/bin/env bash\nprintf "%%s\\0" "$@" > "${ARGS_OUT:?}"\n' > "${OUT:?}/stub/python"
printf '#!/usr/bin/env bash\necho "stub klip-tpe: not to be run"; exit 1\n' > "${OUT:?}/stub/klip-tpe"
chmod +x "${OUT:?}/stub/python" "${OUT:?}/stub/klip-tpe"

for s in "${scripts[@]}"; do
    [ -f "${s:?}" ] || { echo "${s} is not there"; exit 1; }
    folder="$(basename "$(dirname "$(dirname "${s:?}")")")"
    stem="$(basename "${s:?}" .sh)"
    name="${folder:?}_${stem:?}"
    for f in "${OUT:?}/${name:?}.args" "${OUT:?}/${name:?}_parse.txt" "${OUT:?}/${name:?}_card.txt"; do
        [ ! -e "${f:?}" ] || { echo "${f} exists"; exit 1; }
    done
    ARGS_OUT="${OUT:?}/${name:?}.args" KT="${OUT:?}/stub/klip-tpe" WORKERS=auto bash "${s:?}" "$@"
    [ -s "${OUT:?}/${name:?}.args" ] || { echo "the capture of ${s} wrote nothing"; exit 1; }
    "${PY:?}" "${PARSE:?}" --kt-src "${KT_SRC:?}" "${OUT:?}/${name:?}.args" > "${OUT:?}/${name:?}_parse.txt" 2>&1 || {
        echo "${s}: the command line does not parse (${OUT}/${name}_parse.txt)"; exit 1; }
    set +e
    "${PY:?}" "${SIM:?}" --kt-src "${KT_SRC:?}" --parse-check "${PARSE:?}" "${OUT:?}/${name:?}.args" \
        > "${OUT:?}/${name:?}_card.txt" 2>&1
    status=$?
    set -e
    echo "exit status: ${status}" >> "${OUT:?}/${name:?}_card.txt"
    echo "== ${name}"
    cat "${OUT:?}/${name:?}_parse.txt" "${OUT:?}/${name:?}_card.txt"
done
