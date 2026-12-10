#!/usr/bin/env bash
# Check a resume script's klip-tpe command line and the cards it settles to, without running anything.
#
# Usage: [PY=python3] check_resume_cards.sh KT_SRC RESUME_SCRIPT CARD_JSON OUT_DIR LABEL [EXTRA_ARG ...]
#
# The resume script runs with KT pointing at a stub interpreter, which writes its arguments NUL-separated
# and exits, so the script's exact command line, EXTRA_ARGs included (the script passes "$@" on), lands in
# a file and no search starts.  That command line is then parsed by KT_SRC's own parser
# (analysis/procyon3-4_2026-11/parse_check.py) and its cards and workers settled against the run's
# card.json (analysis/procyon7-8_2026-11/sim_card_for_run.py, patrick stood in for: a card present and
# --workers auto at 96).  The resume script's guards check its run directory for checkpoint.json and
# final_results.json, so RESUME_SCRIPT must sit where those paths resolve, a copy staged from patrick
# with the run's checkpoint.json staged beside its card.json.
#
# Arguments
#   KT_SRC         directory holding the klip_tpe package of the commit the resume will run
#   RESUME_SCRIPT  the resume script (made by tools/klip_tpe_inputs.py)
#   CARD_JSON      the run's card.json, the cards the run has been using
#   OUT_DIR        folder for this check's files, made if missing
#   LABEL          name stem of this check's files, which must not exist yet
#   EXTRA_ARG      arguments appended to the resume line, as Kevin would type them after the script
#
# Environment
#   PY             Python with klip-tpe's dependencies (default python3)
#   WORKERS        the resume script's worker budget, as Kevin sets it before the script (default auto)
#
# Writes
#   OUT_DIR/LABEL.args       the captured command line, NUL-separated
#   OUT_DIR/LABEL_parse.txt  the settings the command line parses to
#   OUT_DIR/LABEL_card.txt   the settled cards and workers, or the refusal klip-tpe gives and its exit status
#   OUT_DIR/stub_LABEL/      the stub interpreter (python, klip-tpe)
#
# Exit status: 0 when the capture, the parse and the settling ran (a refusal by the settling is written to
# LABEL_card.txt, not an error), 1 on a usage error, a capture that wrote nothing, or a parse that failed.
set -euo pipefail

if [ "$#" -lt 5 ]; then
    sed -n '2,36p' "$0"
    exit 1
fi
KT_SRC="$1"; RESUME="$2"; CARD="$3"; OUT="$4"; LABEL="$5"
shift 5
PY="${PY:-python3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
RN="$(cd "${HERE:?}/../.." && pwd)"
PARSE="${RN:?}/analysis/procyon3-4_2026-11/parse_check.py"
SIM="${RN:?}/analysis/procyon7-8_2026-11/sim_card_for_run.py"

[ -d "${KT_SRC:?}/klip_tpe" ] || { echo "${KT_SRC} holds no klip_tpe package"; exit 1; }
[ -f "${RESUME:?}" ] || { echo "${RESUME} is not there"; exit 1; }
[ -f "${CARD:?}" ] || { echo "${CARD} is not there"; exit 1; }
[ -f "${PARSE:?}" ] && [ -f "${SIM:?}" ] || { echo "parse_check.py or sim_card_for_run.py missing under ${RN}"; exit 1; }
mkdir -p "${OUT:?}"
for f in "${OUT:?}/${LABEL:?}.args" "${OUT:?}/${LABEL:?}_parse.txt" "${OUT:?}/${LABEL:?}_card.txt" \
         "${OUT:?}/stub_${LABEL:?}"; do
    [ ! -e "${f:?}" ] || { echo "${f} exists; pick another LABEL"; exit 1; }
done

# the stub: the resume script runs "$(dirname "$KT")/python" with the wrapper and klip-tpe's arguments
STUB="${OUT:?}/stub_${LABEL:?}"
mkdir "${STUB:?}"
printf '#!/usr/bin/env bash\nprintf "%%s\\0" "$@" > "${ARGS_OUT:?}"\n' > "${STUB:?}/python"
printf '#!/usr/bin/env bash\necho "stub klip-tpe: not to be run"; exit 1\n' > "${STUB:?}/klip-tpe"
chmod +x "${STUB:?}/python" "${STUB:?}/klip-tpe"

ARGS_OUT="${OUT:?}/${LABEL:?}.args" KT="${STUB:?}/klip-tpe" WORKERS="${WORKERS:-auto}" bash "${RESUME:?}" "$@"
[ -s "${OUT:?}/${LABEL:?}.args" ] || { echo "the capture wrote nothing"; exit 1; }

"${PY:?}" "${PARSE:?}" --kt-src "${KT_SRC:?}" "${OUT:?}/${LABEL:?}.args" > "${OUT:?}/${LABEL:?}_parse.txt" 2>&1 || {
    echo "the command line does not parse (${OUT}/${LABEL}_parse.txt)"; exit 1; }

set +e
"${PY:?}" "${SIM:?}" --kt-src "${KT_SRC:?}" --parse-check "${PARSE:?}" --card-json "${CARD:?}" \
    "${OUT:?}/${LABEL:?}.args" > "${OUT:?}/${LABEL:?}_card.txt" 2>&1
status=$?
set -e
echo "exit status: ${status}" >> "${OUT:?}/${LABEL:?}_card.txt"

echo "== ${LABEL}: parse"
cat "${OUT:?}/${LABEL:?}_parse.txt"
echo "== ${LABEL}: cards and workers"
cat "${OUT:?}/${LABEL:?}_card.txt"
