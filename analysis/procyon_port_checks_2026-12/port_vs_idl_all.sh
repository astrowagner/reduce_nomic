#!/usr/bin/env bash
# Compare the port's products of any night-sides with the IDL predecessor's, the IDL name looked up.
#
# usage: [PY=python3] bash analysis/procyon_port_checks_2026-12/port_vs_idl_all.sh ARCHIVE OUT_DIR FOLDER:SIDE [FOLDER:SIDE ...]
#
# For each night-side, runs ../../tools/compare_idl_products.py on <FOLDER>/reduced_py/ against
# <FOLDER>/IDL/reduced/, with the IDL predecessor's file prefix taken from the idl_name column of
# ARCHIVE/folder_name_map.csv (the night's name before the 2026-11-20 renaming, such as Procyon_16 for
# Procyon_20230314), listing the 10 lowest-correlation frame pairs per chop. This generalizes
# analysis/procyon7-8_2026-11/port_vs_idl.sh and analysis/procyon1-2_2026-12/port_vs_idl.sh to the
# November 2026 batch's other nights.
#
# Parameters
# ----------
# ARCHIVE : str
#     The NOMIC archive, holding folder_name_map.csv and <FOLDER>/reduced_py/ and <FOLDER>/IDL/reduced/.
# OUT_DIR : str
#     Folder for the reports; created if missing.
# FOLDER:SIDE : str, one or more
#     A night folder's current name and the side, left or right, such as Procyon_20230314:left.
# PY : environment variable, default python3
#     Python with numpy, scipy and astropy.
#
# Returns
# -------
# OUT_DIR/compare_idl_<FOLDER>_<SIDE>.txt : file
#     compare_idl_products.py's report for each night-side; when the tool fails, the report holds
#     its error output under a line "FAILED (exit N)".
# stdout
#     One line per night-side: the report written, or why it was not.
# Exit status 0 when every comparison ran, 1 when any failed, 2 for bad arguments or a missing
# folder, map entry or tool. An existing report is not overwritten: the script stops before
# writing anything.
set -euo pipefail

if [ "$#" -lt 3 ]; then
    sed -n '2,32p' "$0" >&2
    exit 2
fi
ARCHIVE="${1:?}"
OUT="${2:?}"
shift 2
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL="${HERE:?}/../../tools/compare_idl_products.py"
MAP="${ARCHIVE:?}/folder_name_map.csv"
test -f "${TOOL:?}" || { echo "missing ${TOOL}" >&2; exit 2; }
test -f "${MAP:?}" || { echo "missing ${MAP}" >&2; exit 2; }

idl_name_of() {
    # The idl_name of night folder $1 in folder_name_map.csv (columns old_name,new_name,kind,ut_date,idl_name).
    # The map has Windows line ends, so each line's carriage return is removed first.
    awk -F, -v f="$1" '{ sub(/\r$/, "") } NR > 1 && $2 == f && $3 == "night" { print $5; found = 1 } END { exit !found }' "${MAP:?}"
}

items=("$@")
for it in "${items[@]}"; do
    folder="${it%%:*}"
    side="${it##*:}"
    case "${side:?}" in left|right) ;; *) echo "bad side in ${it}: give FOLDER:left or FOLDER:right" >&2; exit 2 ;; esac
    case "${folder:?}" in *[!A-Za-z0-9_-]*) echo "bad folder name ${folder}" >&2; exit 2 ;; esac
    idl="$(idl_name_of "${folder:?}")" || { echo "${folder} is not a night in ${MAP}" >&2; exit 2; }
    [ -n "${idl}" ] || { echo "${folder} has no idl_name in ${MAP}" >&2; exit 2; }
    test -d "${ARCHIVE:?}/${folder:?}/reduced_py" || { echo "missing ${folder}/reduced_py" >&2; exit 2; }
    test -d "${ARCHIVE:?}/${folder:?}/IDL/reduced" || { echo "missing ${folder}/IDL/reduced" >&2; exit 2; }
    if [ -e "${OUT:?}/compare_idl_${folder:?}_${side:?}.txt" ]; then
        echo "exists, not overwritten: ${OUT:?}/compare_idl_${folder:?}_${side:?}.txt" >&2
        exit 1
    fi
done

mkdir -p "${OUT:?}"
failed=0
for it in "${items[@]}"; do
    folder="${it%%:*}"
    side="${it##*:}"
    idl="$(idl_name_of "${folder:?}")"
    rep="${OUT:?}/compare_idl_${folder:?}_${side:?}.txt"
    if "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}/${folder:?}/reduced_py" "${ARCHIVE:?}/${folder:?}/IDL/reduced" \
            "${folder:?}" --idl-night "${idl:?}" --sides "${side:?}" --worst 10 > "${rep:?}" 2> "${rep:?}.err"; then
        echo "wrote ${rep} (${folder} ${side}, IDL ${idl})"
    else
        rc=$?
        { echo "FAILED (exit ${rc})"; cat "${rep:?}.err"; } >> "${rep:?}"
        echo "FAILED ${folder} ${side} (exit ${rc}); its error output is in ${rep}"
        failed=1
    fi
    mv "${rep:?}.err" "${rep:?}.stderr"
done
exit "${failed}"
