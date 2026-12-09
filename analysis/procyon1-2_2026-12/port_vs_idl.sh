#!/usr/bin/env bash
# Compare the port's Procyon_1 and Procyon_2 products with the IDL predecessor's.
#
# usage: bash analysis/procyon1-2_2026-12/port_vs_idl.sh [ARCHIVE [OUT_DIR [N ...]]]
#
# Runs ../../tools/compare_idl_products.py on the left side of Procyon_20211213 (IDL prefix Procyon)
# and of Procyon_20211214 (IDL prefix Procyon_2): the port's reduced_py/ against the IDL
# predecessor's IDL/reduced/, listing the 10 lowest-correlation frame pairs per chop, as
# analysis/procyon7-8_2026-11/port_vs_idl.sh does for Procyon_7 and Procyon_8.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive, holding <night>/reduced_py/ and <night>/IDL/reduced/.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon1-2_2026-12
#     Folder for the reports; created if missing.
# N : str, one or more of 1 and 2, default 1 2
#     The nights to compare.
# PY : environment variable, default python3
#     Python with numpy and astropy.
#
# Returns
# -------
# OUT_DIR/compare_idl_procyon<N>.txt : file
#     compare_idl_products.py's report for each night N.
# An existing report is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT="${2:-${ARCHIVE:?}/_analysis/procyon1-2_2026-12}"
shift $(( $# < 2 ? $# : 2 ))
nights=("$@")
[ "${#nights[@]}" -gt 0 ] || nights=(1 2)
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL="${HERE:?}/../../tools/compare_idl_products.py"
test -f "${TOOL:?}"

folder_of() {
    # The archive folder and IDL prefix of night N: prints "<folder> <idl name>".
    case "$1" in
        1) echo "Procyon_20211213 Procyon" ;;
        2) echo "Procyon_20211214 Procyon_2" ;;
        *) echo "unknown night $1: give 1 or 2" >&2; return 2 ;;
    esac
}

for n in "${nights[@]}"; do
    folder_of "${n:?}" > /dev/null
    if [ -e "${OUT:?}/compare_idl_procyon${n:?}.txt" ]; then
        echo "exists, not overwritten: ${OUT:?}/compare_idl_procyon${n:?}.txt" >&2
        exit 1
    fi
done
mkdir -p "${OUT:?}"
for n in "${nights[@]}"; do
    read -r folder idl < <(folder_of "${n:?}")
    "${PY:?}" "${TOOL:?}" "${ARCHIVE:?}/${folder:?}/reduced_py" "${ARCHIVE:?}/${folder:?}/IDL/reduced" \
        "${folder:?}" --idl-night "${idl:?}" --sides left --worst 10 > "${OUT:?}/compare_idl_procyon${n:?}.txt"
    echo "wrote ${OUT:?}/compare_idl_procyon${n:?}.txt"
done
