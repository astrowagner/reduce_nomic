#!/usr/bin/env bash
# Compare the port's Procyon_7 and Procyon_8 products with the IDL predecessor's.
#
# usage: bash analysis/procyon7-8_2026-11/port_vs_idl.sh [ARCHIVE [OUT_DIR]]
#
# Runs ../../tools/compare_idl_products.py on the left side of Procyon_20220218 (IDL prefix
# Procyon_7) and of Procyon_20220219 (IDL prefix Procyon_8): the port's reduced_py/ against the
# IDL predecessor's IDL/reduced/, listing the 10 lowest-correlation frame pairs per chop.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive, holding <night>/reduced_py/ and <night>/IDL/reduced/.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon7-8_2026-11
#     Folder for the reports; created if missing.
# PY : environment variable, default python3
#     Python with numpy, astropy and scipy.
#
# Returns
# -------
# OUT_DIR/compare_idl_procyon7.txt, OUT_DIR/compare_idl_procyon8.txt : file
#     The reports, compare_idl_products.py's output for each night.
# An existing report is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT="${2:-${ARCHIVE:?}/_analysis/procyon7-8_2026-11}"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOL="${HERE:?}/../../tools/compare_idl_products.py"
test -f "${TOOL:?}"
for n in 7 8; do
  if [ -e "${OUT:?}/compare_idl_procyon${n}.txt" ]; then
    echo "exists, not overwritten: ${OUT:?}/compare_idl_procyon${n}.txt" >&2
    exit 1
  fi
done
mkdir -p "${OUT:?}"
"${PY:?}" "${TOOL:?}" "${ARCHIVE:?}/Procyon_20220218/reduced_py" "${ARCHIVE:?}/Procyon_20220218/IDL/reduced" \
  Procyon_20220218 --idl-night Procyon_7 --sides left --worst 10 > "${OUT:?}/compare_idl_procyon7.txt"
"${PY:?}" "${TOOL:?}" "${ARCHIVE:?}/Procyon_20220219/reduced_py" "${ARCHIVE:?}/Procyon_20220219/IDL/reduced" \
  Procyon_20220219 --idl-night Procyon_8 --sides left --worst 10 > "${OUT:?}/compare_idl_procyon8.txt"
echo "wrote ${OUT:?}/compare_idl_procyon7.txt and ${OUT:?}/compare_idl_procyon8.txt"
