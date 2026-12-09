#!/usr/bin/env bash
# Compare the port's new Procyon_1 and Procyon_2 products with those made before the port fixes.
#
# usage: bash analysis/procyon1-2_2026-12/new_vs_old.sh [ARCHIVE [OUT_DIR [N ...]]]
#
# For each night N, compares <night>/reduced_py/ (the batch of 2026-12-08, on the port as of
# 2026-11-21) with <night>/_to_delete/reduced_py_before_fixes_2026-11-21/ (the batch of 2026-11-20,
# before 311302d, d6f9d70, 359124c and 0d0a58a; move_prefix_products.sh): the files in only one of
# the two, each product byte for byte (cmp; the run logs left out), and the summaries' lines that
# differ once the JSON is put one key to a line.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon1-2_2026-12
#     Folder for the reports; created if missing.
# N : str, one or more of 1 and 2, default 1 2
#     The nights to compare.
#
# Returns
# -------
# OUT_DIR/new_vs_old_procyon<N>.txt : file
#     For night N: the files in one folder only, a "same" or "DIFF" line per product, and the
#     summary's differing lines (diff output, old "<", new ">").
# An existing report is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT="${2:-${ARCHIVE:?}/_analysis/procyon1-2_2026-12}"
shift $(( $# < 2 ? $# : 2 ))
nights=("$@")
[ "${#nights[@]}" -gt 0 ] || nights=(1 2)

folder_of() {
    # The archive folder of night N.
    case "$1" in
        1) echo "Procyon_20211213" ;;
        2) echo "Procyon_20211214" ;;
        *) echo "unknown night $1: give 1 or 2" >&2; return 2 ;;
    esac
}

one_key_a_line() {
    # A JSON file with its whitespace removed and a line break before each key after a comma.
    tr -d ' \n' < "$1" | sed 's/,"/,\n"/g'
}

for n in "${nights[@]}"; do
    folder_of "${n:?}" > /dev/null
    if [ -e "${OUT:?}/new_vs_old_procyon${n:?}.txt" ]; then
        echo "exists, not overwritten: ${OUT:?}/new_vs_old_procyon${n:?}.txt" >&2
        exit 1
    fi
done
mkdir -p "${OUT:?}"
for n in "${nights[@]}"; do
    f="$(folder_of "${n:?}")"
    old="${ARCHIVE:?}/${f:?}/_to_delete/reduced_py_before_fixes_2026-11-21"
    new="${ARCHIVE:?}/${f:?}/reduced_py"
    test -d "${old:?}"
    test -d "${new:?}"
    {
        echo "Procyon_${n} (${f}): new ${new}"
        echo "                  old ${old}"
        echo "== files in one folder only (< old, > new)"
        diff <(ls "${old:?}") <(ls "${new:?}") | grep -E "^[<>]" || true
        echo "== products in both, byte for byte (run logs left out)"
        for path in "${old:?}"/*; do
            p="${path##*/}"
            case "${p}" in *_run_*.log) continue ;; esac
            [ -e "${new:?}/${p:?}" ] || continue
            if cmp -s "${old:?}/${p:?}" "${new:?}/${p:?}"; then
                echo "same  ${p}"
            else
                echo "DIFF  ${p} ($(stat -c %s "${old:?}/${p:?}") vs $(stat -c %s "${new:?}/${p:?}") bytes)"
            fi
        done
        echo "== summary lines that differ (< old, > new)"
        diff <(one_key_a_line "${old:?}/${f:?}_left_summary.json") <(one_key_a_line "${new:?}/${f:?}_left_summary.json") || true
    } > "${OUT:?}/new_vs_old_procyon${n:?}.txt"
    echo "wrote ${OUT:?}/new_vs_old_procyon${n:?}.txt"
done
