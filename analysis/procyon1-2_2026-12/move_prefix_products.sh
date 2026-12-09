#!/usr/bin/env bash
# Move the port's first products of Procyon_1 and Procyon_2 aside, so the batch reduces both nights again.
#
# usage: ARCHIVE="$HOME/mnt/NOMIC" bash analysis/procyon1-2_2026-12/move_prefix_products.sh
#
# Procyon_20211213 (Procyon_1) and Procyon_20211214 (Procyon_2) were reduced at 17:10-17:33 MST
# 2026-11-20 (00:10-00:33 UTC Nov 21), before the port fixes 311302d, d6f9d70, 359124c and 0d0a58a,
# and their summaries lack `bad_pa`. tools/batch_reduce.py skips a night-side whose summary exists,
# so their reduced_py/ folders were renamed into each night's _to_delete/ before the batch of
# 23:43 MST 2026-12-08. This is the command that did it, kept as a record; it refuses to run again
# once the folders have moved. Nothing is deleted: a rename within the archive keeps every file.
#
# Parameters
# ----------
# ARCHIVE : environment variable, path
#     NOMIC archive root where this runs (~/mnt/NOMIC in the device sandbox, /mnt/RAID64TB/NOMIC on patrick).
#
# Returns
# -------
# $ARCHIVE/<night>/_to_delete/reduced_py_before_fixes_2026-11-21/ : folder
#     The former $ARCHIVE/<night>/reduced_py/, for night Procyon_20211213 and Procyon_20211214.
# stdout
#     One line per night with the number of files moved.
# Exits with an error, before moving anything for that night, when its reduced_py/ is missing or
# the destination exists.
set -euo pipefail

ARCHIVE="${ARCHIVE:?set ARCHIVE to the NOMIC archive root}"
for n in Procyon_20211213 Procyon_20211214; do
    src="${ARCHIVE:?}/${n:?}/reduced_py"
    dd="${ARCHIVE:?}/${n:?}/_to_delete"
    dst="${dd:?}/reduced_py_before_fixes_2026-11-21"
    test -d "${src:?}"
    test ! -e "${dst:?}"
    mkdir -p "${dd:?}"
    mv "${src:?}" "${dst:?}"
    test ! -e "${src:?}"
    echo "${n}: moved reduced_py -> _to_delete/reduced_py_before_fixes_2026-11-21 ($(find "${dst:?}" -maxdepth 1 -type f | wc -l) files)"
done
