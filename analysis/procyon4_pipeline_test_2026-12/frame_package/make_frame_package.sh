#!/usr/bin/env bash
# Copy the Procyon_4 reduce_nomic_py frames and angles of the KLIP-TPE pipeline test into a frame package.
#
# The package holds, per chop, the frames (one cube) and their angles, byte-identical copies of the
# KLIP-TPE inputs under descriptive names, with a README and checksums.  Nothing existing is changed:
# the script stops if OUT_DIR exists, and checks every copy against its source.
#
# Usage
# -----
# bash make_frame_package.sh SRC_PREFIX OUT_DIR README
#
# Parameters
# ----------
# SRC_PREFIX : str
#     The KLIP-TPE inputs' common prefix, such as
#     /mnt/RAID64TB/NOMIC/Procyon_20211220/klip_tpe/inputs_pipeline_test/Procyon_20211220_left; the script
#     reads <prefix>_cube1_all_c660.fits and _angles1_all.fits (chop A), _cube2_... and _angles2_... (chop B).
# OUT_DIR : str
#     The package folder to make; it must not exist.
# README : str
#     The README to copy in as README.txt.
#
# Returns
# -------
# None
#     Writes OUT_DIR/procyon4_reduce_nomic_py_chop{A,B}_frames.fits, _chop{A,B}_angles.fits, README.txt
#     and SHA256SUMS, and prints the checksums.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d'
    exit 2
fi
SRC="$1"; OUT="$2"; README="$3"
[ ! -e "${OUT:?}" ] || { echo "${OUT} exists" >&2; exit 1; }
for f in "${SRC:?}_cube1_all_c660.fits" "${SRC:?}_angles1_all.fits" "${SRC:?}_cube2_all_c660.fits" \
         "${SRC:?}_angles2_all.fits" "${README:?}"; do
    [ -f "${f:?}" ] || { echo "missing ${f}" >&2; exit 1; }
done
mkdir -p "${OUT:?}"
copy() {
    # copy SOURCE NAME: SOURCE to OUT_DIR/NAME, refusing to replace anything, then compare the bytes
    [ ! -e "${OUT:?}/${2:?}" ] || { echo "${OUT}/${2} exists" >&2; exit 1; }
    cp -n "${1:?}" "${OUT:?}/${2:?}"
    cmp "${1:?}" "${OUT:?}/${2:?}"
}
copy "${SRC:?}_cube1_all_c660.fits" procyon4_reduce_nomic_py_chopA_frames.fits
copy "${SRC:?}_angles1_all.fits" procyon4_reduce_nomic_py_chopA_angles.fits
copy "${SRC:?}_cube2_all_c660.fits" procyon4_reduce_nomic_py_chopB_frames.fits
copy "${SRC:?}_angles2_all.fits" procyon4_reduce_nomic_py_chopB_angles.fits
copy "${README:?}" README.txt
cd "${OUT:?}"
sha256sum procyon4_reduce_nomic_py_chopA_frames.fits procyon4_reduce_nomic_py_chopA_angles.fits \
          procyon4_reduce_nomic_py_chopB_frames.fits procyon4_reduce_nomic_py_chopB_angles.fits README.txt > SHA256SUMS
cat SHA256SUMS
