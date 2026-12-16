#!/usr/bin/env bash
# Usage: stage_mask_offaxis_outputs.sh RESULT_DIR REPO_DIR OUT_DIR README
#
# Gather the Dec 16 off-axis mask test's outputs (mask_offaxis_test.py, then vip_check.py and
# ring_profile_check.py) into one new folder, ready to copy to patrick. The masked input cubes and the
# binned frames stay behind; mask_offaxis_test.py remakes them from the mirror test's inputs.
#
# Arguments
#   RESULT_DIR  The test's folder in the cloud workspace (inputs_masked/, vip_24bins_feature/,
#               vip_24bins_control/, profiles_mask_test.txt and .csv).
#   REPO_DIR    The reduce_nomic checkout whose HEAD made the outputs.
#   OUT_DIR     New folder to fill; it must not exist.
#   README      The README.txt to copy in.
#
# Writes to OUT_DIR
#   centers.txt, profiles_mask_test.txt and .csv, README.txt;
#   images/      pyNOMIC_<feature|control>_vip_chopA.fits, _chopB.fits and _vip.fits (the chops' mean);
#   runs/        <feature|control>_versions.txt;
#   scripts/     mask_offaxis_test.py, vip_check.py, mirror_setup.py, ring_profile_check.py and this script;
#   COMMIT       REPO_DIR's HEAD;
#   SHA256SUMS   Checksums of every file above, with paths relative to OUT_DIR.
set -euo pipefail
R=${1:?RESULT_DIR}
REPO=${2:?REPO_DIR}
O=${3:?OUT_DIR}
README=${4:?README}
V=${REPO:?}/analysis/procyon4_pipeline_test_2026-12/vip_mirror
[ -e "${O:?}" ] && { echo "${O:?} exists" >&2; exit 1; }
mkdir -p "${O:?}/images" "${O:?}/runs" "${O:?}/scripts" || exit 1
cp "${R:?}/inputs_masked/centers.txt" "${R:?}/profiles_mask_test.txt" "${R:?}/profiles_mask_test.csv" "${O:?}/" || exit 1
for T in feature control; do
  for f in vip_chopA.fits vip_chopB.fits vip.fits; do
    cp "${R:?}/vip_24bins_${T:?}/pyNOMIC_${T:?}_${f:?}" "${O:?}/images/" || exit 1
  done
  cp "${R:?}/vip_24bins_${T:?}/versions.txt" "${O:?}/runs/${T:?}_versions.txt" || exit 1
done
cp "${V:?}/mask_offaxis_test.py" "${V:?}/vip_check.py" "${V:?}/mirror_setup.py" "${V:?}/ring_profile_check.py" \
   "${V:?}/stage_mask_offaxis_outputs.sh" "${O:?}/scripts/" || exit 1
cp "${README:?}" "${O:?}/README.txt" || exit 1
git -C "${REPO:?}" rev-parse HEAD > "${O:?}/COMMIT" || exit 1
(cd "${O:?}" && find . -type f ! -name SHA256SUMS | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS) || exit 1
echo "staged $(wc -l < "${O:?}/SHA256SUMS") files in ${O:?}"
