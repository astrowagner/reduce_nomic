#!/usr/bin/env bash
# Usage: stage_vip_defaults_outputs.sh RESULTS_DIR REPO_DIR OUT_DIR README
#
# Gather the Dec 16 VIP-defaults ring test's outputs into one new folder, ready to copy to patrick.
#
# Arguments
#   RESULTS_DIR  The cloud workspace's results folder, holding vip_defaults_rings_20261216b/,
#                vip_defaults_rings_20261216c/, offbeam_mask_check_20261216.txt and
#                offbeam_mask_check_cut430_20261216.txt.
#   REPO_DIR     The reduce_nomic checkout whose HEAD made the outputs.
#   OUT_DIR      New folder to fill; it must not exist.
#   README       The README.txt to copy in.
#
# Writes to OUT_DIR
#   images/      The ten final images, <set>_chopA_<variant>.fits.
#   runs/        Each run's summary.txt, command.txt and versions.txt, prefixed by the run's name.
#   profiles_all_variants_chopA.txt and .csv, static_vs_noise_unfiltered.txt,
#   offbeam_mask_check_crop300.txt, offbeam_mask_check_cut430.txt,
#   quicklook_chopA_vip_defaults_vs_mirror.png, README.txt.
#   scripts/     The five scripts behind them, from REPO_DIR.
#   COMMIT       REPO_DIR's HEAD.
#   SHA256SUMS   Checksums of every file above, with paths relative to OUT_DIR.
set -euo pipefail
R=${1:?RESULTS_DIR}
REPO=${2:?REPO_DIR}
O=${3:?OUT_DIR}
README=${4:?README}
B=${R:?}/vip_defaults_rings_20261216b
C=${R:?}/vip_defaults_rings_20261216c
V=${REPO:?}/analysis/procyon4_pipeline_test_2026-12/vip_mirror
[ -e "${O:?}" ] && { echo "${O:?} exists" >&2; exit 1; }
mkdir -p "${O:?}/images" "${O:?}/runs" "${O:?}/scripts" || exit 1
cp "${B:?}/pyNOMIC_chopA_annular_defaults.fits" "${B:?}/pyNOMIC_chopA_fullframe_defaults.fits" "${O:?}/images/" || exit 1
cp "${C:?}/1_idl_defaults/IDL_port_chopA_annular_defaults.fits" "${O:?}/images/" || exit 1
cp "${C:?}/2_pyn_temp_mean/pyNOMIC_chopA_annular_temp_mean.fits" "${O:?}/images/" || exit 1
cp "${C:?}/3_pyn_k20_hp25/pyNOMIC_chopA_annular_k20.fits" "${C:?}/3_pyn_k20_hp25/pyNOMIC_chopA_annular_hp25.fits" "${O:?}/images/" || exit 1
cp "${C:?}/4_idl_rest/IDL_port_chopA_fullframe_defaults.fits" "${C:?}/4_idl_rest/IDL_port_chopA_annular_temp_mean.fits" \
   "${C:?}/4_idl_rest/IDL_port_chopA_annular_k20.fits" "${C:?}/4_idl_rest/IDL_port_chopA_annular_hp25.fits" "${O:?}/images/" || exit 1
for pair in "b:${B:?}" "c1_idl_defaults:${C:?}/1_idl_defaults" "c2_pyn_temp_mean:${C:?}/2_pyn_temp_mean" \
            "c3_pyn_k20_hp25:${C:?}/3_pyn_k20_hp25" "c4_idl_rest:${C:?}/4_idl_rest"; do
  name=${pair%%:*}
  dir=${pair#*:}
  for f in summary.txt command.txt versions.txt; do
    cp "${dir:?}/${f:?}" "${O:?}/runs/${name:?}_${f:?}" || exit 1
  done
done
cp "${C:?}/profiles_all_variants_chopA.txt" "${C:?}/profiles_all_variants_chopA.csv" "${O:?}/" || exit 1
cp "${C:?}/static_vs_noise_unfiltered_v2.txt" "${O:?}/static_vs_noise_unfiltered.txt" || exit 1
cp "${R:?}/offbeam_mask_check_20261216.txt" "${O:?}/offbeam_mask_check_crop300.txt" || exit 1
cp "${R:?}/offbeam_mask_check_cut430_20261216.txt" "${O:?}/offbeam_mask_check_cut430.txt" || exit 1
cp "${C:?}/quicklook_chopA_vip_defaults_vs_mirror.png" "${O:?}/" || exit 1
cp "${V:?}/vip_defaults_rings.py" "${V:?}/offbeam_mask_check.py" "${V:?}/ring_profile_check.py" \
   "${V:?}/quicklook_rings.py" "${V:?}/static_vs_noise.py" "${V:?}/stage_vip_defaults_outputs.sh" "${O:?}/scripts/" || exit 1
cp "${README:?}" "${O:?}/README.txt" || exit 1
git -C "${REPO:?}" rev-parse HEAD > "${O:?}/COMMIT" || exit 1
(cd "${O:?}" && find . -type f ! -name SHA256SUMS | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS) || exit 1
echo "staged $(wc -l < "${O:?}/SHA256SUMS") files in ${O:?}"
