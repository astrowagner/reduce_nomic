#!/usr/bin/env bash
# Run the Procyon_4 VIP mirror test: the pyNOMIC winners' annulus 2-3 setup, cut to what VIP can do,
# reduced by VIP and by KLIP-TPE's own reducer on the same binned frames, with and without the short
# last bin, and compared.
#
# Usage
# -----
# bash run_mirror.sh SCRIPT_DIR INPUT_DIR OUT_DIR VIP_PYTHON KLIP_TPE_SRC [SCALING]
#
# Parameters
# ----------
# SCRIPT_DIR : str
#     This folder (crop_cubes.py, mirror_setup.py, vip_check.py, klip_tpe_mirror.py, compare_mirror.py).
# INPUT_DIR : str
#     The 300 x 300 px cuts that crop_cubes.py wrote (on patrick:
#     /mnt/RAID64TB/NOMIC/_analysis/procyon4_pipeline_test_2026-12/vip_mirror_20261214/inputs_crop300),
#     named <SET>_chop<A|B>_cube_crop300.fits and <SET>_chop<A|B>_angles.fits for SET pyNOMIC and IDL_port.
# OUT_DIR : str
#     New folder for the outputs; it must not exist.
# VIP_PYTHON : str
#     A python with vip_hci (2.1.2 here) and scikit-image.
# KLIP_TPE_SRC : str
#     A klip-tpe source tree to put on PYTHONPATH (e9123c2 here, the runs' version).
# SCALING : {none, temp-mean, spat-mean}, default none
#     The mean subtraction: VIP's pca_annular scaling, and KLIP-TPE's temp_mean or spat_mean.
#
# Returns
# -------
# None
#     Writes OUT_DIR/vip_25bins and vip_24bins (vip_check.py, with and without the short last bin),
#     klip_tpe_25bins and klip_tpe_24bins (klip_tpe_mirror.py on those binned frames) and compare
#     (compare_mirror.py).
#
# Notes
# -----
# The cuts were made on patrick with
#   python3 crop_cubes.py OUT pyNOMIC_chopA <pyNOMIC cube1> <angles1> pyNOMIC_chopB <cube2> <angles2>
#                             IDL_port_chopA <IDL cube1> <angles1> IDL_port_chopB <cube2> <angles2>
# from the KLIP-TPE input cubes in */klip_tpe/inputs_pipeline_test/.
set -euo pipefail
if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d'
    exit 2
fi
SD="$1"; IN="$2"; OUT="$3"; VPY="$4"; KT="$5"; SC="${6:-none}"
case "${SC}" in
    none) KFLAG=() ;;
    temp-mean) KFLAG=(--temp-mean) ;;
    spat-mean) KFLAG=(--spat-mean) ;;
    *) echo "SCALING is none, temp-mean or spat-mean, not ${SC}" >&2; exit 2 ;;
esac
if [ -e "${OUT:?}" ]; then echo "${OUT:?} exists" >&2; exit 1; fi
mkdir -p "${OUT:?}"
SETS=()
for S in pyNOMIC IDL_port; do
    SETS+=(--set "$S" "${IN:?}/${S}_chopA_cube_crop300.fits" "${IN:?}/${S}_chopB_cube_crop300.fits"
           "${IN:?}/${S}_chopA_angles.fits" "${IN:?}/${S}_chopB_angles.fits")
done
"${VPY:?}" -B "${SD:?}/vip_check.py" "${SETS[@]}" --out "${OUT:?}/vip_25bins" --scaling "${SC}"
"${VPY:?}" -B "${SD:?}/vip_check.py" "${SETS[@]}" --out "${OUT:?}/vip_24bins" --drop-short-bin --scaling "${SC}"
for B in 25 24; do
    V="${OUT:?}/vip_${B}bins"
    KSETS=()
    for S in pyNOMIC IDL_port; do
        KSETS+=(--set "$S" "${V:?}/${S}_binned_chopA.fits" "${V:?}/${S}_binned_chopB.fits"
                "${V:?}/${S}_binned_angles_chopA.fits" "${V:?}/${S}_binned_angles_chopB.fits")
    done
    PYTHONPATH="${KT:?}" python3 -B "${SD:?}/klip_tpe_mirror.py" "${KSETS[@]}" --out "${OUT:?}/klip_tpe_${B}bins" \
        ${KFLAG[@]+"${KFLAG[@]}"}
done
CSETS=()
for S in pyNOMIC IDL_port; do
    CSETS+=(--set "$S" "${OUT:?}/klip_tpe_25bins/${S}_klip_tpe.fits" "${OUT:?}/vip_25bins/${S}_vip.fits"
            "${OUT:?}/klip_tpe_24bins/${S}_klip_tpe.fits")
done
python3 -B "${SD:?}/compare_mirror.py" "${CSETS[@]}" --out "${OUT:?}/compare"
