#!/usr/bin/env bash
# Re-reduce each Procyon_4 frame set with each run's KLIP-TPE winners, all four with one grid of injected sources.
#
# Four klip-tpe rereduce calls, one after another, on the CPU (rereduce takes no card):
#   idl_port_frames__idl_port_winners   the IDL port run's winners on the IDL port's frames
#   idl_port_frames__pynomic_winners    the pyNOMIC run's winners on the IDL port's frames
#   pynomic_frames__idl_port_winners    the IDL port run's winners on pyNOMIC's frames
#   pynomic_frames__pynomic_winners     the pyNOMIC run's winners on pyNOMIC's frames
# Each reduces the --run-dir run's final configurations (its final grid's winners where the grid
# changed one) on the frames its --cube, --angles and --psf name, so no composite (--base-winners) is
# involved.  All four inject the sources in GRID (--verify-sources) and stitch with --stitch-blend own,
# each pixel from the annulus whose tile holds it, which needs no seam measurements.  The run
# directories are only read.
#
# Usage
# -----
# bash run_swap_grid.sh KT GRID OUT_ROOT [WORKERS]
#
# Parameters
# ----------
# KT : str
#     The klip-tpe executable of the runs' version, /home/wagner/venvs/klip-tpe-e9123c2/bin/klip-tpe.
# GRID : str
#     The sources file, one "rho_arcsec PA_deg contrast" per line (make_injection_grid.py).
# OUT_ROOT : str
#     New folder for the four outputs; it must not exist.
# WORKERS : int, default 40
#     CPU workers of each re-reduction.
#
# Returns
# -------
# None
#     Writes OUT_ROOT/<name>/ (rereduce's products: klip_stitched*.fits, klip_stitched_snr*.fits,
#     klip_stitched_params.txt, stitched_verify_report.txt, tile_verify_report.txt, rereduce.json),
#     OUT_ROOT/<name>.log and OUT_ROOT/<name>.command.txt for each name above, and OUT_ROOT/grid.txt,
#     a copy of GRID.
set -euo pipefail
if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d'
    exit 2
fi
KT="$1"; GRID="$2"; OUT_ROOT="$3"; WORKERS="${4:-40}"
[ -x "${KT:?}" ] || { echo "${KT} is not an executable" >&2; exit 1; }
[ -f "${GRID:?}" ] || { echo "${GRID} is not a file" >&2; exit 1; }
[ ! -e "${OUT_ROOT:?}" ] || { echo "${OUT_ROOT} exists" >&2; exit 1; }
NOMIC="${NOMIC_ROOT:-/mnt/RAID64TB/NOMIC}"    # NOMIC_ROOT only for testing the script elsewhere
IDL_RUN="${NOMIC:?}/Procyon_20211220/klip_tpe/run_pipeline_test"
PYN_RUN="${NOMIC:?}/Procyon_20211220_pyNOMIC_sameframes/klip_tpe/run_pipeline_test"
IDL_IN="${NOMIC:?}/Procyon_20211220/klip_tpe/inputs_pipeline_test/Procyon_20211220_left"
PYN_IN="${NOMIC:?}/Procyon_20211220_pyNOMIC_sameframes/klip_tpe/inputs_pipeline_test/Procyon_20211220_pyNOMIC_sameframes_left"
for f in "${IDL_RUN:?}/final_results.json" "${PYN_RUN:?}/final_results.json" \
         "${IDL_IN:?}_cube1_all_c660.fits" "${IDL_IN:?}_cube2_all_c660.fits" "${PYN_IN:?}_cube1_all_c660.fits" "${PYN_IN:?}_cube2_all_c660.fits"; do
    [ -f "${f:?}" ] || { echo "missing ${f}" >&2; exit 1; }
done
mkdir -p "${OUT_ROOT:?}"
cp "${GRID:?}" "${OUT_ROOT:?}/grid.txt"

reduce() {
    # reduce NAME RUN_DIR INPUT_PREFIX: one rereduce of RUN_DIR's winners on the frames at INPUT_PREFIX
    local name="$1" run="$2" in="$3"
    local cmd=("${KT:?}" rereduce --instrument generic
               --cube "${in:?}_cube1_all_c660.fits" "${in:?}_cube2_all_c660.fits"
               --angles "${in:?}_angles1_all.fits" "${in:?}_angles2_all.fits"
               --psf "${in:?}_cube1_psf60.fits" "${in:?}_cube2_psf60.fits"
               --names left_A left_B --pxscale 0.0179 --lam 11.1e-6 --diam 8.4
               --run-dir "${run:?}" --verify-sources "${OUT_ROOT:?}/grid.txt" --stitch-blend own
               --workers "${WORKERS:?}" --out "${OUT_ROOT:?}/${name:?}")
    printf '%q ' "${cmd[@]}" > "${OUT_ROOT:?}/${name:?}.command.txt"
    echo >> "${OUT_ROOT:?}/${name:?}.command.txt"
    echo "== ${name}: $(date)"
    "${cmd[@]}" 2>&1 | tee "${OUT_ROOT:?}/${name:?}.log"
}

reduce idl_port_frames__idl_port_winners "${IDL_RUN:?}" "${IDL_IN:?}"
reduce idl_port_frames__pynomic_winners  "${PYN_RUN:?}" "${IDL_IN:?}"
reduce pynomic_frames__idl_port_winners  "${IDL_RUN:?}" "${PYN_IN:?}"
reduce pynomic_frames__pynomic_winners   "${PYN_RUN:?}" "${PYN_IN:?}"
echo "== done: $(date)"
