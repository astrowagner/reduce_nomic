#!/usr/bin/env bash
# Draw Procyon's Feb 2022 contrast curves in one boxed plot: the KLIP-TPE final images of Procyon_7
# alone, Procyon_8 alone and the joint Procyon_7 + 8 run (run_adi6B, out to Procyon B), and the
# best IDL curve at S/N 5 of each, as procyon3-4_2026-11/procyon_curves_figure*.sh did for Dec 2021.
#
# usage: bash analysis/procyon7-8_2026-11/procyon_curves_figure_adi6B.sh [ARCHIVE] [OUT_DIR]
#
# Runs plot_procyon_curves.py on the three finished runs (Procyon_20220218, Procyon_20220219 and
# Procyon_20220218-20220219, each klip_tpe/run_adi6B) and the IDL tables of idl_tables_adi6B.sh.
# The IDL curve of each data set is, at each separation, the deepest of its versions computed at
# S/N 5 with a save file: Procyon_7 Dec 2025 and Dec 2024; Procyon_8 Dec 2024 (18 of 20 position
# angles; Dec 2025 stopped after 6 and is left out); Procyon_7 + 8 Jan 2025. The Oct 2024 Procyon_7-8
# PDF is tabulated but left out: no save file and no recorded threshold, eight of its gray points
# sit at exactly 1.0e-3 at 0.40-0.50" (the plot's top edge; contrasts at that value) and its gray
# curves do not reproduce its black line at 0.40" (4.4 % off), so neither its points nor a band
# can be checked there. With BANDS,
# idl_pa_scatter.py first tabulates each of those versions' mean, sample standard deviation and count
# over position angle, and each curve gets a ±1σ band; with CLIP, every curve's values are
# sigma-clipped over position angle first (pa_clip.py). Each data set keeps one color: KLIP-TPE solid
# with filled circles, IDL dashed with open squares.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive holding the three runs and the IDL files.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon7-8_2026-11
#     Directory holding the IDL tables of idl_tables_adi6B.sh, and of the outputs.
# PY : environment variable, default python3
#     Python with numpy, scipy, matplotlib and PyMuPDF.
# BANDS : environment variable, optional
#     Any non-empty value draws the ±1σ bands; none by default.
# CLIP : environment variable, optional
#     Clipping threshold over position angle, in standard deviations (e.g. 3); none by default.
#
# Returns
# -------
# OUT_DIR/procyon7_idl_pa_scatter_snr5[_clipCLIP].{csv,txt} : file
#     Procyon_7's IDL versions (dec2025_sav, dec2024_sav): per separation the mean, standard
#     deviation and count over position angle (CSV), and the printed table with its sources and the
#     values clipped (TXT) [BANDS or CLIP].
# OUT_DIR/procyon8_idl_pa_scatter_snr5[_clipCLIP].{csv,txt} : file
#     The same for Procyon_8 (dec2024_sav) [BANDS or CLIP].
# OUT_DIR/procyon7-8_idl_pa_scatter_snr5[_clipCLIP].{csv,txt} : file
#     The same for Procyon_7-8 (jan2025_sav) [BANDS or CLIP].
# OUT_DIR/procyon78_klip_tpe_vs_idl_snr5[_1sigma][_clipCLIP].png : file
#     The figure, 200 dpi; _1sigma with BANDS, _clipCLIP with CLIP.
# OUT_DIR/procyon78_klip_tpe_vs_idl_snr5[_1sigma][_clipCLIP].pdf : file
#     The same figure as PDF, without a creation date.
# OUT_DIR/procyon78_klip_tpe_vs_idl_snr5[_1sigma][_clipCLIP].csv : file
#     The plotted values, one row per curve and separation, with the source of each value (and with
#     BANDS or CLIP the standard deviation, the values kept and clipped and the band's edges).
# OUT_DIR/procyon78_klip_tpe_vs_idl_snr5[_1sigma][_clipCLIP].txt : file
#     The printed values (and with BANDS or CLIP the runs' blocked final-grid positions and the
#     points whose band reaches below zero).
# An existing output is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT_DIR="${2:-${ARCHIVE:?}/_analysis/procyon7-8_2026-11}"
PY="${PY:-python3}"
BANDS="${BANDS:-}"
CLIP="${CLIP:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
TOOLS="${HERE:?}/../procyon3-4_2026-11"
SUFFIX=""
OPTS=()
SCAT_SUFFIX=""
SCAT_OPTS=()
if [ -n "${BANDS}" ]; then
  SUFFIX="_1sigma"
  OPTS+=(--bands)
fi
if [ -n "${CLIP}" ]; then
  SUFFIX="${SUFFIX}_clip${CLIP:?}"
  SCAT_SUFFIX="_clip${CLIP:?}"
  OPTS+=(--clip "${CLIP:?}")
  SCAT_OPTS+=(--clip "${CLIP:?}")
fi
P7_RUN="${ARCHIVE:?}/Procyon_20220218/klip_tpe/run_adi6B"
P8_RUN="${ARCHIVE:?}/Procyon_20220219/klip_tpe/run_adi6B"
JOINT_RUN="${ARCHIVE:?}/Procyon_20220218-20220219/klip_tpe/run_adi6B"
P7_IDL="${OUT_DIR:?}/procyon7_idl_curves_snr5.csv"
P8_IDL="${OUT_DIR:?}/procyon8_idl_curves_snr5.csv"
JOINT_IDL="${OUT_DIR:?}/procyon7-8_idl_curves_snr5.csv"
P7_DEC2025="${ARCHIVE:?}/Procyon_20220218/IDL/contrast/Procyon_7_contrast_output.sav"
P7_DEC2024="${ARCHIVE:?}/Procyon_20220218/IDL/contrast-old/Procyon_7_contrast_output.sav"
P8_DEC2024="${ARCHIVE:?}/Procyon_20220219/IDL/contrast-old/Procyon_8_contrast_output.sav"
JOINT_JAN2025="${ARCHIVE:?}/Procyon_20220218-20220219/IDL/contrast/Procyon_7-8_contrast_output.sav"
P7_SCAT="${OUT_DIR:?}/procyon7_idl_pa_scatter_snr5${SCAT_SUFFIX}"
P8_SCAT="${OUT_DIR:?}/procyon8_idl_pa_scatter_snr5${SCAT_SUFFIX}"
JOINT_SCAT="${OUT_DIR:?}/procyon7-8_idl_pa_scatter_snr5${SCAT_SUFFIX}"
BASE="${OUT_DIR:?}/procyon78_klip_tpe_vs_idl_snr5${SUFFIX}"
TITLE="Procyon (Feb 2022) at S/N 5: KLIP-TPE Final Images and Best IDL Curves"
# one color per data set, as for Dec 2021: orange (night 1), blue (night 2) and near-black (joint)
C7="#eb6834"
C8="#2a78d6"
C78="#1a1a1a"
[ -d "${OUT_DIR:?}" ] || { echo "no directory ${OUT_DIR:?}" >&2; exit 1; }
for d in "${P7_RUN:?}" "${P8_RUN:?}" "${JOINT_RUN:?}"; do
  for f in curve.txt curve.json; do
    [ -f "${d:?}/final_grid/${f:?}" ] || { echo "no final_grid/${f:?} in ${d:?}" >&2; exit 1; }
  done
done
for f in "${P7_IDL:?}" "${P8_IDL:?}" "${JOINT_IDL:?}" "${P7_DEC2025:?}" "${P7_DEC2024:?}" "${P8_DEC2024:?}" \
         "${JOINT_JAN2025:?}"; do
  [ -f "${f:?}" ] || { echo "missing ${f:?}" >&2; exit 1; }
done
OUTS=("${BASE:?}.png" "${BASE:?}.pdf" "${BASE:?}.csv" "${BASE:?}.txt")
if [ -n "${BANDS}${CLIP}" ]; then
  OUTS+=("${P7_SCAT:?}.csv" "${P7_SCAT:?}.txt" "${P8_SCAT:?}.csv" "${P8_SCAT:?}.txt" "${JOINT_SCAT:?}.csv"
         "${JOINT_SCAT:?}.txt")
fi
for f in "${OUTS[@]}"; do
  if [ -e "${f:?}" ]; then echo "${f:?} exists; move it away first" >&2; exit 1; fi
done
SCATTER=()
if [ -n "${BANDS}${CLIP}" ]; then
  "${PY:?}" "${TOOLS:?}/idl_pa_scatter.py" "${P7_SCAT:?}.csv" 5 \
    "dec2025_sav:5:${P7_DEC2025:?}" "dec2024_sav:5:${P7_DEC2024:?}" ${SCAT_OPTS[@]+"${SCAT_OPTS[@]}"} \
    > "${P7_SCAT:?}.txt"
  "${PY:?}" "${TOOLS:?}/idl_pa_scatter.py" "${P8_SCAT:?}.csv" 5 \
    "dec2024_sav:5:${P8_DEC2024:?}" ${SCAT_OPTS[@]+"${SCAT_OPTS[@]}"} > "${P8_SCAT:?}.txt"
  "${PY:?}" "${TOOLS:?}/idl_pa_scatter.py" "${JOINT_SCAT:?}.csv" 5 \
    "jan2025_sav:5:${JOINT_JAN2025:?}" ${SCAT_OPTS[@]+"${SCAT_OPTS[@]}"} > "${JOINT_SCAT:?}.txt"
  SCATTER=(--idl-scatter "IDL Procyon_7" "${P7_SCAT:?}.csv" --idl-scatter "IDL Procyon_8" "${P8_SCAT:?}.csv"
           --idl-scatter "IDL Procyon_7 + 8" "${JOINT_SCAT:?}.csv")
fi
"${PY:?}" "${TOOLS:?}/plot_procyon_curves.py" "${BASE:?}.png" \
  --run "KLIP-TPE Procyon_7" "${C7:?}" "${P7_RUN:?}" \
  --run "KLIP-TPE Procyon_8" "${C8:?}" "${P8_RUN:?}" \
  --run "KLIP-TPE Procyon_7 + 8" "${C78:?}" "${JOINT_RUN:?}" \
  --idl "IDL Procyon_7" "${C7:?}" "${P7_IDL:?}" "dec2025_sav,dec2024_sav" \
  --idl "IDL Procyon_8" "${C8:?}" "${P8_IDL:?}" "dec2024_sav" \
  --idl "IDL Procyon_7 + 8" "${C78:?}" "${JOINT_IDL:?}" "jan2025_sav" \
  ${OPTS[@]+"${OPTS[@]}"} ${SCATTER[@]+"${SCATTER[@]}"} \
  --title "${TITLE:?}" --xlim 0.3 5.6 \
  --pdf "${BASE:?}.pdf" --csv "${BASE:?}.csv" > "${BASE:?}.txt"
if [ -n "${BANDS}${CLIP}" ]; then
  cat "${P7_SCAT:?}.txt" "${P8_SCAT:?}.txt" "${JOINT_SCAT:?}.txt"
fi
cat "${BASE:?}.txt"
