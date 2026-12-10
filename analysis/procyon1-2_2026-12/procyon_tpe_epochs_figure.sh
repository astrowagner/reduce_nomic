#!/usr/bin/env bash
# Draw the KLIP-TPE final-image contrast curves of Procyon's three epochs in one boxed plot: the
# Procyon_1 + 2 joint run (Dec 13-14 2021), Procyon_3, Procyon_4 and Procyon_3 + 4 (Dec 19-20 2021)
# and Procyon_7, Procyon_8 and Procyon_7 + 8 (Feb 18-19 2022).
#
# usage: bash analysis/procyon1-2_2026-12/procyon_tpe_epochs_figure.sh [ARCHIVE] [OUT_DIR]
#
# Runs plot_tpe_epochs.py on eight runs, all searched blind (no known source):
#   Dec 13-14 2021: Procyon_20211213-20211214 run_adi6B (0.35-5.40"), six annuli to 5.5", the Feb 2022
#     set-up (analysis/procyon1-2_2026-12/build_inputs_adi6B.sh);
#   Dec 19-20 2021: Procyon_20211219 run_adi3ann5c1p5, Procyon_20211220 run_adi3ann5 and
#     Procyon_20211219-20211220 run_adi3ann5 (0.35-2.40"), and Procyon_20211219-20211220
#     run_outerB2_annB ("annB", 4.60-5.40"), one annulus of 4.5-5.5" at minimum coverage 0.5;
#   Feb 18-19 2022: Procyon_20220218, Procyon_20220219 and Procyon_20220218-20220219 run_adi6B
#     (0.35-5.40").
# Each curve is the run's final_grid/curve.txt. The styles and colors of
# analysis/procyon7-8_2026-11/procyon_tpe_epochs_figure.sh, with Dec 13-14 2021 dashed with filled
# squares, near-black as a joint run.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive holding the eight runs.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon1-2_2026-12
#     Directory of the outputs, which must exist.
# PY : environment variable, default python3
#     Python with numpy and matplotlib.
#
# Returns
# -------
# OUT_DIR/procyon_tpe_three_epochs.png : file
#     The figure, 200 dpi.
# OUT_DIR/procyon_tpe_three_epochs.csv : file
#     The plotted values, one row per run and separation, with the curve file each came from.
# OUT_DIR/procyon_tpe_three_epochs.txt : file
#     The printed values.
# An existing output is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT_DIR="${2:-${ARCHIVE:?}/_analysis/procyon1-2_2026-12}"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
PLOT="${HERE:?}/../procyon7-8_2026-11/plot_tpe_epochs.py"
P12_RUN="${ARCHIVE:?}/Procyon_20211213-20211214/klip_tpe/run_adi6B"
P3_RUN="${ARCHIVE:?}/Procyon_20211219/klip_tpe/run_adi3ann5c1p5"
P4_RUN="${ARCHIVE:?}/Procyon_20211220/klip_tpe/run_adi3ann5"
P34_RUN="${ARCHIVE:?}/Procyon_20211219-20211220/klip_tpe/run_adi3ann5"
P34_OUTER_RUN="${ARCHIVE:?}/Procyon_20211219-20211220/klip_tpe/run_outerB2_annB"
P7_RUN="${ARCHIVE:?}/Procyon_20220218/klip_tpe/run_adi6B"
P8_RUN="${ARCHIVE:?}/Procyon_20220219/klip_tpe/run_adi6B"
P78_RUN="${ARCHIVE:?}/Procyon_20220218-20220219/klip_tpe/run_adi6B"
BASE="${OUT_DIR:?}/procyon_tpe_three_epochs"
# night 1 orange, night 2 blue (the documented palette's first two slots), joint near-black
C1="#eb6834"
C2="#2a78d6"
CJ="#1a1a1a"
[ -d "${OUT_DIR:?}" ] || { echo "no directory ${OUT_DIR:?}" >&2; exit 1; }
[ -f "${PLOT:?}" ] || { echo "no ${PLOT:?}" >&2; exit 1; }
for d in "${P12_RUN:?}" "${P3_RUN:?}" "${P4_RUN:?}" "${P34_RUN:?}" "${P34_OUTER_RUN:?}" "${P7_RUN:?}" "${P8_RUN:?}" "${P78_RUN:?}"; do
  [ -f "${d:?}/final_grid/curve.txt" ] || { echo "no final_grid/curve.txt in ${d:?}" >&2; exit 1; }
done
for ext in png csv txt; do
  if [ -e "${BASE:?}.${ext:?}" ]; then echo "${BASE:?}.${ext:?} exists; move it away first" >&2; exit 1; fi
done
# Dec 19-20 2021 first, so that it fills the legend's first column; the second holds Dec 13-14 2021 and
# Feb 2022; the ″ in labels is the arcsec sign, inside ASCII-quoted strings
# shellcheck disable=SC1111
"${PY:?}" "${PLOT:?}" "${BASE:?}.png" \
  --run "Procyon_3 (Dec 19 2021)" "${C1:?}" dotted "${P3_RUN:?}" \
  --run "Procyon_4 (Dec 20 2021)" "${C2:?}" dotted "${P4_RUN:?}" \
  --run "Procyon_3 + 4 (Dec 19–20 2021)" "${CJ:?}" dotted "${P34_RUN:?}" \
  --run "Procyon_3 + 4, 4.5–5.5″ (Dec 19–20 2021)" "${CJ:?}" "dotted:D" "${P34_OUTER_RUN:?}" \
  --run "Procyon_1 + 2 (Dec 13–14 2021)" "${CJ:?}" "dashed:s" "${P12_RUN:?}" \
  --run "Procyon_7 (Feb 18 2022)" "${C1:?}" solid "${P7_RUN:?}" \
  --run "Procyon_8 (Feb 19 2022)" "${C2:?}" solid "${P8_RUN:?}" \
  --run "Procyon_7 + 8 (Feb 18–19 2022)" "${CJ:?}" solid "${P78_RUN:?}" \
  --title "Procyon at S/N 5: The Dec 13–14 2021 Joint Run Is 2–10× Shallower
Inside 4″ Than the Later Joint Runs" \
  --xlim 0.3 5.6 --csv "${BASE:?}.csv" > "${BASE:?}.txt"
cat "${BASE:?}.txt"
