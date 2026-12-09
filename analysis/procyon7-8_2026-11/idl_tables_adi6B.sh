#!/usr/bin/env bash
# Tabulate Kevin's IDL contrast curves of Procyon_7, Procyon_8 and Procyon_7-8 combined at S/N 5.
#
# usage: bash analysis/procyon7-8_2026-11/idl_tables_adi6B.sh [ARCHIVE] [OUT_DIR]
#
# Runs ../procyon4_2026-11/idl_curves_compare.py on the versions of contrastcurve_nomic.pro:
#   Procyon_7 (Procyon_20220218/IDL/): contrast/ (Dec 2025) and contrast-old/ (Dec 2024) save files,
#     S/N 5, 20 position angles at 0.4-5.5" (7-12 not recovered at 4.0-5.5"). contrast-older/
#     (Mar 2022) is a PDF stopped at test 3 of 200 and is left out.
#   Procyon_8 (Procyon_20220219/IDL/): contrast/ (Dec 2025, S/N 5), stopped after 6 of 20 position
#     angles, tabulated for the record; contrast-old/ (Dec 2024, S/N 5), 18 of 20.
#   Procyon_7-8 (Procyon_20220218-20220219/IDL/contrast/): the Jan 2025 save file (S/N 5, 20 position
#     angles; every test failed at 0.40 and 0.50"; one value of exactly 1.000e-3 at 1.00", PA 198) and
#     "Procyon_7-8_contrast_curve 2.pdf" (Oct 2024, no save file), tabulated for the record. It was
#     drawn at test 240 of 240, so its black line is the mean of the first 19 position angles; its
#     threshold is not recorded (its last test reads S/N 4.84, inside the S/N-5 acceptance window, and
#     the code's threshold is 5). Eight of its gray points sit at exactly 1.0e-3 at 0.40-0.50", the
#     plot's top edge, and at 0.40" its black line includes a value not drawn (4.4 % above the mean
#     of the points drawn), so procyon_curves_figure_adi6B.sh leaves it out.
# The *_temp_curve.pdf files come from another routine (contrastcurve_procyon_4.pro) and are left out,
# as for Procyon 3 and 4.
#
# Parameters
# ----------
# ARCHIVE : str, default /mnt/RAID64TB/NOMIC
#     The NOMIC archive.
# OUT_DIR : str, default ARCHIVE/_analysis/procyon7-8_2026-11
#     Directory of the outputs, which must exist.
# PY : environment variable, default python3
#     Python with numpy, scipy and PyMuPDF (idl_curves_compare.py imports idl_curve_pdf.py).
#
# Returns
# -------
# OUT_DIR/procyon7_idl_curves_snr5.{csv,txt} : file
#     The Procyon_7 table (columns dec2025_sav, dec2024_sav) and the printed table with the
#     position-angle counts.
# OUT_DIR/procyon8_idl_curves_snr5.{csv,txt} : file
#     The Procyon_8 table (dec2025_sav, dec2024_sav).
# OUT_DIR/procyon7-8_idl_curves_snr5.{csv,txt} : file
#     The Procyon_7-8 table (jan2025_sav, oct2024_pdf).
# An existing output is not overwritten: the script stops before writing anything.
set -euo pipefail
ARCHIVE="${1:-/mnt/RAID64TB/NOMIC}"
OUT_DIR="${2:-${ARCHIVE:?}/_analysis/procyon7-8_2026-11}"
PY="${PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]:?}")" && pwd)"
CMP="${HERE:?}/../procyon4_2026-11/idl_curves_compare.py"
P7="${ARCHIVE:?}/Procyon_20220218/IDL"
P8="${ARCHIVE:?}/Procyon_20220219/IDL"
P78="${ARCHIVE:?}/Procyon_20220218-20220219/IDL/contrast"
P7_DEC2025="${P7:?}/contrast/Procyon_7_contrast_output.sav"
P7_DEC2024="${P7:?}/contrast-old/Procyon_7_contrast_output.sav"
P8_DEC2025="${P8:?}/contrast/Procyon_8_contrast_output.sav"
P8_DEC2024="${P8:?}/contrast-old/Procyon_8_contrast_output.sav"
P78_JAN2025="${P78:?}/Procyon_7-8_contrast_output.sav"
P78_OCT2024="${P78:?}/Procyon_7-8_contrast_curve 2.pdf"
[ -d "${OUT_DIR:?}" ] || { echo "no directory ${OUT_DIR:?}" >&2; exit 1; }
for t in procyon7 procyon8 procyon7-8; do
  for ext in csv txt; do
    f="${OUT_DIR:?}/${t:?}_idl_curves_snr5.${ext:?}"
    if [ -e "${f:?}" ]; then echo "${f:?} exists; move it away first" >&2; exit 1; fi
  done
done
for f in "${P7_DEC2025:?}" "${P7_DEC2024:?}" "${P8_DEC2025:?}" "${P8_DEC2024:?}" "${P78_JAN2025:?}" "${P78_OCT2024:?}"; do
  [ -f "${f:?}" ] || { echo "missing ${f:?}" >&2; exit 1; }
done
"${PY:?}" "${CMP:?}" "${OUT_DIR:?}/procyon7_idl_curves_snr5.csv" 5 \
  "dec2025_sav:5:${P7_DEC2025:?}" "dec2024_sav:5:${P7_DEC2024:?}" > "${OUT_DIR:?}/procyon7_idl_curves_snr5.txt"
"${PY:?}" "${CMP:?}" "${OUT_DIR:?}/procyon8_idl_curves_snr5.csv" 5 \
  "dec2025_sav:5:${P8_DEC2025:?}" "dec2024_sav:5:${P8_DEC2024:?}" > "${OUT_DIR:?}/procyon8_idl_curves_snr5.txt"
"${PY:?}" "${CMP:?}" "${OUT_DIR:?}/procyon7-8_idl_curves_snr5.csv" 5 \
  "jan2025_sav:5:${P78_JAN2025:?}" "oct2024_pdf:5:${P78_OCT2024:?}" > "${OUT_DIR:?}/procyon7-8_idl_curves_snr5.txt"
cat "${OUT_DIR:?}/procyon7_idl_curves_snr5.txt" "${OUT_DIR:?}/procyon8_idl_curves_snr5.txt" \
  "${OUT_DIR:?}/procyon7-8_idl_curves_snr5.txt"
