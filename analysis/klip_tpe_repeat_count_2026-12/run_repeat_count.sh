#!/usr/bin/env bash
# Count repeated records in klip-tpe runs' results.jsonl, report only.
#
# Usage: run_repeat_count.sh DEDUP_SCRIPT OUT_FILE RUN_DIR [RUN_DIR ...]
#
# Runs klip-tpe's scripts/dedup_results.py on each run directory without --write or
# --in-place, so nothing in the runs changes. For each run it reports the records, the
# repeats it would drop, the records kept, and how many of the repeats hold another trial
# than the first record of their index (printed only when there are any).
#
# DEDUP_SCRIPT  klip-tpe's scripts/dedup_results.py (at d33ebe7, the same as 01775a7's).
# OUT_FILE      report to write; it must not exist.
# RUN_DIR       klip-tpe run directories, each holding results.jsonl.
#
# Writes OUT_FILE: the script's sha256 and the UTC date, then each run's report; prints it.
set -euo pipefail
DEDUP="${1:?usage: run_repeat_count.sh DEDUP_SCRIPT OUT_FILE RUN_DIR ...}"
OUT="${2:?usage: run_repeat_count.sh DEDUP_SCRIPT OUT_FILE RUN_DIR ...}"
shift 2
[ "$#" -ge 1 ] || { echo "no run directories given" >&2; exit 1; }
[ -e "${OUT:?}" ] && { echo "exists: ${OUT:?}" >&2; exit 1; }
{
  echo "dedup_results.py sha256 $(sha256sum "${DEDUP:?}" | cut -d' ' -f1)"
  echo "date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for r in "$@"; do
    python3 -I -B "${DEDUP:?}" "${r:?}"
  done
} > "${OUT:?}"
cat "${OUT:?}"
