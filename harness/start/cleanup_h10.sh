#!/bin/bash
# The supervisor outlives each bounded attempt and resumes from the same receipt.
set -euo pipefail
PY=${1:?launch interpreter}
shift
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BOUND=$(timeout 15 "$PY" -B "$HERE/dram_config.py" bound)
[[ $BOUND =~ ^[1-9][0-9]*$ ]] || exit 97
for attempt in 1 2; do
  rc=0
  timeout --signal=TERM --kill-after=5 "$BOUND" "$PY" -B "$HERE/dram_config.py" "$@" || rc=$?
  [ "$rc" = 0 ] && exit 0
  case "$rc" in 124|137) ;; *) exit "$rc" ;; esac
  printf 'DRAM cleanup attempt %s timed out. Resuming the receipt.\n' "$attempt" >&2
done
exit "$rc"
