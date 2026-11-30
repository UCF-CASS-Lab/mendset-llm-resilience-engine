#!/usr/bin/env bash
# Run the CPU tests of the release, each test file against the patched SGLang build it targets
# (tests/BUILD_OF_TEST.tsv, one row per file and build).
# Usage: bash tests/run_cpu_tests.sh [<env python>] [<builds folder>]
#   <env python>     python of the serving environment, default $MENDSET_PY, else python3 on PATH
#   <builds folder>  holds <build>/python for each build, default $MENDSET_BUILDS, else the builds folder
#                    that scripts/install.sh writes by default
# Optional environment: JOBS (files run in parallel, default 4), TIMEOUT_S (per file, default 600).
# No GPU, model or network is needed. Prints one line per file and a SUMMARY line, exits 1 on any failure.
# A timeout, a missing build and a file that runs no test count as failures.
set -uo pipefail
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$T")
PY=${1:-${MENDSET_PY:-python3}}
WORK=$ROOT/work
BUILDS=$(realpath -m "${2:-${MENDSET_BUILDS:-$WORK/builds}}")
JOBS=${JOBS:-4}
TIMEOUT_S=${TIMEOUT_S:-600}
command -v "$PY" >/dev/null || { echo "no python: $PY" >&2; exit 2; }
OUT=$(mktemp -d "${TMPDIR:-/tmp}/mendset-cpu-tests.XXXXXX")
export T ROOT PY BUILDS TIMEOUT_S OUT

run_one() {  # <row number> <test file under tests/> <build>
  local n=$1 f=$2 b=$3 log=$OUT/$1.log rc summary p fl e s
  local rt=$BUILDS/$b/python work=$OUT/work.$1
  mkdir -p "$work"
  if [ ! -d "$rt/sglang/srt" ]; then
    echo "missing build tree $rt" > "$log"; rc=3
  elif [[ $f == examples/* ]]; then
    (cd "$work" && TMPDIR=$work PYTHONPATH=$rt:$ROOT E39_RT=$rt PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1 \
      CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 timeout "$TIMEOUT_S" "$PY" "$T/$f") > "$log" 2>&1
    rc=$?
  else
    (cd "$work" && TMPDIR=$work PYTHONPATH=$rt:$ROOT E39_RT=$rt PYTHONDONTWRITEBYTECODE=1 TRITON_INTERPRET=1 \
      CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 timeout "$TIMEOUT_S" "$PY" -m pytest -q -p no:cacheprovider \
      --no-header -rfE --rootdir "$T" "$T/$f") > "$log" 2>&1
    rc=$?
  fi
  count() { tail -n 1 "$log" | grep -oE "[0-9]+ $1" | head -n 1 | cut -d' ' -f1; }
  if [[ $f == examples/* ]]; then
    p=$(( rc == 0 ? 1 : 0 )); fl=$(( rc == 0 ? 0 : 1 )); e=0; s=0
  else
    p=$(count passed); fl=$(count failed); e=$(count error); s=$(count skipped)
    p=${p:-0}; fl=${fl:-0}; e=${e:-0}; s=${s:-0}
  fi
  summary=$(tail -n 1 "$log" | cut -c1-160)
  local status=PASS
  [ "$rc" -eq 0 ] && [ "$p" -gt 0 ] || status=FAIL
  [ "$rc" -eq 124 ] && summary="timeout after ${TIMEOUT_S}s"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$status" "$f" "$b" "$p" "$((fl + e))" "$s" "$rc" "$summary" > "$OUT/$n.res"
  printf '%s %s [%s] passed=%s failed=%s skipped=%s\n' "$status" "$f" "$b" "$p" "$((fl + e))" "$s"
}
export -f run_one

awk -F'\t' 'NR > 1 && $1 !~ /^#/ && NF >= 2 {print NR, $1, $2}' "$T/BUILD_OF_TEST.tsv" \
  | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _

files=0 bad=0 tp=0 tf=0 ts=0
for r in "$OUT"/*.res; do
  [ -e "$r" ] || continue
  IFS=$'\t' read -r status f b p fl s rc summary < "$r"
  files=$((files + 1)); tp=$((tp + p)); tf=$((tf + fl)); ts=$((ts + s))
  if [ "$status" != PASS ]; then
    bad=$((bad + 1)); echo "FAILED $f [$b] rc=$rc: $summary (log $OUT/$(basename "$r" .res).log)"
  fi
done
rows=$(awk -F'\t' 'NR > 1 && $1 !~ /^#/ && NF >= 2' "$T/BUILD_OF_TEST.tsv" | wc -l)
[ "$files" -eq "$rows" ] || { echo "only $files of $rows rows reported a result"; bad=$((bad + rows - files)); }
echo "SUMMARY files=$rows files_passed=$((rows - bad)) files_failed=$bad tests_passed=$tp tests_failed=$tf tests_skipped=$ts logs=$OUT"
[ "$bad" -eq 0 ]
