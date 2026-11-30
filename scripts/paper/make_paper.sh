#!/usr/bin/env bash
# Rebuild the paper outputs from the shipped data: every printed value (values.py) and the five data figures (1, 4 to 7).
# Usage: scripts/paper/make_paper.sh [--out DIR] [--data DIR] [--runs DIR] [--fonts DIR] [--reference DIR] [--breakdown]
#   --out DIR        where the figure PDFs go (default: paper_out)
#   --data DIR       the data folder (default: data/paper)
#   --runs DIR       draw the measured figures from your own runs (scored by run_cells.sh) instead: fresh_data.py
#                    writes <out>/data, values.py and the hash check are skipped, a figure with missing cells is not drawn
#   --fonts DIR      the fonts from env/fonts.sh (default: $MENDSET_FONT_DIR)
#   --reference DIR  compare each PDF with the PDF of the same name in DIR (ignoring the /ID trailer). Without it,
#                    each PDF is checked against <data>/figures.sha256, the hashes of the submitted figures.
#   --breakdown      also render fig_breakdown.pdf (a figure the paper does not include)
# Run it with the Python of env/requirements-figures.txt first on PATH (or set PYTHON).
# Exit status: 0 when every value matches, every figure renders and every compared PDF is equal (with --runs: when
# every figure is drawn).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=paper_out DATA=$ROOT/data/paper RUNS="" FONTS=${MENDSET_FONT_DIR:-} REF="" BREAKDOWN=0
while [ $# -gt 0 ]; do
  case $1 in
    --out) OUT=$2; shift 2 ;;
    --data) DATA=$2; shift 2 ;;
    --runs) RUNS=$2; shift 2 ;;
    --fonts) FONTS=$2; shift 2 ;;
    --reference) REF=$2; shift 2 ;;
    --breakdown) BREAKDOWN=1; shift ;;
    *) sed -n '2,12p' "$0" >&2; exit 2 ;;
  esac
done
[ -n "$FONTS" ] || { echo "make_paper.sh: pass --fonts DIR or set MENDSET_FONT_DIR (env/fonts.sh makes it)" >&2; exit 2; }
PY=${PYTHON:-python3}
# The submitted figures carry this time stamp in their embedded fonts (see figures/body_font.py).
export SOURCE_DATE_EPOCH=1790218171 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"
rc=0
if [ -n "$RUNS" ]; then
  DATA=$OUT/data
  rm -f "$OUT/values.txt" "$OUT"/fig_*.pdf   # outputs of an earlier call never stand beside fresh figures
  echo "== data from $RUNS"
  "$PY" "$HERE/fresh_data.py" "$RUNS" "$DATA" || exit 1
else
  echo "== values"
  "$PY" "$HERE/values.py" --data "$DATA" > "$OUT/values.txt" || rc=1
  tail -n 1 "$OUT/values.txt"
fi
FIGS="fig_motivation fig_parity fig_pause fig_wins fig_overhead"   # script -> PDF it writes
[ $BREAKDOWN = 1 ] && FIGS="$FIGS fig_breakdown"
for f in $FIGS; do
  echo "== $f"
  if [ -f "$DATA/$f.missing" ]; then rm -f "$OUT/$f.pdf"; echo "$f: not drawn, see $DATA/$f.missing"; rc=1; continue; fi
  if ! "$PY" "$HERE/figures/$f.py" --out "$OUT" --data "$DATA" --fonts "$FONTS" > "$OUT/$f.log" 2>&1; then
    rm -f "$OUT/$f.pdf"; echo "$f: render failed, see $OUT/$f.log"; rc=1; continue
  fi
  if [ -n "$REF" ]; then
    if [ -f "$REF/$f.pdf" ]; then
      printf '%s: ' "$f.pdf"; "$PY" "$HERE/pdfcmp.py" "$OUT/$f.pdf" "$REF/$f.pdf" || rc=1
    else
      echo "$f.pdf: no reference in $REF"; rc=1
    fi
  elif [ -n "$RUNS" ]; then echo "$f.pdf: drawn from $DATA (not compared with the paper)"
  elif [ -f "$DATA/figures.sha256" ]; then
    want=$(awk -v f="$f.pdf" '$2 == f {print $1}' "$DATA/figures.sha256")
    got=$("$PY" "$HERE/pdfcmp.py" --sha "$OUT/$f.pdf") || got=ERROR
    if [ -z "$want" ]; then
      echo "$f.pdf: not in figures.sha256"; [ "$f" = fig_breakdown ] || rc=1   # fig_breakdown is not in the paper
    elif [ "$got" = "$want" ]; then echo "$f.pdf: EQUAL to the submitted figure (ignoring /ID)"
    else echo "$f.pdf: DIFF from the submitted figure ($got)"; rc=1; fi
  else
    echo "$f.pdf: not compared (no $DATA/figures.sha256 and no --reference)"; rc=1
  fi
done
echo "make_paper.sh: $([ $rc = 0 ] && echo OK || echo FAILED), outputs in $OUT"
exit $rc
