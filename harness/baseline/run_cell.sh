#!/bin/bash
# run_cell.sh: run one reroute baseline cell (B4, B4K, B4F or RB) on the two allocated nodes.
# Usage: harness/baseline/run_cell.sh <cell file> [<lane>] [<draw id>]
#   cell file  a file name of harness/baseline/cells/ (configs/cells/baseline_*.tsv lists them with their record draw)
#   lane       the lane name, G, Q or R (default: the cell's matched_lane, else G)
#   draw id    default <cell stem>_<YYYYmmddHHMMSS>; the draw folder is ${MENDSET_RUNS}/baseline/draw_<draw id>
# Env: harness/site.env (MENDSET_*, NODE_A, NODE_B, SLURM_JOB_ID). Run it on a host outside NODE_A and NODE_B, for
#   example the login node of the allocation: the drivers count the python processes of the user on the serving nodes.
# Writes: ${MENDSET_RUNS}/baseline/{cells,configs,queues}/ and ${MENDSET_RUNS}/baseline/draw_<draw id>/.
# Exit: the driver's exit status (0 the draw is valid, 3 a failure with every lane proven down, 4 a stop).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${B4_REPO:-$(cd "$HERE/../.." && pwd)}
source "$ROOT/harness/site.env" || exit 2
CELL=${1:?usage: run_cell.sh <cell file> [<lane>] [<draw id>]}
SRC=$HERE/cells/$(basename "$CELL")
[ -f "$SRC" ] || { echo "run_cell: no cell $SRC"; exit 2; }
OUT=$MENDSET_RUNS/baseline
REND=$(MENDSET_ROOT=$ROOT "$MENDSET_PY" "$HERE/render_cell.py" "$SRC" "$OUT") || exit 2
read -r DRV LANE0 RANK FORM <<< "$("$MENDSET_PY" - "$REND" <<'PYKIND'
import json, sys
c = json.load(open(sys.argv[1]))
go, mixed, m = c['cell'].startswith('GO.'), 'mixed' in c, c['method']
if m == 'B4F':
    if c.get('b4f_form') == 'pull after failure':
        raise SystemExit('the pull-after-failure form is not part of this release')
    d = 'hostmem_idle' if c['agentx_client'].endswith('h14_idleload.py') else 'gptoss_hostmem' if go else \
        'hostmem_mixed' if mixed else 'hostmem'
else:
    d = 'core_mixed' if mixed else 'gptoss_b4k' if go and m == 'B4K' else 'core'
form = 'rb' if m == 'RS' and (c.get('rs') or {}).get('restart') == 'same_node' else 'own'
print(d, c.get('matched_lane') or 'G', c['stop_rank'], form)
PYKIND
)"
[ -n "${RANK:-}" ] || { echo "run_cell: cannot read the cell kind of $REND"; exit 2; }
LANE=${2:-$LANE0}
ID=${3:-$(basename "$CELL" .json | tr -c 'A-Za-z0-9_.\n-' _)_$(date +%Y%m%d%H%M%S)}
mkdir -p "$OUT/queues" || exit 97
Q=$OUT/queues/$ID.q
printf '#!cell %s\n%s %s %s\n' "$(basename "$CELL" .json)" "$ID" "$REND" "$RANK" > "$Q"
T0=$(date +%s)
echo "run_cell: $DRV $Q $LANE $FORM (cell $(basename "$CELL"), stop rank $RANK)"
trap 'SIG=1' TERM INT
bash "$ROOT/harness/baseline/drivers/$DRV.sh" "$Q" "$LANE" "$FORM" &
pid=$!
while :; do
  wait "$pid"; rc=$?
  kill -0 "$pid" 2>/dev/null || break
done
case "$DRV" in hostmem*|gptoss_hostmem*)
  timeout 300 bash "$ROOT/harness/baseline/tier/b4f_tier_reap.sh" "$Q" || echo "run_cell: a tier of $Q could not be confirmed stopped" ;;
esac
D=$OUT/draw_$ID
if [ -d "$D" ] && [ ! -d "$D/server_logs" ]; then
  mkdir -p "$D/server_logs"
  for l in "$LANE" "${LANE}S"; do
    for f in "$MENDSET_RUNS/lanes/$l"/logs/sglang_active_X*.log; do [ -e "$f" ] && cp "$f" "$D/server_logs/${l}_$(basename "$f")"; done
    for a in "$MENDSET_RUNS/lanes/$l"/logs/singlestep_archive/*/; do
      e=$(basename "$a"); [[ $e =~ ^[0-9]+$ ]] && (( e >= T0 )) || continue
      for f in "$a"sglang_active_X*.log; do [ -e "$f" ] && cp "$f" "$D/server_logs/${l}_${e}_$(basename "$f")"; done
    done
  done
fi
echo "run_cell: driver rc $rc, draw folder $D"
exit "$rc"
