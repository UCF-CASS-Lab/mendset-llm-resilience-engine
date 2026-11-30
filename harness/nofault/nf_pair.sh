#!/bin/bash
# Run one no-fault pair: the M arm (Mendset protection on) on NODE_A and the C0 arm (protection off) on NODE_B at the
# same time, each with nf_arm.sh, then the receipt with nf_receipt.sh. The C0 cell gives start_offset_s, the start of
# C0 minus the start of M in the try (negative: C0 first). Each arm names the other (NF_PARTNER), and both
# start their load at the pair gate, when both servers are ready, so the two arrival windows line up on any site.
# Usage: harness/nofault/nf_pair.sh <pair> [try 01..05]      for example: FL.AX1MM.NF.F13PH15 02
#   The pairs and tries are in configs/cells/nofault_full.tsv. A draw folder that exists refuses (one draw per id).
# Env: harness/site.env (NODE_A, NODE_B, SLURM_JOB_ID, MENDSET_*). Run it on a host that is neither node (the arm
#   proves a node clean by counting the user's python processes on it), with ssh to both nodes and srun into the job.
#   A retake of the same pair and try needs the two drill folders removed first.
# Writes: ${MENDSET_RUNS}/drills/drill_<draw id> of each arm, ${MENDSET_RUNS}/nf/draws/<cell>.q (the draw lines the
# receipt reads), ${MENDSET_RUNS}/nf/[try<NN>/]<pair> (the receipt). Exit: the rc of nf_receipt.sh (0 receipt and
# marker written, 3 not valid, 2 refused, 1 tool failed), or 2 when the pair does not start.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P); source "$R/harness/site.env" || exit 2
PAIR=${1:?usage: nf_pair.sh <pair> [try 01..05]} TRY=${2:-01}
: "${NODE_A:?NODE_A is not set}" "${NODE_B:?NODE_B is not set}" "${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
[[ $TRY =~ ^0[1-5]$ ]] || { echo "try must be 01 to 05" >&2; exit 2; }
# the receipt reads runs/ under the clone: it must be MENDSET_RUNS or a link to it
mkdir -p "$MENDSET_RUNS/drills" "$MENDSET_RUNS/nf/draws" || exit 2
[ -e "$R/runs" ] || ln -s "$MENDSET_RUNS" "$R/runs" || exit 2
[ "$(cd "$R/runs" && pwd -P)" = "$(cd "$MENDSET_RUNS" && pwd -P)" ] || { echo "$R/runs is not MENDSET_RUNS" >&2; exit 2; }
V=$("$MENDSET_PY" -I - "$R" "$PAIR" "$TRY" <<'EOF'
import shlex, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1] + '/harness/nofault')
import nf_pair_cells15 as P
repo, pair, tr = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cs = P.cells(repo)
hit = P.pairs(cs).get(pair) or []
if len(hit) != 1:
    sys.exit('pair %s: %d try-01 M cells in %s (want 1)' % (pair, len(hit), P.CELLS))
suf = '-s1.json' if tr == '01' else '-s1-r%d.json' % int(tr)
for arm, stem in zip(('M', 'C0'), hit[0]):
    if stem + suf not in cs:
        sys.exit('%s cell %s/%s absent' % (arm, P.CELLS, stem + suf))
    c = cs[stem + suf][2]
    if c.get('arm') != arm or not str(c.get('draw_id', '')).endswith('_' + tr):
        sys.exit('%s: arm %s, draw id %s' % (stem + suf, c.get('arm'), c.get('draw_id')))
    for k, v in (('CELL', '%s/%s' % (P.CELLS, stem + suf)), ('ID', c['draw_id']), ('LANE', c['lane']),
                 ('ROLE', c['role']), ('OFF', str(int(c.get('start_offset_s', 0))))):
        print('%s%s=%s' % (arm, k, shlex.quote(v)))
EOF
) || { echo "the cells of $PAIR try $TRY do not resolve" >&2; exit 2; }
eval "$V"  # shlex-quoted assignments only
[ "$MROLE" != "$C0ROLE" ] || { echo "the two arms have the same role $MROLE (one lane folder)" >&2; exit 2; }
DM=$MENDSET_RUNS/drills/drill_$MID DC=$MENDSET_RUNS/drills/drill_$C0ID
mkdir "$DM" && mkdir "$DC" || { echo "a draw folder exists, never a second draw" >&2; exit 2; }
printf '%s %s %s 1 off\n' "$MID" "$MLANE" "$MCELL" > "$MENDSET_RUNS/nf/draws/$(basename "$MCELL" .json).q"
printf '%s %s %s 1 off\n' "$C0ID" "$C0LANE" "$C0CELL" > "$MENDSET_RUNS/nf/draws/$(basename "$C0CELL" .json).q"
PM= PC=
trap '[ -z "$PM" ] || kill -TERM "$PM" 2> /dev/null; [ -z "$PC" ] || kill -TERM "$PC" 2> /dev/null' TERM INT HUP
echo "$(date '+%F %T %Z') pair $PAIR try $TRY: M $MID on $NODE_A, C0 $C0ID on $NODE_B, C0 start offset $C0OFF s"
arm_m() { NF_PARTNER=$DC bash "$R/harness/nofault/nf_arm.sh" "$DM" "$MCELL" "$MLANE" "$NODE_A" "$MROLE" > "$DM/arm.stdout" 2>&1 < /dev/null & PM=$!; }
arm_c() { NF_PARTNER=$DM bash "$R/harness/nofault/nf_arm.sh" "$DC" "$C0CELL" "$C0LANE" "$NODE_B" "$C0ROLE" > "$DC/arm.stdout" 2>&1 < /dev/null & PC=$!; }
if [ "$C0OFF" -ge 0 ]; then arm_m; sleep "$C0OFF" & wait $!; arm_c
else arm_c; sleep "${C0OFF#-}" & wait $!; arm_m; fi
wait "$PM"; wait "$PC"
echo "$(date '+%F %T %Z') M: $(head -n 1 "$DM/final_verdict.txt" 2>/dev/null) | C0: $(head -n 1 "$DC/final_verdict.txt" 2>/dev/null)"
bash "$R/harness/nofault/nf_receipt.sh" "$PAIR" "$TRY"
