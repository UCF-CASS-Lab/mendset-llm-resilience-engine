#!/bin/bash
# Run the paper's GPU cells one at a time on the two nodes of one allocation, then score them.
# Usage: scripts/run_cells.sh [--model flash|qwen30b|gptoss|all] [--mode smoke|full] [--from CELL] [--only CELL]
#                             [--shard I/N] [--dry-run]
#   --model   the cells of one model (default all). The two-node microbenchmarks count as flash.
#   --mode    configs/cells/smoke.tsv (default, 16 cells) or configs/cells/full.tsv (every 1M cell of the paper).
#   --from    start at this cell of the list.  --only  run only this cell.
#   --shard   I/N: the I-th of N parts of the list, cut by measured minutes. Shards stay the same on a resume.
#   --dry-run list the cells, their state and the measured minutes, and run nothing (no allocation needed).
# Run it on a login node, never on one of the two nodes, detached, for example:
#   export SLURM_JOB_ID=<job>; nohup scripts/run_cells.sh --mode smoke > run_cells.log 2>&1 &
#   tmux new -d -s mendset -e SLURM_JOB_ID=$SLURM_JOB_ID 'scripts/run_cells.sh --mode full 2>&1 | tee -a run_cells.log'
# Each cell writes ${MENDSET_RUNS}/cells/<cell>/: command, start, end, rc, console.log, and DONE (rc accepted) or
# FAIL. A cell with DONE is skipped, so the same command resumes. A cell without DONE starts again, and the folders
# its last try left (column outputs) move to ${MENDSET_RUNS}.retired/<cell>/<time>/ first (they are not scored).
# A cell starts only when the job has its need_min minutes left (a Mendset draw checks its own launch window), else it
# waits for the next allocation. A failed cell is recorded as FAIL and the run goes on. Exit 9 (a safety violation)
# and 3 failed cells in a row (most likely a setup problem) stop the run, and so does a job that has ended.
# A TERM or INT stops the run after the running cell, a second one TERMs the cell.
# At the end: harness/score/score_runs.py, then scripts/paper/compare_runs.py.
# Exit: 0 every cell DONE, 1 a cell or the scoring failed, 2 refused or stopped, 3 a safety violation or 3 failures in a row,
# 4 cells left for lack of time in the job (resume in a new allocation with the same command).
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
usage() { sed -n '2,21p' "$0" | cut -c3-; exit "${1:-2}"; }
MODEL=all MODE=smoke FROM= ONLY= SHARD=1/1 DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL=${2:-}; shift 2 || usage ;;
    --mode) MODE=${2:-}; shift 2 || usage ;;
    --from) FROM=${2:-}; shift 2 || usage ;;
    --only) ONLY=${2:-}; shift 2 || usage ;;
    --shard) SHARD=${2:-}; shift 2 || usage ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "run_cells: unknown argument $1" >&2; usage ;;
  esac
done
[[ $MODEL =~ ^(flash|qwen30b|gptoss|all)$ && $MODE =~ ^(smoke|full)$ && $SHARD =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] \
  && (( BASH_REMATCH[1] <= BASH_REMATCH[2] )) || usage
SI=${BASH_REMATCH[1]} SN=${BASH_REMATCH[2]}
LIST=$ROOT/configs/cells/$MODE.tsv
if [ -f "$ROOT/harness/site.env" ]; then source "$ROOT/harness/site.env" || exit 2
elif [ "$DRY" = 0 ]; then echo "run_cells: copy harness/site.env.example to harness/site.env and set it" >&2; exit 2; fi
# the drill readers parse the server-log stamps in this zone
[ "$DRY" = 1 ] || { [ "${TZ:-}" = America/Chicago ] && [ "${MENDSET_LOG_TZ:-}" = America/Chicago ]; } ||
  { echo "run_cells: set TZ and MENDSET_LOG_TZ to America/Chicago in harness/site.env" >&2; exit 2; }
RUNS=${MENDSET_RUNS:-$ROOT/runs}

# the cells: model filter, then the shard by the midpoint of each cell's measured minutes (30 when not measured)
mapfile -t CELLS < <(awk -F'\t' -v m="$MODEL" -v si="$SI" -v sn="$SN" '
  NR > 1 && (m == "all" || $2 == m) { r[++k] = $0; t[k] = ($7 == "NA") ? 30 : $7; tot += t[k] }
  END { for (i = 1; i <= k; i++) { mid = c + t[i] / 2; c += t[i]; s = int(mid * sn / tot) + 1; if (s > sn) s = sn
          if (s == si) print r[i] } }' "$LIST")
pick() { local i; for i in "${!CELLS[@]}"; do [ "${CELLS[$i]%%$'\t'*}" = "$1" ] && { echo "$i"; return; }; done
  echo "run_cells: no cell $1 in this selection of $MODE.tsv" >&2; exit 2; }
[ -n "$FROM" ] && { i=$(pick "$FROM") || exit 2; CELLS=("${CELLS[@]:$i}"); }
[ -n "$ONLY" ] && { i=$(pick "$ONLY") || exit 2; CELLS=("${CELLS[$i]}"); }

if [ "$DRY" = 1 ]; then
  [ ${#CELLS[@]} -gt 0 ] || { echo "$MODE $MODEL shard $SHARD: no cells"; exit 0; }
  awk -F'\t' -v runs="$RUNS" '{ st = "todo"; f = runs "/cells/" $1
      if (system("test -e \047" f "/DONE\047") == 0) st = "DONE"; else if (system("test -e \047" f "/FAIL\047") == 0) st = "FAIL"
      printf "%3d %-48s %-5s %6s min  %s\n", $9, $1, st, $7, $5
      if ($7 != "NA") { tot += $7; if (st != "DONE") todo += $7 } else na++ }
    END { printf "%s: %d cells, %.1f measured minutes (%.1f h), %.1f minutes not DONE, %d without a measured time\n",
          mode, NR, tot, tot / 60, todo, na }' mode="$MODE $MODEL shard $SHARD" <(printf '%s\n' "${CELLS[@]}")
  exit 0
fi

# the allocation: a running job with two nodes, and this host is neither of them
JOB=${SLURM_JOB_ID:-}
[ -n "$JOB" ] || { echo "run_cells: set SLURM_JOB_ID to the job of the allocation (scripts/alloc.sh prints it)" >&2; exit 2; }
read -r STATE NODES <<< "$(timeout 60 squeue -h -j "$JOB" -o '%T %N' 2>/dev/null)"
[ "$STATE" = RUNNING ] || { echo "run_cells: job $JOB is not RUNNING (${STATE:-not found})" >&2; exit 2; }
mapfile -t NN < <(timeout 60 scontrol show hostnames "$NODES")
[ "${#NN[@]}" = 2 ] || { echo "run_cells: job $JOB has ${#NN[@]} nodes ($NODES), it needs 2" >&2; exit 2; }
[ -n "${NODE_A:-}" ] && [ -n "${NODE_B:-}" ] || { NODE_A=${NN[0]} NODE_B=${NN[1]}; }
# NODE_A and NODE_B set by hand must be the two nodes of this job (a stale pair from an earlier job is refused)
[ "${NODE_A%%.*}" != "${NODE_B%%.*}" ] && [[ " ${NN[*]%%.*} " == *" ${NODE_A%%.*} "* && " ${NN[*]%%.*} " == *" ${NODE_B%%.*} "* ]] ||
  { echo "run_cells: NODE_A=$NODE_A and NODE_B=$NODE_B are not the two nodes of job $JOB (${NN[*]})" >&2; exit 2; }
export SLURM_JOB_ID=$JOB NODE_A NODE_B
H=$(hostname -s)
[ "$H" != "${NODE_A%%.*}" ] && [ "$H" != "${NODE_B%%.*}" ] || {
  echo "run_cells: this host ($H) is a node of the allocation; run it on a login node (the stops are proven from outside)" >&2; exit 2; }
mkdir -p "$RUNS/cells" || exit 2
[ -e "$ROOT/runs" ] || ln -s "$RUNS" "$ROOT/runs" || exit 2
[ "$(cd "$ROOT/runs" && pwd -P)" = "$(cd "$RUNS" && pwd -P)" ] || { echo "run_cells: $ROOT/runs is not MENDSET_RUNS ($RUNS)" >&2; exit 2; }
exec 9> "$RUNS/cells/.lock"
flock -n 9 || { echo "run_cells: another run_cells.sh uses $RUNS" >&2; exit 2; }

left_min() {  # minutes left in the job (squeue %L: [D-]HH:MM:SS, MM:SS, UNLIMITED)
  local l d=0 h=0 m=0 s=0 i ok=0 e=$RUNS/cells/.squeue.err  # -1: squeue gave no answer for 5 tries, -2: the job ended
  for i in 1 2 3 4 5; do
    if l=$(timeout 60 squeue -h -j "$JOB" -o %L 2> "$e"); then ok=1; break; fi
    grep -q "Invalid job id" "$e" && { echo -2; return; }
    sleep 60
  done
  [ "$ok" = 1 ] || { echo -1; return; }
  [ "$l" = UNLIMITED ] && { echo 999999; return; }
  [[ $l == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
  IFS=: read -r -a p <<< "$l"
  case ${#p[@]} in 3) h=${p[0]} m=${p[1]} s=${p[2]} ;; 2) m=${p[0]} s=${p[1]} ;; *) echo -2; return ;; esac  # empty: ended
  echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m ))
}
stamp() { echo "$(date +%s) $(date '+%F %T %Z')"; }
# A failed draw can leave its parity group in /dev/shm, and the start check of every later cell then waits on it. The
# harness's own cleanup removes a group whose processes are gone (dram_config.py cleanup-dead), never a live one.
clean_dead() {
  local h out
  for h in "$NODE_A" "$NODE_B"; do
    out=$(timeout 900 ssh -n -o BatchMode=yes -o ConnectTimeout=10 "$h" "pgrep -u \$(id -u) -f \
'[s]glang|[g]hostserve_coordinator.py|[g]hostserve_node_watcher.py' > /dev/null && echo 'server processes run, skipped' ||
bash '$ROOT/harness/start/cleanup_h10.sh' '$MENDSET_PY' cleanup-dead --draw-dir '$RUNS/dram/dead' 2>&1 | tail -n 3") ||
      out="ssh rc $?"
    [ -z "$out" ] || echo "run_cells: dead parity cleanup on $h: $out"
  done
}
PID=
stop() {
  if [ "$STOP" = 1 ] && [ -n "$PID" ]; then echo "run_cells: TERM to the process group $PID of the cell"; kill -TERM -- "-$PID"
  else echo "run_cells: stopping after the running cell ends (a second TERM or INT stops it now)"; fi; STOP=1; }
trap stop TERM INT
# a lane's step pid file left by an earlier job (time limit, second TERM) is set aside unless it names a live srun step
# launcher of this host, so no stop or start signals an unrelated process group
for f in "$RUNS"/lanes/*/logs/singlestep_step.pid; do
  [ -f "$f" ] || continue
  ps -o args= -p "$(cat "$f")" 2>/dev/null | grep -q -E "srun --jobid=$JOB( |\$)" || { mv -f "$f" "$f.stale" && echo "run_cells: set aside the stale $f"; }
done
STOP=0 FAILED=() LATER=() RC=0 LAST_LEFT= LAST_AT= INROW=0
echo "run_cells: $MODE, model $MODEL, shard $SHARD, ${#CELLS[@]} cells, job $JOB, nodes $NODE_A $NODE_B, runs $RUNS"
for row in "${CELLS[@]}"; do
  IFS=$'\t' read -r CELL MDL KIND _ CMD DRAW MIN _ PRIO OKRC NEED OUTS _ OKV <<< "$row"
  D=$RUNS/cells/$CELL
  [ -e "$D/DONE" ] && { echo "skip $PRIO $CELL: DONE ($(cat "$D/DONE"))"; continue; }
  have=$(left_min)
  [ "$have" = -2 ] && { echo "run_cells: job $JOB has ended, stopping before $CELL"; RC=2; break; }
  if [ "$have" != -1 ]; then LAST_LEFT=$have LAST_AT=$(date +%s)
  elif [ -n "$LAST_LEFT" ]; then  # squeue did not answer: count down from the last reading
    have=$(( LAST_LEFT - ($(date +%s) - LAST_AT) / 60 )); echo "run_cells: squeue unreadable, $have minutes left by the last reading"
  else echo "run_cells: cannot read the time left in job $JOB from squeue, stopping before $CELL"; RC=2; break; fi
  (( have >= NEED )) || { echo "later $PRIO $CELL: it needs $NEED minutes left in job $JOB, $have left"; LATER+=("$CELL"); continue; }
  T=$(date +%Y%m%d_%H%M%S)
  for o in $OUTS; do  # what an earlier try of this cell left: the draw scripts refuse an existing draw folder
    [ "$o" != - ] && [ -e "$RUNS/$o" ] || continue
    mkdir -p "$(dirname "$RUNS.retired/$CELL/$T/$o")" && mv "$RUNS/$o" "$RUNS.retired/$CELL/$T/$o" || { RC=2; break 2; }
    echo "run_cells: moved an earlier try $o to $RUNS.retired/$CELL/$T/"
    # the scores and the scorer view of the earlier try go too, so the next scoring starts from the draws alone
    if [ -d "$RUNS/scored" ]; then mv "$RUNS/scored" "$RUNS.retired/$CELL/$T/scored" || { RC=2; break 2; }; fi
  done
  mkdir -p "$D" && rm -f "$D/FAIL" "$D/end" "$D/rc" || { RC=2; break; }
  printf '%s\n' "$CMD" > "$D/command"; clean_dead; stamp > "$D/start"
  echo "run $PRIO $CELL ($MDL $KIND, about $MIN min) start $(date '+%F %T %Z')"
  read -r -a ARGV <<< "$CMD"
  (cd "$ROOT" && exec setsid bash "${ARGV[@]}") > "$D/console.log" 2>&1 < /dev/null 9>&- &
  PID=$!
  while :; do wait "$PID"; rc=$?; kill -0 "$PID" 2>/dev/null || break; done
  # a signal can end the wait just as the cell exits: read the cell's own status then
  if [ "$rc" -gt 128 ]; then wait "$PID" 2>/dev/null; r=$?; [ "$r" != 127 ] && rc=$r; fi
  PID=
  stamp > "$D/end"; echo "$rc" > "$D/rc"
  ok=0; [[ ",$OKRC," == *",$rc,"* ]] && ok=1
  if [ "$ok" = 1 ] && [ "$rc" != 0 ] && [[ $CMD == harness/drill/* ]]; then
    # a drill's accepted non-zero exit counts only when its final verdict starts as the verdict of the draw behind the
    # paper (column ok_verdict, which ends in "cleanup confirmed") and holds no safety violation
    f=$RUNS/drills/drill_$DRAW/final_verdict.txt; l=$(head -n 1 "$f" 2>/dev/null)
    [ -n "${OKV:-}" ] && [ "$OKV" != - ] && [[ $l == "$OKV"* ]] && ! grep -q SAFETY_VIOLATION "$f" ||
      { ok=0; echo "run_cells: rc $rc of $CELL is accepted only with a final verdict that starts '${OKV:--}' ($f)"; }
  fi
  if [ "$ok" = 1 ]; then
    echo "rc=$rc $(date +%s)" > "$D/DONE"; echo "done $PRIO $CELL rc $rc"; INROW=0
  else
    echo "rc=$rc $(date +%s)" > "$D/FAIL"; FAILED+=("$CELL"); RC=1; INROW=$((INROW + 1))
    echo "FAIL $PRIO $CELL rc $rc (accepted: $OKRC). Last lines of $D/console.log:"; tail -n 15 "$D/console.log" | sed 's/^/  | /'
    if [ "$rc" = 9 ]; then
      echo "run_cells: STOP. $CELL ended with exit 9 (a safety violation or a reader error). Read $D/console.log and the"
      echo "  draw folder before any other cell runs, then run the same command again."
      RC=3; break
    elif [ "$INROW" -ge 3 ]; then
      echo "run_cells: STOP. 3 cells in a row failed, most likely a setup problem. Read their console logs, fix the"
      echo "  cause, then run the same command again."
      RC=3; break
    fi
  fi
  [ "$STOP" = 1 ] && { echo "run_cells: stopped by a signal after $CELL"; RC=2; break; }
done
[ ${#FAILED[@]} -gt 0 ] && echo "run_cells: failed cells: ${FAILED[*]}"
[ ${#LATER[@]} -gt 0 ] && { echo "run_cells: not started for lack of time in the job: ${LATER[*]}"; [ "$RC" = 0 ] && RC=4; }
[ -d "$RUNS.retired" ] && echo "run_cells: earlier tries moved aside (not scored): $(cd "$RUNS.retired" && ls -d */* | tr '\n' ' ')"
if [ "$STOP" = 0 ] && [ -f "$ROOT/harness/score/score_runs.py" ] && compgen -G "$RUNS/cells/*/DONE" > /dev/null; then
  echo "run_cells: scoring $RUNS into $RUNS/scored (log $RUNS/scored.log)"
  if (cd "$ROOT" && "$MENDSET_PY" harness/score/score_runs.py "$RUNS" "$RUNS/scored" --rescore) > "$RUNS/scored.log" 2>&1; then
    # compare_runs.py exits 3 when no fresh cell has a paper value (for example gpt-oss only): that is no failure
    (cd "$ROOT" && "$MENDSET_PY" scripts/paper/compare_runs.py "$RUNS/scored" --out "$RUNS/scored/compare_runs.csv") \
      >> "$RUNS/scored.log" 2>&1
    case $? in
      0) echo "run_cells: the comparison with the paper is $RUNS/scored/compare_runs.csv" ;;
      3) echo "run_cells: no cell to compare with the paper yet, see $RUNS/scored.log" ;;
      *) echo "run_cells: the comparison with the paper failed, see $RUNS/scored.log"; [ "$RC" = 0 ] && RC=1 ;;
    esac
  else echo "run_cells: scoring failed, see $RUNS/scored.log"; [ "$RC" = 0 ] && RC=1; fi
fi
exit "$RC"
