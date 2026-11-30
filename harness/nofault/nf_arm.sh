#!/bin/bash
# One arm of a no-fault pair on one node: M (Mendset protection on, a *_prot_1node.json config) or C0 (the same
# build with protection off, a *_c0_1node.json config). The arm starts the server with harness/start/lane.sh, waits
# for ready (for M also the arm contract line of every rank), runs the load of the cell with h11_longload.py
# (warm-up, then the arrival window, then drained), samples GPU, /dev/shm and host memory once, stops the server and
# proves the node clean.
# Usage: nf_arm.sh <drill dir> <cell json> <lane label> <host> <role active|spare>
#   The cell path is relative to the clone. harness/nofault/nf_pair.sh starts the two arms of a pair.
# Env: harness/site.env (MENDSET_*, HF_HUB_CACHE, SLURM_JOB_ID). Touch <drill dir>/STOP to end the arm early.
# Writes into <drill dir>: arm/ (arm.txt, load.jsonl, the node sample and the server logs that the receipt reads),
# arm.log, then cleanup.txt, h7_verdict.json and final_verdict.txt last.
set -u
D=${1:?drill dir} CELL=${2:?cell json} L=${3:?lane} HOST=${4:?host} ROLE=${5:?role}
R=$(cd "$(dirname "$0")/../.." && pwd -P); source "$R/harness/site.env" || exit 2
PY=${MENDSET_PY}
PORT=30000 RT=1800 SETTLE=75 NAP=15 CLEAN_TRIES=40
# Worst case: verify 120 + srt 600 + free probe 300 + settle 75 + start 90+2400 + ready 1200 + arm lines 600
# + load 2820 + sample 60 + two stops 2x690 + squeue 30 + clean 900 = 10575 s, plus the pair gate (PAIR_WAIT_S below).
START_S=2400 READY_S=1200 ARMLINES_S=600 FREE_PROBE_S=300 CLEAN_WALL_S=900
URLHOST=$HOST
case $ROLE in
  active) W=$L ;;
  spare) W=${L}S ;;
  *) echo "role $ROLE lane $L" >&2; exit 2 ;;
esac
A=$D/arm LD=$(MENDSET_LANE=$W bash "$R/harness/start/lane.sh" dir "$HOST")
ID=${D##*/drill_}
SSHO=(-o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR)
say() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$D/arm.log"; }
UNSAFE=0 LIVE=0 STARTED=0 CLIENT= SLP= DONE=0
finish() {  # finish <SUCCESS|INVALID> <why> <1 clean|0 not proven>: the three verdict files, final_verdict.txt last
  [ "$DONE" = 0 ] || exit "${4:-0}"; DONE=1
  local v=$1 why=$2 c=$3
  "$PY" -I -c 'import json,sys; json.dump({"verdict": sys.argv[1], "global_stop": [], "why": sys.argv[2], "kind": "h13_nfspare"}, open(sys.argv[3], "w"))' \
    "$v" "$why" "$D/h7_verdict.json"
  if [ "$c" = 1 ] && [ "$STARTED" = 0 ]; then echo "cleanup=confirmed nothing_started host=$HOST" > "$D/cleanup.txt"
  elif [ "$c" = 1 ]; then echo "cleanup=confirmed host=$HOST probe=H8CLEAN_0_0_0_0" > "$D/cleanup.txt"
  else echo "cleanup unverified host=$HOST" > "$D/cleanup.txt"; UNSAFE=1; fi
  printf '%s %s\n%s\n' "$v" "$why" "$([ "$c" = 1 ] || echo 'cleanup unverified')" > "$D/final_verdict.txt"
  say "verdict $v: $why"
  exit 0
}

VARS=$("$PY" -I - "$CELL" "$R" "$ROLE" <<'EOF'
import json, shlex, sys
c = json.load(open(sys.argv[2] + '/' + sys.argv[1]))
assert c['schema'] == 'e39.h13.nfspare.v1' and c['arm'] in ('M', 'C0') and c['role'] == sys.argv[3]
for k, v in (('ARM', c['arm']), ('CFG', c['config']), ('CFG_SHA', c['config_sha256']), ('BUILD', c['build']),
             ('SUBP', c['subset']), ('REGP', c['registered']), ('LEVEL', str(c['sessions_per_rank'])),
             ('CASE', c['case']), ('LANE_OF', c['lane']), ('RANKS', str(c['ranks'])), ('EXPECTED', str(c['expected_s'])),
             ('WARM', str(c['warm_s'])), ('ARR', str(c['arrivals_s'])), ('SLOT', str(c['slot']))):
    print('%s=%s' % (k, shlex.quote(v)))
print('XENV=(%s)' % ' '.join(shlex.quote(x) for x in c['extra_env']))
EOF
) || { mkdir -p "$A"; finish INVALID "the cell $CELL does not load" 1; }
eval "$VARS"  # shlex-quoted assignments only
mkdir -p "$A" || exit 2
[ "$LANE_OF" = "$L" ] || finish INVALID "the cell names lane $LANE_OF, the runner lane $L" 1
CFG_SHA=$(sha256sum "$R/$CFG" | cut -c1-64) && [[ $CFG_SHA =~ ^[0-9a-f]{64}$ ]] || finish INVALID "config $CFG is unreadable" 1
JOB=${SLURM_JOB_ID:-}
[[ $JOB =~ ^[1-9][0-9]*$ ]] || finish INVALID "SLURM_JOB_ID is not set" 1
PIN=$(MENDSET_LANE=$W bash "$R/harness/start/lane.sh" env "$R/$CFG" "$HOST" > /dev/null && "$PY" -I "$R/harness/nofault/nf_pair_h11.py" pin "$LD/topology.json") || finish INVALID "no pin in $CFG" 1
[ "$PIN" = "$MENDSET_BUILDS/$BUILD/python" ] || finish INVALID "pin $PIN is not the $BUILD pin" 1
SRT=$(cd "$PIN/sglang/srt" && timeout 600 find . -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)
[ -n "$SRT" ] && SRT=$(awk -v h="$SRT" 'BEGIN {FS = "\011"} $2 == h {r = $3} END {print (r == "" ? h : r)}' "$R/sglang/HASHES.tsv")
WANT=$(cat "$R/harness/data/E39/prep/pinned_$BUILD.hash" 2>/dev/null)
[ -n "$SRT" ] && [ "$SRT" = "$WANT" ] || finish INVALID "pin srt ${SRT:-unreadable} differs from pinned_$BUILD.hash (${WANT:-absent})" 1
timeout 120 "$PY" -I "$R/harness/lib/h11_longload.py" verify --subset "$R/$SUBP" --registered "$R/$REGP" --slot "$SLOT" \
  --sessions-per-rank "$LEVEL" > "$A/subset_verify.json" 2>> "$D/arm.log" || finish INVALID "subset $SUBP refused by h11_longload.py verify" 1

stopreq() { [ -e "$D/STOP" ]; }
lane() {  # lane <start|stop> <bound s> [config ENV=VALUE ...]: harness/start/lane.sh for this arm's node
  local act=$1 bound=$2 reply rc; shift 2
  if [ "$act" = start ]; then
    reply=$(MENDSET_LANE=$W timeout "$bound" bash "$R/harness/start/lane.sh" start "$R/$1" "$HOST" "${@:2}" < /dev/null 2>> "$D/arm.log"); rc=$?
  else
    reply=$(MENDSET_LANE=$W timeout "$bound" bash "$R/harness/start/lane.sh" stop "$HOST" < /dev/null 2>> "$D/arm.log"); rc=$?
  fi
  reply=${reply%%$'\n'*}; say "$act $HOST tag ${reply%% *} rc=$rc"
  [ -z "$reply" ] || echo "${reply%% *}" >> "$A/tags.txt"
  return $rc
}
# the node clean probe (no server process, no GPU app, no parity file or DRAM group in /dev/shm), on stdin
PROBE='source "$1/harness/site.env"; u=$(id -u); n=$(pgrep -u "$u" -c -x "python[0-9.]*|sglang.*|ghostserve_coordinator.py|ghostserve_node_watcher.py"); r=$?
case $r in 0|1) ;; *) n=ERR ;; esac
if p=$(ps -u "$u" -o comm=); then p=$(printf "%s\n" "$p" | grep -c -x -E "python[0-9.]*|[s]glang.*"); else p=ERR; fi
if a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then a=$(printf "%s" "$a" | grep -c .); else a=ERR; fi
if [ "$n$p$a" = 000 ]; then
  bash "$1/harness/start/cleanup_h10.sh" "$2" cleanup-dead --draw-dir "$1/logs/dram"  >/dev/null || n=ERR
fi
[ "$n$p$a" = 000 ] && find /dev/shm -maxdepth 1 -type f -user "$u" \( -name "ghostserve_e39_*" -o -name "ghostserve_parity_*" -o -name "e39bar_*" \) -delete 2>/dev/null
if s=$(find /dev/shm -maxdepth 1 -type f -user "$u" \( -name "ghostserve_e39_*" -o -name "ghostserve_parity_*" -o -name "e39bar_*" \) 2>/dev/null); then s=$(printf "%s" "$s" | grep -c .); else s=ERR; fi
if g=$(timeout 10 "$2" -B "$1/harness/start/dram_config.py" count); then
  case "$s:$g" in *[!0-9:]*) s=ERR ;; *) s=$((s + g)) ;; esac
else s=ERR; fi
[ "$n$p$a$s" = 0000 ] && find /dev/shm -maxdepth 1 -user "$u" \( -name "sem.mp-*" -o -name "sgl_shm_mq_*" -o -name "sglang_loads_*" -o -name "psm_*" \) -delete 2>/dev/null
echo "H8CLEAN $n $p $a $s"'
DRAM_OUTER_S=$(timeout 15 "$PY" -B "$R/harness/start/dram_config.py" bound --outer) || finish INVALID "no DRAM cleanup bound" 1
probe() { timeout "$1" ssh "${SSHO[@]}" "$HOST" bash -s -- "$R" "$PY" <<< "$PROBE" 2>> "$D/arm.log" | tail -n 1; }
clean() {  # at most CLEAN_WALL_S of wall time, each probe cut to what is left
  local i r left end=$(( $(date +%s) + CLEAN_WALL_S ))
  for ((i = 1; i <= CLEAN_TRIES; i++)); do
    left=$(( end - $(date +%s) )); (( left > 0 )) || break
    r=$(probe $(( left < DRAM_OUTER_S ? left : DRAM_OUTER_S ))); [ "$r" = "H8CLEAN 0 0 0 0" ] && { say "clean $HOST: $r"; return 0; }
    (( i % 4 == 1 )) && say "clean $HOST try $i: ${r:-no answer}"
    sleep "$NAP"
  done
  say "clean $HOST: not proven in $CLEAN_WALL_S s"; return 1
}
down() {  # down <INVALID|SUCCESS> <why>: stop (one retry), no gstopo step left, prove clean, then the verdict
  local steps
  if ! { lane stop 600 || lane stop 600; }; then
    LIVE=0; finish INVALID "$2, NODE_UNSAFE lane stop of $W on $HOST not confirmed (no stop DONE in two tries)" 0
  fi
  LIVE=0
  # a listed gstopo step or an unanswered squeue leaves the node not proven clean
  steps=$(timeout 30 squeue -s -j "$JOB" -h -o %j 2>> "$D/arm.log") || finish INVALID "$2, NODE_UNSAFE squeue of job $JOB did not answer" 0
  ! grep -qx "gstopo_$W" <<< "$steps" || finish INVALID "$2, NODE_UNSAFE step gstopo_$W still runs in job $JOB" 0
  clean || finish "$1" "$2, NODE_UNSAFE $HOST not proven clean" 0
  echo "t_down=$(date +%s)" >> "$A/arm.txt"
  finish "$1" "$2" 1
}
copy_logs() {
  local f
  for f in sglang_active_X.log singlestep_node_0.log singlestep_env.sh; do
    [ -e "$LD/logs/$f" ] && ! [ "$A/t0.stamp" -nt "$LD/logs/$f" ] && cp "$LD/logs/$f" "$A/"
  done
  grep -h -i -m 5 'insufficient\|refused\|lacks\|Traceback\|Error' "$A"/sglang_*.log > "$A/fail_lines.txt" 2> /dev/null
  return 0
}
on_term() {
  trap - TERM INT HUP
  [ -n "$SLP" ] && kill "$SLP" 2> /dev/null
  [ -n "$CLIENT" ] && kill -TERM "$CLIENT" 2> /dev/null
  [ "$LIVE" = 1 ] && { copy_logs; down INVALID "terminated"; }
  finish INVALID "terminated before the start" 1
}
trap on_term TERM INT HUP

r=$(probe "$FREE_PROBE_S"); [ "$r" = "H8CLEAN 0 0 0 0" ] || finish INVALID "$HOST is not free before the arm: ${r:-no answer}" 1
say "free $HOST: $r"
printf 'arm=%s\nconfig=%s\nconfig_sha256=%s\npin=%s\nsrt=%s\nbuild=%s\nlane=%s\nactive=%s\nspare=\nsubset=%s\nlevel=%s\nslot=%s\nwarm_s=%s\narrivals_s=%s\ncase=%s\nnode_role=%s\n' \
  "$ARM" "$CFG" "$CFG_SHA" "$PIN" "$SRT" "$BUILD" "$L" "$HOST" "$(basename "$SUBP" .json)" "$LEVEL" "$SLOT" "$WARM" "$ARR" "$CASE" "$ROLE" > "$A/arm.txt"
sleep "$SETTLE"  # the NFS rename lag of the slot's previous logs
stopreq && finish INVALID "a STOP file before the start" 1
touch "$A/t0.stamp"; say "$ARM start $CFG on $HOST ($W)"
echo "t_start=$(date +%s)" >> "$A/arm.txt"
LIVE=1 STARTED=1
lane start "$START_S" "$CFG" "PYTHONPATH=$PIN" "${XENV[@]}" || { say "$ARM did not start or STOP"; copy_logs; down INVALID "the server did not start or a STOP request"; }
end=$(( $(date +%s) + READY_S ))
until timeout 20 curl -sf "http://$URLHOST:$PORT/v1/models" > /dev/null; do
  (( $(date +%s) < end )) && ! stopreq || { copy_logs; down INVALID "not ready in $READY_S s or STOP"; }
  sleep "$NAP"
done
echo "t_ready=$(date +%s)" >> "$A/arm.txt"; say "$ARM ready"
if [ "$ARM" = M ]; then  # every active rank logged its arm contract (no spare instance in a one-node M arm)
  end=$(( $(date +%s) + ARMLINES_S ))
  until [ "$(grep -c 'E37_ARM_CONTRACT\] satisfied' "$LD/logs/sglang_active_X.log" 2>/dev/null)" = "$RANKS" ]; do
    (( $(date +%s) < end )) && ! stopreq || { copy_logs; down INVALID "M arm contract lines not $RANKS in $ARMLINES_S s or STOP"; }
    sleep "$NAP"
  done
  echo "t_armed=$(date +%s)" >> "$A/arm.txt"; say "M armed on every active rank"
fi
lid=$(sed -n "s/^export GHOSTSERVE_LAUNCH_ID='\{0,1\}\([0-9]*\)'\{0,1\}$/\1/p" "$LD/logs/singlestep_env.sh" 2>/dev/null | tail -n 1)
echo "launch_id=${lid:-none}" >> "$A/arm.txt"
# The pair gate (nf_pair.sh sets NF_PARTNER, the drill folder of the other arm): the receipt compares the two arrival
# windows, and the start times of the two servers differ by site, so each arm marks itself ready here and starts its
# load when the other arm is ready too. Bounded by the other arm's own start, ready and arm-line bounds.
if [ -n "${NF_PARTNER:-}" ]; then
  PAIR_WAIT_S=$((START_S + READY_S + ARMLINES_S + 300))
  touch "$A/load.gate"; end=$(( $(date +%s) + PAIR_WAIT_S ))
  until [ -e "$NF_PARTNER/arm/load.gate" ]; do
    [ -e "$NF_PARTNER/final_verdict.txt" ] && { copy_logs; down INVALID "the other arm of the pair ended before its load"; }
    (( $(date +%s) < end )) && ! stopreq || { copy_logs; down INVALID "the other arm not ready in $PAIR_WAIT_S s or STOP"; }
    sleep 1
  done
  echo "t_gate=$(date +%s)" >> "$A/arm.txt"; say "$ARM pair gate open, both arms ready"
fi
timeout $((WARM + ARR + RT + 120)) env HF_HUB_OFFLINE=1 HF_HUB_CACHE=${HF_HUB_CACHE} "$PY" -I "$R/harness/lib/h11_longload.py" run \
  --subset "$R/$SUBP" --registered "$R/$REGP" --slot "$SLOT" --sessions-per-rank "$LEVEL" --host "$URLHOST" --port "$PORT" \
  --out "$A/load.jsonl" --duration-s $((WARM + ARR)) --request-timeout-s "$RT" > "$A/load.stdout" 2>&1 &
CLIENT=$!
sample_at=$(( $(date +%s) + WARM + ARR / 2 )) sampled=0
while kill -0 "$CLIENT" 2> /dev/null; do  # a STOP file ends the load within one NAP
  if stopreq; then
    say "STOP request during the load, TERM to the client"; kill -TERM "$CLIENT" 2> /dev/null
    for ((i = 0; i < 30; i++)); do kill -0 "$CLIENT" 2> /dev/null || break; sleep 1; done
    kill -0 "$CLIENT" 2> /dev/null && kill -KILL -- -"$CLIENT" 2> /dev/null  # timeout leads its own process group
    wait "$CLIENT"; echo "client_rc=stopped_$?" >> "$A/arm.txt"; echo "t_load_end=$(date +%s)" >> "$A/arm.txt"; CLIENT=
    copy_logs; down INVALID "a STOP request during the load"
  fi
  if [ "$sampled" = 0 ] && (( $(date +%s) >= sample_at )); then
    sampled=1
    timeout 60 ssh "${SSHO[@]}" "$HOST" bash -s > "$A/node_$HOST.txt" 2>> "$D/arm.log" <<'SAMPLE' || say "sample of $HOST failed"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits | awk -F', *' '{print "GPU", $1, $2, $3}'
df -B1 --output=used,size /dev/shm | tail -n 1 | awk '{print "SHM", $1, $2}'
awk '/^MemTotal:/ {t = $2} /^MemAvailable:/ {a = $2} END {print "MEM", t, a}' /proc/meminfo
SAMPLE
  fi
  sleep "$NAP" & SLP=$!; wait "$SLP"; SLP=  # a wait, so a TERM is handled at once
done
wait "$CLIENT"; rc=$?; CLIENT=
echo "client_rc=$rc" >> "$A/arm.txt"; echo "t_load_end=$(date +%s)" >> "$A/arm.txt"
say "$ARM load rc=$rc $(tail -n 1 "$A/load.stdout" 2>/dev/null | cut -c1-200)"
copy_logs
[ "$rc" = 0 ] && down SUCCESS "the $ARM arm ran its load" || down INVALID "the load client ended rc=$rc"
