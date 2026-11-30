#!/bin/bash
# hostmem_mixed.sh: one cell of the B4F with the mixed stop baseline, V4 Flash and Qwen3-30B, on the two allocated nodes.
# Usage: hostmem_mixed.sh <queue file> <lane> own|rb
#   queue file  a "#!cell <cell name>" line, then "<draw id> <cell json> <stop rank>" lines of ONE cell (see
#               harness/baseline/run_cell.sh, which writes it). The first valid draw ends the cell.
#   lane        the cell's matched_lane (G, Q or R). A runs on NODE_A as lane <lane>, the receiver on NODE_B as <lane>S.
#   own|rb      own: the receiver is a second instance on NODE_B. rb: A restarts on NODE_A after the wait.
# Env: harness/site.env (MENDSET_*, NODE_A, NODE_B, SLURM_JOB_ID). Run it on a host outside NODE_A and NODE_B: the down
#   proofs count every python and sglang process of the user on the serving nodes.
# Writes: ${MENDSET_RUNS}/baseline/draw_<id>/ (the draw record), <queue>.log, <queue>.work/, <queue>.DONE or <queue>.FAIL,
#   lane records in ${MENDSET_RUNS}/lanes/records, server logs in ${MENDSET_RUNS}/lanes/<lane>/logs.
# Exit: 0 the cell has its valid draw, 3 a failure (every lane stopped and proven down), 4 a STOP file or a signal.
# A <queue>.STOP file next to the queue file stops the cell at the next check.
set -u
set -o pipefail
R=${B4_REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}
source "$R/harness/site.env" || exit 2
BL=$R/harness/baseline/hostmem_mixed
TIER_PY=$R/harness/baseline/tier/e39_tier_server.py
CFGD=$R/configs
PY=${B4_PY:-${MENDSET_PY}}
LANES=$MENDSET_RUNS/lanes/records
mkdir -p "$LANES" || exit 97
CLAIMS=$MENDSET_RUNS/lanes/claims
OUT_ROOT=${B4_OUT_ROOT:-$MENDSET_RUNS/baseline}
Q=${1:?queue file}; LOG=$Q.log; W=$Q.work
QD=$(dirname "$Q")
[[ "${2:-}" =~ ^[A-Za-z][A-Za-z0-9]{0,7}$ ]] || { echo "b4: lane name '${2:-}' must be a short word"; exit 3; }
A_SPEC="$2:${NODE_A:?NODE_A is not set}:$2"
B_SPECS=()
FORM=${3:-}
case "$FORM:$#" in
  own:3) B_SPECS+=("${2}S:${NODE_B:?NODE_B is not set}:${2}S") ;;
  rb:3) B_SPECS+=("$A_SPEC") ;;
  *) echo "usage: $(basename "$0") <queue file> <lane> own|rb"; exit 3 ;;
esac
ALL_SPECS=("${B_SPECS[@]}" "$A_SPEC")
[ "$FORM" != rb ] || ALL_SPECS=("$A_SPEC")
MAX_LAUNCHES=${B4_MAX_LAUNCHES:-5}; VALID_NEEDED=${B4_VALID:-1}; K=300
[[ $MAX_LAUNCHES =~ ^[1-5]$ && $VALID_NEEDED = 1 ]] || { echo "B4 runs one registered seed per queue, at most five attempts"; exit 3; }
DOWN_S=${DOWN_S:-120}  # the down proof poll bound; DOWN_S and B4_FLUSH_URL are set only by the CPU dry run
mkdir -p "$W" || exit 97
"$PY" - "$2" "$FORM" "$(cut -d: -f2 <<< "$A_SPEC")" "$(cut -d: -f2 <<< "${B_SPECS[0]}")" "$(cut -d: -f1 <<< "${B_SPECS[0]}")" > "$W/placement.json" <<'PYPLACE0' || exit 3
import json, sys
lane, form, a, b, w = sys.argv[1:6]
hosts = [a] if form == 'rb' else [a, b]
print(json.dumps({'schema': 'e39.h8.b4_placement.v1', 'physical_lane': lane, 'receiver_form': form, 'active_host': a,
                  'receiver_host': b, 'receiver_wrapper': w, 'reserved_nodes': len(hosts), 'reserved_hosts': hosts,
                  'serving_nodes': len(hosts), 'receiver_XN': False}))
PYPLACE0
# A test seam or stale second map must never change the hosts independently of the reservation.
timeout 30 "$PY" - "$W/placement.json" "$A_SPEC" "${B_SPECS[0]}" <<'PYPLACE' || exit 3
import json,sys
p=json.load(open(sys.argv[1]))
assert p['active_host']==sys.argv[2].split(':')[1]
assert p['receiver_host']==sys.argv[3].split(':')[1]
assert p['receiver_wrapper']==sys.argv[3].split(':')[0]
PYPLACE
CLAIMED=(); declare -A CLAIM_OWNER; KEEP_CLAIMS=1; TAG=; FAILING=0; STOPPED=0; DRIVER_PID=; AUX_PID=; IN_DRAW=0
B4K_TIER_RECEIPT=
TIER_PID= TIER_TICKS= TIER_NONCE= TIER_HOST= TIER_ADDR= TIER_DIR= TIER_STOPPED=1 C0ENV_BASE= TIER_RECORD_RC=1
CLEANUP_END=
PROVEN_DOWN=0; WARMING=0  # all instances proven down since the last dispatch, and an RB warm read runs on the active node
cleanup_deadline() {
  [ -z "$CLEANUP_END" ] || return 0
  local wall
  CLEANUP_END=$(( $(date +%s) + 210 ))
  wall=
  if [[ $wall =~ ^[0-9]+$ ]] && (( CLEANUP_END > wall - 60 )); then
    CLEANUP_END=$((wall - 60))
  fi
}
bounded() {
  local limit=$1 left
  if [ -n "$CLEANUP_END" ]; then
    left=$((CLEANUP_END - $(date +%s)))
    (( left > 0 )) || return 124
    (( limit <= left )) || limit=$left
  fi
  shift
  timeout --kill-after=2 "$limit" "$@"
}
terminate_child() {
  local grace=15
  [ "${H8_METHOD:-}" != RS ] || grace=70
  local pid=$1 until=$(( $(date +%s) + grace ))
  kill -TERM "$pid" 2>/dev/null || true
  while kill -0 "$pid" 2>/dev/null; do
    if (( $(date +%s) >= until )); then
      kill -KILL "$pid" 2>/dev/null || true
      break
    fi
    sleep 1
  done
  wait "$pid" 2>/dev/null || true
}
say() { echo "$(TZ=America/New_York date '+%F %T %Z') $*" >> "$LOG"; }
stopped() {
  [ "$STOPPED" = 1 ] || [ -e "$Q.STOP" ] || [ -e "$QD/ALL.STOP" ] || [ -e "$QD/$(lane "$A_SPEC").lane.STOP" ] \
    || [ -e "$QD/$(lane "${B_SPECS[0]}").lane.STOP" ]
}
stop_requested() {
  stopped || return 0
  # The detached cutoff timer closes admission. An already admitted draw may finish.
  # Manual and reader STOPs still interrupt the cell and prove its instances down.
  if [ "$STOPPED" = 0 ] && [ "$IN_DRAW" = 1 ] && [ ! -e "$Q.STOP" ] && [ ! -e "$QD/$(lane "$A_SPEC").lane.STOP" ] &&
      [ ! -e "$QD/$(lane "${B_SPECS[0]}").lane.STOP" ] &&
      [ ! -e "$QD/WALL.STOP" ] && grep -q '^last-launch cutoff ' "$QD/ALL.STOP" 2>/dev/null; then return 0; fi
  say "STOP requested, cutting the client and proving both borrowed instances down"
  cleanup_deadline
  if [ -n "${AUX_PID:-}" ]; then
    terminate_child "$AUX_PID"
    AUX_PID=
  fi
  if [ -n "${DRIVER_PID:-}" ]; then
    terminate_child "$DRIVER_PID"
    if [ -n "${D:-}" ] && [ -d "$D" ] && [ ! -f "$D/placement.json" ]; then
      cp "$W/placement.json" "$D/placement.json" || fail "cannot retain placement during STOP"
    fi
    DRIVER_PID=
  fi
  { [ -n "${CUR_CFG:-}" ] || [ "$WARMING" = 1 ]; } && down_all
  KEEP_CLAIMS=0; release || fail "claim release failed, retained for inspection"
  publish_cleanup || fail "cannot publish STOP cleanup receipt"
  say "STOP complete, both instances down and claims released"
  exit 4
}
run_interruptible() {
  local rc
  "$@" &
  AUX_PID=$!
  while kill -0 "$AUX_PID" 2>/dev/null; do stop_requested; sleep 1; done
  wait "$AUX_PID"; rc=$?
  AUX_PID=
  return "$rc"
}
release() {
  local c current
  for c in "${CLAIMED[@]}"; do
    current=$(cat "$CLAIMS/$c.d/owner" 2>/dev/null) || { KEEP_CLAIMS=1; return 1; }
    [ "$current" = "${CLAIM_OWNER[$c]:-}" ] || { say "claim $c owner mismatch, retained"; KEEP_CLAIMS=1; return 1; }
  done
  for c in "${CLAIMED[@]}"; do
    [ "$(cat "$CLAIMS/$c.d/owner" 2>/dev/null)" = "${CLAIM_OWNER[$c]}" ] &&
      rm -f "$CLAIMS/$c.d/owner" && rmdir "$CLAIMS/$c.d" || { KEEP_CLAIMS=1; return 1; }
  done
  CLAIMED=()
}
publish_cleanup() {
  bounded 15 "$PY" - "$Q" "$OUT_ROOT" <<'PYCLEAN'
import hashlib,json,os,pathlib,sys,time
q,root=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])
for line in q.read_text().splitlines():
    words=line.split('#',1)[0].split()
    if not words: continue
    d=root/('draw_'+words[0])
    if not d.is_dir(): continue
    p=d/'placement.json'
    if not p.is_file(): raise ValueError('missing placement for cleanup receipt: '+str(d))
    receipt={'confirmed':True,'claims_released':True,'epoch':time.time(),
             'placement_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    temp=d/'b4_cleanup.json.tmp'
    temp.write_text(json.dumps(receipt,sort_keys=True)+'\n')
    os.replace(temp,d/'b4_cleanup.json')
PYCLEAN
}

fail() { say "FAIL: $*"
         if [ -n "${DRIVER_PID:-}" ]; then terminate_child "$DRIVER_PID"; DRIVER_PID=; fi
         if [ "$KEEP_CLAIMS" = 1 ]; then say "the claims are kept: ${CLAIMED[*]}"; else release || { KEEP_CLAIMS=1; say "claim release failed, retained for inspection"; }; fi
         # A release after a down proof with no dispatch since then writes the receipt the lane audit reads.
         [ "$KEEP_CLAIMS" = 1 ] || [ "$PROVEN_DOWN" != 1 ] || publish_cleanup || say "cleanup receipt failed"
         touch "$Q.FAIL"
         exit 3; }
fail_draw() {  # a failure after the gate: every lane down and proven down, then the claims go (else fail() keeps them)
  [ "$FAILING" = 0 ] || fail "$*"
  cleanup_deadline
  if [ -n "${DRIVER_PID:-}" ]; then
    terminate_child "$DRIVER_PID"
    if [ -n "${D:-}" ] && [ -d "$D" ] && [ ! -f "$D/placement.json" ]; then
      cp "$W/placement.json" "$D/placement.json" || fail "cannot retain failed-draw placement"
    fi
    DRIVER_PID=
  fi
  FAILING=1; say "FAIL (draw level): $*. Every lane of the cell stops"
  touch "$Q.FAIL"
  down_all
  KEEP_CLAIMS=0; release || fail "claim release failed, retained for inspection"
  publish_cleanup || fail "cannot publish failed-cell cleanup receipt"
  say "the lanes are stopped and proven down, the claims are released"
  exit 3; }
lane() { echo "${1%%:*}"; }
host() { local r=${1#*:}; echo "${r%%:*}"; }
wrap() { echo "${1##*:}"; }
url() { echo "http://$(host "$1"):${H8_PORT:?cell port}"; }
lanedir() { echo "$MENDSET_RUNS/lanes/$(lane "$1")"; }
point_env() {
  local cell=$1 compiled=$W/cell.env
  [[ $cell = /* ]] || cell=$R/$cell
  timeout 120 "$PY" "$BL/b4_cell.py" "$cell" --root "$R" --shell > "$compiled" || return 1
  unset H8_RS3
  source "$compiled"
}
FIRST_CELL=$(awk '$1 !~ /^#/ && NF >= 3 {print $2; exit}' "$Q")
timeout 60 "$PY" - "$Q" <<'EOF' || { say "FAIL: malformed or repeated queue line"; touch "$Q.FAIL"; exit 3; }
import re, sys
seen = set()
cells = set()
for line in open(sys.argv[1]):
    words = line.split('#', 1)[0].split()
    if not words:
        continue
    if len(words) != 3 or not re.fullmatch(r'[A-Za-z0-9_.-]+', words[0]) or not re.fullmatch(r'[A-Za-z0-9_./-]+\.json', words[1]) or words[2] not in ('1', '2', '3') or words[0] in seen:
        raise SystemExit('invalid B4 queue line: ' + line)
    seen.add(words[0])
    cells.add(words[1])
if len(cells) != 1:
    raise SystemExit('one registered cell per queue is required')
EOF
FIRST_ID=$(awk '$1 !~ /^#/ && NF >= 3 {print $1; exit}' "$Q")
point_env "$FIRST_CELL" || { say "FAIL: invalid cell $FIRST_CELL"; touch "$Q.FAIL"; exit 3; }
[ "$H8_METHOD" = B4F ] || { say "FAIL: b4fmx_queue_h13.sh runs B4F cells only, this cell is $H8_METHOD"; touch "$Q.FAIL"; exit 3; }
timeout 30 "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('mixed') else 1)" "$H8_CELL" \
  || { say "FAIL: b4fmx_queue_h13.sh runs mixed-stop cells only, $H8_CELL has no mixed block"; touch "$Q.FAIL"; exit 3; }
C0ENV_BASE=$C0ENV
if [ "$H8_METHOD" = B4K ] || [ "$H8_METHOD" = RS ] || [ "$H8_METHOD" = B4F ]
then
  [ "$H8_METHOD" != RS ] || H8_MATCHED_LANE=$2
  want=own; [ "${RS_SAME_NODE:-0}" != 1 ] || want=rb
  [ "$FORM" = "$want" ] && [ "$H8_MATCHED_LANE" = "$2" ] || { say "B4K, B4F and RS require the matched lane and own spare, RB the rb form"; exit 3; }
else
  [ "$FORM" != rb ] || { say "the rb form runs only a same-node RS (RB) cell"; exit 3; }
fi
rsh() { bounded 30 ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$@" 2>> "$LOG"; }
rscript() {  # $1 host, $2 script body, then its arguments: the body runs remotely with bash -s, its status is its own
  local h=$1 b=$2; shift 2
  bounded 30 ssh -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$h" bash -s -- "$@" <<< "$b" 2>> "$LOG"
}
# Each count is a number only when its command succeeded, else ERR. A tmux socket with no server
# ("no server running" or "No such file or directory") counts 0 sessions, any other tmux error is ERR.
HOST_BODY='set -o pipefail
if [ -n "${1:-}" ]; then
  p=$(timeout 15 "$1" "$2" count --draw "$3") || p=ERR
elif p=$(ps -u "$(id -u)" -o comm=); then p=$(printf "%s\n" "$p" | grep -ciE "sglang|python"); else p=ERR; fi
case "$p" in ""|*[!0-9]*) p=ERR ;; esac
if f=$(find /dev/shm -maxdepth 1 -user "$(id -un)" -name "ghostserve_e39_*" 2>&1); then f=$(printf "%s\n" "$f" | grep -c .); else f=ERR; fi
case "$f" in ""|*[!0-9]*) f=ERR ;; esac
if a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then a=$(printf "%s" "$a" | grep -c .); else a=ERR; fi
echo "PS $p SHM $f APPS $a"'
HOST_BODY=${HOST_BODY/'-name "ghostserve_e39_*"'/'\( -name "ghostserve_e39_*" -o -name "ghostserve_parity_*" -o -name "e39bar_*" \)'}

lane_cmd() {  # $1 spec, $2 start|stop, $3 config (start): sets TAG to the tag lane.sh printed
  TAG=
  local l h out x
  l=$(lane "$1"); h=$(host "$1"); out=$W/lane_${2}_${l}_$(date +%s%N).out
  KEEP_CLAIMS=1; PROVEN_DOWN=0  # A dispatched start or stop may act even if its reply is lost.
  if [ "$2" = start ]; then
    MENDSET_LANE=$l setsid bash "$R/harness/start/lane.sh" start "$3" "$h" $C0ENV < /dev/null > "$out" 2>&1 &
  else
    MENDSET_LANE=$l setsid bash "$R/harness/start/lane.sh" stop "$h" < /dev/null > "$out" 2>&1 &
  fi
  for x in $(seq 150); do
    TAG=$(awk 'NR == 1 && / log=/ {print $1}' "$out" 2>/dev/null); [ -n "$TAG" ] && break; sleep 0.2
  done
  if [ -n "$TAG" ]; then
    # The lane record the draw tools read: the start's host and topology, and the lane's markers by link.
    mkdir -p "$LANES"
    { printf "export GHOSTSERVE_STEP_HOSTS='%s'\n" "$h"
      [ "$2" != start ] || printf "export GHOSTSERVE_TOPOLOGY='%s'\n" "$3"; } > "$LANES/.$TAG.sh"
    for x in log DONE FAIL; do ln -sfn "$MENDSET_RUNS/lanes/$l/control/$TAG.$x" "$LANES/$TAG.$x"; done
  fi
  say "$2 lane $l on $h${3:+ with $(basename "$3")}: tag ${TAG:-none}"
  [ -n "$TAG" ] || say "lane.sh printed no tag: $(tail -c 300 "$out" | tr '\n' ' ')"
}
waittag() {  # $1 tag, $2 seconds: 0 on DONE (NFS lag about a minute is inside the bound)
  [ -n "$1" ] || return 1
  local end=$(( $(date +%s) + $2 ))
  if [ -n "$CLEANUP_END" ] && (( end > CLEANUP_END )); then end=$CLEANUP_END; fi
  while [ "$(date +%s)" -lt "$end" ]; do
    [[ $1 == start_* ]] && stop_requested
    [ -e "$LANES/$1.DONE" ] && return 0
    [ -e "$LANES/$1.FAIL" ] && return 1
    sleep 1
  done
  return 1
}
records_idle() {  # $1 lane: the newest record (the hidden .start_ and .stop_ run files included) is a stop with DONE
  local n
  n=$(ls -a "$LANES" | grep -E "^\.?(start|stop)_$1_[0-9]{8}_[0-9]{6}(\.sh|\.DONE|\.FAIL|\.log)$" \
      | sed -E 's/^\.//; s/\.(sh|DONE|FAIL|log)$//' | sort -u | awk -F_ '{print $3 $4, $0}' | sort | tail -n 1 | awk '{print $2}')
  [ -z "$n" ] && return 0
  case "$n" in stop_*) [ -e "$LANES/$n.DONE" ] ;; *) return 1 ;; esac
}
CLEAN="step 0 controllers 0 sglang_or_python 0 shm 0 gpu_apps 0"
down_proof() {  # $1 spec: polled 120 s, prints the evidence line, 0 only when every part is clean
  local l h end steps ctl ps shm apps
  l=$(lane "$1"); h=$(host "$1"); end=$(( $(date +%s) + DOWN_S ))
  if [ -n "$CLEANUP_END" ] && (( end > CLEANUP_END )); then end=$CLEANUP_END; fi
  while :; do
    if steps=$(bounded 10 squeue -s -j "$JID" -h -o '%j' 2>/dev/null); then steps=$(grep -cx "gstopo_$l" <<< "$steps"); else steps=x; fi
    ctl=0
    local probe_args=()
    if [ "$H8_METHOD" = RS ] && [ "$h" = "$(host "$A_SPEC")" ] && [ -n "${D:-}" ] \
        && [ -n "${DRIVER_PID:-}" ] && [ "${IN_CLEANUP:-}" != 1 ]; then
      probe_args=("$PY" "$BL/rs_allocation.py" "$D")
    fi
    read -r ps shm apps <<< "$(rscript "$h" "$HOST_BODY" "${probe_args[@]}" | sed -n 's/^PS \([^ ]*\) SHM \([^ ]*\) APPS \([^ ]*\)$/\1 \2 \3/p' | tail -n 1)"
    echo "lane $l host $h: step $steps controllers ${ctl:-x} sglang_or_python ${ps:-x} shm ${shm:-x} gpu_apps ${apps:-x}"
    [ "$steps" = 0 ] && [ "${ctl:-x}" = 0 ] && [ "${ps:-x}" = 0 ] && [ "${shm:-x}" = 0 ] && [ "${apps:-x}" = 0 ] && return 0
    [ "$(date +%s)" -ge "$end" ] && return 1
    sleep 1
  done
}
stop_lane() {  # $1 spec: sets TAG, the queue fails unless the stop is DONE and the lane and host are proven down
  local ev
  cleanup_deadline
  lane_cmd "$1" stop || fail "lane $(lane "$1"): the teardown guard refused the stop"
  waittag "$TAG" 90 || fail "lane $(lane "$1") stop ${TAG:-none} has no DONE marker"
  ev=$(down_proof "$1"); say "down proof: $ev"
  [[ "$ev" == *": $CLEAN" ]] || fail "lane $(lane "$1") is not proven down after $TAG: $ev"
  if [ "$H8_METHOD" = RS ] && [ "$1" = "$A_SPEC" ]
  then
    printf '%s\n' "$TAG" "$ev" > "$D/rs_active_down.txt" || fail "cannot retain RS teardown proof"
  fi
  CLEANUP_END=
}
up() {  # $1 config: both instances, then every marker, then the preflight
  local s t tags=() specs=("${ALL_SPECS[@]}")
  [ "$H8_METHOD" != RS ] || specs=("$A_SPEC")
  CUR_CFG=$1
  for s in "${specs[@]}"
  do
    stop_requested
    lane_cmd "$s" start "$1" || fail "lane $(lane "$s"): the teardown guard refused the start"; tags+=("$TAG")
  done
  CUR_CFG=$1  # set before the markers, so a fail_draw stops what started
  for t in "${tags[@]}"; do waittag "$t" "$START_WAIT" || fail_draw "start ${t:-none} has no DONE marker"; done
  run_interruptible env E39_REPO="$R" timeout --kill-after=30 900 "$PY" "$BL/b4_preflight.py" "$H8_CELL" "$(host "$A_SPEC")" "$(for s in "${B_SPECS[@]}"; do host "$s"; done | paste -sd' ')" < /dev/null \
    > "$W/preflight_$(basename "$1" .json)_$(date +%H%M%S).txt" 2>&1 \
    || fail_draw "preflight of $(basename "$1") failed, see $W/preflight_*"
  say "up on $(basename "$1"), preflight PASS"
}
rs_warm() {
  local ev
  ev=$(down_proof "${B_SPECS[0]}")
  [[ "$ev" == *": $CLEAN" ]] || fail_draw "RS spare is not down before its warm read: $ev"
  RS_WARM_RECORD=$W/$ID.warm.json
  export RS_WARM_RECORD
  run_interruptible timeout --kill-after=5 "$((RS_WARM_TIMEOUT + 30))" ssh -n -o BatchMode=yes -o ConnectTimeout=10 \
    "$(host "${B_SPECS[0]}")" "env E39_REPO='$R' HF_HUB_CACHE='${HF_HUB_CACHE:?}' timeout --kill-after=2 '$RS_WARM_TIMEOUT' '$PY' '$BL/rs_runtime.py' warm '$H8_CELL' '$RS_WARM_RECORD'" \
    > "$W/$ID.warm.stdout" 2>&1 || fail_draw "RS weight warm read failed or timed out"
  ev=$(down_proof "${B_SPECS[0]}")
  [[ "$ev" == *": $CLEAN" ]] || fail_draw "RS spare is not down after its warm read: $ev"
  timeout 30 "$PY" - "$RS_WARM_RECORD" "$(host "${B_SPECS[0]}")" <<'PYWARM' || fail_draw "RS warm receipt differs from spare"
import json,os,sys,time
p=sys.argv[1]
w=json.load(open(p))
assert w['complete'] is True and w['host']==sys.argv[2] and w['bytes']>0
w.update(client_observed_ns=time.time_ns(),receiver_down_proven=True)
with open(p+'.tmp','w') as f: json.dump(w,f)
os.replace(p+'.tmp',p)
PYWARM
  say "RS spare has no receiver server, all weight files read: $RS_WARM_RECORD"
}
rs_failed_relaunch() {
  local reason=$1 end
  rs_node "$PY" "$BL/rs_runtime.py" failure --draw "$D" --stop-tag "$TS" --start-tag "$TA" \
    --lanes "$LANES" --reason "$reason" > "$D/rs_failure.stdout" 2>&1 \
    || fail_draw "RS failure evidence could not be bound"
  # The client observes the terminal record, freezes its ledger and exits.
  # The ordinary driver then writes the summary before cleanup can terminate it.
  end=$(( $(date +%s) + 60 ))
  while [ "$(date +%s)" -lt "$end" ]
  do
    stop_requested
    if [ -s "$D/summary.json" ] && [ -f "$D/draw.DONE" ]
    then
      bounded 30 "$PY" "$BL/rs_runtime.py" check "$D" > "$D/rs_check.stdout" 2>&1 \
        || fail_draw "RS terminal failure has invalid client evidence"
      fail_draw "RS relaunch failed, terminal ledger and summary retained for counting"
    fi
    sleep 1
  done
  fail_draw "RS relaunch failed, client finalization did not finish within 60 seconds"
}
rb_reboot_wait() {  # RB: the node reboot is emulated by the wait after the active down proof
  local begin end
  begin=$(date +%s%N)
  while (( ($(date +%s%N) - begin) < RS_REBOOT_WAIT_S * 1000000000 )); do stop_requested; sleep 1; done
  end=$(date +%s%N)
  printf '{"schema": "e39.rb_reboot.v1", "stop_tag": "%s", "begin_ns": %s, "end_ns": %s, "registered_wait_s": %s, "emulation": "a wait, the node is not rebooted"}\n' \
    "$TS" "$begin" "$end" "$RS_REBOOT_WAIT_S" > "$D/rb_reboot.json" || fail_draw "cannot retain the RB reboot wait"
  say "RB reboot wait of $RS_REBOOT_WAIT_S s ended after $TS"
}
rs_start_receiver() {
  local receiver=${B_SPECS[0]}
  lane_cmd "$receiver" start "$CUR_CFG" || fail_draw "RS receiver start refused"
  TA=$TAG
  rs_node "$PY" "$BL/rs_runtime.py" retain-launch --draw "$D" --stop-tag "$TS" --start-tag "$TA" \
    --lanes "$LANES" > "$D/rs_launch.stdout" 2>&1 || fail_draw "cannot retain RS launch evidence"
  if ! waittag "$TA" "$START_WAIT"
  then
    if [ -f "$LANES/$TA.FAIL" ]
    then
      rs_failed_relaunch launch_failed
    else
      rs_failed_relaunch readiness_timeout
    fi
  fi
  cp "$(lanedir "$receiver")/logs/sglang_active_X.log" "$D/rs_receiver.log" || rs_failed_relaunch validation_failed
  rsh "$(host "$receiver")" "'$PY' '$BL/rs_runtime.py' process '$(lanedir "$receiver")/logs/sglang_active_X.pid'" \
    > "$D/rs_process.json" || rs_failed_relaunch validation_failed
  rs_node "$PY" "$BL/rs_runtime.py" ready \
    --draw "$D" --url "$(url "$receiver")" --stop-tag "$TS" --start-tag "$TA" --lanes "$LANES" \
    > "$D/rs_ready.stdout" 2>&1 || rs_failed_relaunch validation_failed
}
finish_tier() {
  [ -n "$B4K_TIER_RECEIPT" ] || return 0
  local dst=$W
  if [ -n "${D:-}" ] && [ -d "$D" ]; then
    dst=$D
    cp "$B4K_TIER_RECEIPT" "$D/tier_receipt.json" || fail "cannot retain B4K tier receipt"
  fi
  # The wipe runs only after both down proofs, so it gets its own bound, not the rest of the stop deadline
  # 3 times the largest planned tier at the slowest measured rate, 378,294 files (Qwen ShareGPT high,
  # projected from 121,688 files at L70 medium) at 1.341 ms per file (7,307 files in 9.8 s) is 1522 s.
  CLEANUP_END=
  bounded 1560 "$PY" "$BL/b4k_tier.py" finish --receipt "$B4K_TIER_RECEIPT" \
    --both-copies-down --out "$dst/tier_cleanup.json" || fail "B4K tier cleanup failed after down proof"
  B4K_TIER_RECEIPT=
  unset B4K_TIER_DIR
}
# ---- B4F tier lifecycle. The receiver is the matched lane's own spare, B_SPECS[0]. ----
# The lane runner's clean probe (args: repo, python),
# H8CLEAN <procs> <python|sglang> <gpu apps> <shm + DRAM files>, with its outer bound from dram_config.py.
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
echo "H8CLEAN $n $p $a $s"'
DRAM_CLEANUP_OUTER_S=$(timeout 15 "$PY" -B "$R/harness/start/dram_config.py" bound --outer 2>/dev/null) || DRAM_CLEANUP_OUTER_S=300
TIER_START_BODY='set -u; dir=$1 py=$2 srv=$3 nonce=$4 deadline=$5
ip=$(ip -4 -o addr show dev "$netif" 2>/dev/null | awk "{print \$4}" | cut -d/ -f1 | head -n 1)
[ -n "$ip" ] || { echo "TIERFAIL no $netif address on $(hostname -s)"; exit 0; }
ss -Htln > /dev/null 2>&1 || { echo "TIERFAIL ss cannot list listening sockets"; exit 0; }
port=
for i in $(seq 60); do p=$(( 20000 + RANDOM % 12768 )); [ -z "$(ss -Htln "sport = :$p")" ] && { port=$p; break; }; done
[ -n "$port" ] || { echo "TIERFAIL no free port below 32768"; exit 0; }
mem=$(awk "/^MemAvailable:/ {print \$2}" /proc/meminfo); cap=$(( mem * 1024 - (32 << 30) ))
[ "$cap" -gt 0 ] || { echo "TIERFAIL MemAvailable ${mem} KiB is below 32 GiB"; exit 0; }
[ ! -e "$dir" ] || { echo "TIERFAIL $dir exists"; exit 0; }
mkdir -p "$dir"
# first-touch put the whole tier on one NUMA node and the kernel killed it there (constraint memory policy,
# nodemask 3), so its pages are interleaved over the four memory nodes. numactl execs the server, so the pid is the server pid.
setsid numactl --interleave=0-3 "$py" -I "$srv" --host "$ip" --port "$port" --cap-bytes "$cap" --dir "$dir" --nonce "$nonce" --deadline-epoch "$deadline" > "$dir/server.out" 2>&1 < /dev/null &
pid=$!
for i in $(seq 150); do [ -n "$(ss -Htln "sport = :$port")" ] && [ -s "$dir/server.json" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
if ! kill -0 "$pid" 2>/dev/null || [ -z "$(ss -Htln "sport = :$port")" ]; then
  echo "TIERFAIL server did not listen: $(tail -c 300 "$dir/server.out" 2>/dev/null | tr "\n" " ")"; kill "$pid" 2>/dev/null; exit 0
fi
echo "TIERSTART $pid $(awk "{print \$22}" /proc/$pid/stat) $ip $port $cap"; cat "$dir/server.json"; echo'
TIER_STOP_BODY=$(cat "$BL/tier_stop_body.sh") || exit 97
TIER_CALL_BODY='py=$1 srv=$2; shift 2; exec timeout 20 "$py" -I "$srv" "$@"'
tier_call() {  # <out file> <server subcommand args>: over hsn from this login node when the first call shows it
  # reaches the receiver (TIER_VIA, set here in this shell, never in a subshell), else over ssh on the receiver itself
  local f=$1; shift
  if [ "${TIER_VIA:-}" != ssh ]; then
    if timeout 10 "$PY" -I "$TIER_PY" "$@" > "$f.tmp" 2>> "$LOG"; then TIER_VIA=local; mv -f "$f.tmp" "$f"; return 0; fi
    [ "${TIER_VIA:-}" = local ] || { TIER_VIA=ssh; say "B4F tier calls go over ssh to $TIER_HOST (no direct hsn route from $(hostname -s))"; }
  fi
  rscript "$TIER_HOST" "$TIER_CALL_BODY" "$PY" "$TIER_PY" "$@" > "$f.tmp" && [ -s "$f.tmp" ] && mv -f "$f.tmp" "$f"
}
tier_start() {  # $1 draw id: sets TIER_* or TIER_FAIL, 1 on any refusal (nothing is left running)
  local id=$1 r out deadline wall
  TIER_FAIL= TIER_VIA=
  TIER_HOST=$(host "${B_SPECS[0]}")
  r=$(rprobe_clean "$TIER_HOST")
  say "B4F pre-arm clean probe on receiver $TIER_HOST: ${r:-no answer}"
  [ "$r" = "H8CLEAN 0 0 0 0" ] || { TIER_FAIL="receiver $TIER_HOST probe reads '${r:-no answer}'"; return 1; }
  TIER_NONCE=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
  TIER_DIR=$W/$id.tier TIER_PID= TIER_TICKS= TIER_T0=$(date +%s)
  # the intent first: from here every exit path stops the server by this nonce, even with a lost start reply
  printf '{"schema": "e39.b4f.tier_intent.v1", "host": "%s", "nonce": "%s", "dir": "%s", "t": %s}\n' \
    "$TIER_HOST" "$TIER_NONCE" "$TIER_DIR" "$TIER_T0" > "$W/$id.tier.intent.json" || { TIER_FAIL="cannot write the tier intent"; return 1; }
  TIER_STOPPED=0
  # the server ends by itself at the earlier of this draw's whole bound and the all-steps stop (no tier outlives a draw)
  deadline=$(( $(date +%s) + READY + CW + 2 * START_WAIT + 3600 ))
  wall=
  [[ $wall =~ ^[0-9]+$ ]] && (( wall - 60 < deadline )) && deadline=$((wall - 60))
  out=$(rscript "$TIER_HOST" "netif=${MENDSET_NET_IF:-hsn0}; $TIER_START_BODY" "$TIER_DIR" "$PY" "$TIER_PY" "$TIER_NONCE" "$deadline")
  printf '%s\n' "$out" > "$W/$id.tier.start.stdout"
  if ! timeout 30 "$PY" "$BL/b4f_tier.py" record --stdout "$W/$id.tier.start.stdout" --out "$W/$id.tier.server.json" 2>> "$LOG"; then
    TIER_FAIL="$(grep -m1 '^TIERFAIL' <<< "$out" || echo 'no TIERSTART record')"
    # a server that printed a pid but no valid record is stopped by its printed identity, else by its nonce
    read -r _ TIER_PID TIER_TICKS _ <<< "$(grep -m1 '^TIERSTART ' <<< "$out")"
    tier_kill; return 1
  fi
  read -r TIER_PID TIER_TICKS TIER_ADDR <<< "$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["pid"], r["proc_start_ticks"], r["addr"])' "$W/$id.tier.server.json")"
  TIER_STOPPED=0
  say "B4F tier started on $TIER_HOST: pid $TIER_PID ticks $TIER_TICKS addr $TIER_ADDR nonce $TIER_NONCE deadline $deadline"
}
rprobe_clean() {
  bounded "$DRAM_CLEANUP_OUTER_S" ssh -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$1" bash -s -- "$R" "$PY" <<< "$PROBE" 2>> "$LOG" | tail -n 1
}
tier_admit() {  # $1 draw id, after both instances are up: cap = MemAvailable - 32 GiB + tier bytes, against the cell
  local id=$1 mem snap bytes out
  mem=$(rsh "$TIER_HOST" "awk '/^MemAvailable:/ {print \$2}' /proc/meminfo" | tail -n 1)
  tier_snapshot "$W/$id.tier.snap_admit.json"  # also decides TIER_VIA before the stop
  bytes=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["bytes"])' "$W/$id.tier.snap_admit.json" 2>/dev/null)
  [[ $mem =~ ^[0-9]+$ && $bytes =~ ^[0-9]+$ ]] || { echo "admission unreadable: MemAvailable '${mem}' tier bytes '${bytes}'" > "$W/$id.tier.admission.txt"; fail_draw "B4F admission inputs unreadable"; }
  out=$(timeout 30 "$PY" "$BL/b4f_tier.py" admit --cell "$H8_CELL" --mem-available-kib "$mem" --tier-bytes "$bytes" \
        --out "$W/$id.tier.admission.json"); r=$?
  printf '%s\n' "$out" > "$W/$id.tier.admission.txt"
  say "B4F admission on $TIER_HOST: $out"
  [ "$r" = 0 ] || return 1
  tier_call "$W/$id.tier.setcap.txt" setcap --addr "$TIER_ADDR" --cap "$(awk '{print $2}' <<< "$out")" \
    || fail_draw "B4F tier refused its admission cap"
  cat "$W/$id.tier.setcap.txt" >> "$W/$id.tier.admission.txt"
}
tier_snapshot() {  # $1 out file: one snapshot request, bounded, never fatal (a missing snapshot is "receipt missing")
  [ -n "$TIER_ADDR" ] && [ "$TIER_STOPPED" = 0 ] || return 0
  tier_call "$1" snapshot --addr "$TIER_ADDR" || say "B4F snapshot $1 failed"
}
tier_finish() {  # final snapshot, then the stop by pid. Called from down_all before any down proof.
  [ "$TIER_STOPPED" = 0 ] || return 0
  tier_snapshot "$W/$ID.tier.snap_final.json"
  tier_kill
  [ "$TIER_STOPPED" = 1 ] || fail "B4F tier pid $TIER_PID on $TIER_HOST could not be stopped"
}
tier_kill() {  # by the recorded pid and its identity (start ticks, nonce), on every exit path
  [ "$TIER_STOPPED" = 0 ] && [ -n "$TIER_HOST" ] && [ -n "$TIER_NONCE" ] || return 0
  local out
  out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$TIER_HOST" bash -s -- "${TIER_PID:--}" "${TIER_TICKS:--}" "$TIER_NONCE" \
        <<< "$TIER_STOP_BODY" 2>> "$LOG" | tail -n 1)
  printf '{"schema": "e39.b4f.tier_stop.v1", "host": "%s", "pid": "%s", "nonce": "%s", "answer": "%s", "stopped": %s, "t_ns": %s}\n' \
    "$TIER_HOST" "${TIER_PID:--}" "$TIER_NONCE" "${out:-no answer}" \
    "$([[ $out == "TIERSTOP stopped" || $out == "TIERSTOP gone"* ]] && echo true || echo false)" "$(date +%s%N)" > "$W/${ID:-cell}.tier.stop.json"
  say "B4F tier stop pid $TIER_PID on $TIER_HOST: ${out:-no answer}"
  [[ $out == "TIERSTOP stopped" || $out == "TIERSTOP gone"* ]] && TIER_STOPPED=1
}
tier_record() {  # $1 draw id, after down_all: the tier's files, the receipt and the readings into the draw folder
  local id=$1 f
  [ -d "$D" ] || return 1
  mkdir -p "$D/tier" "$D/server_logs" || return 1
  for f in server.json put.log get.log server.out deadline_exit.json; do
    [ -e "$W/$id.tier/$f" ] && cp "$W/$id.tier/$f" "$D/tier/$f"
  done
  for f in intent server start.stdout admission admission.txt setcap.txt snap_admit snap_stop snap_final stop; do
    for x in "$W/$id.tier.$f.json" "$W/$id.tier.$f"; do [ -e "$x" ] && cp "$x" "$D/tier_$(basename "$x" | sed "s/^$id\.tier\.//")"; done
  done
  cp "$W/$id.tier.stop.json" "$D/tier_stop.json" || return 1
  for s in "$A_SPEC" "${B_SPECS[0]}"; do
    for f in "$(lanedir "$s")"/logs/sglang_active_X*.log; do [ -e "$f" ] && cp "$f" "$D/server_logs/$(lane "$s")_$(basename "$f")"; done
    # the failed instance's own log: the launcher moves it to /<epoch>/ when A restarts
    for a in "$(lanedir "$s")"/logs/singlestep_archive/*/; do
      e=$(basename "$a"); [[ $e =~ ^[0-9]+$ ]] && (( e >= ${TIER_T0:-0} )) || continue
      for f in "$a"sglang_active_X*.log; do [ -e "$f" ] && cp "$f" "$D/server_logs/$(lane "$s")_${e}_$(basename "$f")"; done
    done
  done
  timeout 60 "$PY" "$BL/b4f_tier.py" receipt --cell "$D/cell.json" --server "$W/$id.tier.server.json" \
    --at-stop "$W/$id.tier.snap_stop.json" --final "$W/$id.tier.snap_final.json" --stop "$D/target_stop.json" \
    --admission "$W/$id.tier.admission.json" --out "$D/tier_receipt.json" >> "$LOG" 2>&1 || return 1
  (cd "$BL" && timeout 600 "$PY" "$BL/b4f_reader.py" "$D" --finalize) > "$D/tier_finalize.json" 2>> "$LOG" || return 1
  say "B4F $id tier: $(tr -d '\n' < "$D/tier_finalize.json" | cut -c1-400)"
  # B4FMX: the per-request print of the mixed stop. A reader failure is logged, it never stops the lanes.
  (cd "$BL" && timeout 300 "$PY" "$BL/b4fmx_print.py" "$D") > "$D/mixed_readings.json" 2>> "$LOG" \
    && say "B4FMX $id: $("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["verdict"], r["line"])' "$D/mixed_readings.json" 2>&1 | cut -c1-600)" \
    || say "B4FMX $id: the mixed print failed, run b4fmx_print.py $D by hand"
}
down_all() {
  IN_CLEANUP=1
  cleanup_deadline
  local s i ev
  local tags=()
  for s in "${ALL_SPECS[@]}"; do
    lane_cmd "$s" stop || fail "bounded stop dispatch refused"
    tags+=("$TAG")
  done
  tier_finish  # the tier is a python process on the receiver: stopped by pid before its down proof
  for i in "${!ALL_SPECS[@]}"; do
    waittag "${tags[$i]}" 90 || fail "bounded stop has no DONE marker"
    ev=$(down_proof "${ALL_SPECS[$i]}")
    say "down proof: $ev"
    [[ "$ev" == *": $CLEAN" ]] || fail "bounded cleanup proof failed: $ev"
  done
  finish_tier
  # B4F: every draw that started a tier keeps its evidence, failed draws included, copied after both down proofs
  if [ "$H8_METHOD" = B4F ] && [ -n "${ID:-}" ] && [ -n "${D:-}" ] && [ -d "$D" ] && [ -e "$W/$ID.tier.server.json" ]; then
    tier_record "$ID"; TIER_RECORD_RC=$?
  fi
  CLEANUP_END=
  IN_CLEANUP=
  KEEP_CLAIMS=0; PROVEN_DOWN=1  # every instance of the cell is proven down, a later pre-start refusal releases
}
landed() {  # $1 draw folder: B4FMX counts a draw only when the print proves the mixed case landed AND resumed, both logs read
  timeout 30 "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get('case_landed') is True and r.get('verdict') == 'MIXED_RESUMED' else 1)" "$1/mixed_readings.json" 2>/dev/null
}
unland() {  # $1 draw folder: a missed, out-of-memory or not-resumed draw reads INVALID and not recovered to every summary reader, its verdict written, the anchors' summary kept
  [ -e "$1/summary_anchors.json" ] || cp "$1/summary.json" "$1/summary_anchors.json" || return 1
  timeout 30 "$PY" -c "
import json,sys
s=json.load(open(sys.argv[1]))
try: r=json.load(open(sys.argv[3]))
except Exception: r={}
v=r.get('verdict') or 'NO_PRINT'
s['valid']=False; s['recovered']=False; s['mixed_verdict']=v
s['invalid_reasons']=list(s.get('invalid_reasons') or [])+['B4FMX: the mixed case did not land and resume (mixed_readings.json verdict %s: %s)' % (v, str(r.get('line'))[:300])]
json.dump(s,open(sys.argv[2],'w'),indent=1)" "$1/summary_anchors.json" "$1/.summary.b4fmx" "$1/mixed_readings.json" \
    && mv "$1/.summary.b4fmx" "$1/summary.json"
}
restart_ok() {  # $1 restart_component.json: its own fields, not only the exit status
  timeout 60 "$PY" -c "
import json, math, sys
r = json.load(open(sys.argv[1]))
c = r.get('composed_restart_s')
ok = r.get('all_replays_served') is True and r.get('one_replay_per_stream') is True and r.get('replay_errors') == 0 \
     and isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c)
print('ok' if ok else 'not served: all_replays_served %r one_replay_per_stream %r replay_errors %r composed %r'
      % (r.get('all_replays_served'), r.get('one_replay_per_stream'), r.get('replay_errors'), c))" "$1" 2>&1 | tail -n 1
}
saved_record() {
  cmp -s "$W/placement.json" "$1/placement.json" || { echo 'bad placement_changed_or_missing'; return 0; }
  timeout 120 "$PY" "$BL/b4_saved.py" "$1" "$H8_CELL" "$(lane "$A_SPEC")" "$(host "$A_SPEC")" "$(url "$A_SPEC")" "$BURLS" "$3"
}

rs_node() {
  if [ "${H8_RS3:-0}" != 1 ]; then
    run_interruptible timeout --kill-after=5 140 "$@"
    return $?
  fi
  run_interruptible timeout --kill-after=5 140 "$PY" "$BL/rs_allocation.py" rpc \
    --host "$(host "$A_SPEC")" -- env "E39_REPO=$R" "HF_HUB_CACHE=${HF_HUB_CACHE:?}" timeout --kill-after=2 120 "$@"
}
rs_admit() {
  local id=$1 rc
  RS_ADMISSION=$W/$id.admission.json
  export RS_ADMISSION
  # A transport failure cannot reuse an admitted receipt from an earlier call.
  rm -f "$RS_ADMISSION" "$RS_ADMISSION.cancel"
  local margin_env=()
  [ -z "${E39_RS_TASK_MARGIN+x}" ] || margin_env=("E39_RS_TASK_MARGIN=$E39_RS_TASK_MARGIN")
  rs_node env "${margin_env[@]}" "$PY" "$BL/rs_allocation.py" admit --cell "$H8_CELL" \
    --placement "$W/placement.json" --job "$JID" --receipt "$RS_ADMISSION" \
    > "$W/$id.admission.stdout" 2>&1
  rc=$?
  [ "$rc" != 0 ] || return 0
  timeout 30 "$PY" - "$OUT_ROOT/draw_$id" "$id" "$RS_ADMISSION" "$W/placement.json" <<'PYREFUSE'
import json,pathlib,shutil,sys,time
d=pathlib.Path(sys.argv[1])
d.mkdir(parents=True,exist_ok=False)
p=pathlib.Path(sys.argv[3])
try:
    receipt=json.loads(p.read_text())
except (OSError,ValueError):
    receipt={'admitted':False,'reason':'allocation admission transport failed'}
receipt['admitted']=False
reason=receipt.get('reason','allocation admission did not complete')
(d/'rs_admission.json').write_text(json.dumps(receipt)+'\n')
(d/'no_stop.json').write_text(json.dumps({'schema':'e39_b4_no_stop_v3','id':sys.argv[2],
    'refused':True,'reason':reason,'t_ns':time.time_ns(),'admissions':0,'driver_rc':2})+'\n')
shutil.copyfile(sys.argv[4],d/'placement.json')
(d/'draw.DONE').touch()
PYREFUSE
  say "REFUSED before server changes: $id allocation admission rc $rc"
  printf '%s\n' 'RS allocation admission refused before server changes' > "$Q.SKIP"
  return 2
}


n=$(awk '$1 !~ /^#/ && NF >= 3 {print $2}' "$Q" | sort -u | wc -l)
[ "$n" = 1 ] || { say "FAIL: the queue file names $n points, one cell is one point"; touch "$Q.FAIL"; exit 3; }
BURLS=$(for s in "${B_SPECS[@]}"; do url "$s"; done | paste -sd,)
[ "$FORM" = rb ] || [ "$(host "$A_SPEC")" != "$(host "${B_SPECS[0]}")" ] || { say "active and receiver hosts coincide"; exit 3; }
stop_requested
JID=${SLURM_JOB_ID:-}
[[ $JID =~ ^[0-9]+$ ]] || fail "SLURM_JOB_ID is not set"
if [ "${H8_RS3:-0}" = 1 ] && [ ! -e "$OUT_ROOT/draw_$FIRST_ID" ]; then
  rs_admit "$FIRST_ID" || exit 2
fi
KEEP_CLAIMS=0
trap 'STOPPED=1
[ -n "${IN_CLEANUP:-}" ] || stop_requested' INT TERM
trap 'tier_kill' EXIT  # B4F: no tier process outlives this driver on any exit path
# A step, controller or process that may still act on a node keeps the claims. A stale record alone releases them.
STEPS=$(timeout 30 squeue -s -j "$JID" -h -o '%j' 2>/dev/null) || { KEEP_CLAIMS=1; fail "squeue did not answer"; }
for s in "${ALL_SPECS[@]}"; do
  echo "$STEPS" | grep -qx "gstopo_$(lane "$s")" && { KEEP_CLAIMS=1; fail "step gstopo_$(lane "$s") runs in job $JID"; }
  ev=$(down_proof "$s"); say "before start: $ev"
  [[ "$ev" == *": $CLEAN" ]] || { KEEP_CLAIMS=1; fail "lane $(lane "$s") or host $(host "$s") is not clean: $ev"; }
done
PROVEN_DOWN=1  # every instance is checked before a stale record may release the claims
for s in "${ALL_SPECS[@]}"; do
  records_idle "$(lane "$s")" || fail "lane $(lane "$s") is not idle (its newest record is not a stop DONE), every down proof is clean"
done
say "queue $Q starts on $(hostname -s): A $A_SPEC, receivers ${B_SPECS[*]}, K $K, claims ${CLAIMED[*]}"

declare -A NV NL
INVALID_RUN=0
CUR_CFG=
while read -r ID P RANK REST <&3; do
  [[ -z "${ID:-}" || "$ID" == \#* ]] && continue
  stop_requested
  point_env "$P" || fail_draw "line $ID: unknown point $P"
  case "$RANK" in 1|2|3) ;; *) fail_draw "line $ID: stop rank $RANK is not 1 to 3" ;; esac
  [ -z "$H8_STOP_RANK" ] || [ "$H8_STOP_RANK" = "$RANK" ] || fail_draw "line $ID differs from its registered stop rank"
  D=$OUT_ROOT/draw_$ID
  NV[$P]=${NV[$P]:-0}
  [ "${NV[$P]:-0}" -ge "$VALID_NEEDED" ] && { say "skip $ID: this seed already has a valid draw"; continue; }
  if [ -e "$D" ]; then
    out=$(saved_record "$D" "$P" "$RANK" 2>&1); src=$?
    [[ $src == 0 && "$out" == "bad "* && "$out" != *$'\n'* ]] && fail_draw "$ID exists and is not a counted record of this registration: $(echo "${out#bad }" | tr _ ' ')"
    [[ $src == 0 && "$out" =~ ^[01]\ [01]$ ]] || fail_draw "$ID: the saved record check failed (rc $src): $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-200)"
    read -r v ni <<< "$out"
    if [ "$v" = 1 ] && ! landed "$D"; then say "resume: $ID valid by its anchors, the mixed case did not land and resume: not counted"; v=0; unland "$D" || fail_draw "$ID: cannot mark the missed mixed draw invalid"; fi
    if [ "$v" = 1 ] && [ "$H8_METHOD" != RS ]
    then
      ok=$( [ -e "$D/restart_component.json" ] && restart_ok "$D/restart_component.json" || echo "no restart_component.json")
      [ "$ok" = ok ] || fail_draw "$ID: saved valid draw without a served restart leg: $ok"
    fi
    NL[$P]=$(( ${NL[$P]:-0} + 1 )); NV[$P]=$(( ${NV[$P]:-0} + v ))
    say "resume: $ID counted from disk, valid $v (launch ${NL[$P]} of point $P)"
    if [ "$v" = 0 ]; then INVALID_RUN=$((INVALID_RUN + 1)); else INVALID_RUN=0; fi
    [ "$INVALID_RUN" -lt 2 ] || fail_draw "two consecutive INVALID draws on disk"
    [ "$v" = 0 ] && [ "${NL[$P]}" = 1 ] && [ "$ni" = 1 ] && fail_draw "registered stopping rule (on disk): draw 1 of point $P was not interrupted"
    [ "${NV[$P]}" -lt "$VALID_NEEDED" ] || break
    continue
  fi
  [ "${NV[$P]:-0}" -ge "$VALID_NEEDED" ] && { say "skip $ID: point $P has $VALID_NEEDED valid draws"; continue; }
  [ "${NL[$P]:-0}" -ge "$MAX_LAUNCHES" ] && { say "skip $ID: point $P reached $MAX_LAUNCHES launches"; continue; }
  if [ "${H8_RS3:-0}" = 1 ]; then
    rs_admit "$ID" || fail_draw "$ID allocation admission refused with claims held"
  fi
  IN_DRAW=1
  if [ "$H8_METHOD" = RS ]
  then
    [ -z "${CUR_CFG:-}" ] || down_all
    CUR_CFG=
    [ "$FORM" != rb ] || { WARMING=1; rs_warm; WARMING=0; }  # RB: the weight read runs on the active node before A starts
  fi
  if [ "$H8_METHOD" = B4F ]; then
    # A fresh tier per draw: both instances are down (the previous draw's down_all), the receiver is probed clean first.
    [ -z "${CUR_CFG:-}" ] || down_all
    CUR_CFG=
    tier_start "$ID" || fail "B4F tier start failed before any instance started: ${TIER_FAIL:-unknown}"
    C0ENV="$C0ENV_BASE E39_TIER_ADDR=$TIER_ADDR"
    export E39_TIER_ADDR=$TIER_ADDR B4F_TIER_SERVER=$W/$ID.tier.server.json
  fi
  if [ "$H8_METHOD" = B4K ]; then
    # Fresh processes clear GPU and host caches as well as the shared file tier.
    # A's restart within this draw retains the same tier until both copies stop.
    [ -z "${CUR_CFG:-}" ] || down_all
    CUR_CFG=
    B4K_TIER_RECEIPT=$W/$ID.tier.json
    # Allow all three native reads and the fallback their full bounds, plus tier I/O.
    for bound in "${B4K_QUOTA_FAST_TIMEOUT_S:-15}" "${B4K_QUOTA_FALLBACK_TIMEOUT_S:-120}" "${B4K_TIER_IO_TIMEOUT_S:-120}"
    do
      [[ $bound =~ ^[1-9][0-9]*$ ]] || fail "B4K tier wait bounds must be positive integer seconds"
    done
    tier_wait=$((3 * ${B4K_QUOTA_FAST_TIMEOUT_S:-15} + ${B4K_QUOTA_FALLBACK_TIMEOUT_S:-120} + ${B4K_TIER_IO_TIMEOUT_S:-120}))
    (( tier_wait > 0 )) || fail "B4K tier wait bound overflow"
    B4K_TIER_DIR=$(timeout --kill-after=15 "$tier_wait" "$PY" "$BL/b4k_tier.py" prepare --cell "$H8_CELL" --draw-id "$ID" \
      --placement "$W/placement.json" --receipt "$B4K_TIER_RECEIPT" \
      --root "${B4K_TIER_ROOT:-${MENDSET_TIER}}") || {
      if [ "${H8_G45A:-0}" = 1 ]; then
        KEEP_CLAIMS=1
        if [ "$PROVEN_DOWN" = 1 ] && timeout 20 "$PY" "$BL/g45a_tier.py"           --root "${B4K_TIER_ROOT:-${MENDSET_TIER}}" --draw-id "$ID" --receipt "$B4K_TIER_RECEIPT"
        then KEEP_CLAIMS=0
        fi
      fi
      fail "B4K tier preparation failed"
    }
    export B4K_TIER_DIR B4K_TIER_RECEIPT
    C0ENV="$C0ENV SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=$B4K_TIER_DIR"
  fi
  if [ "$CFG" != "${CUR_CFG:-}" ]; then
    [ -n "$CUR_CFG" ] && { say "config change to $(basename "$CFG"): every lane stops"; down_all; }
    up "$CFG"
  fi
  [ "$H8_METHOD" != RS ] || [ "$FORM" = rb ] || rs_warm
  if [ "$H8_METHOD" = B4F ]; then
    tier_admit "$ID" || {
      timeout 30 "$PY" - "$OUT_ROOT/draw_$ID" "$ID" "$W/$ID.tier.admission.json" "$W/placement.json" "$W/$ID.tier.server.json" <<'PYREFUSE'
import json,pathlib,shutil,sys,time
d=pathlib.Path(sys.argv[1]); d.mkdir(parents=True,exist_ok=False)
a=json.loads(pathlib.Path(sys.argv[3]).read_text())
reason='not run: tier cap %d below needed %d'%(a['cap_bytes'],a['needed_bytes'])
for src,name in ((sys.argv[3],'tier_admission.json'),(sys.argv[4],'placement.json'),(sys.argv[5],'tier_server_record.json')):
    shutil.copyfile(src,d/name)
(d/'no_stop.json').write_text(json.dumps({'schema':'e39_b4_no_stop_v3','id':sys.argv[2],'refused':True,'reason':reason,
    't_ns':time.time_ns(),'admissions':0,'driver_rc':2})+'\n')
(d/'draw.DONE').touch()
print(reason)
PYREFUSE
      fail_draw "$(cat "$W/$ID.tier.admission.txt" 2>/dev/null)"
    }
  fi
  f=$(timeout 120 "$PY" -c "
import sys, urllib.request
try:
    with urllib.request.urlopen(urllib.request.Request(sys.argv[1] + '/flush_cache', data=b'', method='POST'), timeout=20) as r:
        print(r.status)
except Exception as e:
    print('error', repr(e)[:150])" "${B4_FLUSH_URL:-$(url "$A_SPEC")}")
  [ "$f" = 200 ] || fail_draw "the prefix cache flush of A before $ID returned $f"
  NL[$P]=$(( ${NL[$P]:-0} + 1 ))
  say "start $ID point $P launch ${NL[$P]} A $(host "$A_SPEC") stop rank $RANK K $K repeat $PR, A flushed"
  DRIVER_KILL_GRACE=45
  [ "$H8_METHOD" != RS ] || DRIVER_KILL_GRACE=90
  ( cd "$R" && exec env ARM="$H8_ARM" RANKS="$H8_RANKS" MAX_NEW="$H8_MAX_NEW" HEADROOM="$H8_HEADROOM" STALL_S=2 PROMPT_REPEAT="$PR" \
      B4_CELL="$H8_CELL" RS_SAME_NODE="${RS_SAME_NODE:-0}" H8_B4_PLACEMENT="$W/placement.json" OUT_ROOT="$OUT_ROOT" E39_REPO="$R" PY="$PY" \
      B_LOAD_RANKS= B_LOAD_PROMPT_REPEAT= B_SELECT=least_outstanding KV_BLOCK="$H8_KV_BLOCK" B_FLUSH=1 B_PREWARM_ON= \
      READY_S="$READY" CLIENT_WAIT_S="$CW" \
      timeout --kill-after="$DRIVER_KILL_GRACE" "$((READY + CW + 600))" bash "$BL/draw_baseline.sh" migrate "$ID" "$(lane "$A_SPEC")" "$(host "$A_SPEC")" "$(url "$A_SPEC")" \
      "$BURLS" "$RANK" "$K" ) < /dev/null > "$W/$ID.driver.log" 2>&1 &
  DRIVER_PID=$!
  placement_saved=0
  # The restart runs while arrivals continue. The client changes the destination
  # for new requests only after restart_serving records a real token on this clock.
  TS=; TA=; stop_seen=0; RESTART_FAILED=0
  # RS detection is published by the resident client on target_stop's clock.
  # No interpreter or RPC startup belongs between that observation and teardown.
  stop_record=$D/target_stop.json
  [ "$H8_METHOD" != RS ] || stop_record=$D/rs_detected.json
  stop_deadline=$((SECONDS + READY + CW + 600))
  while kill -0 "$DRIVER_PID" 2>/dev/null; do
    stop_requested
    if [ "$placement_saved" = 0 ] && [ -d "$D" ]; then
      cp "$W/placement.json" "$D/placement.json" || fail_draw "cannot save B4 placement"
      # B4F: the tier's pid, start ticks and nonce in the draw folder from its first second (the reaper reads it)
      cp "$W/$ID.tier.server.json" "$D/tier_server_record.json" || fail_draw "cannot save the tier server record"
      placement_saved=1
    fi
    if [ -s "$stop_record" ]; then
      stop_seen=1; break
    fi
    (( SECONDS < stop_deadline )) || fail_draw "stop observation deadline expired"
    sleep 0.2
  done
  [ ! -s "$stop_record" ] || stop_seen=1
  if [ "$placement_saved" = 0 ] && [ -d "$D" ]; then
    cp "$W/placement.json" "$D/placement.json" || fail_draw "cannot save B4 placement"
  fi
  if [ "$stop_seen" = 1 ]; then
    tier_snapshot "$W/$ID.tier.snap_stop.json"  # the stop instant: the key set the receiver can read
    stop_requested
    if [ "$H8_METHOD" = RS ]
    then
      grep -qx '  "accepted": true,' "$stop_record" || fail_draw "cannot record RS detection"
    else
      timeout 120 "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s.get('delivered') is True and s.get('state_observed') is True else 1)" "$stop_record" \
        || fail_draw "stop was not delivered and state_observed"
    fi
    stop_lane "$A_SPEC"; TS=$TAG
    if [ "$H8_METHOD" = RS ]
    then
      [ "$FORM" != rb ] || rb_reboot_wait
      rs_start_receiver
    else
    lane_cmd "$A_SPEC" start "$CUR_CFG" || fail "lane $(lane "$A_SPEC"): the teardown guard refused the restart"
    TA=$TAG
    waittag "$TA" "$START_WAIT" || fail_draw "lane $(lane "$A_SPEC") restart ${TA:-none} has no DONE marker"
    run_interruptible env E39_REPO="$R" timeout --kill-after=10 900 "$PY" "$BL/restart_serving.py" --draw "$D" --url "$(url "$A_SPEC")" \
      --stop-tag "$TS" --start-tag "$TA" --lanes "$LANES" > "$D/restart_serving.stdout" 2>&1 \
      || { RESTART_FAILED=1; printf '%s\n' 'restarted A did not serve its first token' > "$D/restart.FAIL"; }
    fi
  fi
  while kill -0 "$DRIVER_PID" 2>/dev/null; do stop_requested; sleep 1; done
  wait "$DRIVER_PID"; rc=$?
  DRIVER_PID=
  say "driver $ID rc $rc: $(tail -n 1 "$D/draw.log" 2>/dev/null | cut -c1-300)"
  case "$rc" in
    0) ;;
    2) fail_draw "$ID refused: $(cut -c1-300 "$D/no_stop.json" 2>/dev/null || tail -n 2 "$W/$ID.driver.log")" ;;
    20) fail_draw "$ID NO STOP: $(cut -c1-300 "$D/no_stop.json" 2>/dev/null)" ;;
    *) fail_draw "$ID driver rc $rc (22 = the summary failed)" ;;
  esac
  read -r v ni < <(timeout 120 "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(int(bool(s['valid'])), int(any(x.startswith('stream ') and 'was not interrupted' in x for x in s['invalid_reasons'])))" "$D/summary.json") \
    || fail_draw "$ID summary unreadable"
  say "result $ID valid $v not_interrupted $ni: $(timeout 120 "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print('recovered', s['recovered'], '; '.join(s['invalid_reasons']) or 'no invalid reason')" "$D/summary.json" | cut -c1-300)"
  if [ "$v" = 1 ]; then NV[$P]=$(( ${NV[$P]:-0} + 1 )); INVALID_RUN=0; else INVALID_RUN=$((INVALID_RUN + 1)); fi
  [ "$RESTART_FAILED" = 0 ] || fail_draw "$ID restart failed, completed workload evidence is retained and counted separately"
  [ "$INVALID_RUN" -lt 2 ] || fail_draw "two consecutive INVALID draws"
  [ "$v" = 0 ] && [ "${NL[$P]}" = 1 ] && [ "$ni" = 1 ] && fail_draw "registered stopping rule: draw 1 of point $P has a stream that was not interrupted"
  [ -n "$TS" ] && [ -n "$TA" ] || fail_draw "$ID has no measured live restart"
  if [ "$v" = 1 ] && [ "$H8_METHOD" = RS ]
  then
    timeout 60 "$PY" "$BL/rs_runtime.py" check "$D" > "$D/rs_check.stdout" 2>&1 || fail_draw "RS measured recovery evidence failed"
  elif [ "$v" = 1 ]
  then
    stop_requested
    run_interruptible env E39_REPO="$R" timeout --kill-after=10 "$((START_WAIT + 1800))" "$PY" "$BL/restart_clock.py" direct --draw "$D" --stop-tag "$TS" --start-tag "$TA" --url "$(url "$A_SPEC")" \
      --policy component --wait-s "$START_WAIT" --lanes-dir "$LANES" --out "$D/restart_component.json" < /dev/null > "$D/restart_component.stdout" 2>&1
    rrc=$?
    if [ "$rrc" = 0 ]; then ok=$(restart_ok "$D/restart_component.json"); else ok="restart_clock rc $rrc: $(tail -n 1 "$D/restart_component.stdout" | cut -c1-200)"; fi
    [ "$ok" = ok ] || fail_draw "$ID restart leg: $ok"
    say "restart leg $ID served: $(cut -c1-200 "$D/restart_component.stdout")"
  fi
  if [ "$H8_METHOD" = B4F ]; then
    TIER_RECORD_RC=1
    down_all
    CUR_CFG=
    [ "$TIER_RECORD_RC" = 0 ] || fail_draw "$ID B4F tier receipt or readings could not be written"
    if [ "$v" = 1 ] && ! landed "$D"; then  # the draw stays as a record, it is not a draw of the mixed case
      NV[$P]=$(( ${NV[$P]} - 1 )); INVALID_RUN=$((INVALID_RUN + 1))
      say "B4FMX $ID: valid by its anchors, but the mixed case did not land and resume (mixed_readings.json case_landed and verdict MIXED_RESUMED): not counted"
      unland "$D" || fail_draw "$ID: cannot mark the missed mixed draw invalid"
    fi
  fi
  IN_DRAW=0
  [ "${NV[$P]}" -lt "$VALID_NEEDED" ] || break
done 3< "$Q"
for p in "$FIRST_CELL"; do say "point $p: ${NV[$p]:-0} valid of ${NL[$p]:-0} launches"; done
[ -n "$CUR_CFG" ] && down_all
KEEP_CLAIMS=0; release || fail "claim release failed, retained for inspection"
publish_cleanup || fail "cannot publish completed-cell cleanup receipt"
# a cell ended by its STOP file is not DONE (the lane runner reads DONE as the cell ran to its end)
[ "$STOPPED" = 1 ] && { say "cell stopped by its STOP file, lanes stopped and proven down, claims released"; exit 4; }
say "queue done, lanes stopped and proven down, claims released"
[ "${NV[$FIRST_CELL]:-0}" -ge "$VALID_NEEDED" ] || { say "cell exhausted before $VALID_NEEDED valid draws"; touch "$Q.FAIL"; exit 3; }
touch "$Q.DONE"
