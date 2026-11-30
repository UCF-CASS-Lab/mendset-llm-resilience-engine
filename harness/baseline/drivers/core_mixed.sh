#!/bin/bash
# core_mixed.sh: one cell of the B4, B4K and RB with the mixed stop (one long request of the stopped rank mid-prefill) baseline, V4 Flash and Qwen3-30B, on the two allocated nodes.
# Usage: core_mixed.sh <queue file> <lane> own|rb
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
BL=$R/harness/baseline/core_mixed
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
  validate_mixed "${ID:-}" || say "B4MX ${ID:-}: the mixed validation could not finish, the summary stays pending (invalid)"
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
timeout 30 "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('mixed') else 1)" "$H8_CELL" \
  || { say "FAIL: b4mx_queue_h13.sh runs mixed-stop cells only, $H8_CELL has no mixed block"; touch "$Q.FAIL"; exit 3; }
if [ "$H8_METHOD" = B4K ] || [ "$H8_METHOD" = RS ]
then
  [ "$H8_METHOD" != RS ] || H8_MATCHED_LANE=$2
  want=own; [ "${RS_SAME_NODE:-0}" != 1 ] || want=rb
  [ "$FORM" = "$want" ] && [ "$H8_MATCHED_LANE" = "$2" ] || { say "B4K and RS require the matched lane and own spare, RB the rb form"; exit 3; }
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
down_all() {
  IN_CLEANUP=1
  cleanup_deadline
  local s i ev
  local tags=()
  for s in "${ALL_SPECS[@]}"; do
    lane_cmd "$s" stop || fail "bounded stop dispatch refused"
    tags+=("$TAG")
  done
  for i in "${!ALL_SPECS[@]}"; do
    waittag "${tags[$i]}" 90 || fail "bounded stop has no DONE marker"
    ev=$(down_proof "${ALL_SPECS[$i]}")
    say "down proof: $ev"
    [[ "$ev" == *": $CLEAN" ]] || fail "bounded cleanup proof failed: $ev"
  done
  finish_tier
  CLEANUP_END=
  IN_CLEANUP=
  KEEP_CLAIMS=0; PROVEN_DOWN=1  # every instance of the cell is proven down, a later pre-start refusal releases
}
mixed_record() {  # $1 draw id, $2 resume or empty: both instances' server logs into the draw (never over a copy already
  # there), then the print. Never fatal: a missing print reads not landed. Fresh: the receiver is the lane's current log.
  # Resume: the receiver is the lane's first archive at or after the summary, else its current log.
  local s f a e end
  [ -d "$D" ] || return 0
  mkdir -p "$D/server_logs" || return 0
  end=$(stat -c %Y "$D/summary_anchors.json" 2>/dev/null || stat -c %Y "$D/summary.json" 2>/dev/null || echo 0)
  for s in "$A_SPEC" "${B_SPECS[0]}"; do  # RB: both are the active lane, its current log is the receiver
    f=$(lanedir "$s")/logs/sglang_active_X.log
    if [ "${2:-}" = resume ]; then
      for a in "$(lanedir "$s")"/logs/singlestep_archive/*/; do
        e=$(basename "$a"); [[ $e =~ ^[0-9]+$ ]] && (( e >= end )) && [ -e "${a}sglang_active_X.log" ] && { f=${a}sglang_active_X.log; break; }
      done
    fi
    [ -e "$f" ] && cp -n "$f" "$D/server_logs/$(lane "$s")_sglang_active_X.log"
    # the failed instance's own log: the launcher moves it to /<epoch>/ when A restarts
    [ -n "${DRAW_T0:-}" ] || continue
    for a in "$(lanedir "$s")"/logs/singlestep_archive/*/; do
      e=$(basename "$a"); [[ $e =~ ^[0-9]+$ ]] && (( e >= DRAW_T0 )) || continue
      for f in "$a"sglang_active_X*.log; do [ -e "$f" ] && cp -n "$f" "$D/server_logs/$(lane "$s")_${e}_$(basename "$f")"; done
    done
  done
  mixed_print "$1"
}
mixed_print() {  # $1 draw id
  (cd "$BL" && timeout 300 "$PY" "$BL/b4mx_print.py" "$D") > "$D/mixed_readings.json" 2>> "$LOG" \
    && say "B4MX $1: $("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["verdict"], r["line"])' "$D/mixed_readings.json" 2>&1 | cut -c1-600)" \
    || say "B4MX $1: the mixed print failed, run b4mx_print.py $D by hand"
}
landed() {  # $1 draw folder: a draw counts only when the print proves the mixed case landed with both logs read
  timeout 30 "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get('case_landed') is True and r.get('verdict') in ('MIXED_RESUMED','NOT_RESUMED','OUT_OF_MEMORY') else 1)" "$1/mixed_readings.json" 2>/dev/null
}
unland() {  # $1 draw folder, $2 reason: the draw reads INVALID to every summary reader, the anchors' summary is kept
  [ -e "$1/summary_anchors.json" ] || cp -p "$1/summary.json" "$1/summary_anchors.json" || return 1  # -p: R-C reads its mtime
  timeout 30 "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); s['valid']=False; s['invalid_reasons']=list(s.get('invalid_reasons') or [])+[sys.argv[3]]; json.dump(s,open(sys.argv[2],'w'),indent=1)" "$1/summary_anchors.json" "$1/.summary.b4mx" "$2" \
    && mv "$1/.summary.b4mx" "$1/summary.json"
}
counted() {  # $1 draw folder: landed, and the named long request and every other request of the cohort resumed
  landed "$1" && timeout 30 "$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); n=[q for q in r.get('requests') or [] if q.get('stream')==r.get('named_stream')]; sys.exit(0 if r.get('verdict')=='MIXED_RESUMED' and len(n)==1 and n[0].get('resumed') is True else 1)" "$1/mixed_readings.json" 2>/dev/null
}
mixed_summary() {  # $1 draw folder, landed: the anchors' summary plus the mixed verdict. Its recovered covered the
  # anchors only: it reads true only for a counted draw, and a landed draw that did not resume (NOT_RESUMED, OUT_OF_MEMORY) reads
  # valid false. Prints resumed or not_resumed.
  local ok=0
  counted "$1" && ok=1
  timeout 30 "$PY" -c "
import json, sys
s, r, ok = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[4] == '1'
n = next((q for q in r.get('requests') or [] if q.get('stream') == r.get('named_stream')), None)
s.update(recovered_anchors=s.get('recovered'), mixed_verdict=r.get('verdict'), mixed_case_landed=r.get('case_landed'),
         mixed_named_committed=n.get('committed_at_stop') if n else None, mixed_named_resumed=bool(n and n.get('resumed') is True))
s['recovered'] = bool(s.get('recovered')) and ok
if not ok:
    s['valid'] = False
    s['invalid_reasons'] = list(s.get('invalid_reasons') or []) + [
        'B4MX: the named long request or another request of the cohort did not resume (verdict %s)' % r.get('verdict')]
json.dump(s, open(sys.argv[3], 'w'), indent=1)
print('resumed' if ok else 'not_resumed')" "$1/summary_anchors.json" "$1/mixed_readings.json" "$1/.summary.b4mx" "$ok" \
    && mv "$1/.summary.b4mx" "$1/summary.json"
}
validate_mixed() {  # $1 draw id, $2 resume or empty: on every path with a summary, the summary
  # reads pending (invalid) first, then the evidence, then the anchors' summary comes back only when the mixed case landed
  [ -n "${D:-}" ] && [ -s "$D/summary.json" ] && [ ! -e "$D/mixed_validated.json" ] || return 0
  local v0 r
  unland "$D" "B4MX: the mixed case is not validated yet (pending mixed_readings.json)" || return 1
  mixed_record "$1" "${2:-}"
  v0=$(timeout 30 "$PY" -c "import json,sys; print(int(json.load(open(sys.argv[1])).get('valid') is True))" "$D/summary_anchors.json") || return 1
  if landed "$D"; then
    r=$(mixed_summary "$D") && [ -n "$r" ] || return 1
    r=landed_$r
  else
    unland "$D" "B4MX: the mixed case did not land (mixed_readings.json)" || return 1
    r=not_landed
  fi
  printf '{"schema": "e39.b4mx.validated.v1", "draw": "%s", "result": "%s", "anchors_valid": %s, "resume": %s, "t": %s}\n' \
    "$1" "$r" "$v0" "$([ "${2:-}" = resume ] && echo true || echo false)" "$(date +%s)" > "$D/mixed_validated.json" || return 1
  say "B4MX $1: mixed validation $r (anchors valid $v0${2:+, on resume})"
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
    DRAW_T0=$(timeout 30 "$PY" -c "import json,sys; print(int(json.load(open(sys.argv[1]))['t_ns']) // 10**9)" "$D/draw.json" 2>/dev/null) || DRAW_T0=
    validate_mixed "$ID" resume || fail_draw "$ID: the mixed validation of the saved draw could not finish"
    out=$(saved_record "$D" "$P" "$RANK" 2>&1); src=$?
    [[ $src == 0 && "$out" == "bad "* && "$out" != *$'\n'* ]] && fail_draw "$ID exists and is not a counted record of this registration: $(echo "${out#bad }" | tr _ ' ')"
    [[ $src == 0 && "$out" =~ ^[01]\ [01]$ ]] || fail_draw "$ID: the saved record check failed (rc $src): $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-200)"
    read -r v ni <<< "$out"
    if [ "$v" = 1 ] && ! counted "$D"; then say "resume: $ID reads valid with no landed and resumed mixed case: not counted"; v=0; unland "$D" "B4MX: the mixed case did not land or did not resume (mixed_readings.json)" || fail_draw "$ID: cannot mark the missed mixed draw invalid"; fi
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
  DRAW_T0=$(date +%s)  # B4MX: the failed log is the first lane archive at or after this draw's start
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
  validate_mixed "$ID" || fail_draw "$ID: the mixed validation could not finish, the summary stays pending (invalid)"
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
  if [ "$H8_METHOD" = B4K ]; then
    down_all
    CUR_CFG=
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
