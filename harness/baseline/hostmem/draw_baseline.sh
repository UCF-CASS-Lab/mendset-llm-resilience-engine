#!/bin/bash
# draw_baseline.sh: ONE draw of the request-migration
# baseline (arm b4, or arm b1r_resident with an idle standby) or of our method (arm ours), with the same client
# (migrate_client.py), the same workload and the same stop helper.
#   migrate  instance A serves the streams, the client migrates every interrupted stream to a receiver (B1, or the
#            better of B1 and B2 by B_SELECT) the way NVIDIA Dynamo's frontend does. A must be UNPROTECTED: its world
#            map has no members or is absent and its lane topology is not armed, else the draw is refused (exit 2). The target pid
#            is read on the target's host with pgrep (exactly one) into a stub map that harness/lib/kill_stamp.py
#            reads exactly like the coordinator's.
#   ours     instance A is protected (armed): the client only observes, the target comes from a COPY of the
#            coordinator's world map, checked against the topology, and its pid must be among the pgrep pids.
# Usage: draw_baseline.sh <migrate|ours> <id> <A lane F|G|Q|R|S|P> <A host> <A url> <receiver urls B1[,B2] or -> <rank> <K>
# Env (defaults): ARM (migrate: b4 | b1r_resident, default b4; ours: ours) RANKS=0,1,2,3,3 MAX_NEW=1500 HEADROOM=600
# STALL_S=2 (at least 2, the floor) PROMPTS= PROMPT_REPEAT=0 B_LOAD_RANKS= (required for b4,
# empty for b1r_resident; one list for every receiver or one per receiver split by ';') B_SELECT=least_outstanding (or
# cache_aware, the longest-prefix rule) KV_BLOCK=1
# B_LOAD_PROMPT_REPEAT= (the receivers' own prompt, 0 = 41 tokens, empty = A's) B_PREWARM_ON= (receiver indices) B_FLUSH=1 (0 only in a warm-cache cell) READY_S=300 VIS_S=120
# CLIENT_WAIT_S=600 OUT_ROOT=<repo>/runs/baselines PY=<python> E38_SSH=ssh. LANE_LOGS, WORLD_MAP and
# LANES_DIR replace the lane's paths (tests only).
# Exit: 0 summary written, 2 refused (before anything ran, or a refused identity with no_stop.json), 20 NO STOP,
# 22 the summary failed.
set -u
MODE=${1:?mode}; ID=${2:?id}; L=${3:?A lane}; AHOST=${4:?A host}; AURL=${5:?A url}; BURL=${6:?receiver urls or -}
RANK=${7:?rank}; K=${8:?token position}
HERE=$(cd "$(dirname "$0")" && pwd) || exit 97
MAIN=${E39_REPO:-$(cd "$HERE/../../.." && pwd)}
PY=${PY:-${MENDSET_PY}}
SSH=${E38_SSH:-ssh}
RANKS=${RANKS:-0,1,2,3,3}; MAX_NEW=${MAX_NEW:-1500}; HEADROOM=${HEADROOM:-600}; STALL_S=${STALL_S:-2}
PROMPTS=${PROMPTS:-}; PROMPT_REPEAT=${PROMPT_REPEAT:-0}; B_LOAD_RANKS=${B_LOAD_RANKS:-}; B_LOAD_PROMPT_REPEAT=${B_LOAD_PROMPT_REPEAT:-}
B_SELECT=${B_SELECT:-least_outstanding}; KV_BLOCK=${KV_BLOCK:-1}
B_PREWARM_ON=${B_PREWARM_ON:-}; B_FLUSH=${B_FLUSH:-1}
READY_S=${READY_S:-300}; VIS_S=${VIS_S:-120}; CLIENT_WAIT_S=${CLIENT_WAIT_S:-600}
H8_CELL=${B4_CELL:-}
refuse() { echo "draw_baseline.sh: $*, refusing" >&2; exit 2; }
case "$MODE" in
  migrate) [ "$BURL" != - ] || refuse "migrate needs a receiver url"; ARM=${ARM:-b4}
           case "$ARM" in b4|b4k|b4f|rs) if [ -n "$H8_CELL" ]
           then
               [ -z "$B_LOAD_RANKS$B_PREWARM_ON" ] && [[ $BURL != *,* ]] || refuse "B4 needs one idle receiver"
             else [ "$ARM" = b4 ] && [ -n "$B_LOAD_RANKS" ] || refuse "B4K requires a registration and an idle receiver"; fi ;;
             b1r_resident) [ -z "$B_LOAD_RANKS" ] || refuse "arm b1r_resident is an idle standby: B_LOAD_RANKS must be empty" ;;
             *) refuse "arm '$ARM' in migrate mode" ;; esac ;;
  ours) [ "$BURL" = - ] || refuse "ours takes no receiver url (the client never migrates)"
        [ -z "$B_LOAD_RANKS$B_PREWARM_ON" ] || refuse "ours has no receiver"; ARM=${ARM:-ours}
        [ "$ARM" = ours ] || refuse "arm '$ARM' in ours mode" ;;
  *) refuse "mode $MODE" ;; esac
# RB (reboot and restart) is arm rs with the restarted A as its receiver: one instance, one node
RS_SAME_NODE=${RS_SAME_NODE:-0}
case "$RS_SAME_NODE" in
  0) ;;
  1) [ "$MODE" = migrate ] && [ "$ARM" = rs ] && [ "$BURL" = "$AURL" ] || refuse "RS_SAME_NODE=1 needs arm rs with the A url as its receiver" ;;
  *) refuse "RS_SAME_NODE '$RS_SAME_NODE'" ;; esac
case "$RANK" in ''|0|0*|*[!0-9]*) refuse "rank '$RANK' (a positive rank; rank 0 writes the commit marker and is never stopped)" ;; esac
for v in "$K" "$MAX_NEW" "$HEADROOM" "$PROMPT_REPEAT" "$KV_BLOCK"; do case "$v" in ''|*[!0-9]*) refuse "number '$v'" ;; esac; done
[ $((MAX_NEW - HEADROOM)) -gt "$K" ] || refuse "MAX_NEW - HEADROOM must exceed K"
case "$STALL_S" in ''|*[!0-9.]*|*.*.*) refuse "STALL_S '$STALL_S'" ;; esac
awk -v s="$STALL_S" 'BEGIN { exit !(s + 0 >= 2) }' || refuse "STALL_S $STALL_S is under the registered floor of 2 s"
case "$B_FLUSH" in 0|1) ;; *) refuse "B_FLUSH '$B_FLUSH'" ;; esac
case "$B_SELECT" in least_outstanding|cache_aware) ;; *) refuse "B_SELECT '$B_SELECT'" ;; esac
case "$B_PREWARM_ON" in *[!0-9,]*) refuse "B_PREWARM_ON '$B_PREWARM_ON'" ;; esac
case "$B_LOAD_PROMPT_REPEAT" in *[!0-9]*) refuse "B_LOAD_PROMPT_REPEAT '$B_LOAD_PROMPT_REPEAT'" ;; esac
case "$ID" in ''|*[!A-Za-z0-9_.-]*) refuse "id '$ID'" ;; esac
case "$L" in [A-Za-z]*) LD=$MENDSET_RUNS/lanes/$L ;; *) refuse "lane '$L'" ;; esac
LG=${LANE_LOGS:-$LD/logs}
WM=${WORLD_MAP:-$LG/E28_multimodel/world_map.json}
LANES=${LANES_DIR:-$MENDSET_RUNS/lanes/records}
D=${OUT_ROOT:-$MENDSET_RUNS/baseline}/draw_$ID
RS3=0
if [ "$ARM" = rs ] && [ -n "${B4_CELL:-}" ]; then
  RS3=$(timeout 30 "$PY" -c 'import json,sys; c=json.load(open(sys.argv[1])); print(int("client_capacity_file" in c.get("rs", {})))' "$B4_CELL") || refuse "cannot read RS3 registration"
fi
if [ "$RS3" = 1 ] && [ "${RS_ALLOCATION_DRIVER:-}" != 1 ]; then
  # The driver, stop stamp, client, and ready probe share the allocation clock.
  exec timeout --kill-after=60 "$((READY_S + CLIENT_WAIT_S + 660))" "$PY" "$HERE/rs_allocation.py" launch -- "$0" "$@"
fi
[ -e "$D" ] && refuse "$D already exists"
mkdir -p "$D" || exit 97
say() { echo "[baseline $ID $(date '+%F %T')] $*" | tee -a "$D/draw.log"; }
SPID=
cut_client() {  # the client cut with SIGUSR1, its confirmed flush waited for (30 s), then ended
  [ -n "$SPID" ] || return 0
  if kill -0 "$SPID" 2>/dev/null; then
    kill -USR1 "$SPID" 2>/dev/null
    local t_end=$(( $(date +%s) + 30 ))
    while kill -0 "$SPID" 2>/dev/null && [ "$(date +%s)" -lt "$t_end" ]; do sleep 1; done
    kill -0 "$SPID" 2>/dev/null && { kill -9 "$SPID" 2>/dev/null; say "the client did not exit 30 s after its cut, killed"; }
  fi
  wait "$SPID" 2>/dev/null; local crc=$?
  say "client ended ($1): rc $crc, flushed record: $([ -e "$D/streams.flushed" ] && echo yes || echo no)"
}
record_no_stop() {  # $1 reason $2 refused (1) or not (0)
  "$PY" -c "import json,sys,time; json.dump({'schema': 'e39_b4_no_stop_v3', 'id': sys.argv[1], 'reason': sys.argv[2], 'refused': sys.argv[3] == '1', 't_ns': time.time_ns()}, open(sys.argv[4], 'w'))" "$ID" "$1" "$2" "$D/no_stop.json"
}
no_stop() { say "NO STOP: $1"; record_no_stop "$1" 0; cut_client "no stop"; touch "$D/draw.DONE"; exit 20; }
refuse_draw() { say "REFUSED: $1"; record_no_stop "$1" 1; touch "$D/draw.DONE"; exit 2; }  # before the client
http_ok() {  # $1 url $2 path $3 method: prints the status and the body head, rc 0 on http 200
  "$PY" - "$1" "$2" "$3" <<'EOF'
import sys, urllib.request
req = urllib.request.Request(sys.argv[1] + sys.argv[2], method=sys.argv[3], data=b"" if sys.argv[3] == "POST" else None)
try:
    with urllib.request.urlopen(req, timeout=20) as r:
        print(r.status, r.read(200)); sys.exit(0 if r.status == 200 else 1)
except Exception as e:
    print("error", repr(e)[:200]); sys.exit(1)
EOF
}
LKEYS=$("$PY" -c "
import socket, sys, urllib.parse as up
keys = []
for x in sys.argv[2:]:
    p = up.urlsplit(x)
    try:
        h = socket.gethostbyname(p.hostname or '')
    except OSError:
        h = p.hostname or ''
    keys.append('inst_%s_%s' % (h, p.port or 80))  # the port the client connects to
print('DUP' if len(set(keys)) != len(keys) else ' '.join(['lane_' + sys.argv[1]] + sorted(keys)))" "$L" "$AURL" $([ "$BURL" = - ] || [ "$RS_SAME_NODE" = 1 ] || echo "$BURL" | tr ',' ' '))
[ "$LKEYS" != DUP ] || refuse_draw "two of the urls $AURL $BURL name one instance"
[ -n "$LKEYS" ] || refuse_draw "the lock keys could not be computed"
for lk in $LKEYS; do
  exec {fd}>>"$LANES/.b4_$lk.lock" || refuse_draw "the lock file $LANES/.b4_$lk.lock cannot be opened"
  flock -n "$fd" || refuse_draw "another draw holds $LANES/.b4_$lk.lock"
done
"$PY" - "$D/draw.json" "$HERE" "$MAIN" "$@" <<'EOF' || no_stop "the draw record could not be written"
import hashlib, json, os, sys, time
out, here, main = sys.argv[1:4]
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
env = {k: os.environ.get(k) for k in ("ARM", "RANKS", "MAX_NEW", "HEADROOM", "STALL_S", "PROMPTS", "PROMPT_REPEAT",
                                      "B_LOAD_RANKS", "B_LOAD_PROMPT_REPEAT", "B_SELECT", "KV_BLOCK", "B_PREWARM_ON",
                                      "B_FLUSH", "B4_CELL", "RS_SAME_NODE",
                                      "READY_S", "VIS_S", "CLIENT_WAIT_S", "OUT_ROOT", "E38_SSH")}
json.dump({"schema": "e39_b4_draw_v4", "argv": sys.argv[4:], "env": env, "t_ns": time.time_ns(),
           "sha256": {f: h(os.path.join(here, f)) for f in ("migrate_client.py", "draw_baseline.sh",
                                                            "baseline_summary.py", "b4_ready.py", "target_resolve.py",
                                                            "endpoint_probe.py", "endpoint_bind.py", "kill_guard.sh")
                       + (("rs_runtime.py", "h8_workload.py", "rs_client_pool.py", "rs_allocation.py") if os.environ.get("ARM") == "rs" else ())},
           "kill_stamp_sha256": h(os.path.join(main, "harness", "lib", "kill_stamp.py"))},
          open(out, "w"), indent=1)
EOF
say "arm $ARM, B_FLUSH=$B_FLUSH (1 = the cold receiver state of the closed-loop crossover), B_SELECT=$B_SELECT"
# (1) identity: the A url's host is A's host, and the lane's newest start is DONE, current, on A's host, of this kind
idchk=$("$PY" - "$AURL" "$AHOST" "$L" "$LANES" "$MODE" "$([ "$RS_SAME_NODE" = 1 ] && echo - || echo "$BURL")" "$MAIN" "$D/identity.json" <<'EOF'
import glob, json, os, re, socket, sys, urllib.parse
url, host, lane, lanes, mode, burl, main, out = sys.argv[1:9]
me = socket.gethostname().split(".")[0]
def ip(h):
    try:
        return socket.gethostbyname(h)
    except OSError:
        return None
def same_host(u):
    uh = urllib.parse.urlsplit(u).hostname or ""
    if uh.split(".")[0] == host:
        return True
    if uh in ("127.0.0.1", "localhost"):
        return host == me
    return ip(uh) is not None and ip(uh) == ip(host)
bad, res = [], {}
if not same_host(url):
    bad.append(f"the A url {url} is not on the A host {host}")
bs = [] if burl == "-" else burl.split(",")
if len(set(bs)) != len(bs) or len(bs) > 2:
    bad.append(f"the receiver urls {bs} must be one or two distinct urls")
for b in bs:
    if same_host(b) and host != me:
        bad.append(f"the receiver url {b} is on the A host {host}")
tags = sorted(os.path.basename(p)[1:-3] for p in glob.glob(os.path.join(lanes, f".start_{lane}_*.sh")))
stops = sorted(os.path.basename(p)[1:-3] for p in glob.glob(os.path.join(lanes, f".stop_{lane}_*.sh")))
if not tags:
    bad.append(f"no lane.sh start record for lane {lane} in {lanes}")
else:
    tag = tags[-1]
    stamp = tag.split("_", 2)[2]
    if not os.path.exists(os.path.join(lanes, tag + ".DONE")):
        bad.append(f"the newest start {tag} has no DONE marker")
    if any(s.split("_", 2)[2] > stamp for s in stops):
        bad.append(f"a stop of lane {lane} is newer than its newest start {tag}")
    txt = open(os.path.join(lanes, "." + tag + ".sh")).read()
    m = re.search(r"GHOSTSERVE_STEP_HOSTS='([^']*)'", txt)
    t = re.search(r"GHOSTSERVE_TOPOLOGY='([^']*)'", txt)
    hosts = m.group(1).split(",") if m else []
    topo = t.group(1) if t else None
    armed = "_armed" in os.path.basename(topo or "")
    res = {"tag": tag, "hosts": hosts, "topology": topo, "armed": armed,
           "topology_path": topo if not topo or os.path.isabs(topo) else os.path.join(main, topo)}
    if (hosts[:1] or [None])[0] != host:
        bad.append(f"the newest start {tag} runs on {hosts[:1]}, not on {host}")
    if mode == "ours" and not armed:
        bad.append(f"our method needs an armed topology, the lane runs {topo}")
res["bad"] = bad
json.dump(res, open(out, "w"), indent=1)
print("ok" if not bad else "; ".join(bad))
EOF
)
[ "$idchk" = ok ] || no_stop "identity: ${idchk:-the check did not run}"
IJ=$D/identity.json
jget() { "$PY" -c "import json,sys; v=json.load(open(sys.argv[1]))[sys.argv[2]]; print(','.join(v) if isinstance(v, list) else v)" "$1" "$2"; }
ARMED=$(jget "$IJ" armed); TOPO=$(jget "$IJ" topology_path); HOSTS=$(jget "$IJ" hosts)
if [ -n "$H8_CELL" ]; then
  "$PY" - "$HERE" "$H8_CELL" "$MAIN" "$TOPO" "$RANKS" "$MAX_NEW" "$K" "$HEADROOM" "$D/cell.json" "$RANK" <<'EOF' || refuse_draw "the cell or topology differs"
import json, os, sys
sys.path.insert(0, sys.argv[1])
import b4_cell
import b4_ready
c = b4_cell.load(sys.argv[2], sys.argv[3])
assert os.environ['ARM'] == c.get('method', 'B4').lower()
assert c['topology'] == sys.argv[4]
assert ','.join(map(str, c['ranks'])) == sys.argv[5]
assert [c['max_new'], c['at_token'], c['headroom']] == list(map(int, sys.argv[6:9]))
assert c.get('stop_rank', int(sys.argv[10])) == int(sys.argv[10])
json.dump(c, open(sys.argv[9], 'w'), indent=2)
json.dump(b4_ready.window(c), open(os.path.join(os.path.dirname(sys.argv[9]), 'stop_window.json'), 'w'), indent=2)
EOF
fi
say "identity: lane $(jget "$IJ" tag) topology $(jget "$IJ" topology) armed $ARMED hosts $HOSTS"
[ "$MODE" = migrate ] && [ "$ARMED" = True ] && refuse_draw "migrate mode refuses an ARMED A ($TOPO): the baseline runs on the unprotected control"
"$PY" "$HERE/target_resolve.py" --topology "$TOPO" --hosts "$HOSTS" --rank "$RANK" --out "$D/target.json" > /dev/null 2>"$D/target.stderr" \
  || refuse_draw "target: $(cat "$D/target.stderr" 2>/dev/null | cut -c1-300)"
TJ=$D/target.json
THOST=$(jget "$TJ" host); TAG=$(jget "$TJ" cmdline_tag); TINST=$(jget "$TJ" instance)
[ "$(jget "$TJ" ingest_host)" = "$AHOST" ] || refuse_draw "the topology's ingest host $(jget "$TJ" ingest_host) is not the A host $AHOST"
APORT=$("$PY" -c "import sys,urllib.parse; print(urllib.parse.urlsplit(sys.argv[1]).port or '')" "$AURL")
CPORT=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['instances'][0]['port'])" "$TOPO" 2>/dev/null)
[ -n "$APORT" ] && [ "$APORT" = "$CPORT" ] || refuse_draw "the A url port '$APORT' is not the topology's instance port '$CPORT'"
say "target: rank $RANK is $TAG on $THOST (instance $TINST, $(jget "$TJ" nnodes) node(s), tp $(jget "$TJ" tp))"
LOGS=("$LG"/sglang_active_X*.log "$LG"/sglang_spare_SX*.log)
declare -A OFFS; for f in "${LOGS[@]}"; do [ -e "$f" ] && OFFS[$f]=$(wc -l < "$f"); done
BS=(); [ "$MODE" = migrate ] && IFS=, read -r -a BS <<< "$BURL"
# RS has no receiver server yet. Its identity, capacity and flush are checked
# after launch, before any resend is allowed through the client transport.
[ "$ARM" != rs ] || BS=()
mid=$("$PY" -c "import json,sys; sys.path.insert(0, sys.argv[1]); import migrate_client as m; i, bad = m.model_identity(sys.argv[3:]); json.dump(i, open(sys.argv[2], 'w'), indent=1); print('; '.join(bad) or 'ok')" "$HERE" "$D/model_identity.json" "$AURL" "${BS[@]}" 2>&1 | tail -n 1)
[ "$mid" = ok ] || no_stop "model identity: ${mid:-the check did not run}"
say "model identity: A and ${#BS[@]} receiver(s) serve one model ($D/model_identity.json)"
if [ "$MODE" = migrate ]; then
  for b in "${BS[@]}"; do
    if [ "$B_FLUSH" = 1 ]; then
      r=$(http_ok "$b" /flush_cache POST); frc=$?; echo "$b $r" >> "$D/b_flush.txt"
      [ $frc = 0 ] || no_stop "the prefix cache flush of receiver $b did not return http 200: $r"
      say "receiver $b prefix cache flushed: $r"
    fi
  done
  [ "$B_FLUSH" = 1 ] || say "receivers NOT flushed (B_FLUSH=0): the warm cache state is the registered state of this cell"
fi
# (3) the target, resolved before the client starts: pid and /proc start time (field 22) of every pgrep match on the
# target's host (the bracket keeps the remote shell's own command line out of the match, the end anchor keeps
# sglang::scheduler_TP1 from matching sglang::scheduler_TP10)
remote_pids() { timeout 30 "$SSH" -o BatchMode=yes "$THOST" "for p in \$(pgrep -u \$(id -u) -f '[${TAG:0:1}]${TAG:1}( |\$)'); do echo \$p \$(sed 's/.*) //' /proc/\$p/stat | cut -d' ' -f20); done" 2>/dev/null | grep -E '^[0-9]+ [0-9]+$' | sort; }
PIDS=$(remote_pids)
[ -n "$PIDS" ] || no_stop "pgrep found no $TAG on $THOST"
NMEM=$("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1])).get('members') or {}))" "$WM" 2>/dev/null)
W=$D/world_map_target.json
WMCASE=no_members
if [ "$MODE" = migrate ] && [ -d "$(dirname "$WM")" ] && [ -x "$(dirname "$WM")" ] && [ ! -e "$WM" ] && [ ! -L "$WM" ]; then
  NMEM=0; WMCASE=absent
fi
if [ "${NMEM:-x}" = 0 ]; then
  [ "$MODE" = migrate ] || no_stop "the world map $WM has no members: our method needs an armed instance"
  [ "$(echo "$PIDS" | wc -l)" = 1 ] || no_stop "pgrep for $TAG on $THOST found $(echo $PIDS | tr '\n' ' '), exactly one pid is required for the stub map"
  TPID=${PIDS% *}
  WMSRC="an unprotected instance registers no coordinator members"
  [ "$WMCASE" = absent ] && WMSRC="the world map $WM was absent: an unprotected instance sends no heartbeat, so its coordinator writes no map"
  "$PY" -c "import json,sys,time; json.dump({'schema': 'e39_h6_world_map_stub_v1', 'source': 'pgrep on the target host by draw_baseline.sh: ' + sys.argv[7], 'world_map_case': sys.argv[8], 'generated_at': time.time(), 'members': {'stub': {'role': 'active', 'instance': sys.argv[6], 'tp_rank': int(sys.argv[1]), 'pid': int(sys.argv[2]), 'hostname': sys.argv[3], 'cmdline_tag': sys.argv[4]}}}, open(sys.argv[5], 'w'), indent=1)" "$RANK" "$TPID" "$THOST" "$TAG" "$W" "$TINST" "$WMSRC" "$WMCASE" \
    || no_stop "the stub map could not be written"
  say "world map case $WMCASE ($WM): the stub map from pgrep"
  TSRC=stub
elif [ -n "${NMEM:-}" ]; then
  [ "$MODE" = ours ] || refuse_draw "the world map $WM has $NMEM members: an armed (or stale) instance, migrate mode refuses it"
  cp "$WM" "$W" || no_stop "the world map could not be copied"
  TSRC=coordinator
  chk=$("$PY" - "$W" "$RANK" "$TOPO" "$HOSTS" "$HERE" <<'EOF'
import json, sys
sys.path.insert(0, sys.argv[5])
import target_resolve as tr
wm, rank, cfg, hosts = json.load(open(sys.argv[1])), int(sys.argv[2]), json.load(open(sys.argv[3])), sys.argv[4].split(",")
inst, tp, dp, ep, span = tr.layout(cfg)
per = tp // len(span)
want = {r: hosts[span[r // per]["node_index"]] for r in range(tp)}
ms = list((wm.get("members") or {}).values())
short = lambda m: (m.get("hostname") or "").split(".")[0]
act = [m for m in ms if m.get("role") == "active"]
spa = [m for m in ms if m.get("role") == "spare"]
bad = []
if sorted(m.get("tp_rank") for m in act) != list(range(tp)) or any(short(m) != want.get(m.get("tp_rank")) for m in act):
    bad.append(f"active members {[(m.get('tp_rank'), short(m)) for m in act]} do not match the topology {want}")
if sorted(m.get("tp_rank") for m in spa) != list(range(tp)) or any(short(m) in want.values() for m in spa):
    bad.append(f"spare members {[(m.get('tp_rank'), short(m)) for m in spa]} not ranks 0 to {tp - 1} on other hosts")
t = [m for m in act if m.get("tp_rank") == rank]
tag = tr.resolve(cfg, hosts, rank)["cmdline_tag"]
if len(t) != 1 or t[0].get("cmdline_tag") != tag or t[0].get("instance") != inst["name"]:
    bad.append(f"target tp rank {rank}: {[(m.get('cmdline_tag'), m.get('instance'), short(m)) for m in t]}, want {tag}")
print(("ok %d" % t[0]["pid"]) if not bad else "; ".join(bad))
EOF
)
  case "$chk" in ok\ *) TPID=${chk#ok } ;; *) no_stop "the world map does not match: ${chk:-unreadable}" ;; esac
else
  no_stop "the world map $WM is unreadable"
fi
STIME=$(echo "$PIDS" | awk -v p="$TPID" '$1 == p {print $2}')
[ -n "$STIME" ] || no_stop "the target pid $TPID is not among the pids of $TAG on $THOST ($(echo $PIDS | tr '\n' ' ')): a stale map is never a target"
say "target pid $TPID start time $STIME ($TSRC) on $THOST"
probe() { timeout 30 "$SSH" -o BatchMode=yes "$1" "'$PY' - $2 $3" < "$HERE/endpoint_probe.py" 2>/dev/null; }
if [ "$THOST" = "$AHOST" ]; then PA=$(probe "$AHOST" "$APORT" "$TPID"); PT=$PA; else PA=$(probe "$AHOST" "$APORT" 0); PT=$(probe "$THOST" 0 "$TPID"); fi
ebind=$("$PY" "$HERE/endpoint_bind.py" "$PA" "$PT" "$TPID" "$D/endpoint.json" "$([ "$THOST" = "$AHOST" ] && echo 1 || echo 0)")
[ "$ebind" = ok ] || refuse_draw "endpoint: ${ebind:-the check did not run}"
printf 'pid=%s\nstarttime=%s\ntag=%s\npy=%s\n' "$TPID" "$STIME" "$TAG" "$PY" > "$D/kill_guard.expect" || no_stop "the guard expectation could not be written"
SUM=$(cat "$W" "$D/kill_guard.expect" | sha256sum | cut -d' ' -f1)
vis=0; T_END=$(( $(date +%s) + VIS_S ))
while [ "$(date +%s)" -lt "$T_END" ]; do
  [ "$(timeout 30 "$SSH" -o BatchMode=yes "$THOST" "cat '$W' '$D/kill_guard.expect' | sha256sum" 2>/dev/null | cut -d' ' -f1)" = "$SUM" ] && { vis=1; break; }
  sleep 5
done
[ $vis = 1 ] || no_stop "the target map and the guard expectation were not visible with sha256 $SUM on $THOST within $VIS_S s"
# (4) the client and the readiness window
CARGS=(--url "$AURL" --ranks "$RANKS" --max-new "$MAX_NEW" --stall-s "$STALL_S" --out "$D")
[ -n "$H8_CELL" ] && CARGS+=(--h8-cell "$H8_CELL")
[ "$MODE" = migrate ] && CARGS+=(--migrate-url "$BURL" --b-select "$B_SELECT" --kv-block "$KV_BLOCK")
[ -n "$B_LOAD_RANKS" ] && CARGS+=(--b-load-ranks "$B_LOAD_RANKS")
[ -n "$B_PREWARM_ON" ] && CARGS+=(--b-prewarm-on "$B_PREWARM_ON")
[ -n "$B_LOAD_PROMPT_REPEAT" ] && CARGS+=(--b-load-prompt-repeat "$B_LOAD_PROMPT_REPEAT")
[ -n "$PROMPTS" ] && CARGS+=(--prompts-file "$PROMPTS")
[ "$PROMPT_REPEAT" != 0 ] && CARGS+=(--prompt-repeat "$PROMPT_REPEAT")
say "mode $MODE arm $ARM: A $AURL (lane $L, host $AHOST) receivers $BURL ranks=$RANKS b_load=$B_LOAD_RANKS max_new=$MAX_NEW stall_s=$STALL_S stop rank $RANK at $K to $((MAX_NEW - HEADROOM)) tokens"
# Recheck before the client can decode through its window. kill_guard and the
# pidfd check still validate this exact serving process on the victim at the stop.
[ "$(remote_pids)" = "$PIDS" ] || no_stop "the pids or start times of $TAG on $THOST changed since the target was resolved"
"$PY" "$HERE/migrate_client.py" "${CARGS[@]}" > "$D/client.stdout" 2>&1 &
SPID=$!
trap 'cut_client interrupted; [ -e "$D/target_stop.json" ] || record_no_stop "the driver was interrupted before the stop" 0; touch "$D/draw.DONE"; exit 130' INT TERM
if [ "$ARM" = rs ]
then
  rs_interrupted() {
    cut_client interrupted
    if [ -s "$D/target_stop.json" ] && [ -s "$D/streams.json" ]
    then
      "$PY" "$HERE/baseline_summary.py" --streams "$D/streams.json" --stop "$D/target_stop.json" \
        --at-token "$K" --arm rs --headroom "$HEADROOM" --expect-starttime "$STIME" \
        --target-source "$TSRC" --out "$D/summary.json" > "$D/summary.stdout" 2>&1
    else
      record_no_stop "the RS driver was interrupted before a flushed stop ledger" 0
    fi
    touch "$D/draw.DONE"
    exit 130
  }
  trap rs_interrupted INT TERM
fi

NS=$(echo "$RANKS" | tr ',' '\n' | wc -l)
NB=$("$PY" -c "import sys; l, n = sys.argv[1], int(sys.argv[2]); print(sum(len([x for x in p.split(',') if x]) for p in l.split(';')) if ';' in l else len([x for x in l.split(',') if x]) * n)" "$B_LOAD_RANKS" "$(echo "$BURL" | tr ',' '\n' | grep -vc '^-$')")
# (5) one resident local watcher validates and saves the same snapshot. No SSH,
# log append, second progress read or one second poll can consume the ready window.
RARGS=(--progress "$D/progress.json" --snapshot "$D/progress_at_stop.json"
       --at-token "$K" --upper "$((MAX_NEW - HEADROOM))" --streams "$NS"
       --receiver-streams "$NB" --client-pid "$SPID" --timeout "$READY_S")
[ -n "$H8_CELL" ] && RARGS+=(--window "$D/stop_window.json" --cell "$D/cell.json")
# wait is interruptible, so the existing INT/TERM trap can still cut the client.
"$PY" "$HERE/b4_ready.py" "${RARGS[@]}" > "$D/readiness.stdout" 2>&1 &
READY_PID=$!
wait "$READY_PID"
rr=$?
if [ "$rr" != 0 ]; then
  if [ "$ARM" = rs ] && [ -f "$D/rs_client_refused.json" ]; then
    client_end=$(( $(date +%s) + 30 ))
    while kill -0 "$SPID" 2>/dev/null && [ "$(date +%s)" -lt "$client_end" ]; do sleep 1; done
    kill -0 "$SPID" 2>/dev/null && no_stop "refused client did not exit"
    wait "$SPID"; client_rc=$?
    SPID=
    reason=$(timeout 30 "$PY" "$HERE/rs_allocation.py" refusal "$D")
    reason_rc=$?
    [ "$client_rc" = 2 ] && [ "$reason_rc" = 0 ] || no_stop "client refusal lacks a clean zero-admission exit"
    refuse_draw "$reason"
  fi
  no_stop "readiness rc=$rr: $(cat "$D/readiness.stdout")"
fi
kill -0 "$SPID" 2>/dev/null || no_stop "client.alive: the client exited after readiness"
timeout 120 "$PY" "$MAIN/harness/lib/kill_stamp.py" --world-map "$W" --instance "$TINST" --tp-rank "$RANK" \
  --remote-python "$HERE/kill_guard.sh" --expect-starttime "$STIME" \
  --out "$D/target_stop.json" > "$D/target_stop.stdout" 2>&1
KRC=$?
say "progress before the stop: $(cat "$D/progress_at_stop.json")"
say "stop helper rc=$KRC ($(tail -n 1 "$D/target_stop.stdout" | cut -c1-300))"
[ "$KRC" = 3 ] && no_stop "the stop helper refused or did not deliver the stop (rc 3), no fault was injected"
# (7) the client, the outcome marks, the summary
T_END=$(( $(date +%s) + CLIENT_WAIT_S ))
while kill -0 $SPID 2>/dev/null && [ "$(date +%s)" -lt "$T_END" ]; do sleep 1; done
kill -0 $SPID 2>/dev/null && say "the client is still open at its $CLIENT_WAIT_S s bound"
cut_client "after the stop"
OFFJ=$(for f in "${!OFFS[@]}"; do printf '%s\t%s\n' "$f" "${OFFS[$f]}"; done)
"$PY" - "$D/outcome.json" "$RANK" "$OFFJ" "${LOGS[@]}" <<'EOF' || say "the outcome count failed"
import json, os, re, sys
offs = {l.split("\t")[0]: int(l.split("\t")[1]) for l in sys.argv[3].splitlines() if "\t" in l}
pat = {"resume": re.compile(r"E39_RESUME\] role="), "park": re.compile(r"E37_PARK\] engine parked")}
out = {"schema": "e39_h6_baseline_outcome_v1", "rank": int(sys.argv[2]), "files": {},
       "note": "lane logs on NFS can lag about a minute: a count of 0 right after the draw is not a failure by itself"}
for f in sys.argv[4:]:
    if not os.path.exists(f):
        continue
    lines = open(f, errors="replace").read().splitlines()[offs.get(f, 0):]
    out["files"][f] = {k: sum(1 for x in lines if p.search(x)) for k, p in pat.items()}
out["resume_marks"] = sum(v["resume"] for v in out["files"].values())
out["park_marks"] = sum(v["park"] for v in out["files"].values())
json.dump(out, open(sys.argv[1], "w"), indent=1)
EOF
SARGS=(--streams "$D/streams.json" --stop "$D/target_stop.json" --at-token "$K" --arm "$ARM" --headroom "$HEADROOM"
       --expect-starttime "$STIME" --target-source "$TSRC" --out "$D/summary.json")
[ -s "$D/outcome.json" ] && SARGS+=(--outcome "$D/outcome.json")
"$PY" "$HERE/baseline_summary.py" "${SARGS[@]}" > "$D/summary.stdout" 2>&1
SRC=$?
say "summary rc=$SRC: $(cut -c1-600 "$D/summary.stdout")"
touch "$D/draw.DONE"
[ "$SRC" = 0 ] || exit 22
exit 0
