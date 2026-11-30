#!/bin/bash
# ARM (GH200): SINGLE-STEP multi-model launcher - controller half.
# Runs on the LOGIN node (outside any allocation) against a target job:
#   GHOSTSERVE_WORK_JOBID=<jobid> bash harness/start/ghostserve_start_singlestep.sh
# The spanning srun runs in a detached tmux on the HOME socket (no-hang machine).
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
cd "$PROJECT_DIR"
# Hoist the CLI-passed job id BEFORE .env (whose placeholder export would
# clobber it).
_CLI_JOBID="${GHOSTSERVE_WORK_JOBID:-}"
[[ -f harness/site.env ]] && source harness/site.env || true

PY="${GHOSTSERVE_PY:-$MENDSET_PY}"
[[ -x "$PY" ]] || PY="$(command -v python)"

WORK_JOBID="${_CLI_JOBID:-${GHOSTSERVE_WORK_JOBID:-${SLURM_JOB_ID:-}}}"
[[ -n "$WORK_JOBID" ]] || { echo "ERROR: set GHOSTSERVE_WORK_JOBID (target allocation)"; exit 1; }
JOB_STATE="$(timeout 60 squeue -j "$WORK_JOBID" -h -o '%T' 2>/dev/null || true)"
[[ -n "$JOB_STATE" ]] || { sleep 10; JOB_STATE="$(timeout 60 squeue -j "$WORK_JOBID" -h -o '%T' 2>/dev/null || true)"; }
[[ "$JOB_STATE" == "RUNNING" ]] || { echo "ERROR: job $WORK_JOBID not RUNNING (state: ${JOB_STATE:-gone})"; exit 1; }
JOB_NET="$(timeout 60 scontrol show job "$WORK_JOBID" | grep -o 'Network=[^ ]*' || true)"
if [[ "$JOB_NET" == *"job_vni"* ]]; then
  echo "ERROR: job $WORK_JOBID requested job_vni — such allocations cannot create steps on this system"; exit 1
fi

# --- topology (identical source to the multi-step launcher) ---
TOPO_SHELL=$("$PY" -m ghostserve.topo --emit-shell) || { echo "ERROR: topology config required for single-step launch"; exit 1; }
eval "$TOPO_SHELL"
[[ -n "${TOPO_INSTANCES:-}" ]] || { echo "ERROR: topology eval yielded no instances"; exit 1; }
TOPO_SPARES="${TOPO_SPARES:-}"
TP="${TOPO_TP:-4}"
NEED="${TOPO_NODE_COUNT:-3}"

JOB_NODELIST="$(squeue -j "$WORK_JOBID" -h -o '%N')"
mapfile -t NODES < <(scontrol show hostname "$JOB_NODELIST")
[[ "${#NODES[@]}" -ge "$NEED" ]] || { echo "ERROR: topology needs $NEED nodes, job has ${#NODES[@]} (${NODES[*]})"; exit 1; }
# optional explicit step-host selection - lets a launch
# target specific job nodes (e.g. the two nodes a live serve does NOT occupy)
# instead of the positional first-NEED hosts. Comma-separated, must be job
# members, count must equal NEED. Absent = unchanged positional behavior.
if [[ -n "${GHOSTSERVE_STEP_HOSTS:-}" ]]; then
  IFS=',' read -ra STEP_NODES <<< "$GHOSTSERVE_STEP_HOSTS"
  [[ "${#STEP_NODES[@]}" -eq "$NEED" ]] || { echo "ERROR: GHOSTSERVE_STEP_HOSTS has ${#STEP_NODES[@]} hosts, topology needs $NEED"; exit 1; }
  for h in "${STEP_NODES[@]}"; do
    [[ " ${NODES[*]} " == *" $h "* ]] || { echo "ERROR: GHOSTSERVE_STEP_HOSTS host $h not in job $WORK_JOBID (${NODES[*]})"; exit 1; }
  done
  echo "[sstep] GHOSTSERVE_STEP_HOSTS override: ${STEP_NODES[*]}"
else
  STEP_NODES=("${NODES[@]:0:$NEED}")
fi
STEP_NODELIST="$(IFS=,; echo "${STEP_NODES[*]}")"

# resolve each SPANNING entry's head-node hsn0 address
# (the --dist-init-addr host; the proven c2 form used the head's hsn0 IP with
# GLOO_SOCKET_IFNAME/NCCL_SOCKET_IFNAME=hsn0). Bounded srun probe per span
# head; a failure fails the launch here rather than as a rendezvous hang.
SPAN_ADDR_LINES=""
for n in $TOPO_INSTANCES $TOPO_SPARES; do
  for kind in INST SPARE; do
    _sv="${kind}_${n}_SPAN_NODE_INDEXES"
    [[ -n "${!_sv:-}" ]] || continue
    _head_idx="${!_sv%% *}"
    _head_host="${STEP_NODES[$_head_idx]}"
    # prefer ssh (creates NO Slurm step). A long armed session
    # can exhaust the JOB's cumulative step budget (MaxStepCount 40000) - 
    # srun-based probe/poll loops burn thousands per hour and then EVERY
    # srun on that job fails for its remaining life, including the launch's
    # own spanning step. srun is kept as the fallback.
    _addr="$(timeout 60 ssh -o BatchMode=yes -o StrictHostKeyChecking=no \
              "$_head_host" "ip -4 -o addr show ${MENDSET_NET_IF:-hsn0}" 2>/dev/null \
              | awk '{print $4}' | cut -d/ -f1 | head -1)"
    [[ -n "$_addr" ]] || _addr="$(timeout 90 srun --jobid="$WORK_JOBID" --overlap -w "$_head_host" -N1 -n1 \
              --overcommit --cpus-per-task=2 bash -c "ip -4 -o addr show ${MENDSET_NET_IF:-hsn0}" 2>/dev/null \
              | awk '{print $4}' | cut -d/ -f1 | head -1)"
    [[ -n "$_addr" ]] || { echo "ERROR: could not resolve hsn0 address of span head $_head_host for entry $n"; exit 1; }
    echo "[sstep] span entry $kind $n: head $_head_host hsn0=$_addr"
    # KIND-prefixed so an instance and a spare sharing a
    # name can never cross-wire dist-init head addresses.
    SPAN_ADDR_LINES+="export GHOSTSERVE_SPAN_ADDR_${kind}_${n}='$_addr'"$'\n'
  done
done

CP_HOST="${GHOSTSERVE_CP_HOST:-${STEP_NODES[0]}}"
CP_PORT="${GHOSTSERVE_CP_PORT:-${TOPO_CP_PORT:-29800}}"
CP_WORLD="${TOPO_CP_WORLD:-16}"
export GHOSTSERVE_LAUNCH_ID="$(date +%s)$$"

inst_attr() { local v="INST_${1}_${2}"; echo "${!v}"; }
spare_attr() { local v="SPARE_${1}_${2}"; echo "${!v}"; }

echo "============================================================"
echo "SINGLE-STEP multi-model launch (job $WORK_JOBID, $NEED nodes, tp=$TP)"
echo "  step nodes: $STEP_NODELIST (topology node_index = position)"
echo "  CP TCPStore: $CP_HOST:$CP_PORT (world $CP_WORLD)  launch_id $GHOSTSERVE_LAUNCH_ID"
echo "  armed: HB_AUTOTRIGGER=${GHOSTSERVE_HB_AUTOTRIGGER:-0}  MULTIFAULT=${GHOSTSERVE_MULTIFAULT:-0}"
echo "============================================================"
mkdir -p logs logs/E28_multimodel

# --- interface contracts (same consumers as the multi-step launcher) ---
shard_bytes_for() {
  case "$1" in
    *70B*) echo 35300000000 ;;
    *32B*) echo 16380000000 ;;
    *14B*) echo 7350000000 ;;
    *8B*)  echo 4000000000 ;;
    *7B*)  echo 3820000000 ;;
    *)     echo 4300000000 ;;
  esac
}
write_backends_json() {
  local out="logs/E30_backends.json" first n s idx port model short
  local tn="${TOPO_NAME:-}"
  [[ -n "$tn" ]] || tn="$(basename "${GHOSTSERVE_TOPOLOGY:-config/ghostserve_topology.json}" .json)"
  {
    printf '{\n'
    printf '  "topology_name": "%s",\n' "$tn"
    printf '  "tp": %s,\n' "$TP"
    printf '  "gpus_per_node": %s,\n' "${TOPO_GPUS_PER_NODE:-$TP}"
    printf '  "instances": [\n'
    first=1
    for n in $TOPO_INSTANCES; do
      idx="$(inst_attr "$n" NODE_INDEX)"; port="$(inst_attr "$n" PORT)"; model="$(inst_attr "$n" MODEL)"
      short="${model##*/}"; short="${short%-Instruct}"
      [[ $first -eq 1 ]] || printf ',\n'
      first=0
      printf '    {"name": "%s", "model": "%s", "model_short": "%s", "url": "http://%s:%s", "node_rank": %s, "port": %s, "cp_base": %s}' \
        "$n" "$model" "$short" "${STEP_NODES[$idx]}" "$port" "$idx" "$port" "$(inst_attr "$n" CP_BASE)"
    done
    printf '\n  ],\n'
    printf '  "spares": [\n'
    first=1
    for s in $TOPO_SPARES; do
      idx="$(spare_attr "$s" NODE_INDEX)"
      [[ $first -eq 1 ]] || printf ',\n'
      first=0
      printf '    {"name": "%s", "serves": "%s", "node_rank": %s, "port": %s, "cp_base": %s}' \
        "$s" "$(spare_attr "$s" SERVES)" "$idx" "$(spare_attr "$s" PORT)" "$(spare_attr "$s" CP_BASE)"
    done
    printf '\n  ],\n'
    local pool="" seen
    for s in $TOPO_SPARES; do
      idx="$(spare_attr "$s" NODE_INDEX)"; seen=0
      for n in $TOPO_INSTANCES; do [[ "$(inst_attr "$n" NODE_INDEX)" == "$idx" ]] && seen=1; done
      [[ $seen -eq 0 && " $pool " != *" $idx "* ]] && pool="$pool $idx"
    done
    printf '  "pool_node_ranks": [%s]\n' "$(echo $pool | tr ' ' ',')"
    printf '}\n'
  } > "$out"
  echo "[sstep] wrote $out"
}
write_shard_bytes_json() {
  local out="logs/E30_shard_bytes.json" first=1 n s
  {
    printf '{'
    for n in $TOPO_INSTANCES; do
      [[ $first -eq 1 ]] || printf ', '
      first=0
      printf '"%s": %s' "$n" "$(shard_bytes_for "$(inst_attr "$n" MODEL)")"
    done
    for s in $TOPO_SPARES; do
      printf ', "%s": %s' "$s" "$(shard_bytes_for "$(inst_attr "$(spare_attr "$s" SERVES)" MODEL)")"
    done
    printf '}\n'
  } > "$out"
}
write_backends_json
write_shard_bytes_json

# --- computed-env handoff to the in-step node dispatchers (no reliance on env propagation) ---
# Serializes the computed values PLUS every launch-relevant env var present in
# the controller's environment (sweep_runner cells set e.g.
# GHOSTSERVE_PARITY_MAX_CHUNKS / _PARITY_SHM_MB / _CAPTURE_REF_RANK_<NAME> /
# _MULTIREQ_RESUME inline on the launcher command - they must reach the step).
ENVF="logs/singlestep_env.sh"
{
  echo "export GHOSTSERVE_LAUNCH_ID='$GHOSTSERVE_LAUNCH_ID'"
  echo "export GHOSTSERVE_CP_HOST='$CP_HOST'"
  echo "export GHOSTSERVE_CP_PORT='$CP_PORT'"
  echo "export GHOSTSERVE_CP_WORLD='$CP_WORLD'"
  echo "export GHOSTSERVE_STEP_NODES='${STEP_NODES[*]}'"
  # span head addresses (resolved above; empty for span-free topologies)
  [[ -n "$SPAN_ADDR_LINES" ]] && printf '%s' "$SPAN_ADDR_LINES"
  # whitelist sweep: every GHOSTSERVE_*/launch-relevant var in the controller env
  # (null-delimited so multi-line values serialize intact; values
  # single-quote-escaped; the computed exports above win by source order since
  # later exports override, so re-emit them last below).
  # NOTE: the x86 legacy overrides MODEL_PATH_X/Y and GHOSTSERVE_{SGLANG,Y,SX,SY}_PORT
  # are swept through for env completeness but the single-step path is
  # topology-authoritative and does not honor them (documented drop).
  while IFS= read -r -d '' kv; do
    k="${kv%%=*}"; v="${kv#*=}"
    [[ "$k" =~ ^(GHOSTSERVE_|MODEL_PATH_|MEM_FRACTION_STATIC$|MEM_FRACTION_SPARE$|ATTENTION_BACKEND$|NCCL_DEBUG$|NCCL_DEBUG_SUBSYS$|NCCL_PROTO$|NCCL_ALGO$|FI_PROVIDER$) ]] || continue
    [[ "$k" =~ ^(GHOSTSERVE_LAUNCH_ID|GHOSTSERVE_CP_HOST|GHOSTSERVE_CP_PORT|GHOSTSERVE_CP_WORLD|GHOSTSERVE_STEP_NODES|GHOSTSERVE_WORK_JOBID|GHOSTSERVE_SINGLESTEP)$ ]] && continue
    printf "export %s='%s'\n" "$k" "${v//\'/\'\\\'\'}"
  done < <(env -0)
  echo "export GHOSTSERVE_TOPOLOGY='${GHOSTSERVE_TOPOLOGY:-}'"
  echo "export GHOSTSERVE_WATCHDOG_INTERVAL='${GHOSTSERVE_WATCHDOG_INTERVAL:-0}'"
  # declare mode to the step (the coordinator,
  # launched inside the step, inherits this) when the topology's launch_cmd
  # sets it. This makes the coordinator's promoted-spare exclusion default-OFF
  # yet reliably ENABLED for topologies. Emitted only when declared.
  _E37_TOPO_EMIT="${GHOSTSERVE_TOPOLOGY:-config/ghostserve_topology.json}"
  if [[ -f "$_E37_TOPO_EMIT" ]] && grep -q 'GHOSTSERVE_E37=1' "$_E37_TOPO_EMIT" 2>/dev/null; then
    echo "export GHOSTSERVE_E37='1'"
  fi
} > "$ENVF"

rm -f logs/E28_multimodel/world_map.json 2>/dev/null || true
_PREV=()
for _f in logs/singlestep_node_*.log logs/singlestep_node_remap.log logs/coordinator.log logs/sglang_active_*.log logs/sglang_spare_*.log; do
  [[ -f "$_f" ]] && _PREV+=("$_f")
done
if [[ ${#_PREV[@]} -gt 0 ]]; then
  _ARCH="logs/singlestep_archive/$(date +%s)"
  mkdir -p "$_ARCH"
  # retain the previous launch's serialized env AND
  # its component logs so every round's exact posture (NCCL_PROTO,
  # instruments, topology) and every recovery outcome stay auditable from
  # artifacts, not just from the session transcript (a foreign false-verdict
  # reform's logs were unrecoverable once). The unconditional rm below still
  # guarantees the readiness crash-grep never reads a stale file.
  cp -f logs/singlestep_env.sh "$_ARCH"/ 2>/dev/null || true
  # copy then remove, never mv. A compute node's NFS client can keep a cached handle of the old path, a
  # moved inode stays valid, and the new step wrote its log into the archive. A removed inode is stale, so the open
  # looks the name up again. mv stays as the fallback when the copy fails, so a log is never lost.
  for _f in "${_PREV[@]}"; do
    { cp -p "$_f" "$_ARCH"/ && rm -f "$_f"; } 2>/dev/null || mv -f "$_f" "$_ARCH"/ 2>/dev/null || true
  done
fi
rm -f logs/singlestep_node_*.log logs/singlestep_node_remap.log 2>/dev/null || true
# Delete stale component logs so the readiness crash-grep cannot read a
# PREVIOUS run's crash lines before the new processes truncate the files
# (the sweep_runner stale-read race, hit live on this launcher's first run).
rm -f logs/coordinator.log logs/sglang_active_*.log logs/sglang_spare_*.log 2>/dev/null || true

# --- stale-step preflight: a prior gstopo step must be gone first ---
# GHOSTSERVE_STEP_NAME names this lane's step so two lanes on DISJOINT nodes of one job (each driven from its
# own checkout directory, tmux socket and GHOSTSERVE_STEP_HOSTS) never cancel each other. Unset = gstopo, unchanged.
STEP_NAME="${GHOSTSERVE_STEP_NAME:-gstopo}"
for sid in $(squeue -s -j "$WORK_JOBID" -h -o '%i %j' 2>/dev/null | awk -v n="$STEP_NAME" '$2==n {print $1}'); do
  echo "[sstep] cancelling stale $STEP_NAME step $sid"
  scancel "$sid" 2>/dev/null || true
done
sleep 2

# --- the ONE spanning step, detached (HOME tmux socket) ---
# The controller may run inside ANOTHER job's salloc shell (e.g. the broken
# job_vni session host), whose SLURM_* exports srun would read as implicit
# options (SLURM_NETWORK especially). Sanitize before srun; every option we
# need is passed explicitly.
SLURM_UNSET='unset $(env | grep -o "^SLURM_[A-Z_]*" | tr "\n" " ") 2>/dev/null'
# the spanning step's CPU budget is parameterized - 
# heartbeat starvation was observed in an 8-core cgroup under load. Default 8
# = byte-identical behavior; the effective value is echoed into the step log
# so the granted budget is recorded per launch.
STEP_CPUS="${GHOSTSERVE_STEP_CPUS:-8}"
STEP_LOG="$PROJECT_DIR/logs/singlestep_step_${GHOSTSERVE_LAUNCH_ID}.log"
STEP_PIDF="logs/singlestep_step.pid"
if [[ -f "$STEP_PIDF" ]] && kill -0 "$(cat "$STEP_PIDF")" 2>/dev/null; then kill -TERM -- "-$(cat "$STEP_PIDF")" 2>/dev/null || true; fi
setsid bash -c "$SLURM_UNSET; echo '[sstep] spanning step --cpus-per-task=$STEP_CPUS (GHOSTSERVE_STEP_CPUS, default 8)' > '$STEP_LOG'; \
   srun --jobid=$WORK_JOBID -J $STEP_NAME --overlap -N$NEED --ntasks-per-node=1 -w '$STEP_NODELIST' \
       --gpus-per-node=${TOPO_GPUS_PER_NODE:-4} --gpu-bind=none --cpus-per-task=$STEP_CPUS --overcommit \
       bash '$PROJECT_DIR/harness/start/_singlestep_node_main.sh' >> '$STEP_LOG' 2>&1" < /dev/null > /dev/null 2>&1 &
echo $! > "$STEP_PIDF"
echo "[sstep] spanning step launched in the background (pid $(cat "$STEP_PIDF"), cpus-per-task=$STEP_CPUS)"

# --- readiness (bounded polls from the login node; logs are on shared FS) ---
# an active that died ends the start at once, never after the readiness bound. Evidence is a
# fast-death watcher DEATH REPORT (GHOSTSERVE_FAST_DEATH=1) of THIS launch (its "watcher up" line names the launch id,
# the node truncates the log at each spawn) for a cp rank of an active (cp = cp_base + tp rank,
# managers/dsv4_failover.py). No watcher log of this launch = no evidence, the old waits apply.
ACTIVE_CP_RE=""
for n in $TOPO_INSTANCES; do
  _b="$(inst_attr "$n" CP_BASE)"; [[ "$_b" =~ ^[0-9]+$ ]] || continue
  for ((_r = _b; _r < _b + TP; _r++)); do ACTIVE_CP_RE+="${ACTIVE_CP_RE:+|}$_r"; done
done
active_dead() {
  local f
  [[ -n "$ACTIVE_CP_RE" ]] || return 1
  for f in logs/node_watcher_*.log; do
    [[ "$(grep -m 1 '\[fast_death\] watcher up' "$f" 2>/dev/null)" == *" launch_id=$GHOSTSERVE_LAUNCH_ID "* ]] || continue
    grep -qE "DEATH REPORT cp=($ACTIVE_CP_RE) " "$f" && { echo "[sstep] ACTIVE DIED ($f):"; grep -m 8 'DEATH REPORT' "$f"; return 0; }
  done
  return 1
}
wait_log() {  # $1=log $2=label $3=timeout $4=mode(active|spare)
  local log="$1" label="$2" tmo="${3:-700}" mode="$4" i
  # a SPANNING entry writes one log per node piece
  # (head keeps the canonical name; pieces get _piece<k>). Readiness for a
  # spanning spare = the SUM of PARKED lines across all its piece logs >= TP;
  # crash lines in ANY piece log fail the launch. Span-free entries have no
  # piece files, so the globs contribute nothing and behavior is unchanged.
  local pglob="${log%.log}_piece*.log"
  for i in $(seq 1 "$tmo"); do
    if [[ "$mode" == "active" ]]; then
      grep -qiE "fired up and ready to roll" "$log" 2>/dev/null && { echo "[sstep] $label ready."; return 0; }
    else
      [[ "$(cat "$log" $pglob 2>/dev/null | grep -c 'PARKED, awaiting reform directive')" -ge "$TP" ]] && { echo "[sstep] $label parked ($TP ranks)."; return 0; }
    fi
    grep -qiE "CUDA out of memory|NCCL error|Traceback \(most recent|Disk quota exceeded|srun: error|CANCELLED|E37_HYGIENE_FAIL|scheduler died during initialization|Scheduler hit an exception" "$log" $pglob 2>/dev/null && { echo "[sstep] $label CRASH:"; tail -25 "$log" 2>/dev/null; for f in $pglob; do [[ -f "$f" ]] && { echo "[sstep] --- $f:"; tail -15 "$f"; }; done; return 1; }
    grep -qE "Error configuring interconnect|srun: error|Unable to create step|Job step creation temporarily disabled" "logs/singlestep_step_${GHOSTSERVE_LAUNCH_ID}.log" 2>/dev/null && { echo "[sstep] STEP FAILED:"; tail -5 "logs/singlestep_step_${GHOSTSERVE_LAUNCH_ID}.log"; return 1; }
    active_dead && return 1
    # job-liveness probe: a dead/cancelled job should fail fast.
    # Require TWO consecutive non-RUNNING reads - a single transient
    # squeue hiccup false-failed a healthy bring-up on the first live run.
    if [[ $((i % 30)) -eq 0 ]]; then
      echo "[sstep]   $label ...${i}s"
      if [[ "$(squeue -j "$WORK_JOBID" -h -o '%T' 2>/dev/null)" != "RUNNING" ]]; then
        sleep 3
        [[ "$(squeue -j "$WORK_JOBID" -h -o '%T' 2>/dev/null)" == "RUNNING" ]] || { echo "[sstep] job $WORK_JOBID no longer RUNNING (2 consecutive reads)"; return 1; }
      fi
    fi
    sleep 1
  done
  echo "[sstep] $label not ready in ${tmo}s"; tail -30 "$log" 2>/dev/null; return 1
}

# optional per-instance readiness_timeout_s from the topology (V4
# checkpoint load + JIT storm outlast the default ceiling); absent = the
# current default.
# the first failed wait ends the start. A spare held for a dead active never parks, and waiting
# its bound idled both lane nodes 20 to 60 minutes per failed start.
for n in $TOPO_INSTANCES; do
  _v="INST_${n}_READINESS_TIMEOUT_S"
  wait_log "logs/sglang_active_${n}.log" "active $n" "${!_v:-${GHOSTSERVE_READY_CEIL_S:-700}}" active || { echo "[sstep] bring-up FAILED"; exit 1; }
done
for s in $TOPO_SPARES; do
  _v="SPARE_${s}_READINESS_TIMEOUT_S"
  wait_log "logs/sglang_spare_${s}.log" "spare $s" "${!_v:-${GHOSTSERVE_READY_CEIL_S:-700}}" spare || { echo "[sstep] bring-up FAILED"; exit 1; }
done

# the SEMANTIC warmup latch. Only after EVERY
# instance reached readiness (ready line = the engine completed its warmup
# generation) does the controller publish `warmup_done` to the control-plane
# store; the coordinator's steady (lower) debounce tier additionally requires
# this key, so a timer alone can never lower the debounce mid-warmup.
# Published only when the steady tier is opted in.
if [[ -n "${GHOSTSERVE_HB_DEBOUNCE_STEADY_S:-}" ]]; then
  "$PY" - <<PYEOF && echo "[sstep] warmup_done published (semantic latch)" || echo "[sstep] WARNING: warmup_done publish failed (steady debounce tier will never engage — safe direction)"
import sys
sys.path.insert(0, "$PROJECT_DIR")
from ghostserve.control_plane import connect_store
s = connect_store("$CP_HOST", int("$CP_PORT"), is_master=False)
s.set("warmup_done", "1")
PYEOF
fi

echo "[sstep] all instances up; coordinator world map:"
sleep 3
tail -20 logs/coordinator.log 2>/dev/null || true
for n in $TOPO_INSTANCES; do
  idx="$(inst_attr "$n" NODE_INDEX)"
  echo "  $n http://${STEP_NODES[$idx]}:$(inst_attr "$n" PORT)"
done
echo "[sstep] single-step bring-up complete."
