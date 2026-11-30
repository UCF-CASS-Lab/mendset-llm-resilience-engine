#!/bin/bash
# ARM (GH200): SINGLE-STEP launcher - per-node dispatcher.
# Runs as ONE task per node INSIDE the spanning srun step (see
# ghostserve_start_singlestep.sh). Launches this node's share of the topology
# (coordinator on node 0, actives, spares sequential-with-park-wait) as
# background children that inherit the step's Slingshot VNI, then parks
# forever so the step stays alive. Killing servers (the fault drills) never
# ends the step; scancel of the step tears everything down.
set -uo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_DIR"
[[ -f harness/site.env ]] && source harness/site.env || true
source logs/singlestep_env.sh   # controller-computed: LAUNCH_ID, CP_*, gates

NODEID="${SLURM_NODEID:?not inside an srun step}"
# Verify the SLURM_NODEID <-> topology node_index mapping against the
# controller-serialized node list; derive from hostname on mismatch.
read -ra _STEP_NODES <<< "${GHOSTSERVE_STEP_NODES:-}"
_HN="$(hostname -s)"
if [[ ${#_STEP_NODES[@]} -gt 0 && "${_STEP_NODES[$NODEID]:-}" != "$_HN" ]]; then
  _FOUND=0
  for _i in "${!_STEP_NODES[@]}"; do
    [[ "${_STEP_NODES[$_i]}" == "$_HN" ]] && { echo "[nodefix] SLURM_NODEID=$NODEID but $_HN is index $_i in '$GHOSTSERVE_STEP_NODES'; using $_i" >> "logs/singlestep_node_remap.log"; NODEID="$_i"; _FOUND=1; break; }
  done
  [[ $_FOUND -eq 0 ]] && echo "[nodefix] WARNING: $_HN not in '$GHOSTSERVE_STEP_NODES' at all; proceeding with SLURM_NODEID=$NODEID" >> "logs/singlestep_node_remap.log"
fi
LOGP="logs/singlestep_node_${NODEID}.log"
exec > "$LOGP" 2>&1
echo "[node$NODEID] $_HN start $(date '+%F %T') SLINGSHOT_VNIS=${SLINGSHOT_VNIS:-unset} step=${SLURM_STEP_ID:-?} expected=${_STEP_NODES[$NODEID]:-unknown}"

# --- env (matches the multi-step launcher's COMMON_ENV semantics) ---
WHEEL_LIB="${GHOSTSERVE_WHEEL_LIB:-}"
source /etc/profile.d/modules.sh 2>/dev/null || true
[[ -n "${MENDSET_MODULES:-}" ]] && module load ${MENDSET_MODULES} 2>/dev/null || true
PY="${GHOSTSERVE_PY:-$MENDSET_PY}"
export PATH="$(dirname "$PY"):$PATH"          # ninja etc. for flashinfer JIT
export LD_LIBRARY_PATH="${WHEEL_LIB:+$WHEEL_LIB:}${LD_LIBRARY_PATH:-}"
export FI_PROVIDER="${FI_PROVIDER:-${MENDSET_FI_PROVIDER:-cxi}}"
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$MENDSET_RUNS/hf_home}"
export GHOSTSERVE_PARITY_BACKEND="${GHOSTSERVE_PARITY_BACKEND:-shm}"
export GHOSTSERVE_PARITY_SHM_MB="${GHOSTSERVE_PARITY_SHM_MB:-1024}"
export GHOSTSERVE_XNODE=1
export GHOSTSERVE_MULTIMODEL=1
MULTIFAULT="${GHOSTSERVE_MULTIFAULT:-0}"
HB_AUTOTRIGGER="${GHOSTSERVE_HB_AUTOTRIGGER:-0}"
NO_REAP="${GHOSTSERVE_NO_REAP:-0}"
ACTIVE_NO_CG="${GHOSTSERVE_ACTIVE_NO_CUDA_GRAPH:-0}"
WD_AUTO_CORRECT="${GHOSTSERVE_WATCHDOG_AUTO_CORRECT:-1}"
if [ "$HB_AUTOTRIGGER" = "1" ]; then
  NO_REAP=1; ACTIVE_NO_CG=1; WD_AUTO_CORRECT=0
  export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
fi
export GHOSTSERVE_NO_REAP="$NO_REAP"
export GHOSTSERVE_ACTIVE_NO_CUDA_GRAPH="$ACTIVE_NO_CG"
export GHOSTSERVE_WATCHDOG_AUTO_CORRECT="$WD_AUTO_CORRECT"

# NCCL's LL128 protocol delivers stale 64-byte
# granules on GH200 aarch64 NVLink P2P/IPC (proven by the per-surviving-row
# CRC instrument: senders' pool rows matched
# their at-backup checksums while the all-gather delivered stale bytes;
# excluding LL128 eliminated every mismatch, incl. the previously-0-of-6
# second same-instance recoveries). Default ^LL128 makes CORRECT RECOVERY
# the default posture on this platform for every process in the step;
# override by exporting NCCL_PROTO explicitly at launch.
export NCCL_PROTO="${NCCL_PROTO:-^LL128}"
echo "[node$NODEID] NCCL_PROTO=$NCCL_PROTO (LL128 excluded by default)"
ACTIVE_CG_FLAG=""
[ "$ACTIVE_NO_CG" = "1" ] && ACTIVE_CG_FLAG="--disable-cuda-graph"
unset SGLANG_PORT

# --- topology (same emit-shell source; config is on shared FS) ---
TOPO_SHELL=$("$PY" -m ghostserve.topo --emit-shell) || { echo "[node$NODEID] FATAL: no topology"; exit 1; }
eval "$TOPO_SHELL"
TOPO_SPARES="${TOPO_SPARES:-}"
TP="${TOPO_TP:-4}"
CVD="$(seq -s, 0 $((TP - 1)))"
MEM_ACTIVE="${MEM_FRACTION_STATIC:-0.85}"
MEM_SPARE="${MEM_FRACTION_SPARE:-0.45}"
ATTN="${ATTENTION_BACKEND:-flashinfer}"
MAX_TOTAL_TOKENS="${GHOSTSERVE_MAX_TOTAL_TOKENS:-130000}"
DRILL_TARGET="${GHOSTSERVE_DRILL_TARGET:-X}"
SPARE_TIER="${GHOSTSERVE_SPARE_TIER:-hot}"
CP_HOST="$GHOSTSERVE_CP_HOST"; CP_PORT="$GHOSTSERVE_CP_PORT"; CP_WORLD="$GHOSTSERVE_CP_WORLD"

inst_attr() { local v="INST_${1}_${2}"; echo "${!v}"; }
spare_attr() { local v="SPARE_${1}_${2}"; echo "${!v}"; }

# span helpers. A spanning entry (topology `span`)
# emits ${KIND}_${NAME}_SPAN_{NNODES,NODE_INDEXES,GPUS_k}; rank pieces are
# dispatched per node with per-piece CVD + --nnodes/--node-rank/
# --dist-init-addr. Span-free entries take the exact pre-span paths.
span_piece_of() {  # $1=INST|SPARE $2=NAME -> "k|<gpus>" for THIS node, else rc 1
  local v="${1}_${2}_SPAN_NODE_INDEXES" idxs k=0 ni
  idxs="${!v:-}"
  [[ -n "$idxs" ]] || return 1
  for ni in $idxs; do
    if [[ "$ni" == "$NODEID" ]]; then
      v="${1}_${2}_SPAN_GPUS_${k}"
      echo "$k|${!v}"
      return 0
    fi
    k=$((k + 1))
  done
  return 1
}
entry_on_node() {  # $1=INST|SPARE $2=NAME — does this node host (a piece of) it?
  local v="${1}_${2}_SPAN_NODE_INDEXES"
  if [[ -n "${!v:-}" ]]; then
    [[ " ${!v} " == *" $NODEID "* ]]
  else
    v="${1}_${2}_NODE_INDEX"
    [[ "${!v}" == "$NODEID" ]]
  fi
}
capture_ref_for() {
  local v="GHOSTSERVE_CAPTURE_REF_RANK_${1}"
  if [ "$MULTIFAULT" = "1" ]; then echo "${!v:-all}"; else
    case "$1" in X) echo "${!v:-1}" ;; Y) echo "${!v:-3}" ;; *) echo "${!v:-1}" ;; esac
  fi
}

# --- node-local cleanup (replaces the multi-step launcher's srun sweep) ---
pkill -9 -f '[s]glang.launch_server' 2>/dev/null || true
# the upstream 'sglang serve' sweep is SCOPED to
# THIS topology's ports on this node - a blanket pkill would kill unrelated
# sglang serves sharing the node.
for n in $TOPO_INSTANCES; do
  entry_on_node INST "$n" && \
    pkill -9 -f "[s]glang serve.*--port $(inst_attr "$n" PORT)( |\$)" 2>/dev/null
done
for s in $TOPO_SPARES; do
  entry_on_node SPARE "$s" && \
    pkill -9 -f "[s]glang serve.*--port $(spare_attr "$s" PORT)( |\$)" 2>/dev/null
done
pkill -9 -f '[g]hostserve_coordinator.py' 2>/dev/null || true
pkill -9 -f '[g]hostserve_node_watcher.py' 2>/dev/null || true
rm -f /dev/shm/ghostserve_parity_* 2>/dev/null || true
for n in $TOPO_INSTANCES; do entry_on_node INST "$n" && fuser -k "$(inst_attr "$n" PORT)/tcp" 2>/dev/null; done
for s in $TOPO_SPARES; do entry_on_node SPARE "$s" && fuser -k "$(spare_attr "$s" PORT)/tcp" 2>/dev/null; done
[[ "$NODEID" == "0" ]] && fuser -k "${CP_PORT}/tcp" 2>/dev/null
sleep 2

# --- coordinator on node 0; other nodes wait for the CP port ---
if [[ "$NODEID" == "0" ]]; then
  echo "[node0] starting coordinator (TCPStore $CP_HOST:$CP_PORT, world $CP_WORLD)"
  # the coordinator INHERITS GHOSTSERVE_E37 from the
  # sourced singlestep_env.sh (emitted by ghostserve_start_singlestep.sh when
  # the topology declares it) - no explicit pass needed; its promoted-spare
  # exclusion is default-OFF and enabled only in mode.
  GHOSTSERVE_CP_HOST="$CP_HOST" GHOSTSERVE_CP_PORT="$CP_PORT" GHOSTSERVE_CP_WORLD="$CP_WORLD" \
  GHOSTSERVE_SHARD_BYTES_JSON="$PROJECT_DIR/logs/E30_shard_bytes.json" \
  nohup "$PY" harness/start/ghostserve_coordinator.py --out logs/E28_multimodel/world_map.json \
    > logs/coordinator.log 2>&1 &
  echo $! > logs/coordinator.pid
  sleep 3
else
  # The coordinator's torch import can take minutes on cold Lustre; the CP
  # servers retry connect on their own, so this gate is advisory.
  _CP_WAIT="${GHOSTSERVE_READY_CEIL_S:-700}"
  for i in $(seq 1 "$_CP_WAIT"); do
    (exec 3<>"/dev/tcp/$CP_HOST/$CP_PORT") 2>/dev/null && { exec 3>&- 3<&-; echo "[node$NODEID] CP port up after ${i}s"; break; }
    sleep 1
    [[ $i -eq $_CP_WAIT ]] && echo "[node$NODEID] WARNING: CP port not seen in ${_CP_WAIT}s; launching anyway (servers retry the store themselves)"
  done
fi

export GHOSTSERVE_CP_HOST="$CP_HOST" GHOSTSERVE_CP_PORT="$CP_PORT" GHOSTSERVE_CP_WORLD="$CP_WORLD"

if [[ "${GHOSTSERVE_FAST_DEATH:-0}" == "1" ]]; then
  nohup "$PY" harness/start/ghostserve_node_watcher.py \
    > "logs/node_watcher_${NODEID}.log" 2>&1 &
  echo $! > "logs/node_watcher_${NODEID}.pid"
  echo "[node$NODEID] fast-death watcher spawned (pid $(cat "logs/node_watcher_${NODEID}.pid"), report-only)"
fi

wait_parked() {  # $1=log $2=label $3=timeout $4=expected-parked-count (default TP)
  local log="$1" label="$2" tmo="${3:-700}" want="${4:-$TP}" i
  for i in $(seq 1 "$tmo"); do
    [[ "$(grep -c 'PARKED, awaiting reform directive' "$log" 2>/dev/null)" -ge "$want" ]] && { echo "[node$NODEID] $label parked ($want local ranks)."; return 0; }
    grep -qiE "CUDA out of memory|NCCL error|Traceback \(most recent|Disk quota exceeded|CANCELLED|E37_HYGIENE_FAIL" "$log" 2>/dev/null && { echo "[node$NODEID] $label crash:"; tail -25 "$log"; return 1; }
    sleep 1
  done
  echo "[node$NODEID] $label not parked in ${tmo}s"; return 1
}

# per-instance conda env support. The upstream V4
# stack is CUDA-13-first on PyPI; a single leaked *-cu13 dist or a cu13 torch
# produces libcudart.so.13 mismatches that only surface at first kernel launch
# Gate BEFORE the instance burns a
# readiness ceiling; the named E37_HYGIENE_FAIL line hard-fails it via the
# readiness crash-greps (here and in the controller).
hygiene_preflight() {  # $1=env_prefix $2=label $3=instance-log
  local envp="$1" label="$2" log="$3" leaked cu
  leaked="$("$envp/bin/pip" list 2>/dev/null | grep -E -- '-cu13' || true)"
  if [[ -n "$leaked" ]]; then
    echo "[node$NODEID] E37_HYGIENE_FAIL $label env_prefix=$envp cu13 dists present: $(echo "$leaked" | awk '{print $1}' | tr '\n' ' ')" | tee -a "$log"
    return 1
  fi
  cu="$("$envp/bin/python" -c 'import torch; print(torch.version.cuda)' 2>/dev/null)"
  if [[ "$cu" != "12.9" ]]; then
    echo "[node$NODEID] E37_HYGIENE_FAIL $label env_prefix=$envp torch.version.cuda=${cu:-import-failed} (want 12.9)" | tee -a "$log"
    return 1
  fi
  echo "[node$NODEID] hygiene OK: $label env_prefix=$envp (no cu13 dists, torch cuda 12.9)"
  # per-launch executing-tree stamp (sglang path
  # + the tree's git SHA) so every launch self-proves which tree/env served.
  # the applied tree is DIRTY by design, so
  # the base SHA alone would attest a clean tree it is not - the stamp adds
  # a dirty flag + the sha256 of both patch families the tree is supposed
  # to carry (FT/probe/pool code vs the cu12 env rewrites).
  local sgp tree sha dirty psha esha
  # the path as configured: install.sh links each build under its tag, and the readers compare the stamp with that pin
  sgp="$("$envp/bin/python" -c 'import sglang, os; print(os.path.abspath(sglang.__file__))' 2>/dev/null)"
  tree="${sgp%/python/sglang/__init__.py}"
  sha="$(git -C "$tree" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  dirty="$(git -C "$tree" status --porcelain 2>/dev/null | head -1)"
  psha="$(sha256sum "$PROJECT_DIR/patches/dsv4_upstream_sglang.patch" 2>/dev/null | awk '{print $1}')"
  esha="$(sha256sum "$PROJECT_DIR/patches/dsv4_upstream_env.patch" 2>/dev/null | awk '{print $1}')"
  echo "[node$NODEID] E37_TREE_STAMP $label sglang=$sgp sha=$sha dirty=$([[ -n "$dirty" ]] && echo yes || echo no) patch_sha256=${psha:-absent} env_patch_sha256=${esha:-absent}"
}

activate_env_prefix() {  # $1=env_prefix — call INSIDE the launch subshell only
  # Mirrors the default env's activation mechanism (PATH prepend for the
  # console scripts + JIT tooling; the env's own NCCL wheel lib ahead of
  # WHEEL_LIB so ITS pin wins for this instance).
  export PATH="$1/bin:$PATH"
  local d
  for d in "$1"/lib/python3.*/site-packages/nvidia/nccl/lib; do
    # first match only (conda ships a python3.1 -> python3.11 symlink)
    [[ -d "$d" ]] && { export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"; break; }
  done
}

render_launch_cmd() {  # $1=b64-template $2=python $3=model $4=port $5=mem $6=mtt
                       # $7=nnodes $8=node_rank $9=dist_init_addr (span;
                       # span-free templates carry none of these placeholders
                       # so the extra substitutions are no-ops)
  local c
  c="$(printf '%s' "$1" | base64 -d)"
  c="${c//\{python\}/$2}"
  c="${c//\{model\}/$3}"
  c="${c//\{tp\}/$TP}"
  c="${c//\{port\}/$4}"
  c="${c//\{mem_fraction\}/$5}"
  c="${c//\{max_total_tokens\}/$6}"
  c="${c//\{nnodes\}/${7:-1}}"
  c="${c//\{node_rank\}/${8:-0}}"
  c="${c//\{dist_init_addr\}/${9:-}}"
  printf '%s' "$c"
}

span_launch_params() {  # $1=INST|SPARE $2=NAME $3=cp_base -> sets SPAN_K SPAN_CVD
                        # SPAN_NNODES SPAN_DIA SPAN_LOCAL_N; on a missing head
                        # address sets SPAN_ERR (crash-greppable) and rc 2;
                        # rc 1 = no piece on this node
  local kind="$1" NAME="$2" BASE="$3" piece v addrv
  SPAN_ERR=""
  piece="$(span_piece_of "$kind" "$NAME")" || return 1
  SPAN_K="${piece%%|*}"
  local gpus="${piece#*|}"
  SPAN_CVD="${gpus// /,}"
  SPAN_LOCAL_N="$(echo "$gpus" | wc -w)"
  v="${kind}_${NAME}_SPAN_NNODES"; SPAN_NNODES="${!v}"
  # KIND-prefixed (instance/spare name collisions can
  # never cross-wire dist-init head addresses).
  addrv="GHOSTSERVE_SPAN_ADDR_${kind}_${NAME}"
  if [[ -z "${!addrv:-}" ]]; then
    SPAN_ERR="[node$NODEID] E37_HYGIENE_FAIL span $NAME: $addrv missing from singlestep_env.sh (controller must resolve the head node's hsn0 address)"
    return 2
  fi
  SPAN_DIA="${!addrv}:$((29500 + BASE))"
  return 0
}

launch_active() {  # $1=NAME (this node's)
  local NAME="$1" v MEM MTT SHM OVR_B64 CAP PORT MODEL BASE LOG ENVP LCMD_B64
  local SPAN_K="" SPAN_CVD="" SPAN_NNODES="" SPAN_DIA="" SPAN_LOCAL_N="" SPAN_ERR="" _src
  PORT="$(inst_attr "$NAME" PORT)"; MODEL="$(inst_attr "$NAME" MODEL)"; BASE="$(inst_attr "$NAME" CP_BASE)"
  v="INST_${NAME}_MEM_FRACTION"; MEM="${!v:-$MEM_ACTIVE}"
  v="INST_${NAME}_MAX_TOTAL_TOKENS"; MTT="${!v:-$MAX_TOTAL_TOKENS}"
  v="INST_${NAME}_PARITY_SHM_MB"; SHM="${!v:-}"
  v="INST_${NAME}_JSON_OVERRIDE_B64"; OVR_B64="${!v:-}"
  v="INST_${NAME}_ENV_PREFIX"; ENVP="${!v:-}"
  v="INST_${NAME}_LAUNCH_CMD_B64"; LCMD_B64="${!v:-}"
  CAP="$(capture_ref_for "$NAME")"
  LOG="logs/sglang_active_${NAME}.log"
  # span piece resolution - for a spanning entry this
  # node launches ONE piece (node-rank SPAN_K, CVD = its gpus). The head
  # piece (k=0) keeps the canonical log/pid names (readiness, harnesses,
  # monitors keep their contracts); other pieces get _piece<k> suffixes.
  v="INST_${NAME}_SPAN_NODE_INDEXES"
  if [[ -n "${!v:-}" ]]; then
    span_launch_params INST "$NAME" "$BASE"; _src=$?
    [[ $_src -eq 1 ]] && return 0   # no piece on this node
    [[ "$SPAN_K" != "0" ]] && LOG="logs/sglang_active_${NAME}_piece${SPAN_K}.log"
    if [[ $_src -eq 2 ]]; then echo "$SPAN_ERR" | tee -a "$LOG"; return 1; fi
    if [[ -z "$LCMD_B64" ]]; then
      echo "[node$NODEID] E37_HYGIENE_FAIL span $NAME requires a launch_cmd template (the built-in argv cannot express --nnodes/--node-rank/--dist-init-addr)" | tee -a "$LOG"
      return 1
    fi
  fi
  if [[ -n "$ENVP" ]] && ! hygiene_preflight "$ENVP" "active $NAME" "$LOG"; then return 1; fi
  echo "[node$NODEID] ACTIVE $NAME (TP=$TP, port $PORT, model $MODEL${ENVP:+, env $ENVP}${SPAN_K:+, span piece $SPAN_K/$SPAN_NNODES cvd=$SPAN_CVD dia=$SPAN_DIA})"
  (
    [[ -n "$SHM" ]] && export GHOSTSERVE_PARITY_SHM_MB="$SHM"
    # live fix: the topology's per-instance parity_shm_mb silently
    # beat every per-cell env on ARM (all GH200 entries carry the field), so
    # sweep cells could not size arenas - two tax cells filled a 2 GB arena
    # (8774/30755 drop lines) while the cell asked for 16 GB. An EXPLICIT
    # override env beats the topology value for ACTIVE instances only
    # (spares keep their co-parking-tuned sizes).
    [[ -n "${GHOSTSERVE_PARITY_SHM_MB_OVERRIDE:-}" ]] && \
      export GHOSTSERVE_PARITY_SHM_MB="$GHOSTSERVE_PARITY_SHM_MB_OVERRIDE"
    OVR_ARGS=()
    [[ -n "$OVR_B64" ]] && OVR_ARGS=(--json-model-override-args "$(printf '%s' "$OVR_B64" | base64 -d)")
    # optional per-instance env activation + launch-command override.
    # Both absent -> RUN is the launch line verbatim (byte-identical
    # argv). bash -c "exec ..." keeps the pid file pointing at the server.
    IPY="$PY"
    [[ -n "$ENVP" ]] && { activate_env_prefix "$ENVP"; IPY="$ENVP/bin/python"; }
    if [[ -n "$LCMD_B64" ]]; then
      RUN=(bash -c "exec $(render_launch_cmd "$LCMD_B64" "$IPY" "$MODEL" "$PORT" "$MEM" "$MTT" "${SPAN_NNODES:-1}" "${SPAN_K:-0}" "${SPAN_DIA:-}")")
    else
      RUN=("$IPY" -m sglang.launch_server \
        --model-path "$MODEL" --tp "$TP" --disable-overlap-schedule $ACTIVE_CG_FLAG \
        --attention-backend "$ATTN" --mem-fraction-static "$MEM" \
        --max-total-tokens "$MTT" --disable-custom-all-reduce --watchdog-timeout 3600 \
        "${OVR_ARGS[@]}" \
        --host 0.0.0.0 --port "$PORT")
    fi
    LCVD="$CVD"
    [[ -n "$SPAN_CVD" ]] && { LCVD="$SPAN_CVD"; export GHOSTSERVE_E37_LOCAL_GPUS="$SPAN_LOCAL_N"; }
    PIDF="logs/sglang_active_${NAME}.pid"
    [[ -n "$SPAN_K" && "$SPAN_K" != "0" ]] && PIDF="logs/sglang_active_${NAME}_piece${SPAN_K}.pid"
    CUDA_VISIBLE_DEVICES="$LCVD" \
    GHOSTSERVE_CP_RANK_BASE="$BASE" GHOSTSERVE_CP_PHYS_BASE="$BASE" GHOSTSERVE_CP_ROLE=active \
    GHOSTSERVE_INSTANCE="$NAME" GHOSTSERVE_SERVES_MODEL="$NAME" \
    GHOSTSERVE_CAPTURE_REF_RANK="$CAP" \
    nohup "${RUN[@]}" > "$LOG" 2>&1 & echo $! > "$PIDF"
  )
}

launch_spare() {  # $1=NAME (this node's)
  local NAME="$1" v MEM MTT SHM OVR_B64 PORT MODEL BASE SERVES LOG ENVP LCMD_B64
  local SPAN_K="" SPAN_CVD="" SPAN_NNODES="" SPAN_DIA="" SPAN_LOCAL_N="" SPAN_ERR="" _src
  PORT="$(spare_attr "$NAME" PORT)"; BASE="$(spare_attr "$NAME" CP_BASE)"; SERVES="$(spare_attr "$NAME" SERVES)"
  MODEL="$(inst_attr "$SERVES" MODEL)"
  v="SPARE_${NAME}_MEM_FRACTION"; MEM="${!v:-$MEM_SPARE}"
  v="SPARE_${NAME}_MAX_TOTAL_TOKENS"; MTT="${!v:-$MAX_TOTAL_TOKENS}"
  v="SPARE_${NAME}_PARITY_SHM_MB"; SHM="${!v:-}"
  v="SPARE_${NAME}_JSON_OVERRIDE_B64"; OVR_B64="${!v:-}"
  v="SPARE_${NAME}_ENV_PREFIX"; ENVP="${!v:-}"
  v="SPARE_${NAME}_LAUNCH_CMD_B64"; LCMD_B64="${!v:-}"
  LOG="logs/sglang_spare_${NAME}.log"
  # span piece resolution (same shape as launch_active).
  v="SPARE_${NAME}_SPAN_NODE_INDEXES"
  if [[ -n "${!v:-}" ]]; then
    span_launch_params SPARE "$NAME" "$BASE"; _src=$?
    [[ $_src -eq 1 ]] && return 0   # no piece on this node
    [[ "$SPAN_K" != "0" ]] && LOG="logs/sglang_spare_${NAME}_piece${SPAN_K}.log"
    if [[ $_src -eq 2 ]]; then echo "$SPAN_ERR" | tee -a "$LOG"; return 1; fi
    if [[ -z "$LCMD_B64" ]]; then
      echo "[node$NODEID] E37_HYGIENE_FAIL span $NAME requires a launch_cmd template (the built-in argv cannot express --nnodes/--node-rank/--dist-init-addr)" | tee -a "$LOG"
      return 1
    fi
  fi
  if [[ -n "$ENVP" ]] && ! hygiene_preflight "$ENVP" "spare $NAME" "$LOG"; then return 1; fi
  echo "[node$NODEID] SPARE $NAME (TP=$TP, port $PORT, serves $SERVES, model $MODEL, evict+park${ENVP:+, env $ENVP}${SPAN_K:+, span piece $SPAN_K/$SPAN_NNODES cvd=$SPAN_CVD dia=$SPAN_DIA})"
  (
    [[ -n "$SHM" ]] && export GHOSTSERVE_PARITY_SHM_MB="$SHM"
    OVR_ARGS=()
    [[ -n "$OVR_B64" ]] && OVR_ARGS=(--json-model-override-args "$(printf '%s' "$OVR_B64" | base64 -d)")
    # optional per-instance env activation + launch-command override
    # (same mechanism as launch_active; both absent = argv verbatim).
    IPY="$PY"
    [[ -n "$ENVP" ]] && { activate_env_prefix "$ENVP"; IPY="$ENVP/bin/python"; }
    if [[ -n "$LCMD_B64" ]]; then
      RUN=(bash -c "exec $(render_launch_cmd "$LCMD_B64" "$IPY" "$MODEL" "$PORT" "$MEM" "$MTT" "${SPAN_NNODES:-1}" "${SPAN_K:-0}" "${SPAN_DIA:-}")")
    else
      RUN=("$IPY" -m sglang.launch_server \
        --model-path "$MODEL" --tp "$TP" --disable-overlap-schedule \
        --attention-backend "$ATTN" --mem-fraction-static "$MEM" \
        --max-total-tokens "$MTT" --disable-cuda-graph --disable-custom-all-reduce \
        --watchdog-timeout 3600 --skip-server-warmup \
        "${OVR_ARGS[@]}" \
        --host 0.0.0.0 --port "$PORT")
    fi
    LCVD="$CVD"
    [[ -n "$SPAN_CVD" ]] && { LCVD="$SPAN_CVD"; export GHOSTSERVE_E37_LOCAL_GPUS="$SPAN_LOCAL_N"; }
    PIDF="logs/sglang_spare_${NAME}.pid"
    [[ -n "$SPAN_K" && "$SPAN_K" != "0" ]] && PIDF="logs/sglang_spare_${NAME}_piece${SPAN_K}.pid"
    CUDA_VISIBLE_DEVICES="$LCVD" \
    GHOSTSERVE_CP_RANK_BASE="$BASE" GHOSTSERVE_CP_PHYS_BASE="$BASE" GHOSTSERVE_CP_ROLE=spare \
    GHOSTSERVE_INSTANCE="$NAME" GHOSTSERVE_SERVES_MODEL="$SERVES" \
    GHOSTSERVE_SPARE_TIER="$SPARE_TIER" \
    GHOSTSERVE_SPARE_WARMUP="$([ "$SPARE_TIER" = hot ] && echo 1 || echo 0)" \
    GHOSTSERVE_SPARE_EVICT_WEIGHTS="${GHOSTSERVE_SPARE_EVICT_WEIGHTS:-1}" \
    GHOSTSERVE_EVICT_PROBE="${GHOSTSERVE_EVICT_PROBE:-0}" \
    nohup "${RUN[@]}" > "$LOG" 2>&1 & echo $! > "$PIDF"
  )
}

# --- this node's actives (fire-and-forget; controller polls readiness) ---
for n in $TOPO_INSTANCES; do
  entry_on_node INST "$n" && launch_active "$n"
done

# --- this node's spares, SEQUENTIAL, drill target's spare LAST ---
SPARE_ORDER=()
for t in $TOPO_SPARES; do
  entry_on_node SPARE "$t" && [[ "$(spare_attr "$t" SERVES)" != "$DRILL_TARGET" ]] && SPARE_ORDER+=("$t")
done
for t in $TOPO_SPARES; do
  entry_on_node SPARE "$t" && [[ "$(spare_attr "$t" SERVES)" == "$DRILL_TARGET" ]] && SPARE_ORDER+=("$t")
done
for s in ${SPARE_ORDER[@]+"${SPARE_ORDER[@]}"}; do
  # optionally hold
  # the SPARE load until its served active is READY - a concurrent ~864 GB
  # park read contends Lustre and skews the active's rank loads past the
  # post-load monitored barrier.
  # Default OFF = the concurrent behavior; bounded wait, then proceed
  # loudly (a never-ready active fails the launch by itself).
  if [[ "${GHOSTSERVE_SPARE_AFTER_ACTIVE:-0}" == "1" ]]; then
    _served="$(spare_attr "$s" SERVES)"
    _alog="logs/sglang_active_${_served}.log"
    _held=0
    for _i in $(seq 1 720); do
      if grep -qiE "fired up and ready to roll" "$_alog" 2>/dev/null; then
        echo "[node$NODEID] spare $s: active $_served READY after ~$((_i*5))s hold — starting the spare load"
        _held=1
        break
      fi
      sleep 5
    done
    [[ $_held -eq 0 ]] && echo "[node$NODEID] spare $s: active $_served not ready within the 3600s hold ceiling (matches the active readiness budget) — proceeding (the active's own failure gates the launch)"
  fi
  launch_spare "$s"
  # optional per-instance readiness_timeout_s (V4 checkpoint load + JIT
  # storm outlast the default ceiling); absent = the current default.
  # for a SPAN piece the local park expectation is the piece width
  # (this node's gpus), logged per-piece; the controller aggregates to TP
  # across all piece logs.
  _v="SPARE_${s}_READINESS_TIMEOUT_S"
  _plog="logs/sglang_spare_${s}.log"; _pwant="$TP"
  _piece="$(span_piece_of SPARE "$s" 2>/dev/null || true)"
  if [[ -n "$_piece" ]]; then
    _pk="${_piece%%|*}"; _pg="${_piece#*|}"
    _pwant="$(echo "$_pg" | wc -w)"
    [[ "$_pk" != "0" ]] && _plog="logs/sglang_spare_${s}_piece${_pk}.log"
  fi
  if ! wait_parked "$_plog" "spare $s" "${!_v:-${GHOSTSERVE_READY_CEIL_S:-700}}" "$_pwant"; then
    # A park failure leaves this node's memory unbalanced;
    # launching the sibling would produce a second, misleading crash.
    echo "[node$NODEID] spare $s failed to park; SKIPPING remaining spares on this node (controller fails the launch)"
    break
  fi
done

echo "[node$NODEID] all local launches issued; parking (step stays alive)"
exec sleep infinity
