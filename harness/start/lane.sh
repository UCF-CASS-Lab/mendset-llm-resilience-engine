#!/bin/bash
# Start or stop the serving processes of one lane on the allocation.
#
# Usage:
#   lane.sh start <topology.json> <host_a> [<host_b>] [KEY=VALUE ...]
#   lane.sh stop  <host_a> [<host_b>]
#   lane.sh env   <topology.json> <host_a> [<host_b>] [KEY=VALUE ...]   print the start environment, launch nothing
#   lane.sh dir   <host_a>                                              print the lane folder
#
# A lane is one server stack: the topology's instances and spares on the hosts given, in topology node order
# (host_a is node index 0). MENDSET_LANE names the lane (default: host_a), so two one-node lanes on the two nodes
# never share a folder or a step. The lane folder is ${MENDSET_RUNS}/lanes/<lane>: the server logs go to its logs/.
#
# start renders the ${VARIABLES} of the topology into <lane>/topology.json, exports the launch environment and runs
# harness/start/ghostserve_start_singlestep.sh in the lane folder. That script starts ONE Slurm step named
# gstopo_<lane> (srun --jobid=$SLURM_JOB_ID --overlap, one task on each host) that runs _singlestep_node_main.sh on
# every host. One step spans both hosts because each step has its own fabric network domain, and an active and its
# spare must share one to rebuild across nodes. start returns 0 when every instance is ready and every spare parked,
# and 1 when the bring-up failed. stop cancels the lane's step and clears its processes and parity arenas.
#
# stdout, first line: "<action>_<lane>_<YYYYmmdd_HHMMSS> log=<file>". The marker <file without .log>.DONE or .FAIL
# holds "rc=<n> <epoch>" when the action ends. KEY=VALUE arguments are exported after the built-in keys and win,
# except the lane identity keys, which refuse.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
if [[ -f "$ROOT/harness/site.env" ]]; then source "$ROOT/harness/site.env"; else echo "lane.sh: harness/site.env is missing (copy harness/site.env.example)" >&2; exit 2; fi
: "${MENDSET_RUNS:?}" "${MENDSET_PY:?}" "${MENDSET_ENV:?}" "${HF_HUB_CACHE:?}"
SITE_VARS='MENDSET_ROOT MENDSET_ENV MENDSET_PY MENDSET_BUILDS HF_HUB_CACHE MENDSET_MODELS MENDSET_DATA MENDSET_RUNS MENDSET_TIER MENDSET_JIT NODE_A NODE_B SLURM_JOB_ID MENDSET_NET_IF MENDSET_NCCL_NET_PLUGIN MENDSET_FI_PROVIDER MENDSET_LD_EXTRA MENDSET_MODULES MENDSET_CUDA_LIB'

cmd=${1:-}; shift || true
case "$cmd" in start|env) TOPO=${1:?topology}; shift ;; stop|dir) TOPO= ;; *) sed -n '2,23p' "$0"; exit 2 ;; esac
HOST_A=${1:?host_a}; shift
HOST_B=
if [[ $# -gt 0 && "$1" != *=* ]]; then HOST_B=$1; shift; fi
[[ "$HOST_A" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && ( -z "$HOST_B" || "$HOST_B" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ) ]] || { echo "lane.sh: bad host name" >&2; exit 2; }
[[ "$HOST_A" != "$HOST_B" ]] || { echo "lane.sh: host_a and host_b must differ" >&2; exit 2; }
LANE=${MENDSET_LANE:-$HOST_A}
[[ "$LANE" =~ ^[A-Za-z0-9_-]{1,40}$ ]] || { echo "lane.sh: bad lane name $LANE" >&2; exit 2; }
LD="$MENDSET_RUNS/lanes/$LANE"
if [[ "$cmd" == dir ]]; then echo "$LD"; exit 0; fi
HOSTS="$HOST_A${HOST_B:+,$HOST_B}"

# The lane folder: logs/ of its own, the code by link (the start scripts run from the lane folder).
mkdir -p "$LD/logs" "$LD/control" || exit 97
for p in harness ghostserve configs; do
  [[ -e "$ROOT/$p" ]] && ln -sfn "$ROOT/$p" "$LD/$p"
done

ENVS=()
if [[ "$cmd" == start || "$cmd" == env ]]; then
  [[ "$TOPO" == /* ]] || TOPO="$ROOT/$TOPO"
  [[ -f "$TOPO" ]] || { echo "lane.sh: no topology $TOPO" >&2; exit 2; }
  # Render the topology: ${NAME} of a site variable becomes its value; any other ${...} stays for bash at launch.
  REND="$LD/topology.json"
  SITE_VARS="$SITE_VARS" "$MENDSET_PY" - "$TOPO" "$REND" <<'PYREND' || { echo "lane.sh: topology render failed" >&2; exit 2; }
import json, os, re, sys
names = os.environ['SITE_VARS'].split()
may_be_empty = {'MENDSET_LD_EXTRA', 'MENDSET_MODULES', 'MENDSET_CUDA_LIB', 'NODE_B'}
missing = set()
def sub(s):
    def one(m):
        n = m.group(1)
        if n not in names:
            return m.group(0)
        v = os.environ.get(n, '')
        if not v and n not in may_be_empty:
            missing.add(n)
        return v
    return re.sub(r'\$\{(\w+)\}', one, s)
def walk(x):
    if isinstance(x, str):
        return sub(x)
    if isinstance(x, list):
        return [walk(i) for i in x]
    if isinstance(x, dict):
        return {k: walk(v) for k, v in x.items()}
    return x
doc = walk(json.load(open(sys.argv[1])))
if missing:
    raise SystemExit('unset site variables in the topology: ' + ' '.join(sorted(missing)))
with open(sys.argv[2], 'w') as f:
    json.dump(doc, f, indent=1)
PYREND
  ENVS+=(GHOSTSERVE_TOPOLOGY="$REND")
fi
ENVS+=(GHOSTSERVE_SINGLESTEP=1 GHOSTSERVE_HB_DEBOUNCE_S=8.0 GHOSTSERVE_WATCHDOG_INTERVAL=0
       GHOSTSERVE_PY="$MENDSET_PY" HF_HUB_CACHE="$HF_HUB_CACHE" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
       HF_HOME="$MENDSET_RUNS/hf_home"
       GHOSTSERVE_WORK_JOBID="${SLURM_JOB_ID:-}" GHOSTSERVE_STEP_HOSTS="$HOSTS" GHOSTSERVE_STEP_NAME="gstopo_$LANE"
       GHOSTSERVE_STEP_CPUS=64)
UNSET_ARMED=0
if [[ -n "$TOPO" ]]; then
  case "$(basename "$TOPO")" in
    *_c0_1node.json|*_c1_1node.json|g45a_c0_full_*.json|*_unarmed*) UNSET_ARMED=1 ;;
    *_armed*) ENVS+=(GHOSTSERVE_HB_AUTOTRIGGER=1 GHOSTSERVE_FAST_DEATH=1 GHOSTSERVE_HB_DEBOUNCE_STEADY_S=5.5
                     GHOSTSERVE_SPARE_AFTER_ACTIVE=1 GHOSTSERVE_SPARE_EVICT_WEIGHTS=0) ;;
  esac
fi
for kv in "$@"; do
  case "$kv" in
    GHOSTSERVE_STEP_NAME=*|GHOSTSERVE_STEP_HOSTS=*|GHOSTSERVE_WORK_JOBID=*|GHOSTSERVE_TOPOLOGY=*)
      echo "lane.sh: refused identity override $kv" >&2; exit 96 ;;
  esac
  [[ "$kv" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || { echo "lane.sh: invalid environment assignment" >&2; exit 96; }
  ENVS+=("$kv")
done

if [[ "$cmd" == env ]]; then
  [[ $UNSET_ARMED == 1 ]] && echo "unset GHOSTSERVE_HB_AUTOTRIGGER GHOSTSERVE_FAST_DEATH GHOSTSERVE_HB_DEBOUNCE_STEADY_S GHOSTSERVE_SPARE_AFTER_ACTIVE GHOSTSERVE_SPARE_EVICT_WEIGHTS"
  printf 'export %q\n' "${ENVS[@]}"
  exit 0
fi
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "lane.sh: SLURM_JOB_ID is not set" >&2; exit 2; }
TAG="${cmd}_${LANE}_$(date +%Y%m%d_%H%M%S)"
LOG="$LD/control/$TAG.log"
echo "$TAG log=$LOG"
(
  cd "$LD" || exit 97
  if [[ $UNSET_ARMED == 1 ]]; then
    unset GHOSTSERVE_HB_AUTOTRIGGER GHOSTSERVE_FAST_DEATH GHOSTSERVE_HB_DEBOUNCE_STEADY_S GHOSTSERVE_SPARE_AFTER_ACTIVE GHOSTSERVE_SPARE_EVICT_WEIGHTS
  fi
  export "${ENVS[@]}"
  if [[ "$cmd" == start ]]; then
    bash "$LD/harness/start/ghostserve_start_singlestep.sh"
  else
    bash "$LD/harness/start/ghostserve_stop_singlestep.sh"
  fi
) > "$LOG" 2>&1
rc=$?
echo "rc=$rc $(date +%s)" > "${LOG%.log}.$([[ $rc == 0 ]] && echo DONE || echo FAIL)"
exit "$rc"
