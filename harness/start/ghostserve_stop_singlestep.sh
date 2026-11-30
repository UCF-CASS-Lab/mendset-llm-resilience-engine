#!/bin/bash
# ARM (GH200): stop the single-step deployment.
# Cancels the spanning step (slurmstepd kills every process in the step cgroup
# on all nodes), then best-effort ssh sweep for /dev/shm parity arenas and any
# stray process, then kills the controller tmux session.
#   GHOSTSERVE_WORK_JOBID=<jobid> bash harness/start/ghostserve_stop_singlestep.sh
set -uo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$PROJECT_DIR"
_CLI_JOBID="${GHOSTSERVE_WORK_JOBID:-}"   # hoist before .env
[[ -f harness/site.env ]] && source harness/site.env || true

WORK_JOBID="${_CLI_JOBID:-${GHOSTSERVE_WORK_JOBID:-${SLURM_JOB_ID:-}}}"
[[ -n "$WORK_JOBID" ]] || { echo "ERROR: set GHOSTSERVE_WORK_JOBID"; exit 1; }

echo "[sstop] steps of job $WORK_JOBID:"
squeue -s -j "$WORK_JOBID" -h -o '%i %j' 2>/dev/null || true
# Cancel ONLY our named topology step(s) (-J gstopo on the spanning srun);
# other steps in the job (e.g. transient kill shims) are not ours to cancel.
# a lane names its own step (GHOSTSERVE_STEP_NAME) and sweeps ONLY its own hosts (GHOSTSERVE_STEP_HOSTS,
# comma separated), so stopping one lane never touches another lane on disjoint nodes of the same job.
# Both unset = the old behaviour (step gstopo, every job node).
STEP_NAME="${GHOSTSERVE_STEP_NAME:-gstopo}"
for sid in $(squeue -s -j "$WORK_JOBID" -h -o '%i %j' 2>/dev/null | awk -v n="$STEP_NAME" '$2==n {print $1}'); do
  echo "[sstop] scancel step $sid ($STEP_NAME)"
  scancel "$sid" 2>/dev/null || true
done
sleep 3

JOB_NODELIST="$(squeue -j "$WORK_JOBID" -h -o '%N' 2>/dev/null || true)"
if [[ -n "${GHOSTSERVE_STEP_HOSTS:-}" ]]; then
  SWEEP_NODES="${GHOSTSERVE_STEP_HOSTS//,/ }"
elif [[ -n "$JOB_NODELIST" ]]; then
  SWEEP_NODES="$(scontrol show hostname "$JOB_NODELIST")"
else
  SWEEP_NODES=""
fi
if [[ -n "$SWEEP_NODES" ]]; then
  for node in $SWEEP_NODES; do
    echo "[sstop] sweep $node"
    timeout 30 ssh -o BatchMode=yes -o StrictHostKeyChecking=no "$node" \
      "pkill -9 -f '[s]glang.launch_server' 2>/dev/null; pkill -9 -f '[g]hostserve_coordinator.py' 2>/dev/null; pkill -9 -f '[g]hostserve_node_watcher.py' 2>/dev/null; rm -f /dev/shm/ghostserve_parity_* 2>/dev/null; true" || true
  done
fi

STEP_PIDF="logs/singlestep_step.pid"
if [[ -f "$STEP_PIDF" ]]; then kill -TERM -- "-$(cat "$STEP_PIDF")" 2>/dev/null || true; rm -f "$STEP_PIDF"; fi
if [[ -n "${GHOSTSERVE_STEP_NAME:-}" ]]
then
  echo "[sstop] lane done."
  exit 0
fi
# demo-layer sweep: relay + tunnel run outside the step
for f in logs/relay.pid logs/cloudflared.pid; do
  [[ -f "$f" ]] && { kill -9 "$(cat "$f")" 2>/dev/null || true; rm -f "$f"; }
done
echo "[sstop] done."
