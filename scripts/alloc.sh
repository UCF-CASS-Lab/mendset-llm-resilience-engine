#!/bin/bash
# Submit one allocation of 2 nodes x 4 GPUs that stays up until its time limit. The run scripts then start their
# servers inside it with `srun --jobid --overlap`, so they can run from a login node.
# Usage: scripts/alloc.sh [--account ACCOUNT] [--partition PARTITION] [--qos QOS] [--time HH:MM:SS] [--extra "<sbatch args>"]
# Defaults: MENDSET_ACCOUNT, MENDSET_PARTITION and MENDSET_QOS from the environment, time 12:00:00.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# MENDSET_RUNS (where the job log and alloc.jobid go) comes from harness/site.env when it exists
[ -f "$ROOT/harness/site.env" ] && source "$ROOT/harness/site.env"
ACCOUNT=${MENDSET_ACCOUNT:-}
PARTITION=${MENDSET_PARTITION:-}
QOS=${MENDSET_QOS:-}
TIME=12:00:00
EXTRA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --account) ACCOUNT=${2:?--account needs a value}; shift 2 ;;
    --partition) PARTITION=${2:?--partition needs a value}; shift 2 ;;
    --qos) QOS=${2:?--qos needs a value}; shift 2 ;;
    --time) TIME=${2:?--time needs a value}; shift 2 ;;
    --extra) EXTRA=${2:?--extra needs a value}; shift 2 ;;
    -h|--help) sed -n 2,5p "$0"; exit 0 ;;
    *) echo "alloc.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
RUNS=${MENDSET_RUNS:-$ROOT/runs}
mkdir -p "$RUNS"
args=(--parsable --job-name=mendset --nodes=2 --ntasks-per-node=1 --gpus-per-node=4 --exclusive --mem=0
      --time="$TIME" --output="$RUNS/alloc_%j.log")
[ -n "$ACCOUNT" ] && args+=(--account="$ACCOUNT")   # else the site default account
[ -n "$PARTITION" ] && args+=(--partition="$PARTITION")
[ -n "$QOS" ] && args+=(--qos="$QOS")
# shellcheck disable=SC2086
JOB=$(timeout 120 sbatch "${args[@]}" $EXTRA --wrap 'echo "nodes $SLURM_JOB_NODELIST"; exec sleep infinity')
JOB=${JOB%%;*}
[ -n "$JOB" ] || { echo "alloc.sh: sbatch printed no job id (nothing written)" >&2; exit 1; }
echo "$JOB" > "$RUNS/alloc.jobid"
echo "Submitted job $JOB. Once squeue shows it RUNNING:"
echo "  export SLURM_JOB_ID=$JOB"
echo "  scripts/run_flash.sh --mode smoke     # and the other run scripts, see README.md"
