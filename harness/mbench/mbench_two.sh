#!/bin/bash
# Two-node NCCL microbenchmarks: bw_probe.sh mode two (one task per GPU, 4 per node) as one srun step over NODE_A and
# NODE_B: the communicator build, the first init, send/recv between the nodes, all-reduce and all-gather.
# Usage: mbench_two.sh two     (inside the allocation, or with SLURM_JOB_ID, NODE_A and NODE_B set)
# Env: harness/site.env. Writes ${MENDSET_RUNS}/mbench: bw_probe_<tag>.json and .md, nccl_<tag>/, <tag>.step.log,
# <tag>.DONE and steps.tsv. A step with a DONE file is skipped.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P); source "$R/harness/site.env" || exit 2
B=$R/harness/mbench
O=$MENDSET_RUNS/mbench
JOB=${SLURM_JOB_ID:?SLURM_JOB_ID is not set}; : "${NODE_A:?NODE_A is not set}" "${NODE_B:?NODE_B is not set}"
STEP_S=540
mkdir -p "$O"
unset $(env | grep -o '^SLURM_[A-Z_]*' | tr '\n' ' ') 2>/dev/null
ts() { TZ=America/New_York date '+%F %T %Z'; }
row() { printf '%s\t%s\t%s\t%s\n' "$(ts)" "$1" "$2" "$3" >> "$O/steps.tsv"; }
# step <tag> <mode one|two> <nodes csv> <tasks per node>
step() {
  local tag=$1 mode=$2 nodes=$3 tpn=$4 n
  n=$(tr ',' '\n' <<< "$nodes" | wc -l)
  [ -e "$O/$tag.DONE" ] && { row "$tag" "skipped" "DONE exists"; return; }
  row "$tag" "start" "mode $mode nodes $nodes tasks per node $tpn"
  timeout $STEP_S srun --jobid=$JOB -J mbench14 --overlap -N"$n" --ntasks-per-node="$tpn" -w "$nodes" --gpus-per-node=4 \
    --gpu-bind=none --cpus-per-task=64 --cpu-bind=none --overcommit \
    bash "$B/bw_probe.sh" "$mode" "$O" "$tag" > "$O/$tag.step.log" 2>&1
  local rc=$?
  echo "rc=$rc" > "$O/$tag.DONE"
  row "$tag" "end" "rc=$rc"
}
case "${1:-}" in
  two)
    step "two_${NODE_A}_${NODE_B}" two "$NODE_A,$NODE_B" 4
    ;;
  *) echo "usage: mbench_two.sh two"; exit 2 ;;
esac
row "phase${1}" "done" ""
