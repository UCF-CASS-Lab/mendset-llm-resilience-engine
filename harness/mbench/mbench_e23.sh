#!/bin/bash
# Cross-node NCCL probes (xnode_nccl_probes.py) under the network env of bw_probe.sh mode two: probe B (host memory on
# one node to a GPU on the other), probe C (revoke, shrink and grow with one rank replaced, 4 members), probe A (a
# cross-node grow). One srun step per probe over NODE_A and NODE_B.
# Usage: mbench_e23.sh     (inside the allocation, or with SLURM_JOB_ID, NODE_A and NODE_B set)
# Env: harness/site.env. Writes ${MENDSET_RUNS}/mbench/e23 (coord_<probe>/, probe_<probe>.log) and steps.tsv rows.
set -u
R=$(cd "$(dirname "$0")/../.." && pwd -P); source "$R/harness/site.env" || exit 2
O=$MENDSET_RUNS/mbench
E=$O/e23
JOB=${SLURM_JOB_ID:?SLURM_JOB_ID is not set}
NODES=${NODE_A:?NODE_A is not set},${NODE_B:?NODE_B is not set}
PROBE_S=480
PY=${MENDSET_ENV}/bin/python
UP=${MENDSET_ENV}/lib/python3.11/site-packages/nvidia/nccl/lib
mkdir -p "$E"
unset $(env | grep -o '^SLURM_[A-Z_]*' | tr '\n' ' ') 2>/dev/null
ts() { TZ=America/New_York date '+%F %T %Z'; }
row() { printf '%s\t%s\t%s\t%s\n' "$(ts)" "$1" "$2" "$3" >> "$O/steps.tsv"; }
until grep -q -E $'\tphaseB\t(done|not run)' "$O/steps.tsv"; do
  break
  sleep 20
done
export NCCL_CROSS_NIC=1 NCCL_CUMEM_ENABLE=1 NCCL_DMABUF_ENABLE=0 NCCL_GRAPH_REGISTER=0 NCCL_IB_DISABLE=1 \
  NCCL_NET_GDR_LEVEL=PHB NCCL_NET_OFI_PROVIDER=${MENDSET_FI_PROVIDER} NCCL_NVLS_ENABLE=0 NCCL_PLUGIN_P2P=0 NCCL_PROTO=^LL128 \
  NCCL_SOCKET_IFNAME=${MENDSET_NET_IF} GLOO_SOCKET_IFNAME=${MENDSET_NET_IF} FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_DEFAULT_TX_SIZE=2048 \
  FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_EAGER_SIZE=0 FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_PROTO=alt_read \
  FI_CXI_RDZV_THRESHOLD=8192 FI_CXI_RX_MATCH_MODE=hybrid FI_MR_CACHE_MONITOR=userfaultfd FI_PROVIDER=${MENDSET_FI_PROVIDER} \
  LD_LIBRARY_PATH=$UP${MENDSET_LD_EXTRA:+:$MENDSET_LD_EXTRA} \
  NCCL_NET=Libfabric NCCL_NET_PLUGIN=$MENDSET_NCCL_NET_PLUGIN NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
probe() {  # probe nranks tasks_per_node
  local p=$1 n=$2 tpn=$3 coord=$E/coord_$1 log=$E/probe_$1.log rc agg
  [ -e "$coord" ] && { row "e23_$p" "skipped" "coord folder exists"; return; }
  mkdir -p "$coord"
  row "e23_$p" "start" "nodes $NODES nranks $n tasks per node $tpn"
  timeout -k 30 $PROBE_S srun --jobid=$JOB -J mbench14e23 --time=9 --overlap ${MENDSET_SRUN_MPI:+--mpi=$MENDSET_SRUN_MPI} -N2 -w "$NODES" \
    --ntasks-per-node="$tpn" -n"$n" --gpus-per-node=4 --gpu-bind=none --overcommit --cpus-per-task=1 --distribution=block \
    nice -n 19 "$PY" "$R/harness/lib/xnode_nccl_probes.py" --probe "$p" --coord "$coord" > "$log" 2>&1
  rc=$?
  timeout 120 "$PY" "$R/harness/lib/xnode_nccl_probes.py" --aggregate --probe "$p" --coord "$coord" --nranks "$n" >> "$log" 2>&1
  agg=$?
  grep -qiE 'Selected provider is cxi|GPU Direct RDMA Enabled|via NET/Libfabric' "$log" || agg=9
  row "e23_$p" "end" "srun rc=$rc aggregate rc=$agg (9: no CXI or RDMA transport line in the log)"
}
probe B 2 1
probe C 4 2
probe A 2 1
row e23 "done" ""
