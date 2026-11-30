#!/bin/bash
# Per-task wrapper of bw_probe.py, run by srun with one task per GPU. $1 = one|two, $2 = out dir, $3 = tag.
# one: the one-node network env (NCCL_NET_PLUGIN=none, NCCL_NET=Socket).
# two: the cross-node network env of the launch configs (NCCL_*, FI_*, LD_LIBRARY_PATH) plus GLOO_SOCKET_IFNAME.
# Env: harness/site.env (MENDSET_ENV, MENDSET_NCCL_NET_PLUGIN, MENDSET_LD_EXTRA, MENDSET_NET_IF, MENDSET_FI_PROVIDER).
set -euo pipefail
MODE="$1" OUT="$2" TAG="$3"
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../site.env"
PY=${MENDSET_ENV}/bin/python
UP=${MENDSET_ENV}/lib/python3.11/site-packages/nvidia/nccl/lib
COMMON=(NCCL_CROSS_NIC=1 NCCL_CUMEM_ENABLE=1 NCCL_DEBUG=INFO NCCL_DMABUF_ENABLE=0 NCCL_GRAPH_REGISTER=0
  NCCL_IB_DISABLE=1 NCCL_NET_GDR_LEVEL=PHB NCCL_NET_OFI_PROVIDER=${MENDSET_FI_PROVIDER} NCCL_NVLS_ENABLE=0 NCCL_PLUGIN_P2P=0
  NCCL_PROTO=^LL128 NCCL_SOCKET_IFNAME=${MENDSET_NET_IF} GLOO_SOCKET_IFNAME=${MENDSET_NET_IF}
  FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_DEFAULT_TX_SIZE=2048 FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_EAGER_SIZE=0
  FI_CXI_RDZV_GET_MIN=0 FI_CXI_RDZV_PROTO=alt_read FI_CXI_RDZV_THRESHOLD=8192 FI_CXI_RX_MATCH_MODE=hybrid
  FI_MR_CACHE_MONITOR=userfaultfd FI_PROVIDER=${MENDSET_FI_PROVIDER}
  LD_LIBRARY_PATH=$UP${MENDSET_LD_EXTRA:+:$MENDSET_LD_EXTRA})
case "$MODE" in
  one) NET=(NCCL_NET=Socket NCCL_NET_PLUGIN=none) ;;
  two) NET=(NCCL_NET=Libfabric NCCL_NET_PLUGIN=$MENDSET_NCCL_NET_PLUGIN) ;;
  *) echo "usage: bw_probe.sh one|two <out dir> <tag>" >&2; exit 2 ;;
esac
mkdir -p "$OUT/nccl_$TAG"
HEAD=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -n 1)
exec env OMP_NUM_THREADS=4 MASTER_ADDR="$HEAD" MASTER_PORT="${BWPROBE_PORT:-29871}" "${COMMON[@]}" "${NET[@]}" \
  NCCL_DEBUG_FILE="$OUT/nccl_$TAG/nccl.%h.%p.log" PYTHONUNBUFFERED=1 \
  nice -n 19 timeout 420 "$PY" "$HERE/bw_probe.py" --out "$OUT" --tag "$TAG"
