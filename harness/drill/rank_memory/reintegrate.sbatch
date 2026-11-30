#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:20:00
#SBATCH --job-name=mendset-rankjoin
#SBATCH --output=work/hpg/join-%j.log
set -euo pipefail
module load cuda/12.9.1
export PATH="$PWD/work/hpg/env/bin:$PATH" PYTHONPATH="$PWD/work/builds/gptoss-rank-memory/python:$PWD"
export MENDSET_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MENDSET_PORT=$((24000+SLURM_JOB_ID%9000)) MENDSET_RUN_ID=$SLURM_JOB_ID
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$PWD/work/hpg/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions" MAX_JOBS=4
export JOIN_LOG="$PWD/work/hpg/join-$SLURM_JOB_ID"
mkdir -m 700 "$JOIN_LOG"
export GHOSTSERVE_CP_HOST="$MENDSET_HOST" GHOSTSERVE_CP_PORT="$MENDSET_PORT"
export GHOSTSERVE_LAUNCH_ID="$SLURM_JOB_ID" GHOSTSERVE_CP_WORLD=8
export GHOSTSERVE_E37=1 GHOSTSERVE_HB_AUTOTRIGGER=1 GHOSTSERVE_FAST_DEATH=1
export GHOSTSERVE_NO_REAP=1 GHOSTSERVE_MULTIMODEL=1 GHOSTSERVE_HB_DEBOUNCE_S=12
export MENDSET_DEVICE_HEALTH=1
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=b200:4 --gpu-bind=per_task:4 --kill-on-bad-exit=1 bash -c '
set -euo pipefail
python -u harness/drill/rank_memory/crossnode.py devices
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-${SLURM_JOB_ID}-XXXXXX")
trap '\''rm -rf -- "$scratch"'\'' EXIT
# FlashInfer puts JIT lock files under its workspace. Keep them node-local.
export FLASHINFER_WORKSPACE_BASE="$scratch"
export MODEL="$scratch/gpt-oss-120b"
mkdir -m 700 "$MODEL"
bash harness/drill/rank_memory/stage_model.sh "${GPTOSS_MODEL_DIR:-$PWD/work/models/gpt-oss-120b}" "$MODEL"
python -u harness/drill/rank_memory/reintegrate.py
'
