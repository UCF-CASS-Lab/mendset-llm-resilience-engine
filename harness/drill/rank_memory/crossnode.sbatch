#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:20:00
#SBATCH --job-name=mendset-xor-two
#SBATCH --output=work/hpg/cross-%j.log
set -euo pipefail
module load cuda/12.9.1
export PATH="$PWD/work/hpg/env/bin:$PATH" PYTHONPATH="$PWD/work/builds/gptoss-rank-memory/python:$PWD"
export MENDSET_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MENDSET_PORT=$((24000+SLURM_JOB_ID%9000)) MENDSET_RUN_ID=$SLURM_JOB_ID
export HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$PWD/work/hpg/cache"
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions" MAX_JOBS=4
export MENDSET_CROSSNODE=1 MENDSET_WEIGHT_PHASE=seed
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=b200:4 --gpu-bind=per_task:4 --kill-on-bad-exit=1 bash -c '
set -euo pipefail
python -u harness/drill/rank_memory/crossnode.py devices
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-${SLURM_JOB_ID}-XXXXXX")
trap '\''rm -rf -- "$scratch"'\'' EXIT
export MENDSET_WEIGHT_OWNER_DIR="$scratch/ipc" MODEL="$scratch/gpt-oss-120b"
mkdir -m 700 "$MENDSET_WEIGHT_OWNER_DIR" "$MODEL"
bash harness/drill/rank_memory/stage_model.sh "${GPTOSS_MODEL_DIR:-$PWD/work/models/gpt-oss-120b}" "$MODEL"
python -u harness/drill/rank_memory/crossnode.py supervise
'
