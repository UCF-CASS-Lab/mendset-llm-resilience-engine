#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:04:00
#SBATCH --output=work/hpg/device-check-%j.log
set -eu
module load cuda/12.9.1
export PATH="$PWD/work/hpg/env/bin:$PATH"
echo ORIGINAL_STEP
srun --gpu-bind=none python -u harness/drill/rank_memory/crossnode.py devices || echo ORIGINAL_STEP_FAILED
echo EXPLICIT_STEP
srun --ntasks=1 --ntasks-per-node=1 --gpus-per-task=b200:4 --gpu-bind=per_task:4 python -u harness/drill/rank_memory/crossnode.py devices
