#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --gpus=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=180G
#SBATCH --time=00:30:00
#SBATCH --job-name=mendset-tp4-ep4
#SBATCH --output=work/hpg/gpu-%j.log
set -euo pipefail
module load cuda/12.9.1
export PATH="$PWD/work/hpg/env/bin:$PATH" PYTHONPATH="$PWD/work/builds/gptoss-rank-memory/python:$PWD"
SOURCE_MODEL=${GPTOSS_MODEL_DIR:-$PWD/work/models/gpt-oss-120b}
export XDG_CACHE_HOME="$PWD/work/hpg/cache" HF_HUB_OFFLINE=1
export MENDSET_RUN_ID=$SLURM_JOB_ID MENDSET_WEIGHT_OWNER_DIR=$(mktemp -d /tmp/mendset-XXXXXX)
export HF_HOME="$XDG_CACHE_HOME/hf" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions" MAX_JOBS=4
owners=()
cleanup() { for p in "${owners[@]}"; do kill "$p" 2>/dev/null || true; done; wait || true; rm -rf -- "$MENDSET_WEIGHT_OWNER_DIR"; }
trap cleanup EXIT
export MODEL="$MENDSET_WEIGHT_OWNER_DIR/gpt-oss-120b"
mkdir "$MODEL"
bash harness/drill/rank_memory/stage_model.sh "$SOURCE_MODEL" "$MODEL"
for r in 0 1 2 3; do
    python -m ghostserve.rank_memory "$MENDSET_WEIGHT_OWNER_DIR" "$r" "$r" "$MENDSET_RUN_ID" &
    owners+=($!)
done
for ((i=0;i<120;i++)); do
    sockets=("$MENDSET_WEIGHT_OWNER_DIR"/*.sock)
    [[ ${#sockets[@]} == 4 ]] && break
    for p in "${owners[@]}"; do kill -0 "$p"; done
    sleep 1
done
for r in 0 1 2 3; do test -S "$MENDSET_WEIGHT_OWNER_DIR/rank-$r.sock"; done
for phase in seed reuse; do
    MENDSET_WEIGHT_PHASE=$phase python -u harness/drill/rank_memory/infer.py
done
python - <<'PY'
import os,json
from pathlib import Path
p=Path(os.environ['MENDSET_WEIGHT_OWNER_DIR'])
def records(phase):
    return [json.loads((p/f'{phase}-{r}.json').read_text()) for r in range(4)]
first,second=records('seed'),records('reuse')
assert {v['ep_rank'] for v in first}==set(range(4))
assert len({v['identity']['gpu'] for v in first})==4
for a,b in zip(first,second):
    assert a['identity']==b['identity'] and a['pid']!=b['pid']
    print('RANK',a,b)
print('PASS four-GPU GPT-OSS generation with persistent norm weights')
PY
