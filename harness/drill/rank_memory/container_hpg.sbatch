#!/bin/bash
#SBATCH --partition=hpg-b200
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=b200:4
#SBATCH --cpus-per-task=20
#SBATCH --mem=220G
#SBATCH --time=00:20:00
#SBATCH --job-name=mendset-oci
#SBATCH --output=work/hpg/container-%j.log
set -euo pipefail
export IMG=${MENDSET_SIF:?Set MENDSET_SIF to an absolute image path}
export SRC=${GPTOSS_MODEL_DIR:?Set GPTOSS_MODEL_DIR to the full checkpoint directory}
export RESULTS="$PWD/work/hpg/container-runs"
mkdir -p "$RESULTS"
export ACTIVE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=b200:4 --gpu-bind=per_task:4 --kill-on-bad-exit=1 bash -s <<'INNER'
set -euo pipefail
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-eval-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/tmp"
bash harness/drill/rank_memory/stage_model.sh "$SRC" "$scratch/model"
export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
export APPTAINERENV_MENDSET_NODE_INDEX="$SLURM_NODEID" APPTAINERENV_MENDSET_HOST="$ACTIVE"
export APPTAINERENV_MENDSET_PORT=$((23000+SLURM_JOB_ID%7000))
export APPTAINERENV_MENDSET_HTTP_PORT=$((32000+SLURM_JOB_ID%4000))
export APPTAINERENV_MENDSET_RUN_ID=$SLURM_JOB_ID
args=(exec --cleanenv --containall --nv --pwd /opt/mendset -B "$scratch/model:/model:ro" -B "$RESULTS:/results" -B "$scratch/tmp:/tmp" "$IMG")
apptainer "${args[@]}" python -u -m deploy.container drill
export APPTAINERENV_MENDSET_RUN_ID="$SLURM_JOB_ID-serve"
export APPTAINERENV_MENDSET_PORT=$((APPTAINERENV_MENDSET_PORT+1))
export APPTAINERENV_MENDSET_HTTP_PORT=$((APPTAINERENV_MENDSET_HTTP_PORT+1))
apptainer "${args[@]}" python -u -m deploy.container serve &
serving=$!
trap 'kill "$serving" 2>/dev/null || true; wait "$serving" || true; rm -rf -- "$scratch"' EXIT
for ((i=0;i<420;i++)); do
    kill -0 "$serving"
    test ! -f "$scratch/tmp/mendset-ready" || break
    sleep 1
done
test -f "$scratch/tmp/mendset-ready"
if [[ $SLURM_NODEID == 0 ]]; then
    port=$APPTAINERENV_MENDSET_HTTP_PORT
    out="$RESULTS/$SLURM_JOB_ID-serve/request.json"
    curl --fail --max-time 60 -sS "http://127.0.0.1:$port/generate" -H 'Content-Type: application/json' -d '{"text":"Name one planet.","sampling_params":{"max_new_tokens":8,"temperature":0}}' > "$out"
    python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["meta_info"]["completion_tokens"]>0; print("SERVE_RESPONSE_PASS", r["meta_info"]["completion_tokens"])' "$out"
    touch "$RESULTS/$SLURM_JOB_ID-serve/smoke-complete"
else
    for ((i=0;i<120;i++)); do
        test ! -f "$RESULTS/$SLURM_JOB_ID-serve/smoke-complete" || break
        sleep 1
    done
    test -f "$RESULTS/$SLURM_JOB_ID-serve/smoke-complete"
fi
INNER
