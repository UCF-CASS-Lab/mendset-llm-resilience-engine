#!/bin/bash
# Fetch the datasets and models of the paper, build the YaRN overlays and the LongBench v2 token ids, check every sha256.
# Usage: fetch_data.sh <data dir> <models dir>
#   MODELS_MODE=download (default) downloads the three model revisions into <models dir> (an HF hub cache, about 270 GB),
#   verify only checks that their snapshots are complete, skip leaves them out (the token ids then need them present).
#   PY: python with transformers 5.12.1 and tokenizers 0.22.2 (default: python3 on PATH).
#   HF: the huggingface_hub CLI (default: hf on PATH). SGLANG_PYTHON: the python/ folder of the patched SGLang tree,
#   needed for the DeepSeek V4 Flash chat encoder (default: <repository>/work/builds/flash-baselines/python).
#   NPROC: tokenizer workers per run (default 4).
set -euo pipefail
DATA=$(realpath -m "${1:?usage: fetch_data.sh <data dir> <models dir>}")
MODELS=$(realpath -m "${2:?usage: fetch_data.sh <data dir> <models dir>}")
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
HF=${HF:-hf}
SGLANG_PYTHON=${SGLANG_PYTHON:-$HERE/../../work/builds/flash-baselines/python}
MODELS_MODE=${MODELS_MODE:-download}
NPROC=${NPROC:-4}
FLASH=deepseek-ai/DeepSeek-V4-Flash@60d8d70770c6776ff598c94bb586a859a38244f1
QWEN=Qwen/Qwen3-30B-A3B-Instruct-2507@0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe
GOSS=openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a
AGENTX=semianalysisai/cc-traces-weka-062126@23f152f6f0f9399a85901b89a6458def0ef16729
LBV2=zai-org/LongBench-v2@2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9
PROMPT_URL=https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/prompts/0shot.txt
unset HF_HUB_OFFLINE
mkdir -p "$DATA/longbench_v2/e39_h11" "$MODELS"

want() { awk -v f="$2" '$2 == f {print $1}' "$HERE/$1"; }
ok() { [ -f "$1/$3" ] && [ "$(sha256sum < "$1/$3" | cut -c1-64)" = "$(want "$2" "$3")" ]; }
snap() { local r=${1%@*}; echo "$MODELS/models--${r//\//--}/snapshots/${1#*@}"; }

echo "== datasets"
ok "$DATA" data.sha256 agentx_cc_traces/traces.jsonl ||
  "$HF" download "${AGENTX%@*}" --repo-type dataset --revision "${AGENTX#*@}" --local-dir "$DATA/agentx_cc_traces"
ok "$DATA" data.sha256 "longbench_v2/datasets--zai-org--LongBench-v2/snapshots/${LBV2#*@}/data.json" ||
  HF_HUB_CACHE="$DATA/longbench_v2" "$HF" download "${LBV2%@*}" --repo-type dataset --revision "${LBV2#*@}"
ok "$DATA" data.sha256 longbench_v2/0shot.txt || curl -fsSL --retry 3 "$PROMPT_URL" -o "$DATA/longbench_v2/0shot.txt"

echo "== models ($MODELS_MODE)"
for m in "$FLASH" "$QWEN" "$GOSS"; do
  case $MODELS_MODE in
    download) ex=(); [ "$m" = "$GOSS" ] && ex=(--exclude 'original/*' --exclude 'metal/*')   # unused weight copies
              HF_HUB_CACHE="$MODELS" "$HF" download "${m%@*}" --revision "${m#*@}" "${ex[@]}" > /dev/null ;;
    verify) # config.json and every weight file that the index names, and no partial download
            "$PY" -I -c 'import json, os, sys
s = sys.argv[1]; i = os.path.join(s, "model.safetensors.index.json")
assert os.path.isfile(os.path.join(s, "config.json")), "no config.json"
assert os.path.isfile(i), "no model.safetensors.index.json"
w = set(json.load(open(i))["weight_map"].values())
assert w, "the weight index names no file"
miss = sorted(f for f in w if not os.path.isfile(os.path.join(s, f)))
assert not miss, "missing %d weight files, first %s" % (len(miss), miss[0] if miss else "")' "$(snap "$m")" &&
              ! ls "$(dirname "$(dirname "$(snap "$m")")")/blobs/" 2>/dev/null | grep -q incomplete ||
              { echo "FAIL: $m is missing or incomplete in $MODELS"; exit 1; } ;;
    skip) ;;
  esac
  # The servers load each model by name with HF_HUB_OFFLINE=1, which reads refs/main. A download at a commit writes no ref.
  ref="$(dirname "$(dirname "$(snap "$m")")")/refs/main"
  if [ "$MODELS_MODE" = skip ]; then :
  elif [ ! -e "$ref" ]; then mkdir -p "$(dirname "$ref")" && printf '%s' "${m#*@}" > "$ref" && echo "wrote $ref"
  elif [ "$(cat "$ref")" != "${m#*@}" ]; then
    echo "FAIL: $ref names $(cat "$ref"), not the pinned revision ${m#*@}: the servers would load that other revision"; exit 1
  fi
done

echo "== YaRN overlays"
overlay() {
  if [ -f "$MODELS/$1/config.json" ]; then echo "kept $MODELS/$1"
  elif [ -e "$MODELS/$1" ]; then echo "FAIL: $MODELS/$1 is an incomplete overlay, remove it and run again"; exit 1; else
    "$PY" -I "$HERE/make_overlay.py" "$(snap "$2")" "$HERE/$3" "$MODELS/$1"; fi
}
overlay Qwen3-30B-A3B-Instruct-2507-yarn1m "$QWEN" qwen3_30b_yarn1m.json
overlay gpt-oss-120b-yarn1m "$GOSS" gpt_oss_120b_yarn1m.json

echo "== LongBench v2 token ids"
LB="$DATA/longbench_v2"
tokens() {
  ok "$DATA" data.sha256 "longbench_v2/e39_h11/$2.u32" && { echo "kept $2.u32"; return; }
  rm -f "$LB/e39_h11/$2.u32" "$LB/e39_h11/$2.counts.json"
  (cd / && CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$SGLANG_PYTHON" \
     "$PY" "$HERE/lb_tok.py" "$1" --data "$LB/datasets--zai-org--LongBench-v2/snapshots/${LBV2#*@}/data.json" \
       --template "$LB/0shot.txt" --tokenizer "$3" --out "$LB/e39_h11" --nproc "$NPROC")
}
tokens fl lbv2_fl_h12 "$(snap "$FLASH")"
tokens q30 lbv2_q30_h12 "$MODELS/Qwen3-30B-A3B-Instruct-2507-yarn1m"
tokens goss lbv2_goss_h15 "$(snap "$GOSS")"
tokens goss512k lbv2_goss512k_h15 "$(snap "$GOSS")"

echo "== sha256 checks"
(cd "$DATA" && sha256sum -c "$HERE/data.sha256")
(cd "$MODELS" && sha256sum -c "$HERE/models.sha256")
echo "fetch_data: all checks passed"
