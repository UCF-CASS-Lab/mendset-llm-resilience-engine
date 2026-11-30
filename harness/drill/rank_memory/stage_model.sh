#!/usr/bin/env bash
# Stage only the root checkpoint and tokenizer files used by the GPT-OSS runner.
set -euo pipefail
src=${1:?checkpoint directory required}
dst=${2:?job-local directory required}
shopt -s nullglob
weights=("$src"/*.safetensors)
[[ -f "$src/config.json" && -f "$src/tokenizer.json" && ${#weights[@]} -gt 0 ]] ||
    { echo "Missing GPT-OSS checkpoint or tokenizer in $src" >&2; exit 1; }
mkdir -p "$dst"
cp -L -- "${weights[@]}" "$src"/*.json "$src"/*.jinja "$dst/"
