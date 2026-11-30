#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=work/hpg/build-%j.log
set -euo pipefail
base=$PWD/work/hpg
[[ ! -e $base/env && ! -e work/sglang ]] || { echo "Use an unbuilt checkout for setup" >&2; exit 1; }
# Keep linker outputs on node-local storage. Only the installed runtime is shared.
export CARGO_TARGET_DIR
CARGO_TARGET_DIR=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/mendset-cargo-XXXXXXXX")
trap 'rm -rf -- "$CARGO_TARGET_DIR"' EXIT
export CARGO_BUILD_JOBS=$SLURM_CPUS_PER_TASK
command -v uv >/dev/null || { echo "Install uv and add it to PATH before submitting" >&2; exit 1; }
export UV_CACHE_DIR=$base/uv-cache UV_PYTHON_INSTALL_DIR=$base/python PIP_CACHE_DIR=$base/pip-cache CARGO_HOME=$base/cargo RUSTUP_HOME=$base/rustup
uv python install 3.11.15
uv venv --seed --python 3.11.15 "$base/env"
python3 - "$base" <<'PY'
import json,sys,urllib.request
from pathlib import Path
from urllib.parse import unquote
text=Path("env/requirements-serving.txt").read_text()
for line in text.splitlines():
    if "_aarch64.whl" not in line: continue
    name,url=line.split(" @ ")
    url=url.split("#")[0].replace("aarch64.whl","x86_64.whl")
    tag=url.split("/")[-2]
    assets=json.load(urllib.request.urlopen("https://api.github.com/repos/sgl-project/whl/releases/tags/"+tag))["assets"]
    asset=next(a for a in assets if unquote(a["browser_download_url"])==url)
    digest=asset["digest"].split("sha256:")[1]
    text=text.replace(line,name+" @ "+asset["browser_download_url"]+"#sha256="+digest)
Path(sys.argv[1],"requirements-x86.txt").write_text(text)
PY
uv pip install --python "$base/env/bin/python" --no-deps --index-strategy unsafe-best-match -r "$base/requirements-x86.txt"
curl -fsSL https://sh.rustup.rs -o "$base/rustup-init.sh"
export RUSTUP_TOOLCHAIN=1.100.0
sh "$base/rustup-init.sh" -y --no-modify-path --profile minimal --default-toolchain "$RUSTUP_TOOLCHAIN"
export PATH="$CARGO_HOME/bin:$PATH"
module load cuda/12.9.1
mkdir -p "$base/patches"
ln -sf "$PWD/sglang/patches/gptoss-mendset.patch" "$base/patches/"
STAGES='base builds' PATCH_DIR="$base/patches" bash scripts/install.sh "$base/env" "$PWD/work"

bash scripts/build_gptoss_rank_memory.sh
