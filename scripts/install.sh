#!/usr/bin/env bash
# Build the serving environment, the base SGLang checkout and one patched tree per build.
# Usage: bash scripts/install.sh <env prefix> [<work folder>]
#   <env prefix>   new Python 3.11.15 environment (must not exist yet for the env stage)
#   <work folder>  holds the SGLang checkout (<work>/sglang) and the builds (<work>/builds/<build>/python),
#                  default <repository>/work. Set MENDSET_BUILDS=<work>/builds in harness/site.env.
# Optional environment:
#   STAGES         stages to run, default "env base builds"
#   PATCH_DIR      folder of <build>.patch files, default <repository>/sglang/patches
#   HASHES         TSV "<build> <srt hash>", default <repository>/sglang/HASHES.tsv
#   SGLANG_URL     upstream repository, default https://github.com/sgl-project/sglang.git
#   RUSTUP_TOOLCHAIN  Rust toolchain for the extensions, default stable (results were built with rustc 1.97.1)
# Needs: git, patch, a Rust toolchain from rustup, network access, and uv on PATH (else conda for
# environment-serving.yml). A build runs with PYTHONPATH=<work>/builds/<build>/python on top of the env.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PREFIX=$(realpath -m "${1:?usage: install.sh <env prefix> [<work folder>]}")
WORK=$(realpath -m "${2:-$ROOT/work}")
ENVDIR=$ROOT/env
STAGES=${STAGES:-env base builds}
PATCH_DIR=$(realpath -m "${PATCH_DIR:-$ROOT/sglang/patches}")
HASHES=${HASHES:-$ROOT/sglang/HASHES.tsv}
SGLANG_URL=${SGLANG_URL:-https://github.com/sgl-project/sglang.git}
SGLANG_COMMIT=dfaf75b1a69e1dafaed89e78273f0cef1f452dba
BASE_SRT=89b1da155f23c676   # srt hash of the unpatched commit
PY_VERSION=3.11.15
export RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-stable}
PY=$PREFIX/bin/python
fail() { echo "INSTALL_FAIL: $*" >&2; exit 1; }
stamp() { echo "STAGE $1 $2 $(date +%s)"; }
srt_hash() { (cd "$1/sglang/srt" && find . -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16); }
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has env; then
  stamp env start
  [ -e "$PREFIX" ] && fail "$PREFIX exists, remove it or pass another prefix"
  if command -v uv >/dev/null; then
    uv python install "$PY_VERSION"
    uv venv --python "$PY_VERSION" --seed "$PREFIX"
    "$PY" -m pip install pip==26.1.2 wheel==0.47.0
  else
    command -v conda >/dev/null || fail "neither uv nor conda found"
    conda env create -f "$ENVDIR/environment-serving.yml" -p "$PREFIX"
  fi
  "$PY" -c "import sys; assert sys.version.split()[0] == '$PY_VERSION', sys.version"
  # One pass without the resolver: the pin set is complete and keeps NCCL 2.30.4.
  "$PY" -m pip install --no-deps -r "$ENVDIR/requirements-serving.txt"
  "$PY" -m pip list --format=freeze | grep -- '-cu13' && fail "CUDA 13 package installed"
  stamp env end
fi

if has base; then
  stamp base start
  command -v cargo >/dev/null || fail "cargo not found, install Rust from https://rustup.rs"
  # Site compiler wrappers (for example CXX=CC) that are not on PATH break the C++ parts of the Rust build.
  for v in CC CXX; do
    if [ -n "${!v:-}" ] && ! command -v "${!v}" >/dev/null; then echo "unset $v=${!v}: not on PATH"; unset "$v"; fi
  done
  command -v "${CXX:-c++}" >/dev/null || fail "no C++ compiler (c++ or \$CXX) on PATH"
  SRC=$WORK/sglang
  [ -e "$SRC" ] && fail "$SRC exists, remove it or pass another work folder"
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$SGLANG_URL"
  git -C "$SRC" fetch -q --depth 1 origin "$SGLANG_COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD
  git -C "$SRC" apply "$ROOT/sglang/pyproject_cu12.patch"   # CUDA 12 wheel names, no source change
  got=$(srt_hash "$SRC/python"); [ "$got" = "$BASE_SRT" ] || fail "base srt hash $got, expected $BASE_SRT"
  # Editable install builds the Rust extensions (grpc, multimodal, server) in place, once.
  "$PY" -m pip install -v --no-deps --build-constraint "$ENVDIR/build-constraints.txt" -e "$SRC/python"
  for m in grpc multimodal server; do
    ls "$SRC"/python/sglang/srt/$m/_core*.so >/dev/null || fail "extension $m not built"
  done
  stamp base end
fi

if has builds; then
  stamp builds start
  SRC=$WORK/sglang
  [ -f "$HASHES" ] || fail "no hash file $HASHES"
  mapfile -t SOS < <(cd "$SRC/python" && find sglang -name '*.so' | LC_ALL=C sort)
  [ "${#SOS[@]}" -gt 0 ] || fail "no built extensions in $SRC/python, run the base stage first"
  n=0
  for p in "$PATCH_DIR"/*.patch; do
    b=$(basename "$p" .patch)
    want=$(awk -v b="$b" '$1 == b {print $2}' "$HASHES")
    [ -n "$want" ] || fail "no hash for build $b in $HASHES"
    out=$WORK/builds/$b
    [ -d "$out" ] && chmod -R u+w "$out"
    rm -rf "$out"; mkdir -p "$out"
    git -C "$SRC" archive "$SGLANG_COMMIT" python | tar -x -C "$out"
    (cd "$out/python" && patch -p1 --batch -N -s --no-backup-if-mismatch < "$p") || fail "patch $b does not apply"
    find "$out/python" -name '*.rej' -o -name '*.orig' | grep -q . && fail "patch $b left .rej or .orig files"
    for so in "${SOS[@]}"; do mkdir -p "$out/python/$(dirname "$so")"; cp -p "$SRC/python/$so" "$out/python/$so"; done
    got=$(srt_hash "$out/python")
    [ "$got" = "$want" ] || fail "build $b srt hash $got, expected $want"
    # the patched runtime reads the srt hash of the base its patches were made on from PIN_MANIFEST
    base=$(awk -v b="$b" '$1 == b {print $3}' "$ROOT/sglang/BUILDS.tsv")
    [ -n "$base" ] || fail "no base srt hash for build $b in sglang/BUILDS.tsv"
    printf 'base_srt_hash=%s\n' "$base" > "$out/PIN_MANIFEST"
    chmod -R a-w "$out"   # the run scripts refuse a build tree that can change
    tag=$(awk -v b="$b" '$1 == b {print $2}' "$ROOT/sglang/BUILDS.tsv")
    [ -n "$tag" ] && ln -sfn "$b" "$WORK/builds/$tag"
    echo "BUILD_OK $b srt=$got${tag:+ tag=$tag}"; n=$((n + 1))
  done
  echo "BUILDS_OK $n"
  stamp builds end
fi
echo "INSTALL_OK prefix=$PREFIX work=$WORK stages=\"$STAGES\""
