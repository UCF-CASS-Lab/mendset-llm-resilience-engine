#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
base=${1:-$root/work/builds/gptoss-mendset}
dest=${2:-$root/work/builds/gptoss-rank-memory}
if [[ -e $dest ]]; then echo "Destination exists: $dest" >&2; exit 1; fi
expected=$(awk '$1=="gptoss-mendset"{print $2}' "$root/sglang/HASHES.tsv")
actual=$(cd "$base/python/sglang/srt" && find . -name '*.py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16)
[[ $actual == "$expected" ]]
stage=$(mktemp -d "$(dirname "$dest")/.rank-memory.XXXXXX")
cp -R "$base/." "$stage/"
chmod -R u+w "$stage"
(cd "$stage/python" && patch --batch -p1 < "$root/sglang/extensions/gptoss-rank-memory.patch")
mv -T "$stage" "$dest"
