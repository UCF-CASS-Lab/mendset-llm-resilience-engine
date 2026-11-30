#!/usr/bin/env bash
# Download the URW base35 fonts (Nimbus Roman is the paper's body font) into a folder, no root needed.
# Usage: env/fonts.sh <font dir>
# Needs curl, zstd and python3. The figure scripts read the folder from --fonts or MENDSET_FONT_DIR.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <font dir>" >&2; exit 2; }
DEB=fonts-urw-base35_20200910-8_all.deb
SHA256=46e75490faa7fd6fddbc8df234d14e0f7b60ea5e98563227a24d6bf5e5008647
URLS=(
  "http://archive.ubuntu.com/ubuntu/pool/main/f/fonts-urw-base35/$DEB"
  "https://launchpad.net/ubuntu/+archive/primary/+files/$DEB"
)
command -v zstd >/dev/null || { echo "fonts.sh: zstd is needed to unpack the package" >&2; exit 2; }
mkdir -p "$1"
OUT=$(cd "$1" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
ok=0
for u in "${URLS[@]}"; do
  if timeout 300 curl -fsSL -o "$WORK/$DEB" "$u"; then ok=1; break; fi
  echo "fonts.sh: download failed from $u" >&2
done
[ $ok = 1 ] || { echo "fonts.sh: no source worked" >&2; exit 1; }
echo "$SHA256  $WORK/$DEB" | sha256sum -c --quiet - || { echo "fonts.sh: sha256 mismatch" >&2; exit 1; }
# a .deb is an ar archive: take its data.tar.zst member with the standard library
python3 - "$WORK/$DEB" "$WORK/data.tar.zst" <<'PY'
import sys
b = open(sys.argv[1], "rb").read()
assert b[:8] == b"!<arch>\n", "not an ar archive"
i = 8
while i < len(b):
    name, size = b[i:i + 16].decode().strip().rstrip("/"), int(b[i + 48:i + 58].decode())
    if name == "data.tar.zst":
        open(sys.argv[2], "wb").write(b[i + 60:i + 60 + size])
        sys.exit(0)
    i += 60 + size + (size & 1)
sys.exit("data.tar.zst not found")
PY
mkdir "$WORK/x"
zstd -dc "$WORK/data.tar.zst" | tar -x -C "$WORK/x" ./usr/share/fonts/opentype/urw-base35 ./usr/share/fonts/type1/urw-base35
cp "$WORK"/x/usr/share/fonts/opentype/urw-base35/*.otf "$WORK"/x/usr/share/fonts/type1/urw-base35/*.t1 "$OUT"/
ls "$OUT"/NimbusRoman-{Regular,Bold,Italic,BoldItalic}.otf >/dev/null
echo "fonts.sh: $(ls "$OUT" | wc -l) files in $OUT"
