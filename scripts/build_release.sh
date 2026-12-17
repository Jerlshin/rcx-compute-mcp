#!/bin/sh
# Build a clean, deterministic release archive and SHA-256 checksum manifest.
#
# Usage:
#   ./scripts/build_release.sh v1.1.0 [git-ref]
#
# Output:
#   dist/rcx-v1.1.0.tar.gz
#   dist/SHA256SUMS.txt
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
cd -- "$root"

tag=${1:-}
ref=${2:-HEAD}

if [ -z "$tag" ]; then
  ver=$(python3 -c 'import re; m=re.search(r"__version__\s*=\s*\"([^\"]+)\"", open("src/rcx/__init__.py").read()); print(m.group(1))')
  tag="v$ver"
fi

case "$tag" in
  v[0-9]*.[0-9]*.[0-9]*) ;;
  *) echo "build_release: tag must follow SemVer vX.Y.Z (got: $tag)" >&2; exit 2 ;;
esac

code_ver=$(python3 -c 'import re; m=re.search(r"__version__\s*=\s*\"([^\"]+)\"", open("src/rcx/__init__.py").read()); print(m.group(1))')
expected_ver=${tag#v}
if [ "$code_ver" != "$expected_ver" ]; then
  echo "build_release: version mismatch: tag=$tag expects $expected_ver, src/rcx/__init__.py has $code_ver" >&2
  exit 1
fi

python3 scripts/privacy_check.py
for f in install.sh bin/rcx bin/colab scripts/build_release.sh; do
  sh -n "$f"
done

mkdir -p dist
prefix="rcx-$tag"
archive="dist/$prefix.tar.gz"
sums="dist/SHA256SUMS.txt"

git archive --format=tar.gz --prefix="$prefix/" -o "$archive" "$ref"

# Verify archive contents: required files present, zero local secrets/config.
listing=$(tar -tzf "$archive")
printf '%s\n' "$listing" | grep -qx "$prefix/install.sh" || { echo "build_release: missing install.sh in archive" >&2; exit 1; }
printf '%s\n' "$listing" | grep -qx "$prefix/bin/rcx" || { echo "build_release: missing bin/rcx in archive" >&2; exit 1; }
printf '%s\n' "$listing" | grep -qx "$prefix/src/rcx/__init__.py" || { echo "build_release: missing src/rcx/__init__.py in archive" >&2; exit 1; }
if printf '%s\n' "$listing" | grep -Eq "(^|/)(config\.toml|state/|runs/|venv/|\.env)"; then
  echo "build_release: forbidden local/secret file detected in archive!" >&2
  exit 1
fi

if command -v shasum >/dev/null 2>&1; then
  (cd dist && shasum -a 256 "$prefix.tar.gz" > SHA256SUMS.txt)
elif command -v sha256sum >/dev/null 2>&1; then
  (cd dist && sha256sum "$prefix.tar.gz" > SHA256SUMS.txt)
else
  echo "build_release: neither shasum nor sha256sum found" >&2
  exit 1
fi

echo "build_release: built $archive"
cat "$sums"
