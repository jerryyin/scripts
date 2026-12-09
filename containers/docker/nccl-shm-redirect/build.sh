#!/usr/bin/env bash
# Build the NCCL /dev/shm redirect shim: build.sh OUT_DIR  ->  OUT_DIR/nccl_shm_redirect.so
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: $0 OUT_DIR" >&2; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="$1"
mkdir -p "$OUT_DIR"
gcc -O2 -shared -fPIC -o "$OUT_DIR/nccl_shm_redirect.so" "$HERE/nccl_shm_redirect.c" -ldl
echo "$OUT_DIR/nccl_shm_redirect.so"
sha256sum "$OUT_DIR/nccl_shm_redirect.so" | cut -d' ' -f1
