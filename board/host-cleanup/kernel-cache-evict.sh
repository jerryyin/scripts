#!/bin/bash
# Evict individual Triton kernel-cache entries and comgr cache files that have been idle for N days.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: kernel-cache-evict.sh [--days N] [--dry-run] ROOT...

Under each ROOT, deletes Triton kernel-cache entries (directories named by a 52-character base32 hash) whose files
nobody read or wrote for N days (default 3), and comgr llvmcache-* files idle as long. Entries that a process has
open are kept. Triton and comgr recompile a missing entry on demand. Run as root to cover other users' caches.
EOF
}

days=3 DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --days) days=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { usage >&2; exit 2; }
hc_lock "kernel-cache-evict"

cut=$(( $(date +%s) - days * 86400 ))
out=$(hc_run_dir kernel-cache-evict)
echo "== $(date '+%F %T') kernel-cache-evict $* (idle >= ${days}d, dry run $DRY_RUN)"
find "$@" -xdev -type f -regextype posix-extended -regex '.*/[A-Z2-7]{52}/[^/]+' -printf '%A@\t%T@\t%h\n' 2>/dev/null |
  awk -F'\t' -v c=$cut '{ t = $1 > $2 ? $1 : $2; if (t > m[$3]) m[$3] = t } END { for (d in m) if (m[d] < c) print d }' > "$out/triton-idle.txt"
find "$@" -xdev -type f -name 'llvmcache-*' -printf '%A@\t%T@\t%p\n' 2>/dev/null |
  awk -F'\t' -v c=$cut '{ t = $1 > $2 ? $1 : $2 } t < c { print $3 }' > "$out/comgr-idle.txt"
: > "$out/open.txt"
for r in "$@"; do hc_open_paths "$(readlink -f "$r")/" >> "$out/open.txt"; done
hc_drop_open "$out/open.txt" < "$out/triton-idle.txt" > "$out/delete-triton.txt"
hc_drop_open "$out/open.txt" < "$out/comgr-idle.txt" > "$out/delete-comgr.txt"
hc_delete "$out/delete-triton.txt" "Triton kernel-cache entries"
hc_delete "$out/delete-comgr.txt" "comgr cache files"
