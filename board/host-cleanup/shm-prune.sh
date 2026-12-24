#!/bin/bash
# Free host memory: delete /dev/shm entries that no process uses and whose files have been idle for N hours.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: shm-prune.sh [--hours N] [--root DIR] [--dry-run]

Deletes each top-level entry of DIR (default /dev/shm) of at least 1 MB when no process has anything in it open,
memory-mapped or as its working directory, and none of its files was read or written for N hours (default 6).
An entry without regular files is kept, since its age cannot be judged. Run as root to see every process.
EOF
}

hours=6 root=/dev/shm DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --hours) hours=$2; shift 2 ;;
    --root) root=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
root=$(readlink -f "$root")
hc_lock "shm-prune"

now=$(date +%s)
out=$(hc_run_dir shm-prune)
echo "== $(date '+%F %T') shm-prune $root (idle >= ${hours}h, dry run $DRY_RUN): used $(df -h "$root" | awk 'NR==2 { print $3 }'), memory available $(free -g | awk '/^Mem/ { print $7 }')G"
hc_open_paths "$root/" > "$out/open.txt"
find "$root" -mindepth 1 -maxdepth 1 -print0 2>/dev/null | xargs -r -0 -P 16 -I{} bash -c 'hc_dir_age "$1"' _ {} |
  awk -F'\t' -v c=$((now - hours * 3600)) '$2 > 0 && $2 < c && $1 >= 1024 { print $3 }' |
  hc_drop_open "$out/open.txt" > "$out/delete.txt"
hc_delete "$out/delete.txt" "entries"
echo "   after: used $(df -h "$root" | awk 'NR==2 { print $3 }'), memory available $(free -g | awk '/^Mem/ { print $7 }')G"
