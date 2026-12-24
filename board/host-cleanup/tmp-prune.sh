#!/bin/bash
# Delete top-level /tmp entries that no process uses and whose files have been idle for N hours.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: tmp-prune.sh [--hours N] [--root DIR] [--dry-run]

Deletes each top-level entry of DIR (default /tmp) when no process has anything in it open or as its working
directory and none of its files was read or written for N hours (default 24). Session entries (tmux-*, ssh-*,
systemd-private-*, .*-unix, snap-private-tmp, claude-*) and entries without regular files are kept. Run as root.
EOF
}

hours=24 root=/tmp DRY_RUN=0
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
hc_lock "tmp-prune"

now=$(date +%s)
out=$(hc_run_dir tmp-prune)
echo "== $(date '+%F %T') tmp-prune $root (idle >= ${hours}h, dry run $DRY_RUN): used $(du -sk "$root" 2>/dev/null | awk '{ printf "%.1fG", $1 / 1e6 }')"
hc_open_paths "$root/" > "$out/open.txt"
find "$root" -mindepth 1 -maxdepth 1 ! -name 'tmux-*' ! -name 'ssh-*' ! -name 'systemd-private-*' ! -name '.*-unix' \
  ! -name snap-private-tmp ! -name 'claude-*' ! -name 'host-cleanup-*.lock' -print0 2>/dev/null |
  xargs -r -0 -P 16 -I{} bash -c 'hc_dir_age "$1"' _ {} |
  awk -F'\t' -v c=$((now - hours * 3600)) '$2 > 0 && $2 < c { print $3 }' |
  hc_drop_open "$out/open.txt" > "$out/delete.txt"
hc_delete "$out/delete.txt" "entries"
