#!/bin/bash
# Delete old VS Code and Cursor remote-server versions, keeping the newest and any that are running.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: vscode-prune.sh [--dry-run] [HOME_DIR...]

For each home (default: every /home/*), deletes .vscode-server and .cursor-server server versions
(cli/servers/Stable-<commit>) except the most recently modified one and any whose commit a running process uses.
The editor downloads a missing version again on its next connection. Run as root to cover other users.
EOF
}

DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || set -- /home/*
hc_lock "vscode-prune"

out=$(hc_run_dir vscode-prune)
running=$(ps -eo args | grep -oE '(Stable-|code-)[0-9a-f]{40}' | sed 's/^code-/Stable-/' | sort -u)
for h in "$@"; do
  for s in "$h/.vscode-server/cli/servers" "$h/.cursor-server/cli/servers"; do
    [ -d "$s" ] || continue
    newest=$(ls -t "$s" | grep -E '^Stable-' | head -1)
    ls "$s" | grep -E '^Stable-' | while read -r v; do
      [ "$v" = "$newest" ] && continue
      echo "$running" | grep -qx "$v" && continue
      echo "$s/$v"
    done
  done
done > "$out/delete.txt"
hc_delete "$out/delete.txt" "server versions"
