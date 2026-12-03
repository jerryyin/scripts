#!/usr/bin/env bash
# fixture_audit.sh [--unread DIR]... LOG -- COMMAND [ARG...]
# Run COMMAND with the fixture-read audit hook (fixture-audit/sitecustomize.py) first on PYTHONPATH and
# FIXTURE_AUDIT_LOG=LOG (emptied first): every Python process COMMAND starts, children included, appends to
# LOG the absolute path of each file it opens whose path contains "fixtures" (any such file: a test's
# fixture, also e.g. pytest's own _pytest/fixtures.py). Then it prints on stderr
#   fixture-audit: N files read whose path contains "fixtures"
# (N the distinct regular files LOG names, symlinks resolved) and, for each --unread DIR, every regular file
# under DIR that no process read, "fixture-audit: unread PATH", then "fixture-audit: DIR: R of K files read,
# U unread". The hook replaces any other sitecustomize on the path for COMMAND's Python processes.
# Exit status: COMMAND's; 2 on a usage error.
set -euo pipefail
usage() { sed -n '2,11p' "$0" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
unread=()
while [[ $# -gt 0 && $1 == --unread ]]; do
  [[ $# -ge 2 ]] || usage
  unread+=("$(cd "$2" && pwd -P)"); shift 2
done
[[ $# -ge 3 && $2 == -- ]] || usage
LOG=$(realpath -m "$1"); shift 2
mkdir -p "$(dirname "$LOG")"
: > "$LOG"
rc=0
FIXTURE_AUDIT_LOG=$LOG PYTHONPATH="$HERE/fixture-audit${PYTHONPATH:+:$PYTHONPATH}" "$@" || rc=$?
read_set=$(sort -u "$LOG" | while IFS= read -r p; do if [[ -f $p ]]; then realpath -e "$p"; fi; done | LC_ALL=C sort -u)
count() { printf '%s' "$1" | grep -c . || true; }
echo "fixture-audit: $(count "$read_set") files read whose path contains \"fixtures\"" >&2
for dir in "${unread[@]}"; do
  all=$(find "$dir" -type f | LC_ALL=C sort)
  missing=$(LC_ALL=C comm -23 <(printf '%s\n' "$all" | grep .) <(printf '%s\n' "$read_set" | grep .) || true)
  [[ -z $missing ]] || printf '%s\n' "$missing" | sed 's/^/fixture-audit: unread /' >&2
  echo "fixture-audit: $dir: $(( $(count "$all") - $(count "$missing") )) of $(count "$all") files read, $(count "$missing") unread" >&2
done
exit "$rc"
