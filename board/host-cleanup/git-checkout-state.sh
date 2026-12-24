#!/bin/bash
# git-checkout-state.sh PATH — run as the checkout's owner. Prints "<verdict><TAB>PATH".
#   DELETABLE        a fresh checkout reproduces it: no uncommitted or untracked changes, HEAD is on a
#                    remote branch, no stash (checked only for a main repository: a worktree shares its
#                    main repository's stashes, which survive deleting the worktree), and every ignored
#                    file is build or cache output
#   KEEP:<reason>    anything else
set -u
r=$1
cd "$r" 2>/dev/null || { printf 'KEEP:unreadable\t%s\n' "$r"; exit 0; }
[ -n "$(git --no-optional-locks status --porcelain 2>/dev/null | head -1)" ] && { printf 'KEEP:changes\t%s\n' "$r"; exit 0; }
if [ -d .git ] && [ "$(git stash list 2>/dev/null | wc -l)" -gt 0 ]; then
  printf 'KEEP:stash\t%s\n' "$r"; exit 0
fi
[ -z "$(git for-each-ref --contains HEAD refs/remotes 2>/dev/null | head -1)" ] && { printf 'KEEP:unpushed-head\t%s\n' "$r"; exit 0; }
build_or_cache='(^|/)(build|target|_build|cmake-build[^/]*|dist|__pycache__|\.pytest_cache|\.mypy_cache|\.ruff_cache|node_modules|\.eggs|[^/]*\.egg-info|\.venv[^/]*|venv[^/]*|\.cache|\.triton[^/]*|\.tox)(/|$)|\.(pyc|pyo|so|o|a|whl)$'
other=$(git --no-optional-locks status --porcelain --ignored 2>/dev/null | awk '/^!! / { print substr($0, 4) }' | grep -vE "$build_or_cache" | head -1)
[ -n "$other" ] && { printf 'KEEP:ignored-data\t%s\n' "$r"; exit 0; }
printf 'DELETABLE\t%s\n' "$r"
