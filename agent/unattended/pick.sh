#!/bin/bash
# pick.sh LISTFILE START_INDEX : cherry-pick -x each listed commit in order, add the trailer; stop at a conflict
set -uo pipefail
L=$1; i=0; S=${2:-0}
while read -r sign sha rest; do
  i=$((i+1)); [ "$i" -le "$S" ] && continue
  [ "$sign" = "+" ] || { echo "skip $sha (already in base by patch)"; continue; }
  if git cherry-pick -x "$sha" >/dev/null 2>&1; then
    git commit -q --amend --no-edit --trailer "Campaign-Request: r1-build2"
    echo "$i ok $sha -> $(git rev-parse --short HEAD) $rest"
  else
    echo "$i CONFLICT $sha $rest"; git status --short | grep -v '^M  \|^A  \|^D  ' ; exit 1
  fi
done < "$L"
echo done
