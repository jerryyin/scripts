#!/bin/bash
# cont.sh SHA "NOTE": finish a conflicted cherry-pick of SHA with the adaptation note, -x line and trailer
set -euo pipefail
S=$1 N=$2
git add -u
if git diff --cached --quiet; then echo "empty after resolution"; exit 3; fi
M=$(git log -1 --format=%B "$S" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}')
GIT_EDITOR=true git -c core.editor=true cherry-pick --continue >/dev/null
printf '%s\n\nAdapted to the campaign branch (r1-build2): %s\n\n(cherry picked from commit %s)\nCampaign-Request: r1-build2\n' "$M" "$N" "$(git rev-parse "$S")" | git commit -q --amend -F -
git log -1 --format='%h %s'
