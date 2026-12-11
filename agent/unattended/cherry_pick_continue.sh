#!/bin/bash
# cherry_pick_continue.sh SHA "NOTE"
#   Finish a conflicted `git cherry-pick` of SHA (as cherry_pick_list.sh leaves it) once its files are resolved:
#   stage the tracked files (`git add -u`), continue the pick, and set the commit's message to SHA's own message
#   followed by "Adapted to the campaign branch ($CAMPAIGN_REQUEST): NOTE", the -x line "(cherry picked from commit
#   <SHA's full hash>)" and the trailer "Campaign-Request: $CAMPAIGN_REQUEST". Prints the new commit's short hash and
#   subject. Exit 3, the pick left in progress, when the resolution leaves nothing to commit (an empty pick:
#   `git cherry-pick --skip` it). CAMPAIGN_REQUEST (required, the picking request's ID) is refused when unset or
#   empty (exit 2).
# Tests: test_cherry_pick_glue.py. From r1-build2's cont.sh (dsv41-mi355-dep8-main-baseline round 0001).
set -euo pipefail
if [ -z "${CAMPAIGN_REQUEST:-}" ]; then echo "cherry_pick_continue.sh: set CAMPAIGN_REQUEST to the picking request's ID" >&2; exit 2; fi
if [ $# -ne 2 ]; then echo "usage: cherry_pick_continue.sh SHA NOTE" >&2; exit 2; fi
S=$1 N=$2
git add -u
if git diff --cached --quiet; then echo "empty after resolution"; exit 3; fi
M=$(git log -1 --format=%B "$S" | sed -e :a -e '/^\n*$/{$d;N;ba' -e '}')
GIT_EDITOR=true git -c core.editor=true cherry-pick --continue >/dev/null
printf '%s\n\nAdapted to the campaign branch (%s): %s\n\n(cherry picked from commit %s)\nCampaign-Request: %s\n' \
  "$M" "$CAMPAIGN_REQUEST" "$N" "$(git rev-parse "$S")" "$CAMPAIGN_REQUEST" | git commit -q --amend -F -
git log -1 --format='%h %s'
