#!/bin/bash
# cherry_pick_list.sh LISTFILE [START_INDEX]
#   Cherry-pick, onto the current branch of the repository in the working directory, each commit of a
#   `git cherry -v UPSTREAM HEAD` list in order: a "+" line is picked with `git cherry-pick -x` and the trailer
#   "Campaign-Request: $CAMPAIGN_REQUEST" added; a "-" line (already in the base by patch) is skipped. Lines
#   1..START_INDEX (default 0) are skipped, so a rerun after a resolved conflict starts at the next line. Prints
#   "<line> ok <sha> -> <new short sha> <subject>" per pick; at a conflict prints "<line> CONFLICT <sha> <subject>"
#   and the unmerged paths, and exits 1 with the pick in progress (finish it with cherry_pick_continue.sh).
#   CAMPAIGN_REQUEST (required, the picking request's ID) is refused when unset or empty (exit 2).
# Tests: test_cherry_pick_glue.py. From r1-build2's pick.sh (dsv41-mi355-dep8-main-baseline round 0001).
set -uo pipefail
if [ -z "${CAMPAIGN_REQUEST:-}" ]; then echo "cherry_pick_list.sh: set CAMPAIGN_REQUEST to the picking request's ID" >&2; exit 2; fi
if [ $# -lt 1 ] || [ $# -gt 2 ]; then echo "usage: cherry_pick_list.sh LISTFILE [START_INDEX]" >&2; exit 2; fi
L=$1; i=0; S=${2:-0}
while read -r sign sha rest; do
  i=$((i+1)); [ "$i" -le "$S" ] && continue
  [ "$sign" = "+" ] || { echo "skip $sha (already in base by patch)"; continue; }
  if git cherry-pick -x "$sha" >/dev/null 2>&1; then
    git commit -q --amend --no-edit --trailer "Campaign-Request: $CAMPAIGN_REQUEST"
    echo "$i ok $sha -> $(git rev-parse --short HEAD) $rest"
  else
    echo "$i CONFLICT $sha $rest"; git status --short | grep -v '^M  \|^A  \|^D  ' ; exit 1
  fi
done < "$L"
echo done
