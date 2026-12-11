#!/bin/bash
# cherry_pick_list.sh LISTFILE [START_INDEX]
#   Cherry-pick, onto the current branch of the repository in the working directory, each commit of a
#   `git cherry -v UPSTREAM HEAD` list in order: a "+" line is picked with `git cherry-pick -x` and the trailer
#   "Campaign-Request: $CAMPAIGN_REQUEST" added; a "-" line (already in the base by patch) is skipped. Lines
#   1..START_INDEX (default 0) are skipped, so a rerun after a resolved conflict starts at the next line. Prints
#   "<line> ok <sha> -> <new short sha> <subject>" per pick; at a conflict prints "<line> CONFLICT <sha> <subject>"
#   and the unmerged paths, and exits 1 with the pick in progress (finish it with cherry_pick_continue.sh).
#   CAMPAIGN_REQUEST (required, the picking request's ID) is refused when unset or empty (exit 2).
# cherry_pick_list.sh --trial LISTFILE
#   Try each "+" line alone on the commit checked out at the start (the base) and keep nothing: prints
#   "<line> clean <sha> <files> files +<added> -<deleted> <subject>" or "<line> conflict <sha> regions=<R>
#   lines=<N> <files> files +<added> -<deleted> <subject>" followed by "  unmerged: <paths>" (R conflict blocks and N
#   lines inside their markers, both sides, without the "=======" separator and a diff3 base section, over the
#   unmerged files the tree holds; a modify/delete conflict counts its path, no block), or, when the pick fails with no
#   unmerged path (an empty pick, a merge commit), "<line> failed <sha> <size> <subject>" and "  git: <its first
#   message line>"; then resets to the base. Needs a clean tree; CAMPAIGN_REQUEST is not read. Exits 0.
# Tests: test_cherry_pick_glue.py. From r1-build2's pick.sh (dsv41-mi355-dep8-main-baseline round 0001).
set -uo pipefail
if [ "${1:-}" = "--trial" ]; then
  if [ $# -ne 2 ]; then echo "usage: cherry_pick_list.sh --trial LISTFILE" >&2; exit 2; fi
  if [ -n "$(git status --porcelain)" ]; then echo "cherry_pick_list.sh --trial: the tree is not clean" >&2; exit 2; fi
  base=$(git rev-parse HEAD); i=0
  while read -r sign sha rest; do
    i=$((i+1))
    [ "$sign" = "+" ] || { echo "skip $sha (already in base by patch)"; continue; }
    size=$(git show --format= --numstat "$sha" | awk '{a+=$1; d+=$2; n++} END {printf "%d files +%d -%d", n, a, d}')
    if msg=$(git cherry-pick -x "$sha" 2>&1); then
      echo "$i clean $sha $size $rest"
    else
      regions=0; lines=0; paths=$(git diff --name-only --diff-filter=U)
      for f in $paths; do
        [ -f "$f" ] || continue
        r=$(awk '/^<<<<<<< /{inb=1; bs=0; n=0; next}
                 inb && index($0, "||||||| ") == 1 {bs=1; next}
                 inb && $0 == "=======" {bs=0; next}
                 /^>>>>>>> /{if(inb){c++; t+=n}; inb=0; next}
                 {if(inb && !bs) n++} END{print c+0, t+0}' "$f")
        regions=$((regions + ${r% *})); lines=$((lines + ${r#* }))
      done
      if [ -n "$paths" ]; then
        echo "$i conflict $sha regions=$regions lines=$lines $size $rest"
        echo "  unmerged: $(echo $paths)"
      else
        echo "$i failed $sha $size $rest"
        echo "  git: $(printf '%s\n' "$msg" | head -n 1)"
      fi
      git cherry-pick --abort >/dev/null 2>&1 || true
    fi
    git reset -q --hard "$base"; git clean -qfd
  done < "$2"
  echo done; exit 0
fi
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
