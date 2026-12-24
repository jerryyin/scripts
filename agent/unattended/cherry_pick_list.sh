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
# cherry_pick_list.sh --trial-chain LISTFILE [CAMPAIGN_BASE]
#   Pick the "+" lines in order onto the commit checked out at the start (the base), each pick staying for the next:
#   prints "<line> clean <sha> <size> <subject>", or at a conflict "<line> conflict <sha> regions=<R> lines=<N> <size>
#   <subject>" (counted as --trial counts them) and "  unmerged: <paths>", each path prefixed "M:" when
#   CAMPAIGN_BASE..base changed it (the conflict meets the base's own changes) and "-:" when it did not (the conflict
#   comes from a commit missing from the list); without CAMPAIGN_BASE the paths are bare. The conflicted pick is then
#   redone taking its side of every conflict (`git cherry-pick -X theirs`; a modify/delete keeps the pick's file or
#   its deletion), printed as "  taken: theirs", and the chain goes on; a pick that fails with no unmerged path is
#   "failed" and skipped. Ends with "tree <tree hash after the last pick>" (with no conflict, the list applied as it
#   is) and "done", then resets to the base and keeps nothing. A dry run: a conflict taken as theirs is not a port.
#   Needs a clean tree; CAMPAIGN_REQUEST is not read. Exits 0.
# cherry_pick_list.sh --keep-paths "PATH..." LISTFILE [START_INDEX]
#   As the sequential mode, for a port that takes only the files under the given paths (directories or files,
#   space-separated, as git pathspecs): a "+" commit that changes nothing outside them is picked with
#   `git cherry-pick -x` (author kept, trailer added) and printed "<line> ok ..."; one that also changes other files
#   is ported as its hunks under the paths alone (`git diff --full-index SHA^ SHA -- PATH... | git apply -3 --index`),
#   one commit by the configured identity with the subject "<subject> [<SPLIT_LABEL> hunks]" (SPLIT_LABEL, default
#   "kept-path"), a body citing the full hash and its author and listing the files left out, and the trailer;
#   printed "<line> split <sha> -> <new short sha> <subject>"; one with no hunk under the paths is "<line> none".
#   A pick or apply that conflicts prints "<line> CONFLICT ..." and exits 1 as the sequential mode does.
# Tests: test_cherry_pick_glue.py. From r1-build2's pick.sh (dsv41-mi355-dep8-main-baseline round 0001).
set -uo pipefail
# conflict_size PATHS: "<blocks> <lines>" inside the conflict markers of the files PATHS (both sides, without the
# "=======" separator and a diff3 base section; a path the tree does not hold counts nothing).
conflict_size() {
  local regions=0 lines=0 f r
  for f in "$@"; do
    [ -f "$f" ] || continue
    r=$(awk '/^<<<<<<< /{inb=1; bs=0; n=0; next}
             inb && index($0, "||||||| ") == 1 {bs=1; next}
             inb && $0 == "=======" {bs=0; next}
             /^>>>>>>> /{if(inb){c++; t+=n}; inb=0; next}
             {if(inb && !bs) n++} END{print c+0, t+0}' "$f")
    regions=$((regions + ${r% *})); lines=$((lines + ${r#* }))
  done
  echo "$regions $lines"
}
if [ "${1:-}" = "--trial-chain" ]; then
  if [ $# -lt 2 ] || [ $# -gt 3 ]; then echo "usage: cherry_pick_list.sh --trial-chain LISTFILE [CAMPAIGN_BASE]" >&2; exit 2; fi
  if [ -n "$(git status --porcelain)" ]; then echo "cherry_pick_list.sh --trial-chain: the tree is not clean" >&2; exit 2; fi
  base=$(git rev-parse HEAD); cbase=${3:-}; i=0
  while read -r sign sha rest; do
    i=$((i+1))
    [ "$sign" = "+" ] || { echo "skip $sha (already in base by patch)"; continue; }
    size=$(git show --format= --numstat "$sha" | awk '{a+=$1; d+=$2; n++} END {printf "%d files +%d -%d", n, a, d}')
    if msg=$(git cherry-pick -x "$sha" 2>&1); then
      echo "$i clean $sha $size $rest"; continue
    fi
    paths=$(git diff --name-only --diff-filter=U)
    if [ -z "$paths" ]; then
      echo "$i failed $sha $size $rest"
      echo "  git: $(printf '%s\n' "$msg" | head -n 1)"
      git cherry-pick --abort >/dev/null 2>&1 || git reset -q --hard
      continue
    fi
    rc=$(conflict_size $paths)
    marked=""
    for f in $paths; do
      if [ -z "$cbase" ]; then marked="$marked $f"
      elif git diff --quiet "$cbase" "$base" -- "$f"; then marked="$marked -:$f"
      else marked="$marked M:$f"; fi
    done
    echo "$i conflict $sha regions=${rc% *} lines=${rc#* } $size $rest"
    echo "  unmerged:$marked"
    git cherry-pick --abort >/dev/null 2>&1 || git reset -q --hard
    if ! git cherry-pick -x -X theirs "$sha" >/dev/null 2>&1; then
      for f in $(git diff --name-only --diff-filter=U); do
        if git checkout --theirs -- "$f" 2>/dev/null; then git add -- "$f"; else git rm -q -- "$f"; fi
      done
      git -c core.editor=true cherry-pick --continue >/dev/null 2>&1 || git commit -q --allow-empty -C "$sha"
    fi
    echo "  taken: theirs"
  done < "$2"
  echo "tree $(git rev-parse 'HEAD^{tree}')"
  git reset -q --hard "$base"; git clean -qfd
  echo done; exit 0
fi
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
      paths=$(git diff --name-only --diff-filter=U)
      rc=$(conflict_size $paths); regions=${rc% *}; lines=${rc#* }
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
KEEP=""
if [ "${1:-}" = "--keep-paths" ]; then
  if [ $# -lt 3 ] || [ $# -gt 4 ] || [ -z "$2" ]; then
    echo "usage: cherry_pick_list.sh --keep-paths \"PATH...\" LISTFILE [START_INDEX]" >&2; exit 2
  fi
  KEEP=$2; shift 2
fi
if [ $# -lt 1 ] || [ $# -gt 2 ]; then echo "usage: cherry_pick_list.sh LISTFILE [START_INDEX]" >&2; exit 2; fi
# outside_paths SHA: the files SHA changes outside $KEEP, one a line
outside_paths() {
  # shellcheck disable=SC2086
  comm -23 <(git show --format= --name-only "$1" | sort -u) \
           <(git show --format= --name-only "$1" -- $KEEP | sort -u)
}
L=$1; i=0; S=${2:-0}
while read -r sign sha rest; do
  i=$((i+1)); [ "$i" -le "$S" ] && continue
  [ "$sign" = "+" ] || { echo "skip $sha (already in base by patch)"; continue; }
  if [ -n "$KEEP" ] && [ -n "$(outside_paths "$sha")" ]; then
    # shellcheck disable=SC2086
    patch=$(git diff --full-index "$sha^" "$sha" -- $KEEP)
    if [ -z "$patch" ]; then echo "$i none $sha $rest"; continue; fi
    if ! printf '%s\n' "$patch" | git apply -3 --index >/dev/null 2>&1; then
      echo "$i CONFLICT $sha $rest"; git status --short | grep -v '^M  \|^A  \|^D  ' ; exit 1
    fi
    git commit -q -F - <<MSG
$rest [${SPLIT_LABEL:-kept-path} hunks]

The ${SPLIT_LABEL:-kept-path} hunks of $sha (by $(git log -1 --format='%an <%ae>' "$sha")) taken alone: its changes under
$(printf '%s\n' $KEEP | sed 's/^/- /')
Its hunks in other files are not ported here:
$(outside_paths "$sha" | sed 's/^/- /')

Campaign-Request: $CAMPAIGN_REQUEST
MSG
    echo "$i split $sha -> $(git rev-parse --short HEAD) $rest"
  elif git cherry-pick -x "$sha" >/dev/null 2>&1; then
    git commit -q --amend --no-edit --trailer "Campaign-Request: $CAMPAIGN_REQUEST"
    echo "$i ok $sha -> $(git rev-parse --short HEAD) $rest"
  else
    echo "$i CONFLICT $sha $rest"; git status --short | grep -v '^M  \|^A  \|^D  ' ; exit 1
  fi
done < "$L"
echo done
