#!/usr/bin/env bash
# series_files_check.sh REPO BASE FINAL SIDE [SIDE...]
#   Check a promotion of patch series file by file. Each SIDE is a commit or tree of REPO holding one series (or
#   the branch's own commits) on BASE; FINAL is the promoted result. For every path some SIDE or FINAL changes
#   against BASE it prints one Markdown row: the path, the sides that change it, and what FINAL's blob equals:
#     its side                  one side changes the path and FINAL has that side's blob (or both delete it)
#     the clean 3-way merge     several sides change it, `git merge-file` merges them in SIDE order without a
#                               conflict (a path a side adds merges against an empty base) and FINAL has the result
#     the same blob             several sides change it to the same blob (or all delete it) and FINAL has it
#     conflict (resolved)       the sides' merge conflicts (a modify/delete counts): resolved by hand, not checked
#     DIFFERS ...               FINAL matches neither; or "changed by: (none)" when FINAL changes a path no side
#                               changes; or a mode-only change FINAL does not carry
#   then one summary line "paths N, its side S, merged M, same B, conflicts C, differ D". Exit 0 when nothing
#   DIFFERS, 1 when something does, 2 on a usage error or a revision REPO does not have. Read-only: the merges
#   run on temporary files (git merge-file, git hash-object without -w); nothing is written to REPO.
# Tests: test_series_files_check.py. From r3-ts-promote's series_files_check.sh (dsv41-mi355-dep8-top3 round 0003).
set -euo pipefail
if [ $# -lt 4 ]; then
  echo "usage: series_files_check.sh REPO BASE FINAL SIDE [SIDE...]" >&2; exit 2
fi
repo=$1 base=$2 final=$3; shift 3
sides=("$@")
for r in "$base" "$final" "${sides[@]}"; do
  if ! git -C "$repo" rev-parse -q --verify "$r^{tree}" >/dev/null; then
    echo "series_files_check.sh: $repo has no commit or tree $r" >&2; exit 2
  fi
done
blob() { git -C "$repo" rev-parse -q --verify "$1:$2" 2>/dev/null || echo none; }
mode() { git -C "$repo" ls-tree "$1" -- "$2" | awk '{print $1}'; }
content() {  # REV PATH OUT: the blob's bytes, or an empty file when REV lacks PATH
  if [ "$(blob "$1" "$2")" = none ]; then : > "$3"; else git -C "$repo" cat-file blob "$(blob "$1" "$2")" > "$3"; fi
}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
{ for s in "${sides[@]}" "$final"; do git -C "$repo" diff --no-renames --name-only "$base" "$s"; done; } | sort -u \
  > "$tmp/paths"
bad=0 n=0 n_side=0 n_merge=0 n_same=0 n_conf=0 n_diff=0
printf '| path | changed by | final equals |\n|---|---|---|\n'
while IFS= read -r p; do
  n=$((n+1))
  b=$(blob "$base" "$p"); f=$(blob "$final" "$p")
  ch=()
  for s in "${sides[@]}"; do
    if [ "$(blob "$s" "$p")" != "$b" ] || [ "$(mode "$s" "$p")" != "$(mode "$base" "$p")" ]; then ch+=("$s"); fi
  done
  if [ ${#ch[@]} -eq 0 ]; then
    v="DIFFERS: no side changes it"; who="(none)"
  else
    who="${ch[*]}"
    blobs=$(for s in "${ch[@]}"; do blob "$s" "$p"; done | sort -u)
    if [ ${#ch[@]} -eq 1 ] || [ "$(printf '%s\n' "$blobs" | wc -l)" -eq 1 ]; then
      want=$(blob "${ch[0]}" "$p")
      if [ ${#ch[@]} -eq 1 ]; then ok="its side"; else ok="the same blob"; fi
      if [ "$f" != "$want" ]; then v="DIFFERS from its side"
      elif [ "$f" != none ] && [ "$(mode "$final" "$p")" != "$(mode "${ch[0]}" "$p")" ]; then v="DIFFERS from its side's mode"
      else v=$ok; fi
    elif printf '%s\n' "$blobs" | grep -qx none; then
      v="conflict (resolved)"   # one side deletes, another changes: modify/delete
    else
      content "$base" "$p" "$tmp/base"; content "${ch[0]}" "$p" "$tmp/acc"
      v=""
      for s in "${ch[@]:1}"; do
        content "$s" "$p" "$tmp/other"
        if ! git merge-file -q "$tmp/acc" "$tmp/base" "$tmp/other"; then v="conflict (resolved)"; break; fi
      done
      if [ -z "$v" ]; then
        if [ "$f" = "$(git hash-object "$tmp/acc")" ]; then v="the clean 3-way merge"; else v="DIFFERS from the clean merge"; fi
      fi
    fi
  fi
  case $v in
    "its side") n_side=$((n_side+1)) ;;
    "the same blob") n_same=$((n_same+1)) ;;
    "the clean 3-way merge") n_merge=$((n_merge+1)) ;;
    "conflict (resolved)") n_conf=$((n_conf+1)) ;;
    *) n_diff=$((n_diff+1)); bad=1 ;;
  esac
  printf '| `%s` | %s | %s |\n' "$p" "$who" "$v"
done < "$tmp/paths"
echo "paths $n, its side $n_side, merged $n_merge, same $n_same, conflicts $n_conf, differ $n_diff"
exit $bad
