#!/usr/bin/env bash
# base_head.sh SRC BASE HEAD OUT -- COMMAND [ARG...]
# Run COMMAND on a detached clone of SRC (a git repository: a path or a URL) at BASE, then on one at HEAD, both
# clones at the one path OUT/tree in turn, so that a tool whose output names its tree's path gives byte-comparable
# output for the two commits, and keep each side's outputs. Per side, in the order base, head: OUT/tree and every
# sibling OUT/tree.* (what a tool writes beside its tree, e.g. capture-equivalence.sh's TREE.jobs) are removed, SRC
# is cloned there (git clone --no-checkout, then git checkout --detach of the side's commit: the whole repository,
# so a tool finds its sibling files and its tree's commit), and COMMAND runs from the caller's directory with
#   BASE_HEAD_SIDE    base or head
#   BASE_HEAD_COMMIT  the side's full commit hash
#   BASE_HEAD_TREE    OUT/tree (absolute)
#   BASE_HEAD_OUT     OUT/<side> (absolute, created empty): the side's own outputs
# its stdout in OUT/<side>.out, its stderr in OUT/<side>.err and its exit status in OUT/<side>.rc; a line
# "<side> <commit> exit <status>" is printed per side. Afterwards OUT/tree is the HEAD clone. Compare the two
# sides' files (diff -r OUT/base OUT/head, cmp, or the owner's own compare, e.g. capture-equivalence.sh --compare).
# BASE and HEAD are any revisions SRC resolves. Refused (exit 2, nothing run) when OUT/base or OUT/head exists.
# Exit 0 once both sides ran (COMMAND's status is a record, not this tool's); 1 when a clone or checkout fails;
# 2 on a usage error. Tests: test_base_head.py.
set -euo pipefail
usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' >&2; exit 2; }
[[ $# -ge 6 && $5 == -- && -n $1 && -n $2 && -n $3 && -n $4 ]] || usage
SRC=$1 BASE=$2 HEAD=$3 OUT=$4
shift 5
for side in base head; do
  [[ ! -e $OUT/$side ]] || { echo "base_head.sh: $OUT/$side exists (an earlier run's outputs)" >&2; exit 2; }
done
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)
for side in base head; do
  rev=$BASE; [[ $side == head ]] && rev=$HEAD
  rm -rf "$OUT/tree" "$OUT"/tree.*
  git clone -q --no-checkout "$SRC" "$OUT/tree" || { echo "base_head.sh: cannot clone $SRC" >&2; exit 1; }
  commit=$(git -C "$OUT/tree" rev-parse --verify -q "$rev^{commit}") \
    || { echo "base_head.sh: $SRC has no commit $rev ($side)" >&2; exit 1; }
  git -C "$OUT/tree" checkout -q --detach "$commit" || { echo "base_head.sh: cannot check out $commit" >&2; exit 1; }
  mkdir "$OUT/$side"
  rc=0
  BASE_HEAD_SIDE=$side BASE_HEAD_COMMIT=$commit BASE_HEAD_TREE=$OUT/tree BASE_HEAD_OUT=$OUT/$side \
    "$@" > "$OUT/$side.out" 2> "$OUT/$side.err" || rc=$?
  echo "$rc" > "$OUT/$side.rc"
  echo "$side $commit exit $rc"
done
