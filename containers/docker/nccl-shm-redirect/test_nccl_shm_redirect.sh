#!/usr/bin/env bash
# No-GPU, no-RCCL test of nccl_shm_redirect.so: two processes share a 41,288,064-byte segment that the shim
# redirects out of /dev/shm; unlink removes it; a /dev/shm path not starting /dev/shm/nccl- is untouched.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIZE=41288064
W="$(mktemp -d)"
CPID=""
cleanup() { [ -z "$CPID" ] || kill "$CPID" 2>/dev/null || true; rm -rf "$W"; }
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

"$HERE/build.sh" "$W/lib"
gcc -O0 -U_FORTIFY_SOURCE -o "$W/shm_helper" "$HERE/shm_helper.c"
SO="$W/lib/nccl_shm_redirect.so"
RDIR="$W/redirect"; mkdir -p "$RDIR"
export NCCL_SHM_REDIRECT_DIR="$RDIR"
run() { LD_PRELOAD="$SO" "$W/shm_helper" "$@"; }

# --- process 1: creator, kept alive on a fifo while process 2 reads
mkfifo "$W/go"
run create /dev/shm/nccl-XXXXXX "$SIZE" < "$W/go" > "$W/name" &
CPID=$!
exec 7> "$W/go"   # holds the fifo open; closing fd 7 lets the creator exit
for _ in $(seq 100); do [ -s "$W/name" ] && break; kill -0 "$CPID" 2>/dev/null || fail "creator died"; sleep 0.2; done
NAME="$(cat "$W/name")"
echo "creator name: $NAME"
case "$NAME" in /dev/shm/nccl-??????) ;; *) fail "name '$NAME' does not keep the /dev/shm/nccl-XXXXXX form";; esac
BASE="${NAME#/dev/shm/}"

# redirected file exists with the full size; nothing created under /dev/shm
[ -f "$RDIR/$BASE" ] || fail "no $RDIR/$BASE"
[ "$(stat -c %s "$RDIR/$BASE")" = "$SIZE" ] || fail "redirected size $(stat -c %s "$RDIR/$BASE") != $SIZE"
[ ! -e "$NAME" ] || fail "$NAME exists under /dev/shm"
[ -z "$(find /dev/shm -maxdepth 1 -name "$BASE" 2>/dev/null)" ] || fail "$BASE listed under /dev/shm"
echo "ok: $RDIR/$BASE has $SIZE bytes; $NAME absent from /dev/shm"

# --- process 2: reader maps the same name and checks the creator's pattern
run read "$NAME" "$SIZE" | tee "$W/read.out"
grep -q "read ok $SIZE bytes" "$W/read.out" || fail "reader did not confirm the pattern"
run access "$NAME" || fail "access($NAME) failed through the shim"
echo "ok: second process mapped the same $SIZE-byte segment and read the pattern; access() sees it"

# --- unlink removes the redirected file
run unlink "$NAME"
[ ! -e "$RDIR/$BASE" ] || fail "unlink left $RDIR/$BASE"
if run access "$NAME"; then fail "access($NAME) still succeeds after unlink"; fi
[ ! -e "$NAME" ] || fail "$NAME appeared under /dev/shm"
echo "ok: unlink($NAME) removed the redirected file"
exec 7>&-; wait "$CPID"; CPID=""

# --- a path outside /dev/shm/nccl- is untouched
OTHER="$(run tiny /dev/shm/other-XXXXXX)"
trap 'rm -f "$OTHER"; cleanup' EXIT
case "$OTHER" in /dev/shm/other-??????) ;; *) fail "other name '$OTHER'";; esac
[ -f "$OTHER" ] || fail "$OTHER not created under /dev/shm"
[ -z "$(ls -A "$RDIR")" ] || fail "redirect dir not empty after the other path: $(ls "$RDIR")"
run access "$OTHER" || fail "access($OTHER) failed"
run unlink "$OTHER"
[ ! -e "$OTHER" ] || fail "unlink did not remove $OTHER"
echo "ok: $OTHER created, found and removed in /dev/shm; redirect dir untouched"

# --- without NCCL_SHM_REDIRECT_DIR the shim is a pass-through (a nccl- name is NOT redirected)
unset NCCL_SHM_REDIRECT_DIR
if LD_PRELOAD="$SO" "$W/shm_helper" access /dev/shm/nccl-doesnotexist; then fail "unexpected access success"; fi
echo "ok: without NCCL_SHM_REDIRECT_DIR the shim passes paths through"
echo "PASS"
