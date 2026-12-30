#!/bin/bash
# Replace byte-identical duplicate files of one owner with hard links to a single copy.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: dedup.sh [--min-mb N] [--results DAYS] [--dry-run] ROOT...

Under the ROOTs, finds files of at least N MB (default 20) that are identical byte for byte and share the disk,
owner, group and permissions, and hard-links every copy to the oldest one. Every path keeps working; only the
duplicated space is freed. Only write-once kinds qualify (model weights and tensors, datasets, archives and wheels,
shared libraries, GPU code objects, comgr cache entries, Hugging Face blobs), never under .git or build directories,
and only files unchanged for 24 hours. Sparse files (less than half their listed size on disk, such as placeholder
fixtures) are skipped: linking them frees nothing, and placeholders are often filled in place later. Each pair is
compared again right before linking. A later in-place edit of one path would show in all of them, which is why
mutable kinds are excluded. Run as root to cover other users.

With --results DAYS, a finished run's result and log files (json, jsonl, csv, tsv, log, txt, out) qualify too,
once unchanged for DAYS days and outside any git checkout: a run writes them once, but a run in progress still
appends to them, hence the longer wait than the write-once kinds' 24 hours, and in a checkout they may be tracked
files that an edit in one worktree would change in another.
EOF
}

min_mb=20 results_days=0 DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --min-mb) min_mb=$2; shift 2 ;;
    --results) results_days=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { usage >&2; exit 2; }
hc_lock "dedup"

now=$(date +%s)
out=$(hc_run_dir dedup)
state=$(dirname "$out")
echo "== $(date '+%F %T') dedup $* (>= ${min_mb}MB, results after ${results_days}d, dry run $DRY_RUN)"
kinds='\.(safetensors|bin|pt|pth|gguf|onnx|arrow|parquet|tar|tar\.gz|tgz|zip|whl|zst|body|so(\.[0-9.]+)?|a|rlib|hsaco|co|npz|npy|h5|pkl|msgpack|ckpt)$|/llvmcache-[0-9a-f]+$|/blobs/[0-9a-f]{20,}$'
rkinds='\.(json|jsonl|csv|tsv|log|txt|out)$'
find "$@" -xdev -type f -size +"${min_mb}"M -printf '%D\t%i\t%U\t%G\t%m\t%s\t%T@\t%b\t%p\n' 2>/dev/null |
  KINDS=$kinds RKINDS=$rkinds awk -F'\t' -v OFS='\t' -v n=$now -v rd="$results_days" '
    ($9 ~ ENVIRON["KINDS"] && n - $7 > 86400 || rd > 0 && $9 ~ ENVIRON["RKINDS"] && n - $7 > rd * 86400) &&
    $9 !~ /\/\.git\/|\/(build|target|_build|cmake-build[^\/]*|build-[^\/]*)\// &&
    $8 * 512 * 2 >= $6 && !seen[$1 "/" $2]++ { print $1, $2, $3, $4, $5, $6, $7, $9 }' |
  awk -F'\t' '{ key = $1 "|" $6 "|" $3 "|" $4 "|" $5; c[key]++; rows[key] = rows[key] $0 "\n" } END { for (key in c) if (c[key] > 1) printf "%s", rows[key] }' > "$out/same-size.tsv"
# Group by a hash of the first and last 2 MB, oldest first; byte-for-byte comparison happens before linking.
while IFS=$'\t' read -r dev ino uid gid mode size mt path; do
  h=$( { head -c 2097152 "$path"; tail -c 2097152 "$path"; } 2>/dev/null | md5sum | cut -c1-16)
  printf '%s|%s|%s|%s|%s|%s\t%s\t%s\t%s\n' "$dev" "$size" "$uid" "$gid" "$mode" "$h" "$mt" "$size" "$path"
done < "$out/same-size.tsv" | sort -t$'\t' -k1,1 -k2,2n > "$out/groups.tsv"

# A write-once kind may be linked after 24 hours; a result or log file only after --results DAYS, and never inside a
# git checkout, where it may be a tracked file that an edit in one worktree would then change in another.
min_age() { if [[ $1 =~ $kinds ]]; then echo 86400; else echo $((results_days * 86400)); fi; }
in_checkout() { local d; d=$(dirname "$1"); while [ "$d" != / ] && [ "$d" != . ]; do [ -e "$d/.git" ] && return 0; d=$(dirname "$d"); done; return 1; }
result_in_checkout() { [[ ! $1 =~ $kinds ]] && in_checkout "$1"; }

linked=0 bytes=0 prev="" keeper=""
while IFS=$'\t' read -r key mt size path; do
  if [ "$key" != "$prev" ]; then prev=$key; keeper=$path; continue; fi
  [ -f "$keeper" ] && [ -f "$path" ] || continue
  read -r kd ki ku kg km ks kt kb < <(stat -c '%d %i %u %g %a %s %Y %b' "$keeper")
  read -r pd pi pu pg pm ps pt pb < <(stat -c '%d %i %u %g %a %s %Y %b' "$path")
  [ "$kd" = "$pd" ] && [ "$ki" != "$pi" ] && [ "$ku" = "$pu" ] && [ "$kg" = "$pg" ] && [ "$km" = "$pm" ] && [ "$ks" = "$ps" ] || continue
  [ $((kb * 512 * 2)) -ge "$ks" ] && [ $((pb * 512 * 2)) -ge "$ps" ] || continue
  [ $((now - pt)) -gt $(min_age "$path") ] && [ $((now - kt)) -gt $(min_age "$keeper") ] || continue
  result_in_checkout "$path" || result_in_checkout "$keeper" && continue
  cmp -s "$keeper" "$path" || continue
  if [ "$DRY_RUN" = 0 ]; then
    tmp="$path.dedup-tmp.$$"
    ln "$keeper" "$tmp" && mv -f "$tmp" "$path" || continue
    printf '%s\t%s\t%s\n' "$ps" "$keeper" "$path" >> "$state/links.tsv"
  fi
  linked=$((linked + 1)); bytes=$((bytes + pb * 512))
done < "$out/groups.tsv"
echo "   $([ "$DRY_RUN" = 1 ] && echo 'dry run: would link' || echo linked) $linked files, $(awk -v b=$bytes 'BEGIN { printf "%.1f", b / 1e9 }')G; links are recorded in $state/links.tsv"
