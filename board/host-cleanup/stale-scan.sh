#!/bin/bash
# Report (and with --delete, remove) cache, build, environment and temp directories by how long they have been idle.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: stale-scan.sh [--delete] [--min-mb N] [ROOT...]

Finds directories named like caches (.cache, cache, kernel caches, ccache), builds (build, target, _build,
cmake-build-*), Python environments (venv*, .venv*, *-venv, *_venv) and temp space (tmp, .tmp, scratch, shm) of at
least N MB (default 200) under each ROOT (default: every /home/*/ and /data/*/), and prints size, idle days and
category. Idle time comes from files under 10 MB (larger files are what one-off scans read, and those reads would
make them look used), falling back to all files when there are none.

With --delete, removes those idle past their category's limit, unless a process has something in them open:
kernel caches 3 days, temp 3 days, builds 7 days, caches 7 days, environments 14 days. A home's own ~/.cache is not
removed whole: only its pip, uv, comgr, ccache, go-build, pre-commit, torch_extensions, triton, huggingface and
aiperf subdirectories.
EOF
}

delete=0 min_mb=200
while [ $# -gt 0 ]; do
  case $1 in
    --delete) delete=1; shift ;;
    --min-mb) min_mb=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || set -- /home/*/ /data/*/
hc_lock "stale-scan"

scan_one() {  # one directory -> size_kb, last use (small files, falling back to all), category, path
  local d=$1 s t c
  s=$(du -sk "$d" 2>/dev/null | cut -f1)
  [ "${s:-0}" -lt "$MIN_KB" ] && return
  t=$(find "$d" -type f -size -10M -printf '%A@\n%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  [ -z "$t" ] && t=$(find "$d" -type f -printf '%A@\n%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  case $(basename "$d") in
    comgr|.comgr-cache|.triton|.triton-cache|triton-cache|triton_cache|.torchinductor-cache|torchinductor_*|.torch-extensions|torch_extensions|torch-extensions|kernel_cache|.ccache|ccache) c=kernelcache ;;
    .cache|cache) c=cache ;;
    build|target|_build|cmake-build-*) c=build ;;
    tmp|.tmp|scratch|.scratch|shm) c=temp ;;
    *) c=venv  # a name alone is not proof: an environment holds pyvenv.cfg, conda-meta or bin/python
       [ -e "$d/pyvenv.cfg" ] || [ -d "$d/conda-meta" ] || compgen -G "$d/bin/python*" >/dev/null || return ;;
  esac
  printf '%s\t%s\t%s\t%s\n' "$s" "${t:-0}" "$c" "$d"
}
export -f scan_one; export MIN_KB=$((min_mb * 1024))

now=$(date +%s)
out=$(hc_run_dir stale-scan)
# Installed tools and configuration are never candidates: each root's hidden top-level directories other than its
# caches (dotfiles, editor servers and plugins, version managers, shell frameworks) and installed Node packages.
tools=( -name proc -o -name node_modules )
for r in "$@"; do r=${r%/}; tools+=( -o \( -path "$r/.*" ! -path "$r/.*/*" ! -name .cache ! -name '.triton*' ! -name .ccache
  ! -name .comgr-cache ! -name .torchinductor-cache ! -name .npm \) ); done
find "$@" -xdev \( "${tools[@]}" \) -prune -o -type d \( \
    -name comgr -o -name .comgr-cache -o -name .triton -o -name .triton-cache -o -name triton-cache -o -name triton_cache \
    -o -name .torchinductor-cache -o -name 'torchinductor_*' -o -name .torch-extensions -o -name torch_extensions -o -name torch-extensions \
    -o -name .cache -o -name cache -o -name kernel_cache -o -name .ccache -o -name ccache \
    -o -name build -o -name target -o -name _build -o -name 'cmake-build-*' \
    -o -name venv -o -name .venv -o -name '*-venv' -o -name '*_venv' -o -name 'venv*' -o -name '.venv*' \
    -o -name tmp -o -name .tmp -o -name scratch -o -name .scratch -o -name shm \) -prune -print 2>/dev/null |
  xargs -r -P 24 -d '\n' -I{} bash -c 'scan_one "$1"' _ {} | sort -u > "$out/scan.tsv"
awk -F'\t' -v n=$now '{ printf "%7.1fG %6.1fd %-11s %s\n", $1 / 1e6, (n - $2) / 86400, $3, $4 }' "$out/scan.tsv" | sort -rn | tee "$out/report.txt"
echo "   full table: $out/scan.tsv"

if [ "$delete" = 1 ]; then
  awk -F'\t' -v n=$now '{ a = (n - $2) / 86400 }
    $2 > 0 && (($3 == "kernelcache" && a >= 3) || ($3 == "temp" && a >= 3) || ($3 == "build" && a >= 7) || ($3 == "cache" && a >= 7) || ($3 == "venv" && a >= 14)) { print $4 }' \
    "$out/scan.tsv" | sed 's#/$##' |
    while read -r p; do
      if [[ "$p" =~ ^/home/[^/]+/\.cache$ ]]; then
        for s in pip uv comgr ccache go-build pre-commit torch_extensions triton huggingface aiperf; do [ -d "$p/$s" ] && echo "$p/$s"; done
      else
        echo "$p"
      fi
    done > "$out/idle.txt"
  : > "$out/open.txt"
  for r in "$@"; do hc_open_paths "$(readlink -f "$r")/" >> "$out/open.txt"; done
  hc_drop_open "$out/open.txt" < "$out/idle.txt" > "$out/delete.txt"
  hc_delete "$out/delete.txt" "directories"
fi
