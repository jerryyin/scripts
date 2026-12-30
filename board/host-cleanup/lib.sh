# Shared by the host-cleanup scripts. Source it; do not run it.

HC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# State and logs live outside the repository, under the invoking user's home even when run through sudo.
hc_state_dir() {
  local user=${SUDO_USER:-$(id -un)}
  local home
  home=$(getent passwd "$user" | cut -d: -f6)
  local dir=${HOST_CLEANUP_STATE:-$home/.local/state/host-cleanup}
  if [ "$(id -u)" = 0 ] && [ -n "${SUDO_UID:-}" ]; then
    install -d -o "$SUDO_UID" -g "$SUDO_GID" "$dir"
  else
    mkdir -p "$dir"
  fi
  echo "$dir"
}

# Create directories owned by the invoking user even under sudo, so root and user runs can share the state tree.
hc_mkdir() {
  if [ "$(id -u)" = 0 ] && [ -n "${SUDO_UID:-}" ]; then
    install -d -o "$SUDO_UID" -g "$SUDO_GID" "$@"
  else
    mkdir -p "$@"
  fi
}

# A fresh directory for one run of TOOL ("STATE/TOOL/[PREFIX-]YYYYmmdd-HHMMSS"); prints its path.
hc_run_dir() {
  local tool=$1 prefix=${2:+$2-} base run
  base=$(hc_state_dir)/$tool
  run=$base/$prefix$(date +%Y%m%d-%H%M%S)
  hc_mkdir "$base" "$run"
  echo "$run"
}

# Exit quietly when another run of the same job holds the lock. The lock files live in the state directory, not in
# /tmp: there fs.protected_regular stops root from opening a lock file a user created (and the reverse would need
# write access), so a cron run as root would skip forever. They are world-readable and opened read-only, which is
# all flock needs, so root and the user can share them.
hc_lock() {
  local dir file
  dir=$(hc_state_dir)/locks
  file=$dir/$1.lock
  if [ "$(id -u)" = 0 ] && [ -n "${SUDO_UID:-}" ]; then
    install -d -o "$SUDO_UID" -g "$SUDO_GID" "$dir"
    [ -e "$file" ] || install -m 644 -o "$SUDO_UID" -g "$SUDO_GID" /dev/null "$file"
  else
    mkdir -p "$dir"
    [ -e "$file" ] || { : > "$file" && chmod 644 "$file"; }
  fi
  exec 9<"$file" || { echo "cannot open lock $file" >&2; exit 1; }
  flock -n 9 || { echo "$(date '+%F %T') $1 already running, skipping"; exit 0; }
}

# "size_kb<TAB>last_use<TAB>path" where last_use is the newest atime or mtime of any regular file under path
# (0 when it holds none). Directories are left out on purpose: listing one updates its own atime. With "small" as
# the second argument only files under 10 MB count when there are any: large files are what one-off scans (dedup's
# comparison, hashing) read, and those reads would make an idle directory look used.
hc_dir_age() {
  local path=$1 size newest=""
  size=$(du -sk "$path" 2>/dev/null | cut -f1)
  [ "${2:-}" = small ] && newest=$(find "$path" -type f -size -10M -printf '%A@\n%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  [ -n "$newest" ] || newest=$(find "$path" -type f -printf '%A@\n%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
  printf '%s\t%s\t%s\n' "${size:-0}" "${newest:-0}" "$path"
}
export -f hc_dir_age

# Paths under PREFIX that any process has open, memory-mapped, or as its working directory.
hc_open_paths() {
  local prefix=$1 p
  {
    lsof -nP -F n 2>/dev/null | sed -n 's/^n//p'
    for p in /proc/[0-9]*; do
      readlink "$p/cwd" 2>/dev/null
      grep -ho "$prefix[^ ]*" "$p/maps" 2>/dev/null
    done
  } | grep -F "$prefix" | sort -u
}

# Filter stdin (one path per line): drop every path that is open or contains an open path listed in OPEN_FILE.
# The list is read with getline: the NR==FNR idiom would treat every candidate as open when OPEN_FILE is empty.
hc_drop_open() {
  awk -v open_file="$1" 'BEGIN { while ((getline p < open_file) > 0) while (p != "") { busy[p] = 1; sub(/\/[^\/]*$/, "", p) } }
    !($0 in busy)'
}

# Total size in GB of the paths listed in a file (every du batch counted, not only the last).
hc_size_gb() {
  xargs -r -d '\n' du -sk 2>/dev/null < "$1" | awk '{ s += $1 } END { printf "%.1f", s / 1e6 }'
}

# Delete the paths listed in a file, or only report them when DRY_RUN=1.
hc_delete() {
  local list=$1 what=$2
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "dry run: would delete $(wc -l < "$list") $what ($(hc_size_gb "$list")G), list in $list"
  else
    echo "deleting $(wc -l < "$list") $what ($(hc_size_gb "$list")G), list in $list"
    xargs -r -d '\n' rm -rf < "$list"
  fi
}
