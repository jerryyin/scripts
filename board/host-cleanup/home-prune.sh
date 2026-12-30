#!/bin/bash
# Delete reproducible items in one home directory that have been idle for a while and that no process has open.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: home-prune.sh [--hours N] [--install-hours N] [--no-checkouts] [--dry-run] HOME_DIR

Deletes, under HOME_DIR, items whose files nobody read or wrote for N hours (default 24) and that no process has open:
  - Triton kernel-cache entries (52-character hash directories) and comgr llvmcache-* files
  - Triton IR dumps outside kernel caches (.amdgcn .ttgir .ttir .llir .source .glir)
  - build directories (target, build, build-*, _build, cmake-build-*) and ~/.cache pip, uv and *cargo-target*
  - exported image tars (sgl-<hex>.tar) and packed environments (venv-*.tar.zst)
  - Python environments and install copies (a directory holding pyvenv.cfg, venv*, .venv*, *-venv, *.venv, site-* other
    than site-packages) idle for --install-hours (default 48), always as a whole; HOME_DIR/venvs and HOME_DIR/.venv* are
    kept, and nothing under an interpreter's lib/pythonX.Y, site-packages or dist-packages is a candidate
  - top-level git checkouts that git-checkout-state.sh reports DELETABLE; worktree records are pruned in their main repository
Run as root to cover another user's home. Lists of deleted paths stay in the state directory (see README.md).
EOF
}

hours=24 install_hours=48 checkouts=1 DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --hours) hours=$2; shift 2 ;;
    --install-hours) install_hours=$2; shift 2 ;;
    --no-checkouts) checkouts=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -eq 1 ] && [ -d "$1" ] || { usage >&2; exit 2; }
B=$(readlink -f "$1")
owner=$(stat -c %U "$B")
hc_lock "home-prune-$(basename "$B")"

now=$(date +%s); cut=$((now - hours * 3600)); cut_install=$((now - install_hours * 3600))
out=$(hc_run_dir home-prune "$(basename "$B")")
echo "== $(date '+%F %T') home-prune $B (idle >= ${hours}h, installs >= ${install_hours}h, dry run $DRY_RUN)"
echo "   before: home $(du -sk "$B" | awk '{ printf "%.1fG", $1 / 1e6 }'), disk free $(df -h "$B" | awk 'NR==2 { print $4 }')"

files=$out/files.tsv
find "$B" -xdev -type f -printf '%A@\t%T@\t%p\n' 2>/dev/null > "$files"
awk -F'\t' -v c=$cut '$3 ~ /\/[A-Z2-7]{52}\/[^\/]+$/ { d = $3; sub(/\/[^\/]+$/, "", d); t = $1 > $2 ? $1 : $2; if (t > m[d]) m[d] = t }
  END { for (d in m) if (m[d] < c) print d }' "$files" > "$out/triton-kernels.txt"
awk -F'\t' -v c=$cut '{ t = $1 > $2 ? $1 : $2 }
  t >= c { next }
  $3 ~ /\/llvmcache-[0-9a-f]+$/ || ($3 ~ /\.(amdgcn|ttgir|ttir|llir|source|glir)$/ && $3 !~ /\/[A-Z2-7]{52}\//) ||
    $3 ~ /\/(sgl-[0-9a-f]+\.tar|venv-[^\/]*\.tar\.zst)$/ { print $3 }' "$files" > "$out/files-idle.txt"
rm -f "$files"

# Installed tools and configuration are never build output, environments or disposable checkouts: the home's hidden
# top-level directories other than its caches (dotfiles checkouts, editor servers and plugins, version managers'
# interpreters, shell frameworks) and installed Node packages, whose build directories hold compiled native modules.
tools=( \( \( -path "$B/.*" ! -path "$B/.*/*" ! -name .cache ! -name '.triton*' ! -name .ccache ! -name .comgr-cache
  ! -name .torchinductor-cache ! -name .npm \) -o -name node_modules \) )
find "$B" -xdev "${tools[@]}" -prune -o \
  -type d \( -name target -o -name build -o -name 'build-*' -o -name _build -o -name 'cmake-build-*' \
     -o \( -name 'site-*' ! -name site-packages \) -o -name 'venv*' -o -name '.venv*' -o -name '*[-_.]venv' \) \
  -prune -print 2>/dev/null > "$out/dir-candidates.txt"
# Virtual environments of any name: the directory holding pyvenv.cfg.
find "$B" -xdev "${tools[@]}" -prune -o \
  -name pyvenv.cfg -printf '%h\n' 2>/dev/null > "$out/venv-roots.txt"
cat "$out/venv-roots.txt" >> "$out/dir-candidates.txt"
# A name alone is not proof: site-* must hold a pip target's *.dist-info or *.egg-info (not zsh's site-functions), a
# venv-like name an environment's pyvenv.cfg, conda-meta or bin/python (not a stub package named venv).
proven() {
  local d n; while IFS= read -r d; do n=${d##*/}
    case $n in
      site-*) compgen -G "$d/*.dist-info" >/dev/null || compgen -G "$d/*.egg-info" >/dev/null || continue ;;
      venv*|.venv*|*[-_.]venv) [ -e "$d/pyvenv.cfg" ] || [ -d "$d/conda-meta" ] || compgen -G "$d/bin/python*" >/dev/null || continue ;;
    esac; printf '%s\n' "$d"; done
}
grep -vE "^$B/venvs(/|$)|^$B/\.venv" "$out/dir-candidates.txt" | grep -vE '/(lib(64)?/python[0-9.]+|site-packages|dist-packages)/' |
  proven | sort -u > "$out/dir-candidates.tmp" && mv "$out/dir-candidates.tmp" "$out/dir-candidates.txt"
find "$B/.cache" -maxdepth 1 -type d \( -name pip -o -name uv -o -name '*cargo-target*' \) 2>/dev/null >> "$out/dir-candidates.txt"
xargs -r -P 32 -d '\n' -I{} bash -c 'hc_dir_age "$1" small' _ {} < "$out/dir-candidates.txt" |
  awk -F'\t' -v c=$cut -v ci=$cut_install -v roots="$out/venv-roots.txt" '
    BEGIN { while ((getline r < roots) > 0) venv[r] = 1 }
    $2 > 0 { env = ($3 ~ /\/(site-[^\/]*|venv[^\/]*|\.venv[^\/]*|[^\/]*[-_.]venv)$/) || ($3 in venv); if ($2 < (env ? ci : c)) print $3 }' > "$out/dirs-idle.txt"

hc_open_paths "$B/" > "$out/open.txt"
cat "$out/triton-kernels.txt" "$out/dirs-idle.txt" | hc_drop_open "$out/open.txt" > "$out/delete-dirs.txt"
hc_drop_open "$out/open.txt" < "$out/files-idle.txt" > "$out/delete-files.txt"
hc_delete "$out/delete-dirs.txt" "directories (kernel caches, builds, installs, package caches)"
hc_delete "$out/delete-files.txt" "files (comgr entries, IR dumps, exported archives)"

if [ "$checkouts" = 1 ]; then
  run_as_owner() { if [ "$(id -un)" = "$owner" ]; then "$@"; else sudo -n -u "$owner" "$@"; fi; }
  find "$B" -xdev \( \( -path "$B/.*" ! -path "$B/.*/*" \) -o -name node_modules \) -prune -o -name .git -print 2>/dev/null |
    sed 's#/\.git$##' | sort -u > "$out/checkouts.txt"
  # Last use of a checkout: files under .git count only when written (commit, fetch, checkout); even read-only git
  # commands, this script's verdict check included, read them and would otherwise make the checkout look used.
  checkout_age() {
    find "$1" -type f -printf '%A@\t%T@\t%p\n' 2>/dev/null |
      awk -F'\t' -v r="$1" '{ t = ($3 ~ /\/\.git(\/|$)/) ? $2 : ($1 > $2 ? $1 : $2); if (t > m) m = t } END { printf "%d\t%s\n", m, r }'
  }
  export -f checkout_age
  xargs -r -P 32 -d '\n' -I{} bash -c 'checkout_age "$1"' _ {} < "$out/checkouts.txt" |
    awk -F'\t' -v c=$cut '$1 > 0 && $1 < c { print $2 }' | sort > "$out/checkouts-idle.txt"
  # keep only top-level checkouts: not inside another idle checkout, and not inside any other repository
  awk 'NR==FNR { idle[$0] = 1; next } { p = $0; top = 1; while (sub(/\/[^\/]+$/, "", p) && p != "") if (p in idle) { top = 0; break } if (top) print }' \
    "$out/checkouts-idle.txt" "$out/checkouts-idle.txt" |
    while read -r r; do
      p=$(dirname "$r"); nested=0
      while [ "$p" != "$B" ] && [ "$p" != / ]; do [ -e "$p/.git" ] && { nested=1; break; }; p=$(dirname "$p"); done
      [ $nested = 0 ] && echo "$r"
    done > "$out/checkouts-top.txt"
  export -f run_as_owner; export owner
  xargs -r -P 16 -d '\n' -I{} bash -c 'run_as_owner "$0" "$1"' "$HC_DIR/git-checkout-state.sh" {} < "$out/checkouts-top.txt" > "$out/checkouts-verdict.tsv"
  awk -F'\t' '$1 == "DELETABLE" { print $2 }' "$out/checkouts-verdict.tsv" | hc_drop_open "$out/open.txt" > "$out/delete-checkouts.txt"
  echo "   idle top-level checkouts: $(wc -l < "$out/checkouts-top.txt"); verdicts: $(cut -f1 "$out/checkouts-verdict.tsv" | sort | uniq -c | tr -s ' \n' ' ')"
  while read -r r; do
    [ -f "$r/.git" ] && run_as_owner git -C "$r" rev-parse --path-format=absolute --git-common-dir 2>/dev/null
  done < "$out/delete-checkouts.txt" | sort -u > "$out/main-repos.txt"
  hc_delete "$out/delete-checkouts.txt" "checkouts"
  if [ "$DRY_RUN" = 0 ]; then
    while read -r m; do run_as_owner git --git-dir="$m" worktree prune; done < "$out/main-repos.txt"
  fi
fi
echo "   after:  home $(du -sk "$B" | awk '{ printf "%.1fG", $1 / 1e6 }'), disk free $(df -h "$B" | awk 'NR==2 { print $4 }')"
