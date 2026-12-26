#!/bin/bash
# Remove Docker images that no container uses and that can be recovered or are orphaned, and old build cache.
set -u
source "$(dirname "$(readlink -f "$0")")/lib.sh"

usage() {
  cat <<'EOF'
usage: docker-image-prune.sh [--days N] [--dry-run]

Removes images that no container (running or stopped) uses and that were stored on this host N days ago or more
(default 7), when they are
  - re-pullable: they carry a registry digest, so `docker pull` restores them exactly, or
  - dangling: they have no tag left (leftovers of a rebuilt or re-tagged image).
Local builds that still have a tag are kept: only their owner can rebuild them. Also prunes build cache unused for N
days. Docker records no last-use time, so age is when the image was stored (its image-database entry's mtime).
Run as root, or as a docker group member with sudo -n for reading that mtime.
EOF
}

days=7 DRY_RUN=0
while [ $# -gt 0 ]; do
  case $1 in
    --days) days=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
hc_lock "docker-image-prune"

out=$(hc_run_dir docker-image-prune)
now=$(date +%s); cut=$((now - days * 86400))
imagedb="$(docker info -f '{{.DockerRootDir}}')/image/$(docker info -f '{{.Driver}}')/imagedb/content/sha256"
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
echo "== $(date '+%F %T') docker-image-prune (stored >= ${days}d ago, dry run $DRY_RUN)"
docker ps -aq | xargs -r docker inspect --format '{{.Image}}' | sort -u > "$out/used.txt"
docker images -q --no-trunc | sort -u | while read -r id; do
  grep -qx "$id" "$out/used.txt" && continue
  read -r digests tags < <(docker image inspect --format '{{len .RepoDigests}} {{len .RepoTags}}' "$id")
  stored=$(as_root stat -c %Y "$imagedb/${id#sha256:}" 2>/dev/null) || { echo "   age unknown, kept: $id" >&2; continue; }
  [ "$stored" -lt "$cut" ] || continue
  if [ "$digests" -gt 0 ]; then kind=re-pullable; elif [ "$tags" = 0 ]; then kind=dangling; else continue; fi
  size=$(docker image inspect --format '{{.Size}}' "$id")
  printf '%s\t%s\t%s\t%s\n' "$id" "$kind" "$(( (now - stored) / 86400 ))" "$size"
done > "$out/delete.tsv"
while IFS=$'\t' read -r id kind age size; do
  awk -v k="$kind" -v a="$age" -v s="$size" -v i="${id#sha256:}" -v t="$(docker image inspect --format '{{join .RepoTags ","}}' "$id")" \
    'BEGIN { printf "   %-11s stored %3sd ago  %6.1fG  %.12s %s\n", k, a, s / 1e9, i, t }'
done < "$out/delete.tsv"
before=$(df -h "$(docker info -f '{{.DockerRootDir}}')" | awk 'NR==2 { print $4 }')
if [ "$DRY_RUN" = 1 ]; then
  echo "dry run: would remove $(wc -l < "$out/delete.tsv") images (sizes include layers shared with kept images)"
  docker system df | awk '/^Build Cache/ { print "   build cache now: " $4 }'
else
  cut -f1 "$out/delete.tsv" | while read -r id; do
    if docker rmi "$id" >/dev/null 2>&1; then echo "$id"; else echo "   kept (in use as a parent): $id" >&2; fi
  done > "$out/removed.txt"
  docker builder prune -f --filter "until=$((days * 24))h" | tail -1
  echo "removed $(wc -l < "$out/removed.txt") of $(wc -l < "$out/delete.tsv") images; free space $before -> $(df -h "$(docker info -f '{{.DockerRootDir}}')" | awk 'NR==2 { print $4 }')"
fi
