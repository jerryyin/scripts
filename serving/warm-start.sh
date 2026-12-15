#!/bin/bash
# warm-start.sh [--dry-run] [--port-scan] [--name NAME] --toolkit TK --out DIR JOBS_DIR: the kernel-cache warm-up of a
# traced start, run in its lease before the start as a step of the lease's driver that never gates: an untraced start
# emitted by manage_server.py run --emit-job into JOBS_DIR (JOBS_DIR/NAME.job, NAME default warm: the traced job's
# tree at its source paths, its switches and recipe, a smoke client, a readiness limit long enough for a cold compile)
# run by the toolkit's serving/server-job.sh JOBS_DIR/NAME.job JOBS_DIR/NAME, so the build's kernels are compiled into
# the shared cache before the traced start loads (a cold Triton compile of a new switch set can outlast
# manage_server.py's 2,400 s readiness limit).
# It records in DIR (created): cache-marker (touched before the start), new-entries.txt (each directory of the job's
# TRITON_CACHE_DIR newer than the marker: "<mtime> <path>"), new-entries-named.txt ("<mtime> <kernel>", the kernel
# from the entry's __grp__<kernel>.json, ? when it has none) and warm-summary.txt ("warm start rc=N begin T0 end T1
# wall S s; cache dirs before N0 after N1; new N", then the count of new entries per kernel), all also printed.
# TRITON_CACHE_DIR is the one JOBS_DIR/NAME.env exports (the job's kernel cache).
#   --toolkit TK  the toolkit tree: TOOLKIT_DIR and TK/serving/server-job.sh (TOOLKIT)
#   --out DIR     the records' directory
#   --name NAME   the job's name in JOBS_DIR (default warm)
#   --port-scan   before the start, the toolkit's board/port-scan.py --block P on the job's HTTP port (JOBS_DIR/NAME.emit.json
#                 server_port; output DIR/port-scan.txt): a dropped port exits 3 and starts nothing.
#                 WARM_START_PORT_SCAN replaces the scanner (tests)
#   --dry-run     print the steps and exit 0: nothing is run or written (the job files are still checked)
# The lease's environment is the job's (HIP_VISIBLE_DEVICES, GPU_LEASE_GRACE_FILE: server-job.sh touches it while the
# server loads). Exit: server-job.sh's status (a warm start that failed still leaves whatever it compiled in the
# cache); 3 a dropped port; 2 a usage error or a missing job file.
set -uo pipefail
usage() { sed -n '2,/^set -uo pipefail$/p' "$0" | sed '$d' >&2; exit 2; }
TK=${TOOLKIT:-} OUT= NAME=warm SCAN=0 DRY=0
while [[ $# -gt 0 && $1 == --* ]]; do
  case $1 in
    --dry-run) DRY=1; shift; continue ;;
    --port-scan) SCAN=1; shift; continue ;;
  esac
  [[ $# -ge 2 ]] || usage
  case $1 in
    --toolkit) TK=$2 ;; --out) OUT=$2 ;;
    --name) [[ $2 =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "warm-start.sh: --name: not a job name: $2" >&2; usage; }; NAME=$2 ;;
    *) echo "warm-start.sh: unknown option $1" >&2; usage ;;
  esac
  shift 2
done
[[ $# -eq 1 && -n $TK && -n $OUT ]] || usage
J=$1 SJ=$TK/serving/server-job.sh
for f in "$SJ" "$J/$NAME.job" "$J/$NAME.env" "$J/$NAME.emit.json"; do
  [[ -f $f ]] || { echo "warm-start.sh: no $f" >&2; exit 2; }
done
KT=$(env -u TRITON_CACHE_DIR bash -c '. "$1" > /dev/null 2>&1; printf %s "${TRITON_CACHE_DIR:-}"' _ "$J/$NAME.env")
[[ -n $KT ]] || { echo "warm-start.sh: $J/$NAME.env exports no TRITON_CACHE_DIR" >&2; exit 2; }
PORT=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["server_port"])' "$J/$NAME.emit.json" 2>/dev/null) \
  || { echo "warm-start.sh: $J/$NAME.emit.json has no server_port" >&2; exit 2; }
SCANNER=${WARM_START_PORT_SCAN:-python3 $TK/board/port-scan.py}
if [[ $DRY == 1 ]]; then
  [[ $SCAN == 0 ]] || echo "port scan: $SCANNER --block $PORT > $OUT/port-scan.txt (a dropped port: exit 3, no start)"
  echo "warm start: TOOLKIT_DIR=$TK $SJ $J/$NAME.job $J/$NAME > (stdout); port $PORT"
  echo "  new cache entries: directories of $KT newer than $OUT/cache-marker -> $OUT/new-entries.txt, $OUT/new-entries-named.txt, $OUT/warm-summary.txt"
  echo "exit: server-job.sh's status"
  exit 0
fi
mkdir -p "$OUT" || exit 2
if [[ $SCAN == 1 ]]; then
  $SCANNER --block "$PORT" > "$OUT/port-scan.txt" 2>&1 \
    || { echo "warm-start.sh: port block $PORT not clean: no warm start"; cat "$OUT/port-scan.txt"; exit 3; }
fi
count() { if [[ -d $KT ]]; then find "$KT" -mindepth 1 -maxdepth 1 -type d | wc -l; else echo 0; fi; }
touch "$OUT/cache-marker"
n0=$(count)
t0=$(date -u +%FT%T.%3NZ) s0=$(date +%s.%N)
TOOLKIT_DIR=$TK "$SJ" "$J/$NAME.job" "$J/$NAME"; rc=$?
t1=$(date -u +%FT%T.%3NZ) s1=$(date +%s.%N)
n1=$(count)
: > "$OUT/new-entries.txt"
[[ ! -d $KT ]] || find "$KT" -mindepth 1 -maxdepth 1 -type d -newer "$OUT/cache-marker" \
  -printf '%TY-%Tm-%TdT%TH:%TM:%TS %p\n' | sort > "$OUT/new-entries.txt"
while read -r ts d; do
  n=?; for g in "$d"/__grp__*.json; do [[ -e $g ]] && { n=${g##*/__grp__}; n=${n%.json}; break; }; done
  echo "$ts $n"
done < "$OUT/new-entries.txt" > "$OUT/new-entries-named.txt"
{
  echo "warm start rc=$rc begin $t0 end $t1 wall $(python3 -c "print(round($s1 - $s0, 1))") s; cache dirs before $n0 after $n1; new $(wc -l < "$OUT/new-entries.txt")"
  awk '{print $2}' "$OUT/new-entries-named.txt" | LC_ALL=C sort | uniq -c | LC_ALL=C sort -k1,1rn -k2
} > "$OUT/warm-summary.txt"
cat "$OUT/warm-summary.txt"
exit $rc
