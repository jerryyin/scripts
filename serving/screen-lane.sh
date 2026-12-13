#!/usr/bin/env bash
# screen-lane.sh (--gpus SET | --gpu-count N) --jobs-dir DIR --lease-prefix NAME --toolkit TREE [--amd-tracking TREE]
#                [--locked-job PATH] [--cutoff-utc TIME] [--require-head REPO=COMMIT ...]
#                [--deadline-utc TIME --wall JOB=SECONDS ... [--reserve SECONDS]]
#                [--job-env JOB=VAR=VALUE ...] [--retry JOB=RETRY ...] [--stop-after-failure] JOB [JOB ...]
# screen-lane.sh --in-lease --jobs-dir DIR --toolkit TREE [--amd-tracking TREE] [--cutoff-utc TIME]
#                [--require-head REPO=COMMIT ...] [--deadline-utc TIME --wall JOB=SECONDS ... [--reserve SECONDS]]
#                [--job-env JOB=VAR=VALUE ...] [--retry JOB=RETRY ...] [--stop-after-failure] JOB [JOB ...]
#
# Run emitted amd-tracking server jobs (manage_server.py run ... --emit-job) in order, one lane: each JOB is
# DIR/JOB.job and runs as
#   HIP_VISIBLE_DEVICES=SET GPU_LEASE_NAME=NAME-JOB TOOLKIT_DIR=TREE \
#     LOCKED DIR/JOB-rec TREE/serving/server-job.sh DIR/JOB.job DIR/JOB
# (lease, lock policy and records: LOCKED, the caller's locked-job.sh, a project's thin wrapper of the toolkit's
# board/leased-job.sh; fault watchdog, lease grace and stall dump: server-job.sh, the toolkit's port of amd-tracking's
# skills/inference_engine/benchmark/scripts/server-job.sh in --toolkit TREE), stdin from /dev/null, its output in
# DIR/JOB.job.log. JOB may name a subdirectory (A/job). --amd-tracking TREE is accepted and unused (the lane ran
# amd-tracking's server-job.sh from it before the port; an emitted job carries its own AMD_TRACKING_ROOT).
#   --gpus SET        every job on that fixed set (HIP_VISIBLE_DEVICES=SET, GPU_LEASE_COUNT unset)
#   --gpu-count N     instead of --gpus: every job queues with GPU_LEASE_COUNT=N (1, 2, 4 or 8; HIP_VISIBLE_DEVICES
#                     unset) for the first free aligned group of N GPUs; the set it was granted (the record
#                     directory's gpus file) is on its end line in lane.log as gpus=SET
#   --locked-job PATH the locked-job.sh to run (else SCREEN_LANE_LOCKED_JOB; neither: exit 2, there is no
#                     default). Its path and SHA-256 are on lane.log's first line
#   --cutoff-utc TIME the first JOB always starts; a later one starts only while the time is before TIME (any
#                     `date -d` time, e.g. 2026-11-29T00:30:00Z or @EPOCH; the lease wait counts after the start)
#   --deadline-utc TIME, --wall JOB=SECONDS, --reserve SECONDS (default 1200)
#                     a JOB (the first too) starts only if now + its wall + the reserve is before TIME, else it is
#                     skipped and the next is tried; with --deadline-utc every JOB needs a --wall
#   --require-head REPO=COMMIT (repeatable)
#                     before each JOB, `git -C REPO rev-parse HEAD` must be COMMIT and `git -C REPO status
#                     --porcelain` empty (result in DIR/JOB.prechecks.txt); else that JOB and every later one is
#                     skipped with the reason
#   --job-env JOB=VAR=VALUE (repeatable)
#                     VAR=VALUE in that JOB's environment only (its server-job.sh, through locked-job.sh without
#                     --in-lease), e.g. SERVER_JOB_STALL_DUMP=120 SERVER_JOB_STALL_STOP=1 for a GSM8K job and not
#                     for the hour after it in the same lane; the assignments are on the JOB's start line
#                     (env=VAR=VALUE,...). JOB must be one of the lane's JOBs, VAR a shell variable name, VALUE one line
#   --retry JOB=RETRY (repeatable, one per JOB)
#                     when JOB starts and exits non-zero, RETRY (DIR/RETRY.job: the same job emitted again on its own
#                     run directory, not itself a JOB of the lane) runs right after it, once, logged "retry RETRY
#                     after failed JOB rc=N" (e.g. a start that hangs at its first decode step, stopped by its stall
#                     watchdog, restarted once); when JOB exits 0, RETRY never runs. RETRY takes JOB's --wall and
#                     --job-env unless it has its own, and the cutoff, deadline and head checks as any later job.
#                     A JOB whose RETRY exits 0 is not counted as failed: the summary adds recovered=N, and
#                     --stop-after-failure acts on the RETRY's status, not on JOB's (a RETRY skipped by the
#                     cutoff or the deadline leaves JOB's failure, and --stop-after-failure stops the lane)
#   --stop-after-failure
#                     after a started JOB exits non-zero, every later JOB is skipped ("skip JOB: after failed JOB
#                     rc=N"), as a chain of && would; without it the lane goes on to the next JOB
#   --in-lease        the lane takes no lease: it runs inside the caller's one lease (started as
#                       LOCKED REC screen-lane.sh --in-lease ...
#                     with the caller's locked-job.sh), and every JOB runs as
#                       TOOLKIT_DIR=TREE TREE/serving/server-job.sh DIR/JOB.job DIR/JOB
#                     on the caller's HIP_VISIBLE_DEVICES, with no locked-job.sh of its own (no nested lease), so no
#                     other user can take the GPUs between two JOBs. It touches $GPU_LEASE_GRACE_FILE at the lane's
#                     start and before and after each JOB (server-job.sh touches it while a server loads). It refuses
#                     (exit 2) when GPU_LEASE_GRACE_FILE or HIP_VISIBLE_DEVICES is unset or empty, the grace file
#                     cannot be touched, server-job.sh is not executable, or --gpus, --gpu-count, --lease-prefix or
#                     --locked-job is given (SCREEN_LANE_LOCKED_JOB is ignored). The records, checks, skips and
#                     exit statuses are the same; lane.log's start and end lines read `in-lease gpus=SET`
# Before and after each started JOB: `gpu-lease status` and `amd-smi process`, each after a UTC stamp, in
# DIR/JOB.lease-before.txt, DIR/JOB.amdsmi-before.txt, DIR/JOB.lease-after.txt, DIR/JOB.amdsmi-after.txt
# (SCREEN_LANE_GPU_LEASE, default /data/lock/gpu-lease, and SCREEN_LANE_AMD_SMI, default amd-smi, name the
# commands; a failing snapshot is recorded and does not stop the lane); /proc/meminfo's MemTotal/MemFree/
# MemAvailable just before it in DIR/JOB.meminfo-before.txt. Every start, end (with exit status), head check and
# skip is a UTC-stamped line on stdout and appended to DIR/lane.log, then a summary line. Exit 0 when every
# started job exited 0 (or was recovered by its --retry) and no head check failed, 1 otherwise, 2 on usage
# (unknown option, no or a missing locked-job.sh, a missing DIR/JOB.job, a bad time, --wall or --require-head,
# both or neither of --gpus and --gpu-count, a bad --retry) before any job starts.
# Start the lane in its own process group (setsid) and record its ID: stopping that group stops the lane and
# the job it runs (locked-job.sh's leased-job.sh releases the lease; with --in-lease, the caller's). No GPU of its
# own; CPU only besides jobs.
# The toolkit's lane runner, in serving/ beside manage_server.py, whose emitted jobs it runs. Tests:
# test_screen_lane.py (no GPU, no lease).
set -euo pipefail
main() {
usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' >&2; exit 2; }
die() { echo "screen-lane: $*" >&2; exit 2; }
gpus= count= jobs= prefix= toolkit= amdt= cutoff= deadline= reserve=1200 locked=${SCREEN_LANE_LOCKED_JOB:-}
in_lease=0 locked_option= stop_after_failure=0
heads=()
declare -A wall=() jobenv=() retry=()
while [ $# -gt 0 ]; do
  case $1 in
    --gpus) gpus=$2; shift 2 ;;
    --gpu-count) count=$2; shift 2 ;;
    --jobs-dir) jobs=$2; shift 2 ;;
    --lease-prefix) prefix=$2; shift 2 ;;
    --toolkit) toolkit=$2; shift 2 ;;
    --amd-tracking) amdt=$2; shift 2 ;;
    --locked-job) locked=$2 locked_option=$2; shift 2 ;;
    --in-lease) in_lease=1; shift ;;
    --cutoff-utc) cutoff=$2; shift 2 ;;
    --deadline-utc) deadline=$2; shift 2 ;;
    --reserve) reserve=$2; shift 2 ;;
    --wall)
      [[ "$2" =~ ^(.+)=([0-9]+)$ ]] || die "bad --wall $2 (JOB=SECONDS)"
      wall[${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}; shift 2 ;;
    --job-env)
      [[ "$2" != *$'\n'* && "$2" =~ ^([^=]+)=([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || die "bad --job-env $2 (JOB=VAR=VALUE)"
      jobenv[${BASH_REMATCH[1]}]+="${BASH_REMATCH[2]}=${BASH_REMATCH[3]}"$'\n'; shift 2 ;;
    --retry)
      [[ "$2" =~ ^([^=]+)=([^=]+)$ ]] || die "bad --retry $2 (JOB=RETRY)"
      [ -z "${retry[${BASH_REMATCH[1]}]:-}" ] || die "--retry ${BASH_REMATCH[1]} given twice"
      retry[${BASH_REMATCH[1]}]=${BASH_REMATCH[2]}; shift 2 ;;
    --stop-after-failure) stop_after_failure=1; shift ;;
    --require-head)
      [[ "$2" =~ ^(.+)=([0-9a-f]{40})$ ]] || die "bad --require-head $2 (REPO=40-hex COMMIT)"
      heads+=("$2"); shift 2 ;;
    -h|--help) usage ;;
    --) shift; break ;;
    -*) echo "screen-lane: unknown option $1" >&2; usage ;;
    *) break ;;
  esac
done
server_job=$toolkit/serving/server-job.sh
if [ "$in_lease" -eq 1 ]; then
  [ -n "$jobs" ] && [ -n "$toolkit" ] && [ $# -ge 1 ] || usage
  [ -z "$gpus$count" ] || die "--in-lease runs on the caller's lease (HIP_VISIBLE_DEVICES): no --gpus or --gpu-count"
  [ -z "$prefix" ] || die "--in-lease takes no lease of its own: no --lease-prefix"
  [ -z "$locked_option" ] || die "--in-lease runs no locked-job.sh (no nested lease): no --locked-job"
  [ -n "${GPU_LEASE_GRACE_FILE:-}" ] || die "--in-lease needs GPU_LEASE_GRACE_FILE: run the lane under the caller's locked-job.sh lease"
  [ -n "${HIP_VISIBLE_DEVICES:-}" ] || die "--in-lease needs HIP_VISIBLE_DEVICES: run the lane under the caller's locked-job.sh lease"
  [ -f "$server_job" ] && [ -x "$server_job" ] || die "no executable $server_job"
  touch "$GPU_LEASE_GRACE_FILE" 2>/dev/null || die "cannot touch GPU_LEASE_GRACE_FILE $GPU_LEASE_GRACE_FILE"
else
[ -n "$jobs" ] && [ -n "$prefix" ] && [ -n "$toolkit" ] && [ $# -ge 1 ] || usage
if [ -n "$gpus" ] && [ -n "$count" ]; then die "--gpus and --gpu-count exclude each other"; fi
[ -n "$gpus" ] || [ -n "$count" ] || usage
case $count in ''|1|2|4|8) ;; *) die "--gpu-count must be 1, 2, 4 or 8, got $count" ;; esac
[ -n "$locked" ] || die "no locked-job.sh: give --locked-job PATH or SCREEN_LANE_LOCKED_JOB (the campaign's locked-job.sh)"
[ -f "$locked" ] && [ -x "$locked" ] || die "no executable $locked"
[ -f "$server_job" ] || die "no $server_job"
fi
cutoff_s= deadline_s=
if [ -n "$cutoff" ]; then cutoff_s=$(date -u -d "$cutoff" +%s 2>/dev/null) || die "bad --cutoff-utc $cutoff"; fi
if [ -n "$deadline" ]; then deadline_s=$(date -u -d "$deadline" +%s 2>/dev/null) || die "bad --deadline-utc $deadline"; fi
[[ "$reserve" =~ ^[0-9]+$ ]] || die "bad --reserve $reserve"
for j in "$@"; do
  [ -f "$jobs/$j.job" ] || die "no $jobs/$j.job"
  [ -z "$deadline_s" ] || [ -n "${wall[$j]:-}" ] || die "--deadline-utc needs --wall $j=SECONDS"
done
declare -A retry_of=()
for j in "${!retry[@]}"; do
  r=${retry[$j]}
  printf '%s\n' "$@" | grep -qxF -- "$j" || die "--retry $j names no JOB"
  ! printf '%s\n' "$@" | grep -qxF -- "$r" || die "--retry $j=$r: $r is a JOB of the lane"
  [ -z "${retry_of[$r]:-}" ] || die "--retry $r is the retry of both ${retry_of[$r]} and $j"
  [ -f "$jobs/$r.job" ] || die "no $jobs/$r.job (--retry $j=$r)"
  retry_of[$r]=$j
done
for w in "${!wall[@]}"; do
  [ -n "$deadline_s" ] || die "--wall needs --deadline-utc"
  printf '%s\n' "$@" | grep -qxF -- "$w" || [ -n "${retry_of[$w]:-}" ] || die "--wall $w names no JOB"
done
for j in "${!jobenv[@]}"; do
  printf '%s\n' "$@" | grep -qxF -- "$j" || [ -n "${retry_of[$j]:-}" ] || die "--job-env $j names no JOB"
done
for r in "${!retry_of[@]}"; do  # a retry without its own --wall or --job-env takes its JOB's
  [ -n "${wall[$r]:-}" ] || [ -z "${wall[${retry_of[$r]}]:-}" ] || wall[$r]=${wall[${retry_of[$r]}]}
  [ -n "${jobenv[$r]:-}" ] || [ -z "${jobenv[${retry_of[$r]}]:-}" ] || jobenv[$r]=${jobenv[${retry_of[$r]}]}
done
for h in "${heads[@]}"; do
  git -C "${h%=*}" rev-parse --git-dir > /dev/null 2>&1 || die "--require-head ${h%=*} is not a git worktree"
done
if [ "$in_lease" -eq 0 ]; then locked_sha=$(sha256sum "$locked" | cut -d' ' -f1); fi
lease_cmd=${SCREEN_LANE_GPU_LEASE:-/data/lock/gpu-lease} smi_cmd=${SCREEN_LANE_AMD_SMI:-amd-smi}
log() { echo "$(date -u +%FT%T.%3NZ) $*" | tee -a "$jobs/lane.log"; }
snap() {  # snap JOB before|after: gpu-lease status and amd-smi process, each after a UTC stamp
  { date -u +%FT%TZ; "$lease_cmd" status; } > "$jobs/$1.lease-$2.txt" 2>&1 || true
  { date -u +%FT%TZ; "$smi_cmd" process; } > "$jobs/$1.amdsmi-$2.txt" 2>&1 || true
}
if [ "$in_lease" -eq 1 ]; then
  grace=$GPU_LEASE_GRACE_FILE
  where="in-lease gpus=$HIP_VISIBLE_DEVICES grace=$grace"
elif [ -n "$count" ]; then
  where="gpu-count=$count" lease_env=(-u HIP_VISIBLE_DEVICES GPU_LEASE_COUNT="$count")
else
  where="gpus=$gpus" lease_env=(-u GPU_LEASE_COUNT HIP_VISIBLE_DEVICES="$gpus")
fi
if [ "$in_lease" -eq 1 ]; then
  log "lane $where cutoff=${cutoff:-none}${deadline:+ deadline=$deadline reserve=$reserve} server-job=$server_job sha256=$(sha256sum "$server_job" | cut -d' ' -f1) jobs=$*"
else
log "lane $where cutoff=${cutoff:-none}${deadline:+ deadline=$deadline reserve=$reserve} locked-job=$locked sha256=$locked_sha jobs=$*"
fi
first=1 ran=0 failed=0 skipped=0 recovered=0 head_failed= stopped=
retry_not_run() {  # a RETRY skipped leaves its JOB's failure: --stop-after-failure stops the lane as without --retry
  if [ -n "${retry_of[$1]:-}" ] && [ "$stop_after_failure" -eq 1 ]; then stopped="after failed ${retry_of[$1]}, retry $1 not run"; fi
}
queue=("$@") qi=0
while [ "$qi" -lt "${#queue[@]}" ]; do
  j=${queue[$qi]} qi=$((qi + 1))
  if [ -n "$head_failed" ]; then
    log "skip $j: $head_failed"; skipped=$((skipped + 1)); continue
  fi
  if [ -n "$stopped" ]; then
    log "skip $j: $stopped"; skipped=$((skipped + 1)); continue
  fi
  if [ $first -eq 0 ] && [ -n "$cutoff_s" ] && [ "$(date -u +%s)" -ge "$cutoff_s" ]; then
    log "skip $j: past cutoff $cutoff"; skipped=$((skipped + 1)); retry_not_run "$j"; continue
  fi
  first=0
  if [ -n "$deadline_s" ] && [ $(( $(date -u +%s) + ${wall[$j]} + reserve )) -ge "$deadline_s" ]; then
    log "skip $j: wall ${wall[$j]} s + reserve $reserve s does not fit before deadline $deadline"
    skipped=$((skipped + 1)); retry_not_run "$j"; continue
  fi
  if [ ${#heads[@]} -gt 0 ]; then
    bad=
    for h in "${heads[@]}"; do
      repo=${h%=*} want=${h##*=}
      have=$(git -C "$repo" rev-parse HEAD 2>&1) || have="rev-parse failed: $have"
      dirty=$(git -C "$repo" status --porcelain 2>&1) || dirty="status failed: $dirty"
      if [ "$have" != "$want" ]; then bad="$repo HEAD is $have, not $want"; break; fi
      if [ -n "$dirty" ]; then bad="$repo is not clean ($(wc -l <<< "$dirty") porcelain lines)"; break; fi
    done
    { date -u +%FT%TZ; if [ -n "$bad" ]; then echo "head check failed: $bad"; else printf 'ok %s clean\n' "${heads[@]}"; fi
      for h in "${heads[@]}"; do git -C "${h%=*}" status --porcelain 2>&1 | sed "s|^|${h%=*}: |"; done; } \
      > "$jobs/$j.prechecks.txt"
    if [ -n "$bad" ]; then
      head_failed="head check failed before $j: $bad"
      log "skip $j: head check failed: $bad"; skipped=$((skipped + 1)); continue
    fi
    log "heads ok $j: ${heads[*]} clean"
  fi
  snap "$j" before
  grep -E '^(MemTotal|MemFree|MemAvailable):' /proc/meminfo > "$jobs/$j.meminfo-before.txt" || true
  rc=0 jenv=() shown=
  if [ -n "${jobenv[$j]:-}" ]; then
    mapfile -t jenv < <(printf '%s' "${jobenv[$j]}")
    shown=" env=$(IFS=,; echo "${jenv[*]}")"
  fi
  if [ "$in_lease" -eq 1 ]; then
    # the caller's lease: no locked-job.sh, the grace refreshed before and after the job
    touch "$grace" || log "warning: cannot touch $grace before $j"
    log "start $j in-lease gpus=$HIP_VISIBLE_DEVICES$shown"
    env ${jenv[@]+"${jenv[@]}"} TOOLKIT_DIR="$toolkit" "$server_job" "$jobs/$j.job" "$jobs/$j" \
      > "$jobs/$j.job.log" 2>&1 < /dev/null || rc=$?
    touch "$grace" || log "warning: cannot touch $grace after $j"
  else
  log "start $j lease=$prefix-$j${count:+ count=$count}$shown"
  env "${lease_env[@]}" ${jenv[@]+"${jenv[@]}"} GPU_LEASE_NAME="$prefix-$j" TOOLKIT_DIR="$toolkit" \
    "$locked" "$jobs/$j-rec" "$server_job" "$jobs/$j.job" "$jobs/$j" > "$jobs/$j.job.log" 2>&1 < /dev/null || rc=$?
  fi
  granted=
  if [ "$in_lease" -eq 1 ]; then
    granted=" in-lease gpus=$HIP_VISIBLE_DEVICES"
  elif [ -n "$count" ]; then
    granted=$(cat "$jobs/$j-rec/gpus" 2>/dev/null) || granted=none
    granted=" gpus=${granted:-none}"
  fi
  log "end $j rc=$rc$granted"
  snap "$j" after
  ran=$((ran + 1)); [ "$rc" -eq 0 ] || failed=$((failed + 1))
  if [ "$rc" -eq 0 ] && [ -n "${retry_of[$j]:-}" ]; then  # the retried JOB's failure is recovered
    failed=$((failed - 1)) recovered=$((recovered + 1))
  fi
  if [ "$rc" -ne 0 ] && [ -n "${retry[$j]:-}" ]; then
    log "retry ${retry[$j]} after failed $j rc=$rc"
    queue=("${queue[@]:0:qi}" "${retry[$j]}" "${queue[@]:qi}")
  elif [ "$rc" -ne 0 ] && [ "$stop_after_failure" -eq 1 ]; then stopped="after failed $j rc=$rc"; fi
done
rec_note=; [ "$recovered" -eq 0 ] || rec_note=" recovered=$recovered"
log "lane done: ran=$ran failed=$failed skipped=$skipped$rec_note${head_failed:+ (head check failed)}${stopped:+ (stopped $stopped)}"
[ "$failed" -eq 0 ] && [ -z "$head_failed" ]
}
main "$@"; exit
