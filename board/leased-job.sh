#!/usr/bin/env bash
# leased-job.sh — lease GPUs from the host's per-GPU locks (and, if given, take a lock inside the lease),
# then run one GPU job under gpu-job.sh, recording the wait.
#
#   GPU_LEASE_PREFIX=<user>-<project>- board/leased-job.sh <record-dir> <command> [args...]
#
# Runs  $GPU_LEASE_BIN run --gpus $GPUS --name $GPU_LEASE_PREFIX$GPU_LEASE_NAME --wait $GPU_LEASE_WAIT
#         --job-dir <record-dir>/lease-<UTC> --
#       [$GPU_LEASE_LOCK] env HIP_VISIBLE_DEVICES=$GPUS board/gpu-job.sh <record-dir> <command...>
# with GPUS=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}. With GPU_LEASE_SETS, one such run per candidate set S, in the
# background, named ...$GPU_LEASE_NAME-g<S without commas>, with job dir <record-dir>/lease-<UTC>-g<S, commas as
# dashes> and its command prefixed by `leased-job.sh --claim` (below). The inputs are the caller's policy:
#   GPU_LEASE_PREFIX   required: the name prefix that tells other users whose job it is
#                      (`gpu-lease status` shows the name)
#   GPU_LEASE_NAME     the rest of the name; default <parent dir name>-<record-dir name>, so the jobs
#                      $OUT/w-a/rec and $OUT/w-b/rec differ
#   GPU_LEASE_WAIT     seconds to wait for the leases and for GPUs free of other users' processes (default
#                      31536000, a year: the job waits until granted); gpu-lease exits 75 when it expires. A waiting request holds no GPU (gpu-lease
#                      drops a partial claim), so one that gives up starts its wait over behind every job
#                      queued since
#   GPU_LEASE_SETS     space-separated candidate GPU sets ("0,1 2,3 4,5 6,7", a repeated set counted once); the
#                      job runs on whichever is granted first. Every set is requested at once, each with its own gpu-lease wait, so the
#                      job keeps its place in every queue; the first admitted set claims the job (mkdir of
#                      <record-dir>/.lease-winner), a set admitted later finds the claim taken and exits at once,
#                      and the requests still waiting are stopped. Sets admitted together therefore each hold
#                      their own lease for about a second before the losers exit (`gpu-lease status` shows
#                      them admitted and released): GPU_LEASE_COUNT=1 on four free GPUs briefly held four
#                      single-GPU leases. A caller that must never hold more than one set names fewer sets. The granted set is in <record-dir>/gpus and
#                      reaches the job as HIP_VISIBLE_DEVICES. Unset: the one set HIP_VISIBLE_DEVICES (which is
#                      checked as below either way)
#   GPU_LEASE_POLL     with GPU_LEASE_SETS, seconds between checks for a claimed set (default 2)
#   GPU_LEASE_WAIT_STATUS_EVERY_S   N (whole seconds; default 0: off) samples `gpu-lease status` every N s while the
#                      job waits, from the request until gpu-job.sh starts (the lease and the lock granted) or
#                      gpu-lease exits without starting it, into lease-status-waiting.txt (below): who holds the
#                      GPUs while this job queues, which gpu-job.sh's GPU_JOB_LEASE_STATUS_EVERY_S cannot record
#                      because gpu-job.sh starts only at the grant. Each sample is one `gpu-lease status` (a
#                      non-blocking probe of every GPU's lock, as any status call)
#   GPU_LEASE_LOCK     a lock command run inside the lease, before gpu-job.sh, such as board/gpu-lock (the
#                      single-file lock the user's other containers take); empty or unset: none
#   GPU_LEASE_SOLE     a lock file (e.g. <request cache>/lease.sole) this job holds (flock) from its request to its
#                      end, its waiting included: a second job naming the same file while one waits or runs exits 2
#                      at once instead of queueing a second lease. For a caller allowed one lease at a time
#                      (`gpu-lease status` does not list waiting requests, so it cannot tell). The lock is held
#                      by this script and every process it starts, so one that outlives the job (a daemon)
#                      keeps it
#   GPU_LEASE_AFTER    a lease name (the full --name, prefix included): before its request this job waits until no
#                      `gpu-lease run ... --name GPU_LEASE_AFTER` process is left on the host (the process table, not
#                      `gpu-lease status`, whose notes can be stale), polling every GPU_LEASE_AFTER_POLL_S (default 30)
#                      seconds, then records lease-after-released-utc; past GPU_LEASE_AFTER_MAX_S seconds (default 0:
#                      no bound) it exits 75 without a request. For a job queued behind one of ours that holds the
#                      GPUs (r3-scr6 and r3-scr7 each wrote a watcher for this)
#   GPU_LEASE_BIN      default /data/lock/gpu-lease: amd-tracking's gpu-lease beside the host's per-GPU
#                      lock files, which every user of the host waits on. It ends the job after 2 minutes
#                      at 0% use on every leased GPU once 10 minutes of start-up grace have passed; a job
#                      refreshes that grace by touching $GPU_LEASE_GRACE_FILE
# Records into <record-dir>, beside gpu-job.sh's files (the lock-* names cover the lease plus the lock):
#   lock-requested-utc   UTC time (ns) just before gpu-lease is invoked
#   pgid                 the process group of this leased-job.sh (signal it to stop the job, waiting or running)
#   lock-wait-seconds    gpu-job.sh's lock_acquired_utc minus lock-requested-utc, seconds (NA when the
#                        job never started, e.g. the lease or the lock was not granted)
#   lock-released-utc    UTC time (ns) after gpu-lease (and with it the leases and the lock) has exited
#   lease-after-released-utc   with GPU_LEASE_AFTER, UTC time (ns) the job saw that lease gone, and its name
#   lease-dir            the gpu-lease job directory (status.json, events.jsonl); with GPU_LEASE_SETS, the
#                        granted set's (none granted: the path without the -g suffix, never created)
#   gpus                 the GPU set the job ran on (with GPU_LEASE_SETS, the granted set; none granted: not written)
#   .lease-winner/       with GPU_LEASE_SETS, the claim: created by the first admitted set, holding its gpus
#   rc                   exit status of gpu-lease: the command's, 75 not admitted, 124 stopped as idle,
#                        130 stopped by `gpu-lease stop` or a signal; with GPU_LEASE_SETS, the granted set's
#                        gpu-lease, or with none granted 75 unless a candidate exited with another status
#                        than 0 or 75 (then the last such), or 128 + the signal's number when TERM, INT or
#                        HUP stopped the wait (the candidates are stopped and these records still written)
#   lease-status-waiting.txt   with GPU_LEASE_WAIT_STATUS_EVERY_S=N only: every N s while the job waits a
#                        `=== <UTC>` line and `gpu-lease status` (`gpu-lease status exit <n>` after it when it
#                        fails; `no gpu-lease at <path>` without one), each sample appended whole (one cut short by
#                        the stop is dropped), checked each second for the start; then, once
#                        gpu-lease has exited, one `=== <UTC> ended: gpu-job.sh started <lock_acquired_utc>` or
#                        `=== <UTC> ended: gpu-lease exited <rc> before gpu-job.sh started` line
# A re-queue (another leased-job.sh with the same <record-dir>) keeps the earlier lease's records:
#   once-per-lease records, which each lease writes anew (lock-requested-utc, pgid, lease-dir, gpus, rc,
#                        lock-released-utc, lock-wait-seconds, and gpu-job.sh's times.txt, settings.txt, gpucore.txt and
#                        its amd-smi-, rocm-smi-, df-, meminfo- and lease-status- -before.txt and -after.txt; the
#                        claim .lease-winner/ is not a record and is removed as before), are moved, before the new lease
#                        is requested, into the
#                        earlier lease's own job directory <record-dir>/<basename of its lease-dir record> (created
#                        when gpu-lease never made it; <record-dir>/lease-<UTC now>-earlier when lease-dir is absent
#                        or not such a name, or the directory already holds one of those names), and one
#                        `leased-job: kept the earlier lease's records in DIR (N files)` line goes to stderr. So the
#                        top-level names are always the latest lease's, as readers expect, and every earlier lease's
#                        are under its lease-<UTC>/ with the same names (a record dir of its own for a reader, e.g.
#                        tokenspeed/serving/step_proxy.py --lease-record; serving/keep_point.sh keeps lease-*/).
#                        Only after the checks above (a usage error or GPU_LEASE_SOLE refusal moves nothing)
#   time series, which every lease appends to with a UTC stamp per sample (lease-status-waiting.txt, gpu-job.sh's
#                        lease-status-during.txt, host-cpu.jsonl and gpu-metrics.jsonl with one header per lease,
#                        host-cpu.err, gpu-metrics.err), stay
#                        where they are and hold every lease's samples: readers select them by time window
#   GPU core files (gpucore.<pid>) stay where gpu-job.sh's HSA_COREDUMP_PATTERN put them
# Prints the wait at the end and exits with that status (2 on usage, without GPU_LEASE_PREFIX, when the command (past
# leading `env VAR=V` and `timeout ... DURATION` words) is no executable file or command, or when
# HIP_VISIBLE_DEVICES or a GPU_LEASE_SETS set is not a comma list such as 0,1,2,3: gpu-lease takes a range
# but HIP does not, or GPU_LEASE_WAIT_STATUS_EVERY_S is not whole seconds).
set -euo pipefail
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {

# internal: run inside one candidate set's lease (GPU_LEASE_SETS); the first set to get here claims the job
if [ "${1:-}" = --claim ]; then
    mkdir "$2" 2>/dev/null || exit 0
    echo "$3" > "$2/gpus"
    shift 3
    exec "$@"
fi

if [ "$#" -lt 2 ]; then
    echo "usage: GPU_LEASE_PREFIX=<prefix> leased-job.sh <record-dir> <command> [args...]" >&2
    exit 2
fi
[ -n "${GPU_LEASE_PREFIX:-}" ] || { echo "leased-job.sh: set GPU_LEASE_PREFIX, the lease name prefix (<user>-<project>-)" >&2; exit 2; }
wait_every=${GPU_LEASE_WAIT_STATUS_EVERY_S:-0}
case "$wait_every" in ''|*[!0-9]*) echo "leased-job.sh: GPU_LEASE_WAIT_STATUS_EVERY_S must be whole seconds, got '$wait_every'" >&2; exit 2 ;; esac
wait_every=$((10#$wait_every))
after_poll=${GPU_LEASE_AFTER_POLL_S:-30} after_max=${GPU_LEASE_AFTER_MAX_S:-0}
for v in "$after_poll" "$after_max"; do
    case "$v" in ''|*[!0-9]*) echo "leased-job.sh: GPU_LEASE_AFTER_POLL_S and GPU_LEASE_AFTER_MAX_S must be whole seconds, got '$v'" >&2; exit 2 ;; esac
done
after_poll=$((10#$after_poll)) after_max=$((10#$after_max))
here=$(cd "$(dirname "$0")" && pwd)
rec=$1; shift
mkdir -p "$rec"
rec=$(cd "$rec" && pwd)
lease_bin=${GPU_LEASE_BIN:-/data/lock/gpu-lease}
hip=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# gpu-lease takes ranges (0-3,6) but HIP does not, and the set is passed to the job as given.
[[ "$hip" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "leased-job.sh: HIP_VISIBLE_DEVICES must be a comma list of GPUs, got '$hip'" >&2; exit 2; }
lease_wait=${GPU_LEASE_WAIT:-31536000}
if [ -n "${GPU_LEASE_LOCK:-}" ]; then
    lock=("$GPU_LEASE_LOCK"); lock_label=$GPU_LEASE_LOCK
else
    lock=(); lock_label="no lock"
fi
lease_name=${GPU_LEASE_NAME:-$(basename "$(dirname "$rec")")-$(basename "$rec")}
# The command must be able to run before any lease is requested: a grant to a command that cannot start ends at once
# and costs its wait (a driver without its execute bit, run through `timeout`). Leading `env VAR=V` words and a
# `timeout [-OPTION...] DURATION` are looked through to the program they run.
prog=("$@"); i=0
if [ "${prog[0]}" = env ]; then i=1; while [ "$i" -lt "${#prog[@]}" ] && [[ "${prog[$i]}" == *=* ]]; do i=$((i + 1)); done; fi
if [ "${prog[$i]:-}" = timeout ]; then
    i=$((i + 1)); while [[ "${prog[$i]:-}" == -* ]]; do i=$((i + 1)); done; i=$((i + 1))
fi
run=${prog[$i]:-}
if [[ "$run" == */* ]]; then
    [ -f "$run" ] && [ -x "$run" ] || { echo "leased-job.sh: $run is not an executable file; no lease requested" >&2; exit 2; }
elif [ -n "$run" ]; then
    command -v -- "$run" > /dev/null || { echo "leased-job.sh: $run is not a command here; no lease requested" >&2; exit 2; }
fi
if [ -n "${GPU_LEASE_SOLE:-}" ]; then
    exec {sole_fd}>>"$GPU_LEASE_SOLE"
    flock -n "$sole_fd" || { echo "leased-job.sh: another job holds GPU_LEASE_SOLE $GPU_LEASE_SOLE (waiting for or holding its lease); one at a time" >&2; exit 2; }
fi

# a re-queue: the earlier lease's once-per-lease records into its own lease directory (header)
once=(lease-after-released-utc lock-requested-utc pgid lease-dir gpus rc lock-released-utc lock-wait-seconds times.txt settings.txt gpucore.txt
      amd-smi-before.txt amd-smi-after.txt rocm-smi-before.txt rocm-smi-after.txt df-before.txt df-after.txt
      meminfo-before.txt meminfo-after.txt lease-status-before.txt lease-status-after.txt)
found=()
for f in "${once[@]}"; do [ ! -e "$rec/$f" ] || found+=("$f"); done
if [ "${#found[@]}" -gt 0 ]; then
    earlier=$(head -n 1 "$rec/lease-dir" 2>/dev/null) || earlier=""
    earlier=${earlier##*/}
    [[ "$earlier" =~ ^lease-[0-9]{8}T[0-9]+(-g[0-9]+(-[0-9]+)*)?$ ]] || earlier=""
    for f in "${found[@]}"; do [ -z "$earlier" ] || [ ! -e "$rec/$earlier/$f" ] || earlier=""; done
    [ -n "$earlier" ] || earlier="lease-$(date -u +%Y%m%dT%H%M%S%N)-earlier"
    mkdir -p "$rec/$earlier"
    for f in "${found[@]}"; do mv "$rec/$f" "$rec/$earlier/"; done
    echo "leased-job: kept the earlier lease's records in $rec/$earlier (${#found[@]} files)" >&2
fi

stamp_ns() { date -u +%Y-%m-%dT%H:%M:%S.%NZ; }
if [ -n "${GPU_LEASE_AFTER:-}" ]; then
    leased() {  # a `gpu-lease run ... --name GPU_LEASE_AFTER` process is alive (fields compared, no pattern)
        ps -eo args= | awk -v n="$GPU_LEASE_AFTER" '{ g = r = 0
            for (i = 1; i <= NF; i++) { if (i <= 2 && $i ~ /(^|\/)gpu-lease$/) g = 1; else if (g && $i == "run") r = 1
                                       else if (r && $i == "--name" && $(i + 1) == n) f = 1 } } END { exit !f }'
    }
    start=$SECONDS
    echo "leased-job: waiting for lease $GPU_LEASE_AFTER to be released before requesting" >&2
    while leased; do
        if [ "$after_max" -gt 0 ] && [ $((SECONDS - start)) -ge "$after_max" ]; then
            echo "leased-job: lease $GPU_LEASE_AFTER still held after ${after_max} s (GPU_LEASE_AFTER_MAX_S); no lease requested" >&2
            exit 75
        fi
        sleep "$after_poll"
    done
    echo "$(stamp_ns) $GPU_LEASE_AFTER" > "$rec/lease-after-released-utc"
fi
requested=$(stamp_ns)
requested_ns=$(date -u -d "$requested" +%s%N)
echo "$requested" > "$rec/lock-requested-utc"
# this job's process group, the one to signal to stop it (a `setsid ... &` from a job-control shell leaves $!
# naming an exiting wrapper)
ps -o pgid= -p "$$" | tr -d ' ' > "$rec/pgid"
lease_dir="$rec/lease-$(date -u +%Y%m%dT%H%M%S%N)"
echo "$lease_dir" > "$rec/lease-dir"
echo "leased-job: GPUs ${GPU_LEASE_SETS:-$hip} requested $requested ($lease_bin, then $lock_label)" >&2

# GPU_LEASE_WAIT_STATUS_EVERY_S: who holds the GPUs while this job waits (header)
started() {  # gpu-job.sh started this job: times.txt has a lock_acquired_utc at or after the request (not a stale one)
    local a a_ns
    a=$(awk '$1 == "lock_acquired_utc" {print $2; exit}' "$rec/times.txt" 2>/dev/null) || return 1
    [ -n "$a" ] && a_ns=$(date -u -d "$a" +%s%N 2>/dev/null) && [ "$a_ns" -ge "$((requested_ns / 1000000 * 1000000))" ]
}
wait_status() {  # in the background from the request until the job starts or this script is gone
    local out="$rec/lease-status-waiting.txt" part="$rec/.lease-status-waiting.part" i
    # stopped (TERM) with the status call or sleep in flight: those end too, and the partial sample is dropped
    trap 'kill $(jobs -p) 2>/dev/null || true; rm -f "$part"; exit 0' TERM  # errexit: kill fails without a job
    while kill -0 "$$" 2>/dev/null && ! started; do
        echo "=== $(stamp_ns)" > "$part"
        if [ -x "$lease_bin" ]; then
            "$lease_bin" status >> "$part" 2>&1 & wait "$!" || echo "gpu-lease status exit $?" >> "$part"
        else
            echo "no gpu-lease at $lease_bin" >> "$part"
        fi
        cat "$part" >> "$out"  # a whole sample (a TERM waits for cat)
        for ((i = 0; i < wait_every; i++)); do
            ! started || break
            sleep 1 & wait "$!" || true
        done
    done
    rm -f "$part"
}
sampler=""
start_wait_status() {  # started just before gpu-lease is invoked; its stdio is not the job's
    [ "$wait_every" -gt 0 ] || return 0
    wait_status </dev/null >/dev/null 2>>"$rec/lease-status-waiting.txt" &
    sampler=$!
}

rc=0
if [ -z "${GPU_LEASE_SETS:-}" ]; then
    echo "$hip" > "$rec/gpus"
    start_wait_status
    "$lease_bin" run --gpus "$hip" --name "$GPU_LEASE_PREFIX$lease_name" --wait "$lease_wait" \
        --job-dir "$lease_dir" -- \
        "${lock[@]}" env HIP_VISIBLE_DEVICES="$hip" "$here/gpu-job.sh" "$rec" "$@" || rc=$?
else
    read -r -a given <<< "$GPU_LEASE_SETS"
    sets=()  # each set once: two requests for one set would share its claim and its pid lookup
    for s in "${given[@]}"; do
        [[ "$s" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "leased-job.sh: GPU_LEASE_SETS holds '$s', not a comma list of GPUs" >&2; exit 2; }
        [[ " ${sets[*]} " == *" $s "* ]] || sets+=("$s")
    done
    win="$rec/.lease-winner"
    rm -rf "$win"
    declare -A set_of=() dir_of=()
    pids=()
    start_wait_status
    for s in "${sets[@]}"; do
        d="$lease_dir-g${s//,/-}"
        "$lease_bin" run --gpus "$s" --name "$GPU_LEASE_PREFIX$lease_name-g${s//,/}" --wait "$lease_wait" \
            --job-dir "$d" -- \
            "$here/leased-job.sh" --claim "$win" "$s" \
            "${lock[@]}" env HIP_VISIBLE_DEVICES="$s" "$here/gpu-job.sh" "$rec" "$@" &
        pids+=("$!"); set_of[$!]=$s; dir_of[$!]=$d
    done
    # A stop while waiting (TERM to the whole process group, as a worker's cutoff sends) ends the candidates and
    # still writes the records below: the killed sleep must not end the script under errexit (r21-gate of run
    # 20261230T144710Z-f9355b889c exited 143 with no rc, release or wait file).
    stopped=""
    for sig in TERM INT HUP; do
        # shellcheck disable=SC2064  # the signal's exit status is fixed here, per signal
        trap "stopped=\$((128 + $(kill -l "$sig"))); kill -TERM \"\${pids[@]}\" 2>/dev/null || true" "$sig"
    done
    while [ ! -s "$win/gpus" ]; do
        alive=""
        for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ -n "$alive" ] || break
        sleep "${GPU_LEASE_POLL:-2}" || true
    done
    if [ -s "$win/gpus" ]; then
        granted=$(cat "$win/gpus"); winner=""
        for p in "${pids[@]}"; do
            if [ "${set_of[$p]}" = "$granted" ]; then winner=$p; else kill -TERM "$p" 2>/dev/null || true; fi
        done
        for p in "${pids[@]}"; do [ "$p" = "$winner" ] || wait "$p" 2>/dev/null || true; done
        echo "$granted" > "$rec/gpus"
        echo "${dir_of[$winner]}" > "$rec/lease-dir"
        echo "leased-job: GPUs $granted granted (candidates: ${sets[*]})" >&2
        wait "$winner" || rc=$?
    else
        rc=75
        for p in "${pids[@]}"; do st=0; wait "$p" || st=$?; [ "$st" = 75 ] || [ "$st" = 0 ] || rc=$st; done
        [ -z "$stopped" ] || rc=$stopped
    fi
    trap - TERM INT HUP
fi
if [ -n "$sampler" ]; then
    # it ends by itself at the grant, hours ago for a long job: signal its PID only while it is still our running job
    if [[ $'\n'"$(jobs -rp)"$'\n' == *$'\n'"$sampler"$'\n'* ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
    rm -f "$rec/.lease-status-waiting.part"  # the sampler removes it; this also covers a sampler stopped before its trap
    if started; then
        ended="gpu-job.sh started $(awk '$1 == "lock_acquired_utc" {print $2; exit}' "$rec/times.txt")"
    else
        ended="gpu-lease exited $rc before gpu-job.sh started"
    fi
    echo "=== $(stamp_ns) ended: $ended" >> "$rec/lease-status-waiting.txt"
fi

stamp_ns > "$rec/lock-released-utc"
echo "$rc" > "$rec/rc"

# gpu-job.sh writes "lock_acquired_utc <time>" first thing; a stale times.txt from an earlier job in the
# same record dir predates the request and is not used.
wait_s=NA
acquired=$(awk '$1 == "lock_acquired_utc" {print $2; exit}' "$rec/times.txt" 2>/dev/null || true)
if [ -n "$acquired" ]; then
    acquired_ns=$(date -u -d "$acquired" +%s%N 2>/dev/null || echo "")
    if [ -n "$acquired_ns" ] && [ "$acquired_ns" -ge "$((requested_ns / 1000000 * 1000000))" ]; then
        wait_s=$(awk -v a="$acquired_ns" -v r="$requested_ns" 'BEGIN { d = (a - r) / 1e9; if (d < 0) d = 0; printf "%.3f", d }')
    fi
fi
echo "$wait_s" > "$rec/lock-wait-seconds"
echo "leased-job: lock wait ${wait_s} s (requested $requested, acquired ${acquired:-NA}), released $(cat "$rec/lock-released-utc"), exit status $rc" >&2
exit "$rc"
}
main "$@"; exit
