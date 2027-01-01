#!/usr/bin/env bash
# Tests for leased-job.sh without a GPU: a fake gpu-lease that records its arguments and runs the command,
# a fake lock that waits then execs its arguments, fake smi tools, a fake command.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
# the stand-ins of gpu-lease, the lock and amd-smi/rocm-smi (their headers say what each does)
S=$here/stand-ins
export GPU_JOB_AMD_SMI=$S/smi GPU_JOB_ROCM_SMI=$S/smi GPU_JOB_DF_PATH=$t GPU_JOB_MIN_FREE_GB=0
export GPU_LEASE_BIN=$S/gpu-lease FAKE_LEASE_LOG=$t/lease.log GPU_LEASE_PREFIX=me-proj-
# the cases set these themselves; the caller's would change the defaults under test
unset HIP_VISIBLE_DEVICES GPU_LEASE_NAME GPU_LEASE_WAIT GPU_LEASE_LOCK GPU_LEASE_SETS FAKE_FREE GPU_LEASE_WAIT_STATUS_EVERY_S
ts_re='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{9}Z$'

# 1. waits ~1 s for the lock; default HIP_VISIBLE_DEVICES; gpu-job.sh ran (core dumps off); status passed through
rc=0
GPU_LEASE_LOCK=$S/gpu-lock FAKE_LOCK_WAIT=1 "$here/leased-job.sh" "$t/rec1" bash -c 'echo "hip=$HIP_VISIBLE_DEVICES c=$(ulimit -c)" > "$0/out"; exit 7' "$t" 2> "$t/err1" || rc=$?
[ "$rc" -eq 7 ] || fail "exit status $rc, expected 7"
grep -q '^hip=0,1,2,3,4,5,6,7 c=0$' "$t/out" || fail "command env: $(cat "$t/out")"
grep -Eq "$ts_re" "$t/rec1/lock-requested-utc" || fail "lock-requested-utc: $(cat "$t/rec1/lock-requested-utc")"
grep -Eq "$ts_re" "$t/rec1/lock-released-utc" || fail "lock-released-utc: $(cat "$t/rec1/lock-released-utc")"
[ "$(cat "$t/rec1/rc")" = 7 ] || fail "rc file: $(cat "$t/rec1/rc")"
w=$(cat "$t/rec1/lock-wait-seconds")
awk -v w="$w" 'BEGIN { exit !(w >= 0.9 && w < 5) }' || fail "lock wait $w, expected about 1 s"
grep -q "lock wait $w s" "$t/err1" || fail "wait not printed: $(cat "$t/err1")"
grep -q "then $S/gpu-lock)" "$t/err1" || fail "lock not named: $(cat "$t/err1")"
grep -q '^exit_status 7' "$t/rec1/times.txt" || fail "gpu-job.sh times.txt missing"
[ -s "$t/rec1/amd-smi-before.txt" ] || fail "gpu-job.sh snapshots missing"
req=$(date -u -d "$(cat "$t/rec1/lock-requested-utc")" +%s%N); rel=$(date -u -d "$(cat "$t/rec1/lock-released-utc")" +%s%N)
[ "$rel" -gt "$req" ] || fail "released before requested"

# 2. HIP_VISIBLE_DEVICES from the caller is kept; success exits 0; without a lock the grant is immediate
FAKE_LOCK_LOG=$t/lock.log HIP_VISIBLE_DEVICES=3 "$here/leased-job.sh" "$t/rec2" bash -c 'echo "$HIP_VISIBLE_DEVICES" > "$0/out2"' "$t" 2> "$t/err2" || fail "success did not exit 0"
[ "$(cat "$t/out2")" = 3 ] || fail "HIP_VISIBLE_DEVICES override: $(cat "$t/out2")"
[ "$(cat "$t/rec2/rc")" = 0 ] || fail "rc file not 0"
[ ! -e "$t/lock.log" ] || fail "a lock was taken without GPU_LEASE_LOCK"
grep -q 'then no lock)' "$t/err2" || fail "no-lock label: $(cat "$t/err2")"
awk -v w="$(cat "$t/rec2/lock-wait-seconds")" 'BEGIN { exit !(w >= 0 && w < 0.9) }' || fail "immediate wait $(cat "$t/rec2/lock-wait-seconds")"

# 3. the lock fails before granting: its status is returned, the command never ran, wait is NA (job 1's records in
#    the same record dir moved into its lease dir first, R1 below; its times.txt is not used)
rc=0
GPU_LEASE_LOCK=$S/broken-lock "$here/leased-job.sh" "$t/rec1" touch "$t/ran" 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "broken lock exit $rc, expected 2"
[ ! -e "$t/ran" ] || fail "command ran without the lock"
[ "$(cat "$t/rec1/lock-wait-seconds")" = NA ] || fail "wait without lock: $(cat "$t/rec1/lock-wait-seconds")"
[ "$(cat "$t/rec1/rc")" = 2 ] || fail "rc file after broken lock"

# 4. the lease: all eight GPUs by default, the prefix plus the record dir and its parent (or GPU_LEASE_NAME),
#    a year (31536000 s) by default or GPU_LEASE_WAIT as given, a new job dir; a refused lease returns 75 and runs nothing
p=$(basename "$t")
grep -q -- '--gpus 0,1,2,3,4,5,6,7 --name me-proj-'"$p"'-rec1 --wait 31536000 --job-dir '"$t"'/rec1/lease-' "$t/lease.log" || fail "lease arguments: $(head -1 "$t/lease.log")"
grep -q -- '--gpus 3 --name me-proj-'"$p"'-rec2 --wait 31536000 ' "$t/lease.log" || fail "lease GPUs from HIP_VISIBLE_DEVICES"
GPU_LEASE_WAIT=18000 "$here/leased-job.sh" "$t/rec3" true 2>/dev/null
grep -q -- '--name me-proj-'"$p"'-rec3 --wait 18000 ' "$t/lease.log" || fail "GPU_LEASE_WAIT not passed"
GPU_LEASE_NAME=w-skips "$here/leased-job.sh" "$t/rec7" true 2>/dev/null
grep -q -- '--name me-proj-w-skips ' "$t/lease.log" || fail "GPU_LEASE_NAME not used: $(tail -1 "$t/lease.log")"
[ -d "$(cat "$t/rec2/lease-dir")" ] || fail "lease-dir not recorded"
rc=0; FAKE_LEASE_REFUSE=1 "$here/leased-job.sh" "$t/rec5" touch "$t/ran5" 2>/dev/null || rc=$?
[ "$rc" -eq 75 ] || fail "refused lease exit $rc, expected 75"
[ ! -e "$t/ran5" ] || fail "command ran without the lease"
[ "$(cat "$t/rec5/lock-wait-seconds")" = NA ] || fail "wait without lease"

# 5. usage errors are 2 and create nothing: no command, no prefix; a GPU range runs nothing
rc=0; "$here/leased-job.sh" "$t/rec4" 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "usage exit $rc, expected 2"
[ ! -e "$t/rec4" ] || fail "usage error created the record dir"
rc=0; GPU_LEASE_PREFIX= "$here/leased-job.sh" "$t/rec6" touch "$t/ran6" 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] && [ ! -e "$t/ran6" ] && [ ! -e "$t/rec6" ] || fail "a missing prefix was not refused (exit $rc)"
rc=0; HIP_VISIBLE_DEVICES=0-3 "$here/leased-job.sh" "$t/rec8" touch "$t/ran8" 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] && [ ! -e "$t/ran8" ] || fail "a GPU range was not refused (exit $rc)"

# 6. both scripts are one main function run by their last line (a rewrite while a job runs cannot reach it)
for s in leased-job.sh gpu-job.sh; do
  [ "$(tail -n 1 "$here/$s")" = 'main "$@"; exit' ] || fail "$s does not end with main \"\$@\"; exit"
done
# 7. GPU_LEASE_WAIT_STATUS_EVERY_S: unset, no sampler ran (cases 1 and 2); =1 samples `gpu-lease status` each second
#    while the lease waits (FAKE_LEASE_DELAY 2.5 s) and stops at the grant, before the command starts
[ ! -e "$t/rec1/lease-status-waiting.txt" ] && [ ! -e "$t/rec2/lease-status-waiting.txt" ] || fail "W1 a sampler ran unset"
GPU_LEASE_WAIT_STATUS_EVERY_S=1 FAKE_LEASE_DELAY=2.5 "$here/leased-job.sh" "$t/rec9" sleep 2 2> /dev/null || fail "W1 job failed"
f=$t/rec9/lease-status-waiting.txt stamp_re='^=== [0-9T:.-]*Z$'
n=$(grep -c "$stamp_re" "$f" || true)
[ "$n" -ge 2 ] && [ "$n" -le 4 ] || fail "W1 $n samples during a 2.5 s wait: $(cat "$f")"
[ "$(grep -c '^fake-lease status: ' "$f")" -eq "$n" ] || fail "W1 one status per sample: $(cat "$f")"
acq=$(awk '$1 == "lock_acquired_utc" {print $2}' "$t/rec9/times.txt")
tail -n 1 "$f" | grep -Eq "^=== [0-9T:.-]+Z ended: gpu-job.sh started $acq\$" || fail "W1 end line: $(tail -n 1 "$f")"
last=$(grep "$stamp_re" "$f" | tail -n 1 | cut -d' ' -f2); start=$(awk '$1 == "start_utc" {print $2}' "$t/rec9/times.txt")
[ "$(date -u -d "$last" +%s%N)" -lt "$(date -u -d "$start" +%s%N)" ] || fail "W1 sampled after the start ($last, $start)"
# W2. a refused lease: the end line names gpu-lease's status and that the job never started
rc=0; FAKE_LEASE_REFUSE=1 GPU_LEASE_WAIT_STATUS_EVERY_S=1 "$here/leased-job.sh" "$t/rec10" true 2> /dev/null || rc=$?
[ "$rc" -eq 75 ] || fail "W2 exit status $rc, expected 75"
f=$t/rec10/lease-status-waiting.txt
tail -n 1 "$f" | grep -Eq '^=== [0-9T:.-]+Z ended: gpu-lease exited 75 before gpu-job.sh started$' || fail "W2 end line: $(cat "$f")"
# a sample cut short by the stop is dropped whole, and its scratch file with it
[ "$(grep -c "$stamp_re" "$f" || true)" -eq "$(grep -c '^fake-lease status: ' "$f" || true)" ] || fail "W2 partial sample: $(cat "$f")"
[ ! -e "$t/rec10/.lease-status-waiting.part" ] && [ ! -e "$t/rec9/.lease-status-waiting.part" ] || fail "W2 a .part file was left"
# W3. not whole seconds: usage error 2, nothing created, no lease requested
lines=$(wc -l < "$t/lease.log"); rc=0
GPU_LEASE_WAIT_STATUS_EVERY_S=1s "$here/leased-job.sh" "$t/rec11" true 2> /dev/null || rc=$?
[ "$rc" -eq 2 ] && [ ! -e "$t/rec11" ] && [ "$(wc -l < "$t/lease.log")" -eq "$lines" ] || fail "W3 '1s' was not refused (exit $rc)"

# candidate sets (GPU_LEASE_SETS): the fake gpu-lease grants only the sets in FAKE_FREE
# S1. two candidate sets, only 2,3 free: the job runs once on 2,3, the waiting 0,1 request is stopped
: > "$t/lease.log"; rc=0
FAKE_FREE="2,3" GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 \
  "$here/leased-job.sh" "$t/recs1" bash -c 'echo "hip=$HIP_VISIBLE_DEVICES" >> "$0/s1out"; exit 3' "$t" 2> "$t/errs1" || rc=$?
[ "$rc" -eq 3 ] || fail "S1 exit status $rc, expected 3: $(cat "$t/errs1")"
[ "$(cat "$t/s1out")" = "hip=2,3" ] || fail "S1 command ran as: $(cat "$t/s1out")"
[ "$(cat "$t/recs1/gpus")" = "2,3" ] || fail "S1 gpus record: $(cat "$t/recs1/gpus")"
grep -q '^stopped 0,1$' "$t/lease.log" || fail "S1 waiting set not stopped: $(cat "$t/lease.log")"
grep -q 'lease-.*-g2-3$' "$t/recs1/lease-dir" || fail "S1 lease-dir: $(cat "$t/recs1/lease-dir")"
grep -q 'GPUs 2,3 granted (candidates: 0,1 2,3)' "$t/errs1" || fail "S1 grant not printed: $(cat "$t/errs1")"

# S2. both sets free: the job still runs exactly once
rc=0
FAKE_FREE="0,1 2,3" GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 \
  "$here/leased-job.sh" "$t/recs2" bash -c 'echo run >> "$0/s2out"' "$t" 2> "$t/errs2" || rc=$?
[ "$rc" -eq 0 ] || fail "S2 exit status $rc: $(cat "$t/errs2")"
[ "$(wc -l < "$t/s2out")" -eq 1 ] || fail "S2 ran $(wc -l < "$t/s2out") times"

# S3. no set granted before every wait ends: 75, the command never ran
rc=0
FAKE_FREE="" FAKE_WAIT=1 GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 \
  "$here/leased-job.sh" "$t/recs3" bash -c 'echo run > "$0/s3out"' "$t" 2> "$t/errs3" || rc=$?
[ "$rc" -eq 75 ] || fail "S3 exit status $rc, expected 75"
[ ! -e "$t/s3out" ] || fail "S3 command ran"

# S4. a malformed set is a usage error
rc=0
GPU_LEASE_SETS="0-1" "$here/leased-job.sh" "$t/recs4" true 2> /dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "S4 exit status $rc, expected 2"

# S6. the record dir names the job's process group
[ "$(cat "$t/recs1/pgid")" -gt 0 ] 2>/dev/null || fail "S6 pgid record: $(cat "$t/recs1/pgid" 2>&1)"

# S5. a repeated set is requested once, and its run's exit status is the job's
: > "$t/lease.log"; rc=0
FAKE_FREE="2,3" GPU_LEASE_SETS="2,3 0,1 2,3" GPU_LEASE_POLL=0.2 \
  "$here/leased-job.sh" "$t/recs5" bash -c 'echo run >> "$0/s5out"; exit 4' "$t" 2> "$t/errs5" || rc=$?
[ "$rc" -eq 4 ] || fail "S5 exit status $rc, expected 4: $(cat "$t/errs5")"
[ "$(wc -l < "$t/s5out")" -eq 1 ] || fail "S5 ran $(wc -l < "$t/s5out") times"
grep -q 'GPUs 2,3 granted (candidates: 2,3 0,1)' "$t/errs5" || fail "S5 candidates: $(cat "$t/errs5")"

# S7. the waiting sampler with candidate sets: it samples until the granted set's gpu-job.sh starts
rc=0
FAKE_FREE="2,3" FAKE_LEASE_DELAY=1.5 GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 GPU_LEASE_WAIT_STATUS_EVERY_S=1 \
  "$here/leased-job.sh" "$t/recs7" bash -c 'echo run >> "$0/s7out"' "$t" 2> "$t/errs7" || rc=$?
[ "$rc" -eq 0 ] && [ "$(wc -l < "$t/s7out")" -eq 1 ] || fail "S7 exit status $rc: $(cat "$t/errs7")"
f=$t/recs7/lease-status-waiting.txt
[ "$(grep -c '^fake-lease status: ' "$f")" -ge 1 ] || fail "S7 no sample: $(cat "$f")"
tail -n 1 "$f" | grep -q ' ended: gpu-job.sh started ' || fail "S7 end line: $(tail -n 1 "$f")"

# S8. GPU_LEASE_SOLE: while one job of a file waits or runs, a second naming it exits 2 without a request
: > "$t/lease.log"
GPU_LEASE_SOLE=$t/sole FAKE_LEASE_DELAY=2 "$here/leased-job.sh" "$t/recs8a" true 2> "$t/errs8a" &
first=$!
for _ in $(seq 50); do grep -q -- '--name' "$t/lease.log" 2>/dev/null && break; sleep 0.1; done
rc=0
GPU_LEASE_SOLE=$t/sole "$here/leased-job.sh" "$t/recs8b" bash -c 'echo run > "$0/s8out"' "$t" 2> "$t/errs8b" || rc=$?
[ "$rc" -eq 2 ] || fail "S8 second job exit status $rc, expected 2"
grep -q 'another job holds GPU_LEASE_SOLE' "$t/errs8b" || fail "S8 refusal: $(cat "$t/errs8b")"
[ ! -e "$t/s8out" ] && [ "$(grep -c -- '--name' "$t/lease.log")" -eq 1 ] || fail "S8 second job requested a lease"
wait "$first" || fail "S8 first job: $(cat "$t/errs8a")"
GPU_LEASE_SOLE=$t/sole "$here/leased-job.sh" "$t/recs8c" true 2> "$t/errs8c" || fail "S8 a later job: $(cat "$t/errs8c")"

# S9. a command that cannot run is refused before any lease request, also through timeout
: > "$t/lease.log"; printf '#!/bin/sh\necho ran\n' > "$t/noexec.sh"
for argv in "$t/noexec.sh" "timeout -k 5 60 $t/noexec.sh" "env A=1 no-such-command-here"; do
  rc=0
  # shellcheck disable=SC2086
  "$here/leased-job.sh" "$t/recs9" $argv 2> "$t/errs9" || rc=$?
  [ "$rc" -eq 2 ] || fail "S9 '$argv' exit status $rc, expected 2"
  grep -q 'no lease requested' "$t/errs9" || fail "S9 '$argv' refusal: $(cat "$t/errs9")"
done
[ ! -s "$t/lease.log" ] || fail "S9 a lease was requested: $(cat "$t/lease.log")"
chmod +x "$t/noexec.sh"
"$here/leased-job.sh" "$t/recs9b" timeout 60 "$t/noexec.sh" > "$t/outs9b" 2> /dev/null || fail "S9 executable through timeout"

# re-queues of one record dir (r1-tk-lease): the earlier lease's once-per-lease records move into its own lease-<UTC>/,
# the time series keep every lease's samples, the top-level names are the latest lease's
# R1. two leases with every record on: each top-level file of lease A that is not a time series is in A's lease dir,
#     byte-equal, after lease B; B's are at the top; the series hold both leases' samples
series=" lease-status-waiting.txt lease-status-during.txt host-cpu.jsonl host-cpu.err gpu-metrics.jsonl gpu-metrics.err "
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import test_gpu_activity_metrics as m; from pathlib import Path; m.make_sys(Path(sys.argv[2]))' \
  "$here/../profiling" "$t/gsys"  # a fake sysfs for gpu-job.sh's GPU metrics sampler (GPU_JOB_GPU_METRICS_SYS)
lease_a() {
  HIP_VISIBLE_DEVICES=0,1 GPU_JOB_GPU_METRICS_EVERY_S=1 GPU_JOB_GPU_METRICS_SYS=$t/gsys \
  GPU_LEASE_WAIT_STATUS_EVERY_S=1 GPU_JOB_LEASE_STATUS_EVERY_S=1 GPU_JOB_HOST_CPU_EVERY_S=1 GPU_JOB_HOST_CPU_TOP=3 \
    "$here/leased-job.sh" "$t/rq1" bash -c "sleep 1.3; exit $1"
}
lease_a 6 2> "$t/errq1a" && fail "R1 lease A exit 0" || true
da=$(basename "$(cat "$t/rq1/lease-dir")")
cp -a "$t/rq1" "$t/rq1-a"
once_a=()
for f in "$t"/rq1/* "$t"/rq1/.[!.]*; do
  [ -f "$f" ] || continue; n=$(basename "$f")
  [[ "$series" == *" $n "* ]] || once_a+=("$n")
done
[ "${#once_a[@]}" -ge 17 ] || fail "R1 lease A wrote only ${#once_a[@]} once-per-lease files: ${once_a[*]}"
grep -q "kept the earlier lease" "$t/errq1a" && fail "R1 a first lease moved records: $(cat "$t/errq1a")"
lease_a 0 2> "$t/errq1b" || fail "R1 lease B: $(cat "$t/errq1b")"
db=$(basename "$(cat "$t/rq1/lease-dir")")
[ "$da" != "$db" ] || fail "R1 one lease dir for both leases: $da"
grep -qx "leased-job: kept the earlier lease's records in $t/rq1/$da (${#once_a[@]} files)" "$t/errq1b" \
  || fail "R1 the move not said: $(cat "$t/errq1b")"
for n in "${once_a[@]}"; do
  cmp -s "$t/rq1-a/$n" "$t/rq1/$da/$n" || fail "R1 lease A's $n not kept in $da"
  [ -f "$t/rq1/$n" ] || fail "R1 lease B wrote no $n"
done
grep -q '^exit_status 6$' "$t/rq1/$da/times.txt" && grep -q '^exit_status 0$' "$t/rq1/times.txt" || fail "R1 times.txt"
[ "$(cat "$t/rq1/$da/rc")" = 6 ] && [ "$(cat "$t/rq1/rc")" = 0 ] || fail "R1 rc records"
for n in lease-status-during.txt lease-status-waiting.txt host-cpu.jsonl gpu-metrics.jsonl; do
  head -c "$(stat -c %s "$t/rq1-a/$n")" "$t/rq1/$n" | cmp -s - "$t/rq1-a/$n" || fail "R1 $n does not begin with lease A's"
  [ "$(stat -c %s "$t/rq1/$n")" -gt "$(stat -c %s "$t/rq1-a/$n")" ] || fail "R1 $n has no lease B samples"
done
[ "$(grep -c ' ended: gpu-job.sh started ' "$t/rq1/lease-status-waiting.txt")" -eq 2 ] || fail "R1 waiting file ends"
[ "$(grep -c '"kind":"header"' "$t/rq1/host-cpu.jsonl")" -eq 2 ] || fail "R1 host-cpu.jsonl headers"
[ "$(grep -c '"kind":"header"' "$t/rq1/gpu-metrics.jsonl")" -eq 2 ] || fail "R1 gpu-metrics.jsonl headers"
for f in "$t"/rq1/lease-*/*; do [ ! -e "$f" ] || [ -f "$f" ] || fail "R1 not a file: $f"; done  # keep_point.sh copies them flat
# R2. a third lease, refused (75): B's records move into B's dir, A's stay in A's; nothing ran, so no times.txt on top
rc=0; FAKE_LEASE_REFUSE=1 "$here/leased-job.sh" "$t/rq1" touch "$t/ranq2" 2> "$t/errq2" || rc=$?
[ "$rc" -eq 75 ] && [ ! -e "$t/ranq2" ] || fail "R2 refused lease exit $rc"
grep -q '^exit_status 0$' "$t/rq1/$db/times.txt" && grep -q '^exit_status 6$' "$t/rq1/$da/times.txt" || fail "R2 kept times"
[ ! -e "$t/rq1/times.txt" ] && [ "$(cat "$t/rq1/rc")" = 75 ] && [ "$(cat "$t/rq1/lock-wait-seconds")" = NA ] || fail "R2 top"
dc=$(basename "$(cat "$t/rq1/lease-dir")")
# R3. a fourth: the refused lease's records go to its never-made lease dir (created now)
"$here/leased-job.sh" "$t/rq1" true 2> "$t/errq3" || fail "R3: $(cat "$t/errq3")"
[ "$(cat "$t/rq1/$dc/rc")" = 75 ] && [ ! -e "$t/rq1/$dc/times.txt" ] || fail "R3 refused lease's records in $dc"
# R4. no lease-dir record (a record dir from before it, or a lost one): the records go to lease-<UTC>-earlier
rm "$t/rq1/lease-dir"; before=$(cat "$t/rq1/lock-requested-utc")
"$here/leased-job.sh" "$t/rq1" true 2> "$t/errq4" || fail "R4: $(cat "$t/errq4")"
e=$(sed -n "s|^leased-job: kept the earlier lease's records in $t/rq1/\(lease-[0-9T]*-earlier\) (.*|\1|p" "$t/errq4")
[ -n "$e" ] && [ "$(cat "$t/rq1/$e/lock-requested-utc")" = "$before" ] || fail "R4 fallback dir: $(cat "$t/errq4")"
# R5. a re-queue with candidate sets: the earlier records go to the granted set's dir (lease-<UTC>-g2-3)
FAKE_FREE="2,3" GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 "$here/leased-job.sh" "$t/rq5" true 2> /dev/null || fail "R5 a"
g=$(basename "$(cat "$t/rq5/lease-dir")"); [[ "$g" == *-g2-3 ]] || fail "R5 lease-dir $g"
FAKE_FREE="0,1" GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=0.2 "$here/leased-job.sh" "$t/rq5" true 2> /dev/null || fail "R5 b"
[ "$(cat "$t/rq5/$g/gpus")" = 2,3 ] && [ "$(cat "$t/rq5/gpus")" = 0,1 ] || fail "R5 gpus records"
# R6. a usage error or a GPU_LEASE_SOLE refusal moves nothing
GPU_LEASE_SOLE=$t/soleq FAKE_LEASE_DELAY=2 "$here/leased-job.sh" "$t/rq6" true 2> "$t/errq6a" &
first=$!
for _ in $(seq 50); do [ -s "$t/rq6/lease-dir" ] && break; sleep 0.1; done
rc=0; HIP_VISIBLE_DEVICES=0-3 "$here/leased-job.sh" "$t/rq6" true 2> /dev/null || rc=$?
rc2=0; GPU_LEASE_SOLE=$t/soleq "$here/leased-job.sh" "$t/rq6" true 2> /dev/null || rc2=$?
[ "$rc" -eq 2 ] && [ "$rc2" -eq 2 ] || fail "R6 refusals exit $rc, $rc2"
wait "$first" || fail "R6 first job: $(cat "$t/errq6a")"
[ -z "$(find "$t/rq6" -mindepth 2 -name lock-requested-utc)" ] && [ -f "$t/rq6/times.txt" ] || fail "R6 a refusal moved records"

# A1. GPU_LEASE_AFTER: the request waits until no `gpu-lease run ... --name NAME` process is left, then records when
mkdir -p "$t/abin"; printf '#!/usr/bin/env bash\nsleep 2\n' > "$t/abin/gpu-lease"; chmod +x "$t/abin/gpu-lease"
"$t/abin/gpu-lease" run --gpus 0 --name me-proj-before -- true &
held=$!
t0=$(date +%s%N)
GPU_LEASE_AFTER=me-proj-before GPU_LEASE_AFTER_POLL_S=1 "$here/leased-job.sh" "$t/ra1" true 2> "$t/erra1" || fail "A1: $(cat "$t/erra1")"
wait "$held" || true
read -r released name < "$t/ra1/lease-after-released-utc"
[ "$name" = me-proj-before ] && [[ "$released" =~ $ts_re ]] || fail "A1 record: $(cat "$t/ra1/lease-after-released-utc")"
req=$(date -u -d "$(cat "$t/ra1/lock-requested-utc")" +%s%N); rel=$(date -u -d "$released" +%s%N)
[ "$req" -ge "$rel" ] && [ $((rel - t0)) -ge 1000000000 ] || fail "A1 requested before the release"
grep -q "waiting for lease me-proj-before" "$t/erra1" || fail "A1 message: $(cat "$t/erra1")"
# A2. a lease that is not running: no wait; past GPU_LEASE_AFTER_MAX_S: 75 and no request; bad values: usage
GPU_LEASE_AFTER=me-proj-none "$here/leased-job.sh" "$t/ra2" true 2> /dev/null || fail "A2 no wait"
"$t/abin/gpu-lease" run --gpus 0 --name me-proj-long -- true & held=$!
rc=0; GPU_LEASE_AFTER=me-proj-long GPU_LEASE_AFTER_POLL_S=0 GPU_LEASE_AFTER_MAX_S=1 "$here/leased-job.sh" "$t/ra3" true 2> "$t/erra3" || rc=$?
wait "$held" || true
[ "$rc" -eq 75 ] && [ ! -e "$t/ra3/lock-requested-utc" ] && grep -q "still held after 1 s" "$t/erra3" || fail "A2 bound: rc $rc $(cat "$t/erra3")"
rc=0; GPU_LEASE_AFTER=x GPU_LEASE_AFTER_POLL_S=1.5 "$here/leased-job.sh" "$t/ra4" true 2> /dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "A2 usage: rc $rc"

# T1. a set-based request stopped while it waits (TERM to its whole process group, as a worker's cutoff sends) ends
#     its candidates and still writes its records, exiting 143: r21-gate's stop left no rc, release or wait file
setsid env FAKE_FREE="" FAKE_WAIT=30 GPU_LEASE_SETS="0,1 2,3" GPU_LEASE_POLL=1 \
    "$here/leased-job.sh" "$t/rt1" true 2> "$t/errt1" &
leader=$!
for _ in $(seq 100); do [ "$(grep -c -- "--job-dir $t/rt1/" "$t/lease.log" || true)" -ge 2 ] && break; sleep 0.1; done
sleep 0.5
kill -TERM -- "-$leader"
rc=0; wait "$leader" || rc=$?
[ "$rc" -eq 143 ] || fail "T1 exit $rc, expected 143: $(cat "$t/errt1")"
[ "$(cat "$t/rt1/rc")" = 143 ] || fail "T1 rc file: $(cat "$t/rt1/rc" 2>/dev/null)"
grep -Eq "$ts_re" "$t/rt1/lock-released-utc" || fail "T1 lock-released-utc missing"
[ "$(cat "$t/rt1/lock-wait-seconds")" = NA ] || fail "T1 wait: $(cat "$t/rt1/lock-wait-seconds")"
[ "$(grep -c "stopped 0,1\|stopped 2,3" "$t/lease.log")" -ge 2 ] || fail "T1 candidates not stopped"

echo "test_leased_job.sh: all passed"
