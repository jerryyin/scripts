#!/usr/bin/env bash
# Tests for gpu-job.sh without a GPU: fake amd-smi/rocm-smi and a fake command.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
smi=$here/stand-ins/smi  # the amd-smi/rocm-smi stand-in, here gpu-lease too (its status prints "fake-smi status")
export GPU_JOB_AMD_SMI=$smi GPU_JOB_ROCM_SMI=$smi GPU_JOB_DF_PATH=$t GPU_LEASE_BIN=$smi
unset GPU_JOB_LEASE_STATUS_EVERY_S GPU_JOB_HOST_CPU_EVERY_S GPU_JOB_HOST_CPU_TOP GPU_JOB_HOST_CPU_JOB GPU_JOB_GPU_METRICS_EVERY_S  # the defaults (off) unless a test sets them

# 1. the command sees core dumps disabled and its exit status is passed through
rc=0
GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec1" bash -c 'echo "c=$(ulimit -c) d=$HSA_DISABLE_COREDUMP_ON_EXCEPTION p=$HSA_COREDUMP_PATTERN" > "$0/out"; exit 7' "$t" || rc=$?
[ "$rc" -eq 7 ] || fail "exit status $rc, expected 7"
grep -q "^c=0 d=1 p=$t/rec1/gpucore.%p$" "$t/out" || fail "core settings: $(cat "$t/out")"
for k in lock_acquired_utc start_utc end_utc "exit_status 7"; do grep -q "^$k" "$t/rec1/times.txt" || fail "times.txt lacks $k"; done
for f in amd-smi-before amd-smi-after rocm-smi-before rocm-smi-after df-before df-after meminfo-before meminfo-after; do
    [ -s "$t/rec1/$f.txt" ] || fail "missing $f.txt"
done
grep -q 'fake-smi process' "$t/rec1/amd-smi-before.txt" || fail "amd-smi not recorded"
grep -q '^MemAvailable:' "$t/rec1/meminfo-after.txt" || fail "host meminfo not recorded"
GPU_JOB_MEMINFO=$t/none GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec7" true
grep -q "^no $t/none$" "$t/rec7/meminfo-before.txt" || fail "missing meminfo not said"
grep -q 'fake-smi --showmemuse --showpids' "$t/rec1/rocm-smi-after.txt" || fail "rocm-smi not recorded"
for w in before after; do grep -q '^fake-smi status$' "$t/rec1/lease-status-$w.txt" || fail "lease status $w not recorded"; done
GPU_LEASE_BIN=$t/none GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec6" true
grep -q "^no gpu-lease at $t/none$" "$t/rec6/lease-status-before.txt" || fail "missing gpu-lease not said"

# 2. refuses to start (exit 3) without running the command when free space is short
rc=0
GPU_JOB_MIN_FREE_GB=1000000000 "$here/gpu-job.sh" "$t/rec2" touch "$t/ran" || rc=$?
[ "$rc" -eq 3 ] || fail "low-disk exit $rc, expected 3"
[ ! -e "$t/ran" ] || fail "command ran despite low disk"
grep -q refusing "$t/rec2/times.txt" || fail "refusal not recorded"

# 3. success passes through 0; usage error is 2
GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec3" true || fail "true did not exit 0"
rc=0; "$here/gpu-job.sh" "$t/rec4" 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "usage exit $rc, expected 2"
# 4. a SIGTERM (gpu-lease stopping the job as idle) reaches the command and the after-step still runs
GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec5" bash -c 'trap "echo got-term > $0/term; exit 143" TERM; echo $$ > $0/pid; while :; do sleep 0.1; done' "$t" &
job=$!
for _ in $(seq 50); do [ -s "$t/pid" ] && break; sleep 0.1; done
[ -s "$t/pid" ] || fail "command did not start"
kill -TERM "$job"
rc=0; wait "$job" || rc=$?
kill "$(cat "$t/pid")" 2>/dev/null || true  # a command left running would hold the caller's output open
[ "$rc" -eq 143 ] || fail "TERM exit $rc, expected 143"
grep -q got-term "$t/term" 2>/dev/null || fail "the command did not receive TERM"
for k in "signal TERM" end_utc "exit_status 143"; do grep -q "^$k" "$t/rec5/times.txt" || fail "times.txt after TERM lacks $k"; done
for f in amd-smi-after rocm-smi-after df-after gpucore; do [ -e "$t/rec5/$f.txt" ] || fail "after TERM: missing $f.txt"; done
# 5. GPU_JOB_LEASE_STATUS_EVERY_S: gpu-lease status snapshots while the command runs, none after it ends; off by default
GPU_JOB_LEASE_STATUS_EVERY_S=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec8" sleep 2.5
n=$(grep -c '^=== ' "$t/rec8/lease-status-during.txt")
[ "$n" -ge 2 ] && [ "$n" -le 4 ] || fail "during snapshots: $n, expected 2-4"
[ "$(grep -c '^fake-smi status$' "$t/rec8/lease-status-during.txt")" -eq "$n" ] || fail "a during snapshot lacks gpu-lease status"
sleep 1.5; [ "$(grep -c '^=== ' "$t/rec8/lease-status-during.txt")" -eq "$n" ] || fail "snapshots went on after the command ended"
[ ! -e "$t/rec3/lease-status-during.txt" ] || fail "during snapshots taken without GPU_JOB_LEASE_STATUS_EVERY_S"
# each snapshot also has MemFree per NUMA node, by node number (node10 after node2); none said when there is no node
for i in 0 2 10; do mkdir -p "$t/numa/node$i"; printf 'Node %s MemTotal: 999 kB\nNode %s MemFree: %s kB\nNode %s FilePages: %s kB\n' "$i" "$i" "$((i + 100))" "$i" "$((i + 500))" > "$t/numa/node$i/meminfo"; done
printf 'nr_free_pages 1\npgscan_kswapd 7\ncompact_stall 3\npgmigrate_success 9\npgmigrate_fail 2\ncompact_daemon_wake 4\nthp_fault_alloc 5\nnuma_other 6\n' > "$t/vmstat"
printf 'MemTotal: 999 kB\nMemFree: 11 kB\nMemAvailable: 22 kB\n' > "$t/meminfo"
GPU_JOB_NUMA_NODES=$t/numa GPU_JOB_VMSTAT=$t/vmstat GPU_JOB_MEMINFO=$t/meminfo GPU_JOB_LEASE_STATUS_EVERY_S=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec11" sleep 1.5
n=$(grep -c '^=== ' "$t/rec11/lease-status-during.txt")
[ "$n" -ge 1 ] && [ "$(grep -cx 'numa_memfree_kb node0=100 node2=102 node10=110' "$t/rec11/lease-status-during.txt")" -eq "$n" ] || fail "rec11: NUMA MemFree not in every snapshot: $(cat "$t/rec11/lease-status-during.txt")"
# and each node's page cache and the host's reclaim and compaction counters
[ "$(grep -cx 'numa_filepages_kb node0=500 node2=502 node10=510' "$t/rec11/lease-status-during.txt")" -eq "$n" ] || fail "rec11: NUMA FilePages not in every snapshot"
# (the fixed counters, then every other compact_*, pgmigrate_* and thp_* one in the file's order) and host MemFree
[ "$(grep -cx 'vmstat pgscan_kswapd=7 compact_stall=3 pgmigrate_success=9 pgmigrate_fail=2 compact_daemon_wake=4 thp_fault_alloc=5' "$t/rec11/lease-status-during.txt")" -eq "$n" ] || fail "rec11: vmstat counters not in every snapshot: $(cat "$t/rec11/lease-status-during.txt")"
[ "$(grep -cx 'meminfo_kb MemFree=11 MemAvailable=22' "$t/rec11/lease-status-during.txt")" -eq "$n" ] || fail "rec11: host MemFree/MemAvailable not in every snapshot"
GPU_JOB_NUMA_NODES=$t/none GPU_JOB_VMSTAT=$t/none/vmstat GPU_JOB_MEMINFO=$t/none/meminfo GPU_JOB_LEASE_STATUS_EVERY_S=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec12" sleep 0.5
grep -qx "numa_memfree_kb none (no $t/none/node\*/meminfo)" "$t/rec12/lease-status-during.txt" || fail "rec12: missing NUMA nodes not said"
grep -qx "vmstat none (no $t/none/vmstat)" "$t/rec12/lease-status-during.txt" || fail "rec12: missing vmstat not said"
grep -qx "meminfo_kb none (no $t/none/meminfo)" "$t/rec12/lease-status-during.txt" || fail "rec12: missing meminfo not said"
rc=0; GPU_JOB_LEASE_STATUS_EVERY_S=x "$here/gpu-job.sh" "$t/rec9" true 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] || fail "bad GPU_JOB_LEASE_STATUS_EVERY_S exit $rc, expected 2"
[ ! -e "$t/rec9" ] || fail "bad GPU_JOB_LEASE_STATUS_EVERY_S created the record directory"
# the sampler never outlives the command: a job whose output is piped ends with its command, not its next
# snapshot, and the command's exit status still passes through
s0=$(date +%s%N)
set +e
GPU_JOB_LEASE_STATUS_EVERY_S=30 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec10" sh -c 'sleep 1; exit 7' | cat > /dev/null
rc=${PIPESTATUS[0]}; set -e; ms=$(( ($(date +%s%N) - s0) / 1000000 ))
[ "$rc" -eq 7 ] || fail "with the sampler on: exit status $rc, expected 7"
[ "$ms" -lt 10000 ] || fail "with the sampler on, the piped job took $ms ms: the sampler held its output after the command"
[ "$(grep -c '^=== ' "$t/rec10/lease-status-during.txt")" -eq 1 ] || fail "rec10: expected one during snapshot"
grep -q '^exit_status 7$' "$t/rec10/times.txt" || fail "rec10: times.txt lacks exit_status 7"
# 6. GPU_JOB_ROCR_VISIBLE=1: the command sees the leased GPUs as ROCR_VISIBLE_DEVICES and no HIP_VISIBLE_DEVICES;
# set without HIP_VISIBLE_DEVICES, or to another value, it is a usage error before anything is recorded
HIP_VISIBLE_DEVICES=4,5 GPU_JOB_ROCR_VISIBLE=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec13" \
    bash -c 'echo "rocr=${ROCR_VISIBLE_DEVICES-unset} hip=${HIP_VISIBLE_DEVICES-unset}" > "$0/out13"' "$t"
[ "$(cat "$t/out13")" = "rocr=4,5 hip=unset" ] || fail "GPU_JOB_ROCR_VISIBLE=1: $(cat "$t/out13")"
grep -q '^ROCR_VISIBLE_DEVICES=4,5 ' "$t/rec13/settings.txt" || fail "settings.txt lacks ROCR_VISIBLE_DEVICES"
env -u ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES=4,5 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec14" \
    bash -c 'echo "rocr=${ROCR_VISIBLE_DEVICES-unset} hip=${HIP_VISIBLE_DEVICES-unset}" > "$0/out14"' "$t"
[ "$(cat "$t/out14")" = "rocr=unset hip=4,5" ] || fail "default visibility: $(cat "$t/out14")"
! grep -q "^ROCR_VISIBLE_DEVICES=" "$t/rec14/settings.txt" || fail "default settings.txt names ROCR_VISIBLE_DEVICES"
for bad in "HIP_VISIBLE_DEVICES= GPU_JOB_ROCR_VISIBLE=1" "HIP_VISIBLE_DEVICES=1 GPU_JOB_ROCR_VISIBLE=yes"; do
    rc=0; env $bad "$here/gpu-job.sh" "$t/rec15" true 2>/dev/null || rc=$?
    [ "$rc" -eq 2 ] || fail "$bad: exit $rc, expected 2"
    [ ! -e "$t/rec15" ] || fail "$bad created the record directory"
done
# 7. GPU_JOB_HOST_CPU_EVERY_S=N: host-cpu.jsonl (numa_placement.py FORMAT_RULE), a header and a sample every N s while
# the command runs, with the command's tree (a busy child found by its comm) and a busy process that detached from it
# (its parent gone: reparented, as gpu_admission.py's window sampler) apart from the other processes (JOB_RULE, by the
# GPU_JOB_HOST_CPU_JOB the command inherits); none after it ends; off by default, and then nothing exported
rc=0; GPU_JOB_HOST_CPU_EVERY_S=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec16" \
    bash -c '( setsid python3 -c "import time; t = time.time()
while time.time() - t < 2.2: pass" detached </dev/null >/dev/null 2>&1 & )
python3 -c "import time; t = time.time()
while time.time() - t < 2.2: pass"; sleep 0.3; exit 5' || rc=$?
[ "$rc" -eq 5 ] || fail "with the host CPU sampler on: exit status $rc, expected 5"
python3 - "$t/rec16/host-cpu.jsonl" <<'PYT' || fail "rec16: host-cpu.jsonl: $(head -c 600 "$t/rec16/host-cpu.jsonl")"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
h = rows[0]
assert h["kind"] == "header" and h["format"] == 2 and h["clk_tck"] > 0 and "nodes" in h, h
assert h["job_env"].startswith("GPU_JOB_HOST_CPU_JOB="), h
s = [r for r in rows if r["kind"] == "sample"]
assert 2 <= len(s) <= 4 and all(r["format"] == 2 for r in s), len(s)
assert s[0]["dt"] is None and all(r["dt"] for r in s[1:])
procs = {}
for r in rows:
    if r["kind"] == "proc":
        procs[r["pid"]] = r
busy = [pid for pid, p in procs.items() if p["comm"] == "python3" and p["argv"][-1:] != ["detached"]]
gone = [pid for pid, p in procs.items() if p["argv"][-1:] == ["detached"]]
assert gone and procs[gone[0]]["job"] in ("env", "tree"), procs
job = lambda pid: [p for r in s[1:] for p in r["job"]["procs"] if p[0] == pid]
assert any(p[1] >= 0.5 and all(len(th) == 5 for th in p[2]) for pid in busy for p in job(pid)), s
assert any(p[1] >= 0.5 for p in job(gone[0])), s  # the detached one: the job's, never another process
assert not any(o[0] in gone for r in s for o in r["others"]["top"])
assert all(r["others"]["n"] > 0 and r["cpu"] and r["self_cpu_s"] >= 0 for r in s)
assert not any(p[0] == h["sampler_pid"] for r in s for p in r["job"]["procs"])
assert not any(o[0] == h["sampler_pid"] for r in s for o in r["others"]["top"])
PYT
[ ! -e "$t/rec16/host-cpu.err" ] || fail "rec16: host-cpu.err kept: $(cat "$t/rec16/host-cpu.err")"
n=$(wc -l < "$t/rec16/host-cpu.jsonl"); sleep 1.5
[ "$(wc -l < "$t/rec16/host-cpu.jsonl")" -eq "$n" ] || fail "host CPU samples went on after the command ended"
for r in rec1 rec3 rec8 rec11; do [ ! -e "$t/$r/host-cpu.jsonl" ] && [ ! -e "$t/$r/host-cpu.err" ] || fail "$r: host CPU record without GPU_JOB_HOST_CPU_EVERY_S"; done
GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec18" bash -c 'echo "${GPU_JOB_HOST_CPU_JOB-unset}" > "$0/job-env"' "$t"
[ "$(cat "$t/job-env")" = unset ] || fail "GPU_JOB_HOST_CPU_JOB exported with the sampler off: $(cat "$t/job-env")"
for bad in GPU_JOB_HOST_CPU_EVERY_S=0.5 GPU_JOB_HOST_CPU_TOP=x; do
    rc=0; env "$bad" "$here/gpu-job.sh" "$t/rec17" true 2>/dev/null || rc=$?
    [ "$rc" -eq 2 ] || fail "$bad: exit $rc, expected 2"
    [ ! -e "$t/rec17" ] || fail "$bad created the record directory"
done
# 8. GPU_JOB_GPU_METRICS_EVERY_S=N: gpu-metrics.jsonl (gpu_activity.py GPU_METRICS_RULE) of the job's GPUs, from a
# fake sysfs (GPU_JOB_SYS; profiling/test_gpu_activity_metrics.py make_sys): a header and a sample every N s while the
# command runs, none after it ends, only the leased GPUs (HIP_VISIBLE_DEVICES, or ROCR_VISIBLE_DEVICES with
# GPU_JOB_ROCR_VISIBLE=1); off by default
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import test_gpu_activity_metrics as m; from pathlib import Path; m.make_sys(Path(sys.argv[2]))' \
    "$here/../profiling" "$t/sys"
rc=0; GPU_JOB_GPU_METRICS_EVERY_S=1 GPU_JOB_SYS=$t/sys HIP_VISIBLE_DEVICES=1 GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec19" \
    bash -c 'sleep 2.3; exit 4' || rc=$?
[ "$rc" -eq 4 ] || fail "with the GPU metrics sampler on: exit status $rc, expected 4"
python3 - "$t/rec19/gpu-metrics.jsonl" <<'PYT' || fail "rec19: gpu-metrics.jsonl: $(head -c 600 "$t/rec19/gpu-metrics.jsonl")"
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
h, s = rows[0], rows[1:]
assert h["kind"] == "header" and h["every_s"] == 1 and [g["hip"] for g in h["gpus"]] == [1], h
assert 2 <= len(s) <= 4 and all(r["kind"] == "sample" and list(r["gpus"]) == ["1"] for r in s), s
assert s[0]["gpus"]["1"]["power_w"] == 640.0 and s[0]["gpus"]["1"]["temp_c"]["junction"] == 47.0, s[0]
PYT
[ ! -e "$t/rec19/gpu-metrics.err" ] || fail "rec19: gpu-metrics.err kept: $(cat "$t/rec19/gpu-metrics.err")"
n=$(wc -l < "$t/rec19/gpu-metrics.jsonl"); sleep 1.5
[ "$(wc -l < "$t/rec19/gpu-metrics.jsonl")" -eq "$n" ] || fail "GPU metrics samples went on after the command ended"
GPU_JOB_GPU_METRICS_EVERY_S=1 GPU_JOB_SYS=$t/sys GPU_JOB_ROCR_VISIBLE=1 HIP_VISIBLE_DEVICES=0 GPU_JOB_MIN_FREE_GB=0 \
    "$here/gpu-job.sh" "$t/rec20" sleep 1.2
python3 -c 'import json, sys; h = json.loads(open(sys.argv[1]).readline()); assert [g["hip"] for g in h["gpus"]] == [0], h' \
    "$t/rec20/gpu-metrics.jsonl" || fail "rec20: GPU_JOB_ROCR_VISIBLE=1 did not sample the leased GPU"
GPU_JOB_GPU_METRICS_EVERY_S=1 GPU_JOB_SYS=$t/none GPU_JOB_MIN_FREE_GB=0 "$here/gpu-job.sh" "$t/rec21" sleep 1.2
grep -q 'No such file' "$t/rec21/gpu-metrics.err" || fail "rec21: a sampler failure not kept in gpu-metrics.err"
for r in rec1 rec3 rec8 rec11 rec16; do [ ! -e "$t/$r/gpu-metrics.jsonl" ] && [ ! -e "$t/$r/gpu-metrics.err" ] || fail "$r: GPU metrics record without GPU_JOB_GPU_METRICS_EVERY_S"; done
rc=0; GPU_JOB_GPU_METRICS_EVERY_S=0.5 "$here/gpu-job.sh" "$t/rec22" true 2>/dev/null || rc=$?
[ "$rc" -eq 2 ] && [ ! -e "$t/rec22" ] || fail "GPU_JOB_GPU_METRICS_EVERY_S=0.5: exit $rc, expected 2 and no record directory"
echo "test_gpu_job.sh: all passed"
