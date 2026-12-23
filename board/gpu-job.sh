#!/usr/bin/env bash
# gpu-job.sh — one GPU job, run inside its GPU lease (and lock), with records before and after.
#
#   board/gpu-job.sh <record-dir> <command> [args...]
#
# Started by board/leased-job.sh inside gpu-lease (and the lock it was given, such as board/gpu-lock);
# start a GPU job with leased-job.sh or a project's wrapper of it, not this script.
# Disables CPU and GPU core dumps for the command and everything it spawns
# (`ulimit -c 0`; ROCr's HSA_DISABLE_COREDUMP_ON_EXCEPTION=1, plus
# HSA_COREDUMP_PATTERN pointed into <record-dir> in case a runtime ignores the
# disable switch), refuses to start when `/` has less free space than
# GPU_JOB_MIN_FREE_GB (default 20), and records into <record-dir>:
#   times.txt            UTC lock-acquired (wrapper start), command start, command end, exit status
#   amd-smi-{before,after}.txt, rocm-smi-{before,after}.txt   GPU processes and memory
#   df-{before,after}.txt                                    `df -B1 /` and `df -h /`
#   meminfo-{before,after}.txt   the host's /proc/meminfo (GPU_JOB_MEMINFO): MemAvailable and Shmem show
#                        when another tenant's memory leaves a large load too little host RAM
#   lease-status-{before,after}.txt   `gpu-lease status` (GPU_LEASE_BIN, default /data/lock/gpu-lease):
#                        every GPU's lease holder, note and processes, which amd-smi and rocm-smi cannot
#                        name from inside this container's PID namespace
#   lease-status-during.txt   with GPU_JOB_LEASE_STATUS_EVERY_S=N (default 0: off), every N s while the command
#                        runs a `=== <UTC>` line, a `numa_memfree_kb node0=<kB> node1=<kB> ...` line (MemFree of
#                        each NUMA node, from GPU_JOB_NUMA_NODES, default /sys/devices/system/node, node*/meminfo;
#                        `numa_memfree_kb none ...` when it has none), a `numa_filepages_kb node0=<kB> ...` line
#                        (each node's page cache, FilePages), a `meminfo_kb MemFree=<kB> MemAvailable=<kB>` line
#                        (the host's, from GPU_JOB_MEMINFO; `meminfo_kb none` without it), a
#                        `vmstat compact_stall=<n> ...` line (the reclaim, compaction and NUMA-balancing counters
#                        of GPU_JOB_VMSTAT, default /proc/vmstat, that a KFD eviction storm under host reclaim
#                        follows, then every other compact_*, pgmigrate_* and thp_* counter, kcompactd's and
#                        failed migrations among them; `vmstat none` without it) and
#                        `gpu-lease status`: the other jobs on the host (ours and other tenants') and the host
#                        memory they leave, over the whole job, not only at its ends
#   host-cpu.jsonl       with GPU_JOB_HOST_CPU_EVERY_S=N (default 0: off, and no file), every N s while the command
#                        runs a sample from profiling/numa_placement.py host-sample (its header has the format,
#                        FORMAT_RULE): the UTC time, /proc/stat's aggregate and per-NUMA-node CPU counters,
#                        /proc/loadavg, every process not the job's with its CPU seconds since the previous sample
#                        (the top GPU_JOB_HOST_CPU_TOP, default 50, by pid; the rest summed), and every process of the
#                        job (the command's tree, server ranks, schedulers and the client, plus the processes that
#                        inherited GPU_JOB_HOST_CPU_JOB, which this script then exports, e.g. the admission sampler
#                        that detached from the tree; JOB_RULE) with each thread that ran or moved: its CPU affinity,
#                        the CPU it last ran on and that CPU's NUMA node, and its CPU seconds since the previous
#                        sample; plus the sampler's own CPU time per sample. Each process's full command line (and
#                        each job thread's name, each affinity list) is written once, in a table line before the
#                        first sample naming it. Read a window of it with
#                        `profiling/numa_placement.py host-window <record-dir> --window START END` (either format).
#                        GPU_JOB_PYTHON (default python3) runs the sampler; GPU_JOB_PROC and GPU_JOB_SYS (default
#                        /proc and /sys) are the trees it reads; its errors go to host-cpu.err (removed when empty).
#                        A command that ends within the sampler's start (about 0.1 s) leaves no host-cpu.jsonl
#   gpu-metrics.jsonl    with GPU_JOB_GPU_METRICS_EVERY_S=N (default 0: off, and no file), every N s while the command
#                        runs a sample from profiling/gpu_activity.py gpu-sample (GPU_METRICS_RULE), of the job's GPUs
#                        (HIP_VISIBLE_DEVICES, or ROCR_VISIBLE_DEVICES with GPU_JOB_ROCR_VISIBLE=1; all without), each
#                        labelled by HIP ordinal and PCI bus: from the amdgpu hwmon sysfs power1_input (W), every
#                        freq<n>_input by its label (sclk, mclk; MHz), every temp<n>_input by its label (junction, mem;
#                        C) and gpu_busy_percent, with each sample's own read time; once per lease a header line with
#                        power1_cap, power1_cap_max, power_dpm_force_performance_level, the pp_dpm_sclk and pp_dpm_mclk
#                        levels, the compute and memory partitions, VBIOS and every fw_version/ file. Only sysfs is
#                        read (no amd-smi or rocm-smi, nothing opens /dev/kfd): the sampler is never a GPU process.
#                        Read a window with `profiling/gpu_activity.py gpu-window <record-dir> --window
#                        LABEL=START_UTC,END_UTC`. GPU_JOB_GPU_METRICS_SYS (default GPU_JOB_SYS, else /sys) is the
#                        tree it reads; its errors go to gpu-metrics.err (removed when empty)
#   settings.txt         the core-dump settings the command runs with, the cwd and the command's argv (and, with
#                        GPU_JOB_ROCR_VISIBLE=1, the ROCR_VISIBLE_DEVICES it runs with)
# GPU_JOB_ROCR_VISIBLE=1 runs the command with the leased GPUs as ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES
# unset (the same devices, numbered from 0 alike), for a tool that refuses HIP_VISIBLE_DEVICES: Triton's Proton
# profiler on AMD GPUs ("Proton does not work when the environment variable HIP_VISIBLE_DEVICES is set"), which
# TokenSpeed's `python3 -m tokenspeed_kernel.benchmark.ci` uses by default. Exit 2 when it is set without
# HIP_VISIBLE_DEVICES. Default 0: the command sees HIP_VISIBLE_DEVICES as leased.
#   gpucore.txt          GPU core files found under <record-dir> and the cwd after the command
# The once-per-job files above (all but lease-status-during.txt, host-cpu.jsonl, host-cpu.err, gpu-metrics.jsonl and
# gpu-metrics.err, which are appended
# to) are written anew: a re-queue of board/leased-job.sh with the same <record-dir> first moves the earlier lease's
# into that lease's own lease-<UTC>/ (leased-job.sh's header); two runs of this script alone replace them.
# A SIGTERM or SIGINT (gpu-lease stopping the job as idle or on `gpu-lease stop`) is passed to the
# command, and the after-step still runs once it exits: times.txt then also has `signal TERM|INT`.
# Exits with the command's status (3 when the disk check refuses, 2 on usage, GPU_JOB_LEASE_STATUS_EVERY_S,
# GPU_JOB_HOST_CPU_EVERY_S, GPU_JOB_HOST_CPU_TOP or GPU_JOB_GPU_METRICS_EVERY_S not whole numbers included).
set -euo pipefail
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {

if [ "$#" -lt 2 ]; then
    echo "usage: gpu-job.sh <record-dir> <command> [args...]" >&2
    exit 2
fi
status_every=${GPU_JOB_LEASE_STATUS_EVERY_S:-0}
rocr_visible=${GPU_JOB_ROCR_VISIBLE:-0}
case "$rocr_visible" in
    0) ;;
    1) [ -n "${HIP_VISIBLE_DEVICES:-}" ] || { echo "gpu-job: GPU_JOB_ROCR_VISIBLE=1 needs HIP_VISIBLE_DEVICES (the leased GPUs)" >&2; exit 2; } ;;
    *) echo "gpu-job: GPU_JOB_ROCR_VISIBLE must be 0 or 1, got '$rocr_visible'" >&2; exit 2 ;;
esac
case "$status_every" in ''|*[!0-9]*) echo "gpu-job: GPU_JOB_LEASE_STATUS_EVERY_S must be whole seconds, got '$status_every'" >&2; exit 2 ;; esac
host_cpu_every=${GPU_JOB_HOST_CPU_EVERY_S:-0}
host_cpu_top=${GPU_JOB_HOST_CPU_TOP:-50}
case "$host_cpu_every" in ''|*[!0-9]*) echo "gpu-job: GPU_JOB_HOST_CPU_EVERY_S must be whole seconds, got '$host_cpu_every'" >&2; exit 2 ;; esac
case "$host_cpu_top" in ''|*[!0-9]*) echo "gpu-job: GPU_JOB_HOST_CPU_TOP must be a whole number, got '$host_cpu_top'" >&2; exit 2 ;; esac
gpu_metrics_every=${GPU_JOB_GPU_METRICS_EVERY_S:-0}
case "$gpu_metrics_every" in ''|*[!0-9]*) echo "gpu-job: GPU_JOB_GPU_METRICS_EVERY_S must be whole seconds, got '$gpu_metrics_every'" >&2; exit 2 ;; esac
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
rec=$1; shift
mkdir -p "$rec"
rec=$(cd "$rec" && pwd)
min_gb=${GPU_JOB_MIN_FREE_GB:-20}
df_path=${GPU_JOB_DF_PATH:-/}
amd_smi=${GPU_JOB_AMD_SMI:-amd-smi}
rocm_smi=${GPU_JOB_ROCM_SMI:-rocm-smi}
lease_bin=${GPU_LEASE_BIN:-/data/lock/gpu-lease}
meminfo=${GPU_JOB_MEMINFO:-/proc/meminfo}
numa_dir=${GPU_JOB_NUMA_NODES:-/sys/devices/system/node}
vmstat=${GPU_JOB_VMSTAT:-/proc/vmstat}

stamp() { date -u +%Y-%m-%dT%H:%M:%S.%3NZ; }
echo "lock_acquired_utc $(stamp)" > "$rec/times.txt"

snapshot() {  # $1 = before|after
    { "$amd_smi" process 2>&1 || echo "amd-smi exit $?"; } > "$rec/amd-smi-$1.txt"
    { "$rocm_smi" --showmemuse --showpids 2>&1 || echo "rocm-smi exit $?"; } > "$rec/rocm-smi-$1.txt"
    { df -B1 "$df_path"; df -h "$df_path"; } > "$rec/df-$1.txt" 2>&1
    cat "$meminfo" > "$rec/meminfo-$1.txt" 2>&1 || echo "no $meminfo" > "$rec/meminfo-$1.txt"
    if [ -x "$lease_bin" ]; then
        { "$lease_bin" status 2>&1 || echo "gpu-lease status exit $?"; } > "$rec/lease-status-$1.txt"
    else
        echo "no gpu-lease at $lease_bin" > "$rec/lease-status-$1.txt"
    fi
}

numa_memfree() {  # one line: MemFree (kB) of every NUMA node under $numa_dir, by node number
    local files=("$numa_dir"/node[0-9]*/meminfo)
    if [ ! -r "${files[0]}" ]; then echo "numa_memfree_kb none (no $numa_dir/node*/meminfo)"; return 0; fi
    awk '$3 == "MemFree:" { kb[$2] = $4; if ($2 + 0 > max) max = $2 + 0 }
         END { printf "numa_memfree_kb"; for (i = 0; i <= max; i++) if (i in kb) printf " node%d=%s", i, kb[i]; print "" }' "${files[@]}"
}

numa_filepages() {  # one line: FilePages (kB, the page cache) of every NUMA node under $numa_dir, by node number
    local files=("$numa_dir"/node[0-9]*/meminfo)
    [ -r "${files[0]}" ] || return 0  # numa_memfree said there are none
    awk '$3 == "FilePages:" { kb[$2] = $4; if ($2 + 0 > max) max = $2 + 0 }
         END { printf "numa_filepages_kb"; for (i = 0; i <= max; i++) if (i in kb) printf " node%d=%s", i, kb[i]; print "" }' "${files[@]}"
}

host_meminfo() {  # one line: the host's MemFree and MemAvailable (kB) from $meminfo
    if [ ! -r "$meminfo" ]; then echo "meminfo_kb none (no $meminfo)"; return 0; fi
    awk '$1 == "MemFree:" || $1 == "MemAvailable:" { v[substr($1, 1, length($1) - 1)] = $2 }
         END { printf "meminfo_kb"; if ("MemFree" in v) printf " MemFree=%s", v["MemFree"]
               if ("MemAvailable" in v) printf " MemAvailable=%s", v["MemAvailable"]; print "" }' "$meminfo"
}

host_vmstat() {  # one line: the reclaim, compaction and NUMA-balancing counters of $vmstat, then every other
    # compact_*, pgmigrate_* and thp_* counter in the file's order (round 14's r14-soak-base attributed KFD
    # evictions only with compact_daemon_*, pgmigrate_fail and thp_fault_alloc, which the fixed list lacked)
    if [ ! -r "$vmstat" ]; then echo "vmstat none (no $vmstat)"; return 0; fi
    awk 'BEGIN { n = split("pgscan_kswapd pgscan_direct pgsteal_kswapd pgsteal_direct compact_stall compact_migrate_scanned compact_isolated pgmigrate_success thp_collapse_alloc numa_pte_updates numa_hint_faults", k, " ")
                 for (i = 1; i <= n; i++) fixed[k[i]] = 1 }
         { v[$1] = $2 }
         !($1 in fixed) && $1 ~ /^(compact_|pgmigrate_|thp_)/ { extra[++m] = $1 }
         END { printf "vmstat"; for (i = 1; i <= n; i++) if (k[i] in v) printf " %s=%s", k[i], v[k[i]]
               for (i = 1; i <= m; i++) printf " %s=%s", extra[i], v[extra[i]]; print "" }' "$vmstat"
}

poll_lease_status() {  # in the background while $child runs; output to lease-status-during.txt
    local out="$rec/lease-status-during.txt"
    trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM  # every step this sampler started, even one just forked
    # step LABEL CMD...: CMD in the background, its output appended to $out, waited for (so the TERM above
    # stops it); a nonzero exit appends "LABEL exit N"
    step() { local label=$1; shift; "$@" >> "$out" 2>&1 & wait "$!" || echo "$label exit $?" >> "$out"; }
    while kill -0 "$child" 2>/dev/null; do
        echo "=== $(stamp)" >> "$out"
        step numa_memfree numa_memfree
        step numa_filepages numa_filepages
        step meminfo host_meminfo
        step vmstat host_vmstat
        if [ -x "$lease_bin" ]; then step "gpu-lease status" "$lease_bin" status
        else echo "no gpu-lease at $lease_bin" >> "$out"; fi
        sleep "$status_every" & wait "$!" || true
    done
}

snapshot before
avail=$(df -B1 --output=avail "$df_path" | tail -n 1 | tr -d ' ')
need=$((min_gb * 1024 * 1024 * 1024))
if [ "$avail" -lt "$need" ]; then
    echo "gpu-job: refusing to start: $df_path has $avail bytes free, below ${min_gb} GB (GPU_JOB_MIN_FREE_GB)" | tee -a "$rec/times.txt" >&2
    echo "exit_status 3" >> "$rec/times.txt"
    exit 3
fi

ulimit -c 0
export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export HSA_COREDUMP_PATTERN="$rec/gpucore.%p"
if [ "$rocr_visible" = 1 ]; then
    export ROCR_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
    unset HIP_VISIBLE_DEVICES
fi
{ echo "ulimit_c $(ulimit -c)"; echo "HSA_DISABLE_COREDUMP_ON_EXCEPTION=$HSA_DISABLE_COREDUMP_ON_EXCEPTION"; echo "HSA_COREDUMP_PATTERN=$HSA_COREDUMP_PATTERN"
  [ "$rocr_visible" = 1 ] && echo "ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES (GPU_JOB_ROCR_VISIBLE=1, HIP_VISIBLE_DEVICES unset)"
  echo "cwd $(pwd)"; printf 'argv'; printf ' %q' "$@"; echo; } > "$rec/settings.txt"

host_cpu_job=
if [ "$host_cpu_every" -gt 0 ]; then
    # The job's token (numa_placement.py JOB_RULE): the command, its detached processes (gpu_admission.py's window
    # sampler, reparented to PID 1) and the lease poller inherit it, so the sampler books them to the job. Appended
    # to an outer job's token, which then still finds them.
    host_cpu_job="$$-$(date +%s%N)"
    export GPU_JOB_HOST_CPU_JOB="${GPU_JOB_HOST_CPU_JOB:+$GPU_JOB_HOST_CPU_JOB,}$host_cpu_job"
fi
echo "start_utc $(stamp)" >> "$rec/times.txt"
# The command runs in the background (stdin kept) so a signal reaches this script's trap at once; the
# trap passes it on, and the loop waits until the command has really exited.
"$@" <&0 &
child=$!
poller=
if [ "$status_every" -gt 0 ]; then
    # Snapshots while the command runs. The sampler's every step (the status call, the sleep) runs in the
    # background and is waited for, so the TERM that ends the sampler once the command has exited (below)
    # stops that step too, and its stdio is not the job's: nothing of it outlives the command or holds the
    # job's output open.
    poll_lease_status </dev/null >/dev/null 2>>"$rec/lease-status-during.txt" &
    poller=$!
fi
sampler=
if [ "$host_cpu_every" -gt 0 ]; then
    # Host CPU load and the job's thread placement while the command runs: one Python process for the whole job
    # (no fork per sample), stopped below once the command has exited; it also ends by itself when the command does.
    "${GPU_JOB_PYTHON:-python3}" "$here/../profiling/numa_placement.py" host-sample --root-pid "$child" \
        --every "$host_cpu_every" --top "$host_cpu_top" --out "$rec/host-cpu.jsonl" \
        --job-env "GPU_JOB_HOST_CPU_JOB=$host_cpu_job" --proc-root "${GPU_JOB_PROC:-/proc}" --sys-root "${GPU_JOB_SYS:-/sys}" \
        </dev/null >/dev/null 2>>"$rec/host-cpu.err" &
    sampler=$!
fi
gpu_sampler=
if [ "$gpu_metrics_every" -gt 0 ]; then
    # The job's GPUs' power, clocks, temperatures and busy share from sysfs alone (no GPU process): one Python
    # process for the whole job, stopped below once the command has exited; it also ends by itself when the command does.
    "${GPU_JOB_PYTHON:-python3}" "$here/../profiling/gpu_activity.py" gpu-sample --root-pid "$child" \
        --every "$gpu_metrics_every" --gpus "${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-}}" \
        --out "$rec/gpu-metrics.jsonl" --sys-root "${GPU_JOB_GPU_METRICS_SYS:-${GPU_JOB_SYS:-/sys}}" \
        </dev/null >/dev/null 2>>"$rec/gpu-metrics.err" &
    gpu_sampler=$!
fi
forward() { echo "signal $1" >> "$rec/times.txt"; kill -"$1" "$child" 2>/dev/null || true; }
trap 'forward TERM' TERM
trap 'forward INT' INT
rc=0
wait "$child" || rc=$?
while kill -0 "$child" 2>/dev/null; do rc=0; wait "$child" || rc=$?; done
trap - TERM INT
if [ -n "$poller" ]; then kill "$poller" 2>/dev/null || true; wait "$poller" 2>/dev/null || true; fi
if [ -n "$sampler" ]; then
    kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true
    [ -s "$rec/host-cpu.err" ] || rm -f "$rec/host-cpu.err"  # kept only when the sampler said something
fi
if [ -n "$gpu_sampler" ]; then
    kill "$gpu_sampler" 2>/dev/null || true; wait "$gpu_sampler" 2>/dev/null || true
    [ -s "$rec/gpu-metrics.err" ] || rm -f "$rec/gpu-metrics.err"  # kept only when the sampler said something
fi
echo "end_utc $(stamp)" >> "$rec/times.txt"
echo "exit_status $rc" >> "$rec/times.txt"
snapshot after
find "$rec" "$(pwd)" -maxdepth 2 -name 'gpucore*' ! -name gpucore.txt -printf '%s %p\n' > "$rec/gpucore.txt" 2>/dev/null || true
exit "$rc"
}
main "$@"; exit
