#!/usr/bin/env bash
# server-job.sh <emitted-job.sh> <run-dir> : run an emitted manage_server job and exit with its status.
# A GPU job: run it inside the GPU lease, e.g. `<toolkit>/board/leased-job.sh <record-dir> server-job.sh ...`.
# Every SERVER_JOB_POLL s it logs the free bytes on / to <run-dir>.disk.log. When <run-dir>/server.stderr.log
# shows a GPU memory fault ("Memory access fault" or HSA_STATUS_ERROR) and the job is still alive
# SERVER_JOB_FAULT_WAIT s later, it stops exactly the server's process group (from <run-dir>/server.json):
# SIGTERM, then SIGKILL after SERVER_JOB_KILL_WAIT s; each step is logged to <run-dir>.disk.log.
# Under gpu-lease (GPU_LEASE_GRACE_FILE set) it touches the grace file every SERVER_JOB_POLL s while the server does not
# answer its readiness URL, so a weight load or a restart is not taken for an idle lease.
# The job runs on the leased GPUs (HIP_VISIBLE_DEVICES), which must be as many as its recipe uses.
# SERVER_JOB_STALL_DUMP=N (whole seconds; 0, the default, is off): once the server has answered its readiness URL,
# when <run-dir>/server.stderr.log has not grown for N s while the job lives (a hang: no round, no request line), it
# dumps once, into <run-dir>.stall/, every `tokenspeed::scheduler*` process of the server's process group (the
# pgrep -f pattern SERVER_JOB_STALL_PATTERN, default '^tokenspeed::scheduler'; e.g. 'sglang::scheduler' for SGLang): `py-spy dump`
# (Python, then --native) and `rocgdb -batch` 'info agents' / 'info queues' / 'info dispatches' (which kernel each
# GPU queue runs; SERVER_JOB_STALL_ROCGDB=0 skips it; SERVER_JOB_STALL_WAVES=1 adds 'info threads', every resident wave
# with its dispatch and program counter as kernel+offset, so a hang inside a collective kernel shows which wait each
# wave spins in), each bounded by 180 s, with the detection and finish times in
# stall-detected.txt. The dump runs beside the polling loop (the fault watchdog keeps running) and the job's exit waits
# for it. It stops nothing: each tool only attaches for its dump (stop a hung server through manage_server.py stop),
# unless SERVER_JOB_STALL_STOP=1: then, once the dump is written, it stops the ranks (SIGTERM, SIGINT, a finalization
# wait: below), then the server's process group as the fault watchdog does (SIGTERM, then SIGKILL), logging
# "stall: SIGTERM to our server group", so a hang inside a collective
# (no log line, GPUs busy) ends the job instead of holding the lease until the engine's own watchdog fires.
# SERVER_JOB_STALL_STEP_WINDOW=S (whole seconds; 0, the default, is off) with SERVER_JOB_STALL_STEP_PATTERN=REGEX
# (grep -E, required with it) is the step-rate stall rule: once the server has answered its readiness URL, every S s it
# counts the lines matching REGEX that <run-dir>/SERVER_JOB_STALL_STEP_LOG (default server.stdout.log) gained, and when
# they are fewer than SERVER_JOB_STALL_STEP_RATE (default 1, lines a second, a decimal) times S it dumps (and with
# SERVER_JOB_STALL_STOP=1 stops) exactly as the silence rule does, logging "server step lines N in S s, under R a
# second". A server whose log keeps growing while its steps nearly stop (dsv41-mi355-c256-1024-vs-vllm-atom r1g-trace:
# vLLM DEP8 in a KFD eviction storm, 10 steps an engine in 501 s, a line every 30-60 s) is caught by it, where the
# silence rule waits for a log that never goes quiet. The two rules may be set together; the first to fire dumps.
# A SIGTERM, SIGINT or SIGHUP to this script (gpu-lease stop) sends the job one SIGTERM and waits for it (its
# manage_server stops the server), then stops the server group from server.json if it is still alive (SIGTERM,
# SIGKILL) and exits 143, so the lease is not released while the server runs.
# SERVER_JOB_GATEWAY_METRICS_EVERY=N (whole seconds, default 60; 0 is off): once the server has answered its readiness
# URL, every N s it saves the gateway's own /metrics (TokenSpeed's SMG gateway, tokenspeed-smg: smg_worker_* series per
# attention-DP rank worker) as <run-dir>/gateway/metrics-YYYYmmddTHHMMSSZ.txt (UTC; the lines naming a worker or a
# policy, as dsv41-2gpu-prefix-cache-drop's agentx-hour.sh kept them), the form `tokenspeed/serving/batch_log.py
# gateway-workers <run-dir>/gateway` reads: requests per rank under a routing policy. The listener is the one SMG's
# start-up posture warning names in <run-dir>/server.stdout.log (`metrics_listener="HOST:PORT`; `ts serve` binds it to a
# fresh port, serve_smg.py _gateway_args_with_default_prometheus_port; 0.0.0.0 or :: read through 127.0.0.1). A job
# whose server log names no such listener keeps none: the reference's jobs (vllm-router names none, and its series are
# vllm_router_*, which gateway-workers does not read). A failed read (curl, 10 s bound) keeps no file; the first
# snapshot and each failure are logged to <run-dir>.disk.log ("gateway metrics ...").
# When the job ends with live (not zombie) processes of the server group from server.json (its manage_server.py
# died before its own stop and group sweep), each is logged to <run-dir>.disk.log ("server group PG alive after the
# job: PID STAT COMMAND"), then the group is stopped as above (SIGTERM, SIGKILL after SERVER_JOB_KILL_WAIT s) and
# what is left logged ("server group PG after the stop: empty"); the job's exit status is unchanged.
# SERVER_JOB_POLL (5 s), SERVER_JOB_FAULT_WAIT (45 s) and SERVER_JOB_KILL_WAIT (40 s, SIGTERM to SIGKILL) are for tests.
#
# The toolkit port of lightseekorg/amd-tracking skills/inference_engine/benchmark/scripts/server-job.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16, the owner of this job here (it runs the jobs serving/manage_server.py
# emits; serving/screen-lane.sh runs it). Its differences from the original:
# - The stall dump also reads what holds each HSA queue: for every `info queues` row of a scheduler process
#   (rocgdb-<pid>.txt), the first 8 AQL packets after the queue's read index (type, barrier bit; a kernel
#   dispatch's grid, kernel object and completion signal; a barrier's dependency signals; an AMD barrier-value
#   packet's signal, value, mask, condition and completion signal), decoded, and those dependency and barrier-value
#   signals' values (amd_signal_t: kind at +0, value at +8), by two more rocgdb -batch passes, in
#   rocgdb-packets-<pid>.txt (each pass bounded by 170 s, the whole by 360 s); and the host kernel log's last 400
#   lines (dmesg -T, else journalctl -k) in kernel-log.txt.
# - SERVER_JOB_STALL_WAVES=1 adds rocgdb's 'info threads' (every resident wave, its dispatch and program counter) to
#   the dump's rocgdb listing.
# - Before any tool attaches, cu-occupancy.txt records every KFD process's cu_occupancy and VRAM per GPU
#   (`<pid> stats_<gpu id> <cu_occupancy> <vram bytes or -> from every directory of SERVER_JOB_KFD_PROC, default
#   /sys/class/kfd/kfd/proc: <pid>/stats_<id>/cu_occupancy and <pid>/vram_<id>): a rocgdb attach suspends the queues
#   and saves and restores the waves, which can move a stall on, so a reading taken after it may name the wrong rank
#   as behind (dsv41-mi355-dep8-top3 round 0006, r6-petit2). KFD names processes by their host PIDs, which a
#   PID-namespaced container's pgrep does not see, so every KFD process is listed (ours by their VRAM, one large PID
#   per GPU; another user's beside them); reading only the scheduler PIDs left the file empty in the container
#   (dsv41-mi355-dep8-feature-ablation r1-lease-c S7, 2026-12-20).
# - The stall stop (SERVER_JOB_STALL_STOP=1) lets a profiler finalize before it kills: once the dump is written it
#   sends every rank (the SERVER_JOB_STALL_PATTERN processes of the server group) SIGTERM, the ranks still alive
#   SERVER_JOB_RANK_TERM_WAIT s (10) later SIGINT, and waits until SERVER_JOB_FINALIZE_WAIT s (60) after the SIGTERM
#   for them to exit (rocprofv3 writes a rank's kernel trace when that process finalizes: a hung rank stopped by
#   SIGKILL leaves none), each step a "stall:" line in <run-dir>.disk.log; then it stops the server group as before
#   (SIGTERM, SIGKILL after SERVER_JOB_KILL_WAIT s). The fault watchdog's and a signal's stop are unchanged.
# Tests: serving/test_server_job.py (stand-ins for the server, rocgdb, py-spy, curl and the kernel log; no GPU).
set -euo pipefail
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {
job=$1; run=$2
poll=${SERVER_JOB_POLL:-5}; fault_wait=${SERVER_JOB_FAULT_WAIT:-45}; kill_wait=${SERVER_JOB_KILL_WAIT:-40}
grace=${GPU_LEASE_GRACE_FILE:-}
stall=${SERVER_JOB_STALL_DUMP:-0}; served=""; log_size=-1; grew_at=$(date +%s); dump_pid=""
stall_stop=${SERVER_JOB_STALL_STOP:-0}
step_window=${SERVER_JOB_STALL_STEP_WINDOW:-0}; step_pattern=${SERVER_JOB_STALL_STEP_PATTERN:-}
step_rate=${SERVER_JOB_STALL_STEP_RATE:-1}; step_log=${SERVER_JOB_STALL_STEP_LOG:-server.stdout.log}; step_at=0; step_off=0
stall_pattern=${SERVER_JOB_STALL_PATTERN:-^tokenspeed::scheduler}
rank_term_wait=${SERVER_JOB_RANK_TERM_WAIT:-10}; finalize_wait=${SERVER_JOB_FINALIZE_WAIT:-60}
case $stall in ''|*[!0-9]*) echo "server-job.sh: SERVER_JOB_STALL_DUMP must be whole seconds, got '$stall'" >&2; exit 2 ;; esac
case $stall_stop in 0|1) ;; *) echo "server-job.sh: SERVER_JOB_STALL_STOP must be 0 or 1, got '$stall_stop'" >&2; exit 2 ;; esac
case $step_window in ''|*[!0-9]*)
  echo "server-job.sh: SERVER_JOB_STALL_STEP_WINDOW must be whole seconds, got '$step_window'" >&2; exit 2 ;; esac
if [ "$step_window" -gt 0 ] && [ -z "$step_pattern" ]; then
  echo "server-job.sh: SERVER_JOB_STALL_STEP_WINDOW=S needs SERVER_JOB_STALL_STEP_PATTERN=REGEX" >&2; exit 2
fi
awk -v r="$step_rate" 'BEGIN { exit !(r ~ /^[0-9]+(\.[0-9]+)?$/ && r + 0 > 0) }' || {
  echo "server-job.sh: SERVER_JOB_STALL_STEP_RATE must be a positive number, got '$step_rate'" >&2; exit 2; }
if [ "$stall_stop" = 1 ] && [ "$stall" = 0 ] && [ "$step_window" = 0 ]; then
  echo "server-job.sh: SERVER_JOB_STALL_STOP=1 needs SERVER_JOB_STALL_DUMP=N or SERVER_JOB_STALL_STEP_WINDOW=S" >&2; exit 2
fi
gw_every=${SERVER_JOB_GATEWAY_METRICS_EVERY:-60}; gw_at=0; gw_ready=""; gw_kept=0; gw_addr=""
case $gw_every in ''|*[!0-9]*)
  echo "server-job.sh: SERVER_JOB_GATEWAY_METRICS_EVERY must be whole seconds (0: off), got '$gw_every'" >&2; exit 2 ;; esac
case $rank_term_wait$finalize_wait in *[!0-9]*)
  echo "server-job.sh: SERVER_JOB_RANK_TERM_WAIT and SERVER_JOB_FINALIZE_WAIT must be whole seconds" >&2; exit 2 ;; esac
server_pg() {  # the server's process group, from <run-dir>/server.json
  python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["process_group"])' "$run/server.json"
}
live_members() {  # PG: "pid state command" of each process of group PG that is not a zombie, one a line
  ps -e -o pid=,pgid=,stat=,args= 2>/dev/null | awk -v pg="$1" '$2 == pg && $3 !~ /^Z/ { $2 = ""; sub(/  /, " "); print }'
}
stop_group() {  # REASON: SIGTERM, then SIGKILL after kill_wait, the server's process group from server.json
  local pg
  pg=$(server_pg)
  echo "$(date -u +%FT%TZ) $1: SIGTERM to our server group $pg" >> "$run.disk.log"
  kill -TERM -- "-$pg" 2>/dev/null || true; sleep "$kill_wait"
  kill -0 -- "-$pg" 2>/dev/null && { echo "$(date -u +%FT%TZ) SIGKILL group $pg" >> "$run.disk.log"; kill -KILL -- "-$pg" 2>/dev/null || true; }
  return 0
}
stall_dump() {  # one dump of the server group's scheduler processes into <run-dir>.stall/
  local pg p out=$run.stall
  mkdir -p "$out"; date -u +%FT%TZ > "$out/stall-detected.txt"
  pg=$(server_pg) || return 0
  local kfd=${SERVER_JOB_KFD_PROC:-/sys/class/kfd/kfd/proc} d f id
  for d in "$kfd"/*/; do  # every KFD process by its host PID, before any attach (header)
    for f in "$d"stats_*/cu_occupancy; do
      [ -r "$f" ] || continue
      id=$(basename "$(dirname "$f")"); id=${id#stats_}
      echo "$(basename "$d") stats_$id $(cat "$f" 2>/dev/null) $(cat "$d/vram_$id" 2>/dev/null || echo -)"
    done
  done > "$out/cu-occupancy.txt"
  for p in $(pgrep -g "$pg" -f "$stall_pattern" || true); do
    timeout 180 py-spy dump --full-filenames --pid "$p" > "$out/pyspy-$p.txt" 2>&1 || true
    timeout 180 py-spy dump --native --full-filenames --pid "$p" > "$out/pyspy-native-$p.txt" 2>&1 || true
    if [ "${SERVER_JOB_STALL_ROCGDB:-1}" != 0 ]; then
      local waves=""
      if [ "${SERVER_JOB_STALL_WAVES:-0}" = 1 ]; then waves="info threads"; fi
      timeout 180 rocgdb -p "$p" -batch -ex 'info agents' -ex 'info queues' -ex 'info dispatches' \
        ${waves:+-ex "$waves"} > "$out/rocgdb-$p.txt" 2>&1 || true
      # what each HSA queue is held on: the first 8 AQL packets after its read index, decoded, and the values of the
      # signals its barrier packets wait on (amd_signal_t: kind at +0, value at +8)
      timeout 360 python3 - "$p" "$out/rocgdb-$p.txt" > "$out/rocgdb-packets-$p.txt" 2>&1 <<'PY' || true
import re, subprocess, sys
pid, listing = sys.argv[1], open(sys.argv[2], errors="replace").read()
gdb = ["rocgdb", "-p", pid, "-batch", "-nx"]
cmds, keys = [], []
for name, read, write, size, addr in re.findall(
        r"AMDGPU Queue (\S+) \(QID \d+\)\s+HSA\s+(\d+)\s+(\d+)\s+(\d+)\s+(0x[0-9a-f]+)", listing):
    read, write, slots = int(read), int(write), int(size) // 64
    for i in range(min(8, write - read)):
        at = int(addr, 16) + ((read + i) % slots) * 64
        cmds += ["-ex", f"x/16xw {at:#x}"]
        keys.append((name, read + i, at))
if not cmds:
    print("no HSA queue with pending packets in the listing")
    sys.exit(0)
out = subprocess.run(gdb + cmds, capture_output=True, text=True, timeout=170).stdout
memory = {}  # address -> 32-bit words of gdb's x/xw lines ("0xADDR <sym>:<TAB>0x...<TAB>0x...")
for line in out.splitlines():
    m = re.match(r"\s*(0x[0-9a-f]+)(?:\s+<[^>]*>)?:((?:\s+0x[0-9a-f]{8})+)\s*$", line)
    if m:
        for k, w in enumerate(m.group(2).split()):
            memory[int(m.group(1), 16) + 4 * k] = int(w, 16)
kinds = {1: "INVALID", 2: "KERNEL_DISPATCH", 3: "BARRIER_AND", 4: "AGENT_DISPATCH", 5: "BARRIER_OR"}
conditions = {0: "EQ", 1: "NE", 2: "LT", 3: "GTE"}  # hsa_signal_condition_t
signals = []
for name, index, at in keys:
    w = [memory.get(at + 4 * k) for k in range(16)]
    if None in w:
        print(f"queue {name} packet {index}: unread at {at:#x}")
        continue
    q = [w[2 * i] | (w[2 * i + 1] << 32) for i in range(8)]
    kind = kinds.get(w[0] & 0xFF, f"type{w[0] & 0xFF}")
    if w[0] & 0xFF == 0 and (w[0] >> 16) & 0xFF == 2:  # vendor-specific, AMD format 2: hsa_amd_barrier_value_packet_t
        kind = "AMD_BARRIER_VALUE"
    if kind == "KERNEL_DISPATCH":
        detail = f"grid {w[3]}x{w[4]}x{w[5]} kernel_object {q[4]:#x} completion {q[7]:#x}"
    elif kind.startswith("BARRIER"):
        deps = [d for d in q[1:6] if d]
        signals += [d for d in deps if d not in signals]
        detail = f"deps {[hex(d) for d in deps]} completion {q[7]:#x}"
    elif kind == "AMD_BARRIER_VALUE":  # waits until (signal value & mask) <condition> value
        if q[1] and q[1] not in signals:
            signals.append(q[1])
        value = q[2] - (1 << 64) if q[2] >> 63 else q[2]
        detail = (f"signal {q[1]:#x} value {value} mask {q[3]:#x} condition {conditions.get(w[8], w[8])} "
                  f"completion {q[7]:#x}")
    else:
        detail = " ".join(f"{x:#010x}" for x in w)
    print(f"queue {name} packet {index}: {kind} barrier={(w[0] >> 8) & 1} {detail}")
if signals:
    sig = subprocess.run(gdb + [a for s in signals for a in ("-ex", f"x/2gx {s:#x}")],
                         capture_output=True, text=True, timeout=170).stdout
    print("signals (kind, value):")
    print(sig)
PY
    fi
  done
  # the host kernel log around the stall (amdgpu queue preemption, page faults, HWS hangs)
  { dmesg -T 2>&1 || journalctl -k --no-pager -n 400 2>&1; } | tail -n 400 > "$out/kernel-log.txt" || true
  date -u +%FT%TZ >> "$out/stall-detected.txt"
}
stop_ranks() {  # the stall stop's first step: SIGTERM, then SIGINT, to every rank, and wait for them to finalize
  local pg ranks start p
  pg=$(server_pg) || return 0
  ranks=$(pgrep -g "$pg" -f "$stall_pattern" | tr '\n' ' ' || true)
  if [ -z "${ranks// }" ]; then echo "$(date -u +%FT%TZ) stall: no rank in our server group $pg" >> "$run.disk.log"; return 0; fi
  echo "$(date -u +%FT%TZ) stall: SIGTERM to our ranks $ranks" >> "$run.disk.log"
  start=$(date +%s)
  # shellcheck disable=SC2086
  kill -TERM $ranks 2>/dev/null || true
  alive() {  # the ranks not yet exited (a zombie has exited)
    local q out=""
    for q in $ranks; do case $(ps -o stat= -p "$q" 2>/dev/null) in ''|Z*) ;; *) out+="$q " ;; esac; done
    echo "$out"
  }
  while [ -n "$(alive)" ] && [ $(( $(date +%s) - start )) -lt "$rank_term_wait" ]; do sleep 1; done
  p=$(alive)
  if [ -n "$p" ]; then
    echo "$(date -u +%FT%TZ) stall: SIGINT to our ranks still alive $p" >> "$run.disk.log"
    # shellcheck disable=SC2086
    kill -INT $p 2>/dev/null || true
  fi
  while [ -n "$(alive)" ] && [ $(( $(date +%s) - start )) -lt "$finalize_wait" ]; do sleep 1; done
  p=$(alive)
  if [ -n "$p" ]; then
    echo "$(date -u +%FT%TZ) stall: ranks still alive $finalize_wait s after SIGTERM: $p" >> "$run.disk.log"
  else
    echo "$(date -u +%FT%TZ) stall: every rank exited $(( $(date +%s) - start )) s after SIGTERM" >> "$run.disk.log"
  fi
  return 0
}
ready() {  # the server in <run-dir>/server.json answers its readiness URL
  local url
  url=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("health_url") or "")' "$run/server.json" 2>/dev/null) || return 1
  [ -n "$url" ] && curl -sf -o /dev/null --max-time 3 "$url"
}
gateway_snapshot() {  # one save of the SMG gateway's /metrics into <run-dir>/gateway/ (header)
  local addr host port stamp out tmp
  if [ -z "$gw_addr" ]; then  # read once, again after a failed read (a restarted server logs a new port)
    gw_addr=$(sed 's/\x1b\[[0-9;]*m//g' "$run/server.stdout.log" 2>/dev/null |
      grep -o 'metrics_listener="[^" ]*' | tail -n 1 | sed 's/^metrics_listener="//' || true)
  fi
  addr=$gw_addr
  [ -n "$addr" ] || return 0  # no SMG listener named (a reference job, or not yet logged)
  port=${addr##*:}; host=${addr%:*}; host=${host#[}; host=${host%]}
  case $host in 0.0.0.0|::|'') host=127.0.0.1 ;; esac
  case $host in *:*) host="[$host]" ;; esac
  stamp=$(date -u +%Y%m%dT%H%M%SZ); out=$run/gateway/metrics-$stamp.txt; tmp=$run/gateway/.metrics-$stamp.part
  mkdir -p "$run/gateway"
  if curl -sf --max-time 10 "http://$host:$port/metrics" > "$tmp" 2>/dev/null; then
    { grep -E 'worker|policy' "$tmp" || true; } > "$out"; rm -f "$tmp"
    gw_kept=$((gw_kept + 1))
    [ "$gw_kept" -gt 1 ] ||
      echo "$(date -u +%FT%TZ) gateway metrics: first snapshot from http://$host:$port/metrics, every $gw_every s, to $run/gateway" >> "$run.disk.log"
  else
    rm -f "$tmp"; gw_addr=""
    echo "$(date -u +%FT%TZ) gateway metrics: no answer from http://$host:$port/metrics" >> "$run.disk.log"
  fi
  return 0
}
[ -n "$grace" ] && touch "$grace"
bash "$job" & jpid=$!
# A stop of this job (gpu-lease stop, a signal to this script) stops the server first: the job's manage_server
# gets one SIGTERM (it stops its server and writes run.json) and is waited for, then the server group from
# server.json is stopped if it outlived the job, so the lease is never released before the server.
on_stop() {
  trap '' TERM INT HUP
  echo "$(date -u +%FT%TZ) $1: stopping the job and its server" >> "$run.disk.log"
  kill -TERM "$jpid" 2>/dev/null || true
  wait "$jpid" 2>/dev/null || true  # manage_server stops its server within its own grace
  local pg
  pg=$(server_pg 2>/dev/null) || pg=""
  if [ -n "$pg" ] && kill -0 -- "-$pg" 2>/dev/null; then stop_group "$1, server group still alive after the job"; fi
  [ -z "$dump_pid" ] || wait "$dump_pid" 2>/dev/null || true
  echo "$(date -u +%FT%TZ) job stopped by $1" >> "$run.disk.log"
  exit 143
}
trap 'on_stop SIGTERM' TERM; trap 'on_stop SIGINT' INT; trap 'on_stop SIGHUP' HUP
fault_at=""
while kill -0 "$jpid" 2>/dev/null; do
  echo "$(date -u +%FT%TZ) avail=$(df -B1 --output=avail / | tail -1 | tr -d ' ')" >> "$run.disk.log"
  if [ -n "$grace" ] && ! ready; then touch "$grace"; fi
  if { [ "$stall" -gt 0 ] || [ "$step_window" -gt 0 ]; } && [ "$served" != dumped ]; then
    size=$(stat -c %s "$run/server.stderr.log" 2>/dev/null || echo -1)
    if [ "$size" != "$log_size" ]; then log_size=$size; grew_at=$(date +%s); fi
    if [ -z "$served" ] && ready; then
      served=yes; grew_at=$(date +%s); step_at=$grew_at
      step_off=$(stat -c %s "$run/$step_log" 2>/dev/null || echo 0)
    fi
    why=""
    if [ "$stall" -gt 0 ] && [ "$served" = yes ] && [ $(( $(date +%s) - grew_at )) -ge "$stall" ]; then
      why="server log still for $stall s"
    fi
    if [ -z "$why" ] && [ "$step_window" -gt 0 ] && [ "$served" = yes ] && [ $(( $(date +%s) - step_at )) -ge "$step_window" ]; then
      step_size=$(stat -c %s "$run/$step_log" 2>/dev/null || echo 0)
      if [ "$step_size" -lt "$step_off" ]; then step_off=0; fi  # a new log under the same name
      lines=$(tail -c "+$(( step_off + 1 ))" "$run/$step_log" 2>/dev/null | head -c "$(( step_size - step_off ))" \
        | grep -cE -- "$step_pattern" || true)
      lines=${lines:-0}
      if awk -v n="$lines" -v r="$step_rate" -v s="$step_window" 'BEGIN { exit !(n < r * s) }'; then
        why="server step lines $lines in $step_window s, under $step_rate a second"
      fi
      step_at=$(date +%s); step_off=$step_size
    fi
    if [ -n "$why" ]; then
      echo "$(date -u +%FT%TZ) $why: stall dump to $run.stall" >> "$run.disk.log"
      if [ "$stall_stop" = 1 ]; then
        stall_dump; stop_ranks; stop_group "stall"
      else
        stall_dump & dump_pid=$!
      fi
      served=dumped
    fi
  fi
  if [ "$gw_every" -gt 0 ] && [ $(( $(date +%s) - gw_at )) -ge "$gw_every" ]; then
    if [ -z "$gw_ready" ] && ready; then gw_ready=yes; fi
    if [ -n "$gw_ready" ]; then gateway_snapshot; gw_at=$(date +%s); fi
  fi
  if [ -z "$fault_at" ] && grep -q 'Memory access fault\|HSA_STATUS_ERROR' "$run/server.stderr.log" 2>/dev/null; then
    fault_at=$(date +%s); echo "$(date -u +%FT%TZ) fault seen in server log" >> "$run.disk.log"
  fi
  if [ -n "$fault_at" ] && [ $(( $(date +%s) - fault_at )) -ge "$fault_wait" ]; then
    stop_group "parent still alive $fault_wait s after fault"
    fault_at=999999999999
  fi
  sleep "$poll"
done
rc=0; wait "$jpid" || rc=$?
if [ -n "$dump_pid" ]; then wait "$dump_pid" || true; fi
# The group sweep's backstop (manage_server.py GROUP_SWEEP_RULE sweeps the group itself): live members of the server
# group once the job has ended (its manage_server died before its stop) are logged, then the group is stopped.
pg=$(server_pg 2>/dev/null) || pg=""
if [ -n "$pg" ]; then
  left=$(live_members "$pg")
  if [ -n "$left" ]; then
    while IFS= read -r line; do
      echo "$(date -u +%FT%TZ) server group $pg alive after the job: $line" >> "$run.disk.log"
    done <<< "$left"
    stop_group "server group alive after the job"
    left=$(live_members "$pg"); after=empty
    [ -z "$left" ] || after="$(wc -l <<< "$left") live member(s) left"
    echo "$(date -u +%FT%TZ) server group $pg after the stop: $after" >> "$run.disk.log"
  fi
fi
echo "$(date -u +%FT%TZ) job rc=$rc" >> "$run.disk.log"
exit "$rc"
}
main "$@"; exit
