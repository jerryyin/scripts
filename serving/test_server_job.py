#!/usr/bin/env python3
"""No-GPU tests of server-job.sh's stall path (standard library unittest). In this directory:

  python3 -m unittest test_server_job.py

Each test runs server-job.sh on an emitted-job stand-in: a job that starts a "server" in its own process group (the
group recorded in RUN/server.json, as manage_server.py does) with three rank processes named as TokenSpeed's
schedulers (`tokenspeed::scheduler_DP<i>`), and stand-ins for curl (the readiness URL answers), py-spy, rocgdb and
dmesg first on PATH. The rocgdb stand-in prints an `info queues` listing in rocgdb's format (one HSA queue with 442
packets pending at read index 1913631, as rank DP2's QID 3 in r5-trace2's dump; one empty HSA queue; one DMA queue)
and answers `x/16xw ADDR` with the AQL packet of that ring slot (the read index's a BARRIER_AND waiting on signal
0x7f0000001000, then KERNEL_DISPATCH packets) and `x/2gx ADDR` with a signal's kind and value. Each rank logs every
signal it gets, with its time, and writes a "kernel trace" file when it finalizes, as rocprofv3 does at a process's
exit: rank 0 on SIGTERM, rank 1 on SIGINT only (1 s after it), rank 2 never (it must be killed).

- StallStop: a silent server (its log stops growing once ready) with SERVER_JOB_STALL_DUMP=2 SERVER_JOB_STALL_STOP=1:
  the dump records, per rank, the 8 packets after the queue's read index decoded and the signal's value, and the
  kernel log; the stop sends every rank SIGTERM, the two still alive SIGINT, waits SERVER_JOB_FINALIZE_WAIT s from
  the SIGTERM (ranks 0 and 1 finalize: their trace files exist), and only then stops the server group (SIGTERM, then
  SIGKILL for rank 2, which got both signals first).
- LoggingServer: a server that keeps logging is never dumped nor stopped (no RUN.stall, no stall line, no rank
  signalled by server-job.sh; the job ends on its own and its status is the script's).
- StepRateStall: a server whose log keeps growing but whose step lines stop (SERVER_JOB_STALL_STEP_WINDOW=3,
  SERVER_JOB_STALL_STEP_PATTERN, no silence rule) is dumped and stopped by the step-rate rule; its usage errors exit 2.
- SteadySteps: a server that keeps writing step lines is never dumped by it.
- FaultStop: a memory-fault line stops the server group as before, with no rank step (the fault watchdog's stop is
  amd-tracking's).
- GroupLeftAfterJob: a job that ends while detached members of its server group live (one ignores SIGTERM) has
  each logged, then the group stopped (SIGTERM, SIGKILL); a job whose group ended logs nothing of it.

- GatewayMetrics: SERVER_JOB_GATEWAY_METRICS_EVERY's /metrics snapshots of a server whose stdout log names SMG's
  metrics listener (a stand-in HTTP server on a port of 26000-26999, read with the real curl), in the form
  tokenspeed/serving/batch_log.py gateway-workers reads; none without the listener line or at 0; usage errors.

- PacketDecoder: the dump's packet decoder alone (the Python it embeds), on AMD barrier-value packets with the words
  r1-lease-c's S7 dump recorded (rank 0, rocgdb-packets-265261.txt): decoded, and the waited signal read.

SERVER_JOB_UNDER_TEST names another server-job.sh to run instead (e.g. amd-tracking 312e8f30's, which fails the
packet and finalization checks). No GPU, no lease, no server.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_JOB = Path(os.environ.get("SERVER_JOB_UNDER_TEST") or HERE / "server-job.sh")
READ, PENDING, BASE, SLOTS = 1913631, 442, 0x70A714C00000, 1048576 // 64
SIGNAL = 0x7F0000001000
KERNEL_OBJECT, COMPLETION = 0x7F00DEAD0000, 0x7F0000002000


def _exe(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


LISTING = f"""  Id   Target Id                            Type   Read     Write    Size     Address
  1    AMDGPU Queue 1:1 (QID 6) DMA                        8388608  0x000070a36d800000
  3    AMDGPU Queue 1:3 (QID 4) HSA          34654847 34654847 1048576  0x000070a714400000
  4    AMDGPU Queue 1:4 (QID 3) HSA          {READ} {READ + PENDING} 1048576  {BASE:#018x}
No dispatches are currently active.
"""

FAKE_ROCGDB = f"""#!/usr/bin/env python3
# rocgdb stand-in: the listing for `info queues`, AQL packets for x/16xw, a signal for x/2gx
import os, sys
args = sys.argv[1:]
exs = [args[i + 1] for i, a in enumerate(args) if a == "-ex"]
with open(os.environ["FAKE_CALLS"], "a") as log:
    log.write("rocgdb " + " ".join(args) + "\\n")
if os.environ.get("FAKE_KFD"):  # an attach moves the waves: a reading after it differs
    import glob
    for path in glob.glob(os.path.join(os.environ["FAKE_KFD"], "*", "stats_*", "cu_occupancy")):
        open(path, "w").write("attached\\n")
READ, BASE, SLOTS = {READ}, {BASE}, {SLOTS}
def packet(at):
    slot = (at - BASE) // 64
    i = (slot - READ % SLOTS) % SLOTS
    w = [0] * 16
    if i == 0:  # BARRIER_AND, barrier bit, one dependency signal
        w[0] = 0x0103
        w[2], w[3] = {SIGNAL} & 0xFFFFFFFF, {SIGNAL} >> 32
    else:  # KERNEL_DISPATCH of grid 131072x1x1
        w[0] = 0x00030102
        w[3], w[4], w[5] = 131072, 1, 1
        w[8], w[9] = {KERNEL_OBJECT} & 0xFFFFFFFF, {KERNEL_OBJECT} >> 32
    w[14], w[15] = {COMPLETION} & 0xFFFFFFFF, {COMPLETION} >> 32
    return w
for e in exs:
    if e == "info queues":
        print(open(os.environ["FAKE_LISTING"]).read(), end="")
    elif e.startswith("x/16xw "):
        at = int(e.split()[1], 16)
        w = packet(at)
        for line in range(4):
            print(f"{{at + 16 * line:#x}}:\\t" + "\\t".join(f"{{x:#010x}}" for x in w[4 * line:4 * line + 4]))
    elif e.startswith("x/2gx "):
        at = int(e.split()[1], 16)
        print(f"{{at:#x}}:\\t0x0000000000000001\\t0x0000000000000001")
    elif e.startswith("info "):
        print(f"stand-in: {{e}}")
"""

FAKE_TOOL = """#!/usr/bin/env bash
echo "{name} $*" >> "$FAKE_CALLS"
echo "{out}"
"""

# a rank: logs each signal with its time; finalizes (writes its trace, exits) on FINALIZE_ON (TERM, INT or never)
RANK = """import os, signal, sys, time
index, finalize_on, events, traces = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
def log(text):
    with open(events, "a") as f:
        f.write(f"{time.time():.3f} rank{index} {os.getpid()} {text}\\n")
def handler(number, frame):
    name = signal.Signals(number).name
    log(name)
    if name == "SIG" + finalize_on:
        time.sleep(1 if finalize_on == "INT" else 0)
        with open(os.path.join(traces, f"rank{index}_kernel_trace.csv"), "w") as f:
            f.write("finalized\\n")
        log("finalized")
        sys.exit(0)
signal.signal(signal.SIGTERM, handler)
signal.signal(signal.SIGINT, handler)
log("started")
while True:
    time.sleep(0.1)
"""

# the server: its own group (setsid), server.json, three ranks; MODE logging writes a line every 0.3 s
SERVER = """#!/usr/bin/env bash
run=$1 mode=$2 here=$3
python3 -c 'import json,os,sys;json.dump({"process_group": os.getpgid(0), "pid": os.getppid(), "health_url": os.environ.get("FAKE_HEALTH_URL", "http://127.0.0.1:9/health")}, open(sys.argv[1], "w"))' "$run/server.json"
# SMG's start-up posture warning naming its metrics listener (TokenSpeed's gateway; ANSI colours as `ts serve` logs it)
if [ -n "${FAKE_METRICS_LISTENER:-}" ]; then
  printf '[smg] 2026-12-26 07:46:20 \033[33m WARN\033[0m smg::server::posture: SECURITY POSTURE: control_plane="OPEN" metrics_listener="%s serves /metrics (per-worker series named by backend address) with no authentication\n' "$FAKE_METRICS_LISTENER" >> "$run/server.stdout.log"
fi
i=0
for fin in TERM INT never; do
  (exec -a "tokenspeed::scheduler_DP${i}_TP0" python3 "$here/rank.py" "$i" "$fin" "$here/events.log" "$here/traces") &
  i=$((i + 1))
done
echo "server started" >> "$run/server.stderr.log"
case $mode in
  fault) echo "Memory access fault by GPU node-2" >> "$run/server.stderr.log" ;;
esac
start=$(date +%s)
while true; do
  case $mode in logging|steps|slowsteps) echo "decode round $(date +%s.%N)" >> "$run/server.stderr.log" ;; esac
  # steps: a step line every 0.3 s; slowsteps: for 2 s only, then the log goes on growing without them
  if [ "$mode" = steps ] || { [ "$mode" = slowsteps ] && [ $(( $(date +%s) - start )) -lt 2 ]; }; then
    echo "vllm-step $(date +%s.%N)" >> "$run/server.stdout.log"
  fi
  sleep 0.3
done
"""

# the emitted job: starts the server group and waits for it to end (server died) or, LOGGING_SECONDS later, stops it
# itself with SIGKILL (so every signal a rank logs is server-job.sh's) and exits 0
JOB = """set -euo pipefail
run={run} here={here}
mkdir -p "$run"
setsid bash "$here/server.sh" "$run" {mode} "$here" > /dev/null 2>&1 < /dev/null &
until [ -s "$run/server.json" ]; do sleep 0.1; done
pg=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["process_group"])' "$run/server.json")
start=$(date +%s)
while kill -0 -- "-$pg" 2>/dev/null; do
  if [ {seconds} -gt 0 ] && [ $(( $(date +%s) - start )) -ge {seconds} ]; then
    kill -KILL -- "-$pg"; sleep 0.5; echo "job stopped its server" >> "$here/job.log"; exit 0
  fi
  sleep 0.2
done
echo "server died" >> "$here/job.log"
exit 1
"""


class _Case(unittest.TestCase):
    mode = "silent"
    seconds = 0

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        (d / "traces").mkdir()
        self.calls = d / "calls.log"
        self.events = d / "events.log"
        self.run_dir = d / "run"
        stub = d / "stub-bin"
        _exe(stub / "rocgdb", FAKE_ROCGDB)
        _exe(stub / "curl", "#!/usr/bin/env bash\nexit 0\n")
        _exe(stub / "py-spy", FAKE_TOOL.format(name="py-spy", out="Thread MainThread: Event.synchronize (stand-in)"))
        _exe(stub / "dmesg", FAKE_TOOL.format(name="dmesg", out="[stand-in] amdgpu 0000:05:00.0: kernel log line"))
        _exe(stub / "journalctl", FAKE_TOOL.format(name="journalctl", out="[stand-in] journal"))
        (d / "listing.txt").write_text(LISTING)
        (d / "rank.py").write_text(RANK)
        _exe(d / "server.sh", SERVER)
        (d / "job.job").write_text(JOB.format(run=self.run_dir, here=d, mode=self.mode, seconds=self.seconds))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("SERVER_JOB_", "GPU_LEASE_"))}
        self.env.update(PATH=f"{stub}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
                        FAKE_CALLS=str(self.calls), FAKE_LISTING=str(d / "listing.txt"),
                        SERVER_JOB_POLL="1", SERVER_JOB_FAULT_WAIT="1", SERVER_JOB_KILL_WAIT="2",
                        SERVER_JOB_STALL_DUMP="2", SERVER_JOB_STALL_STOP="1",
                        SERVER_JOB_RANK_TERM_WAIT="2", SERVER_JOB_FINALIZE_WAIT="6")

    def tearDown(self):
        server = self.run_dir / "server.json"
        if server.is_file():  # never leave a stand-in behind, whatever the script did
            try:
                os.killpg(json.loads(server.read_text())["process_group"], 9)
            except (ProcessLookupError, KeyError, ValueError):
                pass
        self.tmp.cleanup()

    def run_job(self, timeout=90) -> subprocess.CompletedProcess:
        started = time.time()
        p = subprocess.run(["bash", str(SERVER_JOB), str(self.d / "job.job"), str(self.run_dir)], env=self.env,
                           text=True, capture_output=True, timeout=timeout)
        self.elapsed = time.time() - started
        return p

    def disk_log(self) -> list[str]:
        path = Path(f"{self.run_dir}.disk.log")
        return [line.split(" ", 1)[1] for line in path.read_text().splitlines() if " avail=" not in line]

    def rank_events(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for line in self.events.read_text().splitlines() if self.events.exists() else []:
            _, rank, pid, what = line.split(" ", 3)
            out.setdefault(rank, []).append(what)
            out.setdefault(f"{rank}-pid", [pid])
        return out


class StallStop(_Case):
    def stalled(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 1, p.stderr)  # the job saw its server die
        events = self.rank_events()
        return Path(f"{self.run_dir}.stall"), events, [events[f"rank{i}-pid"][0] for i in range(3)]

    def test_dump_records_the_packets_after_the_read_index(self):
        stall, events, pids = self.stalled()
        # the dump: per rank, rocgdb's listing and the packets after the read index, decoded
        for pid in pids:
            self.assertIn("AMDGPU Queue 1:4 (QID 3) HSA", (stall / f"rocgdb-{pid}.txt").read_text())
            packets = (stall / f"rocgdb-packets-{pid}.txt").read_text().splitlines()
            rows = [line for line in packets if line.startswith("queue ")]
            self.assertEqual([r.split(":", 2)[1] for r in rows], [f"4 packet {READ + i}" for i in range(8)])
            self.assertEqual(rows[0], f"queue 1:4 packet {READ}: BARRIER_AND barrier=1 deps ['{SIGNAL:#x}'] "
                                      f"completion {COMPLETION:#x}")
            for i, row in enumerate(rows[1:], 1):
                self.assertEqual(row, f"queue 1:4 packet {READ + i}: KERNEL_DISPATCH barrier=1 grid 131072x1x1 "
                                      f"kernel_object {KERNEL_OBJECT:#x} completion {COMPLETION:#x}")
            self.assertIn("signals (kind, value):", packets)
            self.assertIn(f"{SIGNAL:#x}:\t0x0000000000000001\t0x0000000000000001", packets)
        # the packet reads address the ring slots of the read index onward (index mod size/64, 64 bytes a slot)
        reads = [c for c in self.calls.read_text().splitlines() if "x/16xw" in c]
        self.assertEqual(len(reads), 3)
        addresses = re.findall(r"x/16xw (0x[0-9a-f]+)", reads[0])
        self.assertEqual([int(a, 16) for a in addresses], [BASE + ((READ + i) % SLOTS) * 64 for i in range(8)])
        self.assertIn("amdgpu 0000:05:00.0: kernel log line", (stall / "kernel-log.txt").read_text())
        # without SERVER_JOB_STALL_WAVES=1 the listing does not ask for every resident wave
        listings = [c for c in self.calls.read_text().splitlines() if "info dispatches" in c]
        self.assertEqual(len(listings), 3)
        self.assertFalse(any("info threads" in c for c in listings), listings)

    def test_cu_occupancy_is_read_before_any_attach(self):
        # KFD names processes by host PID, which the container's pgrep does not see (r1-lease-c S7: an empty file):
        # a stand-in proc tree of host PIDs that are none of the ranks', two GPUs each, a visitor beside them, and a
        # process with no vram file; the rocgdb stand-in overwrites every cu_occupancy when it attaches
        kfd = self.d / "kfd"
        tree = {"774450": {"51771": (15, 287762808832), "8133": (0, 2097152)},
                "774451": {"8133": (32, 287098011648)},
                "1020557": {"51771": (4, 794820608)}}
        for pid, gpus in tree.items():
            for gpu, (occupancy, vram) in gpus.items():
                (kfd / pid / f"stats_{gpu}").mkdir(parents=True)
                (kfd / pid / f"stats_{gpu}" / "cu_occupancy").write_text(f"{occupancy}\n")
                (kfd / pid / f"vram_{gpu}").write_text(f"{vram}\n")
        (kfd / "1020558" / "stats_8133").mkdir(parents=True)
        (kfd / "1020558" / "stats_8133" / "cu_occupancy").write_text("4\n")
        self.env.update(SERVER_JOB_KFD_PROC=str(kfd), FAKE_KFD=str(kfd))
        self.run_job()
        stall = Path(f"{self.run_dir}.stall")
        rows = sorted((stall / "cu-occupancy.txt").read_text().splitlines())
        expected = [f"{pid} stats_{gpu} {occupancy} {vram}" for pid, gpus in tree.items()
                    for gpu, (occupancy, vram) in gpus.items()]
        self.assertEqual(rows, sorted([*expected, "1020558 stats_8133 4 -"]))
        self.assertIn("attached", (kfd / "774450" / "stats_51771" / "cu_occupancy").read_text())

    def test_waves_adds_every_resident_wave(self):
        # SERVER_JOB_STALL_WAVES=1: each rank's listing also runs `info threads` (each wave's kernel+offset)
        self.env.update(SERVER_JOB_STALL_WAVES="1")
        self.stalled()
        listings = [c for c in self.calls.read_text().splitlines() if "info dispatches" in c]
        self.assertEqual(len(listings), 3)
        for c in listings:
            self.assertTrue(c.endswith("-ex info agents -ex info queues -ex info dispatches -ex info threads"), c)

    def test_stop_signals_every_rank_and_waits_before_killing(self):
        stall, events, pids = self.stalled()
        self.assertTrue((stall / "stall-detected.txt").is_file())
        # the stop: SIGTERM to every rank, SIGINT to the two alive, the finalization wait, then the group
        log = self.disk_log()
        steps = [line for line in log if line.startswith(("server log still", "stall:", "SIGKILL"))]
        self.assertEqual(len(steps), 6, log)
        self.assertTrue(steps[0].startswith("server log still for 2 s: stall dump to"))
        self.assertEqual(steps[1], f"stall: SIGTERM to our ranks {' '.join(sorted(pids, key=int))} ")
        self.assertEqual(sorted(steps[2].split(": ", 1)[1].replace("SIGINT to our ranks still alive ", "").split()),
                         sorted(pids[1:], key=int))
        self.assertEqual(steps[3], f"stall: ranks still alive 6 s after SIGTERM: {pids[2]} ")
        self.assertTrue(steps[4].startswith("stall: SIGTERM to our server group "))
        self.assertTrue(steps[5].startswith("SIGKILL group "))
        self.assertEqual(events["rank0"], ["started", "SIGTERM", "finalized"])
        self.assertEqual(events["rank1"], ["started", "SIGTERM", "SIGINT", "finalized"])
        # rank 2 ignores both; the group's SIGTERM reaches it too, then SIGKILL (no handler runs)
        self.assertEqual(events["rank2"], ["started", "SIGTERM", "SIGINT", "SIGTERM"])
        self.assertEqual(sorted(f.name for f in (self.d / "traces").iterdir()),
                         ["rank0_kernel_trace.csv", "rank1_kernel_trace.csv"])
        self.assertGreaterEqual(self.elapsed, 6 + 2)  # the finalization wait, then the group's kill wait


class LoggingServer(_Case):
    mode = "logging"
    seconds = 7

    def test_a_logging_server_is_not_stopped(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(Path(f"{self.run_dir}.stall").exists())
        self.assertEqual([line for line in self.disk_log() if "stall" in line or "SIG" in line], [])
        self.assertEqual({rank: e for rank, e in self.rank_events().items() if not rank.endswith("-pid")},
                         {f"rank{i}": ["started"] for i in range(3)})
        self.assertEqual((self.d / "job.log").read_text(), "job stopped its server\n")
        self.assertEqual(list((self.d / "traces").iterdir()), [])


class StepRateStall(_Case):
    """r1g-trace: a server whose log keeps growing while its steps nearly stop. The step-rate rule
    (SERVER_JOB_STALL_STEP_WINDOW, _PATTERN, _RATE) dumps and stops it; the silence rule alone never fires."""
    mode = "slowsteps"

    def setUp(self):
        super().setUp()
        self.env.update(SERVER_JOB_STALL_DUMP="0", SERVER_JOB_STALL_STEP_WINDOW="3",
                        SERVER_JOB_STALL_STEP_PATTERN="^vllm-step ", SERVER_JOB_STALL_STEP_RATE="1")

    def test_few_step_lines_dump_and_stop(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 1, p.stderr)  # the job saw its server stopped
        log = self.disk_log()
        fired = [line for line in log if line.startswith("server step lines ")]
        self.assertEqual(len(fired), 1, log)
        self.assertRegex(fired[0], r"^server step lines \d+ in 3 s, under 1 a second: stall dump to ")
        self.assertTrue((Path(f"{self.run_dir}.stall") / "stall-detected.txt").is_file())
        self.assertTrue(any(line.startswith("stall: SIGTERM to our ranks") for line in log), log)

    def test_usage_errors(self):
        for env, text in (({"SERVER_JOB_STALL_STEP_PATTERN": ""}, "needs SERVER_JOB_STALL_STEP_PATTERN"),
                          ({"SERVER_JOB_STALL_STEP_WINDOW": "1.5"}, "must be whole seconds"),
                          ({"SERVER_JOB_STALL_STEP_RATE": "-1"}, "must be a positive number"),
                          ({"SERVER_JOB_STALL_STEP_WINDOW": "0"}, "needs SERVER_JOB_STALL_DUMP=N or")):
            p = subprocess.run(["bash", str(SERVER_JOB), str(self.d / "job.job"), str(self.run_dir)],
                               env={**self.env, **env}, text=True, capture_output=True, timeout=30)
            self.assertEqual(p.returncode, 2, (env, p.stderr))
            self.assertIn(text, p.stderr)


class SteadySteps(_Case):
    """A server that keeps stepping is never dumped by the step-rate rule."""
    mode = "steps"
    seconds = 8

    def test_steady_steps_are_not_a_stall(self):
        self.env.update(SERVER_JOB_STALL_DUMP="0", SERVER_JOB_STALL_STEP_WINDOW="2",
                        SERVER_JOB_STALL_STEP_PATTERN="^vllm-step ")
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(Path(f"{self.run_dir}.stall").exists())
        self.assertEqual([line for line in self.disk_log() if "stall" in line or "SIG" in line], [])


class FaultStop(_Case):
    mode = "fault"

    def test_the_fault_stop_is_the_group_stop(self):
        self.env.update(SERVER_JOB_STALL_DUMP="0", SERVER_JOB_STALL_STOP="0")
        p = self.run_job()
        self.assertEqual(p.returncode, 1, p.stderr)
        log = self.disk_log()
        self.assertIn("fault seen in server log", log)
        self.assertTrue(any(line.startswith("parent still alive 1 s after fault: SIGTERM to our server group")
                            for line in log), log)
        self.assertEqual([line for line in log if line.startswith("stall")], [])
        events = self.rank_events()
        self.assertEqual(events["rank0"], ["started", "SIGTERM", "finalized"])
        self.assertEqual(events["rank1"][:2], ["started", "SIGTERM"])
        self.assertNotIn("SIGINT", events["rank1"])


# a job whose server leaves two detached members of its group behind (each forked by a subshell that exits; the
# second ignores SIGTERM) and exits, as the vLLM runtime's cpuinfo.py --json probes outlived r2-trace's stop; the job
# then ends with status 0 and the members alive
ORPHAN_SERVER = """#!/usr/bin/env bash
run=$1 here=$2
python3 -c 'import json,os,sys;json.dump({"process_group": os.getpgid(0), "pid": os.getpid()}, open(sys.argv[1], "w"))' "$run/server.json"
( exec -a cpuinfo-standin-term python3 -c 'import time; time.sleep(600)' & )
( exec -a cpuinfo-standin-hung python3 -c 'import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w")
time.sleep(600)' "$here/hung.ready" & )
"""
ORPHAN_JOB = """set -euo pipefail
run={run} here={here}
mkdir -p "$run"
setsid bash "$here/orphan-server.sh" "$run" "$here" > /dev/null 2>&1 < /dev/null
until [ -s "$run/server.json" ] && [ -e "$here/hung.ready" ]; do sleep 0.1; done
echo "job done" >> "$here/job.log"
"""


class GroupLeftAfterJob(_Case):
    """The group sweep's backstop: a job that ends while members of its server group live (its manage_server died
    before its own sweep) has each logged ("server group PG alive after the job: PID STAT COMMAND"), then the group
    stopped (SIGTERM, SIGKILL after SERVER_JOB_KILL_WAIT s) and the result logged; the job's status stays its own."""

    def setUp(self):
        super().setUp()
        _exe(self.d / "orphan-server.sh", ORPHAN_SERVER)
        (self.d / "job.job").write_text(ORPHAN_JOB.format(run=self.run_dir, here=self.d))
        self.env.update(SERVER_JOB_STALL_DUMP="0", SERVER_JOB_STALL_STOP="0")

    def test_live_members_after_the_job_are_logged_and_stopped(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((self.d / "job.log").read_text(), "job done\n")
        pg = json.loads((self.run_dir / "server.json").read_text())["process_group"]
        log = self.disk_log()
        alive = [line for line in log if line.startswith(f"server group {pg} alive after the job: ")]
        self.assertEqual(len(alive), 2, log)
        self.assertRegex(alive[0], rf"^server group {pg} alive after the job: \d+ S\S* cpuinfo-standin-(term|hung)")
        self.assertEqual(sorted(re.search(r"cpuinfo-standin-(\w+)", line).group(1) for line in alive), ["hung", "term"])
        steps = [line for line in log if line.startswith(("server group alive after the job: SIGTERM", "SIGKILL"))]
        self.assertEqual(steps, [f"server group alive after the job: SIGTERM to our server group {pg}",
                                 f"SIGKILL group {pg}"])
        self.assertIn(f"server group {pg} after the stop: empty", log)
        out = subprocess.run(["ps", "-e", "-o", "pgid=,stat="], text=True, capture_output=True).stdout
        self.assertEqual([row for row in out.splitlines() if row.split()[0] == str(pg) and row.split()[1][0] != "Z"],
                         [])

    def test_a_job_whose_group_ended_logs_nothing_more(self):
        (self.d / "job.job").write_text(JOB.format(run=self.run_dir, here=self.d, mode="logging", seconds=2))
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([line for line in self.disk_log() if "server group" in line or "SIG" in line], [])


# the SMG gateway's /metrics as a stand-in serves it: two rank workers' counters growing with each read, a policy
# counter, and series gateway-workers does not read (the snapshot keeps only lines naming a worker or a policy)
GATEWAY_METRICS = """# HELP smg_worker_requests_total Requests sent to each worker
# TYPE smg_worker_requests_total counter
smg_worker_requests_total{{worker="grpc://127.0.0.1:26991@0"}} {a}
smg_worker_requests_total{{worker="grpc://127.0.0.1:26991@1"}} {b}
smg_worker_requests_active{{worker="grpc://127.0.0.1:26991@0"}} 3
smg_worker_requests_active{{worker="grpc://127.0.0.1:26991@1"}} 4
smg_worker_selection_total{{policy="consistent_hashing"}} {c}
smg_http_requests_total{{route="/v1/chat/completions"}} {c}
process_resident_memory_bytes 1048576
"""


class GatewayMetrics(_Case):
    """SERVER_JOB_GATEWAY_METRICS_EVERY: a TokenSpeed-like server (its stdout log names SMG's metrics listener, a
    stand-in HTTP server on a port of 26000-26999 that also answers the readiness URL) gets the gateway's /metrics saved
    every N s into RUN/gateway/metrics-YYYYmmddTHHMMSSZ.txt, kept to the worker and policy lines, which batch_log.py
    gateway-workers reads per rank; the default is 60 s (one snapshot in a short job); a server log naming no listener
    (the reference's jobs) and 0 keep none; a bad value exits 2."""
    mode = "logging"
    seconds = 5

    def setUp(self):
        import http.server
        import shutil
        import threading
        super().setUp()
        real = shutil.which("curl", path="/usr/bin:/bin:/usr/local/bin")
        self.assertIsNotNone(real, "the gateway snapshot test needs curl")
        _exe(self.d / "stub-bin" / "curl", f'#!/usr/bin/env bash\nexec {real} "$@"\n')
        reads = self.reads = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                reads.append(self.path)
                n = sum(1 for p in reads if p == "/metrics")
                body = (GATEWAY_METRICS.format(a=10 * n, b=25 * n, c=35 * n) if self.path == "/metrics" else "ok\n").encode()
                self.send_response(200 if self.path in ("/metrics", "/readiness") else 404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        start = 26000 + os.getpid() % 1000
        for port in [*range(start, 27000), *range(26000, start)]:  # this request's port block
            try:
                self.http = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
                break
            except OSError:
                continue
        else:
            self.fail("no free port in 26000-26999")
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.env.update(SERVER_JOB_STALL_DUMP="0", SERVER_JOB_STALL_STOP="0", SERVER_JOB_GATEWAY_METRICS_EVERY="1",
                        FAKE_HEALTH_URL=f"http://127.0.0.1:{self.port}/readiness",
                        FAKE_METRICS_LISTENER=f"127.0.0.1:{self.port}")

    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        super().tearDown()

    def snapshots(self) -> list[Path]:
        return sorted((self.run_dir / "gateway").glob("metrics-*.txt")) if (self.run_dir / "gateway").is_dir() else []

    def test_every_n_seconds_a_snapshot_gateway_workers_reads(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        snaps = self.snapshots()
        self.assertGreaterEqual(len(snaps), 2, (snaps, self.disk_log()))
        for f in snaps:
            self.assertRegex(f.name, r"^metrics-\d{8}T\d{6}Z\.txt$")
            lines = f.read_text().splitlines()
            self.assertEqual(len(lines), 7, lines)  # 2 HELP/TYPE, 4 worker and 1 policy lines; the others dropped
            self.assertFalse(any(x.startswith(("smg_http_requests_total", "process_")) for x in lines), lines)
        self.assertEqual(list((self.run_dir / "gateway").glob(".metrics-*")), [])
        self.assertIn("/readiness", self.reads)
        self.assertEqual(self.disk_log().count(f"gateway metrics: first snapshot from http://127.0.0.1:{self.port}"
                                               f"/metrics, every 1 s, to {self.run_dir}/gateway"), 1)
        got = subprocess.run([sys.executable, str(HERE.parent / "tokenspeed" / "serving" / "batch_log.py"),
                              "gateway-workers", str(self.run_dir / "gateway"), "--json"],
                             text=True, capture_output=True, check=True)
        res = json.loads(got.stdout)
        self.assertEqual(res["ranks"], ["0", "1"])
        rows = res["snapshots"]
        self.assertEqual(len(rows), len(snaps))
        for row in rows:  # a snapshot's two ranks come from one read: 10 n and 25 n
            self.assertEqual(row["requests_total"]["1"] * 10, row["requests_total"]["0"] * 25)
            self.assertEqual(row["requests_active"], {"0": 3.0, "1": 4.0})
            self.assertEqual(row["selection"], {"consistent_hashing": row["requests_total"]["0"] * 3.5})
        totals = [row["requests_total"]["0"] for row in rows]
        self.assertEqual(totals, sorted(set(totals)))  # later snapshots, later reads

    def test_the_default_is_60_s(self):
        del self.env["SERVER_JOB_GATEWAY_METRICS_EVERY"]
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(self.snapshots()), 1)  # the first once ready; the next is due 60 s later
        self.assertEqual(self.reads.count("/metrics"), 1)

    def assert_none_kept(self):
        p = self.run_job()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse((self.run_dir / "gateway").exists())
        self.assertNotIn("/metrics", self.reads)
        self.assertEqual([x for x in self.disk_log() if "gateway" in x], [])

    def test_a_server_log_without_the_listener_keeps_none(self):
        self.env["FAKE_METRICS_LISTENER"] = ""  # the reference's jobs: vllm-router names no SMG listener
        self.assert_none_kept()

    def test_zero_keeps_none(self):
        self.env["SERVER_JOB_GATEWAY_METRICS_EVERY"] = "0"
        self.assert_none_kept()

    def test_a_bad_value_exits_2(self):
        for bad in ("1.5", "-1", "on"):
            self.env["SERVER_JOB_GATEWAY_METRICS_EVERY"] = bad
            p = self.run_job()
            self.assertEqual(p.returncode, 2)
            self.assertIn("SERVER_JOB_GATEWAY_METRICS_EVERY must be whole seconds", p.stderr)


# r1-lease-c S7 stall dump (dsv41-mi355-dep8-feature-ablation, 2026-12-20), rank 0 (pid 265261),
# rocgdb-packets-265261.txt: the AQL words of three AMD barrier-value packets (header type 0, AMD format 2), each
# with its queue's `info queues` row (rocgdb-265261.txt) and the read index set to the packet
BARRIER_VALUE_PACKETS = {
    ("1:3", "QID 4", 0x7147F9A00000, 3059998): "0x00020100 0x00000000 0x710bb580 0x00007106 0x00000001 0x00000000 "
    "0xffffffff 0x7fffffff 0x00000002 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x710b1f80 0x00007106",
    ("1:5", "QID 2", 0x718808800000, 235937): "0x00021500 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 "
    "0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x679dfb00 0x00007108",
    ("1:5", "QID 2", 0x718808800000, 235938): "0x00020100 0x00000000 0x710bb080 0x00007106 0x00000001 0x00000000 "
    "0xffffffff 0x7fffffff 0x00000002 0x00000000 0x00000000 0x00000000 0x00000000 0x00000000 0x1b7ce100 0x00007188",
}

# rocgdb stand-in for the decoder: x/16xw from FAKE_WORDS (address -> 16 words), x/2gx a signal of kind 0, value 1
DECODER_ROCGDB = """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
exs = [args[i + 1] for i, a in enumerate(args) if a == "-ex"]
words = {int(k): v for k, v in json.load(open(os.environ["FAKE_WORDS"])).items()}
with open(os.environ["FAKE_CALLS"], "a") as log:
    log.write("rocgdb " + " ".join(args) + "\\n")
for e in exs:
    at = int(e.split()[1], 16)
    if e.startswith("x/16xw "):
        w = words[at]
        for line in range(4):
            print(f"{at + 16 * line:#x}:\\t" + "\\t".join(f"{x:#010x}" for x in w[4 * line:4 * line + 4]))
    elif e.startswith("x/2gx "):
        print(f"{at:#x}:\\t0x0000000000000000\\t0x0000000000000001")
"""


class PacketDecoder(unittest.TestCase):
    def test_amd_barrier_value_packets_are_decoded_and_their_signals_read(self):
        script = re.search(r"<<'PY' \|\| true\n(.*?)\nPY\n", SERVER_JOB.read_text(), re.S).group(1)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            rows, words = [], {}
            queues: dict[tuple, list[int]] = {}
            for (name, qid, base, index), text in BARRIER_VALUE_PACKETS.items():
                queues.setdefault((name, qid, base), []).append(index)
                words[base + (index % (1048576 // 64)) * 64] = [int(x, 16) for x in text.split()]
            for (name, qid, base), indices in queues.items():
                rows.append(f"  3    AMDGPU Queue {name} ({qid}) HSA          {min(indices)} {max(indices) + 1} "
                            f"1048576  {base:#018x} ")
            (d / "rocgdb-265261.txt").write_text("\n".join(rows) + "\n")
            (d / "words.json").write_text(json.dumps({str(k): v for k, v in words.items()}))
            _exe(d / "bin" / "rocgdb", DECODER_ROCGDB)
            env = {**os.environ, "PATH": f"{d / 'bin'}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
                   "FAKE_WORDS": str(d / "words.json"), "FAKE_CALLS": str(d / "calls.log")}
            out = subprocess.run([sys.executable, "-", "265261", str(d / "rocgdb-265261.txt")], input=script,
                                 env=env, text=True, capture_output=True, timeout=60, check=True).stdout
            calls = (d / "calls.log").read_text().splitlines()
        lines = out.splitlines()
        self.assertEqual(lines[:3], [
            "queue 1:3 packet 3059998: AMD_BARRIER_VALUE barrier=1 signal 0x7106710bb580 value 1 "
            "mask 0x7fffffffffffffff condition LT completion 0x7106710b1f80",
            "queue 1:5 packet 235937: AMD_BARRIER_VALUE barrier=1 signal 0x0 value 0 mask 0x0 condition EQ "
            "completion 0x7108679dfb00",
            "queue 1:5 packet 235938: AMD_BARRIER_VALUE barrier=1 signal 0x7106710bb080 value 1 "
            "mask 0x7fffffffffffffff condition LT completion 0x71881b7ce100",
        ])
        # the second pass reads each waited signal once (a null signal is no wait)
        self.assertEqual(lines[3], "signals (kind, value):")
        self.assertIn("0x7106710bb580:\t0x0000000000000000\t0x0000000000000001", lines)
        self.assertIn("0x7106710bb080:\t0x0000000000000000\t0x0000000000000001", lines)
        self.assertEqual(re.findall(r"x/2gx (0x[0-9a-f]+)", calls[-1]), ["0x7106710bb580", "0x7106710bb080"])


if __name__ == "__main__":
    unittest.main()
