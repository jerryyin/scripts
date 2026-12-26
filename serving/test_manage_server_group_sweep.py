"""GROUP_SWEEP_RULE: a server's stop leaves no live process of its group. dsv41-mi355-dep8-catch-up-vllm r2-trace: after
a vLLM job's stop (run.json status ok, stop process_group_empty false) 16 processes stayed in the server's group, eight
`cpuinfo.py --json` probes reparented to PID 1, each with a multiprocessing forkserver child, for 3.4 h. No GPU: a
stand-in server whose leader exits on SIGINT and that left detached members in its group (forked by a subshell that
exits, so their parent is the reaper, not the leader), each with a child of its own; one member quits on SIGTERM, the
other ignores SIGINT and SIGTERM. The stop records every survivor (pid, ppid, state, command line), sends the group
SIGTERM, GROUP_SWEEP_GRACE_SECONDS later SIGKILL, and nothing of the group is left alive; a group whose recorded
leader PID is another live process is not ours and is not signalled. run's stop puts the sweep in run.json's stop
record and ends with the group empty and exit 0."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")

# a detached member: ignores SIGINT (as a forkserver does), starts a child that ignores it too, writes its pid;
# KIND hung ignores SIGTERM as well
MEMBER = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    kind, out = sys.argv[1], sys.argv[2]
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if kind == "hung":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
                              "time.sleep(600)  # forkserver-standin"])
    with open(os.path.join(out, f"member-{kind}.pid"), "w") as f:
        f.write(f"{os.getpid()} {child.pid}")
    time.sleep(600)
    """
)
# the leader: two detached members (each in a subshell that exits), then the server itself until SIGINT;
# SERVE=1 answers /health with 200 on PORT (run's readiness URL)
SERVER = """#!/usr/bin/env bash
: "${GPU_IDS:-}"
here=$(dirname "$0")
( python3 "$here/member.py" term "$here" cpuinfo-standin --json & )
( python3 "$here/member.py" hung "$here" cpuinfo-standin --json & )
if [ "${SERVE:-0}" = 1 ]; then
  exec python3 -c 'import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()' "$PORT"
fi
exec python3 -c 'import time; time.sleep(600)'
"""


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_group_sweep", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def kill_group(group: int) -> None:
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass


def write_server(tmp: Path) -> Path:
    (tmp / "member.py").write_text(MEMBER)
    command = tmp / "server.sh"
    command.write_text(SERVER)
    command.chmod(0o755)
    return command


def member_pids(tmp: Path) -> list[int]:
    pids = []
    for kind in ("term", "hung"):
        pids += [int(p) for p in (tmp / f"member-{kind}.pid").read_text().split()]
    return sorted(pids)


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class GroupSweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()
        cls.m.GROUP_SWEEP_GRACE_SECONDS = 2.0

    def start(self, tmp: Path) -> tuple[subprocess.Popen, dict, list[int]]:
        leader = subprocess.Popen(["bash", str(write_server(tmp))], start_new_session=True)
        self.addCleanup(kill_group, leader.pid)
        deadline = time.monotonic() + 20
        while len(self.m._live_members(leader.pid)) < 5 or not all(
                (tmp / f"member-{k}.pid").is_file() for k in ("term", "hung")):
            self.assertLess(time.monotonic(), deadline, self.m.group_members(leader.pid))
            time.sleep(0.1)
        time.sleep(0.3)  # the members' handlers are installed before their pid files
        state = {"pid": leader.pid, "process_group": leader.pid, "status": "running",
                 "process_start_ticks": self.m.process_start_ticks(leader.pid)}
        return leader, state, member_pids(tmp)

    def test_the_group_stop_alone_leaves_the_detached_members(self) -> None:
        """The defect: the leader exits at SIGINT and the stop returns; its detached members live on."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            leader, state, members = self.start(tmp)
            self.m.terminate_process_group(state, 5.0)
            leader.wait(timeout=10)
            time.sleep(1.0)
            self.assertEqual([p["pid"] for p in self.m._live_members(leader.pid)], members)

    def test_the_stop_sweeps_the_group_and_records_the_survivors(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            leader, state, members = self.start(tmp)
            state_file = tmp / "server.json"
            state_file.write_text(json.dumps(state), encoding="utf-8")
            started = time.monotonic()
            result = self.m.stop_server(argparse.Namespace(
                command="stop", state_file=state_file, grace_seconds=1.0, reason="test", execute=True,
                vram_release_seconds=0))
            self.assertEqual(result["status"], "stopped")
            sweep = result["group_sweep"]
            self.assertIn("group sweep", sweep["rule"])
            self.assertEqual(sweep["process_group"], leader.pid)
            survivors = [p for p in sweep["survivors"] if p["state"] != "Z"]
            self.assertEqual([p["pid"] for p in survivors], members)
            for survivor in survivors:
                self.assertTrue("cpuinfo-standin --json" in survivor["cmdline"]
                                or "forkserver-standin" in survivor["cmdline"], survivor)
                self.assertNotEqual(survivor["ppid"], leader.pid)  # detached: the leader is not their parent
            self.assertEqual([s["signal"] for s in sweep["signals"]], ["TERM", "KILL"])  # the hung member needs KILL
            self.assertGreaterEqual(sweep["signals"][1]["after_seconds"], 2.0)
            self.assertEqual(sweep["grace_seconds"], 2.0)
            self.assertEqual(sweep["waited_seconds"], 10.0)  # max(10 s, the stop's grace) first
            self.assertFalse(sweep["live_left"])
            self.assertEqual([p for p in sweep["left"] if p["state"] != "Z"], [])
            self.assertEqual(self.m._live_members(leader.pid), [])
            self.assertGreaterEqual(time.monotonic() - started, 12.0)
            self.assertEqual(json.loads(state_file.read_text())["status"], "stopped")

    def test_a_group_whose_leader_pid_is_another_process_is_not_signalled(self) -> None:
        """The recorded leader PID is a live process with other start ticks: neither it nor its group is ours."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
            self.addCleanup(kill_group, other.pid)
            state = {"pid": other.pid, "process_group": other.pid, "status": "running",
                     "process_start_ticks": self.m.process_start_ticks(other.pid) + 1}
            state_file = tmp / "server.json"
            state_file.write_text(json.dumps(state), encoding="utf-8")
            result = self.m.stop_server(argparse.Namespace(
                command="stop", state_file=state_file, grace_seconds=1.0, reason="test", execute=True,
                vram_release_seconds=0))
            self.assertNotIn("group_sweep", result)
            self.assertIsNone(other.poll())

    def test_run_ends_with_the_group_empty_and_the_sweep_in_its_stop_record(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            for path in (topology, processes, proc):
                path.mkdir()
            for ordinal in range(8):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            stubs = tmp / "bin"
            stubs.mkdir()
            for stub in ("amd-smi", "rocm-smi"):
                (stubs / stub).write_text("#!/usr/bin/env bash\necho '[]'\n")
                (stubs / stub).chmod(0o755)
            command = write_server(tmp)
            port = free_port()
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp),
                   "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}", "SERVE": "1", "PORT": str(port)}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--command-file", str(command),
                 "--state-file", str(tmp / "server.json"), "--stdout-log", str(tmp / "o.log"),
                 "--stderr-log", str(tmp / "e.log"), "--health-url", f"http://127.0.0.1:{port}/health",
                 "--timeout-seconds", "60", "--poll-seconds", "0.1", "--gpu-topology-root", str(topology),
                 "--gpu-process-root", str(processes), "--proc-root", str(proc), "--gpu-count", "8",
                 "--gpu-ids", "6", "7", "--gpu-poll-seconds", "0.1", "--gpu-timeout-seconds", "2",
                 "--host-memory-need-bytes", "0", "--run-dir", str(tmp / "run"), "--stop-grace-seconds", "1",
                 "--client-command", "true", "--execute"],
                env=env, text=True, capture_output=True, timeout=300)
            group = json.loads((tmp / "server.json").read_text())["process_group"]
            self.addCleanup(kill_group, group)
            run = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(done.returncode, 0, done.stderr[-3000:] + json.dumps(run.get("stop"))[-3000:])
            self.assertEqual(run["status"], "ok")
            stop = run["stop"]
            self.assertTrue(stop["process_group_empty"], stop)
            sweep = stop["result"]["group_sweep"]
            survivors = [p for p in sweep["survivors"] if p["state"] != "Z"]
            self.assertEqual([p["pid"] for p in survivors], member_pids(tmp))
            self.assertTrue(all(p["cmdline"] for p in survivors))
            self.assertEqual([s["signal"] for s in sweep["signals"]], ["TERM", "KILL"])
            self.assertNotIn("group_sweep", stop)  # run's own check found the group empty


if __name__ == "__main__":
    unittest.main()
