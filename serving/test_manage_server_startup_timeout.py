"""STARTUP_TIMEOUT_RULE: a server that never answers its readiness URL ends run as status startup-timeout with error
"server health check timed out: URL" in run.json, also when the stop after the deadline fails: that failure is
recorded beside the timeout (run.json startup_stop, server.json startup_stop_error), not in its place, as r7-trace's
traced start read "RuntimeError: server process group ... did not stop" while rocprofv3 finalized. No GPU: a stand-in
server (a bash leader and one member, both ignoring SIGINT and SIGTERM) on a stand-in GPU sysfs; for the group that
outlives the stop, run's parent is a child subreaper that does not reap, so the member's zombie keeps the group alive
after SIGKILL, as a rank stuck in the driver does. The member is orphaned at its start (forked by a subshell that
exits), so the subreaper is its parent from then on: a member the leader forked and waited for could be reaped by the
leader itself in the SIGKILL race (the leader's wait4 reaps a child that dies first, before its own SIGKILL ends it),
which left no zombie and made the second stop succeed (r3-promote4: 1 failed under `taskset -c 125`). run_never_ready() runs one such start with any manage_server.py
(a base tree's, to read its run.json before the rule)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")

# PR_SET_CHILD_SUBREAPER (36): the orphaned members of the server group become this process's children, and stay
# zombies (members of the group) until it exits; its own child is waited for by PID only.
HOLDER = textwrap.dedent(
    """
    import ctypes, subprocess, sys
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        sys.exit(97)
    sys.exit(subprocess.call(sys.argv[1:]))
    """
)
# manage_server.py run with the readiness-timeout stop's SIGINT grace at 1 s (a tree before STARTUP_TIMEOUT_RULE has
# no such setting and keeps its 30 s)
RUNNER = textwrap.dedent(
    """
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("manage_server", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.STARTUP_STOP_GRACE_SECONDS = 1.0
    sys.argv = sys.argv[1:]
    module.main()
    """
)
SERVER = """#!/usr/bin/env bash
: "${GPU_IDS:?}"
trap '' INT TERM
( python3 -c 'import time; time.sleep(600)' & )
python3 -c 'import time; time.sleep(600)'
"""
QUICK_SERVER = """#!/usr/bin/env bash
: "${GPU_IDS:?}"
exec python3 -c 'import time; time.sleep(600)'
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_never_ready(port: Path, tmp: Path, outlives: bool = True) -> tuple[subprocess.CompletedProcess, dict, dict]:
    """manage_server.py (port) run of a stand-in server never ready in 2 s, whose group outlives the stop when
    outlives (else it exits at the first SIGINT); returns the process, run.json and server.json."""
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
    for name in ("amd-smi", "rocm-smi"):
        (stubs / name).write_text("#!/usr/bin/env bash\nexit 1\n")
        (stubs / name).chmod(0o755)
    command = tmp / "server.sh"
    command.write_text(SERVER if outlives else QUICK_SERVER)
    (tmp / "holder.py").write_text(HOLDER)
    (tmp / "runner.py").write_text(RUNNER)
    url = f"http://127.0.0.1:{free_port()}/health"
    argv = [sys.executable, str(tmp / "runner.py"), str(port), "run", "--command-file", str(command),
            "--state-file", str(tmp / "server.json"), "--stdout-log", str(tmp / "server.stdout.log"),
            "--stderr-log", str(tmp / "server.stderr.log"), "--health-url", url, "--timeout-seconds", "2",
            "--poll-seconds", "0.2", "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes),
            "--proc-root", str(proc), "--gpu-count", "8", "--gpu-ids", "6", "7", "--gpu-poll-seconds", "0.1",
            "--gpu-timeout-seconds", "2", "--run-dir", str(tmp / "run"), "--stop-grace-seconds", "1", "--execute"]
    env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1",
           "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}"}
    done = subprocess.run([sys.executable, str(tmp / "holder.py"), *argv], env=env, text=True, capture_output=True,
                          timeout=600)
    run = json.loads((tmp / "run" / "run.json").read_text())
    server = json.loads((tmp / "server.json").read_text())
    return done, run, server


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class StartupTimeoutTest(unittest.TestCase):
    def test_a_stop_that_fails_is_recorded_beside_the_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done, run, server = run_never_ready(PORT, Path(name))
            self.assertNotEqual(done.returncode, 97, "PR_SET_CHILD_SUBREAPER refused")
            self.assertEqual(done.returncode, 1, done.stderr[-3000:])
            group = server["process_group"]
            self.assertEqual(run["status"], "startup-timeout")
            self.assertTrue(run["error"].startswith("server health check timed out: http://127.0.0.1:"), run["error"])
            self.assertEqual(run["startup_stop"]["error"], f"RuntimeError: server process group {group} did not stop")
            self.assertEqual(run["startup_stop"]["grace_seconds"], 1.0)
            self.assertIn("readiness timeout", run["startup_stop"]["rule"])
            # run's own stop tried the group again and says it still lives
            self.assertIn("did not stop", run["stop"].get("error", ""), run["stop"])
            self.assertEqual(run["stop"]["reason"], "run startup-timeout")
            self.assertFalse(run["stop"]["process_group_empty"])
            self.assertEqual(server["status"], "startup-timeout")
            self.assertEqual(server["startup_stop_error"], run["startup_stop"]["error"])

    def test_a_stop_that_succeeds_leaves_the_timeout_alone(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done, run, server = run_never_ready(PORT, Path(name), outlives=False)
            self.assertEqual(done.returncode, 1, done.stderr[-3000:])
            self.assertEqual(run["status"], "startup-timeout")
            self.assertTrue(run["error"].startswith("server health check timed out: "), run["error"])
            self.assertIsNone(run["startup_stop"]["error"])
            self.assertEqual(run["stop"]["skipped"], "server state startup-timeout")
            self.assertTrue(run["stop"]["process_group_empty"])
            self.assertEqual(server["status"], "startup-timeout")
            self.assertNotIn("startup_stop_error", server)


if __name__ == "__main__":
    unittest.main()
