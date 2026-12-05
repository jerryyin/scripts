"""run's lease grace (LEASE_GRACE_RULE): under gpu-lease (GPU_LEASE_GRACE_FILE) a client with a deadline or a stall
watchdog touches the grace file while it runs, so a client that post-processes with the server idle (AIPerf's export and
InferenceX's aggregate after a full C=1024 profile) is not stopped by the lease's idle watchdog; a client with neither
bound, or a job not under the lease, touches nothing. No GPU, no server: the client is a shell command."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_lease_grace", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ENV = {"PATH": "/usr/bin:/bin"}


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class LeaseGraceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()
        cls.m.SERVER_POLL_SECONDS = 0.1
        cls.m.LEASE_GRACE_REFRESH_SECONDS = 0.5

    def test_a_post_processing_client_keeps_the_lease_alive_until_it_exits(self) -> None:
        # The client's server is idle (no log growth) while it post-processes for 3 s; the grace file is touched
        # all along, the last time within one refresh of the client's exit.
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            grace = tmp / "grace"
            grace.write_text("")
            os.utime(grace, (0, 0))
            log = tmp / "server.stderr.log"
            log.write_text("idle\n")
            with mock.patch.dict(os.environ, {"GPU_LEASE_GRACE_FILE": str(grace)}):
                record = self.m._run_client("sleep 3", 0, tmp, ENV, time.time() + 60, None, ([log], 600.0))
            ended = time.time()
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)
            lease = record["lease_grace"]
            self.assertEqual(lease["file"], str(grace))
            self.assertTrue(lease["refreshing"])
            self.assertGreaterEqual(lease["refreshes"], 4)
            self.assertLess(ended - grace.stat().st_mtime, 1.5)

    def test_the_deadline_alone_bounds_the_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            grace = tmp / "grace"
            with mock.patch.dict(os.environ, {"GPU_LEASE_GRACE_FILE": str(grace)}):
                record = self.m._run_client("sleep 60", 0, tmp, ENV, time.time() + 2, None, None)
            self.assertEqual(record["stopped"], "deadline")
            self.assertTrue(grace.is_file())
            self.assertGreaterEqual(record["lease_grace"]["refreshes"], 2)
            self.assertLessEqual(grace.stat().st_mtime, self.m._deadline_seconds(record["finished_at"]) + 0.5)

    def test_a_client_without_deadline_or_stall_watchdog_is_left_to_the_idle_watchdog(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            grace = tmp / "grace"
            with mock.patch.dict(os.environ, {"GPU_LEASE_GRACE_FILE": str(grace)}):
                record = self.m._run_client("sleep 1", 0, tmp, ENV, None, None, None)
            self.assertEqual(record["rc"], 0)
            self.assertFalse(grace.exists())
            self.assertFalse(record["lease_grace"]["refreshing"])
            self.assertEqual(record["lease_grace"]["refreshes"], 0)
            self.assertIn("idle watchdog", record["lease_grace"]["reason"])

    def test_not_under_the_lease_nothing_is_touched_or_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            environ = {k: v for k, v in os.environ.items() if k != "GPU_LEASE_GRACE_FILE"}
            with mock.patch.dict(os.environ, environ, clear=True):
                record = self.m._run_client("sleep 1", 0, tmp, ENV, time.time() + 60, None, None)
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("lease_grace", record)
            self.assertEqual(sorted(p.name for p in tmp.iterdir()), ["client-0.stderr.log", "client-0.stdout.log"])

    def test_a_grace_file_that_cannot_be_touched_is_recorded_not_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            grace = tmp / "missing-dir" / "grace"
            with mock.patch.dict(os.environ, {"GPU_LEASE_GRACE_FILE": str(grace)}):
                record = self.m._run_client("sleep 1", 0, tmp, ENV, time.time() + 60, None, None)
            self.assertEqual(record["rc"], 0)
            self.assertEqual(record["lease_grace"]["refreshes"], 0)
            self.assertIn("FileNotFoundError", record["lease_grace"]["error"])


if __name__ == "__main__":
    unittest.main()
