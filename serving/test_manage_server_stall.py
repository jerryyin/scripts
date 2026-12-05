"""run --stall-seconds: a client during which no server log grew for that long is stopped as server-stalled
(a server spinning on the GPU passes the lease's idle check and would otherwise hold the GPUs to the job's
deadline); a server whose log keeps growing is left alone. No GPU, no server: the client is a shell command."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_stall", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class StallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()
        cls.m.SERVER_POLL_SECONDS = 0.1

    def test_a_silent_server_log_stops_the_client_as_server_stalled(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            log = tmp / "server.stderr.log"
            log.write_text("Prefill batch. #new-token: 16384\n")
            started = time.monotonic()
            record = self.m._run_client("sleep 60", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, ([log], 1.0))
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(record["stopped"], "server-stalled")
            self.assertIn("server_stalled_at", record)
            self.assertEqual(record["server_stall"]["logs"], [str(log)])
            self.assertGreaterEqual(record["server_stall"]["silent_seconds"], 1.0)

    def test_a_growing_server_log_lets_the_client_finish(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            log = tmp / "server.stderr.log"
            log.write_text("")
            done = threading.Event()

            def write() -> None:
                while not done.is_set():
                    with log.open("a") as out:
                        out.write("Decode batch.\n")
                    time.sleep(0.2)

            writer = threading.Thread(target=write)
            writer.start()
            try:
                record = self.m._run_client("sleep 3", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, ([log], 1.0))
            finally:
                done.set()
                writer.join()
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)

    def test_without_stall_seconds_a_silent_log_is_not_watched(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            record = self.m._run_client("sleep 2", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, None)
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)


if __name__ == "__main__":
    unittest.main()
