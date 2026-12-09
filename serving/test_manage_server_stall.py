"""run --stall-seconds: a client during which no server log grew for that long is stopped as server-stalled
(a server spinning on the GPU passes the lease's idle check and would otherwise hold the GPUs to the job's
deadline); a server whose log keeps growing is left alone, unless only TokenSpeed's memory watchdog lines grow it.
After a device-fault line (a HIP error) the log's silence stops the client after STALL_FAULT_SECONDS, not the stall's
whole window; a fault the server survives stops nothing.
No GPU, no server: the client is a shell command."""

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

    def test_memory_watchdog_lines_alone_do_not_hold_off_the_stall(self) -> None:
        """r16-hour1: a hung TokenSpeed whose memory watchdog thread kept writing status lines was never stopped."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            log = tmp / "server.stderr.log"
            log.write_text("Decode batch.\n")
            done = threading.Event()

            def write() -> None:
                while not done.is_set():
                    with log.open("a") as out:
                        out.write("[ts] [2026-12-08 22:47:21,000  ATTN DP RANK 7] - INFO - MemoryWatchdog: status "
                                  "t=1796770041.0 rank=7 free=0\n")
                    time.sleep(0.2)

            writer = threading.Thread(target=write)
            writer.start()
            try:
                started = time.monotonic()
                record = self.m._run_client("sleep 60", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, ([log], 1.0))
            finally:
                done.set()
                writer.join()
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(record["stopped"], "server-stalled")
            self.assertEqual(record["server_stall"]["ignored_lines"], "MemoryWatchdog:")

    def test_a_fault_line_then_silence_stops_the_client_before_the_stall(self) -> None:
        """r16-hour1: a hipBLASLt out of memory on one rank, then no batch line, only the watchdog's lines."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            log = tmp / "server.stderr.log"
            log.write_text("Decode batch.\n")
            self.m.STALL_FAULT_SECONDS = 0.5
            done = threading.Event()

            def write() -> None:
                time.sleep(0.3)
                with log.open("a") as out:
                    out.write("[ts] Hip error: 'out of memory'(2) at /opt/rocm/hipblaslt/library/src/amd_detail/"
                              "hipblaslt.cpp:414\n")
                while not done.is_set():
                    with log.open("a") as out:
                        out.write("INFO - MemoryWatchdog: status t=1 rank=7 free=0\n")
                    time.sleep(0.2)

            writer = threading.Thread(target=write)
            writer.start()
            try:
                started = time.monotonic()
                record = self.m._run_client("sleep 60", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, ([log], 600.0))
            finally:
                done.set()
                writer.join()
                self.m.STALL_FAULT_SECONDS = 45.0
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(record["stopped"], "server-stalled")
            stall = record["server_stall"]
            self.assertEqual(stall["stall_seconds"], 600.0)
            self.assertEqual(stall["fault_seconds"], 0.5)
            self.assertIn("Hip error: 'out of memory'(2)", stall["fault_line"])

    def test_a_fault_the_server_survives_stops_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            log = tmp / "server.stderr.log"
            log.write_text("")
            self.m.STALL_FAULT_SECONDS = 0.5
            done = threading.Event()

            def write() -> None:
                with log.open("a") as out:
                    out.write("[ts] Hip error: 'out of memory'(2) at hipblaslt.cpp:414\n")
                while not done.is_set():
                    with log.open("a") as out:
                        out.write("Decode batch.\n")
                    time.sleep(0.2)

            writer = threading.Thread(target=write)
            writer.start()
            try:
                record = self.m._run_client("sleep 2", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, ([log], 600.0))
            finally:
                done.set()
                writer.join()
                self.m.STALL_FAULT_SECONDS = 45.0
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)

    def test_log_progress_counts_whole_lines_other_than_the_watchdog(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            log = Path(name) / "server.stderr.log"
            other = Path(name) / "server.stdout.log"  # created only later
            log.write_bytes(b"before the watch, never read\n")
            progress = self.m._LogProgress([log, other])
            self.assertFalse(progress.grew())
            with log.open("ab") as out:
                out.write(b"INFO - MemoryWatchdog: dump t=1 rank=0\nINFO - MemoryWatchdog: status t=2\n\n")
            self.assertFalse(progress.grew())
            with log.open("ab") as out:
                out.write(b"[ts] INFO ts_control::batch_log: Decode batch. #dp-rank: 7")
            self.assertFalse(progress.grew())  # not a whole line yet
            with log.open("ab") as out:
                out.write(b", #running-req: 12\n")
            self.assertTrue(progress.grew())
            with log.open("ab") as out:
                out.write(b"Loading weights 40%\r")  # a progress bar's update is growth
            self.assertTrue(progress.grew())
            other.write_text("")
            self.assertTrue(progress.grew())  # created
            self.assertFalse(progress.grew())
            log.write_text("")
            self.assertTrue(progress.grew())  # truncated
            with log.open("ab") as out:
                out.write(b"MemoryWatchdog: status t=3\n")
            self.assertFalse(progress.grew())
            other.unlink()
            self.assertTrue(progress.grew())  # gone
            self.assertFalse(progress.grew())

    def test_without_stall_seconds_a_silent_log_is_not_watched(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            record = self.m._run_client("sleep 2", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, None)
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)


if __name__ == "__main__":
    unittest.main()
