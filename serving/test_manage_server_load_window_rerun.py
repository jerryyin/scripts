"""LOAD_WINDOW_EARLIER_RUN_RULE: a run into a run directory that holds an earlier run's load windows sets them aside
first (load-window.run-<UTC>, load-window.run-<UTC>.attempt-N), so the new run's load-window holds no earlier
abort.json and its attempts' set-aside renames do not meet the earlier run's.

In campaign dsv41-mi355-dep8-feature-ablation's r1-lease-b, gR3 run 2 reused run 1's run directory: its load-window
held run 2's admissible verdict beside run 1's attempt-3 abort.json, and run 1's attempt-3 samples were overwritten.
No GPU, no server: start_server is replaced by one that fails before the spawn."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import tempfile
import unittest
import unittest.mock
from pathlib import Path

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_load_window_rerun", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class LoadWindowRerunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name) / "gR3"
        self.run_dir.mkdir()
        self.args = argparse.Namespace(run_dir=self.run_dir, load_window=True, state_file=self.run_dir / "server.json",
                                       stdout_log=None, stderr_log=None)

    def earlier_run(self) -> None:
        """Run 1's load windows: its kept attempt 3 aborted (load-window) and attempt 1 set aside."""
        kept = self.run_dir / "load-window"
        kept.mkdir()
        (kept / "abort.json").write_text(json.dumps({"pid": 1349942, "gpu": 0}) + "\n")
        (kept / "samples.jsonl").write_text('{"t": 1}\n')
        (kept / "verdict.json").write_text('{"admissible": false}\n')
        (self.run_dir / "load-window.attempt-1").mkdir()
        (self.run_dir / "load-window.attempt-1" / "abort.json").write_text('{"pid": 1245698}\n')

    def start(self) -> dict:
        """_start_with_retries with a start that fails before the spawn (no load window opened): the summary."""
        summary: dict = {}
        with unittest.mock.patch.object(self.m, "start_server", side_effect=RuntimeError("no server")):
            with self.assertRaises(RuntimeError):
                self.m._start_with_retries(self.args, summary, {"enabled": True})
        return summary

    def test_an_earlier_run_load_windows_are_set_aside_before_the_first_start(self) -> None:
        self.earlier_run()
        summary = self.start()
        self.assertFalse((self.run_dir / "load-window").exists())
        self.assertFalse((self.run_dir / "load-window.attempt-1").exists())
        moved = summary["load_window_earlier_run"]["moved"]
        self.assertEqual(summary["load_window_earlier_run"]["rule"], self.m.LOAD_WINDOW_EARLIER_RUN_RULE)
        self.assertEqual(sorted(moved), [str(self.run_dir / "load-window"), str(self.run_dir / "load-window.attempt-1")])
        kept = Path(moved[str(self.run_dir / "load-window")])
        self.assertRegex(kept.name, r"^load-window\.run-\d{8}T\d{6}Z$")
        self.assertEqual(Path(moved[str(self.run_dir / "load-window.attempt-1")]).name, kept.name + ".attempt-1")
        # the earlier run's abort record and samples are kept, beside the new run's directory
        self.assertEqual(json.loads((kept / "abort.json").read_text())["pid"], 1349942)
        self.assertEqual((kept / "samples.jsonl").read_text(), '{"t": 1}\n')

    def test_the_new_run_attempts_set_aside_without_meeting_the_earlier_run(self) -> None:
        self.earlier_run()
        self.start()
        (self.run_dir / "load-window").mkdir()  # the new run's first attempt, retried
        (self.run_dir / "load-window" / "verdict.json").write_text('{"admissible": false}\n')
        moved = self.m._set_aside_attempt(self.args, 1)
        self.assertEqual(moved, {str(self.run_dir / "load-window"): str(self.run_dir / "load-window.attempt-1")})
        # a third run sets aside the second's windows under a name of their own
        summary = self.start()
        names = sorted(Path(path).name for path in summary["load_window_earlier_run"]["moved"].values())
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r"^load-window\.run-\d{8}T\d{6}Z(-\d+)?\.attempt-1$")
        runs = sorted(path.name for path in self.run_dir.iterdir())
        self.assertEqual(len(runs), 3, runs)
        self.assertEqual(len({re.sub(r"\.attempt-1$", "", name) for name in runs}), 2, runs)

    def test_an_earlier_runs_server_logs_and_their_attempts_are_set_aside(self) -> None:
        """r3-place's drift-l: a resumed start appended to the earlier start's server.stderr.log, and check_start.py
        read both starts' KV pools from it."""
        self.args.stdout_log = self.run_dir / "server.stdout.log"
        self.args.stderr_log = self.run_dir / "server.stderr.log"
        self.args.stderr_log.write_text("Cache profile: parents=38334\n")
        (self.run_dir / "server.stderr.log.attempt-1").write_text("an earlier run's first attempt\n")
        summary = self.start()
        self.assertFalse(self.args.stderr_log.exists())
        moved = summary["server_logs_earlier_run"]["moved"]
        self.assertEqual(summary["server_logs_earlier_run"]["rule"], self.m.SERVER_LOGS_EARLIER_RUN_RULE)
        kept = Path(moved[str(self.args.stderr_log)])
        self.assertRegex(kept.name, r"^server\.stderr\.log\.run-\d{8}T\d{6}Z$")
        self.assertEqual(kept.read_text(), "Cache profile: parents=38334\n")
        self.assertEqual(Path(moved[str(self.run_dir / "server.stderr.log.attempt-1")]).name, kept.name + ".attempt-1")
        self.assertNotIn(str(self.args.stdout_log), moved)  # absent, so nothing to move
        # the new run's own attempt then sets aside without meeting the earlier run's names
        self.args.stderr_log.write_text("the new run's first attempt\n")
        self.assertEqual(self.m._set_aside_attempt(self.args, 1)[str(self.args.stderr_log)],
                         str(self.run_dir / "server.stderr.log.attempt-1"))

    def test_a_retried_traced_start_sets_its_trace_directory_aside(self) -> None:
        """r19-trace and r21-trace of run 20261230T144710Z-f9355b889c: an aborted traced load kept PROF_TRACE_OUT in
        place, and the retry's prof.sh refused it ("already exists; archive it before the next capture")."""
        trace = self.run_dir.parent / "ktrace"
        trace.mkdir()
        (trace / "before.json").write_text("[]\n")
        self.args.server_env = [f"PROF_TRACE_OUT={trace}", "TS_BIN=/toolkit/profiling/prof.sh"]
        moved = self.m._set_aside_attempt(self.args, 1)
        self.assertEqual(moved, {str(trace): str(trace.parent / "ktrace.attempt-1")})
        self.assertFalse(trace.exists())
        self.assertEqual((trace.parent / "ktrace.attempt-1" / "before.json").read_text(), "[]\n")
        # An untraced server, or a trace directory not made yet, moves nothing of it.
        self.args.server_env = []
        self.assertEqual(self.m._set_aside_attempt(self.args, 2), {})

    def test_a_first_run_records_nothing(self) -> None:
        summary = self.start()
        self.assertNotIn("load_window_earlier_run", summary)
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_without_load_window_nothing_is_moved(self) -> None:
        self.earlier_run()
        self.args.load_window = False
        summary = self.start()
        self.assertNotIn("load_window_earlier_run", summary)
        self.assertTrue((self.run_dir / "load-window" / "abort.json").is_file())


if __name__ == "__main__":
    unittest.main()
