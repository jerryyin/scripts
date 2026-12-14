"""TRACED_STOP_RULE: a traced server's stop stops its ranks first and waits for each to finalize (write its
rocprofv3 kernel trace) before the group stop, so the launcher's own kill of slow ranks (TokenSpeed SIGKILLs the
schedulers still running 30 s after a group SIGINT, r6-trace's DP 7) takes no trace. No GPU, no rocprofv3: a stand-in
launcher (its own process group, SIGTERM to its ranks on SIGINT and SIGKILL GRACE s later, as TokenSpeed's) and
stand-in ranks named tokenspeed::scheduler_* that write <pid>_kernel_trace.csv when they finalize."""

from __future__ import annotations

import argparse
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

PORT = Path(__file__).resolve().parent / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")

RANK = textwrap.dedent(
    """
    import os, signal, sys, time
    kind, out = sys.argv[1], sys.argv[2]
    stop = []
    def finalize():  # rocprofv3 writes the rank's kernel trace when the process finalizes
        with open(os.path.join(out, f"{os.getpid()}_kernel_trace.csv"), "w") as f:
            f.write("Kind,Agent_Id\\n")
        sys.exit(0)
    def on_int(signum, frame):
        stop.append(time.monotonic())
        if kind == "quick":
            finalize()
    def on_term(signum, frame):
        if kind == "term":
            finalize()
    signal.signal(signal.SIGINT, signal.SIG_IGN if kind in ("term", "hung") else on_int)
    signal.signal(signal.SIGTERM, signal.SIG_IGN if kind in ("slow", "hung") else on_term)
    while True:
        time.sleep(0.05)
        if kind == "slow" and stop and time.monotonic() - stop[0] > SLOW_S:
            finalize()
    """
)

LAUNCHER = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    out, grace = sys.argv[1], float(sys.argv[2])
    kinds = sys.argv[3:]
    ranks = [subprocess.Popen([f"tokenspeed::scheduler_tp0_ep{i}_dp{i}", os.path.join(out, "rank.py"), k, out],
                              executable=sys.executable) for i, k in enumerate(kinds)]
    with open(os.path.join(out, "ranks.txt"), "w") as f:
        f.write(" ".join(str(r.pid) for r in ranks))
    asked = []
    def on_stop(signum, frame):
        if not asked:
            asked.append(time.monotonic())
            for r in ranks:
                if r.poll() is None:
                    r.terminate()
    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)
    while any(r.poll() is None for r in ranks):
        if asked and time.monotonic() - asked[0] > grace:
            for r in ranks:  # the launcher's backstop: SIGKILL the schedulers still running
                if r.poll() is None:
                    r.kill()
            break
        time.sleep(0.05)
    """
)


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_traced_stop", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class TracedStopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()
        cls.m.TRACED_STOP_POLL_SECONDS = 0.1

    def start(self, out: Path, kinds: list[str], grace: float = 3.0, slow_s: float = 5.0):
        (out / "rank.py").write_text(RANK.replace("SLOW_S", repr(slow_s)), encoding="utf-8")
        (out / "launcher.py").write_text(LAUNCHER, encoding="utf-8")
        leader = subprocess.Popen(
            [sys.executable, str(out / "launcher.py"), str(out), str(grace), *kinds], start_new_session=True
        )
        self.addCleanup(self.kill_group, leader.pid)
        deadline = time.monotonic() + 10
        while not (out / "ranks.txt").is_file() or len(self.m.group_processes(leader.pid, "^tokenspeed::")) < len(kinds):
            self.assertLess(time.monotonic(), deadline, "the stand-in ranks did not start")
            time.sleep(0.05)
        time.sleep(0.5)  # the ranks' handlers are installed
        state = {"pid": leader.pid, "process_group": leader.pid,
                 "process_start_ticks": self.m.process_start_ticks(leader.pid)}
        pids = [int(p) for p in (out / "ranks.txt").read_text().split()]
        return leader, state, pids

    @staticmethod
    def kill_group(group: int) -> None:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def settings(self, out: Path, **overrides):
        base = {"trace_dir": str(out), "wait_seconds": 8.0, "straggler_seconds": 2.0, "straggler_signals": "TERM,INT",
                "straggler_interval": 1.0, "rank_pattern": r"^tokenspeed::scheduler"}
        return {**base, **overrides}

    def test_the_traced_stop_keeps_a_slow_ranks_trace_and_finalizes_a_straggler(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            leader, state, pids = self.start(out, ["quick", "slow", "term", "hung"])
            started = time.monotonic()
            record = self.m.terminate_process_group(state, 10.0, self.settings(out))
            leader.wait(timeout=10)
            self.assertFalse(self.m.process_group_exists(leader.pid))
            ranks = {r["pid"]: r for r in record["ranks"]}
            self.assertEqual(sorted(ranks), sorted(pids))
            quick, slow, term, hung = (ranks[p] for p in pids)
            self.assertTrue(quick["trace_written"] and quick["exited_after_seconds"] < 2)
            self.assertEqual([s["signal"] for s in quick["signals"]], ["INT"])
            # the slow rank (5 s) outlives the launcher's 3 s backstop: its ranks got SIGINT alone, so it is kept
            self.assertTrue(slow["trace_written"])
            self.assertGreaterEqual(slow["exited_after_seconds"], 4.5)
            self.assertEqual([s["signal"] for s in term["signals"]], ["INT", "TERM"])
            self.assertTrue(term["trace_written"])
            self.assertGreaterEqual(term["signals"][1]["after_seconds"], 2.0)
            self.assertEqual([s["signal"] for s in hung["signals"]], ["INT", "TERM", "INT"])
            self.assertIsNone(hung["exited_after_seconds"])
            self.assertFalse(hung["trace_written"])
            self.assertTrue(hung["trace_file"].endswith(f"{hung['pid']}_kernel_trace.csv"))
            self.assertFalse(record["all_exited"])
            self.assertFalse(record["all_written"])
            self.assertGreaterEqual(record["waited_seconds"], 8.0)
            self.assertEqual(record["straggler_signals"], ["TERM", "INT"])
            self.assertIn("traced stop", record["rule"])
            self.assertGreaterEqual(time.monotonic() - started, 8.0)

    def test_every_rank_finalizing_ends_the_wait_early(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            leader, state, pids = self.start(out, ["quick", "quick"])
            record = self.m.terminate_process_group(state, 10.0, self.settings(out, wait_seconds=60.0))
            leader.wait(timeout=10)
            self.assertTrue(record["all_exited"] and record["all_written"])
            self.assertLess(record["waited_seconds"], 5.0)
            self.assertEqual(len(list(out.glob("*_kernel_trace.csv"))), 2)

    def test_the_group_stop_alone_loses_the_slow_ranks_trace(self) -> None:
        """The defect the rule fixes: a group SIGINT reaches the launcher, which kills the slow rank."""
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            leader, state, pids = self.start(out, ["quick", "slow"])
            self.assertIsNone(self.m.terminate_process_group(state, 10.0, None))
            leader.wait(timeout=10)
            self.assertTrue((out / f"{pids[0]}_kernel_trace.csv").is_file())
            self.assertFalse((out / f"{pids[1]}_kernel_trace.csv").exists())

    def test_the_port_compiles_without_a_warning(self) -> None:
        """An invalid escape in the module (a SyntaxWarning) is printed into every emitted job's record."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(PORT.read_text(encoding="utf-8"), str(PORT), "exec")

    def test_the_default_pattern_finds_a_title_or_a_process_title_argument(self) -> None:
        pattern = self.m.TRACED_STOP_DEFAULTS["rank_pattern"]
        sleep = "import time; time.sleep(30)"
        spawn = ("import subprocess, sys, time\n"  # two more processes of its group, then a sleep
                 f"for t in ('--process-title tokenspeed::scheduler_tp0_ep1_dp1', 'xtokenspeed::scheduler'):\n"
                 f"    subprocess.Popen([{sys.executable!r}, '-c', {sleep!r}, *t.split()])\n"
                 "time.sleep(30)\n")
        first = subprocess.Popen(["tokenspeed::scheduler_tp0_ep0_dp0", "-c", spawn], executable=sys.executable,
                                 start_new_session=True)
        self.addCleanup(self.kill_group, first.pid)
        deadline = time.monotonic() + 10
        while len(self.m.group_processes(first.pid, ".")) < 3:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.05)
        found = self.m.group_processes(first.pid, pattern)
        self.assertEqual(len(found), 2, found)
        self.assertTrue(found[0]["cmdline"].startswith("tokenspeed::scheduler_tp0_ep0_dp0"))
        self.assertIn("--process-title tokenspeed::scheduler_tp0_ep1_dp1", found[1]["cmdline"])

    def test_settings_come_from_a_traced_runs_environment_only(self) -> None:
        run = argparse.Namespace(command="run", server_env=["TS_BIN=/x/profiling/prof.sh", "PROF_TRACE_OUT=/t/ktrace"])
        got = self.m.traced_stop_settings(run)
        self.assertEqual(got, {"trace_dir": "/t/ktrace", "wait_seconds": 120.0, "straggler_seconds": 60.0,
                               "straggler_signals": "TERM,INT", "straggler_interval": 10.0,
                               "rank_pattern": r"(^|\s)tokenspeed::scheduler"})
        untraced = argparse.Namespace(command="run", server_env=["TS_BIN=/usr/local/bin/ts", "PROF_TRACE_OUT=/t/k"])
        self.assertIsNone(self.m.traced_stop_settings(untraced))
        off = argparse.Namespace(command="run", trace_stop_wait_seconds=0.0,
                                 server_env=["TS_BIN=/x/prof.sh", "PROF_TRACE_OUT=/t/ktrace"])
        self.assertIsNone(self.m.traced_stop_settings(off))
        stop = argparse.Namespace(command="stop", trace_dir=Path("/t/k"), trace_straggler_signals="QUIT")
        self.assertEqual(self.m.traced_stop_settings(stop)["straggler_signals"], "QUIT")
        with self.assertRaisesRegex(ValueError, "no signal"):
            self.m.traced_stop_settings(argparse.Namespace(command="stop", trace_dir=Path("/t"),
                                                           trace_straggler_signals="TERM,NOPE"))
        self.assertIsNone(self.m._traced_stop_or_none(argparse.Namespace(
            command="stop", trace_dir=Path("/t"), trace_straggler_signals="NOPE")))
        # the command line: stop --trace-dir and the options parse, and the other commands still do
        parsed = self.m.parse_args(["stop", "--state-file", "/s.json", "--grace-seconds", "5", "--trace-dir", "/t",
                                    "--trace-straggler-signals", "QUIT", "--trace-stop-wait-seconds", "30"])
        self.assertEqual(self.m.traced_stop_settings(parsed)["straggler_signals"], "QUIT")
        self.assertEqual(self.m.traced_stop_settings(parsed)["wait_seconds"], 30.0)
        self.assertEqual(self.m.parse_args(["status", "--state-file", "/s.json"]).command, "status")

    def test_the_stop_command_records_the_traced_stop_in_its_result(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            leader, state, pids = self.start(out, ["quick"])
            state_file = out / "server.json"
            state_file.write_text(__import__("json").dumps({**state, "status": "running"}), encoding="utf-8")
            result = self.m.stop_server(argparse.Namespace(
                command="stop", state_file=state_file, grace_seconds=10.0, reason="test", execute=True,
                vram_release_seconds=0, trace_dir=out, trace_stop_wait_seconds=5.0))
            leader.wait(timeout=10)
            self.assertEqual(result["status"], "stopped")
            self.assertEqual([r["pid"] for r in result["traced_stop"]["ranks"]], pids)
            self.assertTrue(result["traced_stop"]["all_written"])


if __name__ == "__main__":
    unittest.main()
