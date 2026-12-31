"""TRACED_STOP_RULE: a traced server's stop stops its ranks first and waits for each to finalize (write its
rocprofv3 kernel trace) before the group stop, so the launcher's own kill of slow ranks (TokenSpeed SIGKILLs the
schedulers still running 30 s after a group SIGINT, r6-trace's DP 7) takes no trace. No GPU, no rocprofv3: a stand-in
launcher (its own process group, SIGTERM to its ranks on SIGINT and SIGKILL GRACE s later, as TokenSpeed's) and
stand-in ranks named tokenspeed::scheduler_* that write CSV or SQLite when they finalize."""

from __future__ import annotations

import argparse
import importlib.util
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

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
        if kind == "paired":
            import sqlite3
            db = sqlite3.connect(os.path.join(out, f"{os.getpid()}_results.db"))
            db.execute("create table rocpd_info_process(id,pid)")
            db.execute("insert into rocpd_info_process values(1,?)", (os.getpid(),))
            time.sleep(SLOW_S)
            db.commit()
            db.close()
            sys.exit(0)
    def on_term(signum, frame):
        if kind == "term":
            finalize()
        if kind == "paired":
            os._exit(1)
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

    def simulate(self, settings, exits, write):
        """Run the real stop loop with virtual seconds, rank lifetimes and signal delivery."""
        ranks = [dict(pid=p, cmdline="fixture") for p in exits]
        now = 0

        def advance(_):
            nonlocal now
            now += 1
            write(now)

        with (patch.object(self.m, "group_processes", return_value=ranks),
              patch.object(self.m, "_process_gone", side_effect=lambda pid: now >= exits[pid]),
              patch.object(self.m.os, "kill") as kill, patch.object(self.m, "time") as clock):
            clock.monotonic.side_effect = lambda: now
            clock.sleep.side_effect = advance
            record = self.m.traced_stop_ranks(1, settings)
            self.assertCountEqual([c.args for c in kill.call_args_list],
                                  [(r["pid"], getattr(signal, "SIG" + s["signal"]))
                                   for r in ranks for s in r["signals"]])
            return record

    def paired(self, out):
        return self.m.traced_stop_settings(argparse.Namespace(command="run", server_env=[
            "TS_BIN=/toolkit/profiling/prof.sh", "PROF_TRACE_PAIRED=1", f"PROF_TRACE_OUT={out}"]))

    def test_paired_rank_commits_after_both_signal_deadlines(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            leader, state, (pid,) = self.start(out, ["paired"], slow_s=2.0)
            settings = self.settings(out, paired=True, straggler_seconds=0.5, straggler_interval=0.5)
            record = self.m.terminate_process_group(state, 10.0, settings)
            leader.wait(timeout=10)
            self.assertFalse(self.m.process_group_exists(leader.pid))
            rank, = record["ranks"]
            self.assertEqual([s["signal"] for s in rank["signals"]], ["INT"])
            self.assertTrue(record["all_exited"])
            self.assertIsNone(record["all_written"])
            self.assertEqual(rank["trace_file"], str(out / f"{pid}_results.db"))
            with closing(sqlite3.connect(rank["trace_file"])) as db:
                self.assertEqual(db.execute("select pid from rocpd_info_process").fetchall(), [(pid,)])

    def test_paired_writer_outlives_both_straggler_checks(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            db = out / "100.db"

            def write(second):
                if second == 1:
                    db.write_bytes(b"SQLite format 3\0")
                if second == 80:
                    db.write_bytes(b"partial")

            record = self.simulate(self.paired(out), {100: 81}, write)
            rank, = record["ranks"]
            self.assertEqual(rank["signals"], [{"signal": "INT", "after_seconds": 0.0}])
            self.assertEqual(record["waited_seconds"], 81)
            self.assertTrue(record["all_exited"])
            self.assertEqual((rank["trace_file"], rank["trace_bytes"]), (str(db), 7))
            self.assertEqual(rank["trace_status"], "unverified")
            self.assertIsNone(rank["trace_written"])
            self.assertIsNone(record["all_written"])

    def test_paired_progress_is_per_pid_and_bounded(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            nested = out / "node"
            nested.mkdir()
            (out / "10.db").write_bytes(b"old")
            (out / "11_kernel_trace.csv").write_text("old CSV")
            (out / "12.db").touch()

            def write(second):
                if second == 1:
                    (out / "100.db").write_bytes(b"another pid")
                    (out / "111_results.db").touch()
                    (out / "12.db").write_bytes(b"growing")
                    (nested / "13_results.db-journal").touch()
                if second == 65:
                    (nested / "13_results.db").touch()
                    (nested / "13_results.db-journal").unlink()
                    (out / "14.db-wal").touch()

            record = self.simulate(self.paired(out), dict.fromkeys(range(10, 15), 121), write)
            self.assertEqual(record["waited_seconds"], 120)
            self.assertFalse(record["all_exited"])
            self.assertFalse(record["all_written"])
            stale, missing, growing, empty, wal = record["ranks"]
            for r in (stale, missing):
                self.assertEqual([s["after_seconds"] for s in r["signals"]], [0, 60, 70])
            self.assertEqual(stale["trace_status"], "unchanged")
            self.assertEqual(missing["trace_status"], "missing")
            for r in (growing, empty):
                self.assertEqual([s["signal"] for s in r["signals"]], ["INT"])
            self.assertEqual(empty["trace_bytes"], 0)
            self.assertEqual([s["signal"] for s in wal["signals"]], ["INT", "TERM"])
            self.assertIn(str(out / "14.db-wal"), wal["trace_files"])
            self.assertTrue(all(r["trace_written"] is False for r in record["ranks"]))

    def test_paired_capture_already_open_at_stop_never_proves_its_pid_or_completion(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out / "before.json").write_text("[1,2,3,4]")
            with closing(sqlite3.connect(out / "20_results.db")) as db:
                db.executescript("create table rocpd_info_process(id,pid); insert into rocpd_info_process values(1,21)")
                db.execute("update rocpd_info_process set id=2")

                def write(second):
                    if second == 80:
                        db.commit()

                record = self.simulate(self.paired(out), {20: 81}, write)
                rank, = record["ranks"]
                self.assertEqual([s["signal"] for s in rank["signals"]], ["INT"])
                self.assertEqual(rank["writer_seen_after_seconds"], 60)
                self.assertEqual(rank["trace_status"], "unverified")
                self.assertIsNone(record["all_written"])
                self.assertEqual(db.execute("select * from rocpd_info_process").fetchall(), [(2, 21)])

    def test_paired_stop_uses_the_server_environment_and_existing_rank_selection(self):
        env = {"VLLM_ENGINE_WRAP": "/toolkit/profiling/prof.sh trace", "PROF_TRACE_OUT": "/job/ktrace",
               "PROF_TRACE_PAIRED": "1"}
        with patch.dict(os.environ, env, clear=True):
            run = argparse.Namespace(command="run", server_env=[])
            self.assertIsNone(self.m.traced_stop_settings(run))  # vLLM normally uses the group stop
            stop = argparse.Namespace(command="stop", trace_dir=Path("/job/ktrace"), trace_rank_pattern="Worker")
            got = self.m.traced_stop_settings(stop)
            self.assertEqual((got["paired"], got["rank_pattern"]), (True, "Worker"))
            run.server_env = ["TS_BIN=/toolkit/profiling/prof.sh"]
            self.assertTrue(self.m.traced_stop_settings(run)["paired"])
            run.trace_stop_wait_seconds = 0
            self.assertIsNone(self.m.traced_stop_settings(run))
            run.trace_stop_wait_seconds = None
            run.server_env.append("PROF_TRACE_PAIRED=0")
            self.assertNotIn("paired", self.m.traced_stop_settings(run))

    def test_csv_stragglers_ignore_databases(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)

            def write(second):
                if second == 1:
                    (out / "1.db").write_bytes(b"other format")
                    (out / "2_kernel_trace.csv").write_text("header")
                if second == 3:
                    (out / "1_kernel_trace.csv").write_text("header")

            record = self.simulate(self.settings(out), {1: 4, 2: 5, 3: 9}, write)
            self.assertEqual([[s["signal"] for s in r["signals"]] for r in record["ranks"]],
                             [["INT", "TERM"], ["INT"], ["INT", "TERM", "INT"]])
            self.assertEqual([r["trace_written"] for r in record["ranks"]], [True, True, False])
            self.assertFalse(record["all_written"])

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
        self.addCleanup(first.wait, timeout=10)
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
