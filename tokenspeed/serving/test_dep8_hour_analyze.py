#!/usr/bin/env python3
"""No-GPU tests of dep8-hour-analyze.sh (standard library unittest). In this directory:

  python3 -m unittest test_dep8_hour_analyze.py

--dry-run (no toolkit, no point read):
  * fewer or more than TK POINT OUT is a usage error (exit 2), and a TK without batch_log.py or a POINT without
    server.stderr.log is refused before any command runs;
  * with r16-hour1's windows, points and settings, every section's commands are printed, each window reaching the
    tool it bounds: memory-dump from TK, the hour's gate at its budget and intervals and the reference's at its own,
    DEP8_PAIR_EXTRA_CUTS among the pair times, line-gaps from DEP8_WARM's start to DEP8_MEAS's end;
  * each rank's last watchdog dump is the highest trigger.dump_index among its .json files;
  * a completed hour (r16-confirm's windows: DEP8_DRAIN, no DEP8_HANG) labels its windows profile and drain, and
    DEP8_STEP_WINDOWS="warmup profile" runs section 5's step kinds, decomposition, pressure and gap table over the
    profile too, under -profile names; DEP8_HANG with DEP8_DRAIN, or a window other than warmup and profile, is
    refused;
  * DEP8_PREFILL_ROUNDS=lines and DEP8_ACCEPTANCE reach the hour's decomposition and the gap table, and nothing else;
  * DEP8_WINDOWS=point derives a completed hour's windows (and the reference's warm-up and profile) from the points'
    records, an explicit window winning; with DEP8_HANG, or another value, it is refused;
  * without windows and points, sections 2, 4 and 5 say which DEP8_* variables are unset and run nothing, and
    DEP8_SECTIONS picks the sections;
  * DEP8_ACTIVITY_ARGS reaches section 2's gpu_activity.py call (before --out-json) and no other command, and unset
    leaves it the original's (also run for real on a stand-in toolkit's gpu_activity.py).
With TOOLKIT_DIR (a toolkit with batch_log.py memory-dump; default this toolkit): section 1 for real on a point made of the toolkit's
memory-log fixture (fixtures/memory-log/tp2-dump-cut.log) and three synthetic watchdog dumps of two ranks, and
section 3 skipped without AMD_TRACKING_ROOT.

With DEP8_HOUR_ANALYZE_ORIGINAL (a dep8-hour-analyze.sh whose DEP8_WINDOWS=point window lines carry no seconds,
e.g. jerryyin/triton-investigations 0f2e42d77acc5b397eefdb155faf6a35b2b70d59's
investigations/dsv41-mi355-c64-384/tools/dep8-hour-analyze.sh): this tool's dry-run output equals that one's on the
same inputs but for each window's seconds.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "dep8-hour-analyze.sh"
ORIGINAL = Path(os.environ.get("DEP8_HOUR_ANALYZE_ORIGINAL", "/nonexistent"))  # without the window seconds
SECONDS = re.compile(r"^(window \S+ \(from the point), \d+\.\d{3} s\)$")  # the extension's window line
TOOLKIT = Path(os.environ.get("TOOLKIT_DIR", HERE.parent.parent))  # default: this toolkit
G = 1 << 30
R16 = {  # r16-hour1's windows and settings
    "DEP8_LOAD": "2026-12-08T22:10:46.094354Z,2026-12-08T22:14:11.968923Z",
    "DEP8_WARM": "2026-12-08T22:16:32.116Z,2026-12-08T22:42:03.424Z",
    "DEP8_PROF": "2026-12-08T22:42:03.424Z,2026-12-08T22:42:21.193Z",
    "DEP8_HANG": "2026-12-08T22:42:21.193Z,2026-12-08T23:17:43.607Z",
    "DEP8_MEAS": "2026-12-08T22:14:16.708346Z,2026-12-08T23:17:43.607990Z",
    "DEP8_CRASH": "2026-12-08T22:41:21Z,2026-12-08T22:42:22Z",
    "DEP8_REF_WARM": "2026-12-06T21:03:44.734Z,2026-12-06T21:33:03.788Z",
    "DEP8_REF_PROF": "2026-12-06T21:33:03.788Z,2026-12-06T21:33:21.557Z",
    "DEP8_NAME": "hour1", "DEP8_REF_NAME": "r11", "DEP8_PAIR_EXTRA_CUTS": "18",
}
R16_CONFIRM = {  # a completed hour: r16-confirm's windows (the profile's end to the stop is its drain)
    **{k: v for k, v in R16.items() if k not in ("DEP8_HANG", "DEP8_CRASH", "DEP8_PAIR_EXTRA_CUTS")},
    "DEP8_PROF": "2026-12-09T03:01:40.000Z,2026-12-09T04:01:40.000Z",
    "DEP8_DRAIN": "2026-12-09T04:01:40.000Z,2026-12-09T04:03:10.000Z",
    "DEP8_NAME": "hour", "DEP8_REF_PROF": "2026-12-06T21:33:03.788Z,2026-12-06T22:33:03.788Z",
}


def has_memory_dump() -> bool:
    bl = TOOLKIT / "tokenspeed/serving/batch_log.py"
    return bl.is_file() and "def memory_dump_main" in bl.read_text()


def clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("DEP8_") and k != "AMD_TRACKING_ROOT"}
    env.update(extra)
    return env


def dump(path: Path, rank: int, index: int, meta: bool = True) -> None:
    snap = {"segments": [{"stream": 0, "segment_pool_id": (0, 0), "segment_type": "large", "total_size": 2 * G,
                          "blocks": [{"size": G, "state": "active_allocated",
                                      "frames": [{"name": "forward", "filename": "/m/model.py", "line": 3}]},
                                     {"size": G // 2, "state": "active_pending_free"},
                                     {"size": G // 2, "state": "inactive"}]}], "device_traces": []}
    path.write_bytes(pickle.dumps(snap))
    if meta:
        trigger = {"rank": rank, "dump_index": index, "time": 1796759926.0 + index, "free_bytes": G,
                   "total_bytes": 288 * G, "threshold_bytes": 8 * G}
        path.with_suffix(".json").write_text(json.dumps({"trigger": trigger, "memory_stats": {"num_ooms": 0}}))


class Dep8HourAnalyze(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="dep8-hour-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        self.point = self.tmp / "point"
        self.point.mkdir()

    def run_tool(self, *args: str, env: dict[str, str] | None = None, tool: Path = TOOL) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(tool), *args], env=env or clean_env(), capture_output=True, text=True)

    def dry(self, **extra: str) -> list[str]:
        done = self.run_tool("--dry-run", "/tk", str(self.point), "/out", env=clean_env(**extra))
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.replace("\\,", ",").splitlines()  # bash's printf %q may escape commas

    def test_usage_and_refusals(self):
        for args in ((), ("/tk", "/p"), ("--dry-run", "/tk"), ("/tk", "/p", "/o", "/x")):
            done = self.run_tool(*args)
            self.assertEqual(done.returncode, 2, args)
            self.assertIn("usage: dep8-hour-analyze.sh", done.stderr)
        done = self.run_tool("/nonexistent-tk", str(self.point), str(self.tmp / "out"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("is no toolkit", done.stderr)
        tk = self.tmp / "tk" / "tokenspeed" / "serving"
        tk.mkdir(parents=True)
        (tk / "batch_log.py").write_text("")
        done = self.run_tool(str(self.tmp / "tk"), str(self.point), str(self.tmp / "out"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("has no server.stderr.log", done.stderr)
        self.assertFalse((self.tmp / "out").exists())

    def test_dry_run_prints_every_section_with_its_windows(self):
        dump(self.point / "memwatch-rank0-0.pickle", 0, 0)
        dump(self.point / "memwatch-rank0-1.pickle", 0, 1)
        dump(self.point / "memwatch-rank1-0.pickle", 1, 0)
        lines = self.dry(**R16, DEP8_REF="/pts/r11", DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix",
                         DEP8_RESULT_DIR="/run/agentic-c1024/result")
        text = "\n".join(lines)
        for n in range(1, 6):
            self.assertIn(f"== {n}. ", text)
        self.assertNotIn("skipped", text)
        cmds = [line for line in lines if line.startswith("+ ")]
        self.assertEqual(len(cmds), 8 + 1 + 2 + 11 + 10 + 6)
        p = str(self.point)
        last = [c for c in cmds if "dumps-last.txt" in c][0]
        self.assertIn(f"/tk/tokenspeed/serving/batch_log.py memory-dump {p}/memwatch-rank0-1.pickle "
                      f"{p}/memwatch-rank1-0.pickle --top 8", last)
        self.assertIn("memory-dump", [c for c in cmds if "dumps-all.txt" in c][0])
        self.assertTrue(any("--window 2026-12-08T22:41:21Z,2026-12-08T22:42:22Z --bin-s 5" in c for c in cmds))
        gate = [c for c in cmds if " gate " in c]
        self.assertEqual(len(gate), 8)
        self.assertTrue(all("--attempt 14 --any 14 --budget 32768" in c for c in gate if "/server.stderr.log" in c
                            and p in c))
        self.assertTrue(all("--attempt 1 --any 1 --budget 2560" in c for c in gate if "/pts/r11/" in c))
        self.assertTrue(any("--window 2026-12-06T21:33:03.788Z,2026-12-06T21:33:21.557Z" in c and "r11-profile-s3000" in c
                            for c in gate))
        self.assertEqual(sorted(c.split("pair --cut-s ")[1].split()[0] for c in cmds if " pair " in c),
                         ["18", "18", "300", "300", "600", "600"])
        gaps = [c for c in cmds if "linegaps.txt" in c][0]
        self.assertIn("--window 2026-12-08T22:16:32.116Z,2026-12-08T23:17:43.607990Z", gaps)
        act = [c for c in cmds if "gpu_activity.py" in c][0]
        for w in ("load", "warmup", "profile-to-hang", "hang", "measurement"):
            self.assertIn(f"--window {w}=", act)
        self.assertIn(f"--host-mem {p}/lease-status-during.txt", act)
        self.assertIn("infx-acceptance --result-dir /run/agentic-c1024/result --inferencex /ix", text)
        self.assertIn("--gap-table tokenspeed=/out/hour1.decompose.json,/out/hour1.pressure.json", text)

    def test_completed_hour_profile_and_drain_and_step_windows(self):
        points = dict(DEP8_REF="/pts/r11", DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix")
        lines = self.dry(**R16_CONFIRM, **points)
        cmds = [line for line in lines if line.startswith("+ ")]
        act = [c for c in cmds if "gpu_activity.py" in c][0]
        self.assertIn("--window profile=2026-12-09T03:01:40.000Z,2026-12-09T04:01:40.000Z", act)
        self.assertIn("--window drain=2026-12-09T04:01:40.000Z,2026-12-09T04:03:10.000Z", act)
        self.assertNotIn("hang", act)
        # the default step window is the warm-up only, under the existing names
        self.assertEqual(sorted(c.rsplit("/", 1)[1] for c in cmds if "gap-table" in c), ["gap-table.txt"])
        self.assertFalse(any("-profile" in c.rsplit(" > ", 1)[1] for c in cmds if "step-kinds" in c))
        both = [c for c in self.dry(**R16_CONFIRM, **points, DEP8_STEP_WINDOWS="warmup profile") if c.startswith("+ ")]
        self.assertEqual(len(both), len(cmds) + 2 + 3)  # step kinds at both stall settings, decomposition, pressure, gap
        prof = [c for c in both if "step-kinds-profile-s" in c]
        self.assertEqual(len(prof), 2)
        self.assertTrue(all("--window 2026-12-06T21:33:03.788Z,2026-12-06T22:33:03.788Z --label r11-profile" in c
                            and "--window 2026-12-09T03:01:40.000Z,2026-12-09T04:01:40.000Z --label hour-profile" in c
                            for c in prof))
        dec = [c for c in both if c.endswith("/out/hour-profile.decompose.txt")][0]
        self.assertIn("--label hour-profile --window 2026-12-09T03:01:40.000Z,2026-12-09T04:01:40.000Z", dec)
        self.assertIn("--out-json /out/hour-profile.decompose.json", dec)
        self.assertTrue(any("--window hour-profile=2026-12-09T03:01:40.000Z" in c for c in both if " pressure " in c))
        gap = [c for c in both if c.endswith("/out/gap-table-profile.txt")][0]
        self.assertIn("--gap-table tokenspeed=/out/hour-profile.decompose.json,/out/hour-profile.pressure.json", gap)
        neither = [c for c in self.dry(**{k: v for k, v in R16_CONFIRM.items() if k != "DEP8_DRAIN"}, **points)
                   if "gpu_activity.py" in c][0]
        self.assertIn("--window profile=", neither)
        self.assertNotIn("drain=", neither)
        for bad in (dict(R16_CONFIRM, DEP8_HANG=R16["DEP8_HANG"]), dict(R16_CONFIRM, DEP8_STEP_WINDOWS="warmup hang"),
                    dict(R16_CONFIRM, DEP8_STEP_WINDOWS=" ")):
            done = self.run_tool("--dry-run", "/tk", str(self.point), "/out", env=clean_env(**bad))
            self.assertEqual(done.returncode, 2, bad)
            self.assertFalse(done.stdout)

    def window_point(self, root: Path, warmup: str, profiling: str, load: tuple, meas: tuple) -> Path:
        """A kept point's window records only: run.json (load window, server time zone -05:00), AIPerf's log and the
        measured client's admission verdict."""
        root.mkdir(parents=True, exist_ok=True)
        (root / "run.json").write_text(json.dumps({
            "server_time_zone": {"name": "America/New_York", "utc_offset": "-05:00"},
            "load_window": {"window": {"start_utc": load[0], "end_utc": load[1]}}}))
        (root / "aiperf").mkdir()
        (root / "aiperf" / "aiperf.log").write_text(
            f"{warmup} - PhaseRunner - NOTICE - Phase warmup (warmup) started | target: 11,339 requests\n"
            f"{profiling} - PhaseRunner - NOTICE - Phase profiling (profiling) started | phase_index=0\n"
            f"{profiling} - PhaseRunner - NOTICE - Phase profiling (profiling) started | a later line is not read\n")
        verdict = root / "measure" / "agentic-c1024" / "admission" / "verdict.json"
        verdict.parent.mkdir(parents=True)
        verdict.write_text(json.dumps({"window": {"start_utc": meas[0], "end_utc": meas[1]}}))
        return root

    def test_windows_from_the_points_records(self):
        """DEP8_WINDOWS=point: r17-hour's windows from its kept point's records (load and measurement windows as
        recorded, warm-up and profile from AIPerf's local-time phase lines at the run's UTC offset, profile + 3,600 s,
        the drain to the measurement's end) and round 16's warm-up and profile from DEP8_REF; a window given
        explicitly wins; DEP8_HANG and any other DEP8_WINDOWS value are refused."""
        shutil.rmtree(self.point)
        self.window_point(self.point, "2026-12-09 11:51:30.172", "2026-12-09 12:14:03.264",
                          ("2026-12-09T16:46:49.005923Z", "2026-12-09T16:49:14.629631Z"),
                          ("2026-12-09T16:49:19.251423Z", "2026-12-09T18:16:41.059845Z"))
        ref = self.window_point(self.tmp / "r16", "2026-12-08 22:04:49.012", "2026-12-08 22:30:05.405",
                                ("2026-12-09T03:01:58.549794Z", "2026-12-09T03:04:39.231666Z"),
                                ("2026-12-09T03:04:43.862324Z", "2026-12-09T04:36:14.237454Z"))
        points = dict(DEP8_REF=str(ref), DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix")
        lines = self.dry(DEP8_WINDOWS="point", **points)
        self.assertEqual([x for x in lines if x.startswith("window ")], [
            "window LOAD=2026-12-09T16:46:49.005923Z,2026-12-09T16:49:14.629631Z (from the point, 145.624 s)",
            "window WARM=2026-12-09T16:51:30.172Z,2026-12-09T17:14:03.264Z (from the point, 1353.092 s)",
            "window PROF=2026-12-09T17:14:03.264Z,2026-12-09T18:14:03.264Z (from the point, 3600.000 s)",
            "window DRAIN=2026-12-09T18:14:03.264Z,2026-12-09T18:16:41.059845Z (from the point, 157.796 s)",
            "window MEAS=2026-12-09T16:49:19.251423Z,2026-12-09T18:16:41.059845Z (from the point, 5241.808 s)",
            "window REF_WARM=2026-12-09T03:04:49.012Z,2026-12-09T03:30:05.405Z (from the point, 1516.393 s)",
            "window REF_PROF=2026-12-09T03:30:05.405Z,2026-12-09T04:30:05.405Z (from the point, 3600.000 s)"])
        act = [x for x in lines if "gpu_activity.py" in x][0]
        self.assertIn("--window drain=2026-12-09T18:14:03.264Z,2026-12-09T18:16:41.059845Z", act)
        self.assertIn("--window measurement=2026-12-09T16:49:19.251423Z,2026-12-09T18:16:41.059845Z", act)
        self.assertTrue(any("--window 2026-12-09T03:30:05.405Z,2026-12-09T04:30:05.405Z" in x and " gate " in x
                            for x in lines))
        # an explicit window wins over the derived one; DEP8_PROFILE_S moves the profile's end and the drain's start
        mine = self.dry(DEP8_WINDOWS="point", DEP8_PROF="2026-12-09T17:14:03.264Z,2026-12-09T17:20:00.000Z",
                        DEP8_PROFILE_S="1800", **points)
        self.assertIn("window PROF=2026-12-09T17:14:03.264Z,2026-12-09T17:20:00.000Z (from the point, 356.736 s)", mine)
        self.assertIn("window DRAIN=2026-12-09T17:44:03.264Z,2026-12-09T18:16:41.059845Z (from the point, 1957.796 s)",
                      mine)
        # without the variable nothing is derived (the sections that need windows say so)
        self.assertFalse(any(x.startswith("window ") for x in self.dry(**points)))
        for bad in (dict(DEP8_WINDOWS="point", DEP8_HANG=R16["DEP8_HANG"]), dict(DEP8_WINDOWS="aiperf")):
            done = self.run_tool("--dry-run", "/tk", str(self.point), "/out", env=clean_env(**bad))
            self.assertEqual(done.returncode, 2, bad)
            self.assertFalse(done.stdout)

    @unittest.skipUnless(ORIGINAL.is_file(), "DEP8_HOUR_ANALYZE_ORIGINAL (a dep8-hour-analyze.sh without seconds) needed")
    def test_output_is_the_originals_but_the_seconds(self):
        """This tool against DEP8_HOUR_ANALYZE_ORIGINAL on the same inputs (--dry-run): stdout, stderr and exit status
        are equal once each window line's ", N s" is dropped; only DEP8_WINDOWS=point prints such lines."""
        shutil.rmtree(self.point)
        self.window_point(self.point, "2026-12-09 11:51:30.172", "2026-12-09 12:14:03.264",
                          ("2026-12-09T16:46:49.005923Z", "2026-12-09T16:49:14.629631Z"),
                          ("2026-12-09T16:49:19.251423Z", "2026-12-09T18:16:41.059845Z"))
        ref = self.window_point(self.tmp / "r16", "2026-12-08 22:04:49.012", "2026-12-08 22:30:05.405",
                                ("2026-12-09T03:01:58.549794Z", "2026-12-09T03:04:39.231666Z"),
                                ("2026-12-09T03:04:43.862324Z", "2026-12-09T04:36:14.237454Z"))
        dump(self.point / "memwatch-rank0-0.pickle", 0, 0)
        points = dict(DEP8_REF=str(ref), DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix")
        cases = [dict(DEP8_WINDOWS="point", **points),
                 dict(DEP8_WINDOWS="point", DEP8_PROF="2026-12-09T17:14:03.264Z,2026-12-09T17:20:00.000Z",
                      DEP8_PROFILE_S="1800", DEP8_STEP_WINDOWS="warmup profile", **points),
                 dict(**R16, **points), dict(**R16_CONFIRM, **points, DEP8_PREFILL_ROUNDS="lines"), {},
                 dict(DEP8_WINDOWS="point", DEP8_HANG=R16["DEP8_HANG"])]
        seconds = 0
        for extra in cases:
            with self.subTest(env=sorted(extra)):
                runs = [self.run_tool("--dry-run", "/tk", str(self.point), "/out", env=clean_env(**extra), tool=tool)
                        for tool in (ORIGINAL, TOOL)]
                original, promoted = runs
                self.assertEqual((promoted.returncode, promoted.stderr), (original.returncode, original.stderr))
                lines = promoted.stdout.splitlines()
                seconds += sum(bool(SECONDS.match(x)) for x in lines)
                self.assertEqual([SECONDS.sub(r"\1)", x) for x in lines], original.stdout.splitlines())
                self.assertEqual([x for x in lines if x.startswith("window ") and not SECONDS.match(x)], [])
        self.assertEqual(seconds, 7 + 7)  # five windows and the reference's two, in each DEP8_WINDOWS=point case

    def test_prefill_rounds_and_acceptance_reach_the_hour_decomposition_and_gap_table(self):
        points = dict(DEP8_REF="/pts/r11", DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix")
        plain = [c for c in self.dry(**R16_CONFIRM, **points) if c.startswith("+ ")]
        self.assertFalse(any("--prefill-rounds-from-lines" in c or "--gap-acceptance" in c for c in plain))
        lines = [c for c in self.dry(**R16_CONFIRM, **points, DEP8_PREFILL_ROUNDS="lines", DEP8_ACCEPTANCE="3.5047",
                                     DEP8_STEP_WINDOWS="warmup profile") if c.startswith("+ ")]
        self.assertEqual([c.rsplit("/", 1)[1] for c in lines if "--prefill-rounds-from-lines" in c],
                         ["hour.decompose.txt", "hour-profile.decompose.txt"])
        self.assertEqual([c.rsplit("/", 1)[1] for c in lines if "--gap-acceptance tokenspeed=3.5047" in c],
                         ["gap-table.txt", "gap-table-profile.txt"])
        self.assertFalse(any("--prefill-rounds-from-lines" in c for c in lines if "vllm.decompose" in c))
        done = self.run_tool("--dry-run", "/tk", str(self.point), "/out",
                             env=clean_env(**R16_CONFIRM, DEP8_PREFILL_ROUNDS="median"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("DEP8_PREFILL_ROUNDS is chunk-model or lines", done.stderr)

    def test_activity_args_reach_section_2_only(self):
        """DEP8_ACTIVITY_ARGS: split on spaces, appended to section 2's gpu_activity.py call before --out-json
        and nowhere else; unset, the call is the original's (no --own-kfd: the tool's own-KFD match). Run for real on a
        stand-in toolkit whose gpu_activity.py prints its argv."""
        points = dict(DEP8_REF="/pts/r11", DEP8_VLLM="/pts/vllm", DEP8_INFERENCEX="/ix")
        plain = [c for c in self.dry(**R16_CONFIRM, **points) if c.startswith("+ ")]
        kfd = [c for c in self.dry(**R16_CONFIRM, **points, DEP8_ACTIVITY_ARGS="--own-kfd all") if c.startswith("+ ")]
        self.assertEqual(len(plain), len(kfd))
        changed = [(a, b) for a, b in zip(plain, kfd) if a != b]
        self.assertEqual(len(changed), 1)
        a, b = changed[0]
        self.assertIn("gpu_activity.py", a)
        self.assertNotIn("--own-kfd", a)
        self.assertEqual(b, a.replace(" --out-json ", " --own-kfd all --out-json "))
        tk = self.tmp / "tk"
        (tk / "tokenspeed" / "serving").mkdir(parents=True)
        (tk / "tokenspeed" / "serving" / "batch_log.py").write_text("")
        (tk / "profiling").mkdir()
        (tk / "profiling" / "gpu_activity.py").write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        (self.point / "server.stderr.log").write_text("")
        for extra, want in (({}, None), (dict(DEP8_ACTIVITY_ARGS="--own-kfd all"), ["--own-kfd", "all"]),
                            (dict(DEP8_ACTIVITY_ARGS="  --own-kfd  all  "), ["--own-kfd", "all"])):
            with self.subTest(extra=extra):
                out = self.tmp / f"out-{len(extra)}-{len(extra.get('DEP8_ACTIVITY_ARGS', ''))}"
                done = self.run_tool(str(tk), str(self.point), str(out),
                                     env=clean_env(**R16_CONFIRM, DEP8_SECTIONS="2", **extra))
                self.assertEqual(done.returncode, 0, done.stderr)
                argv = json.loads((out / "gpu-activity.txt").read_text())
                self.assertEqual(argv[-2:], ["--out-json", str(out / "gpu-activity.json")])
                if want is None:
                    self.assertNotIn("--own-kfd", argv)
                else:
                    self.assertEqual(argv[-4:-2], want)
                    self.assertEqual(argv.count("--own-kfd"), 1)

    def test_unset_windows_skip_their_sections(self):
        lines = self.dry()
        text = "\n".join(lines)
        self.assertIn("== section 2 skipped: unset DEP8_LOAD DEP8_WARM DEP8_PROF DEP8_MEAS", text)
        self.assertIn("== section 4 skipped: unset DEP8_REF DEP8_VLLM DEP8_INFERENCEX", text)
        self.assertIn("== section 5 skipped: unset DEP8_WARM DEP8_PROF DEP8_REF DEP8_REF_WARM DEP8_REF_PROF DEP8_VLLM",
                      text)
        cmds = [line for line in lines if line.startswith("+ ")]
        self.assertFalse(any("mem-crash" in c or "mem-load" in c or "mem-warm" in c for c in cmds))
        self.assertEqual(sum("rejudge" in c for c in cmds), 2)
        only = self.dry(DEP8_SECTIONS="3")
        self.assertEqual([line for line in only if line.startswith("== ")][:1], ["== 3. admission"])
        self.assertFalse(any("memory" in line for line in only))

    @unittest.skipUnless(has_memory_dump(), "set TOOLKIT_DIR to a toolkit with batch_log.py memory-dump")
    def test_section_1_on_the_toolkit_memory_fixture(self):
        shutil.copy(TOOLKIT / "tokenspeed/serving/fixtures/memory-log/tp2-dump-cut.log", self.point / "server.stderr.log")
        dump(self.point / "memwatch-rank0-0.pickle", 0, 0)
        dump(self.point / "memwatch-rank0-1.pickle", 0, 1)
        dump(self.point / "memwatch-rank1-0.pickle", 1, 0)
        out = self.tmp / "out"
        env = clean_env(DEP8_SECTIONS="1,3", DEP8_CRASH="2026-12-08T19:58:40Z,2026-12-08T19:58:50Z")
        done = self.run_tool(str(TOOLKIT), str(self.point), str(out), env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("== section 3 skipped: AMD_TRACKING_ROOT unset", done.stdout)
        self.assertEqual(sorted(f.name for f in out.iterdir()),
                         ["dumps-all.txt", "dumps-last.json", "dumps-last.txt", "mem-all.json", "mem-all.txt",
                          "mem-crash.txt"])
        last = json.loads((out / "dumps-last.json").read_text())
        self.assertEqual(sorted(Path(k).name for k in last), ["memwatch-rank0-1.pickle", "memwatch-rank1-0.pickle"])
        res = last[str(self.point / "memwatch-rank0-1.pickle")]
        self.assertEqual(res["trigger"]["dump_index"], 1)
        self.assertEqual(res["states"]["active_pending_free"], {"blocks": 1, "bytes": G // 2})
        self.assertEqual((out / "dumps-all.txt").read_text().count("== "), 3)
        self.assertIn("== rank 0", (out / "mem-crash.txt").read_text())
        self.assertIn("device-used peak", (out / "mem-all.txt").read_text())


if __name__ == "__main__":
    unittest.main()
