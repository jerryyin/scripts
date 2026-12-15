#!/usr/bin/env python3
"""Tests of hours-analyze.sh (standard library unittest; no GPU, no server, no toolkit: the toolkit's gpu_activity.py
and manage_server.py are stand-ins written by the test, and the dry run reads this directory's dep8-hour-analyze.sh
and names its post.sh). In this directory: python3 -m unittest test_hours_analyze.py"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
# a stand-in toolkit manage_server.py: prints its argv as JSON (emit.sh writes it to NAME.emit.json)
STUB_MANAGE = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
# a stand-in gpu_activity.py: records its argv, writes a report with two windows
STUB_ACTIVITY = r'''import json, sys
a = sys.argv[1:]
out = a[a.index("--out-json") + 1]
json.dump({"argv": a, "windows": [
    {"label": "load-window", "start_utc": "s", "end_utc": "e",
     "vram": {"0": {"max_gib": 250.0}, "1": {"max_gib": 252.5}},
     "evictions": {"summary": {"ms_by_class": {"0": {"vram-full": 0, "co-evicted": 1500, "single": 0},
                                               "1": {"vram-full": 0, "co-evicted": 0, "single": 0}}}}},
    {"label": "job", "start_utc": "s", "end_utc": "e2", "vram": {"0": {"max_gib": 260.0}, "1": {"max_gib": 261.0}},
     "evictions": {"summary": {"ms_by_class": {}}}}]}, open(out, "w"))
print("gpu_activity stub")
'''


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="glue-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tk = self.tmp / "tk"
        (self.tk / "serving").mkdir(parents=True)
        (self.tk / "profiling").mkdir(parents=True)
        (self.tk / "serving" / "manage_server.py").write_text(STUB_MANAGE)
        (self.tk / "profiling" / "gpu_activity.py").write_text(STUB_ACTIVITY)
        self.env = {**os.environ, "TMPDIR": str(self.tmp), "TRITON_CACHE_DIR": "/kc/t", "AMD_COMGR_CACHE_DIR": "/kc/c",
                    "TORCHINDUCTOR_CACHE_DIR": "/kc/i", "TORCH_EXTENSIONS_DIR": "/kc/e", "PYTHONDONTWRITEBYTECODE": "1"}
        self.ws = self.tmp / "ws"
        self.ws.mkdir()


def make_point(p: Path):
    """A kept point's window records as dep8-hour-analyze.sh DEP8_WINDOWS=point reads them."""
    (p / "aiperf").mkdir(parents=True)
    (p / "measure" / "agentic-c1024" / "admission").mkdir(parents=True)
    (p / "run.json").write_text(json.dumps({"server_time_zone": {"utc_offset": "-05:00"}, "load_window": {
        "window": {"start_utc": "2026-12-10T17:23:04.280Z", "end_utc": "2026-12-10T17:26:50.265Z"}}}))
    (p / "aiperf" / "aiperf.log").write_text(
        "2026-12-10 12:27:00.000 - PhaseRunner - INFO - Phase warmup (warmup) started\n"
        "2026-12-10 12:50:00.000 - PhaseRunner - INFO - Phase profiling (profiling) started\n")
    (p / "measure" / "agentic-c1024" / "admission" / "verdict.json").write_text(json.dumps({"window": {
        "start_utc": "2026-12-10T17:26:52.000Z", "end_utc": "2026-12-10T18:53:30.000Z"}}))
    (p / "h.emit.json").write_text("{}")


class HoursAnalyzeTest(Base):
    def test_dry_run_commands(self):
        pts = self.tmp / "points"
        for n in ("r1-hours-h1", "r1-hours-h2", "r17-hour-c1024", "r9-c-vllm-c1024"):
            make_point(pts / n)
        done = subprocess.run(["bash", str(HERE / "hours-analyze.sh"), "--dry-run", "/tk", "/ix", "/table.json",
                               str(pts / "r17-hour-c1024"), str(pts / "r9-c-vllm-c1024"), "/out",
                               f"{pts}/r1-hours-h1=/run1/agentic-c1024/result", f"{pts}/r1-hours-h2"],
                              capture_output=True, text=True, env=self.env)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = done.stdout
        self.assertIn("DEP8_WINDOWS=point", out)
        self.assertIn("DEP8_RESULT_DIR=/run1/agentic-c1024/result", out)
        self.assertIn("DEP8_REF_NAME=r17-hour-c1024", out)
        self.assertIn("--window 2026-12-10T17:50:00.000Z\\,2026-12-10T18:50:00.000Z --verify-rows 6 --threshold 8192", out)
        self.assertIn("prefix-share", out)
        self.assertIn(f"POST_ACTIVITY_ARGS=--own-kfd\\ all bash {HERE}/post.sh "
                      f"/tk {pts}/r1-hours-h1 /out/r1-hours-h1/post.json {pts}/r1-hours-h1/lease-status-during.txt "
                      f"> /out/r1-hours-h1/post.out", out)
        self.assertIn(f"requests {pts}/r9-c-vllm-c1024/agentic-c1024.json {pts}/r1-hours-h2/agentic-c1024.json", out)
        self.assertIn("point~\\^\\(r1-hours-h1\\|r1-hours-h2\\)\\$", out)
        self.assertIn("--ratio hours/vllm --ratio hours/r17 --bounds", out)
        self.assertIn("--ratio r1-hours-h2/r1-hours-h1", out)
        compare = [l for l in out.splitlines() if " compare " in l]
        self.assertTrue(compare and all("request_errors" not in l for l in compare))
        self.assertIn("--metric request_errors", out)
        self.assertIn(f"emit_record_diff.py {pts}/r1-hours-h1/h.emit.json {pts}/r1-hours-h2/h.emit.json", out)
        self.assertEqual(out.count("--point "), 4)

    def test_dry_run_extra_reference_hours(self):
        """HA_REF_EXTRA pools more reference hours with REF (ref.csv, position); HA_REF_LABEL names the ratio."""
        pts = self.tmp / "points"
        for n in ("r3-hours-h1", "r1-hours-h1", "r1-hours-h2", "r9-c-vllm-c1024"):
            make_point(pts / n)
        args = ["bash", str(HERE / "hours-analyze.sh"), "--dry-run", "/tk", "/ix", "/table.json",
                str(pts / "r1-hours-h1"), str(pts / "r9-c-vllm-c1024"), "/out", f"{pts}/r3-hours-h1"]
        env = dict(self.env, HA_REF_EXTRA=str(pts / "r1-hours-h2"), HA_REF_LABEL="base")
        done = subprocess.run(args, capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = done.stdout
        self.assertEqual(out.count("--point "), 4)
        self.assertIn(f"--point {pts}/r1-hours-h1 --point {pts}/r1-hours-h2 --point {pts}/r9-c-vllm-c1024", out)
        ref = [l for l in out.splitlines() if l.endswith("/out/all/ref.csv")]
        self.assertEqual(len(ref), 1)
        self.assertIn("point~\\^\\(r1-hours-h1\\|r1-hours-h2\\)\\$", ref[0])
        self.assertIn("--table base=/out/all/ref.csv", out)
        self.assertIn("--ratio hours/vllm --ratio hours/base --bounds", out)
        self.assertIn("DEP8_REF_NAME=r1-hours-h1", out)
        # unset: the commands are the ones before
        plain = subprocess.run(args, capture_output=True, text=True, env=self.env)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertIn("--table r17=/out/all/ref.csv", plain.stdout)
        self.assertIn("point~\\^\\(r1-hours-h1\\)\\$", plain.stdout)
        self.assertEqual(plain.stdout.count("--point "), 3)


    def test_usage_prints_the_whole_header(self):
        """without its arguments: exit 2 and the header through its last line (HA_REF_LABEL's)"""
        done = subprocess.run(["bash", str(HERE / "hours-analyze.sh")], capture_output=True, text=True, env=self.env)
        self.assertEqual(done.returncode, 2)
        self.assertTrue(done.stderr.rstrip().endswith("(--table LABEL=ref.csv, --ratio hours/LABEL)."))


if __name__ == "__main__":
    unittest.main()
