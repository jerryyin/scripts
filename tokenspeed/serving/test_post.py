#!/usr/bin/env python3
"""Tests of post.sh (standard library unittest; no GPU, no server: the toolkit's profiling/gpu_activity.py is a
stand-in written by the test). In this directory: python3 -m unittest test_post.py"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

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
        self.tmp = Path(tempfile.mkdtemp(prefix="post-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.tk = self.tmp / "tk"
        (self.tk / "profiling").mkdir(parents=True)
        (self.tk / "profiling" / "gpu_activity.py").write_text(STUB_ACTIVITY)
        self.env = {**os.environ, "TMPDIR": str(self.tmp), "PYTHONDONTWRITEBYTECODE": "1"}


class PostTest(Base):
    def test_verdicts_windows_and_table(self):
        run = self.tmp / "run"
        for d, w in ((run / "load-window", ("2026-12-10T18:00:00Z", "2026-12-10T18:04:00Z")),
                     (run / "measure" / "agentic-c1024" / "admission", ("2026-12-10T18:05:00Z", "2026-12-10T19:40:00Z"))):
            d.mkdir(parents=True)
            (d / "verdict.json").write_text(json.dumps({"window": {"start_utc": w[0], "end_utc": w[1]},
                                                        "admissible": True, "violations": []}))
        (run / "measure" / "agentic-c1024" / "admission" / "samples.jsonl.gz").write_bytes(b"")
        (run / "load-window" / "samples.jsonl").write_text("")
        out = self.tmp / "post.json"
        done = subprocess.run(["bash", str(HERE / "post.sh"), str(self.tk), str(run), str(out), "/lease-status.txt"],
                              capture_output=True, text=True, check=True,
                              env={**self.env, "POST_ACTIVITY_ARGS": "--own-kfd all"})
        self.assertIn("verdict load-window 2026-12-10T18:00:00Z 2026-12-10T18:04:00Z admissible=True violations=0",
                      done.stdout)
        self.assertIn("verdict agentic-c1024 ", done.stdout)
        argv = json.loads(out.read_text())["argv"]
        self.assertIn(f"{run}/measure/agentic-c1024/admission/samples.jsonl.gz", argv)
        self.assertIn("job=2026-12-10T18:00:00Z,2026-12-10T19:40:00Z", argv)
        self.assertEqual(argv[argv.index("--host-mem") + 1], "/lease-status.txt")
        self.assertEqual(argv[argv.index("--own-kfd") + 1], "all")
        self.assertIn("vram peak GiB per GPU: 250.0 252.5 [250.0, 252.5]", done.stdout)
        self.assertIn("min free GiB (287.98 - peak): 38.0 35.5 [35.5, 38.0]", done.stdout)
        self.assertIn("KFD evicted s per GPU: 1.5 0.0 (sum 1.5)", done.stdout)


if __name__ == "__main__":
    unittest.main()
