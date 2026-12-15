#!/usr/bin/env python3
"""Checks of soak-rocprof.sh (standard library unittest; no GPU, no rocprofv3). In this directory:

  python3 -m unittest test_soak_rocprof.py

Checked with a stand-in profiling/prof.sh: the windows it asks prof.sh for (the comma-separated seconds as one
space-separated spec, scale 1000), the PROF_TRACE_OUT and PROF_TRACE_EXTRA it hands prof.sh trace, the wrapped
command and its exit status passed through, the refusals (a missing variable, windows prof.sh refuses) before any
trace. With this toolkit's own prof.sh and a rocprofv3 stand-in first on PATH: the rocprofv3 argv of
the run (one msec triplet a window, the trace directory, the command after --).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "soak-rocprof.sh"
TOOLKIT = HERE.parent
PROF = r'''#!/usr/bin/env bash
# prof.sh stand-in: windows prints its arguments as a period (refuses a spec holding "bad"); trace records, then runs
if [ "$1" = windows ]; then
  case "$2" in *bad*) echo "prof.sh windows: refused" >&2; exit 2 ;; esac
  echo "P[$2][$3]"; exit 0
fi
python3 -c 'import json, os, sys; open(os.environ["CALLS"], "a").write(json.dumps({"argv": sys.argv[1:],
  "out": os.environ.get("PROF_TRACE_OUT"), "extra": os.environ.get("PROF_TRACE_EXTRA")}) + "\n")' "$@"
shift; exec "$@"
'''
ROCPROF = r'''#!/usr/bin/env bash
# rocprofv3 stand-in: records its argv, then runs the command after --
python3 -c 'import json, os, sys; open(os.environ["CALLS"], "a").write(json.dumps(sys.argv[1:]) + "\n")' "$@"
while [ "$1" != -- ]; do shift; done; shift; exec "$@"
'''


class SoakRocprofTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.tk = self.root / "tk"
        (self.tk / "profiling").mkdir(parents=True)
        (self.tk / "profiling/prof.sh").write_text(PROF)
        self.calls = self.root / "calls.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_tool(self, *cmd, tk=None, path=None, **env):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("SOAK_", "PROF_"))}
        e.update(CALLS=str(self.calls), SOAK_TK=str(tk or self.tk), SOAK_TRACE_OUT=str(self.root / "ktrace"),
                 SOAK_TRACE_WINDOWS="60:5:1,15:5:30")
        if path:
            e["PATH"] = f"{path}{os.pathsep}{e.get('PATH', '/usr/bin:/bin')}"
        e.update(env)
        e = {k: v for k, v in e.items() if v is not None}
        return subprocess.run(["bash", str(TOOL), *cmd], capture_output=True, text=True, env=e, timeout=60)

    def records(self):
        return [json.loads(x) for x in self.calls.read_text().splitlines()] if self.calls.exists() else []

    def test_trace_of_the_command(self) -> None:
        done = self.run_tool("python3", "-c", "import sys; print('rank ran'); sys.exit(3)")
        self.assertEqual(done.returncode, 3, done.stderr)  # the command's status, through prof.sh trace
        self.assertEqual(done.stdout, "rank ran\n")
        self.assertEqual(self.records(), [{
            "argv": ["trace", "python3", "-c", "import sys; print('rank ran'); sys.exit(3)"],
            "out": str(self.root / "ktrace"),
            "extra": "--disable-signal-handlers true --collection-period-unit msec --collection-period "
                     "P[60:5:1 15:5:30][1000]"}])

    def test_refusals(self) -> None:
        for env, reason in (({"SOAK_TK": ""}, "set SOAK_TK"), ({"SOAK_TRACE_OUT": None}, "set SOAK_TRACE_OUT"),
                            ({"SOAK_TRACE_WINDOWS": ""}, "set SOAK_TRACE_WINDOWS"),
                            ({"SOAK_TRACE_WINDOWS": "60:5:1,bad"}, "prof.sh windows: refused")):
            with self.subTest(env=env):
                done = self.run_tool("true", **env)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn(reason, done.stderr)
                self.assertEqual(self.records(), [])
        done = self.run_tool()
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertIn("usage: soak-rocprof.sh CMD", done.stderr)

    @unittest.skipUnless((TOOLKIT / "profiling/prof.sh").is_file(), "TOOLKIT_DIR (profiling/prof.sh) needed")
    def test_toolkit_prof_sh_rocprofv3_argv(self) -> None:
        stub = self.root / "bin"
        stub.mkdir()
        (stub / "rocprofv3").write_text(ROCPROF)
        (stub / "rocprofv3").chmod(0o755)
        done = self.run_tool("python3", "-c", "print('rank ran')", tk=TOOLKIT, path=stub)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout.endswith("rank ran\n"), done.stdout)  # prof.sh may name its ROCm first
        windows = ["60000:5000:1"] + ["15000:5000:1"] * 30
        self.assertEqual(self.records(), [["--kernel-trace", "--disable-signal-handlers", "true",
                                           "--collection-period-unit", "msec", "--collection-period", *windows,
                                           "-d", str(self.root / "ktrace"), "-o", "%pid%", "--output-format", "csv",
                                           "--", "python3", "-c", "print('rank ran')"]])
        self.assertTrue((self.root / "ktrace").is_dir())
        self.calls.unlink()  # the trace directory exists now: prof.sh refuses a second capture into it
        done = self.run_tool("true", tk=TOOLKIT, path=stub)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("already exists", done.stderr)
        self.assertEqual(self.records(), [])


if __name__ == "__main__":
    unittest.main()
