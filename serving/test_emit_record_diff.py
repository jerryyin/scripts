"""emit_record_diff.py: an emit record's recipe argv and server_env against a reference's, per-run paths masked.
No GPU, no server: synthetic emit records shaped as manage_server.py run --config --emit-job writes them."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "emit_record_diff.py"


def record(path: Path, wd: str, extra: list[str] = (), env: dict | None = None, clients=None) -> str:
    argv = ["python3", "-m", "tokenspeed.serve", "--chunked-prefill-size", "32768",
            "--memory-watchdog-dir", wd, *extra]
    server_env = {"RECIPE_MEMORY_WATCHDOG_DIR": wd, "RECIPE_GPU_MEMORY_UTILIZATION": "0.75", **(env or {})}
    path.write_text(json.dumps({"recipe_argv": {"argv": argv}, "server_env": server_env,
                                "clients": clients or [{"name": "smoke"}]}))
    return str(path)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


class EmitRecordDiff(unittest.TestCase):
    def test_same_but_the_masked_directory_and_a_changed_word(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/runs/hour1/wd")
            same = record(d / "same.json", "/runs/hour/wd",
                          clients=[{"name": "agentic-c1024", "env": {"DURATION": "3600", "OTHER": "x"}}])
            other = record(d / "other.json", "/runs/short/wd", ["--torch-memory-reserve-gib", "20"],
                           {"RECIPE_TORCH_MEMORY_RESERVE_GIB": "20"})
            unmasked = run(ref, same)
            self.assertEqual(unmasked.returncode, 1)
            done = run(ref, same, "--mask-env", "RECIPE_MEMORY_WATCHDOG_DIR")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("same as", done.stdout)
            self.assertIn("agentic-c1024 {'DURATION': '3600'}", done.stdout)
            done = run(ref, same, other, "--mask-env", "RECIPE_MEMORY_WATCHDOG_DIR", "--json")
            self.assertEqual(done.returncode, 1)
            res = json.loads(done.stdout)
            self.assertTrue(res[same]["same"])
            self.assertEqual(res[other]["argv_changes"], ["+ --torch-memory-reserve-gib", "+ 20"])
            self.assertEqual(res[other]["server_env_differs"], ["RECIPE_TORCH_MEMORY_RESERVE_GIB"])

    def test_mask_path_and_regex_then_text_diffs_of_env_and_job(self) -> None:
        """Two requests' records differ only by their directories and TMPDIR links: --mask-path and --mask-re make
        argv, server_env and client env equal; --text-diff compares the .env and job.job companions after the same
        masks, and a real change there is a unified-diff line and exit 1."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/cache/r2-trace5/wd", ["--log", "/tmp/lrl-0a1b/x"],
                         clients=[{"name": "agentic-c1024", "env": {"AIPERF_EXTRA_INPUTS": "/cache/r2-trace5/in"}}])
            new = record(d / "new.json", "/cache/r3-trace3/trace/wd", ["--log", "/tmp/lrl-ff99/x"],
                         clients=[{"name": "agentic-c1024", "env": {"AIPERF_EXTRA_INPUTS": "/cache/r3-trace3/trace/in"}}])
            masks = ["--mask-path", "/cache/r2-trace5/=<REQ>/", "--mask-path", "/cache/r3-trace3/trace/=<REQ>/",
                     "--mask-re", "/tmp/lrl-[0-9a-f]*=<TMP>"]
            self.assertEqual(run(ref, new).returncode, 1)
            done = run(ref, new, *masks, "--json")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            res = json.loads(done.stdout)[new]
            self.assertTrue(res["same"])
            self.assertEqual(res["clients"][0]["env"], {"AIPERF_EXTRA_INPUTS": "<REQ>/in"})
            (d / "ref.env").write_text("A=/cache/r2-trace5/x\nT=/tmp/lrl-0a1b\nTOKENSPEED_X=1\n")
            (d / "new.env").write_text("A=/cache/r3-trace3/trace/x\nT=/tmp/lrl-ff99\nTOKENSPEED_X=1\n")
            (d / "ref.job").write_text("#!/bin/bash\ncd /cache/r2-trace5/job\nrun --port 29300\n")
            (d / "new.job").write_text("#!/bin/bash\ncd /cache/r3-trace3/trace/job\nrun --port 29380\n")
            pairs = ["--text-diff", str(d / "ref.env"), str(d / "new.env"),
                     "--text-diff", str(d / "ref.job"), str(d / "new.job")]
            done = run(ref, new, *masks, *pairs)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn(f"== text {d / 'ref.env'} -> {d / 'new.env'}: same", done.stdout)
            self.assertIn(f"== text {d / 'ref.job'} -> {d / 'new.job'}: differs", done.stdout)
            self.assertIn("  -run --port 29300\n  +run --port 29380\n", done.stdout)
            self.assertNotIn("cd ", done.stdout)  # the masked directory line is equal
            js = json.loads(run(ref, new, *masks, *pairs, "--json").stdout)
            self.assertEqual(js["text_diffs"][f"{d / 'ref.env'} -> {d / 'new.env'}"], [])
            self.assertEqual(js["text_diffs"][f"{d / 'ref.job'} -> {d / 'new.job'}"][2:],
                             ["@@ -3 +3 @@", "-run --port 29300", "+run --port 29380"])
            self.assertEqual(run(ref, new, "--mask-path", "nothing").returncode, 2)
            self.assertEqual(run(ref, new, "--mask-re", "(=x").returncode, 2)
            self.assertEqual(run(ref, new, "--text-diff", str(d / "ref.env"), str(d / "missing.env")).returncode, 2)

    def test_refuses_a_file_that_is_no_emit_record(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/wd")
            (d / "run.json").write_text(json.dumps({"status": "ok"}))
            done = run(ref, str(d / "run.json"))
            self.assertEqual(done.returncode, 2)
            self.assertIn("not an emit record", done.stderr)
            self.assertEqual(run(ref).returncode, 2)  # no RECORD


if __name__ == "__main__":
    unittest.main()
