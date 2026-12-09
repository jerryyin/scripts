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
