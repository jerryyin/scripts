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


    def test_env_files_that_differ_by_one_switch(self) -> None:
        """Two job env files that differ by one TOKENSPEED_DSV41_* switch: --env names it (exit 1); the same file
        twice is exit 0; --env-beside reads the <job>.env beside each <job>.emit.json; --mask-env masks a per-run
        path in the files; a file that does not source is exit 2; without an env flag the output is unchanged."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.emit.json", "/runs/a/wd")
            rec = record(d / "rec.emit.json", "/runs/a/wd")
            common = "TMPDIR=/runs/a/tmp\nexport TS_BIN=/envs/x/bin/ts\nexport PATH=/envs/x/bin:$PATH\nTOKENSPEED_DSV41_SELECTED_FP8=1\n"
            (d / "ref.env").write_text(common + "TOKENSPEED_DSV41_KV_E4M3=1\n")
            (d / "rec.env").write_text(common.replace("/runs/a/", "/runs/b/") + "TOKENSPEED_DSV41_PREFILL_FP8=1\n")
            plain = run(ref, rec)
            self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
            self.assertNotIn("env", plain.stdout.replace("server_env", ""))
            self.assertEqual(json.loads(run(ref, rec, "--json").stdout), {rec: {
                "argv_changes": [], "server_env_differs": [], "clients": [{"name": "smoke", "env": {}}], "same": True}})
            same = run(ref, rec, "--env", str(d / "ref.env"), str(d / "ref.env"))
            self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
            self.assertIn("added: none\n  removed: none\n  changed: none", same.stdout)
            done = run(ref, rec, "--env-beside", "--mask-env", "TMPDIR", "--json")
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            env = json.loads(done.stdout)["env_files"]
            self.assertEqual(env, [{"ref": str(d / "ref.env"), "record": str(d / "rec.env"),
                                    "added": {"TOKENSPEED_DSV41_PREFILL_FP8": "1"},
                                    "removed": {"TOKENSPEED_DSV41_KV_E4M3": "1"}, "changed": {}, "same": False}])
            text = run(ref, rec, "--env", str(d / "ref.env"), str(d / "rec.env"))
            self.assertEqual(text.returncode, 1)
            self.assertIn("    TMPDIR: /runs/a/tmp -> /runs/b/tmp", text.stdout)
            self.assertIn("  added:\n    TOKENSPEED_DSV41_PREFILL_FP8=1", text.stdout)
            (d / "empty.env").write_text("")
            added = run(ref, rec, "--env", str(d / "empty.env"), str(d / "ref.env")).stdout  # an exported PATH is kept
            self.assertIn("    TS_BIN=/envs/x/bin/ts\n", added)
            self.assertIn("    PATH=/envs/x/bin:/usr/bin:/bin\n", added)
            (d / "bad.env").write_text("exit 5\n")
            self.assertEqual(run(ref, rec, "--env", str(d / "ref.env"), str(d / "bad.env")).returncode, 2)
            self.assertEqual(run(ref, rec, "--env", str(d / "ref.env"), str(d / "none.env")).returncode, 2)
            (d / "rec.env").unlink()
            self.assertEqual(run(ref, rec, "--env-beside").returncode, 2)


if __name__ == "__main__":
    unittest.main()
