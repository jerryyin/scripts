"""run --config --emit-job with --env-file: the job sources every --env-file before its recipe runs, so an export the
recipe refuses (TOKENSPEED_DSV41_KV_E4M3 without RECIPE_KV_E4M3=on) is refused at emission, naming the file, instead of
at job start inside the lease; an export the recipe accepts emits the job as before. No GPU, no server.
AMD_TRACKING_ROOT names the amd-tracking checkout (manage_server.py imports it); without it every test is skipped."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIG = "agentic-dp2tp2-fp8-mixed-gate10-16.json"  # amd-tracking's DP2TP2 C=128 configuration


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class EnvFileEmissionTest(unittest.TestCase):
    def emit(self, tmp: Path, env_text: str | None, *extra: str) -> subprocess.CompletedProcess:
        config = Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash" / CONFIG
        env = {key: value for key, value in os.environ.items() if not key.startswith("TOKENSPEED_DSV41_")}
        env.update({"AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"})
        argv = [sys.executable, str(PORT), "run", "--config", str(config), "--model-path", "/m", "--tokenspeed-source",
                str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job",
                str(tmp / "job.sh"), "--server-port", "32600", "--client", "smoke", "--recipe-root",
                str(HERE / "recipes"), *extra]
        if env_text is not None:
            (tmp / "job.env").write_text(env_text)
            argv += ["--env-file", str(tmp / "job.env")]
        return subprocess.run(argv, env=env, text=True, capture_output=True)

    def test_an_export_the_recipe_refuses_is_refused_at_emission(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()  # the job names resolved paths; TMPDIR may be a symlink
            done = self.emit(tmp, "export TS_BIN=/x/ts\nexport TOKENSPEED_DSV41_KV_E4M3=1\n")
            self.assertNotEqual(done.returncode, 0, done.stdout)
            self.assertIn(f"--env-file {tmp / 'job.env'}", done.stderr)
            self.assertIn("TOKENSPEED_DSV41_KV_E4M3=1 is set in the caller's environment", done.stderr)
            self.assertIn("RECIPE_KV_E4M3=on", done.stderr)
            self.assertFalse((tmp / "job.sh").exists())

    def test_the_recipe_variant_with_the_same_export_emits(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()  # the job names resolved paths; TMPDIR may be a symlink
            done = self.emit(tmp, "export TOKENSPEED_DSV41_KV_E4M3=1\n", "--recipe-env", "RECIPE_KV_E4M3=on")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue((tmp / "job.sh").is_file())

    def test_an_export_the_recipe_accepts_emits_the_job(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()  # the job names resolved paths; TMPDIR may be a symlink
            # a switch no recipe variable owns (a variable that owns its switch refuses it from the caller's
            # environment, as RECIPE_KV_E4M3=off does TOKENSPEED_DSV41_KV_E4M3)
            done = self.emit(tmp, "export TS_BIN=/x/ts\nexport TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1\n")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(str(tmp / "job.env"), (tmp / "job.sh").read_text())

    def test_the_job_makes_pytorchs_kernel_cache_before_the_server(self) -> None:
        """scope-eval and r18-rect of run 20261230T144710Z-f9355b889c: the ranks raced to make XDG_CACHE_HOME's
        torch/kernels and most ran without PyTorch's kernel cache."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            cache = tmp / "ws" / ".cache"
            done = self.emit(tmp, f"export TS_BIN=/x/ts\nexport XDG_CACHE_HOME={cache}\n")
            self.assertEqual(done.returncode, 0, done.stderr)
            env = {key: value for key, value in os.environ.items()
                   if key not in ("HIP_VISIBLE_DEVICES", "GPU_QUEUE_HIP", "PYTORCH_KERNEL_CACHE_PATH")}
            # Without GPUs the job stops at its GPU check, after the cache is made and before any server.
            ran = subprocess.run(["bash", str(tmp / "job.sh")], env=env, text=True, capture_output=True)
            self.assertNotEqual(ran.returncode, 0, ran.stderr)
            self.assertIn("run under gpu-queue", ran.stderr)
            self.assertTrue((cache / "torch" / "kernels").is_dir())

    def test_sourcing_reports_only_the_files_exports(self) -> None:
        sys.path.insert(0, str(HERE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("manage_server_env_file", PORT)
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as name:
            first, second = Path(name) / "a.env", Path(name) / "b.env"
            first.write_text("export A=1\nB=two\ncd /\n")
            second.write_text("export A=3\n")
            self.assertEqual(module.env_file_exports([first, second]), {"A": "3", "B": "two"})
            second.write_text("return 7\n")
            self.assertIsNone(module.env_file_exports([second]))
            self.assertEqual(module.env_file_exports([]), {})


if __name__ == "__main__":
    unittest.main()
