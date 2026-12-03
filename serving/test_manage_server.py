"""The toolkit port of amd-tracking's manage_server.py. No GPU, no server.

- amd-tracking's own manage_server tests pass with the port in the original's place (a `git archive` copy of
  the AMD_TRACKING_ROOT checkout with serving/manage_server.py over skills/inference_engine/benchmark/scripts/):
  the port keeps the original's behaviour there.
- From the toolkit, --recipe-root serves this directory's reference recipes: the two serving configurations
  emit jobs that start no `ts`, export AMD_TRACKING_ROOT, scrape the engine's own /metrics with its prefix and
  record the toolkit checkout; an infx-agentic client whose framework is not the recipe's engine is refused.
AMD_TRACKING_ROOT names the amd-tracking checkout (lightseekorg/amd-tracking, 312e8f3099daeebd3105280acee3369d1f104b16
or later); without it every test is skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIGS = HERE / "config" / "deepseek-v4.1-flash"
# amd-tracking's tests of manage_server.py (test_tools.py), as selected for the port's check.
ORIGINAL_TESTS = "server_manager or infx_acceptance or pythonpath or tokenspeed_source or client_stops"


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class ManageServerPortTest(unittest.TestCase):
    def emit(self, tmp: Path, config: str, *extra: str, root: Path | None = HERE / "recipes") -> subprocess.CompletedProcess:
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        argv = [sys.executable, str(PORT), "run", "--config", str(CONFIGS / config), "--model-path", "/m",
                "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"),
                "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", *extra]
        if root is not None:
            argv += ["--recipe-root", str(root)]
        return subprocess.run(argv, env=env, text=True, capture_output=True)

    def test_reference_configurations_emit_jobs(self) -> None:
        cases = {
            "agentic-vllm-dp2-umbp-c256.json": ("vllm", "smoke-agentic-c256", "vllm-dspark5-dp2.sh", "/health"),
            # The Model Gateway's /health is 200 before its worker registration ends; /readiness waits for it.
            "agentic-sglang-dp2tp2-c64.json": ("sglang", "smoke-agentic-c64", "sglang-dspark5-dp2tp2.sh", "/readiness"),
        }
        for config, (engine, client, recipe, health) in cases.items():
            with self.subTest(config=config), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                done = self.emit(tmp, config, "--client", "smoke", "--client", client)
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual(meta["engine"], engine)
                self.assertEqual(meta["attention_dp"], 2)
                self.assertEqual(Path(meta["recipe"]), HERE / "recipes" / "deepseek-v4.1-flash" / recipe)
                self.assertEqual(meta["recipe_argv"]["metrics_url"], "http://127.0.0.1:32301/metrics")
                agentic = next(c for c in meta["clients"] if c["name"] == client)
                self.assertEqual(agentic["env"]["AIPERF_SERVER_METRICS_URLS"], "http://127.0.0.1:32301/metrics")
                self.assertEqual(agentic["env"]["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"], f"{engine}:")
                self.assertEqual(agentic["env"]["FRAMEWORK"], engine)
                job = (tmp / "job.sh").read_text()
                self.assertNotIn("TS_BIN:?", job)
                self.assertIn(f"# {engine} recipe: it starts no ts", job)
                self.assertIn(f"export AMD_TRACKING_ROOT={Path(AMD).resolve()}", job)
                self.assertIn(f"--measure-repo serving-tools={HERE}", job)
                self.assertIn(f"--health-url http://127.0.0.1:32300{health}", job)
                self.assertIn(f"--engine {engine} --output", job)
                self.assertIn(f"exec python3 {PORT} run", job)

    def test_the_vllm_dp2_configuration_runs_end_to_end_on_a_stand_in_engine(self) -> None:
        """run --config --execute: the recipe's UMBP service, engine and router start (a stand-in Python answers
        HTTP), the smoke client goes through the router, and the stop leaves the server group empty."""
        sys.path.insert(0, str(HERE))
        try:
            from test_reference_recipes import FAKE_PYTHON, free_port
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc, drm = tmp / "topology", tmp / "processes", tmp / "proc", tmp / "drm"
            for path in (topology, processes, proc, drm):
                path.mkdir()
            for ordinal in range(8):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            mori = tmp / "mori"
            mori.mkdir()
            (mori / "umbp_standalone_server").write_text(
                "#!/usr/bin/env bash\necho \"umbp $1 capacity=$UMBP_DRAM_CAPACITY\" >> \"$FAKE_LOG\"\n"
                "echo '[StandaloneServer] listening'\nexec sleep 300\n")
            (mori / "umbp_standalone_server").chmod(0o755)
            python = tmp / "python"
            python.write_text(FAKE_PYTHON)
            python.chmod(0o755)
            # SERVER_DEFAULTS' gpu_processes_command is the host's `amd-smi process`: a stub first on PATH answers
            # it, so the test queries no GPU.
            stubs = tmp / "bin"
            stubs.mkdir()
            (stubs / "amd-smi").write_text("#!/usr/bin/env bash\necho \"amd-smi stub $*\"\n")
            (stubs / "amd-smi").chmod(0o755)
            port = free_port()
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp),
                   "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}",
                   "VLLM_PYTHON": str(python), "VLLM_ROUTER_PATH": "/opt/router", "FAKE_LOG": str(tmp / "log"),
                   "FAKE_MORI": str(mori), "RECIPE_ENGINE_PORT": str(free_port())}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(CONFIGS / "agentic-vllm-dp2-umbp-c256.json"),
                 "--recipe-root", str(HERE / "recipes"), "--recipe-env", "RECIPE_UMBP_DRAM_BYTES=4096",
                 "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex", str(tmp),
                 "--run-dir", str(tmp / "run"), "--server-port", str(port), "--client", "smoke",
                 "--gpu-ids", "6", "7", "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes),
                 "--proc-root", str(proc), "--drm-root", str(drm), "--gpu-poll-seconds", "0.1",
                 "--gpu-timeout-seconds", "2", "--timeout-seconds", "60", "--execute"],
                env=env, text=True, capture_output=True, timeout=300)
            summary = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(done.returncode, 0, done.stderr[-3000:] + json.dumps(summary)[-3000:])
            self.assertEqual(summary["status"], "ok")
            self.assertEqual([client["rc"] for client in summary["clients"]], [0])
            self.assertTrue(summary["stop"]["process_group_empty"])
            for when in ("gpu_processes_before", "gpu_processes_after"):
                self.assertEqual((summary[when]["command"], summary[when]["output"]),
                                 ("amd-smi process", "amd-smi stub process\n"), summary[when])
            log = (tmp / "log").read_text().splitlines()
            self.assertTrue(log[0].startswith(f"umbp unix://{tmp}/umbp-{port}/standalone.grpc.sock capacity=4096"), log)
            self.assertIn(f"engine {env['RECIPE_ENGINE_PORT']} HIP_VISIBLE_DEVICES=6,7", log)
            self.assertIn("router PYTHONPATH=/opt/router", log)
            recipe = json.loads(summary["records"]["recipe_argv"]["output"].splitlines()[-1])
            self.assertEqual(recipe["service"]["env"]["UMBP_DRAM_CAPACITY"], "4096")

    def test_amd_trackings_tokenspeed_dp2tp2_configurations_emit_jobs(self) -> None:
        """The port emits a TokenSpeed job for amd-tracking's DP2TP2 configurations (default recipe root), whose
        SMG_ZMQ_SOCKET_DIR is below the job's TMPDIR unless the environment sets one."""
        amd_configs = Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash"
        cases = {
            "agentic-dp2tp2-fp8-mixed-gate10-16.json": "agentic-c128",
            "agentic-dp2tp2-fp8-c256-mixed-gate10-16.json": "agentic-c256",
            "agentic-dp2tp2-fp8-c384-slots256-mixed-gate10-16.json": "agentic-c384",
        }
        for config, client in cases.items():
            with self.subTest(config=config), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
                done = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", str(amd_configs / config), "--model-path", "/m",
                     "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir",
                     str(tmp / "run"), "--emit-job", str(tmp / "job.sh"), "--server-port", "32600",
                     "--client", client], env=env, text=True, capture_output=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual((meta["engine"], meta["attention_dp"], meta["server_port"]), ("tokenspeed", 2, 32600))
                job = (tmp / "job.sh").read_text()
                self.assertIn('TS_BIN:?', job)
                subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                block = [line for line in job.splitlines() if "SMG_ZMQ_SOCKET_DIR" in line]
                self.assertEqual(len(block), 4, block)
                script = "log() { echo \"$*\"; }\n" + "\n".join(block[1:]) + '\necho "dir=$SMG_ZMQ_SOCKET_DIR"\n'
                for preset, expected in ((None, f"{tmp}/smg-zmq-32600"), (f"{tmp}/preset", f"{tmp}/preset")):
                    run_env = {"PATH": os.environ["PATH"], "TMPDIR": str(tmp)}
                    if preset:
                        run_env["SMG_ZMQ_SOCKET_DIR"] = preset
                    out = subprocess.run(["bash", "-c", script], env=run_env, text=True, capture_output=True)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn(f"dir={expected}", out.stdout)
                    self.assertTrue(Path(expected).is_dir())
                # refused before its mkdir: nothing is created
                long = subprocess.run(["bash", "-c", script], env={"PATH": os.environ["PATH"], "TMPDIR": "/" + "x" * 90},
                                      text=True, capture_output=True)
                self.assertEqual(long.returncode, 2)

    def test_recipe_root_is_needed_for_a_toolkit_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done = self.emit(Path(name), "agentic-vllm-dp2-umbp-c256.json", root=None)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("is not a file in", done.stderr)

    def test_an_agentic_client_of_another_framework_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            config = json.loads((CONFIGS / "agentic-sglang-dp2tp2-c64.json").read_text())
            for client in config["clients"]:
                if client["kind"] == "infx-agentic":
                    client["framework"] = "vllm"
            (tmp / "cfg").mkdir()
            path = tmp / "cfg" / "c.json"
            path.write_text(json.dumps(config))
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(path), "--recipe-root", str(HERE / "recipes"),
                 "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex", str(tmp),
                 "--run-dir", str(tmp / "run"), "--emit-job", str(tmp / "job.sh")],
                env=env, text=True, capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("is not the recipe's engine sglang", done.stderr)

    def test_without_amd_tracking_it_says_what_to_set(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
        done = subprocess.run([sys.executable, str(PORT), "--help"], env=env, text=True, capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("set AMD_TRACKING_ROOT", done.stderr)

    @unittest.skipUnless(os.environ.get("SERVING_PORT_ORIGINAL_TESTS") == "1",
                         "SERVING_PORT_ORIGINAL_TESTS=1 runs amd-tracking's manage_server tests (about 8 minutes)")
    def test_amd_tracking_tests_pass_with_the_port_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tree = Path(name) / "amd-tracking"
            tree.mkdir()
            archive = subprocess.run(["git", "-C", str(AMD), "archive", "HEAD"], capture_output=True, check=True)
            subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
            shutil.copy(PORT, tree / "skills/inference_engine/benchmark/scripts/manage_server.py")
            env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            done = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 "apps/inference_engine_benchmark/tests/test_tools.py", "-k", ORIGINAL_TESTS],
                cwd=tree, env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stdout[-4000:] + done.stderr[-2000:])
            print(f"amd-tracking test_tools.py -k '{ORIGINAL_TESTS}' with the port: {done.stdout.splitlines()[-1]}")


if __name__ == "__main__":
    unittest.main()
