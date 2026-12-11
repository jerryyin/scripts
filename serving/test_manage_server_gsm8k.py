"""manage_server.py's GSM8K clients read openai/gsm8k at a pinned revision: TokenSpeed's eval configuration names
the dataset only, so EvalScope resolved `main` at run time (round 14's r14-corr-ep4 read 740312ad). No GPU, no
server. AMD_TRACKING_ROOT names the amd-tracking checkout manage_server.py needs; without it every test is skipped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMD = os.environ.get("AMD_TRACKING_ROOT")

EVAL_CONFIG = """\
eval:
  command: >-
    HF_HOME=${RUNNER_TEMP:-/tmp}/hf-eval-cache
    /tmp/evalscope-perf/bin/evalscope eval
    --model deepseek-ai/DeepSeek-V4.1-Flash-1017
    --api-url http://127.0.0.1:8000/v1
    --datasets gsm8k
    --dataset-hub huggingface
    --dataset-args '{"gsm8k":{"dataset_id":"openai/gsm8k"}}'
    --eval-batch-size 32
"""


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class Gsm8kRevisionTest(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("manage_server_port", HERE / "manage_server.py")
        self.m = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(self.m)

    def dataset_args(self, command: str) -> dict:
        words = shlex.split(command)
        return json.loads(words[words.index("--dataset-args") + 1])

    def test_the_eval_command_reads_the_pinned_revision(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            config = Path(name) / "gsm8k.yaml"
            config.write_text(EVAL_CONFIG)
            default = self.m.gsm8k_command(config, Path("/venv/bin/evalscope"), "served", Path(name) / "out",
                                           Path(name) / "tmp")
            other = self.m.gsm8k_command(config, Path("/venv/bin/evalscope"), "served", Path(name) / "out",
                                         Path(name) / "tmp", "b" * 40)
        self.assertEqual(self.dataset_args(default),
                         {"gsm8k": {"dataset_id": "openai/gsm8k", "dataset_revision": self.m.GSM8K_DATASET_REVISION}})
        self.assertEqual(self.dataset_args(other)["gsm8k"]["dataset_revision"], "b" * 40)
        self.assertIn("--dataset-dir", shlex.split(default))

    def test_a_command_without_dataset_args_gets_them_for_its_datasets(self) -> None:
        words = ["evalscope", "eval", "--datasets", "gsm8k", "mmlu", "--eval-batch-size", "4"]
        pinned = self.m.pinned_dataset_args(words, "c" * 40)
        self.assertEqual(json.loads(pinned[-1]), {"gsm8k": {"dataset_revision": "c" * 40},
                                                  "mmlu": {"dataset_revision": "c" * 40}})
        with self.assertRaises(ValueError):
            self.m.pinned_dataset_args(["evalscope", "eval"], "c" * 40)

    def test_a_configuration_names_only_a_full_revision_on_a_gsm8k_client(self) -> None:
        base = {"schema_version": 1, "model": "m", "gpu_count": 1, "recipe": "r.sh", "recipe_env": {},
                "served_model_name": "s"}
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "c.json"
            for client, ok in ((
                {"name": "g", "kind": "gsm8k", "eval_config": "x.yaml", "dataset_revision": "a" * 40}, True), (
                {"name": "g", "kind": "gsm8k", "eval_config": "x.yaml", "dataset_revision": "main"}, False), (
                {"name": "s", "kind": "smoke", "dataset_revision": "a" * 40}, False)):
                path.write_text(json.dumps({**base, "clients": [client]}))
                with self.subTest(client=client):
                    if ok:
                        self.m.load_serving_config(path)
                    else:
                        with self.assertRaisesRegex(ValueError, "dataset_revision"):
                            self.m.load_serving_config(path)

    def test_a_gsm8k_client_whose_eval_config_is_missing_is_refused_by_name(self) -> None:
        """--emit-job of a GSM8K client whose eval_config is not under --tokenspeed-source ends in a ValueError
        naming the client and the path (round 0002 of dsv41-mi355-dep8-main-baseline: 408 capture emissions ended
        in open()'s FileNotFoundError traceback); with the file there the job is emitted."""
        config = (Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash/tp4-fp8.json")
        relative = next(c["eval_config"] for c in json.loads(config.read_text())["clients"] if c["name"] == "gsm8k-1")
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory(dir="/tmp") as name:
            tmp = Path(name)
            argv = [sys.executable, str(HERE / "manage_server.py"), "run", "--config", str(config), "--model-path",
                    "/m", "--tokenspeed-source", str(tmp / "ts"), "--inferencex", str(tmp / "infx"), "--run-dir",
                    str(tmp / "run"), "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", "--client-venv",
                    str(tmp / "venv"), "--client", "gsm8k-1"]
            (tmp / "ts").mkdir()
            done = subprocess.run(argv, env=env, text=True, capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(done.stderr.strip().splitlines()[-1],
                             f"ValueError: client gsm8k-1: eval_config {relative} is not a file under "
                             f"--tokenspeed-source {tmp / 'ts'}")
            self.assertNotIn("FileNotFoundError", done.stderr)
            (tmp / "ts" / relative).parent.mkdir(parents=True)
            (tmp / "ts" / relative).write_text(EVAL_CONFIG)
            # the emitted job records the source's commit: a one-commit repository stands in for TokenSpeed
            git = ["git", "-C", str(tmp / "ts"), "-c", "user.name=t", "-c", "user.email=t@t"]
            for words in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "eval config"]):
                subprocess.run(git + words, check=True, capture_output=True)
            done = subprocess.run(argv, env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"--measure-tool {tmp / 'ts' / relative}", (tmp / "job.sh").read_text())


if __name__ == "__main__":
    unittest.main()
