"""manage_server.py's GSM8K clients read openai/gsm8k at a pinned revision: TokenSpeed's eval configuration names
the dataset only, so EvalScope resolved `main` at run time (round 14's r14-corr-ep4 read 740312ad). The client step
first pins the dataset in the client's Hugging Face cache (gsm8k-dataset-pin) and runs EvalScope with HF_HUB_OFFLINE=1
(GSM8K_PIN_RULE; r2-trace of dsv41-mi355-dep8-token-time lost both clients to the Hub's 429). No GPU, no server, no
network: the pinned caches are fixtures written offline. AMD_TRACKING_ROOT names the amd-tracking checkout
manage_server.py needs; without it every test but AmdTrackingFreeCommandsTest is skipped, and the pin's tests
need the datasets library.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMD = os.environ.get("AMD_TRACKING_ROOT")
REV = "740312add88f781978c0658806c59bc2815b9866"
OTHER = "1" * 40

SHORT_TMPDIR_BYTES = 54


def short_tmpdir() -> str:
    """The directory a test makes an emitted job's TMPDIR in: SERVING_TEST_TMPDIR when set, else the caller's TMPDIR
    when it is short (at most SHORT_TMPDIR_BYTES: the round loop's /tmp/lrl-<id> link, inside the worker's write roots),
    else /tmp. The job's SMG_ZMQ_SOCKET_DIR below it (TMPDIR/tmpXXXXXXXX/smg-zmq-PORT, 26 bytes more) must stay within
    the 80 bytes the job allows (r3-gsm8k-pin: dir="/tmp" was outside a worker's write roots)."""
    own = os.environ.get("SERVING_TEST_TMPDIR")
    if own:
        return own
    tmp = tempfile.gettempdir()
    return tmp if len(tmp) <= SHORT_TMPDIR_BYTES else "/tmp"

try:
    import datasets  # noqa: F401 - the pin's offline load reads a datasets cache
    DATASETS = True
except ImportError:
    DATASETS = False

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
        with tempfile.TemporaryDirectory(dir=short_tmpdir()) as name:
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

    def test_the_emitted_gsm8k_step_pins_the_dataset_then_runs_evalscope_offline(self) -> None:
        """GSM8K_PIN_RULE: the client step runs gsm8k-dataset-pin in the EvalScope venv's python with the client's
        RUNNER_TEMP and HF_HOME, then EvalScope with HF_HUB_OFFLINE=1; the emitted record names the pin record."""
        config = (Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash/tp4-fp8.json")
        relative = next(c["eval_config"] for c in json.loads(config.read_text())["clients"] if c["name"] == "gsm8k-1")
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory(dir=short_tmpdir()) as name:
            tmp = Path(name)
            (tmp / "ts" / relative).parent.mkdir(parents=True)
            (tmp / "ts" / relative).write_text(EVAL_CONFIG)
            git = ["git", "-C", str(tmp / "ts"), "-c", "user.name=t", "-c", "user.email=t@t"]
            for words in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "eval config"]):
                subprocess.run(git + words, check=True, capture_output=True)
            done = subprocess.run(
                [sys.executable, str(HERE / "manage_server.py"), "run", "--config", str(config), "--model-path", "/m",
                 "--tokenspeed-source", str(tmp / "ts"), "--inferencex", str(tmp / "infx"), "--run-dir",
                 str(tmp / "run"), "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", "--client-venv",
                 str(tmp / "venv"), "--client", "gsm8k-1"], env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            client = next(c for c in json.loads(done.stdout)["clients"] if c["name"] == "gsm8k-1")
            run = (tmp / "run").resolve()  # the run directory is recorded resolved
            out = run / "gsm8k-1"
            environment = (f"RUNNER_TEMP={run / 'gsm8k-cache'} "
                           'HF_HOME="${HF_HOME:-$RUNNER_TEMP/hf-eval-cache}"')
            self.assertIn(f"{environment} {tmp / 'venv' / 'bin' / 'python'} {HERE / 'manage_server.py'} "
                          f"gsm8k-dataset-pin --dataset openai/gsm8k --config main --revision {REV} "
                          f"--output {out / 'gsm8k-1.dataset.json'} && {environment} HF_HUB_OFFLINE=1 "
                          f"{tmp / 'venv' / 'bin' / 'evalscope'} eval", job)
            self.assertEqual(client["dataset_pin"], str(out / "gsm8k-1.dataset.json"))
            self.assertEqual(client["dataset_revision"], REV)

    def test_the_client_eval_batch_size_replaces_the_eval_configs(self) -> None:
        """GSM8K_BATCH_RULE: --client-eval-batch-size gsm8k-1=N gives gsm8k-1 EvalScope's --eval-batch-size N in place
        of the eval configuration's 32 (gsm8k-2 keeps 32); the emitted record and the job header name it; a client that
        is not a gsm8k client, or N not a positive integer, is refused."""
        config = (Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash/tp4-fp8.json")
        relative = next(c["eval_config"] for c in json.loads(config.read_text())["clients"] if c["name"] == "gsm8k-1")
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryDirectory(dir=short_tmpdir()) as name:
            tmp = Path(name)
            (tmp / "ts" / relative).parent.mkdir(parents=True)
            (tmp / "ts" / relative).write_text(EVAL_CONFIG)
            git = ["git", "-C", str(tmp / "ts"), "-c", "user.name=t", "-c", "user.email=t@t"]
            for words in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "eval config"]):
                subprocess.run(git + words, check=True, capture_output=True)
            argv = [sys.executable, str(HERE / "manage_server.py"), "run", "--config", str(config), "--model-path",
                    "/m", "--tokenspeed-source", str(tmp / "ts"), "--inferencex", str(tmp / "infx"), "--run-dir",
                    str(tmp / "run"), "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", "--client-venv",
                    str(tmp / "venv"), "--client", "gsm8k-1", "--client", "gsm8k-2"]
            done = subprocess.run(argv + ["--client-eval-batch-size", "gsm8k-1=1024"], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            record = json.loads(done.stdout)
            clients = {c["name"]: c for c in record["clients"]}
            self.assertEqual(clients["gsm8k-1"]["eval_batch_size"], 1024)
            self.assertNotIn("eval_batch_size", clients["gsm8k-2"])
            self.assertEqual(record["client_eval_batch_size_overrides"], {"gsm8k-1": 1024})
            self.assertIn("gsm8k-1 EvalScope --eval-batch-size 1024 (--client-eval-batch-size)", job)
            self.assertEqual(job.count("--eval-batch-size 1024"), 2)  # the header's clients line and the command
            self.assertEqual(job.count("--eval-batch-size 32"), 1)
            for bad in ("smoke=64", "gsm8k-1=0", "gsm8k-1=x"):
                with self.subTest(bad=bad):
                    done = subprocess.run(argv + ["--client-eval-batch-size", bad], env=env, text=True,
                                          capture_output=True)
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn("--client-eval-batch-size", done.stderr)
        words = ["evalscope", "eval", "--datasets", "gsm8k"]
        self.assertEqual(self.m.gsm8k_batch_words(words, 8), words + ["--eval-batch-size", "8"])
        self.assertEqual(self.m.gsm8k_batch_words(words + ["--eval-batch-size", "32"], 8), words + ["--eval-batch-size", "8"])

    def test_an_eval_command_not_reading_the_hub_is_not_pinned(self) -> None:
        """Without --dataset-hub huggingface (EvalScope's default is ModelScope) or with another dataset beside
        gsm8k the command is the one before GSM8K_PIN_RULE; without a pin path it is unchanged too."""
        with tempfile.TemporaryDirectory() as name:
            config = Path(name) / "gsm8k.yaml"
            plain = self.m.gsm8k_command
            for text in (EVAL_CONFIG.replace("    --dataset-hub huggingface\n", ""),
                         EVAL_CONFIG.replace('{"gsm8k":{"dataset_id":"openai/gsm8k"}}',
                                             '{"gsm8k":{"dataset_id":"openai/gsm8k"},"mmlu":{}}')):
                config.write_text(text)
                with self.subTest(text=text):
                    args = (config, Path("/venv/bin/evalscope"), "served", Path(name) / "out", Path(name) / "tmp")
                    self.assertEqual(plain(*args, pin=Path(name) / "out" / "g.dataset.json"), plain(*args))
                    self.assertNotIn("HF_HUB_OFFLINE", plain(*args))
            config.write_text(EVAL_CONFIG)
            args = (config, Path("/venv/bin/evalscope"), "served", Path(name) / "out", Path(name) / "tmp")
            self.assertNotIn("gsm8k-dataset-pin", plain(*args))
            self.assertIn("gsm8k-dataset-pin", plain(*args, pin=Path(name) / "out" / "g.dataset.json"))


@unittest.skipUnless(AMD and DATASETS, "set AMD_TRACKING_ROOT to an amd-tracking checkout; needs datasets")
class Gsm8kDatasetPinTest(unittest.TestCase):
    """gsm8k-dataset-pin over a fixture Hugging Face cache: the hub snapshot and the datasets library's cache of
    openai/gsm8k's `main` configuration, as an online load of the revision leaves them (2 test and 3 train rows)."""

    def cache(self, home: Path, revisions=(REV,), main: str | None = None) -> Path:
        from datasets import DatasetInfo, Features, SplitDict, SplitInfo, Value
        from datasets.arrow_writer import ArrowWriter

        repo = home / "hub" / "datasets--openai--gsm8k"
        (repo / "snapshots" / REV / "main").mkdir(parents=True)
        (repo / "snapshots" / REV / "main" / "test-00000-of-00001.parquet").write_text("")
        if main is not None:
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(main)
        features = Features({"question": Value("string"), "answer": Value("string")})
        for at, revision in enumerate(revisions):
            directory = home / "datasets" / "openai___gsm8k" / "main" / "0.0.0" / revision
            directory.mkdir(parents=True)
            splits = SplitDict(dataset_name="gsm8k")
            for split, rows in (("test", 2), ("train", 3)):
                with ArrowWriter(features=features, path=str(directory / f"gsm8k-{split}.arrow")) as writer:
                    for row in range(rows):
                        writer.write({"question": f"q{row}", "answer": f"a #### {row}"})
                    writer.finalize()
                splits.add(SplitInfo(name=split, num_examples=rows, dataset_name="gsm8k"))
            DatasetInfo(features=features, builder_name="parquet", dataset_name="gsm8k", config_name="main",
                        splits=splits).write_to_directory(str(directory))
            os.utime(directory, (1_000_000 + at, 1_000_000 + at))  # the last revision is the newest
        return repo

    def pin(self, home: Path, offline: bool = True) -> subprocess.CompletedProcess:
        env = {key: value for key, value in os.environ.items() if not key.startswith(("HF_", "HUGGINGFACE_"))}
        env.update({"AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": str(home),
                    # a Hub that refuses every connection: a pin that reads it fails
                    "HF_ENDPOINT": "http://127.0.0.1:9"})
        if offline:
            env["HF_HUB_OFFLINE"] = "1"
        return subprocess.run([sys.executable, str(HERE / "manage_server.py"), "gsm8k-dataset-pin", "--revision", REV,
                               "--output", str(home / "pin.json")], env=env, text=True, capture_output=True)

    def test_the_offline_pin_reads_the_pinned_cache(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            home = Path(name).resolve()
            repo = self.cache(home)
            done = self.pin(home)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads((home / "pin.json").read_text())
            directory = str(home / "datasets" / "openai___gsm8k" / "main" / "0.0.0" / REV)
            self.assertEqual((record["dataset"], record["config"], record["revision"], record["offline"]),
                             ("openai/gsm8k", "main", REV, True))
            self.assertEqual(record["rows"], {"test": 2, "train": 3})
            self.assertEqual(record["datasets_cache"], {"test": directory, "train": directory})
            self.assertEqual(record["snapshot"], str(repo / "snapshots" / REV))
            self.assertTrue(record["main_written"])
            self.assertEqual((repo / "refs" / "main").read_text(), REV)

    def test_online_a_complete_cache_is_not_fetched_again(self) -> None:
        """Online the pin checks the cache offline first: a complete one never reaches the Hub (here a refusing
        endpoint), and the record says so."""
        with tempfile.TemporaryDirectory() as name:
            home = Path(name).resolve()
            self.cache(home, main=REV)
            done = self.pin(home, offline=False)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads((home / "pin.json").read_text())
            self.assertEqual((record["fetched"], record["check_before"], record["main_written"]), (False, None, False))
            self.assertEqual(record["rows"], {"test": 2, "train": 3})

    def test_the_pin_refuses_another_commit_and_an_incomplete_cache(self) -> None:
        for case, reason in (("main", f"names {OTHER}, not {REV}"),
                             ("older", "holds another commit of main"),
                             ("newer", f"is not the revision {REV}'s"),
                             ("no-datasets", "datasets cache: ConnectionError"),
                             ("online-no-datasets", f"openai/gsm8k at {REV}: ")):  # an unreachable Hub
            with self.subTest(case=case), tempfile.TemporaryDirectory() as name:
                home = Path(name).resolve()
                revisions = {"older": (OTHER, REV), "newer": (REV, OTHER)}.get(case, (REV,))
                repo = self.cache(home, revisions, main=OTHER if case == "main" else None)
                if case.endswith("no-datasets"):
                    shutil.rmtree(home / "datasets")
                done = self.pin(home, offline=not case.startswith("online"))
                self.assertEqual(done.returncode, 4, done.stderr)
                self.assertIn(reason, done.stderr)
                self.assertFalse((home / "pin.json").exists())
                if case == "main":
                    self.assertEqual((repo / "refs" / "main").read_text(), OTHER)  # not rewritten



@unittest.skipUnless(AMD and shutil.which("uv"), "set AMD_TRACKING_ROOT to an amd-tracking checkout; needs uv")
class ClientVenvCheckTest(unittest.TestCase):
    """CLIENT_VENV_CHECK_RULE (r1-data): the emitted job's freeze-equals-lock check as a subcommand, on a venv uv makes
    offline (no packages, so its freeze is empty)"""

    def test_equal_and_differing_locks(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            subprocess.run(["uv", "venv", "-q", str(tmp / "venv")], check=True, capture_output=True)
            (tmp / "empty.lock").write_text("")
            (tmp / "one.lock").write_text("evalscope==1.11.1\n")
            run = lambda lock: subprocess.run(
                [sys.executable, str(HERE / "manage_server.py"), "client-venv-check", "--venv", str(tmp / "venv"),
                 "--lock", str(tmp / lock)], text=True, capture_output=True)
            done = run("empty.lock")
            self.assertEqual((done.returncode, done.stdout), (0, "client venv freeze equals the lock\n"), done.stderr)
            done = run("one.lock")
            self.assertEqual((done.returncode, done.stdout), (4, "client venv differs from the lock\n"))
            self.assertIn("-evalscope==1.11.1", done.stderr.splitlines())
        # the job template keeps its own check
        self.assertIn('frozen() { diff <(NO_COLOR=1 uv_ pip freeze --python "$VENV/bin/python" 2>/dev/null | sort) '
                      '<(sort "$LOCK") >/dev/null; }', (HERE / "manage_server.py").read_text())



class AmdTrackingFreeCommandsTest(unittest.TestCase):
    """AMD_TRACKING_FREE_COMMANDS: infx-dataset-pin, gsm8k-dataset-pin and client-venv-check read nothing of
    amd-tracking and run without AMD_TRACKING_ROOT (each was refused with "set AMD_TRACKING_ROOT ...; every command
    needs it"); every other command still needs it. No network: each stops at its own first check."""

    def run_port(self, *words: str, tmp: Path) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HOME=str(tmp / "hf"), HF_HUB_OFFLINE="1")
        return subprocess.run([sys.executable, str(HERE / "manage_server.py"), *words], text=True,
                              capture_output=True, env=env, cwd=tmp)

    def test_free_commands_run_without_amd_tracking_root(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp / "one.lock").write_text("evalscope==1.11.1\n")
            done = self.run_port("client-venv-check", "--venv", str(tmp / "no-venv"), "--lock", str(tmp / "one.lock"),
                                 tmp=tmp)
            self.assertEqual((done.returncode, done.stdout), (4, "client venv differs from the lock\n"), done.stderr)
            done = self.run_port("gsm8k-dataset-pin", "--revision", "main", "--output", str(tmp / "pin.json"), tmp=tmp)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("gsm8k-dataset-pin: --revision main is not a full 40-hex commit", done.stderr)
            # an InferenceX stand-in whose corpus choice refuses: the pin reached its own first step
            traces = tmp / "infx" / "inferencex-e2e" / "infx" / "bench" / "agentic"
            traces.mkdir(parents=True)
            for d in (traces.parent.parent, traces.parent, traces):
                (d / "__init__.py").write_text("")
            (traces / "traces.py").write_text("def resolve(prefix, override):\n    raise ValueError('stand-in')\n")
            done = self.run_port("infx-dataset-pin", "--inferencex", str(tmp / "infx"), "--revision", REV,
                                 "--output", str(tmp / "infx.json"), tmp=tmp)
            self.assertEqual((done.returncode, done.stderr), (4, "infx-dataset-pin: stand-in\n"))
            for words in (("status", "--state-file", str(tmp / "state.json")), ("--help",),
                          ("--help", "client-venv-check")):
                done = self.run_port(*words, tmp=tmp)
                self.assertEqual(done.returncode, 1, words)
                self.assertIn("manage_server.py: set AMD_TRACKING_ROOT", done.stderr, words)
                self.assertIn("every command but infx-dataset-pin, gsm8k-dataset-pin, client-venv-check, tree-check, "
                              "host-memory-check needs it", done.stderr, words)

if __name__ == "__main__":
    unittest.main()
