"""manage_server.py's drift-check clients (dsv41-mi355-dep8-rebuild-on-main r1-drift section 6): an aiperf-dataset
client runs AIPerf on a dataset file (a WildChat-1M multi_turn file) with infx-agentic's result and acceptance plumbing
and the file's SHA-256 checked and recorded (AIPERF_DATASET_RULE), and an infx-agentic client's agentx_args are
appended to InferenceX's `agentx profile` through a wrapper (AGENTX_ARGS_RULE: the AgentX traces with
--prompt-corpus sonnet). No GPU, no server, no network: AIPerf and agentx are stand-ins. AMD_TRACKING_ROOT names the
amd-tracking checkout manage_server.py needs; without it every test is skipped.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIG = HERE / "config" / "deepseek-v4.1-flash" / "agentic-vllm-dp2-umbp-c256.json"
AGENTIC = "smoke-agentic-c256"


def module():
    spec = importlib.util.spec_from_file_location("manage_server_drift", PORT)
    mod = importlib.util.module_from_spec(spec)
    old = os.environ.get("AMD_TRACKING_ROOT")
    os.environ["AMD_TRACKING_ROOT"] = str(AMD)
    try:
        spec.loader.exec_module(mod)
    finally:
        if old is None:
            os.environ.pop("AMD_TRACKING_ROOT", None)
    return mod


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class DriftClientTest(unittest.TestCase):
    def emit(self, tmp: Path, edit, *clients: str, code: int = 0, extra=()):
        config = json.loads(CONFIG.read_text())
        edit(config)
        tmp.mkdir(parents=True, exist_ok=True)
        path = tmp / CONFIG.name
        path.write_text(json.dumps(config))
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        argv = [sys.executable, str(PORT), "run", "--config", str(path), "--model-path", "/m", "--tokenspeed-source",
                str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job",
                str(tmp / "job.sh"), "--server-port", "24600", "--recipe-root", str(HERE / "recipes")]
        for name in clients:
            argv += ["--client", name]
        argv += list(extra)
        done = subprocess.run(argv, env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, code, done.stderr)
        if code:
            return done.stderr, None
        return (tmp / "job.sh").read_text(), json.loads(done.stdout)

    def test_agentx_args_wrap_agentx_profile_and_are_recorded(self) -> None:
        def edit(config):
            for client in config["clients"]:
                if client["name"] == AGENTIC:
                    client["agentx_args"] = ["--prompt-corpus", "sonnet"]
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            job, record = self.emit(tmp, edit, AGENTIC)
            entry = next(c for c in record["clients"] if c["name"] == AGENTIC)
            self.assertEqual(entry["agentx_args"], ["--prompt-corpus", "sonnet"])
            self.assertIn("agentx.real", job)
            self.assertIn(f"{AGENTIC}.agentx-wrapper.sh", job)
            self.assertIn("--prompt-corpus sonnet", job)
        with tempfile.TemporaryDirectory() as name:  # without the field: no wrapper
            job, record = self.emit(Path(name).resolve(), lambda c: None, AGENTIC)
            self.assertNotIn("agentx.real", job)
            self.assertNotIn("agentx_args", next(c for c in record["clients"] if c["name"] == AGENTIC))
        for words, says in ((["--public-dataset", "x"], "agentx_args sets ['--public-dataset']"),
                            (["--warmup-requests-per-lane=2"], "agentx_args sets ['--warmup-requests-per-lane']"),
                            ("--prompt-corpus sonnet", "agentx_args is a non-empty list of words"), ([], "non-empty")):
            def bad(config, words=words):
                for client in config["clients"]:
                    if client["name"] == AGENTIC:
                        client["agentx_args"] = words
            with self.subTest(words=words), tempfile.TemporaryDirectory() as name:
                err, _ = self.emit(Path(name).resolve(), bad, AGENTIC, code=1)
                self.assertIn(says, err)

    def test_the_wrapper_appends_the_words_to_profile_only(self) -> None:
        mod = module()
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp / "agentx.real").write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
            (tmp / "agentx.real").chmod(0o755)
            (tmp / "agentx").write_text(mod.agentx_wrapper(["--prompt-corpus", "sonnet"]))
            (tmp / "agentx").chmod(0o755)
            out = subprocess.run([str(tmp / "agentx"), "profile", "--url", "u"], text=True, capture_output=True,
                                 check=True).stdout.split()
            self.assertEqual(out, ["profile", "--url", "u", "--prompt-corpus", "sonnet"])
            out = subprocess.run([str(tmp / "agentx"), "--version"], text=True, capture_output=True,
                                 check=True).stdout.split()
            self.assertEqual(out, ["--version"])

    def dataset_client(self, path: Path, digest: str, **extra) -> dict:
        return {"name": "drift-wildchat-c8", "kind": "aiperf-dataset", "concurrency": 8, "duration": 900,
                "input_file": str(path), "input_sha256": digest, "framework": "vllm", **extra}

    def test_an_aiperf_dataset_client_runs_aiperf_on_the_file_with_its_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            data = tmp / "wildchat.multi_turn.jsonl"
            data.write_text('{"session_id": "a", "turns": [{"text": "hi", "output_length": 3, "delay": 0}]}\n')
            digest = hashlib.sha256(data.read_bytes()).hexdigest()

            def edit(config):
                config["clients"].append(self.dataset_client(data, digest))
            job, record = self.emit(tmp, edit, "drift-wildchat-c8")
            entry = next(c for c in record["clients"] if c["name"] == "drift-wildchat-c8")
            self.assertTrue(entry["measured"])
            self.assertEqual(entry["dataset"], {"input_file": str(data), "input_sha256": digest,
                                                "dataset_type": "multi_turn"})
            for words in ("profile --url \"$SERVER_BASE_URL\"", "--custom-dataset-type multi_turn",
                          f"--input-file {data}", "--concurrency 8 --benchmark-duration 900",
                          "--warmup-request-count 8", "--extra-inputs ignore_eos:true", "--endpoint-type chat",
                          "--streaming", "sha256sum -c --strict", "drift-wildchat-c8.dataset.json", "infx-acceptance",
                          "AIPERF_HTTP_TCP_USER_TIMEOUT=900000"):
                self.assertIn(words, job)
            # options `aiperf profile` refuses ("Unknown option"): agentx profile's, for dynamo-* frameworks only
            self.assertNotIn("--use-dynamo-conv-aware-routing", job)
            self.assertNotIn("--dynamo-session-timeout-seconds", job)
            self.assertNotIn("--scenario", job)
            self.assertNotIn("--public-dataset", job)

    def test_add_client_serves_a_dataset_client_the_configuration_lacks(self) -> None:
        """ADD_CLIENT_RULE: --add-client FILE adds the entry after the configuration's clients, as if configured."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            data = tmp / "wildchat.multi_turn.jsonl"
            data.write_text('{"session_id": "a", "turns": [{"text": "hi", "output_length": 3, "delay": 0}]}\n')
            digest = hashlib.sha256(data.read_bytes()).hexdigest()
            entry = self.dataset_client(data, digest)
            added = tmp / "drift-client.json"
            added.write_text(json.dumps(entry))
            # the same entry in the configuration itself: the reference job
            job_ref, record_ref = self.emit(tmp / "ref", lambda c: c["clients"].append(dict(entry)),
                                            AGENTIC, "drift-wildchat-c8")
            job, record = self.emit(tmp / "add", lambda c: None, AGENTIC, "drift-wildchat-c8",
                                    extra=["--add-client", str(added)])
            self.assertEqual([c["name"] for c in record["clients"]], [AGENTIC, "drift-wildchat-c8"])
            self.assertEqual(json.dumps(record["clients"]).replace(str(tmp / "add"), "T"),
                             json.dumps(record_ref["clients"]).replace(str(tmp / "ref"), "T"))
            self.assertEqual(record["added_clients"]["files"],
                             [{"file": str(added), "sha256": hashlib.sha256(added.read_bytes()).hexdigest(),
                               "clients": [entry]}])
            self.assertIn("added from", job)
            run_ref = [l for l in job_ref.splitlines() if l.startswith("exec python3 ")]
            run_add = [l for l in job.splitlines() if l.startswith("exec python3 ")]
            self.assertEqual(run_add, [l.replace(str(tmp / "ref"), str(tmp / "add")) for l in run_ref])
            # a list of entries, and the refusals: a name the configuration has, a malformed entry, no --config
            added.write_text(json.dumps([entry, {**entry, "name": "drift-wildchat-c8-b"}]))
            _, record = self.emit(tmp / "list", lambda c: None, extra=["--add-client", str(added)])
            self.assertEqual([c["name"] for c in record["clients"]][-2:], ["drift-wildchat-c8", "drift-wildchat-c8-b"])
            for bad, says in (({**entry, "name": AGENTIC}, f"client name {AGENTIC} used twice"),
                              ({**entry, "input_sha256": "x"}, "input_sha256"), ([], "non-empty list")):
                added.write_text(json.dumps(bad))
                with self.subTest(says=says):
                    err, _ = self.emit(tmp / "bad", lambda c: None, code=1, extra=["--add-client", str(added)])
                    self.assertIn(says, err)
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run([sys.executable, str(PORT), "run", "--add-client", str(added)], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn("--add-client needs --config", done.stderr)

    def test_the_command_checks_the_file_then_runs_aiperf(self) -> None:
        mod = module()
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            data = tmp / "d.jsonl"
            data.write_text("{}\n")
            digest = hashlib.sha256(data.read_bytes()).hexdigest()
            fake = tmp / "bin"
            fake.mkdir()
            (fake / "aiperf").write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$ARGS_OUT\"\n")
            (fake / "aiperf").chmod(0o755)
            client = self.dataset_client(data, digest, warmup_requests_per_lane=0, dataset_type="single_turn")
            command, env, dataset = mod.aiperf_dataset_command(client, out=tmp / "out", inferencex=tmp / "infx",
                                                               served="m", model_path=Path("/m"), metrics_url=None)
            self.assertEqual(dataset["dataset_type"], "single_turn")
            run_env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "SERVER_BASE_URL": "http://127.0.0.1:1",
                       "ARGS_OUT": str(tmp / "args.txt")}
            done = subprocess.run(["bash", "-c", command], env=run_env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            args = (tmp / "args.txt").read_text().split()
            self.assertEqual(args[:3], ["profile", "--url", "http://127.0.0.1:1"])
            self.assertNotIn("--warmup-request-count", args)
            self.assertIn("single_turn", args)
            self.assertEqual(json.loads((tmp / "out" / "drift-wildchat-c8.dataset.json").read_text())["input_sha256"],
                             digest)
            data.write_text("changed\n")  # a file whose SHA-256 differs is refused before AIPerf runs
            (tmp / "args.txt").unlink()
            done = subprocess.run(["bash", "-c", command], env=run_env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 4)
            self.assertIn("is not SHA-256", done.stderr)
            self.assertFalse((tmp / "args.txt").exists())

    def test_malformed_aiperf_dataset_clients_are_refused(self) -> None:
        mod = module()
        ok = self.dataset_client(Path("/d.jsonl"), "a" * 64)
        self.assertIsNone(mod.aiperf_dataset_problem(ok))
        for change, says in (({"input_sha256": "x"}, "input_sha256"), ({"input_file": "d.jsonl"}, "absolute path"),
                             ({"dataset_type": "weka_trace"}, "dataset_type"), ({"concurrency": 0}, "concurrency"),
                             ({"warmup_requests_per_lane": -1}, "warmup_requests_per_lane"),
                             ({"dataset_revision": "1" * 40}, "unknown aiperf-dataset fields")):
            with self.subTest(change=change):
                self.assertIn(says, mod.aiperf_dataset_problem({**ok, **change}))


if __name__ == "__main__":
    unittest.main()
