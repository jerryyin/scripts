"""manage_server.py's infx-agentic clients read the AgentX trace corpus at a pinned commit when the client names its
"dataset_revision": InferenceX downloads the corpus with `hf download` and AIPerf loads its `main`, so a run read
whatever `main` was that day (dsv41-mi355-dep8-main-baseline r1-hours read semianalysisai/cc-traces-weka-062126
23f152f6 only because it was main on 2026-12-10). No GPU, no server, no network: the Hugging Face cache is a stand-in
used offline. AMD_TRACKING_ROOT names the amd-tracking checkout manage_server.py needs; without it every test is
skipped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIG = HERE / "config" / "deepseek-v4.1-flash" / "agentic-vllm-dp2-umbp-c256.json"
REV = "23f152f6f0f9399a85901b89a6458def0ef16729"
OTHER = "1" * 40
DATASET = "semianalysisai/cc-traces-weka-062126"
# InferenceX's infx/bench/agentic/traces.py resolve, as a stand-in checkout
TRACES = '''
LOADERS = {"semianalysis_cc_traces_weka_062126": "semianalysisai/cc-traces-weka-062126"}
def resolve(model_prefix, override):
    return "semianalysis_cc_traces_weka_062126", LOADERS["semianalysis_cc_traces_weka_062126"]
'''


def datasets_cache(root: Path, commit: str, mtime: float | None = None) -> Path:
    """The datasets library's cache of the corpus's train split at `commit`, as load_dataset writes it online
    (<root>/semianalysisai___cc-traces-weka-062126/default/0.0.0/<commit>/: dataset_info.json and the split's Arrow
    stream), so the real library reads it offline; `mtime` orders it among others (the offline load reads the newest)."""
    import pyarrow as pa
    directory = root / "semianalysisai___cc-traces-weka-062126" / "default" / "0.0.0" / commit
    directory.mkdir(parents=True)
    table = pa.table({"conversation_id": ["s1", "s2"], "turns": ["[]", "[]"]})
    with pa.OSFile(str(directory / "cc-traces-weka-062126-train.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
    string = {"dtype": "string", "_type": "Value"}
    (directory / "dataset_info.json").write_text(json.dumps({
        "features": {"conversation_id": string, "turns": string}, "builder_name": "json",
        "dataset_name": "cc-traces-weka-062126", "config_name": "default",
        "version": {"version_str": "0.0.0", "major": 0, "minor": 0, "patch": 0},
        "splits": {"train": {"name": "train", "num_bytes": 16, "num_examples": 2,
                             "dataset_name": "cc-traces-weka-062126"}}}))
    if mtime is not None:
        os.utime(directory, (mtime, mtime))
    return directory


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class AgentxDatasetPinTest(unittest.TestCase):
    def checkout(self, tmp: Path) -> Path:
        agentic = tmp / "infx-checkout" / "inferencex-e2e" / "infx" / "bench" / "agentic"
        agentic.mkdir(parents=True)
        for package in (agentic.parent.parent, agentic.parent, agentic):
            (package / "__init__.py").write_text("")
        (agentic / "traces.py").write_text(TRACES)
        return tmp / "infx-checkout"

    def cache(self, tmp: Path, main: str | None) -> Path:
        repo = tmp / "hub" / ("datasets--" + DATASET.replace("/", "--"))
        (repo / "snapshots" / REV).mkdir(parents=True)
        (repo / "snapshots" / REV / "traces.jsonl").write_text("{}\n")
        if main is not None:
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(main)
        return repo

    def pin(self, tmp: Path, inferencex: Path) -> subprocess.CompletedProcess:
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": str(tmp / "hf"),
               "HF_HUB_CACHE": str(tmp / "hub"), "HF_DATASETS_CACHE": str(tmp / "datasets"), "HF_HUB_OFFLINE": "1",
               "MODEL_PREFIX": "dsv41flash"}
        return subprocess.run([sys.executable, str(PORT), "infx-dataset-pin", "--inferencex", str(inferencex),
                               "--revision", REV, "--output", str(tmp / "pin.json")],
                              env=env, text=True, capture_output=True)

    def test_the_pin_points_the_cache_main_at_the_revision_and_refuses_another(self) -> None:
        for main, code, written in ((None, 0, True), (REV, 0, False), (OTHER, 4, None)):
            with self.subTest(main=main), tempfile.TemporaryDirectory() as name:
                tmp = Path(name).resolve()  # the tool records resolved paths; TMPDIR may be a symbolic link
                repo = self.cache(tmp, main)
                datasets_cache(tmp / "datasets", REV)  # offline, the pin checks it (INFX_OFFLINE_CACHE_RULE)
                done = self.pin(tmp, self.checkout(tmp))
                self.assertEqual(done.returncode, code, done.stderr)
                if code:
                    self.assertIn(f"names {OTHER}, not {REV}", done.stderr)
                    self.assertEqual((repo / "refs" / "main").read_text(), OTHER)  # not rewritten
                    continue
                self.assertEqual((repo / "refs" / "main").read_text(), REV)
                record = json.loads((tmp / "pin.json").read_text())
                self.assertEqual((record["dataset"], record["revision"], record["main_written"]),
                                 (DATASET, REV, written))
                self.assertEqual(record["snapshot"], str(repo / "snapshots" / REV))

    def emit(self, tmp: Path, revision: str | None, *extra: str, code: int = 0) -> str:
        config = json.loads(CONFIG.read_text())
        for client in config["clients"]:
            if client["name"] == "smoke-agentic-c256" and revision:
                client["dataset_revision"] = revision
        path = tmp / CONFIG.name
        path.write_text(json.dumps(config))
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        done = subprocess.run(
            [sys.executable, str(PORT), "run", "--config", str(path), "--model-path", "/m", "--tokenspeed-source",
             str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job",
             str(tmp / "job.sh"), "--server-port", "32300", "--recipe-root", str(HERE / "recipes"),
             "--client", "smoke-agentic-c256", *extra], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, code, done.stderr)
        if code:
            return done.stderr
        agentic = next(c for c in json.loads(done.stdout)["clients"] if c["name"] == "smoke-agentic-c256")
        self.assertEqual(agentic["dataset_revision"], revision)
        return (tmp / "job.sh").read_text()

    def test_a_client_with_a_revision_pins_the_corpus_and_runs_offline(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            job = self.emit(Path(name), REV)
            self.assertIn(f"infx-dataset-pin --inferencex {Path(name) / 'infx'} --revision {REV} --output", job)
            self.assertIn("smoke-agentic-c256.dataset.json && env ", job)
            self.assertIn(" HF_HUB_OFFLINE=1 AIPERF_SERVER_URL=", job)
        with tempfile.TemporaryDirectory() as name:
            job = self.emit(Path(name), None)  # unchanged without one
            self.assertNotIn("infx-dataset-pin", job)
            self.assertNotIn("HF_HUB_OFFLINE", job)

    def test_agentic_python_runs_the_client_in_its_venv_and_records_its_packages(self) -> None:
        """AGENTIC_PYTHON_RULE (r1-vllm-fair: the system Python broke nine of agentx-harness 1.0.14's pins):
        --agentic-python PY links the runner's python, agentx and hf to PY's venv and writes PY's pip freeze beside
        the result; a venv without agentx or hf is refused at emission; without the option the job is as before."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            venv = tmp / "agentx-venv" / "bin"
            venv.mkdir(parents=True)
            for tool in ("python", "agentx", "hf"):
                (venv / tool).write_text("#!/bin/sh\n")
                (venv / tool).chmod(0o755)
            job = self.emit(tmp, None, "--agentic-python", str(venv / "python"))
            runtime = tmp / "run"
            self.assertIn(f"ln -sfn {venv / 'python'} ", job)
            self.assertIn(f"ln -sfn {venv / 'agentx'} ", job)
            self.assertIn(f"ln -sfn {venv / 'hf'} ", job)
            self.assertIn(f"{venv / 'python'} -m pip freeze --all > ", job)
            self.assertIn("smoke-agentic-c256.client-freeze.txt", job)
            self.assertNotIn("command -v agentx", job)
            self.assertTrue(str(runtime) in job)
            (venv / "hf").unlink()
            err = self.emit(tmp, None, "--agentic-python", str(venv / "python"), code=1)
            self.assertIn(f"--agentic-python {venv / 'python'}: not executable: {venv / 'hf'}", err)
        with tempfile.TemporaryDirectory() as name:
            job = self.emit(Path(name), None)
            self.assertIn("command -v agentx", job)
            self.assertNotIn("client-freeze", job)

    def module(self):
        """manage_server.py imported as a module (its functions called directly, no subprocess)."""
        spec = importlib.util.spec_from_file_location("manage_server_port", PORT)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_the_pin_builds_the_datasets_cache_at_the_revision(self) -> None:
        """AIPerf loads the corpus with datasets.load_dataset, which offline reads only the datasets cache: the pin
        builds it at the revision (the train split) and refuses a cache of another commit or no cache file."""
        m = self.module()
        calls = []

        class Built:
            def __init__(self, directory):
                self.cache_files = [{"filename": f"{directory}/cc-traces-weka-062126-train-00000-of-00004.arrow"}]

        def load(name, split, revision):
            calls.append((name, split, revision))
            return Built(f"/c/semianalysisai___cc-traces-weka-062126/default/0.0.0/{revision}")

        self.assertEqual(m.infx_datasets_cache(DATASET, REV, load=load),
                         f"/c/semianalysisai___cc-traces-weka-062126/default/0.0.0/{REV}")
        self.assertEqual(calls, [(DATASET, "train", REV)])
        for stub, reason in ((lambda name, split, revision: Built(f"/c/x/default/0.0.0/{OTHER}"),
                              f"is not the revision {REV}'s"),
                             (lambda name, split, revision: type("Empty", (), {"cache_files": []})(), "no cache file"),
                             (lambda name, split, revision: (_ for _ in ()).throw(ConnectionError("offline")),
                              "datasets cache: ConnectionError: offline")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                m.infx_datasets_cache(DATASET, REV, load=stub)

    def test_a_rate_limited_download_is_retried_only_when_asked(self) -> None:
        """HUB_RATE_LIMIT_RULE (r1-data: two pins exited 4 on the hub's HTTP 429): HUB_RATE_LIMIT_RETRIES=N retries a
        429 after the wait the hub names, at most N times; unset, the 429 is the refusal it was; another error is
        never retried"""
        m = self.module()
        limited = Exception("429 Client Error: Too Many Requests for url: https://huggingface.co/api/datasets/x "
                            "(you have reached your 'api' rate limit. Retry after 209 seconds)")
        with tempfile.TemporaryDirectory() as name:
            snap = Path(name) / "datasets--x" / "snapshots" / REV
            snap.mkdir(parents=True)

            def fake(failures, error=limited):
                calls = []

                def download(dataset, repo_type, revision=None, local_files_only=False):
                    calls.append(local_files_only)
                    if not local_files_only and len(calls) <= failures:
                        raise error
                    return str(snap)
                return download, calls

            waits = []
            for retries, failures, ok in (("2", 2, True), ("1", 2, False), ("", 1, False), ("3", 1, False)):
                (snap.parent.parent / "refs").mkdir(exist_ok=True)
                (snap.parent.parent / "refs" / "main").unlink(missing_ok=True)
                download, calls = fake(failures, limited if retries != "3" else ConnectionError("down"))
                waits.clear()
                with self.subTest(retries=retries), unittest.mock.patch.dict(
                        os.environ, {"HUB_RATE_LIMIT_RETRIES": retries, "HF_HUB_OFFLINE": ""}):
                    if ok:
                        self.assertEqual(m.hub_dataset_snapshot("x", REV, download=download, sleep=waits.append),
                                         (snap, True))
                        self.assertEqual(waits, [209.0, 209.0])
                    else:
                        with self.assertRaisesRegex(ValueError, "ConnectionError: down" if retries == "3" else "429"):
                            m.hub_dataset_snapshot("x", REV, download=download, sleep=waits.append)
                        self.assertEqual(len(waits), {"1": 1, "": 0, "3": 0}[retries])
        self.assertEqual(m.hub_rate_limited(Exception("429 Too Many Requests")), 60.0)
        self.assertEqual(m.hub_rate_limited(Exception("Too Many Requests (429). Retry after 9000 seconds")), 600.0)
        self.assertIsNone(m.hub_rate_limited(Exception("404 Not Found")))

    def test_the_offline_pin_checks_the_datasets_cache_the_client_reads(self) -> None:
        """INFX_OFFLINE_CACHE_RULE: under HF_HUB_OFFLINE the pin builds nothing; it loads the train split from the
        datasets cache with the real library, as the client will, and records that directory when it is the
        revision's and alone; a cache without the corpus, with only another commit, or with another commit beside the
        revision's (newer or older) is refused, naming the cache's path."""
        old, new = 1_800_000_000, 1_800_000_100
        cases = (("revision", [(REV, None)], 0, None),
                 ("none", [], 4, "must hold semianalysisai/cc-traces-weka-062126's train split at " + REV),
                 ("other", [(OTHER, None)], 4, f"is not the revision {REV}'s"),
                 ("other-newer", [(REV, old), (OTHER, new)], 4, f"is not the revision {REV}'s"),
                 ("other-older", [(OTHER, old), (REV, new)], 4, f"holds another commit beside {REV}"))
        for label, commits, code, says in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as name:
                tmp = Path(name).resolve()
                self.cache(tmp, None)
                built = {commit: datasets_cache(tmp / "datasets", commit, mtime) for commit, mtime in commits}
                done = self.pin(tmp, self.checkout(tmp))
                self.assertEqual(done.returncode, code, done.stderr)
                if code:
                    self.assertIn(says, done.stderr)
                    self.assertIn(f"the datasets cache {tmp / 'datasets'}", done.stderr)
                    self.assertIn("INFX_OFFLINE_CACHE_RULE", done.stderr)
                    self.assertFalse((tmp / "pin.json").exists())
                    continue
                record = json.loads((tmp / "pin.json").read_text())
                self.assertEqual((record["datasets_cache"], record["offline"]), (str(built[REV]), True))

    def test_the_offline_check_loads_the_train_split_at_the_revision(self) -> None:
        """infx_offline_datasets_cache: one load of the train split at the revision (a stand-in loader here), its
        directory returned; a load error is refused with the cache's path."""
        m = self.module()
        calls = []

        class Built:
            def __init__(self, directory):
                self.cache_files = [{"filename": f"{directory}/cc-traces-weka-062126-train.arrow"}]

        def load(name, split, revision):
            calls.append((name, split, revision))
            return Built(f"/nonexistent/c/semianalysisai___cc-traces-weka-062126/default/0.0.0/{revision}")

        self.assertEqual(m.infx_offline_datasets_cache(DATASET, REV, load=load),
                         f"/nonexistent/c/semianalysisai___cc-traces-weka-062126/default/0.0.0/{REV}")
        self.assertEqual(calls, [(DATASET, "train", REV)])
        with self.assertRaisesRegex(ValueError, "ConnectionError: offline; under HF_HUB_OFFLINE the client reads the "
                                                "datasets cache "):
            m.infx_offline_datasets_cache(DATASET, REV, load=lambda name, split, revision: (_ for _ in ()).throw(
                ConnectionError("offline")))

    def test_only_a_full_commit_is_a_revision(self) -> None:
        m = self.module()
        config = json.loads(CONFIG.read_text())
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "c.json"
            for revision, ok in ((REV, True), ("main", False), (REV[:8], False)):
                for client in config["clients"]:
                    if client["kind"] == "infx-agentic":
                        client["dataset_revision"] = revision
                path.write_text(json.dumps(config))
                with self.subTest(revision=revision):
                    if ok:
                        m.load_serving_config(path)
                    else:
                        with self.assertRaisesRegex(ValueError, "dataset_revision"):
                            m.load_serving_config(path)


if __name__ == "__main__":
    unittest.main()
