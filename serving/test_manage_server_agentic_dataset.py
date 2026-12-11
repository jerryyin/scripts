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
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1",
               "HF_HUB_CACHE": str(tmp / "hub"), "HF_HUB_OFFLINE": "1", "MODEL_PREFIX": "dsv41flash"}
        return subprocess.run([sys.executable, str(PORT), "infx-dataset-pin", "--inferencex", str(inferencex),
                               "--revision", REV, "--output", str(tmp / "pin.json")],
                              env=env, text=True, capture_output=True)

    def test_the_pin_points_the_cache_main_at_the_revision_and_refuses_another(self) -> None:
        for main, code, written in ((None, 0, True), (REV, 0, False), (OTHER, 4, None)):
            with self.subTest(main=main), tempfile.TemporaryDirectory() as name:
                # resolved: the pin records the snapshot's real path, and TMPDIR may be a symlink (an unattended
                # worker's /tmp/lrl-<id> -> its workspace's .tmp)
                tmp = Path(name).resolve()
                repo = self.cache(tmp, main)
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

    def emit(self, tmp: Path, revision: str | None) -> str:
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
             "--client", "smoke-agentic-c256"], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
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

    def test_the_pin_record_offline_has_no_datasets_cache(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            self.cache(tmp, None)
            done = self.pin(tmp, self.checkout(tmp))  # HF_HUB_OFFLINE=1: nothing to build from
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIsNone(json.loads((tmp / "pin.json").read_text())["datasets_cache"])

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
