"""manage_server.py's infx-agentic clients read the AgentX trace corpus at a pinned commit when the client names its
"dataset_revision": InferenceX downloads the corpus with `hf download` and AIPerf loads its `main`, so a run read
whatever `main` was that day (dsv41-mi355-dep8-main-baseline r1-hours read semianalysisai/cc-traces-weka-062126
23f152f6 only because it was main on 2026-12-10). No GPU, no server, no network: the Hugging Face cache is a stand-in
used offline. AMD_TRACKING_ROOT names the amd-tracking checkout manage_server.py needs; without it every test is
skipped.
"""

from __future__ import annotations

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

    def test_only_a_full_commit_is_a_revision(self) -> None:
        spec = __import__("importlib.util").util.spec_from_file_location("manage_server_port", PORT)
        m = __import__("importlib.util").util.module_from_spec(spec)
        spec.loader.exec_module(m)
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
