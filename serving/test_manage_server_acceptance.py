"""manage_server.py infx-acceptance when AIPerf scraped more than one endpoint. vllm-router's /metrics repeats the
engine's counters, and AIPerf scrapes the router (the client's target) beside the engine endpoint --server-metrics
names, so InferenceX's reader, summing every series of the export, read twice the engine's verifications
(dsv41-mi355-dep8-first-principles r2-ref-replay: 185990166 accepted drafts in 74098946 verifications against the
engine's 92995083 in 37049473). The record keeps that reading and its acceptance length, and adds each endpoint's
reading and the engine's own counts (ACCEPTANCE_ENDPOINT_RULE). No GPU, no server: InferenceX's reader is a stand-in
with its signature. AMD_TRACKING_ROOT names the amd-tracking checkout manage_server.py needs; without it every test is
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
ROUTER = "http://127.0.0.1:21000/metrics"
ENGINE = "http://127.0.0.1:21001/metrics"
# InferenceX's infx/results/agentic/spec_decode.py READERS, as a stand-in: each family's series summed.
READER = '''
def _sum(c, f):
    return sum(v for _, v in c[f]) if f in c else None
READERS = {"vllm": lambda c: None if _sum(c, "vllm:spec_decode_num_drafts") is None
           else (_sum(c, "vllm:spec_decode_num_accepted_tokens") or 0.0, _sum(c, "vllm:spec_decode_num_drafts"))}
'''


def series(endpoint: str | None, per_rank: list[float]) -> list[dict]:
    """One counter's series on `endpoint` (None: AIPerf named none), one per engine rank."""
    return [{**({"endpoint_url": endpoint} if endpoint else {}), "labels": {"engine": str(rank)},
             "stats": {"total": total}} for rank, total in enumerate(per_rank)]


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class InfxAcceptanceEndpointsTest(unittest.TestCase):
    def acceptance(self, root: Path, endpoints: dict[str | None, tuple[list[float], list[float]]]) -> dict:
        """The record infx-acceptance writes for an export whose endpoints carry (accepted, drafts) per rank."""
        reader = root / "InferenceX/inferencex-e2e/infx/results/agentic"
        reader.mkdir(parents=True, exist_ok=True)
        for directory in (reader.parent.parent, reader.parent, reader):
            (directory / "__init__.py").write_text("")
        (reader / "spec_decode.py").write_text(READER)
        metrics: dict = {"vllm:spec_decode_num_accepted_tokens": {"type": "counter", "series": []},
                         "vllm:spec_decode_num_drafts": {"type": "counter", "series": []},
                         "vllm:num_requests_running": {"type": "gauge", "series": [{"stats": {"avg": 4.0}}]}}
        for endpoint, (accepted, drafts) in endpoints.items():
            metrics["vllm:spec_decode_num_accepted_tokens"]["series"] += series(endpoint, accepted)
            metrics["vllm:spec_decode_num_drafts"]["series"] += series(endpoint, drafts)
        export = root / "result/aiperf_artifacts/server_metrics_export.json"
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(json.dumps({"metrics": metrics}))
        output = root / "point.acceptance.json"
        done = subprocess.run(
            [sys.executable, str(PORT), "infx-acceptance", "--result-dir", str(root / "result"),
             "--inferencex", str(root / "InferenceX"), "--engine", "vllm", "--output", str(output)],
            env={**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"},
            text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(output.read_text())

    def test_a_router_repeating_the_engines_counters_is_counted_once_for_the_engine(self) -> None:
        engine = ([2510.0, 1255.0], [1000.0, 500.0])
        with tempfile.TemporaryDirectory() as name:
            record = self.acceptance(Path(name), {ROUTER: engine, ENGINE: engine})
        # InferenceX's reading over the whole export, as recorded before: both counts doubled, the ratio unchanged.
        self.assertEqual((record["accepted_draft_tokens"], record["verifications"]), (7530.0, 3000.0))
        self.assertAlmostEqual(record["acceptance_length"], 3.51)
        self.assertEqual(record["endpoints"], [
            {"endpoint": ROUTER, "accepted_draft_tokens": 3765.0, "verifications": 1500.0},
            {"endpoint": ENGINE, "accepted_draft_tokens": 3765.0, "verifications": 1500.0}])
        self.assertEqual((record["engine_accepted_draft_tokens"], record["engine_verifications"]), (3765.0, 1500.0))
        self.assertIn("doubles both", record["endpoint_rule"])

    def test_one_endpoint_or_distinct_engines_keep_the_readers_counts(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            single = self.acceptance(Path(name), {None: ([2510.0], [1000.0])})
        self.assertEqual(single["endpoints"], [{"endpoint": None, "accepted_draft_tokens": 2510.0,
                                                "verifications": 1000.0}])
        self.assertEqual((single["engine_accepted_draft_tokens"], single["engine_verifications"]),
                         (single["accepted_draft_tokens"], single["verifications"]))
        with tempfile.TemporaryDirectory() as name:
            # Two engines, each scraped once (a prefill and a decode server, say): their counts add.
            two = self.acceptance(Path(name), {ROUTER: ([2510.0], [1000.0]), ENGINE: ([1255.0], [500.0])})
        self.assertEqual((two["engine_accepted_draft_tokens"], two["engine_verifications"]), (3765.0, 1500.0))
        self.assertEqual((two["accepted_draft_tokens"], two["verifications"]), (3765.0, 1500.0))

    def test_an_export_without_the_counters_gives_no_engine_counts(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            record = self.acceptance(Path(name), {})
        self.assertIsNone(record["acceptance_length"])
        self.assertIn("no vllm verification counter", record["reason"])
        self.assertIsNone(record["endpoints"])
        self.assertIsNone(record["engine_verifications"])


if __name__ == "__main__":
    unittest.main()
