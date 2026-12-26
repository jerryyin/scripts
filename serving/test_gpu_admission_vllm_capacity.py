"""vLLM's KV capacity for the KV check (gpu_admission.py VLLM_CAPACITY_RULE and KV_CAPACITY_RULE's engine entries, toolkit
port additions): a vLLM log has no TokenSpeed Cache profile line, so server_capacity read nothing and every vLLM point's
KV check was no-expected-value. The log lines are those of r9-c-vllm's kept DEP8 C=1024 point (campaign
dsv41-mi355-c64-384 round 0009, server.stdout.log lines 252 and 398-405). No GPU."""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "config" / "kv-capacity" / "deepseek-v4.1-flash.json"
CONFIG = HERE / "config" / "deepseek-v4.1-flash" / "agentic-vllm-dep8-c1024.json"
COMMIT = "8ff7585305fe7639c60b1eda2fa4ac7ad7623c43"
LOG = (
    "(Worker_DP0_EP0 pid=992126) INFO 12-05 05:36:00 [gpu_worker.py:847] Available KV cache memory: 163.76 GiB\n"
    + "".join(
        f"(EngineCore_DP{rank} pid={991948 + rank}) INFO 12-05 05:38:23 [kv_cache_utils.py:1123] GPU KV cache size: "
        "32,511,672 tokens, Maximum concurrency for 1,048,576 tokens per request: 31.01x\n"
        for rank in (4, 3, 5, 6, 2, 7, 0, 1)
    )
)
TOKENSPEED_LOG = "Cache profile: parent_bytes=3225600, P=1, parents=29058, token_capacity=29058\n" * 2


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class VllmCapacityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_vllm_capacity", HERE / "gpu_admission.py")
        cls.table = json.loads(TABLE.read_text(encoding="utf-8"))

    def capacity(self, text: str, attention_dp: int = 8) -> dict:
        with tempfile.TemporaryDirectory() as name:
            log = Path(name) / "server.stdout.log"
            log.write_text(text)
            return self.g.server_capacity([log], attention_dp)

    def test_vllm_lines_give_tokens_and_pool_per_rank(self) -> None:
        capacity = self.capacity(LOG)
        self.assertEqual(capacity["token_capacity_per_rank"], [32511672] * 8)
        self.assertEqual(capacity["token_capacity_total"], 8 * 32511672)
        self.assertEqual(capacity["token_capacity_min_rank"], 32511672)
        self.assertEqual(capacity["kv_pool_gib_per_rank"], [163.76])
        self.assertEqual(capacity["kv_pool_gib_min_rank"], 163.76)
        self.assertEqual(sorted(e["rank"] for e in capacity["vllm_kv_cache_tokens"]),
                         [f"EngineCore_DP{rank}" for rank in range(8)])
        self.assertEqual(capacity["vllm_available_kv_gib"], [{"gib": 163.76, "rank": "Worker_DP0_EP0",
                                                             "log": "server.stdout.log"}])
        self.assertEqual(capacity["cache_profiles"], [])

    def test_a_tokenspeed_log_is_read_as_before(self) -> None:
        capacity = self.capacity(TOKENSPEED_LOG, 2)
        self.assertEqual(list(capacity), ["logs", "cache_profiles", "kv_cache_gb_per_rank", "load_weight_begin_avail_gb",
                                          "load_weight_end_avail_gb", "attention_dp", "token_capacity_per_rank",
                                          "kv_pool_gib_per_rank", "kv_pool_gib_min_rank", "ranks", "total_rule",
                                          "token_capacity_total", "token_capacity_min_rank"])
        self.assertEqual(capacity["kv_pool_gib_min_rank"], 87.292)
        # Cache profile lines win over vLLM lines in one log
        self.assertEqual(self.capacity(TOKENSPEED_LOG + LOG, 2)["token_capacity_per_rank"], [29058, 29058])

    def test_the_dep8_layout_is_in_the_toolkit_table_at_any_tokenspeed_commit(self) -> None:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        layout = self.g.kv_layout(self.table, config["recipe"], config["recipe_env"])
        self.assertEqual(layout, "agentic-vllm-dep8-c1024")
        for commit in (COMMIT, "0" * 40, None):
            expected = self.g.kv_expected(self.table, layout, "unguarded", commit)
            self.assertEqual(expected["status"], "expected", commit)
            self.assertEqual(expected["kv_pool_gib_per_rank"], 163.76)
            self.assertEqual(expected["entry"]["engine"], "vllm")
        check = self.g.kv_capacity_check(self.capacity(LOG), self.g.kv_expected(self.table, layout, "unguarded", COMMIT))
        self.assertEqual(check["status"], "match")
        self.assertEqual(check["difference_gib"], 0.0)
        self.assertEqual(self.g.kv_expected(self.table, layout, "guarded", COMMIT)["status"], "no-expected-value")
        smaller = self.capacity(LOG.replace("163.76 GiB", "150.00 GiB"))
        self.assertEqual(self.g.kv_capacity_check(smaller, self.g.kv_expected(self.table, layout, "unguarded", COMMIT))
                         ["status"], "mismatch")

    def test_tokenspeed_entries_still_need_their_commit(self) -> None:
        layout = "agentic-dp2tp2-fp8-mixed-gate10-16"
        self.assertEqual(self.g.kv_expected(self.table, layout, "unguarded", None)["status"], "no-expected-value")
        self.assertEqual(self.g.kv_expected(self.table, layout, "unguarded",
                                            "b85468084261697acbf23ceea705675b82c67283")["status"], "expected")

    def test_recheck_of_a_point_kept_before_reparses_its_logs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            point = Path(name)
            (point / "server.stdout.log").write_text(LOG)
            (point / "server.stderr.log").write_text("")
            empty = self.g.server_capacity([point / "server.stderr.log"], 8)  # what the old parser kept
            (point / "server-capacity.json").write_text(json.dumps(empty))
            (point / "r.job.emit.json").write_text(json.dumps({"config": str(CONFIG)}))
            stored = {"status": "no-expected-value", "start_method": "unguarded", "tokenspeed_commit": COMMIT}
            check = self.g.recheck_kv(point, stored, self.table, TABLE)
            self.assertEqual(check["status"], "match")
            self.assertEqual(check["layout"], "agentic-vllm-dep8-c1024")
            self.assertIn("re-parsed", check["rechecked"]["capacity_from"])
            os.remove(point / "server.stdout.log")
            self.assertEqual(self.g.recheck_kv(point, stored, self.table, TABLE)["status"], "capacity-unknown")


    def test_the_extensible_kv_caches_last_extension_is_each_workers_pool(self) -> None:
        """VLLM_CAPACITY_RULE: 'Available KV cache memory' is logged before warm-up and graph capture; the extensible
        KV cache then commits its own size on every worker ('Extended KV cache to N blocks (X GiB).'). Lines of
        r1-vllm-hours' kept DEP8 C=1024 point (campaign dsv41-mi355-c256-1024-vs-vllm-atom, server.stdout.log lines
        338 and 1418-1426), one worker's line repeated with another size to show that the last line counts."""
        available = ("(Worker_DP0_EP0 pid=2075325) INFO 12-22 19:11:08 [gpu_worker.py:906] Available KV cache memory: "
                     "161.58 GiB\n")
        ext = ("({w} pid={p}) INFO 12-22 19:13:58 [extensible_kv_cache.py:569] Extended KV cache to {n} blocks "
               "({g} GiB).\n")
        text = (available + ext.format(w="Worker_DP3_EP3", p=2075313, n=600000, g="104.14")
                + ext.format(w="Worker_DP0_EP0", p=2075325, n=534674, g="92.80")
                + ext.format(w="Worker_DP3_EP3", p=2075313, n=534674, g="92.80")
                + ext.format(w="Worker_DP7_EP7", p=2075307, n=534708, g="92.81"))
        capacity = self.capacity(text)
        self.assertEqual(capacity["kv_pool_gib_per_rank"], [92.80, 92.80, 92.81])
        self.assertEqual(capacity["kv_pool_gib_min_rank"], 92.80)
        self.assertEqual([(e["rank"], e["blocks"], e["lines"]) for e in capacity["vllm_extended_kv"]],
                         [("Worker_DP3_EP3", 534674, 2), ("Worker_DP0_EP0", 534674, 1), ("Worker_DP7_EP7", 534708, 1)])
        self.assertEqual(capacity["vllm_available_kv_gib"][0]["gib"], 161.58)  # kept, no longer the pool
        # without an extension line the available memory stays the pool, and vllm_extended_kv is empty
        before = self.capacity(available)
        self.assertEqual((before["kv_pool_gib_per_rank"], before["kv_pool_gib_min_rank"], before["vllm_extended_kv"]),
                         ([161.58], 161.58, []))

    def test_recheck_reparses_a_vllm_point_kept_before_the_extension_lines(self) -> None:
        """A kept point's server-capacity.json written before VLLM_CAPACITY_RULE read the extension lines holds
        the available memory as its pool (161.58 GiB for r1-vllm-hours-vllm-c1024-h1): a recheck re-parses the kept
        logs and reads 92.80, the ee51a202 C=1024 entry's value; without the logs it keeps the stored reading."""
        cfg = HERE / "config" / "deepseek-v4.1-flash" / "agentic-vllm-dep8-ee51a202-c1024.json"
        text = ("(Worker_DP0_EP0 pid=2075325) INFO 12-22 19:11:08 [gpu_worker.py:906] Available KV cache memory: "
                "161.58 GiB\n"
                "(Worker_DP0_EP0 pid=2075325) INFO 12-22 19:13:58 [extensible_kv_cache.py:569] Extended KV cache to "
                "534674 blocks (92.80 GiB).\n")
        with tempfile.TemporaryDirectory() as name:
            point = Path(name)
            (point / "server.stdout.log").write_text(text)
            old = {"attention_dp": 8, "cache_profiles": [], "kv_pool_gib_per_rank": [161.58],
                   "vllm_available_kv_gib": [{"gib": 161.58, "rank": "Worker_DP0_EP0", "log": "server.stdout.log"}]}
            (point / "server-capacity.json").write_text(json.dumps(old))
            (point / "r.job.emit.json").write_text(json.dumps({"config": str(cfg)}))
            stored = {"status": "match", "start_method": "unguarded", "tokenspeed_commit": COMMIT}
            check = self.g.recheck_kv(point, stored, self.table, TABLE)
            self.assertEqual((check["status"], check["layout"], check["kv_pool_gib_min_rank"], check["expected_gib"]),
                             ("match", "agentic-vllm-dep8-ee51a202-c1024", 92.80, 92.80))
            self.assertIn("'Extended KV cache' lines", check["rechecked"]["capacity_from"])
            os.remove(point / "server.stdout.log")
            check = self.g.recheck_kv(point, stored, self.table, TABLE)
            self.assertEqual((check["status"], check["kv_pool_gib_min_rank"]), ("mismatch", 161.58))


if __name__ == "__main__":
    unittest.main()
