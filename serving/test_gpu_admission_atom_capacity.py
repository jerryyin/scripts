"""ATOM's KV capacity for the KV check (gpu_admission.py ATOM_CAPACITY_RULE, toolkit port addition), the kv-capacity
table's entries for ATOM's DEP8 layout over Mooncake TCP and vLLM's ee51a202 DEP8 C=256, 512 and 1024 layouts, and `rejudge --emit`
(the emit record of a run directory that does not hold its own). An ATOM log has neither TokenSpeed's Cache profile
lines nor vLLM's, so server_capacity read no pool and every ATOM point's KV check was no-expected-value or
capacity-unknown. The log lines are r1-ref-up's atom-c256 start's (campaign dsv41-mi355-c256-1024-vs-vllm-atom round
0001, server.stderr.log lines 920-962: three of its eight ranks' Memory budget and Concurrent capacity lines, and the
smallest rank's). No GPU."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "config" / "kv-capacity" / "deepseek-v4.1-flash.json"
CONFIGS = HERE / "config" / "deepseek-v4.1-flash"
RECIPES = HERE / "recipes" / "deepseek-v4.1-flash"
COMMIT = "0e613101233de60991d1c76cad250194a95ea36c"


def budget(blocks: int, free: str = "200.22") -> str:
    return (f"[atom 06:01:32] Memory budget: total_gpu=287.98GB, free={free}GB, utilization=0.9, budget=259.19GB, "
            "peak_torch=61.47GB, non_torch=29.25GB, cudagraph_est=0.83GB, safety=5.76GB, extra_reserve=0.00GB, "
            f"available_for_kv=160.54GB, block_bytes=190720, num_kvcache_blocks={blocks}\n"
            "[atom 06:01:32] Concurrent capacity vs context length (max_model_len=1048576, block_size=128, "
            f"max_slots=512, pool_blocks={blocks}):\n"
            "   30% ( 314572 tok):   2458 blk/req → max_concurrent=364   (bound by blocks)\n")


LOG = "[atom 06:01:32] sub-pool kv: entries=895376, entry_bytes=190720, reserved=159.04GB\n" + "".join(
    budget(n) for n in (895376, 895332, 902765))


# vLLM ee51a202 DEP8 starts' lines (r1-vllm-hours' kept points, server.stdout.log): the one 'Available KV cache memory'
# line (DP0's, before warm-up), one engine core's 'GPU KV cache size' line (all eight log the same) and two workers'
# 'Extended KV cache' lines (all eight log the same; VLLM_CAPACITY_RULE's pool)
VLLM_C512 = ("(Worker_DP0_EP0 pid=1542501) INFO 12-22 14:31:11 [gpu_worker.py:906] Available KV cache memory: 162.48 GiB\n"
             "(EngineCore_DP0 pid=1542313) INFO 12-22 14:33:56 [kv_cache_utils.py:1200] GPU KV cache size: 34,688,146 tokens, "
             "Maximum concurrency for 1,048,576 tokens per request: 33.08x\n"
             "(Worker_DP7_EP7 pid=1542502) INFO 12-22 14:33:56 [extensible_kv_cache.py:569] Extended KV cache to 542697 "
             "blocks (94.20 GiB).\n"
             "(Worker_DP5_EP5 pid=1542494) INFO 12-22 14:33:56 [extensible_kv_cache.py:569] Extended KV cache to 542697 "
             "blocks (94.20 GiB).\n")
VLLM_C1024 = ("(Worker_DP0_EP0 pid=2075325) INFO 12-22 19:11:08 [gpu_worker.py:906] Available KV cache memory: 161.58 GiB\n"
              "(EngineCore_DP0 pid=2075149) INFO 12-22 19:13:58 [kv_cache_utils.py:1200] GPU KV cache size: 34,175,332 tokens, "
              "Maximum concurrency for 1,048,576 tokens per request: 32.59x\n"
              "(Worker_DP3_EP3 pid=2075313) INFO 12-22 19:13:58 [extensible_kv_cache.py:569] Extended KV cache to 534674 "
              "blocks (92.80 GiB).\n"
              "(Worker_DP0_EP0 pid=2075325) INFO 12-22 19:13:58 [extensible_kv_cache.py:569] Extended KV cache to 534674 "
              "blocks (92.80 GiB).\n")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AtomCapacityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ga = load_module("gpu_admission_atom_capacity", HERE / "gpu_admission.py")
        cls.table = json.loads(TABLE.read_text())

    def capacity(self, text: str) -> dict:
        with tempfile.TemporaryDirectory() as name:
            log = Path(name) / "server.stderr.log"
            log.write_text(text, encoding="utf-8")
            return self.ga.server_capacity([log], 8)

    def test_server_capacity_reads_atoms_memory_budget_lines(self) -> None:
        cap = self.capacity(LOG)
        self.assertEqual([p["blocks"] for p in cap["atom_kv_pools"]], [895376, 895332, 902765])
        self.assertEqual(cap["kv_pool_gib_per_rank"], [159.038, 159.031, 160.351])
        self.assertEqual(cap["kv_pool_gib_min_rank"], 159.031)  # 895332 x 190720 B
        self.assertEqual(cap["token_capacity_per_rank"], [114608128, 114602496, 115553920])
        self.assertEqual(cap["token_capacity_min_rank"], 114602496)
        self.assertEqual(cap["atom_capacity_rule"], self.ga.ATOM_CAPACITY_RULE)
        self.assertNotIn("vllm_capacity_rule", cap)
        # a TokenSpeed or vLLM log is read as before (no ATOM key)
        ts = self.capacity("Cache profile: parent_bytes=3225600, P=1, parents=29058, token_capacity=29058\n")
        self.assertNotIn("atom_kv_pools", ts)
        self.assertEqual(ts["kv_pool_gib_min_rank"], round(29058 * 3225600 / 2**30, 3))
        # a Memory budget line without its capacity line: the pool, no token count
        cap = self.capacity(budget(895332).splitlines()[0] + "\n")
        self.assertEqual((cap["kv_pool_gib_min_rank"], cap["token_capacity_per_rank"]), (159.031, []))

    def test_the_tables_reference_layouts(self) -> None:
        """The served recipe environments (the configuration's with the job's --recipe-env overrides) find the
        measured layouts; a transport or transfer pool not measured finds none."""
        layout = lambda recipe, **env: self.ga.kv_layout(self.table, recipe, env)  # noqa: E731
        atom = dict(RECIPE_SYNTHETIC_ACCEPTANCE="3.51", RECIPE_MOONCAKE_PROTOCOL="tcp")
        for conc in ("256", "512"):
            config = json.loads((CONFIGS / f"agentic-atom-dep8-c{conc}.json").read_text())
            entry = self.table["layouts"][f"agentic-atom-dep8-c{conc}-tcp"]
            self.assertEqual((entry["recipe"], entry["recipe_env"]),
                             (config["recipe"], {**config["recipe_env"], "RECIPE_MOONCAKE_PROTOCOL": "tcp"}))
            self.assertEqual(layout("atom-dspark5-dep8.sh", RECIPE_CONC=conc, **atom), f"agentic-atom-dep8-c{conc}-tcp")
            # pool-neutral: the state and log directories, the TCP transport's threads and lanes, the master's lease
            self.assertEqual(layout("atom-dspark5-dep8.sh", RECIPE_CONC=conc, RECIPE_STATE_DIR="/s",
                                    RECIPE_MOONCAKE_DIR="/mc", RECIPE_MC_TCP_IO_THREADS="8",
                                    RECIPE_MC_TCP_LANES_PER_PEER="16", RECIPE_MC_KV_LEASE_TTL_MS="60000", **atom),
                             f"agentic-atom-dep8-c{conc}-tcp")
            # not measured: the published RDMA Store, a transfer pool of another size (taken from the KV budget)
            self.assertIsNone(layout("atom-dspark5-dep8.sh", RECIPE_CONC=conc, RECIPE_SYNTHETIC_ACCEPTANCE="3.51"))
            self.assertIsNone(layout("atom-dspark5-dep8.sh", RECIPE_CONC=conc, RECIPE_MOONCAKE_LOAD_POOL_MIB="4096",
                                     **atom))
        for conc in ("256", "512", "1024"):
            config = json.loads((CONFIGS / f"agentic-vllm-dep8-ee51a202-c{conc}.json").read_text())
            entry = self.table["layouts"][f"agentic-vllm-dep8-ee51a202-c{conc}"]
            self.assertEqual((entry["recipe"], entry["recipe_env"]), (config["recipe"], config["recipe_env"]))
            self.assertEqual(layout(config["recipe"], **config["recipe_env"], RECIPE_STEP_RECORD="on",
                                    RECIPE_STATE_DIR="/s"), f"agentic-vllm-dep8-ee51a202-c{conc}")
        # a concurrency the recipe has no override block for has no entry either
        self.assertIsNone(layout("vllm-dspark5-dep8-ee51a202.sh", RECIPE_CONC="1280", RECIPE_SYNTHETIC_ACCEPTANCE="3.51"))

    def test_the_measured_pools_match_their_entries(self) -> None:
        for layout, cap, status in (
            ("agentic-atom-dep8-c256-tcp", self.capacity(LOG), "match"),
            ("agentic-atom-dep8-c512-tcp", self.capacity(LOG), "match"),
            ("agentic-atom-dep8-c512-tcp", self.capacity(budget(890000)), "mismatch"),  # 158.08 GiB
            ("agentic-atom-dep8-c512-tcp", self.capacity("[atom 06:01:32] no pool line\n"), "capacity-unknown"),
            ("agentic-vllm-dep8-ee51a202-c256", self.capacity(VLLM_C512), "match"),
            # r1-vllm-hours' c512-h1 and c512-h2 logged C=256's pool (94.20 GiB); its c1024-h1 (max-num-seqs 160)
            # 1.40 GiB less, beyond tolerance_gib: each concurrency's start reads its own entry
            ("agentic-vllm-dep8-ee51a202-c512", self.capacity(VLLM_C512), "match"),
            ("agentic-vllm-dep8-ee51a202-c1024", self.capacity(VLLM_C1024), "match"),
            ("agentic-vllm-dep8-ee51a202-c1024", self.capacity(VLLM_C512), "mismatch"),
            ("agentic-vllm-dep8-ee51a202-c512", self.capacity(VLLM_C1024), "mismatch"),
        ):
            with self.subTest(layout=layout, status=status):
                expected = self.ga.kv_expected(self.table, layout, "unguarded", COMMIT)
                self.assertEqual(expected["status"], "expected")
                self.assertEqual(expected["tolerance_gib"], 0.5)
                self.assertEqual(self.ga.kv_capacity_check(cap, expected)["status"], status)

    def test_rejudge_emit_names_a_run_directorys_emit_record(self) -> None:
        """A run directory (not a kept point) holds no emit record, so --kv-table found no layout; --emit gives it the
        job's own record (r1-ref-up's atom-c256.job.emit.json lies beside its run directory)."""
        with tempfile.TemporaryDirectory() as name:
            run, emit = Path(name) / "atom-c256", Path(name) / "atom-c256.job.emit.json"
            run.mkdir()
            (run / "server.stderr.log").write_text(LOG)
            (run / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, "cache_profiles": []}))
            stored = {"status": "no-expected-value", "layout": None, "start_method": "unguarded",
                      "tokenspeed_commit": COMMIT}
            emit.write_text(json.dumps({
                "config": str(CONFIGS / "agentic-atom-dep8-c256.json"), "recipe": str(RECIPES / "atom-dspark5-dep8.sh"),
                "server_env": {"RECIPE_CONC": "256", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51", "RECIPE_STATE_DIR": "/s",
                               "RECIPE_MOONCAKE_DIR": "/mc", "RECIPE_MOONCAKE_PROTOCOL": "tcp", "MODEL_PATH": "/m"}}))
            without = self.ga.recheck_kv(run, stored, self.table, TABLE)
            self.assertEqual((without["status"], without.get("layout")), ("no-expected-value", None))
            check = self.ga.recheck_kv(run, stored, self.table, TABLE, emit=emit)
            self.assertEqual((check["status"], check["layout"], check["kv_pool_gib_min_rank"]),
                             ("match", "agentic-atom-dep8-c256-tcp", 159.031))
            self.assertEqual(check["rechecked"]["layout_from"], f"emit record's recipe and recipe_env (--emit {emit}, "
                             "kv_layout)")
            self.assertIn("re-parsed", check["rechecked"]["capacity_from"])
            refused = subprocess.run([sys.executable, str(HERE / "gpu_admission.py"), "rejudge", "--point", str(run),
                                      "--emit", str(emit)], text=True, capture_output=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("--emit needs --kv-table and exactly one --point", refused.stderr)


if __name__ == "__main__":
    unittest.main()
