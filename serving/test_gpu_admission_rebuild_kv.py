"""The toolkit kv-capacity layouts of campaign dsv41-mi355-dep8-rebuild-on-main's rebuilt configuration on the
reworked TokenSpeed branch (the dispatch rework: every carried kernel and table by default in its region, no
TOKENSPEED_* variable set), with 32 redundant experts under live rebalancing (r3-place's l2 settings) or the offline
plan: ...-gate16-c1024-vllm-baseline-r32-live-minload-rebuilt and -r32-offline-minload-rebuilt. kv_layout finds the
layout from the C=1024 configuration's recipe_env and the start's --recipe-env. The live layout holds the measured
pools of r3-final's F (3a44f5be) and r3-final2's F (50361f2e), each its own commit; elsewhere it gives
no-expected-value. The offline layout is not measured: kv_expected gives no-expected-value with the prediction, and
kv_capacity_check keeps it beside the start's pool (KV_CAPACITY_RULE: never pass by default). The prediction's
arithmetic, and why the live layout's came 37.5-39.0 GiB low, are re-derived here from the measured values the table
cites. No GPU."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KV_TABLE = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
RECIPE = "tokenspeed-dspark5-dp8ep8-petit.sh"
LIVE = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-r32-live-minload-rebuilt"
OFFLINE = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-r32-offline-minload-rebuilt"
GIB = 2**30
E4M3, V41 = 4546560, 3225600  # Cache profile parent_bytes: E4M3 rows, V4.1 rows (DSpark, P=256)
# the recipe_env of campaign dsv41-mi355-dep8-token-time's serving configuration
# agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-rev23f152f6.json (SHA-256
# d6af4b88563673721765f4a3d2c4d6f957df9ae2263d4d846b923d48c8abe9d7)
CONFIG_ENV = {
    "RECIPE_KV_CACHE_DTYPE": "fp8", "RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768",
    "RECIPE_PREFIX_CACHING": "on", "RECIPE_PARSERS": "deepseek_v41", "RECIPE_METRICS": "on",
    "RECIPE_MAX_MODEL_LEN": "1048558", "RECIPE_IDLE_CONNECTION_TIMEOUT": "900", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51",
    "RECIPE_MAX_NUM_SEQS": "1280", "RECIPE_CUDAGRAPH_MAX_BS": "160", "RECIPE_CUDAGRAPH_DENSE_BS": "max",
    "RECIPE_SESSION_AFFINITY": "correlation-id", "RECIPE_MIXED_BATCH": "on", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "16",
    "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16", "RECIPE_PREFILL_SINGLE_ROUND": "on",
    "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192", "RECIPE_LANGUAGE_MODEL_ONLY": "on", "RECIPE_DECODE_LOG_INTERVAL": "1",
    "RECIPE_REQUEST_TIMEOUT_SECS": "14400", "RECIPE_HSA_NO_SCRATCH_RECLAIM": "1", "RECIPE_GPU_MEMORY_UTILIZATION": "0.9",
    "RECIPE_PREFILL_GRAPH": "on", "RECIPE_ENGRAM_HOST_TABLE": "off"}
# the start's --recipe-env: the reference's but RECIPE_ENGRAM_IRIS_SHARDS and the cap's override, then the placement
START = {"RECIPE_GPU_MEMORY_UTILIZATION": "0.9", "RECIPE_SESSION_AFFINITY": "correlation-id-min-load",
         "RECIPE_ENGRAM_HOST_TABLE": "off"}
LIVE2 = {"RECIPE_EXPERT_PLACEMENT": "trivial", "RECIPE_EP_REDUNDANT_EXPERTS": "32", "RECIPE_EPLB": "on",
         "RECIPE_EPLB_INTERVAL": "1000", "RECIPE_EPLB_WINDOW": "1000", "RECIPE_EPLB_LAYERS_PER_CHUNK": "4",
         "RECIPE_EPLB_ALGORITHM": "vector_lpt", "RECIPE_EPLB_BALANCE_DRAFT": "off",
         "RECIPE_EPLB_MIN_BALANCE_GAIN": "0.02"}
OFFLINE_PLAN = {"RECIPE_EXPERT_PLACEMENT": "/c/r7-rep/plan-2d-r32.pt", "RECIPE_EP_REDUNDANT_EXPERTS": "32"}
REWORKED = "9aab78e1232bdc0f1600ad0f99308207b4bd9546"  # a commit of the reworked branch (r3-rw-merge)
# measured parents a rank the prediction cites (each kept start's server-capacity.json, all 8 DP ranks equal)
PARENTS = {"gall2": (20622, E4M3), "all-b": (21391, E4M3), "ref-g": (43180, V41), "gl": (38496, V41),
           "l2": (38500, V41), "gl2": (38333, V41), "o1": (39148, V41), "F": (27292, E4M3), "F2": (26918, E4M3)}
F_COMMIT = "3a44f5be75c9a0afe45c3484dc78772edb6cd7d0"  # r3-final's F
F2_COMMIT = "50361f2e6663ec981628be969320f0bdba0cd1b5"  # r3-final2's F
# the region tables' forcing switches on the reworked branch (3a44f5be and 50361f2e), none of which F or F2 served
FORCING = ("TOKENSPEED_DSV41_MXFP8_DEP8", "TOKENSPEED_DSV41_KV_E4M3", "TOKENSPEED_DSV41_DECODE_INDEX",
           "TOKENSPEED_DSV41_PREFILL_INDEX", "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS", "TOKENSPEED_PETIT_DECODE_MODES",
           "TOKENSPEED_PETIT_SHARE_W2")
# server-capacity.json, DP rank 0: free GiB after the main model's and the draft model's weights
# (load_weight_begin_avail_gb[0], load_weight_end_avail_gb[8]) and the KV pool
FREE = {"gall2": (282.5, 188.96, 87.32), "l2": (281.83, 176.21, 115.657), "F": (282.46, 176.46, 115.563)}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def gib(name: str) -> float:
    parents, parent_bytes = PARENTS[name]
    return parents * parent_bytes / GIB


class RebuiltKvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_rebuild_kv", HERE / "gpu_admission.py")
        cls.table = json.loads(KV_TABLE.read_text(encoding="utf-8"))

    def layout(self, *overrides: dict) -> str | None:
        env = dict(CONFIG_ENV)
        for extra in overrides:
            env.update(extra)
        return self.g.kv_layout(self.table, RECIPE, env)

    def test_the_reworked_start_finds_its_layout(self) -> None:
        self.assertEqual(self.layout(START, LIVE2), LIVE)
        self.assertEqual(self.layout(START, OFFLINE_PLAN), OFFLINE)
        # pool-neutral additions (an OTLP sink, the load recorder, another placement file) keep the layout
        self.assertEqual(self.layout(START, LIVE2, {"RECIPE_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:1/v1/traces",
                                                    "RECIPE_EXPERT_LOAD_RECORD": "on"}), LIVE)
        self.assertEqual(self.layout(START, OFFLINE_PLAN, {"RECIPE_EXPERT_PLACEMENT": "/other/plan.pt"}), OFFLINE)

    def test_a_start_that_exports_a_switch_or_lifts_the_cap_is_another_layout(self) -> None:
        # r3-place's l2 (a937d3a1: the shards and the route hash by variable, the cap off) and every variable that
        # exports a TOKENSPEED_* switch are not this layout
        for extra in ({"RECIPE_ENGRAM_IRIS_SHARDS": "on"}, {"RECIPE_EPLB_ROUTE_HASH": "on"},
                      {"RECIPE_KV_E4M3": "on"}, {"RECIPE_KV_E4M3": "v41"}, {"RECIPE_SELECTED_WAVES": "on"},
                      {"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "default"}):
            with self.subTest(extra=extra):
                self.assertNotIn(self.layout(START, LIVE2, extra), (LIVE, OFFLINE))

    def test_the_live_layout_holds_the_two_measured_f_starts(self) -> None:
        """r3-final's F and r3-final2's F (unguarded, admissible load windows, no TOKENSPEED_* served) are the live
        layout's expected pools at their own commits: each start's pool matches its own entry and not the other's
        (1.584 GiB apart, above tolerance_gib); a start serving a forcing switch, or another reworked commit, reads
        no-expected-value."""
        for name, commit, other in (("F", F_COMMIT, F2_COMMIT), ("F2", F2_COMMIT, F_COMMIT)):
            pool = {"cache_profiles": [{"parent_bytes": E4M3, "P": 256, "parents": PARENTS[name][0]}] * 8}
            with self.subTest(start=name):
                expected = self.g.kv_expected(self.table, LIVE, "unguarded", commit, None, {})
                self.assertEqual(expected["status"], "expected")
                self.assertAlmostEqual(expected["kv_pool_gib_per_rank"], gib(name), places=3)
                self.assertEqual(sorted(expected["entry"]["served_env"]), sorted(FORCING))
                self.assertEqual(self.g.kv_capacity_check(pool, expected)["status"], "match")
                elsewhere = self.g.kv_expected(self.table, LIVE, "unguarded", other, None, {})
                self.assertEqual(self.g.kv_capacity_check(pool, elsewhere)["status"], "mismatch")
                forced = self.g.kv_expected(self.table, LIVE, "unguarded", commit, None,
                                            {"TOKENSPEED_DSV41_MXFP8_DEP8": "main"})
                self.assertEqual(forced["status"], "no-expected-value")
        self.assertEqual(self.g.kv_expected(self.table, LIVE, "unguarded", REWORKED, None, {})["status"],
                         "no-expected-value")

    def test_why_the_live_prediction_was_low(self) -> None:
        """The prediction's base starts (the retired switch set) held about 41 GiB a rank outside the KV pool that F
        does not; F holds what the live reference l2 holds; the placement term matched F's extra weights."""
        live = self.table["layouts"][LIVE]["predicted"]["unguarded"]
        self.assertAlmostEqual(gib("F") - live["kv_pool_gib_per_rank_high"], 39.046, places=3)
        self.assertAlmostEqual(gib("F2") - live["kv_pool_gib_per_rank_high"], 37.462, places=3)
        outside = {name: free - kv for name, (_, free, kv) in FREE.items()}
        self.assertAlmostEqual(outside["gall2"] - outside["F"], 40.74, places=2)
        self.assertLess(abs(outside["F"] - outside["l2"]), 0.5)
        weights = {name: begin - free for name, (begin, free, _) in FREE.items()}
        self.assertAlmostEqual(weights["F"] - weights["gall2"], 12.46, places=2)

    def test_a_start_reads_no_expected_value_with_the_prediction(self) -> None:
        for layout in (OFFLINE,):
            for commit in (REWORKED, "a937d3a1d2cf632283240fd1bf2567a9f81573a4"):
                with self.subTest(layout=layout, commit=commit):
                    expected = self.g.kv_expected(self.table, layout, "unguarded", commit, None, {})
                    self.assertEqual(expected["status"], "no-expected-value")
                    self.assertEqual(expected["reason"], f"no measured value for {layout} started unguarded")
                    predicted = expected["predicted"]
                    self.assertLess(predicted["kv_pool_gib_per_rank_low"], predicted["kv_pool_gib_per_rank_high"])
                    check = self.g.kv_capacity_check(
                        {"cache_profiles": [{"parent_bytes": E4M3, "P": 256, "parents": 17500}] * 8}, expected)
                    self.assertEqual((check["status"], check["predicted"]), ("no-expected-value", predicted))
            self.assertEqual(self.g.kv_expected(self.table, layout, "guarded", REWORKED)["status"],
                             "no-expected-value")

    def test_the_prediction_is_the_cited_pools_arithmetic(self) -> None:
        live = self.table["layouts"][LIVE]["predicted"]["unguarded"]
        offline = self.table["layouts"][OFFLINE]["predicted"]["unguarded"]
        placement_live = [gib("ref-g") - gib(name) for name in ("gl", "l2", "gl2")]
        self.assertAlmostEqual(live["kv_pool_gib_per_rank_low"], gib("gall2") - max(placement_live), places=3)
        self.assertAlmostEqual(live["kv_pool_gib_per_rank_high"], gib("all-b") - min(placement_live), places=3)
        self.assertAlmostEqual(offline["kv_pool_gib_per_rank_low"], gib("gall2") - (gib("ref-g") - gib("o1")), places=3)
        self.assertAlmostEqual(offline["kv_pool_gib_per_rank_high"], gib("all-b") - (gib("ref-g") - gib("o1")),
                               places=3)


if __name__ == "__main__":
    unittest.main()
