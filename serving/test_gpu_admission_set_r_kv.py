"""The toolkit kv-capacity layout of campaign dsv41-mi355-dep8-token-time's set R (KV_CAPACITY_RULE): its serving
configuration agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate14-c1024-vllm-baseline-rev23f152f6 served with the
job's --recipe-env overrides, which no configuration stem names, so a kept point finds it by its emit record's
recipe and RECIPE_* server_env (point_recipe_layout) and an emitted job by kv_layout of the configuration's recipe_env
with the overrides (manage_server.kv_table_and_layout). The server_env below is r5-pair-a's (round 0005, a.emit.json,
TokenSpeed 7db64263), the same in every set R start of rounds 0003-0005; the Cache profile parents are each kept
point's server-capacity.json (parent_bytes 4,546,560 on all 8 DP ranks). Without the table entry every one of them
read no-expected-value (layout None), so a point whose load window was only tolerable did not count. No GPU."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KV_TABLE = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-waves"
CONFIG = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate14-c1024-vllm-baseline-rev23f152f6"
RECIPE = "tokenspeed-dspark5-dp8ep8-petit.sh"
A = "7db6426302b79e11c66f27cd84d51e25b498fa27"
B = "f1061d251511db24f0069eaf6fe9d235020cbea2"
PARENT_BYTES = 4546560
GIB = 2**30
# the configuration's recipe_env (the campaign tools' serving-config/ file, gate 14/14)
CONFIG_ENV = {
    "RECIPE_KV_CACHE_DTYPE": "fp8", "RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768",
    "RECIPE_PREFIX_CACHING": "on", "RECIPE_PARSERS": "deepseek_v41", "RECIPE_METRICS": "on",
    "RECIPE_MAX_MODEL_LEN": "1048558", "RECIPE_IDLE_CONNECTION_TIMEOUT": "900", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51",
    "RECIPE_MAX_NUM_SEQS": "1280", "RECIPE_CUDAGRAPH_MAX_BS": "160", "RECIPE_CUDAGRAPH_DENSE_BS": "max",
    "RECIPE_SESSION_AFFINITY": "correlation-id", "RECIPE_MIXED_BATCH": "on", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "14",
    "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "14", "RECIPE_PREFILL_SINGLE_ROUND": "on",
    "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192", "RECIPE_LANGUAGE_MODEL_ONLY": "on",
    "RECIPE_DECODE_LOG_INTERVAL": "1", "RECIPE_REQUEST_TIMEOUT_SECS": "14400", "RECIPE_HSA_NO_SCRATCH_RECLAIM": "1",
    "RECIPE_GPU_MEMORY_UTILIZATION": "0.9", "RECIPE_PREFILL_GRAPH": "on", "RECIPE_ENGRAM_HOST_TABLE": "off"}
# set R's --recipe-env overrides (r5-pair-a's a.emit.json recipe_env_overrides)
OVERRIDES = {
    "RECIPE_GPU_MEMORY_UTILIZATION": "0.9", "RECIPE_SELECTED_WAVES": "on",
    "RECIPE_EXPERT_PLACEMENT": "/c/r7-rep/plan/plan-2d-r32.pt", "RECIPE_EP_REDUNDANT_EXPERTS": "32",
    "RECIPE_SESSION_AFFINITY": "correlation-id-min-load", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "16",
    "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16"}
# kept point: (TokenSpeed commit, Cache profile parents, load window admissible)
STARTS = {
    "r5-gate-a": (A, 29596, True), "r5-gate-b": (A, 29537, True), "r5-gate-c": (A, 29592, False),
    "r5-pair-a": (A, 29537, False), "r5-pair-b": (B, 30055, True), "r5-pair-g": (B, 30048, True),
    "r5-pair-h1": (B, 30055, True), "r5-pair-h2": (B, 30055, True)}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SetRLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_set_r_kv", HERE / "gpu_admission.py")
        cls.table = json.loads(KV_TABLE.read_text(encoding="utf-8"))

    def server_env(self) -> dict:
        return {"MODEL_PATH": "/m", "SERVER_PORT": "24380", **CONFIG_ENV, **OVERRIDES}

    def test_the_configuration_with_set_rs_overrides_finds_the_layout_and_without_them_none(self) -> None:
        env = {k: v for k, v in self.server_env().items() if k.startswith("RECIPE_")}
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, env), LAYOUT)
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, {**CONFIG_ENV, **OVERRIDES}), LAYOUT)  # an emitted job
        # the configuration as it stands, or without one pool-changing override, is not set R's layout
        self.assertIsNone(self.g.kv_layout(self.table, RECIPE, CONFIG_ENV))
        for name in ("RECIPE_EP_REDUNDANT_EXPERTS", "RECIPE_SELECTED_WAVES", "RECIPE_SESSION_AFFINITY"):
            with self.subTest(without=name):
                self.assertIsNone(self.g.kv_layout(self.table, RECIPE, {k: v for k, v in env.items() if k != name}))
        self.assertIsNone(self.g.kv_layout(self.table, RECIPE, {**env, "RECIPE_EP_REDUNDANT_EXPERTS": "16"}))
        # no configuration stem names it, so a run of the configuration without the overrides never reads it
        self.assertNotIn(CONFIG, self.table["layouts"])

    def test_each_set_r_start_matches_its_commits_entry(self) -> None:
        self.assertEqual(self.g.kv_expected(self.table, LAYOUT, "unguarded", A)["kv_pool_gib_per_rank"], 125.069)
        self.assertEqual(self.g.kv_expected(self.table, LAYOUT, "unguarded", B)["kv_pool_gib_per_rank"], 127.262)
        for point, (commit, parents, _admissible) in STARTS.items():
            with self.subTest(point=point):
                expected = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit)
                capacity = {"cache_profiles": [{"parents": parents, "parent_bytes": PARENT_BYTES}] * 8}
                check = self.g.kv_capacity_check(capacity, expected)
                self.assertEqual(check["status"], "match")
                self.assertEqual(check["kv_pool_gib_min_rank"], round(parents * PARENT_BYTES / GIB, 3))
        # each entry's value is an admissible-load start's pool
        for commit, gib in ((A, 125.069), (B, 127.262)):
            self.assertIn(gib, [round(p * PARENT_BYTES / GIB, 3) for c, p, ok in STARTS.values() if c == commit and ok])
        # the other commit's pool is 2.193 GiB away: each commit reads only its own entry
        cross = self.g.kv_capacity_check({"cache_profiles": [{"parents": 30055, "parent_bytes": PARENT_BYTES}] * 8},
                                         self.g.kv_expected(self.table, LAYOUT, "unguarded", A))
        self.assertEqual((cross["status"], cross["difference_gib"]), ("mismatch", 2.193))
        for commit, method in (("c" * 40, "unguarded"), (A, "guarded")):
            self.assertEqual(self.g.kv_expected(self.table, LAYOUT, method, commit)["status"], "no-expected-value")

    def test_rejudge_rechecks_a_kept_set_r_point_by_its_emit_record(self) -> None:
        stored = {"status": "no-expected-value", "reason": "layout None not in the kv-capacity table", "layout": None,
                  "start_method": "unguarded", "tokenspeed_commit": A}
        with tempfile.TemporaryDirectory() as name:
            point = Path(name) / "r5-gate-c"
            point.mkdir()
            (point / "c.emit.json").write_text(json.dumps({
                "config": f"/ct/serving-config/{CONFIG}.json",
                "recipe": f"/tk/serving/recipes/deepseek-v4.1-flash/{RECIPE}", "server_env": self.server_env()}))
            (point / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, "cache_profiles": [
                {"parent_bytes": PARENT_BYTES, "P": 256, "parents": 29592, "token_capacity": 29592 * 256}] * 8}))
            self.assertEqual(self.g.point_recipe_layout(point, self.table), (LAYOUT, "c.emit.json"))
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["layout"], check["expected_gib"], check["kv_pool_gib_min_rank"],
                              check["difference_gib"]), ("match", LAYOUT, 125.069, 125.302, 0.233))
            self.assertEqual(check["rechecked"]["layout_from"], "emit record's recipe and recipe_env (c.emit.json, kv_layout)")
            short = json.loads((point / "server-capacity.json").read_text())
            for profile in short["cache_profiles"]:
                profile["parents"] = 29400  # 124.489 GiB: 0.580 below, outside the 0.5 GiB tolerance
            (point / "server-capacity.json").write_text(json.dumps(short))
            self.assertEqual(self.g.recheck_kv(point, stored, self.table, KV_TABLE)["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
