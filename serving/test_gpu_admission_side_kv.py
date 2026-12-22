"""The toolkit kv-capacity entries of campaign dsv41-mi355-dep8-feature-ablation's sides that move the KV pool of set
R's layout (KV_CAPACITY_RULE, KV_SERVED_ENV_RULE): the TokenSpeed switches T1b (TOKENSPEED_DSV41_MXFP8_DEP8_TABLES=0),
T2 (TOKENSPEED_DSV41_WO_A_FP8=0) and T3 (TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0), each a served_env-guarded entry of
agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-waves placed before the defaults' entry
(which such a start also meets), and side S7's layout (RECIPE_KV_E4M3=v41 with the selected waves on, served with
TOKENSPEED_DSV41_PREFILL_FP8=0), ...-minload-kve4m3v41-waves. Up to toolkit 2ad2c580 `rejudge --kv-table` read
mismatch for r1b-T1b (+0.525 GiB), r1b-T2 (-0.614), r1b-gT1b, r1b-gT2 and r1c-T3 (+0.889), and no-expected-value
for r1c-S7 and r1c-g7. The parents below are each kept point's server-capacity.json (the same on all 8 DP ranks);
every point served TokenSpeed 4974ee1b, unguarded. Side S3's layout (trivial expert placement, no redundant experts,
RECIPE_EP_REDUNDANT_EXPERTS=off), ...-r0-minload-waves: up to toolkit 0e96dfb8 r2a-S3 and r2a-g3 read no-expected-value.
Sides S0a (RECIPE_ENGRAM_HOST_TABLE=on), S0b (RECIPE_PREFILL_GRAPH=off) and S1 (RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=
default), ...-r32-minload-waves-engramhost, -noprefillgraph and -nocap: up to toolkit b57269f their sides and GSM8K starts
read no-expected-value (r2-lease-b, r2-lease-c, r2-pool-c). No GPU."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KV_TABLE = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-waves"
S7_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-kve4m3v41-waves"
RECIPE = "tokenspeed-dspark5-dp8ep8-petit.sh"
F = "f1061d251511db24f0069eaf6fe9d235020cbea2"
TABLES_FROM = "2372bfc87b417b9289a9f1adafc9e1de2ad3e03d"  # TokenSpeed: adds TOKENSPEED_DSV41_MXFP8_DEP8_TABLES
HEAD = "4974ee1b15ac9b76570ff84eb9585061b71ad273"
PRESHUFFLE = "TOKENSPEED_DSV41_MXFP8_PRESHUFFLE"
GIB = 2**30
# the served TokenSpeed environment of every side below (point_served_env of the kept point: the job's --env, then the
# recipe's exports), apart from the side's own switch
R_ENV = {"TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS": "1", "TOKENSPEED_DSV41_PREFILL_FP8": "1",
         "TOKENSPEED_PETIT_STAGE2_SHARE_W2": "1024", "TOKENSPEED_PETIT_COMBINE_ZERO_FILLER": "1",
         "TOKENSPEED_PETIT_WEIGHT_POLICY": "1024", "TOKENSPEED_DSV41_SELECTED_WAVES": "1",
         "TOKENSPEED_JIT_COMPILE_CHECK": "off"}
# side: (its switch, its entry's value, {kept point: Cache profile parents at 4546560 B a parent})
SIDES = {
    "T1b": ("TOKENSPEED_DSV41_MXFP8_DEP8_TABLES", 125.594, {"r1b-T1b": 29661, "r1b-gT1b": 29661}),
    "T2": ("TOKENSPEED_DSV41_WO_A_FP8", 124.455, {"r1b-T2": 29392, "r1b-gT2": 29385}),
    "T3": ("TOKENSPEED_DSV41_SHARED_JOIN_MAIN", 125.958, {"r1c-T3": 29747, "r1c-gT3": 29747}),
}
PARENT_BYTES = 4546560
DEFAULTS_GIB = 125.069
# side S7: its RECIPE_* server_env (r1c-S7's S7.emit.json, the plan path aside), served env and starts
S7_RECIPE_ENV = {
    "RECIPE_CUDAGRAPH_DENSE_BS": "max", "RECIPE_CUDAGRAPH_MAX_BS": "160", "RECIPE_DECODE_LOG_INTERVAL": "1",
    "RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_EP_REDUNDANT_EXPERTS": "32",
    "RECIPE_EXPERT_PLACEMENT": "/c/r7-rep/plan/plan-2d-r32.pt", "RECIPE_GPU_MEMORY_UTILIZATION": "0.9",
    "RECIPE_HSA_NO_SCRATCH_RECLAIM": "1", "RECIPE_IDLE_CONNECTION_TIMEOUT": "900", "RECIPE_KV_CACHE_DTYPE": "fp8",
    "RECIPE_KV_E4M3": "v41", "RECIPE_LANGUAGE_MODEL_ONLY": "on", "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192",
    "RECIPE_MAX_MODEL_LEN": "1048558", "RECIPE_MAX_NUM_SEQS": "1280", "RECIPE_METRICS": "on",
    "RECIPE_MIXED_BATCH": "on", "RECIPE_PARSERS": "deepseek_v41", "RECIPE_PETIT_CHUNK_BOUND": "32768",
    "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "16",
    "RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PREFILL_GRAPH": "on", "RECIPE_PREFILL_SINGLE_ROUND": "on",
    "RECIPE_PREFIX_CACHING": "on", "RECIPE_REQUEST_TIMEOUT_SECS": "14400", "RECIPE_SELECTED_WAVES": "on",
    "RECIPE_SESSION_AFFINITY": "correlation-id-min-load", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51"}
S7_SERVED = {**R_ENV, "TOKENSPEED_DSV41_PREFILL_FP8": "0", "TOKENSPEED_DSV41_KV_E4M3": "0"}
S7_STARTS = {"r1c-S7": 41627, "r1c-g7": 41800}
S7_PARENT_BYTES = 3225600
# side S3 (group 3 off): trivial expert placement, no redundant experts (r2a-S3's S3.emit.json recipe_env_overrides
# RECIPE_EXPERT_PLACEMENT=trivial RECIPE_EP_REDUNDANT_EXPERTS=off); served with set R's environment
S3_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r0-minload-waves"
S3_RECIPE_ENV = {**{k: v for k, v in S7_RECIPE_ENV.items() if k != "RECIPE_KV_E4M3"},
                 "RECIPE_EXPERT_PLACEMENT": "trivial", "RECIPE_EP_REDUNDANT_EXPERTS": "off"}
S3_STARTS = {"r2a-S3": 30968, "r2a-g3": 30968}
S3_GIB = 131.128
# sides S0a, S0b, S1 (groups 0a, 0b, 1 off): set R's recipe environment with one variable changed, served with set R's
# environment; (variable, value, entry's GiB, {kept point: parents})
S0_SIDES = {
    "engramhost": ("RECIPE_ENGRAM_HOST_TABLE", "on", 148.688, {"r2b-S0a": 35115, "r2b-g0a": 35167}),
    "noprefillgraph": ("RECIPE_PREFILL_GRAPH", "off", 135.278, {"r2c-S0b": 31948, "r2c-g0b": 31948}),
    "nocap": ("RECIPE_LONG_PREFILL_TOKEN_THRESHOLD", "default", 125.319, {"r2c-S1": 29596, "r2c-g1": 29537}),
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def capacity(parents: int, parent_bytes: int = PARENT_BYTES) -> dict:
    return {"cache_profiles": [{"parent_bytes": parent_bytes, "P": 256, "parents": parents}] * 8}


class SideKvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_side_kv", HERE / "gpu_admission.py")
        cls.table = json.loads(KV_TABLE.read_text(encoding="utf-8"))

    def check(self, layout: str, commit: str, served: dict | None, parents: int, parent_bytes: int = PARENT_BYTES):
        return self.g.kv_capacity_check(capacity(parents, parent_bytes),
                                        self.g.kv_expected(self.table, layout, "unguarded", commit, None, served))

    def test_each_switch_side_matches_its_own_entry(self) -> None:
        for side, (switch, value, starts) in SIDES.items():
            served = {**R_ENV, switch: "0"}
            for point, parents in starts.items():
                with self.subTest(side=side, point=point):
                    check = self.check(LAYOUT, HEAD, served, parents)
                    self.assertEqual((check["status"], check["expected_gib"]), ("match", value))
                    self.assertEqual(check["served_env"], {PRESHUFFLE: None, switch: "0"})
                    self.assertLessEqual(abs(check["difference_gib"]), 0.03)
                    # the defaults' value, which such a start read before, is more than tolerance_gib away
                    self.assertGreater(abs(round(parents * PARENT_BYTES / GIB, 3) - DEFAULTS_GIB), 0.5)
            # the side's value is its own start's pool
            self.assertEqual(value, round(next(iter(starts.values())) * PARENT_BYTES / GIB, 3))

    def test_the_defaults_and_other_values_of_the_switch_read_the_defaults_entry(self) -> None:
        for side, (switch, _, _) in SIDES.items():
            for served in (R_ENV, {**R_ENV, switch: "1"}, {**R_ENV, switch: ""}):
                with self.subTest(side=side, served=served.get(switch)):
                    check = self.check(LAYOUT, HEAD, served, 29537)
                    self.assertEqual((check["status"], check["expected_gib"], check["served_env"]),
                                     ("match", DEFAULTS_GIB, {PRESHUFFLE: None}))
            # with the preshuffle switch on, the switched entry, as before
            self.assertEqual(self.check(LAYOUT, HEAD, {**R_ENV, switch: "0", PRESHUFFLE: "1"}, 30055)["expected_gib"],
                             127.262)
            # an unknown served environment meets no guard
            self.assertEqual(self.check(LAYOUT, HEAD, None, 29537)["status"], "no-expected-value")

    def test_the_dep8_tables_entry_starts_at_the_commit_that_adds_the_switch(self) -> None:
        served = {**R_ENV, "TOKENSPEED_DSV41_MXFP8_DEP8_TABLES": "0"}
        self.assertEqual(self.check(LAYOUT, TABLES_FROM, served, 29661)["expected_gib"], 125.594)
        # at f1061d25 the variable is read by nothing: the defaults' entry
        self.assertEqual(self.check(LAYOUT, F, served, 29537)["expected_gib"], DEFAULTS_GIB)
        for switch in ("TOKENSPEED_DSV41_WO_A_FP8", "TOKENSPEED_DSV41_SHARED_JOIN_MAIN"):
            self.assertNotEqual(self.check(LAYOUT, F, {**R_ENV, switch: "0"}, 29537)["expected_gib"], DEFAULTS_GIB)

    def test_side_s7_layout(self) -> None:
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, S7_RECIPE_ENV), S7_LAYOUT)
        expected = self.g.kv_expected(self.table, S7_LAYOUT, "unguarded", HEAD, None, S7_SERVED)
        # the mean of the two starts' pools: each start's own value is more than tolerance_gib from the other's
        pools = [parents * S7_PARENT_BYTES / GIB for parents in S7_STARTS.values()]
        self.assertGreater(abs(pools[0] - pools[1]), 0.5)
        self.assertEqual(expected["kv_pool_gib_per_rank"], round(sum(pools) / 2, 3))
        for point, parents in S7_STARTS.items():
            with self.subTest(point=point):
                check = self.g.kv_capacity_check(capacity(parents, S7_PARENT_BYTES), expected)
                self.assertEqual(check["status"], "match")
        # the prefill FP8 on (not measured) or an unknown environment: no value
        for served in ({**S7_SERVED, "TOKENSPEED_DSV41_PREFILL_FP8": "1"}, None):
            self.assertEqual(self.g.kv_expected(self.table, S7_LAYOUT, "unguarded", HEAD, None, served)["status"],
                             "no-expected-value")
        # S67's layout (waves off) is unchanged
        self.assertNotEqual(self.g.kv_layout(self.table, RECIPE, {**S7_RECIPE_ENV, "RECIPE_SELECTED_WAVES": "off"}),
                            S7_LAYOUT)

    def test_side_s3_layout(self) -> None:
        # S3's recipe environment (placement trivial, redundant experts off) finds its own layout; up to toolkit
        # 0e96dfb8 it found none, and rejudge --kv-table read no-expected-value for r2a-S3 and r2a-g3
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, S3_RECIPE_ENV), S3_LAYOUT)
        # the placement is pool-neutral: a plan file in its place finds the same layout
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, {**S3_RECIPE_ENV,
                                                               "RECIPE_EXPERT_PLACEMENT": "/c/plan.pt"}), S3_LAYOUT)
        # set R's 32 redundant experts keep set R's layout
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, {**S3_RECIPE_ENV, "RECIPE_EP_REDUNDANT_EXPERTS": "32"}),
                         LAYOUT)
        for commit in (F, HEAD):
            expected = self.g.kv_expected(self.table, S3_LAYOUT, "unguarded", commit, None, R_ENV)
            self.assertEqual((expected["status"], expected["kv_pool_gib_per_rank"], expected["entry"]["served_env"]),
                             ("expected", S3_GIB, {PRESHUFFLE: None}))
        for point, parents in S3_STARTS.items():
            with self.subTest(point=point):
                check = self.check(S3_LAYOUT, HEAD, R_ENV, parents)
                self.assertEqual((check["status"], check["difference_gib"]), ("match", 0.0))
                self.assertEqual(S3_GIB, round(parents * PARENT_BYTES / GIB, 3))
                # set R's defaults' value is more than tolerance_gib away: S3's pool is its own
                self.assertGreater(abs(S3_GIB - DEFAULTS_GIB), 0.5)
                self.assertEqual(self.check(LAYOUT, HEAD, R_ENV, parents)["status"], "mismatch")
        # the preshuffle opt-in (not measured), an unknown served environment or a commit before f1061d25: no value
        for served, commit in (({**R_ENV, PRESHUFFLE: "1"}, HEAD), (None, HEAD),
                               (R_ENV, "7db6426302b79e11c66f27cd84d51e25b498fa27")):
            self.assertEqual(self.g.kv_expected(self.table, S3_LAYOUT, "unguarded", commit, None, served)["status"],
                             "no-expected-value")
        self.assertEqual(self.table["layouts"][S3_LAYOUT]["expected"]["guarded"], [])

    def test_sides_s0a_s0b_s1_layouts(self) -> None:
        r_env = {k: v for k, v in S7_RECIPE_ENV.items() if k != "RECIPE_KV_E4M3"}
        self.assertEqual(self.g.kv_layout(self.table, RECIPE, r_env), LAYOUT)
        for suffix, (var, value, gib, starts) in S0_SIDES.items():
            name = f"{LAYOUT}-{suffix}"
            with self.subTest(layout=name):
                self.assertEqual(self.g.kv_layout(self.table, RECIPE, {**r_env, var: value}), name)
                for commit in (F, HEAD):
                    expected = self.g.kv_expected(self.table, name, "unguarded", commit, None, R_ENV)
                    self.assertEqual((expected["status"], expected["kv_pool_gib_per_rank"],
                                      expected["entry"]["served_env"]), ("expected", gib, {PRESHUFFLE: None}))
                for point, parents in starts.items():  # the side and its GSM8K start, within tolerance_gib
                    self.assertEqual(self.check(name, HEAD, R_ENV, parents)["status"], "match", point)
                self.assertEqual(gib, round(starts[min(starts, key=lambda p: "-g" in p)] * PARENT_BYTES / GIB, 3))
                self.assertEqual(self.g.kv_expected(self.table, name, "unguarded", HEAD, None,
                                                    {**R_ENV, PRESHUFFLE: "1"})["status"], "no-expected-value")
                self.assertEqual(self.table["layouts"][name]["expected"]["guarded"], [])
        # S0a's and S0b's pools are their own: set R's defaults' value is more than tolerance_gib away
        for suffix in ("engramhost", "noprefillgraph"):
            self.assertGreater(abs(S0_SIDES[suffix][2] - DEFAULTS_GIB), 0.5)

    def test_rejudge_rechecks_a_kept_side_point(self) -> None:
        # a synthetic r1c-T3-like point: its emit record, job, env file and capacity, as keep_point.sh keeps them
        with tempfile.TemporaryDirectory() as name:
            point = Path(name) / "r1c-T3"
            point.mkdir()
            env = {k: v for k, v in R_ENV.items() if k not in ("TOKENSPEED_DSV41_SELECTED_WAVES",
                                                                "TOKENSPEED_JIT_COMPILE_CHECK")}
            (point / "T3.env").write_text("".join(f"export {k}={v}\n" for k, v in env.items())
                                          + "export TOKENSPEED_DSV41_SHARED_JOIN_MAIN=0\n")
            (point / "T3.job").write_text('#!/bin/bash\nfor env_file in /c/jobs/T3.env; do set -a; . "$env_file"; '
                                          'set +a; done\n')
            (point / "T3.emit.json").write_text(json.dumps({
                "config": "/ct/serving-config/agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-"
                          "rev23f152f6.json",
                "recipe": f"/tk/serving/recipes/deepseek-v4.1-flash/{RECIPE}", "emitted_job": "/c/jobs/T3.job",
                "server_env": {k: v for k, v in S7_RECIPE_ENV.items() if k != "RECIPE_KV_E4M3"},
                "recipe_argv": {"env": {"TOKENSPEED_DSV41_SELECTED_WAVES": "1"}}}))
            (point / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, **capacity(29747)}))
            stored = {"status": "mismatch", "start_method": "unguarded", "tokenspeed_commit": HEAD}
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["layout"], check["expected_gib"], check["kv_pool_gib_min_rank"],
                              check["difference_gib"]), ("match", LAYOUT, 125.958, 125.958, 0.0))

    def test_rejudge_rechecks_a_kept_s3_point(self) -> None:
        # a synthetic r2a-S3-like point: the configuration's stem names no layout, its emit record's recipe and RECIPE_*
        # server_env give S3's (point_recipe_layout); its served environment is set R's
        with tempfile.TemporaryDirectory() as name:
            point = Path(name) / "r2a-S3"
            point.mkdir()
            env = {k: v for k, v in R_ENV.items() if k not in ("TOKENSPEED_DSV41_SELECTED_WAVES",
                                                                "TOKENSPEED_JIT_COMPILE_CHECK")}
            (point / "S3.env").write_text("".join(f"export {k}={v}\n" for k, v in env.items()))
            (point / "S3.job").write_text('#!/bin/bash\nfor env_file in /c/jobs/S3.env; do set -a; . "$env_file"; '
                                          'set +a; done\n')
            (point / "S3.emit.json").write_text(json.dumps({
                "config": "/ct/serving-config/agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-"
                          "rev23f152f6.json",
                "recipe": f"/tk/serving/recipes/deepseek-v4.1-flash/{RECIPE}", "emitted_job": "/c/jobs/S3.job",
                "server_env": S3_RECIPE_ENV,
                "recipe_argv": {"env": {"TOKENSPEED_DSV41_SELECTED_WAVES": "1"}}}))
            (point / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, **capacity(30968)}))
            self.assertEqual(self.g.point_recipe_layout(point, self.table), (S3_LAYOUT, "S3.emit.json"))
            stored = {"status": "no-expected-value", "reason": "layout None not in the kv-capacity table",
                      "layout": None, "start_method": "unguarded", "tokenspeed_commit": HEAD}
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["layout"], check["expected_gib"], check["kv_pool_gib_min_rank"],
                              check["difference_gib"]), ("match", S3_LAYOUT, S3_GIB, S3_GIB, 0.0))


if __name__ == "__main__":
    unittest.main()
