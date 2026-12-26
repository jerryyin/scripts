"""The toolkit kv-capacity layout of campaign dsv41-mi355-dep8-token-time's set R (KV_CAPACITY_RULE): its serving
configuration agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate14-c1024-vllm-baseline-rev23f152f6 served with the
job's --recipe-env overrides, which no configuration stem names, so a kept point finds it by its emit record's
recipe and RECIPE_* server_env (point_recipe_layout) and an emitted job by kv_layout of the configuration's recipe_env
with the overrides (manage_server.kv_table_and_layout). The server_env below is r5-pair-a's (round 0005, a.emit.json,
TokenSpeed 7db64263), the same in every set R start of rounds 0003-0005; the Cache profile parents are each kept
point's server-capacity.json (parent_bytes 4,546,560 on all 8 DP ranks). Without the table entry every one of them
read no-expected-value (layout None), so a point whose load window was only tolerable did not count. From f1061d25
through 4974ee1b (campaign dsv41-mi355-dep8-feature-ablation's head) the layout has two entries told apart by the
served environment (KV_SERVED_ENV_RULE): the defaults (TOKENSPEED_DSV41_MXFP8_PRESHUFFLE unset, 29537 parents,
r1a-R2 and r5-split-s1) and the opt-in switch (=1, 30055 parents, r5-pair-b/-h1/-h2), where 30f1cec's one entry,
the switched pool without a served_env, failed every start at the defaults (r1a-T10's point); that campaign's sides
G (RECIPE_SESSION_AFFINITY=correlation-id) and S67 (RECIPE_KV_E4M3=v41 RECIPE_SELECTED_WAVES=off) have layouts of
their own. Pools are each kept point's server-capacity.json. No GPU."""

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
REBUILT_OFFLINE = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-r32-offline-minload-rebuilt"
A = "7db6426302b79e11c66f27cd84d51e25b498fa27"
B = "f1061d251511db24f0069eaf6fe9d235020cbea2"
HEAD = "4974ee1b15ac9b76570ff84eb9585061b71ad273"  # campaign dsv41-mi355-dep8-feature-ablation's TokenSpeed head
PRESHUFFLE = "TOKENSPEED_DSV41_MXFP8_PRESHUFFLE"
# the job's --env of the final configuration (every set R start), and r5-pair's opt-in switch set on top of it
R_ENV = {"TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS": "1", "TOKENSPEED_DSV41_PREFILL_FP8": "1",
         "TOKENSPEED_PETIT_STAGE2_SHARE_W2": "1024", "TOKENSPEED_PETIT_COMBINE_ZERO_FILLER": "1",
         "TOKENSPEED_PETIT_WEIGHT_POLICY": "1024"}
SWITCHES = {PRESHUFFLE: "1", "TOKENSPEED_DSV41_ROUTER_SPLITK": "1", "TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY": "3"}
G_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-corrid-waves"
S67_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-kve4m3v41"
S7_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-kve4m3v41-waves"
S3_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r0-minload-waves"
# sides S0a, S0b, S1 (test_gpu_admission_side_kv.py)
S0_LAYOUTS = tuple(f"agentic-dp8ep8-petit-fp8-chunk32768-cap8192-c1024-vllm-baseline-r32-minload-waves-{x}"
                   for x in ("engramhost", "noprefillgraph", "nocap"))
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
# the rebuilt configuration's live layout, whose entries name served_env (test_gpu_admission_rebuild_kv.py)
REBUILT_LIVE_LAYOUT = "agentic-dp8ep8-petit-fp8-chunk32768-cap8192-gate16-c1024-vllm-baseline-r32-live-minload-rebuilt"
# set R's --recipe-env overrides (r5-pair-a's a.emit.json recipe_env_overrides)
OVERRIDES = {
    "RECIPE_GPU_MEMORY_UTILIZATION": "0.9", "RECIPE_SELECTED_WAVES": "on",
    "RECIPE_EXPERT_PLACEMENT": "/c/r7-rep/plan/plan-2d-r32.pt", "RECIPE_EP_REDUNDANT_EXPERTS": "32",
    "RECIPE_SESSION_AFFINITY": "correlation-id-min-load", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "16",
    "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16"}
# kept point: (TokenSpeed commit, Cache profile parents, load window admissible); the B starts served SWITCHES
STARTS = {
    "r5-gate-a": (A, 29596, True), "r5-gate-b": (A, 29537, True), "r5-gate-c": (A, 29592, False),
    "r5-pair-a": (A, 29537, False), "r5-pair-b": (B, 30055, True), "r5-pair-g": (B, 30048, True),
    "r5-pair-h1": (B, 30055, True), "r5-pair-h2": (B, 30055, True)}
# kept points of B at its defaults (R_ENV, PRESHUFFLE unset; r1a-S8 and r1a-g8 add TOKENSPEED_DSV41_INDEX_ROUTE=off
# TOKENSPEED_DSV41_PREFILL_ROUTE=off, r1a-T10 the pool-neutral gate 14/14): (Cache profile parents, load window
# admissible); and B with the preshuffle switch alone (r5-split-s2) or the three (r5-split-s3)
DEFAULT_STARTS = {
    "r1a-R1": (29473, True), "r1a-R2": (29537, True), "r1a-S8": (29601, True), "r1a-g8": (29593, True),
    "r1a-T10": (29596, False), "r5-split-s1": (29537, True), "r5-hours-h1": (29610, True),
    "r5-hours-h2": (29530, True)}
SWITCHED_STARTS = {"r5-split-s2": ({PRESHUFFLE: "1"}, 30122), "r5-split-s3": (SWITCHES, 30055)}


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
                found = self.g.kv_layout(self.table, RECIPE, {k: v for k, v in env.items() if k != name})
                # without the selected waves it is campaign dsv41-mi355-dep8-rebuild-on-main's rebuilt configuration
                # with the offline plan (test_gpu_admission_rebuild_kv.py), a layout with no measured value: such a
                # start still reads no-expected-value
                self.assertEqual(found, REBUILT_OFFLINE if name == "RECIPE_SELECTED_WAVES" else None)
        self.assertIsNone(self.g.kv_layout(self.table, RECIPE, {**env, "RECIPE_EP_REDUNDANT_EXPERTS": "16"}))
        # no configuration stem names it, so a run of the configuration without the overrides never reads it
        self.assertNotIn(CONFIG, self.table["layouts"])

    def test_each_set_r_start_matches_its_commits_entry(self) -> None:
        self.assertEqual(self.g.kv_expected(self.table, LAYOUT, "unguarded", A)["kv_pool_gib_per_rank"], 125.069)
        switched = {**R_ENV, **SWITCHES}
        self.assertEqual(self.g.kv_expected(self.table, LAYOUT, "unguarded", B, None, switched)["kv_pool_gib_per_rank"],
                         127.262)
        for point, (commit, parents, _admissible) in STARTS.items():
            with self.subTest(point=point):
                expected = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit, None,
                                              switched if commit == B else R_ENV)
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
        # 7db64263's entry names no served_env: the same with any served environment, or none known
        for env in (None, R_ENV, {**R_ENV, **SWITCHES}):
            self.assertEqual(self.g.kv_expected(self.table, LAYOUT, "unguarded", A, None, env)["entry"],
                             self.table["layouts"][LAYOUT]["expected"]["unguarded"][0])

    def test_the_defaults_and_the_opt_in_switch_read_their_own_entry_from_f1061d25_through_the_head(self) -> None:
        capacity = lambda parents, bytes_=PARENT_BYTES: {"cache_profiles": [  # noqa: E731
            {"parents": parents, "parent_bytes": bytes_}] * 8}
        for commit in (B, HEAD):
            with self.subTest(commit=commit):
                defaults = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit, None, R_ENV)
                self.assertEqual((defaults["status"], defaults["kv_pool_gib_per_rank"], defaults["tolerance_gib"]),
                                 ("expected", 125.069, 0.5))
                self.assertEqual(defaults["entry"]["served_env"], {PRESHUFFLE: None})
                # an empty value is the engine's default too (dsv41_mxfp8_preshuffle_mode: `value or ""`)
                empty = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit, None, {**R_ENV, PRESHUFFLE: ""})
                self.assertEqual(empty["kv_pool_gib_per_rank"], 125.069)
                for env in ({**R_ENV, PRESHUFFLE: "1"}, {**R_ENV, **SWITCHES}):
                    got = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit, None, env)
                    self.assertEqual((got["kv_pool_gib_per_rank"], got["entry"]["served_env"]),
                                     (127.262, {PRESHUFFLE: "1"}))
                # =0 (no weight preshuffled) was never measured, and an unknown served environment meets no entry
                for env in ({**R_ENV, PRESHUFFLE: "0"}, None):
                    got = self.g.kv_expected(self.table, LAYOUT, "unguarded", commit, None, env)
                    self.assertEqual(got["status"], "no-expected-value")
                    self.assertIn("whose served_env the served environment meets", got["reason"])
                    self.assertEqual(got["served_env_rule"], self.g.KV_SERVED_ENV_RULE)
        for point, (parents, _admissible) in DEFAULT_STARTS.items():
            with self.subTest(point=point):
                check = self.g.kv_capacity_check(capacity(parents),
                                                 self.g.kv_expected(self.table, LAYOUT, "unguarded", B, None, R_ENV))
                self.assertEqual(check["status"], "match")
                self.assertEqual((check["served_env"], check["served_env_rule"]),
                                 ({PRESHUFFLE: None}, self.g.KV_SERVED_ENV_RULE))
                # 30f1cec's entry (the switched pool, no served_env) read every one of them mismatch
                self.assertLess(round(parents * PARENT_BYTES / GIB, 3) - 127.262, -0.5)
        for point, (switches, parents) in SWITCHED_STARTS.items():
            with self.subTest(point=point):
                check = self.g.kv_capacity_check(capacity(parents), self.g.kv_expected(
                    self.table, LAYOUT, "unguarded", B, None, {**R_ENV, **switches}))
                self.assertEqual(check["status"], "match")
        # each entry's value is an admissible-load start's pool
        self.assertIn(125.069, [round(p * PARENT_BYTES / GIB, 3) for p, ok in DEFAULT_STARTS.values() if ok])
        # the defaults' pool served with the switch, or the switched pool at the defaults, reads mismatch
        for parents, env in ((29537, {**R_ENV, **SWITCHES}), (30055, R_ENV)):
            check = self.g.kv_capacity_check(capacity(parents),
                                             self.g.kv_expected(self.table, LAYOUT, "unguarded", HEAD, None, env))
            self.assertEqual((check["status"], abs(check["difference_gib"])), ("mismatch", 2.193))
        # the sides' layouts: G (min-load affinity off) and S67 (groups 6 and 7 off), at the defaults
        g_env = {**CONFIG_ENV, **OVERRIDES, "RECIPE_SESSION_AFFINITY": "correlation-id",
                 "RECIPE_PREFILL_ATTEMPT_INTERVAL": "16", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16"}
        s67_env = {**CONFIG_ENV, **OVERRIDES, "RECIPE_KV_E4M3": "v41", "RECIPE_SELECTED_WAVES": "off"}
        s67_served = {**R_ENV, "TOKENSPEED_DSV41_SELECTED_FP8": "0", "TOKENSPEED_DSV41_SELECTED_FP8_EARLY_LOADS": "0",
                      "TOKENSPEED_DSV41_FUSED_ATTN_ROPE": "0", "TOKENSPEED_DSV41_PREFILL_FP8": "0",
                      "TOKENSPEED_DSV41_KV_E4M3": "0"}
        for name, env, served, starts in (
            (G_LAYOUT, g_env, R_ENV, {"r1a-G": (29610, PARENT_BYTES)}),
            (S67_LAYOUT, s67_env, s67_served, {"r1a-S67": (41682, 3225600), "r1a-g67": (41639, 3225600)}),
        ):
            with self.subTest(layout=name):
                self.assertEqual(self.g.kv_layout(self.table, RECIPE, env), name)
                expected = self.g.kv_expected(self.table, name, "unguarded", HEAD, None, served)
                self.assertIn(expected["kv_pool_gib_per_rank"], [round(p * b / GIB, 3) for p, b in starts.values()])
                for point, (parents, bytes_) in starts.items():
                    self.assertEqual(self.g.kv_capacity_check(capacity(parents, bytes_), expected)["status"], "match",
                                     point)
                self.assertEqual(self.g.kv_expected(self.table, name, "unguarded", A, None, served)["status"],
                                 "no-expected-value")
        # no other layout of the table names a served_env: their entries apply whatever the served environment
        for name, layout in self.table["layouts"].items():
            if name in (LAYOUT, G_LAYOUT, S67_LAYOUT, S7_LAYOUT, S3_LAYOUT, *S0_LAYOUTS):  # S7, S3, S0a, S0b, S1:
                # test_gpu_admission_side_kv.py
                continue
            if name == REBUILT_LIVE_LAYOUT:  # the forcing switches unset: test_gpu_admission_rebuild_kv.py
                continue
            for method in layout.get("expected", {}).values():
                for entry in method:
                    self.assertNotIn("served_env", entry, name)

    def test_env_file_assignments_read_a_jobs_exports(self) -> None:
        text = ('\nexport TS_BIN=/usr/local/bin/ts\nexport HOME=/h TMPDIR=/t HF_HUB_OFFLINE=1\n'
                'export TOKENSPEED_DSV41_PREFILL_FP8=1\nTOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1\n'
                "_d=$(date -u -d '+300 minutes' +%s); [ \"$_d\" -le 1797782883 ] || _d=1797782883\n"
                'export SERVING_DEADLINE_UTC=$(date -u -d @$_d +%FT%TZ)\nexport TOKENSPEED_DSV41_PREFILL_FP8=0\n')
        self.assertEqual(self.g.env_file_assignments(text), {
            "TS_BIN": "/usr/local/bin/ts", "HOME": "/h", "TMPDIR": "/t", "HF_HUB_OFFLINE": "1",
            "TOKENSPEED_DSV41_PREFILL_FP8": "0", PRESHUFFLE: "1"})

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

    def test_rejudge_reads_a_kept_points_served_environment(self) -> None:
        # r1a-T10: f1061d25 at the defaults, gate 14/14, 29596 parents; its stored check read 30f1cec's entry
        stored = {"status": "mismatch", "layout": LAYOUT, "start_method": "unguarded", "tokenspeed_commit": B,
                  "expected_gib": 127.262}
        with tempfile.TemporaryDirectory() as name:
            point = Path(name) / "r1a-T10"
            point.mkdir()
            env = {**self.server_env(), "RECIPE_PREFILL_ATTEMPT_INTERVAL": "14",
                   "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "14"}
            record = {"config": f"/ct/serving-config/{CONFIG}.json", "emitted_job": "/c/jobs/T10.job",
                      "recipe": f"/tk/serving/recipes/deepseek-v4.1-flash/{RECIPE}", "server_env": env,
                      "recipe_argv": {"env": {"HIP_VISIBLE_DEVICES": None, "TOKENSPEED_DSV41_SELECTED_WAVES": "1"}}}
            (point / "T10.emit.json").write_text(json.dumps(record))
            (point / "T10.job").write_text('#!/usr/bin/env bash\nset -euo pipefail\nfor env_file in /c/jobs/T10.env; '
                                           'do set -a; . "$env_file"; set +a; done\nexec true\n')
            exports = "".join(f"export {k}={v}\n" for k, v in R_ENV.items())
            (point / "T10.env").write_text("export TS_BIN=/usr/local/bin/ts\n" + exports)
            (point / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, "cache_profiles": [
                {"parent_bytes": PARENT_BYTES, "P": 256, "parents": 29596, "token_capacity": 29596 * 256}] * 8}))
            served, source = self.g.point_served_env(point)
            self.assertEqual((served["TOKENSPEED_DSV41_PREFILL_FP8"], served["TOKENSPEED_DSV41_SELECTED_WAVES"],
                              PRESHUFFLE in served), ("1", "1", False))
            self.assertEqual(source, "T10.emit.json server_env, then T10.env (T10.job's --env-file), then its "
                                     "recipe_argv env")
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["expected_gib"], check["kv_pool_gib_min_rank"],
                              check["difference_gib"], check["served_env"]),
                             ("match", 125.069, 125.319, 0.25, {PRESHUFFLE: None}))
            self.assertEqual(check["rechecked"]["served_env_from"], source)
            # the same start served with the opt-in switch reads the switched entry (and mismatches it)
            (point / "T10.env").write_text(exports + f"export {PRESHUFFLE}=1\n")
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["expected_gib"]), ("mismatch", 127.262))
            # an env file the job sourced but the point did not keep: served environment unknown, no entry
            (point / "T10.env").unlink()
            self.assertIsNone(self.g.point_served_env(point)[0])
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual(check["status"], "no-expected-value")
            self.assertIn("T10.job sources /c/jobs/T10.env", check["rechecked"]["served_env_from"])


if __name__ == "__main__":
    unittest.main()
