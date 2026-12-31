"""The toolkit port of amd-tracking's TokenSpeed DeepSeek V4.1 Flash recipes (recipes/deepseek-v4.1-flash/
tokenspeed-dspark5-{common,dp2tp2,tp2ep1,dp4ep4-petit,dp8ep8-petit}.sh and recipes/tokenspeed-recipe-common.sh). No GPU,
no server, no TokenSpeed import.

- Every serving configuration on a ported layout gets amd-tracking's --print-argv record byte for byte but for the
  recipe and common paths and digests (argv, env, variant, variant_id, layout, rejected_at_e8fd096e): the toolkit's
  configurations (serving/config/<model>/), amd-tracking's (apps/inference_engine_benchmark/config/serving/) and
  those of every directory in TOKENSPEED_SERVING_CONFIGS (colon-separated, e.g. the campaign tools'
  investigations/dsv41-mi355-c64-384/tools/serving-config); so does a matrix of each layout's variants.
- The same configurations' start path (an env-printing TS_BIN stub) gives the stub the same argv and environment.
- Each observability knob, off by default, adds exactly its flags at its anchor and its variant and variant_id items
  when set, reaches the stub on the start path, and each refusal exits 2 with its reason.
- RECIPE_RETRACTION_SNAPSHOT_RATIO=0 adds --retraction-snapshot-ratio 0 after --kvstore-ratio and records
  retraction_snapshot_ratio=0. The default leaves the engine to size the pool.
- So do the port's own expert-placement and Petit sub-batch variants (RECIPE_PETIT_SUB_BATCH also lifts the Gluon
  Petit layouts' chunk bound), and live rebalancing (RECIPE_EPLB with RECIPE_EPLB_INTERVAL, RECIPE_EPLB_WINDOW,
  RECIPE_EPLB_LAYERS_PER_CHUNK, RECIPE_EPLB_ALGORITHM and RECIPE_EPLB_BALANCE_DRAFT).
- RECIPE_EPLB_ROUTE_HASH=on (with RECIPE_EPLB=on) adds TOKENSPEED_PETIT_EPLB_ROUTE_HASH=1 to env and
  eplb_route_hash=on after the RECIPE_EPLB_* items, argv unchanged; unset or off, every record is byte for byte the
  same; on without RECIPE_EPLB=on, any other value, and the variable in the caller's environment with the switch off
  are refused.
- RECIPE_EPLB_MIN_BALANCE_GAIN=G (with RECIPE_EPLB=on) adds --eplb-min-balance-gain G right after the draft's flag and
  eplb_min_gain=G after every other RECIPE_EPLB_* item, env unchanged; unset or default, every record is byte for byte
  the same; G without RECIPE_EPLB=on and any value but default or a decimal >= 0 are refused.
- RECIPE_EPLB_STEADY_STRIDE=N (with RECIPE_EPLB=on) adds TOKENSPEED_EPLB_STEADY_STRIDE=N to env and
  eplb_steady_stride=N after every other RECIPE_EPLB_* item, argv unchanged; unset or default, every record is byte for
  byte the same; N without RECIPE_EPLB=on and any value but default or an integer >= 2 are refused; the server never
  inherits the variable from the caller.
- So do the port's device-memory variants (RECIPE_MEMORY_LOG, RECIPE_MEMORY_LOG_LARGEST_FREE, RECIPE_MEMORY_WATCHDOG_GIB
  with RECIPE_MEMORY_WATCHDOG_DIR, RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S).
- So do the port's allocator and runtime memory variants (RECIPE_TORCH_MEMORY_RESERVE_GIB, RECIPE_HSA_NO_SCRATCH_RECLAIM,
  RECIPE_PYTORCH_ALLOC_CONF), after RECIPE_GPU_MEMORY_UTILIZATION's item.
- RECIPE_PETIT_CHUNK_BOUND replaces a Gluon Petit layout's chunk bound and changes no record otherwise; unset or
  layout, every layout's record is byte for byte the same.
- RECIPE_LONG_PREFILL_TOKEN_THRESHOLD adds --long-prefill-token-threshold N and long_prefill_threshold=N after the
  other scheduler variants; unset or default, every layout's record is byte for byte the same; 0, a non-integer and N
  above the step budget are refused.
- RECIPE_PREFILL_CHUNK_BALANCE=ALPHA[:KEEP] (with the prefill gate) adds --prefill-chunk-balance VALUE right after the
  gate's flags and prefill_chunk_balance=VALUE right after the gate's items; unset or default, every layout's record
  is byte for byte the same; without the gate, with disaggregation and a bad value are refused.
- RECIPE_PREFILL_HOLD_MS=MS[@FLOOR] (with the prefill gate) adds --prefill-hold-ms VALUE right after the gate's flags
  and --prefill-chunk-balance and prefill_hold_ms=VALUE right after their items; unset or default, every layout's record
  is byte for byte the same; without the gate, without attention DP, with disaggregation and a bad value are refused.
- RECIPE_PREFILL_COST_HOLD=on replaces fixed timing on the mixed DP8 EP8 Petit gate. A stub checks both the
  server arguments and the recorded identity. Off preserves the historical records.
- RECIPE_SHORT_PREFILL_AGING (with RECIPE_SHORT_PREFILL_FIRST=on) and RECIPE_PREFILL_INTERVAL_MIN_DECODING (with
  RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS) add their flag and item right after their prerequisite's; unset or default,
  every layout's record is byte for byte the same; without the prerequisite, bypass and a bad value are refused.
- RECIPE_ENGRAM_HOST_TABLE=off drops --engram-host-table --engram-host-table-layout sharded and adds
  engram_host_table=off last, on the attention-DP layouts of at least four ranks; unset or on, every layout's record is
  byte for byte the same; off without attention DP or at DP2, and any other value, are refused.
- RECIPE_ENGRAM_HOST_TABLE_LAYOUT=shared or auto replaces the word after --engram-host-table-layout in every layout and
  adds engram_host_table_layout=VALUE last; unset or sharded, every record is byte for byte the same; shared and auto
  with RECIPE_ENGRAM_HOST_TABLE=off, and any other value, are refused.
- RECIPE_ENGRAM_IRIS_SHARDS=on (with RECIPE_ENGRAM_HOST_TABLE=off) adds TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS=1 last in
  env and engram_iris_shards=on right after engram_host_table=off; unset or off, every record is byte for byte the
  same; on with the table on, any other value, and the variable in the caller's environment with the switch off are
  refused.
- RECIPE_SESSION_AFFINITY's port-only values correlation-id-min-load and correlation-id-p2c-tokens keep a session's
  pin but place a new session by load (--policy manual / power_of_two with SMG's assignment flags); amd-tracking's
  values give its records, and the port's refusal of any other value names all four.
AMD_TRACKING_ROOT names the amd-tracking checkout (lightseekorg/amd-tracking e152d753a10439aa59da424e11bc0bcfea554f2e on
users/jerryyin/dsv41-mi355-vs-inferencex-consolidated, the port's original since its session-affinity change; at the
earlier 312e8f3099daeebd3105280acee3369d1f104b16 38 of the 47 tests fail); without it every test is skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "recipes" / "deepseek-v4.1-flash"
AMD = os.environ.get("AMD_TRACKING_ROOT")
ORIGINAL = Path(AMD or "/nonexistent") / "apps" / "inference_engine_benchmark" / "recipes" / "deepseek-v4.1-flash"
LAYOUTS = ("dp2tp2", "tp2ep1", "dp4ep4-petit", "dp8ep8-petit")
# layouts whose recipe differs from amd-tracking's in comment lines only: dp8ep8-petit's chunk-bound comment names
# upstream main's Gluon Petit sizing (engine/rank_setup.py resolve_chunked_prefill_size, #4071)
COMMENT_ONLY = ("dp8ep8-petit",)
HOST = {"MODEL_PATH": "/dummy/model", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "30000"}
PATHS = {"recipe", "recipe_sha256", "common", "common_sha256"}  # differ by construction: the files' places and digests
KNOBS = ("RECIPE_OTLP_TRACES_ENDPOINT", "RECIPE_TRACE_SAMPLE_RATIO", "RECIPE_LOG_REQUEST_STATS", "RECIPE_KVSTORE",
         "RECIPE_RETRACTION_SNAPSHOT_RATIO", "RECIPE_REQUEST_TIMEOUT_SECS", "RECIPE_DISABLE_RETRIES",
         "RECIPE_DIST_INIT_ADDR")
# variants each layout is compared under (beside every configuration's own): defaults, decode, agentic, scheduler,
# Petit and monokernel variables, accepted and refused
MATRIX = [
    {},
    {"RECIPE_KV_CACHE_DTYPE": "bf16", "RECIPE_PREFILL_CHUNK": "2048"},
    {"RECIPE_PREFIX_CACHING": "on", "RECIPE_MAX_NUM_SEQS": "128", "RECIPE_CUDAGRAPH_MAX_BS": "128",
     "RECIPE_MAX_MODEL_LEN": "1048576", "RECIPE_CUDAGRAPH_DENSE_BS": "max"},
    {"RECIPE_PARSERS": "deepseek_v41", "RECIPE_METRICS": "on", "RECIPE_IDLE_CONNECTION_TIMEOUT": "900",
     "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51", "RECIPE_SESSION_AFFINITY": "correlation-id"},
    {"RECIPE_MIXED_BATCH": "on", "RECIPE_PREFILL_ATTEMPT_INTERVAL": "10", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16",
     "RECIPE_DECODE_LOG_INTERVAL": "1"},
    {"RECIPE_PETIT_FUSION": "fused"},
    {"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": "on"},  # amd-tracking exports it; the port refuses it (departs)
    {"RECIPE_DECODE_MONOKERNEL": "on", "RECIPE_MONOKERNEL_MOE": "on"},
    {"RECIPE_PREFILL_GRAPH": "on", "RECIPE_LANGUAGE_MODEL_ONLY": "on"},
    {"RECIPE_KV_CACHE_DTYPE": "fp4"},
    {"RECIPE_FORCE_REJECTED": "1", "GPU_IDS": "0,1"},
]


def print_argv(recipe: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("RECIPE_", "DIST_INIT_ADDR", "GPU_IDS"))
             # the KV row, Engram storage and live replica switches the recipe refuses from a caller (RECIPE_KV_E4M3,
             # RECIPE_ENGRAM_IRIS_SHARDS, RECIPE_EPLB_ROUTE_HASH)
             and k not in ("TOKENSPEED_DSV41_KV_E4M3", "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS",
                           "TOKENSPEED_PETIT_EPLB_ROUTE_HASH")}
    return subprocess.run(["bash", str(recipe), "--print-argv"], env={**clean, **HOST, **env}, text=True,
                          capture_output=True)


# the port's one departure from amd-tracking's records: RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM on (or capture-only) on a
# Gluon Petit layout, whose variables the TokenSpeed the port serves does not read, is refused with this reason where
# amd-tracking exports them (a layout without Petit refuses it on both sides with amd-tracking's reason)
AUX_REFUSED = "the switch is TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL"


def departs(env: dict[str, str]) -> bool:
    """Whether env sets the shared-expert stream variable the port refuses (AUX_REFUSED)."""
    return env.get("RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM", "off") in ("on", "capture-only")


def record(done: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(done.stdout.splitlines()[-1])


def start_argv(recipe: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the recipe with a TS_BIN stub that prints each argument on its own line."""
    with tempfile.TemporaryDirectory() as name:
        stub = Path(name) / "ts"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        stub.chmod(0o755)
        start = {"PATH": "/usr/bin:/bin", **HOST, **env, "TS_BIN": str(stub)}
        return subprocess.run(["bash", str(recipe)], env=start, text=True, capture_output=True)


def assert_refused(test: unittest.TestCase, recipe: Path, env: dict[str, str], says: str) -> None:
    """recipe --print-argv under env exits 2, prints nothing on stdout and says why on stderr."""
    with test.subTest(recipe=recipe.name, env=env):
        done = print_argv(recipe, env)
        test.assertEqual(done.returncode, 2, done.stdout)
        test.assertIn(says, done.stderr)
        test.assertEqual(done.stdout, "")


def configurations() -> list[tuple[str, Path]]:
    """(label, path) of every serving configuration whose recipe is a ported layout: the toolkit's, amd-tracking's and
    those of TOKENSPEED_SERVING_CONFIGS's directories."""
    dirs = [("toolkit", d) for d in sorted((HERE / "config").glob("*")) if d.name != "kv-capacity"]
    dirs += [("amd-tracking", d) for d in sorted((Path(AMD or "/nonexistent") / "apps/inference_engine_benchmark/config/"
                                                  "serving").glob("deepseek-v4.1-flash"))]
    dirs += [("given", Path(d)) for d in os.environ.get("TOKENSPEED_SERVING_CONFIGS", "").split(":") if d]
    found = []
    for label, directory in dirs:
        for path in sorted(directory.glob("*.json")):
            config = json.loads(path.read_text())
            if config.get("recipe", "").removeprefix("tokenspeed-dspark5-").removesuffix(".sh") in LAYOUTS:
                found.append((label, path))
    return found


def config_env(path: Path) -> dict[str, str]:
    """The recipe environment manage_server.py run --config gives the recipe (recipe_env, then server_env, then the
    host values; host_server_env as dummies)."""
    config = json.loads(path.read_text())
    return {**config.get("recipe_env", {}), **config.get("server_env", {}),
            **{name: f"/dummy/{name.lower()}" for name in config.get("host_server_env", [])}}


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class TokenSpeedRecipePortTest(unittest.TestCase):
    def assert_same_record(self, port: subprocess.CompletedProcess[str], original: subprocess.CompletedProcess[str],
                           label: str) -> None:
        self.assertEqual(port.returncode, original.returncode, f"{label}: {port.stderr} / {original.stderr}")
        if original.returncode != 0:
            self.assertEqual(port.stderr, original.stderr, label)
            return
        a, b = record(port), record(original)
        self.assertEqual(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in PATHS), [], label)
        for key in ("argv", "env", "variant", "variant_id", "layout", "rejected_at_e8fd096e"):
            self.assertEqual(json.dumps(a[key]), json.dumps(b[key]), f"{label}: {key}")
        self.assertEqual(Path(a["common"]), PORT / "tokenspeed-dspark5-common.sh")

    def test_the_layouts_are_amd_trackings_unchanged(self) -> None:
        """Every ported layout recipe and the shared tokenspeed-recipe-common.sh are amd-tracking's files byte for
        byte (so their recipe_sha256 is amd-tracking's), but for the comment lines of COMMENT_ONLY's layouts, whose
        other lines are amd-tracking's in order; only the DeepSeek common script differs otherwise."""
        def code(path: Path) -> list[str]:
            return [line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")]
        for layout in LAYOUTS:
            name = f"tokenspeed-dspark5-{layout}.sh"
            if layout in COMMENT_ONLY:
                self.assertEqual(code(PORT / name), code(ORIGINAL / name), name)
                self.assertNotEqual((PORT / name).read_bytes(), (ORIGINAL / name).read_bytes(), name)
            else:
                self.assertEqual((PORT / name).read_bytes(), (ORIGINAL / name).read_bytes(), name)
        self.assertEqual((PORT.parent / "tokenspeed-recipe-common.sh").read_bytes(),
                         (ORIGINAL.parent / "tokenspeed-recipe-common.sh").read_bytes())

    def test_every_configuration_prints_amd_trackings_record(self) -> None:
        """Each serving configuration on a ported layout: the port's --print-argv record equals amd-tracking's in argv,
        env, variant, variant_id, layout and rejection (and the exit status)."""
        found = configurations()
        self.assertTrue(any(label == "amd-tracking" for label, _ in found), found)
        for label, path in found:
            recipe = json.loads(path.read_text())["recipe"]
            with self.subTest(config=f"{label}:{path.name}"):
                env = config_env(path)
                if departs(env) and print_argv(ORIGINAL / recipe, env).returncode == 0:
                    assert_refused(self, PORT / recipe, env, AUX_REFUSED)  # amd-tracking's *-sharedaux
                    continue
                self.assert_same_record(print_argv(PORT / recipe, env), print_argv(ORIGINAL / recipe, env), path.name)

    def test_every_layout_prints_amd_trackings_record_under_its_variants(self) -> None:
        for layout in LAYOUTS:
            name = f"tokenspeed-dspark5-{layout}.sh"
            for env in MATRIX:
                with self.subTest(layout=layout, env=env):
                    if departs(env) and print_argv(ORIGINAL / name, env).returncode == 0:
                        assert_refused(self, PORT / name, env, AUX_REFUSED)
                        continue
                    self.assert_same_record(print_argv(PORT / name, env), print_argv(ORIGINAL / name, env),
                                            f"{name} {env}")

    def test_the_start_path_passes_amd_trackings_argv_and_environment(self) -> None:
        """Each configuration's recipe on the server's start path with TS_BIN an env-printing stub: the stub receives
        the same argv and environment from the port as from amd-tracking (the recipe-resolved line on stderr names
        each side's own paths, so it is not compared)."""
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\necho "argv: $*"\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            for label, path in configurations():
                recipe = json.loads(path.read_text())["recipe"]
                with self.subTest(config=f"{label}:{path.name}"):
                    start = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub),
                             **config_env(path)}
                    port, original = (subprocess.run(["bash", str(root / recipe)], env=start, text=True,
                                                     capture_output=True) for root in (PORT, ORIGINAL))
                    if departs(start) and original.returncode == 0:  # refused before the server starts
                        self.assertEqual((port.returncode, port.stdout), (2, ""))
                        self.assertIn(AUX_REFUSED, port.stderr)
                        continue
                    self.assertEqual((port.returncode, port.stdout), (original.returncode, original.stdout))
                    self.assertIn("argv: serve ", port.stdout)

    def test_session_affinity_keys_the_rank_by_consistent_hashing(self) -> None:
        """RECIPE_SESSION_AFFINITY=correlation-id replaces --policy round_robin with consistent_hashing keyed on
        X-Correlation-ID; off keeps round_robin; a layout without attention DP refuses it."""
        for layout in LAYOUTS:
            name = f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(PORT / name, {}))
            at = base["argv"].index("--policy") + 1
            self.assertEqual(base["argv"][at], "round_robin")
            env = {"RECIPE_SESSION_AFFINITY": "correlation-id"}
            if base["variant"]["data_parallel_size"] == 1:
                assert_refused(self, PORT / name, env, "no --data-parallel-size > 1")
                continue
            with self.subTest(layout=layout):
                expected = list(base["argv"])
                expected[at:at + 1] = ["consistent_hashing", "--routing-key-headers", "x-correlation-id"]
                self.assertEqual(record(print_argv(PORT / name, env))["argv"], expected)

    def test_session_affinity_min_load_pins_new_keys_by_load(self) -> None:
        """RECIPE_SESSION_AFFINITY=correlation-id-min-load gives --policy manual keyed on X-Correlation-ID with
        --assignment-mode min_load and overload protection off; correlation-id-p2c-tokens pins keys with
        --routing-key-override over power_of_two on resident tokens (delegate); a layout without attention DP refuses
        both."""
        tails = {"correlation-id-min-load": ["manual", "--routing-key-headers", "x-correlation-id", "--assignment-mode",
                                             "min_load", "--disable-worker-overload-protection"],
                 "correlation-id-p2c-tokens": ["power_of_two", "--power-of-two-load-metric", "resident_tokens:1024",
                                               "--routing-key-headers", "x-correlation-id", "--routing-key-override",
                                               "--assignment-mode", "delegate", "--disable-worker-overload-protection"]}
        for layout in LAYOUTS:
            name = f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(PORT / name, {}))
            at = base["argv"].index("--policy") + 1
            for value, tail in tails.items():
                env = {"RECIPE_SESSION_AFFINITY": value}
                if base["variant"]["data_parallel_size"] == 1:
                    assert_refused(self, PORT / name, env, "no --data-parallel-size > 1")
                    continue
                with self.subTest(layout=layout, value=value):
                    expected = list(base["argv"])
                    expected[at:at + 1] = tail
                    got = record(print_argv(PORT / name, env))
                    self.assertEqual(got["argv"], expected)
                    self.assertIn(f"session_affinity={value}", got["variant_id"])

    def test_each_knob_adds_its_flags_at_its_anchor_only_when_set(self) -> None:
        """Off (unset or the default word) adds nothing; set, each knob adds exactly its flags at its anchor, named in
        variant and variant_id (the endpoint URL and the dist-init address in variant only)."""
        for layout in LAYOUTS:
            name = f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(PORT / name, {}))
            off = record(print_argv(PORT / name, {"RECIPE_OTLP_TRACES_ENDPOINT": "off", "RECIPE_LOG_REQUEST_STATS": "off",
                                                  "RECIPE_KVSTORE": "off", "RECIPE_REQUEST_TIMEOUT_SECS": "default",
                                                  "RECIPE_DISABLE_RETRIES": "off", "RECIPE_DIST_INIT_ADDR": "default",
                                                  "RECIPE_RETRACTION_SNAPSHOT_RATIO": "default",
                                                  "RECIPE_TRACE_SAMPLE_RATIO": "default"}))
            self.assertEqual({k: v for k, v in off.items() if k not in PATHS},
                             {k: v for k, v in base.items() if k not in PATHS}, layout)
            argv = base["argv"]

            def after(words: list[str], anchor: str, inserted: list[str]) -> list[str]:
                at = words.index(anchor) + 1
                while at < len(words) and not words[at].startswith("--"):
                    at += 1
                return words[:at] + inserted + words[at:]

            url = "http://127.0.0.1:30003/v1/traces"
            dp = "--data-parallel-size" in argv
            dist = (argv[:argv.index("--dist-init-addr") + 1] + ["127.0.0.1:29910"] + argv[argv.index("--dist-init-addr") + 2:]
                    if dp else after(argv, "--attn-tp-size", ["--dist-init-addr", "127.0.0.1:29910"]))
            kv = [w for w in argv if w != "--disable-kvstore"]
            kv[kv.index("--kvstore-ratio") + 1] = "2.5"
            cases = [
                ({"RECIPE_OTLP_TRACES_ENDPOINT": url},
                 after(argv, "--sampling-backend", ["--otlp-traces-endpoint", url, "--trace-sample-ratio", "1"]),
                 ",otlp_traces=on,trace_sample_ratio=1", {"otlp_traces": "on", "trace_sample_ratio": "1",
                                                          "otlp_traces_endpoint": url}),
                ({"RECIPE_OTLP_TRACES_ENDPOINT": url, "RECIPE_TRACE_SAMPLE_RATIO": "0.25"},
                 after(argv, "--sampling-backend", ["--otlp-traces-endpoint", url, "--trace-sample-ratio", "0.25"]),
                 ",otlp_traces=on,trace_sample_ratio=0.25", {"otlp_traces": "on", "trace_sample_ratio": "0.25",
                                                             "otlp_traces_endpoint": url}),
                ({"RECIPE_LOG_REQUEST_STATS": "on"}, after(argv, "--sampling-backend", ["--enable-log-request-stats"]),
                 ",log_request_stats=on", {"log_request_stats": "on"}),
                ({"RECIPE_KVSTORE": "2.5"}, kv, ",kvstore=2.5", {"kvstore": "2.5"}),
                ({"RECIPE_RETRACTION_SNAPSHOT_RATIO": "0"},
                 after(argv, "--kvstore-ratio", ["--retraction-snapshot-ratio", "0"]),
                 ",retraction_snapshot_ratio=0", {"retraction_snapshot_ratio": "0"}),
                ({"RECIPE_REQUEST_TIMEOUT_SECS": "3600"}, after(argv, "--policy", ["--request-timeout-secs", "3600"]),
                 ",request_timeout_secs=3600", {"request_timeout_secs": "3600"}),
                ({"RECIPE_DISABLE_RETRIES": "on"}, after(argv, "--policy", ["--disable-retries"]),
                 ",disable_retries=on", {"disable_retries": "on"}),
                ({"RECIPE_DIST_INIT_ADDR": "127.0.0.1:29910"}, dist, "", {"dist_init_addr": "127.0.0.1:29910"}),
            ]
            for env, expected, id_suffix, variant in cases:
                with self.subTest(layout=layout, env=env):
                    got = record(print_argv(PORT / name, env))
                    self.assertEqual(got["argv"], expected)
                    self.assertEqual(got["variant_id"], base["variant_id"] + id_suffix)
                    self.assertEqual(got["variant"], {**base["variant"], **variant})
                    self.assertEqual(got["env"], base["env"])
            # all together: every flag once, the variant_id items in the header's order
            every = {"RECIPE_OTLP_TRACES_ENDPOINT": url, "RECIPE_TRACE_SAMPLE_RATIO": "0.5",
                     "RECIPE_LOG_REQUEST_STATS": "on", "RECIPE_KVSTORE": "2", "RECIPE_REQUEST_TIMEOUT_SECS": "3600",
                     "RECIPE_RETRACTION_SNAPSHOT_RATIO": "0", "RECIPE_DISABLE_RETRIES": "on",
                     "RECIPE_DIST_INIT_ADDR": "127.0.0.1:29910"}
            got = record(print_argv(PORT / name, every))
            self.assertTrue(got["variant_id"].endswith(",otlp_traces=on,trace_sample_ratio=0.5,log_request_stats=on,"
                                                       "kvstore=2,retraction_snapshot_ratio=0,request_timeout_secs=3600,"
                                                       "disable_retries=on"))
            for flag in ("--otlp-traces-endpoint", "--trace-sample-ratio", "--enable-log-request-stats",
                         "--kvstore-ratio", "--retraction-snapshot-ratio", "--request-timeout-secs", "--disable-retries",
                         "--dist-init-addr"):
                self.assertEqual(got["argv"].count(flag), 1, flag)
            self.assertNotIn("--disable-kvstore", got["argv"])
            at = got["argv"].index("--kvstore-ratio")
            self.assertEqual(got["argv"][at + 1:at + 4], ["2", "--retraction-snapshot-ratio", "0"])

    def test_the_knobs_reach_the_server_on_the_start_path(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\necho "argv: $*"\n')
            stub.chmod(0o755)
            env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1", "TS_BIN": str(stub),
                   "RECIPE_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:30003/v1/traces", "RECIPE_LOG_REQUEST_STATS": "on",
                   "RECIPE_REQUEST_TIMEOUT_SECS": "3600", "RECIPE_DISABLE_RETRIES": "on"}
            done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp2tp2.sh")], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("--sampling-backend greedy --otlp-traces-endpoint http://127.0.0.1:30003/v1/traces "
                          "--trace-sample-ratio 1 --enable-log-request-stats ", done.stdout)
            self.assertIn("--policy round_robin --request-timeout-secs 3600 --disable-retries ", done.stdout)
            resolved = json.loads(done.stderr.split("recipe-resolved ", 1)[1].splitlines()[0])
            self.assertEqual(resolved["variant"]["otlp_traces_endpoint"], "http://127.0.0.1:30003/v1/traces")

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        url = "http://127.0.0.1:30003/v1/traces"
        cases = [
            ({"RECIPE_TRACE_SAMPLE_RATIO": "0.5"}, "RECIPE_TRACE_SAMPLE_RATIO=0.5: needs RECIPE_OTLP_TRACES_ENDPOINT"),
            ({"RECIPE_OTLP_TRACES_ENDPOINT": "127.0.0.1:4317"}, "expected off or an http(s)://HOST:PORT/PATH URL"),
            ({"RECIPE_OTLP_TRACES_ENDPOINT": "on"}, "expected off or an http(s)://HOST:PORT/PATH URL"),
            ({"RECIPE_OTLP_TRACES_ENDPOINT": url, "RECIPE_TRACE_SAMPLE_RATIO": "0"}, "a share in (0, 1]"),
            ({"RECIPE_OTLP_TRACES_ENDPOINT": url, "RECIPE_TRACE_SAMPLE_RATIO": "1.5"}, "a share in (0, 1]"),
            ({"RECIPE_OTLP_TRACES_ENDPOINT": url, "RECIPE_TRACE_SAMPLE_RATIO": "half"}, "a share in (0, 1]"),
            ({"RECIPE_LOG_REQUEST_STATS": "1"}, "RECIPE_LOG_REQUEST_STATS=1: expected off or on"),
            ({"RECIPE_KVSTORE": "0"}, "RECIPE_KVSTORE=0: expected off or a KVStore ratio > 0"),
            ({"RECIPE_KVSTORE": "on"}, "RECIPE_KVSTORE=on: expected off or a KVStore ratio > 0"),
            ({"RECIPE_REQUEST_TIMEOUT_SECS": "0"}, "RECIPE_REQUEST_TIMEOUT_SECS=0: expected 'default' or a positive"),
            ({"RECIPE_DISABLE_RETRIES": "yes"}, "RECIPE_DISABLE_RETRIES=yes: expected off or on"),
            ({"RECIPE_DIST_INIT_ADDR": "127.0.0.1:80"}, "expected 'default' or HOST:PORT with PORT in 1024-65535"),
            ({"RECIPE_DIST_INIT_ADDR": "127.0.0.1"}, "expected 'default' or HOST:PORT with PORT in 1024-65535"),
        ]
        for layout in ("dp2tp2", "tp2ep1"):
            for env, says in cases:
                assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


class LaunchSettingsTest(unittest.TestCase):
    recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
    env = {"GPU_IDS": "0,1,2,3,4,5,6,7", "RECIPE_MAX_NUM_SEQS": "64", "RECIPE_CUDAGRAPH_MAX_BS": "8"}

    def test_launch_settings_reach_server_and_record(self) -> None:
        env = {**self.env, "RECIPE_CUDAGRAPH_SIZES": "1,3,6,8", "RECIPE_SEED": "0",
               "RECIPE_TRUST_REMOTE_CODE": "off", "RECIPE_ENGINE_STARTUP_TIMEOUT": "3600",
               "RECIPE_WORKER_STARTUP_TIMEOUT_SECS": "3600", "RECIPE_MAX_CONCURRENT_REQUESTS": "32768",
               "RECIPE_RATE_LIMIT_TOKENS_PER_SECOND": "30000"}
        start = start_argv(self.recipe, env)
        self.assertEqual(start.returncode, 0, start.stderr)
        printed = record(print_argv(self.recipe, env))
        argv = printed["argv"]
        self.assertEqual(start.stdout.splitlines(), argv)
        self.assertEqual(json.loads(start.stderr.split("recipe-resolved ", 1)[1]), printed)
        self.assertNotIn("--trust-remote-code", argv)
        at = argv.index("--cudagraph-capture-sizes")
        self.assertEqual(argv[at + 1:at + 5], ["1", "3", "6", "8"])
        self.assertTrue(argv[at + 5].startswith("--"))
        for key, val in (("seed", "0"), ("engine_startup_timeout", "3600"), ("worker_startup_timeout_secs", "3600"),
                         ("max_concurrent_requests", "32768"), ("rate_limit_tokens_per_second", "30000"),
                         ("trust_remote_code", "off"), ("cudagraph_sizes", "1-3-6-8")):
            self.assertEqual(printed["variant"][key], val)
            self.assertIn(f",{key}={val}", printed["variant_id"])
            if key not in ("trust_remote_code", "cudagraph_sizes"):
                flag = "--" + key.replace("_", "-")
                self.assertEqual(argv.count(flag), 1)
                self.assertEqual(argv[argv.index(flag) + 1], val)

    def test_launch_defaults(self) -> None:
        default = record(print_argv(self.recipe, self.env))
        self.assertEqual(default, record(print_argv(self.recipe, {
            **self.env, "RECIPE_SEED": "default", "RECIPE_TRUST_REMOTE_CODE": "on", "RECIPE_CUDAGRAPH_SIZES": "default",
            "RECIPE_ENGINE_STARTUP_TIMEOUT": "default", "RECIPE_WORKER_STARTUP_TIMEOUT_SECS": "default",
            "RECIPE_MAX_CONCURRENT_REQUESTS": "default", "RECIPE_RATE_LIMIT_TOKENS_PER_SECOND": "default"})))
        self.assertIn("--trust-remote-code", default["argv"])
        self.assertNotIn("--seed", default["argv"])
        self.assertNotIn("--max-concurrent-requests", default["argv"])

    def test_invalid_launch_settings(self) -> None:
        for key, value in (("SEED", "-1"), ("SEED", "4294967296"), ("TRUST_REMOTE_CODE", "maybe"),
                           ("ENGINE_STARTUP_TIMEOUT", "0"), ("WORKER_STARTUP_TIMEOUT_SECS", "-1"),
                           ("MAX_CONCURRENT_REQUESTS", "xyz"), ("RATE_LIMIT_TOKENS_PER_SECOND", "1.5"),
                           ("CUDAGRAPH_SIZES", "1,2,"), ("CUDAGRAPH_SIZES", "1,3,3"), ("CUDAGRAPH_SIZES", "1,9")):
            name = "RECIPE_" + key
            assert_refused(self, self.recipe, {**self.env, name: value}, name)
        assert_refused(self, self.recipe, {**self.env, "RECIPE_CUDAGRAPH_SIZES": "1,4,8",
                                           "RECIPE_CUDAGRAPH_DENSE_BS": "max"}, "RECIPE_CUDAGRAPH_DENSE_BS")


class RetractionSnapshotVariantTest(unittest.TestCase):
    recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
    env = {"GPU_IDS": "0,1,2,3,4,5,6,7", "RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_ENGRAM_IRIS_SHARDS": "on"}

    def test_snapshot_ratio_reaches_the_server_only_when_requested(self) -> None:
        for value in (None, "default", "0"):
            with self.subTest(value=value):
                env = dict(self.env)
                if value is not None:
                    env["RECIPE_RETRACTION_SNAPSHOT_RATIO"] = value
                start = start_argv(self.recipe, env)
                self.assertEqual(start.returncode, 0, start.stderr)
                printed = record(print_argv(self.recipe, env))
                self.assertEqual(start.stdout.splitlines(), printed["argv"])
                self.assertEqual(json.loads(start.stderr.split("recipe-resolved ", 1)[1]), printed)
                self.assertIn("--disable-kvstore", printed["argv"])
                self.assertNotIn("--engram-host-table", printed["argv"])
                if value == "0":
                    at = printed["argv"].index("--retraction-snapshot-ratio")
                    self.assertEqual(printed["argv"][at + 1], "0")
                    self.assertEqual(printed["variant"]["retraction_snapshot_ratio"], "0")
                    self.assertIn(",retraction_snapshot_ratio=0,", printed["variant_id"])
                else:
                    self.assertNotIn("--retraction-snapshot-ratio", printed["argv"])
                    self.assertNotIn("retraction_snapshot_ratio", printed["variant"])
                    self.assertNotIn("retraction_snapshot_ratio", printed["variant_id"])

    def test_invalid_snapshot_ratio_is_refused_before_start(self) -> None:
        for value in ("", "-1", "1", "0.1", "0.0", "off", "0 --enable-metrics"):
            with self.subTest(value=value):
                env = {**self.env, "RECIPE_RETRACTION_SNAPSHOT_RATIO": value}
                reason = f"RECIPE_RETRACTION_SNAPSHOT_RATIO={value}: expected 'default' or 0"
                assert_refused(self, self.recipe, env, reason)
                bad = start_argv(self.recipe, env)
                self.assertEqual((bad.returncode, bad.stdout), (2, ""))
                self.assertIn(reason, bad.stderr)


class ExpertPlacementVariantTest(unittest.TestCase):
    """RECIPE_EXPERT_LOAD_RECORD, RECIPE_EXPERT_PLACEMENT and RECIPE_DRAFT_EXPERT_PLACEMENT (the port's own variants; no
    amd-tracking needed): off changes nothing; set, the Gluon Petit layouts get the flags after --ep-size's value and
    the items last in variant and variant_id; every other value and layout is refused."""

    def test_off_adds_nothing_and_on_adds_the_flags_after_ep_size(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            plan = Path(name) / "plan.pt"
            plan.write_bytes(b"pinned placement")
            digest = "sha256:" + __import__("hashlib").sha256(b"pinned placement").hexdigest()
            draft = Path(name) / "draft-plan.pt"
            draft.write_bytes(b"pinned draft placement")
            draft_digest = "sha256:" + __import__("hashlib").sha256(b"pinned draft placement").hexdigest()
            for layout in ("dp4ep4-petit", "dp8ep8-petit"):
                recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
                base = record(print_argv(recipe, {}))
                off = record(print_argv(recipe, {"RECIPE_EXPERT_LOAD_RECORD": "off",
                                                 "RECIPE_EXPERT_PLACEMENT": "trivial",
                                                 "RECIPE_DRAFT_EXPERT_PLACEMENT": "trivial"}))
                self.assertEqual(off, base, layout)
                at = base["argv"].index("--ep-size") + 2
                cases = [
                    ({"RECIPE_EXPERT_LOAD_RECORD": "on"}, ["--expert-distribution-recorder-mode", "stat"],
                     {"expert_load_record": "on"}),
                    ({"RECIPE_EXPERT_PLACEMENT": str(plan)}, ["--init-expert-location", str(plan)],
                     {"expert_placement": digest}),
                    ({"RECIPE_EXPERT_LOAD_RECORD": "on", "RECIPE_EXPERT_PLACEMENT": str(plan)},
                     ["--expert-distribution-recorder-mode", "stat", "--init-expert-location", str(plan)],
                     {"expert_load_record": "on", "expert_placement": digest}),
                    ({"RECIPE_DRAFT_EXPERT_PLACEMENT": str(draft)}, ["--init-draft-expert-location", str(draft)],
                     {"draft_expert_placement": draft_digest}),
                    ({"RECIPE_EXPERT_PLACEMENT": str(plan), "RECIPE_DRAFT_EXPERT_PLACEMENT": str(draft)},
                     ["--init-expert-location", str(plan), "--init-draft-expert-location", str(draft)],
                     {"expert_placement": digest, "draft_expert_placement": draft_digest}),
                ]
                for env, flags, items in cases:
                    with self.subTest(layout=layout, env=env):
                        got = record(print_argv(recipe, env))
                        self.assertEqual(got["argv"], base["argv"][:at] + flags
                                         + ["--ep-dispatch-algorithm", "static"] + base["argv"][at:])
                        self.assertEqual(got["variant"], {**base["variant"], **items})
                        self.assertEqual(got["variant_id"], base["variant_id"]
                                         + "".join(f",{k}={v}" for k, v in items.items()))
                        self.assertEqual(got["env"], base["env"])
            assert_refused(self, PORT / "tokenspeed-dspark5-dp2tp2.sh", {"RECIPE_DRAFT_EXPERT_PLACEMENT": str(draft)},
                           "only under --moe-backend gluon_petit; this recipe uses auto")

    def test_redundant_experts_follow_the_placement(self) -> None:
        """RECIPE_EP_REDUNDANT_EXPERTS=32 with a placement adds --ep-num-redundant-experts 32 after the placement's
        flags, named ep_redundant_experts=32 last; off is the default and adds nothing."""
        with tempfile.TemporaryDirectory() as name:
            plan = Path(name) / "plan-r32.pt"
            plan.write_bytes(b"replicated placement")
            digest = "sha256:" + __import__("hashlib").sha256(b"replicated placement").hexdigest()
            recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
            base = record(print_argv(recipe, {}))
            placed = record(print_argv(recipe, {"RECIPE_EXPERT_PLACEMENT": str(plan)}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_EXPERT_PLACEMENT": str(plan),
                                                        "RECIPE_EP_REDUNDANT_EXPERTS": "off"})), placed)
            got = record(print_argv(recipe, {"RECIPE_EXPERT_PLACEMENT": str(plan),
                                             "RECIPE_EP_REDUNDANT_EXPERTS": "32"}))
            at = base["argv"].index("--ep-size") + 2
            self.assertEqual(got["argv"], base["argv"][:at] + [
                "--init-expert-location", str(plan), "--ep-num-redundant-experts", "32",
                "--ep-dispatch-algorithm", "static"] + base["argv"][at:])
            items = {"expert_placement": digest, "ep_redundant_experts": "32"}
            self.assertEqual(got["variant"], {**base["variant"], **items})
            self.assertEqual(got["variant_id"], base["variant_id"] + "".join(f",{k}={v}" for k, v in items.items()))
            self.assertEqual(got["env"], base["env"])
            # The draft's own plan beside the target's redundant experts (a TokenSpeed whose draft keeps its own
            # slots takes both; an older one refuses at start): the draft's flag after the target's, named last.
            draft = Path(name) / "draft-plan.pt"
            draft.write_bytes(b"pinned draft placement")
            both = record(print_argv(recipe, {"RECIPE_EXPERT_PLACEMENT": str(plan), "RECIPE_EP_REDUNDANT_EXPERTS": "32",
                                              "RECIPE_DRAFT_EXPERT_PLACEMENT": str(draft)}))
            self.assertEqual(both["argv"], base["argv"][:at] + [
                "--init-expert-location", str(plan), "--ep-num-redundant-experts", "32",
                "--init-draft-expert-location", str(draft), "--ep-dispatch-algorithm", "static"] + base["argv"][at:])
            ddigest = "sha256:" + __import__("hashlib").sha256(b"pinned draft placement").hexdigest()
            self.assertEqual(both["variant"], {**base["variant"], **items, "draft_expert_placement": ddigest})
            self.assertEqual(both["env"], base["env"])

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [
            (petit, {"RECIPE_EP_REDUNDANT_EXPERTS": "32"}, "needs RECIPE_EXPERT_PLACEMENT"),
            # the trivial seed of more slots only under live rebalancing
            (petit, {"RECIPE_EP_REDUNDANT_EXPERTS": "32", "RECIPE_EPLB": "off"},
             "or RECIPE_EPLB=on to start live rebalancing from the trivial placement of that many more slots"),
            (petit, {"RECIPE_EP_REDUNDANT_EXPERTS": "32", "RECIPE_EXPERT_PLACEMENT": "trivial"},
             "needs RECIPE_EXPERT_PLACEMENT"),
            (petit, {"RECIPE_EP_REDUNDANT_EXPERTS": "0"}, "expected off or a positive count"),
            (petit, {"RECIPE_EP_REDUNDANT_EXPERTS": "x"}, "expected off or a positive count"),
            (petit, {"RECIPE_EXPERT_LOAD_RECORD": "1"}, "RECIPE_EXPERT_LOAD_RECORD=1: expected off or on"),
            (petit, {"RECIPE_EXPERT_PLACEMENT": "/nonexistent/plan.pt"}, "an existing .pt placement file"),
            (petit, {"RECIPE_EXPERT_PLACEMENT": str(PORT)}, "an existing .pt placement file"),
            (petit, {"RECIPE_DRAFT_EXPERT_PLACEMENT": "/nonexistent/draft-plan.pt"},
             "RECIPE_DRAFT_EXPERT_PLACEMENT=/nonexistent/draft-plan.pt: expected trivial or an existing .pt"),
            (petit, {"RECIPE_DRAFT_EXPERT_PLACEMENT": "on"}, "an existing .pt placement file"),
            (PORT / "tokenspeed-dspark5-dp2tp2.sh", {"RECIPE_EXPERT_LOAD_RECORD": "on"},
             "only under --moe-backend gluon_petit; this recipe uses auto"),
            (PORT / "tokenspeed-dspark5-tp2ep1.sh", {"RECIPE_EXPERT_LOAD_RECORD": "on"},
             "only under --moe-backend gluon_petit"),
        ]
        for recipe, env, says in cases:
            assert_refused(self, recipe, env, says)


class EplbVariantTest(unittest.TestCase):
    """RECIPE_EPLB and its RECIPE_EPLB_* options (the port's own variant; no amd-tracking needed): off (the default)
    changes nothing; on adds main's live-rebalancing flags after --ep-size's value (the recorder once, --enable-eplb,
    the interval, each set option, the explicit draft choice, then --ep-dispatch-algorithm static), named last after
    the placement items; an option without RECIPE_EPLB=on, a bad value and a layout without Gluon Petit are refused."""

    def test_off_adds_nothing(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit", "dp2tp2"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            off = record(print_argv(recipe, {"RECIPE_EPLB": "off", "RECIPE_EPLB_WINDOW": "default",
                                             "RECIPE_EPLB_LAYERS_PER_CHUNK": "default", "RECIPE_EPLB_ALGORITHM": "auto",
                                             "RECIPE_EPLB_BALANCE_DRAFT": "off"}))
            self.assertEqual(off, base, layout)

    def test_on_adds_the_flags_after_ep_size_and_names_each_set_variable(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            plan = Path(name) / "plan-r32.pt"
            plan.write_bytes(b"seed placement")
            digest = "sha256:" + __import__("hashlib").sha256(b"seed placement").hexdigest()
            recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
            base = record(print_argv(recipe, {}))
            at = base["argv"].index("--ep-size") + 2
            on = {"RECIPE_EPLB": "on", "RECIPE_EPLB_INTERVAL": "1000"}
            cases = [
                (on, ["--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                      "--eplb-rebalance-num-iterations", "1000", "--no-eplb-balance-draft"],
                 {"eplb": "on", "eplb_interval": "1000"}),
                ({**on, "RECIPE_EPLB_WINDOW": "200", "RECIPE_EPLB_LAYERS_PER_CHUNK": "4",
                  "RECIPE_EPLB_ALGORITHM": "deepseek", "RECIPE_EPLB_BALANCE_DRAFT": "on"},
                 ["--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                  "--eplb-rebalance-num-iterations", "1000", "--eplb-window-size", "200",
                  "--eplb-rebalance-layers-per-chunk", "4", "--eplb-algorithm", "deepseek", "--eplb-balance-draft"],
                 {"eplb": "on", "eplb_interval": "1000", "eplb_window": "200", "eplb_layers_per_chunk": "4",
                  "eplb_algorithm": "deepseek", "eplb_balance_draft": "on"}),
                # the two-goal live planner (r2-eplb-dev2's TokenSpeed series)
                ({**on, "RECIPE_EPLB_ALGORITHM": "vector_lpt"},
                 ["--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                  "--eplb-rebalance-num-iterations", "1000", "--eplb-algorithm", "vector_lpt",
                  "--no-eplb-balance-draft"],
                 {"eplb": "on", "eplb_interval": "1000", "eplb_algorithm": "vector_lpt"}),
                ({**on, "RECIPE_EPLB_WINDOW": "1000", "RECIPE_EPLB_BALANCE_DRAFT": "off"},
                 ["--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                  "--eplb-rebalance-num-iterations", "1000", "--eplb-window-size", "1000", "--no-eplb-balance-draft"],
                 {"eplb": "on", "eplb_interval": "1000", "eplb_window": "1000"}),
                # the recorder flag once, from RECIPE_EXPERT_LOAD_RECORD; the seed placement and its replicas first
                ({**on, "RECIPE_EXPERT_LOAD_RECORD": "on", "RECIPE_EXPERT_PLACEMENT": str(plan),
                  "RECIPE_EP_REDUNDANT_EXPERTS": "32"},
                 ["--expert-distribution-recorder-mode", "stat", "--init-expert-location", str(plan),
                  "--ep-num-redundant-experts", "32", "--enable-eplb", "--eplb-rebalance-num-iterations", "1000",
                  "--no-eplb-balance-draft"],
                 {"expert_load_record": "on", "expert_placement": digest, "ep_redundant_experts": "32",
                  "eplb": "on", "eplb_interval": "1000"}),
                # replicas without a placement file: TokenSpeed's trivial seed of 416 slots, moved by the first plan
                ({**on, "RECIPE_EXPERT_PLACEMENT": "trivial", "RECIPE_EP_REDUNDANT_EXPERTS": "32"},
                 ["--ep-num-redundant-experts", "32", "--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                  "--eplb-rebalance-num-iterations", "1000", "--no-eplb-balance-draft"],
                 {"ep_redundant_experts": "32", "eplb": "on", "eplb_interval": "1000"}),
                # the same seed with vLLM's interval and window, 4 layers a chunk and the two-goal planner
                ({**on, "RECIPE_EP_REDUNDANT_EXPERTS": "32", "RECIPE_EPLB_WINDOW": "1000",
                  "RECIPE_EPLB_LAYERS_PER_CHUNK": "4", "RECIPE_EPLB_ALGORITHM": "vector_lpt"},
                 ["--ep-num-redundant-experts", "32", "--expert-distribution-recorder-mode", "stat", "--enable-eplb",
                  "--eplb-rebalance-num-iterations", "1000", "--eplb-window-size", "1000",
                  "--eplb-rebalance-layers-per-chunk", "4", "--eplb-algorithm", "vector_lpt", "--no-eplb-balance-draft"],
                 {"ep_redundant_experts": "32", "eplb": "on", "eplb_interval": "1000", "eplb_window": "1000",
                  "eplb_layers_per_chunk": "4", "eplb_algorithm": "vector_lpt"}),
            ]
            for env, flags, items in cases:
                with self.subTest(env=env):
                    got = record(print_argv(recipe, env))
                    self.assertEqual(got["argv"], base["argv"][:at] + flags
                                     + ["--ep-dispatch-algorithm", "static"] + base["argv"][at:])
                    self.assertEqual(got["variant"], {**base["variant"], **items})
                    self.assertEqual(got["variant_id"], base["variant_id"]
                                     + "".join(f",{k}={v}" for k, v in items.items()))
                    self.assertEqual(got["env"], base["env"])
                    self.assertEqual(got["argv"].count("--expert-distribution-recorder-mode"), 1)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        on = {"RECIPE_EPLB": "on", "RECIPE_EPLB_INTERVAL": "1000"}
        cases = [
            (petit, {"RECIPE_EPLB": "1"}, "RECIPE_EPLB=1: expected off or on"),
            (petit, {"RECIPE_EPLB": "on"}, "RECIPE_EPLB=on needs RECIPE_EPLB_INTERVAL"),
            (petit, {**on, "RECIPE_EPLB_INTERVAL": "0"}, "RECIPE_EPLB_INTERVAL=0: expected a positive count"),
            (petit, {**on, "RECIPE_EPLB_WINDOW": "1001"}, "--eplb-window-size must be in [1, --eplb-rebalance"),
            (petit, {**on, "RECIPE_EPLB_WINDOW": "0"}, "RECIPE_EPLB_WINDOW=0: expected default or a positive"),
            (petit, {**on, "RECIPE_EPLB_LAYERS_PER_CHUNK": "x"}, "RECIPE_EPLB_LAYERS_PER_CHUNK=x: expected default"),
            (petit, {**on, "RECIPE_EPLB_ALGORITHM": "lpt_2d"}, "RECIPE_EPLB_ALGORITHM=lpt_2d: expected auto"),
            (petit, {**on, "RECIPE_EPLB_BALANCE_DRAFT": "yes"}, "RECIPE_EPLB_BALANCE_DRAFT=yes: expected off or on"),
            (petit, {"RECIPE_EPLB_INTERVAL": "1000"}, "need RECIPE_EPLB=on"),
            (petit, {"RECIPE_EPLB_WINDOW": "200"}, "need RECIPE_EPLB=on"),
            (petit, {"RECIPE_EPLB_LAYERS_PER_CHUNK": "4"}, "need RECIPE_EPLB=on"),
            (petit, {"RECIPE_EPLB_ALGORITHM": "deepseek"}, "need RECIPE_EPLB=on"),
            (petit, {"RECIPE_EPLB_BALANCE_DRAFT": "on"}, "need RECIPE_EPLB=on"),
            (PORT / "tokenspeed-dspark5-dp2tp2.sh", on, "only under --moe-backend gluon_petit; this recipe uses auto"),
            (PORT / "tokenspeed-dspark5-tp2ep1.sh", on, "only under --moe-backend gluon_petit"),
        ]
        for recipe, env, says in cases:
            assert_refused(self, recipe, env, says)


class EplbRouteHashVariantTest(unittest.TestCase):
    """RECIPE_EPLB_ROUTE_HASH (the port's own variant; no amd-tracking needed): unset or off changes no byte of any
    layout's record, with live rebalancing off or on; on, with RECIPE_EPLB=on on dp4ep4-petit and dp8ep8-petit, adds
    exactly TOKENSPEED_PETIT_EPLB_ROUTE_HASH=1 to env (after the variables before it, before every later variant's)
    and eplb_route_hash=on right after the RECIPE_EPLB_* items in variant and variant_id, argv unchanged; on without
    RECIPE_EPLB=on, on a layout without Gluon Petit, any value but off and on, and the variable in the caller's
    environment with the switch off are refused."""

    ON = {"RECIPE_EPLB": "on", "RECIPE_EPLB_INTERVAL": "1000"}
    # r2c-eplb-prep's l1: the trivial seed of 416 slots, vLLM's interval and window, 4 layers a chunk, the two-goal
    # planner, the draft unbalanced
    L1 = {**ON, "RECIPE_EXPERT_PLACEMENT": "trivial", "RECIPE_EP_REDUNDANT_EXPERTS": "32", "RECIPE_EPLB_WINDOW": "1000",
          "RECIPE_EPLB_LAYERS_PER_CHUNK": "4", "RECIPE_EPLB_ALGORITHM": "vector_lpt", "RECIPE_EPLB_BALANCE_DRAFT": "off"}
    # the reference configuration's variants beside it (its Engram switches and a later variant's server variable)
    REF = {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768",
           "RECIPE_SESSION_AFFINITY": "correlation-id-min-load", "RECIPE_GPU_MEMORY_UTILIZATION": "0.9",
           "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "default", "RECIPE_ENGRAM_HOST_TABLE": "off",
           "RECIPE_ENGRAM_IRIS_SHARDS": "on"}

    def test_unset_or_off_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            envs = ({}, self.ON, self.L1) if layout.endswith("petit") else ({},)
            for env in envs:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_EPLB_ROUTE_HASH": "off"})
                    self.assertEqual(base.returncode, 0, base.stderr)
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_on_adds_the_server_variable_and_names_itself_after_the_eplb_items(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in (self.ON, self.L1, {**self.L1, **self.REF}, {**self.ON, "RECIPE_EPLB_BALANCE_DRAFT": "on"}):
                with self.subTest(layout=layout, env=env):
                    base = record(print_argv(recipe, env))
                    got = record(print_argv(recipe, {**env, "RECIPE_EPLB_ROUTE_HASH": "on"}))
                    self.assertEqual(got["argv"], base["argv"])
                    self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_PETIT_EPLB_ROUTE_HASH": "1"})
                    # the placement variants' place among the server variables: before every later variant's
                    later = [k for k in base["env"] if k in ("TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS",)]
                    self.assertEqual(list(got["env"]), [k for k in base["env"] if k not in later]
                                     + ["TOKENSPEED_PETIT_EPLB_ROUTE_HASH"] + later)
                    self.assertEqual(got["variant"], {**base["variant"], "eplb_route_hash": "on"})
                    last = ",eplb_balance_draft=on" if env.get("RECIPE_EPLB_BALANCE_DRAFT") == "on" else (
                        ",eplb_algorithm=vector_lpt" if "RECIPE_EPLB_ALGORITHM" in env else ",eplb_interval=1000")
                    self.assertEqual(got["variant_id"], base["variant_id"].replace(last, last + ",eplb_route_hash=on"))
                    self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                     {"env", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = []
        for layout in LAYOUTS:
            for eplb in ({}, {"RECIPE_EPLB": "off"}):
                cases.append((layout, {**eplb, "RECIPE_EPLB_ROUTE_HASH": "on"},
                              "RECIPE_EPLB_ROUTE_HASH=on needs RECIPE_EPLB=on"))
            for value in ("1", "ON", "true", "per-route"):
                cases.append((layout, {**self.ON, "RECIPE_EPLB_ROUTE_HASH": value},
                              f"RECIPE_EPLB_ROUTE_HASH={value}: expected off or on"))
            for value in ("1", "0"):
                for switch in ({}, {"RECIPE_EPLB_ROUTE_HASH": "off"}):
                    for eplb in ({}, self.ON):
                        if eplb and not layout.endswith("petit"):
                            continue
                        cases.append((layout, {**eplb, **switch, "TOKENSPEED_PETIT_EPLB_ROUTE_HASH": value},
                                      f"TOKENSPEED_PETIT_EPLB_ROUTE_HASH={value} is set in the caller's environment"))
        cases += [(layout, {**self.ON, "RECIPE_EPLB_ROUTE_HASH": "on"},
                   "RECIPE_EPLB=on: the recipe serves DeepSeek V4.1 live rebalancing only under --moe-backend "
                   "gluon_petit") for layout in ("dp2tp2", "tp2ep1")]
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


class EplbMinBalanceGainVariantTest(unittest.TestCase):
    """RECIPE_EPLB_MIN_BALANCE_GAIN (the port's own variant; no amd-tracking needed): unset or default changes no byte
    of any layout's record, with live rebalancing off or on; G, with RECIPE_EPLB=on on dp4ep4-petit and dp8ep8-petit,
    adds exactly --eplb-min-balance-gain G right after the draft's flag (--no-eplb-balance-draft or
    --eplb-balance-draft) and eplb_min_gain=G after every other RECIPE_EPLB_* item (eplb_route_hash=on included) in
    variant and variant_id, env unchanged; G without RECIPE_EPLB=on, on a layout without Gluon Petit, and any value but
    default or a decimal >= 0 are refused."""

    ON = EplbRouteHashVariantTest.ON
    L1 = EplbRouteHashVariantTest.L1
    REF = EplbRouteHashVariantTest.REF

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            envs = ({}, self.ON, self.L1) if layout.endswith("petit") else ({},)
            for env in envs:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    self.assertEqual(base.returncode, 0, base.stderr)
                    for value in ("default", ""):
                        got = print_argv(recipe, {**env, "RECIPE_EPLB_MIN_BALANCE_GAIN": value})
                        self.assertEqual((got.returncode, got.stdout, got.stderr),
                                         (base.returncode, base.stdout, base.stderr))

    def test_gain_adds_its_flag_after_the_draft_flag_and_names_itself_last_of_the_eplb_items(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in (self.ON, self.L1, {**self.L1, **self.REF}, {**self.ON, "RECIPE_EPLB_BALANCE_DRAFT": "on"},
                        {**self.L1, "RECIPE_EPLB_ROUTE_HASH": "on"}):
                for gain in ("0.02", "0.01", "0", "1.5"):
                    with self.subTest(layout=layout, env=env, gain=gain):
                        base = record(print_argv(recipe, env))
                        got = record(print_argv(recipe, {**env, "RECIPE_EPLB_MIN_BALANCE_GAIN": gain}))
                        draft = ("--eplb-balance-draft" if env.get("RECIPE_EPLB_BALANCE_DRAFT") == "on"
                                 else "--no-eplb-balance-draft")
                        at = base["argv"].index(draft) + 1
                        self.assertEqual(got["argv"], base["argv"][:at] + ["--eplb-min-balance-gain", gain]
                                         + base["argv"][at:])
                        self.assertEqual(got["env"], base["env"])
                        self.assertEqual(got["variant"], {**base["variant"], "eplb_min_gain": gain})
                        last = (",eplb_route_hash=on" if env.get("RECIPE_EPLB_ROUTE_HASH") == "on" else
                                ",eplb_balance_draft=on" if env.get("RECIPE_EPLB_BALANCE_DRAFT") == "on" else
                                ",eplb_algorithm=vector_lpt" if "RECIPE_EPLB_ALGORITHM" in env else
                                ",eplb_interval=1000")
                        self.assertEqual(base["variant_id"].count(last), 1)
                        self.assertEqual(got["variant_id"],
                                         base["variant_id"].replace(last, last + f",eplb_min_gain={gain}"))
                        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                         {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = []
        for layout in LAYOUTS:
            for eplb in ({}, {"RECIPE_EPLB": "off"}):
                cases.append((layout, {**eplb, "RECIPE_EPLB_MIN_BALANCE_GAIN": "0.02"},
                              "RECIPE_EPLB_MIN_BALANCE_GAIN=0.02 needs RECIPE_EPLB=on"))
            for value in ("-0.01", "1e-2", ".5", "0.", "inf", "nan", "0,02", "off", "+0.1"):
                for eplb in ({}, self.ON):
                    if eplb and not layout.endswith("petit"):
                        continue
                    cases.append((layout, {**eplb, "RECIPE_EPLB_MIN_BALANCE_GAIN": value},
                                  f"RECIPE_EPLB_MIN_BALANCE_GAIN={value}: expected default or a decimal G >= 0"))
        cases += [(layout, {**self.ON, "RECIPE_EPLB_MIN_BALANCE_GAIN": "0.02"},
                   "RECIPE_EPLB=on: the recipe serves DeepSeek V4.1 live rebalancing only under --moe-backend "
                   "gluon_petit") for layout in ("dp2tp2", "tp2ep1")]
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


class EplbSteadyStrideVariantTest(unittest.TestCase):
    """RECIPE_EPLB_STEADY_STRIDE (the port's own variant; no amd-tracking needed; dsv41-mi355-dep8-catch-up-vllm
    r3-e1): unset or default changes no byte of any layout's record, with live rebalancing off or on; N, with
    RECIPE_EPLB=on on dp4ep4-petit and dp8ep8-petit, adds exactly TOKENSPEED_EPLB_STEADY_STRIDE=N to env (last) and
    eplb_steady_stride=N after every other RECIPE_EPLB_* item (eplb_min_gain=G included) in variant and variant_id,
    argv unchanged; N without RECIPE_EPLB=on, on a layout without Gluon Petit, and any value but default or an integer
    >= 2 are refused; the caller's TOKENSPEED_EPLB_STEADY_STRIDE never reaches the server."""

    ON = EplbRouteHashVariantTest.ON
    L1 = EplbRouteHashVariantTest.L1
    # H6's live placement (r2-h6-H): L1 with the gain gate 0.01
    H6 = {**EplbRouteHashVariantTest.L1, "RECIPE_EPLB_MIN_BALANCE_GAIN": "0.01"}

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            envs = ({}, self.ON, self.L1, self.H6) if layout.endswith("petit") else ({},)
            for env in envs:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    self.assertEqual(base.returncode, 0, base.stderr)
                    for value in ("default", ""):
                        got = print_argv(recipe, {**env, "RECIPE_EPLB_STEADY_STRIDE": value})
                        self.assertEqual((got.returncode, got.stdout, got.stderr),
                                         (base.returncode, base.stdout, base.stderr))

    def test_stride_exports_its_variable_and_names_itself_last_of_the_eplb_items(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in (self.ON, self.L1, self.H6, {**self.ON, "RECIPE_EPLB_BALANCE_DRAFT": "on"}):
                for stride in ("2", "4", "8", "12"):
                    with self.subTest(layout=layout, env=env, stride=stride):
                        base = record(print_argv(recipe, env))
                        got = record(print_argv(recipe, {**env, "RECIPE_EPLB_STEADY_STRIDE": stride}))
                        self.assertEqual(got["argv"], base["argv"])
                        self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_EPLB_STEADY_STRIDE": stride})
                        self.assertEqual(list(got["env"])[-1], "TOKENSPEED_EPLB_STEADY_STRIDE")
                        self.assertEqual(got["variant"], {**base["variant"], "eplb_steady_stride": stride})
                        last = (",eplb_min_gain=0.01" if "RECIPE_EPLB_MIN_BALANCE_GAIN" in env else
                                ",eplb_balance_draft=on" if env.get("RECIPE_EPLB_BALANCE_DRAFT") == "on" else
                                ",eplb_algorithm=vector_lpt" if "RECIPE_EPLB_ALGORITHM" in env else
                                ",eplb_interval=1000")
                        self.assertEqual(base["variant_id"].count(last), 1)
                        self.assertEqual(got["variant_id"],
                                         base["variant_id"].replace(last, last + f",eplb_steady_stride={stride}"))
                        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                         {"env", "variant", "variant_id"})

    def test_the_callers_variable_never_reaches_the_server(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        for env in ({}, self.H6):
            with self.subTest(env=env):
                base = record(print_argv(recipe, env))
                got = record(print_argv(recipe, {**env, "TOKENSPEED_EPLB_STEADY_STRIDE": "4"}))
                self.assertEqual(got, base)
                self.assertNotIn("TOKENSPEED_EPLB_STEADY_STRIDE", got["env"])

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = []
        for layout in LAYOUTS:
            for eplb in ({}, {"RECIPE_EPLB": "off"}):
                cases.append((layout, {**eplb, "RECIPE_EPLB_STEADY_STRIDE": "4"},
                              "RECIPE_EPLB_STEADY_STRIDE=4 needs RECIPE_EPLB=on"))
            for value in ("0", "1", "-4", "4.0", "x", "off", "04", "+4"):
                for eplb in ({}, self.ON):
                    if eplb and not layout.endswith("petit"):
                        continue
                    cases.append((layout, {**eplb, "RECIPE_EPLB_STEADY_STRIDE": value},
                                  f"RECIPE_EPLB_STEADY_STRIDE={value}: expected default or an integer N >= 2"))
        cases += [(layout, {**self.ON, "RECIPE_EPLB_STEADY_STRIDE": "4"},
                   "RECIPE_EPLB=on: the recipe serves DeepSeek V4.1 live rebalancing only under --moe-backend "
                   "gluon_petit") for layout in ("dp2tp2", "tp2ep1")]
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


class SharedExpertAndNvtxVariantTest(unittest.TestCase):
    """RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM, RECIPE_SHARED_EXPERT_SERIAL and RECIPE_NVTX (no amd-tracking needed):
    the stream variable's on and capture-only are refused on every layout, naming TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL,
    and its off changes nothing; RECIPE_SHARED_EXPERT_SERIAL=on exports TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1 on a
    Gluon Petit layout with the default argv, named shared_expert_serial=on last in variant and variant_id, off changes
    nothing, other values and layouts are refused; RECIPE_NVTX=on adds --enable-nvtx after --sampling-backend's value,
    named nvtx=on; off adds nothing; the server never inherits any of their variables from the caller."""

    def test_the_stream_variable_is_refused_on_and_capture_only(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            self.assertEqual(record(print_argv(recipe, {"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": "off"})),
                             record(print_argv(recipe, {})), layout)
            for value in ("on", "capture-only"):
                says = (f"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM={value}: the TokenSpeed this recipe serves reads neither "
                        "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM nor TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY"
                        if "petit" in layout else
                        f"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM={value}: only the Gluon Petit MoE backend reads")
                assert_refused(self, recipe, {"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": value}, says)

    def test_serial_shared_expert_exports_its_switch_on_petit_only(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_SHARED_EXPERT_SERIAL": "off"})), base, layout)
            env = {"RECIPE_SHARED_EXPERT_SERIAL": "on"}
            if "petit" not in layout:
                assert_refused(self, recipe, env, "RECIPE_SHARED_EXPERT_SERIAL=on: only a Gluon Petit layer reads "
                               "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL")
                continue
            got = record(print_argv(recipe, env))
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], base["argv"])
                self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL": "1"})
                self.assertEqual(got["variant"], {**base["variant"], "shared_expert_serial": "on"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",shared_expert_serial=on")
        # named last, after the other variants
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_PETIT_FUSION": "fused", "RECIPE_NVTX": "on", "RECIPE_ENGRAM_HOST_TABLE": "off"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_SHARED_EXPERT_SERIAL": "on"}))
        self.assertEqual(got["variant_id"], base["variant_id"] + ",shared_expert_serial=on")
        self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL": "1"})

    def test_nvtx_adds_its_flag_only_when_on(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_NVTX": "off"})), base, layout)
            got = record(print_argv(recipe, {"RECIPE_NVTX": "on"}))
            argv = base["argv"]
            at = argv.index("--sampling-backend") + 2
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], argv[:at] + ["--enable-nvtx"] + argv[at:])
                self.assertEqual(got["variant"], {**base["variant"], "nvtx": "on"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",nvtx=on")
                self.assertEqual(got["env"], base["env"])

    def test_the_server_inherits_neither_variable(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub),
                   "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM": "1",
                   "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY": "1", "TOKENSPEED_NVTX": "1",
                   "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL": "1"}
            done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            for name in ("TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM", "TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY",
                         "TOKENSPEED_NVTX", "TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL"):
                self.assertNotIn(name, done.stdout)
            done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")],
                                  env={**env, "RECIPE_SHARED_EXPERT_SERIAL": "on"}, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1\n", done.stdout)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = [
            (PORT / "tokenspeed-dspark5-dp2tp2.sh", {"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": "capture-only"},
             "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=capture-only: only the Gluon Petit MoE backend"),
            (PORT / "tokenspeed-dspark5-dp8ep8-petit.sh", {"RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": "eager"},
             "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=eager: expected off, on or capture-only"),
            (PORT / "tokenspeed-dspark5-dp8ep8-petit.sh", {"RECIPE_SHARED_EXPERT_SERIAL": "1"},
             "RECIPE_SHARED_EXPERT_SERIAL=1: expected off or on"),
            (PORT / "tokenspeed-dspark5-dp2tp2.sh", {"RECIPE_NVTX": "1"}, "RECIPE_NVTX=1: expected off or on"),
        ]
        for recipe, env, says in cases:
            assert_refused(self, recipe, env, says)


class MemoryRecordsVariantTest(unittest.TestCase):
    """RECIPE_MEMORY_LOG, RECIPE_MEMORY_LOG_LARGEST_FREE, RECIPE_MEMORY_WATCHDOG_GIB, RECIPE_MEMORY_WATCHDOG_DIR,
    RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S and RECIPE_MEMORY_WATCHDOG_HISTORY (the port's own; no amd-tracking needed):
    unset or off they change no record; set, their flags follow --sampling-backend's value (after --enable-nvtx when that is on) and are named
    at the end of variant and variant_id, the dump directory in variant only; refusals exit 2."""

    def test_unset_or_off_changes_nothing(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            off = {"RECIPE_MEMORY_LOG": "off", "RECIPE_MEMORY_LOG_LARGEST_FREE": "default",
                   "RECIPE_MEMORY_WATCHDOG_GIB": "off", "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S": "default",
                   "RECIPE_MEMORY_WATCHDOG_HISTORY": "default"}
            self.assertEqual(record(print_argv(recipe, off)), base, layout)

    def test_each_variable_adds_its_flags_and_items(self) -> None:
        cases = [
            ({"RECIPE_MEMORY_LOG": "on"}, ["--memory-log"], {"memory_log": "on"}, ",memory_log=on"),
            ({"RECIPE_MEMORY_LOG": "on", "RECIPE_MEMORY_LOG_LARGEST_FREE": "0"},
             ["--memory-log", "--memory-log-largest-free-interval", "0"],
             {"memory_log": "on", "memory_log_largest_free": "0"}, ",memory_log=on,memory_log_largest_free=0"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/run/memory-watchdog"},
             ["--memory-watchdog-gib", "8", "--memory-watchdog-dir", "/run/memory-watchdog"],
             {"memory_watchdog_gib": "8", "memory_watchdog_dir": "/run/memory-watchdog"}, ",memory_watchdog_gib=8"),
            ({"RECIPE_MEMORY_LOG": "on", "RECIPE_MEMORY_WATCHDOG_GIB": "2.5", "RECIPE_MEMORY_WATCHDOG_DIR": "/d",
              "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S": "300"},
             ["--memory-log", "--memory-watchdog-gib", "2.5", "--memory-watchdog-dir", "/d",
              "--memory-watchdog-min-interval-s", "300"],
             {"memory_log": "on", "memory_watchdog_gib": "2.5", "memory_watchdog_dir": "/d",
              "memory_watchdog_min_interval_s": "300"},
             ",memory_log=on,memory_watchdog_gib=2.5,memory_watchdog_min_interval_s=300"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/d", "RECIPE_MEMORY_WATCHDOG_HISTORY": "off"},
             ["--memory-watchdog-gib", "8", "--memory-watchdog-dir", "/d", "--memory-watchdog-history-entries", "0"],
             {"memory_watchdog_gib": "8", "memory_watchdog_dir": "/d", "memory_watchdog_history": "off"},
             ",memory_watchdog_gib=8,memory_watchdog_history=off"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/d", "RECIPE_MEMORY_WATCHDOG_HISTORY": "all"},
             ["--memory-watchdog-gib", "8", "--memory-watchdog-dir", "/d", "--memory-watchdog-history-stacks", "all"],
             {"memory_watchdog_gib": "8", "memory_watchdog_dir": "/d", "memory_watchdog_history": "all"},
             ",memory_watchdog_gib=8,memory_watchdog_history=all"),
        ]
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            argv = base["argv"]
            at = argv.index("--sampling-backend") + 2
            for env, flags, items, suffix in cases:
                got = record(print_argv(recipe, env))
                with self.subTest(layout=layout, env=env):
                    self.assertEqual(got["argv"], argv[:at] + flags + argv[at:])
                    self.assertEqual(got["variant"], {**base["variant"], **items})
                    self.assertEqual(got["variant_id"], base["variant_id"] + suffix)
                    self.assertEqual(got["env"], base["env"])
            got = record(print_argv(recipe, {"RECIPE_NVTX": "on", "RECIPE_MEMORY_LOG": "on"}))
            self.assertEqual(got["argv"], argv[:at] + ["--enable-nvtx", "--memory-log"] + argv[at:], layout)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [
            ({"RECIPE_MEMORY_LOG": "1"}, "RECIPE_MEMORY_LOG=1: expected off or on"),
            ({"RECIPE_MEMORY_LOG_LARGEST_FREE": "10"}, "RECIPE_MEMORY_LOG_LARGEST_FREE=10: needs RECIPE_MEMORY_LOG=on"),
            ({"RECIPE_MEMORY_LOG": "on", "RECIPE_MEMORY_LOG_LARGEST_FREE": "-1"},
             "RECIPE_MEMORY_LOG_LARGEST_FREE=-1: expected 'default' or an integer >= 0"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8"}, "RECIPE_MEMORY_WATCHDOG_DIR=(unset): RECIPE_MEMORY_WATCHDOG_GIB needs"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "rel/dir"},
             "RECIPE_MEMORY_WATCHDOG_DIR=rel/dir: RECIPE_MEMORY_WATCHDOG_GIB needs an absolute directory"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "0", "RECIPE_MEMORY_WATCHDOG_DIR": "/d"},
             "RECIPE_MEMORY_WATCHDOG_GIB=0: expected off or GiB of free device memory > 0"),
            ({"RECIPE_MEMORY_WATCHDOG_DIR": "/d"}, "RECIPE_MEMORY_WATCHDOG_DIR=/d: needs RECIPE_MEMORY_WATCHDOG_GIB"),
            ({"RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S": "60"},
             "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S=60: needs RECIPE_MEMORY_WATCHDOG_GIB"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/d",
              "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S": "0"},
             "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S=0: expected 'default' (120) or seconds > 0"),
            ({"RECIPE_MEMORY_WATCHDOG_HISTORY": "off"}, "RECIPE_MEMORY_WATCHDOG_HISTORY=off: needs RECIPE_MEMORY_WATCHDOG_GIB"),
            ({"RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/d", "RECIPE_MEMORY_WATCHDOG_HISTORY": "cpp"},
             "RECIPE_MEMORY_WATCHDOG_HISTORY=cpp: expected default, python, all or off"),
        ]
        for env, says in cases:
            assert_refused(self, recipe, env, says)


class HostVariantTest(unittest.TestCase):
    """RECIPE_NUMA_AFFINITY, RECIPE_GC_YOUNG_INTERVAL and RECIPE_GC_GEN0_THRESHOLD (the port's own variants; no
    amd-tracking needed): each exports its TokenSpeed variable on every layout with the argv unchanged, named last in
    variant and variant_id; off or default adds nothing; other values are refused; the server never inherits one of
    the variables from the caller."""

    VARIANTS = (
        ({"RECIPE_NUMA_AFFINITY": "on"}, {"TOKENSPEED_ROCM_NUMA_AFFINITY": "1"}, {"numa_affinity": "on"}),
        ({"RECIPE_GC_YOUNG_INTERVAL": "1"}, {"TOKENSPEED_GC_YOUNG_INTERVAL": "1"}, {"gc_young_interval": "1"}),
        ({"RECIPE_GC_GEN0_THRESHOLD": "50000"}, {"TOKENSPEED_GC_GEN0_THRESHOLD": "50000"},
         {"gc_gen0_threshold": "50000"}),
        ({"RECIPE_NUMA_AFFINITY": "on", "RECIPE_GC_YOUNG_INTERVAL": "4", "RECIPE_GC_GEN0_THRESHOLD": "100000"},
         {"TOKENSPEED_ROCM_NUMA_AFFINITY": "1", "TOKENSPEED_GC_YOUNG_INTERVAL": "4",
          "TOKENSPEED_GC_GEN0_THRESHOLD": "100000"},
         {"numa_affinity": "on", "gc_young_interval": "4", "gc_gen0_threshold": "100000"}),
    )

    def test_each_variant_exports_its_variable_and_is_named_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            off = {"RECIPE_NUMA_AFFINITY": "off", "RECIPE_GC_YOUNG_INTERVAL": "off",
                   "RECIPE_GC_GEN0_THRESHOLD": "default"}
            self.assertEqual(record(print_argv(recipe, off)), base, layout)
            for env, exported, named in self.VARIANTS:
                got = record(print_argv(recipe, env))
                with self.subTest(layout=layout, env=env):
                    self.assertEqual(got["argv"], base["argv"])
                    self.assertEqual(got["env"], {**base["env"], **exported})
                    self.assertEqual(list(got["env"])[-len(exported):], list(exported))
                    self.assertEqual(got["variant"], {**base["variant"], **named})
                    self.assertEqual(got["variant_id"],
                                     base["variant_id"] + "".join(f",{k}={v}" for k, v in named.items()))

    def test_after_the_other_variants(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_NVTX": "on", "RECIPE_PREFIX_CACHING": "on"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_NUMA_AFFINITY": "on", "RECIPE_GC_YOUNG_INTERVAL": "1"}))
        self.assertEqual(got["argv"], base["argv"])
        self.assertEqual(got["variant_id"], base["variant_id"] + ",numa_affinity=on,gc_young_interval=1")
        self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_ROCM_NUMA_AFFINITY": "1",
                                      "TOKENSPEED_GC_YOUNG_INTERVAL": "1"})

    def test_the_server_inherits_none_of_the_variables(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub),
                   "TOKENSPEED_ROCM_NUMA_AFFINITY": "1", "TOKENSPEED_GC_YOUNG_INTERVAL": "7",
                   "TOKENSPEED_GC_GEN0_THRESHOLD": "9", "RECIPE_GC_YOUNG_INTERVAL": "2"}
            done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("TOKENSPEED_GC_YOUNG_INTERVAL=2\n", done.stdout)
            self.assertNotIn("TOKENSPEED_ROCM_NUMA_AFFINITY", done.stdout)
            self.assertNotIn("TOKENSPEED_GC_GEN0_THRESHOLD", done.stdout)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp2tp2.sh"
        cases = [
            ({"RECIPE_NUMA_AFFINITY": "1"}, "RECIPE_NUMA_AFFINITY=1: expected off or on"),
            ({"RECIPE_GC_YOUNG_INTERVAL": "0"}, "RECIPE_GC_YOUNG_INTERVAL=0: expected off or a positive integer"),
            ({"RECIPE_GC_YOUNG_INTERVAL": "on"}, "RECIPE_GC_YOUNG_INTERVAL=on: expected off or a positive integer"),
            ({"RECIPE_GC_GEN0_THRESHOLD": "-1"},
             "RECIPE_GC_GEN0_THRESHOLD=-1: expected 'default' or a positive integer"),
        ]
        for env, says in cases:
            assert_refused(self, recipe, env, says)


class SelectedWavesVariantTest(unittest.TestCase):
    """RECIPE_SELECTED_WAVES (the port's own variant; no amd-tracking needed): on exports
    TOKENSPEED_DSV41_SELECTED_WAVES=1 on every layout with the argv unchanged, named last in variant and variant_id
    (after the host variants); off adds nothing; other values are refused; the server never inherits the variable
    from the caller."""

    def test_on_exports_its_variable_and_is_named_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_SELECTED_WAVES": "off"})), base, layout)
            got = record(print_argv(recipe, {"RECIPE_SELECTED_WAVES": "on"}))
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], base["argv"])
                self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_SELECTED_WAVES": "1"})
                self.assertEqual(list(got["env"])[-1], "TOKENSPEED_DSV41_SELECTED_WAVES")
                self.assertEqual(got["variant"], {**base["variant"], "selected_waves": "on"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",selected_waves=on")

    def test_after_the_host_variants(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_MIXED_BATCH": "on", "RECIPE_NVTX": "on",
               "RECIPE_NUMA_AFFINITY": "on", "RECIPE_GC_YOUNG_INTERVAL": "1"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_SELECTED_WAVES": "on"}))
        self.assertEqual(got["argv"], base["argv"])
        self.assertTrue(base["variant_id"].endswith(",numa_affinity=on,gc_young_interval=1"), base["variant_id"])
        self.assertEqual(got["variant_id"], base["variant_id"] + ",selected_waves=on")
        self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_SELECTED_WAVES": "1"})
        self.assertEqual(list(got["env"])[-1], "TOKENSPEED_DSV41_SELECTED_WAVES")

    def test_the_server_inherits_the_variable_only_when_on(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            for value, exported in (("off", False), ("on", True), (None, False)):
                env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub),
                       "TOKENSPEED_DSV41_SELECTED_WAVES": "1"}
                if value is not None:
                    env["RECIPE_SELECTED_WAVES"] = value
                done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")], env=env,
                                      text=True, capture_output=True)
                with self.subTest(value=value):
                    self.assertEqual(done.returncode, 0, done.stderr)
                    self.assertEqual("TOKENSPEED_DSV41_SELECTED_WAVES=1\n" in done.stdout, exported)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        for layout in ("dp2tp2", "dp8ep8-petit"):
            for value in ("1", "eight", "ON"):
                assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", {"RECIPE_SELECTED_WAVES": value},
                               f"RECIPE_SELECTED_WAVES={value}: expected off or on")


class IndexBalancedVariantTest(unittest.TestCase):
    """RECIPE_INDEX_BALANCED_SELECT and RECIPE_INDEX_BALANCED_SCORE (the port's own variants; no amd-tracking
    needed): on exports TOKENSPEED_DSV41_INDEX_BALANCED_SELECT=1 / TOKENSPEED_DSV41_INDEX_BALANCED_SCORE=1 on every
    layout with the argv unchanged, named last in variant and variant_id (after selected_waves, select before
    score); off adds nothing; other values are refused; the server never inherits a variable from the caller."""

    SWITCHES = (("RECIPE_INDEX_BALANCED_SELECT", "TOKENSPEED_DSV41_INDEX_BALANCED_SELECT", "index_balanced_select"),
                ("RECIPE_INDEX_BALANCED_SCORE", "TOKENSPEED_DSV41_INDEX_BALANCED_SCORE", "index_balanced_score"))

    def test_each_on_exports_its_variable_and_is_named_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            for knob, variable, name in self.SWITCHES:
                self.assertEqual(record(print_argv(recipe, {knob: "off"})), base, layout)
                got = record(print_argv(recipe, {knob: "on"}))
                with self.subTest(layout=layout, knob=knob):
                    self.assertEqual(got["argv"], base["argv"])
                    self.assertEqual(got["env"], {**base["env"], variable: "1"})
                    self.assertEqual(list(got["env"])[-1], variable)
                    self.assertEqual(got["variant"], {**base["variant"], name: "on"})
                    self.assertEqual(got["variant_id"], base["variant_id"] + f",{name}=on")

    def test_both_after_selected_waves_select_first(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_MIXED_BATCH": "on",
               "RECIPE_NUMA_AFFINITY": "on", "RECIPE_SELECTED_WAVES": "on"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_INDEX_BALANCED_SCORE": "on",
                                         "RECIPE_INDEX_BALANCED_SELECT": "on"}))
        self.assertEqual(got["argv"], base["argv"])
        self.assertTrue(base["variant_id"].endswith(",numa_affinity=on,selected_waves=on"), base["variant_id"])
        self.assertEqual(got["variant_id"],
                         base["variant_id"] + ",index_balanced_select=on,index_balanced_score=on")
        self.assertEqual(list(got["env"])[-2:], ["TOKENSPEED_DSV41_INDEX_BALANCED_SELECT",
                                                 "TOKENSPEED_DSV41_INDEX_BALANCED_SCORE"])

    def test_the_server_inherits_a_variable_only_when_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            for knob, variable, _ in self.SWITCHES:
                for value, exported in (("off", False), ("on", True), (None, False)):
                    env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub),
                           variable: "1"}
                    if value is not None:
                        env[knob] = value
                    done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")], env=env,
                                          text=True, capture_output=True)
                    with self.subTest(knob=knob, value=value):
                        self.assertEqual(done.returncode, 0, done.stderr)
                        self.assertEqual(f"{variable}=1\n" in done.stdout, exported)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        for layout in ("dp2tp2", "dp8ep8-petit"):
            for knob, _, _ in self.SWITCHES:
                for value in ("1", "balanced", "ON"):
                    assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", {knob: value},
                                   f"{knob}={value}: expected off or on")


class KvE4m3VariantTest(unittest.TestCase):
    """RECIPE_KV_E4M3 (the port's own variant; no amd-tracking needed): on exports TOKENSPEED_DSV41_KV_E4M3=1 and v41
    TOKENSPEED_DSV41_KV_E4M3=0 on every layout with the argv unchanged, named in variant and variant_id after the
    indexer balance variants; off adds nothing; other values are refused, and so is off with the variable in the
    caller's environment (it sizes the KV pool, which the KV-capacity table keys on recipe_env); the server receives
    it only when on or v41."""

    def test_on_exports_its_variable_and_is_named_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_KV_E4M3": "off"})), base, layout)
            got = record(print_argv(recipe, {"RECIPE_KV_E4M3": "on"}))
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], base["argv"])
                self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_KV_E4M3": "1"})
                self.assertEqual(list(got["env"])[-1], "TOKENSPEED_DSV41_KV_E4M3")
                self.assertEqual(got["variant"], {**base["variant"], "kv_e4m3": "on"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",kv_e4m3=on")

    def test_v41_exports_zero_and_is_named_last(self) -> None:
        """RECIPE_KV_E4M3=v41: only TOKENSPEED_DSV41_KV_E4M3=0 added to the environment, argv unchanged, named
        kv_e4m3=v41 where on is named; with the final configuration's other variants, in the same place."""
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            got = record(print_argv(recipe, {"RECIPE_KV_E4M3": "v41"}))
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], base["argv"])
                self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_KV_E4M3": "0"})
                self.assertEqual(list(got["env"])[-1], "TOKENSPEED_DSV41_KV_E4M3")
                self.assertEqual(got["variant"], {**base["variant"], "kv_e4m3": "v41"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",kv_e4m3=v41")
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_MIXED_BATCH": "on", "RECIPE_SELECTED_WAVES": "on", "RECIPE_GPU_MEMORY_UTILIZATION": "0.9"}
        base, on = record(print_argv(recipe, env)), record(print_argv(recipe, {**env, "RECIPE_KV_E4M3": "on"}))
        got = record(print_argv(recipe, {**env, "RECIPE_KV_E4M3": "v41"}))
        self.assertEqual(got["argv"], base["argv"])
        self.assertEqual(got["variant_id"], on["variant_id"].replace("kv_e4m3=on", "kv_e4m3=v41"))
        self.assertEqual(list(got["env"]), list(on["env"]))

    def test_after_the_indexer_balance_and_before_the_memory_variants(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_MIXED_BATCH": "on", "RECIPE_SELECTED_WAVES": "on", "RECIPE_INDEX_BALANCED_SCORE": "on",
               "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_KV_E4M3": "on"}))
        self.assertEqual(got["argv"], base["argv"])
        self.assertTrue(base["variant_id"].endswith(",index_balanced_score=on,gpu_memory_utilization=0.85"),
                        base["variant_id"])
        self.assertEqual(got["variant_id"], base["variant_id"].replace(
            ",index_balanced_score=on,", ",index_balanced_score=on,kv_e4m3=on,"))
        self.assertEqual(list(got["env"])[-2:], ["TOKENSPEED_DSV41_INDEX_BALANCED_SCORE", "TOKENSPEED_DSV41_KV_E4M3"])

    def test_the_server_receives_the_variable_only_when_on(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\n')
            stub.chmod(0o755)
            for value, caller, rc, exported in (("on", None, 0, True), ("on", "1", 0, True), ("off", None, 0, False),
                                                (None, None, 0, False), ("off", "1", 2, False), (None, "0", 2, False),
                                                ("v41", None, 0, False), ("v41", "1", 0, False)):
                env = {"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7", "TS_BIN": str(stub)}
                if caller is not None:
                    env["TOKENSPEED_DSV41_KV_E4M3"] = caller
                if value is not None:
                    env["RECIPE_KV_E4M3"] = value
                done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")], env=env,
                                      text=True, capture_output=True)
                with self.subTest(value=value, caller=caller):
                    self.assertEqual(done.returncode, rc, done.stderr)
                    self.assertEqual("TOKENSPEED_DSV41_KV_E4M3=1\n" in done.stdout, exported)
                    self.assertEqual("TOKENSPEED_DSV41_KV_E4M3=0\n" in done.stdout, value == "v41")
                    if rc:
                        self.assertIn(f"set RECIPE_KV_E4M3={'on' if caller == '1' else 'v41'} instead", done.stderr)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        for layout in ("dp2tp2", "dp8ep8-petit"):
            for value in ("1", "e4m3", "ON", "V41", "0"):
                assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", {"RECIPE_KV_E4M3": value},
                               f"RECIPE_KV_E4M3={value}: expected off, on or v41")
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", {"TOKENSPEED_DSV41_KV_E4M3": "1"},
                           "TOKENSPEED_DSV41_KV_E4M3=1 is set in the caller's environment")


class MemoryVariantTest(unittest.TestCase):
    """RECIPE_GPU_MEMORY_UTILIZATION (the port's own variant; no amd-tracking needed): a fraction replaces the
    baseline's --gpu-memory-utilization 0.9 on every layout, named last in variant and variant_id (after the indexer
    balance variants); unset or default changes nothing; a value that is not a decimal in (0, 1) is refused."""

    def test_a_fraction_replaces_the_baseline_value_and_is_named_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_GPU_MEMORY_UTILIZATION": "default"})), base, layout)
            at = base["argv"].index("--gpu-memory-utilization")
            self.assertEqual(base["argv"][at + 1], "0.9")
            got = record(print_argv(recipe, {"RECIPE_GPU_MEMORY_UTILIZATION": "0.85"}))
            with self.subTest(layout=layout):
                self.assertEqual(got["argv"], base["argv"][:at + 1] + ["0.85"] + base["argv"][at + 2:])
                self.assertEqual(got["env"], base["env"])
                self.assertEqual(got["variant"], {**base["variant"], "gpu_memory_utilization": "0.85"})
                self.assertEqual(got["variant_id"], base["variant_id"] + ",gpu_memory_utilization=0.85")

    def test_after_the_indexer_balance_variants(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_PREFILL_CHUNK": "32512", "RECIPE_PETIT_SUB_BATCH": "2560", "RECIPE_SELECTED_WAVES": "on",
               "RECIPE_INDEX_BALANCED_SCORE": "on"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"}))
        self.assertTrue(base["variant_id"].endswith(",selected_waves=on,index_balanced_score=on"), base["variant_id"])
        self.assertEqual(got["variant_id"], base["variant_id"] + ",gpu_memory_utilization=0.85")
        self.assertEqual(got["env"], base["env"])

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        for layout in ("dp2tp2", "dp8ep8-petit"):
            for value in ("1", "1.0", "0", "0.0", "0.80", ".85", "85", "0.9x"):
                assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh",
                               {"RECIPE_GPU_MEMORY_UTILIZATION": value},
                               f"RECIPE_GPU_MEMORY_UTILIZATION={value}: expected 'default' or a decimal in (0, 1)")


class AllocatorReserveVariantTest(unittest.TestCase):
    """RECIPE_TORCH_MEMORY_RESERVE_GIB, RECIPE_HSA_NO_SCRATCH_RECLAIM and RECIPE_PYTORCH_ALLOC_CONF (the port's own
    device-memory variants; no amd-tracking needed): the reserve adds --torch-memory-reserve-gib G after
    --gpu-memory-utilization's value, the other two export HSA_NO_SCRATCH_RECLAIM and PYTORCH_HIP_ALLOC_CONF with the
    argv unchanged, each named last in variant and variant_id after gpu_memory_utilization; unset, off or default they
    change nothing; bad values are refused; the server inherits neither variable from the caller, nor
    PYTORCH_CUDA_ALLOC_CONF when RECIPE_PYTORCH_ALLOC_CONF is set."""

    OFF = {"RECIPE_TORCH_MEMORY_RESERVE_GIB": "off", "RECIPE_HSA_NO_SCRATCH_RECLAIM": "default",
           "RECIPE_PYTORCH_ALLOC_CONF": "default"}

    def test_the_reserve_adds_its_flag_after_the_memory_fraction(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            self.assertEqual(record(print_argv(recipe, self.OFF)), base, layout)
            at = base["argv"].index("--gpu-memory-utilization") + 2
            for gib in ("1", "2.5"):
                got = record(print_argv(recipe, {"RECIPE_TORCH_MEMORY_RESERVE_GIB": gib}))
                with self.subTest(layout=layout, gib=gib):
                    self.assertEqual(got["argv"],
                                     base["argv"][:at] + ["--torch-memory-reserve-gib", gib] + base["argv"][at:])
                    self.assertEqual(got["env"], base["env"])
                    self.assertEqual(got["variant"], {**base["variant"], "torch_memory_reserve_gib": gib})
                    self.assertEqual(got["variant_id"], base["variant_id"] + f",torch_memory_reserve_gib={gib}")

    def test_the_runtime_variables_are_exported_and_named(self) -> None:
        cases = (
            ({"RECIPE_HSA_NO_SCRATCH_RECLAIM": "1"}, {"HSA_NO_SCRATCH_RECLAIM": "1"}, {"hsa_no_scratch_reclaim": "1"}),
            ({"RECIPE_HSA_NO_SCRATCH_RECLAIM": "0"}, {"HSA_NO_SCRATCH_RECLAIM": "0"}, {"hsa_no_scratch_reclaim": "0"}),
            ({"RECIPE_PYTORCH_ALLOC_CONF": "expandable_segments:True"},
             {"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"},
             {"pytorch_alloc_conf": "expandable_segments:True"}),
            ({"RECIPE_PYTORCH_ALLOC_CONF": "expandable_segments:True,garbage_collection_threshold:0.8"},
             {"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True,garbage_collection_threshold:0.8"},
             {"pytorch_alloc_conf": "expandable_segments:True+garbage_collection_threshold:0.8"}),
        )
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {}))
            for env, exported, named in cases:
                got = record(print_argv(recipe, env))
                with self.subTest(layout=layout, env=env):
                    self.assertEqual(got["argv"], base["argv"])
                    self.assertEqual(got["env"], {**base["env"], **exported})
                    self.assertEqual(got["variant"], {**base["variant"], **named})
                    self.assertEqual(got["variant_id"],
                                     base["variant_id"] + "".join(f",{k}={v}" for k, v in named.items()))

    def test_all_after_the_memory_fraction_in_order(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_SELECTED_WAVES": "on", "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_TORCH_MEMORY_RESERVE_GIB": "2",
                                         "RECIPE_HSA_NO_SCRATCH_RECLAIM": "1",
                                         "RECIPE_PYTORCH_ALLOC_CONF": "expandable_segments:True"}))
        self.assertTrue(base["variant_id"].endswith(",selected_waves=on,gpu_memory_utilization=0.85"),
                        base["variant_id"])
        self.assertEqual(got["variant_id"], base["variant_id"] + ",torch_memory_reserve_gib=2"
                         ",hsa_no_scratch_reclaim=1,pytorch_alloc_conf=expandable_segments:True")
        self.assertEqual(list(got["env"])[-2:], ["HSA_NO_SCRATCH_RECLAIM", "PYTORCH_HIP_ALLOC_CONF"])
        at = got["argv"].index("--gpu-memory-utilization")
        self.assertEqual(got["argv"][at:at + 4], ["--gpu-memory-utilization", "0.85", "--torch-memory-reserve-gib", "2"])

    def _start(self, env: dict[str, str]) -> str:
        with tempfile.TemporaryDirectory() as name:
            stub = Path(name) / "ts"
            stub.write_text('#!/bin/sh\nenv | LC_ALL=C sort\necho "argv $*"\n')
            stub.chmod(0o755)
            done = subprocess.run(["bash", str(PORT / "tokenspeed-dspark5-dp8ep8-petit.sh")],
                                  env={"PATH": "/usr/bin:/bin", **HOST, "GPU_IDS": "0,1,2,3,4,5,6,7",
                                       "TS_BIN": str(stub), **env}, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout

    def test_the_server_inherits_none_of_the_variables(self) -> None:
        caller = {"HSA_NO_SCRATCH_RECLAIM": "1", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
                  "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}
        out = self._start(caller)
        self.assertNotIn("HSA_NO_SCRATCH_RECLAIM", out)
        self.assertNotIn("PYTORCH_HIP_ALLOC_CONF", out)
        # untouched unless RECIPE_PYTORCH_ALLOC_CONF is set
        self.assertIn("PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512\n", out)
        self.assertNotIn("--torch-memory-reserve-gib", out)
        out = self._start({**caller, "RECIPE_HSA_NO_SCRATCH_RECLAIM": "0", "RECIPE_TORCH_MEMORY_RESERVE_GIB": "1.5",
                           "RECIPE_PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.8"})
        self.assertIn("HSA_NO_SCRATCH_RECLAIM=0\n", out)
        self.assertIn("PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8\n", out)
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", out)
        self.assertIn(" --torch-memory-reserve-gib 1.5 ", out)

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp2tp2.sh"
        for value in ("0", "0.0", "-1", "on", "1G", ".5"):
            assert_refused(self, recipe, {"RECIPE_TORCH_MEMORY_RESERVE_GIB": value},
                           f"RECIPE_TORCH_MEMORY_RESERVE_GIB={value}: expected off or GiB")
        for value in ("2", "on", "true", "off"):
            assert_refused(self, recipe, {"RECIPE_HSA_NO_SCRATCH_RECLAIM": value},
                           f"RECIPE_HSA_NO_SCRATCH_RECLAIM={value}: expected default, 0 or 1")
        for value in ("expandable_segments", "expandable_segments:True,", "Expandable:True", "a:b c",
                      "roundup_power2_divisions:[256:1]", "off"):
            assert_refused(self, recipe, {"RECIPE_PYTORCH_ALLOC_CONF": value},
                           f"RECIPE_PYTORCH_ALLOC_CONF={value}: expected default or OPT:VAL")


class PetitSubBatchVariantTest(unittest.TestCase):
    """RECIPE_PETIT_SUB_BATCH (the port's own variant; no amd-tracking needed): off changes nothing and keeps the
    layout's chunk bound; set on a Gluon Petit layout, --gluon-petit-sub-batch-tokens N follows --all2all-backend's
    value, the chunk may exceed the layout's bound, which bounds N instead, and the item is named last in variant and
    variant_id; every other value and layout is refused."""

    def test_off_adds_nothing_and_n_admits_a_chunk_above_the_bound(self) -> None:
        for layout, bound in (("dp4ep4-petit", 4096), ("dp8ep8-petit", 2624)):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            base = record(print_argv(recipe, {"RECIPE_PREFILL_CHUNK": "2560"}))
            self.assertEqual(record(print_argv(recipe, {"RECIPE_PREFILL_CHUNK": "2560",
                                                        "RECIPE_PETIT_SUB_BATCH": "off"})), base, layout)
            for chunk, sub in (("2560", "2560"), ("4096", "2560"), ("8192", "2560"), ("16384", str(bound))):
                with self.subTest(layout=layout, chunk=chunk, sub=sub):
                    got = record(print_argv(recipe, {"RECIPE_PREFILL_CHUNK": chunk, "RECIPE_PETIT_SUB_BATCH": sub}))
                    plain = [chunk if base["argv"][i - 1] in ("--chunked-prefill-size", "--max-prefill-tokens")
                             else value for i, value in enumerate(base["argv"])]
                    at = plain.index("--all2all-backend") + 2
                    self.assertEqual(got["argv"], plain[:at] + ["--gluon-petit-sub-batch-tokens", sub] + plain[at:])
                    self.assertEqual(got["variant"], {**base["variant"], "prefill_chunk": int(chunk),
                                                      "petit_sub_batch": sub})
                    self.assertEqual(got["variant_id"], base["variant_id"].replace(",chunk=2560", f",chunk={chunk}")
                                     + f",petit_sub_batch={sub}")
                    self.assertEqual(got["env"], base["env"])

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [
            (petit, {"RECIPE_PREFILL_CHUNK": "8192"}, "prefill chunk 8192 > 2624"),
            (petit, {"RECIPE_PREFILL_CHUNK": "8192", "RECIPE_PETIT_SUB_BATCH": "2625"},
             "RECIPE_PETIT_SUB_BATCH=2625 > 2624: Gluon Petit admits at most 2624"),
            (petit, {"RECIPE_PETIT_SUB_BATCH": "on"}, "RECIPE_PETIT_SUB_BATCH=on: expected off or a positive integer"),
            (petit, {"RECIPE_PETIT_SUB_BATCH": "0"}, "RECIPE_PETIT_SUB_BATCH=0: expected off or a positive integer"),
            (petit, {"RECIPE_PETIT_SUB_BATCH": "2560", "RECIPE_PREFILL_GRAPH": "on",
                     "RECIPE_LANGUAGE_MODEL_ONLY": "on"}, "requires --disable-prefill-graph"),
            (PORT / "tokenspeed-dspark5-dp2tp2.sh", {"RECIPE_PETIT_SUB_BATCH": "2560"},
             "only under --moe-backend gluon_petit; this recipe uses auto"),
            (PORT / "tokenspeed-dspark5-tp2ep1.sh", {"RECIPE_PETIT_SUB_BATCH": "2560"},
             "only under --moe-backend gluon_petit"),
        ]
        for recipe, env, says in cases:
            assert_refused(self, recipe, env, says)



class PetitChunkBoundVariantTest(unittest.TestCase):
    """RECIPE_PETIT_CHUNK_BOUND (the port's own variant; no amd-tracking needed): unset or layout changes no byte of
    any layout's record; N replaces a Gluon Petit layout's chunk bound (2624 at EP8, 4096 at EP4), so a chunk up to N
    passes with the argv, env, variant and variant_id of that chunk and no item of its own, a chunk above N is refused
    with N as the reason, N also bounds RECIPE_PETIT_SUB_BATCH, and a value that is not a positive integer or a layout
    without a Petit bound is refused."""

    def test_unset_or_layout_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, {"RECIPE_PREFILL_CHUNK": "2048"}, {"RECIPE_PREFILL_CHUNK": "8192",
                                                                "RECIPE_PETIT_SUB_BATCH": "2048"}):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_PETIT_CHUNK_BOUND": "layout"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_n_replaces_the_layout_bound(self) -> None:
        for layout, bound, chunk in (("dp8ep8-petit", 2624, "32768"), ("dp4ep4-petit", 4096, "8192")):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            assert_refused(self, recipe, {"RECIPE_PREFILL_CHUNK": chunk}, f"prefill chunk {chunk} > {bound}")
            base = record(print_argv(recipe, {"RECIPE_PREFILL_CHUNK": "2560"}))
            got = record(print_argv(recipe, {"RECIPE_PREFILL_CHUNK": chunk, "RECIPE_PETIT_CHUNK_BOUND": chunk}))
            plain = [chunk if base["argv"][i - 1] in ("--chunked-prefill-size", "--max-prefill-tokens") else value
                     for i, value in enumerate(base["argv"])]
            with self.subTest(layout=layout):
                self.assertEqual(sum(a != b for a, b in zip(base["argv"], got["argv"])), 2)
                self.assertEqual(got["argv"], plain)
                self.assertEqual(got["env"], base["env"])
                self.assertEqual(got["variant"], {**base["variant"], "prefill_chunk": int(chunk)})
                self.assertEqual(got["variant_id"], base["variant_id"].replace(",chunk=2560", f",chunk={chunk}"))

    def test_n_bounds_the_sub_batch(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_SUB_BATCH": "4096"}
        assert_refused(self, recipe, env, "RECIPE_PETIT_SUB_BATCH=4096 > 2624")
        got = record(print_argv(recipe, {**env, "RECIPE_PETIT_CHUNK_BOUND": "32768"}))
        self.assertEqual(got, record(print_argv(recipe, {**env, "RECIPE_PETIT_CHUNK_BOUND": "4096"})))
        at = got["argv"].index("--gluon-petit-sub-batch-tokens")
        self.assertEqual(got["argv"][at + 1], "4096")
        self.assertTrue(got["variant_id"].endswith(",chunk=32768,petit_sub_batch=4096"), got["variant_id"])
        assert_refused(self, recipe, {**env, "RECIPE_PETIT_CHUNK_BOUND": "4095"},
                       "RECIPE_PETIT_SUB_BATCH=4096 > 4095: RECIPE_PETIT_CHUNK_BOUND=4095")

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [
            (petit, {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "9184"},
             "prefill chunk 32768 > 9184: RECIPE_PETIT_CHUNK_BOUND=9184: the Gluon Petit capacity"),
            (petit, {"RECIPE_PETIT_CHUNK_BOUND": "512"}, "prefill chunk 1024 > 512: RECIPE_PETIT_CHUNK_BOUND=512"),
        ]
        for value in ("big", "0", "-1", "32k", "default", ""):
            if value:
                cases.append((petit, {"RECIPE_PETIT_CHUNK_BOUND": value},
                              f"RECIPE_PETIT_CHUNK_BOUND={value}: expected layout or a positive integer"))
        for recipe, layout in (("dp2tp2", "dp2tp2"), ("tp2ep1", "tp2")):
            cases.append((PORT / f"tokenspeed-dspark5-{recipe}.sh", {"RECIPE_PETIT_CHUNK_BOUND": "32768"},
                          f"RECIPE_PETIT_CHUNK_BOUND=32768: layout {layout} has no Petit chunk bound to replace"))
        for recipe, env, says in cases:
            assert_refused(self, recipe, env, says)


class LongPrefillThresholdVariantTest(unittest.TestCase):
    """RECIPE_LONG_PREFILL_TOKEN_THRESHOLD (the port's own scheduler variant; no amd-tracking needed): unset or default
    changes no byte of any layout's record; N adds --long-prefill-token-threshold N after every other scheduler flag
    and long_prefill_threshold=N after every other scheduler item of variant and variant_id, nothing else; N up to the
    step budget (the resolved RECIPE_PREFILL_CHUNK) passes, above it, 0 and a non-integer are refused."""

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, {"RECIPE_PREFILL_CHUNK": "1024", "RECIPE_MIXED_BATCH": "on"}):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "default"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_n_adds_its_flag_and_item_after_the_other_scheduler_variants(self) -> None:
        sched = {"RECIPE_MIXED_BATCH": "on", "RECIPE_DECODE_LOG_INTERVAL": "1"}
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env, n in (({"RECIPE_PREFILL_CHUNK": "1024"}, "512"), ({"RECIPE_PREFILL_CHUNK": "1024", **sched}, "1024")):
                with self.subTest(layout=layout, env=env, n=n):
                    base = record(print_argv(recipe, env))
                    got = record(print_argv(recipe, {**env, "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": n}))
                    at = base["argv"].index("--chunked-prefill-size") + 2
                    while at < len(base["argv"]) and base["argv"][at] in (
                            "--enable-mixed-batch", "--decode-log-interval", "1"):
                        at += 1
                    self.assertEqual(got["argv"], base["argv"][:at] + ["--long-prefill-token-threshold", n]
                                     + base["argv"][at:])
                    self.assertEqual(got["env"], base["env"])
                    self.assertEqual(got["variant"], {**base["variant"], "long_prefill_threshold": n})
                    items = base["variant_id"].split(",")
                    last = max((i for i, item in enumerate(items) if item.startswith(
                        ("mixed_batch=", "decode_log_interval=", "chunk="))), default=len(items) - 1)
                    self.assertEqual(got["variant_id"], ",".join(items[:last + 1] + [f"long_prefill_threshold={n}"]
                                                                 + items[last + 1:]))

    def test_the_reference_hour_at_8192_differs_in_the_flag_and_item_only(self) -> None:
        recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        env = {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768", "RECIPE_MIXED_BATCH": "on",
               "RECIPE_PREFILL_ATTEMPT_INTERVAL": "14", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "14",
               "RECIPE_PREFILL_SINGLE_ROUND": "on", "RECIPE_DECODE_LOG_INTERVAL": "1", "RECIPE_MEMORY_LOG": "on"}
        base = record(print_argv(recipe, env))
        got = record(print_argv(recipe, {**env, "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192"}))
        at = base["argv"].index("--decode-log-interval") + 2
        self.assertEqual(got["argv"], base["argv"][:at] + ["--long-prefill-token-threshold", "8192"] + base["argv"][at:])
        self.assertEqual(got["variant_id"], base["variant_id"].replace(
            ",decode_log_interval=1", ",decode_log_interval=1,long_prefill_threshold=8192"))
        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)}, {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [({"RECIPE_PREFILL_CHUNK": "1024", "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "1025"},
                  "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=1025 > the step budget 1024 (RECIPE_PREFILL_CHUNK)"),
                 ({"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192"},
                  "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=8192 > the step budget 1024")]
        for value in ("0", "00"):
            cases.append(({"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": value},
                          f"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD={value}: 0 is the server's off"))
        for value in ("-1", "8k", "8192.0", "08192", "on"):
            cases.append(({"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": value},
                          f"RECIPE_LONG_PREFILL_TOKEN_THRESHOLD={value}: expected 'default' or a positive integer"))
        for env, says in cases:
            assert_refused(self, petit, env, says)


class PrefillChunkBalanceVariantTest(unittest.TestCase):
    """RECIPE_PREFILL_CHUNK_BALANCE (the port's own scheduler variant, candidate S1's switch; no amd-tracking needed):
    unset or default changes no byte of any layout's record, with the prefill gate or without; ALPHA or ALPHA:KEEP
    with the gate adds exactly --prefill-chunk-balance VALUE right after the gate's flags (after
    --prefill-single-round when that is on) and prefill_chunk_balance=VALUE right after the gate's items, nothing
    else; without the gate, with a --disaggregation-mode other than null, and a bad value are refused."""

    GATE = {"RECIPE_PREFILL_ATTEMPT_INTERVAL": "14", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "14"}
    DP = ("dp2tp2", "dp4ep4-petit", "dp8ep8-petit")

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            envs = [{}, {"RECIPE_MIXED_BATCH": "on"}]
            if layout in self.DP:
                envs += [self.GATE, {**self.GATE, "RECIPE_PREFILL_SINGLE_ROUND": "on"}]
            for env in envs:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_PREFILL_CHUNK_BALANCE": "default"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_a_value_adds_its_flag_and_item_after_the_gate(self) -> None:
        for layout in self.DP:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for single in ("off", "on"):
                env = {**self.GATE, "RECIPE_PREFILL_SINGLE_ROUND": single, "RECIPE_MIXED_BATCH": "on",
                       "RECIPE_SHORT_PREFILL_FIRST": "on", "RECIPE_DECODE_LOG_INTERVAL": "1"}
                base = record(print_argv(recipe, env))
                after = ["--prefill-single-round"] if single == "on" else ["--prefill-any-attempt-interval", "14"]
                item_after = ("prefill_single_round=on" if single == "on" else "prefill_any_attempt_interval=14")
                at = next(i for i in range(len(base["argv"]))
                          if base["argv"][i:i + len(after)] == after) + len(after)
                for value in ("1.5", "2", "1.25:3", "4:0"):
                    with self.subTest(layout=layout, single=single, value=value):
                        got = record(print_argv(recipe, {**env, "RECIPE_PREFILL_CHUNK_BALANCE": value}))
                        self.assertEqual(got["argv"], base["argv"][:at] + ["--prefill-chunk-balance", value]
                                         + base["argv"][at:])
                        self.assertEqual(got["argv"][at + 2], "--enable-short-prefill-first")
                        self.assertEqual(got["env"], base["env"])
                        self.assertEqual(got["variant"], {**base["variant"], "prefill_chunk_balance": value})
                        self.assertEqual(got["variant_id"], base["variant_id"].replace(
                            item_after, f"{item_after},prefill_chunk_balance={value}"))
                        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                         {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = []
        for value in ("1", "1.0", "0.5", "1.", ".5", "2:", ":3", "2:-1", "2:1.5", "2:3:4", "on", "-2", "1e2"):
            cases.append(({**self.GATE, "RECIPE_PREFILL_CHUNK_BALANCE": value},
                          f"RECIPE_PREFILL_CHUNK_BALANCE={value}: expected 'default', ALPHA or ALPHA:KEEP"))
        for env in ({}, {"RECIPE_PREFILL_SINGLE_ROUND": "off"}):
            cases.append(({**env, "RECIPE_PREFILL_CHUNK_BALANCE": "1.5"},
                          "RECIPE_PREFILL_CHUNK_BALANCE=1.5: needs the prefill gate"))
        for env, says in cases:
            assert_refused(self, petit, env, says)
        # no attention DP: the gate itself is refused, so the balance is too
        assert_refused(self, PORT / "tokenspeed-dspark5-tp2ep1.sh",
                       {**self.GATE, "RECIPE_PREFILL_CHUNK_BALANCE": "1.5"}, "set the attention-DP prefill gate")

    def test_disaggregation_is_refused(self) -> None:
        """No layout here sets --disaggregation-mode: a layout recipe of this test's own (dp8ep8-petit's with the mode
        set) shows the refusal, and that null passes."""
        layout = (PORT / "tokenspeed-dspark5-dp8ep8-petit.sh").read_text()
        source = 'source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"'
        self.assertIn(source, layout)
        with tempfile.TemporaryDirectory() as tmp:
            for mode, says in (("prefill", "--disaggregation-mode prefill: the server refuses --prefill-chunk-balance "
                                "with disaggregation"), ("null", None)):
                recipe = Path(tmp) / f"tokenspeed-dspark5-disagg-{mode}.sh"
                recipe.write_text(layout.replace(source, f'source "{PORT}/tokenspeed-dspark5-common.sh"').replace(
                    "RECIPE_LAYOUT_PREFILL_CHUNK=1024",
                    f"recipe_insert_after --ep-size --disaggregation-mode {mode}\nRECIPE_LAYOUT_PREFILL_CHUNK=1024"))
                env = {**self.GATE, "RECIPE_PREFILL_CHUNK_BALANCE": "1.5"}
                if says:
                    assert_refused(self, recipe, env, says)
                    self.assertEqual(print_argv(recipe, self.GATE).returncode, 0)
                else:
                    got = record(print_argv(recipe, env))
                    self.assertIn("--prefill-chunk-balance", got["argv"])
                    self.assertEqual(got["argv"][got["argv"].index("--disaggregation-mode") + 1], "null")


class PrefillHoldVariantTest(unittest.TestCase):
    """RECIPE_PREFILL_HOLD_MS (the port's own scheduler variant, candidate S5's switch, TokenSpeed 6806fcab's
    --prefill-hold-ms; no amd-tracking needed): unset or default changes no byte of any layout's record; MS or MS@FLOOR
    with the prefill gate adds exactly --prefill-hold-ms VALUE right after the gate's flags and --prefill-chunk-balance
    and prefill_hold_ms=VALUE right after the gate's and the balance's items, nothing else; without the gate, without
    attention DP, with a --disaggregation-mode other than null, and a bad value are refused."""

    GATE = {"RECIPE_PREFILL_ATTEMPT_INTERVAL": "16", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "16"}
    DP = ("dp2tp2", "dp4ep4-petit", "dp8ep8-petit")

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            envs = [{}, {"RECIPE_MIXED_BATCH": "on"}]
            if layout in self.DP:
                envs += [self.GATE, {**self.GATE, "RECIPE_PREFILL_CHUNK_BALANCE": "1.3"}]
            for env in envs:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_PREFILL_HOLD_MS": "default"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_a_value_adds_its_flag_and_item_after_the_gate(self) -> None:
        tail = {"RECIPE_MIXED_BATCH": "on", "RECIPE_SHORT_PREFILL_FIRST": "on", "RECIPE_DECODE_LOG_INTERVAL": "1"}
        for layout in self.DP:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for gate in ("gate", "balance"):
                env = {**tail, **self.GATE, **({"RECIPE_PREFILL_CHUNK_BALANCE": "1.3"} if gate == "balance" else {})}
                base = record(print_argv(recipe, env))
                after = (["--prefill-chunk-balance", "1.3"] if gate == "balance"
                         else ["--prefill-any-attempt-interval", "16"])
                at = next(i for i in range(len(base["argv"]))
                          if base["argv"][i:i + len(after)] == after) + len(after)
                item_after = "prefill_chunk_balance=1.3" if gate == "balance" else "prefill_any_attempt_interval=16"
                for value in ("1013.93", "1000@1", "1200@8", "0.5@2", "0", "0@3"):
                    with self.subTest(layout=layout, gate=gate, value=value):
                        got = record(print_argv(recipe, {**env, "RECIPE_PREFILL_HOLD_MS": value}))
                        self.assertEqual(got["argv"], base["argv"][:at] + ["--prefill-hold-ms", value]
                                         + base["argv"][at:])
                        self.assertEqual(got["argv"][at + 2], "--enable-short-prefill-first")
                        self.assertEqual(got["env"], base["env"])
                        self.assertEqual(got["variant"], {**base["variant"], "prefill_hold_ms": value})
                        self.assertEqual(got["variant_id"], base["variant_id"].replace(
                            item_after, f"{item_after},prefill_hold_ms={value}"))
                        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                         {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = []
        for value in ("1000@0", "0@0", ".5", "1000.", "@1", "1000@", "1000@1.5", "1000@-1", "-5", "1000@1@2", "1e3",
                      "on", "match"):
            cases.append(({**self.GATE, "RECIPE_PREFILL_HOLD_MS": value},
                          f"RECIPE_PREFILL_HOLD_MS={value}: expected 'default', MS or MS@FLOOR"))
        for env in ({}, {"RECIPE_PREFILL_SINGLE_ROUND": "off"}, {"RECIPE_PREFILL_CHUNK_BALANCE": "default"}):
            cases.append(({**env, "RECIPE_PREFILL_HOLD_MS": "1000@1"},
                          "RECIPE_PREFILL_HOLD_MS=1000@1: needs the prefill gate"))
        for env, says in cases:
            assert_refused(self, petit, env, says)
        for env in ({}, self.GATE):
            # no attention DP: refused with the gate's variables set (before the gate's own refusal) and without them
            assert_refused(self, PORT / "tokenspeed-dspark5-tp2ep1.sh", {**env, "RECIPE_PREFILL_HOLD_MS": "1000"},
                           "RECIPE_PREFILL_HOLD_MS=1000: the prefill hold is the attention-DP prefill gate's")

    def test_disaggregation_is_refused(self) -> None:
        """No layout here sets --disaggregation-mode: a layout recipe of this test's own (dp8ep8-petit's with the mode
        set) shows the refusal, and that null passes."""
        layout = (PORT / "tokenspeed-dspark5-dp8ep8-petit.sh").read_text()
        source = 'source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"'
        self.assertIn(source, layout)
        with tempfile.TemporaryDirectory() as tmp:
            for mode, says in (("decode", "--disaggregation-mode decode: the server refuses --prefill-hold-ms "
                                "with disaggregation"), ("null", None)):
                recipe = Path(tmp) / f"tokenspeed-dspark5-disagg-{mode}.sh"
                recipe.write_text(layout.replace(source, f'source "{PORT}/tokenspeed-dspark5-common.sh"').replace(
                    "RECIPE_LAYOUT_PREFILL_CHUNK=1024",
                    f"recipe_insert_after --ep-size --disaggregation-mode {mode}\nRECIPE_LAYOUT_PREFILL_CHUNK=1024"))
                env = {**self.GATE, "RECIPE_PREFILL_HOLD_MS": "1000@1"}
                if says:
                    assert_refused(self, recipe, env, says)
                    self.assertEqual(print_argv(recipe, self.GATE).returncode, 0)
                else:
                    got = record(print_argv(recipe, env))
                    self.assertIn("--prefill-hold-ms", got["argv"])
                    self.assertEqual(got["argv"][got["argv"].index("--disaggregation-mode") + 1], "null")


class PrefillCostHoldVariantTest(unittest.TestCase):
    recipe = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
    gate = {"RECIPE_PREFILL_ATTEMPT_INTERVAL": "1", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "1",
            "RECIPE_MIXED_BATCH": "on"}
    fixed = {"RECIPE_PREFILL_SINGLE_ROUND": "on", "RECIPE_PREFILL_HOLD_MS": "1069@1"}
    learned = {"RECIPE_PREFILL_COST_HOLD": "on", "RECIPE_PREFILL_SINGLE_ROUND": "off",
               "RECIPE_PREFILL_HOLD_MS": "default"}

    def test_off_preserves_existing_records(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, {**self.gate, **self.fixed}):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    off = print_argv(recipe, {**env, "RECIPE_PREFILL_COST_HOLD": "off"})
                    self.assertEqual((off.returncode, off.stdout, off.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_only_release_changes_at_start_and_in_record(self) -> None:
        env = {**self.gate, "GPU_IDS": "0,1,2,3,4,5,6,7", "RECIPE_ENGRAM_HOST_TABLE": "off",
               "RECIPE_RETRACTION_SNAPSHOT_RATIO": "0", "RECIPE_EPLB": "on", "RECIPE_EPLB_INTERVAL": "1000",
               "RECIPE_PETIT_CHUNK_BOUND": "32768", "RECIPE_PREFILL_CHUNK": "32768",
               "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "8192"}
        control = record(print_argv(self.recipe, {**env, **self.fixed}))
        argv = control["argv"]
        at = argv.index("--prefill-single-round")
        self.assertEqual(argv[at - 4:at + 3], ["--prefill-attempt-interval", "1", "--prefill-any-attempt-interval",
                                             "1", "--prefill-single-round", "--prefill-hold-ms", "1069@1"])
        expected = {**control, "argv": argv[:at] + ["--prefill-cost-hold"] + argv[at + 3:],
                    "variant": {**control["variant"], "prefill_cost_hold": "on"},
                    "variant_id": control["variant_id"].replace("prefill_single_round=on,prefill_hold_ms=1069@1",
                                                                "prefill_cost_hold=on")}
        del expected["variant"]["prefill_single_round"], expected["variant"]["prefill_hold_ms"]
        self.assertIn(",prefill_cost_hold=on,", expected["variant_id"])
        for settings, want in ((self.fixed, control), ({**self.fixed, "RECIPE_PREFILL_COST_HOLD": "off"}, control),
                               (self.learned, expected)):
            with self.subTest(settings=settings):
                got = record(print_argv(self.recipe, {**env, **settings}))
                self.assertEqual(got, want)
                start = start_argv(self.recipe, {**env, **settings})
                self.assertEqual(start.returncode, 0, start.stderr)
                self.assertEqual(start.stdout.splitlines(), want["argv"])
                self.assertEqual(json.loads(start.stderr.split("recipe-resolved ", 1)[1]), want)

    def test_incompatible_settings_are_refused_before_start(self) -> None:
        env = {**self.gate, **self.learned}
        for changes, reason in (
            ({"RECIPE_PREFILL_COST_HOLD": "yes"}, "expected off or on"),
            ({"RECIPE_PREFILL_COST_HOLD": ""}, "expected off or on"),
            ({"RECIPE_PREFILL_ATTEMPT_INTERVAL": "default", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "default"},
             "needs RECIPE_PREFILL_ATTEMPT_INTERVAL"),
            ({"RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "default"}, "set both"),
            ({"RECIPE_PREFILL_ATTEMPT_INTERVAL": "2"}, "the server needs any >= attempt"),
            ({"RECIPE_PREFILL_DECODE_INTERVAL": "1"}, "cannot be combined"),
            ({"RECIPE_MIXED_BATCH": "off"}, "fused FIFO mixed batches"),
            ({"RECIPE_SHORT_PREFILL_FIRST": "on"}, "fused FIFO mixed batches"),
            ({"RECIPE_PREFILL_SINGLE_ROUND": "on"}, "replaces"),
            ({"RECIPE_PREFILL_HOLD_MS": "0"}, "replaces"),
            (self.fixed, "replaces"),
            ({"RECIPE_PREFILL_CHUNK_BALANCE": "1.3"}, "replaces"),
        ):
            bad = {**env, **changes}
            assert_refused(self, self.recipe, bad, reason)
            start = start_argv(self.recipe, bad)
            self.assertEqual((start.returncode, start.stdout), (2, ""))
            self.assertIn(reason, start.stderr)
        assert_refused(self, PORT / "tokenspeed-dspark5-tp2ep1.sh", env, "no --data-parallel-size > 1")
        for layout in ("dp2tp2", "dp4ep4-petit"):
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, "needs DP8 EP8 Petit")

    def test_layout_prerequisites(self) -> None:
        # Exercise layout flags that the stock recipe fixes or leaves at their defaults.
        layout = self.recipe.read_text().replace('$(dirname "${BASH_SOURCE[0]}")', str(PORT))
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / self.recipe.name
            for change, reason in (
                ("recipe_set --attn-tp-size 2", "needs DP8 EP8 Petit"),
                ("recipe_set --ep-size 1", "needs DP8 EP8 Petit"),
                ("recipe_insert_after --ep-size --pipeline-parallel-size 2", "needs DP8 EP8 Petit"),
                ("recipe_insert_after --ep-size --query-context-parallel-size 2", "needs DP8 EP8 Petit"),
                ("recipe_insert_after --ep-size --disaggregation-mode decode", "fused FIFO mixed batches"),
                ("recipe_insert_after --ep-size --prefill-scheduling-policy short-prefill-first", "fused FIFO mixed batches"),
            ):
                with self.subTest(change=change):
                    recipe.write_text(layout.replace("recipe_main ", f"{change}\nrecipe_main "))
                    assert_refused(self, recipe, {**self.gate, **self.learned}, reason)


class SchedulerAgingAndMinDecodingVariantTest(unittest.TestCase):
    """RECIPE_SHORT_PREFILL_AGING and RECIPE_PREFILL_INTERVAL_MIN_DECODING (the port's own scheduler variants; no
    amd-tracking needed): unset or default changes no byte of any layout's record; wait-rounds or none with
    RECIPE_SHORT_PREFILL_FIRST=on adds --short-prefill-aging X right after --enable-short-prefill-first and
    short_prefill_aging=X right after short_prefill_first=on; N with RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS adds
    --prefill-interval-min-decoding N right after --max-consecutive-prefill-rounds M and prefill_interval_min_decoding=N
    right after its item; each without its prerequisite, bypass, and a bad value are refused."""

    SHORT = {"RECIPE_SHORT_PREFILL_FIRST": "on"}
    ROUNDS = {"RECIPE_PREFILL_DECODE_INTERVAL": "4", "RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS": "2"}

    def test_unset_or_default_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, self.SHORT, self.ROUNDS):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_SHORT_PREFILL_AGING": "default",
                                              "RECIPE_PREFILL_INTERVAL_MIN_DECODING": "default"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def assert_inserted(self, base: dict, got: dict, after: list[str], flag: list[str], item_after: str,
                        item: str) -> None:
        at = next(i for i in range(len(base["argv"])) if base["argv"][i:i + len(after)] == after) + len(after)
        self.assertEqual(got["argv"], base["argv"][:at] + flag + base["argv"][at:])
        self.assertEqual(got["env"], base["env"])
        key, _, value = item.partition("=")
        self.assertEqual(got["variant"], {**base["variant"], key: value})
        self.assertEqual(got["variant_id"], base["variant_id"].replace(item_after, f"{item_after},{item}"))

    def test_aging_follows_short_prefill_first(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for aging in ("wait-rounds", "none"):
                with self.subTest(layout=layout, aging=aging):
                    base = record(print_argv(recipe, self.SHORT))
                    got = record(print_argv(recipe, {**self.SHORT, "RECIPE_SHORT_PREFILL_AGING": aging}))
                    self.assert_inserted(base, got, ["--enable-short-prefill-first"], ["--short-prefill-aging", aging],
                                         "short_prefill_first=on", f"short_prefill_aging={aging}")

    def test_min_decoding_follows_the_round_cap(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            with self.subTest(layout=layout):
                base = record(print_argv(recipe, self.ROUNDS))
                got = record(print_argv(recipe, {**self.ROUNDS, "RECIPE_PREFILL_INTERVAL_MIN_DECODING": "64"}))
                self.assert_inserted(base, got, ["--max-consecutive-prefill-rounds", "2"],
                                     ["--prefill-interval-min-decoding", "64"], "max_consecutive_prefill_rounds=2",
                                     "prefill_interval_min_decoding=64")

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        petit = PORT / "tokenspeed-dspark5-dp8ep8-petit.sh"
        cases = [({"RECIPE_SHORT_PREFILL_AGING": "wait-rounds"},
                  "RECIPE_SHORT_PREFILL_AGING=wait-rounds: needs RECIPE_SHORT_PREFILL_FIRST=on"),
                 ({**self.SHORT, "RECIPE_SHORT_PREFILL_AGING": "bypass"},
                  "RECIPE_SHORT_PREFILL_AGING=bypass: bypass is the server's default"),
                 ({**self.SHORT, "RECIPE_SHORT_PREFILL_AGING": "aged"},
                  "RECIPE_SHORT_PREFILL_AGING=aged: expected default, wait-rounds or none"),
                 ({"RECIPE_PREFILL_DECODE_INTERVAL": "4", "RECIPE_PREFILL_INTERVAL_MIN_DECODING": "64"},
                  "RECIPE_PREFILL_INTERVAL_MIN_DECODING=64: needs RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS")]
        for value in ("0", "-1", "8k"):
            cases.append(({**self.ROUNDS, "RECIPE_PREFILL_INTERVAL_MIN_DECODING": value},
                          f"RECIPE_PREFILL_INTERVAL_MIN_DECODING={value}: expected 'default' or a positive integer"))
        for env, says in cases:
            assert_refused(self, petit, env, says)


class EngramHostTableVariantTest(unittest.TestCase):
    """RECIPE_ENGRAM_HOST_TABLE (the port's own variant; no amd-tracking needed): unset or on changes no byte of any
    layout's record; off on dp4ep4-petit and dp8ep8-petit removes exactly --engram-host-table and
    --engram-host-table-layout sharded (the Engram tables in device memory: TokenSpeed #4375's Iris shards under
    attention DP), with env unchanged and engram_host_table=off last in variant and variant_id; off on tp2ep1 (no
    attention DP) and dp2tp2 (DP2) and any value but on and off are refused."""

    DROPPED = ["--engram-host-table", "--engram-host-table-layout", "sharded"]

    def test_unset_or_on_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, {"RECIPE_PREFILL_CHUNK": "2048", "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"}):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_ENGRAM_HOST_TABLE": "on"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_off_drops_the_two_flags_and_names_itself_last(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in ({}, {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768",
                             "RECIPE_SESSION_AFFINITY": "correlation-id", "RECIPE_GPU_MEMORY_UTILIZATION": "0.85",
                             "RECIPE_HSA_NO_SCRATCH_RECLAIM": "1"}):
                with self.subTest(layout=layout, env=env):
                    base = record(print_argv(recipe, env))
                    got = record(print_argv(recipe, {**env, "RECIPE_ENGRAM_HOST_TABLE": "off"}))
                    at = base["argv"].index("--engram-host-table")
                    self.assertEqual(base["argv"][at:at + 3], self.DROPPED)
                    self.assertEqual(got["argv"], base["argv"][:at] + base["argv"][at + 3:])
                    self.assertFalse(any("engram" in token for token in got["argv"]), got["argv"])
                    self.assertEqual(got["env"], base["env"])
                    self.assertEqual(got["variant"], {**base["variant"], "engram_host_table": "off"})
                    self.assertEqual(got["variant_id"], base["variant_id"] + ",engram_host_table=off")
                    self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                     {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = [("tp2ep1", {"RECIPE_ENGRAM_HOST_TABLE": "off"},
                  "RECIPE_ENGRAM_HOST_TABLE=off: TokenSpeed shards the Engram tables over an Iris heap only under "
                  "attention DP"),
                 ("dp2tp2", {"RECIPE_ENGRAM_HOST_TABLE": "off"},
                  "RECIPE_ENGRAM_HOST_TABLE=off: at --data-parallel-size 2 the Iris shards hold 101.4 GB a rank")]
        for layout in LAYOUTS:
            for value in ("sharded", "1", "default", "OFF"):
                cases.append((layout, {"RECIPE_ENGRAM_HOST_TABLE": value},
                              f"RECIPE_ENGRAM_HOST_TABLE={value}: expected on or off"))
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)



class EngramHostTableLayoutVariantTest(unittest.TestCase):
    """RECIPE_ENGRAM_HOST_TABLE_LAYOUT (the port's own variant; no amd-tracking needed): unset or sharded changes no
    byte of any layout's record, with the table on or off; shared and auto change only the word after
    --engram-host-table-layout and add engram_host_table_layout=VALUE last in variant and variant_id, env unchanged;
    shared and auto with RECIPE_ENGRAM_HOST_TABLE=off, and any value but sharded, shared and auto, are refused."""

    ENVS = ({}, {"RECIPE_PREFILL_CHUNK": "2048", "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"})

    def test_unset_or_sharded_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in self.ENVS + ({"RECIPE_ENGRAM_HOST_TABLE": "off"},):
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_ENGRAM_HOST_TABLE_LAYOUT": "sharded"})
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_shared_and_auto_replace_the_layout_word_and_name_themselves_last(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            # the serial shared expert (Gluon Petit layouts only) is named after the Engram variants
            serial = ({"RECIPE_ENGRAM_HOST_TABLE": "on", "RECIPE_SHARED_EXPERT_SERIAL": "on"},)
            serial = serial if layout.endswith("petit") else ()
            for env in self.ENVS + serial:
                for value in ("shared", "auto"):
                    with self.subTest(layout=layout, env=env, value=value):
                        base = record(print_argv(recipe, env))
                        got = record(print_argv(recipe, {**env, "RECIPE_ENGRAM_HOST_TABLE_LAYOUT": value}))
                        at = base["argv"].index("--engram-host-table-layout")
                        self.assertEqual(base["argv"][at - 1:at + 2],
                                         ["--engram-host-table", "--engram-host-table-layout", "sharded"])
                        self.assertEqual(got["argv"], base["argv"][:at + 1] + [value] + base["argv"][at + 2:])
                        self.assertEqual(got["env"], base["env"])
                        self.assertEqual(got["variant"], {**base["variant"], "engram_host_table_layout": value})
                        item = f",engram_host_table_layout={value}"
                        if "shared_expert_serial" in base["variant"]:  # the serial shared expert stays after it
                            self.assertEqual(got["variant_id"], base["variant_id"].replace(
                                ",shared_expert_serial=on", item + ",shared_expert_serial=on"))
                        else:
                            self.assertEqual(got["variant_id"], base["variant_id"] + item)
                        self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                         {"argv", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = []
        for layout in LAYOUTS:
            for value in ("shared", "auto"):
                cases.append((layout, {"RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_ENGRAM_HOST_TABLE_LAYOUT": value},
                              f"RECIPE_ENGRAM_HOST_TABLE_LAYOUT={value}: needs RECIPE_ENGRAM_HOST_TABLE=on"))
            for value in ("interleave", "SHARED", "on", "default"):
                cases.append((layout, {"RECIPE_ENGRAM_HOST_TABLE_LAYOUT": value},
                              f"RECIPE_ENGRAM_HOST_TABLE_LAYOUT={value}: expected sharded, shared or auto"))
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


class EngramIrisShardsVariantTest(unittest.TestCase):
    """RECIPE_ENGRAM_IRIS_SHARDS (the port's own variant; no amd-tracking needed): unset or off changes no byte of any
    layout's record, with the table on or off; on, with RECIPE_ENGRAM_HOST_TABLE=off on dp4ep4-petit and dp8ep8-petit,
    adds exactly TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS=1 last in env and engram_iris_shards=on right after
    engram_host_table=off (before the serial shared expert) in variant and variant_id, argv unchanged; on with the
    table on, on where the table's off is refused, any value but off and on, and the variable in the caller's
    environment with the switch off are refused."""

    ENVS = ({}, {"RECIPE_PREFILL_CHUNK": "2048", "RECIPE_GPU_MEMORY_UTILIZATION": "0.85"})
    # the DEP8 configurations' variants (the reference configuration's, but for its Engram switches)
    DEP8 = {"RECIPE_PREFILL_CHUNK": "32768", "RECIPE_PETIT_CHUNK_BOUND": "32768",
            "RECIPE_SESSION_AFFINITY": "correlation-id-min-load", "RECIPE_GPU_MEMORY_UTILIZATION": "0.9",
            "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD": "default"}

    def test_unset_or_off_changes_no_byte(self) -> None:
        for layout in LAYOUTS:
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            tables = ({}, {"RECIPE_ENGRAM_HOST_TABLE": "off"}) if layout.endswith("petit") else ({},)
            for env in [{**e, **t} for e in self.ENVS for t in tables]:
                with self.subTest(layout=layout, env=env):
                    base = print_argv(recipe, env)
                    got = print_argv(recipe, {**env, "RECIPE_ENGRAM_IRIS_SHARDS": "off"})
                    self.assertEqual(base.returncode, 0, base.stderr)
                    self.assertEqual((got.returncode, got.stdout, got.stderr),
                                     (base.returncode, base.stdout, base.stderr))

    def test_on_adds_the_server_variable_and_names_itself_after_the_table(self) -> None:
        for layout in ("dp4ep4-petit", "dp8ep8-petit"):
            recipe = PORT / f"tokenspeed-dspark5-{layout}.sh"
            for env in self.ENVS + (self.DEP8, {"RECIPE_SHARED_EXPERT_SERIAL": "on"}):
                env = {**env, "RECIPE_ENGRAM_HOST_TABLE": "off"}
                with self.subTest(layout=layout, env=env):
                    base = record(print_argv(recipe, env))
                    got = record(print_argv(recipe, {**env, "RECIPE_ENGRAM_IRIS_SHARDS": "on"}))
                    self.assertEqual(got["argv"], base["argv"])
                    self.assertEqual(got["env"], {**base["env"], "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS": "1"})
                    self.assertEqual(list(got["env"])[-1], "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS")
                    self.assertEqual(got["variant"], {**base["variant"], "engram_iris_shards": "on"})
                    self.assertEqual(got["variant_id"], base["variant_id"].replace(
                        ",engram_host_table=off", ",engram_host_table=off,engram_iris_shards=on"))
                    self.assertEqual({k for k in set(got) | set(base) if got.get(k) != base.get(k)},
                                     {"env", "variant", "variant_id"})

    def test_each_refusal_exits_2_with_its_reason(self) -> None:
        cases = []
        for layout in LAYOUTS:
            for table in ({}, {"RECIPE_ENGRAM_HOST_TABLE": "on"}):
                cases.append((layout, {**table, "RECIPE_ENGRAM_IRIS_SHARDS": "on"},
                              "RECIPE_ENGRAM_IRIS_SHARDS=on: needs RECIPE_ENGRAM_HOST_TABLE=off"))
            for value in ("1", "ON", "default", "auto"):
                cases.append((layout, {"RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_ENGRAM_IRIS_SHARDS": value},
                              f"RECIPE_ENGRAM_IRIS_SHARDS={value}: expected off or on"))
            for value in ("1", "0"):
                for iris in ({}, {"RECIPE_ENGRAM_IRIS_SHARDS": "off"}):
                    cases.append((layout, {**iris, "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS": value},
                                  f"TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS={value} is set in the caller's environment"))
        cases += [("tp2ep1", {"RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_ENGRAM_IRIS_SHARDS": "on"},
                   "RECIPE_ENGRAM_HOST_TABLE=off: TokenSpeed shards the Engram tables over an Iris heap only under "
                   "attention DP"),
                  ("dp2tp2", {"RECIPE_ENGRAM_HOST_TABLE": "off", "RECIPE_ENGRAM_IRIS_SHARDS": "on"},
                   "RECIPE_ENGRAM_HOST_TABLE=off: at --data-parallel-size 2 the Iris shards hold 101.4 GB a rank")]
        for layout, env, says in cases:
            assert_refused(self, PORT / f"tokenspeed-dspark5-{layout}.sh", env, says)


if __name__ == "__main__":
    unittest.main()
