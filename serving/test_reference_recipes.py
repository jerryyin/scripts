"""Reference-engine recipes (InferenceX's DeepSeek V4.1 Flash recipes for vLLM and SGLang): argv per concurrency,
the --print-argv record manage_server.py reads, and the supervisor of the router and sidecar layouts. No GPU.

The vLLM and SGLang cases of lightseekorg/amd-tracking apps/inference_engine_benchmark/tests/test_reference_recipes.py
at 312e8f3099daeebd3105280acee3369d1f104b16, and the router and sidecar layouts' cases.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

RECIPES = Path(__file__).resolve().parent / "recipes" / "deepseek-v4.1-flash"
# the reference engines' recipes; TokenSpeed's port beside them is test_tokenspeed_recipes.py's
REFERENCE_ENGINES = ("vllm-", "sglang-", "atom-")
CONCS = {
    "sglang-dspark5-tp2.sh": (1, 2, 4, 8, 16, 32, 64),
    "sglang-dspark5-tp4.sh": (1, 2, 4, 8, 16),
    "vllm-dspark5-tp2.sh": (1, 2, 4, 8, 16, 32, 64),
    "vllm-dspark5-tp4.sh": (1, 2, 4, 8, 16, 32, 64),
}


def router_pythonpath(first: str = "/opt/router") -> str:
    """The router's PYTHONPATH as reference-recipe-common.sh builds it: RECIPE_FRONTEND_PYTHONPATH first, then the
    caller's (a test run under testing/fixture_audit.sh has its hook directory there)."""
    caller = os.environ.get("PYTHONPATH")
    return f"{first}:{caller}" if caller else first


def print_argv(name: str, **extra: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "40871", **extra}
    return subprocess.run(["bash", str(RECIPES / name), "--print-argv"], env=env, text=True, capture_output=True)


def flags(lines: list[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for index, line in enumerate(lines):
        if line.startswith("--"):
            following = lines[index + 1] if index + 1 < len(lines) else ""
            result[line] = None if following.startswith("--") or following.startswith("env ") else following
    return result


def record(name: str, **extra: str) -> dict:
    done = print_argv(name, **extra)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


class ReferenceRecipeTest(unittest.TestCase):
    def test_every_concurrency_prints_its_layout(self) -> None:
        for name, concs in CONCS.items():
            tp = name.rsplit("-tp", 1)[1].removesuffix(".sh")
            for conc in concs:
                with self.subTest(name=name, conc=conc):
                    done = print_argv(name, RECIPE_CONC=str(conc))
                    self.assertEqual(done.returncode, 0, done.stderr)
                    lines = done.stdout.splitlines()
                    self.assertEqual(flags(lines)["--tensor-parallel-size"], tp)
                    self.assertEqual(flags(lines)["--port"], "40871")
                    rec = json.loads(lines[-1])
                    self.assertEqual(rec["frontend"], None)
                    self.assertEqual(rec["service"], None)
                    self.assertEqual(rec["metrics_url"], "http://127.0.0.1:40871/metrics")
                    self.assertEqual(rec["argv"], lines[: len(rec["argv"])])
            with self.subTest(name=name, conc="unknown"):
                self.assertEqual(print_argv(name, RECIPE_CONC="3").returncode, 2)

    def test_log_detail_variants_are_opt_in(self) -> None:
        """RECIPE_DECODE_LOG_INTERVAL (SGLang) and RECIPE_LOG_STATS_INTERVAL (vLLM): off by default (argv, environment
        and record as published); set, one flag or one variable more, recorded as the variant's log_detail."""
        cases = (("sglang-dspark5-dp2tp2.sh", "64"), ("sglang-dspark5-tp2.sh", "64"), ("sglang-dspark5-tp4.sh", "1"))
        for name, conc in cases:
            with self.subTest(name=name):
                off = record(name, RECIPE_CONC=conc)
                self.assertNotIn("--decode-log-interval", off["argv"])
                self.assertNotIn("log_detail", off["variant"])
                self.assertEqual(off["variant_id"], f"conc={conc},al=off")
                on = record(name, RECIPE_CONC=conc, RECIPE_DECODE_LOG_INTERVAL="1")
                i = on["argv"].index("--decode-log-interval")
                self.assertEqual(on["argv"][i + 1], "1")
                self.assertEqual(on["argv"][:i] + on["argv"][i + 2:], off["argv"])
                self.assertEqual(on["env"], off["env"])
                self.assertEqual(on["variant"]["log_detail"], "decode_log_interval=1")
                self.assertEqual(on["variant_id"], f"conc={conc},al=off,log=decode_log_interval=1")
                self.assertEqual(print_argv(name, RECIPE_CONC=conc, RECIPE_DECODE_LOG_INTERVAL="0").returncode, 2)
        for name, conc in (("vllm-dspark5-dp2.sh", "256"), ("vllm-dspark5-tp2.sh", "64"),
                           ("vllm-dspark5-dep8.sh", "1024"), ("vllm-dspark5-dep8-ee51a202.sh", "1024")):
            with self.subTest(name=name):
                off = record(name, RECIPE_CONC=conc)
                self.assertNotIn("VLLM_LOG_STATS_INTERVAL", off["env"])
                self.assertNotIn("--enable-logging-iteration-details", off["argv"])
                on = record(name, RECIPE_CONC=conc, RECIPE_LOG_STATS_INTERVAL="1")
                self.assertEqual(on["argv"], off["argv"])
                self.assertEqual(on["env"], {**off["env"], "VLLM_LOG_STATS_INTERVAL": "1"})
                self.assertEqual(on["variant"]["log_detail"], "log_stats_interval=1")
                self.assertEqual(print_argv(name, RECIPE_CONC=conc, RECIPE_LOG_STATS_INTERVAL="x").returncode, 2)
                # RECIPE_ITERATION_DETAILS=on: --enable-logging-iteration-details, before --host (vLLM's GPU-timed
                # records, which the Rust frontend every layout serves does not print); composes with the interval
                self.assertEqual(off["env"]["VLLM_USE_RUST_FRONTEND"], "1")
                it = record(name, RECIPE_CONC=conc, RECIPE_ITERATION_DETAILS="on")
                i = it["argv"].index("--enable-logging-iteration-details")
                self.assertEqual(it["argv"][:i] + it["argv"][i + 1:], off["argv"])
                self.assertEqual(it["argv"][i + 1], "--host")
                self.assertEqual(it["env"], off["env"])
                self.assertEqual(it["variant"]["log_detail"], "iteration_details")
                self.assertEqual(it["variant_id"], f"conc={conc},al=off,log=iteration_details")
                both = record(name, RECIPE_CONC=conc, RECIPE_ITERATION_DETAILS="on", RECIPE_LOG_STATS_INTERVAL="1")
                self.assertEqual(both["argv"], it["argv"])
                self.assertEqual(both["env"], on["env"])
                self.assertEqual(both["variant"]["log_detail"], "log_stats_interval=1+iteration_details")
                self.assertEqual(record(name, RECIPE_CONC=conc, RECIPE_ITERATION_DETAILS="off"), off)
                done = print_argv(name, RECIPE_CONC=conc, RECIPE_ITERATION_DETAILS="1")
                self.assertEqual(done.returncode, 2)
                self.assertIn("RECIPE_ITERATION_DETAILS must be off or on", done.stderr)
                # RECIPE_STEP_RECORD=on: --enable-logging-iteration-details before --host, VLLM_STEP_RECORD=1 and
                # the hook directory as the record's engine_pythonpath; composes with the stats interval
                sr = record(name, RECIPE_CONC=conc, RECIPE_STEP_RECORD="on")
                i = sr["argv"].index("--enable-logging-iteration-details")
                self.assertEqual(sr["argv"][:i] + sr["argv"][i + 1:], off["argv"])
                self.assertEqual(sr["argv"][i + 1], "--host")
                self.assertEqual(sr["env"], {**off["env"], "VLLM_STEP_RECORD": "1"})
                self.assertEqual(sr["engine_pythonpath"], [str(RECIPES.parent / "vllm-step-record")])
                self.assertTrue((RECIPES.parent / "vllm-step-record" / "sitecustomize.py").is_file())
                self.assertNotIn("engine_pythonpath", off)
                self.assertEqual(sr["variant"]["log_detail"], "step_record")
                self.assertEqual(sr["variant_id"], f"conc={conc},al=off,log=step_record")
                self.assertEqual({k: v for k, v in sr.items() if k not in ("argv", "env", "variant", "variant_id",
                                                                           "engine_pythonpath")},
                                 {k: v for k, v in off.items() if k not in ("argv", "env", "variant", "variant_id")})
                both = record(name, RECIPE_CONC=conc, RECIPE_STEP_RECORD="on", RECIPE_LOG_STATS_INTERVAL="1")
                self.assertEqual(both["argv"], sr["argv"])
                self.assertEqual(both["env"], {**on["env"], "VLLM_STEP_RECORD": "1"})
                self.assertEqual(both["variant"]["log_detail"], "log_stats_interval=1+step_record")
                self.assertEqual(record(name, RECIPE_CONC=conc, RECIPE_STEP_RECORD="off"), off)
                done = print_argv(name, RECIPE_CONC=conc, RECIPE_STEP_RECORD="1")
                self.assertEqual(done.returncode, 2)
                self.assertIn("RECIPE_STEP_RECORD must be off or on", done.stderr)

    def test_state_dir_is_opt_in_and_recorded(self) -> None:
        """RECIPE_STATE_DIR: off by default (no "state" in the record, which is the published recipe's); set to an
        absolute directory, argv, env and variant unchanged and the record's "state" names every engine state and
        cache variable below it; a relative directory or / is refused."""
        for name in sorted(p.name for p in RECIPES.glob("*-dspark5-*.sh")
                           if not p.name.endswith("-common.sh") and p.name.startswith(REFERENCE_ENGINES)):
            conc = {"vllm-dspark5-dp2.sh": "256", "vllm-dspark5-dep8.sh": "256", "atom-dspark5-dep8.sh": "256",
                    "vllm-dspark5-dep8-ee51a202.sh": "256", "sglang-dspark5-dp2tp2.sh": "64"}.get(name, "1")
            with self.subTest(name=name):
                off = record(name, RECIPE_CONC=conc)
                self.assertNotIn("state", off)
                on = record(name, RECIPE_CONC=conc, RECIPE_STATE_DIR="/s/state/")
                state = on.pop("state")
                self.assertEqual(on, off)
                self.assertEqual(state["dir"], "/s/state")
                self.assertEqual(state["env"], {
                    "HOME": "/s/state/home", "XDG_CACHE_HOME": "/s/state/home/.cache",
                    "XDG_CONFIG_HOME": "/s/state/home/.config", "CARGO_HOME": "/s/state/cargo",
                    "CCACHE_DIR": "/s/state/ccache", "AITER_JIT_DIR": "/s/state/aiter-jit",
                    "FLYDSL_RUNTIME_CACHE_DIR": "/s/state/flydsl-cache", "TRITON_CACHE_DIR": "/s/state/triton",
                    "AMD_COMGR_CACHE_DIR": "/s/state/comgr", "TORCHINDUCTOR_CACHE_DIR": "/s/state/torchinductor",
                    "TORCH_EXTENSIONS_DIR": "/s/state/torch-extensions", "VLLM_CACHE_ROOT": "/s/state/vllm-cache",
                    "VLLM_CONFIG_ROOT": "/s/state/vllm-config"})
                self.assertIn("./.cargo", state["seed"]["home"]["exclude"])
                self.assertIn("./build", state["seed"]["aiter_jit"]["exclude"])
                self.assertEqual(print_argv(name, RECIPE_CONC=conc).stdout.splitlines()[:-1],
                                 print_argv(name, RECIPE_CONC=conc, RECIPE_STATE_DIR="/s/state").stdout.splitlines()[:-1])
                for bad in ("state", "/"):
                    done = print_argv(name, RECIPE_CONC=conc, RECIPE_STATE_DIR=bad)
                    self.assertEqual(done.returncode, 2, done.stdout)
                    self.assertIn("RECIPE_STATE_DIR must be", done.stderr)

    def test_sglang_forced_acceptance_is_infx_environment(self) -> None:
        off = print_argv("sglang-dspark5-tp4.sh").stdout
        self.assertNotIn("SGLANG_SIMULATE_ACC_LEN", off)
        on = print_argv("sglang-dspark5-tp4.sh", RECIPE_SYNTHETIC_ACCEPTANCE="3.51").stdout.splitlines()
        for line in ("env SGLANG_SIMULATE_ACC_LEN=3.51", "env SGLANG_SIMULATE_ACC_METHOD=match-expected",
                     "env SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"):
            self.assertIn(line, on)
        argv = flags(on)
        self.assertEqual(argv["--max-running-requests"], "1")      # override_tp4_c1
        self.assertEqual(argv["--monokernel-backend"], "amd")
        self.assertEqual(argv["--speculative-dspark-block-size"], "5")
        self.assertEqual(json.loads(on[-1])["env"]["SGLANG_SIMULATE_ACC_LEN"], "3.51")

    def test_sglang_tp2_c64_is_the_block_without_monokernel(self) -> None:
        argv = flags(print_argv("sglang-dspark5-tp2.sh", RECIPE_CONC="64").stdout.splitlines())
        self.assertEqual(argv["--max-running-requests"], "128")    # override_tp2_c64
        self.assertEqual(argv["--cuda-graph-max-bs-decode"], "128")
        self.assertEqual(argv["--prefill-decode-interval"], "4")
        self.assertNotIn("--monokernel-backend", argv)

    def test_vllm_forced_acceptance_rewrites_the_speculative_config(self) -> None:
        off = json.loads(flags(print_argv("vllm-dspark5-tp2.sh").stdout.splitlines())["--speculative-config"])
        self.assertEqual(off["rejection_sample_method"], "block")
        on = json.loads(
            flags(print_argv("vllm-dspark5-tp2.sh", RECIPE_SYNTHETIC_ACCEPTANCE="3.51").stdout.splitlines())[
                "--speculative-config"
            ]
        )
        self.assertEqual({**off, "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.51}, on)
        self.assertEqual(print_argv("vllm-dspark5-tp2.sh", RECIPE_SYNTHETIC_ACCEPTANCE="high").returncode, 2)

    def test_vllm_dp2_layout_is_infx_override_dp2(self) -> None:
        """override_dp2_c128 / override_dp2_umbp_c256 / c384: TP1 x DP2, no monokernel, fp8_e4m3 KV, vllm-router."""
        for conc in ("128", "256", "384"):
            with self.subTest(conc=conc):
                rec = record("vllm-dspark5-dp2.sh", RECIPE_CONC=conc, RECIPE_SYNTHETIC_ACCEPTANCE="3.51",
                             TMPDIR="/tmp/x", RECIPE_UMBP_DRAM_BYTES="1000")
                argv = flags(rec["argv"])
                self.assertEqual((rec["engine"], rec["layout"]), ("vllm", "dp2"))
                self.assertEqual(rec["variant"], {"conc": conc, "synthetic_acceptance": "3.51", "data_parallel_size": 2})
                self.assertEqual(argv["--tensor-parallel-size"], "1")
                self.assertEqual(argv["--data-parallel-size"], "2")
                self.assertEqual(argv["--kv-cache-dtype"], "fp8_e4m3")
                self.assertEqual(argv["--prefill-schedule-interval"], "11")
                self.assertEqual(argv["--max-num-batched-tokens"], "16384")
                self.assertEqual(argv["--max-cudagraph-capture-size"], "1024")
                self.assertEqual(json.loads(argv["--engram-config"]), {"cpu_offload": True})
                self.assertNotIn("--monokernel", rec["argv"])
                self.assertEqual(argv["--port"], "40872")             # the engine behind the router
                self.assertEqual(rec["metrics_url"], "http://127.0.0.1:40872/metrics")
                self.assertTrue(rec["raise_memlock"])
                front = rec["frontend"]
                self.assertEqual(front["argv"][0], "vllm_router.launch_router")
                fargs = flags(front["argv"][1:])
                self.assertEqual(fargs["--policy"], "consistent_hash")
                self.assertEqual(fargs["--intra-node-data-parallel-size"], "2")
                self.assertEqual(fargs["--worker-urls"], "http://127.0.0.1:40872")
                self.assertEqual(fargs["--port"], "40871")
                self.assertEqual(fargs["--prometheus-port"], "40873")
                self.assertEqual(fargs["--worker-startup-timeout-secs"], "3600")
                self.assertFalse(front["wait_for_engine"])
                if conc == "128":
                    self.assertIsNone(rec["service"])
                    self.assertNotIn("--kv-transfer-config", argv)
                    continue
                kv = json.loads(argv["--kv-transfer-config"])
                self.assertEqual(kv["kv_connector"], "UMBPStoreConnector")
                self.assertEqual(kv["kv_connector_extra_config"]["endpoint"],
                                 "unix:///tmp/x/umbp-40871/standalone.grpc.sock")
                service = rec["service"]
                self.assertEqual(service["env"]["UMBP_DRAM_CAPACITY"], "1000")
                self.assertEqual(service["env"]["UMBP_DRAM_USE_HUGEPAGES"], "0")
                self.assertEqual(service["ready"], r"\[StandaloneServer\] listening")
        self.assertEqual(
            record("vllm-dspark5-dp2.sh", RECIPE_CONC="256")["service"]["env"]["UMBP_DRAM_CAPACITY"], "449000000000"
        )
        self.assertEqual(print_argv("vllm-dspark5-dp2.sh", RECIPE_CONC="64").returncode, 2)

    def test_vllm_dep8_layout_is_infx_override_dep8(self) -> None:
        """override_dep8_c256 / c512 / c1024 (InferenceX 47e883bb99d2, the rows' producing commit): TP1 x DP8 with expert
        parallelism, AITER MegaMoE over MoRI, Engram in HBM across DP, the delayer prefill scheduler, amd_kernels with
        the static 49-slot expert placement, no monokernel, fp8_e4m3 KV, the engine-ready timeout the job inherits from
        runtime_settings.sh; vllm-router with the listen-backlog shim in its own environment; no RLIMIT_MEMLOCK raise
        (47e883bb99d2's vllm-router.sh has none)."""
        base = record("vllm-dspark5-tp2.sh", RECIPE_CONC="64", RECIPE_SYNTHETIC_ACCEPTANCE="3.51")
        for conc, seqs in (("256", "128"), ("512", "128"), ("1024", "160")):
            with self.subTest(conc=conc):
                rec = record("vllm-dspark5-dep8.sh", RECIPE_CONC=conc, RECIPE_SYNTHETIC_ACCEPTANCE="3.51")
                argv = flags(rec["argv"])
                self.assertEqual((rec["engine"], rec["layout"]), ("vllm", "dep8"))
                self.assertEqual(rec["variant"], {"conc": conc, "synthetic_acceptance": "3.51", "data_parallel_size": 8})
                block = {
                    "--tensor-parallel-size": "1", "--data-parallel-size": "8", "--enable-expert-parallel": None,
                    "--all2all-backend": "mori", "--moe-backend": "aiter_mega_moe",
                    "--engram-config": '{"cpu_offload":false,"embedding_across_dp":true}', "--max-num-seqs": seqs,
                    "--max-num-batched-tokens": "32768", "--prefill-schedule-interval": "96",
                    "--prefill-schedule-policy": "delayer", "--prefill-max-wait-ms": "5000",
                    "--long-prefill-token-threshold": "8192", "--max-cudagraph-capture-size": "1024",
                    "--kv-cache-dtype": "fp8_e4m3",
                    "--kernel-config": '{"amd_kernels":{"enabled":true,"expert_perm":"expert_plan_S49.npz"}}',
                }
                self.assertEqual({flag: argv.get(flag, "absent") for flag in block}, block)
                self.assertNotIn("--monokernel", rec["argv"])
                # every other flag is the base role's (the TP2 block's own flags and --monokernel aside)
                tp2 = flags(base["argv"])
                for flag in ("--tensor-parallel-size", "--engram-config", "--max-cudagraph-capture-size",
                             "--max-num-batched-tokens", "--monokernel", "--port", "--moe-backend"):
                    tp2.pop(flag)
                self.assertEqual({flag: argv[flag] for flag in tp2}, tp2)
                self.assertEqual(set(argv) - set(tp2) - set(block), {"--port"})
                self.assertEqual(rec["env"], {**base["env"], "MORI_SHMEM_HEAP_SIZE": "64G",
                                              "VLLM_RPC_TIMEOUT": "600000", "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": "1",
                                              "VLLM_ENGINE_READY_TIMEOUT_S": "3600"})
                self.assertEqual(argv["--port"], "40872")             # the engine behind the router
                self.assertEqual(rec["metrics_url"], "http://127.0.0.1:40872/metrics")
                self.assertFalse(rec["raise_memlock"])
                self.assertIsNone(rec["service"])
                front = rec["frontend"]
                self.assertEqual(front["argv"][0], "vllm_router.launch_router")
                self.assertEqual(flags(front["argv"][1:]), {
                    "--policy": "consistent_hash", "--prometheus-host": "127.0.0.1", "--prometheus-port": "40873",
                    "--request-timeout-secs": "14400", "--disable-retries": None,
                    "--intra-node-data-parallel-size": "8", "--worker-startup-timeout-secs": "3600",
                    "--worker-urls": "http://127.0.0.1:40872", "--host": "127.0.0.1", "--port": "40871"})
                self.assertEqual(front["env"], {"LD_PRELOAD": "@RT_ROOTFS@/opt/dsv41f/lib/listen_backlog_shim.so",
                                                "LISTEN_BACKLOG_MIN": "4096"})
                self.assertFalse(front["wait_for_engine"])
        for conc in ("1", "128", "384", "2048"):
            with self.subTest(conc=conc):
                done = print_argv("vllm-dspark5-dep8.sh", RECIPE_CONC=conc)
                self.assertEqual(done.returncode, 2)
                self.assertIn("override_dep8_c256, override_dep8_c512, override_dep8_c1024", done.stderr)
        # a layout without a frontend environment records none (the published DP2 record is unchanged)
        self.assertNotIn("env", record("vllm-dspark5-dp2.sh", RECIPE_CONC="128")["frontend"])

    def test_vllm_dep8_ee51a202_layout_is_infx_override_dep8(self) -> None:
        """override_dep8_c256 / c512 / c1024 at InferenceX ee51a2022960 (450084 / 450085 / 450081): the 47e883bb99d2
        layout's flags but the delayer and the static placement, with the cross-DP prefill hold (its weight and longest
        wait per concurrency), every amd_kernels route on, dynamic lpt_2d EPLB, UCX_TLS and the inherited
        MORI_RDMA_TC; vllm-router 0.1.18.1 without the shim, --listen-backlog 4096 at C=1024, on the router's and the
        engine's PYTHONPATH; the setup script's RLIMIT_MEMLOCK raise."""
        old = {conc: record("vllm-dspark5-dep8.sh", RECIPE_CONC=conc, RECIPE_SYNTHETIC_ACCEPTANCE="3.51")
               for conc in ("256", "512", "1024")}
        for conc, weight, wait in (("256", "0.15", "1.5"), ("512", "0.16", "1.0"), ("1024", "0.16", "3.0")):
            with self.subTest(conc=conc):
                rec = record("vllm-dspark5-dep8-ee51a202.sh", RECIPE_CONC=conc, RECIPE_SYNTHETIC_ACCEPTANCE="3.51",
                             VLLM_ROUTER_PATH="/opt/router")
                argv, before = flags(rec["argv"]), flags(old[conc]["argv"])
                self.assertEqual((rec["engine"], rec["layout"]), ("vllm", "dep8-ee51a202"))
                self.assertEqual(rec["variant"], {"conc": conc, "synthetic_acceptance": "3.51", "data_parallel_size": 8})
                for flag in ("--prefill-schedule-interval", "--prefill-schedule-policy", "--prefill-max-wait-ms"):
                    before.pop(flag)
                before["--kernel-config"] = '{"amd_kernels":{"enabled":true}}'
                self.assertEqual(argv, {**before, "--enable-prefill-hold": None, "--prefill-hold-ttft-weight": weight,
                                        "--prefill-hold-max-wait": wait, "--enable-eplb": None,
                                        "--eplb-config": '{"policy":"lpt_2d","num_redundant_experts":8,'
                                                         '"window_size":1000,"step_interval":1000}'})
                self.assertNotIn("--monokernel", rec["argv"])
                self.assertEqual(rec["env"], {**old[conc]["env"], "UCX_TLS": "self,sm,rocm_copy,rocm_ipc,tcp",
                                              "MORI_RDMA_TC": "104"})
                self.assertTrue(rec["raise_memlock"])
                self.assertEqual(rec["engine_pythonpath"], ["/opt/router"])
                front = rec["frontend"]
                self.assertEqual(front["argv"][0], "vllm_router.launch_router")
                self.assertEqual(flags(front["argv"][1:]), {
                    **flags(old[conc]["frontend"]["argv"][1:]), **({"--listen-backlog": "4096"} if conc == "1024" else {})})
                self.assertNotIn("env", front)
                self.assertEqual(front["pythonpath"], "/opt/router")
                # RECIPE_STEP_RECORD=on puts the hook first, the router after it
                sr = record("vllm-dspark5-dep8-ee51a202.sh", RECIPE_CONC=conc, RECIPE_STEP_RECORD="on",
                            VLLM_ROUTER_PATH="/opt/router")
                self.assertEqual(sr["engine_pythonpath"], [str(RECIPES.parent / "vllm-step-record"), "/opt/router"])
                self.assertEqual(sr["env"]["VLLM_STEP_RECORD"], "1")
        # without VLLM_ROUTER_PATH the record names no router path (the job's env file gives it)
        self.assertNotIn("engine_pythonpath", record("vllm-dspark5-dep8-ee51a202.sh", RECIPE_CONC="256"))
        for conc in ("1", "128", "1280", "2048"):
            with self.subTest(conc=conc):
                done = print_argv("vllm-dspark5-dep8-ee51a202.sh", RECIPE_CONC=conc)
                self.assertEqual(done.returncode, 2)
                self.assertIn("override_dep8_c256, override_dep8_c512, override_dep8_c1024", done.stderr)

    def test_sglang_dp2tp2_layout_is_infx_override_tp2_c64_dp(self) -> None:
        rec = record("sglang-dspark5-dp2tp2.sh", RECIPE_CONC="64", RECIPE_SYNTHETIC_ACCEPTANCE="3.51")
        argv = flags(rec["argv"])
        self.assertEqual((rec["engine"], rec["layout"], rec["variant"]["data_parallel_size"]), ("sglang", "dp2tp2", 2))
        for flag in ("--enable-dp-attention", "--enable-dp-lm-head", "--enable-prefill-delayer",
                     "--enable-dp-attention-local-control-broadcast", "--enable-metrics"):
            self.assertIn(flag, argv)
        self.assertEqual(argv["--tensor-parallel-size"], "2")
        self.assertEqual(argv["--data-parallel-size"], "2")
        self.assertEqual(argv["--mem-fraction-static"], "0.85")
        self.assertEqual(argv["--chunked-prefill-size"], "32768")
        self.assertEqual(argv["--prefill-decode-interval"], "16")
        self.assertEqual(argv["--max-running-requests"], "64")
        self.assertEqual(argv["--load-balance-method"], "total_requests")
        self.assertEqual(argv["--nccl-port"], "40874")
        self.assertNotIn("--monokernel-backend", argv)
        self.assertEqual(rec["env"]["GPU_MAX_HW_QUEUES"], "5")         # the block's env over the base's 2
        self.assertEqual(rec["env"]["SGLANG_HIP_DSV41_INDEX_K_PAGE8"], "1")
        self.assertEqual(rec["env"]["SGLANG_SIMULATE_ACC_LEN"], "3.51")
        front = rec["frontend"]
        fargs = flags(front["argv"][1:])
        self.assertEqual(front["argv"][0], "sglang_router.launch_router")
        self.assertTrue(front["wait_for_engine"])
        self.assertEqual(fargs["--policy"], "cache_aware")
        self.assertIn("--dp-aware", fargs)
        self.assertEqual(fargs["--request-id-headers"], "x-correlation-id")
        self.assertEqual(argv["--port"], "40872")
        self.assertEqual(print_argv("sglang-dspark5-dp2tp2.sh", RECIPE_CONC="128").returncode, 2)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# A stand-in for the engine runtime's Python: the vLLM engine answers HTTP 200 on its port, the router and the
# UMBP server log a line and sleep, `-c` prints the fake mori directory. A line names LD_PRELOAD only when the recipe
# set it: the test's own (FAKE_CALLER_PRELOAD, e.g. board/no-gpu/no-gpu-run's guard library) is not logged.
FAKE_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    log=$FAKE_LOG
    if [[ $1 == -c ]]; then echo "$FAKE_MORI"; exit 0; fi
    port=""; prev=""; for a in "$@"; do [[ $prev == --port ]] && port=$a; prev=$a; done
    preload=${LD_PRELOAD:-}; [[ $preload == "${FAKE_CALLER_PRELOAD:-}" ]] && preload=""
    serve() {  # answer every GET and POST with 200 on $port
      exec python3 -c 'import http.server, sys
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0)); self.do_GET()
        def log_message(self, *a): pass
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()' "$port"
    }
    if [[ $2 == vllm.entrypoints.cli.main ]]; then
      echo "engine $port HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES${preload:+ LD_PRELOAD=$preload}" >> "$log"
      [[ -n ${FAKE_ENGINE_EXIT:-} ]] && { sleep 1; exit "$FAKE_ENGINE_EXIT"; }
      serve
    fi
    if [[ $2 == vllm_router.launch_router ]]; then
      echo "router PYTHONPATH=${PYTHONPATH:-}${preload:+ LD_PRELOAD=$preload}${LISTEN_BACKLOG_MIN:+ LISTEN_BACKLOG_MIN=$LISTEN_BACKLOG_MIN}" >> "$log"
      serve
    fi
    echo "unknown $*" >> "$log"; exit 9
    """
)


class StartRuleTest(unittest.TestCase):
    def test_every_layout_consumes_gpu_ids_and_parses(self) -> None:
        """manage_server.py start's rules for a command file: bash -n, names GPU_IDS, no fixed HIP_VISIBLE_DEVICES."""
        for path in sorted(RECIPES.glob("*-dspark5-*.sh")):
            if path.name.endswith("-common.sh") or not path.name.startswith(REFERENCE_ENGINES):
                continue
            with self.subTest(recipe=path.name):
                self.assertEqual(subprocess.run(["bash", "-n", str(path)]).returncode, 0)
                self.assertIn("GPU_IDS", path.read_text())
                done = subprocess.run(["bash", str(path)], env={**os.environ, "MODEL_PATH": "/m",
                                      "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "1", "RECIPE_CONC": "64"
                                      if "dp2tp2" in path.name or "tp" in path.name else "256"},
                                      text=True, capture_output=True)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn("Set GPU_IDS", done.stderr)


# A stand-in image runtime: runtime.env names the image's home RT_HOME inside its rootfs and leaves HOME to the caller
# (as prepare_runtime.py --kind image's does; home="HOME": an older runtime.env that exports HOME there), its Python
# finds an aiter package with prebuilt JIT modules, and the engine writes its environment and exits.
FAKE_RUNTIME_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ $1 == -c ]]; then PYTHONPATH=$FAKE_PKG exec python3 "$@"; fi
    env > "$FAKE_ENV_OUT"
    """
)


class StepRecordStartTest(unittest.TestCase):
    """RECIPE_STEP_RECORD=on on the start path: the engine starts with the hook directory first on its PYTHONPATH
    and the runtime env's PYTHONPATH after it, with VLLM_STEP_RECORD=1; off, the runtime's PYTHONPATH alone."""

    def start(self, tmp: Path, **extra: str) -> dict[str, str]:
        rt = tmp / "rt"
        rt.mkdir()
        python = rt / "python"
        python.write_text(FAKE_RUNTIME_PYTHON)
        python.chmod(0o755)
        (rt / "runtime.env").write_text(f"export RT_PYTHON='{python}'\nexport PYTHONPATH='/rt/site'\n")
        env = {"PATH": os.environ["PATH"], "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "1",
               "GPU_IDS": "0", "RECIPE_CONC": "64", "VLLM_ENV_FILE": str(rt / "runtime.env"),
               "FAKE_PKG": str(tmp), "FAKE_ENV_OUT": str(tmp / "env.out"), **extra}
        done = subprocess.run(["bash", str(RECIPES / "vllm-dspark5-tp2.sh")], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.stderr = done.stderr
        return dict(line.split("=", 1) for line in (tmp / "env.out").read_text().splitlines() if "=" in line)

    def test_off_and_on(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            env = self.start(Path(name))
            self.assertEqual(env["PYTHONPATH"], "/rt/site")
            self.assertNotIn("VLLM_STEP_RECORD", env)
            self.assertNotIn("engine PYTHONPATH", self.stderr)
        with tempfile.TemporaryDirectory() as name:
            env = self.start(Path(name), RECIPE_STEP_RECORD="on")
            self.assertEqual(env["PYTHONPATH"], f"{RECIPES.parent / 'vllm-step-record'}:/rt/site")
            self.assertEqual(env["VLLM_STEP_RECORD"], "1")
            self.assertIn("recipe: engine PYTHONPATH:", self.stderr)


class RouterOnEnginePathStartTest(StepRecordStartTest):
    """vllm-dspark5-dep8-ee51a202.sh on the start path: the engine starts with VLLM_ROUTER_PATH on its PYTHONPATH (the
    router pip-installed into the image is the engine's too), after the hook directory under RECIPE_STEP_RECORD=on."""

    def start(self, tmp: Path, **extra: str) -> dict[str, str]:
        rt = tmp / "rt"
        rt.mkdir()
        python = rt / "python"
        python.write_text(FAKE_RUNTIME_PYTHON)
        python.chmod(0o755)
        (rt / "runtime.env").write_text(f"export RT_PYTHON='{python}'\n")
        env = {"PATH": os.environ["PATH"], "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "1",
               "GPU_IDS": "0", "RECIPE_CONC": "256", "VLLM_ENV_FILE": str(rt / "runtime.env"),
               "VLLM_ROUTER_PATH": "/opt/router", "FAKE_PKG": str(tmp), "FAKE_ENV_OUT": str(tmp / "env.out"), **extra}
        script = RECIPES / "vllm-dspark5-dep8-ee51a202.sh"
        # the engine alone: a copy of the layout whose overrides then drop the router (and the memlock raise), so
        # recipe_main execs the engine as it starts a layout without a frontend
        stub = tmp / "layout.sh"
        stub.write_text(script.read_text().replace(
            "recipe_main \"${BASH_SOURCE[0]}\" \"$@\"",
            'eval "orig_$(declare -f recipe_conc_overrides)"\n'
            "recipe_conc_overrides() { orig_recipe_conc_overrides \"$@\"; RECIPE_FRONTEND=(); RECIPE_RAISE_MEMLOCK=0; }\n"
            "recipe_main \"${BASH_SOURCE[0]}\" \"$@\"").replace(
            'source "$(dirname "${BASH_SOURCE[0]}")/vllm-dspark5-common.sh"', f'source "{RECIPES}/vllm-dspark5-common.sh"'))
        done = subprocess.run(["bash", str(stub)], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.stderr = done.stderr
        return dict(line.split("=", 1) for line in (tmp / "env.out").read_text().splitlines() if "=" in line)

    def test_off_and_on(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            env = self.start(Path(name))
            self.assertEqual(env["PYTHONPATH"], "/opt/router")
            self.assertEqual(env["UCX_TLS"], "self,sm,rocm_copy,rocm_ipc,tcp")
            self.assertNotIn("VLLM_STEP_RECORD", env)
        with tempfile.TemporaryDirectory() as name:
            env = self.start(Path(name), RECIPE_STEP_RECORD="on")
            self.assertEqual(env["PYTHONPATH"], f"{RECIPES.parent / 'vllm-step-record'}:/opt/router")
            self.assertEqual(env["VLLM_STEP_RECORD"], "1")


class StateDirStartTest(unittest.TestCase):
    """RECIPE_STATE_DIR on the start path: the runtime is only read; HOME, aiter's JIT directory and FlyDSL's cache
    are seeded once from it, without its toolchains and build trees, and every state variable points below it."""

    def runtime(self, tmp: Path, home: str = "RT_HOME") -> Path:
        rootfs = tmp / "rt" / "rootfs"
        files = {
            "root/.cache/sglang/jit/gfx950/k.so": "jit", "root/.cache/sglang/rust_extensions/artifacts/a.so": "rust",
            "root/.cache/sglang/rust_extensions/targets/t/big.rlib": "target", "root/.cache/tvm-ffi/addon.so": "tvm",
            "root/.cache/ccache/0/c": "ccache", "root/.cargo/registry/crate": "crate", "root/.rustup/settings.toml": "",
            "root/.tilelang/cache/k": "tl", "pkg/aiter/__init__.py": "", "pkg/aiter/jit/__init__.py": "",
            "pkg/aiter/jit/module_x.so": "mod", "pkg/aiter/jit/build/obj.o": "obj", "pkg/aiter/jit/flydsl_cache/f.bin": "fly",
        }
        for rel, text in files.items():
            (rootfs / rel).parent.mkdir(parents=True, exist_ok=True)
            (rootfs / rel).write_text(text)
        python = tmp / "rt" / "python"
        python.write_text(FAKE_RUNTIME_PYTHON)
        python.chmod(0o755)
        env_file = tmp / "rt" / "runtime.env"
        env_file.write_text(f"export RT_ROOTFS='{rootfs}'\nexport {home}='{rootfs}/root'\n"
                            f"export CCACHE_DIR='{rootfs}/root/.cache/ccache'\nexport RT_PYTHON='{python}'\n")
        return rootfs

    def snapshot(self, root: Path) -> dict[str, tuple[int, int]]:
        return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(root.rglob("*"))}

    def start(self, tmp: Path, **extra: str) -> dict[str, str]:
        env = {**os.environ, "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "1", "GPU_IDS": "0",
               "RECIPE_CONC": "1", "SGLANG_ENV_FILE": str(tmp / "rt" / "runtime.env"),
               "FAKE_PKG": str(tmp / "rt" / "rootfs" / "pkg"), "FAKE_ENV_OUT": str(tmp / "env.out"), **extra}
        for name in ("RECIPE_STATE_DIR", "AITER_JIT_DIR", "FLYDSL_RUNTIME_CACHE_DIR", "RUSTUP_HOME", "CARGO_HOME"):
            if name not in extra:
                env.pop(name, None)
        done = subprocess.run(["bash", str(RECIPES / "sglang-dspark5-tp2.sh")], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.stderr = done.stderr
        return dict(line.split("=", 1) for line in (tmp / "env.out").read_text().splitlines() if "=" in line)

    def test_off_keeps_the_runtime_env(self) -> None:
        for home in ("RT_HOME", "HOME"):
            with self.subTest(home=home), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                rootfs = self.runtime(tmp, home)
                env = self.start(tmp, HOME=str(tmp / "caller"))
                # the toolkit's runtime.env leaves the caller's HOME; an older one's HOME is the image's
                self.assertEqual(env["HOME"], str(tmp / "caller") if home == "RT_HOME" else f"{rootfs}/root")
                self.assertNotIn("AITER_JIT_DIR", env)
                self.assertNotIn("recipe: state:", self.stderr)

    def test_on_seeds_once_and_reads_the_runtime_only(self) -> None:
        for home in ("RT_HOME", "HOME"):
            with self.subTest(home=home), tempfile.TemporaryDirectory() as name:
                self.seeds_once(Path(name), home)

    def seeds_once(self, tmp: Path, home: str) -> None:
        if True:
            rootfs = self.runtime(tmp, home)
            before = self.snapshot(tmp / "rt")
            state = tmp / "state"
            env = self.start(tmp, RECIPE_STATE_DIR=str(state))
            self.assertEqual(self.snapshot(tmp / "rt"), before)  # the runtime is only read
            for var, rel in (("HOME", "home"), ("XDG_CACHE_HOME", "home/.cache"), ("AITER_JIT_DIR", "aiter-jit"),
                             ("FLYDSL_RUNTIME_CACHE_DIR", "flydsl-cache"), ("CCACHE_DIR", "ccache"),
                             ("CARGO_HOME", "cargo"), ("TRITON_CACHE_DIR", "triton"), ("VLLM_CONFIG_ROOT", "vllm-config")):
                self.assertEqual(env[var], f"{state}/{rel}", var)
                self.assertTrue((state / rel).is_dir(), rel)
            self.assertEqual(env["RUSTUP_HOME"], f"{rootfs}/root/.rustup")
            for rel in ("home/.cache/sglang/jit/gfx950/k.so", "home/.cache/sglang/rust_extensions/artifacts/a.so",
                        "home/.cache/tvm-ffi/addon.so", "home/.tilelang/cache/k", "aiter-jit/module_x.so",
                        "aiter-jit/__init__.py", "flydsl-cache/f.bin"):
                self.assertTrue((state / rel).is_file(), rel)
            for rel in ("home/.cargo", "home/.rustup", "home/.cache/ccache", "home/.cache/sglang/rust_extensions/targets",
                        "aiter-jit/build", "aiter-jit/flydsl_cache"):
                self.assertFalse((state / rel).exists(), rel)
            # a later start reuses the state: no second seed over what the engines wrote
            (state / "aiter-jit" / "module_x.so").write_text("rebuilt")
            self.start(tmp, RECIPE_STATE_DIR=str(state))
            self.assertEqual((state / "aiter-jit" / "module_x.so").read_text(), "rebuilt")
            self.assertNotIn("seeded", self.stderr)
            self.assertEqual(self.snapshot(tmp / "rt"), before)


class IncludeShimStartTest(unittest.TestCase):
    """An image runtime whose Python is multiarch (rootfs usr/include/python3.X/pyconfig.h includes
    <x86_64-linux-gnu/python3.X/pyconfig.h>, which the image's gcc looks for in the host's /usr/include): the start
    path links rootfs's multiarch header directory into an include shim (RECIPE_STATE_DIR/include-shim, else below
    TMPDIR) and puts it first on CPATH, reading the runtime only; nothing when no CPATH entry lacks it, and nothing in
    the --print-argv record. RECIPE_TEST_VLLM_RUNTIME=<an unpacked vLLM image runtime> also compiles `#include
    <Python.h>` with that runtime's gcc under the shim, as Triton's launcher build does (CPU only)."""

    def runtime(self, tmp: Path, version: str = "3.14") -> Path:
        rootfs = tmp / "rt" / "rootfs"
        include = rootfs / "usr" / "include"
        (include / f"python{version}").mkdir(parents=True)
        (include / f"python{version}" / "pyconfig.h").write_text(f"#include <x86_64-linux-gnu/python{version}/pyconfig.h>\n")
        (include / "x86_64-linux-gnu" / f"python{version}").mkdir(parents=True)
        (include / "x86_64-linux-gnu" / f"python{version}" / "pyconfig.h").write_text("#define PY_MULTIARCH 1\n")
        python = tmp / "rt" / "python"
        python.write_text(FAKE_RUNTIME_PYTHON)
        python.chmod(0o755)
        (tmp / "rt" / "runtime.env").write_text(f"export RT_ROOTFS='{rootfs}'\nexport HOME='{rootfs}/root'\n"
                                                f"export RT_PYTHON='{python}'\n")
        (tmp / "pkg").mkdir()
        return rootfs

    def start(self, tmp: Path, **extra: str) -> dict[str, str]:
        env = {**os.environ, "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "1", "GPU_IDS": "0",
               "RECIPE_CONC": "1", "VLLM_ENV_FILE": str(tmp / "rt" / "runtime.env"), "TMPDIR": str(tmp / "tmp"),
               "FAKE_PKG": str(tmp / "pkg"), "FAKE_ENV_OUT": str(tmp / "env.out"), **extra}
        (tmp / "tmp").mkdir(exist_ok=True)
        for name in ("RECIPE_STATE_DIR", "CPATH", "RT_ROOTFS"):
            if name not in extra:
                env.pop(name, None)
        done = subprocess.run(["bash", str(RECIPES / "vllm-dspark5-tp2.sh")], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.stderr = done.stderr
        return dict(line.split("=", 1) for line in (tmp / "env.out").read_text().splitlines() if "=" in line)

    def snapshot(self, root: Path) -> dict[str, tuple[int, int]]:
        return {str(p.relative_to(root)): (p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(root.rglob("*"))}

    def test_state_dir_holds_the_shim_and_cpath_names_it_first(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            rootfs = self.runtime(tmp)
            before = self.snapshot(tmp / "rt")
            state = tmp / "state"
            env = self.start(tmp, RECIPE_STATE_DIR=str(state), CPATH="/opt/other")
            self.assertEqual(env["CPATH"], f"{state}/include-shim:/opt/other")
            link = state / "include-shim" / "x86_64-linux-gnu" / "python3.14"
            self.assertTrue(link.is_symlink())
            self.assertEqual(os.readlink(link), f"{rootfs}/usr/include/x86_64-linux-gnu/python3.14")
            self.assertTrue((link / "pyconfig.h").is_file())
            self.assertIn(f"recipe: include shim: CPATH={state}/include-shim:/opt/other (x86_64-linux-gnu/python3.14 -> "
                          f"{rootfs}/usr/include)", self.stderr)
            self.assertEqual(self.snapshot(tmp / "rt"), before)  # the runtime is only read
            env = self.start(tmp, RECIPE_STATE_DIR=str(state))  # a later start reuses the link
            self.assertEqual(env["CPATH"], f"{state}/include-shim")

    def test_without_state_dir_the_shim_is_below_tmpdir(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.runtime(tmp)
            env = self.start(tmp)
            shim = Path(env["CPATH"])
            self.assertEqual(shim.parent, tmp / "tmp")
            self.assertTrue(shim.name.startswith("recipe-include-shim."))
            self.assertTrue((shim / "x86_64-linux-gnu" / "python3.14" / "pyconfig.h").is_file())

    def test_a_cpath_that_already_provides_the_headers_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            rootfs = self.runtime(tmp)
            env = self.start(tmp, RECIPE_STATE_DIR=str(tmp / "state"), CPATH=f"{rootfs}/usr/include")
            self.assertEqual(env["CPATH"], f"{rootfs}/usr/include")
            self.assertNotIn("include shim", self.stderr)
            self.assertFalse((tmp / "state" / "include-shim").exists())

    def test_a_runtime_without_multiarch_headers_gets_no_shim(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            rootfs = self.runtime(tmp)
            import shutil
            shutil.rmtree(rootfs / "usr" / "include" / "x86_64-linux-gnu")
            env = self.start(tmp)
            self.assertNotIn("CPATH", env)
            self.assertNotIn("include shim", self.stderr)
            self.assertEqual(list((tmp / "tmp").iterdir()), [])

    def test_the_record_does_not_name_the_shim(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.runtime(tmp)
            done = print_argv("vllm-dspark5-dep8.sh", RECIPE_CONC="1024", VLLM_ENV_FILE=str(tmp / "rt" / "runtime.env"),
                              RECIPE_STATE_DIR=str(tmp / "state"))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("include-shim", done.stdout)
            self.assertNotIn("CPATH", done.stdout)
            self.assertFalse((tmp / "state").exists())

    @unittest.skipUnless(os.environ.get("RECIPE_TEST_VLLM_RUNTIME"), "set RECIPE_TEST_VLLM_RUNTIME to an unpacked image runtime")
    def test_the_image_gcc_compiles_python_h_under_the_shim(self) -> None:
        runtime = Path(os.environ["RECIPE_TEST_VLLM_RUNTIME"])
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp / "pkg").mkdir()
            (tmp / "tmp").mkdir()
            python = tmp / "python"
            python.write_text(FAKE_RUNTIME_PYTHON)
            python.chmod(0o755)
            env = self.start(tmp, VLLM_ENV_FILE=str(runtime / "runtime.env"), VLLM_PYTHON=str(python),
                             RECIPE_STATE_DIR=str(tmp / "state"))
            rootfs = env["RT_ROOTFS"].rstrip("/")
            version = env.get("PYTHON_VERSION") or next(p.name for p in (Path(rootfs) / "usr" / "include").glob("python3*"))
            version = version if version.startswith("python") else f"python{version}"
            source = tmp / "probe.c"
            source.write_text("#include <Python.h>\nint probe(void) { return PY_MAJOR_VERSION; }\n")
            gcc = f"{rootfs}/usr/bin/gcc"
            argv = [gcc, str(source), "-shared", "-fPIC", f"-I{rootfs}/usr/include/{version}", "-o", str(tmp / "probe.so")]
            base = {k: v for k, v in env.items() if k != "CPATH"}  # the engine's environment, as Triton's build sees it
            without = subprocess.run(argv, env=base, text=True, capture_output=True)
            self.assertNotEqual(without.returncode, 0)
            self.assertIn("pyconfig.h", without.stderr)
            shimmed = subprocess.run(argv, env={**base, "CPATH": env["CPATH"]}, text=True, capture_output=True)
            self.assertEqual(shimmed.returncode, 0, shimmed.stderr)


class SupervisorTest(unittest.TestCase):
    def start(self, tmp: Path, script: str = "vllm-dspark5-dp2.sh", **extra: str) -> subprocess.Popen:
        mori = tmp / "mori"
        mori.mkdir()
        server = mori / "umbp_standalone_server"
        server.write_text(
            "#!/usr/bin/env bash\necho \"umbp $1 capacity=$UMBP_DRAM_CAPACITY\" >> \"$FAKE_LOG\"\n"
            "echo '[StandaloneServer] listening'\nexec sleep 300\n"
        )
        server.chmod(0o755)
        python = tmp / "python"
        python.write_text(FAKE_PYTHON)
        python.chmod(0o755)
        self.port = free_port()
        env = {**os.environ, "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": str(self.port),
               "RECIPE_ENGINE_PORT": str(free_port()), "GPU_IDS": "6,7", "RECIPE_CONC": "256",
               "RECIPE_UMBP_DIR": str(tmp / "u"), "RECIPE_UMBP_DRAM_BYTES": "4096", "VLLM_PYTHON": str(python),
               "VLLM_ROUTER_PATH": "/opt/router", "FAKE_LOG": str(tmp / "log"), "FAKE_MORI": str(mori),
               "FAKE_CALLER_PRELOAD": os.environ.get("LD_PRELOAD", ""), **extra}
        if "RT_ROOTFS" not in extra:
            env.pop("RT_ROOTFS", None)
        return subprocess.Popen(["bash", str(RECIPES / script)], env=env, start_new_session=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def wait_for(self, path: Path, text: str, seconds: float = 30) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if path.is_file() and text in path.read_text():
                return
            time.sleep(0.2)
        self.fail(f"{text!r} not in {path}: {path.read_text() if path.is_file() else 'missing'}")

    def group_alive(self, pgid: int) -> bool:
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False

    def test_service_engine_router_start_in_order_and_stop_with_the_group(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            proc = self.start(tmp)
            try:
                self.wait_for(tmp / "log", "router PYTHONPATH=/opt/router")
                self.wait_for(tmp / "log", "engine ")
                lines = (tmp / "log").read_text().splitlines()
                # the service first; vllm-router starts beside the engine (it waits for its workers itself)
                self.assertTrue(lines[0].startswith(f"umbp unix://{tmp}/u/standalone.grpc.sock capacity=4096"), lines)
                self.assertEqual(len(lines), 3, lines)
                os.killpg(proc.pid, signal.SIGINT)              # manage_server.py stop: SIGINT to the group
                proc.wait(timeout=30)
                deadline = time.monotonic() + 10
                while self.group_alive(proc.pid) and time.monotonic() < deadline:
                    time.sleep(0.2)
                self.assertFalse(self.group_alive(proc.pid), "children outlived the stop")
                self.assertEqual(proc.returncode, 143)
            finally:
                if self.group_alive(proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertIn("recipe-resolved {", out)

    def test_engine_wrap_prefixes_the_engine_only(self) -> None:
        """VLLM_ENGINE_WRAP (e.g. the toolkit's profiling/prof.sh trace) runs before the engine's Python, never before
        the UMBP service or the router."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            wrap = tmp / "wrap"
            wrap.write_text('#!/usr/bin/env bash\necho "wrap $1 $3 $4" >> "$FAKE_LOG"\nshift\nexec "$@"\n')
            wrap.chmod(0o755)
            proc = self.start(tmp, VLLM_ENGINE_WRAP=f"{wrap} trace")
            try:
                self.wait_for(tmp / "log", "engine ")
                self.wait_for(tmp / "log", "router PYTHONPATH=/opt/router")
                lines = (tmp / "log").read_text().splitlines()
                wraps = [l for l in lines if l.startswith("wrap ")]
                self.assertEqual(wraps, [f"wrap trace -m vllm.entrypoints.cli.main"], lines)
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=30)
            finally:
                if self.group_alive(proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertIn(f"recipe: engine wrap: {wrap} trace", out)

    def test_frontend_env_reaches_the_router_only_with_the_runtime_root(self) -> None:
        """DEP8's router environment (RECIPE_FRONTEND_ENV): @RT_ROOTFS@ becomes the runtime's root, the router gets
        LD_PRELOAD and LISTEN_BACKLOG_MIN, the engine neither; an LD_PRELOAD naming no file ends the start before
        anything starts."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            shim = tmp / "rootfs" / "opt" / "dsv41f" / "lib" / "listen_backlog_shim.so"
            shim.parent.mkdir(parents=True)
            shim.write_bytes(b"")
            proc = self.start(tmp, "vllm-dspark5-dep8.sh", RT_ROOTFS=f"{tmp}/rootfs/")
            try:
                self.wait_for(tmp / "log", "router PYTHONPATH=/opt/router")
                self.wait_for(tmp / "log", "engine ")
                lines = (tmp / "log").read_text().splitlines()
                self.assertIn(f"router PYTHONPATH={router_pythonpath()} LD_PRELOAD={shim} LISTEN_BACKLOG_MIN=4096", lines)
                engine = [line for line in lines if line.startswith("engine ")]
                self.assertEqual(len(engine), 1, lines)
                self.assertNotIn("LD_PRELOAD", engine[0])
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=30)
            finally:
                if self.group_alive(proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertIn(f"recipe: frontend: LD_PRELOAD={shim} LISTEN_BACKLOG_MIN=4096 ", out)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            proc = self.start(tmp, "vllm-dspark5-dep8.sh", RT_ROOTFS=f"{tmp}/none")
            try:
                proc.wait(timeout=30)
            finally:
                if self.group_alive(proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertEqual(proc.returncode, 1)
            self.assertIn(f"recipe: frontend LD_PRELOAD names no file: {tmp}/none/opt/dsv41f/lib/listen_backlog_shim.so",
                          out)
            self.assertFalse((tmp / "log").exists())             # neither engine nor router started

    def test_a_child_that_exits_ends_the_recipe_with_its_status(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            proc = self.start(tmp, FAKE_ENGINE_EXIT="7")
            try:
                proc.wait(timeout=60)
                deadline = time.monotonic() + 10
                while self.group_alive(proc.pid) and time.monotonic() < deadline:
                    time.sleep(0.2)
                self.assertEqual(proc.returncode, 7)
                self.assertFalse(self.group_alive(proc.pid))
            finally:
                if self.group_alive(proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()



# A layout of the shared part alone (no engine's common file): two recipe_service_add sidecars (one ready on a port,
# one on a log line, with a preamble), a command frontend (RECIPE_FRONTEND_EXEC=1) and a recorded deviation.
SERVICES_LAYOUT = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    source "$COMMON"
    RECIPE_MODEL_NAME=test
    RECIPE_ENGINE=FAKE
    RECIPE_PORT_FLAG=--port
    recipe_base_argv() { RECIPE_ARGV=(-m engine --model "$MODEL_PATH"); RECIPE_ENV=(E=1); }
    recipe_synthetic_acceptance() { :; }
    recipe_conc_overrides() {
      recipe_service_add first port:"$SVC_PORT" 30 "" "$SVC_DIR/first.log" -- S1=a -- \\
        @ENGINE_PYTHON@ first "$SVC_PORT"
      recipe_service_add second 'log:^second ready' 30 'echo "preamble $S2" >> "$FAKE_LOG"' "$SVC_DIR/second.log" \\
        -- S2=b -- @ENGINE_PYTHON@ second @RT_ROOTFS@/x
      RECIPE_FRONTEND=(@ENGINE_PYTHON@ frontend)
      RECIPE_FRONTEND_EXEC=1
      RECIPE_FRONTEND_WAIT=1
      RECIPE_VARIANT=(transport=tcp)
    }
    recipe_main "${BASH_SOURCE[0]}" "$@"
    """
)

# Its stand-in Python: `first PORT` listens on PORT, `second` logs its line, `frontend` and `-m engine` answer HTTP.
SERVICES_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    port=""; prev=""; for a in "$@"; do [[ $prev == --port ]] && port=$a; prev=$a; done
    serve() {
      exec python3 -c 'import http.server, sys
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def log_message(self, *a): pass
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()' "$1"
    }
    case $1 in
      first) echo "first S1=$S1 E=${E:-}" >> "$FAKE_LOG"; serve "$2" ;;
      second) echo "second S2=$S2 S1=${S1:-} $2" >> "$FAKE_LOG"; echo "second ready"; exec sleep 300 ;;
      frontend) echo "frontend $*" >> "$FAKE_LOG"; serve "$port" ;;
      -m) echo "engine $port E=$E S1=${S1:-}" >> "$FAKE_LOG"; serve "$port" ;;
    esac
    echo "unknown $*" >> "$FAKE_LOG"; exit 9
    """
)


class ServicesTest(unittest.TestCase):
    """reference-recipe-common.sh's recipe_service_add sidecars, command frontend and RECIPE_VARIANT."""

    def setup_layout(self, tmp: Path) -> dict[str, str]:
        (tmp / "layout").mkdir()
        layout = tmp / "layout" / "fake-dspark5-svc.sh"
        layout.write_text(SERVICES_LAYOUT)
        python = tmp / "python"
        python.write_text(SERVICES_PYTHON)
        python.chmod(0o755)
        self.port = free_port()
        env = {**os.environ, "COMMON": str(RECIPES.parent / "reference-recipe-common.sh"), "MODEL_PATH": "/m",
               "SERVER_HOST": "127.0.0.1", "SERVER_PORT": str(self.port), "RECIPE_ENGINE_PORT": str(free_port()),
               "SVC_PORT": str(free_port()), "SVC_DIR": str(tmp / "svc"), "FAKE_PYTHON": str(python),
               "FAKE_LOG": str(tmp / "log"), "GPU_IDS": "0", "RT_ROOTFS": f"{tmp}/rootfs/"}
        self.layout = layout
        return env

    def test_record_names_each_service_the_exec_frontend_and_the_deviation(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            env = self.setup_layout(tmp)
            done = subprocess.run(["bash", str(self.layout), "--print-argv"], env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            rec = json.loads(done.stdout.splitlines()[-1])
            self.assertEqual(rec["variant"]["transport"], "tcp")
            self.assertTrue(rec["variant_id"].endswith(",transport=tcp"), rec["variant_id"])
            self.assertEqual([s["name"] for s in rec["services"]], ["first", "second"])
            first, second = rec["services"]
            self.assertEqual(first, {"name": "first", "argv": ["@ENGINE_PYTHON@", "first", env["SVC_PORT"]],
                                     "env": {"S1": "a"}, "ready": f"port:{env['SVC_PORT']}", "timeout": 30,
                                     "preamble": "", "log": f"{tmp}/svc/first.log"})
            self.assertEqual(second["ready"], "log:^second ready")
            self.assertEqual(second["preamble"], 'echo "preamble $S2" >> "$FAKE_LOG"')
            self.assertEqual(rec["frontend"]["argv"][:2], ["@ENGINE_PYTHON@", "frontend"])
            self.assertTrue(rec["frontend"]["exec"])
            self.assertIsNone(rec["service"])

    def test_services_start_in_order_before_the_engine_and_stop_with_the_group(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            env = self.setup_layout(tmp)
            proc = subprocess.Popen(["bash", str(self.layout)], env=env,
                                    start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            log = tmp / "log"
            try:
                SupervisorTest.wait_for(self, log, "frontend ")
                lines = log.read_text().splitlines()
                # first (on its port), then second (its preamble in its own shell, then its log line), the engine, and
                # the command frontend once the engine answers; each service sees only its own environment
                self.assertEqual(lines[0], "first S1=a E=")
                self.assertEqual(lines[1], "preamble b")
                self.assertEqual(lines[2], f"second S2=b S1= {tmp}/rootfs/x")
                self.assertEqual(lines[3], f"engine {env['RECIPE_ENGINE_PORT']} E=1 S1=")
                self.assertTrue(lines[4].startswith("frontend frontend --worker-urls"), lines)
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=30)
                deadline = time.monotonic() + 10
                while SupervisorTest.group_alive(self, proc.pid) and time.monotonic() < deadline:
                    time.sleep(0.2)
                self.assertFalse(SupervisorTest.group_alive(self, proc.pid), "children outlived the stop")
                self.assertEqual(proc.returncode, 143)
            finally:
                if SupervisorTest.group_alive(self, proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertIn("recipe: service first ready after", out)
            self.assertIn("recipe: service second ready after", out)

    def test_a_service_that_exits_before_ready_ends_the_start(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            env = self.setup_layout(tmp)
            self.layout.write_text(SERVICES_LAYOUT.replace("'log:^second ready'", "'log:^never'").replace(
                "exec sleep 300", "exit 3"))
            (tmp / "python").write_text(SERVICES_PYTHON.replace('echo "second ready"; exec sleep 300', "exit 3"))
            proc = subprocess.Popen(["bash", str(self.layout)], env={**env, "FAKE_PYTHON": str(tmp / "python")},
                                    start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                proc.wait(timeout=60)
                deadline = time.monotonic() + 10
                while SupervisorTest.group_alive(self, proc.pid) and time.monotonic() < deadline:
                    time.sleep(0.2)
                self.assertEqual(proc.returncode, 1)
                self.assertFalse(SupervisorTest.group_alive(self, proc.pid))
            finally:
                if SupervisorTest.group_alive(self, proc.pid):
                    os.killpg(proc.pid, signal.SIGKILL)
                out = proc.communicate()[0] if proc.stdout else ""
            self.assertIn("recipe: service second exited before ready", out)
            self.assertNotIn("engine ", (tmp / "log").read_text())



# InferenceX 2948ce28a40aaf9fd9207ad9e370989c19fd2d48 agentic.yaml (dsv41flash/atom/mi355x-fp4-mtp): base.roles.agg.args
# merged with &dep8_agg's args, as srt-slurm's AtomBackend passes them (--key value; true a bare flag), and
# &dep8_env over base.roles.agg.env with srt-slurm's format_map ({{...}} -> {...}) and @fabric.rdma-gid-index = 1.
ATOM_DEP8_ARGS = {
    "--served-model-name": "deepseek-ai/DeepSeek-V4.1-Flash", "--trust-remote-code": None, "--kv_cache_dtype": "fp8",
    "--index-cache-dtype": "fp4", "--gpu-memory-utilization": "0.9", "--max-num-batched-tokens": "16384",
    "--attn-prefill-chunk-size": "16384", "--enable_prefix_caching": None, "--block-size": "16",
    "--state-checkpoint-interval-tokens": "8192", "--level": "3", "--cudagraph-mode": "FULL",
    "--cudagraph-capture-sizes": "[" + ",".join(str(n) for n in [*range(1, 49), 56, 64, 72, 80, 96, 128]) + "]",
    "--method": "dspark", "--num-speculative-tokens": "5", "--tool-call-parser": "dsml_v41",
    "--timeout-keep-alive": "900", "--enable-dp-attention": None, "--enable-expert-parallel": None,
    "--moe-backend": "mega", "--prefill-admit-policy": "adaptive", "--api-server-count": "4",
    "--dp-load-balance": "share_cache", "--dp-share-cache-lockstep": None, "--enable-eplb": None,
    "--eplb-config": '{"num_redundant_experts":0,"load_window_size":200,"rebalance_interval":800,'
                     '"rebalance_layers_per_chunk":4}',
}
ATOM_STORE_CONFIG = ('{"mooncake_store.master":"127.0.0.1:26051","mooncake_store.metadata":'
                     '"http://127.0.0.1:26080/metadata","mooncake_store.protocol":"%s","mooncake_store.load_pool_mib":1024,'
                     '"mooncake_store.save_pool_mib":256}')
ATOM_DEP8_ENV = {
    "OMP_NUM_THREADS": "4", "ATOM_NUMA_BIND": "0", "ATOM_DISABLE_MMAP": "true", "AITER_LOG_LEVEL": "WARNING",
    "GPU_MAX_HW_QUEUES": "5", "MORI_SHMEM_HEAP_SIZE": "16G", "ATOM_DP_SESSION_AFFINITY": "0",
    "ATOM_DP_LB_REQ_EQUIV": "512", "ATOM_ENABLE_PREFILL_DELAYER": "1", "ATOM_PREFILL_DECODE_INTERVAL": "0",
    "ATOM_FRONTEND_PREFIX_HASH": "1", "ATOM_DP_LM_HEAD_MODE": "off", "ATOM_PRELOAD": "0",
    "ATOM_KV_OFFLOAD": "mooncake_store", "ATOM_KV_OFFLOAD_EXTRA_CONFIG": ATOM_STORE_CONFIG % "rdma",
    "MOONCAKE_DISABLE_HIP_DMABUF": "0", "MC_NUM_QP_PER_EP": "1", "MC_MAX_MR_SIZE": "1073741824", "MC_GID_INDEX": "1",
    "MC_ENABLE_DEST_DEVICE_AFFINITY": "1", "OFFLOAD_MIN_LOAD_TOKENS": "512", "OFFLOAD_MIN_SAVE_TOKENS": "512",
    "OFFLOAD_MAX_PENDING_SAVES": "8", "AITER_MEGA_SHARED_IN": "1", "ATOM_GRAPH_SIDE_STREAMS": "0",
    # srt-slurm's worker environment and the mi355x-amds cluster's
    "HEAD_NODE_IP": "10.0.0.7", "ATOM_HOST_IP": "10.0.0.7", "MORI_RDMA_TC": "104",
}
ATOM_MC_ENV = {"HIP_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": "-1", "MC_NUM_QP_PER_EP": "1", "MC_GID_INDEX": "1"}
NUMA_EXEC = "@RT_ROOTFS@/app/ATOM/.github/scripts/atomesh/numa_exec.py"


def atom_owner(node: int, protocol: str = "rdma") -> list[str]:
    devices = ["--device_names=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7"] if protocol == "rdma" else []
    return ["@ENGINE_PYTHON@", NUMA_EXEC, str(node), "mooncake_client", "--host=10.0.0.7", f"--port={26052 + node}",
            "--master_server_address=127.0.0.1:26051", "--metadata_server=http://127.0.0.1:26080/metadata",
            f"--protocol={protocol}", *devices, "--global_segment_size=274877906944", "--local_buffer_size=0",
            "--threads=4"]


def atom_record(**extra: str) -> dict:
    return record("atom-dspark5-dep8.sh", RECIPE_NODE_IP="10.0.0.7", RECIPE_MOONCAKE_DIR="/mc", **extra)


class AtomDep8RecipeTest(unittest.TestCase):
    """atom-dspark5-dep8.sh: InferenceX 2948ce28's override_dep8_c256/c512 as srt-slurm runs them, and its opt-ins."""

    def test_published_argv_env_services_and_frontend_at_256_and_512(self) -> None:
        for conc in ("256", "512"):
            with self.subTest(conc=conc):
                rec = atom_record(RECIPE_CONC=conc)
                argv = rec["argv"]
                self.assertEqual(argv[:4], ["-m", "atom.entrypoints.openai_server", "--model", "/m"])
                got = flags(argv)
                self.assertEqual({k: v for k, v in got.items() if k not in ("--model", "--host", "--server-port")},
                                 ATOM_DEP8_ARGS)
                self.assertEqual(argv[argv.index("-tp") + 1], "8")
                self.assertEqual(argv[-4:], ["--host", "127.0.0.1", "--server-port", "40872"])
                self.assertEqual(rec["env"], ATOM_DEP8_ENV)
                self.assertEqual(rec["variant"], {"conc": conc, "synthetic_acceptance": "off", "data_parallel_size": 8})
                self.assertEqual(rec["variant_id"], f"conc={conc},al=off")
                self.assertEqual((rec["engine"], rec["layout"]), ("atom", "dep8"))
                self.assertEqual(rec["metrics_url"], "http://127.0.0.1:40872/metrics")
                self.assertTrue(rec["raise_memlock"])
                self.assertEqual(rec["frontend"], {
                    "argv": ["atomesh", "launch", "--worker-urls", "http://127.0.0.1:40872", "--host", "127.0.0.1",
                             "--port", "40871", "--backend", "atom", "--prometheus-port", "40873"],
                    "pythonpath": None, "wait_for_engine": True, "port": 40871, "exec": True})
                master, owner0, owner1 = rec["services"]
                self.assertEqual(master, {
                    "name": "mc-master", "ready": "port:26051", "timeout": 300, "preamble": "", "log": "/mc/mc-master.log",
                    "env": ATOM_MC_ENV,
                    "argv": ["@ENGINE_PYTHON@", NUMA_EXEC, "1", "mooncake_master", "--rpc_port=26051",
                             "--rpc_thread_num=32", "--enable_http_metadata_server=true",
                             "--http_metadata_server_host=0.0.0.0", "--http_metadata_server_port=26080",
                             "--metrics_port=26090", "--default_kv_lease_ttl=10000",
                             "--eviction_high_watermark_ratio=0.90", "--eviction_ratio=0.05",
                             "--allocation_strategy=random", "--memory_allocator=offset", "--client_ttl=10"]})
                for node, owner in ((0, owner0), (1, owner1)):
                    self.assertEqual(owner, {
                        "name": f"mc-owner-numa{node}", "ready": "log:Starting real client service", "timeout": 1800,
                        "preamble": 'ulimit -l unlimited 2>/dev/null || ulimit -S -l "$(ulimit -H -l)"',
                        "log": f"/mc/mc-owner-numa{node}.log",
                        "env": {**ATOM_MC_ENV, "GLIBC_TUNABLES": "glibc.malloc.hugetlb=1",
                                "MC_MAX_MR_SIZE": "68719476736", "MC_TCP_BIND_ADDRESS": "10.0.0.7"},
                        "argv": atom_owner(node)})
                self.assertIsNone(rec["service"])

    def test_forced_acceptance_and_ports(self) -> None:
        rec = atom_record(RECIPE_CONC="256", RECIPE_SYNTHETIC_ACCEPTANCE="3.51", RECIPE_ENGINE_PORT="40990",
                          RECIPE_FRONTEND_METRICS_PORT="40991")
        self.assertEqual(flags(rec["argv"])["--spec-decode-acceptance-length"], "3.51")
        self.assertEqual(rec["variant_id"], "conc=256,al=3.51")
        self.assertEqual(rec["frontend"]["argv"][2:4], ["--worker-urls", "http://127.0.0.1:40990"])
        self.assertEqual(rec["frontend"]["argv"][-2:], ["--prometheus-port", "40991"])
        # the Mooncake ports stay InferenceX's whatever the server's
        self.assertEqual([s["argv"][5] for s in rec["services"][1:]], ["--port=26052", "--port=26053"])

    def test_tcp_transport_is_opt_in_and_recorded(self) -> None:
        for conc in ("256", "512"):
            with self.subTest(conc=conc):
                published, tcp = atom_record(RECIPE_CONC=conc), atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp")
                self.assertEqual(published, atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="rdma"))
                self.assertEqual(tcp["variant"]["mooncake_protocol"], "tcp")
                self.assertEqual(tcp["variant_id"], f"conc={conc},al=off,mooncake_protocol=tcp")
                self.assertEqual(tcp["argv"], published["argv"])
                self.assertEqual(tcp["env"], {**ATOM_DEP8_ENV, "ATOM_KV_OFFLOAD_EXTRA_CONFIG": ATOM_STORE_CONFIG % "tcp"})
                self.assertEqual(tcp["services"][0], published["services"][0])
                self.assertEqual([s["argv"] for s in tcp["services"][1:]], [atom_owner(0, "tcp"), atom_owner(1, "tcp")])
                self.assertEqual([s["env"] for s in tcp["services"]], [s["env"] for s in published["services"]])
                self.assertEqual(tcp["frontend"], published["frontend"])

    def test_offload_off_is_opt_in_and_starts_no_store(self) -> None:
        rec = atom_record(RECIPE_CONC="512", RECIPE_KV_OFFLOAD="off")
        self.assertNotIn("services", rec)
        self.assertEqual(rec["variant"]["kv_offload"], "off")
        self.assertEqual(rec["variant_id"], "conc=512,al=off,kv_offload=off")
        env = {k: v for k, v in ATOM_DEP8_ENV.items() if k not in ("ATOM_KV_OFFLOAD", "ATOM_KV_OFFLOAD_EXTRA_CONFIG")}
        self.assertEqual(rec["env"], env)
        got = flags(rec["argv"])
        self.assertEqual(got["--dp-load-balance"], "prefix_spread")
        self.assertNotIn("--dp-share-cache-lockstep", got)
        self.assertEqual({k: v for k, v in got.items() if k not in ("--model", "--host", "--server-port",
                                                                     "--dp-load-balance")},
                         {k: v for k, v in ATOM_DEP8_ARGS.items() if k not in ("--dp-load-balance",
                                                                                "--dp-share-cache-lockstep")})

    def test_engram_uva_off_is_opt_in_and_recorded(self) -> None:
        rec = atom_record(RECIPE_CONC="256", RECIPE_ENGRAM_UVA="off", RECIPE_MOONCAKE_PROTOCOL="tcp")
        self.assertEqual(rec["env"]["ATOM_ENGRAM_UVA"], "0")
        self.assertEqual(rec["variant_id"], "conc=256,al=off,mooncake_protocol=tcp,engram_uva=off")
        self.assertNotIn("ATOM_ENGRAM_UVA", atom_record(RECIPE_CONC="256", RECIPE_ENGRAM_UVA="on")["env"])

    def test_per_step_records_are_opt_in_and_recorded(self) -> None:
        """RECIPE_THROUGHPUT_LOG_STEPS, RECIPE_DEVICE_TIMER and RECIPE_LOG_MORE (atom-dspark5-common.sh
        recipe_log_detail): off by default (argv, environment and record as published, no log_detail); each set adds
        one flag before --host or one engine variable, nothing else of the job, and is recorded as the variant's
        log_detail; together they join with "+"."""
        for conc in ("256", "512"):
            with self.subTest(conc=conc):
                off = atom_record(RECIPE_CONC=conc)
                self.assertNotIn("log_detail", off["variant"])
                self.assertNotIn("--throughput-log-interval-steps", off["argv"])
                self.assertFalse({"ATOM_ENABLE_METRICS_DEVICE_TIMER", "ATOM_LOG_MORE"} & set(off["env"]))
                self.assertEqual(off, atom_record(RECIPE_CONC=conc, RECIPE_THROUGHPUT_LOG_STEPS="off",
                                                  RECIPE_DEVICE_TIMER="off", RECIPE_LOG_MORE="off"))
                same = lambda rec: {k: v for k, v in rec.items() if k not in ("argv", "env", "variant", "variant_id")}  # noqa: E731
                steps = atom_record(RECIPE_CONC=conc, RECIPE_THROUGHPUT_LOG_STEPS="1")
                i = steps["argv"].index("--throughput-log-interval-steps")
                self.assertEqual(steps["argv"][i:i + 3], ["--throughput-log-interval-steps", "1", "--host"])
                self.assertEqual(steps["argv"][:i] + steps["argv"][i + 2:], off["argv"])
                self.assertEqual(steps["env"], off["env"])
                self.assertEqual(steps["variant"], {**off["variant"], "log_detail": "throughput_log_steps=1"})
                self.assertEqual(steps["variant_id"], f"conc={conc},al=off,log=throughput_log_steps=1")
                self.assertEqual(same(steps), same(off))
                timer = atom_record(RECIPE_CONC=conc, RECIPE_DEVICE_TIMER="on")
                self.assertEqual(timer["argv"], off["argv"])
                self.assertEqual(timer["env"], {**off["env"], "ATOM_ENABLE_METRICS_DEVICE_TIMER": "1"})
                self.assertEqual(timer["variant"]["log_detail"], "device_timer")
                self.assertEqual(same(timer), same(off))
                more = atom_record(RECIPE_CONC=conc, RECIPE_LOG_MORE="on")
                self.assertEqual(more["argv"], off["argv"])
                self.assertEqual(more["env"], {**off["env"], "ATOM_LOG_MORE": "1"})
                self.assertEqual(more["variant"]["log_detail"], "log_more")
                every = atom_record(RECIPE_CONC=conc, RECIPE_THROUGHPUT_LOG_STEPS="40", RECIPE_DEVICE_TIMER="on",
                                    RECIPE_LOG_MORE="on", RECIPE_MOONCAKE_PROTOCOL="tcp")
                self.assertEqual(every["variant_id"], f"conc={conc},al=off,log=throughput_log_steps=40+device_timer"
                                 "+log_more,mooncake_protocol=tcp")
                self.assertEqual(every["env"], {**off["env"], "ATOM_ENABLE_METRICS_DEVICE_TIMER": "1",
                                                "ATOM_LOG_MORE": "1",
                                                "ATOM_KV_OFFLOAD_EXTRA_CONFIG": ATOM_STORE_CONFIG % "tcp"})
                self.assertEqual(every["frontend"], off["frontend"])
                self.assertEqual([s["env"] for s in every["services"]], [s["env"] for s in off["services"]])

    def test_store_settings_are_opt_in_and_change_only_their_process(self) -> None:
        """The Mooncake Store's settings (atom-dspark5-dep8.sh header): off by default (the record is the published
        one); each set changes only the process that reads it and is recorded in the variant: the TCP I/O threads
        the engine's and both owners' environment, the lanes a peer the engine's, the object lease the master's
        argv, the transfer pools the engine's ATOM_KV_OFFLOAD_EXTRA_CONFIG."""
        for conc in ("256", "512"):
            with self.subTest(conc=conc):
                tcp = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp")
                self.assertEqual(tcp, atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp",
                                                  RECIPE_MC_TCP_IO_THREADS="off", RECIPE_MC_TCP_LANES_PER_PEER="off",
                                                  RECIPE_MC_KV_LEASE_TTL_MS="off", RECIPE_MOONCAKE_LOAD_POOL_MIB="off",
                                                  RECIPE_MOONCAKE_SAVE_POOL_MIB="off"))
                self.assertNotIn("MC_NUM_TCP_IO_THREADS", tcp["env"])
                self.assertNotIn("MC_TCP_LANES_PER_PEER", tcp["env"])
                same = lambda rec: {k: v for k, v in rec.items() if k not in ("env", "services", "variant",  # noqa: E731
                                                                               "variant_id")}
                base_id = f"conc={conc},al=off,mooncake_protocol=tcp"
                io = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp", RECIPE_MC_TCP_IO_THREADS="8")
                self.assertEqual(io["env"], {**tcp["env"], "MC_NUM_TCP_IO_THREADS": "8"})
                self.assertEqual(io["services"][0], tcp["services"][0])
                for node in (1, 2):
                    self.assertEqual(io["services"][node],
                                     {**tcp["services"][node],
                                      "env": {**tcp["services"][node]["env"], "MC_NUM_TCP_IO_THREADS": "8"}})
                self.assertEqual(io["variant"], {**tcp["variant"], "mc_tcp_io_threads": "8"})
                self.assertEqual(io["variant_id"], base_id + ",mc_tcp_io_threads=8")
                self.assertEqual(same(io), same(tcp))
                lanes = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp", RECIPE_MC_TCP_LANES_PER_PEER="16")
                self.assertEqual(lanes["env"], {**tcp["env"], "MC_TCP_LANES_PER_PEER": "16"})
                self.assertEqual(lanes["services"], tcp["services"])
                self.assertEqual(lanes["variant_id"], base_id + ",mc_tcp_lanes_per_peer=16")
                self.assertEqual(same(lanes), same(tcp))
                lease = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp", RECIPE_MC_KV_LEASE_TTL_MS="60000")
                self.assertEqual(lease["env"], tcp["env"])
                self.assertEqual(lease["services"][1:], tcp["services"][1:])
                argv = tcp["services"][0]["argv"]
                self.assertEqual(lease["services"][0], {**tcp["services"][0], "argv": [
                    "--default_kv_lease_ttl=60000" if a == "--default_kv_lease_ttl=10000" else a for a in argv]})
                self.assertIn("--default_kv_lease_ttl=10000", argv)
                self.assertEqual(lease["variant_id"], base_id + ",mc_kv_lease_ttl_ms=60000")
                self.assertEqual(same(lease), same(tcp))
                pools = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp",
                                    RECIPE_MOONCAKE_LOAD_POOL_MIB="4096", RECIPE_MOONCAKE_SAVE_POOL_MIB="512")
                config = (ATOM_STORE_CONFIG % "tcp").replace('"mooncake_store.load_pool_mib":1024',
                                                             '"mooncake_store.load_pool_mib":4096').replace(
                    '"mooncake_store.save_pool_mib":256', '"mooncake_store.save_pool_mib":512')
                self.assertEqual(pools["env"], {**tcp["env"], "ATOM_KV_OFFLOAD_EXTRA_CONFIG": config})
                self.assertEqual(pools["services"], tcp["services"])
                self.assertEqual(pools["variant_id"], base_id + ",mooncake_load_pool_mib=4096,mooncake_save_pool_mib=512")
                self.assertEqual(same(pools), same(tcp))
                # the lease and the pools are not tied to the transport (a Store's read lease and transfer pool)
                rdma = atom_record(RECIPE_CONC=conc, RECIPE_MC_KV_LEASE_TTL_MS="60000", RECIPE_MOONCAKE_LOAD_POOL_MIB="2048")
                self.assertEqual(rdma["variant_id"], f"conc={conc},al=off,mc_kv_lease_ttl_ms=60000,"
                                 "mooncake_load_pool_mib=2048")
                every = atom_record(RECIPE_CONC=conc, RECIPE_MOONCAKE_PROTOCOL="tcp", RECIPE_MC_TCP_IO_THREADS="8",
                                    RECIPE_MC_TCP_LANES_PER_PEER="16", RECIPE_MC_KV_LEASE_TTL_MS="60000",
                                    RECIPE_MOONCAKE_LOAD_POOL_MIB="4096", RECIPE_ENGRAM_UVA="off")
                self.assertEqual(every["variant_id"], base_id + ",mc_tcp_io_threads=8,mc_tcp_lanes_per_peer=16,"
                                 "mc_kv_lease_ttl_ms=60000,mooncake_load_pool_mib=4096,engram_uva=off")
                self.assertEqual(every["argv"], tcp["argv"])
                self.assertEqual(every["frontend"], tcp["frontend"])

    def test_refusals(self) -> None:
        for extra, text in (
            ({"RECIPE_CONC": "256", "RECIPE_THROUGHPUT_LOG_STEPS": "0"}, "RECIPE_THROUGHPUT_LOG_STEPS must be off or a "
                                                                          "positive integer"),
            ({"RECIPE_CONC": "256", "RECIPE_DEVICE_TIMER": "1"}, "RECIPE_DEVICE_TIMER must be off or on"),
            ({"RECIPE_CONC": "256", "RECIPE_LOG_MORE": "yes"}, "RECIPE_LOG_MORE must be off or on"),
            ({"RECIPE_CONC": "256", "RECIPE_ENGRAM_UVA": "no"}, "on or off"),
            ({"RECIPE_CONC": "128"}, "override_dep8_c256 and override_dep8_c512"),
            ({"RECIPE_CONC": "256", "RECIPE_MOONCAKE_PROTOCOL": "ib"}, "rdma or tcp"),
            ({"RECIPE_CONC": "256", "RECIPE_KV_OFFLOAD": "lmcache"}, "mooncake_store or off"),
            ({"RECIPE_CONC": "256", "RECIPE_KV_OFFLOAD": "off", "RECIPE_MOONCAKE_PROTOCOL": "tcp"}, "starts no Store"),
            ({"RECIPE_CONC": "256", "RECIPE_MC_TCP_IO_THREADS": "8"}, "only with RECIPE_MOONCAKE_PROTOCOL=tcp"),
            ({"RECIPE_CONC": "256", "RECIPE_MC_TCP_LANES_PER_PEER": "8", "RECIPE_MOONCAKE_PROTOCOL": "rdma"},
             "only with RECIPE_MOONCAKE_PROTOCOL=tcp"),
            ({"RECIPE_CONC": "256", "RECIPE_MOONCAKE_PROTOCOL": "tcp", "RECIPE_MC_TCP_IO_THREADS": "33"}, "1 to 32"),
            ({"RECIPE_CONC": "256", "RECIPE_MOONCAKE_PROTOCOL": "tcp", "RECIPE_MC_TCP_IO_THREADS": "0"}, "1 to 32"),
            ({"RECIPE_CONC": "256", "RECIPE_MOONCAKE_PROTOCOL": "tcp", "RECIPE_MC_TCP_LANES_PER_PEER": "17"}, "1 to 16"),
            ({"RECIPE_CONC": "256", "RECIPE_MC_KV_LEASE_TTL_MS": "60s"}, "RECIPE_MC_KV_LEASE_TTL_MS must be off or an"),
            ({"RECIPE_CONC": "256", "RECIPE_MOONCAKE_LOAD_POOL_MIB": "-1"}, "RECIPE_MOONCAKE_LOAD_POOL_MIB must be off"),
            ({"RECIPE_CONC": "256", "RECIPE_KV_OFFLOAD": "off", "RECIPE_MOONCAKE_SAVE_POOL_MIB": "512"},
             "RECIPE_KV_OFFLOAD=off starts no Store"),
            ({"RECIPE_CONC": "256", "RECIPE_KV_OFFLOAD": "off", "RECIPE_MC_KV_LEASE_TTL_MS": "60000"},
             "RECIPE_KV_OFFLOAD=off starts no Store"),
        ):
            with self.subTest(extra=extra):
                done = print_argv("atom-dspark5-dep8.sh", RECIPE_NODE_IP="10.0.0.7", **extra)
                self.assertEqual(done.returncode, 2)
                self.assertIn(text, done.stderr)


# Stand-ins for the ATOM job's processes: the engine's Python (numa_exec.py execs the rest of its words, the engine
# answers HTTP on --server-port), and mooncake_master (listens on its --rpc_port), mooncake_client (logs InferenceX's
# readiness line) and atomesh (answers HTTP on --port) on PATH. Each logs its words and the environment it was given.
ATOM_FAKE_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ $1 == */numa_exec.py ]]; then echo "numa $2 $3" >> "$FAKE_LOG"; shift 2; exec "$@"; fi
    port=""; prev=""; for a in "$@"; do [[ $prev == --server-port ]] && port=$a; prev=$a; done
    echo "engine $port HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES ATOM_KV_OFFLOAD=${ATOM_KV_OFFLOAD:-}" >> "$FAKE_LOG"
    exec "$FAKE_SERVE" "$port"
    """
)
ATOM_FAKE_BIN = {
    "mooncake_master": '#!/usr/bin/env bash\necho "master HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES" >> "$FAKE_LOG"\n'
                       'exec "$FAKE_SERVE" 26051\n',
    "mooncake_client": '#!/usr/bin/env bash\nfor a in "$@"; do case $a in --port=*|--protocol=*) w+=" $a";; esac; done\n'
                       'echo "owner$w memlock=$(ulimit -S -l) bind=$MC_TCP_BIND_ADDRESS" >> "$FAKE_LOG"\n'
                       'echo "I1222 real_client_main.cpp:168] Starting real client service on x:1"\nexec sleep 300\n',
    "atomesh": '#!/usr/bin/env bash\nport=""; prev=""; for a in "$@"; do [[ $prev == --port ]] && port=$a; prev=$a; done\n'
               'echo "atomesh $1 $port" >> "$FAKE_LOG"\nexec "$FAKE_SERVE" "$port"\n',
    "serve": "#!/usr/bin/env python3\nimport http.server, sys\nclass H(http.server.BaseHTTPRequestHandler):\n"
             "    def do_GET(self):\n        self.send_response(200); self.end_headers(); self.wfile.write(b'{}')\n"
             "    def log_message(self, *a): pass\nhttp.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H)"
             ".serve_forever()\n",
}
# The job runs in a network namespace of its own (`unshare -rn`, loopback brought up), so the fixed Mooncake ports
# 26051-26053 of a real ATOM job on the host are never touched.
NETNS = ("import fcntl, os, socket, struct, sys\n"
         "s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
         "fcntl.ioctl(s, 0x8914, struct.pack('16sH14s', b'lo', 0x1 | 0x8 | 0x40, b''))\n"
         "os.execvp(sys.argv[1], sys.argv[1:])\n")


class AtomDep8StartTest(unittest.TestCase):
    """The ATOM job's process group with stand-ins: the Mooncake master, then each owner once the one before it is
    ready, then the engine, then atomesh once the engine answers; a stop of the group stops them all."""

    def setUp(self) -> None:
        if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode != 0:
            self.skipTest("no unprivileged network namespace (unshare -rn)")

    def run_job(self, tmp: Path, **extra: str) -> tuple[list[str], str, int]:
        bindir = tmp / "bin"
        bindir.mkdir()
        for name, text in ATOM_FAKE_BIN.items():
            (bindir / name).write_text(text)
            (bindir / name).chmod(0o755)
        python = tmp / "python"
        python.write_text(ATOM_FAKE_PYTHON)
        python.chmod(0o755)
        numa = tmp / "rootfs" / "app" / "ATOM" / ".github" / "scripts" / "atomesh" / "numa_exec.py"
        numa.parent.mkdir(parents=True)
        numa.write_text("")
        env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1",
               "SERVER_PORT": "40871", "GPU_IDS": "0,1,2,3,4,5,6,7", "RECIPE_CONC": "256", "ATOM_PYTHON": str(python),
               "RT_ROOTFS": f"{tmp}/rootfs/", "RECIPE_NODE_IP": "127.0.0.1", "RECIPE_MOONCAKE_DIR": str(tmp / "mc"),
               "FAKE_LOG": str(tmp / "log"), "FAKE_SERVE": str(bindir / "serve"), **extra}
        env.pop("ATOM_ENV_FILE", None)
        proc = subprocess.Popen(["unshare", "-rn", "python3", "-c", NETNS, "bash",
                                 str(RECIPES / "atom-dspark5-dep8.sh")], env=env, start_new_session=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log = tmp / "log"
        try:
            SupervisorTest.wait_for(self, log, "atomesh launch 40871", seconds=90)
            lines = log.read_text().splitlines()
            os.killpg(proc.pid, signal.SIGTERM)              # manage_server.py stop signals the whole group
            proc.wait(timeout=30)
            deadline = time.monotonic() + 10
            while SupervisorTest.group_alive(self, proc.pid) and time.monotonic() < deadline:
                time.sleep(0.2)
            self.assertFalse(SupervisorTest.group_alive(self, proc.pid), "children outlived the stop")
        finally:
            if SupervisorTest.group_alive(self, proc.pid):
                os.killpg(proc.pid, signal.SIGKILL)
            out = proc.communicate()[0] if proc.stdout else ""
        return lines, out, proc.returncode

    def test_published_and_tcp_start_in_srt_slurm_order_and_stop_with_the_group(self) -> None:
        for protocol in ("rdma", "tcp"):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                lines, out, rc = self.run_job(tmp, RECIPE_MOONCAKE_PROTOCOL=protocol)
                memlock = subprocess.run(["unshare", "-rn", "bash", "-c", "ulimit -S -l"], capture_output=True,
                                         text=True).stdout.strip()
                self.assertEqual(lines, [
                    "numa 1 mooncake_master", "master HIP_VISIBLE_DEVICES=-1",
                    "numa 0 mooncake_client", f"owner --port=26052 --protocol={protocol} memlock={memlock} bind=127.0.0.1",
                    "numa 1 mooncake_client", f"owner --port=26053 --protocol={protocol} memlock={memlock} bind=127.0.0.1",
                    "engine 40872 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ATOM_KV_OFFLOAD=mooncake_store",
                    "atomesh launch 40871"])
                self.assertEqual(rc, 143)
                for name in ("mc-master", "mc-owner-numa0", "mc-owner-numa1"):
                    self.assertIn(f"recipe: service {name} ready after", out)
                self.assertIn("recipe: engine healthy; starting the frontend", out)

    def test_offload_off_starts_no_store(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            lines, out, rc = self.run_job(tmp, RECIPE_KV_OFFLOAD="off")
            self.assertEqual(lines, ["engine 40872 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ATOM_KV_OFFLOAD=",
                                     "atomesh launch 40871"])
            self.assertNotIn("recipe: service", out)

    def test_engine_wrap_prefixes_the_engine_only(self) -> None:
        """ATOM_ENGINE_WRAP (e.g. the toolkit's profiling/prof.sh trace) runs before the engine's Python only: the
        Mooncake master and owners (numa_exec.py under the same Python) and atomesh start unwrapped, in the same order;
        the wrap is logged and the record (recipe-resolved) is the unwrapped job's."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            wrap = tmp / "wrap"
            wrap.write_text('#!/usr/bin/env bash\necho "wrap $1 $3 $4" >> "$FAKE_LOG"\nshift\nexec "$@"\n')
            wrap.chmod(0o755)
            lines, out, rc = self.run_job(tmp, RECIPE_MOONCAKE_PROTOCOL="tcp", ATOM_ENGINE_WRAP=f"{wrap} trace")
            self.assertEqual(lines, [
                "numa 1 mooncake_master", "master HIP_VISIBLE_DEVICES=-1",
                "numa 0 mooncake_client", lines[3], "numa 1 mooncake_client", lines[5],
                "wrap trace -m atom.entrypoints.openai_server",
                "engine 40872 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ATOM_KV_OFFLOAD=mooncake_store",
                "atomesh launch 40871"])
            self.assertEqual(rc, 143)
            self.assertIn(f"recipe: engine wrap: {wrap} trace", out)
            resolved = [l for l in out.splitlines() if l.startswith("recipe-resolved ")]
            self.assertEqual(len(resolved), 1)
            rec = json.loads(resolved[0].split(" ", 1)[1])
            self.assertNotIn(str(wrap), json.dumps(rec))
            self.assertEqual({k: v for k, v in rec.items() if k not in ("recipe", "common")},
                             {k: v for k, v in record("atom-dspark5-dep8.sh", RECIPE_CONC="256", RECIPE_NODE_IP="127.0.0.1",
                                                      RECIPE_MOONCAKE_DIR=str(tmp / "mc"),
                                                      RECIPE_MOONCAKE_PROTOCOL="tcp").items()
                              if k not in ("recipe", "common")})


if __name__ == "__main__":
    unittest.main()
