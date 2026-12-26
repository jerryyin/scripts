"""The toolkit port of amd-tracking's manage_server.py. No GPU, no server.

- amd-tracking's own manage_server tests pass with the port in the original's place (a `git archive` copy of
  the AMD_TRACKING_ROOT checkout with serving/manage_server.py over skills/inference_engine/benchmark/scripts/):
  the port keeps the original's behaviour there.
- From the toolkit, --recipe-root serves this directory's reference recipes: the two serving configurations
  emit jobs that start no `ts`, export AMD_TRACKING_ROOT, scrape the engine's own /metrics with its prefix and
  record the toolkit checkout; an infx-agentic client whose framework is not the recipe's engine is refused.
AMD_TRACKING_ROOT names the amd-tracking checkout (lightseekorg/amd-tracking, 312e8f3099daeebd3105280acee3369d1f104b16
or later); without it every test is skipped.
"""

from __future__ import annotations

import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIGS = HERE / "config" / "deepseek-v4.1-flash"
# amd-tracking's tests of manage_server.py (test_tools.py), as selected for the port's check.
ORIGINAL_TESTS = "server_manager or infx_acceptance or pythonpath or tokenspeed_source or client_stops"

SHORT_TMPDIR_BYTES = 54


def short_tmpdir() -> str:
    """The directory a test makes an emitted job's TMPDIR in: SERVING_TEST_TMPDIR when set, else the caller's TMPDIR
    when it is short (at most SHORT_TMPDIR_BYTES: the round loop's /tmp/lrl-<id> link, inside the worker's write roots),
    else /tmp. The job's SMG_ZMQ_SOCKET_DIR below it (TMPDIR/tmpXXXXXXXX/smg-zmq-PORT, 26 bytes more) must stay within
    the 80 bytes the job allows (r3-gsm8k-pin: dir="/tmp" was outside a worker's write roots)."""
    own = os.environ.get("SERVING_TEST_TMPDIR")
    if own:
        return own
    tmp = tempfile.gettempdir()
    return tmp if len(tmp) <= SHORT_TMPDIR_BYTES else "/tmp"



class ShortTmpdirTest(unittest.TestCase):
    def test_job_tmpdirs_are_made_below_a_short_tmpdir_not_a_fixed_tmp(self) -> None:
        """r3-gsm8k-pin: these tests made the emitted jobs' TMPDIR with tempfile's dir="/tmp", outside a round-loop
        worker's write roots. short_tmpdir() is SERVING_TEST_TMPDIR, else the caller's TMPDIR when at most 54 bytes
        (the round loop's /tmp/lrl-<id> link), else /tmp; neither test file names /tmp as a TemporaryDirectory."""
        import test_manage_server_gsm8k as gsm8k
        saved, env = tempfile.tempdir, os.environ.pop("SERVING_TEST_TMPDIR", None)
        try:
            for short in (short_tmpdir, gsm8k.short_tmpdir):
                tempfile.tempdir = "/tmp/lrl-24ee30c8ce2dc0a5"
                self.assertEqual(short(), "/tmp/lrl-24ee30c8ce2dc0a5")
                tempfile.tempdir = "/root/.local/state/triton-investigations/x/workspace/.tmp"
                self.assertEqual(short(), "/tmp")
                os.environ["SERVING_TEST_TMPDIR"] = "/w/t"
                self.assertEqual(short(), "/w/t")
                del os.environ["SERVING_TEST_TMPDIR"]
        finally:
            tempfile.tempdir = saved
            if env is not None:
                os.environ["SERVING_TEST_TMPDIR"] = env
        for f in ("test_manage_server.py", "test_manage_server_gsm8k.py"):
            self.assertNotIn("TemporaryDirectory(dir=" + '"/tmp")', (HERE / f).read_text())


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class ManageServerPortTest(unittest.TestCase):
    def emit(self, tmp: Path, config: str, *extra: str, root: Path | None = HERE / "recipes") -> subprocess.CompletedProcess:
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        argv = [sys.executable, str(PORT), "run", "--config", str(CONFIGS / config), "--model-path", "/m",
                "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"),
                "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", *extra]
        if root is not None:
            argv += ["--recipe-root", str(root)]
        return subprocess.run(argv, env=env, text=True, capture_output=True)

    def test_reference_configurations_emit_jobs(self) -> None:
        cases = {
            "agentic-vllm-dp2-umbp-c256.json": ("vllm", "smoke-agentic-c256", "vllm-dspark5-dp2.sh", "/health"),
            # The Model Gateway's /health is 200 before its worker registration ends; /readiness waits for it.
            "agentic-sglang-dp2tp2-c64.json": ("sglang", "smoke-agentic-c64", "sglang-dspark5-dp2tp2.sh", "/readiness"),
        }
        for config, (engine, client, recipe, health) in cases.items():
            with self.subTest(config=config), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                done = self.emit(tmp, config, "--client", "smoke", "--client", client)
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual(meta["engine"], engine)
                self.assertEqual(meta["attention_dp"], 2)
                self.assertEqual(Path(meta["recipe"]), HERE / "recipes" / "deepseek-v4.1-flash" / recipe)
                self.assertEqual(meta["recipe_argv"]["metrics_url"], "http://127.0.0.1:32301/metrics")
                agentic = next(c for c in meta["clients"] if c["name"] == client)
                self.assertEqual(agentic["env"]["AIPERF_SERVER_METRICS_URLS"], "http://127.0.0.1:32301/metrics")
                self.assertEqual(agentic["env"]["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"], f"{engine}:")
                self.assertEqual(agentic["env"]["FRAMEWORK"], engine)
                job = (tmp / "job.sh").read_text()
                self.assertNotIn("TS_BIN:?", job)
                self.assertIn(f"# {engine} recipe: it starts no ts", job)
                self.assertIn(f"export AMD_TRACKING_ROOT={Path(AMD).resolve()}", job)
                self.assertIn(f"--measure-repo serving-tools={HERE}", job)
                # the TokenSpeed port's common script beside it is not a reference recipe's tool
                self.assertIn(f"--measure-tool {HERE / 'recipes/deepseek-v4.1-flash'}/{engine}-dspark5-common.sh", job)
                self.assertNotIn("tokenspeed-dspark5-common.sh", job)
                self.assertIn(f"--health-url http://127.0.0.1:32300{health}", job)
                self.assertIn(f"--engine {engine} --output", job)
                self.assertIn(f"exec python3 {PORT} run", job)

    def test_an_engine_hook_is_a_measured_tool(self) -> None:
        """RECIPE_STEP_RECORD=on: the recipe record's engine_pythonpath hook (sitecustomize.py) is a measured tool,
        so the job's TOOL_SUMS checks it; without the switch the job names no hook."""
        hook = HERE / "recipes" / "vllm-step-record" / "sitecustomize.py"
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("vllm-step-record", (tmp / "job.sh").read_text())
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke",
                             "--recipe-env", "RECIPE_STEP_RECORD=on")
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertIn(f"--measure-tool {hook}", job)
            self.assertIn(f"  {hook}\n", job)  # a TOOL_SUMS line
            self.assertEqual(json.loads(done.stdout)["recipe_argv"]["engine_pythonpath"], [str(hook.parent)])

    def test_stall_seconds_reaches_the_emitted_job_only_when_given(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke", "--stall-seconds", "300")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(" --stall-seconds 300.0 ", (tmp / "job.sh").read_text())
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("--stall-seconds", (tmp / "job.sh").read_text())

    def test_an_emitted_job_refuses_to_start_when_a_tool_changed_since(self) -> None:
        """The job runs manage_server.py, gpu_admission.py and the recipe by path in a worktree others may
        commit to: it checks their SHA-256 against the emission's before anything else."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            sums = job.split("<<'TOOL_SUMS'\n", 1)[1].split("TOOL_SUMS\n", 1)[0]
            listed = [line.split("  ", 1)[1] for line in sums.splitlines()]
            self.assertEqual(listed[:2], [str(PORT), str(HERE / "gpu_admission.py")])
            self.assertIn(str(HERE / "recipes" / "deepseek-v4.1-flash" / "vllm-dspark5-dp2.sh"), listed)
            # as emitted the check passes; a changed tool (here: its recorded hash) stops the job, exit 2
            check = subprocess.run(["sha256sum", "--quiet", "-c", "-"], input=sums, text=True, capture_output=True)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
            (tmp / "job.sh").write_text(job.replace(sums.split("  ")[0], "0" * 64, 1))
            run = subprocess.run(["bash", str(tmp / "job.sh")], env={"PATH": os.environ["PATH"], "HIP_VISIBLE_DEVICES": "0,1"},
                                 text=True, capture_output=True, timeout=60)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertIn("a tool changed since this job was emitted", run.stderr)

    def test_vllm_target_configurations_emit_their_blocks_clients_and_host_need(self) -> None:
        """The configurations of InferenceX's vLLM points 448424 (TP2 C=64), 448416 (DP2 C=128), 448419 (DP2 + UMBP
        C=256) and 448422 (DP2 + UMBP C=384) emit a job, all clients: the recipe record is the InferenceX block (agentic.yaml at d490919c),
        the AgentX clients run at the point's concurrency for 600 s and 3600 s with its matrix entry's env, and the
        job passes the configuration's host-memory need: the Engram tables' larger per-rank share (vLLM's DP2
        log: 384,014,094 rows x 264 B) rounded up to 10 MB, plus half the UMBP pool at C=256 and C=384, scope host."""
        engram_rank = 384_014_094 * (256 + 256 // 32)
        engram_need = -(-engram_rank // 10_000_000) * 10_000_000
        router = {"ROUTER_METADATA": '{"name":"vllm-router","version":"0.1.14"}'}
        umbp = {"KV_OFFLOADING": "dram", "KV_OFFLOAD_BACKEND": "umbp",
                "KV_OFFLOAD_BACKEND_METADATA": '{"name":"umbp","version":"1.2.3.post1"}', **router}
        cases = {
            # config: (recipe, conc, attention DP, health/metrics port offset, need per rank, client env)
            "agentic-vllm-tp2-c64.json": ("vllm-dspark5-tp2.sh", 64, 1, 0, engram_need, {"KV_OFFLOADING": "none"}),
            "agentic-vllm-dp2-c128.json": ("vllm-dspark5-dp2.sh", 128, 2, 1, engram_need,
                                           {"KV_OFFLOADING": "none", **router}),
            "agentic-vllm-dp2-umbp-c256.json": ("vllm-dspark5-dp2.sh", 256, 2, 1,
                                                engram_need + 449_000_000_000 // 2, umbp),
            "agentic-vllm-dp2-umbp-c384.json": ("vllm-dspark5-dp2.sh", 384, 2, 1,
                                                engram_need + 449_000_000_000 // 2, umbp),
        }
        self.assertEqual(engram_need, 101_380_000_000)
        for config, (recipe, conc, dp, offset, need, client_env) in cases.items():
            with self.subTest(config=config), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                done = self.emit(tmp, config)
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual((meta["engine"], meta["gpu_count"], meta["attention_dp"]), ("vllm", 2, dp))
                self.assertEqual(Path(meta["recipe"]), HERE / "recipes" / "deepseek-v4.1-flash" / recipe)
                record = meta["recipe_argv"]
                self.assertEqual(record["variant"], {"conc": str(conc), "synthetic_acceptance": "3.51",
                                                     "data_parallel_size": dp})
                argv = record["argv"]
                value = {flag: argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag.startswith("--")}
                spec = json.loads(value["--speculative-config"])
                self.assertEqual((spec["method"], spec["num_speculative_tokens"], spec["rejection_sample_method"],
                                  spec["synthetic_acceptance_length"]), ("dspark", 5, "synthetic", 3.51))
                self.assertEqual(json.loads(value["--engram-config"]), {"cpu_offload": True})
                self.assertEqual((value["--max-cudagraph-capture-size"], value["--max-num-batched-tokens"]),
                                 ("1024", "16384"))
                self.assertNotIn("--max-num-seqs", argv)
                if dp == 1:  # override_tp2_c64: TP2, mono decode on, no router, no UMBP
                    self.assertEqual(value["--tensor-parallel-size"], "2")
                    self.assertIn("--monokernel", argv)
                    for flag in ("--data-parallel-size", "--kv-cache-dtype", "--prefill-schedule-interval"):
                        self.assertNotIn(flag, argv)
                    self.assertFalse(record["frontend"])
                else:  # override_dp2_c128 / override_dp2_umbp_c384
                    self.assertEqual((value["--tensor-parallel-size"], value["--data-parallel-size"],
                                      value["--kv-cache-dtype"], value["--prefill-schedule-interval"]),
                                     ("1", "2", "fp8_e4m3", "11"))
                    self.assertNotIn("--monokernel", argv)
                    self.assertIn("consistent_hash", record["frontend"]["argv"])
                self.assertEqual("--kv-transfer-config" in argv, conc in (256, 384))
                if conc in (256, 384):
                    self.assertEqual(json.loads(value["--kv-transfer-config"])["kv_connector"], "UMBPStoreConnector")
                    self.assertEqual(record["service"]["env"]["UMBP_DRAM_CAPACITY"], "449000000000")
                else:
                    self.assertFalse(record["service"])
                self.assertEqual(record["metrics_url"], f"http://127.0.0.1:{32300 + offset}/metrics")
                self.assertEqual(meta["server_env"]["RECIPE_CONC"], str(conc))
                names = [client["name"] for client in meta["clients"]]
                self.assertEqual(names, ["smoke", "snapshot-first", f"smoke-agentic-c{conc}", f"agentic-c{conc}",
                                         "snapshot-last"])
                job = (tmp / "job.sh").read_text()
                subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                for client, duration in ((f"smoke-agentic-c{conc}", "600"), (f"agentic-c{conc}", "3600")):
                    env = next(c for c in meta["clients"] if c["name"] == client)["env"]
                    expected = {"CONC": str(conc), "DURATION": duration, "TP": "2", "EP_SIZE": "1",
                                "DP_ATTENTION": "true" if dp == 2 else "false", "FRAMEWORK": "vllm",
                                "SPEC_DECODING": "mtp", "GPU_COUNT": "2", "MODEL_PREFIX": "dsv41flash",
                                "PRECISION": "fp4", "AIPERF_REQUIRED_SERVER_METRIC_PREFIX": "vllm:",
                                "AIPERF_SERVER_METRICS_URLS": record["metrics_url"], **client_env}
                    self.assertEqual({k: env.get(k) for k in expected}, expected)
                    if "ROUTER_METADATA" not in client_env:
                        self.assertNotIn("ROUTER_METADATA", env)
                    if client_env["KV_OFFLOADING"] == "none":
                        self.assertNotIn("KV_OFFLOAD_BACKEND", env)
                    self.assertIn(f"--measure '{client}=", job)
                    self.assertIn(f"CONC={conc} ", job)
                self.assertIn(f"--host-memory-need-bytes {need} \\", job)
                self.assertIn("--host-memory-scope host \\", job)
                self.assertIn("--health-url http://127.0.0.1:32300/health", job)
                self.assertIn(f"--attention-dp {dp} \\", job)
        # A smaller UMBP pool through --recipe-env takes its need from the run option, which overrides the file's.
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c384.json", "--recipe-env",
                             "RECIPE_UMBP_DRAM_BYTES=64000000000", "--host-memory-need-bytes",
                             str(engram_need + 32_000_000_000), "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout)["recipe_argv"]["service"]["env"]["UMBP_DRAM_CAPACITY"],
                             "64000000000")
            job = (tmp / "job.sh").read_text()
            self.assertIn(f"--host-memory-need-bytes {engram_need + 32_000_000_000} \\", job)
            self.assertNotIn("--host-memory-need-bytes 325880000000", job)

    def test_vllm_dep8_configurations_emit_their_blocks_clients_and_placement(self) -> None:
        """The configurations of InferenceX's vLLM DEP8 points 448801 (C=256), 448802 (C=512) and 448799 (C=1024)
        emit an 8-GPU job, all clients: the recipe record is the override_dep8_c<C> block (agentic.yaml at
        f848810587f6), the AgentX clients run at the point's concurrency for 600 s and 3600 s with its matrix entry
        (tp 8, ep 8, dp-attn, vllm-router 0.1.14), the windows attribute GPUs by placement (the server holds every GPU
        of the host), and no host-memory need is passed: the Engram tables stay in HBM (cpu_offload false), no UMBP."""
        router = {"ROUTER_METADATA": '{"name":"vllm-router","version":"0.1.14"}'}
        for conc, seqs in ((256, "128"), (512, "128"), (1024, "160")):
            with self.subTest(conc=conc), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                done = self.emit(tmp, f"agentic-vllm-dep8-c{conc}.json")
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual((meta["engine"], meta["gpu_count"], meta["attention_dp"]), ("vllm", 8, 8))
                self.assertEqual(Path(meta["recipe"]), HERE / "recipes" / "deepseek-v4.1-flash" / "vllm-dspark5-dep8.sh")
                record = meta["recipe_argv"]
                self.assertEqual(record["variant"], {"conc": str(conc), "synthetic_acceptance": "3.51",
                                                     "data_parallel_size": 8})
                argv = record["argv"]
                value = {flag: argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag.startswith("--")}
                spec = json.loads(value["--speculative-config"])
                self.assertEqual((spec["method"], spec["num_speculative_tokens"], spec["rejection_sample_method"],
                                  spec["synthetic_acceptance_length"]), ("dspark", 5, "synthetic", 3.51))
                self.assertEqual(json.loads(value["--engram-config"]), {"cpu_offload": False, "embedding_across_dp": True})
                self.assertEqual((value["--tensor-parallel-size"], value["--data-parallel-size"], value["--max-num-seqs"],
                                  value["--moe-backend"], value["--all2all-backend"], value["--prefill-schedule-policy"]),
                                 ("1", "8", seqs, "aiter_mega_moe", "mori", "delayer"))
                self.assertIn("--enable-expert-parallel", argv)
                self.assertNotIn("--monokernel", argv)
                self.assertNotIn("--kv-transfer-config", argv)
                self.assertFalse(record["service"])
                self.assertEqual(record["frontend"]["env"]["LISTEN_BACKLOG_MIN"], "4096")
                self.assertEqual(record["metrics_url"], "http://127.0.0.1:32301/metrics")
                self.assertEqual(meta["server_env"]["RECIPE_CONC"], str(conc))
                names = [client["name"] for client in meta["clients"]]
                self.assertEqual(names, ["smoke", "snapshot-first", f"smoke-agentic-c{conc}", f"agentic-c{conc}",
                                         "snapshot-last"])
                job = (tmp / "job.sh").read_text()
                subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                self.assertIn('[ "${#GPU_LIST[@]}" -eq 8 ] ||', job)
                for client, duration in ((f"smoke-agentic-c{conc}", "600"), (f"agentic-c{conc}", "3600")):
                    env = next(c for c in meta["clients"] if c["name"] == client)["env"]
                    expected = {"CONC": str(conc), "DURATION": duration, "TP": "8", "EP_SIZE": "8",
                                "DP_ATTENTION": "true", "FRAMEWORK": "vllm", "SPEC_DECODING": "mtp", "GPU_COUNT": "8",
                                "MODEL_PREFIX": "dsv41flash", "PRECISION": "fp4", "KV_OFFLOADING": "none",
                                "AIPERF_REQUIRED_SERVER_METRIC_PREFIX": "vllm:",
                                "AIPERF_SERVER_METRICS_URLS": record["metrics_url"], **router}
                    self.assertEqual({k: env.get(k) for k in expected}, expected)
                    self.assertNotIn("KV_OFFLOAD_BACKEND", env)
                    self.assertIn(f"--measure '{client}=", job)
                self.assertIn("--gpu-attribution placement \\", job)
                self.assertNotIn("--host-memory-need-bytes", job)
                self.assertIn("--health-url http://127.0.0.1:32300/health", job)
                self.assertIn("--attention-dp 8 \\", job)

    def test_atom_dep8_configurations_emit_their_blocks_clients_and_store(self) -> None:
        """The configurations of InferenceX's ATOM DEP8 points 448969 (C=256) and 448973 (C=512) emit an 8-GPU job:
        the recipe record is override_dep8_c<C> of agentic.yaml at 2948ce28 with the forced acceptance 3.51, the
        Mooncake Store's three services and the atomesh frontend; the AgentX clients carry the recipe's benchmark.env
        (KV_OFFLOADING dram, the matrix's mooncake backend) at the corpus revision 23f152f6; readiness is atomesh's
        /readiness; the host-memory need is the Store's 2 x 256 GiB over 8 ranks; --recipe-env
        RECIPE_MOONCAKE_PROTOCOL=tcp is recorded."""
        metadata = '{"name": "mooncake", "version": "206d6340a8b578f44519ccef90bdbfe8483d0231"}'
        for conc in (256, 512):
            with self.subTest(conc=conc), tempfile.TemporaryDirectory() as name:
                tmp = Path(name)
                done = self.emit(tmp, f"agentic-atom-dep8-c{conc}.json")
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual((meta["engine"], meta["gpu_count"], meta["attention_dp"]), ("atom", 8, 8))
                self.assertEqual(Path(meta["recipe"]), HERE / "recipes" / "deepseek-v4.1-flash" / "atom-dspark5-dep8.sh")
                record = meta["recipe_argv"]
                self.assertEqual(record["variant"], {"conc": str(conc), "synthetic_acceptance": "3.51",
                                                     "data_parallel_size": 8})
                argv = record["argv"]
                value = {flag: argv[i + 1] for i, flag in enumerate(argv[:-1]) if flag.startswith("-")}
                self.assertEqual((value["-tp"], value["--moe-backend"], value["--api-server-count"],
                                  value["--dp-load-balance"], value["--spec-decode-acceptance-length"]),
                                 ("8", "mega", "4", "share_cache", "3.51"))
                self.assertEqual([s["name"] for s in record["services"]], ["mc-master", "mc-owner-numa0", "mc-owner-numa1"])
                self.assertEqual(record["frontend"]["argv"][:2], ["atomesh", "launch"])
                self.assertEqual(record["metrics_url"], "http://127.0.0.1:32301/metrics")
                job = (tmp / "job.sh").read_text()
                subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                self.assertIn('[ "${#GPU_LIST[@]}" -eq 8 ] ||', job)
                for client, duration in ((f"smoke-agentic-c{conc}", "600"), (f"agentic-c{conc}", "3600")):
                    entry = next(c for c in meta["clients"] if c["name"] == client)
                    expected = {"CONC": str(conc), "DURATION": duration, "TP": "8", "EP_SIZE": "8",
                                "DP_ATTENTION": "true", "FRAMEWORK": "atom", "SPEC_DECODING": "draft_model",
                                "GPU_COUNT": "8", "MODEL_PREFIX": "dsv41flash", "PRECISION": "fp4",
                                "KV_OFFLOADING": "dram", "KV_OFFLOAD_BACKEND": "mooncake",
                                "KV_OFFLOAD_BACKEND_METADATA": metadata, "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000",
                                "AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT": "300", "AIPERF_REQUIRED_SERVER_METRIC_PREFIX": "atom:",
                                "AIPERF_SERVER_METRICS_URLS": record["metrics_url"]}
                    self.assertEqual({k: entry["env"].get(k) for k in expected}, expected)
                    self.assertIn(f"--measure '{client}=", job)
                self.assertIn("23f152f6f0f9399a85901b89a6458def0ef16729", job)
                self.assertIn("--gpu-attribution placement \\", job)
                self.assertIn("--host-memory-need-bytes 68719476736 \\", job)
                self.assertIn("--health-url http://127.0.0.1:32300/readiness", job)
                self.assertIn("--attention-dp 8 \\", job)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-atom-dep8-c256.json", "--recipe-env", "RECIPE_MOONCAKE_PROTOCOL=tcp",
                             "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads(done.stdout)["recipe_argv"]
            self.assertEqual(record["variant"]["mooncake_protocol"], "tcp")
            self.assertIn("--protocol=tcp", record["services"][1]["argv"])

    def test_the_vllm_dp2_configuration_runs_end_to_end_on_a_stand_in_engine(self) -> None:
        """run --config --execute: the recipe's UMBP service, engine and router start (a stand-in Python answers
        HTTP), the smoke client goes through the router, and the stop leaves the server group empty."""
        sys.path.insert(0, str(HERE))
        try:
            from test_reference_recipes import FAKE_PYTHON, free_port
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc, drm = tmp / "topology", tmp / "processes", tmp / "proc", tmp / "drm"
            for path in (topology, processes, proc, drm):
                path.mkdir()
            for ordinal in range(8):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            mori = tmp / "mori"
            mori.mkdir()
            (mori / "umbp_standalone_server").write_text(
                "#!/usr/bin/env bash\necho \"umbp $1 capacity=$UMBP_DRAM_CAPACITY\" >> \"$FAKE_LOG\"\n"
                "echo '[StandaloneServer] listening'\nexec sleep 300\n")
            (mori / "umbp_standalone_server").chmod(0o755)
            python = tmp / "python"
            python.write_text(FAKE_PYTHON)
            python.chmod(0o755)
            # SERVER_DEFAULTS' gpu_processes_command is the host's `amd-smi process`: a stub first on PATH answers
            # it, so the test queries no GPU.
            stubs = tmp / "bin"
            stubs.mkdir()
            (stubs / "amd-smi").write_text("#!/usr/bin/env bash\necho \"amd-smi stub $*\"\n")
            (stubs / "amd-smi").chmod(0o755)
            port = free_port()
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp),
                   "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}",
                   "VLLM_PYTHON": str(python), "VLLM_ROUTER_PATH": "/opt/router", "FAKE_LOG": str(tmp / "log"),
                   "FAKE_MORI": str(mori), "RECIPE_ENGINE_PORT": str(free_port()),
                   "FAKE_CALLER_PRELOAD": os.environ.get("LD_PRELOAD", "")}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(CONFIGS / "agentic-vllm-dp2-umbp-c256.json"),
                 "--recipe-root", str(HERE / "recipes"), "--recipe-env", "RECIPE_UMBP_DRAM_BYTES=4096",
                 "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex", str(tmp),
                 "--run-dir", str(tmp / "run"), "--server-port", str(port), "--client", "smoke",
                 "--gpu-ids", "6", "7", "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes),
                 "--proc-root", str(proc), "--drm-root", str(drm), "--gpu-poll-seconds", "0.1",
                 "--gpu-timeout-seconds", "2", "--timeout-seconds", "60", "--execute"],
                env=env, text=True, capture_output=True, timeout=300)
            summary = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(done.returncode, 0, done.stderr[-3000:] + json.dumps(summary)[-3000:])
            self.assertEqual(summary["status"], "ok")
            self.assertEqual([client["rc"] for client in summary["clients"]], [0])
            self.assertTrue(summary["stop"]["process_group_empty"])
            for when in ("gpu_processes_before", "gpu_processes_after"):
                self.assertEqual((summary[when]["command"], summary[when]["output"]),
                                 ("amd-smi process", "amd-smi stub process\n"), summary[when])
            log = (tmp / "log").read_text().splitlines()
            self.assertTrue(log[0].startswith(f"umbp unix://{tmp}/umbp-{port}/standalone.grpc.sock capacity=4096"), log)
            self.assertIn(f"engine {env['RECIPE_ENGINE_PORT']} HIP_VISIBLE_DEVICES=6,7", log)
            caller = os.environ.get("PYTHONPATH")  # the recipe puts the caller's after the router's own
            self.assertIn(f"router PYTHONPATH=/opt/router{':' + caller if caller else ''}", log)
            recipe = json.loads(summary["records"]["recipe_argv"]["output"].splitlines()[-1])
            self.assertEqual(recipe["service"]["env"]["UMBP_DRAM_CAPACITY"], "4096")

    def test_the_vllm_dep8_c1024_job_checks_its_kv_pool_against_the_toolkits_table(self) -> None:
        """agentic-vllm-dep8-c1024 has its measured vLLM pool in the toolkit's kv-capacity table (an engine entry),
        so its emitted job's KV check reads that table and layout instead of amd-tracking's, which has none."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config",
                 str(HERE / "config/deepseek-v4.1-flash/agentic-vllm-dep8-c1024.json"), "--recipe-root",
                 str(HERE / "recipes"), "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex",
                 str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job", str(tmp / "job.sh"),
                 "--server-port", "32600", "--client", "smoke"], env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertIn(f"--kv-table {HERE / 'config/kv-capacity/deepseek-v4.1-flash.json'}", job)
            self.assertIn("--kv-layout agentic-vllm-dep8-c1024", job)
            self.assertIn(" --kv-engine vllm ", job)  # KV_REFERENCE_RULE: the recipe record's engine

    def test_a_reference_engines_kv_check_without_an_expected_pool_is_not_applicable(self) -> None:
        """KV_REFERENCE_RULE (dsv41-mi355-dep8-catch-up-vllm r2-tk-fix): run --kv-engine vllm (an emitted reference
        job's, above) writes a check with no layout as not-applicable (r2-trace's traced vLLM start read
        no-expected-value, 'layout None not in the kv-capacity table'); without it, or for tokenspeed, as before."""
        import argparse
        import importlib.util
        spec = importlib.util.spec_from_file_location("manage_server_kv_engine", PORT)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        table = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
        with tempfile.TemporaryDirectory() as name:
            for engine, layout, status in ((None, None, "no-expected-value"), ("tokenspeed", None, "no-expected-value"),
                                           ("vllm", None, "not-applicable"),
                                           ("vllm", "agentic-vllm-dep8-ee51a202-c1024", "match")):
                with self.subTest(engine=engine, layout=layout):
                    args = argparse.Namespace(command="run", run_dir=Path(name), kv_table=table, kv_layout=layout,
                                              kv_engine=engine, start_method="unguarded", tokenspeed_source=None,
                                              tokenspeed_commit="a" * 40, server_env=[])
                    summary: dict = {}
                    check = m._kv_capacity(args, summary, {"vllm_extended_kv": [{"gib": 92.8}]})
                    self.assertEqual(check["status"], status)
                    stored = json.loads((Path(name) / "kv-capacity-check.json").read_text())
                    self.assertEqual((stored["status"], summary["kv_capacity"]["status"]), (status, status))
                    if status == "not-applicable":
                        self.assertEqual(stored["engine"], "vllm")
                        self.assertIn("layout None not in the kv-capacity table", stored["reason"])

    def test_a_dp8_job_with_pool_neutral_overrides_checks_its_kv_pool_against_the_toolkits_layout(self) -> None:
        """A DP8 chunk-2560 Gluon Petit configuration (its recipe and recipe_env as the toolkit's kv-capacity layout
        aux-ab-dp8ep8-petit-fp8-chunk2560-s64 repeats them) emitted with the overrides every campaign job adds
        (--recipe-env RECIPE_DECODE_LOG_INTERVAL=1, --otlp-sink: RECIPE_OTLP_TRACES_ENDPOINT, RECIPE_TRACE_SAMPLE_RATIO)
        reads the toolkit's table and layout (pool_neutral_recipe_env); an override the table does not name
        pool-neutral does not. The campaign's earlier DP8 chunk-2560 sharedaux layout names
        RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=on, which the recipe now refuses (its TokenSpeed commits are served with
        the toolkit before that change): its emission exits with the recipe's reason."""
        sharedaux = "agentic-dp8ep8-petit-fp8-chunk2560-sharedaux-c1024-mixed-gate10-16"
        layout = "aux-ab-dp8ep8-petit-fp8-chunk2560-s64"
        table_path = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
        entry = json.loads(table_path.read_text())["layouts"][layout]
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            config = tmp / f"{layout}.json"
            config.write_text(json.dumps({
                "schema_version": 1, "model": "deepseek-v4.1-flash", "gpu_count": 8, "recipe": entry["recipe"],
                "recipe_env": entry["recipe_env"], "served_model_name": "deepseek-ai/DeepSeek-V4.1-Flash",
                "server": {"port": 31980, "health_path": "/readiness", "gpu_attribution": "placement"},
                "clients": [{"name": "smoke", "kind": "smoke"}]}))
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            base = [sys.executable, str(PORT), "run", "--config", str(config), "--recipe-root", str(HERE / "recipes"),
                    "--model-path", "/m", "--tokenspeed-source", str(AMD), "--run-dir", str(tmp / "run"),
                    "--emit-job", str(tmp / "job.sh"), "--server-port", "32600", "--client", "smoke",
                    "--recipe-env", "RECIPE_DECODE_LOG_INTERVAL=1", "--otlp-sink"]
            done = subprocess.run(base, env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertIn(f"--kv-table {table_path}", job)
            self.assertIn(f"--kv-layout {layout}", job)
            self.assertNotIn("--kv-engine", job)  # a TokenSpeed job's KV check is as before (KV_REFERENCE_RULE)
            self.assertIn("--server-env RECIPE_OTLP_TRACES_ENDPOINT=http://127.0.0.1:32604/v1/traces", job)
            # the job's own rendezvous in its port block replaces the derived server port - 90
            done = subprocess.run(base + ["--recipe-env", "RECIPE_DIST_INIT_ADDR=127.0.0.1:32610"], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertNotIn("DIST_INIT_ADDR=127.0.0.1:32510", job)
            self.assertIn("--server-env RECIPE_DIST_INIT_ADDR=127.0.0.1:32610", job)
            done = subprocess.run(base + ["--recipe-env", "RECIPE_MIXED_BATCH=on"], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertNotIn("--kv-layout", job)
            self.assertNotIn(str(table_path), job)
            old = json.loads(table_path.read_text())["layouts"][sharedaux]
            config.write_text(json.dumps({**json.loads(config.read_text()), "recipe": old["recipe"],
                                          "recipe_env": old["recipe_env"]}))
            done = subprocess.run(base, env=env, text=True, capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("the switch is TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL", done.stderr)

    def test_the_rendezvous_follows_the_effective_server_port(self) -> None:
        """An attention-DP recipe's DIST_INIT_ADDR is 127.0.0.1:<effective port - 90> whenever the effective server
        port (--server-port, else the configuration's) is not the recipes' default 31980: a DP8 configuration at
        26250 gets 127.0.0.1:26160 emitted without --server-port and with --server-port 26250 alike, not the recipes'
        127.0.0.1:31890. At 31980 the recipes' default stays; a configured DIST_INIT_ADDR or the job's
        RECIPE_DIST_INIT_ADDR is kept."""
        layout = "aux-ab-dp8ep8-petit-fp8-chunk2560-s64"  # a DP8 Gluon Petit layout of the toolkit's kv-capacity table
        entry = json.loads((HERE / "config/kv-capacity/deepseek-v4.1-flash.json").read_text())["layouts"][layout]
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}

        def config_at(tmp: Path, port: int, server_env: dict | None = None) -> Path:
            config = tmp / f"dp8-{port}{'-env' if server_env else ''}.json"
            config.write_text(json.dumps({
                "schema_version": 1, "model": "deepseek-v4.1-flash", "gpu_count": 8, "recipe": entry["recipe"],
                "recipe_env": entry["recipe_env"], **({"server_env": server_env} if server_env else {}),
                "served_model_name": "deepseek-ai/DeepSeek-V4.1-Flash",
                "server": {"port": port, "health_path": "/readiness", "gpu_attribution": "placement"},
                "clients": [{"name": "smoke", "kind": "smoke"}]}))
            return config

        def emitted(tmp: Path, config: Path, *extra: str) -> tuple[dict, str]:
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(config), "--recipe-root", str(HERE / "recipes"),
                 "--model-path", "/m", "--tokenspeed-source", str(AMD), "--run-dir", str(tmp / "run"),
                 "--emit-job", str(tmp / "job.sh"), "--client", "smoke", *extra],
                env=env, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads(done.stdout)
            argv = record["recipe_argv"]["argv"]
            return record, argv[argv.index("--dist-init-addr") + 1]

        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            at_26250, at_31980 = config_at(tmp, 26250), config_at(tmp, 31980)
            cases = [
                (at_26250, [], 26250, "127.0.0.1:26160", "127.0.0.1:26160"),
                (at_26250, ["--server-port", "26250"], 26250, "127.0.0.1:26160", "127.0.0.1:26160"),
                (at_26250, ["--server-port", "27450"], 27450, "127.0.0.1:27360", "127.0.0.1:27360"),
                (at_26250, ["--server-port", "31980"], 31980, None, "127.0.0.1:31890"),
                (at_31980, [], 31980, None, "127.0.0.1:31890"),
                (at_31980, ["--server-port", "31980"], 31980, None, "127.0.0.1:31890"),
                (at_31980, ["--server-port", "26250"], 26250, "127.0.0.1:26160", "127.0.0.1:26160"),
                (at_26250, ["--recipe-env", "RECIPE_DIST_INIT_ADDR=127.0.0.1:26300"], 26250, None, "127.0.0.1:26300"),
                (config_at(tmp, 26250, {"DIST_INIT_ADDR": "127.0.0.1:26170"}), [], 26250, "127.0.0.1:26170",
                 "127.0.0.1:26170"),
            ]
            for config, extra, port, server_env, argv in cases:
                with self.subTest(config=config.name, extra=extra):
                    record, address = emitted(tmp, config, *extra)
                    self.assertEqual(record["server_port"], port)
                    self.assertEqual(record["server_env"].get("DIST_INIT_ADDR"), server_env)
                    self.assertEqual(address, argv)
                    job = (tmp / "job.sh").read_text()
                    self.assertEqual("--server-env DIST_INIT_ADDR=" in job, server_env is not None)
                    if server_env is not None:
                        self.assertIn(f"--server-env DIST_INIT_ADDR={server_env} ", job)
            # --print-argv resolves the same record at the configuration's own port
            printed = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(at_26250), "--recipe-root", str(HERE / "recipes"),
                 "--model-path", "/m", "--print-argv"], env=env, text=True, capture_output=True, cwd=tmp)
            self.assertEqual(printed.returncode, 0, printed.stderr)
            argv = json.loads(printed.stdout)["argv"]
            self.assertEqual(argv[argv.index("--dist-init-addr") + 1], "127.0.0.1:26160")

    def test_amd_trackings_tokenspeed_dp2tp2_configurations_emit_jobs(self) -> None:
        """The port emits a TokenSpeed job for amd-tracking's DP2TP2 configurations (default recipe root), whose
        SMG_ZMQ_SOCKET_DIR is below the job's TMPDIR unless the environment sets one."""
        amd_configs = Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash"
        cases = {
            "agentic-dp2tp2-fp8-mixed-gate10-16.json": "agentic-c128",
            "agentic-dp2tp2-fp8-c256-mixed-gate10-16.json": "agentic-c256",
            "agentic-dp2tp2-fp8-c384-slots256-mixed-gate10-16.json": "agentic-c384",
        }
        for config, client in cases.items():
            # the job's TMPDIR is this directory and the job refuses a socket directory longer than 80 characters,
            # so it is made below a short directory whatever TMPDIR the test runs under (short_tmpdir; the long-TMPDIR
            # refusal is checked below)
            with self.subTest(config=config), tempfile.TemporaryDirectory(dir=short_tmpdir()) as name:
                tmp = Path(name)
                env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
                done = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", str(amd_configs / config), "--model-path", "/m",
                     "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir",
                     str(tmp / "run"), "--emit-job", str(tmp / "job.sh"), "--server-port", "32600",
                     "--client", client], env=env, text=True, capture_output=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                meta = json.loads(done.stdout)
                self.assertEqual((meta["engine"], meta["attention_dp"], meta["server_port"]), ("tokenspeed", 2, 32600))
                job = (tmp / "job.sh").read_text()
                self.assertIn('TS_BIN:?', job)
                # the KV check reads the toolkit's table, which holds the DP2TP2 layouts amd-tracking's lacks
                self.assertIn(f"--kv-table {HERE / 'config/kv-capacity/deepseek-v4.1-flash.json'}", job)
                self.assertIn(f"--kv-layout {Path(config).stem}", job)
                # the table is checked with the tools: an edit after emission stops the job like a tool's
                sums = job.split("<<'TOOL_SUMS'\n", 1)[1].split("TOOL_SUMS\n", 1)[0]
                self.assertIn(str(HERE / "config/kv-capacity/deepseek-v4.1-flash.json"),
                              [line.split("  ", 1)[1] for line in sums.splitlines()])
                subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                block = [line for line in job.splitlines() if "SMG_ZMQ_SOCKET_DIR" in line]
                self.assertEqual(len(block), 4, block)
                script = "log() { echo \"$*\"; }\n" + "\n".join(block[1:]) + '\necho "dir=$SMG_ZMQ_SOCKET_DIR"\n'
                for preset, expected in ((None, f"{tmp}/smg-zmq-32600"), (f"{tmp}/preset", f"{tmp}/preset")):
                    run_env = {"PATH": os.environ["PATH"], "TMPDIR": str(tmp)}
                    if preset:
                        run_env["SMG_ZMQ_SOCKET_DIR"] = preset
                    out = subprocess.run(["bash", "-c", script], env=run_env, text=True, capture_output=True)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn(f"dir={expected}", out.stdout)
                    self.assertTrue(Path(expected).is_dir())
                # refused before its mkdir: nothing is created
                long = subprocess.run(["bash", "-c", script], env={"PATH": os.environ["PATH"], "TMPDIR": "/" + "x" * 90},
                                      text=True, capture_output=True)
                self.assertEqual(long.returncode, 2)

    def test_print_argv_prints_the_recipe_record_an_emitted_job_records(self) -> None:
        """run --config C --print-argv prints the recipe_argv --emit-job records for C (a moved --server-port and a
        --recipe-env variant included), with no run dir, TokenSpeed source or InferenceX, and writes nothing."""
        amd_configs = Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash"
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        config = str(amd_configs / "agentic-dp2tp2-fp8-c256-mixed-gate10-16.json")
        for extra in ([], ["--server-port", "32600", "--recipe-env", "RECIPE_DECODE_LOG_INTERVAL=1"]):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory(dir=short_tmpdir()) as name:
                tmp = Path(name)
                emitted = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", config, "--model-path", "/m", "--tokenspeed-source",
                     str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job",
                     str(tmp / "job.sh"), "--client", "agentic-c256", *extra], env=env, text=True, capture_output=True)
                self.assertEqual(emitted.returncode, 0, emitted.stderr)
                printed = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", config, "--model-path", "/m", "--print-argv", *extra],
                    env=env, text=True, capture_output=True, cwd=tmp)
                self.assertEqual(printed.returncode, 0, printed.stderr)
                self.assertEqual(json.loads(printed.stdout), json.loads(emitted.stdout)["recipe_argv"])
                # nothing beside what --emit-job wrote
                self.assertEqual(sorted(p.name for p in tmp.iterdir() if p.name != "run"), ["job.sh"])
        refused = {
            "--print-argv needs --model-path": ["--config", config, "--print-argv"],
            "--print-argv needs --config": ["--print-argv", "--model-path", "/m"],
            "--print-argv runs nothing": ["--config", config, "--model-path", "/m", "--print-argv", "--emit-job", "/tmp/x"],
        }
        for message, argv in refused.items():
            with self.subTest(refused=message):
                done = subprocess.run([sys.executable, str(PORT), "run", *argv], env=env, text=True, capture_output=True)
                self.assertEqual(done.returncode, 2)
                self.assertIn(message, done.stderr)

    def test_client_duration_overrides_an_agentic_clients_profile(self) -> None:
        """--client-duration NAME=SECONDS runs that infx-agentic client with DURATION=SECONDS (a probe,
        serving/agentx_probe.py), records it in the emitted record and the job header, and leaves every other
        client as configured; a non-agentic client, an unknown one or a non-positive value is refused."""
        config = "agentic-sglang-dp2tp2-c64.json"
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, config, "--client-duration", "agentic-c64=1200")
            self.assertEqual(done.returncode, 0, done.stderr)
            meta = json.loads(done.stdout)
            self.assertEqual(meta["client_duration_overrides"], {"agentic-c64": 1200})
            durations = {c["name"]: c["env"]["DURATION"] for c in meta["clients"] if c["kind"] == "infx-agentic"}
            self.assertEqual(durations, {"smoke-agentic-c64": "600", "agentic-c64": "1200"})
            job = (tmp / "job.sh").read_text()
            self.assertIn("; agentic-c64 AgentX profile 1200 s (--client-duration)", job)
            self.assertIn("DURATION=1200", job)
            plain = self.emit(tmp, config)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertNotIn("client_duration_overrides", json.loads(plain.stdout))
            self.assertNotIn("--client-duration", (tmp / "job.sh").read_text())
            for bad in ("smoke=1200", "nosuch=1200", "agentic-c64=0", "agentic-c64=12.5"):
                with self.subTest(bad=bad):
                    refused = self.emit(tmp, config, "--client-duration", bad)
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertIn("--client-duration", refused.stderr)

    def test_client_fast_warmup_runs_inferencexs_fast_mode_as_its_own_measure(self) -> None:
        """--client-fast-warmup NAME runs that infx-agentic client with AIPERF_EXPERIMENTAL_FAST=1 (InferenceX's fast
        mode: a 1200 s profile, one warmup request per lane) as the measured client NAME-fast-warmup, recorded in the
        emitted record, the job header and the run argv (--fast-warmup-measure, which the job's run parses); without
        it the job is the plain one; a non-agentic or unknown client, one also given --client-duration or not
        selected, and a configuration env that sets AIPERF_EXPERIMENTAL_FAST itself are refused."""
        config = "agentic-sglang-dp2tp2-c64.json"
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, config, "--client-fast-warmup", "agentic-c64")
            self.assertEqual(done.returncode, 0, done.stderr)
            meta = json.loads(done.stdout)
            fast = meta["client_fast_warmup"]["agentic-c64"]
            self.assertEqual((fast["measure"], fast["variable"], fast["value"], fast["profile_s"],
                              fast["warmup_requests_per_lane"]),
                             ("agentic-c64-fast-warmup", "AIPERF_EXPERIMENTAL_FAST", "1", 1200, 1))
            agentic = {c["name"]: c["env"] for c in meta["clients"] if c["kind"] == "infx-agentic"}
            self.assertEqual(sorted(agentic), ["agentic-c64-fast-warmup", "smoke-agentic-c64"])
            self.assertEqual((agentic["agentic-c64-fast-warmup"]["AIPERF_EXPERIMENTAL_FAST"],
                              agentic["agentic-c64-fast-warmup"]["DURATION"],
                              agentic["agentic-c64-fast-warmup"]["RESULT_FILENAME"]), ("1", "1200", "agentic-c64-fast-warmup"))
            self.assertEqual(agentic["smoke-agentic-c64"]["AIPERF_EXPERIMENTAL_FAST"], "0")
            job = (tmp / "job.sh").read_text()
            self.assertIn("; agentic-c64 InferenceX fast warmup as agentic-c64-fast-warmup (AIPERF_EXPERIMENTAL_FAST=1: "
                          "1200 s profile, 1 warmup request per lane; --client-fast-warmup, a screen)", job)
            self.assertIn("--fast-warmup-measure agentic-c64-fast-warmup", job)
            self.assertIn("--measure 'agentic-c64-fast-warmup=", job)
            self.assertNotIn("--measure 'agentic-c64=", job)
            subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
            # the job's run argv parses, with the fast-warmup measure among its measured clients
            sys.path.insert(0, str(HERE))
            os.environ.setdefault("AMD_TRACKING_ROOT", str(AMD))
            try:
                import manage_server as MS
            finally:
                sys.path.pop(0)
            run_line = job[job.index("exec python3 "):]
            words = shlex.split(run_line.replace("\\\n", " "))
            argv = words[words.index("run"):words.index("--gpu-ids")] + ["--gpu-ids", "6", "7"]
            parsed = MS.parse_args(argv)
            self.assertEqual(parsed.fast_warmup_measure, ["agentic-c64-fast-warmup"])
            self.assertIn("agentic-c64-fast-warmup", [s["name"] for s in parsed.steps if s["measure"]])
            plain = self.emit(tmp, config)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertNotIn("client_fast_warmup", json.loads(plain.stdout))
            plain_job = (tmp / "job.sh").read_text()
            self.assertNotIn("fast-warmup", plain_job)
            self.assertNotIn("AIPERF_EXPERIMENTAL_FAST=1", plain_job)
            for bad in (("--client-fast-warmup", "smoke"), ("--client-fast-warmup", "nosuch"),
                        ("--client-fast-warmup", "agentic-c64", "--client-duration", "agentic-c64=1200"),
                        ("--client-fast-warmup", "agentic-c64", "--client", "smoke")):
                with self.subTest(bad=bad):
                    refused = self.emit(tmp, config, *bad)
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertIn("--client-fast-warmup", refused.stderr)
            own = json.loads((CONFIGS / config).read_text())
            for client in own["clients"]:
                if client["name"] == "agentic-c64":
                    client["env"] = {**client.get("env", {}), "AIPERF_EXPERIMENTAL_FAST": "1"}
            unlabelled = tmp / "deepseek-v4.1-flash" / config
            unlabelled.parent.mkdir()
            unlabelled.write_text(json.dumps(own))
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            refused = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(unlabelled), "--model-path", "/m",
                 "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"),
                 "--emit-job", str(tmp / "job2.sh"), "--recipe-root", str(HERE / "recipes")],
                env=env, text=True, capture_output=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("env sets AIPERF_EXPERIMENTAL_FAST", refused.stderr)

    def test_fast_warmup_measure_is_recorded_in_run_json(self) -> None:
        """run --fast-warmup-measure NAME records InferenceX's fast mode in run.json (fast_warmup, written on every
        exit path, here a server command that fails its start) and refuses a NAME that is no --measure."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            for path in (topology, processes, proc):
                path.mkdir()
            for ordinal in range(2):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            command = tmp / "server.sh"
            command.write_text("#!/usr/bin/env bash\nexit 3\n")
            command.chmod(0o755)
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp)}
            base = [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file",
                    str(tmp / "state.json"), "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"),
                    "--health-url", "http://127.0.0.1:1/health", "--timeout-seconds", "5", "--poll-seconds", "0.1",
                    "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root",
                    str(proc), "--gpu-count", "2", "--gpu-ids", "0", "1", "--gpu-poll-seconds", "0.1",
                    "--gpu-timeout-seconds", "2", "--host-memory-need-bytes", "0", "--measure", "agentic-c64-fast-warmup=true"]
            done = subprocess.run([*base, "--run-dir", str(tmp / "run"), "--fast-warmup-measure",
                                   "agentic-c64-fast-warmup", "--execute"], env=env, text=True, capture_output=True,
                                  timeout=120)
            self.assertNotEqual(done.returncode, 0)
            summary = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(summary["status"], "failed")
            fast = summary["fast_warmup"]
            self.assertEqual((fast["measures"], fast["label"], fast["variable"], fast["value"], fast["profile_s"],
                              fast["warmup_requests_per_lane"]),
                             (["agentic-c64-fast-warmup"], "infx-fast", "AIPERF_EXPERIMENTAL_FAST", "1", 1200, 1))
            plain = subprocess.run([*base, "--run-dir", str(tmp / "plain"), "--execute"], env=env, text=True,
                                   capture_output=True, timeout=120)
            self.assertNotEqual(plain.returncode, 0)
            self.assertNotIn("fast_warmup", json.loads((tmp / "plain" / "run.json").read_text()))
            stray = subprocess.run([*base, "--run-dir", str(tmp / "stray"), "--fast-warmup-measure", "nosuch"],
                                   env=env, text=True, capture_output=True)
            self.assertEqual(stray.returncode, 2)
            self.assertIn("--fast-warmup-measure ['nosuch']: not a --measure name", stray.stderr)

    def test_client_warmup_requests_runs_n_warmup_requests_per_lane_as_its_own_measure(self) -> None:
        """--client-warmup-requests NAME=N runs that infx-agentic client with N AgentX warmup requests per lane through
        InferenceX's own client: AIPERF_EXTRA_INPUTS '<its words, else ignore_eos:true> --warmup-requests-per-lane N'
        and AIPERF_EXPERIMENTAL_FAST=0, as the measured client NAME-warmup-N, with and without --client-duration;
        InferenceX's replay turns that env into `agentx profile ... --extra-inputs ignore_eos:true
        --warmup-requests-per-lane 3` (INFERENCEX_E2E); recorded in the emitted record, the job header and the run argv
        (--warmup-requests-measure, which the job's run parses); refusals: N outside 1-9, a non-agentic, unknown,
        unselected or repeated client, the same client with --client-fast-warmup, and a configuration env whose
        AIPERF_EXTRA_INPUTS holds an agentx option."""
        config = "agentic-sglang-dp2tp2-c64.json"
        sys.path.insert(0, str(HERE))
        os.environ.setdefault("AMD_TRACKING_ROOT", str(AMD))
        try:
            import manage_server as MS
        finally:
            sys.path.pop(0)
        infx = os.environ.get("INFERENCEX_E2E")
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            for extra, duration in (((), "3600"), (("--client-duration", "agentic-c64=1200"), "1200")):
                with self.subTest(extra=extra):
                    done = self.emit(tmp, config, "--client-warmup-requests", "agentic-c64=3", *extra)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    meta = json.loads(done.stdout)
                    warm = meta["client_warmup_requests"]["agentic-c64"]
                    self.assertEqual(
                        (warm["measure"], warm["warmup_requests_per_lane"], warm["label"], warm["variable"],
                         warm["value"], warm["preset_requests_per_lane"]),
                        ("agentic-c64-warmup-3", 3, "per-lane-3", "AIPERF_EXTRA_INPUTS",
                         "ignore_eos:true --warmup-requests-per-lane 3", 10))
                    agentic = {c["name"]: c["env"] for c in meta["clients"] if c["kind"] == "infx-agentic"}
                    self.assertEqual(sorted(agentic), ["agentic-c64-warmup-3", "smoke-agentic-c64"])
                    env = agentic["agentic-c64-warmup-3"]
                    self.assertEqual((env["AIPERF_EXTRA_INPUTS"], env["AIPERF_EXPERIMENTAL_FAST"], env["DURATION"],
                                      env["RESULT_FILENAME"]),
                                     ("ignore_eos:true --warmup-requests-per-lane 3", "0", duration,
                                      "agentic-c64-warmup-3"))
                    self.assertNotIn("AIPERF_EXTRA_INPUTS", agentic["smoke-agentic-c64"])
                    job = (tmp / "job.sh").read_text()
                    self.assertIn("; agentic-c64 AgentX warmup 3 requests per lane as agentic-c64-warmup-3 "
                                  "(AIPERF_EXTRA_INPUTS='ignore_eos:true --warmup-requests-per-lane 3', the preset's 10; "
                                  "--client-warmup-requests, a screen)", job)
                    self.assertEqual("; agentic-c64 AgentX profile 1200 s (--client-duration)" in job, bool(extra))
                    self.assertIn("--warmup-requests-measure agentic-c64-warmup-3=3", job)
                    self.assertIn("--measure 'agentic-c64-warmup-3=", job)
                    self.assertIn("AIPERF_EXTRA_INPUTS='ignore_eos:true --warmup-requests-per-lane 3'", job)
                    self.assertNotIn("--measure 'agentic-c64=", job)
                    subprocess.run(["bash", "-n", str(tmp / "job.sh")], check=True)
                    run_line = job[job.index("exec python3 "):]
                    words = shlex.split(run_line.replace("\\\n", " "))
                    parsed = MS.parse_args(words[words.index("run"):words.index("--gpu-ids")] + ["--gpu-ids", "6", "7"])
                    self.assertEqual(parsed.warmup_requests_measure, ["agentic-c64-warmup-3=3"])
                    self.assertIn("agentic-c64-warmup-3", [s["name"] for s in parsed.steps if s["measure"]])
                    if infx:  # InferenceX's own replay builds the agentx argv from that env
                        sys.path.insert(0, infx)
                        try:
                            from infx.bench.agentic import replay
                        finally:
                            sys.path.pop(0)
                        cfg = replay.ReplayConfig.from_env({**env, "AIPERF_SERVER_URL": "http://127.0.0.1:1"}, tmp)
                        argv = replay.replay_argv(cfg, "agentx")
                        at = argv.index("--extra-inputs")
                        self.assertEqual(argv[at:at + 4],
                                         ["--extra-inputs", "ignore_eos:true", "--warmup-requests-per-lane", "3"])
                        self.assertEqual(argv[argv.index("--benchmark-duration") + 1], duration)
                        self.assertEqual(argv.count("--warmup-requests-per-lane"), 1)
            plain = self.emit(tmp, config)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertNotIn("client_warmup_requests", json.loads(plain.stdout))
            plain_job = (tmp / "job.sh").read_text()
            self.assertNotIn("warmup-requests", plain_job)
            for bad, says in ((("--client-warmup-requests", "agentic-c64=0"), "N is an integer in 1-9"),
                              (("--client-warmup-requests", "agentic-c64=10"), "N is an integer in 1-9"),
                              (("--client-warmup-requests", "agentic-c64=x"), "N is an integer in 1-9"),
                              (("--client-warmup-requests", "smoke=3"), "is not an infx-agentic client"),
                              (("--client-warmup-requests", "nosuch=3"), "is not an infx-agentic client"),
                              (("--client-warmup-requests", "agentic-c64=3", "--client", "smoke"),
                               "is not a selected client"),
                              (("--client-warmup-requests", "agentic-c64=3", "--client-warmup-requests",
                                "agentic-c64=4"), "is given twice"),
                              (("--client-warmup-requests", "agentic-c64=3", "--client-fast-warmup", "agentic-c64"),
                               "with --client-fast-warmup agentic-c64")):
                with self.subTest(bad=bad):
                    refused = self.emit(tmp, config, *bad)
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertIn("--client-warmup-requests", refused.stderr)
                    self.assertIn(says, refused.stderr)
            # a client env's own words are kept, the placeholder is not added; an agentx option there is refused
            own = json.loads((CONFIGS / config).read_text())
            words = '{"chat_template_kwargs":{"thinking":true},"temperature":1}'
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            for value, refusal in ((words, None), (words + " --warmup-requests-per-lane 2", "passes agentx options")):
                for client in own["clients"]:
                    if client["name"] == "agentic-c64":
                        client["env"] = {**client.get("env", {}), "AIPERF_EXTRA_INPUTS": value}
                path = tmp / "deepseek-v4.1-flash" / config
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(own))
                done = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", str(path), "--model-path", "/m",
                     "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"),
                     "--emit-job", str(tmp / "job2.sh"), "--recipe-root", str(HERE / "recipes"),
                     *(["--client-warmup-requests", "agentic-c64=3"] if refusal is None else [])],
                    env=env, text=True, capture_output=True)
                if refusal is None:
                    self.assertEqual(done.returncode, 0, done.stderr)
                    meta = json.loads(done.stdout)
                    self.assertEqual(meta["client_warmup_requests"]["agentic-c64"]["value"],
                                     words + " --warmup-requests-per-lane 3")
                else:
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn("env AIPERF_EXTRA_INPUTS passes agentx options ['--warmup-requests-per-lane']",
                                  done.stderr)

    def test_client_max_seconds_cuts_one_client_and_runs_the_next(self) -> None:
        """--client-max-seconds NAME=S (CLIENT_MAX_SECONDS_RULE): the configured client NAME, under its measured name
        after --client-warmup-requests, is stopped S s after it starts by the job's run (--client-max-seconds in its
        argv, which the job's run parses), recorded in the emitted record and the job header; _run_client stops only
        that client (stopped client-max-seconds) unless the deadline comes first; label_cut_points makes its point a
        cut screen; refusals: a client that is not measured, unknown or unselected, S not positive, a name twice, and
        at run level a NAME that is no --measure (r16-confirm: AgentX's 1,099 primers took 949-1,240 s and the only cut
        was the deadline, which skipped every later client)."""
        config = "agentic-sglang-dp2tp2-c64.json"
        sys.path.insert(0, str(HERE))
        os.environ.setdefault("AMD_TRACKING_ROOT", str(AMD))
        try:
            import manage_server as MS
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, config, "--client-max-seconds", "agentic-c64=330", "--client-warmup-requests",
                             "agentic-c64=1")
            self.assertEqual(done.returncode, 0, done.stderr)
            meta = json.loads(done.stdout)
            cut = meta["client_max_seconds"]["agentic-c64"]
            self.assertEqual((cut["measure"], cut["seconds"]), ("agentic-c64-warmup-1", 330.0))
            job = (tmp / "job.sh").read_text()
            self.assertIn("; agentic-c64 stopped 330 s after it starts as agentic-c64-warmup-1 (--client-max-seconds, "
                          "a cut screen; the next clients run)", job)
            run_line = job[job.index("exec python3 "):]
            words = shlex.split(run_line.replace("\\\n", " "))
            parsed = MS.parse_args(words[words.index("run"):words.index("--gpu-ids")] + ["--gpu-ids", "6", "7"])
            self.assertEqual(parsed.client_max_seconds, ["agentic-c64-warmup-1=330"])
            self.assertEqual(MS.client_max_seconds(parsed), {"agentic-c64-warmup-1": 330.0})
            plain = self.emit(tmp, config)
            self.assertNotIn("client_max_seconds", json.loads(plain.stdout))
            self.assertNotIn("--client-max-seconds", (tmp / "job.sh").read_text())
            for bad, says in ((("--client-max-seconds", "smoke=30"), "is not a measured client"),
                              (("--client-max-seconds", "nosuch=30"), "is not a measured client"),
                              (("--client-max-seconds", "agentic-c64=30", "--client", "smoke-agentic-c64"),
                               "is not a selected client"),
                              (("--client-max-seconds", "agentic-c64=0"), "S is a positive number of seconds"),
                              (("--client-max-seconds", "agentic-c64=x"), "S is a positive number of seconds"),
                              (("--client-max-seconds", "agentic-c64=30", "--client-max-seconds", "agentic-c64=40"),
                               "is given twice")):
                with self.subTest(bad=bad):
                    refused = self.emit(tmp, config, *bad)
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertIn("--client-max-seconds", refused.stderr)
                    self.assertIn(says, refused.stderr)
            with self.assertRaises(SystemExit):
                MS.parse_args(["run", "--command-file", "/x", "--measure", "a=true", "--client-max-seconds", "b=5"])
            # the client is stopped at its own limit, its group only; a deadline before the limit stays a deadline
            started = time.monotonic()
            record = MS._run_client("sleep 60", 0, tmp, {"PATH": "/usr/bin:/bin"}, None, None, None, 0.5)
            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual((record["stopped"], record["client_max_seconds"]), ("client-max-seconds", 0.5))
            record = MS._run_client("sleep 60", 1, tmp, {"PATH": "/usr/bin:/bin"}, time.time() + 0.5, None, None, 600)
            self.assertEqual(record["stopped"], "deadline")
            self.assertNotIn("client_max_seconds", record)
            record = MS._run_client("true", 2, tmp, {"PATH": "/usr/bin:/bin"}, None, None, None, 30)
            self.assertEqual(record["rc"], 0)
            self.assertNotIn("stopped", record)
            clients = [{"measure": "a", "stopped": "client-max-seconds", "client_max_seconds": 330.0,
                        "point": {"admissible": True}, "point_admissible": True},
                       {"measure": "b", "point": {"admissible": True}, "point_admissible": True}]
            MS.label_cut_points(clients)
            self.assertEqual(clients[0]["point"], {"admissible": False, "cut": "client-max-seconds=330.0"})
            self.assertFalse(clients[0]["point_admissible"])
            self.assertEqual(clients[1]["point"], {"admissible": True})
            # run.json names the limits on every exit path (here a server command that fails its start)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            for path in (topology, processes, proc):
                path.mkdir()
            for ordinal in range(2):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            command = tmp / "server.sh"
            command.write_text("#!/usr/bin/env bash\nexit 3\n")
            command.chmod(0o755)
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp)}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file",
                 str(tmp / "state.json"), "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"),
                 "--health-url", "http://127.0.0.1:1/health", "--timeout-seconds", "5", "--poll-seconds", "0.1",
                 "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root",
                 str(proc), "--gpu-count", "2", "--gpu-ids", "0", "1", "--gpu-poll-seconds", "0.1",
                 "--gpu-timeout-seconds", "2", "--host-memory-need-bytes", "0", "--measure", "agentic-c64=true",
                 "--client-max-seconds", "agentic-c64=330", "--run-dir", str(tmp / "rj"), "--execute"],
                env=env, text=True, capture_output=True, timeout=120)
            self.assertNotEqual(done.returncode, 0)
            summary = json.loads((tmp / "rj" / "run.json").read_text())
            self.assertEqual(summary["client_max_seconds"]["measures"], {"agentic-c64": 330.0})
            self.assertEqual(summary["client_max_seconds"]["rule"], MS.CLIENT_MAX_SECONDS_RULE)

    def test_warmup_requests_measure_is_recorded_in_run_json(self) -> None:
        """run --warmup-requests-measure NAME=N records the warmup in run.json (warmup_requests, written on every exit
        path, here a server command that fails its start) and labels the client's point "per-lane-N"
        (label_warmup_points, beside a fast-warmup and a standard point); a NAME that is no --measure, an N outside
        1-9 and a NAME that is also a --fast-warmup-measure are refused."""
        sys.path.insert(0, str(HERE))
        os.environ.setdefault("AMD_TRACKING_ROOT", str(AMD))
        try:
            import manage_server as MS
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            for path in (topology, processes, proc):
                path.mkdir()
            for ordinal in range(2):
                node = topology / str(ordinal + 2)
                node.mkdir()
                (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
                (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
            command = tmp / "server.sh"
            command.write_text("#!/usr/bin/env bash\nexit 3\n")
            command.chmod(0o755)
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp)}
            base = [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file",
                    str(tmp / "state.json"), "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"),
                    "--health-url", "http://127.0.0.1:1/health", "--timeout-seconds", "5", "--poll-seconds", "0.1",
                    "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root",
                    str(proc), "--gpu-count", "2", "--gpu-ids", "0", "1", "--gpu-poll-seconds", "0.1",
                    "--gpu-timeout-seconds", "2", "--host-memory-need-bytes", "0",
                    "--measure", "agentic-c64-warmup-3=true"]
            done = subprocess.run([*base, "--run-dir", str(tmp / "run"), "--warmup-requests-measure",
                                   "agentic-c64-warmup-3=3", "--execute"], env=env, text=True, capture_output=True,
                                  timeout=120)
            self.assertNotEqual(done.returncode, 0)
            summary = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(summary["status"], "failed")
            warm = summary["warmup_requests"]
            self.assertEqual((warm["measures"], warm["labels"], warm["variable"], warm["option"],
                              warm["preset_requests_per_lane"]),
                             ({"agentic-c64-warmup-3": 3}, {"agentic-c64-warmup-3": "per-lane-3"},
                              "AIPERF_EXTRA_INPUTS", "--warmup-requests-per-lane", 10))
            self.assertNotIn("fast_warmup", summary)
            plain = subprocess.run([*base, "--run-dir", str(tmp / "plain"), "--execute"], env=env, text=True,
                                   capture_output=True, timeout=120)
            self.assertNotEqual(plain.returncode, 0)
            self.assertNotIn("warmup_requests", json.loads((tmp / "plain" / "run.json").read_text()))
            for bad, says in ((("--warmup-requests-measure", "nosuch=3"), "'nosuch' is not a --measure name"),
                              (("--warmup-requests-measure", "agentic-c64-warmup-3=10"), "N is an integer in 1-9"),
                              (("--warmup-requests-measure", "agentic-c64-warmup-3=3", "--fast-warmup-measure",
                                "agentic-c64-warmup-3"), "is also a --fast-warmup-measure")):
                with self.subTest(bad=bad):
                    stray = subprocess.run([*base, "--run-dir", str(tmp / "stray"), *bad], env=env, text=True,
                                           capture_output=True)
                    self.assertEqual(stray.returncode, 2)
                    self.assertIn(says, stray.stderr)
            args = MS.parse_args(base[2:] + ["--measure", "agentic-c64-fast-warmup=true", "--measure",
                                             "agentic-c64=true", "--run-dir", str(tmp / "x"),
                                             "--warmup-requests-measure", "agentic-c64-warmup-3=3",
                                             "--fast-warmup-measure", "agentic-c64-fast-warmup"])
            clients = [{"measure": m, "point": {"admissible": True}} for m in
                       ("agentic-c64-warmup-3", "agentic-c64-fast-warmup", "agentic-c64")] + [{"measure": "x"}]
            MS.label_warmup_points(clients, args)
            self.assertEqual([c.get("point", {}).get("warmup") for c in clients],
                             ["per-lane-3", "infx-fast", None, None])

    def profile_server_run(self, tmp: Path, *extra: str, start_status: int = 200) -> tuple[subprocess.CompletedProcess, dict, list]:
        """run (no --config) against a stand-in server answering /health, /start_profile and /stop_profile: it logs
        each control call with its payload and, on a stop, writes one record a rank into the profile's output_dir."""
        sys.path.insert(0, str(HERE))
        try:
            from test_reference_recipes import free_port
        finally:
            sys.path.pop(0)
        topology, processes, proc, drm = tmp / "topology", tmp / "processes", tmp / "proc", tmp / "drm"
        for path in (topology, processes, proc, drm):
            path.mkdir()
        for ordinal in range(2):
            node = topology / str(ordinal + 2)
            node.mkdir()
            (node / "gpu_id").write_text(f"{1000 + ordinal}\n")
            (node / "properties").write_text(f"location_id {ordinal * 4096}\n")
        port, calls = free_port(), tmp / "calls.jsonl"
        (tmp / "fake_server.py").write_text(
            "import http.server, json, os, sys, time\n"
            "port, calls, start_status = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])\n"
            "state = {}\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def reply(self, status):\n"
            "        self.send_response(status); self.end_headers(); self.wfile.write(b'{}')\n"
            "    def do_GET(self):\n"
            "        self.reply(200)\n"
            "    def do_POST(self):\n"
            "        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')\n"
            "        with open(calls, 'a') as f:\n"
            "            f.write(json.dumps({'path': self.path, 'body': body, 't': time.time()}) + '\\n')\n"
            "        if self.path == '/start_profile':\n"
            "            state['dir'] = body['output_dir']\n"
            "            return self.reply(start_status)\n"
            "        if self.path == '/stop_profile':\n"
            "            for r in range(2):\n"
            "                open(os.path.join(state['dir'], f'p-DP{r}.expert-load.pt'), 'wb').write(b'x')\n"
            "        self.reply(200)\n"
            "    def log_message(self, *a): pass\n"
            "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n")
        command = tmp / "server.sh"
        command.write_text(f"#!/usr/bin/env bash\n: \"$GPU_IDS\"\nexec {shlex.quote(sys.executable)} {shlex.quote(str(tmp / 'fake_server.py'))} "
                           f"{port} {shlex.quote(str(calls))} {start_status}\n")
        command.chmod(0o755)
        # measurement_record.py's begin and finish list the GPU processes with `amd-smi process --json`: a stub first
        # on PATH answers it (no process), so the test queries no GPU; its calls are logged
        stubs = tmp / "bin"
        stubs.mkdir()
        (stubs / "amd-smi").write_text(f"#!/usr/bin/env bash\necho \"$*\" >> {shlex.quote(str(tmp / 'smi.log'))}\n"
                                       "echo '[]'\n")
        (stubs / "amd-smi").chmod(0o755)
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp),
               "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}"}
        done = subprocess.run(
            [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file", str(tmp / "state.json"),
             "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"),
             "--health-url", f"http://127.0.0.1:{port}/health", "--timeout-seconds", "60", "--poll-seconds", "0.1",
             "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root", str(proc),
             "--drm-root", str(drm), "--gpu-count", "2", "--gpu-ids", "0", "1", "--gpu-poll-seconds", "0.1",
             "--gpu-timeout-seconds", "2", "--host-memory-need-bytes", "0", "--run-dir", str(tmp / "run"),
             "--stop-grace-seconds", "10", *extra, "--execute"],
            env=env, text=True, capture_output=True, timeout=300)
        summary = json.loads((tmp / "run" / "run.json").read_text())
        logged = [json.loads(line) for line in calls.read_text().splitlines()] if calls.is_file() else []
        return done, summary, logged

    def test_server_profile_frames_each_measured_clients_window_on_every_exit(self) -> None:
        """run --server-profile EXPERT_LOAD: /start_profile once a measured client's window is open (output_dir
        DIR/<measure>), /stop_profile when the client ends, also when it fails; an unmeasured client gets none; both
        calls and their times are in the client's record and run.json server_profile."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            prof = tmp / "prof"
            done, summary, calls = self.profile_server_run(
                tmp, "--keep-going", "--client-command", "true", "--measure", "hour=sleep 1",
                "--measure", "broken=exit 3", "--server-profile", "EXPERT_LOAD", "--server-profile-dir", str(prof))
            self.assertEqual(summary["status"], "client-failed", done.stderr[-3000:])
            self.assertTrue(summary["stop"]["process_group_empty"])
            self.assertEqual([(c["path"], c["body"]) for c in calls], [
                ("/start_profile", {"activities": ["EXPERT_LOAD"], "output_dir": str(prof / "hour")}),
                ("/stop_profile", {}),
                ("/start_profile", {"activities": ["EXPERT_LOAD"], "output_dir": str(prof / "broken")}),
                ("/stop_profile", {})])
            clients = summary["clients"]
            self.assertNotIn("server_profile", clients[0])
            for client, rc in zip(clients[1:], (0, 3)):
                record = client["server_profile"]
                self.assertEqual(client["rc"], rc)
                self.assertEqual((record["start"]["status"], record["stop"]["status"]), (200, 200))
                self.assertEqual(record["stop"]["files"], ["p-DP0.expert-load.pt", "p-DP1.expert-load.pt"])
                # the profile frames the client: start before it, stop after it (run.json's times are whole seconds)
                self.assertLessEqual(record["start"]["answered_at"][:19], client["started_at"][:19])
                self.assertGreaterEqual(record["stop"]["requested_at"][:19], client["finished_at"][:19])
            top = summary["server_profile"]
            self.assertEqual((top["activities"], top["dir"], sorted(top["measures"])),
                             (["EXPERT_LOAD"], str(prof), ["broken", "hour"]))
            self.assertEqual(top["measures"]["hour"], clients[1]["server_profile"])

    def test_server_profile_phase_profiling_frames_only_aiperfs_profiling_phase(self) -> None:
        """--server-profile-phase profiling: no call while the client warms up; /start_profile once its aiperf.log
        reports the profiling phase started, /stop_profile once it reports it complete (an hour's warm-up was 31 % of a
        whole-client recording); a client whose phase never starts gets no profile."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            log = tmp / "run" / "hour" / "result" / "aiperf_artifacts" / "logs" / "aiperf.log"
            line = "2026-12-06 16:33:03.777 - PhaseRunner - NOTICE - Phase profiling (profiling) {} | x"
            hour = (f"mkdir -p {shlex.quote(str(log.parent))}; echo 'Phase warmup (warmup) started' > {shlex.quote(str(log))}; "
                    f"sleep 1.5; echo {shlex.quote(line.format('started'))} >> {shlex.quote(str(log))}; sleep 1.5; "
                    f"echo {shlex.quote(line.format('complete'))} >> {shlex.quote(str(log))}; sleep 1.5")
            done, summary, calls = self.profile_server_run(
                tmp, "--keep-going", "--measure", f"hour={hour}", "--measure", "nophase=sleep 1",
                "--server-profile", "EXPERT_LOAD", "--server-profile-phase", "profiling")
            self.assertEqual(summary["status"], "ok", done.stderr[-3000:])
            self.assertEqual([c["path"] for c in calls], ["/start_profile", "/stop_profile"])
            hour_client, nophase = summary["clients"]
            record = hour_client["server_profile"]
            self.assertEqual((record["phase"], record["phase_started"]), ("profiling", True))
            self.assertEqual((record["start"]["status"], record["stop"]["status"]), (200, 200))
            self.assertEqual(record["stop"]["files"], ["p-DP0.expert-load.pt", "p-DP1.expert-load.pt"])
            # inside the client: the start 1.5 s after its warm-up began, the stop 1.5 s later, before it ended
            utc = lambda text: datetime.datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").timestamp()  # noqa: E731
            self.assertGreaterEqual(calls[1]["t"] - calls[0]["t"], 1.0)
            self.assertGreaterEqual(utc(record["start"]["requested_at"]), utc(hour_client["started_at"]) + 1)
            self.assertLessEqual(utc(record["stop"]["answered_at"]), utc(hour_client["finished_at"]))
            self.assertEqual((nophase["server_profile"]["phase_started"], "start" in nophase["server_profile"]),
                             (False, False))
        refused = subprocess.run([sys.executable, str(PORT), "run", "--server-profile-phase", "profiling"],
                                 env={**os.environ, "AMD_TRACKING_ROOT": str(AMD)}, text=True, capture_output=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("--server-profile-phase needs --server-profile", refused.stderr)

    def test_server_profile_phase_reads_only_the_lines_this_client_writes(self) -> None:
        """A resumed start's run directory still holds the earlier start's aiperf.log, with both phase lines, and AIPerf
        appends to it: the watch reads only what follows (r3-place's drift-o control posted /start_profile and
        /stop_profile at once and framed 0 routes); a client that rewrites the log is read whole."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            line = "2026-12-06 16:33:03.777 - PhaseRunner - NOTICE - Phase profiling (profiling) {} | x"
            measures = []
            for measure, first in (("appended", ">>"), ("rewritten", ">")):
                log = tmp / "run" / measure / "result" / "aiperf_artifacts" / "logs" / "aiperf.log"
                log.parent.mkdir(parents=True)
                stale = "".join(f"stale start {line.format(x)}\n" for x in ("started", "complete"))
                log.write_text(stale)
                q = shlex.quote(str(log))
                measures += ["--measure", f"{measure}=echo 'Phase warmup (warmup) started' {first} {q}; sleep 1.5; "
                             f"echo {shlex.quote(line.format('started'))} >> {q}; sleep 1.5; "
                             f"echo {shlex.quote(line.format('complete'))} >> {q}; sleep 1.5"]
            done, summary, calls = self.profile_server_run(
                tmp, "--keep-going", *measures, "--server-profile", "EXPERT_LOAD", "--server-profile-phase", "profiling")
            self.assertEqual(summary["status"], "ok", done.stderr[-3000:])
            self.assertEqual([c["path"] for c in calls], ["/start_profile", "/stop_profile"] * 2)
            utc = lambda text: datetime.datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").timestamp()  # noqa: E731
            for k, client in enumerate(summary["clients"]):
                record = client["server_profile"]
                self.assertEqual((record["phase_started"], record["start"]["status"], record["stop"]["status"]),
                                 (True, 200, 200))
                # the calls frame this client's phase: 1.5 s apart, the start 1.5 s after the client began
                self.assertGreaterEqual(calls[2 * k + 1]["t"] - calls[2 * k]["t"], 1.0, k)
                self.assertGreaterEqual(utc(record["start"]["requested_at"]), utc(client["started_at"]) + 1)
                self.assertEqual(record["aiperf_log_skipped_bytes"], len(stale.encode()))

    def test_a_refused_server_profile_skips_its_client_and_no_option_posts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            done, summary, calls = self.profile_server_run(
                tmp, "--measure", "hour=sleep 30", "--server-profile", "EXPERT_LOAD", start_status=400)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(summary["status"], "client-failed")
            self.assertEqual([c["path"] for c in calls], ["/start_profile"])
            client = summary["clients"][0]
            self.assertEqual((client["rc"], client["skipped"]), (None, "server-profile-start-failed"))
            self.assertEqual(client["server_profile"]["start"]["status"], 400)
            self.assertNotIn("stop", client["server_profile"])
            self.assertEqual(summary["server_profile"]["dir"], str(tmp / "run" / "server-profile"))
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            done, summary, calls = self.profile_server_run(tmp, "--measure", "hour=true")
            self.assertEqual(summary["status"], "ok", done.stderr[-3000:])
            self.assertEqual(calls, [])
            self.assertNotIn("server_profile", summary)
            self.assertNotIn("server_profile", summary["clients"][0])

    def test_server_profile_reaches_the_emitted_job_only_when_given(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke-agentic-c256",
                             "--server-profile", "EXPERT_LOAD")
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            self.assertIn(f" --server-profile EXPERT_LOAD \\\n  --server-profile-dir {(tmp / 'run' / 'server-profile').resolve()} "
                          f"\\\n  --measure-tool {HERE / 'server_profile.py'} ", job)
            self.assertIn(f"  {HERE / 'server_profile.py'}\n", job)  # its hash is checked when the job starts
            self.assertEqual(json.loads(done.stdout)["server_profile"]["activities"], "EXPERT_LOAD")
            self.assertNotIn("--server-profile-phase", job)  # the default frames the whole client
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke-agentic-c256",
                             "--server-profile", "EXPERT_LOAD", "--server-profile-phase", "profiling")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(" --server-profile-phase profiling \\\n", (tmp / "job.sh").read_text())
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke-agentic-c256")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("server-profile", (tmp / "job.sh").read_text())
            self.assertNotIn("server_profile", json.loads(done.stdout))
            refused = subprocess.run([sys.executable, str(PORT), "run", "--server-profile-dir", str(tmp)],
                                     env={**os.environ, "AMD_TRACKING_ROOT": str(AMD)}, text=True, capture_output=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("--server-profile-dir needs --server-profile", refused.stderr)

    def test_an_emitted_config_job_keeps_the_callers_measure_tools_and_results(self) -> None:
        """run --config --measure NAME=CMD --measure-tool T --measure-result NAME=GLOB: the caller's tools and results
        reach the job beside the configuration's (its record hashes the measured client's tool, the job checks it
        before it starts); a tool the configuration measures already is not repeated."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            proxy, log_tool = HERE.parent / "tokenspeed/serving/step_proxy.py", HERE.parent / "tokenspeed/serving/batch_log.py"
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke",
                             "--measure", f"step-proxy=python3 {proxy} drive --out {tmp / 'proxy'}",
                             "--measure-tool", str(proxy), "--measure-tool", str(log_tool),
                             "--measure-tool", str(PORT.parent / "recipes/deepseek-v4.1-flash/vllm-dspark5-dp2.sh"),
                             "--measure-result", f"step-proxy={tmp / 'proxy'}/*.json")
            self.assertEqual(done.returncode, 0, done.stderr)
            job = (tmp / "job.sh").read_text()
            run_argv = job.split(" run \\\n", 1)[1]
            self.assertIn(f"  --measure-tool {proxy} \\\n  --measure-tool {log_tool} \\\n  "
                          f"--measure-result 'step-proxy={tmp / 'proxy'}/*.json' \\\n  --measure ", run_argv)
            self.assertEqual(run_argv.count("vllm-dspark5-dp2.sh \\\n"), 2)  # --command-file and its one --measure-tool
            sums = job.split("<<'TOOL_SUMS'\n", 1)[1].split("TOOL_SUMS\n", 1)[0]
            self.assertIn(f"  {proxy}\n", sums)
            self.assertIn(f"  {log_tool}\n", sums)
            self.assertEqual(json.loads(done.stdout)["caller_measure"],
                             {"tools": [str(proxy), str(log_tool)], "results": [f"step-proxy={tmp / 'proxy'}/*.json"]})
            done = self.emit(tmp, "agentic-vllm-dp2-umbp-c256.json", "--client", "smoke")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("step_proxy.py", (tmp / "job.sh").read_text())
            self.assertNotIn("caller_measure", json.loads(done.stdout))

    def test_recipe_root_is_needed_for_a_toolkit_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done = self.emit(Path(name), "agentic-vllm-dp2-umbp-c256.json", root=None)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("is not a file in", done.stderr)

    def test_an_agentic_client_of_another_framework_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            config = json.loads((CONFIGS / "agentic-sglang-dp2tp2-c64.json").read_text())
            for client in config["clients"]:
                if client["kind"] == "infx-agentic":
                    client["framework"] = "vllm"
            (tmp / "cfg").mkdir()
            path = tmp / "cfg" / "c.json"
            path.write_text(json.dumps(config))
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--config", str(path), "--recipe-root", str(HERE / "recipes"),
                 "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex", str(tmp),
                 "--run-dir", str(tmp / "run"), "--emit-job", str(tmp / "job.sh")],
                env=env, text=True, capture_output=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("is not the recipe's engine sglang", done.stderr)

    def test_without_amd_tracking_it_says_what_to_set(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
        done = subprocess.run([sys.executable, str(PORT), "--help"], env=env, text=True, capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("set AMD_TRACKING_ROOT", done.stderr)
        # run --print-argv needs it too, and both the refusal and run's help say so
        done = subprocess.run([sys.executable, str(PORT), "run", "--config", str(CONFIGS / "agentic-vllm-tp2-c64.json"),
                               "--model-path", "/m", "--print-argv"], env=env, text=True, capture_output=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("set AMD_TRACKING_ROOT", done.stderr)
        self.assertIn("run --print-argv included", done.stderr)
        env = {**env, "AMD_TRACKING_ROOT": str(AMD), "COLUMNS": "400"}
        done = subprocess.run([sys.executable, str(PORT), "run", "--help"], env=env, text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        line = next(x for x in done.stdout.splitlines() if x.lstrip().startswith("--print-argv"))
        self.assertIn("needs --config and --model-path, and AMD_TRACKING_ROOT in the environment", line)

    @unittest.skipUnless(os.environ.get("SERVING_PORT_ORIGINAL_TESTS") == "1",
                         "SERVING_PORT_ORIGINAL_TESTS=1 runs amd-tracking's manage_server tests (about 8 minutes)")
    def test_amd_tracking_tests_pass_with_the_port_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tree = Path(name) / "amd-tracking"
            tree.mkdir()
            archive = subprocess.run(["git", "-C", str(AMD), "archive", "HEAD"], capture_output=True, check=True)
            subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
            shutil.copy(PORT, tree / "skills/inference_engine/benchmark/scripts/manage_server.py")
            env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            done = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                 "apps/inference_engine_benchmark/tests/test_tools.py", "-k", ORIGINAL_TESTS],
                # its own session: amd-tracking's test_a_client_stops_when_its_server_dies signals its process group,
                # which fails when pytest is not the group's leader (e.g. a background script's child)
                cwd=tree, env=env, text=True, capture_output=True, start_new_session=True)
            self.assertEqual(done.returncode, 0, done.stdout[-4000:] + done.stderr[-2000:])
            print(f"amd-tracking test_tools.py -k '{ORIGINAL_TESTS}' with the port: {done.stdout.splitlines()[-1]}")


if __name__ == "__main__":
    unittest.main()
