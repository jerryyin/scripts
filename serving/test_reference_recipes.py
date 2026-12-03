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
CONCS = {
    "sglang-dspark5-tp2.sh": (1, 2, 4, 8, 16, 32, 64),
    "sglang-dspark5-tp4.sh": (1, 2, 4, 8, 16),
    "vllm-dspark5-tp2.sh": (1, 2, 4, 8, 16, 32, 64),
    "vllm-dspark5-tp4.sh": (1, 2, 4, 8, 16, 32, 64),
}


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
        for name, conc in (("vllm-dspark5-dp2.sh", "256"), ("vllm-dspark5-tp2.sh", "64")):
            with self.subTest(name=name):
                off = record(name, RECIPE_CONC=conc)
                self.assertNotIn("VLLM_LOG_STATS_INTERVAL", off["env"])
                on = record(name, RECIPE_CONC=conc, RECIPE_LOG_STATS_INTERVAL="1")
                self.assertEqual(on["argv"], off["argv"])
                self.assertEqual(on["env"], {**off["env"], "VLLM_LOG_STATS_INTERVAL": "1"})
                self.assertEqual(on["variant"]["log_detail"], "log_stats_interval=1")
                self.assertEqual(print_argv(name, RECIPE_CONC=conc, RECIPE_LOG_STATS_INTERVAL="x").returncode, 2)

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
# UMBP server log a line and sleep, `-c` prints the fake mori directory.
FAKE_PYTHON = textwrap.dedent(
    """\
    #!/usr/bin/env bash
    set -euo pipefail
    log=$FAKE_LOG
    if [[ $1 == -c ]]; then echo "$FAKE_MORI"; exit 0; fi
    port=""; prev=""; for a in "$@"; do [[ $prev == --port ]] && port=$a; prev=$a; done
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
      echo "engine $port HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES" >> "$log"
      [[ -n ${FAKE_ENGINE_EXIT:-} ]] && { sleep 1; exit "$FAKE_ENGINE_EXIT"; }
      serve
    fi
    if [[ $2 == vllm_router.launch_router ]]; then echo "router PYTHONPATH=${PYTHONPATH:-}" >> "$log"; serve; fi
    echo "unknown $*" >> "$log"; exit 9
    """
)


class StartRuleTest(unittest.TestCase):
    def test_every_layout_consumes_gpu_ids_and_parses(self) -> None:
        """manage_server.py start's rules for a command file: bash -n, names GPU_IDS, no fixed HIP_VISIBLE_DEVICES."""
        for path in sorted(RECIPES.glob("*-dspark5-*.sh")):
            if path.name.endswith("-common.sh"):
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


class SupervisorTest(unittest.TestCase):
    def start(self, tmp: Path, **extra: str) -> subprocess.Popen:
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
               "VLLM_ROUTER_PATH": "/opt/router", "FAKE_LOG": str(tmp / "log"), "FAKE_MORI": str(mori), **extra}
        return subprocess.Popen(["bash", str(RECIPES / "vllm-dspark5-dp2.sh")], env=env, start_new_session=True,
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


if __name__ == "__main__":
    unittest.main()
