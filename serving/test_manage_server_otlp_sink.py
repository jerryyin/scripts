"""run --otlp-sink (OTLP_SINK_RULE): the job's trace receiver, serving/otlp_sink.py, runs in its own process group from
before the server's start to after its stop on every exit path, and with --config the emitted job runs it on
127.0.0.1:<server port + 4> with the recipe's RECIPE_OTLP_TRACES_ENDPOINT pointed at it. No GPU, no server.
AMD_TRACKING_ROOT names the amd-tracking checkout (manage_server.py imports it); without it every test is skipped."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIG = "agentic-dp2tp2-fp8-mixed-gate10-16.json"  # amd-tracking's DP2TP2 C=128 configuration


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_otlp", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class OtlpSinkJobTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(HERE))
        try:
            from test_otlp_sink import RID, trace_rs_body, trace_rs_span
        finally:
            sys.path.pop(0)
        cls.body = json.dumps(trace_rs_body([trace_rs_span(RID, "1800000000000000000", ("scheduled",), "stop")]))
        cls.m = load_port()

    def emit(self, tmp: Path, *extra: str, root: Path | None = HERE / "recipes") -> subprocess.CompletedProcess:
        config = Path(AMD) / "apps/inference_engine_benchmark/config/serving/deepseek-v4.1-flash" / CONFIG
        env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
        argv = [sys.executable, str(PORT), "run", "--config", str(config), "--model-path", "/m", "--tokenspeed-source",
                str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"), "--emit-job",
                str(tmp / "job.sh"), "--server-port", "32600", "--client", "smoke", *extra]
        if root is not None:
            argv += ["--recipe-root", str(root)]
        return subprocess.run(argv, env=env, text=True, capture_output=True)

    def test_start_and_stop_keep_the_spans_and_counters(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            run_dir = Path(name) / "run"
            listen = f"127.0.0.1:{free_port()}"
            sink = self.m.start_otlp_sink(listen, run_dir)
            try:
                self.assertEqual(sink["endpoint"], f"http://{listen}/v1/traces")
                self.assertEqual(os.getpgid(sink["pid"]), sink["process_group"])
                self.assertNotEqual(sink["process_group"], os.getpgid(0))
                request = urllib.request.Request(sink["endpoint"], data=self.body.encode(),
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    self.assertEqual(response.status, 200)
            finally:
                stopped = self.m.stop_otlp_sink(sink)
            self.assertEqual((stopped["returncode"], stopped["process_group_empty"]), (0, True))
            self.assertEqual((stopped["counters"]["spans"], stopped["counters"]["stopped"]), (1, True))
            self.assertNotIn("process", stopped)
            spans = (run_dir / "otlp-traces.jsonl").read_text().splitlines()
            self.assertEqual(len(spans), 1)
            self.assertEqual(json.loads(spans[0])["span"]["name"], "tokenspeed.request")
            self.assertTrue((run_dir / "otlp-sink.log").is_file())
            # a sink that cannot listen (its port taken) is stopped and refused
            with socket.socket() as busy:
                busy.bind(("127.0.0.1", 0))
                busy.listen()
                with self.assertRaisesRegex(RuntimeError, "did not listen"):
                    self.m.start_otlp_sink(f"127.0.0.1:{busy.getsockname()[1]}", run_dir, timeout_seconds=10)

    def test_a_failed_start_still_stops_the_sink_and_records_it(self) -> None:
        """A server that fails its start: run.json has otlp_sink with the sink stopped (exit 0, group gone) and its
        counters; run without --otlp-sink has none."""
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
                    "--gpu-timeout-seconds", "2", "--host-memory-need-bytes", "0", "--measure", "agentic=true"]
            listen = f"127.0.0.1:{free_port()}"
            done = subprocess.run([*base, "--run-dir", str(tmp / "run"), "--otlp-sink", listen, "--execute"], env=env,
                                  text=True, capture_output=True, timeout=120)
            self.assertNotEqual(done.returncode, 0)
            summary = json.loads((tmp / "run" / "run.json").read_text())
            self.assertEqual(summary["status"], "failed")
            sink = summary["otlp_sink"]
            self.assertEqual((sink["listen"], sink["returncode"], sink["process_group_empty"]), (listen, 0, True))
            self.assertEqual((sink["counters"]["spans"], sink["counters"]["stopped"]), (0, True))
            self.assertEqual(sink["spans"], str(tmp / "run" / "otlp-traces.jsonl"))
            plain = subprocess.run([*base, "--run-dir", str(tmp / "plain"), "--execute"], env=env, text=True,
                                   capture_output=True, timeout=120)
            self.assertNotEqual(plain.returncode, 0)
            self.assertNotIn("otlp_sink", json.loads((tmp / "plain" / "run.json").read_text()))
            for bad, says in ((("--otlp-sink",), "--otlp-sink without HOST:PORT needs --config"),
                              (("--otlp-sink", "nohost"), "--otlp-sink nohost: expected HOST:PORT")):
                refused = subprocess.run([*base, "--run-dir", str(tmp / "x"), *bad], env=env, text=True,
                                         capture_output=True)
                self.assertEqual(refused.returncode, 2)
                self.assertIn(says, refused.stderr)

    def test_the_emitted_job_runs_the_sink_in_its_port_block_with_the_recipe_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            done = self.emit(tmp, "--otlp-sink")
            self.assertEqual(done.returncode, 0, done.stderr)
            meta = json.loads(done.stdout)
            endpoint = "http://127.0.0.1:32604/v1/traces"
            self.assertEqual((meta["otlp_sink"]["listen"], meta["otlp_sink"]["endpoint"]), ("127.0.0.1:32604", endpoint))
            self.assertEqual(meta["recipe_env_overrides"], {"RECIPE_OTLP_TRACES_ENDPOINT": endpoint})
            self.assertEqual(meta["recipe_argv"]["variant"]["otlp_traces_endpoint"], endpoint)
            argv = meta["recipe_argv"]["argv"]
            self.assertEqual(argv[argv.index("--otlp-traces-endpoint") + 1:argv.index("--otlp-traces-endpoint") + 4],
                             [endpoint, "--trace-sample-ratio", "1"])
            job = (tmp / "job.sh").read_text()
            words = shlex.split(job[job.index("exec python3 "):].replace("\\\n", " "))
            self.assertEqual(words[words.index("--otlp-sink") + 1], "127.0.0.1:32604")
            self.assertIn(f"RECIPE_OTLP_TRACES_ENDPOINT={endpoint}", words)
            measured = [words[i + 1] for i, w in enumerate(words) if w == "--measure-tool"]
            self.assertIn(str(HERE / "otlp_sink.py"), measured)
            # a TokenSpeed recipe of the port measures its common script and its siblings, as amd-tracking's root does
            self.assertTrue({str(HERE / "recipes/deepseek-v4.1-flash" / f"{e}-dspark5-common.sh")
                             for e in ("tokenspeed", "vllm", "sglang")} <= set(measured), measured)
            sums = job.split("<<'TOOL_SUMS'\n", 1)[1].split("TOOL_SUMS\n", 1)[0]
            self.assertIn(str(HERE / "otlp_sink.py"), [line.split("  ", 1)[1] for line in sums.splitlines()])
            parsed = self.m.parse_args(words[words.index("run"):words.index("--gpu-ids")] + ["--gpu-ids", "6", "7"])
            self.assertEqual(parsed.otlp_sink, "127.0.0.1:32604")
            explicit = self.emit(tmp, "--otlp-sink", "127.0.0.1:40001")
            self.assertEqual(explicit.returncode, 0, explicit.stderr)
            self.assertEqual(json.loads(explicit.stdout)["otlp_sink"]["endpoint"], "http://127.0.0.1:40001/v1/traces")
            plain = self.emit(tmp)
            self.assertEqual(plain.returncode, 0, plain.stderr)
            self.assertNotIn("otlp_sink", json.loads(plain.stdout))
            self.assertNotIn("otlp", (tmp / "job.sh").read_text())
            # amd-tracking's recipes have no trace knob; the endpoint set twice is refused
            refused = self.emit(tmp, "--otlp-sink", root=None)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("does not name RECIPE_OTLP_TRACES_ENDPOINT", refused.stderr)
            refused = self.emit(tmp, "--otlp-sink", "--recipe-env", "RECIPE_OTLP_TRACES_ENDPOINT=http://h:1/v1/traces")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("--otlp-sink sets RECIPE_OTLP_TRACES_ENDPOINT itself", refused.stderr)


if __name__ == "__main__":
    unittest.main()
