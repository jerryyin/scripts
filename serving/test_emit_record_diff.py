"""emit_record_diff.py: an emit record's recipe argv and server_env against a reference's, per-run paths masked.
No GPU, no server: synthetic emit records shaped as manage_server.py run --config --emit-job writes them."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "emit_record_diff.py"


def record(path: Path, wd: str, extra: list[str] = (), env: dict | None = None, clients=None) -> str:
    argv = ["python3", "-m", "tokenspeed.serve", "--chunked-prefill-size", "32768",
            "--memory-watchdog-dir", wd, *extra]
    server_env = {"RECIPE_MEMORY_WATCHDOG_DIR": wd, "RECIPE_GPU_MEMORY_UTILIZATION": "0.75", **(env or {})}
    path.write_text(json.dumps({"recipe_argv": {"argv": argv}, "server_env": server_env,
                                "clients": clients or [{"name": "smoke"}]}))
    return str(path)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


class EmitRecordDiff(unittest.TestCase):
    def test_same_but_the_masked_directory_and_a_changed_word(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/runs/hour1/wd")
            same = record(d / "same.json", "/runs/hour/wd",
                          clients=[{"name": "agentic-c1024", "env": {"DURATION": "3600", "OTHER": "x"}}])
            other = record(d / "other.json", "/runs/short/wd", ["--torch-memory-reserve-gib", "20"],
                           {"RECIPE_TORCH_MEMORY_RESERVE_GIB": "20"})
            unmasked = run(ref, same)
            self.assertEqual(unmasked.returncode, 1)
            done = run(ref, same, "--mask-env", "RECIPE_MEMORY_WATCHDOG_DIR")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("same as", done.stdout)
            self.assertIn("agentic-c1024 {'DURATION': '3600'}", done.stdout)
            done = run(ref, same, other, "--mask-env", "RECIPE_MEMORY_WATCHDOG_DIR", "--json")
            self.assertEqual(done.returncode, 1)
            res = json.loads(done.stdout)
            self.assertTrue(res[same]["same"])
            self.assertEqual(res[other]["argv_changes"], ["+ --torch-memory-reserve-gib", "+ 20"])
            self.assertEqual(res[other]["server_env_differs"], ["RECIPE_TORCH_MEMORY_RESERVE_GIB"])

    def test_mask_path_and_regex_then_text_diffs_of_env_and_job(self) -> None:
        """Two requests' records differ only by their directories and TMPDIR links: --mask-path and --mask-re make
        argv, server_env and client env equal; --text-diff compares the .env and job.job companions after the same
        masks, and a real change there is a unified-diff line and exit 1."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/cache/r2-trace5/wd", ["--log", "/tmp/lrl-0a1b/x"],
                         clients=[{"name": "agentic-c1024", "env": {"AIPERF_EXTRA_INPUTS": "/cache/r2-trace5/in"}}])
            new = record(d / "new.json", "/cache/r3-trace3/trace/wd", ["--log", "/tmp/lrl-ff99/x"],
                         clients=[{"name": "agentic-c1024", "env": {"AIPERF_EXTRA_INPUTS": "/cache/r3-trace3/trace/in"}}])
            masks = ["--mask-path", "/cache/r2-trace5/=<REQ>/", "--mask-path", "/cache/r3-trace3/trace/=<REQ>/",
                     "--mask-re", "/tmp/lrl-[0-9a-f]*=<TMP>"]
            self.assertEqual(run(ref, new).returncode, 1)
            done = run(ref, new, *masks, "--json")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            res = json.loads(done.stdout)[new]
            self.assertTrue(res["same"])
            self.assertEqual(res["clients"][0]["env"], {"AIPERF_EXTRA_INPUTS": "<REQ>/in"})
            (d / "ref.env").write_text("A=/cache/r2-trace5/x\nT=/tmp/lrl-0a1b\nTOKENSPEED_X=1\n")
            (d / "new.env").write_text("A=/cache/r3-trace3/trace/x\nT=/tmp/lrl-ff99\nTOKENSPEED_X=1\n")
            (d / "ref.job").write_text("#!/bin/bash\ncd /cache/r2-trace5/job\nrun --port 29300\n")
            (d / "new.job").write_text("#!/bin/bash\ncd /cache/r3-trace3/trace/job\nrun --port 29380\n")
            pairs = ["--text-diff", str(d / "ref.env"), str(d / "new.env"),
                     "--text-diff", str(d / "ref.job"), str(d / "new.job")]
            done = run(ref, new, *masks, *pairs)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn(f"== text {d / 'ref.env'} -> {d / 'new.env'}: same", done.stdout)
            self.assertIn(f"== text {d / 'ref.job'} -> {d / 'new.job'}: differs", done.stdout)
            self.assertIn("  -run --port 29300\n  +run --port 29380\n", done.stdout)
            self.assertNotIn("cd ", done.stdout)  # the masked directory line is equal
            js = json.loads(run(ref, new, *masks, *pairs, "--json").stdout)
            self.assertEqual(js["text_diffs"][f"{d / 'ref.env'} -> {d / 'new.env'}"], [])
            self.assertEqual(js["text_diffs"][f"{d / 'ref.job'} -> {d / 'new.job'}"][2:],
                             ["@@ -3 +3 @@", "-run --port 29300", "+run --port 29380"])
            self.assertEqual(run(ref, new, "--mask-path", "nothing").returncode, 2)
            self.assertEqual(run(ref, new, "--mask-re", "(=x").returncode, 2)
            self.assertEqual(run(ref, new, "--text-diff", str(d / "ref.env"), str(d / "missing.env")).returncode, 2)

    def test_processes_compare_the_frontend_and_each_service(self) -> None:
        """--processes (PROCESSES_RULE): two records with the same engine argv whose Mooncake owner's words, an engine
        export and the frontend's port differ; without it they are the same, with it each difference is named, a
        service only one record has is added, and --mask-env reaches the services' words."""
        def rec(path: Path, protocol: str, port: str, extra_service: bool = False, wd: str = "/runs/a") -> str:
            owner = {"name": "mc-owner-numa0", "argv": ["mooncake_client", f"--protocol={protocol}",
                                                        f"--log={wd}/o.log"],
                     "env": {"MC_GID_INDEX": "1"}, "ready": "log:Starting", "timeout": 1800, "preamble": "", "log": "x"}
            services = [owner] + ([{**owner, "name": "mc-owner-numa1"}] if extra_service else [])
            recipe = {"argv": ["-m", "atom"], "env": {"ATOM_KV_OFFLOAD_EXTRA_CONFIG": protocol},
                      "frontend": {"argv": ["atomesh", "launch", "--port", port], "pythonpath": None,
                                   "wait_for_engine": True, "port": int(port), "exec": True},
                      "service": None, "services": services}
            path.write_text(json.dumps({"recipe_argv": recipe, "server_env": {"RECIPE_DIR": wd},
                                        "clients": [{"name": "smoke"}]}))
            return str(path)

        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = rec(d / "ref.json", "rdma", "8000")
            tcp = rec(d / "tcp.json", "tcp", "8000", wd="/runs/b")
            more = rec(d / "more.json", "rdma", "8001", extra_service=True)
            plain = run(ref, tcp, "--mask-env", "RECIPE_DIR")
            self.assertEqual(plain.returncode, 0, plain.stdout)
            done = run(ref, tcp, more, "--mask-env", "RECIPE_DIR", "--processes", "--json")
            self.assertEqual(done.returncode, 1)
            res = json.loads(done.stdout)
            self.assertEqual(res[tcp]["processes"], {
                "engine env": {"env_changed": {"ATOM_KV_OFFLOAD_EXTRA_CONFIG": ["rdma", "tcp"]}},
                "services[mc-owner-numa0]": {"argv_changes": ["- --protocol=rdma", "+ --protocol=tcp"]}})
            self.assertEqual(res[more]["processes"], {
                "frontend": {"argv_changes": ["- 8000", "+ 8001"], "fields_changed": {"port": [8000, 8001]}},
                "services[mc-owner-numa1]": {"added": True}})
            same = run(ref, ref, "--processes")
            self.assertEqual(same.returncode, 0, same.stdout)
            self.assertIn("processes: none differ", same.stdout)
            text = run(ref, tcp, "--mask-env", "RECIPE_DIR", "--processes")
            self.assertIn("services[mc-owner-numa0]: argv_changes ['- --protocol=rdma', '+ --protocol=tcp']", text.stdout)

    def test_refuses_a_file_that_is_no_emit_record(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.json", "/wd")
            (d / "run.json").write_text(json.dumps({"status": "ok"}))
            done = run(ref, str(d / "run.json"))
            self.assertEqual(done.returncode, 2)
            self.assertIn("not an emit record", done.stderr)
            self.assertEqual(run(ref).returncode, 2)  # no RECORD


    def test_env_files_that_differ_by_one_switch(self) -> None:
        """Two job env files that differ by one TOKENSPEED_DSV41_* switch: --env names it (exit 1); the same file
        twice is exit 0; --env-beside reads the <job>.env beside each <job>.emit.json; --mask-env masks a per-run
        path in the files; a file that does not source is exit 2; without an env flag the output is unchanged."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = record(d / "ref.emit.json", "/runs/a/wd")
            rec = record(d / "rec.emit.json", "/runs/a/wd")
            common = "TMPDIR=/runs/a/tmp\nexport TS_BIN=/envs/x/bin/ts\nexport PATH=/envs/x/bin:$PATH\nTOKENSPEED_DSV41_SELECTED_FP8=1\n"
            (d / "ref.env").write_text(common + "TOKENSPEED_DSV41_KV_E4M3=1\n")
            (d / "rec.env").write_text(common.replace("/runs/a/", "/runs/b/") + "TOKENSPEED_DSV41_PREFILL_FP8=1\n")
            plain = run(ref, rec)
            self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
            self.assertNotIn("env", plain.stdout.replace("server_env", ""))
            self.assertEqual(json.loads(run(ref, rec, "--json").stdout), {rec: {
                "argv_changes": [], "server_env_differs": [], "clients": [{"name": "smoke", "env": {}}], "same": True}})
            same = run(ref, rec, "--env", str(d / "ref.env"), str(d / "ref.env"))
            self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
            self.assertIn("added: none\n  removed: none\n  changed: none", same.stdout)
            done = run(ref, rec, "--env-beside", "--mask-env", "TMPDIR", "--json")
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            env = json.loads(done.stdout)["env_files"]
            self.assertEqual(env, [{"ref": str(d / "ref.env"), "record": str(d / "rec.env"),
                                    "added": {"TOKENSPEED_DSV41_PREFILL_FP8": "1"},
                                    "removed": {"TOKENSPEED_DSV41_KV_E4M3": "1"}, "changed": {}, "same": False}])
            text = run(ref, rec, "--env", str(d / "ref.env"), str(d / "rec.env"))
            self.assertEqual(text.returncode, 1)
            self.assertIn("    TMPDIR: /runs/a/tmp -> /runs/b/tmp", text.stdout)
            self.assertIn("  added:\n    TOKENSPEED_DSV41_PREFILL_FP8=1", text.stdout)
            (d / "empty.env").write_text("")
            added = run(ref, rec, "--env", str(d / "empty.env"), str(d / "ref.env")).stdout  # an exported PATH is kept
            self.assertIn("    TS_BIN=/envs/x/bin/ts\n", added)
            self.assertIn("    PATH=/envs/x/bin:/usr/bin:/bin\n", added)
            (d / "bad.env").write_text("exit 5\n")
            self.assertEqual(run(ref, rec, "--env", str(d / "ref.env"), str(d / "bad.env")).returncode, 2)
            self.assertEqual(run(ref, rec, "--env", str(d / "ref.env"), str(d / "none.env")).returncode, 2)
            (d / "rec.env").unlink()
            self.assertEqual(run(ref, rec, "--env-beside").returncode, 2)


    def test_effective_env_sees_a_switch_moved_into_a_recipe_variable(self) -> None:
        """REF's job sets TOKENSPEED_DSV41_KV_E4M3=1 in its env file; RECORD's sets RECIPE_KV_E4M3=on, whose recipe
        exports it (recipe_argv.env). The env files differ, the server environment only by RECIPE_KV_E4M3 itself;
        a null recipe value unsets an env-file variable; --variant-id names the added item."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)

            def rec(stem, server_env, recipe_env, variant_id, env_text):
                path = d / f"{stem}.emit.json"
                path.write_text(json.dumps({
                    "recipe_argv": {"argv": ["ts", "serve", "--port", "1"], "env": recipe_env, "variant_id": variant_id},
                    "server_env": {"MODEL_PATH": "/m", **server_env}, "clients": [{"name": "smoke"}]}))
                (d / f"{stem}.env").write_text(env_text)
                return str(path)

            common = "export TS_BIN=/e/bin/ts\nHIP_VISIBLE_DEVICES=0\nTOKENSPEED_DSV41_SELECTED_FP8=1\n"
            ref = rec("ref", {}, {"HIP_VISIBLE_DEVICES": None, "X": "1"}, "kv=fp8,waves=on", common + "TOKENSPEED_DSV41_KV_E4M3=1\n")
            new = rec("new", {"RECIPE_KV_E4M3": "on"}, {"HIP_VISIBLE_DEVICES": None, "X": "1", "TOKENSPEED_DSV41_KV_E4M3": "1"},
                      "kv=fp8,waves=on,kv_e4m3=on", common)
            done = run(ref, new, "--effective-env", "--variant-id", "--json")
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            res = json.loads(done.stdout)
            self.assertEqual(res["env_files"][0]["removed"], {"TOKENSPEED_DSV41_KV_E4M3": "1"})
            eff = res["records"][new]["effective_env"]
            self.assertEqual((eff["added"], eff["removed"], eff["changed"]), ({"RECIPE_KV_E4M3": "on"}, {}, {}))
            self.assertEqual(res["records"][new]["variant_id_changes"], ["+ kv_e4m3=on"])
            self.assertEqual(res["records"][new]["server_env_differs"], ["RECIPE_KV_E4M3"])
            text = run(ref, new, "--effective-env", "--variant-id").stdout
            self.assertIn("  variant_id changes: ['+ kv_e4m3=on']\n  effective server env (EFFECTIVE_ENV_RULE)\n"
                          "  added:\n    RECIPE_KV_E4M3=on\n  removed: none\n  changed: none\n", text)
            same = run(ref, ref, "--effective-env")
            self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
            self.assertNotIn("HIP_VISIBLE_DEVICES", run(ref, ref, "--effective-env", "--json").stdout)  # unset by the recipe
            plain = run(ref, new, "--variant-id")
            self.assertEqual(plain.returncode, 1)  # server_env differs; the variant id itself decides nothing
            self.assertNotIn("== env", plain.stdout)

    def test_path_masks_apply_to_env_files_and_the_effective_env(self) -> None:
        """r5-ct-gate16: two emissions into different workspaces read 'argv changes: none' under --mask-path, yet
        --effective-env listed HF_HOME, HOME and the cache variables as changed with their unmasked paths."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)

            def rec(stem, out):
                path = d / f"{stem}.emit.json"
                path.write_text(json.dumps({
                    "recipe_argv": {"argv": ["ts", "serve", "--log-dir", f"{out}/log"], "env": {}},
                    "server_env": {"MODEL_PATH": "/m", "HF_HOME": f"{out}/hf"}, "clients": [{"name": "smoke"}]}))
                (d / f"{stem}.env").write_text(f"HOME={out}/home\nXDG_CACHE_HOME={out}/xdg\nTOKENSPEED_X=1\n")
                return str(path)

            a, b = rec("a", "/w/OUT/g14"), rec("b", "/w/OUT/g16")
            masks = ["--mask-path", "/w/OUT/g14=<OUT>", "--mask-path", "/w/OUT/g16=<OUT>"]
            for flag in ("--effective-env", "--env-beside"):
                done = run(a, b, flag, *masks)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            done = run(a, b, "--env", str(d / "a.env"), str(d / "b.env"), "--mask-re", "/w/OUT/g1[46]=<OUT>", "--json")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertTrue(json.loads(done.stdout)["env_files"][0]["same"])
            unmasked = json.loads(run(a, b, "--effective-env", "--json").stdout)["records"][b]["effective_env"]
            self.assertEqual(sorted(unmasked["changed"]), ["HF_HOME", "HOME", "XDG_CACHE_HOME"])


    def test_canonical_flags_and_the_whole_job(self) -> None:
        """A published record lists its flags in srt-slurm's sorted order and runs the router and client the
        published way: --canonical-flags leaves only the words that differ, and --whole-job adds the router's argv and
        env, the engine's env and the measured client's env (the selected infx-agentic client of longest duration)."""
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            ref = d / "ref.emit.json"
            ref.write_text(json.dumps({
                "recipe_argv": {"argv": ["-m", "vllm.entrypoints.cli.main", "serve", "/m", "--port", "6100",
                                         "--b", "2", "--a", "--c", "{\"x\": 1}"],
                                "env": {"E": "1", "T": "3600"},
                                "frontend": {"argv": ["vllm_router.launch_router", "--port", "8000", "--policy", "p"],
                                             "env": {"L": "x"}}},
                "server_env": {}, "selected_clients": ["benchmark"],
                "clients": [{"name": "benchmark", "kind": "infx-agentic", "env": {"DURATION": "3600", "P": "1"}}]}))
            rec = d / "rec.emit.json"
            rec.write_text(json.dumps({
                "recipe_argv": {"argv": ["-m", "vllm.entrypoints.cli.main", "serve", "/m", "--a", "--b", "2",
                                         "--c", "{\"x\": 1}", "--port", "6100"],
                                "env": {"E": "1"},
                                "frontend": {"argv": ["vllm_router.launch_router", "--policy", "p", "--port", "9000"],
                                             "env": {"L": "x"}}},
                "server_env": {}, "selected_clients": ["smoke", "agentic-c1024"],
                "clients": [{"name": "smoke", "kind": "smoke"},
                            {"name": "smoke-agentic-c1024", "kind": "infx-agentic", "duration": 600, "env": {}},
                            {"name": "agentic-c1024", "kind": "infx-agentic", "duration": 3600,
                             "env": {"DURATION": "3600", "P": "0"}}]}))
            self.assertEqual(run(str(ref), str(rec)).returncode, 1)           # flag order alone differs
            done = run(str(ref), str(rec), "--canonical-flags")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            done = run(str(ref), str(rec), "--canonical-flags", "--whole-job", "--json")
            self.assertEqual(done.returncode, 1)
            res = json.loads(done.stdout)[str(rec)]
            self.assertEqual(res["argv_changes"], [])
            self.assertEqual(res["frontend_argv_changes"], ["- 8000", "+ 9000"])
            self.assertEqual(res["engine_env"], {"added": {}, "removed": {"T": "3600"}, "changed": {}})
            self.assertEqual(res["client_env"]["changed"], {"P": ["1", "0"]})
            self.assertEqual(res["client_names"], ["benchmark", "agentic-c1024"])

    def test_canonical_flags_take_a_short_option_as_its_own_item(self) -> None:
        """ATOM's worker command puts `-tp 8` after `--server-port 6100` (srt-slurm) where the toolkit's recipe puts it
        elsewhere: a short option starts an item of its own, so the two orders compare equal; the leading `-m MODULE`
        before the first `--` word stays the head."""
        sys.path.insert(0, str(TOOL.parent))
        import emit_record_diff as erd
        published = ["-m", "atom.entrypoints.openai_server", "--model", "/m", "--server-port", "6100", "-tp", "8",
                     "--block-size", "16"]
        toolkit = ["-m", "atom.entrypoints.openai_server", "--model", "/m", "-tp", "8", "--block-size", "16",
                   "--server-port", "6100"]
        self.assertEqual(erd.canonical_argv(published), erd.canonical_argv(toolkit))
        self.assertEqual(erd.canonical_argv(toolkit)[:2], ["-m", "atom.entrypoints.openai_server"])
        self.assertEqual(erd.canonical_argv(["serve", "--x", "-1", "--y"]), ["serve", "--x", "-1", "--y"])

    def test_published_record_from_srun_calls(self) -> None:
        """PUBLISHED_RULE's conversion: the engine's `vllm serve /model` as the module invocation on the model path, the
        router's console script as its module, env_to_set over the inherited environment, the benchmark call as the
        one infx-agentic client; a job without one engine call is refused."""
        sys.path.insert(0, str(TOOL.parent))
        import emit_record_diff as erd
        calls = [
            {"step_name": "agg_0_node-01", "env_to_set": {"A": "1", "T": "1"},
             "command": ["vllm", "serve", "/model", "--port", "6100", "--x", "1"]},
            {"step_name": "vllm_router_0", "env_to_set": {"L": "x"},
             "command": ["vllm-router", "--worker-urls", "http://127.0.0.1:6100", "--port", "8000"]},
            {"step_name": None, "env_to_set": {"CONC": "256"},
             "command": ["bash", "-lc", "bash /infmax-workspace/benchmarks/srt_agentic.sh"]},
        ]
        rec = erd.published_record(calls, "/models/m", {"T": "0", "I": "2"}, {"selected": "agentic.yaml:x"})
        self.assertEqual(rec["recipe_argv"]["argv"],
                         ["-m", "vllm.entrypoints.cli.main", "serve", "/models/m", "--port", "6100", "--x", "1"])
        self.assertEqual(rec["recipe_argv"]["env"], {"T": "1", "I": "2", "A": "1"})
        self.assertEqual(rec["recipe_argv"]["frontend"]["argv"][:2], ["vllm_router.launch_router", "--worker-urls"])
        self.assertEqual(rec["clients"][0]["env"], {"T": "0", "I": "2", "CONC": "256"})
        self.assertEqual(rec["selected_clients"], ["benchmark"])
        self.assertEqual(rec["published"]["selected"], "agentic.yaml:x")
        with self.assertRaises(ValueError):
            erd.published_record(calls[1:], "/models/m")

    @unittest.skipUnless(os.environ.get("INFERENCEX_E2E_PRODUCER") and os.environ.get("SRT_SLURM_TREE"),
                         "INFERENCEX_E2E_PRODUCER (InferenceX 47e883bb99d2 inferencex-e2e) and SRT_SLURM_TREE "
                         "(srt-slurm 2d9079c678e0) not set")
    def test_published_renders_the_dep8_c1024_point(self) -> None:
        """The published vLLM DEP8 C=1024 point, rendered from its producing commit: InferenceX's forced acceptance in
        the speculative config, the block's max-num-seqs, srt-slurm's --device-ids and router flags."""
        ix, srt = Path(os.environ["INFERENCEX_E2E_PRODUCER"]), Path(os.environ["SRT_SLURM_TREE"])
        point = {"IMAGE": "vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616", "MODEL": "deepseek-ai/DeepSeek-V4.1-Flash",
                 "MODEL_PREFIX": "dsv41flash", "PRECISION": "fp4", "FRAMEWORK": "vllm", "TP": "8", "EP_SIZE": "8",
                 "DP_ATTENTION": "true", "GPU_COUNT": "8", "CONC": "1024", "SPEC_DECODING": "mtp", "IS_AGENTIC": "1",
                 "EVAL_ONLY": "false", "RUN_EVAL": "false", "PP_SIZE": "1", "DCP_SIZE": "1", "PCP_SIZE": "1",
                 "KV_OFFLOADING": "none", "TOTAL_CPU_DRAM_GB": "0", "THINKING_MODE": "thinking_on", "DURATION": "3600",
                 "RESULT_FILENAME": "r", "ROUTER_METADATA": '{"name": "vllm-router", "version": "0.1.14"}'}
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "ref.emit.json"
            done = run("published", "--inferencex-e2e", str(ix), "--srt-slurm", str(srt), "--recipe",
                       str(ix / "benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml"),
                       *[w for k, v in point.items() for w in ("--point", f"{k}={v}")],
                       "--inherit-env", str(ix / "benchmarks/runtime_settings.sh"), "--model-path", "/m", "--out", str(out))
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            rec = json.loads(out.read_text())
            argv = rec["recipe_argv"]["argv"]
            self.assertEqual(argv[:4], ["-m", "vllm.entrypoints.cli.main", "serve", "/m"])
            self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "160")
            self.assertEqual(argv[argv.index("--device-ids") + 1], "0,1,2,3,4,5,6,7")
            self.assertIn('"synthetic_acceptance_length": 3.51', argv[argv.index("--speculative-config") + 1])
            self.assertNotIn("--monokernel", argv)
            self.assertEqual(rec["recipe_argv"]["env"]["VLLM_ENGINE_READY_TIMEOUT_S"], "3600")
            self.assertIn("--intra-node-data-parallel-size", rec["recipe_argv"]["frontend"]["argv"])


    def test_published_record_services_and_a_command_frontend(self) -> None:
        """PUBLISHED_PROCESS_RULE on an ATOM-shaped job: the worker step's `env NAME=VALUE python3 -m M` as `-m M` with
        the prefix in its env, /model as the model path, atomesh's command as written, each service_NAME call as
        recipe_argv.services[] with its env over the inherited one, its preamble and the recipe's readiness."""
        sys.path.insert(0, str(TOOL.parent))
        import emit_record_diff as erd
        calls = [
            {"step_name": "service_mc-master", "env_to_set": {"MC_GID_INDEX": "1"},
             "command": ["python3", "/app/numa_exec.py", "1", "mooncake_master", "--rpc_port=26051"]},
            {"step_name": "service_mc-owner", "env_to_set": {"MC_TCP_BIND_ADDRESS": "127.0.0.1"},
             "bash_preamble": "ulimit -l unlimited\n", "command": ["python3", "/app/numa_exec.py", "0", "mooncake_client"]},
            {"step_name": "agg_0_node-01", "env_to_set": {"HEAD_NODE_IP": "127.0.0.1"},
             "command": ["env", "ATOM_HOST_IP=127.0.0.1", "python3", "-m", "atom.entrypoints.openai_server",
                         "--model", "/model", "--server-port", "6100"]},
            {"step_name": "atomesh_0", "env_to_set": {},
             "command": ["atomesh", "launch", "--worker-urls", "http://127.0.0.1:6100", "--backend", "atom"]},
            {"step_name": "benchmark", "env_to_set": {"CONC": "256"},
             "command": ["bash", "-lc", "bash /infmax-workspace/benchmarks/srt_agentic.sh"]},
        ]
        services = [{"name": "mc-master", "readiness": {"port": 26051, "timeout_seconds": 300}},
                    {"name": "mc-owner", "readiness": {"log": {"pattern": "Starting real client service"},
                                                       "timeout_seconds": 1800, "interval_seconds": 5}}]
        rec = erd.published_record(calls, "/models/m", {"MORI_RDMA_TC": "104"}, {}, services)["recipe_argv"]
        self.assertEqual(rec["argv"], ["-m", "atom.entrypoints.openai_server", "--model", "/models/m",
                                       "--server-port", "6100"])
        self.assertEqual(rec["env"], {"MORI_RDMA_TC": "104", "ATOM_HOST_IP": "127.0.0.1", "HEAD_NODE_IP": "127.0.0.1"})
        self.assertEqual(rec["frontend"], {"argv": ["atomesh", "launch", "--worker-urls", "http://127.0.0.1:6100",
                                                    "--backend", "atom"], "env": {"MORI_RDMA_TC": "104"}})
        master, owner = rec["services"]
        self.assertEqual((master["name"], master["ready"], master["timeout"], master["preamble"]),
                         ("mc-master", "port:26051", 300, ""))
        self.assertEqual(master["argv"][:2], ["python3", "/app/numa_exec.py"])
        self.assertEqual(master["env"], {"MORI_RDMA_TC": "104", "MC_GID_INDEX": "1"})
        self.assertEqual((owner["ready"], owner["timeout"], owner["preamble"]),
                         ("log:Starting real client service", 1800, "ulimit -l unlimited"))

    @unittest.skipUnless(os.environ.get("INFERENCEX_E2E_ATOM_PRODUCER") and os.environ.get("SRT_SLURM_ATOM_TREE"),
                         "INFERENCEX_E2E_ATOM_PRODUCER (InferenceX 2948ce28a40a inferencex-e2e) and SRT_SLURM_ATOM_TREE "
                         "(srt-slurm 26d75be98fae) not set")
    def test_published_renders_the_atom_dep8_c256_point_on_its_cluster(self) -> None:
        """ATOM's published DEP8 C=256 point (448969): its recipe reads @fabric.rdma-gid-index, so it renders only with
        --cluster (CLUSTER_RULE), which binds it (1 on mi355x-amds) and exports the cluster's MORI_RDMA_TC 104 to every
        step: the engine, atomesh and the three Mooncake services."""
        ix, srt = Path(os.environ["INFERENCEX_E2E_ATOM_PRODUCER"]), Path(os.environ["SRT_SLURM_ATOM_TREE"])
        point = {"IMAGE": "rocm/atom-dev:nightly_202612050750@sha256:"
                          "926389878ea2f309ad10158597e9ae7d3a394a426f80724247a4e4b1d687d8b0",
                 "MODEL": "deepseek-ai/DeepSeek-V4.1-Flash", "MODEL_PREFIX": "dsv41flash", "PRECISION": "fp4",
                 "FRAMEWORK": "atom", "TP": "8", "EP_SIZE": "8", "DP_ATTENTION": "true", "GPU_COUNT": "8",
                 "IS_MULTINODE": "false", "CONC": "256", "SPEC_DECODING": "draft_model", "IS_AGENTIC": "1",
                 "EVAL_ONLY": "false", "RUN_EVAL": "false", "PP_SIZE": "1", "DCP_SIZE": "1", "PCP_SIZE": "1",
                 "KV_OFFLOADING": "dram", "TOTAL_CPU_DRAM_GB": "0", "THINKING_MODE": "thinking_on", "DURATION": "3600",
                 "RESULT_FILENAME": "r"}
        args = ["published", "--inferencex-e2e", str(ix), "--srt-slurm", str(srt), "--recipe",
                str(ix / "benchmarks/single_node/srt-slurm-recipes/dsv41flash/atom/mi355x-fp4-mtp/agentic.yaml"),
                *[w for k, v in point.items() for w in ("--point", f"{k}={v}")], "--model-path", "/m"]
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "ref.emit.json"
            refused = run(*args, "--out", str(out))
            self.assertEqual(refused.returncode, 2)
            self.assertIn("--cluster", refused.stderr)
            done = run(*args, "--cluster", "mi355x-amds", "--out", str(out))
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            rec = json.loads(out.read_text())["recipe_argv"]
            self.assertEqual(rec["argv"][:4], ["-m", "atom.entrypoints.openai_server", "--model", "/m"])
            self.assertEqual(rec["env"]["MC_GID_INDEX"], "1")
            self.assertEqual(rec["frontend"]["argv"][:2], ["atomesh", "launch"])
            self.assertEqual([s["name"] for s in rec["services"]], ["mc-master", "mc-owner-numa0", "mc-owner-numa1"])
            for env in (rec["env"], rec["frontend"]["env"], *[s["env"] for s in rec["services"]]):
                self.assertEqual(env["MORI_RDMA_TC"], "104")
            self.assertIn("--protocol=rdma", rec["services"][1]["argv"])

    @unittest.skipUnless(os.environ.get("INFERENCEX_E2E_VLLM_EE51") and os.environ.get("SRT_SLURM_VLLM_EE51"),
                         "INFERENCEX_E2E_VLLM_EE51 (InferenceX ee51a2022960 inferencex-e2e) and SRT_SLURM_VLLM_EE51 "
                         "(srt-slurm ecadb98b869f) not set")
    def test_published_renders_the_ee51a202_dep8_c1024_point(self) -> None:
        """vLLM's DEP8 C=1024 point of 450081 (InferenceX ee51a202, srt-slurm ecadb98b): dynamic lpt_2d EPLB, the
        prefill hold at 0.16 / 3.0, UCX_TLS, every amd_kernels route on without expert_perm, the router's
        --listen-backlog 4096; the binder of that commit needs IS_MULTINODE."""
        ix, srt = Path(os.environ["INFERENCEX_E2E_VLLM_EE51"]), Path(os.environ["SRT_SLURM_VLLM_EE51"])
        point = {"IMAGE": "vllm/vllm-openai-rocm:nightly-124544149d2b97548cbac09ded95dbe51da9255f@sha256:"
                          "fa6a0f2be0cde031fd4969c6df9538cc35804bcb0de27a9e4c4587aff61a566d",
                 "MODEL": "deepseek-ai/DeepSeek-V4.1-Flash", "MODEL_PREFIX": "dsv41flash", "PRECISION": "fp4",
                 "FRAMEWORK": "vllm", "TP": "8", "EP_SIZE": "8", "DP_ATTENTION": "true", "GPU_COUNT": "8",
                 "IS_MULTINODE": "false", "CONC": "1024", "SPEC_DECODING": "mtp", "IS_AGENTIC": "1",
                 "EVAL_ONLY": "false", "RUN_EVAL": "false", "PP_SIZE": "1", "DCP_SIZE": "1", "PCP_SIZE": "1",
                 "KV_OFFLOADING": "none", "TOTAL_CPU_DRAM_GB": "0", "THINKING_MODE": "thinking_on", "DURATION": "3600",
                 "RESULT_FILENAME": "r", "ROUTER_METADATA": '{"name": "vllm-router", "version": "0.1.18.1"}'}
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "ref.emit.json"
            done = run("published", "--inferencex-e2e", str(ix), "--srt-slurm", str(srt), "--recipe",
                       str(ix / "benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml"),
                       *[w for k, v in point.items() for w in ("--point", f"{k}={v}")], "--cluster", "mi355x-amds",
                       "--inherit-env", str(ix / "benchmarks/runtime_settings.sh"), "--model-path", "/m",
                       "--out", str(out))
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            rec = json.loads(out.read_text())["recipe_argv"]
            argv = rec["argv"]
            flag = lambda f: argv[argv.index(f) + 1]
            self.assertEqual(argv[:4], ["-m", "vllm.entrypoints.cli.main", "serve", "/m"])
            self.assertEqual((flag("--prefill-hold-max-wait"), flag("--prefill-hold-ttft-weight")), ("3.0", "0.16"))
            self.assertEqual(flag("--kernel-config"), '{"amd_kernels":{"enabled":true}}')
            self.assertIn('"policy":"lpt_2d"', flag("--eplb-config"))
            self.assertIn("--enable-eplb", argv)
            self.assertNotIn("--prefill-schedule-policy", argv)
            self.assertEqual(rec["env"]["UCX_TLS"], "self,sm,rocm_copy,rocm_ipc,tcp")
            self.assertEqual(rec["env"]["MORI_RDMA_TC"], "104")
            front = rec["frontend"]["argv"]
            self.assertEqual(front[front.index("--listen-backlog") + 1], "4096")
            self.assertNotIn("LD_PRELOAD", rec["frontend"]["env"])

if __name__ == "__main__":
    unittest.main()
