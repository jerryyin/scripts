"""emit_record_diff.py: an emit record's recipe argv and server_env against a reference's, per-run paths masked.
No GPU, no server: synthetic emit records shaped as manage_server.py run --config --emit-job writes them."""
from __future__ import annotations

import json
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


if __name__ == "__main__":
    unittest.main()
