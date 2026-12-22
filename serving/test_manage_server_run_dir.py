"""SERVER_RUN_DIR_RULE: manage_server.py run gives the server command, its --record commands and the --print-argv
record it emits the run's directory as SERVER_RUN_DIR (not a --server-env word, so the emitted job's text is unchanged),
and atom-dspark5-dep8.sh keeps its Mooncake services' logs below it (<run dir>/mooncake) unless RECIPE_MOONCAKE_DIR
names another directory, where serving/keep_point.sh keeps them with the point. No GPU, no server.
AMD_TRACKING_ROOT names the amd-tracking checkout (manage_server.py imports it); without it every test is skipped."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
CONFIGS = HERE / "config" / "deepseek-v4.1-flash"
LOGS = ("mc-master.log", "mc-owner-numa0.log", "mc-owner-numa1.log")


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout (manage_server.py imports it)")
class ServerRunDirTest(unittest.TestCase):
    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("SERVER_RUN_DIR", "RECIPE_MOONCAKE_DIR")}
        return {**env, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}

    def emit(self, tmp: Path, config: str, *extra: str) -> subprocess.CompletedProcess:
        argv = [sys.executable, str(PORT), "run", "--config", str(CONFIGS / config), "--model-path", "/m",
                "--tokenspeed-source", str(AMD), "--inferencex", str(tmp / "infx"), "--run-dir", str(tmp / "run"),
                "--emit-job", str(tmp / "job.sh"), "--server-port", "32300", "--client", "smoke", "--recipe-root",
                str(HERE / "recipes"), *extra]
        return subprocess.run(argv, env=self.env(), text=True, capture_output=True)

    def test_an_emitted_atom_job_keeps_the_mooncake_logs_in_its_run_directory(self) -> None:
        for conc in (256, 512):
            with self.subTest(conc=conc), tempfile.TemporaryDirectory() as name:
                tmp = Path(name).resolve()  # the job names resolved paths; TMPDIR may be a symlink
                done = self.emit(tmp, f"agentic-atom-dep8-c{conc}.json", "--recipe-env", "RECIPE_MOONCAKE_PROTOCOL=tcp")
                self.assertEqual(done.returncode, 0, done.stderr)
                record = json.loads(done.stdout)["recipe_argv"]
                self.assertEqual([s["log"] for s in record["services"]], [str(tmp / "run" / "mooncake" / n) for n in LOGS])
                job = (tmp / "job.sh").read_text()
                self.assertNotIn("SERVER_RUN_DIR", job)  # not a --server-env word: the job's text is as before
                self.assertNotIn("SERVER_RUN_DIR", json.dumps(json.loads(done.stdout)["server_env"]))

    def test_recipe_mooncake_dir_still_names_the_directory(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name).resolve()
            done = self.emit(tmp, "agentic-atom-dep8-c512.json", "--recipe-env", "RECIPE_MOONCAKE_PROTOCOL=tcp",
                             "--recipe-env", f"RECIPE_MOONCAKE_DIR={tmp / 'mc'}")
            self.assertEqual(done.returncode, 0, done.stderr)
            record = json.loads(done.stdout)["recipe_argv"]
            self.assertEqual([s["log"] for s in record["services"]], [str(tmp / "mc" / n) for n in LOGS])

    def test_print_argv_without_a_run_directory_keeps_the_tmpdir_default(self) -> None:
        env = {**self.env(), "TMPDIR": "/t", "MODEL_PATH": "/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "40871",
               "RECIPE_CONC": "512", "RECIPE_NODE_IP": "10.0.0.7"}
        done = subprocess.run(["bash", str(HERE / "recipes" / "deepseek-v4.1-flash" / "atom-dspark5-dep8.sh"),
                               "--print-argv"], env=env, text=True, capture_output=True, check=True)
        record = json.loads(done.stdout.splitlines()[-1])
        self.assertEqual([s["log"] for s in record["services"]], [f"/t/atom-mooncake-40871/{n}" for n in LOGS])

    def test_the_server_and_record_environment_under_run(self) -> None:
        code = (
            "import argparse, json, sys; sys.path.insert(0, sys.argv[1]); import manage_server as m\n"
            "ns = lambda **k: argparse.Namespace(**k)\n"
            "out = {'run': m.server_environment(ns(command='run', run_dir='rel/run', server_env=['A=1'])),\n"
            "       'given': m.server_environment(ns(command='run', run_dir='rel/run',\n"
            "                                        server_env=['SERVER_RUN_DIR=/given'])),\n"
            "       'start': m.server_environment(ns(command='start', server_env=[]))}\n"
            "print(json.dumps({k: v.get('SERVER_RUN_DIR') for k, v in out.items()}))\n"
        )
        with tempfile.TemporaryDirectory() as name:
            done = subprocess.run([sys.executable, "-c", code, str(HERE)], env=self.env(), cwd=name, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            got = json.loads(done.stdout)
            self.assertEqual(got, {"run": str(Path(name).resolve() / "rel" / "run"), "given": "/given", "start": None})


if __name__ == "__main__":
    unittest.main()
