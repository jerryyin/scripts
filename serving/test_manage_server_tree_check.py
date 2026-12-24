"""manage_server.py tree-check: run's TokenSpeed source and tree checks (tokenspeed_source_check, imported_tree_check
over pythonpath_entries and the stamp installed_tokenspeed_build reads through TS_BIN) alone, before any lease; the
verdict and reasons as JSON, exit 0 accepted, 1 refused. r2-reinstall-main and r2c-reinstall
(dsv41-mi355-dep8-rebuild-on-main round 2) called these functions from an inline heredoc. CPU only: a fake TokenSpeed
checkout (git), a ts launcher whose #! interpreter prints a temporary purelib, and the stamp tokenspeed/install.sh
writes there. tree-check reads nothing of amd-tracking, so it runs without AMD_TRACKING_ROOT.
"""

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


def git(checkout: Path, *words: str) -> str:
    return subprocess.run(["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t", *words],
                          check=True, capture_output=True, text=True).stdout.strip()


class TreeCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name).resolve()
        self.root = root
        self.ts = root / "ts"
        for d in ("python/tokenspeed", "tokenspeed-scheduler", "tokenspeed-engine"):
            (self.ts / d).mkdir(parents=True)
        (self.ts / "python/tokenspeed/__init__.py").write_text("raise RuntimeError('tokenspeed imported')\n")
        (self.ts / "tokenspeed-scheduler/s.cpp").write_text("1\n")
        (self.ts / "tokenspeed-engine/e.rs").write_text("1\n")
        git(self.ts, "init", "-q")
        git(self.ts, "add", ".")
        git(self.ts, "commit", "-q", "-m", "built")
        self.built = git(self.ts, "rev-parse", "HEAD")
        (self.ts / "python/tokenspeed/x.py").write_text("python only\n")  # a later commit that leaves compiled dirs
        git(self.ts, "add", ".")
        git(self.ts, "commit", "-q", "-m", "python only")
        self.python_only = git(self.ts, "rev-parse", "HEAD")
        self.purelib = root / "purelib"
        self.purelib.mkdir()
        interpreter = root / "python"
        interpreter.write_text(f"#!/bin/sh\necho {self.purelib}\n")
        interpreter.chmod(0o755)
        self.ts_bin = root / "ts-bin"
        self.ts_bin.write_text(f"#!{interpreter}\n")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def stamp(self, head: str, changes: list | None = None) -> None:
        (self.purelib / "tokenspeed-build.json").write_text(json.dumps({
            "schema_version": 1, "checkout": str(self.ts), "head": head,
            "compiled": ["tokenspeed-scheduler", "tokenspeed-engine"], "compiled_changes": changes or []}))

    def run_check(self, *words: str, pythonpath: str | None = None) -> tuple[int, dict | None, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("AMD_TRACKING_ROOT", "TS_BIN", "PROF_WRAP_BIN")}
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=pythonpath if pythonpath is not None else "")
        done = subprocess.run([sys.executable, str(PORT), "tree-check", *words], text=True, capture_output=True,
                              env=env, cwd=self.root)
        try:
            out = json.loads(done.stdout)
        except ValueError:
            out = None
        return done.returncode, out, done.stderr

    def overlay(self, tree: Path | None = None) -> str:
        return os.pathsep.join(str((tree or self.ts) / d) for d in ("python", "tokenspeed-kernel/python"))

    def test_the_served_head_over_its_own_build_is_accepted(self) -> None:
        self.stamp(self.python_only)
        rc, out, err = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit",
                                      self.python_only, "--require-clean-tokenspeed", "--ts-bin", str(self.ts_bin),
                                      "--pythonpath", self.overlay())
        self.assertEqual(rc, 0, err)
        self.assertEqual((out["verdict"], out["reasons"]), ("accepted", []))
        self.assertEqual(out["tokenspeed_source_check"]["status"], "ok")
        self.assertEqual(out["tokenspeed_tree_check"]["provider"], f"PYTHONPATH {self.ts / 'python'}")
        self.assertEqual(out["tokenspeed_build"]["head"], self.python_only)
        self.assertEqual([e["exists"] for e in out["pythonpath_entries"]], [True, False])
        self.assertNotIn("imported", err)  # nothing of TokenSpeed ran

    def test_a_build_whose_compiled_directories_are_the_same_is_accepted(self) -> None:
        self.stamp(self.built)  # built one commit earlier: only python/ changed since
        rc, out, err = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit",
                                      self.python_only, "--ts-bin", str(self.ts_bin), pythonpath=self.overlay())
        self.assertEqual((rc, out["verdict"]), (0, "accepted"), err)

    def test_a_build_of_other_compiled_directories_is_refused_reinstall(self) -> None:
        (self.ts / "tokenspeed-scheduler/s.cpp").write_text("2\n")
        git(self.ts, "commit", "-q", "-am", "scheduler")
        head = git(self.ts, "rev-parse", "HEAD")
        self.stamp(self.built)
        rc, out, err = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit", head,
                                      "--require-clean-tokenspeed", "--ts-bin", str(self.ts_bin),
                                      "--pythonpath", self.overlay())
        self.assertEqual(rc, 1, err)
        self.assertEqual(out["verdict"], "refused")
        self.assertEqual(out["tokenspeed_tree_check"]["status"], "refused")
        self.assertEqual(out["reasons"], [
            f"the compiled packages were built at {self.built}, whose tokenspeed-scheduler, tokenspeed-engine differ "
            f"from --tokenspeed-source's HEAD {head} (or {self.built} is not in that checkout): reinstall"])

    def test_another_commit_a_dirty_tree_and_another_overlay_are_refused(self) -> None:
        self.stamp(self.python_only)
        rc, out, _ = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit", self.built,
                                    "--ts-bin", str(self.ts_bin), "--pythonpath", self.overlay())
        self.assertEqual((rc, out["reasons"]), (1, [f"{self.ts} is at {self.python_only}, not {self.built}"]))
        (self.ts / "python/tokenspeed/x.py").write_text("edited\n")
        rc, out, _ = self.run_check("--tokenspeed-source", str(self.ts), "--require-clean-tokenspeed",
                                    "--ts-bin", str(self.ts_bin), "--pythonpath", self.overlay())
        self.assertEqual(rc, 1)
        self.assertEqual(out["reasons"], [f"{self.ts} has 1 changed path(s): [' M python/tokenspeed/x.py']"])
        git(self.ts, "checkout", "-q", "--", ".")
        other = self.root / "other"
        (other / "python/tokenspeed").mkdir(parents=True)
        (other / "python/tokenspeed/__init__.py").write_text("")
        git(other, "init", "-q")
        git(other, "add", ".")
        git(other, "commit", "-q", "-m", "other")
        rc, out, _ = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit",
                                    self.python_only, "--ts-bin", str(self.ts_bin), "--pythonpath", self.overlay(other))
        self.assertEqual(rc, 1)
        self.assertEqual(out["reasons"], [f"the server imports tokenspeed from {other} (PYTHONPATH {other / 'python'}), "
                                          f"not from --tokenspeed-source {self.ts}"])

    def test_without_ts_bin_the_tree_check_does_not_apply_as_in_run(self) -> None:
        rc, out, err = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit",
                                      self.python_only, pythonpath=self.overlay())
        self.assertEqual((rc, out["verdict"]), (0, "accepted"), err)
        self.assertIsNone(out["tokenspeed_build"])
        self.assertEqual(out["tokenspeed_tree_check"]["status"], "not-applicable")

    def test_usage_errors(self) -> None:
        rc, out, err = self.run_check("--tokenspeed-source", str(self.ts))
        self.assertEqual((rc, out), (2, None))
        self.assertIn("needs --require-tokenspeed-commit and/or --require-clean-tokenspeed", err)
        rc, _, err = self.run_check("--tokenspeed-source", str(self.ts), "--require-tokenspeed-commit", "abc123")
        self.assertEqual(rc, 2)
        self.assertIn("full 40-digit commit hash", err)


if __name__ == "__main__":
    unittest.main()
