"""manage_server.py run's tokenspeed_build: the stamp tokenspeed/install.sh writes beside the compiled TokenSpeed
packages (their metadata names no commit; round 0012's r12-smoke could only infer the build commit), read through
the interpreter TS_BIN's #! line names. No GPU, no server. AMD_TRACKING_ROOT names the amd-tracking checkout
manage_server.py needs; without it every test is skipped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMD = os.environ.get("AMD_TRACKING_ROOT")


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class TokenSpeedBuildTest(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("manage_server_port", HERE / "manage_server.py")
        self.m = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(self.m)

    def ts_bin(self, tmp: Path, purelib: Path) -> Path:
        """A ts launcher whose #! interpreter prints `purelib` as its sysconfig purelib."""
        python = tmp / "python"
        python.write_text(f"#!/bin/sh\necho {purelib}\n")
        python.chmod(0o755)
        ts = tmp / "ts"
        ts.write_text(f"#!{python}\nimport sys\n")
        return ts

    def test_reads_the_stamp_of_ts_bins_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            purelib = tmp / "site"
            purelib.mkdir()
            ts = self.ts_bin(tmp, purelib)
            missing = self.m.installed_tokenspeed_build(str(ts))
            self.assertEqual(missing["stamp"], str(purelib / "tokenspeed-build.json"))
            self.assertIn("no stamp", missing["reason"])
            (purelib / "tokenspeed-build.json").write_text(json.dumps(
                {"schema_version": 1, "head": "a" * 40, "compiled": ["tokenspeed-scheduler"], "compiled_changes": []}))
            build = self.m.installed_tokenspeed_build(str(ts))
        self.assertEqual((build["ts_bin"], build["head"], build["compiled_changes"]), (str(ts), "a" * 40, []))
        self.assertNotIn("reason", build)

    def test_a_profiling_wrappers_launcher_is_read(self) -> None:
        """TS_BIN=profiling/prof.sh (a bash script) wraps PROF_WRAP_BIN: the stamp is read through the wrapped launcher."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            purelib = tmp / "site"
            purelib.mkdir()
            ts = self.ts_bin(tmp, purelib)
            (purelib / "tokenspeed-build.json").write_text(json.dumps({"schema_version": 1, "head": "b" * 40}))
            wrapper = tmp / "prof.sh"
            wrapper.write_text("#!/usr/bin/env bash\nexec \"$PROF_WRAP_BIN\" \"$@\"\n")
            self.assertEqual(self.m.tokenspeed_launcher({"TS_BIN": str(wrapper), "PROF_WRAP_BIN": str(ts)}), str(ts))
            self.assertEqual(self.m.tokenspeed_launcher({"TS_BIN": str(ts)}), str(ts))
            # a stray PROF_WRAP_BIN beside a launcher that is no profiling wrapper, or with no TS_BIN, is not read
            self.assertEqual(self.m.tokenspeed_launcher({"TS_BIN": str(ts), "PROF_WRAP_BIN": str(wrapper)}), str(ts))
            self.assertIsNone(self.m.tokenspeed_launcher({"PROF_WRAP_BIN": str(ts)}))
            self.assertIsNone(self.m.tokenspeed_launcher({}))
            build = self.m.installed_tokenspeed_build(self.m.tokenspeed_launcher({"TS_BIN": str(wrapper), "PROF_WRAP_BIN": str(ts)}))
            self.assertEqual(build["head"], "b" * 40)
            self.assertIn("no purelib", self.m.installed_tokenspeed_build(str(wrapper))["reason"])

    def test_no_ts_bin_or_no_interpreter_line(self) -> None:
        self.assertIsNone(self.m.installed_tokenspeed_build(None))
        with tempfile.TemporaryDirectory() as name:
            plain = Path(name) / "ts"
            plain.write_bytes(b"\x7fELF")
            self.assertIn("no #! line", self.m.installed_tokenspeed_build(str(plain))["reason"])
            self.assertIn("not readable", self.m.installed_tokenspeed_build(str(Path(name) / "absent"))["reason"])


def git(root: Path, *words: str) -> str:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
           "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(root), *words], env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def checkout(root: Path, scheduler: str = "1") -> tuple[Path, str]:
    """A TokenSpeed-shaped checkout: python/tokenspeed and a compiled package directory, one commit."""
    (root / "python" / "tokenspeed").mkdir(parents=True)
    (root / "python" / "tokenspeed" / "__init__.py").write_text("")
    (root / "tokenspeed-scheduler").mkdir()
    (root / "tokenspeed-scheduler" / "lib.rs").write_text(f"// {scheduler}\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "base")
    return root, git(root, "rev-parse", "HEAD")


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class ImportedTreeCheckTest(unittest.TestCase):
    """Round 14 (run 20261207T200931Z-24baf0f98d) served three trees from PYTHONPATH over one install and checked
    by hand that each start imported its own; a run could pass --require-tokenspeed-commit while the system
    Python imported another checkout's build (the pull request's, left installed)."""

    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("manage_server_port", HERE / "manage_server.py")
        self.m = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(self.m)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()
        self.source, self.base = checkout(self.tmp / "campaign")
        self.other, self.other_head = checkout(self.tmp / "pr", scheduler="pr")

    def build(self, root: Path, head: str, **extra) -> dict:
        return {"ts_bin": "/usr/local/bin/ts", "checkout": str(root), "head": head,
                "compiled": ["tokenspeed-scheduler"], "compiled_changes": [], **extra}

    def check(self, build: dict | None, pythonpath: str = "") -> dict:
        return self.m.imported_tree_check(self.source, self.m.pythonpath_entries(pythonpath), build)

    def test_the_installed_build_of_the_source_passes(self) -> None:
        tree = self.check(self.build(self.source, self.base))
        self.assertEqual((tree["status"], tree["provider"], tree["reasons"]), ("ok", "installed build", []))
        self.assertEqual(self.check(None)["status"], "not-applicable")

    def test_another_checkouts_install_is_refused(self) -> None:
        tree = self.check(self.build(self.other, self.other_head))
        self.assertEqual(tree["status"], "refused")
        self.assertIn(f"imports tokenspeed from {self.other}", tree["reasons"][0])
        self.assertIn("reinstall", tree["reasons"][1])
        unstamped = self.check({"ts_bin": "ts", "stamp": "/x/tokenspeed-build.json", "reason": "no stamp: old"})
        self.assertEqual(unstamped["status"], "refused")
        self.assertTrue(any("has no stamp" in reason for reason in unstamped["reasons"]))

    def test_an_overlay_of_the_source_over_a_build_with_the_same_compiled_packages_passes(self) -> None:
        installed = self.base
        (self.source / "python" / "tokenspeed" / "change.py").write_text("x = 1\n")
        git(self.source, "add", ".")
        git(self.source, "commit", "-q", "-m", "python only")
        overlay = str(self.source / "python")
        tree = self.check(self.build(self.other, installed), overlay)
        self.assertEqual(tree["provider"], f"PYTHONPATH {overlay}")
        self.assertEqual((tree["status"], tree["reasons"]), ("ok", []))
        # An overlay of another tree is refused, whatever the build.
        refused = self.check(self.build(self.source, installed), str(self.other / "python"))
        self.assertEqual(refused["status"], "refused")
        self.assertIn(f"imports tokenspeed from {self.other}", refused["reasons"][0])

    def test_compiled_packages_built_at_another_scheduler_are_refused(self) -> None:
        installed = self.base
        (self.source / "tokenspeed-scheduler" / "lib.rs").write_text("// 2\n")
        git(self.source, "commit", "-q", "-am", "scheduler change")
        tree = self.check(self.build(self.source, installed))
        self.assertEqual(tree["status"], "refused")
        self.assertIn(f"built at {installed}", tree["reasons"][0])
        dirty = self.check(self.build(self.source, git(self.source, "rev-parse", "HEAD"), compiled_changes=[" M x"]))
        self.assertEqual(dirty["status"], "refused")
        self.assertIn("uncommitted change", dirty["reasons"][0])


if __name__ == "__main__":
    unittest.main()
