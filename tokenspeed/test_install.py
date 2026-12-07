"""install.sh's install check: without INSTALL_IMPORT_CHECK=1 it imports nothing (no GPU), with it every package.

A fake checkout whose packages raise when imported stands in for TokenSpeed: the default check passes on where they
resolve from without running them; the opt-in check imports them (and here fails on the raise). CPU only.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check_script() -> str:
    text = (HERE / "install.sh").read_text()
    return re.search(r"<<'EOF'\n(.*?)\nEOF\n", text, re.S).group(1)


class InstallCheckTest(unittest.TestCase):
    def run_check(self, checkout: Path, opt_in: str, named: Path | None = None) -> subprocess.CompletedProcess:
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.pathsep.join(
            [str(checkout / "python"), str(checkout / "kernel"), str(checkout / "kernel-amd"), str(checkout / "sched")])}
        return subprocess.run([sys.executable, "-c", check_script(), str(named or checkout), opt_in], cwd="/", env=env,
                              text=True, capture_output=True)

    def test_default_imports_nothing_and_opt_in_imports(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            checkout = Path(name).resolve() / "ts"
            for root, package in (("python", "tokenspeed"), ("kernel", "tokenspeed_kernel"),
                                  ("kernel-amd", "tokenspeed_kernel_amd"), ("sched", "tokenspeed_scheduler")):
                (checkout / root / package).mkdir(parents=True)
                (checkout / root / package / "__init__.py").write_text(f"raise RuntimeError('{package} imported')\n")
            default = self.run_check(checkout, "0")
            self.assertEqual(default.returncode, 0, default.stderr)
            self.assertIn("packages resolve into the checkout", default.stdout)
            opt_in = self.run_check(checkout, "1")
            self.assertNotEqual(opt_in.returncode, 0)
            self.assertIn("tokenspeed imported", opt_in.stderr)
            # installed from another checkout than the one named: refused, still without importing
            other = self.run_check(checkout, "0", named=Path(name).resolve() / "other")
            self.assertNotEqual(other.returncode, 0)
            self.assertIn("tokenspeed resolves to", other.stderr)
            self.assertNotIn("imported", other.stderr)


def stamp_script() -> str:
    text = (HERE / "install.sh").read_text()
    return re.search(r"<<'STAMP'\n(.*?)\nSTAMP\n", text, re.S).group(1)


class BuildStampTest(unittest.TestCase):
    """install.sh stamps the commit the compiled packages were built from (their metadata names none: round 0012's
    r12-smoke could only infer it), and the compiled directories' changes, in the interpreter's purelib."""

    def test_stamp_names_the_head_and_the_compiled_directories_changes(self) -> None:
        import json
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            checkout, purelib = root / "ts", root / "purelib"
            for d in ("tokenspeed-scheduler", "python"):
                (checkout / d).mkdir(parents=True)
                (checkout / d / "f").write_text("1\n")
            purelib.mkdir()
            git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
            head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            (checkout / "tokenspeed-scheduler" / "f").write_text("2\n")
            (checkout / "python" / "f").write_text("2\n")  # not compiled: not listed
            # sysconfig's purelib pointed at the temporary directory
            script = ("import sysconfig\n_paths = sysconfig.get_paths\n"
                      f"sysconfig.get_paths = lambda *a, **k: {{**_paths(*a, **k), 'purelib': {str(purelib)!r}}}\n"
                      + stamp_script())
            done = subprocess.run([sys.executable, "-c", script, str(checkout), head], text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            stamp = json.loads((purelib / "tokenspeed-build.json").read_text())
        self.assertEqual((stamp["head"], stamp["checkout"], stamp["compiled"]), (head, str(checkout), ["tokenspeed-scheduler"]))
        self.assertEqual(stamp["compiled_changes"], [" M tokenspeed-scheduler/f"])
        self.assertIn("1 changed path(s) in tokenspeed-scheduler", done.stdout)


if __name__ == "__main__":
    unittest.main()
