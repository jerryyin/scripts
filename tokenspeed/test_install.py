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


if __name__ == "__main__":
    unittest.main()
