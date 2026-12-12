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


def cargo_home_function() -> str:
    text = (HERE / "install.sh").read_text()
    return re.search(r"^cargo_home_rust\(\) \{\n.*?^\}\n", text, re.S | re.M).group(0)


# Stands in for `curl https://sh.rustup.rs`: prints an installer that records its arguments and leaves a cargo in
# $CARGO_HOME/bin and a toolchain marker in $RUSTUP_HOME, as rustup-init does.
FAKE_CURL = """#!/bin/bash
echo "curl $*" >> "$CALLS"
cat <<'INSTALLER'
echo "rustup-init $*" >> "$CALLS"
mkdir -p "$CARGO_HOME/bin" "$RUSTUP_HOME/toolchains/stable"
printf '#!/bin/sh\necho "cargo 1.0.0 (stub)"\n' > "$CARGO_HOME/bin/cargo"
chmod +x "$CARGO_HOME/bin/cargo"
INSTALLER
"""


class CargoHomeTest(unittest.TestCase):
    """CARGO_HOME set: $CARGO_HOME/bin first on PATH and, when the checkout has the engine step and cargo is missing
    there, rustup installed into CARGO_HOME/RUSTUP_HOME with --no-modify-path (round 0014's r14-commit ran a wrapper
    around install.sh to keep the toolchain out of $HOME). curl is a stub; nothing is downloaded."""

    def run_fn(self, root: Path, env: dict, engine: bool = True) -> subprocess.CompletedProcess:
        checkout = root / "ts"
        (checkout / "test" / "ci_system").mkdir(parents=True, exist_ok=True)
        step = checkout / "test" / "ci_system" / "install_tokenspeed_engine.sh"
        if engine:
            step.write_text("")
        elif step.exists():
            step.unlink()
        stub = root / "stub-bin"
        stub.mkdir(exist_ok=True)
        (stub / "curl").write_text(FAKE_CURL)
        (stub / "curl").chmod(0o755)
        script = ("set -euo pipefail\n" + cargo_home_function() + 'cargo_home_rust "$1" || exit 1\n'
                  'echo "PATH=$PATH"; echo "cargo=$(command -v cargo || true)"\n')
        base = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(root / "home"), "CALLS": str(root / "calls")}
        return subprocess.run(["bash", "-c", script, "install.sh", str(checkout)], env={**base, **env}, text=True,
                              capture_output=True)

    def calls(self, root: Path) -> list:
        path = root / "calls"
        return path.read_text().splitlines() if path.exists() else []

    def test_without_cargo_home_nothing_changes(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done = self.run_fn(root, {})
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"PATH={root / 'stub-bin'}:/usr/bin:/bin\n", done.stdout)
            self.assertEqual(self.calls(root), [])

    def test_installs_rustup_into_cargo_and_rustup_home_once(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            cargo, rustup = root / "rust" / "cargo", root / "rust" / "rustup"
            env = {"CARGO_HOME": str(cargo), "RUSTUP_HOME": str(rustup)}
            done = self.run_fn(root, env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"PATH={cargo / 'bin'}:", done.stdout)
            self.assertIn(f"cargo={cargo / 'bin' / 'cargo'}", done.stdout)
            self.assertIn("cargo 1.0.0 (stub)", done.stderr)
            self.assertEqual(self.calls(root), [
                "curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs",
                "rustup-init -y --profile minimal --default-toolchain stable --no-modify-path"])
            self.assertTrue((rustup / "toolchains" / "stable").is_dir())
            self.assertFalse((root / "home").exists())  # nothing under $HOME
            again = self.run_fn(root, env)  # cargo present now: PATH only
            self.assertEqual(again.returncode, 0, again.stderr)
            self.assertEqual(len(self.calls(root)), 2)

    def test_install_sh_runs_it_before_any_package(self) -> None:
        text = (HERE / "install.sh").read_text()
        call = text.index('\ncargo_home_rust "$checkout" || exit 1\n')
        self.assertLess(call, text.index("pip install"))
        self.assertLess(call, text.index("install_tokenspeed_engine.sh\" ] && command -v cargo"))

    def test_missing_rustup_home_or_engine_step(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            cargo = root / "cargo"
            refused = self.run_fn(root, {"CARGO_HOME": str(cargo)})
            self.assertEqual(refused.returncode, 1)
            self.assertIn("set RUSTUP_HOME too", refused.stderr)
            # a checkout without the engine step needs no Rust: PATH only, nothing installed
            older = self.run_fn(root, {"CARGO_HOME": str(cargo)}, engine=False)
            self.assertEqual(older.returncode, 0, older.stderr)
            self.assertIn(f"PATH={cargo / 'bin'}:", older.stdout)
            self.assertEqual(self.calls(root), [])
            self.assertFalse(cargo.exists())


class CheckOnlyTest(unittest.TestCase):
    """INSTALL_CHECK_ONLY=1 runs install.sh's check alone on an environment built before (a per-build venv): no pip,
    no Rust, no stamp written; it prints where each package resolves, without importing any, and the stamp."""

    def test_check_only_installs_nothing_and_prints_each_origin(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            checkout, purelib, stub = root / "ts", root / "purelib", root / "stub-bin"
            for d, package in (("python", "tokenspeed"), ("tokenspeed-kernel/python", "tokenspeed_kernel"),
                               ("tokenspeed-kernel-amd/python", "tokenspeed_kernel_amd"), ("sched", "tokenspeed_scheduler")):
                (checkout / d / package).mkdir(parents=True)
                (checkout / d / package / "__init__.py").write_text(f"raise RuntimeError('{package} imported')\n")
            (checkout / "test" / "ci_system").mkdir(parents=True)
            (checkout / "test" / "ci_system" / "install_tokenspeed_engine.sh").write_text("exit 1\n")
            git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "add", "."], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
            purelib.mkdir()
            (purelib / "tokenspeed-build.json").write_text('{"head": "stamped"}\n')
            (purelib / "sitecustomize.py").write_text(  # sysconfig's purelib pointed at the temporary directory
                f"import sysconfig\n_p = sysconfig.get_paths\n"
                f"sysconfig.get_paths = lambda *a, **k: {{**_p(*a, **k), 'purelib': {str(purelib)!r}}}\n")
            stub.mkdir()
            # python3 records each call, so a pip call shows; cargo and curl must not run at all
            (stub / "python3").write_text(f'#!/bin/bash\necho "python3 $*" >> {root / "calls"}\nexec {sys.executable} "$@"\n')
            for tool in ("cargo", "curl"):
                (stub / tool).write_text(f'#!/bin/bash\necho "{tool} $*" >> {root / "calls"}\nexit 1\n')
            for tool in ("python3", "cargo", "curl"):
                (stub / tool).chmod(0o755)
            pythonpath = os.pathsep.join([str(purelib), *(str(checkout / d) for d in (
                "python", "tokenspeed-kernel/python", "tokenspeed-kernel-amd/python", "sched"))])
            env = {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(root / "home"), "PYTHONPATH": pythonpath,
                   "INSTALL_CHECK_ONLY": "1", "CARGO_HOME": str(root / "cargo"), "RUSTUP_HOME": str(root / "rustup")}
            done = subprocess.run(["bash", str(HERE / "install.sh"), str(checkout)], env=env, text=True,
                                  capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(f"tokenspeed: {checkout / 'python' / 'tokenspeed' / '__init__.py'}", done.stdout)
            self.assertIn(f"tokenspeed_scheduler: {checkout / 'sched' / 'tokenspeed_scheduler' / '__init__.py'}",
                          done.stdout)
            self.assertRegex(done.stdout, r"\ntokenspeed_engine: (absent|/\S+)\ninterpreter: ")  # the host's, if any
            self.assertIn("packages resolve into the checkout", done.stdout)
            self.assertIn('{"head": "stamped"}', done.stdout)
            self.assertLess(done.stdout.index('{"head": "stamped"}'), done.stdout.index("tokenspeed: "))  # stamp first
            self.assertNotIn("imported", done.stdout + done.stderr)
            calls = (root / "calls").read_text().splitlines()
            self.assertFalse([c for c in calls if not c.startswith("python3 ") or " pip " in f" {c} "], calls)
            self.assertFalse((root / "cargo").exists() or (root / "rustup").exists())
            self.assertEqual((purelib / "tokenspeed-build.json").read_text(), '{"head": "stamped"}\n')


if __name__ == "__main__":
    unittest.main()
