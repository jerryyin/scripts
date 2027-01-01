"""install.sh's install check: without INSTALL_IMPORT_CHECK=1 it imports nothing (no GPU), with it every package.

A fake checkout whose packages raise when imported stands in for TokenSpeed: the default check passes on where they
resolve from without running them; the opt-in check imports them (and here fails on the raise). CPU only.
"""

from __future__ import annotations

import json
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
        # every pip install but INSTALL_DRY_RUN's (which installs nothing and exits before) comes after it
        installs = [m.start() for m in re.finditer(r'"\$python" -m pip install (?!--quiet --dry-run)', text)]
        self.assertEqual(len(installs), 5)
        self.assertLess(call, min(installs))
        self.assertLess(text.index("--dry-run --report"), text.index('\nif [ "${INSTALL_CHECK_ONLY:-0}" != 1 ]'))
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


# Stands in for python3: `-m pip ...` is recorded and, for `install --dry-run --report R`, writes $FAKE_REPORT to R
# (no index, nothing installed); any other pip call fails; everything else runs the real interpreter.
FAKE_PYTHON = """#!/bin/bash
echo "python3 $*" >> "$CALLS"
if [ "${1:-} ${2:-}" = "-m pip" ]; then
    case " $* " in
        *" --dry-run "*) ;;
        *) [ -n "${PIP_INSTALLS_OK:-}" ] && exit 0; echo "stub pip: not a dry run" >&2; exit 9 ;;
    esac
    report=
    while [ $# -gt 0 ]; do [ "$1" = --report ] && report=$2; shift; done
    printf '%s' "$FAKE_REPORT" > "$report"
    exit 0
fi
exec @PYTHON@ "$@"
"""


def fake_checkout(root: Path, engine_step: str = "exit 1\n") -> Path:
    """A TokenSpeed checkout of requirement files and packages that raise when imported (git, one commit)."""
    checkout = root / "ts"
    files = {
        "tokenspeed-kernel/python/requirements/rocm.txt": "packaging\n# a comment\ntorch\n\nnumpy\n",
        "tokenspeed-kernel/python/requirements/rocm-thirdparty.txt": "tokenspeed-triton==1.0\ntokenspeed-kernel-amd>=0.1\n",
        "tokenspeed-kernel-amd/pyproject.toml": '[project]\nname = "a"\ndependencies = ["numpy", "einops"]\n',
        "tokenspeed-engine/pyproject.toml": ('[build-system]\nrequires = ["setuptools>=77", "nanobind"]\n'
                                             '[project]\nname = "e"\ndependencies = ["numpy", "setproctitle"]\n'),
        "tokenspeed-scheduler/pyproject.toml": '[project]\nname = "s"\ndependencies = ["pybind11"]\n',
        "python/pyproject.toml": ('[project]\nname = "t"\ndependencies = ["tokenspeed-kernel>=0.1", '
                                  '"tokenspeed-engine", "transformers==5.12.0"]\n'),
        "test/ci_system/install_tokenspeed_engine.sh": engine_step,
    }
    for d, package in (("python", "tokenspeed"), ("tokenspeed-kernel/python", "tokenspeed_kernel"),
                       ("tokenspeed-kernel-amd/python", "tokenspeed_kernel_amd"), ("sched", "tokenspeed_scheduler")):
        files[f"{d}/{package}/__init__.py"] = f"raise RuntimeError('{package} imported')\n"
    for name, text in files.items():
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_text(text)
    git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
    return checkout


def stub_environment(root: Path, checkout: Path, report: dict | None = None) -> dict:
    """PATH with the python3 stand-in first and cargo, curl and rustup stubs that record a call and fail; sysconfig's
    purelib pointed at root/purelib (sitecustomize), the packages on PYTHONPATH."""
    purelib, stub = root / "purelib", root / "stub-bin"
    purelib.mkdir()
    (purelib / "sitecustomize.py").write_text(
        f"import sysconfig\n_p = sysconfig.get_paths\n"
        f"sysconfig.get_paths = lambda *a, **k: {{**_p(*a, **k), 'purelib': {str(purelib)!r}}}\n")
    stub.mkdir()
    (stub / "python3").write_text(FAKE_PYTHON.replace("@PYTHON@", sys.executable))
    for tool in ("cargo", "curl", "rustup", "rustc"):
        (stub / tool).write_text(f'#!/bin/bash\necho "{tool} $*" >> "$CALLS"\nexit 1\n')
    for tool in ("python3", "cargo", "curl", "rustup", "rustc"):
        (stub / tool).chmod(0o755)
    pythonpath = os.pathsep.join([str(purelib), *(str(checkout / d) for d in (
        "python", "tokenspeed-kernel/python", "tokenspeed-kernel-amd/python", "sched"))])
    return {"PATH": f"{stub}:/usr/bin:/bin", "HOME": str(root / "home"), "PYTHONPATH": pythonpath,
            "CALLS": str(root / "calls"), "TMPDIR": str(root), "FAKE_REPORT": json.dumps(report or {"install": []})}


class DryRunTest(unittest.TestCase):
    """INSTALL_DRY_RUN=1 (r2c-reinstall resolved this union by hand): the union of the install steps' requirements
    written and resolved by `pip install --dry-run --report` (a stand-in here: no index), each package it would
    install printed, exit 3 when torch, torchvision or torchaudio would change; nothing installed, no stamp, no Rust."""

    def dry_run(self, root: Path, report: dict) -> tuple[subprocess.CompletedProcess, Path]:
        checkout = fake_checkout(root)
        env = {**stub_environment(root, checkout, report), "INSTALL_DRY_RUN": "1",
               "INSTALL_DRY_RUN_DIR": str(root / "dry"), "CARGO_HOME": str(root / "cargo"),
               "RUSTUP_HOME": str(root / "rustup")}
        done = subprocess.run(["bash", str(HERE / "install.sh"), str(checkout)], env=env, text=True,
                              capture_output=True)
        return done, checkout

    def calls(self, root: Path) -> list:
        return (root / "calls").read_text().splitlines()

    def test_the_union_resolves_and_nothing_is_installed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done, _ = self.dry_run(root, {"install": [{"metadata": {"name": "einops", "version": "0.8.1"}}]})
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual((root / "dry" / "requirements.txt").read_text(),
                             "packaging\ntorch\nnumpy\ntokenspeed-triton==1.0\neinops\nsetuptools>=77\nnanobind\n"
                             "setproctitle\npybind11\ntransformers==5.12.0\n")
            self.assertIn("requirements: " + str(root / "dry" / "requirements.txt") + " (10 lines)", done.stdout)
            self.assertRegex(done.stdout, r"would install einops==0\.8\.1 \(installed: \S+\)\n1 to install")
            self.assertIn("torch, torchvision and torchaudio unchanged", done.stdout)
            pip = [c for c in self.calls(root) if c.startswith("python3 -m pip")]
            self.assertEqual(pip, [f"python3 -m pip install --quiet --dry-run --report {root / 'dry' / 'report.json'} "
                                   f"-r {root / 'dry' / 'requirements.txt'}"])
            self.assertFalse([c for c in self.calls(root) if not c.startswith("python3 ")])  # no cargo, curl, rustup
            self.assertFalse((root / "purelib" / "tokenspeed-build.json").exists())
            self.assertFalse((root / "cargo").exists() or (root / "rustup").exists())

    def test_a_torch_change_exits_3(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done, _ = self.dry_run(root, {"install": [{"metadata": {"name": "torch", "version": "9.9.9"}},
                                                      {"metadata": {"name": "TorchAudio", "version": "9.9.8"}}]})
            self.assertEqual(done.returncode, 3, done.stderr)
            self.assertRegex(done.stderr, r"error: the install would change torch \S+ -> 9\.9\.9, TorchAudio \S+ -> 9\.9\.8")
            self.assertFalse((root / "purelib" / "tokenspeed-build.json").exists())


class KernelExtrasTest(unittest.TestCase):
    """INSTALL_KERNEL_EXTRAS (r23-product of run 20261230T144710Z-f9355b889c: the EP8 decode candidate's
    tokenspeed-kernel[ep8-decode] extra, which the installer could not install): the kernel installs with the extras,
    the dry run resolves their requirement files, the stamp records them; an unknown extra stops before any install."""

    def run_install(self, root: Path, extras: str | None, dry: bool) -> tuple[subprocess.CompletedProcess, Path]:
        checkout = fake_checkout(root, "exit 0\n")
        (checkout / "tokenspeed-kernel/python/requirements/rocm-ep8-decode.txt").write_text(
            "amd-aiter==0.1.31.post1\nflydsl==0.5.5\n")
        env = {**stub_environment(root, checkout), "PIP_INSTALLS_OK": "1"}
        (root / "stub-bin" / "cargo").write_text('#!/bin/bash\necho "cargo 1.0.0 (stub)"\n')
        if dry:
            env.update(INSTALL_DRY_RUN="1", INSTALL_DRY_RUN_DIR=str(root / "dry"))
        if extras is not None:
            env["INSTALL_KERNEL_EXTRAS"] = extras
        done = subprocess.run(["bash", str(HERE / "install.sh"), str(checkout)], env=env, text=True,
                              capture_output=True)
        return done, checkout

    def kernel_installs(self, root: Path) -> list[str]:
        return [c for c in (root / "calls").read_text().splitlines() if "tokenspeed-kernel/python" in c]

    def test_the_kernel_installs_with_its_extras_and_the_stamp_names_them(self) -> None:
        for extras, spec, stamped in ((None, "./tokenspeed-kernel/python", []),
                                      ("ep8-decode", "./tokenspeed-kernel/python[ep8-decode]", ["ep8-decode"])):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                done, _ = self.run_install(root, extras, dry=False)
                self.assertEqual(done.returncode, 0, done.stderr)
                installs = self.kernel_installs(root)
                self.assertEqual(len(installs), 1, installs)
                self.assertTrue(installs[0].endswith(" " + spec), installs)
                stamp = json.loads((root / "purelib" / "tokenspeed-build.json").read_text())
                self.assertEqual(stamp["kernel_extras"], stamped)

    def test_the_dry_run_resolves_the_extras_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done, _ = self.run_install(root, "ep8-decode", dry=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            union = (root / "dry" / "requirements.txt").read_text().splitlines()
            self.assertEqual(union[3:6], ["tokenspeed-triton==1.0", "amd-aiter==0.1.31.post1", "flydsl==0.5.5"])

    def test_an_unknown_extra_stops_before_any_install(self) -> None:
        for extras in ("ep9-decode", "ep8-decode,,x", "EP8"):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                done, _ = self.run_install(root, extras, dry=False)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertFalse((root / "calls").exists() and [c for c in (root / "calls").read_text().splitlines()
                                                                if c.startswith("python3 -m pip")])


class RustToolchainTest(unittest.TestCase):
    """INSTALL_RUST_TOOLCHAIN (default stable): rustup's --default-toolchain and RUSTUP_TOOLCHAIN for the install, and
    the stamp records it and `rustc --version` (the stable channel moved from rustc 1.100.1 to 1.101.0 between two
    installs of the same commit, r2-reinstall-main and r2c-reinstall). pip, cargo and rustc are stand-ins."""

    def install(self, root: Path, toolchain: str | None) -> tuple[subprocess.CompletedProcess, dict]:
        checkout = fake_checkout(root, 'echo "engine RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-}" >> "$CALLS"\n')
        env = {**stub_environment(root, checkout), "PIP_INSTALLS_OK": "1"}
        stub = root / "stub-bin"
        (stub / "cargo").write_text('#!/bin/bash\necho "cargo 1.0.0 (stub)"\n')
        (stub / "rustc").write_text('#!/bin/bash\necho "rustc 1.101.0 (stub ${RUSTUP_TOOLCHAIN:-})"\n')
        if toolchain is not None:
            env["INSTALL_RUST_TOOLCHAIN"] = toolchain
        done = subprocess.run(["bash", str(HERE / "install.sh"), str(checkout)], env=env, text=True,
                              capture_output=True)
        stamp = root / "purelib" / "tokenspeed-build.json"
        return done, json.loads(stamp.read_text()) if stamp.exists() else {}

    def test_the_toolchain_reaches_the_engine_step_and_the_stamp(self) -> None:
        for toolchain, want in ((None, "stable"), ("1.101.0", "1.101.0")):
            with tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                done, stamp = self.install(root, toolchain)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual((stamp["rust_toolchain"], stamp["rustc"]), (want, f"rustc 1.101.0 (stub {want})"))
                self.assertIn(f"engine RUSTUP_TOOLCHAIN={want}", (root / "calls").read_text().splitlines())

    def test_rustup_installs_the_toolchain_named(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            fn = CargoHomeTest()
            env = {"CARGO_HOME": str(root / "cargo"), "RUSTUP_HOME": str(root / "rustup"),
                   "INSTALL_RUST_TOOLCHAIN": "1.101.0"}
            done = fn.run_fn(root, env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(fn.calls(root)[-1], "rustup-init -y --profile minimal --default-toolchain 1.101.0 --no-modify-path")


class CompileOnlyTest(unittest.TestCase):
    """INSTALL_COMPILE_ONLY=DIR (r2-s1 checked a scheduler and engine change this way while an hour measured): the two
    compiled packages built as wheels into DIR -- the scheduler with build isolation, the engine without, as
    engine_cache.py builds it -- after the engine's build requirements are found installed; nothing installed, no
    stamp, no rustup under $HOME. pip and cargo are stand-ins."""

    def compile(self, root: Path, engine_requires: str, pip_ok: bool = True) -> subprocess.CompletedProcess:
        checkout = fake_checkout(root)
        (checkout / "tokenspeed-engine" / "pyproject.toml").write_text(
            f'[build-system]\nrequires = [{engine_requires}]\n[project]\nname = "e"\ndependencies = []\n')
        env = {**stub_environment(root, checkout), "INSTALL_COMPILE_ONLY": str(root / "wheels"),
               "INSTALL_RUST_TOOLCHAIN": "1.101.0"}
        if pip_ok:
            env["PIP_INSTALLS_OK"] = "1"
        (root / "stub-bin" / "cargo").write_text('#!/bin/bash\necho "cargo $* RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN:-}" >> "$CALLS"\n')
        return subprocess.run(["bash", str(HERE / "install.sh"), str(checkout)], env=env, text=True,
                              capture_output=True)

    def calls(self, root: Path) -> list:
        return (root / "calls").read_text().splitlines() if (root / "calls").exists() else []

    def test_both_packages_compile_into_the_directory_and_nothing_is_installed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done = self.compile(root, '"pip"')  # installed wherever this test runs
            self.assertEqual(done.returncode, 0, done.stderr)
            wheels = root / "wheels"
            pip = [c for c in self.calls(root) if c.startswith("python3 -m pip")]
            self.assertEqual(pip, [f"python3 -m pip wheel --no-deps --wheel-dir {wheels} ./tokenspeed-scheduler",
                                   f"python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir {wheels} "
                                   "./tokenspeed-engine"])
            self.assertIn("cargo --version RUSTUP_TOOLCHAIN=1.101.0", self.calls(root))
            self.assertIn("compile tokenspeed-scheduler: exit 0\ncompile tokenspeed-engine: exit 0\n", done.stdout)
            self.assertFalse((root / "purelib" / "tokenspeed-build.json").exists())
            self.assertFalse([c for c in self.calls(root) if c.startswith(("curl", "rustup"))])

    def test_a_missing_build_requirement_stops_before_any_compile(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done = self.compile(root, '"pip", "no-such-package-r2-s1>=1"')
            self.assertEqual(done.returncode, 4, done.stderr)
            self.assertIn("  no-such-package-r2-s1>=1", done.stderr)
            self.assertFalse([c for c in self.calls(root) if c.startswith(("python3 -m pip", "cargo"))])

    def test_a_failed_compile_exits_1_after_both_steps(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            done = self.compile(root, '"pip"', pip_ok=False)
            self.assertEqual(done.returncode, 1, done.stderr)
            self.assertIn("compile tokenspeed-scheduler: exit 9\ncompile tokenspeed-engine: exit 9\n", done.stdout)
            self.assertFalse((root / "purelib" / "tokenspeed-build.json").exists())


if __name__ == "__main__":
    unittest.main()
