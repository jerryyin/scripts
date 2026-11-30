"""prof.sh resolve_rocm_dir: where ROCm is found on each layout, including an unpacked image runtime's $ROCM_PATH on a
host without /opt/rocm (no GPU, no ROCm: the function runs with its /opt prefix moved into a temporary directory)."""
import os
import re
import stat
import subprocess
from pathlib import Path

PROF = Path(__file__).with_name("prof.sh")


def _resolve(tmp_path: Path, env_extra: dict) -> subprocess.CompletedProcess:
    """Runs prof.sh's resolve_rocm_dir as prof.sh calls it (resolve_rocm_dir || exit 1), with every /opt path under
    tmp_path/opt and python3 failing (no rocm_sdk_core)."""
    src = PROF.read_text()
    fn = re.search(r"^resolve_rocm_dir\(\) \{.*?^\}", src, re.S | re.M).group(0)
    fn = fn.replace("/opt/", f"{tmp_path}/opt/")
    (tmp_path / "opt").mkdir(exist_ok=True)
    stub = tmp_path / "stubbin"
    stub.mkdir(exist_ok=True)
    (stub / "python3").write_text("#!/bin/sh\nexit 1\n")
    (stub / "python3").chmod(0o755)
    env = {"PATH": f"{stub}:/usr/bin:/bin", **env_extra}
    return subprocess.run(["bash", "-c", f"set -euo pipefail\n{fn}\nresolve_rocm_dir || exit 1"], env=env,
                          capture_output=True, text=True)


def _fake_rocm(root: Path, rocprof: bool = True) -> Path:
    (root / "bin").mkdir(parents=True)
    if rocprof:
        p = root / "bin" / "rocprofv3"
        p.write_text("#!/bin/sh\n")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return root


def test_rocm_path_of_an_unpacked_runtime(tmp_path: Path) -> None:
    rocm = _fake_rocm(tmp_path / "rt" / "opt" / "rocm-7.2")
    proc = _resolve(tmp_path, {"ROCM_PATH": str(rocm)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"[ROCm] using ROCM_DIR={os.path.realpath(rocm)}" in proc.stdout


def test_rocm_path_without_rocprofv3_is_not_used(tmp_path: Path) -> None:
    rocm = _fake_rocm(tmp_path / "rt", rocprof=False)
    proc = _resolve(tmp_path, {"ROCM_PATH": str(rocm)})
    assert proc.returncode == 1 and "Error: no ROCm found" in proc.stdout


def test_versioned_opt_rocm_comes_before_rocm_path(tmp_path: Path) -> None:
    (tmp_path / "opt" / "rocm-7.1").mkdir(parents=True)
    rocm = _fake_rocm(tmp_path / "rt")
    proc = _resolve(tmp_path, {"ROCM_PATH": str(rocm)})
    assert proc.returncode == 0 and f"ROCM_DIR={tmp_path}/opt/rocm-7.1" in proc.stdout


def test_rocm_path_comes_before_the_venv_layout(tmp_path: Path) -> None:
    (tmp_path / "opt" / "venv" / "lib" / "python3.12" / "site-packages" / "_rocm_sdk_devel").mkdir(parents=True)
    rocm = _fake_rocm(tmp_path / "rt")
    assert f"ROCM_DIR={os.path.realpath(rocm)}" in _resolve(tmp_path, {"ROCM_PATH": str(rocm)}).stdout
    assert "_rocm_sdk_devel" in _resolve(tmp_path, {}).stdout
