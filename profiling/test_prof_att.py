"""prof.sh att: environment overrides reach the effective ATT config (no GPU; rocprofv3 is stubbed)."""
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

PROF = Path(__file__).with_name("prof.sh")


def _run_att(tmp_path: Path, env_extra: dict) -> tuple[dict, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "rocprofv3"
    # The stub stands in for rocprofv3: it creates the -d output directory, as the real one does.
    stub.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'while [[ $# -gt 0 ]]; do case "$1" in -d) mkdir -p "$2"; shift 2;; --) break;; *) shift;; esac; done\n'
    )
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    out = tmp_path / "out"
    env = dict(os.environ)
    env.update({"PATH": f"{bin_dir}:{env['PATH']}", "ATT_OUT_BASE": str(out), **env_extra})
    # resolve_rocm_dir needs a ROCm root (/opt/rocm, a venv or the rocm_sdk_core package); without
    # one the test is skipped.
    proc = subprocess.run(["bash", str(PROF), "att", "true"], env=env, capture_output=True, text=True)
    if "no ROCm found" in proc.stdout:
        pytest.skip("no ROCm root on this host")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    config = json.loads((out / "effective_att_config.json").read_text())
    environment = (out / "effective_att_environment.txt").read_text()
    return config["jobs"][0], environment


def test_buffer_size_and_exclude_regex_overrides(tmp_path: Path) -> None:
    job, environment = _run_att(
        tmp_path,
        {"ATT_BUFFER_SIZE": "0x4000000", "ATT_KERNEL_EXCLUDE_REGEX": "elementwise|fill"},
    )
    assert job["att_buffer_size"] == "0x4000000"
    assert job["kernel_exclude_regex"] == "elementwise|fill"
    assert "ATT_BUFFER_SIZE=0x4000000" in environment
    assert "ATT_KERNEL_EXCLUDE_REGEX=elementwise|fill" in environment


def test_without_overrides_the_config_is_the_source(tmp_path: Path) -> None:
    for name in ("ATT_BUFFER_SIZE", "ATT_KERNEL_EXCLUDE_REGEX", "ATT_KERNEL_REGEX", "ATT_KERNEL_ITERATION_RANGE",
                 "ATT_TARGET_CU", "ATT_SHADER_ENGINE_MASK", "ATT_SIMD_SELECT", "ATT_PERFCOUNTERS",
                 "ATT_PERFCOUNTER_CTRL"):
        os.environ.pop(name, None)
    job, _ = _run_att(tmp_path, {})
    source = json.loads(PROF.with_name("att.json").read_text())["jobs"][0]
    assert job == source
