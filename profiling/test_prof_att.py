"""prof.sh att: environment overrides reach the effective ATT config (no GPU; rocprofv3 is stubbed)."""
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

PROF = Path(__file__).with_name("prof.sh")


def _att_proc(tmp_path: Path, env_extra: dict, decoded: tuple = ()) -> subprocess.CompletedProcess:
    """prof.sh att under a stub rocprofv3. ``decoded``: one bool a dispatch the stub writes, True
    for a decoded one (code listing and a stats row), False for one the decoder could not
    attribute (``"code": null`` and a header-only stats CSV, as rocprofv3 1.4.2 writes it)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "rocprofv3"
    # The stub stands in for rocprofv3: it creates the -d output directory, as the real one does.
    header = '"CodeObj","Vaddr","Instruction","Hitcount","Latency","Stall","Idle","Source"'
    writes = ""
    for i, ok in enumerate(decoded):
        ui = f'"$out"/ui_output_agent_{i}_dispatch_7'
        code = '{"code":[["s_endpgm",0,1,"k.py:3",1,256,1,4,0,0]],"version":"3.1.0"}' if ok else '{"code":null,"version":"3.1.0"}'
        row = "\\n1,256,\\\"s_endpgm\\\",1,4,0,0,\\\"k.py:3\\\"" if ok else ""
        writes += f"mkdir -p {ui}; echo '{code}' > {ui}/code.json\n"
        writes += f'printf "%b\\n" \'{header}{row}\' > "$out"/stats_ui_output_agent_{i}_dispatch_7.csv\n'
    stub.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'while [[ $# -gt 0 ]]; do case "$1" in -d) out=$2; mkdir -p "$2"; shift 2;; --) break;; *) shift;; esac; done\n'
        + writes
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
    return proc


def _run_att(tmp_path: Path, env_extra: dict) -> tuple[dict, str]:
    out = tmp_path / "out"
    proc = _att_proc(tmp_path, env_extra)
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


def test_undecoded_dispatches_fail_the_capture(tmp_path: Path) -> None:
    """A dispatch written with ``"code": null`` (the decoder could not load the code objects) is
    named in undecoded_dispatches.txt and the capture exits 3; decoded dispatches are not named."""
    os.environ.pop("ATT_ALLOW_UNDECODED", None)
    proc = _att_proc(tmp_path, {}, decoded=(True, False, True, False))
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert "2 of 4 dispatches were not decoded" in proc.stderr
    listed = (tmp_path / "out" / "undecoded_dispatches.txt").read_text().split()
    assert listed == ["ui_output_agent_1_dispatch_7", "ui_output_agent_3_dispatch_7"]
    # The stub's decoded dispatch is a real stats CSV with a row (the check is on code.json).
    assert len((tmp_path / "out" / "stats_ui_output_agent_0_dispatch_7.csv").read_text().splitlines()) == 2
    assert len((tmp_path / "out" / "stats_ui_output_agent_1_dispatch_7.csv").read_text().splitlines()) == 1


def test_undecoded_dispatches_allowed(tmp_path: Path) -> None:
    proc = _att_proc(tmp_path, {"ATT_ALLOW_UNDECODED": "1"}, decoded=(False, True))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1 of 2 dispatches were not decoded" in proc.stderr
    assert (tmp_path / "out" / "undecoded_dispatches.txt").read_text().split() == ["ui_output_agent_0_dispatch_7"]


def test_all_decoded_writes_no_list(tmp_path: Path) -> None:
    proc = _att_proc(tmp_path, {}, decoded=(True, True))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (tmp_path / "out" / "undecoded_dispatches.txt").exists()
