"""prof.sh windows: one rocprofv3 --collection-period triplet per window (no ROCm, no GPU)."""
import subprocess
from pathlib import Path

PROF = Path(__file__).resolve().parent / "prof.sh"


def windows(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PROF), "windows", *argv], capture_output=True, text=True)


def test_expands_each_repeat_into_triplets_of_one():
    assert windows("1500:5:1 395:5:3").stdout == "1500:5:1 395:5:1 395:5:1 395:5:1\n"


def test_scales_for_msec_units():
    assert windows("2100:5:1 95:5:2", "1000").stdout == "2100000:5000:1 95000:5000:1 95000:5000:1\n"


def test_refuses_a_malformed_triplet_or_scale():
    for argv in (("1500:5",), ("1500:5:1", "0"), ("a:5:1",), ()):
        done = windows(*argv)
        assert done.returncode == 2 and done.stdout == "", argv


def test_paired_options_and_default(tmp_path):
    import json
    import os
    import re
    import sys

    # Run the actual trace function with discovery and the profiler replaced, even on a ROCm host.
    trace = re.search(r"^trace\(\) \{.*?^\}", PROF.read_text(), re.S | re.M).group(0)
    script = """set -euo pipefail
resolve_rocm_dir() { :; }
setup_hip_env() { :; }
""" + trace + '\ntrace echo "two words"'
    stub = tmp_path / "rocprofv3"
    stub.write_text('#!/bin/bash\nset -euo pipefail\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o700)

    def collect(name, mode, extra=""):
        env = dict(PATH=f"{tmp_path}:{os.environ['PATH']}", PROF_TRACE_OUT=str(tmp_path/name),
                   PROF_TRACE_EXTRA=extra, PROF_TRACE_PAIRED=mode, SCRIPT_DIR=str(PROF.parent),
                   PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(["bash", "-c", script], env=env, text=True, capture_output=True)

    assert collect("missing", "1").returncode == 2
    assert collect("legacy", "0").stdout.splitlines() == [
        "--kernel-trace", "-d", str(tmp_path/"legacy"), "-o", "%pid%", "--output-format", "csv", "--", "echo", "two words"]
    out = tmp_path/"paired"
    result = collect("paired", "1", "--collection-period-unit msec -P 1:2:1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "--kernel-trace", "--hip-runtime-trace", "--hip-graph-trace", "--hip-event-trace", "--memory-copy-trace",
        "--collection-period-unit", "msec", "-P", "1:2:1", "-d", str(out), "-o", "%pid%", "--output-format",
        "rocpd", "--", "echo", "two words"]
    subprocess.run([sys.executable, str(PROF.parent/"analyze_trace.py"), "--clock-sample", out/"after.json"], check=True)
    assert json.loads((out/"before.json").read_text())[3] <= json.loads((out/"after.json").read_text())[0]
