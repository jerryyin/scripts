"""Tests for run_owner_tests.sh on a synthetic toolkit tree (two tiny owner test files, one opening a fixture)."""

import os
import subprocess
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parent / "run_owner_tests.sh"

# opens a fixture beside it, reads the required inputs, and asks amd-smi (the stub answers)
TEST_A = """
import os, subprocess
from pathlib import Path
def test_reads_fixture():
    assert (Path(__file__).parent / "fixtures" / "a.txt").read_text() == "a\\n"
def test_required_inputs():
    assert os.environ["AMD_TRACKING_ROOT"].endswith("amd-tracking")
    assert os.environ["INFERENCEX_E2E"].endswith("inferencex-e2e")
def test_gpu_query_hits_the_stub():
    r = subprocess.run(["amd-smi", "process", "--json"], capture_output=True, text=True)
    assert r.returncode == 1 and "stub" in r.stderr
"""
TEST_B = """
def test_ok():
    pass
def test_fails():
    assert False
"""


def tree(tmp_path: Path) -> Path:
    t = tmp_path / "tree"
    (t / "serving" / "fixtures").mkdir(parents=True)
    (t / "serving" / "fixtures" / "a.txt").write_text("a\n")
    (t / "serving" / "test_a.py").write_text(TEST_A)
    (t / "serving" / "helper.py").write_text("")  # not a test file: not run
    (t / "tokenspeed" / "serving" / "correctness").mkdir(parents=True)
    (t / "tokenspeed" / "serving" / "correctness" / "test_b.py").write_text(TEST_B)
    (t / "tokenspeed" / "step-timing").mkdir(parents=True)
    (t / "tokenspeed" / "step-timing" / "test_c.py").write_text("def test_ok():\n    pass\n")  # not a serving owner
    return t


def checkout(path: Path) -> str:
    """A git checkout with one commit, as AMD_TRACKING_ROOT must be."""
    path.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "base"], check=True)
    return str(path)


def env(tmp_path: Path, **extra: str) -> dict:
    e = {k: v for k, v in os.environ.items() if k not in ("AMD_TRACKING_ROOT", "INFERENCEX_E2E")}
    e.update(extra)
    return e


def test_one_line_per_file_in_order_with_logs_and_stub_calls(tmp_path):
    t, out = tree(tmp_path), tmp_path / "out"
    r = subprocess.run(
        ["bash", str(RUN), str(t), str(out)], capture_output=True, text=True, check=True,
        env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                INFERENCEX_E2E=str(tmp_path / "inferencex-e2e")))
    lines = r.stdout.splitlines()
    assert [line.split(": ", 1)[0] for line in lines] == [
        "serving/test_a.py", "tokenspeed/serving/correctness/test_b.py"]
    assert lines[0].split(": ", 1)[1].startswith("3 passed")
    assert lines[1].split(": ", 1)[1].startswith("1 failed, 1 passed")
    assert (out / "serving_test_a.py.log").is_file()
    assert (out / "tokenspeed_serving_correctness_test_b.py.log").is_file()
    assert (out / "smi-calls.log").read_text() == "amd-smi process --json\n"
    assert not list(t.rglob("__pycache__"))  # PYTHONDONTWRITEBYTECODE


def test_globs_replace_the_serving_list(tmp_path):
    """GLOB arguments, expanded in TREE, are run instead of the serving owners' list, in the given order."""
    t, out = tree(tmp_path), tmp_path / "out"
    r = subprocess.run(
        ["bash", str(RUN), str(t), str(out), "tokenspeed/step-timing/test_*.py", "tokenspeed/serving/*/test_*.py",
         "numerics/test_*.py"], capture_output=True, text=True, check=True,
        env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                INFERENCEX_E2E=str(tmp_path / "inferencex-e2e")))
    lines = r.stdout.splitlines()
    assert [line.split(": ", 1)[0] for line in lines] == [
        "tokenspeed/step-timing/test_c.py", "tokenspeed/serving/correctness/test_b.py"]
    assert lines[0].split(": ", 1)[1].startswith("1 passed")
    assert (out / "tokenspeed_step-timing_test_c.py.log").is_file() and not (out / "serving_test_a.py.log").exists()


@pytest.mark.parametrize("missing", ["AMD_TRACKING_ROOT", "INFERENCEX_E2E"])
def test_required_inputs_have_no_default(tmp_path, missing):
    given = {"AMD_TRACKING_ROOT": str(tmp_path), "INFERENCEX_E2E": str(tmp_path)}
    del given[missing]
    r = subprocess.run(["bash", str(RUN), str(tree(tmp_path)), str(tmp_path / "out")],
                       capture_output=True, text=True, env=env(tmp_path, **given))
    assert r.returncode != 0 and missing in r.stderr and r.stdout == ""


def test_an_extracted_amd_tracking_is_refused(tmp_path):
    """serving/'s tests read AMD_TRACKING_ROOT's HEAD: with an extract 22 of them failed."""
    extract = tmp_path / "amd-tracking-extract"
    extract.mkdir()
    r = subprocess.run(["bash", str(RUN), str(tree(tmp_path)), str(tmp_path / "out")], capture_output=True, text=True,
                       env=env(tmp_path, AMD_TRACKING_ROOT=str(extract), INFERENCEX_E2E=str(tmp_path)))
    assert r.returncode == 2 and "not a git checkout" in r.stderr and r.stdout == ""


def test_usage(tmp_path):
    r = subprocess.run(["bash", str(RUN), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 2 and "run_owner_tests.sh TREE OUTDIR" in r.stderr
