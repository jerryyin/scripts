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
    assert os.environ["AMD_TRACKING_TREE"] == os.environ["AMD_TRACKING_ROOT"]  # the rejudge tests' tree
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
    e = {k: v for k, v in os.environ.items() if k not in ("AMD_TRACKING_ROOT", "AMD_TRACKING_TREE", "INFERENCEX_E2E")}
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


# bash owner tests (test_*.sh): one passes, reading the stub amd-smi; one fails with its message on stderr
TEST_SH_OK = """#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ "$(basename "$PWD")" = "$(basename "$here")" ]  # run from its directory
amd-smi list 2>/dev/null || true
echo "running"
echo "test_d.sh: all passed"
"""
TEST_SH_FAIL = """#!/usr/bin/env bash
echo "first"
echo "FAIL: e is wrong" >&2
exit 1
"""


def bash_tree(tmp_path: Path) -> Path:
    t = tree(tmp_path)
    (t / "tokenspeed" / "test_d.sh").write_text(TEST_SH_OK)
    (t / "tokenspeed" / "serving" / "correctness" / "test_e.sh").write_text(TEST_SH_FAIL)
    (t / "tokenspeed" / "serving" / "correctness" / "helper.sh").write_text("exit 1\n")  # not a test file: not run
    return t


def test_bash_owner_tests_are_lines_too(tmp_path):
    """A matched test_*.sh runs with bash from its directory, a line with its output's last line; the default set
    has the .sh tests of its directories, each after the directory's .py ones."""
    t, out = bash_tree(tmp_path), tmp_path / "out"
    r = subprocess.run(
        ["bash", str(RUN), str(t), str(out)], capture_output=True, text=True, check=True,
        env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                INFERENCEX_E2E=str(tmp_path / "inferencex-e2e")))
    assert r.stdout.splitlines() == [
        r.stdout.splitlines()[0], "tokenspeed/test_d.sh: test_d.sh: all passed",
        r.stdout.splitlines()[2], "tokenspeed/serving/correctness/test_e.sh: FAIL: e is wrong"]
    assert [line.split(": ", 1)[0] for line in r.stdout.splitlines()] == [
        "serving/test_a.py", "tokenspeed/test_d.sh", "tokenspeed/serving/correctness/test_b.py",
        "tokenspeed/serving/correctness/test_e.sh"]
    assert (out / "tokenspeed_test_d.sh.log").read_text() == "running\ntest_d.sh: all passed\n"
    assert "amd-smi list" in (out / "smi-calls.log").read_text()  # the stub is first on PATH for bash tests too
    g = subprocess.run(
        ["bash", str(RUN), str(t), str(tmp_path / "out-globs"), "tokenspeed/serving/correctness/test_*",
         "tokenspeed/test_*.sh"], capture_output=True, text=True, check=True,
        env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                INFERENCEX_E2E=str(tmp_path / "inferencex-e2e")))
    assert [line.split(": ", 1)[0] for line in g.stdout.splitlines()] == [
        "tokenspeed/serving/correctness/test_b.py", "tokenspeed/serving/correctness/test_e.sh", "tokenspeed/test_d.sh"]
    assert g.stdout.splitlines()[0].split(": ", 1)[1].startswith("1 failed, 1 passed")


@pytest.mark.parametrize("missing", ["AMD_TRACKING_ROOT", "INFERENCEX_E2E"])
def test_required_inputs_have_no_default(tmp_path, missing):
    given = {"AMD_TRACKING_ROOT": str(tmp_path), "INFERENCEX_E2E": str(tmp_path)}
    del given[missing]
    r = subprocess.run(["bash", str(RUN), str(tree(tmp_path)), str(tmp_path / "out")],
                       capture_output=True, text=True, env=env(tmp_path, **given))
    assert r.returncode != 0 and missing in r.stderr and r.stdout == ""


def test_inputs_are_required_only_when_a_selected_file_needs_them(tmp_path):
    """INPUTS_RULE (r3-woa-default: the runner exited 2 for step-timing globs whose tests read neither input): globs
    whose files are not the serving owners' and read neither variable run without them (a file that only names one,
    in a fixture string, too); a selected serving file, or any file reading AMD_TRACKING_ROOT or INFERENCEX_E2E,
    still needs both (refused before anything is written, naming
    the file); a set AMD_TRACKING_ROOT is still refused when it is no git checkout."""
    t = tree(tmp_path)
    (t / "numerics").mkdir()
    (t / "numerics" / "test_reads.py").write_text("import os\ndef test_x():\n    assert os.environ['INFERENCEX_E2E']\n")
    r = subprocess.run(["bash", str(RUN), str(t), str(tmp_path / "out"), "tokenspeed/step-timing/test_*.py"],
                       capture_output=True, text=True, env=env(tmp_path))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0].startswith("tokenspeed/step-timing/test_c.py: 1 passed")
    (t / "numerics" / "test_records.py").write_text(
        'CALLS = \'{"env": {"AMD_TRACKING_ROOT": "<ROOT>/amdt", "INFERENCEX_E2E": "<ROOT>/ix"}}\'  # recorded calls\n'
        "def test_y():\n    assert 'AMD_TRACKING_ROOT' in CALLS\n")
    r = subprocess.run(["bash", str(RUN), str(t), str(tmp_path / "out-rec"), "numerics/test_records.py"],
                       capture_output=True, text=True, env=env(tmp_path))
    assert r.returncode == 0, r.stderr  # r5-ct-trace: names the variables in a fixture string, reads neither
    for globs, missing, why in ((["numerics/test_*.py"], "AMD_TRACKING_ROOT", "numerics/test_reads.py (reads"),
                                (["tokenspeed/step-timing/test_*.py", "serving/test_a.py"], "AMD_TRACKING_ROOT",
                                 "serving/test_a.py (the serving owners' list)"),
                                (["numerics/test_*.py"], "INFERENCEX_E2E", "numerics/test_reads.py")):
        given = {} if missing == "AMD_TRACKING_ROOT" else {"AMD_TRACKING_ROOT": checkout(tmp_path / "amd-tracking")}
        out = tmp_path / f"out-{missing}-{len(globs)}"
        r = subprocess.run(["bash", str(RUN), str(t), str(out), *globs], capture_output=True, text=True,
                           env=env(tmp_path, **given))
        assert r.returncode != 0 and missing in r.stderr and why in r.stderr and r.stdout == "", r.stderr
        assert not out.exists()
    extract = tmp_path / "amd-tracking-extract"
    extract.mkdir()
    r = subprocess.run(["bash", str(RUN), str(t), str(tmp_path / "out-x"), "tokenspeed/step-timing/test_*.py"],
                       capture_output=True, text=True, env=env(tmp_path, AMD_TRACKING_ROOT=str(extract)))
    assert r.returncode == 2 and "not a git checkout" in r.stderr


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


# pytest collects no test from these (exit 5): two scripts that check when run as `python3 FILE` (one passes, one
# fails), one file with neither tests nor a main guard; and a file with both tests and a main guard, run by pytest only
SCRIPT_OK = """import sys
def main():
    print("noise")
    print("rule agreement PASS (2 checks)")
    return 0
if __name__ == "__main__":
    sys.exit(main())
"""
SCRIPT_FAIL = """import sys
print("FAIL: rule drifted")
if __name__ == '__main__':
    sys.exit(1)
"""
NO_TESTS = "X = 1\n"
TESTS_AND_MAIN = """import sys
def test_ok():
    pass
if __name__ == "__main__":
    print("ran as a script")
    sys.exit(3)
"""


def test_no_tests_collected_is_not_a_pass_and_main_scripts_run(tmp_path):
    """pytest exit 5 is "no tests collected (pytest exit 5)", not its "1 warning" last line; a file with a top-level
    main guard is then run as a script, its exit status and last line on the line; a file pytest runs is not."""
    t, out = tree(tmp_path), tmp_path / "out"
    n = t / "numerics"
    n.mkdir()
    (n / "test_script_ok.py").write_text(SCRIPT_OK)
    (n / "test_script_fail.py").write_text(SCRIPT_FAIL)
    (n / "test_no_tests.py").write_text(NO_TESTS)
    (n / "test_tests_and_main.py").write_text(TESTS_AND_MAIN)
    r = subprocess.run(
        ["bash", str(RUN), str(t), str(out), "numerics/test_*.py"], capture_output=True, text=True, check=True,
        env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                INFERENCEX_E2E=str(tmp_path / "inferencex-e2e")))
    lines = r.stdout.splitlines()
    assert lines[:3] == [
        "numerics/test_no_tests.py: no tests collected (pytest exit 5)",
        "numerics/test_script_fail.py: no tests collected (pytest exit 5); as a script, exit 1: FAIL: rule drifted",
        "numerics/test_script_ok.py: no tests collected (pytest exit 5); as a script, exit 0: "
        "rule agreement PASS (2 checks)"]
    assert len(lines) == 4 and lines[3].startswith("numerics/test_tests_and_main.py: 1 passed")
    log = (out / "numerics_test_script_ok.py.log").read_text()
    pytest_part, script_part = log.split("== run_owner_tests.sh: pytest collected no test; python3 test_script_ok.py\n")
    assert pytest_part.strip() and script_part == "noise\nrule agreement PASS (2 checks)\n"  # pytest's output kept
    assert "ran as a script" not in (out / "numerics_test_tests_and_main.py.log").read_text()


def _port_block() -> tuple:
    """The ports these tests bind: inside the caller's own block when they run under a port shim (PORT_SHIM_RANGE of
    at least 200 ports, e.g. run_owner_tests.sh with OWNER_TESTS_PORT_RANGE), so an owner-test run binds nothing
    outside it; else 14000-14999."""
    lo, hi = 14000, 14999
    outer = os.environ.get("PORT_SHIM_RANGE", "")
    if outer.count("-") == 1 and all(x.isdigit() for x in outer.split("-")):
        o_lo, o_hi = (int(x) for x in outer.split("-"))
        if o_hi - o_lo >= 199:
            lo, hi = o_lo, o_hi
    return lo, hi


LO, HI = _port_block()
BLOCK = f"{LO}-{LO + 99}"  # the inner run's OWNER_TESTS_PORT_RANGE
FIXED, NETNS_FIXED = HI, HI - 1  # fixed ports outside BLOCK
# where port 0 lands in a run without OWNER_TESTS_PORT_RANGE when the caller's shim is loaded: outside BLOCK
ELSEWHERE = f"{LO + 100}-{HI - 2}"

PORT_TEST = f"""
import socket
def test_port_zero_lands_in_the_block():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    assert {LO} <= s.getsockname()[1] <= {LO + 99}, s.getsockname()
    t = socket.socket()
    t.bind(("127.0.0.1", {FIXED}))  # a fixed port outside the block: allowed, logged
    s.close(); t.close()
"""


def test_port_range_keeps_port_zero_binds_in_the_block(tmp_path):
    """r2-tk-fix3: owner tests bind port 0, which the kernel takes from the ephemeral range, outside a request's
    port block; OWNER_TESTS_PORT_RANGE loads portshim/sitecustomize.py so they bind inside it and logs fixed binds"""
    t, out = tmp_path / "tree", tmp_path / "out"
    (t / "numerics").mkdir(parents=True)
    (t / "numerics" / "test_port.py").write_text(PORT_TEST)
    r = subprocess.run(["bash", str(RUN), str(t), str(out), "numerics/test_*.py"], capture_output=True, text=True,
                       check=True, env=env(tmp_path, OWNER_TESTS_PORT_RANGE=BLOCK))
    assert r.stdout.splitlines()[0].startswith("numerics/test_port.py: 1 passed"), r.stdout
    assert str(FIXED) in (out / "port-binds.log").read_text()
    # without it nothing is loaded, so port 0 lands in the ephemeral range (or, under the caller's shim, in
    # ELSEWHERE) and the test fails
    r = subprocess.run(["bash", str(RUN), str(t), str(tmp_path / "plain"), "numerics/test_*.py"], capture_output=True,
                       text=True, check=True, env=env(tmp_path, PORT_SHIM_RANGE=ELSEWHERE,
                                                      PORT_SHIM_LOG=str(tmp_path / "caller-binds.log")))
    assert "1 failed" in r.stdout and not (tmp_path / "plain" / "port-binds.log").exists()
    for bad in ("14000", "200-100", "0-10", "1-70000"):
        r = subprocess.run(["bash", str(RUN), str(t), str(tmp_path / "bad"), "numerics/test_*.py"], capture_output=True,
                           text=True, env=env(tmp_path, OWNER_TESTS_PORT_RANGE=bad))
        assert r.returncode == 2 and "is not LO-HI" in r.stderr, bad


CHAINED_TEST = f"""
import os, socket
def test_the_shadowed_sitecustomize_ran_too():
    assert os.environ.get("NEXT_SITECUSTOMIZE") == "ran"
    s = socket.socket(); s.bind(("127.0.0.1", 0)); assert {LO} <= s.getsockname()[1] <= {LO + 99}; s.close()
"""


def test_port_shim_runs_the_sitecustomize_it_shadows(tmp_path):
    """round 8 of dsv41-mi355-dep8-catch-up-vllm: the shim, first on PYTHONPATH, shadowed the CPU platform stand-in's
    sitecustomize (the caller's PYTHONPATH), so the Petit suite's child processes found no device; both now run."""
    t, out, nxt = tmp_path / "tree", tmp_path / "out", tmp_path / "next"
    (t / "numerics").mkdir(parents=True)
    (t / "numerics" / "test_chained.py").write_text(CHAINED_TEST)
    nxt.mkdir()
    (nxt / "sitecustomize.py").write_text("import os\nos.environ['NEXT_SITECUSTOMIZE'] = 'ran'\n")
    r = subprocess.run(["bash", str(RUN), str(t), str(out), "numerics/test_*.py"], capture_output=True, text=True,
                       check=True, env=env(tmp_path, OWNER_TESTS_PORT_RANGE=BLOCK, PYTHONPATH=str(nxt)))
    assert r.stdout.splitlines()[0].startswith("numerics/test_chained.py: 1 passed"), r.stdout


def test_port_range_with_a_relative_script_path(tmp_path):
    """The port shim is found when the script is named by a path relative to the caller's directory (it was resolved
    after the cd into TREE: `bash ot-base/testing/run_owner_tests.sh ot-base ot-base-out` failed with
    "cd: ot-base/testing: No such file or directory")."""
    t = tmp_path / "tree"
    (t / "numerics").mkdir(parents=True)
    (t / "numerics" / "test_port.py").write_text(PORT_TEST)
    script = os.path.relpath(RUN, tmp_path)
    assert not os.path.isabs(script) and not (t / script).exists()
    r = subprocess.run(["bash", script, "tree", "out", "numerics/test_*.py"], cwd=tmp_path, capture_output=True,
                       text=True, env=env(tmp_path, OWNER_TESTS_PORT_RANGE=BLOCK))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0].startswith("numerics/test_port.py: 1 passed"), r.stdout
    assert str(FIXED) in (tmp_path / "out" / "port-binds.log").read_text()


NETNS_TEST = f"""
import socket, subprocess, sys
BIND = "import socket; s = socket.socket(); s.bind(('127.0.0.1', {NETNS_FIXED})); print(s.getsockname()[1])"
def test_a_private_namespace_binds_no_host_port():
    r = subprocess.run(["unshare", "-rn", sys.executable, "-c", BIND], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t = socket.socket(); t.bind(("127.0.0.1", 0)); assert {LO} <= t.getsockname()[1] <= {LO + 99}; t.close()
"""


def test_binds_in_another_network_namespace_are_not_logged(tmp_path):
    """r1-tk-promote: AtomDep8StartTest's stand-ins bind 26051, 40871 and 40872 inside `unshare -rn`, which the shim
    logged as host binds; a process in another network namespace is left alone, the test's own binds still shimmed."""
    if subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode != 0:
        pytest.skip("no unprivileged network namespace (unshare -rn)")
    t, out = tmp_path / "tree", tmp_path / "out"
    (t / "numerics").mkdir(parents=True)
    (t / "numerics" / "test_netns.py").write_text(NETNS_TEST)
    r = subprocess.run(["bash", str(RUN), str(t), str(out), "numerics/test_*.py"], capture_output=True, text=True,
                       check=True, env=env(tmp_path, OWNER_TESTS_PORT_RANGE=BLOCK))
    assert r.stdout.splitlines()[0].startswith("numerics/test_netns.py: 1 passed"), r.stdout
    assert str(NETNS_FIXED) not in ((out / "port-binds.log").read_text() if (out / "port-binds.log").exists() else "")


def test_a_given_amd_tracking_tree_is_kept(tmp_path):
    """AMD_TRACKING_TREE defaults to AMD_TRACKING_ROOT; one the caller set is passed on unchanged."""
    t, out = tmp_path / "tree", tmp_path / "out"
    (t / "numerics").mkdir(parents=True)
    (t / "numerics" / "test_tree.py").write_text(
        "import os\ndef test_tree():\n    assert os.environ['AMD_TRACKING_TREE'] == '/elsewhere'\n")
    r = subprocess.run(["bash", str(RUN), str(t), str(out), "numerics/test_*.py"], capture_output=True, text=True,
                       check=True, env=env(tmp_path, AMD_TRACKING_ROOT=checkout(tmp_path / "amd-tracking"),
                                           AMD_TRACKING_TREE="/elsewhere"))
    assert r.stdout.split(": ", 1)[1].startswith("1 passed"), r.stdout
