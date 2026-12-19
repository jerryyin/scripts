"""compare_counts.py on run_cpu_tests.sh and run_owner_tests.sh lines: durations masked, counts, subtests and failing
node IDs compared, a count-less line by its text."""
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "compare_counts.py"


def compare(tmp_path: Path, base: str, head: str) -> subprocess.CompletedProcess:
    (tmp_path / "base.txt").write_text(base)
    (tmp_path / "head.txt").write_text(head)
    return subprocess.run([sys.executable, str(TOOL), str(tmp_path / "base.txt"), str(tmp_path / "head.txt")],
                          capture_output=True, text=True)


def test_run_cpu_tests_lines(tmp_path):
    base = ("[OFF] kernel CPU set: 90 passed, 1 warning in 41.20s | backend: 68 passed, 1 warning in 9.01s\n"
            "[OFF] test_deepseek_v4_config.py: 47 passed, 8 skipped, 1 warning, 4 subtests passed in 3.10s\n"
            "[OFF] test/a.py: 2 passed, 3 failed in 1.00s FAILED test/a.py::x FAILED test/a.py::y\n")
    head = base.replace("41.20s", "40.02s").replace("3.10s", "3.33s (0:00:03)")
    done = compare(tmp_path, base, head)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        "| [OFF] kernel CPU set | 158/0/0/0 | 158/0/0/0 | same |",
        "| [OFF] test/a.py | 2/3/0/0 | 2/3/0/0 | same |",
        "| [OFF] test_deepseek_v4_config.py | 47/0/8/0 4 sub-passed | 47/0/8/0 4 sub-passed | same |",
        "3 of 3 lines with the same counts and the same failing node IDs"]
    # the same counts with another failing test, a changed count and a line one side lacks
    head = head.replace("::y", "::z").replace("47 passed", "46 passed")
    done = compare(tmp_path, base, head + "[ON] test/b.py: 1 passed in 0.10s\n")
    assert done.returncode == 1
    assert done.stdout.splitlines() == [
        "| [OFF] kernel CPU set | 158/0/0/0 | 158/0/0/0 | same |",
        "| [OFF] test/a.py | 2/3/0/0 | 2/3/0/0 | DIFFERENT |",
        "| [OFF] test_deepseek_v4_config.py | 47/0/8/0 4 sub-passed | 46/0/8/0 4 sub-passed | DIFFERENT |",
        "| [ON] test/b.py | absent | 1/0/0/0 | DIFFERENT |",
        "1 of 4 lines with the same counts and the same failing node IDs"]


def test_run_owner_tests_lines(tmp_path):
    base = ("serving/test_a.py: 21 passed, 1 warning, 13 subtests passed in 3.21s\n"
            "board/test_gpu_job.sh: test_gpu_job.sh: all passed\n"
            "am/test_b.py: 4 failed, 1 warning in 0.50s\n"
            "tokenspeed/test_c.py: no tests collected (pytest exit 5)\n")
    head = base.replace("3.21s", "2.90s").replace("0.50s", "0.61s")
    assert compare(tmp_path, base, head).stdout.splitlines()[-1] == (
        "4 of 4 lines with the same counts and the same failing node IDs")
    head = head.replace("all passed", "FAIL: lease refused").replace("13 subtests", "12 subtests")
    done = compare(tmp_path, base, head)
    assert done.returncode == 1
    assert done.stdout.splitlines() == [
        "| am/test_b.py | 0/4/0/0 | 0/4/0/0 | same |",
        "| board/test_gpu_job.sh | test_gpu_job.sh: all passed | test_gpu_job.sh: FAIL: lease refused | DIFFERENT |",
        "| serving/test_a.py | 21/0/0/0 13 sub-passed | 21/0/0/0 12 sub-passed | DIFFERENT |",
        "| tokenspeed/test_c.py | no tests collected (pytest exit 5) | no tests collected (pytest exit 5) | same |",
        "2 of 4 lines with the same counts and the same failing node IDs"]


def test_usage(tmp_path):
    assert subprocess.run([sys.executable, str(TOOL)], capture_output=True).returncode == 2
