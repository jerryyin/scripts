"""Tests for fixture_audit.sh and its hook (fixture-audit/sitecustomize.py) on a synthetic tree: two tiny test
files, one of which opens a fixture, and a fixture no test opens."""

import subprocess
import sys
from pathlib import Path

AUDIT = Path(__file__).resolve().parent / "fixture_audit.sh"

TEST_READS = """
import subprocess, sys
from pathlib import Path
def test_reads_fixture():
    assert (Path(__file__).parent / "fixtures" / "read.txt").read_text() == "r\\n"
def test_child_process_is_audited_too():
    code = "open('fixtures/child.txt').read(); open('not-a-fixture.txt').read()"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, check=True)
def test_bare_name_opened_inside_fixtures():
    subprocess.run([sys.executable, "-c", "open('bare.txt').read()"], cwd=Path(__file__).parent / "fixtures",
                   check=True)
"""
TEST_PLAIN = "def test_ok():\n    pass\n"


def tree(tmp_path: Path) -> Path:
    t = tmp_path / "tree"
    (t / "fixtures").mkdir(parents=True)
    for name, text in [("read.txt", "r\n"), ("child.txt", "c\n"), ("bare.txt", "b\n"), ("unread.txt", "u\n")]:
        (t / "fixtures" / name).write_text(text)
    (t / "not-a-fixture.txt").write_text("n\n")
    (t / "test_reads.py").write_text(TEST_READS)
    (t / "test_plain.py").write_text(TEST_PLAIN)
    return t


def audit(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(AUDIT), *args], capture_output=True, text=True, cwd=tmp_path / "tree")


def test_counts_reads_and_lists_unread(tmp_path):
    t = tree(tmp_path).resolve()
    r = audit(tmp_path, "--unread", "fixtures", "audit.log", "--",
              sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_reads.py", "test_plain.py")
    assert r.returncode == 0, r.stdout + r.stderr
    logged = (t / "audit.log").read_text().splitlines()
    assert sorted({p for p in logged if p.startswith(str(t))}) == [str(t / "fixtures" / "bare.txt"), str(t / "fixtures" / "child.txt"),
                                                                    str(t / "fixtures" / "read.txt")]
    assert str(t / "not-a-fixture.txt") not in logged
    lines = [line for line in r.stderr.splitlines() if line.startswith("fixture-audit:")]
    assert lines[0].startswith("fixture-audit: ") and lines[0].endswith(' files read whose path contains "fixtures"')
    assert lines[1:] == [f"fixture-audit: unread {t / 'fixtures' / 'unread.txt'}",
                         f"fixture-audit: {t / 'fixtures'}: 3 of 4 files read, 1 unread"]


def test_log_starts_empty_and_command_status_is_kept(tmp_path):
    t = tree(tmp_path)
    (t / "audit.log").write_text("/stale/fixtures/x\n")
    code = "import sys\ntry:\n    open('fixtures/missing.txt')\nexcept OSError:\n    sys.exit(3)"
    r = audit(tmp_path, "audit.log", "--", sys.executable, "-c", code)
    assert r.returncode == 3, r.stderr
    # an open that failed is logged, but only files that exist are counted
    assert (t / "audit.log").read_text() == f"{t.resolve() / 'fixtures' / 'missing.txt'}\n"
    assert 'fixture-audit: 0 files read whose path contains "fixtures"' in r.stderr


def test_hook_is_inert_without_the_log_variable(tmp_path):
    t = tree(tmp_path)
    hook_dir = AUDIT.parent / "fixture-audit"
    subprocess.run([sys.executable, "-c", "open('fixtures/read.txt').read()"], cwd=t, check=True,
                   env={"PYTHONPATH": str(hook_dir), "PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    assert sorted(p.name for p in t.iterdir()) == ["fixtures", "not-a-fixture.txt", "test_plain.py", "test_reads.py"]


def test_usage(tmp_path):
    tree(tmp_path)
    r = audit(tmp_path, "audit.log", "true")
    assert r.returncode == 2 and "fixture_audit.sh [--unread DIR]... LOG -- COMMAND" in r.stderr
