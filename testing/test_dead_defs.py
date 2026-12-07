"""dead_defs.py lists module-level names no code of the files or their tests names."""
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "dead_defs.py"


def test_lists_only_unnamed_definitions(tmp_path):
    (tmp_path / "tool.py").write_text(
        "LIMIT = 3\nUNUSED = 4\n\ndef used():\n    return LIMIT\n\ndef helper():\n    pass\n\n"
        "def main():\n    used()\n\nclass Old:\n    pass\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_tool.py").write_text("import tool\n\ndef test_helper():\n    tool.helper()\n")
    done = subprocess.run([sys.executable, str(TOOL), str(tmp_path / "tool.py"), "--tests", str(tests)],
                          capture_output=True, text=True, check=True)
    assert [line.split(": ", 1)[1] for line in done.stdout.splitlines()] == [
        "UNUSED (line 2) named by no code", "Old (line 13) named by no code"]
