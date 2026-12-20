"""Tests of record_tool_runs.py: a stand-in tree (a git repository with one tool and one unittest file) recorded twice
gives identical calls with its paths and setUp's commit masked; a changed output is named as differing."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "record_tool_runs.py"
TEST = '''import os, subprocess, tempfile, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent
class T(unittest.TestCase):
    def setUp(self):
        self.commit = "0123456789abcdef0123456789abcdef01234567"
        self.tmp = tempfile.mkdtemp()
    def test_calls(self):
        subprocess.run(["bash", str(HERE / "tool.sh"), self.tmp, self.commit, "--dry-run"], capture_output=True, text=True)
        subprocess.run(["bash", str(HERE / "tool.sh"), self.tmp], capture_output=True, text=True)
        subprocess.run(["true"], capture_output=True)
'''


def tree(root: Path, out: str) -> Path:
    d = root / "repo" / "tools"
    d.mkdir(parents=True)
    (d / "tool.sh").write_text(f'echo "{out} $*"\n')
    (d / "test_x.py").write_text(TEST)
    subprocess.run(["git", "init", "-q", str(root / "repo")], check=True)
    return d


class RecordToolRunsTest(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def test_a_process_groups_id_is_masked_in_argv_and_output(self):
        """PID_RULE (r5-ct-gate16, r5-ct-trace): prio-watch.sh takes its group as a positional word and prints
        'pgid N'; two recordings of one tree compared 'differ' on every such call."""
        test = '''import subprocess, unittest
from pathlib import Path
HERE = Path(__file__).resolve().parent
class T(unittest.TestCase):
    def test_group(self):
        g = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            subprocess.run(["bash", str(HERE / "tool.sh"), "--core", "126", str(g.pid)], capture_output=True, text=True)
        finally:
            g.kill(); g.wait()
'''
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            recs = []
            for side in ("a", "b"):
                d = t / side / "repo" / "tools"
                d.mkdir(parents=True)
                (d / "tool.sh").write_text('echo "watch pgid ${@: -1}: low on $2"\n')
                (d / "test_g.py").write_text(test)
                subprocess.run(["git", "init", "-q", str(t / side / "repo")], check=True)
                done = self.run_tool("record", "--tool", "tool.sh", str(d), str(t / f"{side}.jsonl"))
                self.assertEqual(done.returncode, 0, done.stderr)
                recs.append(json.loads((t / f"{side}.jsonl").read_text()))
            self.assertEqual(recs[0]["argv"][-3:], ["--core", "126", "<PID>"])
            self.assertEqual(recs[0]["stdout"], "watch pgid <PID>: low on 126\n")
            done = self.run_tool("compare", str(t / "a.jsonl"), str(t / "b.jsonl"))
            self.assertIn("identical=1\tdiffer=0", done.stdout)

    def test_record_and_compare(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            recs = []
            for side, out in (("a", "same"), ("b", "same"), ("c", "other")):
                d = tree(t / side, out)
                done = self.run_tool("record", "--tool", "tool.sh", str(d), str(t / f"{side}.jsonl"))
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("tests=1 failures=0 errors=0 skipped=0 calls=2 dry=1", done.stdout)
                recs.append([json.loads(x) for x in (t / f"{side}.jsonl").read_text().splitlines()])
            first = recs[0][0]
            self.assertEqual((first["tool"], first["dry"], first["index"]), ("tool.sh", True, 0))
            self.assertEqual(first["stdout"], "same <TMP> <GIT> --dry-run\n")
            self.assertEqual(first["argv"][1], "<HERE>/tool.sh")
            same = self.run_tool("compare", str(t / "a.jsonl"), str(t / "b.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=1\tdiffer=0", same)
            self.assertIn("tool.sh\trun\tidentical=1\tdiffer=0", same)
            other = self.run_tool("compare", str(t / "a.jsonl"), str(t / "c.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tdiffer=1", other)
            self.assertIn("test_x.T.test_calls #0", other)
            # head prints a line more: added with --added-only naming it; a changed line still differs
            for side, out in (("d", "extra\nsame"), ("e", "extra\nother")):
                d = tree(t / side, out)
                done = self.run_tool("record", "--tool", "tool.sh", str(d), str(t / f"{side}.jsonl"))
                self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("tool.sh\tdry-run\tidentical=0\tdiffer=1", self.run_tool("compare", str(t / "a.jsonl"),
                                                                                str(t / "d.jsonl")).stdout)
            added = self.run_tool("compare", "--added-only", "^extra", str(t / "a.jsonl"), str(t / "d.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tadded=1\tdiffer=0", added)
            self.assertIn("  added test_x.T.test_calls #0", added)
            other = self.run_tool("compare", "--added-only", "^extra", str(t / "a.jsonl"), str(t / "e.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tadded=0\tdiffer=1", other)
            # MASK_RULE: "same" and "other" masked alike are masked=; with --added-only too, the masked "extra" line
            # of e is added; a mask that leaves a difference still differs; no --mask, no masked= column
            masked = self.run_tool("compare", "--mask", "same|other", str(t / "a.jsonl"), str(t / "c.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tmasked=1\tdiffer=0", masked)
            self.assertIn("tool.sh\trun\tidentical=0\tmasked=1\tdiffer=0", masked)
            self.assertIn("  masked test_x.T.test_calls #0", masked)
            both = self.run_tool("compare", "--mask", "same|other", "--added-only", "^extra", str(t / "a.jsonl"),
                                 str(t / "e.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tmasked=0\tadded=1\tdiffer=0", both)
            partial = self.run_tool("compare", "--mask", "other", str(t / "a.jsonl"), str(t / "c.jsonl")).stdout
            self.assertIn("tool.sh\tdry-run\tidentical=0\tmasked=0\tdiffer=1", partial)
            self.assertNotIn("masked=", other)


if __name__ == "__main__":
    unittest.main()
