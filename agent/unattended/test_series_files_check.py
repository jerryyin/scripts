#!/usr/bin/env python3
"""Tests for series_files_check.sh (standard library unittest; no GPU, no network). In this directory:

  python3 -m unittest test_series_files_check.py

Each test builds a scratch git repository (no global or system git configuration, a fixed identity): a base, two
series branched from it, and a promoted result, then checks the script's rows, summary and exit status.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECK = HERE / "series_files_check.sh"
BASE_TEXT = "".join(f"line {i}\n" for i in range(1, 21))


class SeriesFilesCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.env = dict(os.environ, HOME=self.tmp.name, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_AUTHOR_NAME="A U Thor", GIT_AUTHOR_EMAIL="author@example.com",
                        GIT_COMMITTER_NAME="C O Mitter", GIT_COMMITTER_EMAIL="committer@example.com",
                        TMPDIR=self.tmp.name)
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            self.env.pop(k, None)
        self.git("init", "-q", "-b", "main", str(self.repo), cwd=self.tmp.name)
        self.write({"shared.txt": BASE_TEXT, "a_only.txt": "a\n", "untouched.txt": "u\n", "gone.txt": "g\n"})
        self.base = self.commit("base")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def git(self, *args: str, cwd=None) -> str:
        return subprocess.run(["git", *args], cwd=cwd or self.repo, env=self.env, check=True, text=True,
                              capture_output=True).stdout.strip()

    def write(self, files: dict) -> None:
        for name, text in files.items():
            if text is None:
                self.git("rm", "-q", name)
            else:
                (self.repo / name).write_text(text)
                self.git("add", name)

    def commit(self, msg: str) -> str:
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def branch(self, start: str, files: dict) -> str:
        self.git("checkout", "-q", "--detach", start)
        self.write(files)
        return self.commit("change")

    def run_check(self, *revs: str):
        r = subprocess.run(["bash", str(CHECK), str(self.repo), *revs], env=self.env, text=True, capture_output=True)
        rows = {}
        for line in r.stdout.splitlines():
            if line.startswith("| `"):
                path, who, verdict = [c.strip() for c in line.strip("|").split("|")]
                rows[path.strip("`")] = (who, verdict)
        return r.returncode, rows, r.stdout.splitlines()[-1] if r.stdout else "", r.stderr

    def series(self):
        s1 = self.branch(self.base, {"shared.txt": BASE_TEXT.replace("line 2\n", "line 2 by s1\n"),
                                     "a_only.txt": "a by s1\n", "new.txt": "new\n", "gone.txt": None})
        s2 = self.branch(self.base, {"shared.txt": BASE_TEXT.replace("line 19\n", "line 19 by s2\n"),
                                     "new.txt": "new\n"})
        return s1, s2

    def test_a_faithful_promotion_passes(self) -> None:
        s1, s2 = self.series()
        merged = BASE_TEXT.replace("line 2\n", "line 2 by s1\n").replace("line 19\n", "line 19 by s2\n")
        final = self.branch(self.base, {"shared.txt": merged, "a_only.txt": "a by s1\n", "new.txt": "new\n",
                                        "gone.txt": None})
        rc, rows, summary, _ = self.run_check(self.base, final, s1, s2)
        self.assertEqual(rc, 0)
        self.assertEqual(rows["shared.txt"], (f"{s1} {s2}", "the clean 3-way merge"))
        self.assertEqual(rows["a_only.txt"], (s1, "its side"))
        self.assertEqual(rows["gone.txt"], (s1, "its side"))
        self.assertEqual(rows["new.txt"], (f"{s1} {s2}", "the same blob"))
        self.assertNotIn("untouched.txt", rows)
        self.assertEqual(summary, "paths 4, its side 2, merged 1, same 1, conflicts 0, differ 0")

    def test_a_lost_hunk_an_extra_file_and_a_wrong_side_fail(self) -> None:
        s1, s2 = self.series()
        only_s1 = BASE_TEXT.replace("line 2\n", "line 2 by s1\n")  # s2's hunk lost
        final = self.branch(self.base, {"shared.txt": only_s1, "a_only.txt": "a edited\n", "new.txt": "new\n",
                                        "gone.txt": None, "extra.txt": "x\n"})
        rc, rows, summary, _ = self.run_check(self.base, final, s1, s2)
        self.assertEqual(rc, 1)
        self.assertEqual(rows["shared.txt"][1], "DIFFERS from the clean merge")
        self.assertEqual(rows["a_only.txt"][1], "DIFFERS from its side")
        self.assertEqual(rows["extra.txt"], ("(none)", "DIFFERS: no side changes it"))
        self.assertEqual(summary, "paths 5, its side 1, merged 0, same 1, conflicts 0, differ 3")

    def test_conflicting_sides_are_reported_not_judged(self) -> None:
        s1 = self.branch(self.base, {"shared.txt": BASE_TEXT.replace("line 5\n", "five by s1\n"),
                                     "gone.txt": "g changed\n"})
        s2 = self.branch(self.base, {"shared.txt": BASE_TEXT.replace("line 5\n", "five by s2\n"), "gone.txt": None})
        final = self.branch(self.base, {"shared.txt": BASE_TEXT.replace("line 5\n", "five by both\n"),
                                        "gone.txt": None})
        rc, rows, summary, _ = self.run_check(self.base, final, s1, s2)
        self.assertEqual(rc, 0)
        self.assertEqual(rows["shared.txt"][1], "conflict (resolved)")
        self.assertEqual(rows["gone.txt"][1], "conflict (resolved)")  # modify/delete
        self.assertEqual(summary, "paths 2, its side 0, merged 0, same 0, conflicts 2, differ 0")

    def test_trees_are_sides_and_usage_errors_exit_2(self) -> None:
        s1, s2 = self.series()
        merged = BASE_TEXT.replace("line 2\n", "line 2 by s1\n").replace("line 19\n", "line 19 by s2\n")
        final = self.branch(self.base, {"shared.txt": merged, "a_only.txt": "a by s1\n", "new.txt": "new\n",
                                        "gone.txt": None})
        tree1 = self.git("rev-parse", f"{s1}^{{tree}}")
        rc, rows, _, _ = self.run_check(self.base, final, tree1, s2)
        self.assertEqual((rc, rows["a_only.txt"]), (0, (tree1, "its side")))
        rc, _, _, err = self.run_check(self.base, final, "0" * 40)
        self.assertEqual(rc, 2)
        self.assertIn("has no commit or tree", err)
        rc, _, _, _ = self.run_check(self.base, final)
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
