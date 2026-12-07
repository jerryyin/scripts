#!/usr/bin/env python3
"""Tests for fold_fixups.py (standard library unittest; no GPU, no network). In this directory:

  python3 -m unittest test_fold_fixups.py

Each test builds a scratch git repository in a temporary directory (no global or system git configuration, a fixed
identity): a base commit, then campaign commits with Campaign-Request trailers and fixup! commits of them, and runs
the tool's fold (git rebase -i --autosquash with seq-editor and carry-trailers) and check modes on it.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "fold_fixups.py"


class FoldFixupsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.env = dict(os.environ, HOME=self.tmp.name, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_AUTHOR_NAME="A U Thor", GIT_AUTHOR_EMAIL="author@example.com",
                        GIT_COMMITTER_NAME="C O Mitter", GIT_COMMITTER_EMAIL="committer@example.com")
        self.env.pop("GIT_DIR", None)
        self.git("init", "-q", "-b", "main", str(self.repo), cwd=self.tmp.name)
        self.t = 1_800_000_000

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def git(self, *a, cwd=None, inp=None, check=True):
        return subprocess.run(["git", *a], cwd=cwd or self.repo, env=self.env, input=inp, text=True,
                              capture_output=True, check=check).stdout

    def commit(self, path, text, message):
        """Append text to path and commit with message; distinct author dates."""
        f = self.repo / path
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as fh:
            fh.write(text)
        self.git("add", path)
        self.t += 60
        self.env["GIT_AUTHOR_DATE"] = self.env["GIT_COMMITTER_DATE"] = f"{self.t} +0000"
        self.git("commit", "-q", "-F", "-", inp=message)
        return self.git("rev-parse", "HEAD").strip()

    def tool(self, *a):
        return subprocess.run([sys.executable, str(TOOL), *a], cwd=self.repo, env=self.env, text=True,
                              capture_output=True)

    def build(self):
        base = self.commit("README", "base\n", "base\n")
        a = self.commit("a.txt", "a1\n", "tool a: first\n\nBody of a.\n\nCampaign-Request: r1-a\n")
        b = self.commit("b.txt", "b1\n", "tool b: second\n\nCampaign-Request: r1-b\n")
        fa = self.commit("a.txt", "a2\n", "fixup! tool a: first\n\nCampaign-Request: r2-fix\n"
                                          "(cherry picked from commit 0123456789abcdef0123456789abcdef01234567)\n")
        ffa = self.commit("a.txt", "a3\n", "fixup! fixup! tool a: first\n\nCampaign-Request: r3-fix\n")
        c = self.commit("c.txt", "c1\n", "tool c: third\n\nCampaign-Request: r2-c\n")
        return base, a, b, fa, ffa, c

    def test_fold_folds_fixups_carries_trailers_and_proves_the_trees(self) -> None:
        base, a, b, fa, ffa, old = self.build()
        r = self.tool("fold", str(self.repo), base)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("check: PASS", r.stdout)
        self.assertIn("old 5 (2 fixup!), new 3", r.stdout)
        self.assertIn("author name, e-mail, raw date kept: 3 of 3", r.stdout)
        subjects = self.git("log", "--reverse", "--format=%s", f"{base}..HEAD").splitlines()
        self.assertEqual(subjects, ["tool a: first", "tool b: second", "tool c: third"])
        self.assertEqual(self.git("rev-parse", "HEAD^{tree}"), self.git("rev-parse", f"{old}^{{tree}}"))
        msg_a = self.git("log", "-1", "--format=%B", "HEAD~2")
        self.assertEqual(msg_a.rstrip("\n").splitlines(), [
            "tool a: first", "", "Body of a.", "", "Campaign-Request: r1-a", "Campaign-Request: r2-fix",
            "(cherry picked from commit 0123456789abcdef0123456789abcdef01234567)", "Campaign-Request: r3-fix"])
        self.assertEqual(self.git("show", "HEAD~2:a.txt"), "a1\na2\na3\n")
        # the later commits' messages are unchanged; the map names the folded fixups
        self.assertEqual(self.git("log", "-1", "--format=%B", "HEAD~1"), self.git("log", "-1", "--format=%B", b))
        self.assertIn(f"`{fa}`, `{ffa}`", r.stdout)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_check_cancels_a_line_one_fixup_adds_and_a_later_one_changes(self) -> None:
        base = self.commit("README", "base\n", "base\n")
        self.commit("a.txt", "a1\n", "tool a: first\n\nCampaign-Request: r1-a\n")
        self.commit("b.txt", "b1\n", "tool b: second\n\nCampaign-Request: r1-b\n")
        self.commit("a.txt", "x\n", "fixup! tool a: first\n\nCampaign-Request: r2-fix\n")
        (self.repo / "a.txt").write_text("a1\ny\n")  # the second fixup rewrites the line the first added
        self.commit("a.txt", "", "fixup! tool a: first\n\nCampaign-Request: r3-fix\n")
        r = self.tool("fold", str(self.repo), base)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("check: PASS", r.stdout)
        self.assertEqual(self.git("show", "HEAD~1:a.txt"), "a1\ny\n")
        self.assertIn("equal to moved fixups", r.stdout)

    def keep_author(self, sha):
        """Give HEAD sha's author date, as a fold keeps it."""
        self.git("commit", "-q", "--amend", "--no-edit", "--date", self.git("log", "-1", "--format=@%at +0000", sha).strip())

    def bad_fold(self, a_text, b_text_a):
        """OLD: tool a, tool b, a fixup of a adding x and w, a later fixup rewriting x to y (net +y +w). NEW, built by
        hand on the base with the fold's messages: tool a with a.txt a_text, tool b with a.txt b_text_a, so the final
        trees are equal and only the commit holding a fixup's line is wrong."""
        base = self.commit("README", "base\n", "base\n")
        a = self.commit("a.txt", "a1\n", "tool a: first\n\nCampaign-Request: r1-a\n")
        b = self.commit("b.txt", "b1\n", "tool b: second\n\nCampaign-Request: r1-b\n")
        self.commit("a.txt", "x\nw\n", "fixup! tool a: first\n\nCampaign-Request: r2-fix\n")
        (self.repo / "a.txt").write_text("a1\ny\nw\n")
        old = self.commit("a.txt", "", "fixup! tool a: first\n\nCampaign-Request: r3-fix\n")
        self.git("checkout", "-q", "-b", "bad", base)
        (self.repo / "a.txt").write_text(a_text)
        self.commit("a.txt", "", "tool a: first\n\nCampaign-Request: r1-a\nCampaign-Request: r2-fix\n"
                                 "Campaign-Request: r3-fix\n")
        self.keep_author(a)
        (self.repo / "a.txt").write_text(b_text_a)
        self.git("add", "a.txt")
        self.commit("b.txt", "b1\n", "tool b: second\n\nCampaign-Request: r1-b\n")
        self.keep_author(b)
        self.assertEqual(self.git("rev-parse", "HEAD^{tree}"), self.git("rev-parse", f"{old}^{{tree}}"))
        return base, old

    def test_check_fails_a_fold_that_loses_or_adds_a_real_line(self) -> None:
        # the net comparison cancels only a line the fixups themselves add and remove: a real line lost from, added
        # to, or every fixup line left out of the folded commit (put in the next commit instead) still fails
        for a_text, what in (("a1\nw\n", "loses y"), ("a1\ny\nw\nz\n", "adds z"), ("a1\n", "leaves out both")):
            with self.subTest(what):
                self.tearDown(); self.setUp()
                base, old = self.bad_fold(a_text, "a1\ny\nw\n")
                r = self.tool("check", str(self.repo), base, old, "HEAD")
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("by other than the moved fixups' net lines", r.stdout)
                self.assertIn("NOT moved fixups", r.stdout)
                self.assertIn("tree old", r.stdout)
        # the same hand-built fold with the right lines in tool a passes
        self.tearDown(); self.setUp()
        base, old = self.bad_fold("a1\ny\nw\n", "a1\ny\nw\n")
        r = self.tool("check", str(self.repo), base, old, "HEAD")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("check: PASS", r.stdout)

    def test_heads_maps_a_fixup_head_to_its_position(self) -> None:
        base, a, b, fa, ffa, old = self.build()
        self.assertEqual(self.tool("fold", str(self.repo), base).returncode, 0)
        r = self.tool("heads", str(self.repo), base, old, "HEAD")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # fa sits after b, so b's new commit holds the later fixup ffa too: same position, a.txt differs by ffa
        newb = self.git("rev-parse", "HEAD~1").strip()
        self.assertIn(f"| `{fa}` | `{newb}` | differs | `a.txt` | exactly the moved fixups `{ffa}` |", r.stdout)
        self.assertIn(f"| `{ffa}` | `{newb}` | equal |", r.stdout)
        self.assertIn(f"| `{old}` | `{self.git('rev-parse', 'HEAD').strip()}` | equal |", r.stdout)
        self.assertEqual(self.tool("heads", str(self.repo), base, old, "HEAD", base).returncode, 1)

    def test_check_fails_an_unfolded_branch_and_a_changed_tree(self) -> None:
        base, *_rest, old = self.build()
        r = self.tool("check", str(self.repo), base, old, old)
        self.assertEqual(r.returncode, 1)
        self.assertIn("fixup! left", r.stdout)
        self.assertIn("3 non-fixup old commits, 5 new commits", r.stdout)
        self.assertEqual(self.tool("fold", str(self.repo), base).returncode, 0)
        folded = self.git("rev-parse", "HEAD").strip()
        self.commit("c.txt", "c2\n", "tool d: extra\n\nCampaign-Request: r9-d\n")
        r = self.tool("check", str(self.repo), base, old, "HEAD")
        self.assertEqual(r.returncode, 1)
        self.assertIn("tree of NEW", r.stdout)
        self.git("reset", "-q", "--hard", folded)
        self.assertEqual(self.tool("check", str(self.repo), base, old, "HEAD").returncode, 0)

    def test_check_fails_a_commit_without_campaign_request(self) -> None:
        base = self.commit("README", "base\n", "base\n")
        old = self.commit("a.txt", "a1\n", "tool a: no trailer\n")
        r = self.tool("check", str(self.repo), base, old, old)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no Campaign-Request trailer", r.stdout)

    def test_fold_refuses_a_dirty_worktree(self) -> None:
        base, *_ = self.build()
        head = self.git("rev-parse", "HEAD").strip()
        (self.repo / "a.txt").write_text("dirty\n")
        r = self.tool("fold", str(self.repo), base)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("uncommitted changes", r.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), head)

    def test_carry_trailers_starts_a_block_when_the_message_has_none(self) -> None:
        self.commit("README", "base\n", "base\n")
        src = self.commit("a.txt", "a1\n", "fixup! base\n\nCampaign-Request: r1-x\n")
        self.commit("b.txt", "b1\n", "plain subject\n\nplain body line\n")
        r = self.tool("carry-trailers", src)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(self.git("log", "-1", "--format=%B").rstrip("\n").splitlines(),
                         ["plain subject", "", "plain body line", "", "Campaign-Request: r1-x"])
        self.assertIn("Campaign-Request: r1-x", self.git("log", "-1", "--format=%(trailers)"))

    def test_usage(self) -> None:
        r = self.tool("nonsense")
        self.assertEqual(r.returncode, 1)
        self.assertIn("seq-editor", r.stderr)


if __name__ == "__main__":
    unittest.main()
