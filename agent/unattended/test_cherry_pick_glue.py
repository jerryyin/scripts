#!/usr/bin/env python3
"""Tests for cherry_pick_list.sh (its --trial, --trial-chain and --keep-paths modes), cherry_pick_continue.sh and resolve_conflicts.py (standard library unittest; no
GPU, no network). In this directory:

  python3 -m unittest test_cherry_pick_glue.py

Each test builds a scratch git repository in a temporary directory (no global or system git configuration, a fixed
identity): a base on main, an upstream branch whose commits are listed with `git cherry -v`, and runs the scripts
on main as a campaign worker would.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PICK = HERE / "cherry_pick_list.sh"
CONT = HERE / "cherry_pick_continue.sh"
RESOLVE = HERE / "resolve_conflicts.py"
REQ = "r9-test"


class GitRepo(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        self.env = dict(os.environ, HOME=self.tmp.name, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_AUTHOR_NAME="A U Thor", GIT_AUTHOR_EMAIL="author@example.com",
                        GIT_COMMITTER_NAME="C O Mitter", GIT_COMMITTER_EMAIL="committer@example.com",
                        CAMPAIGN_REQUEST=REQ, PYTHONDONTWRITEBYTECODE="1")
        for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            self.env.pop(k, None)
        self.git("init", "-q", "-b", "main", str(self.repo), cwd=self.tmp.name)
        self.t = 1_800_000_000

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def git(self, *a, cwd=None, inp=None, check=True):
        return subprocess.run(["git", *a], cwd=cwd or self.repo, env=self.env, input=inp, text=True,
                              capture_output=True, check=check).stdout

    def commit(self, path, text, message):
        """Write text to path and commit with message; distinct dates."""
        f = self.repo / path
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
        self.git("add", path)
        self.t += 60
        self.env["GIT_AUTHOR_DATE"] = self.env["GIT_COMMITTER_DATE"] = f"{self.t} +0000"
        self.git("commit", "-q", "-F", "-", inp=message)
        return self.git("rev-parse", "HEAD").strip()

    def run_tool(self, *a, env=None):
        cmd = [sys.executable, str(a[0]), *a[1:]] if str(a[0]).endswith(".py") else ["bash", str(a[0]), *a[1:]]
        return subprocess.run(cmd, cwd=self.repo, env=env or self.env, text=True, capture_output=True)

    def write_list(self, upstream):
        lst = Path(self.tmp.name) / "cherry.txt"
        lst.write_text(self.git("cherry", "-v", "main", upstream))
        return lst

    def patch_id(self, rev):
        return self.git("patch-id", "--stable", inp=self.git("show", rev)).split()[0]

    def message(self, rev="HEAD"):
        return self.git("log", "-1", "--format=%B", rev)


class CherryPickListTest(GitRepo):
    def build(self):
        """main: base, then a copy of upstream's u2 (so git cherry marks u2 "-"). up: u1, u2, u3 on base."""
        self.commit("a.txt", "a\n", "base\n")
        self.git("checkout", "-q", "-b", "up")
        u1 = self.commit("b.txt", "b1\n", "up: one\n\nBody one.\n")
        u2 = self.commit("c.txt", "c1\n", "up: two\n")
        u3 = self.commit("d.txt", "d1\n", "up: three\n")
        self.git("checkout", "-q", "main")
        self.git("cherry-pick", u2)
        return u1, u2, u3

    def test_picks_only_plus_lines_with_x_line_and_trailer(self) -> None:
        u1, u2, u3 = self.build()
        lst = self.write_list("up")
        self.assertEqual([l.split()[:2] for l in lst.read_text().splitlines()], [["+", u1], ["-", u2], ["+", u3]])
        before = self.git("rev-parse", "HEAD").strip()
        r = self.run_tool(PICK, lst, "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"skip {u2} (already in base by patch)", r.stdout)
        self.assertIn(f"1 ok {u1} -> ", r.stdout)
        self.assertIn(f"3 ok {u3} -> ", r.stdout)
        self.assertEqual(r.stdout.splitlines()[-1], "done")
        picked = self.git("rev-list", "--reverse", f"{before}..HEAD").split()
        self.assertEqual(len(picked), 2)
        for new, old in zip(picked, (u1, u3)):
            msg = self.message(new)
            self.assertEqual(self.git("log", "-1", "--format=%s", new), self.git("log", "-1", "--format=%s", old))
            self.assertIn(f"(cherry picked from commit {old})", msg)
            self.assertEqual(msg.rstrip("\n").splitlines()[-1], f"Campaign-Request: {REQ}")
            self.assertEqual(self.patch_id(new), self.patch_id(old))
        self.assertIn("Body one.", self.message(picked[0]))
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_start_index_skips_earlier_lines(self) -> None:
        u1, u2, u3 = self.build()
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        r = self.run_tool(PICK, lst, "2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn(u1, r.stdout)
        self.assertEqual(self.git("rev-list", f"{before}..HEAD").split(), [self.git("rev-parse", "HEAD").strip()])
        self.assertIn(f"(cherry picked from commit {u3})", self.message())

    def test_conflict_stops_with_exit_1_naming_the_commit(self) -> None:
        self.commit("a.txt", "a\n", "base\n")
        self.git("checkout", "-q", "-b", "up")
        u1 = self.commit("a.txt", "a upstream\n", "up: change a\n")
        u2 = self.commit("e.txt", "e\n", "up: after\n")
        self.git("checkout", "-q", "main")
        self.commit("a.txt", "a campaign\n", "main: change a\n")
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        r = self.run_tool(PICK, lst)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn(f"1 CONFLICT {u1} up: change a", r.stdout)
        self.assertIn("UU a.txt", r.stdout)
        self.assertNotIn(u2, r.stdout)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), before)
        self.assertEqual(self.git("rev-parse", "CHERRY_PICK_HEAD").strip(), u1)

    def test_trial_tries_each_plus_line_alone_and_keeps_nothing(self) -> None:
        """--trial: each "+" line alone on the starting commit, clean or conflict with its blocks and lines inside
        the markers, the tree reset after each; CAMPAIGN_REQUEST is not needed."""
        self.commit("a.txt", "a\nb\nc\n", "base\n")
        self.git("checkout", "-q", "-b", "up")
        u1 = self.commit("a.txt", "a upstream\nb\nc\n", "up: change a\n")
        u2 = self.commit("e.txt", "e\n", "up: add e\n")
        u3 = self.commit("a.txt", "a upstream\nb\nc upstream\n", "up: change c\n")
        self.git("checkout", "-q", "main")
        self.commit("a.txt", "a campaign\nb\nc\n", "main: change a\n")
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        env = dict(self.env)
        env.pop("CAMPAIGN_REQUEST")
        r = self.run_tool(PICK, "--trial", lst, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        # one line of each side inside the block; the "=======" separator is not counted
        self.assertEqual(out[0], f"1 conflict {u1} regions=1 lines=2 1 files +1 -1 up: change a")
        self.assertEqual(out[1], "  unmerged: a.txt")
        self.assertEqual(out[2], f"2 clean {u2} 1 files +1 -0 up: add e")
        # u3 alone merges three-way: its hunk's context ("b") is unchanged on main
        self.assertEqual(out[3], f"3 clean {u3} 1 files +1 -1 up: change c")
        self.assertEqual(out[-1], "done")
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), before)
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertNotIn("CHERRY_PICK_HEAD", os.listdir(self.repo / ".git"))

    def test_trial_counts_diff3_blocks_without_the_base_and_names_a_failed_pick(self) -> None:
        """--trial under merge.conflictStyle diff3 counts each side's lines, not the base section's; a pick that fails
        without a conflict (here a commit already in the base: an empty pick) is "failed" with git's message."""
        self.commit("a.txt", "a\nb\nc\n", "base\n")
        inb = self.commit("b.txt", "b\n", "add b\n")
        self.git("checkout", "-q", "-b", "up")
        u1 = self.commit("a.txt", "a upstream\nb\nc\n", "up: change a\n")
        self.git("checkout", "-q", "main")
        self.commit("a.txt", "a campaign\nb\nc\n", "main: change a\n")
        self.git("config", "merge.conflictStyle", "diff3")
        lst = Path(self.tmp.name) / "trial.txt"
        lst.write_text(f"+ {u1} up: change a\n+ {inb} add b\n")
        r = self.run_tool(PICK, "--trial", str(lst))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        self.assertEqual(out[0], f"1 conflict {u1} regions=1 lines=2 1 files +1 -1 up: change a")
        self.assertEqual(out[2], f"2 failed {inb} 1 files +1 -0 add b")
        self.assertTrue(out[3].startswith("  git: "), out[3])
        self.assertEqual(out[-1], "done")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def trial_chain_repo(self):
        """main: base (the campaign base), then a change to a.txt. up on base: u1 changes a.txt (meets main's change),
        u2 adds e.txt, u3 changes e.txt (needs u2), u4 changes a.txt again (needs u1)."""
        cbase = self.commit("a.txt", "a\nb\nc\n", "base\n")
        self.git("checkout", "-q", "-b", "up")
        u1 = self.commit("a.txt", "a upstream\nb\nc\n", "up: change a\n")
        u2 = self.commit("e.txt", "e\n", "up: add e\n")
        u3 = self.commit("e.txt", "e2\n", "up: change e\n")
        u4 = self.commit("a.txt", "a upstream 2\nb\nc\n", "up: change a again\n")
        self.git("checkout", "-q", "main")
        self.commit("a.txt", "a campaign\nb\nc\n", "main: change a\n")
        return cbase, u1, u2, u3, u4

    def test_trial_chain_marks_base_conflicts_takes_theirs_and_keeps_nothing(self) -> None:
        """--trial-chain: picks stay for the next; a conflict is counted, its paths marked M: (changed on the base
        since CAMPAIGN_BASE), taken as theirs, and the chain goes on; the final tree is the list with every conflict
        taken as theirs; the tree is reset to the base."""
        cbase, u1, u2, u3, u4 = self.trial_chain_repo()
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        env = dict(self.env)
        env.pop("CAMPAIGN_REQUEST")
        r = self.run_tool(PICK, "--trial-chain", lst, cbase, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        self.assertEqual(out[0], f"1 conflict {u1} regions=1 lines=2 1 files +1 -1 up: change a")
        self.assertEqual(out[1], "  unmerged: M:a.txt")
        self.assertEqual(out[2], "  taken: theirs")
        self.assertEqual(out[3], f"2 clean {u2} 1 files +1 -0 up: add e")
        self.assertEqual(out[4], f"3 clean {u3} 1 files +1 -1 up: change e")
        # u4 applies on u1's side of the conflict
        self.assertEqual(out[5], f"4 clean {u4} 1 files +1 -1 up: change a again")
        self.assertEqual(out[6], f"tree {self.git('rev-parse', 'up^{tree}').strip()}")
        self.assertEqual(out[-1], "done")
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), before)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_trial_chain_marks_a_conflict_from_a_missing_commit(self) -> None:
        """Without u2 in the list, u3's change to e.txt meets no file (modify/delete): "-:" (not changed on the base
        since CAMPAIGN_BASE), taken as theirs; without CAMPAIGN_BASE the path is bare."""
        cbase, u1, u2, u3, u4 = self.trial_chain_repo()
        lst = Path(self.tmp.name) / "chain.txt"
        lst.write_text(f"+ {u3} up: change e\n")
        r = self.run_tool(PICK, "--trial-chain", str(lst), cbase)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout.splitlines()
        self.assertEqual(out[0], f"1 conflict {u3} regions=0 lines=0 1 files +1 -1 up: change e")
        self.assertEqual(out[1], "  unmerged: -:e.txt")
        self.assertEqual(out[2], "  taken: theirs")
        r = self.run_tool(PICK, "--trial-chain", str(lst))
        self.assertEqual(r.stdout.splitlines()[1], "  unmerged: e.txt")
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_trial_chain_refuses_a_dirty_tree(self) -> None:
        self.build()
        lst = self.write_list("up")
        (self.repo / "a.txt").write_text("dirty\n")
        r = self.run_tool(PICK, "--trial-chain", lst)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not clean", r.stderr)

    def test_trial_refuses_a_dirty_tree(self) -> None:
        self.build()
        lst = self.write_list("up")
        (self.repo / "a.txt").write_text("dirty\n")
        r = self.run_tool(PICK, "--trial", lst)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("not clean", r.stderr)

    def test_refuses_without_campaign_request(self) -> None:
        self.build()
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        for value in (None, ""):
            env = dict(self.env)
            if value is None:
                env.pop("CAMPAIGN_REQUEST")
            else:
                env["CAMPAIGN_REQUEST"] = value
            r = self.run_tool(PICK, lst, env=env)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("CAMPAIGN_REQUEST", r.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), before)


class CherryPickKeepPathsTest(GitRepo):
    def test_keep_paths_picks_kept_commits_and_splits_mixed_ones(self) -> None:
        """--keep-paths: a commit inside the paths is picked with -x (author kept); a mixed one becomes its hunks
        under the paths alone, cited, by the configured identity; one with nothing under them is "none"."""
        self.commit("bench/a.txt", "a\n", "base\n")
        self.commit("kernel/k.txt", "k\n", "base kernel\n")
        self.git("checkout", "-q", "-b", "up")
        self.env["GIT_AUTHOR_NAME"] = "Port Author"
        inside = self.commit("bench/b.txt", "b\n", "bench: b\n")
        f = self.repo / "kernel" / "k.txt"
        f.write_text("k2\n")
        self.git("add", "kernel/k.txt")
        mixed = self.commit("bench/a.txt", "a2\n", "mixed: kernel and bench\n")
        outside = self.commit("kernel/k.txt", "k3\n", "kernel only\n")
        self.env["GIT_AUTHOR_NAME"] = "A U Thor"
        self.git("checkout", "-q", "main")
        lst = self.write_list("up")
        before = self.git("rev-parse", "HEAD").strip()
        env = dict(self.env, SPLIT_LABEL="benchmark")
        r = self.run_tool(PICK, "--keep-paths", "bench", lst, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"1 ok {inside} -> ", r.stdout)
        self.assertIn(f"2 split {mixed} -> ", r.stdout)
        self.assertIn(f"3 none {outside} ", r.stdout)
        new = self.git("rev-list", "--reverse", f"{before}..HEAD").split()
        self.assertEqual(len(new), 2)
        self.assertEqual(self.git("log", "-1", "--format=%an", new[0]).strip(), "Port Author")
        self.assertIn(f"(cherry picked from commit {inside})", self.message(new[0]))
        split = self.message(new[1])
        self.assertEqual(self.git("log", "-1", "--format=%an", new[1]).strip(), "A U Thor")
        self.assertTrue(split.startswith("mixed: kernel and bench [benchmark hunks]\n"), split)
        self.assertIn(mixed, split)
        self.assertIn("- kernel/k.txt", split)
        self.assertEqual(split.rstrip("\n").splitlines()[-1], f"Campaign-Request: {REQ}")
        self.assertEqual((self.repo / "bench" / "a.txt").read_text(), "a2\n")
        self.assertEqual((self.repo / "kernel" / "k.txt").read_text(), "k\n")
        self.assertEqual(self.git("status", "--porcelain"), "")
        r = self.run_tool(PICK, "--keep-paths", "", lst)
        self.assertEqual(r.returncode, 2)


class CherryPickContinueTest(GitRepo):
    def conflicted(self):
        """main and up both change a.txt's second line; pick up's commit; returns its SHA (the pick stopped)."""
        self.commit("a.txt", "one\ntwo\nthree\n", "base\n")
        self.git("checkout", "-q", "-b", "up")
        u = self.commit("a.txt", "one\ntwo upstream\nthree\n", "up: change two\n\nWhy upstream changed it.\n")
        self.git("checkout", "-q", "main")
        self.commit("a.txt", "one\ntwo campaign\nthree\n", "main: change two\n")
        r = self.run_tool(PICK, self.write_list("up"))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        return u

    def test_writes_note_x_line_and_trailer(self) -> None:
        u = self.conflicted()
        before = self.git("rev-parse", "HEAD").strip()
        r = self.run_tool(RESOLVE, self.repo / "a.txt", "ot")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.repo / "a.txt").read_text(), "one\ntwo campaign\ntwo upstream\nthree\n")
        r = self.run_tool(CONT, u, "kept both lines")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.git("rev-parse", "HEAD~1").strip(), before)
        self.assertEqual(self.message().rstrip("\n").splitlines(), [
            "up: change two", "", "Why upstream changed it.", "",
            f"Adapted to the campaign branch ({REQ}): kept both lines", "",
            f"(cherry picked from commit {u})", f"Campaign-Request: {REQ}"])
        self.assertEqual(self.git("show", "HEAD:a.txt"), "one\ntwo campaign\ntwo upstream\nthree\n")
        self.assertIn("up: change two", r.stdout)
        self.assertEqual(self.git("status", "--porcelain"), "")

    def test_exit_3_on_an_empty_resolution(self) -> None:
        u = self.conflicted()
        before = self.git("rev-parse", "HEAD").strip()
        r = self.run_tool(RESOLVE, self.repo / "a.txt", "o")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        r = self.run_tool(CONT, u, "nothing left")
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertIn("empty after resolution", r.stdout)
        self.assertEqual(self.git("rev-parse", "HEAD").strip(), before)
        self.assertEqual(self.git("rev-parse", "CHERRY_PICK_HEAD").strip(), u)

    def test_refuses_without_campaign_request(self) -> None:
        u = self.conflicted()
        self.run_tool(RESOLVE, self.repo / "a.txt", "t")
        env = dict(self.env)
        env.pop("CAMPAIGN_REQUEST")
        r = self.run_tool(CONT, u, "note", env=env)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("CAMPAIGN_REQUEST", r.stderr)
        self.assertEqual(self.git("rev-parse", "CHERRY_PICK_HEAD").strip(), u)


TWO_BLOCKS = ("head\n<<<<<<< HEAD\nours 1\n=======\ntheirs 1\n>>>>>>> 1234567 (pick)\nmiddle\n"
              "<<<<<<< HEAD\nours 2a\nours 2b\n=======\ntheirs 2\n>>>>>>> 1234567 (pick)\ntail\n")
TWO_BLOCKS_DIFF3 = ("head\n<<<<<<< HEAD\nours 1\n||||||| parent of 1234567 (pick)\nbase 1\n=======\ntheirs 1\n"
                    ">>>>>>> 1234567 (pick)\nmiddle\n<<<<<<< HEAD\nours 2a\nours 2b\n||||||| parent of 1234567 (pick)\n"
                    "base 2\n=======\ntheirs 2\n>>>>>>> 1234567 (pick)\ntail\n")


class ResolveConflictsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "f.txt"
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def resolve(self, text, *choices):
        self.path.write_text(text)
        return subprocess.run([sys.executable, str(RESOLVE), str(self.path), *choices], text=True,
                              capture_output=True, env=self.env)

    def test_each_choice_with_and_without_diff3_base(self) -> None:
        block1 = {"o": ["ours 1"], "t": ["theirs 1"], "ot": ["ours 1", "theirs 1"], "to": ["theirs 1", "ours 1"]}
        block2 = {"o": ["ours 2a", "ours 2b"], "t": ["theirs 2"], "ot": ["ours 2a", "ours 2b", "theirs 2"],
                  "to": ["theirs 2", "ours 2a", "ours 2b"]}
        for text in (TWO_BLOCKS, TWO_BLOCKS_DIFF3):
            for c1, c2 in (("o", "t"), ("t", "o"), ("ot", "to"), ("to", "ot")):
                with self.subTest(diff3="|||||||" in text, choices=(c1, c2)):
                    r = self.resolve(text, c1, c2)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    want = "\n".join(["head", *block1[c1], "middle", *block2[c2], "tail", ""])
                    self.assertEqual(self.path.read_text(), want)
                    self.assertNotIn("base", self.path.read_text())
                    self.assertEqual(r.stdout.splitlines(), [f"block 1: {c1} (1 ours, 1 theirs lines)",
                                                             f"block 2: {c2} (2 ours, 1 theirs lines)"])

    def test_refuses_a_wrong_number_of_choices(self) -> None:
        for text in (TWO_BLOCKS, TWO_BLOCKS_DIFF3):
            for choices in (["o"], ["o", "t", "o"]):
                with self.subTest(diff3="|||||||" in text, choices=choices):
                    r = self.resolve(text, *choices)
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("nothing written", r.stderr)
                    self.assertEqual(self.path.read_text(), text)

    def test_refuses_an_unknown_choice_and_an_unterminated_block(self) -> None:
        r = self.resolve(TWO_BLOCKS, "o", "x")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertEqual(self.path.read_text(), TWO_BLOCKS)
        cut = TWO_BLOCKS.split(">>>>>>> 1234567 (pick)\ntail")[0]
        r = self.resolve(cut, "o", "t")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("end marker", r.stderr)
        self.assertEqual(self.path.read_text(), cut)


if __name__ == "__main__":
    unittest.main()
