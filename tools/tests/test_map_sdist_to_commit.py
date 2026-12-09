"""Tests for map_sdist_to_commit.py on a throwaway git repository and sdist-like archives (no network).

The repository has three commits; the sdist is built from the middle one, with a path the build backend moved
(`bindings/python/pyproject.toml` and `bindings/python/src/smg/mod.py` sit at the sdist root as `pyproject.toml`
and `src/smg/mod.py`) and, in one case, a symlink stored as its target's content and a line the build added.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "map_sdist_to_commit.py"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid"}

# repository path -> text; the same at every commit unless a commit changes it
BASE = {
    "Cargo.toml": '[package]\nname = "gw"\nversion = "1"\n',
    "README.md": "top readme\n",
    "bindings/python/pyproject.toml": "[project]\nname = 'gw'\n",
    "bindings/python/README.md": "python readme\n",
    "bindings/python/src/smg/mod.py": "VALUE = 1\n",
    "real.txt": "the link target\n",
    "notes.txt": "first\n",
}


class MapSdistTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.commits = []
        for step in range(3):  # 0: initial, 1: notes and mod change (the sdist's), 2: both change again
            files = dict(BASE)
            files["notes.txt"] = ("first\n", "second\n", "third\n")[step]
            files["bindings/python/src/smg/mod.py"] = f"VALUE = {step + 1}\n"
            for rel, text in files.items():
                path = self.repo / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            link = self.repo / "link.txt"
            if step == 1:
                link.symlink_to("real.txt")
            elif link.is_symlink():
                link.unlink()
            if step == 0:
                self.git("init", "-q")
            self.git("add", "-A")
            self.git("commit", "-q", "-m", f"c{step}", "--date", f"2026-01-0{step + 1}T00:00:00Z")
            self.commits.append(self.git("rev-parse", "HEAD").strip())

    def git(self, *args: str) -> str:
        env = dict(os.environ, **GIT_ENV, GIT_COMMITTER_DATE=f"2026-01-0{len(self.commits) + 1}T00:00:00Z")
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True, text=True, env=env).stdout

    def sdist(self, name: str, files: dict[str, str]) -> Path:
        path = self.root / name
        with tarfile.open(path, "w:gz") as tar:
            for rel, text in {"PKG-INFO": "Metadata-Version: 2.1\n", **files}.items():
                data = text.encode()
                info = tarfile.TarInfo(f"gw-1.0/{rel}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path

    def middle_tree(self) -> dict[str, str]:
        """The middle commit's files, at the paths a maturin sdist has them (moved, no symlink)."""
        out = {}
        for rel in self.git("ls-tree", "-r", "--name-only", self.commits[1]).split():
            if rel == "link.txt":
                continue
            moved = rel.removeprefix("bindings/python/") if rel.startswith("bindings/python/") else rel
            if rel == "README.md":  # the repository's top README is not shipped; the python one is
                continue
            out[moved] = self.git("show", f"{self.commits[1]}:{rel}")
        return out

    def run_tool(self, *args: str, tool: Path = TOOL) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(tool), "--repo", str(self.repo), *args], capture_output=True, text=True)

    def ranking(self, out: str) -> list[tuple[int, str]]:
        rows = [line.split("\t") for line in out.splitlines() if not line.startswith("#")]
        return [(int(r[0]), r[1]) for r in rows]

    def test_middle_commit_first_with_zero_differing_files(self):
        sd = self.sdist("exact.tar.gz", self.middle_tree())
        done = self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("commits scanned", done.stdout.splitlines()[0])
        self.assertIn("3 commits scanned", done.stdout)
        ranks = self.ranking(done.stdout)
        self.assertEqual(ranks[0], (0, self.commits[1]))
        self.assertTrue(all(n > 0 for n, _ in ranks[1:]), ranks)
        self.assertEqual(len(ranks), 3)

    def test_explicit_remaps_equal_the_smg_preset_and_no_mapping_is_applied_by_default(self):
        sd = self.sdist("exact.tar.gz", self.middle_tree())
        preset = self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg").stdout
        explicit = self.run_tool(
            "--sdist", str(sd), "--range", "HEAD",
            "--remap", "pyproject.toml=bindings/python/pyproject.toml", "--remap", "README.md=bindings/python/README.md",
            "--remap", "model_gateway/README.md=README.md", "--remap-prefix", "src/smg/=bindings/python/src/smg/",
        ).stdout
        self.assertEqual(preset.replace(str(sd), "SD"), explicit.replace(str(sd), "SD"))
        bare = self.ranking(self.run_tool("--sdist", str(sd), "--range", "HEAD").stdout)
        self.assertTrue(all(n >= 3 for n, _ in bare), bare)  # pyproject.toml, README.md, src/smg/mod.py are absent

    def test_unknown_preset_and_bad_remap_are_usage_errors(self):
        sd = self.sdist("exact.tar.gz", self.middle_tree())
        for args in (["--preset", "nope"], ["--remap", "noequals"]):
            done = self.run_tool("--sdist", str(sd), "--range", "HEAD", *args)
            self.assertNotEqual(done.returncode, 0, args)

    def test_skip_option_ignores_a_metadata_path(self):
        files = dict(self.middle_tree(), **{"extra.egg-info": "generated\n"})
        sd = self.sdist("extra.tar.gz", files)
        ranks = self.ranking(self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg").stdout)
        self.assertEqual(ranks[0], (1, self.commits[1]))
        ranks = self.ranking(self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg", "--skip", "extra.egg-info").stdout)
        self.assertEqual(ranks[0], (0, self.commits[1]))

    def test_explain_classifies_the_symlink_and_a_changed_line(self):
        files = self.middle_tree()
        files["link.txt"] = files["real.txt"]  # a sdist stores a symlink as its target's content
        files["Cargo.toml"] += 'readme = "README.md"\n'  # a line the build added
        sd = self.sdist("built.tar.gz", files)
        done = self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg")
        ranks = self.ranking(done.stdout)
        self.assertEqual(ranks[0], (2, self.commits[1]))  # the symlink and Cargo.toml differ; nothing else
        self.assertTrue(all(n > 2 for n, _ in ranks[1:]), ranks)
        done = self.run_tool("--sdist", str(sd), "--preset", "smg", "--explain", self.commits[1])
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"commit {self.commits[1]}: 7 sdist files; symlinks whose target content equals the sdist file: 1; "
                      "unresolved symlinks: 0; sdist files absent from the tree: 0 []; differing text files: 1", done.stdout)
        self.assertIn('  1x  +readme = "README.md"   [Cargo.toml]', done.stdout)

    def test_runs_copied_outside_the_checkout(self):
        copy = self.root / "elsewhere" / TOOL.name
        copy.parent.mkdir()
        shutil.copy(TOOL, copy)
        sd = self.sdist("exact.tar.gz", self.middle_tree())
        ranks = self.ranking(self.run_tool("--sdist", str(sd), "--range", "HEAD", "--preset", "smg", "--jobs", "2", tool=copy).stdout)
        self.assertEqual(ranks[0], (0, self.commits[1]))


if __name__ == "__main__":
    unittest.main()
