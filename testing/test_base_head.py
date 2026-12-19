"""Tests for base_head.sh on a two-commit stand-in repository."""

import os
import subprocess
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "base_head.sh"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
# prints the tree's file and path, writes into the side's output directory and beside the tree, fails at head
COMMAND = """cat "$BASE_HEAD_TREE/v.txt"; echo "tree $BASE_HEAD_TREE"; ls "$BASE_HEAD_TREE".jobs 2>/dev/null || true
git -C "$BASE_HEAD_TREE" rev-parse HEAD > "$BASE_HEAD_OUT/commit"; echo "$BASE_HEAD_SIDE $BASE_HEAD_COMMIT" >&2
mkdir "$BASE_HEAD_TREE.jobs"; touch "$BASE_HEAD_TREE.jobs/$BASE_HEAD_SIDE"; [ "$BASE_HEAD_SIDE" = base ] || exit 3
"""


def repo(tmp_path: Path) -> tuple[Path, list[str]]:
    src, commits = tmp_path / "src", []
    src.mkdir()
    env = {**os.environ, **GIT_ENV}
    subprocess.run(["git", "init", "-q", str(src)], check=True, env=env)
    for v in ("1", "2"):
        (src / "v.txt").write_text(v + "\n")
        subprocess.run(["git", "-C", str(src), "add", "v.txt"], check=True, env=env)
        subprocess.run(["git", "-C", str(src), "commit", "-q", "-m", v], check=True, env=env)
        commits.append(subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], check=True, text=True,
                                      capture_output=True).stdout.strip())
    return src, commits


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(TOOL), *args], capture_output=True, text=True)


def test_each_commit_at_one_path_outputs_kept(tmp_path):
    src, (c1, c2) = repo(tmp_path)
    out = tmp_path / "out"
    done = run(str(src), c1, "HEAD", str(out), "--", "bash", "-c", COMMAND)
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"base {c1} exit 0\nhead {c2} exit 3\n"
    tree = out.resolve() / "tree"
    # the same path both sides; the base's sibling tree.jobs removed before the head ran
    assert (out / "base.out").read_text() == f"1\ntree {tree}\n"
    assert (out / "head.out").read_text() == f"2\ntree {tree}\n"
    assert [(out / f"{s}.err").read_text() for s in ("base", "head")] == [f"base {c1}\n", f"head {c2}\n"]
    assert [(out / f"{s}.rc").read_text() for s in ("base", "head")] == ["0\n", "3\n"]
    assert [(out / s / "commit").read_text() for s in ("base", "head")] == [f"{c1}\n", f"{c2}\n"]
    # afterwards the tree is the head's detached clone
    head = subprocess.run(["git", "-C", str(tree), "rev-parse", "--abbrev-ref", "HEAD"], text=True, capture_output=True)
    assert head.stdout == "HEAD\n" and (tree / "v.txt").read_text() == "2\n"
    assert sorted(p.name for p in (out / "tree.jobs").iterdir()) == ["head"]
    # a second run into the same OUT is refused before anything runs
    again = run(str(src), c1, c2, str(out), "--", "touch", str(tmp_path / "ran"))
    assert again.returncode == 2 and "out/base exists" in again.stderr
    assert not (tmp_path / "ran").exists()


def test_refusals(tmp_path):
    src, (c1, _) = repo(tmp_path)
    assert run(str(src), c1, c1, str(tmp_path / "o")).returncode == 2  # no -- COMMAND
    assert "base_head.sh SRC BASE HEAD OUT" in run(str(src), c1, c1, str(tmp_path / "o"), "true").stderr
    done = run(str(src), c1, "0" * 40, str(tmp_path / "o2"), "--", "true")
    assert done.returncode == 1 and f"has no commit {'0' * 40} (head)" in done.stderr
    assert (tmp_path / "o2" / "base.rc").read_text() == "0\n"
