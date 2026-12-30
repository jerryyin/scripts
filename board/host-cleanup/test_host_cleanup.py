#!/usr/bin/env python3
"""Tests for the host-cleanup scripts on temporary fixtures with controlled file times (no root needed)."""
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOUR = 3600
DAY = 24 * HOUR
TRITON_KEY = "A" * 52
MB = 1024 * 1024


def make_file(path: Path, size: int = 4096, age_seconds: float = 0.0, content: bytes | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if content is not None else os.urandom(size))
    stamp = time.time() - age_seconds
    os.utime(path, (stamp, stamp))
    return path


def age_tree(root: Path, age_seconds: float) -> None:
    stamp = time.time() - age_seconds
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            os.utime(Path(dirpath, name), (stamp, stamp), follow_symlinks=False)


def run(script: str, *args: str, state: Path) -> str:
    env = dict(os.environ, HOST_CLEANUP_STATE=str(state))
    result = subprocess.run([str(HERE / script), *args], env=env, capture_output=True, text=True, check=True)
    return result.stdout


def test_shm_prune() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "shm"), Path(tmp, "state")
        make_file(root / "old/weights.bin", 2 * MB, age_seconds=10 * HOUR)
        make_file(root / "recent/weights.bin", 2 * MB, age_seconds=1 * HOUR)
        busy = make_file(root / "busy/weights.bin", 2 * MB, age_seconds=10 * HOUR)
        make_file(root / "small/x", 4096, age_seconds=10 * HOUR)
        (root / "empty").mkdir()
        with open(busy, "rb"):
            run("shm-prune.sh", "--root", str(root), "--hours", "6", "--dry-run", state=state)
            assert (root / "old").exists(), "dry run must not delete"
            run("shm-prune.sh", "--root", str(root), "--hours", "6", state=state)
        assert sorted(p.name for p in root.iterdir()) == ["busy", "empty", "recent", "small"]


def test_tmp_prune() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "tmp"), Path(tmp, "state")
        make_file(root / "tmp.old/data", age_seconds=2 * DAY)
        make_file(root / "tmp.new/data", age_seconds=1 * HOUR)
        make_file(root / "tmux-1000/default", age_seconds=2 * DAY)
        make_file(root / "loose.log", age_seconds=2 * DAY)
        run("tmp-prune.sh", "--root", str(root), "--hours", "24", state=state)
        assert sorted(p.name for p in root.iterdir()) == ["tmp.new", "tmux-1000"]


def test_kernel_cache_evict() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "home"), Path(tmp, "state")
        make_file(root / ".triton/cache" / TRITON_KEY / "k.hsaco", age_seconds=4 * DAY)
        make_file(root / ".triton/cache" / ("B" * 52) / "k.hsaco", age_seconds=1 * DAY)
        make_file(root / ".cache/comgr/llvmcache-0123abcd", age_seconds=4 * DAY)
        make_file(root / ".cache/comgr/llvmcache-4567ef00", age_seconds=1 * HOUR)
        run("kernel-cache-evict.sh", "--days", "3", str(root), state=state)
        assert not (root / ".triton/cache" / TRITON_KEY).exists()
        assert (root / ".triton/cache" / ("B" * 52)).exists()
        assert sorted(p.name for p in (root / ".cache/comgr").iterdir()) == ["llvmcache-4567ef00"]


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                            GIT_COMMITTER_EMAIL="t@t"))


def test_home_prune() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        home, state = Path(tmp, "home"), Path(tmp, "state")
        make_file(home / "run1/tcache" / TRITON_KEY / "k.amdgcn", age_seconds=2 * DAY)
        make_file(home / "run1/dump/kernel.ttgir", age_seconds=2 * DAY)
        make_file(home / "run1/build/lib.so", age_seconds=2 * DAY)
        make_file(home / "run2/build/lib.so", age_seconds=1 * HOUR)
        make_file(home / "run3/build/obj.o", age_seconds=3 * DAY)
        scanned = make_file(home / "run3/build/big.so", 11 * MB, age_seconds=3 * DAY)
        os.utime(scanned, (time.time(), scanned.stat().st_mtime))  # read by a one-off scan just now
        make_file(home / "run1/site-pr1/pkg.py", age_seconds=30 * HOUR)
        make_file(home / "run1/site-pr1/pkg-1.0.dist-info/METADATA", age_seconds=30 * HOUR)
        make_file(home / "run1/site-pr2/pkg.py", age_seconds=3 * DAY)
        make_file(home / "run1/site-pr2/pkg-1.0.dist-info/METADATA", age_seconds=3 * DAY)
        make_file(home / "venvs/main/lib.py", age_seconds=10 * DAY)
        make_file(home / "stage/sgl-0ead1260e3ce.tar", age_seconds=2 * DAY)
        make_file(home / "stage/sgl-eval-0.1.3.tar", age_seconds=2 * DAY)
        make_file(home / "results/metrics.csv", age_seconds=10 * DAY)
        make_file(home / "deps/kfenv/pyvenv.cfg", content=b"home = /usr/bin\n", age_seconds=3 * DAY)
        make_file(home / "deps/kfenv/lib/python3.12/site-packages/pkg.py", age_seconds=3 * DAY)
        make_file(home / ".local/lib/python3.10/site-packages/tool/x.py", age_seconds=10 * DAY)
        make_file(home / "live.venv/lib/python3.12/site-packages/pkg/build/x.py", age_seconds=3 * DAY)
        make_file(home / "live.venv/bin/python", age_seconds=1 * HOUR)
        tools = [make_file(home / ".cursor-server/bin/x/node_modules/addon/build/addon.node", age_seconds=3 * DAY),
                 make_file(home / ".vim/bundle/ycm/third_party/ycmd/build/core.so", age_seconds=3 * DAY),
                 make_file(home / "app/node_modules/addon/build/addon.node", age_seconds=3 * DAY),
                 make_file(home / "tools/rust-analyzer/share/zsh/site-functions/_ra", age_seconds=3 * DAY),
                 make_file(home / "stubs/typeshed/stdlib/venv/__init__.pyi", age_seconds=3 * DAY)]

        remote = Path(tmp, "remote.git")
        git("init", "--bare", "-q", str(remote), cwd=Path(tmp))
        for name in ("pushed", "unpushed", "dirty", ".dotfiles"):
            repo = home / name
            repo.mkdir()
            git("init", "-q", cwd=repo)
            make_file(repo / "a.txt", content=b"a")
            git("add", ".", cwd=repo)
            git("commit", "-qm", "a", cwd=repo)
            git("remote", "add", "origin", str(remote), cwd=repo)
            git("push", "-q", "origin", f"HEAD:refs/heads/{name.strip('.')}", cwd=repo)
            git("fetch", "-q", "origin", cwd=repo)
        make_file(home / "unpushed/b.txt", content=b"b")
        git("add", ".", cwd=home / "unpushed")
        git("commit", "-qm", "b", cwd=home / "unpushed")
        make_file(home / "dirty/c.txt", content=b"c")
        for name in ("pushed", "unpushed", "dirty", ".dotfiles"):
            # Age the files, let git record their new times in the index (as in a real idle checkout), then age
            # the rewritten index too, keeping it newer than the files: an index no newer than a file makes git
            # re-read that file ("racily clean"), which a real checkout's later-written index avoids.
            age_tree(home / name, 2 * DAY)
            git("update-index", "-q", "--refresh", cwd=home / name)
            age_tree(home / name, 2 * DAY)
            index_time = time.time() - 2 * DAY + HOUR
            os.utime(home / name / ".git/index", (index_time, index_time))

        run("home-prune.sh", "--no-checkouts", str(home), state=state)
        assert (home / "pushed").exists(), "--no-checkouts keeps every checkout"
        assert not (home / "run1/build").exists(), "--no-checkouts still prunes builds and caches"
        make_file(home / "run1/build/lib.so", age_seconds=2 * DAY)
        run("home-prune.sh", "--dry-run", str(home), state=state)
        assert (home / "run1/build").exists() and (home / "pushed").exists(), "dry run must not delete"
        run("home-prune.sh", str(home), state=state)
        assert not (home / "run1/tcache" / TRITON_KEY).exists()
        assert not (home / "run1/dump/kernel.ttgir").exists()
        assert not (home / "run1/build").exists()
        assert (home / "run2/build").exists()
        assert not (home / "run3/build").exists(), "a one-off scan's read of a large file is not use"
        assert (home / "run1/site-pr1").exists(), "installs need 48 idle hours"
        assert not (home / "run1/site-pr2").exists()
        assert (home / "venvs/main").exists()
        assert not (home / "stage/sgl-0ead1260e3ce.tar").exists()
        assert (home / "stage/sgl-eval-0.1.3.tar").exists()
        assert (home / "results/metrics.csv").exists()
        assert not (home / "deps/kfenv").exists(), "a pyvenv.cfg environment goes as a whole"
        assert (home / "deps").exists()
        assert (home / ".local/lib/python3.10/site-packages/tool").exists(), "user site-packages are never deleted"
        assert (home / "live.venv/lib/python3.12/site-packages/pkg/build").exists(), "nothing inside an installed package"
        assert not (home / "pushed").exists()
        assert (home / "unpushed").exists() and (home / "dirty").exists()
        assert (home / ".dotfiles").exists(), "a checkout in a hidden top-level directory is an installed tool"
        for kept in tools:
            assert kept.exists(), f"installed tools and unproven names are kept: {kept}"


def test_dedup() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "data"), Path(tmp, "state")
        payload = os.urandom(21 * MB)
        first = make_file(root / "a/model.safetensors", content=payload, age_seconds=2 * DAY)
        second = make_file(root / "b/model.safetensors", content=payload, age_seconds=2 * DAY)
        other = make_file(root / "c/model.safetensors", content=os.urandom(21 * MB), age_seconds=2 * DAY)
        fresh = make_file(root / "d/model.safetensors", content=payload, age_seconds=1 * HOUR)
        sparse = []
        for name in ("e", "f"):  # identical placeholders: listed 21 MB, nothing on disk
            path = root / name / "lib.so"
            path.parent.mkdir(parents=True)
            with open(path, "wb") as handle:
                handle.truncate(21 * MB)
            stamp = time.time() - 2 * DAY
            os.utime(path, (stamp, stamp))
            sparse.append(path)
        out = run("dedup.sh", str(root), state=state)
        assert first.stat().st_ino == second.stat().st_ino
        assert other.stat().st_ino != first.stat().st_ino
        assert fresh.stat().st_ino != first.stat().st_ino, "files changed within 24 hours are not linked"
        assert sparse[0].stat().st_ino != sparse[1].stat().st_ino, "sparse placeholders are not linked"
        assert second.read_bytes() == payload
        assert "linked 1 files, 0.0G" in out, out



def test_dedup_results() -> None:
    """Result and log files qualify only with --results DAYS, and only once unchanged for that long."""
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "runs"), Path(tmp, "state")
        payload = os.urandom(21 * MB)
        job = make_file(root / "jobs/a/profile_export.jsonl", content=payload, age_seconds=8 * DAY)
        kept = make_file(root / "points/a/profile_export.jsonl", content=payload, age_seconds=8 * DAY)
        live = make_file(root / "jobs/b/server.log", content=payload, age_seconds=2 * DAY)
        (root / "repo-a/.git").mkdir(parents=True)
        (root / "repo-b/.git").mkdir(parents=True)
        tracked = [make_file(root / f"repo-{n}/fixtures/rows.jsonl", content=payload, age_seconds=8 * DAY) for n in "ab"]
        run("dedup.sh", str(root), state=state)
        assert job.stat().st_ino != kept.stat().st_ino, "result files are not linked without --results"
        out = run("dedup.sh", "--results", "7", str(root), state=state)
        assert job.stat().st_ino == kept.stat().st_ino
        assert live.stat().st_ino not in (job.stat().st_ino, kept.stat().st_ino), "a file changed within DAYS stays"
        assert tracked[0].stat().st_ino != tracked[1].stat().st_ino, "result files inside a git checkout are not linked"
        assert kept.read_bytes() == payload
        assert "linked 1 files" in out, out

def test_stale_scan_delete() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "u"), Path(tmp, "state")
        make_file(root / "proj/build/out.o", MB, age_seconds=8 * DAY)
        make_file(root / "proj/.venv/lib.py", MB, age_seconds=10 * DAY)
        make_file(root / "proj/.venv/pyvenv.cfg", content=b"home = /usr/bin\n", age_seconds=10 * DAY)
        make_file(root / "proj2/.venv/lib.py", MB, age_seconds=15 * DAY)
        make_file(root / "proj2/.venv/pyvenv.cfg", content=b"home = /usr/bin\n", age_seconds=15 * DAY)
        make_file(root / "proj/cache/x", MB, age_seconds=8 * DAY)
        tools = [make_file(root / ".vim/bundle/p/build/x", MB, age_seconds=8 * DAY),
                 make_file(root / "tools/node_modules/addon/build/x", MB, age_seconds=8 * DAY),
                 make_file(root / "stubs/venv/x.pyi", MB, age_seconds=15 * DAY)]
        run("stale-scan.sh", "--delete", "--min-mb", "0", str(root), state=state)
        assert not (root / "proj/build").exists()
        assert (root / "proj/.venv").exists(), "environments need 14 idle days"
        assert not (root / "proj2/.venv").exists()
        assert not (root / "proj/cache").exists()
        for kept in tools:
            assert kept.exists(), f"installed tools and unproven names are kept: {kept}"


def test_idle_tree() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp, "r")
        make_file(root / "old/a/x", MB, age_seconds=40 * DAY)
        make_file(root / "old/b/y", MB, age_seconds=50 * DAY)
        make_file(root / "old/b/odd\nname\twith tab", MB, age_seconds=50 * DAY)  # find output must survive these
        make_file(root / "mixed/stale/z", MB, age_seconds=40 * DAY)
        make_file(root / "mixed/live/w", MB, age_seconds=1 * DAY)
        out = subprocess.run([str(HERE / "idle-tree.py"), "--days", "30", "--min-gb", "0", str(root)],
                             capture_output=True, text=True, check=True).stdout
        reported = {line.split()[-1] for line in out.splitlines()}
        assert reported == {str(root / "old"), str(root / "mixed/stale")}, reported


def test_idle_tree_delete() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root, state = Path(tmp, "r"), Path(tmp, "state")
        user = root / "u"
        make_file(user / "proj/runs/r1/out.json", MB, age_seconds=10 * DAY)
        make_file(user / "proj/runs/live/out.json", MB, age_seconds=1 * DAY)
        held = make_file(user / "proj/runs/r2/server.log", MB, age_seconds=10 * DAY)
        make_file(user / "proj/.cache/blob", MB, age_seconds=10 * DAY)
        make_file(user / "proj/notes/plan.md", MB, age_seconds=10 * DAY)
        make_file(root / "idle-user/report.txt", MB, age_seconds=10 * DAY)
        make_file(user / "envs/py.venv/lib/torch/lib.so", MB, age_seconds=10 * DAY)
        make_file(user / "envs/py.venv/bin/python", MB, age_seconds=1 * DAY)
        make_file(user / "envs/old.venv/lib/torch/lib.so", MB, age_seconds=10 * DAY)
        make_file(user / ".local/lib/python3.10/site-packages/tool/x.py", MB, age_seconds=10 * DAY)
        make_file(user / ".local/bin/tool", MB, age_seconds=1 * DAY)
        make_file(user / "sdk-install/lib/python3.12/site-packages/bindings.so", MB, age_seconds=10 * DAY)
        make_file(user / "sdk-install/bin/sdk", MB, age_seconds=1 * DAY)
        make_file(user / "deps/env/pyvenv.cfg", content=b"home = /usr/bin\n", age_seconds=10 * DAY)
        make_file(user / "deps/env/lib/python3.12/site-packages/pkg.py", MB, age_seconds=10 * DAY)
        make_file(user / "deps/notes.md", MB, age_seconds=1 * DAY)
        tools = [make_file(user / ".vim/bundle/p/build/lib.so", MB, age_seconds=10 * DAY),
                 make_file(user / "app/node_modules/x/build/a.node", MB, age_seconds=10 * DAY)]

        remote = Path(tmp, "remote.git")
        git("init", "--bare", "-q", str(remote), cwd=Path(tmp))
        repo = user / "repo"
        repo.mkdir(parents=True)
        git("init", "-q", cwd=repo)
        make_file(repo / "src/kernel.py", MB, content=os.urandom(MB))
        make_file(repo / ".gitignore", content=b"build/\n")
        git("add", ".", cwd=repo)
        git("commit", "-qm", "a", cwd=repo)
        git("remote", "add", "origin", str(remote), cwd=repo)
        git("push", "-q", "origin", "HEAD:refs/heads/main", cwd=repo)
        git("fetch", "-q", "origin", cwd=repo)
        make_file(repo / "build/lib.so", MB)
        wt = user / "scratch-a/wt"
        wt.mkdir(parents=True)
        git("init", "-q", cwd=wt)
        make_file(wt / "local.py", MB, content=os.urandom(MB))
        git("add", ".", cwd=wt)
        git("commit", "-qm", "local only", cwd=wt)
        for checkout in (repo, wt):
            age_tree(checkout, 10 * DAY)
            git("update-index", "-q", "--refresh", cwd=checkout)
            age_tree(checkout, 10 * DAY)

        env = dict(os.environ, HOST_CLEANUP_STATE=str(state))
        command = [str(HERE / "idle-tree.py"), "--days", "7", "--min-gb", "0", "--delete", str(root)]
        with open(held, "rb"):
            subprocess.run([*command, "--dry-run"], env=env, capture_output=True, text=True, check=True)
            assert (user / "proj/runs/r1").exists(), "dry run must not delete"
            subprocess.run(command, env=env, capture_output=True, text=True, check=True)
        assert not (user / "proj/runs/r1").exists()
        assert (user / "proj/runs/live").exists() and (user / "proj/runs/r2").exists()
        assert not (user / "proj/.cache").exists()
        assert (user / "proj/notes").exists()
        assert (root / "idle-user").exists(), "a root's direct children (homes) are never deleted"
        assert not (repo / "build").exists() and (repo / "src/kernel.py").exists()
        assert (repo / ".git/logs").exists(), "nothing inside a .git directory is deleted"
        assert (wt / "local.py").exists(), "a checkout with local-only commits is kept"
        assert (user / "envs/py.venv/lib/torch").exists(), "a piece of an environment in use is kept"
        assert not (user / "envs/old.venv").exists(), "an idle environment goes as a whole"
        assert (user / ".local/lib/python3.10/site-packages/tool").exists(), "user site-packages are never a unit"
        assert (user / "sdk-install/lib/python3.12/site-packages").exists(), "an install prefix keeps its packages"
        assert not (user / "deps/env").exists(), "a pyvenv.cfg environment goes as a whole"
        for kept in tools:
            assert kept.exists(), f"installed tools are kept: {kept}"


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"{name}: ok")
    print("ok")
