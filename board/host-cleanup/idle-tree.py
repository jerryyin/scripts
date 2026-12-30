#!/usr/bin/env python3
"""Report, and with --delete remove, the topmost directories in which no file was read or written for N days.

Walks the given roots with ``find``, takes each file's last use as the newer of its atime and mtime, rolls sizes
and last uses up to every ancestor, and finds the highest directories that are idle as a whole and at least
``--min-gb`` large. A parent that is idle too is reported instead of its children.

With ``--delete``, an idle directory is removed when its path marks it as one of these kinds:

- reproducible: caches, kernel caches, package caches, model and dataset downloads and raw profiler output (any
  part of one), and builds, Python environments and installs and unpacked image filesystems (only as a whole: an
  idle piece of an environment or build that is otherwise in use is kept, since deleting it would break the rest;
  an environment is a directory holding pyvenv.cfg or named like one, and nothing under an interpreter's
  lib/pythonX.Y, site-packages or dist-packages is ever a unit of its own);
- run output: one-off output of runs, sweeps, jobs, agents and tests (runs, attempts, workers, jobs, sweeps,
  scratch, tmp, out, outputs, artifacts, traces, profiles, logs, dry and mock runs, staging, .analysis).

Everything else (notes, backups, custom models, whole projects) is kept and listed; an idle directory of another
kind is searched for idle subdirectories of these kinds instead. Never deleted: a root or its direct children (a
home), anything a process has open or as its working directory, a git checkout unless git-checkout-state.sh calls
it DELETABLE, inside a checkout anything git tracks, and anything inside a .git directory. Run as root to cover every
user.

``--writes-only-for FILE`` names files (one path per line) whose atime cannot be trusted, for example files a
previous duplicate scan read; for those, only the mtime counts.
"""
import argparse
import enum
import os
import pwd
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SECONDS_PER_DAY = 86400
BYTES_PER_BLOCK = 512  # find's %b unit
FIELDS_PER_FILE = 5  # directory, blocks, atime, mtime, path
READ_CHUNK = 1 << 20
CHECKOUT_STATE = Path(__file__).resolve().with_name("git-checkout-state.sh")

# Caches: deleting part of one is harmless, the owner refetches or recompiles what is missing.
CACHE = re.compile(
    r"/(\.cache|cache|caches|\.triton[^/]*|triton[-_]?cache[^/]*|tcache[^/]*|[A-Z2-7]{52}|comgr|\.comgr-cache"
    r"|torchinductor[^/]*|\.torchinductor-cache|\.?torch[-_]extensions|kernel_cache|\.?ccache|__pycache__"
    r"|\.rocprofv3|hf|huggingface|models--[^/]+|datasets--[^/]+|uv-cache|aiperf_mmap[^/]*|mmap[-_][^/]*)(/|$)")
# Environments and builds: reproducible only as a whole; a missing piece breaks the rest of it.
WHOLE = re.compile(
    r"(\.?venv([-_.0-9][^/]*)?|[^/]*[-_.]venv|site-(?!packages$)[^/]+|build|build-[^/]+|_build"
    r"|cmake-build-[^/]+|target|dist|node_modules|rootfs|runtimes?)")
# Inside a Python installation (an interpreter's or an environment's library tree): never a unit on its own.
PYTHON_PART = re.compile(r"/(lib(64)?/python[0-9.]+|site-packages|dist-packages)(/|$)")
RUN_OUTPUT = re.compile(
    r"/(runs?|attempts?|workers?|jobs?|sweeps?|[^/]*-sweep[^/]*|scratch[^/]*|\.?tmp[^/]*|temp|out|outputs?"
    r"|artifacts?|traces?|[^/]*-trace|profiles?|logs?|dry[^/]*|mock[^/]*|\.codex-tmp|\.analysis|stage[^/]*|shm)"
    r"(/|$)")

# Installed tools and configuration, never deletable: a home's hidden top-level directories other than its caches
# (dotfiles checkouts, editor servers and plugins, version managers' interpreters, shell frameworks) and installed Node
# packages, whose build directories hold compiled native modules. A home is a root or a root's direct child.
TOOL_CACHE = re.compile(r"\.(cache|triton[^/]*|ccache|comgr-cache|torchinductor-cache|npm)")


def installed_tool(components: list[str]) -> bool:
    hidden = [c for c in components[:2] if c.startswith(".") and c not in (".", "..")]
    return any(not TOOL_CACHE.fullmatch(c) for c in hidden) or "node_modules" in components


class Kind(enum.Enum):
    REPRODUCIBLE = "reproducible"
    RUN_OUTPUT = "run output"
    PART = "part of env"  # inside an environment or build that is not idle as a whole
    OTHER = "other"


@dataclass
class Usage:
    size_bytes: int = 0
    last_use: float = 0.0


@dataclass
class Decision:
    path: str
    usage: Usage
    kind: Kind
    reason: str = ""


@dataclass
class Plan:
    delete: list[Decision] = field(default_factory=list)
    keep: list[Decision] = field(default_factory=list)


def collect(roots: list[str], writes_only: set[str]) -> dict[str, Usage]:
    """Per-directory totals of on-disk size and newest file use, including every ancestor up to its root."""
    usage: dict[str, Usage] = {}
    # NUL-separated fields: file names may contain tabs and newlines, never NUL.
    command = ["find", *roots, "-xdev", "-type", "f", "-printf", "%h\\0%b\\0%A@\\0%T@\\0%p\\0"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as find:
        assert find.stdout is not None
        pending = b""
        fields: list[bytes] = []
        for chunk in iter(lambda: find.stdout.read(READ_CHUNK), b""):
            parts = (pending + chunk).split(b"\0")
            pending = parts.pop()
            for part in parts:
                fields.append(part)
                if len(fields) < FIELDS_PER_FILE:
                    continue
                directory, path = os.fsdecode(fields[0]), os.fsdecode(fields[4])
                atime, mtime = float(fields[2]), float(fields[3])
                used = mtime if path in writes_only else max(atime, mtime)
                entry = usage.setdefault(directory, Usage())
                entry.size_bytes += int(fields[1]) * BYTES_PER_BLOCK
                entry.last_use = max(entry.last_use, used)
                fields.clear()
        if pending or fields:
            raise RuntimeError("find output ended inside a record")
    if find.returncode not in (0, 1):  # 1: some subdirectories were unreadable
        raise RuntimeError(f"find exited with {find.returncode}")

    rolled: dict[str, Usage] = {}
    root_set = set(roots)
    for directory, entry in usage.items():
        current = directory
        while True:
            total = rolled.setdefault(current, Usage())
            total.size_bytes += entry.size_bytes
            total.last_use = max(total.last_use, entry.last_use)
            if current in root_set or current in ("/", ""):
                break
            current = os.path.dirname(current)
    return rolled


def topmost_idle(rolled: dict[str, Usage], cutoff: float, min_bytes: int) -> list[tuple[str, Usage]]:
    found = []
    for directory, total in rolled.items():
        if total.last_use >= cutoff or total.size_bytes < min_bytes:
            continue
        parent = rolled.get(os.path.dirname(directory))
        if parent is not None and parent.last_use < cutoff:
            continue  # the parent is idle as well and is reported instead
        found.append((directory, total))
    return sorted(found, key=lambda item: item[1].size_bytes, reverse=True)


def classify(path: str, roots: list[str]) -> Kind:
    """Kind by the path below its root (the root's own components, such as /tmp, do not count)."""
    root = max((r for r in roots if path == r or path.startswith(r + "/")), key=len)
    relative = "/" + os.path.relpath(path, root)
    if installed_tool(relative.strip("/").split("/")):
        return Kind.OTHER
    if CACHE.search(relative):
        return Kind.REPRODUCIBLE
    if os.path.isfile(os.path.join(path, "pyvenv.cfg")):
        return Kind.REPRODUCIBLE  # a virtual environment's root: reproducible as a whole
    if PYTHON_PART.search(relative):
        return Kind.PART
    ancestor = os.path.dirname(path)
    while ancestor != root and ancestor.startswith(root):
        if os.path.isfile(os.path.join(ancestor, "pyvenv.cfg")):
            return Kind.PART
        ancestor = os.path.dirname(ancestor)
    components = relative.strip("/").split("/")
    whole = [i for i, component in enumerate(components) if WHOLE.fullmatch(component)]
    if whole:
        return Kind.REPRODUCIBLE if whole == [len(components) - 1] else Kind.PART
    if RUN_OUTPUT.search(relative):
        return Kind.RUN_OUTPUT
    return Kind.OTHER


def open_paths(roots: list[str]) -> set[str]:
    """Every path (and each of its ancestors) under the roots that a process has open, mapped or as its cwd."""
    found: set[str] = set()
    lsof = subprocess.run(["lsof", "-nP", "-F", "n"], capture_output=True, text=True, errors="surrogateescape")
    found.update(line[1:] for line in lsof.stdout.splitlines() if line.startswith("n/"))
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            found.add(os.readlink(f"/proc/{pid}/cwd"))
            with open(f"/proc/{pid}/maps", errors="surrogateescape") as maps:
                for line in maps:
                    fields = line.split(maxsplit=5)
                    if len(fields) == 6 and fields[5].startswith("/"):
                        found.add(fields[5].strip())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue  # the process exited or is not ours to read
    busy: set[str] = set()
    for path in found:
        if not any(path == r or path.startswith(r + "/") for r in roots):
            continue
        while path and path not in busy:
            busy.add(path)
            path = os.path.dirname(path)
    return busy


def run_as_owner(path: str, command: list[str]) -> subprocess.CompletedProcess[str]:
    owner = pwd.getpwuid(os.stat(path).st_uid).pw_name
    if owner != pwd.getpwuid(os.getuid()).pw_name:
        command = ["sudo", "-n", "-u", owner, *command]
    return subprocess.run(command, capture_output=True, text=True)


def enclosing_checkout(path: str, roots: list[str]) -> str | None:
    current = os.path.dirname(path)
    while current not in roots and current not in ("/", ""):
        if os.path.exists(os.path.join(current, ".git")):
            return current
        current = os.path.dirname(current)
    return None


def checkout_blocker(path: str, roots: list[str]) -> str:
    """Why git forbids deleting path ("" when it does not): local-only work below it, or tracked files above."""
    inner = subprocess.run(["find", path, "-xdev", "-name", ".git", "-prune", "-print"], capture_output=True,
                           text=True, errors="surrogateescape").stdout.split("\n")
    for git_entry in filter(None, inner):
        checkout = os.path.dirname(git_entry)
        verdict = run_as_owner(checkout, [str(CHECKOUT_STATE), checkout]).stdout.split("\t", 1)[0]
        if verdict != "DELETABLE":
            return f"checkout {checkout}: {verdict or 'no verdict'}"
    outer = enclosing_checkout(path, roots)
    if outer is not None:
        tracked = run_as_owner(outer, ["git", "-C", outer, "ls-files", "--", os.path.relpath(path, outer)])
        if tracked.returncode != 0 or tracked.stdout.strip():
            return f"git tracks files here (checkout {outer})"
    return ""


def plan_deletions(rolled: dict[str, Usage], cutoff: float, min_bytes: int, roots: list[str], busy: set[str],
                   excludes: list[str]) -> Plan:
    children: dict[str, list[str]] = {}
    for directory in rolled:
        children.setdefault(os.path.dirname(directory), []).append(directory)
    protected = set(roots) | {c for r in roots for c in children.get(r, [])}
    plan = Plan()

    def visit(path: str) -> None:
        usage = rolled[path]
        if usage.size_bytes < min_bytes:
            return
        if "/.git/" in path + "/":
            return  # repository metadata: never deleted, never searched
        kind = classify(path, roots)
        if any(path == e or path.startswith(e + "/") for e in excludes):
            plan.keep.append(Decision(path, usage, kind, "excluded"))
            return
        reason = ""
        if path in protected:
            reason = "a root or a home"
        elif kind == Kind.PART:
            plan.keep.append(Decision(path, usage, kind, "part of an environment or build still in use"))
            return
        elif kind == Kind.OTHER:
            reason = "not a reproducible or run-output kind"
        elif path in busy:
            reason = "in use"
        else:
            reason = checkout_blocker(path, roots)
        if not reason:
            plan.delete.append(Decision(path, usage, kind))
            return
        below = [c for c in children.get(path, []) if rolled[c].size_bytes >= min_bytes]
        if below:
            for child in below:
                visit(child)
        else:
            plan.keep.append(Decision(path, usage, kind, reason))

    for directory, _ in topmost_idle(rolled, cutoff, min_bytes):
        visit(directory)
    return plan


def state_dir() -> Path:
    user = os.environ.get("SUDO_USER") or pwd.getpwuid(os.getuid()).pw_name
    base = Path(os.environ.get("HOST_CLEANUP_STATE") or Path(pwd.getpwnam(user).pw_dir, ".local/state/host-cleanup"))
    run = base / "idle-tree" / time.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    if os.getuid() == 0 and "SUDO_UID" in os.environ:
        for directory in (base, base / "idle-tree", run):
            os.chown(directory, int(os.environ["SUDO_UID"]), int(os.environ["SUDO_GID"]))
    return run


def show(decision: Decision, now: float) -> str:
    idle_days = (now - decision.usage.last_use) / SECONDS_PER_DAY
    note = f"  [{decision.reason}]" if decision.reason else ""
    return f"{decision.usage.size_bytes / 1e9:7.1f}G  idle {idle_days:5.0f}d  {decision.kind.value:12}  {decision.path}{note}"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--min-gb", type=float, default=0.5)
    parser.add_argument("--writes-only-for", type=Path)
    parser.add_argument("--delete", action="store_true", help="remove idle reproducible and run-output directories")
    parser.add_argument("--dry-run", action="store_true", help="with --delete, list without removing")
    parser.add_argument("--exclude", action="append", default=[], help="never delete under this path (repeatable)")
    args = parser.parse_args(argv)

    roots = [os.path.realpath(r) for r in args.roots]
    writes_only = set(args.writes_only_for.read_text().split("\n")) - {""} if args.writes_only_for else set()
    now = time.time()
    cutoff, min_bytes = now - args.days * SECONDS_PER_DAY, int(args.min_gb * 1e9)
    rolled = collect(roots, writes_only)
    if not args.delete:
        for directory, total in topmost_idle(rolled, cutoff, min_bytes):
            print(f"{total.size_bytes / 1e9:7.1f}G  idle {(now - total.last_use) / SECONDS_PER_DAY:5.0f}d  {directory}")
        return 0

    plan = plan_deletions(rolled, cutoff, min_bytes, roots, open_paths(roots),
                          [os.path.realpath(e) for e in args.exclude])
    out = state_dir()
    (out / "delete.txt").write_text("".join(d.path + "\n" for d in plan.delete))
    (out / "keep.txt").write_text("".join(show(d, now) + "\n" for d in plan.keep))
    total_gb = sum(d.usage.size_bytes for d in plan.delete) / 1e9
    print(f"== idle-tree {' '.join(roots)} (idle >= {args.days:g}d, dry run {int(args.dry_run)})")
    for decision in sorted(plan.delete, key=lambda d: d.usage.size_bytes, reverse=True):
        print(show(decision, now))
    print(f"{'dry run: would delete' if args.dry_run else 'deleting'} {len(plan.delete)} directories "
          f"({total_gb:.1f}G), list in {out / 'delete.txt'}; kept {len(plan.keep)} idle directories, list in "
          f"{out / 'keep.txt'}")
    if not args.dry_run:
        for decision in plan.delete:
            if os.path.lexists(decision.path):
                shutil.rmtree(decision.path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
