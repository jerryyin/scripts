#!/usr/bin/env python3
"""Report the topmost directories in which no file has been read or written for N days.

Walks the given roots with ``find``, takes each file's last use as the newer of its atime and mtime, rolls sizes
and last uses up to every ancestor, and prints the highest directories that are idle as a whole and at least
``--min-gb`` large. A parent that is idle too is printed instead of its children.

``--writes-only-for FILE`` names files (one path per line) whose atime cannot be trusted, for example files a
previous duplicate scan read; for those, only the mtime counts.
"""
import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

SECONDS_PER_DAY = 86400
BYTES_PER_BLOCK = 512  # find's %b unit


@dataclass
class Usage:
    size_bytes: int = 0
    last_use: float = 0.0


def collect(roots: list[str], writes_only: set[str]) -> dict[str, Usage]:
    """Per-directory totals of on-disk size and newest file use, including every ancestor up to its root."""
    usage: dict[str, Usage] = {}
    command = ["find", *roots, "-xdev", "-type", "f", "-printf", "%h\\t%b\\t%A@\\t%T@\\t%p\\n"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          errors="surrogateescape") as find:
        assert find.stdout is not None
        for line in find.stdout:
            directory, blocks, atime, mtime, path = line.rstrip("\n").split("\t", 4)
            used = float(mtime) if path in writes_only else max(float(atime), float(mtime))
            entry = usage.setdefault(directory, Usage())
            entry.size_bytes += int(blocks) * BYTES_PER_BLOCK
            entry.last_use = max(entry.last_use, used)
    if find.returncode not in (0, 1):  # 1: some subdirectories were unreadable
        raise RuntimeError(f"find exited with {find.returncode}")

    rolled: dict[str, Usage] = {}
    root_set = {os.path.normpath(r) for r in roots}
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


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--days", type=float, default=30.0)
    parser.add_argument("--min-gb", type=float, default=0.5)
    parser.add_argument("--writes-only-for", type=Path)
    args = parser.parse_args(argv)

    writes_only = set(args.writes_only_for.read_text().split("\n")) - {""} if args.writes_only_for else set()
    now = time.time()
    rolled = collect([os.path.normpath(r) for r in args.roots], writes_only)
    for directory, total in topmost_idle(rolled, now - args.days * SECONDS_PER_DAY, int(args.min_gb * 1e9)):
        print(f"{total.size_bytes / 1e9:7.1f}G  idle {(now - total.last_use) / SECONDS_PER_DAY:5.0f}d  {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
