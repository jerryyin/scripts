#!/usr/bin/env python3
"""cut_window_samples.py WINDOW_DIR INDICES: cut an admission window fixture's samples to the ones its tests pin.

Keeps the given 0-based lines (comma-separated INDICES, kept in that order) of WINDOW_DIR/samples.jsonl.gz, byte for
byte, and rewrites the file with gzip mtime 0 and no file name, so the cut fixture's bytes depend only on the kept
lines. Exit 2 on an index outside the file or an empty list. Shrinking serving/fixtures/gpu-admission windows to the
samples a test reads keeps every verdict the tests pin (the consolidation of 56954f3 cut two DEP8 load windows from
32 KB to 14 KB and 5 KB this way). Tests: test_cut_window_samples.py.
"""
import argparse
import gzip
import sys
from pathlib import Path


def cut(path: Path, keep: list[int]) -> int:
    lines = gzip.open(path, "rb").read().splitlines(keepends=True)
    bad = [i for i in keep if not 0 <= i < len(lines)]
    if not keep or bad:
        raise ValueError(f"{path}: indices {bad or keep} are not lines 0-{len(lines) - 1}")
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as out:
        out.write(b"".join(lines[i] for i in keep))
    return len(keep)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("window", type=Path, help="an admission window directory holding samples.jsonl.gz")
    parser.add_argument("indices", help="0-based sample lines to keep, comma-separated")
    args = parser.parse_args(argv)
    try:
        kept = cut(args.window / "samples.jsonl.gz", [int(i) for i in args.indices.split(",") if i.strip()])
    except ValueError as exc:
        print(f"cut_window_samples: {exc}", file=sys.stderr)
        return 2
    print(f"cut_window_samples: kept {kept} samples in {args.window / 'samples.jsonl.gz'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
