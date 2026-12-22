#!/usr/bin/env python3
"""cut_window_samples.py WINDOW_DIR INDICES [--plain]: cut an admission window fixture's samples to the ones its tests pin.

Keeps the given 0-based lines (comma-separated INDICES, kept in that order) of WINDOW_DIR/samples.jsonl.gz, byte for
byte, and rewrites the file with gzip mtime 0 and no file name, so the cut fixture's bytes depend only on the kept
lines. With --plain, or when the window holds a plain samples.jsonl instead, the kept lines go to
WINDOW_DIR/samples.jsonl and no .gz is left (gpu_admission.py's read_window reads either form): a repository whose
storage policy tracks no compressed file (triton-investigations) takes the fixture as cut, as r2-ct-fix's quiet_wait.py
fixture had to be decompressed by hand. Exit 2 on an index outside the file, an empty list or a window with neither
file. Shrinking serving/fixtures/gpu-admission windows to the samples a test reads keeps every verdict the tests pin
(the consolidation of 56954f3 cut two DEP8 load windows from 32 KB to 14 KB and 5 KB this way). Tests:
test_cut_window_samples.py.
"""
import argparse
import gzip
import sys
from pathlib import Path


def cut(window: Path, keep: list[int], plain: bool = False) -> Path:
    """keep the lines; the file written (samples.jsonl.gz, or samples.jsonl with plain or a plain input)"""
    gz, txt = window / "samples.jsonl.gz", window / "samples.jsonl"
    if gz.is_file():
        lines = gzip.open(gz, "rb").read().splitlines(keepends=True)
    elif txt.is_file():
        lines, plain = txt.read_bytes().splitlines(keepends=True), True
    else:
        raise ValueError(f"{window}: no samples.jsonl.gz or samples.jsonl")
    bad = [i for i in keep if not 0 <= i < len(lines)]
    if not keep or bad:
        raise ValueError(f"{gz if gz.is_file() else txt}: indices {bad or keep} are not lines 0-{len(lines) - 1}")
    kept = b"".join(lines[i] for i in keep)
    if plain:
        txt.write_bytes(kept)
        gz.unlink(missing_ok=True)
        return txt
    with open(gz, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as out:
        out.write(kept)
    return gz


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("window", type=Path, help="an admission window directory holding samples.jsonl.gz")
    parser.add_argument("indices", help="0-based sample lines to keep, comma-separated")
    parser.add_argument("--plain", action="store_true", help="write the kept lines to samples.jsonl, no .gz")
    args = parser.parse_args(argv)
    keep = [int(i) for i in args.indices.split(",") if i.strip()]
    try:
        written = cut(args.window, keep, args.plain)
    except ValueError as exc:
        print(f"cut_window_samples: {exc}", file=sys.stderr)
        return 2
    print(f"cut_window_samples: kept {len(keep)} samples in {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
