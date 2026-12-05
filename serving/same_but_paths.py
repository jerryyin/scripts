#!/usr/bin/env python3
"""Compare a replayed reference_table.py output directory with a recorded one, all but input locations.

  python3 same_but_paths.py MINE REC [MINE_STDOUT REC_STDOUT]

Each side's input locations, read from that side's own positioning.json or table.json (reference.table, the toolkit
root of rule.range_compare, rule.admission_from.tree, each repetition's dir; replayed_from, binding.clone,
binding.inferencex), become tokens (the toolkit and the admission tree one token, <TREE>: a run may name one checkout
as both); every other byte of every file of REC but *.stdout/*.stderr (and of the two stdout files given) must be
equal. Prints same/DIFFERENT per file; exit 1 on any difference.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def tokens(root: Path) -> list[tuple[str, str]]:
    """(location, token) pairs read from root's positioning.json and table.json, longest location first."""
    pairs = []
    if (root / "positioning.json").is_file():
        doc = json.loads((root / "positioning.json").read_text())
        rule = doc["rule"]
        pairs += [(doc["reference"]["table"], "<TABLE>"),
                  (rule["range_compare"].removesuffix("/numerics/range_compare.py"), "<TREE>"),
                  ((rule.get("admission_from") or {}).get("tree"), "<TREE>")]
        pairs += [(r["dir"], "<POINTS>/" + Path(r["dir"]).name) for r in doc["repetitions"]]
    if (root / "table.json").is_file():
        doc = json.loads((root / "table.json").read_text())
        binding = doc.get("binding") or {}
        pairs += [(doc.get("replayed_from"), "<RESPONSES>"), (binding.get("clone"), "<CLONE>"),
                  (binding.get("inferencex"), "<INFERENCEX>")]
    return sorted({(a, b) for a, b in pairs if a}, key=lambda x: -len(x[0]))


def text(path: Path, pairs) -> str:
    """path's text with every location of pairs replaced by its token."""
    s = path.read_text()
    for value, token in pairs:
        s = s.replace(value, token)
    return s


def compare(mine: Path, rec: Path, stdouts: tuple[Path, Path] | None = None) -> int:
    """Print same/DIFFERENT for each file of rec (and the stdout pair); return 1 on any difference, else 0."""
    tm, tr = tokens(mine), tokens(rec)
    files = [(mine / p.relative_to(rec), p) for p in sorted(rec.rglob("*"))
             if p.is_file() and p.suffix not in (".stdout", ".stderr")]
    if stdouts:
        files.append(stdouts)
    bad = 0
    for m, r in files:
        same = m.is_file() and text(m, tm) == text(r, tr)
        bad |= not same
        print(f"{'same' if same else 'DIFFERENT'} {r.relative_to(rec) if r.is_relative_to(rec) else r.name} "
              f"({r.stat().st_size} bytes)")
    return int(bad)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 epilog="Exit status: 0 when every file is the same, 1 on any difference.")
    ap.add_argument("mine", type=Path, metavar="MINE", help="the replayed reference_table.py output directory")
    ap.add_argument("rec", type=Path, metavar="REC",
                    help="the recorded output directory; every file in it but *.stdout/*.stderr is compared")
    ap.add_argument("mine_stdout", type=Path, nargs="?", metavar="MINE_STDOUT",
                    help="the replay's stdout file, compared with REC_STDOUT under MINE's tokens")
    ap.add_argument("rec_stdout", type=Path, nargs="?", metavar="REC_STDOUT",
                    help="the recorded stdout file, compared under REC's tokens (given with MINE_STDOUT)")
    args = ap.parse_args(argv)
    if (args.mine_stdout is None) != (args.rec_stdout is None):
        ap.error("MINE_STDOUT and REC_STDOUT are given together")
    stdouts = (args.mine_stdout, args.rec_stdout) if args.mine_stdout is not None else None
    return compare(args.mine, args.rec, stdouts)


if __name__ == "__main__":
    sys.exit(main())
