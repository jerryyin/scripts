#!/usr/bin/env python3
"""dead_defs.py FILE [FILE ...] [--tests DIR]: module-level definitions no code names, for a consolidation's review.

Prints, for each FILE, every module-level function, class and assigned name (but `main`) that no code of the FILEs
or of DIR's test_*.py files names, as a Name or an attribute; strings and comments do not count, so a name used only
through getattr or from another repository is listed too: each line is a lead to check, not a verdict. Exit 0.
Tests: test_dead_defs.py.
"""
import argparse
import ast
import sys
from pathlib import Path


def names_used(path: Path) -> set[str]:
    used = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Store):  # a definition is no use of itself
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
    return used


def dead(files: list[Path], tests: list[Path]) -> list[tuple[Path, str, int]]:
    used = set().union(*(names_used(p) for p in [*files, *tests]))
    found = []
    for path in files:
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            else:
                names = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.append(node.target.id)
            found += [(path, name, node.lineno) for name in names if name not in used and name != "main"]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--tests", type=Path, help="a directory whose test_*.py files count as users")
    args = parser.parse_args(argv)
    tests = sorted(args.tests.rglob("test_*.py")) if args.tests else []
    for path, name, line in dead(args.files, tests):
        print(f"{path}: {name} (line {line}) named by no code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
