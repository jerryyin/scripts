#!/usr/bin/env python3
"""Compare the gfx950 MXFP8 decode GEMM's config selection between two revisions of its decode.py, without
importing TokenSpeed (no device, no Triton).

  decode_config_diff.py OLD_decode.py NEW_decode.py [--extra N,K ...]

decode.py is tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py (read each
revision with `git show REV:PATH`). From each file's AST it takes DECODE_M_BUCKETS, MAX_M, _DECODE_CONFIGS,
_HEURISTIC_TILES, _MIN_PROGRAMS, _heuristic_config and _choose_config (annotations dropped, triton.cdiv
stubbed; _FP32_DECODE_CONFIGS too where the file has it), then evaluates _choose_config(M, N, K) of both for every
M in 1..MAX_M and every (N, K) key of either table plus the --extra shapes (e.g. a shape that falls back to the
heuristic). A revision whose _choose_config takes fp32_scales (the FP32 block-scale contract, TokenSpeed d64f2b0bb
on) is called with fp32_scales=False, the UE8M0 selection, as compile_check.py compile --kernel mxfp8_decode does.
An M whose bucket has neither a tuned config for (N, K) nor a heuristic tile (the buckets past 256 rows, which
supports_gluon_mm_mxfp8_decode_gfx950 refuses without a tuned config) has no config: printed as None. Prints the table keys added and
removed, one line per (N, K) (`table` or `fallback` in the new revision; unchanged or the changed M buckets),
each changed bucket's old -> new config, and the list of changed (N, K, bucket). Exit 0 after the report
(changes are the report, not an error); 2 when a file lacks one of the names or the two use different buckets.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import sys

NAMES = {"DECODE_M_BUCKETS", "MAX_M", "_DECODE_CONFIGS", "_HEURISTIC_TILES", "_MIN_PROGRAMS", "_heuristic_config",
         "_choose_config"}
OPTIONAL = {"_FP32_DECODE_CONFIGS"}  # loaded where present: a revision with the FP32 block-scale contract


class _Triton:
    @staticmethod
    def cdiv(a, b):
        return -(-a // b)


def load(path: str) -> dict:
    """The selection names of one decode.py, executed from its AST alone."""
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    body = []
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        elif isinstance(node, ast.FunctionDef):
            targets = [node.name]
        if set(targets) & (NAMES | OPTIONAL):
            if isinstance(node, ast.AnnAssign):  # drop annotations that name module types
                node = ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)
            if isinstance(node, ast.FunctionDef):
                node.returns = None
                for a in node.args.args:
                    a.annotation = None
            body.append(node)
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    ns = {"triton": _Triton}
    exec(compile(mod, path, "exec"), ns)
    missing = NAMES - set(ns)
    if missing:
        raise SystemExit(f"{path}: missing {sorted(missing)}")
    return ns


def choose(ns: dict, m: int, n: int, k: int):
    """One revision's _choose_config(M, N, K): with fp32_scales=False (the UE8M0 selection) where it takes
    fp32_scales, as compile_check.py's mxfp8_decode calls it. None where the decode GEMM does not cover the shape:
    the bucket has no tuned config for (N, K) and no heuristic tile."""
    bucket = next(b for b in ns["DECODE_M_BUCKETS"] if m <= b)
    if bucket not in ns["_HEURISTIC_TILES"] and bucket not in ns["_DECODE_CONFIGS"].get((n, k), {}):
        return None
    fn = ns["_choose_config"]
    native = (False,) if "fp32_scales" in inspect.signature(fn).parameters else ()
    return fn(m, n, k, *native)


def diff(old: dict, new: dict, extra=()) -> list[str]:
    """The report's lines; the last is the list of changed (N, K, bucket)."""
    if old["DECODE_M_BUCKETS"] != new["DECODE_M_BUCKETS"]:
        raise SystemExit(f"M buckets differ: {old['DECODE_M_BUCKETS']} -> {new['DECODE_M_BUCKETS']}")
    keys = sorted(set(old["_DECODE_CONFIGS"]) | set(new["_DECODE_CONFIGS"]) | set(extra))
    added = sorted(set(new["_DECODE_CONFIGS"]) - set(old["_DECODE_CONFIGS"]))
    removed = sorted(set(old["_DECODE_CONFIGS"]) - set(new["_DECODE_CONFIGS"]))
    out = [f"table keys: old {len(old['_DECODE_CONFIGS'])}, new {len(new['_DECODE_CONFIGS'])}; "
           f"added {added}; removed {removed}"]
    changed = []
    for n, k in keys:
        cells = {}
        for m in range(1, new["MAX_M"] + 1):
            co, cn = choose(old, m, n, k), choose(new, m, n, k)
            if co != cn:
                b = next(x for x in new["DECODE_M_BUCKETS"] if m <= x)
                cells.setdefault(b, (co, cn, []))[2].append(m)
        src = "table" if (n, k) in new["_DECODE_CONFIGS"] else "fallback"
        out.append(f"(N={n}, K={k}) [{src} in new] M=1..{new['MAX_M']}: "
                   + ("unchanged" if not cells else "changed in buckets " + ",".join(str(b) for b in sorted(cells))))
        for b, (co, cn, ms) in sorted(cells.items()):
            out.append(f"    bucket {b} (M {ms[0]}..{ms[-1]}, {len(ms)} values): {co} -> {cn}")
            changed.append((n, k, b))
    out.append(f"changed (N, K, bucket): {changed}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--extra", nargs="*", default=[], type=lambda s: tuple(int(x) for x in s.split(",")),
                    help="N,K shapes outside both tables")
    a = ap.parse_args(argv)
    if any(len(e) != 2 for e in a.extra):
        ap.error("--extra takes N,K pairs")
    try:
        print("\n".join(diff(load(a.old), load(a.new), a.extra)))
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
