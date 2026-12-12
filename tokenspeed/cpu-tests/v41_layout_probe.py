#!/usr/bin/env python3
"""DeepSeek V4.1 KV-cache layout facts of a TokenSpeed tree, without a GPU: the arena's page strides of a cache
format, and the packings the layout planner accepts near a number of SWA pages.

  board/no-gpu/no-gpu-run python3 v41_layout_probe.py TREE strides FORMAT [--dspark]
  board/no-gpu/no-gpu-run python3 v41_layout_probe.py TREE packings FORMAT [--dspark] [--swa-pages N ...] [--span K]

TREE is a TokenSpeed checkout or `git archive` export with the V4.1 cache recipe tests
(test/runtime/test_deepseek_v41_cache.py's fixture recipe `_recipe`) and the layout planner
(tokenspeed.runtime.layers.attention.kv_cache.recipes.plan.pack); FORMAT a cache_format of its DeepseekV41Config
(`v41`, or `v41_e4m3` on a tree with r3-attn-e4m3's TOKENSPEED_DSV41_KV_E4M3 format). The recipe is that fixture's,
with the format, and with --dspark three DSpark draft stages (the served speculative configuration). The import
goes through this directory's stand-in (cpu_standin.install: the owner fixture's gfx950 platform, the stub Triton
driver, MI355X's memory for ServerArgs), so nothing opens a device.

strides: one line per field of layer 0's SWA cache and the global caches of layer 2 (ratio 2) and layer 20
  (ratio 1): `FORMAT dspark=BOOL FIELD page_stride_bytes=N`, the layout the recipe's own packing gives (what a
  bench case of a cache writer needs to match the served arena).
packings: for each --swa-pages N (default 1 2 3 4), every pinned packing {SWA N, ratio-2 R2, ratio-1 R1, tail T}
  with R2, R1, T within --span (default 10) below to 5 above the SWA pages' bytes over each group's payload that
  pack() accepts at the recipe's padding bound, ranked by the parent bytes a global token costs
  (parent / (R2 x 128) + parent / (R1 x 64)); prints the count and the best five.
Exit 2 on a usage error or a tree without the recipe or the format.
Tests: test_v41_layout_probe.py (V41_LAYOUT_TS_SRC=TREE adds the run on a tree).
From r3-attn-e4m3 (dsv41-mi355-dep8-top3 round 0003), which sized the E4M3 format's packing and its writer benches'
strides with it.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STRIDE_FIELDS = ("layer.0.swa", "layer.2.global_kv", "layer.20.global_kv")


def setup(tree: Path):
    """Import paths of TREE and the stand-in; returns the recipe test module."""
    for sub in ("tokenspeed-kernel/python", "tokenspeed-kernel-amd/python", "python", "test/runtime"):
        sys.path.insert(0, str(tree / sub))
    sys.path.insert(0, str(HERE))
    import os
    os.environ.setdefault("TS_KERNEL_TEST", str(tree / "tokenspeed-kernel/test"))
    import cpu_standin

    cpu_standin.install()
    cpu_standin.apply_triton_driver()
    cpu_standin.apply_platform(conftest=tree / "tokenspeed-kernel/test/conftest.py")
    import test_deepseek_v41_cache as t

    if not hasattr(t, "_recipe"):
        raise SystemExit(f"{tree}: test/runtime/test_deepseek_v41_cache.py has no _recipe fixture recipe")
    return t


def recipe_for(t, fmt: str, dspark: bool):
    """The fixture recipe with cache_format FMT (and three DSpark stages)."""
    from tokenspeed.runtime.layers.attention.configs.deepseek_v41 import DeepseekV41Config

    recipe = t._recipe("cpu")
    spec = recipe.attn_config.component(DeepseekV41Config)
    if not hasattr(spec, "cache_format"):
        raise SystemExit("the tree's DeepseekV41Config has no cache_format")
    recipe.attn_config = replace(recipe.attn_config, components=(replace(spec, cache_format=fmt),))
    if dspark:
        recipe.server_args.speculative_algorithm = "DSPARK"
        recipe.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace(dspark_num_stages=3))
    return recipe


def strides(r, pack) -> dict:
    """{field_id: page_stride_bytes} of STRIDE_FIELDS in the recipe's own packing."""
    groups = r.groups()
    layout = pack(groups, prefix_granularity=r.prefix_granularity, cache_blocks_per_lcm_block=r.packing(groups),
                  alignment=r.alignment, max_padding_fraction=r.max_padding_fraction)
    return {f.field_id: f.page_stride_bytes for f in layout.fields if f.field_id in STRIDE_FIELDS}


def packings(r, pack, group_ids, swa: int, span: int) -> list:
    """Accepted packings at SWA pages ``swa``, best first: (bytes a global token, parent bytes, r2, r1, tail).
    ``group_ids``: (swa, ratio-2, ratio-1, tail) group IDs."""
    groups = r.groups()
    payload = {s.group_id: sum(f.payload_bytes for f in fs) for s, fs in groups}
    g_swa, *others = group_ids
    plane0 = swa * payload[g_swa]
    ranges = [range(max(1, plane0 // payload[g] - span), plane0 // payload[g] + 6) for g in others]
    found = []
    for r2, r1, tail in itertools.product(*ranges):
        pins = {g_swa: swa, others[0]: r2, others[1]: r1, others[2]: tail}
        try:
            p = pack(groups, prefix_granularity=r.prefix_granularity, cache_blocks_per_lcm_block=pins,
                     alignment=r.alignment, max_padding_fraction=r.max_padding_fraction)
        except ValueError:
            continue
        per_token = p.lcm_block_bytes / (r2 * 128) + p.lcm_block_bytes / (r1 * 64)
        found.append((per_token, p.lcm_block_bytes, r2, r1, tail))
    return sorted(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree", type=Path)
    ap.add_argument("mode", choices=("packings", "strides"))
    ap.add_argument("format")
    ap.add_argument("--dspark", action="store_true", help="three DSpark draft stages (the served configuration)")
    ap.add_argument("--swa-pages", type=int, nargs="+", default=[1, 2, 3, 4], help="packings: SWA pages to pin")
    ap.add_argument("--span", type=int, default=10, help="packings: search below each group's even share")
    a = ap.parse_args(argv)
    if a.mode == "strides" and (a.swa_pages != [1, 2, 3, 4] or a.span != 10):
        ap.error("--swa-pages and --span apply to packings")
    if any(n < 1 for n in a.swa_pages) or a.span < 0:
        ap.error("--swa-pages must be positive and --span not negative")
    tree = a.tree.resolve()
    if not (tree / "test/runtime/test_deepseek_v41_cache.py").is_file():
        ap.error(f"{tree} has no test/runtime/test_deepseek_v41_cache.py")
    t = setup(tree)
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack

    try:
        r = recipe_for(t, a.format, a.dspark)
        r.groups()
    except (ValueError, TypeError) as error:
        ap.error(f"format {a.format}: {error}")
    if a.mode == "strides":
        for field, stride in strides(r, pack).items():
            print(f"{a.format} dspark={a.dspark} {field} page_stride_bytes={stride}")
        return 0
    from tokenspeed.runtime.layers.attention.deepseek_v41_geometry import (
        V41_COMPRESSOR_TAIL_GROUP_ID, V41_GLOBAL_R1_GROUP_ID, V41_GLOBAL_R2_GROUP_ID, V41_SWA_GROUP_ID)
    ids = (V41_SWA_GROUP_ID, V41_GLOBAL_R2_GROUP_ID, V41_GLOBAL_R1_GROUP_ID, V41_COMPRESSOR_TAIL_GROUP_ID)
    for swa in a.swa_pages:
        found = packings(r, pack, ids, swa, a.span)
        print(f"{a.format} dspark={a.dspark} swa_pages={swa}: {len(found)} packings within the padding bound")
        for per_token, parent, r2, r1, tail in found[:5]:
            print(f"  global token {per_token:.1f} parent bytes; parent {parent}; ratio-2 {r2}, ratio-1 {r1}, tail {tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
