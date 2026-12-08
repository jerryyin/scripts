#!/usr/bin/env python3
"""Gluon Petit's largest per-rank capacity per profile and EP size, what binds there, and the exchange's
physical device memory per GPU, from a TokenSpeed tree's own workspace layout code, with no GPU.

  board/no-gpu/no-gpu-run -- python3 petit_capacity_table.py --ts-src TREE [--capacity PROFILE:EP:TOKENS ...]

TREE is a TokenSpeed checkout or `git archive` export with upstream's (profile, world_size,
max_tokens_per_rank) tokenspeed_kernel.ops.moe.gluon._megamoe_config (main from #4071, a04b9012, on). The
import goes through the toolkit's tokenspeed/cpu-tests stand-in (cpu_standin.py: the platform of the owner
fixture mi350_platform and a stub Triton driver), so nothing opens a device.

First table, one row per profile of gluon._PROFILES and EP size of its world_sizes:
  largest      gluon._largest_max_tokens_per_rank, the largest per-rank capacity whose workspace fits
  binds_next   what refuses one 32-token block (MEGA_MOE_SORTED_TOKEN_BLOCK) above it: the area
               MegaMoeWorkspaceTooLarge names, or the solution id's 11-bit block count when largest is
               MEGA_MOE_MAX_TOKENS_PER_RANK
  physical     physical bytes per GPU at largest (below)
Second table, one row per --capacity PROFILE:EP:TOKENS: the physical bytes per GPU and their parts, or
`refused [<_megamoe_config's error>]` for a workspace the tree does not fit.
Physical bytes per GPU are what VmmSymmetricHeap.Allocate backs on each rank, from
petit_kernel.ops.mega_moe_workspace_info: its control (barrier) record and its receive slot, each
page-aligned (4096 bytes), the padding between the peers' slots and the private area, and the private area
page-aligned; the peers' slots are mapped, not backed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = 4096


def page(n: int) -> int:
    return -(-n // PAGE) * PAGE


def physical_bytes(info, ep: int) -> dict:
    """The bytes VmmSymmetricHeap.Allocate backs on one rank for a workspace of ``mega_moe_workspace_info``."""
    shared_end = info.rank_sym_buffer_base + ep * page(info.rank_slot_bytes)
    parts = {"slot_bytes": page(info.rank_slot_bytes), "local_bytes": page(info.local_bytes),
             "control_bytes": page(info.barrier_record_bytes), "padding_bytes": info.local_offset - shared_end}
    return {"physical_bytes_per_gpu": sum(parts.values()), **parts}


def refusals(pk) -> tuple:
    """What _megamoe_config raises for a workspace that does not fit: MegaMoeWorkspaceTooLarge where the tree has
    it (a ValueError naming the area), else a ValueError (e.g. upstream 579ca8fb's "exceeding 32-bit offsets")."""
    return (getattr(pk.ops, "MegaMoeWorkspaceTooLarge", ValueError), ValueError)


def binds_next(gluon, pk, profile, ep: int, largest: int) -> str:
    """What refuses the capacity one sorted-token block above ``largest``."""
    if largest >= pk.MEGA_MOE_MAX_TOKENS_PER_RANK:
        return f"solution id: at most {pk.MEGA_MOE_MAX_TOKENS_PER_RANK} tokens per rank (11-bit block count)"
    try:
        gluon._megamoe_config(profile, ep, largest + pk.MEGA_MOE_SORTED_TOKEN_BLOCK)
    except refusals(pk) as error:
        return str(error).split(": its ", 1)[-1]
    return "nothing: the next block fits (largest is not the largest)"


def physical(gluon, pk, profile, ep: int, tokens: int) -> dict:
    info = pk.ops.mega_moe_workspace_info(0, gluon._megamoe_config(profile, ep, tokens)._solution_id)
    return physical_bytes(info, ep)


def parse_capacity(spec: str, profiles: dict) -> tuple[str, int, int]:
    fields = spec.split(":")
    if len(fields) != 3 or not fields[1].isdigit() or not fields[2].isdigit():
        raise ValueError(f"--capacity {spec!r}: expected PROFILE:EP:TOKENS")
    if fields[0] not in profiles:
        raise ValueError(f"--capacity {spec!r}: the profiles are {', '.join(profiles)}")
    return fields[0], int(fields[1]), int(fields[2])


def tables(gluon, pk, specs: list[str]) -> list[str]:
    """The two tables' lines, from gluon (tokenspeed_kernel.ops.moe.gluon) and pk (its petit_kernel)."""
    profiles = {p.name: p for p in gluon._PROFILES}
    capacities = [parse_capacity(spec, profiles) for spec in specs]
    lines = ["profile ep largest binds_next physical_bytes_per_gpu_at_largest"]
    for name, profile in profiles.items():
        for ep in sorted(profile.world_sizes):
            largest = gluon._largest_max_tokens_per_rank(profile, ep)
            lines.append(f"{name} {ep} {largest} [{binds_next(gluon, pk, profile, ep, largest)}] "
                         f"{physical(gluon, pk, profile, ep, largest)['physical_bytes_per_gpu']}")
    lines.append("profile ep tokens physical_bytes_per_gpu slot_bytes local_bytes control_bytes padding_bytes")
    for name, ep, tokens in capacities:
        try:
            b = physical(gluon, pk, profiles[name], ep, tokens)
        except refusals(pk) as error:
            lines.append(f"{name} {ep} {tokens} refused [{error}]")
            continue
        lines.append(f"{name} {ep} {tokens} {b['physical_bytes_per_gpu']} {b['slot_bytes']} {b['local_bytes']} "
                     f"{b['control_bytes']} {b['padding_bytes']}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ts-src", required=True, type=Path)
    ap.add_argument("--capacity", action="append", default=[], metavar="PROFILE:EP:TOKENS",
                    help="also print the physical bytes per GPU at this capacity (repeatable)")
    a = ap.parse_args(argv)
    ts = a.ts_src.resolve()
    for sub in ("tokenspeed-kernel/python", "tokenspeed-kernel-amd/python", "python"):
        sys.path.insert(0, str(ts / sub))
    sys.path.insert(0, str(HERE.parent / "cpu-tests"))
    import cpu_standin  # the toolkit's tokenspeed/cpu-tests stand-in

    cpu_standin.apply_triton_driver()
    cpu_standin.apply_platform(conftest=ts / "tokenspeed-kernel/test/conftest.py")
    from tokenspeed_kernel.ops.moe import gluon

    if not hasattr(gluon, "_largest_max_tokens_per_rank"):
        raise SystemExit(f"{ts}: tokenspeed_kernel.ops.moe.gluon has no _largest_max_tokens_per_rank (upstream main "
                         "from #4071, a04b9012, on)")
    try:
        lines = tables(gluon, gluon._import_petit_kernel(), a.capacity)
    except ValueError as error:
        ap.error(str(error))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
