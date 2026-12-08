#!/usr/bin/env python3
"""Device-free tests of petit_capacity_table.py on stand-ins of TokenSpeed's gluon module and petit_kernel."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import petit_capacity_table as pct


class TooLarge(ValueError):
    pass


def info(slot=5000, local=9000, barrier=100, ep=8, padding=4096):
    """A mega_moe_workspace_info: per-rank barriers, then ep page-aligned slots, padding, the local area."""
    base = ep * pct.page(barrier)
    return SimpleNamespace(barrier_record_bytes=barrier, rank_sym_buffer_base=base, rank_slot_bytes=slot,
                           local_offset=base + ep * pct.page(slot) + padding, local_bytes=local)


def stand_ins(largest: dict, too_large=TooLarge):
    """gluon with two profiles; _megamoe_config refuses past largest[(name, ep)] with the area named after ': its '."""
    profiles = (SimpleNamespace(name="dsv41_flash", world_sizes=frozenset({8, 4})),
                SimpleNamespace(name="dsv41_flash_dspark", world_sizes=frozenset({8})))

    def config(profile, ep, tokens):
        if tokens > largest[(profile.name, ep)]:
            raise too_large(f"MegaMoE workspace for {tokens} tokens: its local area take 4295477436 bytes")
        return SimpleNamespace(_solution_id=(profile.name, ep, tokens))

    gluon = SimpleNamespace(_PROFILES=profiles, _megamoe_config=config,
                            _largest_max_tokens_per_rank=lambda profile, ep: largest[(profile.name, ep)])
    ops = SimpleNamespace(mega_moe_workspace_info=lambda rank, sid: info(slot=sid[2] * 10, ep=sid[1]))
    if too_large is not ValueError:
        ops.MegaMoeWorkspaceTooLarge = too_large
    pk = SimpleNamespace(MEGA_MOE_MAX_TOKENS_PER_RANK=65504, MEGA_MOE_SORTED_TOKEN_BLOCK=32, ops=ops)
    return gluon, pk


def test_physical_bytes_back_own_slot_control_padding_and_local_only():
    b = pct.physical_bytes(info(), 8)
    assert b == {"physical_bytes_per_gpu": 8192 + 12288 + 4096 + 4096, "slot_bytes": 8192, "local_bytes": 12288,
                 "control_bytes": 4096, "padding_bytes": 4096}
    assert pct.physical_bytes(info(padding=0, ep=4), 4)["padding_bytes"] == 0


def test_tables_rows_binds_and_capacities():
    gluon, pk = stand_ins({("dsv41_flash", 4): 65504, ("dsv41_flash", 8): 61664, ("dsv41_flash_dspark", 8): 5280})
    lines = pct.tables(gluon, pk, ["dsv41_flash:8:32768", "dsv41_flash:8:61696"])
    assert lines[0] == "profile ep largest binds_next physical_bytes_per_gpu_at_largest"
    # one row per profile and EP size, in EP order; the 11-bit block count binds at 65504
    assert lines[1] == ("dsv41_flash 4 65504 [solution id: at most 65504 tokens per rank (11-bit block count)] "
                        f"{pct.physical_bytes(info(slot=655040, ep=4), 4)['physical_bytes_per_gpu']}")
    assert lines[2].startswith("dsv41_flash 8 61664 [local area take 4295477436 bytes] ")
    assert lines[3].startswith("dsv41_flash_dspark 8 5280 [local area take ")
    assert lines[4] == "profile ep tokens physical_bytes_per_gpu slot_bytes local_bytes control_bytes padding_bytes"
    b = pct.physical_bytes(info(slot=327680), 8)
    assert lines[5] == (f"dsv41_flash 8 32768 {b['physical_bytes_per_gpu']} {b['slot_bytes']} {b['local_bytes']} "
                        f"{b['control_bytes']} {b['padding_bytes']}")
    assert lines[6].startswith("dsv41_flash 8 61696 refused [MegaMoE workspace for 61696 tokens")
    assert len(lines) == 7


def test_a_tree_without_the_named_refusal_raises_value_error():
    # upstream 579ca8fb: _megamoe_config raises a plain ValueError ("exceeding 32-bit offsets")
    gluon, pk = stand_ins({("dsv41_flash", 4): 7808, ("dsv41_flash", 8): 2624, ("dsv41_flash_dspark", 8): 5280},
                          too_large=ValueError)
    lines = pct.tables(gluon, pk, ["dsv41_flash:8:32768"])
    assert lines[2].startswith("dsv41_flash 8 2624 [local area take ")
    assert lines[-1].startswith("dsv41_flash 8 32768 refused [")


def test_bad_capacity_specs():
    gluon, pk = stand_ins({("dsv41_flash", 4): 1, ("dsv41_flash", 8): 1, ("dsv41_flash_dspark", 8): 1})
    for spec in ("dsv41_flash:8", "dsv41_flash:eight:32", "nosuch:8:32"):
        with pytest.raises(ValueError, match="--capacity"):
            pct.tables(gluon, pk, [spec])
