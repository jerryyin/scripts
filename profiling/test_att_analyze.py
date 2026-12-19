#!/usr/bin/env python3
"""Non-GPU unit tests for the ATT CSV reducer."""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import att_analyze


HEADER = "Codeobj,Vaddr,Instruction,Hitcount,Latency,Stall,Idle,Source\n"


def write_csv(body: str, header: str = HEADER) -> Path:
    path = Path(tempfile.mkdtemp()) / "stats.csv"
    path.write_text(header + body, encoding="utf-8")
    return path


def test_parse_and_explicit_loop_selection() -> None:
    path = write_csv(
        "7,4096,v_wmma_scale_f32,20,200,40,10,kernel.py:10\n"
        "7,4100,s_waitcnt,20,100,80,5,kernel.py:11\n"
        "7,4104,s_endpgm,1,10,0,0,kernel.py:12\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    categories, hitcount, coverage = att_analyze.analyze(records, 20)
    assert hitcount == 20
    assert categories["mfma"]["latency"] == 200
    assert categories["s_waitcnt"]["stall"] == 80
    assert 96.0 < coverage < 97.0


def test_barrier_hit_factor_counts_gfx950_loop_barriers() -> None:
    """gfx950's decoder reports each executed s_barrier twice: with --barrier-hit-factor 2 a barrier at twice the
    loop's hitcount joins the loop body (its latency and the coverage); the prologue barrier at 2 x 1 does not."""
    path = write_csv(
        "7,4000,s_barrier,2,50,50,0,k.py:1\n"
        "7,4096,v_mfma_scale_f32_16x16x128_f8f6f4,20,200,40,0,k.py:10\n"
        "7,4100,s_waitcnt vmcnt(0),20,100,80,0,k.py:11\n"
        "7,4104,s_barrier,40,300,300,0,k.py:12\n"
        "7,4108,s_endpgm,1,10,0,0,k.py:13\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    cats, hitcount, coverage = att_analyze.analyze(records)
    assert hitcount == 20 and "s_barrier" not in cats
    cats, hitcount, coverage = att_analyze.analyze(records, barrier_hit_factor=2)
    assert hitcount == 20 and cats["s_barrier"] == {"count": 1, "latency": 300, "stall": 300, "idle": 0}
    assert sum(c["latency"] for c in cats.values()) == 600
    assert abs(coverage - 100.0 * 600 / 660) < 1e-9
    assert att_analyze.in_loop(records[3], 20, 2) and not att_analyze.in_loop(records[0], 20, 2)


def test_malformed_row_is_not_silently_dropped() -> None:
    path = write_csv("7,not-an-address,v_add_f32,20,200,0,0,kernel.py:10\n")
    try:
        att_analyze.parse_att_csv(str(path))
    except ValueError as error:
        assert "malformed" in str(error)
        return
    raise AssertionError("malformed ATT row was silently accepted")


def test_missing_required_column_is_rejected() -> None:
    path = write_csv(
        "7,4096,v_add_f32,20,200,0,kernel.py:10\n",
        header="Codeobj,Vaddr,Instruction,Hitcount,Latency,Stall,Source\n",
    )
    try:
        att_analyze.parse_att_csv(str(path))
    except ValueError as error:
        assert "idle" in str(error)
        return
    raise AssertionError("ATT CSV with a missing column was accepted")


def test_code_object_selection_is_explicit_and_unambiguous() -> None:
    path = write_csv(
        "7,4096,v_add_f32,20,200,0,0,kernel.py:10\n"
        "8,4100,v_add_f32,20,100,0,0,kernel.py:11\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    try:
        att_analyze.select_code_object(records)
    except ValueError as error:
        assert "multiple Codeobj" in str(error)
    else:
        raise AssertionError("multiple code-object load IDs were silently combined")
    selected, code_object_id = att_analyze.select_code_object(records, 8)
    assert code_object_id == 8
    assert len(selected) == 1


def test_zero_stall_remains_zero_in_json_summary() -> None:
    categories = {"alu": {"count": 1, "latency": 10, "stall": 0, "idle": 0}}
    summary = att_analyze.json_summary(
        "stats.csv", "sample", categories, 5, 100.0, 7
    )
    assert summary["totals"]["stall"] == 0
    assert summary["totals"]["stall_rate_pct"] == 0.0
    assert summary["totals"]["latency_per_hitcount"] == 2.0


def test_gfx12_clause_and_wait_xcnt_are_not_other() -> None:
    path = write_csv(
        "7,4096,s_clause 0x3,20,200,40,10,kernel.py:10\n"
        "7,4100,s_wait_xcnt null,20,100,80,5,kernel.py:11\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    categories, hitcount, _coverage = att_analyze.analyze(records, 20)
    assert hitcount == 20
    assert categories["s_clause"]["latency"] == 200
    assert categories["s_waitcnt"]["stall"] == 80
    assert "other" not in categories


def test_gfx12_suffixed_alu_families_are_not_other() -> None:
    path = write_csv(
        "7,4096,v_mad_nc_i64_i32,20,200,40,10,kernel.py:10\n"
        "7,4100,v_dual_lshlrev_b32,20,100,20,5,kernel.py:11\n"
        "7,4104,v_pk_fma_f32,20,80,10,2,kernel.py:12\n"
        "7,4108,v_cvt_scale_pk8_f32_fp8,20,60,0,0,kernel.py:13\n"
        "7,4112,s_cselect_b32,20,40,0,0,kernel.py:14\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    categories, hitcount, _coverage = att_analyze.analyze(records, 20)
    assert hitcount == 20
    assert categories["alu"]["latency"] == 480
    assert "other" not in categories


def test_memory_and_lane_families_are_explicit() -> None:
    path = write_csv(
        "7,4096,s_load_dword,20,100,90,0,kernel.py:10\n"
        "7,4100,flat_load_dword,20,80,70,0,kernel.py:11\n"
        "7,4104,v_readlane_b32,20,40,0,0,kernel.py:12\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    categories, hitcount, _coverage = att_analyze.analyze(records, 20)
    assert hitcount == 20
    assert categories["scalar_load"]["latency"] == 100
    assert categories["flat_load"]["latency"] == 80
    assert categories["v_perm"]["latency"] == 40
    assert "other" not in categories


def test_gfx1250_tensor_and_wait_families_are_not_other() -> None:
    path = write_csv(
        "7,4096,tensor_load_to_lds,20,200,40,10,kernel.py:10\n"
        "7,4100,s_wait_tensorcnt 0x0,20,100,80,5,kernel.py:11\n"
        "7,4104,s_wait_alu { va_vdst: 0 },20,60,20,0,kernel.py:12\n"
        "7,4108,s_delay_alu instid0(VALU_DEP_1),20,40,0,0,kernel.py:13\n"
        "7,4112,v_div_scale_f32,20,30,0,0,kernel.py:14\n"
        "7,4116,global_prefetch_b8,20,20,0,0,kernel.py:15\n"
        "7,4120,s_set_vgpr_msb 0x1,20,10,0,0,kernel.py:16\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    categories, hitcount, _coverage = att_analyze.analyze(records, 20)
    assert hitcount == 20
    assert categories["tensor_load_to_lds"]["latency"] == 200
    assert categories["s_wait_tensorcnt"]["latency"] == 100
    assert categories["s_waitcnt"]["latency"] == 60
    assert categories["nop"]["latency"] == 40
    assert categories["alu"]["latency"] == 40
    assert categories["global_load"]["latency"] == 20
    assert "other" not in categories


def test_explicit_families_keep_stable_categories() -> None:
    already_classified = {
        "v_wmma_f32_16x16x16_f16": "mfma",
        "global_load_async_to_lds_b128": "buffer_load_lds",
        "global_load_b128": "global_load",
        "s_load_dwordx4": "scalar_load",
        "ds_read_b128": "ds_read",
        "s_waitcnt vmcnt(0)": "s_waitcnt",
        "s_wait_loadcnt 0x0": "s_wait_loadcnt",
        "s_wait_storecnt 0x0": "s_wait_storecnt",
        "s_wait_dscnt 0x0": "s_wait_dscnt",
        "s_wait_tensorcnt 0x0": "s_wait_tensorcnt",
        "s_clause 0x3": "s_clause",
        "v_perm_b32": "v_perm",
        "v_add_f32": "alu",
        "s_cbranch_scc1": "branch",
        "s_nop 0": "nop",
        "s_endpgm": "s_endpgm",
    }
    for instruction, expected in already_classified.items():
        assert att_analyze.categorize(instruction) == expected, instruction
        assert att_analyze.categorize(instruction) != "other", instruction


def test_gfx950_global_to_lds_copies_are_dma_not_buffer_load() -> None:
    """GLOBAL_TO_LDS_RULE: gfx950's decoder spells a buffer load into LDS with the plain mnemonic and an lds
    modifier (r2-mxfp8-att: 'buffer_load_dwordx4 ... lds'), and its global form global_load_lds_*; both are
    buffer_load_lds (DMA). Loads into registers keep buffer_load / global_load, and 'lds' in a comment is not one."""
    expected = {
        "buffer_load_dwordx4 v1, s[4:7], 0 offen lds": "buffer_load_lds",
        "buffer_load_dword v2, s[8:11], s3 offen offset:512 lds": "buffer_load_lds",
        "buffer_load_dword off, s[0:3], s4 lds sc0 nt": "buffer_load_lds",
        "BUFFER_LOAD_DWORDX4 v1, s[4:7], 0 offen LDS": "buffer_load_lds",
        "global_load_lds_dwordx4 v[2:3], off": "buffer_load_lds",
        "buffer_load_ubyte v7, v3, s[8:11], 0 offen": "buffer_load",
        "buffer_load_dwordx4 v[4:7], v1, s[0:3], 0 offen nt": "buffer_load",
        "buffer_load_dword v1, s[0:3], 0 offen ; lds": "buffer_load",
        "global_load_dwordx4 v[0:3], v[4:5], off": "global_load",
    }
    for instruction, category in expected.items():
        assert att_analyze.categorize(instruction) == category, instruction
    path = write_csv(
        '7,4096,"buffer_load_dwordx4 v1, s[4:7], 0 offen lds",20,300,250,0,k.py:10\n'
        '7,4100,"buffer_load_ubyte v7, v3, s[8:11], 0 offen",20,100,60,0,k.py:11\n'
        "7,4104,v_mfma_scale_f32_16x16x128_f8f6f4,20,200,40,0,k.py:12\n"
    )
    categories, hitcount, _coverage = att_analyze.analyze(att_analyze.parse_att_csv(str(path)))
    assert hitcount == 20
    assert categories["buffer_load_lds"] == {"count": 1, "latency": 300, "stall": 250, "idle": 0}
    assert categories["buffer_load"] == {"count": 1, "latency": 100, "stall": 60, "idle": 0}


def _stage_fixture() -> tuple[Path, Path]:
    """A two-function source file, a stage-rule file and a stats CSV whose Source stacks point into it."""
    tmp = Path(tempfile.mkdtemp())
    src = tmp / "kern.py"
    src.write_text(
        "def poll_flags():\n    pass\n    pass\n\n"
        "def split_stage():\n    pass\n    pass\n\n"
        "def kernel():\n    split_stage()\n    poll_flags()\n",
        encoding="utf-8",
    )
    rules = tmp / "stages.json"
    rules.write_text(
        '{"stages": [{"stage": "split", "frames": ["kern\\\\.py:split_stage:"]},'
        ' {"stage": "body", "frames": ["kern\\\\.py:kernel:"]}],'
        ' "sync": [{"frames": ["kern\\\\.py:poll_flags:"]}]}',
        encoding="utf-8",
    )
    body = (
        f'1,0,"; kernel",0,0,0,0,""\n'
        f'1,4,"global_load_dword v0, v1, s[0:1]",8,40,10,2,"{src}:6 -> {src}:10"\n'
        f'1,8,"s_waitcnt vmcnt(0)",8,400,390,0,"{src}:6 -> {src}:10"\n'
        f'1,12,"v_add_f32 v0, v0, v0",8,16,0,0,"{src}:7 -> {src}"\n'
        f'1,16,"s_waitcnt vmcnt(0)",8,800,800,0,"{src}:2 -> {src}:11"\n'
        f'1,20,"s_barrier",8,300,300,0,"{src}:3 -> {src}:11"\n'
        f'1,24,"s_endpgm",8,8,0,5,"{src}:10"\n'
        f'1,28,"s_nop 0",8,4,0,0,""\n'
    )
    return rules, write_csv(body)


def test_parse_frames_keeps_unknown_lines() -> None:
    assert att_analyze.parse_frames("/a/b.py:12 -> c.py:? -> k.py") == [
        ("/a/b.py", 12), ("c.py", None), ("k.py", None),
    ]
    assert att_analyze.parse_frames("") == []


def test_def_resolver_names_innermost_def() -> None:
    tmp_path = Path(tempfile.mkdtemp())
    src = tmp_path / "m.py"
    src.write_text("def outer():\n    def inner():\n        return 1\n    return inner\n", encoding="utf-8")
    resolver = att_analyze.DefResolver()
    assert resolver.name(str(src), 3) == "inner"
    assert resolver.name(str(src), 4) == "outer"
    assert resolver.name(str(src), None) == "?"
    assert resolver.name(str(tmp_path / "missing.py"), 1) == "?"
    remapped = att_analyze.DefResolver([("/elsewhere", str(tmp_path))])
    assert remapped.name("/elsewhere/m.py", 3) == "inner"


def test_stage_breakdown_splits_memory_sync_and_issue() -> None:
    rules_path, csv_path = _stage_fixture()
    rules = att_analyze.load_stage_rules(rules_path)
    records = att_analyze.parse_att_csv(str(csv_path))
    stages = att_analyze.stage_breakdown(records, rules, att_analyze.DefResolver(), top=2)
    assert list(stages) == ["split", "body", "unmapped"]
    split = stages["split"]
    # The inner frame names the stage even where the outer frame has no line.
    assert split["instructions"] == 3 and split["latency"] == 456
    assert split["memory_wait"] == 400 and split["issue"] == 56 and split["sync"] == 0
    body = stages["body"]
    # The poll function's wait and the barrier are synchronization, not memory waits.
    assert body["sync"] == 1100 and body["memory_wait"] == 0 and body["issue"] == 8
    assert body["top_stalls"][0]["stall"] == 800 and body["top_stalls"][0]["class"] == "sync"
    assert stages["unmapped"]["latency"] == 4


def test_stage_breakdown_top_mnemonics_by_latency() -> None:
    rules_path, csv_path = _stage_fixture()
    rules = att_analyze.load_stage_rules(rules_path)
    records = att_analyze.parse_att_csv(str(csv_path))
    plain = att_analyze.stage_breakdown(records, rules, att_analyze.DefResolver(), top=2)
    assert "top_mnemonics" not in plain["split"]
    stages = att_analyze.stage_breakdown(records, rules, att_analyze.DefResolver(), top=2, mnemonics=2)
    split = stages["split"]["top_mnemonics"]
    # The split stage runs s_waitcnt (400), global_load_dword (40) and v_add_f32 (16): 456 cycles.
    assert stages["split"]["latency"] == 456
    assert [(m["mnemonic"], m["instructions"], m["hits"], m["latency"]) for m in split] == [
        ("s_waitcnt", 1, 8, 400), ("global_load_dword", 1, 8, 40),
    ]
    assert split[0]["latency_pct"] == 100.0 * 400 / 456
    assert {k: v for k, v in stages["split"].items() if k != "top_mnemonics"} == plain["split"]


def test_stage_report_unchanged_without_mnemonics(capsys) -> None:
    rules_path, csv_path = _stage_fixture()
    rules = att_analyze.load_stage_rules(rules_path)
    records = att_analyze.parse_att_csv(str(csv_path))
    att_analyze.print_stage_report(att_analyze.stage_breakdown(records, rules, att_analyze.DefResolver(), top=2))
    plain = capsys.readouterr().out
    assert "mnemonics" not in plain and not plain.endswith("\n\n\n")
    att_analyze.print_stage_report(
        att_analyze.stage_breakdown(records, rules, att_analyze.DefResolver(), top=2, mnemonics=3)
    )
    extended = capsys.readouterr().out
    assert extended.startswith(plain)
    assert "split: idle 0.4% of latency; top mnemonics by latency" in extended
    assert "v_add_f32" in extended


def test_mnemonic_of() -> None:
    assert att_analyze.mnemonic_of("  S_WAITCNT vmcnt(0)") == "s_waitcnt"
    assert att_analyze.mnemonic_of("   ") == ""
    assert att_analyze.mnemonic_of("") == ""


def test_stage_rules_are_validated() -> None:
    bad = Path(tempfile.mkdtemp()) / "bad.json"
    bad.write_text('{"stages": [{"stage": "x", "frames": []}]}', encoding="utf-8")
    try:
        att_analyze.load_stage_rules(bad)
    except ValueError as error:
        assert "frames" in str(error)
    else:
        raise AssertionError("an empty frames list was accepted")


def test_wave_stage_cycles_cover_each_wave_lifetime() -> None:
    rules_path, _ = _stage_fixture()
    src = rules_path.with_name("kern.py")
    ui = rules_path.with_name("ui")
    ui.mkdir()
    code = [
        ["global_load_dword", 0, 0, f"{src}:6 -> {src}:10", 1, 4, 1, 0, 0, 0],
        ["s_waitcnt vmcnt(0)", 0, 1, f"{src}:2 -> {src}:11", 1, 16, 1, 0, 0, 0],
        ["s_endpgm", 0, 2, f"{src}:10", 1, 24, 1, 0, 0, 0],
    ]
    (ui / "code.json").write_text(json.dumps({"code": code}), encoding="utf-8")
    for name, begin, times in (("se0_sm0_sl0_wv0.json", 100, (110, 150, 400)),
                               ("se0_sm1_sl0_wv0.json", 120, (130, 140, 200))):
        instructions = [[t, 0, 0, 4, i] for i, t in enumerate(times)]
        wave = {"begin": begin, "end": times[-1] + 10, "instructions": instructions}
        (ui / name).write_text(json.dumps({"wave": wave}), encoding="utf-8")
    rules = att_analyze.load_stage_rules(rules_path)
    stages, waves = att_analyze.wave_stage_cycles(ui, rules, att_analyze.DefResolver())
    assert list(stages) == ["split", "body"]
    assert sorted(v[0] for v in stages["split"]) == [10, 40]
    assert sorted(v[0] for v in stages["body"]) == [70, 260]
    summary = att_analyze.wave_stage_summary(stages, waves)
    assert summary["split"]["first_start"] == 10 and summary["body"]["last_end"] == 310
    assert len(waves) == 2


def test_wave_timeline_runs_in_time_order_with_merge_and_min() -> None:
    rules_path, _ = _stage_fixture()
    src = rules_path.with_name("kern.py")
    ui = rules_path.with_name("ui")
    ui.mkdir()
    code = [
        ["global_load_dword", 0, 0, f"{src}:6 -> {src}:10", 1, 4, 1, 0, 0, 0],
        ["s_waitcnt vmcnt(0)", 0, 1, f"{src}:2 -> {src}:11", 1, 16, 1, 0, 0, 0],
        ["s_endpgm", 0, 2, f"{src}:10", 1, 24, 1, 0, 0, 0],
    ]
    (ui / "code.json").write_text(json.dumps({"code": code}), encoding="utf-8")
    # split 110-150, body 150-152 (short), split 152-160, body 160-400, end 410
    times, idx = (110, 150, 152, 160, 400), (0, 1, 0, 1, 2)
    wave = {"begin": 100, "end": 410, "instructions": [[t, 0, 0, 4, i] for t, i in zip(times, idx)]}
    (ui / "se0_sm0_sl0_wv0.json").write_text(json.dumps({"wave": wave}), encoding="utf-8")
    rules = att_analyze.load_stage_rules(rules_path)
    resolver = att_analyze.DefResolver()
    runs, lifetime = att_analyze.wave_timeline(ui, "se0_sm0_sl0_wv0", rules, resolver)
    assert lifetime == 310
    assert runs == [("split", 10, 40), ("body", 50, 2), ("split", 52, 8), ("body", 60, 250)]
    assert sum(r[2] for r in runs) == 300  # from the first issue to the wave's end
    runs, _ = att_analyze.wave_timeline(ui, "se0_sm0_sl0_wv0", rules, resolver, min_cycles=5)
    assert runs == [("split", 10, 50), ("body", 60, 250)]  # the 2-cycle body run joins the split run before it
    runs, _ = att_analyze.wave_timeline(ui, "se0_sm0_sl0_wv0", rules, resolver, merge=[("all", {"split", "body"})])
    assert runs == [("all", 10, 300)]


def test_timeline_options_are_checked() -> None:
    rules_path, csv_path = _stage_fixture()
    for argv in (["--timeline", "se0_sm0_sl0_wv0"], ["--timeline-min-us", "1"],
                 ["--waves", str(rules_path.parent), "--timeline", "se0_sm0_sl0_wv0", "--timeline-merge", "x"],
                 ["--waves", str(rules_path.parent), "--timeline", "nowave"]):
        saved = sys.argv
        sys.argv = ["att_analyze.py", str(csv_path), "--stages", str(rules_path), *argv]
        try:
            att_analyze.main()
        except SystemExit as exit_:
            assert exit_.code == 2
        else:
            raise AssertionError(f"accepted {argv}")
        finally:
            sys.argv = saved


def test_vmem_bursts_merge_a_cus_waves_by_class() -> None:
    ui = Path(tempfile.mkdtemp()) / "ui"
    ui.mkdir()
    code = [
        ["buffer_load_dword v1, s[0:3], 0 offen lds", 0, 0, "k.py:1", 1, 0, 1, 0, 0, 0],
        ["buffer_load_dwordx4 v2, s[0:3], 0 offen lds", 0, 1, "k.py:2", 1, 8, 1, 0, 0, 0],
        ["buffer_load_dwordx4 v[4:7], v3, s[4:7], 0 offen", 0, 2, "k.py:3", 1, 16, 1, 0, 0, 0],
        ["v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3]", 0, 3, "k.py:4", 1, 24, 1, 0, 0, 0],
    ]
    (ui / "code.json").write_text(json.dumps({"code": code}), encoding="utf-8")
    # CU se0: two waves; burst 1 = wave 0 at 100 (dword+lds), 104 (dwordx4+lds, waited 4), wave 1 at 102
    # (dwordx4+lds), then 130 (dwordx4+lds, waited 20); an MFMA at 150 is no load; burst 2 at 1000, 1010 (direct).
    w0 = [[100, 0, 0, 4, 0], [104, 0, 4, 4, 1], [150, 0, 0, 4, 3], [1000, 0, 0, 4, 2]]
    w1 = [[102, 0, 0, 4, 1], [130, 0, 20, 4, 1], [1010, 0, 6, 4, 2]]
    # CU se1: one wave, one burst of two direct loads.
    w2 = [[50, 0, 0, 4, 2], [60, 0, 0, 4, 2]]
    for name, inst in (("se0_sm0_sl0_wv0.json", w0), ("se0_sm1_sl0_wv0.json", w1), ("se1_sm0_sl0_wv0.json", w2)):
        wave = {"begin": 0, "end": 2000, "instructions": inst}
        (ui / name).write_text(json.dumps({"wave": wave}), encoding="utf-8")
    bursts = att_analyze.vmem_bursts(ui, gap=200)
    assert [(b["cu"], b["start"], b["issues"], b["span"], b["blocked"]) for b in bursts] == [
        ("se0", 100, 4, 30, 24), ("se0", 1000, 2, 10, 6), ("se1", 50, 2, 10, 0)]
    assert bursts[0]["classes"] == {"dword+lds": 1, "dwordx4+lds": 3}
    assert bursts[1]["classes"] == {"dwordx4": 2}
    # a gap of 20 splits the first burst at 104 -> 130 (26 cycles)
    assert [b["issues"] for b in att_analyze.vmem_bursts(ui, gap=20)] == [3, 1, 2, 2]
    rows = att_analyze.vmem_burst_summary(bursts)
    # most issues first (4 each here), then by composition
    assert [(r["signature"], r["bursts"], r["issues"], r["median_span"]) for r in rows] == [
        ("2 dwordx4", 2, 2, 10), ("3 dwordx4+lds + 1 dword+lds", 1, 4, 30)]
    assert [r["cycles_per_issue"] for r in rows] == [10.0, 10.0]
    assert att_analyze.vmem_class("buffer_load_ubyte v1, v2, s[0:3], 0 offen") == "ubyte"
    assert att_analyze.vmem_class("ds_read_b128 v[0:3], v4") == ""


def test_vmem_bursts_take_one_ui_dir_per_csv() -> None:
    csv_path = write_csv("1,4096,v_mfma_f32_16x16x32_bf16,10,100,0,0,k.py:1\n")
    saved = sys.argv
    sys.argv = ["att_analyze.py", str(csv_path), "--vmem-bursts", str(csv_path.parent), str(csv_path.parent)]
    try:
        att_analyze.main()
    except SystemExit as exit_:
        assert exit_.code == 2
    else:
        raise AssertionError("accepted two ui_output directories for one CSV")
    finally:
        sys.argv = saved


def test_waitcnt_counters_split_the_loop_waits() -> None:
    assert att_analyze.waitcnt_counters("s_waitcnt vmcnt(20) lgkmcnt(0)") == "vmcnt+lgkmcnt"
    assert att_analyze.waitcnt_counters("s_waitcnt lgkmcnt(14)") == "lgkmcnt"
    assert att_analyze.waitcnt_counters("s_waitcnt vmcnt(8)") == "vmcnt"
    assert att_analyze.waitcnt_counters("s_waitcnt 0") == "none"
    assert att_analyze.waitcnt_counters("s_wait_loadcnt 0x3") == "loadcnt"
    assert att_analyze.waitcnt_counters("s_barrier") == ""
    path = write_csv(
        "1,4096,s_waitcnt vmcnt(20) lgkmcnt(0),10,100,90,0,k.py:1\n"
        "1,4100,s_waitcnt lgkmcnt(3),10,40,30,0,k.py:2\n"
        "1,4104,s_waitcnt lgkmcnt(0),10,20,10,0,k.py:3\n"
        '1,4108,"v_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], v[0:3]",10,320,0,0,k.py:4\n'
        "1,4112,s_waitcnt vmcnt(0),1,500,500,0,k.py:5\n"
    )
    records = att_analyze.parse_att_csv(path)
    rows = att_analyze.waitcnt_breakdown(records, 10)
    assert rows == {"lgkmcnt": {"count": 2, "latency": 60, "stall": 40, "idle": 0},
                    "vmcnt+lgkmcnt": {"count": 1, "latency": 100, "stall": 90, "idle": 0}}


def test_mfma_regions_split_prologue_body_and_epilogue_per_wave() -> None:
    """MFMA_REGION_RULE: instructions before the first MFMA are the prologue, from the first to the last MFMA the
    body (a loop's instructions at their loop hitcount), after it the epilogue; latencies are per wave (the entry's
    hitcount), an unexecuted instruction is not counted, and a CSV without an MFMA is refused."""
    path = write_csv(
        "1,100,s_load_dwordx2 s[2:3] s[0:1] 0x0,4,40,0,0,k.py:1\n"
        "1,104,buffer_load_dword v1 v2 s[4:7] 0 offen lds,4,80,40,0,k.py:2\n"
        "1,108,v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15] v[0:7] v[8:15] a[0:15],32,640,320,0,k.py:3\n"
        "1,112,s_barrier,64,320,300,0,k.py:4\n"
        "1,116,v_mfma_scale_f32_32x32x64_f8f6f4 a[0:15] v[0:7] v[8:15] a[0:15],4,80,40,0,k.py:5\n"
        "1,120,s_nop 0,0,0,0,0,k.py:6\n"
        "1,124,buffer_store_dwordx4 v1 v[2:5] s[8:11] 0 offen,4,120,60,0,k.py:7\n"
        "1,128,s_endpgm,4,8,0,0,k.py:8\n"
    )
    records = att_analyze.parse_att_csv(str(path))
    res = att_analyze.mfma_regions(records)
    assert res["waves"] == 4
    assert res["mfma_per_wave"] == 9.0
    assert res["regions"]["prologue"]["latency_per_wave"] == 30.0
    assert res["regions"]["prologue"]["categories"] == {"buffer_load_lds": 20.0, "scalar_load": 10.0}
    assert res["regions"]["body"]["latency_per_wave"] == 260.0
    assert res["regions"]["body"]["categories"] == {"mfma": 180.0, "s_barrier": 80.0}
    assert res["regions"]["epilogue"]["latency_per_wave"] == 32.0
    assert res["regions"]["epilogue"]["categories"] == {"buffer_store": 30.0, "s_endpgm": 2.0}
    assert res["latency_per_wave"] == 322.0
    empty = att_analyze.parse_att_csv(str(write_csv("1,100,s_endpgm,4,8,0,0,k.py:8\n")))
    assert att_analyze.mfma_regions(empty) is None


def test_mfma_regions_flag_prints_and_writes_json(capsys) -> None:
    path = write_csv(
        "1,100,s_mov_b32 s0 0,2,10,0,0,k.py:1\n"
        "1,104,v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3] v[4:11] v[12:19] v[0:3],20,400,100,0,k.py:2\n"
        "1,108,buffer_store_dwordx4 v1 v[2:5] s[8:11] 0 offen,2,30,0,0,k.py:3\n"
    )
    out = Path(tempfile.mkdtemp()) / "regions.json"
    argv = sys.argv
    sys.argv = ["att_analyze.py", str(path), "--mfma-regions", "--json-out", str(out)]
    try:
        att_analyze.main()
    finally:
        sys.argv = argv
    printed = capsys.readouterr().out
    assert "per wave by region" in printed and "epilogue" in printed
    summary = json.loads(out.read_text(encoding="utf-8"))["captures"][0]["mfma_regions"]
    assert summary["waves"] == 2
    assert summary["regions"]["body"]["latency_per_wave"] == 200.0
    assert summary["regions"]["epilogue"]["categories"] == {"buffer_store": 15.0}
    assert summary["rule"] == att_analyze.MFMA_REGION_RULE


def _kernel_csv(kernel_instructions: int) -> Path:
    """One kernel's capture: kernel_instructions run once a wave (4 waves, the first at the lowest Vaddr), a K loop
    of 3 instructions runs 4 times a wave (16 hits), its s_barrier counted twice (32)."""
    rows = [f"7,{4096 + 4 * i},v_add_u32,4,10,1,0,k.py:1" for i in range(kernel_instructions)]
    rows += ["7,8192,v_mfma_f32_16x16x32_f8f6f4,16,400,40,0,k.py:2", "7,8196,s_waitcnt,16,300,200,0,k.py:3",
             "7,8200,s_cbranch_scc1,16,20,0,0,k.py:4", "7,8204,s_barrier,32,50,10,0,k.py:5"]
    return write_csv("\n".join(rows) + "\n")


def _run_main(capsys, *argv):
    saved = sys.argv
    sys.argv = ["att_analyze.py", *map(str, argv)]
    try:
        att_analyze.main()
    finally:
        sys.argv = saved
    return capsys.readouterr()


def test_loop_region_is_printed_and_pinned(capsys, tmp_path) -> None:
    """LOOP_REGION_RULE (one kernel's captures on two trees can select the whole kernel on one and its loop on the
    other, with no word): the choice is printed on stderr
    with the first instruction's hitcount, auto's choice of the whole kernel beside a loop is a warning naming the
    loop, and --loop-region loop / kernel select the same region on both trees; stdout is the report as before."""
    old, new = _kernel_csv(13), _kernel_csv(11)  # 13 x 4 = 52 > 3 x 16 = 48 > 11 x 4 = 44
    auto = _run_main(capsys, old, new, "--labels", "old", "new", "--json-out", tmp_path / "auto.json")
    assert "Loop hitcount: 4  |  Instructions per iteration: 13" in auto.out
    assert "Loop hitcount: 16  |  Instructions per iteration: 3" in auto.out
    assert ("att_analyze.py: old: hitcount 4 (13 instructions) by --loop-region auto: whole kernel (the first "
            "instruction's hitcount); first instruction 4 hits; others (hitcount x instructions) 16 x 3, 32 x 1") in auto.err
    assert ("att_analyze.py: old: warning: the selected region holds the kernel's first instruction (the whole kernel, "
            "13 instructions), not a loop; the largest loop region is hitcount 16 (3 instructions): --loop-region loop "
            "selects it") in auto.err
    assert "att_analyze.py: new: hitcount 16 (3 instructions) by --loop-region auto: loop: 4 hits per" in auto.err
    assert "new: warning" not in auto.err
    sel = [c["loop_selection"] for c in json.loads((tmp_path / "auto.json").read_text())["captures"]]
    assert [(x["hitcount"], x["first_instruction_hitcount"], "warning" in x) for x in sel] == [(4, 4, True), (16, 4, False)]
    pinned = _run_main(capsys, old, new, "--labels", "old", "new", "--loop-region", "loop")
    assert pinned.out.count("Loop hitcount: 16  |  Instructions per iteration: 3") == 2 and "warning" not in pinned.err
    kernel = _run_main(capsys, old, new, "--labels", "old", "new", "--loop-region", "kernel")
    assert "Loop hitcount: 4  |  Instructions per iteration: 13" in kernel.out
    assert "Loop hitcount: 4  |  Instructions per iteration: 11" in kernel.out
    # pinning by number is as before; the two ways together are refused, and a loop where there is none
    assert _run_main(capsys, old, "--loop-hitcount", "16").out == _run_main(capsys, old, "--loop-region", "loop").out
    for argv in ((old, "--loop-hitcount", "16", "--loop-region", "loop"),
                 (write_csv("7,4096,v_add_u32,4,10,1,0,k.py:1\n7,4100,s_endpgm,4,1,0,0,k.py:2\n"), "--loop-region", "loop")):
        try:
            _run_main(capsys, *argv)
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError(argv)
    assert "the kernel has no loop region" in capsys.readouterr().err


def test_script_mode_skips_the_pytest_fixture_tests(tmp_path) -> None:
    """r3-promote-tk3: `python3 test_att_analyze.py` stopped with TypeError at the first test taking a pytest fixture
    (capsys); script mode now runs every test without parameters, names each fixture test it skips, and exits 0. (This
    test takes tmp_path, so the script run below skips it rather than starting itself again.)"""
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True, cwd=tmp_path,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert done.returncode == 0, done.stderr[-2000:]
    assert "  SKIP  test_stage_report_unchanged_without_mnemonics (pytest fixtures: capsys)" in done.stdout
    assert "  SKIP  test_script_mode_skips_the_pytest_fixture_tests (pytest fixtures: tmp_path)" in done.stdout
    last = done.stdout.strip().splitlines()[-1]
    assert re.fullmatch(r"(\d+)/\1 passed, \d+ skipped \(pytest fixtures: run under pytest\)", last), last


def main() -> None:
    tests = sorted(
        (
            value
            for name, value in globals().items()
            if name.startswith("test_") and callable(value)
        ),
        key=lambda test: test.__name__,
    )
    ran = 0
    for test in tests:
        fixtures = list(inspect.signature(test).parameters)
        if fixtures:  # a pytest fixture (capsys, tmp_path): only pytest provides it
            print(f"  SKIP  {test.__name__} (pytest fixtures: {', '.join(fixtures)})")
            continue
        test()
        ran += 1
        print(f"  PASS  {test.__name__}")
    print(f"\n{ran}/{ran} passed, {len(tests) - ran} skipped (pytest fixtures: run under pytest)")


if __name__ == "__main__":
    main()


def test_loop_region_rule_names_no_campaign_request() -> None:
    """LOOP_REGION_RULE goes into --json-out's selection record: the method only, no request or run's numbers."""
    assert not re.search(r"\b(?:r\d+|c\d+)-[a-z][a-z0-9-]*\b|\d,\d{3}", att_analyze.LOOP_REGION_RULE)
