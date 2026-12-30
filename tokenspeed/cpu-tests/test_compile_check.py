import importlib.util
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("compile_check", HERE / "compile_check.py")
pcc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pcc)

ASM_A = """\t.text
\t.file\t1 "/a/tree/mega_moe" "k.py"
k:
\t.loc\t1 695 0 prologue_end ; k.py:695:0
\ts_load_dwordx2 s[0:1], s[0:1], 0x0 ; comment
\tv_add_f32_e32 v1, v2, v3
.Lfunc_end0:
\t.size\tk, .Lfunc_end0-k
"""
ASM_B = ASM_A.replace("/a/tree", "/another/tree").replace("695", "723")


def test_instructions_drop_directives_paths_and_comments():
    assert pcc.instructions(ASM_A) == ["s_load_dwordx2 s[0:1], s[0:1], 0x0", "v_add_f32_e32 v1, v2, v3"]


def test_compare_ignores_paths_and_lines_but_not_code():
    assert pcc.compare(ASM_A, ASM_B)["identical"]
    assert not pcc.compare(ASM_A, ASM_B.replace("v_add_f32_e32", "v_mul_f32_e32"))["identical"]


def test_cli_compare_exit_code(tmp_path):
    a, b = tmp_path / "a.s", tmp_path / "b.s"
    a.write_text(ASM_A)
    b.write_text(ASM_B)
    assert pcc.main(["compare", str(a), str(b)]) == 0
    b.write_text(ASM_B + "\ts_endpgm\n")
    assert pcc.main(["compare", str(a), str(b)]) == 1


def test_cli_compare_diff_prints_the_differing_instruction_lines(tmp_path, capsys):
    a, b = tmp_path / "a.s", tmp_path / "b.s"
    a.write_text(ASM_A)
    b.write_text(ASM_B)
    assert pcc.main(["compare", "--diff", str(a), str(b)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == []
    b.write_text(ASM_B.replace("v_add_f32_e32 v1, v2, v3", "v_add_f32_e32 v1, v2, v4"))
    assert pcc.main(["compare", "--diff", str(a), str(b)]) == 1
    assert capsys.readouterr().out.splitlines()[1:] == ["-v_add_f32_e32 v1, v2, v3", "+v_add_f32_e32 v1, v2, v4"]
    assert pcc.diff_lines(ASM_A, ASM_B) == []


def test_cli_compare_dirs_pairs_listings_by_name(tmp_path, capsys):
    old, new = tmp_path / "old", tmp_path / "new"
    for root, asm in ((old, ASM_A), (new, ASM_B)):
        (root / "OFF").mkdir(parents=True)
        (root / "OFF" / "t.0.k.s").write_text(asm)
        (root / "x.0.k.s").write_text(asm)
    assert pcc.main(["compare-dirs", str(old), str(new)]) == 0
    assert capsys.readouterr().out == "compared 2, identical 2, differ 0, only-old 0, only-new 0\n"
    (new / "x.0.k.s").write_text(ASM_B + "\ts_endpgm\n")
    (old / "gone.0.k.s").write_text(ASM_A)
    (new / "notes.txt").write_text("not a listing")
    assert pcc.main(["compare-dirs", str(old), str(new)]) == 1
    assert capsys.readouterr().out == ("differ x.0.k.s\nonly-old gone.0.k.s\n"
                                       "compared 2, identical 1, differ 1, only-old 1, only-new 0\n")


# A kernel with a tl.device_assert as Triton lowers it (ASSERT_SITE_RULE): __triton_assert_fail with the message's
# bytes folded into immediates ("/b/t" of the source path, "2018" its line) and the kernel's block that calls it with
# the message's length
ASM_ASSERT = """\t.text
\t.type\t__triton_assert_fail,@function
__triton_assert_fail:
\tv_mov_b32_e32 v1, 0x742f622f
\tv_mov_b32_e32 v0, 0x38313032
\tv_mov_b32_e32 v3, 10
\ts_setpc_b64 s[30:31]
\t.type\tk,@function
k:
\t.loc\t2 2018 5 ; triton.py:2018:5
\ts_cbranch_scc1 .LBB1_2
\tv_add_f32_e32 v1, v2, v3
\ts_endpgm
.LBB1_2:
\ts_add_u32 s4, s4, __triton_assert_fail@rel32@lo+4
\tv_mov_b32_e32 v2, 0x160
\ts_swappc_b64 s[30:31], s[4:5]
"""
ASM_ASSERT_H = (ASM_ASSERT.replace("0x742f622f", "0x742f682f").replace("0x38313032", "0x35343132")
                .replace("2018", "2145").replace("v_mov_b32_e32 v2, 0x160", "v_bfrev_b32_e32 v2, 4.0"))


def test_compare_tells_an_assert_sites_path_and_line_from_code(tmp_path, capsys):
    """Two listings that differ only in a device_assert message's source path and line (r3-offpath's q_norm_swa and
    swa_rope_scatter: "differ" before) are same-but-assert-site, never identical; any other difference is still
    differ: an immediate that is no message text in __triton_assert_fail, a constant outside the assert path, another
    instruction in the calling block."""
    old, new = tmp_path / "old", tmp_path / "new"
    for root, asm, site in ((old, ASM_A, ASM_ASSERT), (new, ASM_B, ASM_ASSERT_H)):
        root.mkdir()
        (root / "same.s").write_text(asm)
        (root / "q_norm_swa.s").write_text(site)
    assert pcc.main(["compare", str(old / "q_norm_swa.s"), str(new / "q_norm_swa.s")]) == 1
    assert capsys.readouterr().out.startswith("identical=False verdict=same-but-assert-site assert_site_lines=3 ")
    assert pcc.main(["compare-dirs", str(old), str(new)]) == 1
    assert capsys.readouterr().out == ("same-but-assert-site q_norm_swa.s\n"
                                       "compared 2, identical 1, same-but-assert-site 1, differ 0, only-old 0, "
                                       "only-new 0\n")
    r = pcc.compare(ASM_ASSERT, ASM_ASSERT_H)
    assert (r["identical"], r["verdict"], r["assert_site_lines"]) == (False, "same-but-assert-site", 3)
    assert pcc.compare(ASM_ASSERT, ASM_ASSERT)["verdict"] == "identical"
    for other in (ASM_ASSERT_H.replace("0x35343132", "0x35340132"),  # a byte that is no text
                  ASM_ASSERT_H.replace("v_add_f32_e32 v1, v2, v3", "v_add_f32_e32 v1, v2, 0x3f800000"),
                  ASM_ASSERT_H.replace("v_bfrev_b32_e32 v2, 4.0", "v_add_f32_e32 v2, v2, v3"),
                  ASM_ASSERT_H + "\ts_endpgm\n"):
        assert pcc.compare(ASM_ASSERT, other)["verdict"] == "differ"


def test_usage_describes_every_kernel_choice():
    table = [line.split("  ")[1] for line in pcc.__doc__.splitlines() if line.startswith("  ") and line[2] != " "]
    named = {k.strip(" ,") for row in table for k in row.split(", ")}
    assert set(pcc.KERNELS) <= named, set(pcc.KERNELS) - named


def test_compile_names_the_tokenspeed_it_needs():
    class UpstreamTest:  # the owner test module of a TokenSpeed without _megamoe_config
        __file__ = "test_gluon_petit.py"
    with pytest.raises(SystemExit, match="46671ec2c"):
        pcc.require_megamoe_config(UpstreamTest)
    UpstreamTest._megamoe_config = object()
    pcc.require_megamoe_config(UpstreamTest)



def test_megamoe_config_takes_either_tokenspeed_form():
    calls = []

    class Branch:  # TokenSpeed 46671ec2c: _megamoe_config(petit_kernel, profile, world_size, max_tokens_per_rank)
        @staticmethod
        def _megamoe_config(petit_kernel, profile, world_size, max_tokens_per_rank):
            calls.append(("branch", petit_kernel, profile, world_size, max_tokens_per_rank))

    class Upstream:  # upstream main from #4071: _megamoe_config(profile, world_size, max_tokens_per_rank)
        @staticmethod
        def _megamoe_config(profile, world_size, max_tokens_per_rank):
            calls.append(("upstream", profile, world_size, max_tokens_per_rank))

    pcc.megamoe_config(Branch, "pk", "prof", 8, 32768)
    pcc.megamoe_config(Upstream, "pk", "prof", 8, 32768)
    assert calls == [("branch", "pk", "prof", 8, 32768), ("upstream", "prof", 8, 32768)]


def test_stage1_tiles_are_kernels_m64_and_w8():
    assert pcc.STAGE1_TILES == {"m32": (False, False), "m64w4": (True, False), "m64w8": (True, True)}


def test_petit_options_apply_to_petit_kernels_only(tmp_path):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["mxfp8_decode", "--mnk", "6,5120,4096", "--ep", "8"], ["dsv41_selected", "--capacity", "1024"],
                 ["a4w4_ep_finalize", "--ep", "4"], ["stage2", "--stage1-tile", "m64w8"],
                 ["combine", "--stage1-tile", "m32"], ["stage1", "--ep", "6"], ["stage1", "--capacity", "0"],
                 ["stage1", "--stage1-tile", "m64"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)
    assert set(pcc.PETIT_KERNELS) == {"stage1", "stage1_n128", "stage1_bf16", "stage1_fused", "stage1_fused_combine",
                                      "stage2", "stage2_n128", "stage2_m64", "combine", "combine_residual",
                                      "trace_ping"}
    # the fused launches are stage-1 kernels: they take --stage1-tile, and their Kernels switches are TokenSpeed's
    assert pcc.PETIT_VARIANTS["stage1_fused"] == {"fuse_stage2": True}
    assert pcc.PETIT_VARIANTS["stage1_fused_combine"] == {"fuse_stage2": True, "fuse_combine": True}
    for kernel in ("stage1_fused", "stage1_fused_combine"):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--stage1-tile", "m64"])


def test_petit_launch_needs_rows_and_takes_input_bf16_alone(tmp_path):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["petit_launch", "--ep", "8"], ["stage1", "--input-bf16"],
                 ["petit_launch", "--rows", "466", "--stage1-tile", "m64w8"],
                 ["petit_launch", "--rows", "466", "--pipelined-dispatch"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)
    assert "petit_launch" in pcc.KERNELS and "petit_launch" not in pcc.PETIT_KERNELS
    assert pcc.PETIT_LAUNCH_STAGES[-1] == "MegaMoECombine"
    # every stage-1 launch (the early stage two's among them) is recorded before stage two
    stages = pcc.PETIT_LAUNCH_STAGES
    assert stages.index("MegaMoEStage1Early") < stages.index("MegaMoEStage2")


@pytest.mark.parametrize("bf16,first,group,warps,prompt,expected", [
    (True, "MegaMoEStage1", 64, 8, False, "m64_w8"),
    (False, "MegaMoEStage12Combine", 64, 8, True, "m128_w8_fused_prompt"),
    (False, "MegaMoEStage12Combine", 64, 8, False, "m64_w8"),
    (False, "MegaMoEStage1", 128, 8, False, "m128_w8"),
    (False, "MegaMoEStage1Early", 64, 8, False, "m64_w8"),
    (False, "MegaMoEStage12", 64, 4, False, "m64_w4"),
    (True, "MegaMoEStage1", 32, 4, False, "m32"),
    (False, "MegaMoEStage1", None, 8, False, "unknown"),
])
def test_petit_launch_reports_first_warmup_tile(monkeypatch, bf16, first, group, warps, prompt, expected):
    """The packed tile query predicts fusion even for BF16. Decode can use the same launch name as fused prompt."""
    pytest.importorskip("torch")
    from dataclasses import dataclass
    from types import SimpleNamespace

    streams = SimpleNamespace(native_stream=None)
    monkeypatch.setitem(sys.modules, "lib", SimpleNamespace(streams=streams))
    monkeypatch.setitem(sys.modules, "lib.streams", streams)

    @dataclass(init=False)
    class Params(SimpleNamespace):
        input_bf16: bool = False

    stage1 = SimpleNamespace(Config=SimpleNamespace(kGroupM=group))
    if prompt:
        stage1.PromptInput = SimpleNamespace(kGroupM=128)

    def invoke(params, compile_only):
        assert compile_only and params.input_bf16 == bf16
        getattr(mod, first).warmup(params.input_tokens, stage1, num_warps=warps)
        if first != "MegaMoEStage12Combine":
            mod.MegaMoECombine.warmup(object(), num_warps=8)
        return 0

    adapter = SimpleNamespace(Config=SimpleNamespace(kHiddenSize=8, kComputeHiddenSize=8, kInterDim=16), Invoke=invoke)
    jit = SimpleNamespace(warmup=lambda *args, **kw: SimpleNamespace(asm={"amdgcn": ASM_A}))
    mod = SimpleNamespace(_MegaMoESolution=lambda sid: adapter, MegaMoEParams=Params, MegaMoELiveRows=None,
                          MegaMoEStage1Tile=lambda sid, rows: "m128_w8_fused_prompt", MegaMoECombine=jit)
    setattr(mod, first, jit)
    config = SimpleNamespace(_solution_id_for_tokens=lambda rows: 1)
    asm, info = pcc._compile_petit_launch(mod, config, 8, 32768, 32768, input_bf16=bf16)
    assert asm == ASM_A and info["launches"].startswith(first + ":")
    assert info["stage1_tile"] == expected


def test_petit_launch_asm_dir_writes_every_launch(tmp_path, monkeypatch, capsys):
    """--asm-dir (petit_launch only) writes each launch's listing as DIR/<launch name>.s, a repeated name numbered
    from its second launch (PETIT_LAUNCH_LISTING_RULE); --asm-out keeps the first launch's; the listings stay off the
    info line."""
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage1", "--asm-dir", str(tmp_path / "d")])
    assert pcc.petit_launch_listings([("MegaMoEStage1", "a"), ("MegaMoEStage2", "b"), ("MegaMoEStage2", "c")]) == {
        "MegaMoEStage1.s": "a", "MegaMoEStage2.s": "b", "MegaMoEStage2-2.s": "c"}
    seen = []

    def fake_compile(ts_src, kernel, *args, **kw):
        seen.append(kw["petit_launch"])
        return ASM_A, {"kernel": kernel, "launch_compile_s": "MegaMoEStage1:1.0,MegaMoECombine:0.1",
                       "listings": pcc.petit_launch_listings([("MegaMoEStage1", ASM_A), ("MegaMoECombine", ASM_B)])}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    out = tmp_path / "launches"
    assert pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "petit_launch", "--rows", "466",
                     "--asm-out", str(tmp_path / "first.s"), "--asm-dir", str(out)]) == 0
    assert seen == [{"rows": 466, "input_bf16": False}]
    assert sorted(p.name for p in out.iterdir()) == ["MegaMoECombine.s", "MegaMoEStage1.s"]
    assert (out / "MegaMoECombine.s").read_text() == ASM_B and (tmp_path / "first.s").read_text() == ASM_A
    assert capsys.readouterr().out == "kernel=petit_launch launch_compile_s=MegaMoEStage1:1.0,MegaMoECombine:0.1\n"


def test_force_decode_mode_parses_mode_rows_words():
    """DECODE_MODES_FORCED_RULE's words: MODE=ROWS, MODE one of the four, ROWS a non-negative integer, once each."""
    assert pcc.parse_forced_decode_modes(None) == {} and pcc.parse_forced_decode_modes([]) == {}
    assert pcc.parse_forced_decode_modes(["logical_inter=0", "fused_stage2=512"]) == {"logical_inter": 0,
                                                                                    "fused_stage2": 512}
    assert pcc.forced_decode_modes_label({"logical_inter": 0, "fused_stage2": 512}) == "fused_stage2=512;logical_inter=0"
    assert pcc.forced_decode_modes_label({}) == pcc.forced_decode_modes_label(None) == ""
    for words, msg in ((["fused_stage2"], "expected MODE=ROWS"), (["fuse_stage2=4"], "MODE is one of"),
                       (["fused_stage2=-1"], "non-negative integer"), (["fused_stage2=x"], "non-negative integer"),
                       (["fused_stage2=1.5"], "non-negative integer"), (["fused_stage2="], "non-negative integer"),
                       (["fused_stage2=1", "fused_stage2=2"], "given twice")):
        with pytest.raises(ValueError, match=msg):
            pcc.parse_forced_decode_modes(words)


def test_force_decode_mode_applies_to_petit_launch_only(tmp_path, monkeypatch):
    """--force-decode-mode reaches compile_kernel's petit_launch keywords as forced_decode_modes, only when given;
    it is refused on another kernel and for a malformed word."""
    seen = []

    def fake_compile(ts_src, kernel, *args, **kw):
        seen.append(kw["petit_launch"])
        return ASM_A, {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    assert pcc.main(base + ["petit_launch", "--rows", "466", "--force-decode-mode", "fused_stage2=512",
                            "--force-decode-mode", "logical_inter=0"]) == 0
    assert pcc.main(base + ["petit_launch", "--rows", "466"]) == 0
    assert seen == [{"rows": 466, "input_bf16": False, "forced_decode_modes": {"fused_stage2": 512, "logical_inter": 0}},
                    {"rows": 466, "input_bf16": False}]
    for argv in (["stage1", "--force-decode-mode", "fused_stage2=1"],
                 ["petit_launch", "--rows", "466", "--force-decode-mode", "fused_stage2=-1"],
                 ["petit_launch", "--rows", "466", "--force-decode-mode", "hot=1"],
                 ["petit_launch", "--rows", "466", "--force-decode-mode", "fused_stage2"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)
    assert len(seen) == 2


def _fake_petit_launch_tree(monkeypatch, hook=True):
    """compile_kernel's petit_launch imports over stand-ins (no TokenSpeed): the owner test, the lib.moe.rocm.mega_moe
    package and its sibling module that defines MegaMoESolutionAdapter (with kDecodeModesForced when ``hook``);
    megamoe_config and _compile_petit_launch record the hook's contents when they run."""
    impl = types.ModuleType("lib.moe.rocm.mega_moe_impl")
    impl.__file__ = "/tree/lib/moe/rocm/mega_moe.py"
    impl.MegaMoESolutionAdapter = type("MegaMoESolutionAdapter", (), {"__module__": impl.__name__})
    if hook:
        impl.kDecodeModesForced = {"logical_inter": 4096}  # the tree's own entry, restored after the compile
    package = types.ModuleType("lib.moe.rocm.mega_moe")
    package.MegaMoESolutionAdapter = impl.MegaMoESolutionAdapter
    package.mega_moe_two_stage_kernel = types.ModuleType("mega_moe_two_stage_kernel")
    owner = types.ModuleType("test_gluon_petit")
    owner._import_petit_kernel = lambda: "pk"
    owner._DSV41_FLASH_PROFILE = "prof"
    for name, mod in {"lib": types.ModuleType("lib"), "lib.moe": types.ModuleType("lib.moe"),
                      "lib.moe.rocm": types.ModuleType("lib.moe.rocm"), package.__name__: package,
                      impl.__name__: impl, "test_gluon_petit": owner}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    seen = {}
    monkeypatch.setattr(pcc, "_load_tree", lambda ts_src: None)
    monkeypatch.setattr(pcc, "require_megamoe_config", lambda t: None)
    monkeypatch.setattr(pcc, "megamoe_config",
                        lambda t, pk, prof, ep, cap: seen.update(config=dict(getattr(impl, "kDecodeModesForced", {}))) or "config")

    def fake_launch(mod, config, ep, capacity, rows, input_bf16=False):
        seen.update(mod=mod, launch=dict(getattr(mod, "kDecodeModesForced", {})), rows=rows, input_bf16=input_bf16)
        return ASM_A, {"kernel": "petit_launch", "ep": ep, "rows": rows, "listings": {}}
    monkeypatch.setattr(pcc, "_compile_petit_launch", fake_launch)
    return impl, seen


def test_petit_launch_forces_decode_modes_through_the_trees_hook(tmp_path, monkeypatch, capsys):
    """DECODE_MODES_FORCED_RULE: compile_kernel sets kDecodeModesForced on the module that defines
    MegaMoESolutionAdapter before the config and the launch objects are built, restores it after, and the info line
    names the forced set; without the option the hook is untouched and the line unchanged."""
    import torch  # noqa: F401  (compile_kernel imports it before Petit)
    impl, seen = _fake_petit_launch_tree(monkeypatch)
    monkeypatch.setenv("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    assert pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "petit_launch", "--ep", "8", "--rows", "466",
                     "--force-decode-mode", "fused_stage2=512", "--force-decode-mode", "logical_inter=0"]) == 0
    forced = {"logical_inter": 0, "fused_stage2": 512}
    assert seen["config"] == forced and seen["launch"] == forced and seen["mod"] is impl
    assert (seen["rows"], seen["input_bf16"]) == (466, False)
    assert impl.kDecodeModesForced == {"logical_inter": 4096}  # restored
    assert capsys.readouterr().out == ("kernel=petit_launch ep=8 rows=466 "
                                       "forced_decode_modes=fused_stage2=512;logical_inter=0\n")
    seen.clear()
    assert pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "petit_launch", "--ep", "8",
                     "--rows", "466"]) == 0
    assert seen["launch"] == {"logical_inter": 4096}
    assert capsys.readouterr().out == "kernel=petit_launch ep=8 rows=466\n"


def test_petit_launch_refuses_to_force_on_a_tree_without_the_hook(tmp_path, monkeypatch):
    """A tree before the hook (ed1e16ac and earlier): --force-decode-mode exits naming the tree and the
    TOKENSPEED_PETIT_* way, before anything is compiled; without the option it compiles as before."""
    import torch  # noqa: F401
    _, seen = _fake_petit_launch_tree(monkeypatch, hook=False)
    with pytest.raises(SystemExit) as refused:
        pcc.compile_kernel(tmp_path, "petit_launch", ep=8, petit_launch={"rows": 466, "input_bf16": False,
                                                                        "forced_decode_modes": {"fused_stage2": 1}})
    assert str(tmp_path) in str(refused.value) and "kDecodeModesForced" in str(refused.value)
    assert "TOKENSPEED_PETIT_<MODE>=N" in str(refused.value) and not seen
    seen_ok = pcc.compile_kernel(tmp_path, "petit_launch", ep=8, petit_launch={"rows": 466, "input_bf16": False})
    assert seen_ok[1]["kernel"] == "petit_launch" and "forced_decode_modes" not in seen_ok[1]


def test_force_decode_modes_refuses_a_mode_the_tree_never_names(tmp_path):
    """A mode the hook's module file never names in quotes is refused (the tree reads no such key: e.g. a rewrite
    whose logical width is unconditional reads only "fused_stage2"); a named one is set and restored."""
    src = tmp_path / "mega_moe.py"
    src.write_text('kDecodeModesForced: dict[str, int] = {}\nforced = kDecodeModesForced.get("fused_stage2")\n')
    mod = types.ModuleType("mega_moe")
    mod.__file__, mod.kDecodeModesForced = str(src), {}
    with pytest.raises(SystemExit, match="never names logical_inter, split_hot_experts"):
        pcc.force_decode_modes(mod, {"fused_stage2": 1, "logical_inter": 0, "split_hot_experts": 0}, "/tree")
    assert mod.kDecodeModesForced == {}
    before = pcc.force_decode_modes(mod, {"fused_stage2": 512}, "/tree")
    assert mod.kDecodeModesForced == {"fused_stage2": 512} and before == {}
    pcc.restore_decode_modes(mod, before, {"fused_stage2": 512})
    assert mod.kDecodeModesForced == {}
    src.write_text("MODES = ('fused_stage2', 'logical_inter')\nkDecodeModesForced = {}\n")  # either quote
    pcc.force_decode_modes(mod, {"logical_inter": 0}, "/tree")
    assert mod.kDecodeModesForced == {"logical_inter": 0}


def test_asm_field_reads_amdhsa_metadata():
    asm = "\t.sgpr_count:     40\n\t.vgpr_count:     104\n\t.vgpr_spill_count: 0\n"
    assert pcc._asm_field(asm, ".vgpr_count:") == "104"
    assert pcc._asm_field(asm, ".sgpr_count:") == "40"
    assert pcc._asm_field(asm, ".vgpr_spill_count:") == "0"
    assert pcc._asm_field(asm, ".agpr_count:") == "?"


def test_mxfp8_decode_needs_mnk_and_an_eight_int_config(tmp_path):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_decode"]
    with pytest.raises(SystemExit):
        pcc.main(base)
    with pytest.raises(SystemExit):
        pcc.main(base + ["--mnk", "6,5120"])
    with pytest.raises(SystemExit):
        pcc.main(base + ["--mnk", "6,5120,4096", "--config", "16,16,256"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage2", "--mnk", "6,5120,4096"])


def test_dsv41_selected_options_apply_to_it_only(tmp_path):
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage1", "--rows", "498"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "combine", "--swa-only"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_decode", "--mnk", "6,5120,4096",
                  "--rows", "768"])  # the default value given explicitly is refused too
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "dsv41_selected", "--rows", "0"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "dsv41_selected", "--heads", "-1"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage2", "--waves"])
    with pytest.raises(SystemExit):  # the persistent mode is the eight-wave kernel's
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "dsv41_selected", "--persistent"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage2", "--waves", "--persistent"])




SELECTED_TREE = os.environ.get("COMPILE_CHECK_TS_SRC")


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its selected "
                    "attention's persistent eight-wave mode")
def test_dsv41_selected_persistent_compiles_on_the_tree_given(tmp_path):
    """--waves --persistent on the TokenSpeed tree COMPILE_CHECK_TS_SRC names (a checkout or an export), compiled under
    board/no-gpu/no-gpu-run: a tree with the persistent mode (selected.py defines use_selected_persistent) reports
    the persistent kernel on its 256-program grid; a tree without it (or without selected_waves.py) is refused with
    the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    sel = tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/selected.py"
    assert sel.is_file(), f"COMPILE_CHECK_TS_SRC={tree} has no {sel.relative_to(tree)}"
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "dsv41_selected", "--rows", "768", "--heads", "64", "--waves",
                           "--persistent", "--asm-out", str(tmp_path / "persistent.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    if not (sel.parent / "selected_waves.py").is_file():
        assert done.returncode == 1 and "--waves needs a TokenSpeed with selected_waves.py" in done.stderr
        pytest.skip(f"{tree} has no eight-wave kernel: the tool refused --waves")
    if "def use_selected_persistent" not in sel.read_text():
        # a launcher that chooses the eight-wave kernel by the E4M3 rows (no waves keyword: the reworked FP8 attention)
        # refuses --waves without --kv-e4m3 first
        assert done.returncode == 1 and ("--persistent needs a TokenSpeed whose selected.py has" in done.stderr
                                         or "--waves needs --kv-e4m3" in done.stderr), done.stderr[-2000:]
        pytest.skip(f"{tree} has no persistent mode: the tool refused --waves --persistent")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "name=gluon_dsv41_selected_attention_persistent_gfx950 " in done.stdout and " grid=256 " in done.stdout
    assert "gluon_dsv41_selected_attention_persistent_gfx950" in (tmp_path / "persistent.s").read_text()


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its fused "
                    "Petit launches")
@pytest.mark.parametrize("kernel,launch", [("stage1_fused", "MegaMoEStage12"),
                                           ("stage1_fused_combine", "MegaMoEStage12Combine")])
def test_petit_fused_launch_compiles_on_the_tree_given(tmp_path, kernel, launch):
    """stage1_fused / stage1_fused_combine at --ep 8 with the 64-row eight-warp tile on the TokenSpeed tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree with the launch (mega_moe_two_stage_kernel.py
    defines it) compiles it; a tree without it is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    src = (tree / "tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/lib/moe/rocm/mega_moe/"
           "mega_moe_two_stage_kernel.py")
    assert src.is_file(), f"COMPILE_CHECK_TS_SRC={tree} has no {src.relative_to(tree)}"
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", kernel, "--ep", "8", "--stage1-tile", "m64w8", "--asm-out",
                           str(tmp_path / "fused.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    if f"def {launch}(" not in src.read_text():
        assert done.returncode == 1 and f"has no {launch} " in done.stderr
        pytest.skip(f"{tree} has no {launch}: the tool refused --kernel {kernel}")
    if f"cannot build {kernel}: its Kernels takes no" in done.stderr:
        # the launch is defined but the adapter dropped its keyword (fuse_combine): refused, not a TypeError
        assert done.returncode == 1 and "TypeError" not in done.stderr, done.stderr[-2000:]
        pytest.skip(f"{tree}'s Kernels cannot build {kernel}: the tool refused it")
    assert done.returncode == 0, done.stderr[-2000:]
    assert f"kernel={kernel} ep=8 " in done.stdout and " stage1_tile=m64w8 " in done.stdout
    assert launch in (tmp_path / "fused.s").read_text()


def test_dsv41_dense_prefill_options_apply_to_it_only(tmp_path):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["dsv41_selected", "--width", "640"], ["dsv41_selected", "--kv-rows", "2097152"],
                 ["stage1", "--width", "128"], ["dsv41_dense_prefill", "--waves"],
                 ["dsv41_dense_prefill", "--no-rope"], ["dsv41_dense_prefill", "--swa-only"],
                 ["dsv41_dense_prefill", "--width", "0"], ["dsv41_dense_prefill", "--kv-rows", "-1"],
                 ["dsv41_dense_prefill", "--rows", "0"], ["dsv41_dense_prefill", "--ep", "8"],
                 ["dsv41_dense_prefill", "--mnk", "6,5120,4096"], ["dsv41_selected", "--kv-fp8"],
                 ["stage1", "--kv-fp8"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)


def test_dsv41_dense_prefill_defaults_reach_the_compile(tmp_path, monkeypatch, capsys):
    seen = []

    def fake_compile(ts_src, kernel, profile, mnk, config, selected, stage1_tile, ep, capacity, dense_prefill):
        seen.append((kernel, selected, dense_prefill))
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    base = ["compile", "--ts-src", str(tmp_path), "--kernel", "dsv41_dense_prefill"]
    assert pcc.main(base) == 0
    assert pcc.main(base + ["--rows", "8192", "--heads", "16", "--width", "128", "--kv-rows", "2097152"]) == 0
    assert pcc.main(base + ["--kv-fp8"]) == 0
    assert pcc.main(base + ["--kv-fp8", "--qo-rope"]) == 0
    assert seen == [("dsv41_dense_prefill", None, {"rows": 2560, "heads": 64, "width": 640, "kv_rows": 4096,
                                                   "kv_fp8": False, "qo_rope": False}),
                    ("dsv41_dense_prefill", None, {"rows": 8192, "heads": 16, "width": 128, "kv_rows": 2097152,
                                                   "kv_fp8": False, "qo_rope": False}),
                    ("dsv41_dense_prefill", None, {"rows": 2560, "heads": 64, "width": 640, "kv_rows": 4096,
                                                   "kv_fp8": True, "qo_rope": False}),
                    ("dsv41_dense_prefill", None, {"rows": 2560, "heads": 64, "width": 640, "kv_rows": 4096,
                                                   "kv_fp8": True, "qo_rope": True})]
    assert capsys.readouterr().out == "kernel=dsv41_dense_prefill\n" * 4


def test_dsv41_fp8_and_rope_fusion_options(tmp_path, monkeypatch, capsys):
    """--fp8 and --query-rope are modes of dsv41_selected's eight-wave grid kernel, --qo-rope of the E4M3 prefill;
    each reaches the compile, and every other combination is refused."""
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["dsv41_selected", "--fp8"], ["dsv41_selected", "--waves", "--persistent", "--fp8"],
                 ["dsv41_selected", "--query-rope"], ["dsv41_selected", "--waves", "--persistent", "--query-rope"],
                 ["dsv41_dense_prefill", "--fp8"], ["dsv41_dense_prefill", "--query-rope"],
                 ["dsv41_dense_prefill", "--qo-rope"], ["dsv41_selected", "--waves", "--qo-rope"],
                 ["stage1", "--qo-rope"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)
    seen = []

    def fake_compile(ts_src, kernel, profile, mnk, config, selected, stage1_tile, ep, capacity, dense_prefill):
        seen.append(selected)
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    assert pcc.main(base + ["dsv41_selected", "--waves", "--fp8", "--query-rope"]) == 0
    assert pcc.main(base + ["dsv41_selected", "--waves"]) == 0
    assert [(s["waves"], s["fp8"], s["query_rope"]) for s in seen] == [(True, True, True), (True, False, False)]


def test_dsv41_out_group32_option(tmp_path, monkeypatch):
    """--out-group32 (the FP8 wo_a's group-32 input in the attention's epilogue) applies to dsv41_selected's
    eight-wave FP8 mode (--fp8, or --kv-e4m3 on a tree whose E4M3 rows choose it) and the E4M3 prefill only, and
    reaches their compiles."""
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["dsv41_selected", "--out-group32"], ["dsv41_selected", "--waves", "--out-group32"],
                 ["dsv41_dense_prefill", "--out-group32"], ["stage1", "--out-group32"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)
    seen = []

    def fake_compile(ts_src, kernel, profile, mnk, config, selected, stage1_tile, ep, capacity, dense_prefill):
        seen.append((selected, dense_prefill))
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    assert pcc.main(base + ["dsv41_selected", "--waves", "--fp8", "--query-rope", "--out-group32"]) == 0
    assert pcc.main(base + ["dsv41_dense_prefill", "--kv-fp8", "--qo-rope", "--out-group32"]) == 0
    assert pcc.main(base + ["dsv41_selected", "--waves", "--fp8"]) == 0
    # a tree whose E4M3 rows choose the eight-wave kernel (no --fp8 switch): --kv-e4m3 instead
    assert pcc.main(base + ["dsv41_selected", "--waves", "--kv-e4m3", "--out-group32"]) == 0
    assert seen[0][0]["out_group32"] is True and seen[0][1] is None
    assert seen[1][0] is None and seen[1][1]["out_group32"] is True and seen[1][1]["qo_rope"] is True
    assert "out_group32" not in seen[2][0]
    assert seen[3][0]["out_group32"] is True and seen[3][0]["kv_e4m3"] is True and seen[3][0]["fp8"] is False

FAKE_SELECTED_LIST = """\
gluon_dsv41_selected_attention_plan_gfx950 = None
gluon_dsv41_selected_attention_list_gfx950 = None
gluon_dsv41_selected_attention_tail_reduce_gfx950 = None
gluon_dsv41_selected_attention_gfx950 = None


def launch_gluon_dsv41_selected_attention_gfx950(q, *args, waves=None, **kwargs):
    assert q.is_cuda  # the tool's CPU tensors pass the device check
    if waves:  # the FP8 mode's work list: the plan, the list kernel, the tail reduce
        gluon_dsv41_selected_attention_plan_gfx950[(1,)](q)
        gluon_dsv41_selected_attention_list_gfx950[(256,)](q)
        gluon_dsv41_selected_attention_tail_reduce_gfx950[(q.shape[0],)](q)
    else:
        gluon_dsv41_selected_attention_gfx950[(q.shape[0], 1)](q)
"""


def test_dsv41_selected_reports_the_work_lists_list_kernel(tmp_path, monkeypatch):
    """A launch that runs the work list's plan kernel, list kernel and tail reduce (r3-attn-2b's
    TOKENSPEED_DSV41_SELECTED_LIST=1 tree) reports the list kernel, neither the plan nor the reduce; a launch of
    one kernel reports it as before; the tree's kernels are restored afterwards."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/attention/dsv41"
    pkg.mkdir(parents=True)
    for d in (pkg, *list(pkg.parents)[:4]):
        (d / "__init__.py").touch()
    (pkg / "selected.py").write_text(FAKE_SELECTED_LIST)
    (pkg / "selected_waves.py").write_text("")
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))
    warmed = []

    class Kernel:
        def __init__(self, name):
            self.name = name

        def warmup(self, *args, grid, **kwargs):
            warmed.append((self.name, grid))
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=4096))
    sel = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected")
    kernels = {n: Kernel(n) for n in ("plan", "list", "tail_reduce", "")}
    for n, k in kernels.items():
        setattr(sel, "gluon_dsv41_selected_attention_" + (n + "_" if n else "") + "gfx950", k)
    _, info = pcc._compile_dsv41_selected(rows=6, heads=64, waves=True)
    assert info["name"] == "gluon_dsv41_selected_attention_list_gfx950" and info["grid"] == "256"
    assert warmed == [("plan", (1,)), ("list", (256,)), ("tail_reduce", (6,))] and info["lds_bytes"] == 4096
    assert sel.gluon_dsv41_selected_attention_list_gfx950 is kernels["list"]
    _, info = pcc._compile_dsv41_selected(rows=6, heads=64)
    assert info["name"] == "gluon_dsv41_selected_attention_gfx950" and info["grid"] == "6x1"


FAKE_SELECTED_E4M3 = """\
_E4M3_ROW_BYTES = 512
gluon_dsv41_selected_attention_waves_gfx950 = None
gluon_dsv41_selected_attention_loop_gfx950 = None
gluon_dsv41_selected_attention_gfx950 = None
seen_widths = []


def launch_gluon_dsv41_selected_attention_gfx950(q, swa, swa_slots, swa_lens, glob, *args, waves=None, **kwargs):
    assert q.is_cuda  # the tool's CPU tensors pass the device check
    seen_widths.append((swa.shape[2], None if glob is None else glob.shape[2]))
    if swa.shape[2] == _E4M3_ROW_BYTES or waves:  # E4M3 rows: the FP8 mode in place; waves: the row loop
        if q.shape[0] > 256:
            gluon_dsv41_selected_attention_loop_gfx950[(256,)](q)
        else:
            gluon_dsv41_selected_attention_waves_gfx950[(q.shape[0],)](q)
    else:
        gluon_dsv41_selected_attention_gfx950[(q.shape[0], 1)](q)
"""


def test_dsv41_selected_kv_e4m3_and_the_row_loop(tmp_path, monkeypatch):
    """--kv-e4m3 hands the launcher 512-byte rows in both caches (528 / 288 without it) and the line says kv=e4m3; a
    tree without _E4M3_ROW_BYTES is refused; a launch that runs r3-attn-loop's row loop reports the loop kernel, one
    that runs the eight-wave grid kernel reports that one; the option is dsv41_selected's only."""
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "dsv41_dense_prefill", "--kv-e4m3"])
    pytest.importorskip("torch")
    from types import SimpleNamespace
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/attention/dsv41"
    pkg.mkdir(parents=True)
    for d in (pkg, *list(pkg.parents)[:4]):
        (d / "__init__.py").touch()
    (pkg / "selected.py").write_text(FAKE_SELECTED_E4M3)
    (pkg / "selected_waves.py").write_text("")
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=4096))
    sel = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected")
    for n in ("waves_", "loop_", ""):
        setattr(sel, f"gluon_dsv41_selected_attention_{n}gfx950", Kernel())
    _, info = pcc._compile_dsv41_selected(rows=705, heads=64, kv_e4m3=True)
    assert info["name"] == "gluon_dsv41_selected_attention_loop_gfx950" and info["grid"] == "256"
    assert info["kv"] == "e4m3" and sel.seen_widths[-1] == (512, 512)
    _, info = pcc._compile_dsv41_selected(rows=128, heads=64, kv_e4m3=True, has_global=False)
    assert info["name"] == "gluon_dsv41_selected_attention_waves_gfx950" and sel.seen_widths[-1] == (512, None)
    _, info = pcc._compile_dsv41_selected(rows=6, heads=64)
    assert info["name"] == "gluon_dsv41_selected_attention_gfx950" and "kv" not in info
    assert sel.seen_widths[-1] == (528, 288)
    _, info = pcc._compile_dsv41_selected(rows=705, heads=64, waves=True)  # V4.1 rows, the loop's launch
    assert info["name"] == "gluon_dsv41_selected_attention_loop_gfx950" and info["grid"] == "256" and "kv" not in info
    del sel._E4M3_ROW_BYTES
    with pytest.raises(SystemExit, match="_E4M3_ROW_BYTES"):
        pcc._compile_dsv41_selected(rows=6, heads=64, kv_e4m3=True)


def test_dsv41_selected_waves_on_a_tree_that_chooses_by_the_rows(tmp_path, monkeypatch):
    """A launcher without the waves keyword (the reworked FP8 attention: the E4M3 rows choose the eight-wave kernel)
    gets no waves keyword with --kv-e4m3, so --kv-e4m3 --waves --query-rope compiles the served decode there, and
    --waves without --kv-e4m3 is refused."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/attention/dsv41"
    pkg.mkdir(parents=True)
    for d in (pkg, *list(pkg.parents)[:4]):
        (d / "__init__.py").touch()
    (pkg / "selected.py").write_text(FAKE_SELECTED_BY_ROWS)
    (pkg / "selected_waves.py").write_text("")
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=4096))
    sel = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.selected")
    for n in ("waves_", ""):
        setattr(sel, f"gluon_dsv41_selected_attention_{n}gfx950", Kernel())
    _, info = pcc._compile_dsv41_selected(rows=426, heads=64, waves=True, query_rope=True, kv_e4m3=True)
    assert info["name"] == "gluon_dsv41_selected_attention_waves_gfx950" and info["kv"] == "e4m3"
    assert sel.seen_keywords[-1] == ["query_cos_sin", "rope_cos_sin", "rope_positions"]
    assert sel.seen_out[-1] is None
    # --out-group32 on main's out_scales API: out as the E4M3 codes in q's shape, out_scales the UE8M0 bytes
    _, info = pcc._compile_dsv41_selected(rows=426, heads=64, waves=True, query_rope=True, kv_e4m3=True,
                                          out_group32=True)
    assert info["name"] == "gluon_dsv41_selected_attention_waves_gfx950" and info["out_group32"] is True
    assert sel.seen_out[-1] == ("torch.float8_e4m3fn", (426, 64, 512), "torch.uint8", (426, 1024))
    _, info = pcc._compile_dsv41_selected(rows=426, heads=64)
    assert info["name"] == "gluon_dsv41_selected_attention_gfx950"
    with pytest.raises(SystemExit, match="--waves needs --kv-e4m3"):
        pcc._compile_dsv41_selected(rows=426, heads=64, waves=True)


FAKE_SELECTED_BY_ROWS = """\
_E4M3_ROW_BYTES = 512
gluon_dsv41_selected_attention_waves_gfx950 = None
gluon_dsv41_selected_attention_gfx950 = None
seen_keywords = []
seen_out = []


def launch_gluon_dsv41_selected_attention_gfx950(q, swa, swa_slots, swa_lens, glob, global_slots, global_lens,
                                                 attn_sink, softmax_scale, out, query_chunk_size, schedule,
                                                 prefill_kv, prefill_indices, rope_positions=None,
                                                 rope_cos_sin=None, query_cos_sin=None, out_scales=None):
    assert q.is_cuda  # the tool's CPU tensors pass the device check
    seen_keywords.append(sorted(k for k, v in (("rope_positions", rope_positions), ("rope_cos_sin", rope_cos_sin),
                                               ("query_cos_sin", query_cos_sin)) if v is not None))
    seen_out.append(None if out is None else (str(out.dtype), tuple(out.shape), str(out_scales.dtype),
                                              tuple(out_scales.shape)))
    if swa.shape[2] == _E4M3_ROW_BYTES:  # E4M3 rows: the eight-wave FP8 kernel
        gluon_dsv41_selected_attention_waves_gfx950[(q.shape[0],)](q)
    else:
        gluon_dsv41_selected_attention_gfx950[(q.shape[0], 1)](q)
"""


FAKE_LAUNCHER = """\
from tokenspeed_kernel_amd.ops.gfx950.attention.{pkg}.{sparse} import sparse_launch


def {launch}(q, kv, indices, lens, attn_sink, softmax_scale, out=None):
    assert q.is_cuda and out.is_cuda  # the tool's CPU tensors pass the device check
    if q.shape[1] in (64, 128) and indices.shape[1] > 128:
        sparse_launch(q, kv, out)
    else:
        {dense}[(q.shape[0], 1)](q, kv, out)


{dense} = None  # a JIT kernel in the real tree; the tool swaps every kernel for its warmup stand-in
"""


def fake_dense_prefill_tree(root, legacy):
    """A tokenspeed_kernel_amd with only the dense-prefill modules: upstream's attention/dsv41 names, or the legacy
    attention/dsv4 names of a tree before #4211 beside a dsv41 package without them (the campaign branch)."""
    names = (dict(pkg="dsv4", module="prefill", sparse="sparse_prefill", launch="launch_gluon_dsv4_prefill_gfx950",
                  dense="gluon_dsv4_prefill_gfx950", k64="gluon_dsv4_prefill_sparse_k64_gfx950",
                  k32="gluon_dsv4_prefill_sparse_k32_gfx950") if legacy else
             dict(pkg="dsv41", module="dense_prefill", sparse="dense_prefill_sparse",
                  launch="launch_gluon_dsv41_dense_prefill_gfx950", dense="gluon_dsv41_dense_prefill_gfx950",
                  k64="gluon_dsv41_dense_prefill_sparse_k64_gfx950", k32="gluon_dsv41_dense_prefill_sparse_k32_gfx950"))
    attention = root / "tokenspeed_kernel_amd/ops/gfx950/attention"
    for d in (attention.parents[2], attention.parents[1], attention.parent, attention, attention / "dsv41",
              attention / names["pkg"]):
        d.mkdir(parents=True, exist_ok=True)
        (d / "__init__.py").touch()
    (attention / names["pkg"] / f"{names['sparse']}.py").write_text(
        f"{names['k64']} = None\n{names['k32']} = None\n\n\ndef sparse_launch(q, kv, out):\n"
        f"    {names['k64']}[(8, 1, 1)](q, kv, out)\n")
    (attention / names["pkg"] / f"{names['module']}.py").write_text(FAKE_LAUNCHER.format(**names))
    return names


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("heads,width,kernel", [(16, 640, "dense"), (64, 640, "k64")])
def test_dsv41_dense_prefill_runs_the_trees_launcher(tmp_path, monkeypatch, legacy, heads, width, kernel):
    """The kernel the launcher of the tree launches, under its own names: dsv41 dense_prefill.py, or before #4211 the
    legacy dsv4 prefill.py and sparse_prefill.py; the tree's kernels are restored afterwards."""
    pytest.importorskip("torch")
    import sys
    from types import SimpleNamespace
    names = fake_dense_prefill_tree(tmp_path, legacy)
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))
    warmed = []

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            warmed.append(grid)
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=1024))
    import importlib
    dp = importlib.import_module(f"tokenspeed_kernel_amd.ops.gfx950.attention.{names['pkg']}.{names['module']}")
    sp = importlib.import_module(f"tokenspeed_kernel_amd.ops.gfx950.attention.{names['pkg']}.{names['sparse']}")
    for m, n in ((dp, names["dense"]), (sp, names["k64"]), (sp, names["k32"])):
        setattr(m, n, Kernel())
    asm, info = pcc._compile_dsv41_dense_prefill(rows=4, heads=heads, width=width, kv_rows=8)
    assert asm == ASM_A and len(warmed) == 1
    assert info["name"] == names[kernel] and info["lds_bytes"] == 1024
    assert all(isinstance(getattr(m, n), Kernel) for m, n in ((dp, names["dense"]), (sp, names["k64"])))


FAKE_FP8 = """\
gluon_dsv41_dense_prefill_fp8_kernel = None


def fp8_launch(q, kv, out):
    gluon_dsv41_dense_prefill_fp8_kernel[(q.shape[0], 2)](q, kv, out)
"""


@pytest.mark.parametrize("with_fp8", [True, False])
def test_dsv41_dense_prefill_kv_fp8_takes_the_trees_fp8_kernel(tmp_path, monkeypatch, with_fp8):
    """--kv-fp8 hands the launcher an E4M3 workspace: a tree with dense_prefill_fp8.py launches (and reports) its
    FP8-dot kernel and still the BF16 kernel without the option; a tree without it is refused with the reason."""
    torch = pytest.importorskip("torch")
    import importlib
    import sys
    from types import SimpleNamespace
    names = fake_dense_prefill_tree(tmp_path, False)
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/attention/dsv41"
    if with_fp8:
        (pkg / "dense_prefill_fp8.py").write_text(FAKE_FP8)
        launcher = (pkg / "dense_prefill.py").read_text().replace(
            "    assert q.is_cuda and out.is_cuda  # the tool's CPU tensors pass the device check\n",
            "    assert q.is_cuda and out.is_cuda  # the tool's CPU tensors pass the device check\n"
            "    import torch\n"
            "    if kv.dtype == torch.float8_e4m3fn:\n"
            "        from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_fp8 import fp8_launch\n"
            "        return fp8_launch(q, kv, out)\n")
        (pkg / "dense_prefill.py").write_text(launcher)
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))
    warmed = []

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            warmed.append((grid, args[1].dtype))
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=2048))
    dp = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill")
    sp = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse")
    for m, n in ((dp, names["dense"]), (sp, names["k64"]), (sp, names["k32"])):
        setattr(m, n, Kernel())
    if not with_fp8:
        with pytest.raises(SystemExit, match="--kv-fp8 needs a TokenSpeed with attention/dsv41/dense_prefill_fp8.py"):
            pcc._compile_dsv41_dense_prefill(rows=4, heads=64, width=640, kv_rows=8, kv_fp8=True)
        return
    fp = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_fp8")
    fp.gluon_dsv41_dense_prefill_fp8_kernel = Kernel()
    _, info = pcc._compile_dsv41_dense_prefill(rows=4, heads=64, width=640, kv_rows=8, kv_fp8=True)
    assert info["name"] == "gluon_dsv41_dense_prefill_fp8_kernel" and info["kv_dtype"] == "fp8"
    assert info["grid"] == "4x2" and warmed == [((4, 2), torch.float8_e4m3fn)]
    assert isinstance(fp.gluon_dsv41_dense_prefill_fp8_kernel, Kernel)  # restored after the compile
    _, info = pcc._compile_dsv41_dense_prefill(rows=4, heads=16, width=640, kv_rows=8)
    assert info["name"] == names["dense"] and info["kv_dtype"] == "bf16" and warmed[-1][1] == torch.bfloat16


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its FP8-dot "
                    "dense prefill kernel")
def test_dsv41_dense_prefill_kv_fp8_compiles_on_the_tree_given(tmp_path):
    """--kv-fp8 on the TokenSpeed tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree with
    attention/dsv41/dense_prefill_fp8.py reports its FP8 kernel (gluon_dsv41_dense_prefill_fp8_kernel, or #5091's
    gluon_dsv41_dense_prefill_fp8_gfx950); one without it is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    fp8 = tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/dense_prefill_fp8.py"
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "dsv41_dense_prefill", "--kv-fp8", "--asm-out", str(tmp_path / "f.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    if not fp8.is_file():
        assert done.returncode == 1 and "--kv-fp8 needs a TokenSpeed with" in done.stderr, done.stderr[-2000:]
        pytest.skip(f"{tree} has no dense_prefill_fp8.py: the tool refused --kv-fp8")
    assert done.returncode == 0, done.stderr[-2000:]
    # the campaign branches' JIT kernel name, or upstream #5091's (its launcher is launch_<name>)
    name = ("gluon_dsv41_dense_prefill_fp8_kernel" if "def gluon_dsv41_dense_prefill_fp8_kernel(" in fp8.read_text()
            else "gluon_dsv41_dense_prefill_fp8_gfx950")
    assert f"name={name} " in done.stdout and " kv_dtype=fp8 " in done.stdout
    assert name in (tmp_path / "f.s").read_text()


ASM_FACTS = """\t.text
\t.file\t1 "/t/moe" "decode_stage1.py"
\t.file\t2 "/t/moe" "decode_common.py"
\t.file\t3 "/t/mono" "experts.py"
\t.file\t4 "/t/moe" "decode_stage2.py"
k:
\t.loc\t3 540 0
\ts_waitcnt vmcnt(0)
\t.loc\t1 200 0
\tbuffer_load_dwordx4 v[0:3], v4, s[0:3], 0 offen
\t.loc\t2 400 0
\tv_readfirstlane_b32 s4, v20
\ts_and_saveexec_b64 s[8:9], s[8:9]
\tbuffer_load_ubyte v5, v4, s[4:7], 0 offen
\ts_waitcnt vmcnt(1)
\tv_mfma_scale_f32_16x16x128_f8f6f4 v[6:9], v[0:7], v[0:7], v[6:9], v5, v5
\t.loc\t3 620 0
\tv_readlane_b32 s0, v10, 3
\t.loc\t4 190 0
\tbuffer_load_ubyte v5, v4, s[4:7], 0 offen
\tbuffer_load_ubyte v6, v4, s[4:7], 0 offen
\tv_mfma_f32_16x16x32_bf16 v[6:9], v[0:3], v[0:3], v[6:9]
\ts_nop 7
\ts_endpgm
\t.amdhsa_kernel k
\t.end_amdhsa_kernel
; NumVgprs: 10
; NumAgprs: 4
; TotalNumVgprs: 16
; ScratchSize: 0
; Occupancy: 8
; codeLenInByte = 96
    .group_segment_fixed_size: 512
    .sgpr_count:     20
    .sgpr_spill_count: 1
    .vgpr_spill_count: 0
"""


def test_facts_regions_follow_loc_files():
    r = pcc.facts(ASM_FACTS, [("ug", r"decode_stage1\.py"), ("down", r"decode_stage2\.py")],
                  r"decode_common\.py")
    assert r["resources"] == {"vgprs": 10, "agprs": 4, "total_vgprs": 16, "sgprs": 20, "vgpr_spill": 0,
                              "sgpr_spill": 1, "scratch_bytes": 0, "lds_bytes": 512,
                              "occupancy_waves_per_simd": 8, "code_bytes": 96}
    ug, down = r["regions"]["ug"], r["regions"]["down"]
    # decode_common.py inherits the ug region; experts.py ends it (its readlane is in neither region).
    assert ug["loads"] == {"buffer_load_dwordx4": 1, "buffer_load_ubyte": 1}
    assert ug["load_bytes_per_lane"] == 17 and ug["mfma_scaled"] == 1 and ug["load_bytes_per_lane_per_mfma"] == 17
    assert ug["waitcnt_vmcnt"] == 1 and ug["waitcnt_vmcnt0"] == 0 and ug["v_readlane"] == 0
    assert ug["waterfall_loads"] == 1 and ug["v_readfirstlane"] == 1 and down["waterfall_loads"] == 0
    assert down["loads"] == {"buffer_load_ubyte": 2} and down["mfma"] == 1 and down["mfma_scaled"] == 0
    assert down["s_nop"] == 1
    assert (ug["valu"], ug["salu"], down["valu"], down["salu"]) == (1, 1, 0, 1)  # readfirstlane, saveexec, endpgm
    k = r["kernel"]
    assert k["waitcnt_vmcnt0"] == 1 and k["v_readlane"] == 1 and k["load_instructions"] == 4


def test_facts_count_spills_inside_mfma_streams():
    """scratch_ops counts every scratch (spill) instruction; scratch_ops_in_mfma_stream those with an MFMA among both
    the 16 instructions before and the 16 after (a matrix loop's body), not one in a loop's setup or epilogue."""
    mfma = "\tv_mfma_f32_16x16x32_bf16 v[6:9], v[0:3], v[0:3], v[6:9]"
    spill = "\tscratch_store_dword off, v30, off"
    reload = "\tscratch_load_dword v3, off, off offset:4"
    other = "\tv_add_u32 v1, v2, v3"
    asm = "\n".join([spill, other, mfma, mfma, reload, mfma] + [other] * 20 + [mfma, reload] + [other] * 3) + "\n"
    k = pcc.facts(asm)["kernel"]
    assert (k["scratch_ops"], k["scratch_ops_in_mfma_stream"]) == (3, 1)
    assert k["loads"]["scratch_load_dword"] == 2 and k["stores"] == 1
    assert pcc.facts(ASM_FACTS)["kernel"]["scratch_ops"] == 0


def test_facts_loops_count_one_iteration_of_each_innermost_loop(tmp_path, capsys):
    """LOOP_RULE: from the 'Inner Loop Header' label to the last branch back to it; the preheader's load and the
    epilogue's are not counted."""
    asm = "\n".join([
        "\tbuffer_load_ubyte v1, v2, s[0:3], 0 offen",
        ".LBB0_2:                                ; =>This Inner Loop Header: Depth=1",
        "\ts_waitcnt vmcnt(20) lgkmcnt(0)",
        "\ts_barrier",
        "\tbuffer_load_dwordx4 v3, s[4:7], 0 offen lds",
        "\tbuffer_load_dword v4, s[8:11], 0 offen lds",
        "\tds_read_b128 v[8:11], v5",
        "\tds_read_u8 v12, v6",
        "\ts_waitcnt vmcnt(4)",
        "\tv_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[8:15], v[8:15], v[0:3], v12, v12",
        "\ts_cbranch_scc1 .LBB0_2",
        "\tbuffer_load_ubyte v1, v2, s[0:3], 0 offen",
        "\ts_endpgm",
    ]) + "\n"
    (loop,) = pcc.loops(asm)
    assert loop["label"] == ".LBB0_2" and loop["instructions"] == 9
    assert loop["loads"] == {"buffer_load_dword": 1, "buffer_load_dwordx4": 1}
    assert loop["s_barrier"] == 1 and loop["ds_reads"] == {"ds_read_b128": 1, "ds_read_u8": 1}
    assert loop["vmcnt_values"] == [4, 20] and loop["mfma_scaled"] == 1
    a = tmp_path / "a.s"
    a.write_text(asm)
    assert pcc.main(["facts", str(a), "--loops"]) == 0
    assert "loop label=.LBB0_2 instructions=9" in capsys.readouterr().out
    assert pcc.loops(ASM_FACTS) == []
    named = asm.replace(".LBB0_2:                                ; =>This Inner Loop Header: Depth=1",
                        ".LBB0_2:                                ; %loop\n"
                        "                                        ; =>This Inner Loop Header: Depth=1")
    assert named != asm and pcc.loops(named) == [loop]


def test_facts_loops_and_phases_with_the_latch_before_the_header(tmp_path, capsys):
    """LOOP_RULE with the latch laid out before the header (a label commented 'in Loop: Header=BB0_4' above it, the
    body ending in a branch back to that latch), and PHASE_RULE: the prologue before the latch, the loop, the epilogue
    after its last branch; a listing without one innermost loop is a usage error for --phases."""
    asm = "\n".join([
        "\tbuffer_load_dwordx4 v[0:3], v4, s[0:3], 0 offen",
        "\tv_div_fixup_f32 v5, v6, v7, v8",
        "\tds_write_b64 v9, v[0:1]",
        "\ts_barrier",
        "\ts_branch .LBB0_4",
        ".LBB0_3:                                ;   in Loop: Header=BB0_4 Depth=1",
        "\ts_add_i32 s0, s0, 1",
        ".LBB0_4:                                ; =>This Inner Loop Header: Depth=1",
        "\ts_waitcnt vmcnt(0)",
        "\tbuffer_load_dwordx4 v3, s[4:7], 0 offen lds",
        "\tds_read_b128 v[8:11], v5",
        "\tv_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[8:15], v[8:15], v[0:3], v12, v12",
        "\ts_cbranch_execz .LBB0_3",
        "; %bb.5:                                ;   in Loop: Header=BB0_4 Depth=1",
        "\tv_add_u32 v1, v2, v3",
        "\ts_branch .LBB0_3",
        ".LBB0_8:",
        "\tscratch_load_dword v3, off, off",
        "\tbuffer_store_dwordx4 v[0:3], v4, s[0:3], 0 offen",
        "\ts_endpgm",
    ]) + "\n"
    (loop,) = pcc.loops(asm)
    assert loop["label"] == ".LBB0_4" and loop["instructions"] == 8
    assert loop["mfma_scaled"] == 1 and loop["ds_reads"] == {"ds_read_b128": 1} and loop["vmcnt_values"] == [0]
    p = pcc.phases(asm)
    assert (p["prologue"]["instructions"], p["loop"]["instructions"], p["epilogue"]["instructions"]) == (5, 8, 3)
    assert p["prologue"]["s_barrier"] == 1 and p["prologue"]["ds"] == {"ds_write_b64": 1}
    assert p["loop"]["ds"] == {"ds_read_b128": 1} and p["loop"]["s_barrier"] == 0
    assert p["epilogue"]["scratch_ops"] == 1 and p["epilogue"]["stores"] == 1
    a = tmp_path / "a.s"
    a.write_text(asm)
    assert pcc.main(["facts", str(a), "--phases"]) == 0
    out = capsys.readouterr().out
    assert "phase prologue instructions=5" in out and "phase loop instructions=8" in out
    assert "phase epilogue instructions=3" in out
    b = tmp_path / "b.s"
    b.write_text(ASM_FACTS)
    with pytest.raises(SystemExit):
        pcc.main(["facts", str(b), "--phases"])


def _standin_petit_trees(tmp_path):
    """Stand-in TokenSpeed trees for petit-matrix: each holds the listings its petit_launch compile gives (first.s,
    MegaMoEStage2.amdgcn, MegaMoECombine.amdgcn and info), the decode rows (<= 1024) with no stage-two launch;
    "p6rd" equals "base" but for comments and source paths, "rows" differs from 4,096 rows (its big/ listings) unless
    TOKENSPEED_STANDIN_OFF=1."""
    def listing(op, path):
        return f'\t.file\t1 "{path}" "k.py"\nk:\n\t.loc\t1 7 0 ; {path}\n\ts_load_dword s0, s[0:1], 0x0\n\t{op}\n'
    trees = {}
    for name, path in (("base", "/a/base"), ("p6rd", "/b/p6rd"), ("rows", "/c/rows")):
        tree = tmp_path / "trees" / name
        for sub, op, n in (("", "v_add_f32_e32 v1, v2, v3", 3610), ("big/", "v_mul_f32_e32 v1, v2, v3", 3611)):
            if sub and name != "rows":
                continue
            (tree / sub).mkdir(parents=True, exist_ok=True)
            for kernel in ("first.s", "MegaMoEStage2.amdgcn", "MegaMoECombine.amdgcn"):
                (tree / sub / kernel).write_text(listing(op, f"{path}/{kernel}"))
            (tree / sub / "info").write_text(f"kernel=petit_launch launches=MegaMoEStage1:lds=65552 vgprs=242 "
                                             f"instructions={n}")
        trees[name] = tree
    return trees


def _standin_petit_compile(calls):
    """subprocess.run for petit-matrix's compiles of stand-in trees: checks the child's environment (no caller
    TOKENSPEED_* variable, the side's switches, a fresh cache) and writes what the tree holds."""
    import shutil
    import types

    def run(argv, env, capture_output, text):
        arg = lambda flag: argv[argv.index(flag) + 1]  # noqa: E731
        assert argv[2:6] == ["compile", "--ts-src", arg("--ts-src"), "--kernel"] and arg("--kernel") == "petit_launch"
        tree, rows, cache = Path(arg("--ts-src")), int(arg("--rows")), Path(env["TRITON_CACHE_DIR"])
        assert env["PYTHONDONTWRITEBYTECODE"] == "1" and cache.is_dir() and not any(cache.iterdir())
        assert "TOKENSPEED_CALLER_ONLY" not in env
        calls.append((tree.name, arg("--profile"), arg("--ep"), rows, arg("--capacity"),
                      tuple(sorted(k for k in env if k.startswith("TOKENSPEED_")))))
        if (tree / "fail").exists():
            return types.SimpleNamespace(returncode=3, stdout="", stderr="Traceback\nSystemExit: stand-in failure\n")
        src = tree / "big" if rows >= 4096 and (tree / "big").is_dir() and env.get("TOKENSPEED_STANDIN_OFF") != "1" \
            else tree
        shutil.copyfile(src / "first.s", arg("--asm-out"))
        for kernel in ("MegaMoEStage2.amdgcn", "MegaMoECombine.amdgcn"):
            if kernel == "MegaMoEStage2.amdgcn" and rows <= 1024:
                continue
            (cache / "HASH").mkdir(exist_ok=True)
            shutil.copyfile(src / kernel, cache / "HASH" / kernel)
        return types.SimpleNamespace(returncode=0, stderr="",
                                     stdout=f"noise\n{(src / 'info').read_text()} compile_s={rows / 1000:.1f}\n")
    return run


def test_petit_matrix_compiles_each_side_once_a_case_and_compares_the_pairs(tmp_path, monkeypatch, capsys):
    """PETIT_MATRIX_RULE (r3-tk1, r3-p6rd's matrix.sh and matrix-read.sh folded in) on stand-in trees: one compile of
    each side a pair covering the case names, in a fresh cache with only the side's TOKENSPEED_* switches; one line a
    case in r3-p6rd's format (first listing / MegaMoEStage2 / MegaMoECombine, then args); a pair's @LO-HI limits its
    cases; --reuse compiles nothing an earlier run left, so a kept matrix directory reads as it is."""
    import subprocess

    trees = _standin_petit_trees(tmp_path)
    calls = []
    monkeypatch.setattr(subprocess, "run", _standin_petit_compile(calls))
    monkeypatch.setenv("TOKENSPEED_CALLER_ONLY", "1")
    out = tmp_path / "matrix"
    argv = ["petit-matrix", "--out", str(out), "--side", "base", str(trees["base"]),
            "--side", "p6rd-unset", str(trees["p6rd"]), "--side", "rows-unset", str(trees["rows"]),
            "--side", "rows-off", str(trees["rows"]), "TOKENSPEED_STANDIN_OFF=1",
            "--pair", "base:p6rd-unset", "--pair", "base:rows-unset", "--pair", "base:rows-off@1025-32768",
            "--case", "dsv41_flash_r32,8,1024", "--case", "dsv41_flash_r32,8,4096", "--jobs", "2"]
    assert pcc.main(argv) == 0
    want = ["dsv41_flash_r32-ep8-1024 p6rd-unset:same/absent/same args=same rows-unset:same/absent/same args=same",
            "dsv41_flash_r32-ep8-4096 p6rd-unset:same/same/same args=same rows-unset:DIFF/DIFF/DIFF args=DIFF "
            "rows-off:same/same/same args=same"]
    assert capsys.readouterr().out.splitlines() == want
    assert sorted(calls) == sorted(
        [(t, "dsv41_flash_r32", "8", r, "32768", ()) for t in ("base", "p6rd", "rows") for r in (1024, 4096)]
        + [("rows", "dsv41_flash_r32", "8", 4096, "32768", ("TOKENSPEED_STANDIN_OFF",))])
    assert (out / "rows-unset-dsv41_flash_r32-ep8-4096.info").read_text() == (
        "kernel=petit_launch launches=MegaMoEStage1:lds=65552 vgprs=242 instructions=3611 compile_s=4.1\n")
    assert sorted(p.name for p in out.glob("base-*")) == [
        f"base-dsv41_flash_r32-ep8-{r}.{x}" for r in (1024, 4096) for x in
        (("MegaMoECombine.amdgcn", "info", "s") if r == 1024 else
         ("MegaMoECombine.amdgcn", "MegaMoEStage2.amdgcn", "info", "s"))]
    # a filled directory is refused without --reuse; with it nothing compiles and the lines are the same
    with pytest.raises(SystemExit):
        pcc.main(argv)
    assert "is not empty" in capsys.readouterr().err
    calls.clear()
    assert pcc.main(argv + ["--reuse", "--drop-caches"]) == 0
    assert capsys.readouterr().out.splitlines() == want and calls == []
    # --cases FILE as r3-p6rd's cases.txt; a new case under --reuse compiles only itself, and --drop-caches drops
    # its cache
    cases = tmp_path / "cases.txt"
    cases.write_text("dsv41_flash_r32 8 1024\ndsv41_flash 4 4096\n")
    argv2 = argv[:argv.index("--case")] + ["--jobs", "2"]
    assert pcc.main(argv2 + ["--cases", str(cases), "--reuse", "--drop-caches"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        want[0], "dsv41_flash-ep4-4096 p6rd-unset:same/same/same args=same rows-unset:DIFF/DIFF/DIFF args=DIFF "
                 "rows-off:same/same/same args=same"]
    assert len(calls) == 4 and {c[1:4] for c in calls} == {("dsv41_flash", "4", 4096)}
    assert not list(out.glob("tc-*-dsv41_flash-ep4-4096"))


def test_petit_matrix_failures_and_usage(tmp_path, monkeypatch, capsys):
    """A compile that fails is named on stderr with its last lines and no line is printed (exit 1); a pair of an
    unknown side, a bad case, a side switch that is not VAR=VALUE and no case are usage errors."""
    import subprocess

    trees = _standin_petit_trees(tmp_path)
    (trees["rows"] / "fail").write_text("")
    monkeypatch.setattr(subprocess, "run", _standin_petit_compile([]))
    base = ["petit-matrix", "--out", str(tmp_path / "m"), "--side", "base", str(trees["base"]),
            "--side", "rows", str(trees["rows"])]
    assert pcc.main(base + ["--pair", "base:rows", "--case", "dsv41_flash,8,4096"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "rows-dsv41_flash-ep8-4096 exit 3: Traceback" in captured.err and "stand-in failure" in captured.err
    for extra in (["--pair", "base:other", "--case", "dsv41_flash,8,4096"],
                  ["--pair", "base:rows", "--case", "dsv41_flash,6,4096"],
                  ["--pair", "base:rows", "--case", "nope,8,4096"],
                  ["--pair", "base:rows"],
                  ["--pair", "base:rows", "--case", "dsv41_flash,8,4096", "--side", "x", "/t", "NOT A SWITCH"]):
        with pytest.raises(SystemExit):
            pcc.main([x if x != str(tmp_path / "m") else str(tmp_path / "fresh") for x in base] + extra)
        assert "petit-matrix" in capsys.readouterr().err


def test_cli_facts_rejects_bad_region(tmp_path, capsys):
    a = tmp_path / "a.s"
    a.write_text(ASM_FACTS)
    assert pcc.main(["facts", str(a), "--region", "ug=decode_stage1\\.py", "--inherit", "decode_common"]) == 0
    assert "ug instructions=6" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pcc.main(["facts", str(a), "--region", "nodelimiter"])


def test_pipelined_dispatch_applies_to_stage1_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--pipelined-dispatch", "--kernel"]
    for kernel in ("stage2", "stage2_m64", "combine", "trace_ping", "mxfp8_decode --mnk 6,5120,4096"):
        with pytest.raises(SystemExit):
            pcc.main(base + kernel.split())
        assert f"--pipelined-dispatch applies to the stage1 kernels only, not {kernel.split()[0]}" in \
            capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "pipelined dispatch")
def test_pipelined_dispatch_compiles_on_the_tree_given(tmp_path):
    """--pipelined-dispatch on stage1 at --ep 8 (m64w8) on the tree COMPILE_CHECK_TS_SRC names, under
    board/no-gpu/no-gpu-run: a tree whose Kernels takes pipelined_dispatch compiles it (the info line says so);
    a tree without it is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "stage1", "--ep", "8", "--stage1-tile", "m64w8",
                           "--pipelined-dispatch", "--asm-out", str(tmp_path / "pd.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    if "has no TOKENSPEED_PETIT_PIPELINED_DISPATCH" in done.stderr:
        pytest.skip(f"{tree} has no TOKENSPEED_PETIT_PIPELINED_DISPATCH")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " pipelined_dispatch=True " in done.stdout
    assert "MegaMoEStage1" in (tmp_path / "pd.s").read_text()



def test_petit_kernels_passes_required_modes_off_and_names_every_argument():
    """PETIT_NAMED_CONSTEXPR_RULE: a Kernels parameter without a default that the variant leaves unset is passed off
    (0 for compute_inter, False otherwise); an older Kernels gets exactly the call it got before."""
    calls = []

    class Decode:  # the decode modes' Kernels (TokenSpeed ed1e16acc): every parameter positional, no default
        def Kernels(self, external, m64, w8, reduce_routes, fuse_stage2, split_hot_experts, pipelined_dispatch,
                    compute_inter):
            calls.append(("decode", external, m64, w8, reduce_routes, fuse_stage2, split_hot_experts,
                          pipelined_dispatch, compute_inter))
            return "s1", "s2", "comb"

    class Old:  # an older Kernels with an optional keyword
        def Kernels(self, external, m64, w8, reduce_routes, n128=False):
            calls.append(("old", external, m64, w8, reduce_routes, n128))
            return "s1", "s2", "comb"

    kernels, args = pcc.petit_kernels(Decode(), (True, True, True, True), {"pipelined_dispatch": True})
    assert kernels == ("s1", "s2", "comb")
    assert calls[-1] == ("decode", True, True, True, True, False, False, True, 0)
    assert args == {"external": True, "m64": True, "w8": True, "reduce_routes": True, "pipelined_dispatch": True,
                    "fuse_stage2": False, "split_hot_experts": False, "compute_inter": 0}
    assert isinstance(args["compute_inter"], int) and args["compute_inter"] is not False
    _, args = pcc.petit_kernels(Old(), (True, False, False, True), {})
    assert calls[-1] == ("old", True, False, False, True, False) and args == {
        "external": True, "m64": False, "w8": False, "reduce_routes": True}


def test_petit_named_constexprs_by_the_jits_argument_names():
    """PETIT_NAMED_CONSTEXPR_RULE: a jit with SOLUTION_ID (#5023 on) takes its upper-case arguments by name, from the
    solution, the tree's source_key and the Kernels arguments; a jit without it gets None (the configuration object
    stays its last argument, and neither callable is called); an upper-case argument no Kernels argument names is
    refused."""
    jit = types.SimpleNamespace(__name__="MegaMoEStage1", arg_names=[
        "w13", "num_tokens", "live_rows", "SOLUTION_ID", "SOURCES", "EXTERNAL", "M64", "W8", "SPLIT_HOT_EXPERTS",
        "PIPELINED_DISPATCH", "COMPUTE_INTER"])
    args = {"external": True, "m64": True, "w8": False, "reduce_routes": True, "split_hot_experts": False,
            "pipelined_dispatch": True, "compute_inter": 2304}
    assert pcc.petit_named_constexprs(jit, lambda: "SOL", lambda: "SRC", args) == {
        "SOLUTION_ID": "SOL", "SOURCES": "SRC", "EXTERNAL": True, "M64": True, "W8": False,
        "SPLIT_HOT_EXPERTS": False, "PIPELINED_DISPATCH": True, "COMPUTE_INTER": 2304}

    def never():
        raise AssertionError("called for a jit from before #5023")
    old = types.SimpleNamespace(arg_names=["w13", "num_tokens", "Kernel"])
    assert pcc.petit_named_constexprs(old, never, never, args) is None
    odd = types.SimpleNamespace(__name__="MegaMoEStage2", arg_names=["SOLUTION_ID", "SOURCES", "NEW_MODE"])
    with pytest.raises(SystemExit, match="NEW_MODE"):
        pcc.petit_named_constexprs(odd, lambda: "SOL", lambda: "SRC", args)


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "per-stage Petit kernels")
@pytest.mark.parametrize("argv", [["--kernel", "stage1"], ["--kernel", "stage1", "--stage1-tile", "m64w8"],
                                  ["--kernel", "stage2"], ["--kernel", "combine"]])
def test_petit_stages_compile_on_the_tree_given(tmp_path, argv):
    """The per-stage Petit kernels at --ep 8 on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run,
    on a tree before #5023 (the configuration object) and from it on (PETIT_NAMED_CONSTEXPR_RULE: the named
    constexprs, listed on the info line, and the stages' LDS request as Invoke passes it, which the listing then
    reserves); before this rule TokenSpeed 5bee7b92 and later failed with "missing ... 'SOURCES', 'EXTERNAL', 'M64',
    and 'W8'" and the decode-modes branch with "Kernels() missing ... 'fuse_stage2'"."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--ep", "8", *argv, "--asm-out", str(tmp_path / "k.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    listing = (tmp_path / "k.s").read_text()
    stage = {"stage1": "MegaMoEStage1", "stage2": "MegaMoEStage2", "combine": "MegaMoECombine"}[argv[1]]
    assert stage in listing
    info = dict(kv.split("=", 1) for kv in done.stdout.split() if "=" in kv)
    kernel_py = tree / ("tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/gluon_petit/lib/moe/rocm/mega_moe/"
                        "mega_moe_two_stage_kernel.py")
    named = "SOLUTION_ID: l.constexpr" in kernel_py.read_text()  # #5023 on (1c3bf6495)
    assert ("constexprs" in info) == named, done.stdout
    if named:
        assert info["constexprs"].startswith("SOLUTION_ID="), done.stdout
        if argv[1] == "combine":
            assert "lds" not in info and "REDUCE_ROUTES=True" in info["constexprs"]
        else:
            assert info["lds"] == pcc._asm_field(listing, ".amdhsa_group_segment_fixed_size"), done.stdout
            assert "EXTERNAL=True" in info["constexprs"]
        if argv[1] == "stage1":
            tile = "M64=True,W8=True" if "m64w8" in argv else "M64=False,W8=False"
            assert tile in info["constexprs"]


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its MXFP8 "
                    "decode GEMM")
def test_mxfp8_decode_compiles_its_own_config_on_the_tree_given(tmp_path):
    """--kernel mxfp8_decode without --config on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run:
    the config the tree's _choose_config picks, its UE8M0 one on a tree whose _choose_config takes fp32_scales
    (before, a TypeError there: "missing 1 required positional argument: 'fp32_scales'")."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "mxfp8_decode", "--mnk", "6,5120,4096",
                           "--asm-out", str(tmp_path / "dec.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "kernel=mxfp8_decode mnk=6,5120,4096 config=" in done.stdout
    assert "v_mfma" in (tmp_path / "dec.s").read_text()

def test_compute_inter_applies_to_stage1_and_stage2_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--compute-inter", "2304", "--kernel"]
    for kernel in ("combine", "combine_residual", "trace_ping", "mxfp8_decode --mnk 6,5120,4096"):
        with pytest.raises(SystemExit):
            pcc.main(base + kernel.split())
        assert f"--compute-inter applies to the stage1 and stage2 kernels only, not {kernel.split()[0]}" in \
            capsys.readouterr().err
    for bad in ("2300", "256"):
        with pytest.raises(SystemExit):
            pcc.main(["compile", "--ts-src", str(tmp_path), "--compute-inter", bad, "--kernel", "stage1"])
        assert "--compute-inter must be a multiple of 256, at least 512" in capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "logical-intermediate kernels")
def test_compute_inter_compiles_on_the_tree_given(tmp_path):
    """--compute-inter 2304 on stage2 at --ep 8 on the tree COMPILE_CHECK_TS_SRC names, under
    board/no-gpu/no-gpu-run: a tree whose Kernels takes compute_inter compiles it (the info line says so); a tree
    without it is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "stage2", "--ep", "8", "--compute-inter", "2304",
                           "--asm-out", str(tmp_path / "li.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    if "has no TOKENSPEED_PETIT_LOGICAL_INTER" in done.stderr:
        pytest.skip(f"{tree} has no TOKENSPEED_PETIT_LOGICAL_INTER")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " compute_inter=2304 " in done.stdout
    assert "MegaMoEStage2" in (tmp_path / "li.s").read_text()


def test_finish_combine_and_zero_filler_apply_to_their_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for kernel in ("stage1", "stage1_fused", "stage2", "combine", "combine_residual", "trace_ping"):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--finish-combine"])
        assert f"--finish-combine applies to stage1_fused_combine only, not {kernel}" in capsys.readouterr().err
    for kernel in ("stage1", "stage1_fused", "stage2", "combine_residual", "trace_ping"):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--zero-filler"])
        assert f"--zero-filler applies to combine and stage1_fused_combine only, not {kernel}" in \
            capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "finish-combine and zero-filler kernels")
def test_finish_combine_and_zero_filler_compile_on_the_tree_given(tmp_path):
    """--zero-filler on combine, and --finish-combine --zero-filler on stage1_fused_combine, at --ep 8 on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree whose Kernels takes the keywords compiles
    them (the info line says so); a tree without them is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    for name, args, kernel_name, info in (
            ("zf", ["--kernel", "combine", "--zero-filler"], "MegaMoECombine", " zero_filler=True "),
            ("fc2", ["--kernel", "stage1_fused_combine", "--finish-combine", "--zero-filler"],
             "MegaMoEStage12Combine", " finish_combine=True zero_filler=True ")):
        done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), "--ep", "8", *args, "--asm-out", str(tmp_path / f"{name}.s")],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / f"tc-{name}")},
                              capture_output=True, text=True)
        if "has no TOKENSPEED_PETIT_" in done.stderr:
            pytest.skip(f"{tree}: {done.stderr.strip().splitlines()[-1]}")
        assert done.returncode == 0, done.stderr[-2000:]
        assert info in done.stdout
        assert kernel_name in (tmp_path / f"{name}.s").read_text()


def test_share_w2_applies_to_fused_m64w8_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for kernel, tile in (("stage1", "m64w8"), ("stage2", None), ("combine", None), ("stage1_fused", None),
                         ("stage1_fused", "m64w4"), ("stage1_fused_combine", "m32")):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--share-w2"] + (["--stage1-tile", tile] if tile else []))
        err = capsys.readouterr().err
        assert "--share-w2 applies to stage1_fused and stage1_fused_combine at --stage1-tile m64w8 only" in err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "shared-W2 kernels")
def test_share_w2_compiles_on_the_tree_given(tmp_path):
    """--share-w2 on stage1_fused at --stage1-tile m64w8, at --ep 8 on the tree COMPILE_CHECK_TS_SRC names, under
    board/no-gpu/no-gpu-run: a tree whose Kernels takes share_w2 compiles it (the info line says so); a tree without it
    is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "stage1_fused", "--ep", "8", "--stage1-tile", "m64w8", "--share-w2",
                           "--asm-out", str(tmp_path / "w2.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    if "has no TOKENSPEED_PETIT_STAGE2_SHARE_W2" in done.stderr:
        pytest.skip(f"{tree} has no TOKENSPEED_PETIT_STAGE2_SHARE_W2")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " share_w2=True " in done.stdout
    assert "MegaMoEStage12" in (tmp_path / "w2.s").read_text()


def test_lists_ahead_applies_to_pipelined_stage1_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for args in (["stage2", "--lists-ahead"], ["combine", "--lists-ahead"], ["stage1", "--lists-ahead"],
                 ["stage1_fused", "--stage1-tile", "m64w8", "--lists-ahead"]):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert "--lists-ahead applies to the stage1 kernels with --pipelined-dispatch only" in \
            capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "lists-ahead kernels")
def test_lists_ahead_compiles_on_the_tree_given(tmp_path):
    """--pipelined-dispatch --lists-ahead on stage1, at --ep 8 on the tree COMPILE_CHECK_TS_SRC names, under
    board/no-gpu/no-gpu-run: a tree whose Kernels takes lists_ahead compiles it (the info line says so); a tree
    without it, or without the pipelined dispatch it rides on (TokenSpeed main 2e9b2d76, refused for that first), is
    refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "stage1", "--ep", "8", "--pipelined-dispatch", "--lists-ahead",
                           "--asm-out", str(tmp_path / "la.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    for switch in ("TOKENSPEED_PETIT_PUSH_LISTS_AHEAD", "TOKENSPEED_PETIT_PIPELINED_DISPATCH"):
        if f"has no {switch}" in done.stderr:
            pytest.skip(f"{tree} has no {switch}")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " lists_ahead=True " in done.stdout
    assert "MegaMoEStage1" in (tmp_path / "la.s").read_text()


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "replicated geometry and replica kernel")
def test_replicated_profile_and_replica_hash_compile_on_the_tree_given(tmp_path):
    """--profile dsv41_flash_r32 (416 slots at EP8) on stage1 and the replica_hash kernel, on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree that has them compiles both (the info lines
    say so); a tree without them is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")}

    def run(*args):
        return subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), *args], env=env, capture_output=True, text=True)

    done = run("--kernel", "stage1", "--profile", "dsv41_flash_r32", "--ep", "8", "--asm-out", str(tmp_path / "r.s"))
    if "has no dsv41_flash_r32 profile" in done.stderr:
        pytest.skip(f"{tree} has no dsv41_flash_r32 profile")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=stage1 ep=8 ") and "MegaMoEStage1" in (tmp_path / "r.s").read_text()
    done = run("--kernel", "replica_hash", "--asm-out", str(tmp_path / "h.s"))
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=replica_hash ")
    assert "_dispatch_topk_ids_hashed_kernel" in (tmp_path / "h.s").read_text()


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "gpt-oss-120b Petit launches")
def test_petit_launch_takes_the_biased_gpt_oss_profile_on_the_tree_given(tmp_path):
    """--profile gpt_oss_120b (the owner test's one profile with biases, EP8) on petit_launch, on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: at 466 rows a rank (a four-wave 64-row stage-1 tile)
    the call's launches compile with the profile's logical width; a tree without the profile is refused with the
    reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {k: v for k, v in os.environ.items() if not k.startswith("TOKENSPEED_PETIT_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", TRITON_CACHE_DIR=str(tmp_path / "tc"))
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "petit_launch", "--profile", "gpt_oss_120b", "--ep", "8",
                           "--rows", "466", "--capacity", "4096"], env=env, capture_output=True, text=True)
    if "has no gpt_oss_120b profile" in done.stderr:
        pytest.skip(f"{tree} has no gpt_oss_120b profile")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=petit_launch ep=8 capacity=4096 rows=466 stage1_tile=m64_w4 ")
    assert "MegaMoECombine" in done.stdout


def test_profiles_name_every_owner_test_profile():
    """r3-tools2 and r3-listings (dsv41-mi355-petit-decode-modes): a dispatch change reaches dsv4, kimi_k3 and
    muse_spark, and --profile knew none of them, so no listing check could cover those geometries."""
    assert {"dsv4": "_DSV4_PROFILE", "kimi_k3": "_KIMI_K3_PROFILE",
            "muse_spark": "_MUSE_SPARK_PROFILE"}.items() <= pcc.PROFILES.items()


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "other EP8 Petit launches")
@pytest.mark.parametrize("profile", ["dsv4", "kimi_k3", "muse_spark"])
def test_petit_launch_takes_the_other_ep8_profiles_on_the_tree_given(tmp_path, profile):
    """--profile dsv4, kimi_k3 and muse_spark (the owner test's other EP8-only profiles) on petit_launch, on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: at 466 rows a rank the call's launches compile; a tree
    without the profile is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {k: v for k, v in os.environ.items() if not k.startswith("TOKENSPEED_PETIT_")}
    env.update(PYTHONDONTWRITEBYTECODE="1", TRITON_CACHE_DIR=str(tmp_path / "tc"))
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "petit_launch", "--profile", profile, "--ep", "8",
                           "--rows", "466", "--capacity", "4096"], env=env, capture_output=True, text=True)
    if f"has no {profile} profile" in done.stderr:
        pytest.skip(f"{tree} has no {profile} profile")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=petit_launch ep=8 capacity=4096 rows=466 ")
    assert "MegaMoECombine" in done.stdout


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its router "
                    "top-k kernels")
def test_router_topk_kernels_compile_on_the_tree_given(tmp_path):
    """--kernel sqrt_softplus_topk (Triton) and gluon_sqrt_softplus_topk (gfx950, --splits 8: the router GEMV's
    partials), bias and hash routing, on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run; with
    --route-remap a tree whose launchers take route_remap compiles the epilogue (more instructions), a tree without
    it is refused with the reason (the remap part then skips)."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")}

    def run(*args):
        return subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), *args], env=env, capture_output=True, text=True)

    plain = {}
    for kernel, name, extra in (("sqrt_softplus_topk", "_sqrt_softplus_topk_kernel", ()),
                                ("gluon_sqrt_softplus_topk", "gluon_sqrt_softplus_topk_gfx950", ("--splits", "8"))):
        for routing in ("bias", "hash"):
            out = tmp_path / f"{kernel}-{routing}.s"
            done = run("--kernel", kernel, "--routing", routing, *extra, "--asm-out", str(out))
            assert done.returncode == 0, done.stderr[-2000:]
            assert done.stdout.startswith(f"kernel={kernel} routing={routing} ")
            assert " route_remap=0 " in done.stdout and name in out.read_text()
            plain[kernel, routing] = len(pcc.instructions(out.read_text()))
    done = run("--kernel", "sqrt_softplus_topk", "--route-remap", "8", "--asm-out", str(tmp_path / "r.s"))
    if "has no fused route remap" in done.stderr:
        pytest.skip(f"{tree} has no fused route remap")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " route_remap=8 " in done.stdout
    assert len(pcc.instructions((tmp_path / "r.s").read_text())) > plain["sqrt_softplus_topk", "bias"]
    done = run("--kernel", "gluon_sqrt_softplus_topk", "--splits", "8", "--route-remap", "1", "--asm-out",
               str(tmp_path / "g.s"))
    assert done.returncode == 0, done.stderr[-2000:]
    assert " splits=8 route_remap=1 " in done.stdout
    assert len(pcc.instructions((tmp_path / "g.s").read_text())) > plain["gluon_sqrt_softplus_topk", "bias"]


def test_router_topk_options_apply_to_the_topk_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for args, why in ((["replica_hash", "--route-remap", "8"], "--routing, --splits and --route-remap apply to"),
                      (["stage1", "--routing", "hash"], "--routing, --splits and --route-remap apply to"),
                      (["sqrt_softplus_topk", "--splits", "0"], "--splits applies to the top-k kernels"),
                      (["gluon_sqrt_softplus_topk", "--splits", "0"], "--splits applies to"),
                      (["router_splitk_gemm", "--config", "32,64,256"], "--config takes 4 to 6 ints"),
                      (["router_splitk_gemm", "--mnk", "1,2,3"], "--mnk and --config apply to"),
                      (["router_splitk_gemm", "--splits", "4"], "--routing, --splits and --route-remap apply to"),
                      (["replica_hash", "--rows", "470"], "--rows applies to"),
                      (["sqrt_softplus_topk", "--route-remap", "4"], "invalid choice")):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert why in capsys.readouterr().err


def test_eplb_routing_takes_no_petit_options(tmp_path, capsys):
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "eplb_routing", "--ep", "8"])
    assert "--ep and --capacity apply to the Petit kernels" in capsys.readouterr().err


def test_eplb_routing_needs_the_staging_kernel(tmp_path, capsys):
    """A tree without MegaMoE's staging kernel file is refused before anything of it is imported."""
    with pytest.raises(SystemExit, match="needs a TokenSpeed with tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/"
                                         "_deep_gemm/mega_moe_stage.py"):
        pcc.compile_kernel(tmp_path, "eplb_routing")


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its online "
                    "EPLB routing launch")
def test_eplb_routing_compiles_on_the_tree_given(tmp_path):
    """--kernel eplb_routing on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: the staging
    kernel's routing-only form (no activations) at the 64-row token tile, with its EPLB arguments."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")}
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "eplb_routing", "--asm-out", str(tmp_path / "e.s")],
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=eplb_routing rows=582 block_m=64 ")
    asm = (tmp_path / "e.s").read_text()
    assert "_stage_mxfp4_mega_moe_inputs_kernel" in asm and "atomic" in asm


def test_replica_hash_takes_no_petit_options(tmp_path, capsys):
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "replica_hash", "--ep", "8"])
    assert "--ep and --capacity apply to the Petit kernels" in capsys.readouterr().err


def test_combine_reducers_applies_to_the_finish_handoff_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for args in (["stage1_fused", "--stage1-tile", "m64w8", "--combine-reducers", "128"],
                 ["combine", "--combine-reducers", "128"],
                 ["stage1_fused_combine", "--combine-reducers", "128"]):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert "--combine-reducers applies to stage1_fused_combine with --finish-combine only" in \
            capsys.readouterr().err
    for value in ("0", "100", "-8"):
        with pytest.raises(SystemExit):
            pcc.main(base + ["stage1_fused_combine", "--finish-combine", "--combine-reducers", value])
        assert "--combine-reducers must be a positive multiple of 8" in capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "combine-reducers kernels")
def test_combine_reducers_compiles_on_the_tree_given(tmp_path):
    """--finish-combine --combine-reducers 128 on stage1_fused_combine at --stage1-tile m64w8, at --ep 8 on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree whose Kernels takes combine_reducers compiles it
    (the info line says so); a tree without it is refused with the reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "stage1_fused_combine", "--ep", "8", "--stage1-tile", "m64w8",
                           "--finish-combine", "--combine-reducers", "128", "--asm-out", str(tmp_path / "r.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    # a tree without the reducers, or without the finishing combine they need (main and the trees on it, which refuse
    # --finish-combine first), is refused with the reason
    for lacking in ("TOKENSPEED_PETIT_COMBINE_REDUCERS", "TOKENSPEED_PETIT_FUSED_COMBINE=2"):
        if f"has no {lacking}" in done.stderr:
            pytest.skip(f"{tree} has no {lacking}")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " combine_reducers=128 " in done.stdout
    assert "MegaMoEStage12Combine" in (tmp_path / "r.s").read_text()


def test_weight_policy_and_stage2_quad_apply_to_their_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for kernel in ("stage1", "stage2", "combine", "stage2_m64"):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--weight-policy"])
        assert "--weight-policy applies to stage1_fused and stage1_fused_combine only" in capsys.readouterr().err
    for args in (["stage1_fused", "--stage1-tile", "m64w8", "--stage2-quad"],
                 ["stage1_fused_combine", "--stage1-tile", "m64w8", "--weight-policy", "--stage2-quad"]):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert "--stage2-quad applies with --share-w2 only" in capsys.readouterr().err
    for kernel, tile in (("stage1", "m64w8"), ("stage2", None), ("stage1_fused", None),
                         ("stage1_fused", "m64w4"), ("stage1_fused_combine", "m32")):
        with pytest.raises(SystemExit):
            pcc.main(base + [kernel, "--share-w13"] + (["--stage1-tile", tile] if tile else []))
        assert "--share-w13 applies to stage1_fused and stage1_fused_combine at --stage1-tile m64w8 only" in \
            capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its "
                    "weight-policy and quad kernels")
def test_weight_policy_and_stage2_quad_compile_on_the_tree_given(tmp_path):
    """--weight-policy, --share-w2 --stage2-quad and --share-w13, each on stage1_fused at --stage1-tile m64w8, at --ep 8 on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree whose Kernels takes the keyword compiles it (the
    info line says so); a tree without it is refused with the reason (the TokenSpeed campaign branch carries
    TOKENSPEED_PETIT_WEIGHT_POLICY only, so there the other two are refused and the first compiles; --stage2-quad
    rides on --share-w2, which TokenSpeed main 2e9b2d76 refuses first), and the test skips when the tree has none of
    the three."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    missing = []
    for name, args, info, switch in (
            ("wp", ["--weight-policy"], " weight_policy=True ", "TOKENSPEED_PETIT_WEIGHT_POLICY"),
            ("q4", ["--share-w2", "--stage2-quad"], " share_w2=True share_w2_quad=True ",
             ("TOKENSPEED_PETIT_STAGE2_QUAD", "TOKENSPEED_PETIT_STAGE2_SHARE_W2")),
            ("w13", ["--share-w13"], " share_w13=True ", "TOKENSPEED_PETIT_STAGE1_SHARE_W13")):
        done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), "--kernel", "stage1_fused", "--ep", "8", "--stage1-tile",
                               "m64w8", *args, "--asm-out", str(tmp_path / f"{name}.s")],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / f"tc-{name}")},
                              capture_output=True, text=True)
        refused = [x for x in ((switch,) if isinstance(switch, str) else switch) if f"has no {x}" in done.stderr]
        if refused:
            assert done.returncode != 0
            missing.append(refused[0])
            continue
        assert done.returncode == 0, done.stderr[-2000:]
        assert info in done.stdout
        assert "MegaMoEStage12" in (tmp_path / f"{name}.s").read_text()
    if len(missing) == 3:
        pytest.skip(f"{tree} has none of {', '.join(missing)}")


def test_mxfp8_large_needs_mnk_and_a_three_int_config(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_large"]
    with pytest.raises(SystemExit):
        pcc.main(base)
    assert "--kernel mxfp8_large needs --mnk M,N,K" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        pcc.main(base + ["--mnk", "600,5120,8192", "--config", "128,128,128,2,2,3,1,8"])
    assert "--config takes 3 ints for --kernel mxfp8_large" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # the decode kernel keeps its 8 ints
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_decode", "--mnk", "6,5120,4096",
                  "--config", "128,128,1"])
    assert "--config takes 8 ints for --kernel mxfp8_decode" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        pcc.main(base + ["--mnk", "600,5120,8192", "--config", "128,128,1", "--fp32-scales"])
    assert "--fp32-scales applies to --kernel mxfp8_large without --config only" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_decode", "--mnk", "6,5120,4096",
                  "--fp32-scales"])
    with pytest.raises(SystemExit):
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "stage2", "--mnk", "600,5120,8192"])
    assert pcc.CONFIG_INTS == {"mxfp8_decode": 8, "mxfp8_large": 3, "mxfp8_grouped": 8}


def test_shuffled_scales_apply_to_the_ue8m0_large_tile_only(tmp_path, capsys):
    """--shuffled-scales (main's #4563 weight-scale order, as main's served call passes it) is a mode of
    --kernel mxfp8_large with UE8M0 scales: refused for another kernel and with --fp32-scales."""
    base = ["compile", "--ts-src", str(tmp_path), "--shuffled-scales", "--kernel"]
    for args in (["mxfp8_decode", "--mnk", "6,5120,4096"], ["mxfp8_large", "--mnk", "600,5120,8192",
                                                             "--fp32-scales"]):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert "--shuffled-scales applies to --kernel mxfp8_large with UE8M0 scales only" in capsys.readouterr().err


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed main tree (#4563, #4688) to "
                    "compile its served MXFP8 calls")
def test_mxfp8_main_served_calls_compile_on_the_tree_given(tmp_path):
    """On a TokenSpeed main tree (its decode._launch takes swiglu and B_preshuffled positionally, #4578 and #4688;
    its large-tile launcher shuffled_B_scales, #4563), under board/no-gpu/no-gpu-run: the decode GEMM's plain
    launch (before, a TypeError: "missing 2 required positional arguments"), its preshuffled weight's own config
    at 96 x 4096 x 1280 (the indexer wq_b), and the 256x256 tile reading the shuffled scales at 22,408 rows; a tree
    without them says so (exit 1)."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"

    def run(*args):
        return subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), *args, "--asm-out", str(tmp_path / "k.s")],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                              capture_output=True, text=True)
    decode = tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py"
    if "    swiglu,\n    B_preshuffled,\n" not in decode.read_text():
        pytest.skip(f"{tree} has no main decode._launch (swiglu, B_preshuffled)")
    done = run("--kernel", "mxfp8_decode", "--mnk", "200,5120,8192")
    assert done.returncode == 0, done.stderr[-2000:]
    assert "kernel=mxfp8_decode mnk=200,5120,8192 config=" in done.stdout
    done = run("--kernel", "mxfp8_decode", "--mnk", "96,4096,1280", "--b-preshuffled")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " b_preshuffled=True " in done.stdout
    done = run("--kernel", "mxfp8_large", "--mnk", "22408,5120,8192", "--shuffled-scales")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " shuffled_scales=True config=256,256,1 " in done.stdout


def test_a_kernel_is_refused_on_a_tree_without_its_file(tmp_path):
    """compile_kernel refuses a TREE_FILES kernel on a tree without its source file, naming the file, before
    importing anything of the tree (an installed TokenSpeed elsewhere on sys.path does not stand in)."""
    for kernel, (path, _) in pcc.TREE_FILES.items():
        assert kernel in pcc.KERNELS
        with pytest.raises(SystemExit) as refused:
            pcc.compile_kernel(tmp_path, kernel, mnk=(450, 1024, 4096))
        assert f"compile_check.py compile --kernel {kernel} needs a TokenSpeed with {path}" in str(refused.value)


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its MXFP8 "
                    "large-tile GEMM")
def test_mxfp8_large_compiles_on_the_tree_given(tmp_path):
    """--kernel mxfp8_large on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: the 256x256 tile
    (async scales, the 32x32x64 scaled MFMA, a reduce for its 4 splits); then a 128x128 tile, which a tree before
    the 128-column UE8M0 tiles refuses with the compiler's message (exit 1, the split's "2 elements per thread")
    and a later tree compiles on the 16x16x128 MFMA without a reduce. A tree whose mm.py has no
    _native_launch_config (TokenSpeed main 2e9b2d76) takes no --config and is refused with the reason: the test then
    skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"

    def run(*config):
        return subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), "--kernel", "mxfp8_large", "--mnk", "600,5120,8192",
                               *config, "--asm-out", str(tmp_path / "large.s")],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                              capture_output=True, text=True)
    done = run("--config", "256,256,4")
    if "needs a TokenSpeed whose mm.py has _native_launch_config" in done.stderr:
        pytest.skip(f"{tree}'s mm.py has no _native_launch_config: --kernel mxfp8_large takes no --config there")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " config=256,256,4 waves=2x4 scale_mode=async grid=240 reduce=True " in done.stdout
    assert "mfma_op=v_mfma_scale_f32_32x32x64_f8f6f4" in done.stdout
    done = run("--config", "128,128,1")
    if done.returncode == 1:
        assert "requires at least 2 elements per thread" in done.stderr
        assert "mxfp8_large mnk=600,5120,8192 config=128,128,1 compile error" in done.stderr
        pytest.skip(f"{tree} has no 128-column UE8M0 tile")
    assert done.returncode == 0, done.stderr[-2000:]
    assert " config=128,128,1 waves=2x4 scale_mode=async grid=200 reduce=False " in done.stdout
    assert "mfma_op=v_mfma_scale_f32_16x16x128_f8f6f4" in done.stdout


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its MXFP8 "
                    "large-tile GEMM")
def test_mxfp8_large_config_holds_outside_the_dep8_tables_on_the_tree_given(tmp_path):
    """--kernel mxfp8_large --config 128,256,1 at 32,768 rows of the shared expert's gate_up (4608 x 5120) on the
    tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: rows where the DEP8 table runs main's tile with
    its launch options (LAUNCH, not TABLES) still compile the requested 128x256 tile (r2-n1 got config=256,256,1,
    grid=2304, exit 0 there, the 128x256 tile only with TOKENSPEED_DSV41_MXFP8_DEP8=1)."""
    tree = Path(SELECTED_TREE).resolve()
    if "def _native_launch_config" not in (tree / pcc.TREE_FILES["mxfp8_large"][0]).read_text():
        pytest.skip(f"{tree}'s mm.py has no _native_launch_config: --kernel mxfp8_large takes no --config there")
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                           "--ts-src", str(tree), "--kernel", "mxfp8_large", "--mnk", "32768,4608,5120",
                           "--config", "128,256,1", "--asm-out", str(tmp_path / "large.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert " config=128,256,1 waves=2x4 scale_mode=async grid=4608 reduce=False " in done.stdout


FAKE_MM = """\
from collections import namedtuple

import torch

from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8 import dep8_regions

_NativeLaunchConfig = namedtuple("_NativeLaunchConfig", "block_m block_n splits")
_NATIVE_TUNED_CONFIGS = {}
gluon_mm_mxfp8_gfx950 = None
gluon_mm_mxfp8_reduce_gfx950 = None
IGNORE_TABLE = False


def growing_stream_scratch(key, numel, dtype, device):
    raise AssertionError("the tool replaces the scratch")


def _native_launch_config(m, n, k):
    ranges = _NATIVE_TUNED_CONFIGS.get((n, k), ()) if dep8_regions.uses_tables(n, k, m) else ()
    for first, last, config in ranges:
        if first <= m <= last and not IGNORE_TABLE:
            return config
    return _NativeLaunchConfig(256, 256, 1)


def launch_gluon_mm_mxfp8_gfx950(a, b, a_s, b_s, dtype, alpha=None, block_size=None, out=None):
    assert a.is_cuda  # the tool's CPU tensors pass the device check
    m, k = a.shape
    n = b.shape[0]
    c = _native_launch_config(m, n, k)
    grid = ((m // c.block_m) * (n // c.block_n) * c.splits,)
    gluon_mm_mxfp8_gfx950[grid](a, BLOCK_M=c.block_m, BLOCK_N=c.block_n, SPLITS=c.splits, WARPS_M=2, WARPS_N=4,
                                SCALE_MODE=1)
"""

FAKE_DEP8_REGIONS = """\
seen = []


def uses_tables(n, k, rows):
    seen.append((n, k, rows))
    return rows <= 8192  # the TABLES rows; above them LAUNCH (main's tile)
"""


def test_mxfp8_large_config_is_the_compiled_tile_at_any_row(tmp_path, monkeypatch, capsys):
    """--config at rows where the tree's mm.py reads _NATIVE_TUNED_CONFIGS only behind dep8_regions.uses_tables
    (32,768 rows: the DEP8 table's LAUNCH rows) is still the compiled tile: uses_tables is forced for that launch's
    N, K and M during the call, and the regions' function and the table are restored after. A launcher that still
    compiles another tile is refused with exit 2 naming both (r2-n1: config=256,256,1 printed with exit 0)."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8"
    pkg.mkdir(parents=True)
    for d in (pkg, *list(pkg.parents)[:4]):
        (d / "__init__.py").touch()
    (pkg / "mm.py").write_text(FAKE_MM)
    (pkg / "dep8_regions.py").write_text(FAKE_DEP8_REGIONS)
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=4096))
    mm = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.mm")
    regions = mm.dep8_regions
    mm.gluon_mm_mxfp8_gfx950 = mm.gluon_mm_mxfp8_reduce_gfx950 = Kernel()
    uses_tables = regions.uses_tables
    _, info = pcc._compile_mxfp8_large(32768, 4608, 5120)
    assert info["config"] == "256,256,1" and info["grid"] == 2304
    _, info = pcc._compile_mxfp8_large(32768, 4608, 5120, (128, 256, 1))
    assert info["config"] == "128,256,1" and info["grid"] == 4608
    assert "uses_tables forced" in capsys.readouterr().err
    assert regions.uses_tables is uses_tables and mm._NATIVE_TUNED_CONFIGS == {}
    assert regions.uses_tables(4608, 5120, 32768) is False
    _, info = pcc._compile_mxfp8_large(4096, 4608, 5120, (128, 128, 1))  # a TABLES row: nothing forced
    assert info["config"] == "128,128,1" and "uses_tables forced" not in capsys.readouterr().err
    mm.IGNORE_TABLE = True
    with pytest.raises(SystemExit) as refused:
        pcc._compile_mxfp8_large(32768, 4608, 5120, (128, 64, 1))
    assert refused.value.code == pcc.CONFIG_MISMATCH_EXIT == 2
    assert ("--config 128,64,1 was not compiled: the tree's launcher compiled config=256,256,1"
            in capsys.readouterr().err)
    assert regions.uses_tables is uses_tables and mm._NATIVE_TUNED_CONFIGS == {}


def test_route_checks_its_options(tmp_path, capsys):
    """route takes --shape NAME=N,K (K a multiple of 32) and --rows LO-HI, and refuses a tree without mm.py before
    importing anything of it."""
    base = ["route", "--ts-src", str(tmp_path)]
    for args, message in ((["--shape", "wq_b=32768"], "--shape takes NAME=N,K"),
                          (["--shape", "=32768,1280"], "--shape takes NAME=N,K"),
                          (["--shape", "wq_b=32768,1000"], "K must be a multiple of 32"),
                          (["--shape", "wq_b=32768,1280", "--rows", "512"], "--rows takes LO-HI"),
                          (["--shape", "wq_b=32768,1280", "--rows", "9-8"], "--rows takes LO-HI")):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert message in capsys.readouterr().err
    with pytest.raises(SystemExit, match="route needs a TokenSpeed with .*gemm/mxfp8/mm.py"):
        pcc.main(base + ["--shape", "wq_b=32768,1280"])


def test_route_outside_checks_its_option_and_tree(tmp_path, capsys):
    """route --outside takes MODULE:TABLE and refuses a tree without tokenspeed_kernel/regions.py before importing
    anything of it."""
    base = ["route", "--ts-src", str(tmp_path), "--shape", "wq_b=32768,1280"]
    for value in ("dep8_regions", ":TABLE", "module:"):
        with pytest.raises(SystemExit):
            pcc.main(base + ["--outside", value])
        assert "--outside takes MODULE:TABLE" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        pcc.main(base + ["--spans"])
    assert "--spans applies with --outside only" in capsys.readouterr().err
    mm = tmp_path / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/mm.py"
    mm.parent.mkdir(parents=True)
    mm.write_text("")
    with pytest.raises(SystemExit, match="route --outside needs a TokenSpeed with .*tokenspeed_kernel/regions.py"):
        pcc.main(base + ["--outside", "m:T"])


def test_route_outside_spans_follow_the_table():
    """OUTSIDE_RULE: each shape's key (platform, any model and layout, (N, K)) and --rows go to the table's
    outside_spans; its spans come back per shape, in order."""
    from types import SimpleNamespace

    class Table:
        def __init__(self):
            self.keys = []

        def outside_spans(self, key, axis, within):
            self.keys.append((key, axis, within))
            n = key["shape"][0]
            return [SimpleNamespace(lo=within[0], hi=n - 1), SimpleNamespace(lo=n + 100, hi=within[1])]

    regions = SimpleNamespace(RegionKey=lambda **kw: kw, Span=lambda lo, hi: (lo, hi))
    table = Table()
    spans = pcc.outside_spans(regions, table, [("a", 300, 64), ("b", 500, 128)], 1, 1000, "gfx950")
    assert spans == [("a", 300, 64, 1, 299), ("a", 300, 64, 400, 1000), ("b", 500, 128, 1, 499),
                     ("b", 500, 128, 600, 1000)]
    assert [k[0] for k in table.keys] == [
        {"platform": "gfx950", "model": "any", "layout": "any", "rows": 1, "shape": (n, k)}
        for n, k in ((300, 64), (500, 128))]
    assert {(axis, within) for _, axis, within in table.keys} == {("rows", (1, 1000))}


def _fake_route_tree(tmp_path, monkeypatch, flags):
    """A TokenSpeed stand-in for route (no TokenSpeed import): the decode kernel up to 256 rows (config
    128,64,128,2,2,4,1,8), the 256x256 tile above; flags "main" (no launch flag), "regions" (50361f2e's: the DEP8
    launch options from 200 rows through dep8_regions and _large_tile_launch_options) or "switches" (a937d3a1's:
    LDS scales on every row, MXFP8_DESC_WALK on, MXFP8_QUADRANT_STORE off) or "nt" ("regions" with r3-gemm's
    mm._nt_store_launch_option: NT_STORE_ALLOWED on one-split rows 258-259, the rows below 258 at two splits)."""
    import types
    (tmp_path / pcc.TREE_FILES["mxfp8_large"][0]).parent.mkdir(parents=True)
    (tmp_path / pcc.TREE_FILES["mxfp8_large"][0]).write_text("")
    gemm = types.SimpleNamespace(_mm_traits=lambda *a, M, N, K, **kw: {"M": M},
                                 _gemm_format_signature=lambda *a: "mxfp8")
    def select_kernel(*args, traits):
        return types.SimpleNamespace(name="gluon_mm_mxfp8_decode_gfx950" if traits["M"] <= 256 else
                                     "gluon_mm_mxfp8_gfx950")

    selection = types.SimpleNamespace(NoKernelFoundError=LookupError, select_kernel=select_kernel)
    mm = types.SimpleNamespace(_native_launch_config=lambda m, n, k: types.SimpleNamespace(block_m=256, block_n=256,
                                                                                         splits=1),
                               MXFP8_K_UNROLL=256)
    decode = types.SimpleNamespace(_choose_config=lambda m, n, k, fp32: (128, 64, 128, 2, 2, 4, 1, 8))
    if flags != "main":
        decode._lds_scales = lambda config, k, a_s, b_s, stride: a_s.dtype.itemsize == 1 and k % config[2] == 0
        decode._scale_chunk = lambda config, k, lds: 8 if lds else 1
        decode._PER_STAGE_SCALE_CONFIGS = frozenset()
    if flags == "nt":  # r3-gemm's P2n: one-split large-tile rows of its region (here 258-259) store non-temporally
        mm._native_launch_config = lambda m, n, k: types.SimpleNamespace(block_m=256, block_n=256,
                                                                        splits=2 if m < 258 else 1)
        mm._nt_store_launch_option = lambda M, N, K, num_splits, fp32_scales=True: (
            {"NT_STORE_ALLOWED": True} if num_splits == 1 and not fp32_scales and 258 <= M <= 259 else {})
    if flags in ("regions", "nt"):
        decode.dep8_regions = types.SimpleNamespace(uses_launch_options=lambda n, k, m: m >= 200)
        mm._large_tile_launch_options = lambda m, n, k: {} if m >= 200 else {"DESC_WALK_ALLOWED": False,
                                                                              "QUADRANT_STORE_ALLOWED": False}
    elif flags == "switches":
        mm.MXFP8_DESC_WALK, mm.MXFP8_QUADRANT_STORE = True, False
    package = types.SimpleNamespace(gemm=gemm, mm=mm, decode=decode)
    for name in ("tokenspeed_kernel", "tokenspeed_kernel.ops", "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8"):
        monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.selection", selection)
    monkeypatch.setattr(pcc, "_load_tree", lambda ts_src: None)


@pytest.mark.parametrize("flags", ["main", "regions", "switches"])
def test_route_prints_the_mxfp8_launch_flags_where_they_are_on(tmp_path, monkeypatch, capsys, flags):
    """route ends each run in the launch flags its rows take beside main's (LAUNCH_FLAGS_RULE: T1c lds-scales and T5a
    scale-chunk=C on the decode kernel, T5b desc-walk and quadrant-store on the 256x256 tile), only where they are on:
    a tree without them prints what it did before (r3-region-ext: route showed none, so no row could be checked
    equal to main outside a region)."""
    pytest.importorskip("torch")
    _fake_route_tree(tmp_path, monkeypatch, flags)
    assert pcc.main(["route", "--ts-src", str(tmp_path), "--shape", "x=4096,1280", "--rows", "190-260"]) == 0
    head = "x 4096,1280 rows "
    want = {"main": [head + "190-256 kernel=gluon_mm_mxfp8_decode_gfx950 tile=- splits=-",
                     head + "257-260 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=1"],
            "regions": [head + "190-199 kernel=gluon_mm_mxfp8_decode_gfx950 tile=- splits=-",
                        head + "200-256 kernel=gluon_mm_mxfp8_decode_gfx950 tile=- splits=- lds-scales scale-chunk=8",
                        head + "257-260 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=1 desc-walk quadrant-store"],
            "switches": [head + "190-256 kernel=gluon_mm_mxfp8_decode_gfx950 tile=- splits=- lds-scales scale-chunk=8",
                         head + "257-260 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=1 desc-walk"]}[flags]
    assert capsys.readouterr().out.splitlines() == want
    assert pcc.main(["route", "--ts-src", str(tmp_path), "--shape", "x=4096,1280", "--rows", "199-200", "--json"]) == 0
    import json
    got = [r.get("launch_flags") for r in json.loads(capsys.readouterr().out)]
    assert got == {"main": [None], "regions": [None, ["lds-scales", "scale-chunk=8"]],
                   "switches": [["lds-scales", "scale-chunk=8"]]}[flags]


def test_route_prints_nt_store_where_the_trees_option_gives_it(tmp_path, monkeypatch, capsys):
    """NT_STORE_RULE (r3-tk1, r3-gemm's finding): a tree whose mm.py has _nt_store_launch_option gets ' nt-store'
    after the other launch flags on the large-tile rows where the function, called with the row's M, N, K and splits
    and UE8M0 scales, gives NT_STORE_ALLOWED; a two-split row and a row outside its region print as before (the
    "regions" tree's lines, test_route_prints_the_mxfp8_launch_flags_where_they_are_on)."""
    pytest.importorskip("torch")
    _fake_route_tree(tmp_path, monkeypatch, "nt")
    assert pcc.main(["route", "--ts-src", str(tmp_path), "--shape", "x=4096,1280", "--rows", "255-261"]) == 0
    head = "x 4096,1280 rows "
    assert capsys.readouterr().out.splitlines() == [
        head + "255-256 kernel=gluon_mm_mxfp8_decode_gfx950 tile=- splits=- lds-scales scale-chunk=8",
        head + "257-257 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=2 desc-walk quadrant-store",
        head + "258-259 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=1 desc-walk quadrant-store nt-store",
        head + "260-261 kernel=gluon_mm_mxfp8_gfx950 tile=256x256 splits=1 desc-walk quadrant-store"]
    assert pcc.main(["route", "--ts-src", str(tmp_path), "--shape", "x=4096,1280", "--rows", "259-260", "--json"]) == 0
    import json
    assert [r["launch_flags"] for r in json.loads(capsys.readouterr().out)] == [
        ["desc-walk", "quadrant-store", "nt-store"], ["desc-walk", "quadrant-store"]]
    import types
    mm = types.SimpleNamespace(_mxfp8_num_splits=lambda m, n, k: 1)
    mm._nt_store_launch_option = lambda m, n, k, *, splits, ue8m0: splits == 1 and ue8m0  # a plain bool, keywords
    assert pcc.nt_store_allowed(mm, 300, 4096, 1280, None, (256, 256)) is True  # splits from _mxfp8_num_splits
    assert pcc.nt_store_allowed(mm, 300, 4096, 1280, 2, (256, 256)) is False
    assert pcc.nt_store_allowed(types.SimpleNamespace(), 300, 4096, 1280, 1) is False  # no function: as before
    mm._nt_store_launch_option = lambda m, n, k, scale_kind: True
    with pytest.raises(SystemExit, match="scale_kind"):
        pcc.nt_store_allowed(mm, 300, 4096, 1280, 1, (256, 256))


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to list its MXFP8 "
                    "routing")
def test_route_lists_the_trees_selection(tmp_path):
    """route on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: runs of consecutive rows cover
    --rows exactly, one kernel and tile each; DeepSeek V4.1's wq_b (32768 x 1280) takes the decode kernel at 64 rows
    and the large-tile kernel at 1,024 rows, the latter with a tile and its splits; a tree whose mm.py has no
    _native_launch_config (TokenSpeed main 2e9b2d76) names that tile with --configs only (tile=- splits=- without),
    and the test then skips after checking so."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "route",
                           "--ts-src", str(tree), "--shape", "wq_b=32768,1280", "--shape", "big=32768,1280",
                           "--rows", "60-70", "--json"],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    import json
    runs = json.loads(done.stdout)
    for name in ("wq_b", "big"):
        mine = [r for r in runs if r["name"] == name]
        assert [r["first"] for r in mine][0] == 60 and mine[-1]["last"] == 70
        assert all(a["last"] + 1 == b["first"] for a, b in zip(mine, mine[1:]))
        assert all(r["kernel"] and (r["n"], r["k"]) == (32768, 1280) for r in mine)
    assert {r["kernel"] for r in runs} == {"gluon_mm_mxfp8_decode_gfx950"}
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "route",
                           "--ts-src", str(tree), "--shape", "wq_b=32768,1280", "--rows", "1024-1024"],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    line, = done.stdout.splitlines()
    if "def _native_launch_config" not in (tree / pcc.TREE_FILES["mxfp8_large"][0]).read_text():
        assert line == "wq_b 32768,1280 rows 1024-1024 kernel=gluon_mm_mxfp8_gfx950 tile=- splits=-", line
        pytest.skip(f"{tree}'s mm.py has no _native_launch_config: route names the large tile with --configs only")
    assert re.fullmatch(r"wq_b 32768,1280 rows 1024-1024 kernel=gluon_mm_mxfp8_gfx950 tile=\d+x\d+ splits=\d+"
                        r"( desc-walk)?( quadrant-store)?", line), line  # LAUNCH_FLAGS_RULE's T5b flags


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to list its MXFP8 "
                    "routing")
def test_route_configs_names_each_rows_config(tmp_path):
    """route --configs on COMPILE_CHECK_TS_SRC: the same kernels at the same rows as without it, each decode-kernel
    run's tile its decode config (8 ints, splits its SPLIT_K) and each large-tile run a tile and its splits."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"

    def runs(*extra):
        done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "route",
                               "--ts-src", str(tree), "--shape", "wq_a_wkv=1792,5120", "--shape", "wq_b=32768,1280",
                               "--rows", "1-1100", "--json", *extra],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        import json
        return json.loads(done.stdout)

    plain, configs = runs(), runs("--configs")

    def kernel_at(rs):
        return {(r["name"], m): r["kernel"] for r in rs for m in range(r["first"], r["last"] + 1)}

    assert kernel_at(plain) == kernel_at(configs)
    for r in configs:
        if r["kernel"] == "gluon_mm_mxfp8_decode_gfx950":
            ints = r["tile"].removeprefix("dec").split(",")
            assert r["tile"].startswith("dec") and len(ints) == 8 and r["splits"] == [int(ints[6])] * 2, r
        elif r["kernel"] == "gluon_mm_mxfp8_gfx950":
            assert re.fullmatch(r"\d+x\d+(psh-g\d+-b\d+)?", r["tile"]) and r["splits"], r
    assert any(r["kernel"] == "gluon_mm_mxfp8_decode_gfx950" for r in configs)
    assert all(r["tile"] == "-" for r in plain if r["kernel"] == "gluon_mm_mxfp8_decode_gfx950")


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to list its MXFP8 "
                    "routing")
def test_route_b_preshuffled_marks_the_weights_the_load_preshuffles(tmp_path):
    """route --b-preshuffled on COMPILE_CHECK_TS_SRC: a weight the tree's load would preshuffle (N % 16, K % 32, a
    large-tile shape) is marked, so its lines end ' preshuffled' and only the two gfx950 MXFP8 kernels (which read
    it) are selected; a tree with the four-wave 128x256 tile (mm.psh_tile_config) lists it at the rows it takes; the
    run without the flag prints no mark."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"

    def route(*args):
        done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "route",
                               "--ts-src", str(tree), *args],
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                   "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        return done.stdout

    shapes = ["--shape", "wq_b=32768,1280", "--rows", "8190-8193"]
    if "MXFP8_PRESHUFFLED_ATTR" not in (tree / "tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py"
                                         ).read_text():
        pytest.skip(f"{tree} has no preshuffled MXFP8 weight")
    plain = route(*shapes).splitlines()
    marked = route(*shapes, "--b-preshuffled").splitlines()
    assert plain and not any(line.endswith(" preshuffled") for line in plain)
    assert marked and all(line.endswith(" preshuffled") for line in marked)
    assert all("kernel=gluon_mm_mxfp8_gfx950 " in line or "kernel=gluon_mm_mxfp8_decode_gfx950 " in line
               for line in marked)
    import json
    runs = json.loads(route(*shapes, "--b-preshuffled", "--json"))
    assert all(r["b_preshuffled"] is True for r in runs)
    assert all("b_preshuffled" not in r for r in json.loads(route(*shapes, "--json")))
    psh = (tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/mm.py").read_text()
    if "def psh_tile_config" in psh:
        assert [r["tile"] for r in runs] == ["256x256", "128x256psh-g4-b2"], runs
        assert [(r["first"], r["last"]) for r in runs] == [(8190, 8191), (8192, 8193)]
    # A weight the load would not preshuffle (N not a multiple of 16) keeps its row-major route, unmarked.
    odd = route("--shape", "odd=1000,1280", "--rows", "1-2", "--b-preshuffled").splitlines()
    assert odd and not any(line.endswith(" preshuffled") for line in odd)


def test_gemm_options_apply_to_their_kernels_only(tmp_path):
    """--mnk to the three MXFP8 GEMMs (required there), --config to each at its CONFIG_INTS length, --groups and
    --quant-out to mxfp8_grouped."""
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["mxfp8_grouped"], ["mxfp8_grouped", "--mnk", "450,1024"],
                 ["mxfp8_grouped", "--mnk", "450,1024,4096", "--config", "128,128,1"],
                 ["mxfp8_large", "--mnk", "450,8192,4096", "--config", "128,128,128,1,4,4,1,8"],
                 ["mxfp8_decode", "--mnk", "6,5120,4096", "--groups", "8"],
                 ["mxfp8_large", "--mnk", "450,8192,4096", "--quant-out"],
                 ["mxfp8_grouped", "--mnk", "450,1024,4096", "--groups", "0"],
                 ["stage2", "--groups", "8"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)


def test_grouped_options_reach_the_compile(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_compile(ts_src, kernel, profile, mnk, config, *args, **kwargs):
        seen.update(kernel=kernel, mnk=mnk, config=config, **kwargs)
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_grouped", "--mnk", "450,1024,4096",
              "--quant-out", "--config", "128,128,128,1,4,4,1,8"])
    assert seen == {"kernel": "mxfp8_grouped", "mnk": (450, 1024, 4096), "config": (128, 128, 128, 1, 4, 4, 1, 8),
                    "grouped": {"groups": 8, "quant_out": True}}
    seen.clear()
    pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_large", "--mnk", "22408,8192,4096"])
    assert seen == {"kernel": "mxfp8_large", "mnk": (22408, 8192, 4096), "config": None}


def test_b_preshuffled_reaches_the_three_gemms_only(tmp_path, monkeypatch):
    """--b-preshuffled: compile_kernel gets b_preshuffled=True for mxfp8_decode, mxfp8_large and mxfp8_grouped;
    refused for any other kernel and with --fp32-scales; absent, compile_kernel's call is unchanged."""
    seen = {}

    def fake_compile(ts_src, kernel, profile, mnk, config, *args, **kwargs):
        seen.update(kernel=kernel, **kwargs)
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for kernel in ("mxfp8_decode", "mxfp8_large", "mxfp8_grouped"):
        seen.clear()
        pcc.main(base + [kernel, "--mnk", "450,1024,4096", "--b-preshuffled"])
        assert seen["kernel"] == kernel and seen["b_preshuffled"] is True
        seen.clear()
        pcc.main(base + [kernel, "--mnk", "450,1024,4096"])
        assert "b_preshuffled" not in seen
    for argv in (["stage2", "--b-preshuffled"],
                 ["mxfp8_large", "--mnk", "450,8192,4096", "--fp32-scales", "--b-preshuffled"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)


def test_mxfp8_decode_b_preshuffled_compiles_the_preshuffled_weights_config(monkeypatch):
    """mxfp8_decode without --config takes the config decode._choose_config picks: with --b-preshuffled, on a tree
    whose _choose_config takes b_preshuffled, the preshuffled weight's entry (b_preshuffled=True, the UE8M0
    contract's fp32_scales=False beside it); on a tree whose _choose_config lacks it, the row-major weight's.
    A stand-in decode module records the calls; nothing is compiled."""
    import types
    import torch  # noqa: F401  (the stand-in launch's tensors are torch's, as the real one's)
    calls = []

    class Compiled:
        asm = {"amdgcn": "\t.vgpr_count: 64\n\tv_mov_b32 v0, v1\n"}
        metadata = types.SimpleNamespace(shared=0)

    class Kernel:
        @staticmethod
        def warmup(*args, grid, **kwargs):
            return Compiled()

    def tree(with_layout: bool):
        dec = types.ModuleType("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")
        if with_layout:
            def choose(M, N, K, fp32_scales, b_preshuffled=False):
                calls.append(("choose", fp32_scales, b_preshuffled))
                return (16, 64, 256, 1, 4, 2, 1, 4) if b_preshuffled else (16, 128, 128, 1, 4, 2, 1, 4)
        else:
            def choose(M, N, K, fp32_scales):
                calls.append(("choose", fp32_scales, None))
                return (16, 128, 128, 1, 4, 2, 1, 4)
        dec._choose_config = choose

        def launch(a, b, a_s, b_s, c, config, counters, b_preshuffled=False):
            calls.append(("launch", tuple(config), b_preshuffled))
            dec.gluon_mm_mxfp8_decode_gfx950[(7,)](a, b)
        dec._launch = launch
        dec.gluon_mm_mxfp8_decode_gfx950 = Kernel()
        dec._get_partial_scratch = lambda device, numel: None
        dec.check_splitk_counters = lambda *args: None
        names = ["tokenspeed_kernel_amd", "tokenspeed_kernel_amd.ops", "tokenspeed_kernel_amd.ops.gfx950",
                 "tokenspeed_kernel_amd.ops.gfx950.gemm", "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8"]
        for name in names:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules[names[-1]].decode = dec
        monkeypatch.setitem(sys.modules, dec.__name__, dec)

    tree(True)
    _, info = pcc._compile_mxfp8_decode(450, 1024, 4096, b_preshuffled=True)
    assert calls == [("choose", False, True), ("launch", (16, 64, 256, 1, 4, 2, 1, 4), True)]
    assert info["config"] == "16,64,256,1,4,2,1,4" and info["b_preshuffled"] is True and info["grid"] == 7
    calls.clear()
    _, info = pcc._compile_mxfp8_decode(450, 1024, 4096)
    assert calls == [("choose", False, False), ("launch", (16, 128, 128, 1, 4, 2, 1, 4), False)]
    calls.clear()
    tree(False)
    _, info = pcc._compile_mxfp8_decode(450, 1024, 4096, b_preshuffled=True)
    assert calls == [("choose", False, None), ("launch", (16, 128, 128, 1, 4, 2, 1, 4), True)]
    assert info["config"] == "16,128,128,1,4,2,1,4"

@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its grouped "
                    "MXFP8 GEMM")
@pytest.mark.parametrize("rows,quant,path", [(450, True, "decode"), (22408, False, "large_tile")])
def test_grouped_mxfp8_compiles_on_the_tree_given(tmp_path, rows, quant, path):
    """mxfp8_grouped (and mxfp8_large, the large-tile kernel it uses above 1,024 rows) on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: a tree with gemm/mxfp8/grouped.py compiles the decode
    path with its quantizing epilogue and the large-tile path without spills; a tree without it is refused with the
    reason, and the test then skips."""
    tree = Path(SELECTED_TREE).resolve()
    mxfp8 = tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8"
    assert (mxfp8 / "mm.py").is_file(), f"COMPILE_CHECK_TS_SRC={tree} has no {mxfp8.relative_to(tree)}/mm.py"
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    run = lambda *argv: subprocess.run(  # noqa: E731
        [str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src", str(tree), *argv],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
        capture_output=True, text=True)
    plain = run("--kernel", "mxfp8_large", "--mnk", f"{rows},8192,4096")
    assert plain.returncode == 0, plain.stderr[-2000:]
    assert " vgpr_spill=0 " in plain.stdout and " grid=" in plain.stdout
    done = run("--kernel", "mxfp8_grouped", "--mnk", f"{rows},1024,4096", *(["--quant-out"] if quant else []),
               "--asm-out", str(tmp_path / "grouped.s"))
    if not (mxfp8 / "grouped.py").is_file():
        if pcc.GROUPED_QUANT_RULE in (mxfp8 / "decode.py").read_text():
            # main's grouped quantizing decode GEMM (#4815): TP4's two groups have configs on every such tree.
            if not quant:
                assert done.returncode != 0 and "needs --quant-out" in done.stderr, done.stderr[-2000:]
                pytest.skip(f"{tree}'s grouped decode GEMM always quantizes")
            done = run("--kernel", "mxfp8_grouped", "--mnk", f"{rows},1024,4096", "--groups", "2", "--quant-out",
                       "--asm-out", str(tmp_path / "grouped.s"))
            assert done.returncode == 0, done.stderr[-2000:]
            assert " path=decode_quant " in done.stdout and " vgpr_spill=0 " in done.stdout
            assert "v_cvt_scalef32_pk_fp8_f32" in (tmp_path / "grouped.s").read_text()
            return
        assert done.returncode == 1, done.stderr[-2000:]
        assert "compile_check.py compile --kernel mxfp8_grouped needs a TokenSpeed with" in done.stderr
        pytest.skip(f"{tree} has no grouped MXFP8 GEMM: the tool refused mxfp8_grouped")
    assert done.returncode == 0, done.stderr[-2000:]
    assert f" path={path} " in done.stdout and " vgpr_spill=0 " in done.stdout
    assert f" quant_out={quant} " in done.stdout
    asm = (tmp_path / "grouped.s").read_text()
    assert ("v_cvt_scalef32_pk_fp8_f32" in asm) == quant


def test_mhc_options_apply_to_the_mhc_kernels_only(tmp_path, capsys):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for args, why in ((["stage1", "--consumer", "ffn"], "--consumer applies to the mhc_* kernels only"),
                      (["mhc_post", "--heads", "4"], "--heads applies to --kernel dsv41_selected"),
                      (["combine", "--rows", "450"], "--rows applies to --kernel dsv41_selected, dsv41_dense_prefill, "
                                                     "dsv41_index_select, dsv41_index_qpack and the mhc_* kernels "
                                                     "only"),
                      (["mhc_seam", "--rows", "1025"], "--rows of mhc_seam is at most 1024"),
                      (["mhc_apply_pre", "--rows", "0"], "--rows and --heads must be positive"),
                      (["mhc_post", "--mnk", "450,5120,4"], "--mnk and --config apply to --kernel mxfp8_decode"),
                      (["mhc_seam", "--consumer", "router"], "invalid choice")):
        with pytest.raises(SystemExit):
            pcc.main(base + args)
        assert why in capsys.readouterr().err
    assert set(pcc.MHC_KERNELS) <= set(pcc.KERNELS)
    assert set(pcc.MHC_KERNELS) <= set(pcc.TREE_FILES)  # refused on a tree without mhc.py


def test_mhc_fold_kernels_refuse_a_tree_without_them_and_restore_the_form_switch(tmp_path, monkeypatch):
    """The folded seam's kernels (MHC_FOLD_KERNELS) on stand-in mhc modules: a tree without
    launch_gluon_mhc_post_apply_pre_mixes_gfx950 (every TokenSpeed branch so far) refuses all five, naming it; a tree
    with the launcher but without a form's kernel or module switch refuses that form; on a tree with all, a form's
    switch is set for its compile (the folded launch then launches the form's kernel) and restored after it."""
    import types
    import torch  # noqa: F401  (the stand-in tensors are torch's, as the real launchers')
    seen = []

    class Compiled:
        asm = {"amdgcn": "\t.vgpr_count: 64\n\tv_mfma_f32_16x16x32_bf16 v[0:3], v[4:7], v[8:11], 0\n"}
        metadata = types.SimpleNamespace(shared=0)

    class Jit:
        def __init__(self, name):
            self.name = name

        def warmup(self, *args, grid, **kwargs):
            seen.append(self.name)
            return Compiled()

    def tree(*names, switches=()):
        mod = types.ModuleType("tokenspeed_kernel_amd.ops.gfx950.mhc")
        for n in names:
            setattr(mod, n, Jit(n))
        for attr, value in switches:
            setattr(mod, attr, value)
        if "gluon_mhc_post_apply_pre_mixes_gfx950" in names:
            def launch(*args):
                if getattr(mod, "_FOLD_WEIGHTS_AHEAD", 0) == 3:
                    mod.gluon_mhc_mixes_split_weight_gfx950[(480,)]()
                fold = ("gluon_mhc_post_apply_pre_mixes_streams_gfx950" if getattr(mod, "_FOLD_STREAMS", False)
                        else "gluon_mhc_post_apply_pre_mixes_gfx950")
                getattr(mod, fold)[(16, 29)]()
                norm = ("gluon_mhc_input_norm_reduce_gfx950" if getattr(mod, "_FOLD_NORM_REDUCE", False)
                        else "gluon_mhc_input_norm_gfx950")
                getattr(mod, norm)[(450,)]()
            mod.launch_gluon_mhc_post_apply_pre_mixes_gfx950 = launch
        for name in ("tokenspeed_kernel_amd", "tokenspeed_kernel_amd.ops", "tokenspeed_kernel_amd.ops.gfx950"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        sys.modules["tokenspeed_kernel_amd.ops.gfx950"].mhc = mod
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        return mod

    assert set(pcc.MHC_FOLD_KERNELS) <= set(pcc.MHC_KERNELS) and set(pcc.MHC_FOLD_FORMS) <= set(pcc.MHC_FOLD_KERNELS)
    tree("gluon_mhc_post_gfx950", "gluon_mhc_post_apply_pre_gfx950")
    for kernel in pcc.MHC_FOLD_KERNELS:
        with pytest.raises(SystemExit, match="has no folded mHC seam [(]launch_gluon_mhc_post_apply_pre_mixes_gfx950"):
            pcc._compile_mhc(tmp_path, kernel)
    assert seen == []
    base = ("gluon_mhc_post_apply_pre_mixes_gfx950", "gluon_mhc_input_norm_gfx950")
    tree(*base)
    for kernel in pcc.MHC_FOLD_FORMS:
        with pytest.raises(SystemExit, match=f"has no folded mHC seam's .*{pcc.MHC_KERNELS[kernel]}"):
            pcc._compile_mhc(tmp_path, kernel)
    tree(*base, "gluon_mhc_post_apply_pre_mixes_streams_gfx950")  # the kernel without its switch
    with pytest.raises(SystemExit, match="_FOLD_STREAMS"):
        pcc._compile_mhc(tmp_path, "mhc_fold_streams")
    mod = tree(*base, "gluon_mhc_post_apply_pre_mixes_streams_gfx950", "gluon_mhc_input_norm_reduce_gfx950",
               "gluon_mhc_mixes_split_weight_gfx950",
               switches=(("_FOLD_STREAMS", False), ("_FOLD_NORM_REDUCE", False), ("_FOLD_WEIGHTS_AHEAD", 0)))
    grids = {"mhc_fold": "16x29", "mhc_input_norm": "450", "mhc_fold_streams": "16x29",
             "mhc_input_norm_reduce": "450", "mhc_split_weight": "480"}
    for kernel in pcc.MHC_FOLD_KERNELS:
        seen.clear()
        _, info = pcc._compile_mhc(tmp_path, kernel)
        assert info["name"] == pcc.MHC_KERNELS[kernel] in seen and info["grid"] == grids[kernel], (kernel, seen)
        assert info["mfma"] == 1
        assert (mod._FOLD_STREAMS, mod._FOLD_NORM_REDUCE, mod._FOLD_WEIGHTS_AHEAD) == (False, False, 0)
        assert isinstance(mod.gluon_mhc_post_apply_pre_mixes_gfx950, Jit)  # the JIT launches restored too

@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its mHC "
                    "seam kernels")
def test_mhc_seam_kernels_compile_on_the_tree_given(tmp_path):
    """The served four-kernel mHC seam (post, the mixes' project and reduce, apply-pre) and, on a tree that has them,
    post and apply-pre in one launch (gluon_mhc_post_apply_pre_gfx950), the one-launch seam
    (gluon_mhc_seam_gfx950) and the folded seam's two launches (gluon_mhc_post_apply_pre_mixes_gfx950: 16 column
    groups x 29 16-row blocks at 450 rows; gluon_mhc_input_norm_gfx950; the opt-in one warp a stream,
    gluon_mhc_post_apply_pre_mixes_streams_gfx950, and the norm with the mixes' reduce,
    gluon_mhc_input_norm_reduce_gfx950), at 450 rows for both consumers, on the tree
    COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: each line names its kernel, rows, consumer and grid
    and no VGPR spills; the attention's quantized seam has more instructions than the FFN's BF16 one."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")}

    def run(kernel, consumer):
        out = tmp_path / f"{kernel}-{consumer}.s"
        done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), "--kernel", kernel, "--rows", "450", "--consumer", consumer,
                               "--asm-out", str(out)], env=env, capture_output=True, text=True)
        return done, out

    grids = {"mhc_post": "450x10", "mhc_apply_pre": "450", "mhc_post_apply_pre": "450", "mhc_fold": "16x29",
             "mhc_input_norm": "450", "mhc_fold_streams": "16x29", "mhc_input_norm_reduce": "450",
             "mhc_split_weight": "480"}
    # the optional kernels, each refused (exit 1, named) on a tree without it
    absent = {"mhc_seam": "has no one-launch mHC seam", "mhc_post_apply_pre": "has no fused mHC post and apply-pre",
              "mhc_fold": "has no folded mHC seam", "mhc_input_norm": "has no folded mHC seam",
              "mhc_fold_streams": "has no folded mHC seam", "mhc_input_norm_reduce": "has no folded mHC seam",
              "mhc_split_weight": "has no folded mHC seam"}
    refused = []
    for kernel in ("mhc_post", "mhc_mixes_project", "mhc_mixes_reduce", "mhc_apply_pre", "mhc_post_apply_pre",
                   "mhc_seam", "mhc_fold", "mhc_input_norm", "mhc_fold_streams", "mhc_input_norm_reduce",
                   "mhc_split_weight"):
        sizes = {}
        for consumer in ("attention", "ffn"):
            done, out = run(kernel, consumer)
            if kernel in absent and absent[kernel] in done.stderr:
                assert done.returncode == 1, done.stderr[-2000:]
                refused.append(kernel)
                break
            assert done.returncode == 0, done.stderr[-2000:]
            name = pcc.MHC_KERNELS[kernel]
            assert done.stdout.startswith(f"kernel={kernel} name={name} rows=450 consumer={consumer} ")
            assert " vgpr_spill=0 " in done.stdout and name in out.read_text()
            if kernel in grids:
                assert f" grid={grids[kernel]} " in done.stdout
            sizes[consumer] = len(pcc.instructions(out.read_text()))
        if (kernel in ("mhc_apply_pre", "mhc_post_apply_pre", "mhc_seam", "mhc_input_norm", "mhc_input_norm_reduce")
                and kernel not in refused):
            assert sizes["attention"] > sizes["ffn"]
    # a refused optional kernel was asserted above (exit 1, its message); the served four always compile
    assert not {"mhc_post", "mhc_mixes_project", "mhc_mixes_reduce", "mhc_apply_pre"} & set(refused)


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its split-K "
                    "router GEMM")
def test_router_splitk_gemm_and_partials_topk_compile_on_the_tree_given(tmp_path):
    """--kernel router_splitk_gemm at --rows R (its bucket's config, or --config) and the Triton top-k reading its
    partials (--splits), on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: the GEMM's config,
    k-slices and workgroups in the summary line (BLOCK_M 32 x BLOCK_N 64 over 470 rows, 4 k-slices of 5 x 256, the
    15 M tiles rounded up to 8 per-XCD slabs: 16 x 6 x 4 = 384; one wave over 8 k-slices: 16 x 6 x 8 = 768; without
    the slabs: 15 x 6 x 8 = 720); a tree without them is refused with the reason (the
    test then skips)."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")}

    def run(*args):
        return subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                               "--ts-src", str(tree), *args], env=env, capture_output=True, text=True)

    done = run("--kernel", "router_splitk_gemm", "--rows", "470", "--config", "32,64,256,5", "--asm-out",
               str(tmp_path / "g.s"))
    if "has no split-K router GEMM" in done.stderr:
        pytest.skip(f"{tree} has no split-K router GEMM")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.startswith("kernel=router_splitk_gemm rows=470 config=32,64,256,5 splits=4 waves=4 "
                                  "workgroups=384 ")
    assert "gluon_router_splitk_gemm_gfx950" in (tmp_path / "g.s").read_text() and " lds_bytes=0 " in done.stdout
    done = run("--kernel", "router_splitk_gemm", "--rows", "470", "--config", "32,64,128,5,1,1")
    assert done.returncode == 0 and " splits=8 waves=1 workgroups=768 " in done.stdout, done.stderr[-2000:]
    done = run("--kernel", "router_splitk_gemm", "--rows", "470", "--config", "32,64,128,5,4,0")
    assert done.returncode == 0 and " splits=8 waves=4 workgroups=720 " in done.stdout, done.stderr[-2000:]
    done = run("--kernel", "router_splitk_gemm", "--rows", "1024")
    assert done.returncode == 0 and " rows=1024 config=" in done.stdout, done.stderr[-2000:]
    plain = run("--kernel", "sqrt_softplus_topk", "--route-remap", "8", "--asm-out", str(tmp_path / "p.s"))
    split = run("--kernel", "sqrt_softplus_topk", "--splits", "4", "--route-remap", "8", "--asm-out",
                str(tmp_path / "s.s"))
    assert plain.returncode == 0 and split.returncode == 0, split.stderr[-2000:]
    assert " splits=4 route_remap=8 " in split.stdout and " splits=" not in plain.stdout
    assert len(pcc.instructions((tmp_path / "s.s").read_text())) > len(pcc.instructions((tmp_path / "p.s").read_text()))


def test_flydsl_meta_reads_the_cached_kernels_resources(tmp_path, capsys):
    # A FlyDSL JIT cache entry: a pickled object whose zlib-compressed IR holds the kernel metadata (here a plain
    # dict stands in for flydsl's CompiledArtifact; only its bytes are read).
    import pickle
    import zlib
    ir = ('gpu.binary @kernels [#gpu.object<#rocdl.target<chip = "gfx950">, kernels = <[#gpu.kernel_metadata<'
          '"flydsl_mxpsh_128x256x128_X", !llvm.func<void (i64)>, metadata = {agpr_count = 0 : i64, '
          'group_segment_fixed_size = 46080 : i64, max_flat_workgroup_size = 256 : i64, '
          'private_segment_fixed_size = 0 : i64, sgpr_count = 55 : i64, sgpr_spill_count = 0 : i64, '
          'vgpr_count = 254 : i64, vgpr_spill_count = 0 : i64, wavefront_size = 64 : i64}>]>]')
    art = tmp_path / "a.pkl"
    art.write_bytes(pickle.dumps({"ir_zlib": zlib.compress(ir.encode()), "entry": "launch_gemm"}))
    (k,) = pcc.flydsl_meta(art)
    assert k["kernel"] == "flydsl_mxpsh_128x256x128_X"
    assert (k["vgprs"], k["sgprs"], k["lds_bytes"], k["waves"]) == (254, 55, 46080, 4)
    assert k["occupancy_waves_per_simd"] == 2 and k["workgroups_per_cu"] == 2
    assert pcc.main(["flydsl-meta", str(art)]) == 0
    assert "workgroups_per_cu=2" in capsys.readouterr().out


def test_dsv41_index_options_apply_to_its_kernels_only(tmp_path):
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    for argv in (["stage1", "--index-topk", "512"], ["dsv41_selected", "--index-candidates"],
                 ["dsv41_dense_prefill", "--index-no-limits"], ["mxfp8_decode", "--index-path", "radix"],
                 ["dsv41_index_qpack", "--index-path", "radix"], ["dsv41_index_select", "--index-topk", "4096"],
                 ["dsv41_index_select", "--index-path", "fast"], ["dsv41_index_select", "--kv-fp8"],
                 ["dsv41_index_select", "--heads", "32"], ["dsv41_index_qpack", "--width", "64"]):
        with pytest.raises(SystemExit):
            pcc.main(base + argv)


def test_dsv41_index_defaults_reach_the_compile(tmp_path, monkeypatch, capsys):
    seen = []

    def fake_compile(ts_src, kernel, *args, index_select=None, **kwargs):
        seen.append((kernel, index_select))
        return "", {"kernel": kernel}
    monkeypatch.setattr(pcc, "compile_kernel", fake_compile)
    base = ["compile", "--ts-src", str(tmp_path), "--kernel"]
    assert pcc.main(base + ["dsv41_index_select"]) == 0
    assert pcc.main(base + ["dsv41_index_select", "--rows", "540", "--width", "16384", "--index-topk", "2048",
                            "--index-candidates", "--index-no-limits", "--index-path", "two-pass"]) == 0
    assert pcc.main(base + ["dsv41_index_qpack", "--rows", "96"]) == 0
    assert seen == [("dsv41_index_select", {"rows": 8192, "width": 12288, "topk": 512, "candidates": False,
                                            "limits": True, "path": "auto"}),
                    ("dsv41_index_select", {"rows": 540, "width": 16384, "topk": 2048, "candidates": True,
                                            "limits": False, "path": "two-pass"}),
                    ("dsv41_index_qpack", {"rows": 96})]


FAKE_INDEXER = """\
gluon_dsv41_index_topk_select_gfx950 = None
_select_gather_gfx950 = None
gluon_dsv41_index_topk_radix_gfx950 = None
gluon_dsv41_index_topk_radix_lds_gfx950 = None
{mode_line}

def radix_select_kernel(queries, width, topk=512, candidates=False, {flag}):
    if not {on}:
        return None
    chunks = -(-int(width) // 4096)
    return "regs" if chunks <= 4 else "lds" if chunks <= 9 else None


def _launch_radix_select(logits, candidates, live_widths, row_out, row_lens, topk, take, {flag}):
    kind = radix_select_kernel(*logits.shape, topk, candidates is not None, {arg})
    kernel = gluon_dsv41_index_topk_radix_lds_gfx950 if kind == "lds" else gluon_dsv41_index_topk_radix_gfx950
    kernel[(logits.shape[0],)](logits)


def launch_gluon_dsv41_index_topk_select_gfx950(logits, candidates, live_widths, topk, row_out, row_lens):
    assert logits.is_cuda  # the tool's CPU tensors pass the device check
    queries, width = logits.shape
    if {launcher_radix}:
        _launch_radix_select(logits, candidates, live_widths, row_out, row_lens, topk, topk{launcher_arg})
        return
    gluon_dsv41_index_topk_select_gfx950[(queries,)](logits)
"""
# the reworked indexer: the radix select by rule in the two-level consumer select only, forced by argument in tests
FORCED_INDEXER = FAKE_INDEXER.format(mode_line="", flag="force=False", on="force", arg="force",
                                     launcher_radix="False", launcher_arg="")
# a937d3a1's: TOKENSPEED_DSV41_RADIX_SELECT read into _RADIX_MODE at import, "1" taking the radix select where it fits
MODE_INDEXER = FAKE_INDEXER.format(mode_line='_RADIX_MODE = "0"', flag="mode=None", on='(mode or _RADIX_MODE) == "1"',
                                   arg="mode", launcher_radix="radix_select_kernel(queries, width, topk)",
                                   launcher_arg="")


@pytest.mark.parametrize("tree", ["forced", "mode"])
def test_dsv41_index_select_radix_path_on_a_forced_and_a_mode_tree(tmp_path, monkeypatch, tree):
    """RADIX_FORCE_RULE: on a tree whose radix_select_kernel takes force (the reworked indexer, no _RADIX_MODE),
    --index-path radix compiles _launch_radix_select(..., force=True) where the keys fit (registers to 16,384
    columns, LDS to 36,864 here) and the launcher's two-pass select past that, two-pass and auto the launcher's select,
    and no _RADIX_MODE is left on the module; on a tree with _RADIX_MODE (a937d3a1) the mode is set for the launch and
    restored, as before."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    pkg = tmp_path / "tokenspeed_kernel_amd/ops/gfx950/attention/dsv41"
    pkg.mkdir(parents=True)
    for d in (pkg, *list(pkg.parents)[:4]):
        (d / "__init__.py").touch()
    (pkg / "indexer.py").write_text(FORCED_INDEXER if tree == "forced" else MODE_INDEXER)
    for m in [m for m in sys.modules if m.split(".")[0] == "tokenspeed_kernel_amd"]:
        monkeypatch.delitem(sys.modules, m)
    monkeypatch.syspath_prepend(str(tmp_path))

    class Kernel:
        def warmup(self, *args, grid, **kwargs):
            return SimpleNamespace(asm={"amdgcn": ASM_A}, metadata=SimpleNamespace(shared=4096, num_warps=16))
    mod = importlib.import_module("tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.indexer")
    for n in ("gluon_dsv41_index_topk_select_gfx950", "_select_gather_gfx950", "gluon_dsv41_index_topk_radix_gfx950",
              "gluon_dsv41_index_topk_radix_lds_gfx950"):
        setattr(mod, n, Kernel())
    select, regs, lds = ("gluon_dsv41_index_topk_select_gfx950", "gluon_dsv41_index_topk_radix_gfx950",
                         "gluon_dsv41_index_topk_radix_lds_gfx950")
    for width, path, name in ((12288, "radix", regs), (36864, "radix", lds), (40960, "radix", select),
                              (12288, "two-pass", select), (12288, "auto", select)):
        _, info = pcc._compile_dsv41_index_select(rows=8, width=width, path=path)
        assert (info["name"], info["grid"], info["path"]) == (name, "8", path), (width, path, info)
        if tree == "forced":
            assert not hasattr(mod, "_RADIX_MODE")
        else:
            assert mod._RADIX_MODE == "0"


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its indexer "
                    "select and query pack")
@pytest.mark.parametrize(("argv", "kernels"), [
    (["dsv41_index_select", "--width", "12288", "--index-path", "two-pass"],
     ("gluon_dsv41_index_topk_select_gfx950",)),
    (["dsv41_index_select", "--width", "12288", "--index-path", "radix"],
     ("gluon_dsv41_index_topk_radix_gfx950",)),
    (["dsv41_index_select", "--width", "36864", "--index-path", "radix"],
     ("gluon_dsv41_index_topk_radix_lds_gfx950",)),
    (["dsv41_index_qpack"], ("_rope_pack_index_queries", "_pack_index_queries_padded")),
])
def test_dsv41_index_kernels_compile_on_the_tree_given(tmp_path, argv, kernels):
    """The indexer's select and query pack on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run:
    each compiles without spills; a tree without the radix select refuses --index-path radix and the test skips."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", *argv, "--asm-out", str(tmp_path / "k.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    if "needs a TokenSpeed with the radix select" in done.stderr:
        pytest.skip(f"{tree} has no radix select")
    assert done.returncode == 0, done.stderr[-2000:]
    name = re.search(r"name=(\S+)", done.stdout).group(1)
    assert name in kernels
    assert " vgpr_spill=0 " in done.stdout and " scratch_bytes=0 " in done.stdout


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its Petit "
                    "launches as Invoke makes them")
@pytest.mark.parametrize("rows", [1, 600])
def test_petit_launch_compiles_every_stage_with_its_lds(tmp_path, rows):
    """--kernel petit_launch at --ep 8 on the tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: every
    stage launch Invoke makes (MegaMoEStage1, MegaMoEStage2 or the fused MegaMoEStage12) passes an amdgpu-lds-size
    request (#4809's raw_lds_attrs) and its listing reserves exactly that group segment; the combine comes last;
    --asm-dir writes each launch's listing by name, and launch_compile_s names the same launches."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), "--kernel", "petit_launch", "--ep", "8", "--capacity", "32768", "--rows",
                           str(rows), "--asm-out", str(tmp_path / "launch.s"), "--asm-dir", str(tmp_path / "all")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    launches = re.search(r" launches=(\S+) ", done.stdout).group(1).split(",")
    names = [entry.split(":")[0] for entry in launches]
    assert names[-1] == "MegaMoECombine" and set(names[:-1]) <= {"MegaMoEStage1", "MegaMoEStage12", "MegaMoEStage2"}
    for entry in launches[:-1]:
        name, lds, group = entry.split(":")
        assert lds.startswith("lds=") and group.startswith("group_segment="), entry
        assert lds[4:] == group[14:] and int(lds[4:]) > 0, entry
    assert (tmp_path / "launch.s").read_text().count(".amdhsa_group_segment_fixed_size") == 1
    # --asm-dir: every launch's listing by name, each with the group segment the info line reports
    assert sorted(p.name for p in (tmp_path / "all").iterdir()) == sorted(f"{n}.s" for n in names)
    assert (tmp_path / "all" / f"{names[0]}.s").read_text() == (tmp_path / "launch.s").read_text()
    for entry in launches:
        name, _, group = entry.split(":")
        listing = (tmp_path / "all" / f"{name}.s").read_text()
        assert pcc._asm_field(listing, ".amdhsa_group_segment_fixed_size") == group[14:], entry
    assert [e.split(":")[0] for e in re.search(r" launch_compile_s=(\S+) ", done.stdout).group(1).split(",")] == names


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a TokenSpeed tree to compile its selected "
                    "attention, FP8 prefill and cache codec")
@pytest.mark.parametrize("argv,name", [
    (["--kernel", "dsv41_selected", "--rows", "6"], "gluon_dsv41_selected_attention_gfx950"),
    (["--kernel", "dsv41_dense_prefill", "--kv-fp8"], "fp8"),
    (["--kernel", "dsv41_codec_q_norm_swa"], "_rmsnorm_fp8_group32_swa_insert"),
    (["--kernel", "dsv41_codec_pack_global"], "_pack_kernel"),
    (["--kernel", "dsv41_codec_gather_swa_f32"], "_gather_kernel"),
])
def test_dsv41_attention_and_codec_compile_on_the_tree_given(tmp_path, argv, name):
    """On the TokenSpeed tree COMPILE_CHECK_TS_SRC names, under board/no-gpu/no-gpu-run: the selected attention's
    default kernel (a launcher that keeps its zero row in the scratch region included), the FP8 prefill (the campaign
    branches' or #5091's naming, where the tree has one) and the cache codec's kernels compile, and the listing names
    the kernel."""
    tree = Path(SELECTED_TREE).resolve()
    no_gpu = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    done = subprocess.run([str(no_gpu), "--", sys.executable, str(HERE / "compile_check.py"), "compile", "--ts-src",
                           str(tree), *argv, "--asm-out", str(tmp_path / "k.s")],
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRITON_CACHE_DIR": str(tmp_path / "tc")},
                          capture_output=True, text=True)
    fp8 = tree / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/dsv41/dense_prefill_fp8.py"
    if "--kv-fp8" in argv and not fp8.is_file():
        assert done.returncode == 1 and "--kv-fp8 needs a TokenSpeed" in done.stderr
        pytest.skip(f"{tree} has no FP8 prefill")
    assert done.returncode == 0, done.stderr[-2000:]
    assert name in done.stdout.split(" name=")[1].split()[0]
    assert (tmp_path / "k.s").read_text()


def test_grouped_takes_mains_grouped_quant_gemm_without_grouped_py(tmp_path, monkeypatch):
    """A tree without gemm/mxfp8/grouped.py whose decode.py has main's grouped quantizing decode GEMM
    (GROUPED_QUANT_RULE) compiles that launch for mxfp8_grouped; a tree with grouped.py keeps it; one with neither is
    refused with the reason."""
    mxfp8 = tmp_path / "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8"
    mxfp8.mkdir(parents=True)
    (mxfp8 / "decode.py").write_text("# no grouped launcher\n")
    assert not pcc._main_grouped_quant(tmp_path)
    with pytest.raises(SystemExit) as refused:
        pcc.main(["compile", "--ts-src", str(tmp_path), "--kernel", "mxfp8_grouped", "--mnk", "450,1024,4096",
                  "--quant-out"])
    assert "needs a TokenSpeed with" in str(refused.value)
    (mxfp8 / "decode.py").write_text(pcc.GROUPED_QUANT_RULE + "A, A_scales, B, B_scales, counters, config=None):\n")
    assert pcc._main_grouped_quant(tmp_path)
    seen = {}
    monkeypatch.setattr(pcc, "_load_tree", lambda ts_src: None)
    monkeypatch.setattr(pcc, "_compile_mxfp8_grouped_quant",
                        lambda *mnk, **kw: (seen.update(mnk=mnk, **kw), ("", {"kernel": "mxfp8_grouped"}))[1])
    monkeypatch.setattr(pcc, "_compile_mxfp8_grouped", lambda *a, **k: pytest.fail("grouped.py's launch"))
    pcc.compile_kernel(tmp_path, "mxfp8_grouped", mnk=(450, 1024, 4096), grouped={"groups": 8, "quant_out": True})
    assert seen == {"mnk": (450, 1024, 4096), "config": None, "groups": 8, "quant_out": True}
    (mxfp8 / "grouped.py").write_text("")
    assert not pcc._main_grouped_quant(tmp_path)


def test_mxfp8_decode_compiles_mains_launch(monkeypatch):
    """On a tree whose decode._launch takes swiglu and B_preshuffled positionally (main's, #4688), mxfp8_decode
    passes no epilogue and, with --b-preshuffled, B as its preshuffled copy with the config
    _choose_preshuffled_config picks (refused when it has none). A stand-in decode module records the calls."""
    import types
    import torch  # noqa: F401
    calls = []

    class Compiled:
        asm = {"amdgcn": "\t.vgpr_count: 64\n\tv_mov_b32 v0, v1\n"}
        metadata = types.SimpleNamespace(shared=0)

    class Kernel:
        @staticmethod
        def warmup(*args, grid, **kwargs):
            return Compiled()

    dec = types.ModuleType("tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode")
    dec._choose_config = lambda M, N, K, fp32_scales: (calls.append(("choose", fp32_scales)),
                                                       (16, 128, 128, 1, 4, 2, 1, 8))[1]
    dec._choose_preshuffled_config = lambda M, N, K: (calls.append(("choose_pre",)),
                                                      None if M > 512 else (64, 64, 256, 1, 4, 4, 1, 8))[1]

    def launch(A, B, A_scales, B_scales, C, config, counters, swiglu, B_preshuffled, group_n=0, quant=None):
        calls.append(("launch", tuple(config), swiglu, B_preshuffled is B))
        dec.gluon_mm_mxfp8_decode_gfx950[(7,)](A, B)
    dec._launch = launch
    dec.gluon_mm_mxfp8_decode_gfx950 = Kernel()
    dec._get_partial_scratch = lambda device, numel: None
    dec.check_splitk_counters = lambda *args: None
    names = ["tokenspeed_kernel_amd", "tokenspeed_kernel_amd.ops", "tokenspeed_kernel_amd.ops.gfx950",
             "tokenspeed_kernel_amd.ops.gfx950.gemm", "tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[names[-1]].decode = dec
    monkeypatch.setitem(sys.modules, dec.__name__, dec)

    _, info = pcc._compile_mxfp8_decode(450, 1792, 5120)
    assert calls == [("choose", False), ("launch", (16, 128, 128, 1, 4, 2, 1, 8), None, False)]
    assert info["config"] == "16,128,128,1,4,2,1,8" and "b_preshuffled" not in info
    calls.clear()
    _, info = pcc._compile_mxfp8_decode(450, 1792, 5120, b_preshuffled=True)
    assert calls == [("choose_pre",), ("launch", (64, 64, 256, 1, 4, 4, 1, 8), None, True)]
    assert info["b_preshuffled"] is True
    with pytest.raises(SystemExit) as refused:
        pcc._compile_mxfp8_decode(600, 1792, 5120, b_preshuffled=True)
    assert "_choose_preshuffled_config has no config" in str(refused.value)


@pytest.mark.skipif(not SELECTED_TREE, reason="set COMPILE_CHECK_TS_SRC to a tree with prepared mHC")
@pytest.mark.parametrize("name,rows", [("mhc_mega", 468), ("mhc_shifted", 32768)])
def test_mhc_prepared_reader(tmp_path, name, rows):
    guard = HERE.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    grids = []
    listings = []
    for suffix in ("", "_reader", "_probe"):
        key = name + suffix
        out = tmp_path / f"{key}.s"
        result = subprocess.run([str(guard), "--", sys.executable, str(HERE / "compile_check.py"), "compile",
                                 "--ts-src", SELECTED_TREE, "--kernel", key, "--rows", str(rows),
                                 "--asm-out", str(out)], capture_output=True, text=True, check=True)
        assert f"name={pcc.MHC_KERNELS[key]} " in result.stdout
        grids.append(result.stdout.split(" grid=")[1].split()[0])
        listings.append(pcc.instructions(out.read_text()))
    assert len(set(grids)) == 1
    assert listings[0] != listings[1] != listings[2]
