"""Non-GPU tests of kernel_components.py: position-based component assignment of a traced decode step (pytest)."""
import csv
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kernel_components as kc  # noqa: E402

# one plain layer's kernels in the order TokenSpeed c4dde966 runs them at TP4 batch 1 (rocprofv3 trace)
LAYER = ["gluon_mhc_apply_pre_gfx950", "gluon_mm_mxfp8_decode_gfx950", "_rmsnorm_fp8_group32_ue8m0",
         "gluon_mm_mxfp8_decode_gfx950", "_rope_pad_query", "_swa_rope_insert",
         "gluon_dsv41_selected_attention_gfx950", "gluon_dsv41_selected_attention_reduce_gfx950",
         "gluon_mm_a16w16_medium_gfx950", "gluon_mm_mxfp8_decode_gfx950", "iris_pull_oneshot",
         "gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "gluon_mhc_mixes_project_gfx950",
         "gluon_mhc_mixes_reduce_gfx950", "gluon_router_sqrt_softplus_topk_gemv_gfx950",
         "gluon_sqrt_softplus_topk_gfx950", "gluon_quantize_fp8_group32_ue8m0_gfx950",
         "gluon_mm_mxfp8_decode_gfx950", "_mxfp4_quantize_cdna4_scale_kernel", "_stage1_mxfp4_direct_mfma_gluon",
         "_silu_and_mul_fp8_group32_ue8m0", "gluon_mm_mxfp8_decode_gfx950", "_stage2_mxfp4_direct_mfma_gluon",
         "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>(int)",
         "iris_pull_oneshot", "gluon_mhc_post_gfx950", "gluon_mhc_mixes_project_gfx950",
         "gluon_mhc_mixes_reduce_gfx950"]
EXPECT = (["mHC seam pre-attention", "qkv_a (+q/kv norm)", "qkv_a (+q/kv norm)", "q proj + rope", "q proj + rope",
           "KV write (SWA insert)", "sparse MLA", "sparse MLA"] + ["wo_a/wo_b + attn all-reduce"] * 3
          + ["mHC seam pre-FFN"] * 4 + ["router / top-k"] * 2 + ["shared expert"] * 2 + ["routed MoE"] * 2
          + ["shared expert"] * 2 + ["routed MoE"] + ["post-MoE add + all-reduce"] * 2
          + ["mHC seam pre-attention"] * 3)


def _step():
    names = (["fused_decode_input_prep_kernel", "_mhc_init_kernel"] + LAYER + LAYER[:-3]
             + ["gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "_reference_rmsnorm_kernel",
                "Cijk_Alik_lm_head", "gluon_argmax_split_fixed_block_gfx950", "_apply_stop_conditions_kernel",
                "_dspark_rows_kernel", "_dsv4_sparse_attention_kernel"])
    return [dict(rank="r0", kernel=n, dur_us=5.0, gap_us=1.0 if i % 7 == 0 else 0.0, offset_us=6.0 * i)
            for i, n in enumerate(names)]


def _rows(names, pitch=5.0):
    """Back-to-back kernels of one step, each 5 us long, one per `pitch` us."""
    return [dict(rank="r0", kernel=n, dur_us=5.0, gap_us=0.0, offset_us=pitch * i) for i, n in enumerate(names)]


def _write_step(path, rows):
    """rows as an analyze_trace.py --detail step_kernels.csv (no geometry columns)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "step", "i", "segment", "offset_us", "gap_before_us", "dur_us", "queue", "category", "kernel"])
        for i, r in enumerate(rows):
            w.writerow(["r0", 0, i, 0, r["offset_us"], 0.0, r["dur_us"], 0, "x", r["kernel"]])


def _parts(rows, path):
    """Classifies rows with the parts file's classifier and assigns its parts; returns (rows, rules, default, order)."""
    rules, default, order = kc.load_parts(path)
    return kc.assign_parts(kc.classify_by_parts(rows, path), rules, default), rules, default, order


def test_classify_layer_positions():
    rows = kc.classify(_step())
    assert rows[0]["component"] == "step glue (prep, metadata, embed)"
    assert rows[1]["component"] == "mHC seam pre-attention" and rows[1]["layer"] == 0
    layer0 = [r["component"] for r in rows[2:2 + len(LAYER) - 3]]
    assert layer0 == EXPECT[:len(LAYER) - 3]
    # the mHC post after layer 0's MoE all-reduce opens layer 1
    assert rows[2 + len(LAYER) - 3]["layer"] == 1
    assert [r["component"] for r in rows[-8:]] == (["head + sampling/accept glue"] * 6 + ["DSpark draft (+tail)"] * 2)
    assert {r["layer"] for r in rows if r["layer"] >= 0} == {0, 1}


def test_cli_tables(tmp_path):
    path = tmp_path / "step_kernels.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "step", "i", "segment", "offset_us", "gap_before_us", "dur_us", "queue", "category", "kernel"])
        for i, r in enumerate(_step()):
            w.writerow(["r0", 0, i, 0, r["offset_us"], r["gap_us"], r["dur_us"], 0, "x", r["kernel"]])
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(path), "--out",
                          str(tmp_path / "o"), "--list-layers", "0"], check=True, capture_output=True, text=True).stdout
    assert "target layers found 2" in out
    assert "| routed MoE | 6 |" in out
    assert "K2 (MLA .. MoE all-reduce) | 2 | 40 | 38 |" in out
    assert (tmp_path / "o" / "kernels.csv").exists()
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(path), "--tax-us", "2"],
                         check=True, capture_output=True, text=True).stdout
    assert "| routed MoE | 6 | 0.030 | 0.001 | 15.0 | 0.018 |" in out


def test_parts_map_and_tables(tmp_path):
    """parts.json puts every kernel of the step in one fixed part; totals reconcile with the step's wall."""
    rows = kc.classify(_step())
    rules, default, order = kc.load_parts(os.path.join(HERE, "parts.json"))
    kc.assign_parts(rows, rules, default)
    layer0 = [r["part"] for r in rows[2:2 + len(LAYER)]]
    assert layer0 == (["norms+elementwise", "dense projections", "norms+elementwise", "dense projections",
                       "norms+elementwise", "norms+elementwise", "attention", "attention", "dense projections",
                       "dense projections", "all-reduce/communication"] + ["norms+elementwise"] * 4
                      + ["router"] * 2 + ["shared expert"] * 2 + ["routed experts"] * 2 + ["shared expert"] * 2
                      + ["routed experts", "norms+elementwise", "all-reduce/communication"] + ["norms+elementwise"] * 3)
    by = {r["kernel"]: r["part"] for r in rows}
    assert by["fused_decode_input_prep_kernel"] == "glue"
    assert by["Cijk_Alik_lm_head"] == "sampling+verification" and by["_reference_rmsnorm_kernel"] == "norms+elementwise"
    assert by["_dsv4_sparse_attention_kernel"] == "DSpark draft"
    assert default not in {r["part"] for r in rows}
    for i, r in enumerate(rows):  # launch geometry from analyze_trace.py --detail
        r["grid_wg"], r["wg_size"], r["vgpr"], r["lds_bytes"] = str(100 + 100 * (i % 3)), "256", "64", "0"
    wall = rows[-1]["offset_us"] + rows[-1]["dur_us"] + 4.0
    totals, summary, table = kc.part_tables(rows, order, 1.0, 256, wall)
    assert summary["kernels"] == len(rows)
    kernel_sum = sum(t["traced_ms"] for p, t in totals.items() if p != "idle gaps")
    assert abs(kernel_sum - summary["overlap_ms"] + totals["idle gaps"]["traced_ms"] - wall / 1e3) < 1e-9
    assert abs(totals["attention"]["net_ms"] - totals["attention"]["traced_ms"] + totals["attention"]["kernels"] / 1e3) < 1e-9
    assert sum(t["calls_per_step"] for t in table) == len(rows)
    t = next(t for t in table if t["grid_wg"] == 300)
    assert t["wg_over_cus"] == 300 / 256 and t["waves_per_cu"] == 300 * 4 / 256
    md = "\n".join(kc.parts_markdown(totals, summary, table, order))
    assert "fewer workgroups than the 256 CUs" in md and "| idle gaps | 0 |" in md
    assert "| part | under-filled launches/step |" in md


def test_prefill_geometry(tmp_path):
    g = tmp_path / "symbol_geometry.csv"
    g.write_text("rank,kernel,in_launches,in_wg_min,in_wg_median,in_wg_max,out_launches,out_wg_min,out_wg_median,"
                 "out_wg_max\nr0,k_gemm,4,60,60,60,2,4096,5000,6000\nr0,k_norm,4,6,6,6,0,,,\n")
    table = [dict(kernel="k_gemm"), dict(kernel="k_norm"), dict(kernel="k_new")]
    kc.add_prefill_geometry(table, str(g))
    assert [(t["prefill_launches"], t["prefill_wg_min"], t["prefill_wg_median"], t["prefill_wg_max"]) for t in table] == \
        [(2, 4096, 5000, 6000), (0, None, None, None), (0, None, None, None)]


def test_sorted_moe_path():
    """Batch 16 (TokenSpeed 8245acc9): the sorted MoE path's scale gather and buffer fill are routed MoE, not indexer."""
    sorted_moe = ["_moe_sorting_stage1_kernel", "_silu_and_mul_fp8_group32_ue8m0", "_moe_sorting_stage2_kernel",
                  "_moe_sorting_stage3_kernel", "gluon_mm_mxfp8_decode_gfx950", "_moe_sorting_stage4_kernel",
                  "_mxfp4_quantize_cdna4_scale_kernel", "_gather_package_cdna4_scale_kernel",
                  "gluon_mxfp4_moe_stage1_kernel", "__amd_rocclr_fillBufferUnAligned", "gluon_mxfp4_moe_stage2_1x2_kernel"]
    i = LAYER.index("_mxfp4_quantize_cdna4_scale_kernel") - 1  # the routed/shared block after the shared gate_up
    layer = LAYER[:i] + sorted_moe + LAYER[LAYER.index("_stage2_mxfp4_direct_mfma_gluon") + 1:]
    names = ["fused_decode_input_prep_kernel", "_mhc_init_kernel"] + layer + ["_reference_rmsnorm_kernel"]
    rows = kc.classify(_rows(names, 6.0))
    comp = {r["kernel"]: r["component"] for r in rows}
    for n in ("_gather_package_cdna4_scale_kernel", "__amd_rocclr_fillBufferUnAligned", "_moe_sorting_stage3_kernel",
              "gluon_mxfp4_moe_stage2_1x2_kernel"):
        assert comp[n] == "routed MoE", n
    assert comp["_silu_and_mul_fp8_group32_ue8m0"] == "shared expert"


def test_monokernel_layers():
    """TokenSpeed dev --decode-monokernel: K1 opens a layer (it folds the previous post in), K2 is followed by the
    regular MoE; both are their own components and parts, and the regular-mode folds name what they replace."""
    moe = LAYER[LAYER.index("gluon_router_sqrt_softplus_topk_gemv_gfx950"):LAYER.index("gluon_mhc_post_gfx950", 12)]
    mono = ["k1_kernel", "attn_wo_kernel"] + moe
    names = (["fused_decode_input_prep_kernel", "_mhc_init_kernel", "gluon_mhc_apply_pre_gfx950", "front_kernel",
              "attn_wo_kernel"] + moe + mono + mono
             + ["gluon_mhc_post_gfx950", "_reference_rmsnorm_kernel", "_apply_stop_conditions_kernel"])
    rows = kc.classify(_rows(names, 6.0))
    by = [(r["kernel"], r["component"], r["layer"]) for r in rows]
    assert ("front_kernel", "K1 monokernel", 0) in by
    assert [(c, L) for n, c, L in by if n == "k1_kernel"] == [("K1 monokernel", 1), ("K1 monokernel", 2)]
    assert [L for n, c, L in by if n == "attn_wo_kernel"] == [0, 1, 2]
    assert {c for n, c, L in by if n == "attn_wo_kernel"} == {"K2 monokernel"}
    assert [c for n, c, L in by if n.startswith("gluon_router")] == ["router / top-k"] * 3
    assert [c for n, c, L in by if n.startswith("_stage1")] == ["routed MoE"] * 3
    rules, default, order = kc.load_parts(os.path.join(HERE, "parts.json"))
    kc.assign_parts(rows, rules, default)
    parts = {r["kernel"]: r["part"] for r in rows}
    assert parts["k1_kernel"] == parts["front_kernel"] == "K1" and parts["attn_wo_kernel"] == "K2"
    assert order[:2] == ["K1", "K2"] and default not in {r["part"] for r in rows}
    _, layers = kc.summarize(rows)
    assert kc.fold(layers, [kc.K1_MONO])["kernels"] == 3 and kc.fold(layers, [kc.K2_MONO])["layers"] == 3
    # regular layers: the served K2 replaces the sparse MLA, wo_a/wo_b + attention all-reduce and the pre-FFN seam
    _, layers = kc.summarize(kc.classify(_step()))
    assert kc.fold(layers, kc.K2_SERVED)["kernels"] == 2 * (2 + 3 + 4)


# one vLLM decode step in the order vLLM 0.34.0rc1.dev897+g9c1d45c21 (--monokernel, TP4, DSpark) runs it at batch 1
# (rocprofv3 trace), shortened to one plain layer, one index layer and one draft layer
VLLM_STEP = ["_expand_idx_mapping_kernel", "_prepare_pos_seq_lens_kernel", "__amd_rocclr_copyBuffer",
             "_decode_swa_meta_kernel", "triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0",
             "void at::native::(anonymous namespace)::indexSelectSmallIndex<c10::BFloat16, long, unsigned int, 2, 2, -2>",
             "_ZN5aiter25lamportAllReduceWaveSplitIDF16bLi4EEEvPKT_PS1_NS_12LamportPeersEPjii", "_engram_lookup_kernel",
             "aiter::dsv41_mono_k1_s6_tp4_r0_tl0_f0_i0", "aiter::dsv41_mono_k2_s6_tp4_r0_tl0_i0",
             "_ZN5aiter15mhc_post_kernelIDF16bLi4ELi4ELi1024ELb0EEEvPT_S2_S2_PfS3_iiiii",
             "aiter::dsv41_mono_k1_s6_tp4_r2_tl0_f1_i1", "_fused_save_compress_norm_kernel",
             "_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32", "void vllm::topKPerRowDecode512DeviceLengthAware<1024, false>",
             "aiter::dsv41_mono_k2_s6_tp4_r2_tl0_i1", "_hc_head_reduce_store_kernel",
             "_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb",
             "hgemm_bf16_t16x64x64x9_ks1_w1x2x1_gm0_bias0_lnt_pft_0",
             "_ZN5aiter17allgather_lastdimIDF16bLi4EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_iii",
             "_gather_draft_sampled_kernel", "_rejection_kernel", "_post_update_kernel", "_prepare_dflash_inputs_kernel",
             "triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0",
             "_ZN5aiter25lamportAllReduceWaveSplitIDF16bLi4EEEvPKT_PS1_NS_12LamportPeersEPjii",
             "aiter::dsv41_mono_k1_s5_tp4_r0_tl0_f0_i0_e128_k3_g1_w192",
             "aiter::dsv41_mono_k2_s5_tp4_r0_tl0_i0_e128_k3_g1_w192", "_markov_step_kernel", "_markov_last_kernel"]
VLLM_PARTS = ["glue"] * 4 + ["glue", "glue", "all-reduce/communication", "dense projections", "mono:k1", "mono:k2",
              "norms+elementwise", "mono:k1", "indexer+topk", "indexer+topk", "indexer+topk", "mono:k2",
              "norms+elementwise", "norms+elementwise", "sampling+verification", "all-reduce/communication",
              "sampling+verification", "sampling+verification", "sampling+verification", "DSpark draft",
              "DSpark draft", "DSpark draft", "mono:draft k1", "mono:draft k2", "DSpark draft", "DSpark draft"]


def test_vllm_parts_by_region_and_symbol(tmp_path):
    """parts-vllm.json: the symbol classifier's step regions, monokernel rows and the draft's own kernels."""
    path = os.path.join(HERE, "parts-vllm.json")
    assert kc.parts_classifier(path) == "symbol" and kc.parts_classifier(os.path.join(HERE, "parts.json")) == "position"
    rows, rules, default, order = _parts(_rows(VLLM_STEP), path)
    assert [r["component"] for r in rows[:5]] == ["prep"] * 4 + ["target"]
    assert rows[16]["component"] == "head" and rows[20]["component"] == "verify" and rows[23]["component"] == "draft"
    assert rows[24]["component"] == "draft"  # the draft's embedding does not reopen the target region
    assert [r["part"] for r in rows] == VLLM_PARTS
    assert {"mono:k1", "mono:k2", "mono:draft k1", "mono:draft k2", "idle gaps"} <= set(order)
    # the CLI takes the map: no TokenSpeed layers, the regions as components, parts per step
    step = tmp_path / "step_kernels.csv"
    _write_step(step, rows)
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(step), "--parts", path,
                          "--wall-us", str(5.0 * len(rows) + 3.0), "--tax-us", "1"],
                         check=True, capture_output=True, text=True).stdout
    assert "target layers found 0" in out and "| draft | 7 |" in out
    assert "| mono:k2 | 2 | 0.010 | 0.008 |" in out and "| idle gaps | 0 | 0.003 | - |" in out
    # batch 4 (24 rows) selects other GEMM tiles in the indexer chain and another Engram quant kernel
    b4 = [dict(kernel=n, component="target") for n in ("flydsl_mxpsh_32x16x128_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf8_nt",
                                                      "void wvSplitKrc_<__hip_bfloat16, 64>",
                                                      "hgemm_bf16_t32x64x64x8_ks1_w2x2x1_gm0_bias0_lnt_pft_0",
                                                      "_block32_packed_kernel")]
    assert [r["part"] for r in kc.assign_parts(b4, rules, default)] == ["indexer+topk"] * 3 + ["dense projections"]


# one SGLang decode round in the order SGLang v0.5.23 (sgl-amd-mono monokernel, DSpark, TP2) runs it at batch 1
# (rocprofv3 trace), shortened to one plain and one index target layer: symbols cut from the trace's --parts-csv
# (the hipBLASLt Cijk_* names truncated after their tile), each with its part; the draft head GEMM is DSpark draft by
# the draft region
CIJK_HEAD = "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x16x128_MI16x16x1_SN_LDSB0_AFC0_AG1"
SGLANG_STEP = [
    ("assign_extend_cache_locs_uniform", "glue"), ("_small_copy_kernel", "glue"),
    ("aiter::dsv41_mono_k1_s5_tp2_kt1_f1_i0_e128_k3_u1_w192", "DSpark draft"),
    ("aiter::dsv41_mono_k2_s5_tp2_c0_i0_e128_k3_u1_w192", "DSpark draft"),
    (CIJK_HEAD, "DSpark draft"),  # the draft head: same symbol and shape as the target head below
    ("(anonymous namespace)::markov_sample_step_kernel((anonymous namespace)::Params)", "DSpark draft"),
    ("(anonymous namespace)::markov_sample_finish_kernel((anonymous namespace)::Params)", "DSpark draft"),
    ("_verify_meta_kernel", "sampling+verification"), ("_engram_hash_kernel", "norms+elementwise"),
    ("_engram_gather_kernel", "norms+elementwise"),
    ("void aiter::ar_ll128_unroll2<std::bfloat16_t, 2, 256>(std::bfloat16_t const*, std::bfloat16_t*, "
     "std::bfloat16_t* const*, unsigned int*, int, int)", "all-reduce/communication"),
    ("_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_256_GROUP_SIZE_M_1", "dense projections"),
    ("aiter::dsv41_mono_k1_s6_tp2_kt1_f1_i0_u1", "mono:K1"), ("aiter::dsv41_mono_k2_s6_tp2_c1_i0_u1", "mono:K2"),
    ("aiter::dsv41_mono_k1_s6_tp2_kt0_f1_i1_q1_u1", "mono:K1-index"),
    ("Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT16x16x1024_MI16x16x1_SN_LDSB1", "indexer+topk"),
    ("sglang::topk_mode_1::topk_split_hist(sglang::topk_mode_1::TopKPagedParams, sglang::topk_mode_1::SplitWorkspace)",
     "indexer+topk"),
    ("aiter::dsv41_mono_k2i_s6", "indexer+topk"), ("aiter::dsv41_mono_k2_s6_tp2_c1_i1_u1", "mono:K2-index"),
    ("_post_combine_kernel", "norms+elementwise"), (CIJK_HEAD, "sampling+verification"),  # the target head
    ("void aiter::allgather_vec<std::bfloat16_t, 2>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, "
     "std::bfloat16_t*, int, int)", "all-reduce/communication"),
    ("softcap_inplace_logits_kernel", "sampling+verification"),
    ("void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgMaxOps<float>, unsigned int, "
     "long, 4, 4> >(at::native::ReduceOp<float, at::native::ArgMaxOps<float>, unsigned int, long, 4, 4>)",
     "sampling+verification"),
    ("_static_accept_tail_kernel", "sampling+verification"),
    ("_gemm_afp8wfp8_packed_kernel_BLOCK_SIZE_M_8_BLOCK_SIZE_N_16_BLOCK_SIZE_K_256_K_PACK_2", "DSpark draft"),
    ("void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array<char*, 1ul> >(int, "
     "at::native::FillFunctor<int>, std::array<char*, 1ul>)", "glue")]


def test_sglang_parts_by_region_and_symbol(tmp_path):
    """parts-sglang.json: the draft region tells the draft head from the target head (one symbol and shape), the
    monokernel rows, the indexer chain and the draft's own kernels; holds are part lists (decode_floor.py)."""
    path = os.path.join(HERE, "parts-sglang.json")
    assert kc.parts_classifier(path) == "symbol"
    d = json.load(open(path))
    rows, rules, default, order = _parts(_rows([n for n, _ in SGLANG_STEP]), path)
    assert [r["component"] for r in rows] == ["draft"] * 7 + ["target"] * (len(rows) - 7)
    assert [r["part"] for r in rows] == [p for _, p in SGLANG_STEP]
    assert {"mono:K1", "mono:K1-index", "mono:K2", "mono:K2-index", "mono:FFN", "idle gaps"} <= set(order)
    assert all(isinstance(v, list) and set(v) <= set(order) for v in d["holds"].values())
    # a build without _verify_meta_kernel: the first target K1 (not the draft's *_w192) opens the target region
    alt = [dict(kernel=n) for n, _ in SGLANG_STEP if n != "_verify_meta_kernel" and "_engram_" not in n]
    kc.classify_symbols(alt, d["regions"])
    assert [r["component"] for r in alt].index("target") == [r["kernel"] for r in alt].index(
        "aiter::dsv41_mono_k1_s6_tp2_kt1_f1_i0_u1")
    # the CLI takes the map: the regions as components, parts per step
    step = tmp_path / "step_kernels.csv"
    _write_step(step, rows)
    pj = tmp_path / "parts.json"
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(step), "--parts", path,
                          "--wall-us", str(5.0 * len(rows) + 2.0), "--tax-us", "0", "--parts-json", str(pj)],
                         check=True, capture_output=True, text=True).stdout
    assert "target layers found 0" in out and "| draft | 7 |" in out
    totals = json.load(open(pj))
    assert totals["parts"]["DSpark draft"]["kernels"] == 6 and totals["parts"]["sampling+verification"]["kernels"] == 5
    assert totals["holds"] == d["holds"]


def test_sglang_parts_reproduce_recorded(tmp_path):
    """With SGLANG_PARTS_CSV and SGLANG_PARTS_JSON (a recorded kernel_components.py --parts-csv / --parts-json of a
    trace, made before the draft region existed): every per-symbol row gets its recorded part as a target region
    kernel, and the part totals equal the recorded ones (the draft head row then still counts in sampling+verification;
    in a traced step the draft region moves its first launch to DSpark draft)."""
    import pytest
    src, ref = os.environ.get("SGLANG_PARTS_CSV"), os.environ.get("SGLANG_PARTS_JSON")
    if not (src and ref):
        pytest.skip("SGLANG_PARTS_CSV / SGLANG_PARTS_JSON not given")
    rules, default, _ = kc.load_parts(os.path.join(HERE, "parts-sglang.json"))
    rows = list(csv.DictReader(open(src)))
    got = kc.assign_parts([dict(kernel=r["kernel"], component="target") for r in rows], rules, default)
    assert [g["part"] for g in got] == [r["part"] for r in rows]
    for part, v in json.load(open(ref))["parts"].items():
        if part == "idle gaps":
            continue
        mine = [r for r in rows if r["part"] == part]
        assert sum(int(r["calls_per_step"]) for r in mine) == v["kernels"], part
        assert abs(sum(float(r["traced_ms"]) for r in mine) - v["traced_ms"]) < 1e-6, part


# one SGLang decode round on its aiter path (steps above 48 verify rows leave the monokernel), TP4, 9 requests, from a
# rocprofv3 trace, shortened to one draft layer and one target layer: symbols cut from its --parts-csv, each with its
# part
SGLANG_AITER_STEP = [
    ("assign_extend_cache_locs_uniform", "glue"),
    ("_rmsnorm_sinkhorn_kernel", "DSpark draft"), ("_router_gemv_split_k_kernel", "DSpark draft"),
    ("_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii", "DSpark draft"),
    ("mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33", "DSpark draft"),
    ("void aiter::cross_device_reduce_2stage<std::bfloat16_t, 4, false, false>(aiter::RankData*, aiter::RankData*, "
     "aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int)", "DSpark draft"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x64x128_MI16x16x1_SN_LDSB1_AFC0", "DSpark draft"),
    ("_markov_sample_partial_kernel", "DSpark draft"), ("_markov_sample_finish_kernel", "DSpark draft"),
    ("_verify_meta_kernel", "sampling+verification"), ("_engram_hash_kernel", "norms+elementwise"),
    ("_hc_boundary_partial_kernel", "norms+elementwise"), ("_rmsnorm_sinkhorn_kernel", "norms+elementwise"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x32x1024_MI16x16x1_SN_LDSB1_AFC0", "dense projections"),
    ("void sglang::fused_k_norm_rope_flashmla<__hip_bfloat16, 512l, 64l, long, 8>", "attention"),
    ("pa_mqa_logits_fp4_rowgroup_kernel_0", "indexer+topk"),
    ("_sparse_mla_BLOCK_M_16_BLOCK_K_64_HEAD_SIZE_512_SPLIT_K_1_MAIN_FMT_FP8_DSV4_MLA_ROPE_SEPARATE_0", "attention"),
    ("_gfx_sparse_decode_reduce_kernel", "attention"),
    ("_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_32_BLOCK_SIZE_K_512_GROUP_SIZE_M_1", "dense projections"),
    ("_gemm_afp8wfp8_packed_kernel_BLOCK_SIZE_M_32_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256_K_PACK_1", "dense projections"),
    ("void aiter::cross_device_reduce_2stage<std::bfloat16_t, 4, false, false>(aiter::RankData*, aiter::RankData*, "
     "aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int)", "all-reduce/communication"),
    ("_router_gemv_split_k_kernel", "router"), ("_router_gate_kernel", "router"),
    ("void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v2>", "routed experts"),
    ("_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li128ELi8EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiii", "routed experts"),
    ("mfma_moe1_silu_mul_afp8_wfp4_bf16_t32x128x256_pm1_async_gui_v33", "routed experts"),
    ("mfma_moe2_afp8_wfp4_bf16_cshuffle_t32x128x128_vscale_fix3_fp4opt_v1_pm1_abuffer", "routed experts"),
    ("void aiter::mhc_post_kernel<std::bfloat16_t, 4, 4, 1024, false>", "norms+elementwise"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x64x128_MI16x16x1_SN_LDSB1_AFC0", "sampling+verification"),
    ("_pad_page_table_kernel", "glue")]


def test_sglang_parts_aiter_path():
    """parts-sglang.json on SGLang's aiter decode path (above 48 rows): the routed MoE (sorting, MXFP4 moe1/moe2 with the
    shared expert fused in), router, sparse MLA, indexer logits and mHC kernels get their parts in the target region, the
    draft's own layers on that path are DSpark draft, and the MT128x64x128 head is the draft's or the target's by region."""
    rows = _parts(_rows([n for n, _ in SGLANG_AITER_STEP]), os.path.join(HERE, "parts-sglang.json"))[0]
    assert [r["component"] for r in rows] == ["draft"] * 9 + ["target"] * (len(rows) - 9)
    assert [r["part"] for r in rows] == [p for _, p in SGLANG_AITER_STEP]


# one ATOM decode round, TP4, from rocprofv3 traces, shortened to one or two target layers and symbols cut at their
# argument lists: from the --parts-csv at batch 1 (the monokernel path, 6 rows) and at batch 16 (96 rows: ATOM's per-op
# path), each with its part there
ATOM_LAMPORT = "void aiter::lamportAllReduceWaveSplit<std::bfloat16_t, 4>"
ATOM_MONO_STEP = [
    ("_fill_deferred_decode_ids_kernel", "glue"), ("scatter_packed_bytes", "glue"), ("__amd_rocclr_copyBuffer", "glue"),
    ("atom::mono_step_begin_tp4_debug0", "mono:step_begin"), ("_masked_embedding_kernel", "glue"),
    (ATOM_LAMPORT, "all-reduce/communication"), ("_engram_snapshot_kernel", "norms+elementwise"),
    ("_engram_hash_kernel", "norms+elementwise"), ("_step_meta_kernel", "glue"),
    ("atom::v41_attn_pre_s6_f1_ix0_i41_a0_tl0_tpar0", "mono:K1"),
    ("atom::v41_layer_post_s6_e384_k6_tl0_ix1_i41_im1_tpar0", "mono:K2"),
    ("aiter::bf16gemm_fp32bf16_tn_32x64_splitk_clean", "indexer+topk"), ("_fused_compress_attn_kernel", "indexer+topk"),
    ("_write_index_fp4_kernel", "indexer+topk"),
    ("atom::v41_attn_pre_s6_f1_ix1_i41_a0_tl0_tpar0", "mono:K1-index"),
    ("atom::v41_layer_post_s6_e384_k6_tl0_ix1_i41_im1_tpar0", "mono:K2"),
    ("_collapse_kernel", "norms+elementwise"),
    ("void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 24, false, false, true, 1, false>",
     "norms+elementwise"),
    ("hgemm_bf16_t16x64x64x9_ks1_w1x2x1_gm0_bias0_lnt_pft_0", "sampling+verification"),  # the target head
    ("void aiter::allgather_lastdim<std::bfloat16_t, 4>", "all-reduce/communication"),
    ("void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<at::native::(anonymous namespace)::OpaqueType<2u>, "
     "unsigned int, 3, 128, 1>", "DSpark draft"),
    ("_fused_draft_kv_tail_kernel", "DSpark draft"), ("_write_window", "DSpark draft"),
    ("void at::native::(anonymous namespace)::indexSelectSmallIndex<c10::BFloat16, long, unsigned int, 2, 2, -2>",
     "sampling+verification"),
    ("topk_per_row_argmax_fold0_single0_blk256_vec8_tybf16_full1_exact1", "sampling+verification"),
    ("rejection_synthetic_sample_kernel", "sampling+verification"), ("_commit_cursors", "glue"),
    ("_stage_anchors_kernel", "DSpark draft"), ("atom::mono_step_begin_tp4_debug0", "DSpark draft"),
    ("atom::v41_attn_pre_s5_f1_ix0_i40_a0_tl0_tpar0", "mono:draft K1"),
    ("atom::v41_layer_post_s5_e128_k3_tl0_ix0_i40_im0_tpar0", "mono:draft K2"),
    ("hgemm_bf16_t16x128x64x7_ks1_w1x2x1_gm0_bias0_lnt_pft_0", "DSpark draft"),  # the draft head
    ("_dspark_markov_argmax_stage1", "DSpark draft"), ("void aiter::allgather_naive<float, 4>", "DSpark draft"),
    ("_dspark_markov_argmax_stage2", "DSpark draft")]
ATOM_PEROP_TARGET = [
    ("_masked_embedding_kernel", "glue"),
    ("void aiter::lamportAllReduceTwoShotWaveSplit<std::bfloat16_t, 4>", "all-reduce/communication"),
    ("void aiter::(anonymous namespace)::mega_mhc_kernel<5120, 5, false, true, false, 16, 0, 2>", "norms+elementwise"),
    ("_fused_dual_rmsnorm_mxfp8_quant_kernel_BLOCK_SIZE_KQ_2048_BLOCK_SIZE_KK_512_QUANT_BLOCK_SIZE_32", "norms+elementwise"),
    ("flydsl_mxpsh_64x64x256_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf3", "dense projections"),
    ("hgemm_bf16_t16x32x128x4_kst4_w1x2x1_gm0_bias0_lnt_pft_0", "indexer+topk"),
    ("flydsl_mxpsh_48x32x256_F8_F8_B16_w0_x0_sk1_slrr_wb32x32_pf3", "indexer+topk"),
    ("void aiter::rope_hadamard_rotate_activation_fp4quant_kernel<std::bfloat16_t, opus::fp4_t, false, 128, 16>",
     "indexer+topk"),
    ("void opus_logits::gfx950::rows_kernel<opus_logits::gfx950::rows_traits<6, true, 3, 4, 2>, 1>", "indexer+topk"),
    ("topk_per_row_decode_k512_w64_v0_s1_packed", "indexer+topk"), ("_indices", "indexer+topk"),
    ("_rope_window_kernel", "attention"), ("_indptr_scan_all", "attention"), ("_window_rows", "attention"),
    ("_Z44opus_mla_v41_prefill_a8w8_16mx1_16nx4_kernelI44opus_mla_v41_prefill_a8w8_16mx1_16nx4_traitsILi16ELi64ELi4E"
     "DB8_DF16bDF16bLb1EEEvNT_10kargs_typeE", "attention"),
    ("void aiter::pa_decode_ps_reduce_hip_kernel<__hip_bfloat16, float, float, true, 512, 1, 2>", "attention"),
    ("_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi1ELNS_11ScaleLayoutE0ELNS_9TierOrderE0"
     "ELb0ELb0EEEvPKT_PDB8_PhPKlPKT0_SD_iiiiiillliiibbii", "attention"),
    ("bmm_a8w8_mxscale_t48x64x256_w1x4_nb3_sk4_xcd_b2_s32_32x32", "dense projections"),
    ("hgemm_bf16_t32x32x64x9_kst4_w2x2x1_gm0_bias0_lnt_pft_0", "router"),
    ("void aiter::topk_gating_kernel_opt<hip_bfloat16, float, 384, true, 0>", "router"),
    ("void aiter::opus_moe_sorting_entry<aiter::MoeSortingMultiPhaseKernel_P0_v2<aiter::MoeSortingProblemMp<int, float, "
     "int, 1, false, true, true> >", "routed experts"),
    ("_ZN5aiter30fused_mx_quant_moe_sort_kernelIDF16bDB8_Li256ELi32EEEvPT0_PhPKT_PKiS9_PKfiiiiiiiiib", "routed experts"),
    ("mfma_moe1_silu_mul_afp8_wfp4_bf16_t16x128x256_pm1_async_gui_v33", "routed experts"),
    ("mfma_moe2_afp8_wfp4_bf16_cshuffle_t16x128x128_vscale_fix3_fp4opt_v1_pm1_abuffer", "routed experts"),
    ("bmm_a8w8_mxscale_t48x32x256_w1x2_nb5_sk4_bd2_b1_s32_32x32", "shared expert"),
    ("_ZN5aiter18act_and_mul_kernelIDF16bDF16bTnPFfRKT_EXadL_ZNS_11silu_kernelIDF16bEEfS3_EELi8ELb1ELi3EEEvPT0_PS2_if",
     "shared expert"),
    ("bmm_a8w8_mxscale_t32x16x128_w1x1_nb5_sk1_xcd_sps_b1_s32_32x32", "shared expert"),
    ("void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >",
     "norms+elementwise"),
    ("_collapse_kernel", "norms+elementwise"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT192x96x128_MI16x16x1_SN_LDSB1_AFC0", "sampling+verification"),
    ("void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<at::native::(anonymous namespace)::OpaqueType<2u>, "
     "unsigned int, 3, 128, 1>", "DSpark draft"),
    ("topk_per_row_argmax_fold0_single0_blk256_vec8_tybf16_full1_exact1", "sampling+verification"),
    ("_stage_anchors_kernel", "DSpark draft"),
    ("mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1_fp8q_sort_async_gui_v2out_v33", "DSpark draft"),
    ("_sparse_attn_triton_kernel", "DSpark draft"), (ATOM_LAMPORT, "DSpark draft")]
ATOM_PEROP_STEP = ATOM_MONO_STEP[:3] + ATOM_PEROP_TARGET


def test_atom_parts_by_region_and_symbol(tmp_path):
    """parts-atom.json: the six step regions (prep, target, head, draftctx, verify, draft) on ATOM's monokernel round
    (batch 1) and on its per-op round (batch 16, 96 rows), the monokernel rows, the target and draft heads (told apart by
    region), the per-op MoE, router, shared expert, sparse MLA and indexer kernels, and the CLI's part totals."""
    path = os.path.join(HERE, "parts-atom.json")
    assert kc.parts_classifier(path) == "symbol"
    d = json.load(open(path))
    rows, rules, default, order = _parts(_rows([n for n, _ in ATOM_MONO_STEP]), path)
    assert [r["component"] for r in rows] == (["prep"] * 3 + ["target"] * 13 + ["head"] * 4 + ["draftctx"] * 3
                                              + ["verify"] * 4 + ["draft"] * 8)
    assert [r["part"] for r in rows] == [p for _, p in ATOM_MONO_STEP]
    perop = _parts([dict(kernel=n) for n, _ in ATOM_PEROP_STEP], path)[0]
    assert [r["part"] for r in perop] == [p for _, p in ATOM_PEROP_STEP]
    assert {"mono:step_begin", "mono:K1", "mono:K1-index", "mono:K2", "mono:draft K1", "mono:draft K2",
            "idle gaps"} <= set(order)
    assert all(isinstance(v, list) and set(v) <= set(order) for v in d["holds"].values())
    step = tmp_path / "step_kernels.csv"
    _write_step(step, rows)
    pj = tmp_path / "parts.json"
    subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(step), "--parts", path,
                    "--wall-us", str(5.0 * len(rows) + 2.0), "--tax-us", "0", "--parts-json", str(pj)],
                   check=True, capture_output=True, text=True)
    totals = json.load(open(pj))
    assert totals["parts"]["DSpark draft"]["kernels"] == 9 and totals["parts"]["mono:K2"]["kernels"] == 2
    assert totals["parts"]["sampling+verification"]["kernels"] == 4 and totals["holds"] == d["holds"]


def test_atom_parts_reproduce_recorded():
    """With ATOM_PARTS_CSV and ATOM_PARTS_JSON (recorded kernel_components.py --parts-csv / --parts-json of ATOM
    traces), each a comma-separated list of the same length: every per-symbol row's part is the part parts-atom.json
    gives its symbol in one of the step regions, and the rows' calls and traced times add up to the recorded part
    totals (the per-symbol table carries no region, so the region that chose each row is not checked here)."""
    import pytest
    src, ref = os.environ.get("ATOM_PARTS_CSV"), os.environ.get("ATOM_PARTS_JSON")
    if not (src and ref):
        pytest.skip("ATOM_PARTS_CSV / ATOM_PARTS_JSON not given")
    path = os.path.join(HERE, "parts-atom.json")
    regions = [r["region"] for r in json.load(open(path))["regions"]]
    rules, default, _ = kc.load_parts(path)
    for s, j in zip(src.split(","), ref.split(","), strict=True):
        rows = list(csv.DictReader(open(s)))
        for r in rows:
            got = {g["part"] for g in kc.assign_parts([dict(kernel=r["kernel"], component=c) for c in regions], rules,
                                                      default)}
            assert r["part"] in got, (r["kernel"], r["part"], got)
        for part, v in json.load(open(j))["parts"].items():
            if part == "idle gaps":
                continue
            mine = [r for r in rows if r["part"] == part]
            assert sum(int(r["calls_per_step"]) for r in mine) == v["kernels"], (s, part)
            assert abs(sum(float(r["traced_ms"]) for r in mine) - v["traced_ms"]) < 1e-6, (s, part)


# one plain layer of Petit EP with data-parallel attention (gluon_petit MoE and all2all): LAYER without its
# all-reduces (iris_pull_oneshot) and post-MoE add, the routed experts in MegaMoE's three launches after its dispatch
# preparation (MegaMoEQuantizeMxFp4Kernel and two buffer copies), the shared expert's quantize and first GEMM (its
# auxiliary stream) interleaved with that preparation as a served layer can run them, and its tail after the combine
EP_LAYER = (LAYER[:10] + LAYER[11:17] + ["MegaMoEQuantizeMxFp4Kernel", "__amd_rocclr_copyBuffer", LAYER[17],
                                         "__amd_rocclr_copyBuffer", LAYER[18], "MegaMoEStage1", "MegaMoEStage2",
                                         "MegaMoECombineResidual"] + LAYER[21:23] + LAYER[-3:])
EP_EXPECT = (EXPECT[:10] + EXPECT[11:17] + [kc.PETIT_DISPATCH] * 2 + [EXPECT[17], kc.PETIT_DISPATCH, EXPECT[18],
                                                                       kc.PETIT_DISPATCH, "routed MoE", kc.PETIT_COMBINE]
             + EXPECT[21:23] + EXPECT[-3:])


def test_petit_ep_layers(tmp_path):
    """Petit EP: MegaMoEStage1 with its preparation is the dispatch, Stage2 the routed experts, Combine the combine; a
    shared-expert kernel inside the preparation stays the shared expert; the layer closes after the combine (no
    all-reduce) and the next opens at the mHC post; parts.json gives dispatch and combine own rows."""
    names = (["fused_decode_input_prep_kernel", "_mhc_init_kernel"] + EP_LAYER + EP_LAYER[:-3]
             + ["gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "_reference_rmsnorm_kernel",
                "Cijk_Alik_lm_head", "_apply_stop_conditions_kernel", "MegaMoEStage1"])
    rows = kc.classify(_rows(names))
    n = len(EP_LAYER)
    layer0 = rows[2:2 + n]
    layer1 = rows[2 + n:2 + 2 * n - 3]
    assert [r["component"] for r in layer0] == EP_EXPECT
    assert [r["component"] for r in layer1] == EP_EXPECT[:-3]
    # layer 1 opens at the mHC post after layer 0's combine (the shared expert's tail before it stays in layer 0)
    assert [r["layer"] for r in layer0] == [0] * (n - 3) + [1] * 3 and {r["layer"] for r in layer1} == {1}
    assert rows[-1]["component"] == "DSpark draft (+tail)"  # the draft's Petit MoE stays in the draft
    rows, rules, default, order = _parts(rows, os.path.join(HERE, "parts.json"))
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r["kernel"])
    assert by["expert dispatch"] == (["MegaMoEQuantizeMxFp4Kernel"] + ["__amd_rocclr_copyBuffer"] * 2 + ["MegaMoEStage1"]) * 2
    assert "indexer+topk" not in by  # the dispatch preparation is not the compressor + indexer chain
    assert by["expert combine"] == ["MegaMoECombineResidual"] * 2
    assert by["routed experts"] == ["MegaMoEStage2"] * 2
    assert "MegaMoEStage1" in by["DSpark draft"]
    assert order.index("expert dispatch") == order.index("routed experts") + 1
    assert "all-reduce/communication" not in by and "other" not in by


# the same layer with Petit's fused stage 2 (TOKENSPEED_PETIT_FUSED_STAGE2, with TOKENSPEED_PETIT_DIRECT_ROUTES and
# TOKENSPEED_PETIT_FUSED_QUANT): no preparation launches, stage 2 inside the stage-1 launch MegaMoEStage12, then Combine
EP12_LAYER = (LAYER[:10] + LAYER[11:17] + [LAYER[17], LAYER[18], "MegaMoEStage12", "MegaMoECombineResidual"]
              + LAYER[21:23] + LAYER[-3:])
EP12_EXPECT = (EXPECT[:10] + EXPECT[11:17] + [EXPECT[17], EXPECT[18], kc.PETIT_DISPATCH, kc.PETIT_COMBINE]
               + EXPECT[21:23] + EXPECT[-3:])


def test_petit_ep_fused_stage2_layers(tmp_path):
    """Petit EP with the fused stage 2: MegaMoEStage12 (stage 1 with stage 2 inside) is the dispatch, as MegaMoEStage1
    is, not a kernel the state machine books by position to the indexer chain; Combine stays the combine."""
    names = (["fused_decode_input_prep_kernel", "_mhc_init_kernel"] + EP12_LAYER + EP12_LAYER[:-3]
             + ["gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "_reference_rmsnorm_kernel",
                "Cijk_Alik_lm_head", "_apply_stop_conditions_kernel", "MegaMoEStage12"])
    rows = kc.classify(_rows(names))
    n = len(EP12_LAYER)
    assert [r["component"] for r in rows[2:2 + n]] == EP12_EXPECT
    assert [r["component"] for r in rows[2 + n:2 + 2 * n - 3]] == EP12_EXPECT[:-3]
    assert rows[-1]["component"] == "DSpark draft (+tail)"
    rows, rules, default, order = _parts(rows, os.path.join(HERE, "parts.json"))
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r["kernel"])
    assert by["expert dispatch"] == ["MegaMoEStage12"] * 2
    assert "indexer+topk" not in by and "routed experts" not in by
    assert by["expert combine"] == ["MegaMoECombineResidual"] * 2
    assert "MegaMoEStage12" in by["DSpark draft"]
    assert kc.RX["petit_dispatch"].search("MegaMoEStage1") and kc.RX["petit_dispatch"].search("MegaMoEStage12")
    assert not kc.RX["petit_dispatch"].search("MegaMoEStage12Combine")  # the whole-MoE launch has its own rule


# the same layer with the combine fused too (TOKENSPEED_PETIT_FUSED_COMBINE with TOKENSPEED_PETIT_FUSED_STAGE2): the
# whole MoE in one launch, MegaMoEStage12Combine, then the shared expert's tail
EP12C_LAYER = (LAYER[:10] + LAYER[11:17] + [LAYER[17], LAYER[18], "MegaMoEStage12Combine"] + LAYER[21:23] + LAYER[-3:])
EP12C_EXPECT = (EXPECT[:10] + EXPECT[11:17] + [EXPECT[17], EXPECT[18], kc.PETIT_DISPATCH] + EXPECT[21:23]
                + EXPECT[-3:])


def test_petit_ep_fused_combine_layers(tmp_path):
    """Petit EP with the fused combine: MegaMoEStage12Combine is the dispatch (the launch it grows from, as
    MegaMoEStage12) and closes the layer as the combine does, so the next layer opens at the mHC post; no launch of
    it is booked by position to the indexer chain; the skew's first Petit collective is that launch."""
    names = (["fused_decode_input_prep_kernel", "_mhc_init_kernel"] + EP12C_LAYER + EP12C_LAYER[:-3]
             + ["gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "_reference_rmsnorm_kernel",
                "Cijk_Alik_lm_head", "_apply_stop_conditions_kernel", "MegaMoEStage12Combine"])
    rows = kc.classify(_rows(names))
    n = len(EP12C_LAYER)
    layer0, layer1 = rows[2:2 + n], rows[2 + n:2 + 2 * n - 3]
    assert [r["component"] for r in layer0] == EP12C_EXPECT
    assert [r["component"] for r in layer1] == EP12C_EXPECT[:-3]
    assert [r["layer"] for r in layer0] == [0] * (n - 3) + [1] * 3 and {r["layer"] for r in layer1} == {1}
    assert rows[-1]["component"] == "DSpark draft (+tail)"
    rows, rules, default, order = _parts(rows, os.path.join(HERE, "parts.json"))
    by = {}
    for r in rows:
        by.setdefault(r["part"], []).append(r["kernel"])
    assert by["expert dispatch"] == ["MegaMoEStage12Combine"] * 2
    assert "indexer+topk" not in by and "routed experts" not in by and "expert combine" not in by
    assert "MegaMoEStage12Combine" in by["DSpark draft"]
    assert "all-reduce/communication" not in by and "other" not in by
    stage1 = re.compile(dict(c.split("=", 1) for c in kc.SKEW_DEFAULT)["MegaMoEStage1"])
    assert [bool(stage1.search(k)) for k in ("MegaMoEStage1", "MegaMoEStage12", "MegaMoEStage12Combine",
                                             "MegaMoEStage2", "MegaMoECombineResidual")] == [True] * 3 + [False] * 2


def _write_rocprof(path, kernels):
    """kernels: (start_ns, end_ns, name, agent) as a rocprofv3 kernel_trace.csv."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                    "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size", "Scratch_Size", "VGPR_Count",
                    "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                    "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"])
        for i, (s, e, n, a) in enumerate(kernels):
            w.writerow(["KERNEL_DISPATCH", a, 1, 1, 1, i, i, n, i, s, e, 0, 0, 32, 0, 16, 256, 1, 1, 512, 1, 1])



def test_part_overlap_shared_expert_beside_moe(tmp_path):
    """--part-overlap: the part's kernel time that intersects the union of the other kernels on the same GPU, per step
    type, with the streams of both (a shared expert forked onto stream 2 half beside the MoE launch on stream 1)."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "shared expert", "kernel": "^shared$"}, {"part": "routed experts", "kernel": "^MegaMoE"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["shared expert", "routed experts", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    rows = []
    for step in range(4):
        t = 1_000_000_000 + step * 100_000
        # prep 0-1 us; MegaMoEStage1 10-30 us and MegaMoEStage2 40-50 us on stream 1; shared 20-40 us on stream 2
        rows += [(t, t + 1000, "prep", 1), (t + 10_000, t + 30_000, "MegaMoEStage1", 1),
                 (t + 20_000, t + 40_000, "shared", 2), (t + 40_000, t + 50_000, "MegaMoEStage2", 1)]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        for s_, e, n, st in rows:
            w.writerow(["KERNEL_DISPATCH", "Agent 1", st, n, s_, e, 256, 512])
    po = kc.part_overlap([str(p)], spec, "shared expert", "^MegaMoE")
    v = po["types"]["decode-only"]
    assert v["steps"] == 3  # the last, unclosed step is dropped
    assert v["part_ms_per_step"] == pytest.approx(0.020) and v["overlap_ms_per_step"] == pytest.approx(0.010)
    assert v["overlap_share"] == pytest.approx(0.5) and v["other_ms_per_step"] == pytest.approx(0.030)
    assert v["part_streams"] == {"2": 3} and v["other_streams"] == {"1": 6}
    assert "| decode-only | 3 |" in "\n".join(kc.part_overlap_markdown(po))


def test_launch_overlap_classes_a_side_stream_launch_against_a_persistent_one(tmp_path):
    """--launch-overlap: a side-stream reduce that starts while MegaMoEStage1 runs is 'behind OTHER' and ends just after
    it; one that runs before Stage1 is 'no OTHER'; its overlapped and alone us, the beside kernels and the split by a
    step kernel."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "norms", "kernel": "^reduce$"}, {"part": "moe", "kernel": "^MegaMoE"},
                      {"part": "glue", "kernel": "^prep$|^route$"}],
            "rows": ["norms", "moe", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    rows = []
    for step in range(5):
        t = 1_000_000_000 + step * 100_000
        rows += [(t, t + 1000, "prep", 1), (t + 10_000, t + 30_000, "MegaMoEStage1", 1)]
        if step % 2:  # behind Stage1: 12-31 us, its last us alone
            rows += [(t + 12_000, t + 31_000, "reduce", 2), (t + 40_000, t + 41_000, "route", 1)]
        else:  # before Stage1: 2-5 us
            rows += [(t + 2_000, t + 5_000, "reduce", 2)]
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        for s_, e, n, st in sorted(rows):
            w.writerow(["KERNEL_DISPATCH", "Agent 1", st, n, s_, e, 256, 512])
    res = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")])
    (r,) = res["rows"]
    assert res["steps"] == {"decode-only": 4} and r["launches"] == 4  # the last, unclosed step is dropped
    assert r["classes"]["behind OTHER"]["launches"] == 2 and r["classes"]["no OTHER"]["launches"] == 2
    assert r["classes"]["behind OTHER"]["mean_us"] == pytest.approx(19.0)
    assert r["classes"]["behind OTHER"]["after_other_end_us"] == pytest.approx(1.0)
    assert r["mean_us"] == pytest.approx(11.0) and r["overlapped_us"] == pytest.approx(9.0)
    assert r["alone_us"] == pytest.approx(2.0) and r["beside_us_per_launch"] == {"MegaMoEStage1": pytest.approx(9.0)}
    assert r["per_rank"]["Agent 1"]["behind_share"] == pytest.approx(0.5)
    # the race lead: Stage1 starts 2 us before the behind launches (-2) and 8 us after the early ones (+8)
    assert r["lead_launches"] == 4 and r["lead_before_share"] == pytest.approx(0.5)
    assert r["lead_us_p10_p25_p50_p75_p90"][0] == pytest.approx(-2.0)
    assert r["lead_us_p10_p25_p50_p75_p90"][-1] == pytest.approx(8.0)
    sp = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], part="norms", split_rx="^route$")
    by = {x["split"]: x for x in sp["rows"]}
    assert by["with split"]["launches"] == 2 and by["with split"]["mean_us"] == pytest.approx(19.0)
    assert by["without split"]["classes"] == {"no OTHER": {"launches": 2, "mean_us": pytest.approx(3.0),
                                                            "after_other_end_us": 0.0}}
    assert kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], part="moe")["rows"] == []
    # --launch-overlap-split-wg: the steps by the largest grid of a matching kernel (every launch here is 2 wg)
    sw = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], split_wg_rx="^MegaMoE|^route$")
    assert [x["split"] for x in sw["rows"]] == ["wg 2"] and sw["rows"][0]["launches"] == 4
    assert sw["split"] == "largest workgroups of ^MegaMoE|^route$"
    # the rule text names the new flags only in a result that uses one, so a result without them is unchanged
    assert res["rule"] == kc.LAUNCH_OVERLAP_RULE and sp["rule"] == kc.LAUNCH_OVERLAP_RULE
    assert sw["rule"] == f"{kc.LAUNCH_OVERLAP_RULE} {kc.LAUNCH_OVERLAP_GRID_RULE}"
    sn = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], split_wg_rx="^route$")
    assert {x["split"]: x["launches"] for x in sn["rows"]} == {"wg 2": 2, "wg -": 2}
    with pytest.raises(ValueError):
        kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], split_rx="^route$", split_wg_rx="^route$")
    sg = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], split_wg_rx="^route$", by_grid=True)
    assert {x["split"]: x["launches"] for x in sg["rows"]} == {"wg 2 / own wg 2": 2, "wg - / own wg 2": 2}
    assert sg["split"] == "largest workgroups of ^route$; own workgroups"
    assert sg["rule"].endswith(kc.LAUNCH_OVERLAP_GRID_RULE)
    assert [x["split"] for x in kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")],
                                                  by_grid=True)["rows"]] == ["own wg 2"]
    # --launch-overlap-grid-bins: the launch's own workgroups by named range (every launch here is 2 wg)
    gb = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")],
                           grid_bins=kc.parse_grid_bins("one=1-1,two=2-3"))
    assert [(x["split"], x["launches"]) for x in gb["rows"]] == [("own wg two", 4)]
    assert gb["split"] == "own workgroups by range one=1-1,two=2-3"
    assert gb["rule"] == f"{kc.LAUNCH_OVERLAP_RULE} {kc.LAUNCH_OVERLAP_GRID_BINS_RULE}"
    gw = kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], split_wg_rx="^route$",
                           grid_bins=kc.parse_grid_bins("big=3-9"))
    assert {x["split"]: x["launches"] for x in gw["rows"]} == {"wg 2 / own wg other": 2, "wg - / own wg other": 2}
    assert gw["split"] == "largest workgroups of ^route$; own workgroups by range big=3-9"
    with pytest.raises(ValueError):
        kc.launch_overlap([str(p)], spec, [("^reduce$", "^MegaMoEStage1")], by_grid=True,
                          grid_bins=kc.parse_grid_bins("one=1-1"))
    for bad in ("", "a=3-2", "a=x-2", "=1-2"):
        with pytest.raises(ValueError):
            kc.parse_grid_bins(bad)
    assert "| decode-only | `reduce` | - | 4 |" in "\n".join(kc.launch_overlap_markdown(res))
    # one stream, two hardware queues (a captured graph's branch): the lanes differ, so the overlap is seen
    q = tmp_path / "2_kernel_trace.csv"
    with open(q, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        for s_, e, n, st in sorted(rows):
            w.writerow(["KERNEL_DISPATCH", "Agent 1", 1 if n.startswith("MegaMoE") else 4, 20, n, s_, e, 256, 512])
    (g,) = kc.launch_overlap([str(q)], spec, [("^reduce$", "^MegaMoEStage1")])["rows"]
    assert g["classes"]["behind OTHER"]["launches"] == 2 and g["streams"] == {"20/4": 4}


def _timeline_trace(path, agents, combine=False, ends=None):
    """A Petit-shaped layer per step on two lanes: the fused MoE launch on queue 1, the shared expert (quantize, GEMM1,
    its split-K reduce, GEMM2) on queue 4, then the add; agents: {agent: the MoE launch's start offset (ns)}."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        rows = []
        for agent, moe_start in agents.items():
            for step in range(5):
                t = 1_000_000_000 + step * 100_000
                rows += [(t, t + 1000, "prep", 4, agent), (t + 2000, t + 4000, "quant", 4, agent),
                         (t + 5000, t + 12_000, "gemm1", 4, agent), (t + moe_start, t + (ends or {}).get(agent, 30_000), "MegaMoEStage12Combine", 1, agent),
                         (t + 13_000, t + 31_000, "reduce", 4, agent), (t + 31_000, t + 35_000, "gemm2", 4, agent),
                         (t + 36_000, t + 37_000, "add", 4, agent)]
                if combine:
                    rows.append((t + 30_000, t + 33_000, "MegaMoECombine", 1, agent))
        for s_, e, n, q, a in sorted(rows):
            w.writerow(["KERNEL_DISPATCH", a, q, 20, n, s_, e, 256, 512])


def test_launch_timeline_places_the_shared_expert_on_the_launch_clock(tmp_path):
    """--launch-timeline: each shared-expert kernel by position on the fused launch's clock, its alone time before,
    during and after the launch, the tail past the launch and the resume gap, by the rank's arrival wait (the early
    rank waits 4 us, the late one 0) and per rank; a mark (a separate combine) moves the resume point and covers the
    tail."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "shared expert", "kernel": "^(quant|gemm1|reduce|gemm2)$"},
                      {"part": "moe", "kernel": "^MegaMoE"}, {"part": "glue", "kernel": "^prep$|^add$"}],
            "rows": ["shared expert", "moe", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    _timeline_trace(p, {"Agent 1": 10_000, "Agent 2": 14_000})
    res = kc.launch_timeline([str(p)], spec, "^MegaMoEStage1")
    v = res["types"]["decode-only"]
    assert res["steps"] == {"decode-only": 8} and v["rank_steps"] == 8  # 4 closed steps a rank
    by = {r["label"]: r for r in v["positions"]}
    assert [r["label"] for r in v["positions"]] == ["quant#0", "gemm1#0", "reduce#0", "gemm2#0"]
    assert by["quant#0"]["start_us"] == pytest.approx(-10.0)  # -8 on the early rank, -12 on the late one
    assert by["reduce#0"]["end_after_anchor_end_us"] == pytest.approx(1.0)
    assert by["gemm2#0"]["alone_after_us"] == pytest.approx(4.0) and by["gemm2#0"]["starts_after_anchor_end"] == 1.0
    assert by["gemm1#0"]["alone_us"] == pytest.approx(6.0)  # 5 us alone on the early rank, 7 on the late one
    c = v["classes"]
    assert c["early 0-5 us"]["launches"] == 4 and c["last arriver"]["launches"] == 4
    assert c["early 0-5 us"]["arrival_wait_us"] == pytest.approx(4.0) and c["last arriver"]["arrival_wait_us"] == 0.0
    assert c["early 0-5 us"]["alone_before_us"] == pytest.approx(7.0) and c["last arriver"]["alone_before_us"] == pytest.approx(10.0)
    assert c["all"]["end_wait_us"] == 0.0 and c["all"]["end_wait_hist_5us"] == {0: 8}  # the ranks end together
    assert c["all"]["alone_after_us"] == pytest.approx(5.0) and c["all"]["alone_during_us"] == 0.0
    assert c["all"]["tail_us"] == pytest.approx(5.0) and c["all"]["resume_gap_us"] == pytest.approx(6.0)
    assert c["all"]["alone_after_ms_per_rank_step"] == pytest.approx(0.005)
    assert v["per_rank"]["Agent 2"]["anchor_us"] == pytest.approx(16.0)
    md = "\n".join(kc.launch_timeline_markdown(res))
    assert "| `gemm2#0` | 1.000 |" in md and "| last arriver | 4 |" in md
    q = tmp_path / "2_kernel_trace.csv"
    _timeline_trace(q, {"Agent 1": 10_000}, combine=True)
    m = kc.launch_timeline([str(q)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",))["types"]["decode-only"]
    assert m["marks"] == [{"label": "MegaMoECombine#0", "launches": 4, "start_us": pytest.approx(20.0),
                           "end_us": pytest.approx(23.0)}]
    a = m["classes"]["all"]
    assert a["resume_gap_us"] == pytest.approx(3.0) and a["alone_after_us"] == pytest.approx(2.0)  # 33-35 alone
    assert a["arrival_wait_us"] is None and "unmatched" in m["classes"]
    # ranks that end on their own (MegaMoEStage12): the early-ending rank's end wait is the last rank's end minus its own
    r = tmp_path / "3_kernel_trace.csv"
    _timeline_trace(r, {"Agent 1": 10_000, "Agent 2": 14_000}, ends={"Agent 1": 22_000})
    e = kc.launch_timeline([str(r)], spec, "^MegaMoEStage1")["types"]["decode-only"]["per_rank"]
    assert e["Agent 1"]["end_wait_us"] == pytest.approx(8.0) and e["Agent 2"]["end_wait_us"] == 0.0
    assert e["Agent 1"]["end_wait_hist_5us"] == {5: 4}
    # --launch-timeline-compare: the fused build (no combine, tail exposed) against the separate-combine one
    old = kc.launch_timeline([str(q)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",))
    old["types"]["decode-only"]["classes"]["all"]["end_wait_hist_5us"] = {0: 2, 10: 2}  # end waits 2.5 and 12.5 us
    cmp = kc.launch_timeline_compare(res, old, tail_us=5.0, reduce_us=(0.0,))
    by = {r["label"]: r for r in cmp["rows"]}
    assert by["gemm2#0"]["new_alone_ms_per_rank_step"] == pytest.approx(0.004)
    assert by["gemm2#0"]["old_alone_ms_per_rank_step"] == pytest.approx(0.002)
    assert cmp["change_alone_ms_per_rank_step"] == pytest.approx(cmp["new_alone_ms_per_rank_step"]
                                                                - cmp["old_alone_ms_per_rank_step"])
    assert cmp["old"]["marks_end_us"] == pytest.approx(23.0) and cmp["old"]["section_us"] == pytest.approx(26.0)
    assert cmp["new"]["section_us"] == pytest.approx(cmp["new"]["anchor_us"] + 6.0)
    (h,) = cmp["hide"]
    assert h["exposed_us"] == pytest.approx(1.25) and h["hidden_share"] == pytest.approx(0.5)  # max(0, 5 - 2.5) / 2
    assert "| sum |" in "\n".join(kc.launch_timeline_compare_markdown(cmp))

def test_host_gaps_split_idle_by_host_activity(tmp_path):
    """--host-gaps: a gap whose next kernel was launched after the GPU went idle is host-late, split by the HIP calls
    on the launching thread (and the host code between them) and by the ROCTx range active; a gap whose kernel was
    already enqueued is a device-side wait; the round boundary is its own position; the forward thread's HIP calls
    per step are counted."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "glue", "kernel": "^prep$"}, {"part": "routed experts", "kernel": "^MegaMoE"},
                      {"part": "shared expert", "kernel": "^shared$"}],
            "rows": ["glue", "routed experts", "shared expert"], "default": "other", "anchor": "^prep$"}
    us = 1000
    kernels, api, markers = [], [], []
    corr = 0

    def launch(fn, s_, e, thread=7):
        nonlocal corr
        corr += 1
        api.append(("HIP_RUNTIME_API", fn, 101, thread, corr, s_, e))
        return corr

    for step in range(4):
        t = 1_000_000_000 + step * 100 * us
        kernels.append((t, t + 1 * us, "prep", 1, launch("hipLaunchKernel", t - 3 * us, t - 2 * us)))
        api.append(("HIP_RUNTIME_API", "hipEventRecord", 101, 7, 0, t + 5 * us, t + 10 * us))
        api.append(("HIP_RUNTIME_API", "hipStreamWaitEvent", 101, 7, 0, t + 12 * us, t + 15 * us))
        sh = launch("hipLaunchKernel", t + 20 * us, t + 22 * us)
        s1 = launch("hipLaunchKernel", t + 25 * us, t + 29 * us)  # returns after the GPU went idle at t + 1
        s2 = launch("hipLaunchKernel", t + 38 * us, t + 40 * us)  # enqueued before its gap opens at t + 60
        kernels += [(t + 30 * us, t + 50 * us, "MegaMoEStage1", 1, s1), (t + 50 * us, t + 60 * us, "shared", 2, sh),
                    (t + 70 * us, t + 75 * us, "MegaMoEStage2", 1, s2)]
        api.append(("HIP_RUNTIME_API", "hipStreamSynchronize", 101, 7, 0, t + 76 * us, t + 90 * us))
        markers += [("MARKER_CORE_API", "round_execute", 101, 7, 0, t - 5 * us, t + 60 * us),
                    ("MARKER_CORE_API", f"forward_step ext=1 dec={70 + step}", 101, 7, 0, t, t + 55 * us),
                    ("MARKER_CORE_API", "round_complete", 101, 9, 0, t + 60 * us, t + 99 * us)]
    kp, ap_, mp = tmp_path / "101_kernel_trace.csv", tmp_path / "101_hip_api_trace.csv", tmp_path / "101_marker_api_trace.csv"
    with open(kp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Stream_Id", "Correlation_Id", "Kernel_Name", "Start_Timestamp",
                    "End_Timestamp", "Workgroup_Size_X", "Grid_Size_X"])
        for s_, e, n, st, c in kernels:
            w.writerow(["KERNEL_DISPATCH", "Agent 1", st, c, n, s_, e, 256, 512])
    for path, rows in ((ap_, api), (mp, markers)):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Domain", "Function", "Process_Id", "Thread_Id", "Correlation_Id", "Start_Timestamp",
                        "End_Timestamp"])
            w.writerows(rows)
    hg = kc.host_gaps([str(kp)], spec, [str(ap_), str(mp)])
    v = hg["types"]["decode-only"]
    # 3 closed steps: per step a 29 us host-late gap before Stage1 and a 10 us queued gap before Stage2; the 25 us
    # boundary gap before the 2nd and 3rd steps' prep is host-late (behind a hipStreamSynchronize)
    assert v["steps"] == 3
    assert v["idle_ms_per_step"] == pytest.approx((3 * 39 + 2 * 25) / 3 / 1000)
    assert v["classes"]["host-late"] == pytest.approx((3 * 29 + 2 * 25) / 3 / 1000)
    assert v["classes"]["queued (device-side wait)"] == pytest.approx(10 / 1000)
    b = v["by_position"]["round boundary (before the step's first kernel)"]
    assert b == {"host-late": pytest.approx(2 * 25 / 3 / 1000)}
    api_ms = v["host_late_by_api"]
    assert api_ms["hipEventRecord"] == pytest.approx(5 / 1000) and api_ms["hipStreamWaitEvent"] == pytest.approx(3 / 1000)
    assert api_ms["hipStreamSynchronize"] == pytest.approx(2 * 14 / 3 / 1000)
    # inside the Stage1 gap [t + 1, t + 29]: the shared expert's launch (2 us) and Stage1's own (4 us); the boundary
    # gap [t + 75, t + 100] holds the next prep's launch [t + 97, t + 98], which starts 2 us after it returns
    assert api_ms["hipLaunchKernel"] == pytest.approx((3 * 6 + 2 * 1) / 3 / 1000)
    assert api_ms["(outside the HIP API: host code)"] == pytest.approx((3 * 14 + 2 * 8) / 3 / 1000)
    assert api_ms["(launch returned, kernel not yet started)"] == pytest.approx((3 * 1 + 2 * 2) / 3 / 1000)
    assert sum(api_ms.values()) == pytest.approx(v["classes"]["host-late"])
    assert v["host_late_in_blocking_calls"] == {"hipStreamSynchronize": pytest.approx(2 * 14 / 3 / 1000)}
    assert v["host_late_by_range"]["round_execute>forward_step ext=N dec=N"] == pytest.approx(29 / 1000)
    assert v["host_late_by_range"]["(no range)"] == pytest.approx(2 * 25 / 3 / 1000)
    # the control thread's round_complete [t + 60, t + 99] is open during the boundary gaps' middle (t + 86.5)
    assert v["host_late_other_threads"] == {"thread 9: round_complete": pytest.approx(2 * 25 / 3 / 1000)}
    top = v["next_kernels"][0]
    assert (top["part"], top["kernel"], top["cls"]) == ("routed experts", "MegaMoEStage1", "host-late")
    calls = v["forward_thread_calls"]
    assert calls["hipEventRecord"]["calls_per_step"] == pytest.approx(1.0)
    assert calls["hipEventRecord"]["us_per_call"] == pytest.approx(5.0)
    assert calls["hipLaunchKernel"]["calls_per_step"] == pytest.approx(4.0)
    assert v["forward_thread_ranges"]["forward_step ext=N dec=N"]["per_step"] == pytest.approx(1.0)
    assert hg["ranks"]["Agent 1"]["decode-only"]["host_late_ms_per_step"] == pytest.approx(v["classes"]["host-late"])
    md = "\n".join(kc.host_gaps_markdown(hg))
    assert "| hipEventRecord | 1.0 | 5.00 |" in md and "round boundary" in md


def test_trace_windows_step_types(tmp_path):
    """--trace: windows cut at idle > 1 s, steps at the anchor, typed by step_types, busy/idle per type, parts."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "attn"}, {"part": "prefill attention", "kernel": "prefill"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "prefill attention", "glue"], "default": "other", "anchor": "^prep$",
            "step_types": [{"type": "prefill-carrying", "kernel": "prefill"}], "step_type_default": "decode-only"}
    ks = []
    t = 0
    for window in range(2):
        t = window * 5_000_000_000
        for step in range(5):
            ks.append((t, t + 1000, "prep", "Agent 1"))             # 1 us
            ks.append((t + 1000, t + 4000, "attn", "Agent 1"))      # 3 us
            if step % 2:
                ks.append((t + 4000, t + 8000, "prefill", "Agent 1"))  # 4 us
            t += 10_000                                               # 10 us per step
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], spec, clock_offset=100.0)
    assert len(res["windows"]) == 2
    w = res["windows"][0]
    # 5 anchors -> 4 closed steps: steps 1 and 3 carry prefill
    d, f = w["by_type"]["decode-only"], w["by_type"]["prefill-carrying"]
    assert d["steps"] == 2 and f["steps"] == 2
    assert d["wall_ms"] == pytest.approx(0.020) and d["busy_ms"] == pytest.approx(0.008) and d["idle_ms"] == pytest.approx(0.012)
    assert f["busy_ms"] == pytest.approx(0.016) and f["parts"]["prefill attention"] == pytest.approx(0.008)
    assert f["parts"]["attention"] == pytest.approx(0.006) and f["step_ms_median"] == pytest.approx(0.010)
    assert w["steps_start_utc_epoch"] == pytest.approx(100.0)
    top = {(s["part"], s["kernel"]): s for s in w["symbols"]["prefill-carrying"]}
    assert top[("prefill attention", "prefill")]["dispatches"] == 2
    assert top[("prefill attention", "prefill")]["us_per_dispatch"] == pytest.approx(4.0)
    assert "prefill-carrying" in "\n".join(kc.trace_markdown(res))
    assert res["dropped_windows"] == []


def test_trace_windows_keeps_a_rank_fragment_it_leaves_out(tmp_path):
    """r13-trace of run 20261230T144710Z-f9355b889c: a dispatch longer than --window-gap split one rank's continuous
    capture, and the smaller part of it (71197 kernels) was left out of the reduction with only a stderr line."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "attn"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "glue"], "default": "other", "anchor": "^prep$"}

    def steps(t, agent, n):
        out = []
        for _ in range(n):
            out += [(t, t + 1000, "prep", agent), (t + 1000, t + 4000, "attn", agent)]
            t += 10_000
        return out, t

    ks, _ = steps(0, "Agent 1", 8)
    first, t = steps(0, "Agent 2", 5)
    long_end = t + 1_500_000_000                                  # a 1.5 s dispatch, then the rank goes on
    rest, _ = steps(long_end, "Agent 2", 3)
    ks += first + [(t, long_end, "attn", "Agent 2")] + rest
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, sorted(ks))
    res = kc.trace_windows([str(p)], spec, min_steps=1)
    assert [(d["agent"], d["window"], d["kernels"]) for d in res["dropped_windows"]] == [("Agent 2", 1, 6)]
    assert "smaller second window" in res["dropped_windows"][0]["why"]
    # A window gap longer than the dispatch keeps the capture whole.
    assert kc.trace_windows([str(p)], spec, window_gap_s=2.0, min_steps=1)["dropped_windows"] == []


def test_trace_busy_union_and_aiperf(tmp_path):
    assert kc.busy_union_ns([dict(start=0, end=10), dict(start=5, end=20), dict(start=30, end=40)]) == 30
    assert kc.busy_union_ns([dict(start=0, end=10), dict(start=5, end=20)], 8, 12) == 4
    rec = {"metadata": {"request_start_ns": 0, "request_end_ns": 10_000_000_000, "benchmark_phase": "profiling"},
           "metrics": {"time_to_first_token": {"value": 0.0}, "output_sequence_length": {"value": 11}}}
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps(rec) + "\n")
    tok = kc.aiperf_window_tokens(str(f), 2.0, 4.0)
    # 10 tokens over 10 s after the first token at t=0 (outside): 2 s -> 2 tokens
    assert tok["output_tokens"] == pytest.approx(2.0) and tok["requests_active"] == 1


def test_trace_logs_parsed_once_per_file(tmp_path):
    """--trace reads the AIPerf export and the server log once per file, not once per window and rank; each window
    slices the parsed lines by stamp, and a rewritten file is parsed again."""
    import datetime
    recs = [{"metadata": {"request_start_ns": int(s * 1e9), "request_end_ns": int((s + 10) * 1e9), "benchmark_phase": "profiling"},
             "metrics": {"time_to_first_token": {"value": 0.0}, "output_sequence_length": {"value": 11}}} for s in (0, 20)]
    f = tmp_path / "p.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in recs))
    epoch = datetime.datetime(2026, 12, 5, tzinfo=datetime.timezone.utc).timestamp()
    log = tmp_path / "server.stderr.log"
    with open(log, "w") as g:
        for i, (rank, running) in enumerate(((1, 30), (0, 10), (0, 12), (1, 32))):
            ts = datetime.datetime.fromtimestamp(epoch + 10 * i, datetime.timezone.utc)
            g.write(f"[ts] {ts.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}  INFO ts_control::batch_log: Decode batch. "
                    f"#dp-rank: {rank}, #running-req: {running}, avg_seq_len: 5.0, #queue-req: 0\n")
    kc._aiperf_records.cache_clear()
    kc._round_lines.cache_clear()
    toks = [kc.aiperf_window_tokens(str(f), lo, lo + 2.0)["output_tokens"] for lo in (2.0, 22.0, 40.0)]
    assert toks == [pytest.approx(2.0), pytest.approx(2.0), 0.0]
    win = [kc.rounds_in_window(str(log), epoch + lo, epoch + lo + 15) for lo in (-1, 19, 40)]
    assert win[0]["1"]["decode_lines"] == 1 and win[0]["0"]["decode_running_median"] == 10
    assert win[1]["0"]["decode_running_median"] == 12 and win[1]["1"]["decode_running_median"] == 32 and win[2] == {}
    assert kc._aiperf_records.cache_info().misses == 1 and kc._aiperf_records.cache_info().hits == 2
    assert kc._round_lines.cache_info().misses == 1 and kc._round_lines.cache_info().hits == 2
    f.write_text(json.dumps(recs[0]) + "\n")
    os.utime(f, ns=(1, 1))
    assert kc.aiperf_window_tokens(str(f), 22.0, 24.0)["output_tokens"] == 0.0
    assert kc._aiperf_records.cache_info().misses == 2


def test_trace_collective_peer_wait(tmp_path):
    """Two ranks' RCCL launches end together: the shorter is the transfer, the rest of the longer is peer wait."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "comm", "kernel": "nccl"}, {"part": "glue", "kernel": "prep"}], "rows": ["comm", "glue"],
            "default": "other", "anchor": "^prep$", "collective_kernel": "nccl"}
    ks = []
    for step in range(4):
        t = step * 100_000
        ks += [(t, t + 1000, "prep", "Agent 1"), (t + 1000, t + 50_000, "ncclDevKernel", "Agent 1"),
               (t, t + 1000, "prep", "Agent 2"), (t + 40_000, t + 50_000, "ncclDevKernel", "Agent 2")]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], spec)
    a1 = next(w for w in res["windows"] if w["agent"] == "Agent 1")["by_type"]["decode-only"]
    a2 = next(w for w in res["windows"] if w["agent"] == "Agent 2")["by_type"]["decode-only"]
    # 3 closed steps: rank 1 49 us per launch = 10 transfer + 39 wait; rank 2 10 transfer, no wait
    assert a1["parts"]["comm"] == pytest.approx(3 * 0.010) and a1["parts"][kc.PEER_WAIT] == pytest.approx(3 * 0.039)
    assert a2["parts"]["comm"] == pytest.approx(3 * 0.010) and a2["parts"].get(kc.PEER_WAIT, 0.0) == pytest.approx(0.0)


def test_trace_dp_joint_step_types_and_shapes(tmp_path):
    """step_type_scope dp: a rank's decode step taken with a peer's prefill step is prefill-carrying (own type kept in
    own_type_steps); step_shape_derived prefill tokens = query tokens - 6 x decode requests, only on own prefill steps."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "glue", "kernel": "^prep$"}], "rows": ["glue"], "default": "other", "anchor": "^prep$",
            "step_types": [{"type": "prefill-carrying", "kernel": "^pf$"}], "step_type_default": "decode-only",
            "step_type_scope": "dp", "dp_step_tol_us": 5,
            "step_shape": {"query_tokens": {"kernel": "^hash$", "from": "grid_x", "div": 8},
                           "decode_requests": {"kernel": "^rej$", "from": "grid_wg"}},
            "step_shape_derived": {"prefill_tokens": {"a": "query_tokens", "minus": "decode_requests", "times": 6,
                                                      "own_types": ["prefill-carrying"]}}}
    ks = []
    for step in range(4):
        t = step * 100_000
        for agent in ("Agent 1", "Agent 2"):
            ks.append((t, t + 1000, "prep", agent))
            ks.append((t + 1000, t + 2000, "hash", agent))   # grid_x 512 / 8 = 64 query tokens
            ks.append((t + 2000, t + 3000, "rej", agent))    # 512 / 256 = 2 workgroups = 2 decode requests
            if agent == "Agent 2" and step == 1:
                ks.append((t + 3000, t + 4000, "pf", agent))
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], spec)
    a1 = next(w for w in res["windows"] if w["agent"] == "Agent 1")["by_type"]
    a2 = next(w for w in res["windows"] if w["agent"] == "Agent 2")["by_type"]
    assert a1["prefill-carrying"]["steps"] == 1 and a1["prefill-carrying"]["own_type_steps"] == {"decode-only": 1}
    assert a2["prefill-carrying"]["own_type_steps"] == {"prefill-carrying": 1} and a2["decode-only"]["steps"] == 2
    assert a2["prefill-carrying"]["shape"]["prefill_tokens"]["sum"] == pytest.approx(64 - 6 * 2)
    assert a1["prefill-carrying"]["shape"]["prefill_tokens"]["sum"] == 0
    spec["step_type_scope"] = "rank"
    a1 = next(w for w in kc.trace_windows([str(p)], spec)["windows"] if w["agent"] == "Agent 1")["by_type"]
    assert set(a1) == {"decode-only"}


def test_parts_at_neighbour_rule():
    """A rule's "at" offsets: the GEMM right before / after the shared expert's activation is the shared expert, the
    same symbol elsewhere stays a dense projection."""
    spec = {"classifier": "symbol", "parts": [
        {"part": "shared expert", "kernel": "^gemm$", "at": {"1": "^silu$"}},
        {"part": "shared expert", "kernel": "^gemm$", "at": {"-1": "^silu$"}},
        {"part": "shared expert", "kernel": "^silu$"},
        {"part": "dense projections", "kernel": "^gemm$"}], "rows": [], "default": "other"}
    rules, default, _ = kc.load_parts(spec)
    rows = [dict(kernel=k, component="symbol only") for k in ("gemm", "gemm", "silu", "gemm", "gemm")]
    assert [r["part"] for r in kc.assign_parts(rows, rules, default)] == [
        "dense projections", "shared expert", "shared expert", "shared expert", "dense projections"]


def test_parts_between_rule():
    """A rule's "between" markers: a generic kernel is the router only where the nearest marker before it is the top-k
    and the nearest after it the dispatch, however many other launches interleave; before any top-k, after the
    dispatch, before a second top-k or with no dispatch after it, it keeps the next rule's part."""
    spec = {"classifier": "symbol", "parts": [
        {"part": "router", "kernel": "^x$", "between": {"after": "^topk$", "before": "^quant$|^stage1$"}},
        {"part": "glue", "kernel": "^x$"}], "rows": [], "default": "other"}
    rules, default, _ = kc.load_parts(spec)
    names = ["x", "topk", "x", "aux", "x", "quant", "x", "topk", "x", "topk", "aux", "x", "stage1", "x", "topk", "x"]
    rows = [dict(kernel=k, component="symbol only") for k in names]
    got = [r["part"] for r in kc.assign_parts(rows, rules, default) if r["kernel"] == "x"]
    assert got == ["glue", "router", "router", "glue", "glue", "router", "glue", "glue"]


def test_parts_between_with_rule():
    """A "between" rule's "with": the kernel is the router only where another launch of the same stretch (strictly
    between its nearest after and before markers) matches "with", in any order around it; the stretch without one, or
    with one only outside the markers, keeps the next rule's part, and "with" matches no marker or the kernel itself."""
    spec = {"classifier": "symbol", "parts": [
        {"part": "router", "kernel": "^x", "between": {"after": "^seam$", "before": "^topk$", "with": "^sx"}},
        {"part": "indexer+topk", "kernel": "^x"}], "rows": [], "default": "other"}
    rules, default, _ = kc.load_parts(spec)
    names = ["seam", "x", "sx", "topk", "seam", "sx", "aux", "x", "topk", "seam", "x", "aux", "topk", "sx",
             "seam", "xsx", "topk", "sx", "x", "topk"]
    rows = [dict(kernel=k, component="symbol only") for k in names]
    got = [r["part"] for r in kc.assign_parts(rows, rules, default) if r["kernel"].startswith("x")]
    assert got == ["router", "router", "indexer+topk", "indexer+topk", "indexer+topk"]
    # without "with" the same rule is the plain between rule: every x after a seam and before a top-k
    rules2, _, _ = kc.load_parts(dict(spec, parts=[dict(spec["parts"][0], between={"after": "^seam$", "before": "^topk$"}),
                                                   spec["parts"][1]]))
    rows = [dict(kernel=k, component="symbol only") for k in names]
    got = [r["part"] for r in kc.assign_parts(rows, rules2, default) if r["kernel"].startswith("x")]
    assert got == ["router", "router", "router", "router", "indexer+topk"]


def test_trace_attribution():
    """Decode share = decode-only + prefill-carrying steps x the mean decode-only step's part; prefill share the rest."""
    ag = {"output_tokens": 1000.0, "prefill_tokens": 0.0, "trace_work": {"prefill_tokens": 2000.0},
          "by_type": {"decode-only": {"steps": 4, "idle_ms": 4.0, "parts": {"moe": 40.0}},
                      "prefill-carrying": {"steps": 2, "idle_ms": 6.0, "parts": {"moe": 50.0}}}}
    at = kc.trace_attribution(ag, output_tokens=500.0)
    moe = next(r for r in at["rows"] if r["part"] == "moe")
    assert moe["decode_ms_per_step"] == pytest.approx(10.0) and moe["decode_share_ms"] == pytest.approx(60.0)
    assert moe["prefill_share_ms"] == pytest.approx(30.0)
    assert moe["decode_ms_per_1k_output"] == pytest.approx(120.0) and moe["prefill_ms_per_1k_prefill"] == pytest.approx(15.0)
    idle = next(r for r in at["rows"] if r["part"] == "(idle)")
    assert idle["prefill_share_ms"] == pytest.approx(4.0)


def test_trace_work_source_client_log(tmp_path):
    """--work-source client-log: the aggregate's per-1k figures divide by the AgentX output tokens (and the server log's
    computed prefill tokens) instead of the trace's verify rows x acceptance; the trace's count is kept beside it."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "attn"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "glue"], "default": "other", "anchor": "^prep$",
            "step_types": [{"type": "prefill-carrying", "kernel": "prefill"}], "step_type_default": "decode-only"}
    ks, t = [], 0
    for step in range(6):
        ks += [(t, t + 1000, "prep", "Agent 1"), (t + 1000, t + 4000, "attn", "Agent 1")]
        if step % 2:
            ks.append((t + 4000, t + 8000, "prefill", "Agent 1"))
        t += 10_000
    trace = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(trace, ks)
    rec = {"metadata": {"request_start_ns": 0, "request_end_ns": 10_000_000_000, "benchmark_phase": "profiling"},
           "metrics": {"time_to_first_token": {"value": 0.0}, "output_sequence_length": {"value": 1001}}}
    aiperf = tmp_path / "p.jsonl"
    aiperf.write_text(json.dumps(rec) + "\n")
    out = {}
    for source in ("trace", "client-log"):
        out[source] = tmp_path / f"{source}.json"
        subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(trace), "--parts",
                        _spec_file(tmp_path, spec), "--clock-offset", "0", "--aiperf", str(aiperf), "--aggregate-phase",
                        "profiling", "--work-source", source, "--trace-json", str(out[source]),
                        "--trace-md", str(tmp_path / f"{source}.md")], check=True, capture_output=True)
    ag = json.load(open(out["client-log"]))["aggregate"]
    assert ag["work_source"] == "client-log" and "generated_tokens_trace" not in ag
    assert ag["attribution"]["output_tokens"] == pytest.approx(ag["output_tokens"]) and ag["output_tokens"] > 0
    assert json.load(open(out["trace"]))["aggregate"]["work_source"] == "trace"


def test_phase_windows_until_leaves_out_a_window_past_the_timed_end():
    """phase_windows_until on a stub window table: the profiling windows whose steps end (utc_start + span_s) by the
    timed phase's end are kept, one ending after it (AIPerf's cancel grace: r3-trace3's window 30, 26.2 s after the
    2,400 s profile, 3,964 client tokens against 66,201 traced) is dropped; warm-up and mixed-phase windows are in
    neither list; a window without a UTC start (no --clock-offset) is refused."""
    end = kc.utc_epoch("2026-12-12T13:14:13.616Z")
    assert end == pytest.approx(1797081253.616)
    rows = [dict(window_index=5, utc_start=end - 2500.0, span_s=4.6, phase={"warmup": 46.0}),
            dict(window_index=6, utc_start=end - 2373.8, span_s=5.0, phase={"warmup": 2.0, "profiling": 41511.4}),
            dict(window_index=7, utc_start=end - 2273.8, span_s=5.0, phase={"profiling": 120000.0}),
            dict(window_index=29, utc_start=end - 73.2, span_s=4.4, phase={"profiling": 111546.2}),
            dict(window_index=30, utc_start=end + 26.2, span_s=3.9, phase={"profiling": 3963.6}),
            dict(window_index=31, utc_start=end - 1.0, span_s=2.0, phase={"profiling": 10.0})]
    assert kc.phase_windows_until(rows, "profiling", end) == ([7, 29], [30, 31])
    assert kc.phase_windows_until(rows, "profiling", end + 60) == ([7, 29, 30, 31], [])
    with pytest.raises(ValueError, match="no UTC start"):
        kc.phase_windows_until([dict(window_index=1, utc_start=None, span_s=1.0, phase={"profiling": 1.0})], "profiling", end)
    with pytest.raises(ValueError, match="no time zone"):
        kc.utc_epoch("2026-12-12T13:14:13")


def test_aggregate_until_utc_equals_aggregate_windows_of_the_kept(tmp_path):
    """--aggregate-until-utc on the command line: of two profiling windows the one ending after TIME is left out (named
    on stderr), and the --trace-json and --trace-md are byte-identical to --aggregate-windows of the window kept;
    with --aggregate-windows, without --aggregate-phase, or with a TIME no window ends by, it is refused."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "attn"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "glue"], "default": "other", "anchor": "^prep$"}
    ks = []
    for w0, n in ((0, 4), (10_000_000_000, 5)):  # window 0 at 0 s, window 1 at 10 s (more than --window-gap apart)
        t = w0
        for _ in range(n):
            ks += [(t, t + 1000, "prep", "Agent 1"), (t + 1000, t + 4000 + w0 // 10**7, "attn", "Agent 1")]
            t += 10_000
    trace = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(trace, ks)
    rec = {"metadata": {"request_start_ns": 0, "request_end_ns": 11_000_000_000, "benchmark_phase": "profiling"},
           "metrics": {"time_to_first_token": {"value": 0.0}, "output_sequence_length": {"value": 1101}}}
    aiperf = tmp_path / "p.jsonl"
    aiperf.write_text(json.dumps(rec) + "\n")
    base = [sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(trace), "--parts",
            _spec_file(tmp_path, spec), "--clock-offset", "0", "--aiperf", str(aiperf), "--work-source", "client-log"]

    def run(tag, *extra, check=True):
        return subprocess.run(base + list(extra) + ["--trace-json", str(tmp_path / f"{tag}.json"), "--trace-md",
                                                    str(tmp_path / f"{tag}.md")], capture_output=True, text=True,
                              check=check)
    phase = run("phase", "--aggregate-phase", "profiling")
    assert json.load(open(tmp_path / "phase.json"))["aggregate"]["windows"] == [0, 1]
    until = run("until", "--aggregate-phase", "profiling", "--aggregate-until-utc", "1970-01-01T00:00:05Z")
    assert "profiling windows [0]; left out, ending after it: [1]" in until.stderr
    run("windows", "--aggregate-windows", "0")
    assert json.load(open(tmp_path / "until.json"))["aggregate"]["windows"] == [0]
    for ext in ("json", "md"):
        assert (tmp_path / f"until.{ext}").read_bytes() == (tmp_path / f"windows.{ext}").read_bytes()
    assert phase.returncode == 0
    run("all", "--aggregate-phase", "profiling", "--aggregate-until-utc", "1970-01-01T00:01:00+00:00")
    assert json.load(open(tmp_path / "all.json"))["aggregate"]["windows"] == [0, 1]
    for extra in (["--aggregate-windows", "0", "--aggregate-phase", "profiling"], []):
        bad = run("bad", *extra, "--aggregate-until-utc", "1970-01-01T00:00:05Z", check=False)
        assert bad.returncode == 2 and "needs --trace and --aggregate-phase" in bad.stderr
    none = run("none", "--aggregate-phase", "profiling", "--aggregate-until-utc", "1969-12-31T23:59:00Z", check=False)
    assert none.returncode == 1 and "no profiling window ends by it" in none.stderr


def test_compare_traces_ranked_excess(tmp_path):
    """--compare-traces: per part each side's decode ms per 1k output and prefill ms per 1k prefill tokens, merged groups,
    floors per 1k tokens, and the last side's excess over the first at its own work, ranked."""
    def side(out, pre, wall, rows):
        return {"aggregate": {"windows": [0], "work_source": "client-log",
                              "by_type": {"decode-only": {"wall_ms": wall}},
                              "attribution": {"output_tokens": out, "prefill_tokens": pre,
                                              "rows": [dict(part=p, decode_share_ms=d, prefill_share_ms=f) for p, d, f in rows]}}}
    ref = side(1000.0, 2000.0, 100.0, [("attention", 10.0, 4.0), ("MoE fused", 30.0, 0.0), ("routed experts", 0.0, 8.0)])
    x = side(500.0, 1000.0, 100.0, [("attention", 20.0, 2.0), ("routed experts", 10.0, 3.0), ("expert dispatch", 5.0, 1.0)])
    floor = tmp_path / "floor.json"
    floor.write_text(json.dumps({"parts": [{"part": "attention", "floor_ms": 1.0}, {"part": "routed experts", "floor_ms": 2.0},
                                           {"part": "expert dispatch", "floor_ms": 1.0}]}))
    groups = {"MoE": ["MoE fused", "routed experts", "expert dispatch"]}
    cmp = kc.compare_traces([("ref", ref), ("x", x)], groups, kc.floor_per_1k(str(floor), 100.0), None)
    by = {r["part"]: r for r in cmp["rows"]}
    a = by["attention"]
    assert a["ref"]["decode_ms_per_1k_output"] == pytest.approx(10.0) and a["x"]["decode_ms_per_1k_output"] == pytest.approx(40.0)
    assert a["ref"]["prefill_ms_per_1k_prefill"] == pytest.approx(2.0) and a["x"]["prefill_ms_per_1k_prefill"] == pytest.approx(2.0)
    # (40 - 10) x 0.5k output + (2 - 2) x 1k prefill
    assert a["excess_gpu_ms"] == pytest.approx(15.0) and a["excess_share"] == pytest.approx(0.15)
    m = by["MoE"]
    assert m["ref"]["decode_ms_per_1k_output"] == pytest.approx(30.0) and m["x"]["decode_ms_per_1k_output"] == pytest.approx(30.0)
    assert m["ref"]["prefill_ms_per_1k_prefill"] == pytest.approx(4.0) and m["x"]["prefill_ms_per_1k_prefill"] == pytest.approx(4.0)
    assert m["floor_decode_ms_per_1k_output"] == pytest.approx(30.0)  # (2 + 1) ms per 100 tokens
    assert a["floor_decode_ms_per_1k_output"] == pytest.approx(10.0) and a["floor_prefill_ms_per_1k_prefill"] is None
    assert [r["part"] for r in cmp["rows"]][0] == "attention"
    assert "| 1 | attention |" in "\n".join(kc.compare_markdown(cmp))



def test_compare_traces_concurrent_overlap_row():
    """trace_attribution gives the concurrent kernels' overlap (kernel - busy time) as a negative row, so the rows add
    up to the wall; compare_traces adds it to a --trace-json saved without it, and a group nets a part running on a
    concurrent stream (a shared expert beside the MoE) against it."""
    def agg(dec_overlap, pre_overlap):
        # 10 decode-only steps (wall 100 ms: shared 20 + MoE 70 + idle 10 + overlap), 5 prefill-carrying (wall 200 ms)
        by = {"decode-only": dict(steps=10, wall_ms=1000.0, idle_ms=100.0, parts={"shared expert": 200.0, "MoE": 700.0}),
              "prefill-carrying": dict(steps=5, wall_ms=1000.0, idle_ms=50.0, parts={"shared expert": 100.0, "MoE": 850.0})}
        for t, o in (("decode-only", dec_overlap), ("prefill-carrying", pre_overlap)):
            b = by[t]
            b["parts"]["MoE"] += o
            b["kernel_ms"] = sum(b["parts"].values())
            b["busy_ms"] = b["wall_ms"] - b["idle_ms"]
        return {"windows": [0], "by_type": by, "output_tokens": 1000.0, "prefill_tokens": 5000.0, "work_source": "client-log"}
    ref = agg(0.0, 0.0)
    x = agg(150.0, 50.0)  # the shared expert runs beside the MoE: 15 ms per decode-only step, 10 per prefill-carrying
    at = kc.trace_attribution(x, prefill_tokens=5000.0)
    rows = {r["part"]: r for r in at["rows"]}
    o = rows[kc.OVERLAP_ROW]
    assert o["decode_only_ms"] == pytest.approx(-150.0) and o["prefill_carrying_ms"] == pytest.approx(-50.0)
    assert o["decode_share_ms"] == pytest.approx(-150.0 - 5 * 15.0) and o["prefill_share_ms"] == pytest.approx(-50.0 + 5 * 15.0)
    for t, k in (("decode-only", "decode_only_ms"), ("prefill-carrying", "prefill_carrying_ms")):
        assert sum(r[k] for r in at["rows"]) == pytest.approx(x["by_type"][t]["wall_ms"])
    ref["attribution"] = kc.trace_attribution(ref, prefill_tokens=5000.0)
    x["attribution"] = dict(at, rows=[r for r in at["rows"] if r["part"] != kc.OVERLAP_ROW])  # saved before the row
    cmp = kc.compare_traces([("ref", {"aggregate": ref}), ("x", {"aggregate": x})],
                            {"shared expert, net": ["shared expert", kc.OVERLAP_ROW]})
    by = {r["part"]: r for r in cmp["rows"]}
    # x's shared expert (300 ms) less its 200 ms of overlap; the MoE's 200 ms of stretch shows as its own excess
    assert by["shared expert, net"]["x"]["gpu_ms"] == pytest.approx(300.0 - 200.0)
    assert by["shared expert, net"]["excess_gpu_ms"] == pytest.approx(-200.0)
    assert by["MoE"]["excess_gpu_ms"] == pytest.approx(200.0)
    assert sum(r["excess_gpu_ms"] for r in cmp["rows"]) == pytest.approx(0.0)


def test_compare_steps_per_step_excess_at_own_work():
    """--compare-steps: per rank-step and step type each side's part ms, the reference's cost at the side's own work
    per step (decode ms per decode request x requests + prefill ms per token x tokens), the excess weighted by the
    step-type shares, the floors and the last side's change against the one before."""
    def side(dec, pre, dreq, pre_tok, rounds=None, prefill_share=None):
        # dec / pre: (steps, wall_ms, idle_ms, {part: ms summed over the steps}); dreq: traced decode requests per type
        by = {}
        for t, (n, wall, idle, parts) in (("decode-only", dec), ("prefill-carrying", pre)):
            shape = {"decode_requests": {"steps": n, "sum": dreq[t] * n}} if dreq.get(t) else {}
            by[t] = dict(steps=n, wall_ms=wall * n, idle_ms=idle * n, parts={p: v for p, v in parts.items()}, shape=shape,
                         kernel_ms=sum(parts.values()), busy_ms=sum(parts.values()) - (n if t == "prefill-carrying" else 0))
        rows = [dict(part=p, prefill_share_ms=v) for p, v in (prefill_share or {}).items()]
        wins = [{"window_index": 0, "agent": "Agent 2", "rounds": rounds}] if rounds else []
        return {"windows": wins, "aggregate": {"windows": [0], "by_type": by,
                                               "attribution": {"prefill_tokens": pre_tok, "rows": rows}}}
    # reference: decode-only steps of 50 requests, attention 5 ms and MoE 10 ms each (0.1 / 0.2 ms per request);
    # prefill share 2,000 ms attention over 100,000 tokens (0.02 ms per token)
    ref = side((10, 20.0, 0.5, {"attention": 50.0, "MoE fused": 100.0}), (2, 100.0, 1.0, {"attention": 2100.0}),
               {"decode-only": 50, "prefill-carrying": 60}, 100000.0, prefill_share={"attention": 2000.0})
    # older side: 40-request decode steps; Mix rounds of 30 decode rows (log: (2,000 - 1,820) / 6 per line) and
    # 1,820 prefill tokens per step (3,640 log tokens over 2 steps)
    old = side((4, 50.0, 1.0, {"attention": 40.0, "routed experts": 60.0}),
               (2, 100.0, 2.0, {"attention": 100.0, "routed experts": 40.0}), {"decode-only": 40}, 3640.0,
               rounds={"0": {"mix_lines": 2, "extend_tokens": 4000, "prefill_tokens_est": 3640}})
    new = side((4, 40.0, 1.0, {"attention": 32.0, "routed experts": 48.0}),
               (2, 80.0, 2.0, {"attention": 80.0, "routed experts": 40.0}), {"decode-only": 40}, 3640.0,
               rounds={"0": {"mix_lines": 2, "extend_tokens": 4000, "prefill_tokens_est": 3640}})
    floor = {"decode-only": {"attention": 1.0, "routed experts": 2.0, "expert dispatch": 0.5}}
    cs = kc.compare_steps([("ref", ref), ("old", old), ("new", new)], {"decode-only": 0.25, "prefill-carrying": 0.75},
                          {"MoE": ["MoE fused", "routed experts", "expert dispatch"]}, floor)
    w = cs["work"]["new"]["prefill-carrying"]
    assert w["decode_requests"] == pytest.approx(30.0) and w["decode_requests_source"] == "log Mix lines"
    assert w["prefill_tokens"] == pytest.approx(1820.0) and w["wall_ms"] == pytest.approx(80.0)
    by = {r["part"]: r for r in cs["rows"]}
    a = by["attention"]["sides"]["new"]
    assert a["decode-only"]["ms"] == pytest.approx(8.0)
    assert a["decode-only"]["ref_equiv_ms"] == pytest.approx(4.0)  # 0.1 x 40
    assert a["prefill-carrying"]["ref_equiv_ms"] == pytest.approx(0.1 * 30 + 0.02 * 1820)  # 39.4
    assert a["prefill-carrying"]["excess_ms"] == pytest.approx(40.0 - 39.4)
    assert a["weighted_excess_share"] == pytest.approx(0.25 * 4.0 / 40.0 + 0.75 * 0.6 / 80.0)
    m = by["MoE"]
    assert m["sides"]["new"]["decode-only"]["ref_equiv_ms"] == pytest.approx(8.0)  # 0.2 x 40
    assert m["floor_ms"]["decode-only"] == pytest.approx(2.5) and m["floor_ms"]["prefill-carrying"] is None
    assert by["attention"]["change_ms"]["decode-only"] == pytest.approx(8.0 - 10.0)
    assert by["(idle)"]["sides"]["new"]["prefill-carrying"]["ms"] == pytest.approx(2.0)
    assert cs["rows"][0]["sides"]["new"]["weighted_excess_share"] >= cs["rows"][-1]["sides"]["new"]["weighted_excess_share"]
    md = "\n".join(kc.compare_steps_markdown(cs))
    # 1 ms of concurrent kernels per prefill-carrying step (kernel time - busy time), a negative row
    assert w["overlap_ms"] == pytest.approx(1.0)
    assert by[kc.OVERLAP_ROW]["sides"]["new"]["prefill-carrying"]["ms"] == pytest.approx(-1.0)
    assert "| new | prefill-carrying | 2 | 80.00 |" in md and "new - old D ms" in md



def test_skew_cause_split_a_to_d():
    """--skew-shares: collective_skew's cause table split into A (Combine on the late rank's Stage2 and Stage1 end,
    Stage1 after-arrival excess), B (ratio-2 full-scan indexer of prefill-carrying steps), C (the rest of the late
    rank's pre-Stage1 work, less B), D (host gaps) and other, weighted by step-type shares."""
    rows = lambda t: [dict(collective=c, cause=k, ms_per_step=v) for c, k, v in t]
    res = {"causes": {
        "decode-only": dict(steps=10, wall_ms_per_step=100.0, peer_wait_ms_per_step=20.0, rows=rows([
            ("MegaMoECombine", "routed experts", 8.0), ("MegaMoECombine", "previous collective ends later", 3.0),
            ("MegaMoEStage1", "after-arrival excess (peer wait minus arrival wait)", 1.0),
            ("MegaMoEStage1", "attention", 5.0), ("MegaMoEStage1", "indexer+topk", 2.0),
            ("MegaMoEStage1", "idle (no kernel: host launch gaps)", 0.5), ("MegaMoEStage1", "DSpark draft", 0.5)])),
        "prefill-carrying": dict(steps=10, wall_ms_per_step=200.0, peer_wait_ms_per_step=40.0, rows=rows([
            ("MegaMoECombine", "routed experts", 12.0), ("MegaMoECombine", "DSpark draft", 1.0),
            ("MegaMoEStage1", "indexer+topk", 14.0), ("MegaMoEStage1", "norms+elementwise", 1.0),
            ("MegaMoEStage1", "attention", 2.0), ("MegaMoEStage1", "idle (no kernel: host launch gaps)", 5.0)]))},
        "groups": [dict(step_type="prefill-carrying", collective="MegaMoEStage1", layer_group="index full scan, ratio 2 (2/8/14)",
                        steps=10, decomposed_instances=30,
                        late_decomposition_us_per_instance={"indexer+topk": 3500.0, "norms+elementwise": 500.0, "attention": 50.0}),
                   dict(step_type="decode-only", collective="MegaMoEStage1", layer_group="index full scan, ratio 2 (2/8/14)",
                        steps=10, decomposed_instances=30, late_decomposition_us_per_instance={"indexer+topk": 400.0})]}
    sp = kc.skew_cause_split(res, {"decode-only": 0.25, "prefill-carrying": 0.75})
    d, m = sp["types"]["decode-only"], sp["types"]["prefill-carrying"]
    assert d["A"] == pytest.approx(12.0) and d["B"] == 0.0 and d["C"] == pytest.approx(7.0) and d["D"] == pytest.approx(0.5)
    assert d["other"] == pytest.approx(0.5)
    assert m["A"] == pytest.approx(13.0) and m["B"] == pytest.approx(12.0)  # 4,000 us x 3 instances per step
    assert m["C"] == pytest.approx(17.0 - 12.0) and m["D"] == pytest.approx(5.0) and m["other"] == pytest.approx(5.0)
    assert sp["hour_share"]["A"] == pytest.approx(0.25 * 12.0 / 100.0 + 0.75 * 13.0 / 200.0)
    assert sp["hour_share"]["peer_wait"] == pytest.approx(0.25 * 0.2 + 0.75 * 0.2)
    assert "| B prefill indexer" in "\n".join(kc.skew_cause_markdown(sp))


def _spec_file(tmp_path, spec):
    p = tmp_path / "parts.json"
    p.write_text(json.dumps(spec))
    return str(p)


def test_vllm_dp2_parts_layer():
    """parts-vllm-dp2.json on one target layer of vLLM's DP2 per-op path (symbols as traced, InferenceX image 9c1d45c2)."""
    spec = kc.read_parts(os.path.join(HERE, "parts-vllm-dp2.json"))
    rules, default, _ = kc.load_parts(spec)
    seq = ["_expand_idx_mapping_kernel", "_hash_ids_kernel",
           "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x96x64_MI16x16x1_SN", "Cijk_SS_BiasS_HAS_ScaleAlphaVec_PostGSU16_VW4",
           "_kernel", "flydsl_mxpsh_64x128x512_F8_F8_B16_w4_x4_sk1_slrr_wb32x32_pf2", "_silu_and_mul_mxfp8_kernel",
           "flydsl_mxpsh_64x128x256_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3",
           "void vllm::moe::topkGatingSoftplusSqrt<6, 384, 4, 8, 64, false, int, int, float>", "ncclDevKernel_Generic_1",
           "mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1", "gemm2_a4w4_port_hmax8192", "ncclDevKernel_Generic_1",
           "flydsl_mxpsh_192x256x128_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf2",
           "void vllm::deepseek_v4_fused_ops::fusedDeepseekV4FullCacheKernel<c10::BFloat16, true, true>",
           "_sparse_mla_fp8_BLOCK_H_64", "_pa_mqa_logits_mxfp4_kernel", "_hc_head_reduce_store_kernel", "_rejection_kernel",
           "_prepare_dflash_inputs_kernel", "_silu_and_mul_mxfp8_kernel"]
    rows = kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in seq], spec), rules, default)
    got = [r["part"] for r in rows]
    assert got == ["glue", "dense projections", "router", "router", "shared expert", "shared expert", "shared expert",
                   "shared expert", "router", "all-reduce/communication", "routed experts", "routed experts",
                   "all-reduce/communication", "dense projections", "KV cache writes", "attention", "indexer+topk",
                   "norms+elementwise", "sampling+verification", "DSpark draft", "DSpark draft"]
    assert spec["step_type_scope"] == "dp" and "KV cache writes" in spec["rows"]


def test_vllm_dep8_parts_decode_and_prefill_layers():
    """parts-vllm-dep8.json on vLLM DEP8's decode and prefill target layers and its draft MoE (symbols as traced by r9-c-trace,
    image deepseek-v41-flash-8a13616): the amd_kernels fused EP MoE is its own row holding dispatch, experts and combine; the
    prefill MegaMoE is split into dispatch (prepare), routed experts (stage1/2) and combine (MoRI); the router GEMM is told apart
    from the shared expert's GEMMs by its neighbours."""
    spec = kc.read_parts(os.path.join(HERE, "parts-vllm-dep8.json"))
    rules, default, _ = kc.load_parts(spec)
    decode = ["_expand_idx_mapping_kernel", "_compute_swa_indices_and_lens_kernel", "_hash_ids_kernel",
              "_engram_lookup_kernel", "hc_prenorm_gemm_tilelang_kernel", "flydsl_mxpsh_64x64x256_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3",
              "rmsnorm_dual_mxfp8_q1280_kv512", "flydsl_mxpsh_192x128x128_F8_F8_B16_w0_x4_sk1_slrr_wb32x32",
              "rope_fp8_kv_insert_h64_d512_rot64_p32", "sparse_mla_decode_hg64_p2_mxfp8",
              "grouped_mxfp8_g8_n1024_k4096_t96x128x128_w1x2_nb4_sk1_bd2_xcd_q",
              "bmm_a8w8_mxscale_t96x128x128_w1x4_nb5_sk1_bd2_xcd_b1_s32_32x32", "mhc_seam_h5120_rt1_ks5_w8_post_mx",
              "router_gemm_bf16_h5120_e384_t48x48_s8_w1_c5_x81_ws", "router_sqrtsoftplus_top6_e384_s8_padding", "_remap_kernel",
              "moe_fused_ep8x49_a8w4_h5120_i2304_bm128_g1_tn256_kw1_pf2_r3_g2_tn256_pf3_r3_nd128_nw256_w8_fp8in",
              "flydsl_mxpsh_96x128x256_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3", "_silu_and_mul_mxfp8_kernel",
              "flydsl_mxpsh_96x128x128_F8_F8_B16_w2_x4_sk1_slrr_wb32x32_pf3",
              "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>",
              "compressor_insert_d512_idx128_rot64_cr2_r8_m64_e64", "indexer_mxfp4_block_scores_h32_d128_nn6_p64",
              "radix_topk_one_block_decode_mixed_k512_b1024_w64_v0_s0",
              "_hc_head_reduce_store_kernel", "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x464x64",
              "_gather_draft_sampled_kernel", "_rejection_kernel", "_prepare_dflash_inputs_kernel",
              "megamoe_prepare_compact_m64_dcu32_pcu8_pc1536_qcu64qcap256_fov_runtime_dyn_tss24652_v13",
              "ep_combine_intranode_0", "markov_chain_v129280_r256_s5_nrf6", "_zero_kv_blocks_kernel"]
    rows = kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in decode], spec), rules, default)
    assert [r["part"] for r in rows] == [
        "glue", "glue", "dense projections", "dense projections", "norms+elementwise", "dense projections",
        "norms+elementwise", "dense projections", "KV cache writes", "attention", "dense projections", "dense projections",
        "norms+elementwise", "router", "router", "router", "MoE fused (dispatch+experts+combine)", "shared expert",
        "shared expert", "shared expert", "norms+elementwise", "KV cache writes", "indexer+topk", "indexer+topk",
        "norms+elementwise", "sampling+verification", "sampling+verification", "sampling+verification", "DSpark draft",
        "DSpark draft", "DSpark draft", "DSpark draft", "glue"]
    prefill = ["_gather_replay_batch_kernel", "_hash_ids_kernel",
               "flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_3x4_row_wb32x32_k5120",
               "void vllm::deepseek_v4_fused_ops::fusedDeepseekV4FullCacheKernel<c10::BFloat16, true, true, false>",
               "_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1",
               "_Z42gemm_a8w8_mxscale_bpreshuffle_wave8_kernelI56opus_gemm_a8w8_mxscale",
               "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT192x256x64",
               "void vllm::moe::topkGatingSoftplusSqrt<6, 384, 4, 8, 64, false, int, int, float>", "_remap_kernel",
               "megamoe_prepare_compact_m128_dcu32_pcu32_pc1536_qcu192qcap256_fov_runtime_dyn_tss49356_v13",
               "megamoe_stage1_compact_t128x512x256_afp8ofp8_w8_gm1", "megamoe_stage2_compact_t64x256x256_sbm128_fp8",
               "ep_combine_intranode_0", "flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_1x8_row_wb32x32_k5120",
               "_silu_and_mul_mxfp8_kernel", "flydsl_bpreshuffle_mxfp8_8w_256x256x128_F8_F8_B16_4x4_row_wb32x32_k2304",
               "_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32", "_k_norm_rope_mxfp4_cache_kernel_HEAD_SIZE_128",
               "_hc_head_reduce_store_kernel"]
    rows = kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in prefill], spec), rules, default)
    assert [r["part"] for r in rows] == [
        "glue", "dense projections", "dense projections", "KV cache writes", "attention", "dense projections", "router",
        "router", "router", "expert dispatch", "routed experts", "routed experts", "expert combine", "shared expert",
        "shared expert", "shared expert", "indexer+topk", "KV cache writes", "norms+elementwise"]
    assert spec["holds"]["MoE fused (dispatch+experts+combine)"] == ["routed experts", "expert dispatch", "expert combine"]
    assert set(spec["holds"]) <= set(spec["rows"]) and spec["step_type_scope"] == "dp"
    assert re.search(spec["collective_kernel"], "moe_fused_ep8x49_a8w4") and re.search(spec["collective_kernel"], "ep_combine_intranode_0")



def test_vllm_dep8_ee51a202_parts_book_the_new_image_symbols():
    """parts-vllm-dep8-ee51a202.json on image fa6a0f2be0cd's symbols (as r1g-trace traced them at C=512), which
    parts-vllm-dep8.json books by position to norms+elementwise: the prefill MegaMoE in one launch
    (megamoe_large_stage1) is the fused MoE row and a collective; dynamic EPLB's expert map is router; clamp_silu_mul_mxfp8
    and the GEMMs beside it are the shared expert; the activation quantize and scale shuffle are dense projections; the
    two topk kernels are indexer+topk. parts-vllm-dep8.json itself is unchanged (its bookings of that trace stand)."""
    target = ["_gather_replay_batch_kernel", "_hash_ids_kernel", "_eplb_place_experts_kernel",
              "flydsl_mxpsh_96x128x256_F8_F8_B16_w0_x4_sk1_slrr_wb32x32_pf3", "clamp_silu_mul_mxfp8_i2304",
              "flydsl_mxpsh_96x128x128_F8_F8_B16_w2_x4_sk1_slrr_wb32x32_pf3", "per_1x32_mx_quant_fp8_n5120",
              "_shuffle_scale_rm_kernel", "_dsv4_topk_kernel", "_pack_topk_ragged_from_lens_kernel",
              "megamoe_large_stage1_t128x512x256_w8_gm1_dcu96_pw1ma1sw1aa1_tr1wpe2_bnt0_ws4_pc384_pmb8_sl",
              "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>",
              "_hc_head_reduce_store_kernel"]
    new = kc.read_parts(os.path.join(HERE, "parts-vllm-dep8-ee51a202.json"))
    old = kc.read_parts(os.path.join(HERE, "parts-vllm-dep8.json"))
    got = {}
    for name, spec in (("new", new), ("old", old)):
        rules, default, _ = kc.load_parts(spec)
        got[name] = [r["part"] for r in kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in target], spec),
                                                         rules, default)]
    assert got["new"] == ["glue", "dense projections", "router", "shared expert", "shared expert", "shared expert",
                          "dense projections", "dense projections", "indexer+topk", "indexer+topk",
                          "MoE fused (dispatch+experts+combine)", "norms+elementwise", "norms+elementwise"]
    assert got["old"][2:11] == ["norms+elementwise", "dense projections", "norms+elementwise", "dense projections"] + [
        "norms+elementwise"] * 5
    assert re.search(new["collective_kernel"], target[10]) and not re.search(old["collective_kernel"], target[10])
    assert {k: v for k, v in new.items() if k not in ("_doc", "parts", "collective_kernel")} == {
        k: v for k, v in old.items() if k not in ("_doc", "parts", "collective_kernel")}


# The prompt-row shared expert of image fa6a0f2be0cd (ee51a202 recipe) after the one-launch MegaMoE, as the reference's
# C=1024 traced start (r2-trace-vllm-c1024-a1-ts, rank 2693718) launches it: gate_up (K=5,120; one launch, or a head
# launch and a _t2x2 / _t2x4 tail), the activation, the scale shuffle and down (K=2,304; one or two launches), with no
# activation quantize between them; then a dense K=5,120 projection (one or two launches) before add_rmsnorm_quant.
VLLM_EE51A202_PROMPT_SHARED = {
    "one launch each": ["flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_w32", "_silu_and_mul_mxfp8_kernel",
                        "_shuffle_scale_rm_kernel", "flydsl_mxfp8_4wave_v5_k2304_xcd1_nt_w32"],
    "two launches each": ["flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_w32", "flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_t2x2_w32",
                          "_silu_and_mul_mxfp8_kernel", "_shuffle_scale_rm_kernel",
                          "flydsl_mxfp8_4wave_v5_k2304_xcd0_nt_w32", "flydsl_mxfp8_4wave_v5_k2304_xcd0_nt_t2x2_w32"],
}
VLLM_EE51A202_PROMPT_DENSE_K5120 = {
    "one launch": ["_shuffle_scale_rm_kernel", "flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_w32",
                   "_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb"],
    "two launches": ["_shuffle_scale_rm_kernel", "flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_w32",
                     "flydsl_mxfp8_4wave_v5_k5120_xcd1_nt_t2x4_w32",
                     "_ZN5aiter24add_rmsnorm_quant_kernelIDF16bDF16bLi256ELi24ELb0ELb0ELb1ELi1ELb0EEEvPT0_PT_PfS4_S4_S4_dbiiiiiiibb"],
}


@pytest.mark.parametrize("shared", sorted(VLLM_EE51A202_PROMPT_SHARED))
@pytest.mark.parametrize("dense", sorted(VLLM_EE51A202_PROMPT_DENSE_K5120))
def test_vllm_dep8_ee51a202_parts_book_the_prompt_row_shared_expert(shared, dense):
    """parts-vllm-dep8-ee51a202.json books the prompt-row shared expert's GEMMs (every flydsl_mxfp8_4wave_v5_k2304
    launch: down; the K=5,120 launch right before the activation and, when gate_up is split in two, the head launch
    before that tail) to the shared expert, as its doc says, where the rules by neighbour alone booked the split
    gate_up's head and every down (the scale shuffle sits between the activation and down) to dense projections; the
    scale shuffles, the activation quantize and a dense K=5,120 projection (one launch or split) stay dense
    projections."""
    layer = VLLM_EE51A202_PROMPT_SHARED[shared]
    dense_k5120 = VLLM_EE51A202_PROMPT_DENSE_K5120[dense]
    names = (["_prepare_prefill_inputs_kernel", "_hash_ids_kernel", "per_1x32_mx_quant_fp8_n5120",
              "megamoe_large_stage1_t128x512x256_w8_gm1_dcu96_pw1ma1sw1aa1_tr1wpe2_bnt0_ws4_pc384_pmb8_sl10p0_s2bm64bn512"
              "nw8c3_09dae966eb_combu4", "_shuffle_scale_rm_kernel"] + layer
             + ["void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>"]
             + dense_k5120 + ["_hc_head_reduce_store_kernel"])
    spec = kc.read_parts(os.path.join(HERE, "parts-vllm-dep8-ee51a202.json"))
    rules, default, _ = kc.load_parts(spec)
    parts = [r["part"] for r in kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in names], spec), rules,
                                                default)]
    want_layer = ["dense projections" if n == "_shuffle_scale_rm_kernel" else "shared expert" for n in layer]
    assert parts == (["glue", "dense projections", "dense projections", "MoE fused (dispatch+experts+combine)",
                      "dense projections"] + want_layer + ["norms+elementwise"]
                     + ["dense projections"] * (len(dense_k5120) - 1) + ["norms+elementwise", "norms+elementwise"])
    # the rules the map had before (by neighbour only) booked these GEMMs to dense projections
    old = dict(spec, parts=[r for r in spec["parts"] if r.get("kernel") not in (
        "^flydsl_mxfp8_4wave_v5_k2304", "^flydsl_mxfp8_4wave_v5_k5120")])
    rules, default, _ = kc.load_parts(old)
    before = [r["part"] for r in kc.assign_parts(kc.classify_by_parts([dict(kernel=k) for k in names], old), rules,
                                                 default)][5:5 + len(layer)]
    assert [n for n, p in zip(layer, before) if p == "dense projections" and n != "_shuffle_scale_rm_kernel"] == [
        n for i, n in enumerate(layer) if "k2304" in n or (i == 0 and shared == "two launches each")]


# One target layer of a TokenSpeed DP8EP8 Mix round (8ff75853, gfx950) without its indexer kernels
TS_DP8EP8_LAYER = [
    "gluon_mhc_apply_pre_gfx950", "gluon_mm_mxfp8_gfx950", "_rmsnorm_fp8_group32_ue8m0", "gluon_mm_mxfp8_gfx950",
    "_rope_inplace_kernel", "_swa_rope_insert", "gluon_dsv4_prefill_sparse_k32_gfx950", "_decode_window_kernel",
    "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x320x64", "gluon_quantize_fp8_group32_ue8m0_gfx950",
    "gluon_mm_mxfp8_gfx950", "gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "gluon_mhc_mixes_project_gfx950",
    "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT192x96x64", "Cijk_SS_BiasS_HAS_ScaleAlphaVec_PostGSU4_VW4",
    "_sqrt_softplus_topk_kernel", "MegaMoEQuantizeMxFp4Kernel", "__amd_rocclr_copyBuffer", "MegaMoEStage1",
    "MegaMoEStage2", "MegaMoECombine", "gluon_quantize_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
    "_silu_and_mul_fp8_group32_ue8m0", "gluon_mm_mxfp8_gfx950",
    "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>",
]


# DP8EP8 decode. Keep the type and operation tokens that distinguish the two scans, adds and copies.
FUSED_TARGET = "moe_fused_ep8x48_a8w4_h5120_i2304_bm128_g1_tn256_kw1_pf2_r3_g2_tn256_pf3_r3_nd128_nw256_w8_fp8in"
FUSED_DRAFT = "moe_fused_ep8x16_top3_a8w4_h5120_i2304_bm64_g1_tn256_kw1_pf2_r4_g2_tn256_pf3_r6_nd128_nw256_w8_fp8in"
FUSED_INSERT = "rope_fp8_kv_insert_h64_d512_rot64_p64"
FUSED_MLA = "sparse_mla_decode_hg64_p2_mxfp8"
SLOT_LIST = [
    "arange_cuda_out(", "CompareFunctor<long>", "compare_scalar_kernel<int>", "BitwiseAndFunctor<bool>",
    "direct_copy_kernel_cuda(", "sum_functor<int, int, int>", "scan_config_selector<int>", "FillFunctor<int>",
    "__amd_rocclr_copyBuffer", "converting_copy_kernel_cuda<bool, long>", "init_lookback_scan_state_kernel<",
    "scan_config_selector<long>", "CUDAFunctorOnSelf_add<long>", "arange_cuda_out(",
    "elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::CUDAFunctor_add<long>",
    "vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<long>", "where_kernel_impl(",
    "_cuda_scatter_gather_internal_kernel<true, at::native::OpaqueType<4>, long>::operator()<at::native::TensorAssign>",
]


@pytest.fixture
def dp8ep8():
    return kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))


def _write_dp8ep8(path, names, delay_ns=0):
    """One closed step on two agents with a common end for each pair of launches."""
    _write_rocprof(path, [(i * 200_000 + delay, i * 200_000 + 100_000, n, agent)
                          for agent, delay in (("Agent 1", 0), ("Agent 2", delay_ns))
                          for i, n in enumerate(names + names[:1])])


@pytest.mark.parametrize("seam", ["gluon_mhc_post_gfx950", "gluon_mega_mhc_gfx950",
                                  "gluon_mhc_shifted_post_pre_norm_gfx950", "mhc_seam_h5120_rt1_ks5_w8_post_mx"])
def test_ts_dp8ep8_fused_layers(dp8ep8, seam):
    tail = ["grouped_mxfp8_g8_n1024_k4096_t96x128x128_w1x2_nb3_sk1_bd2_xcd2_q", seam,
            "router_gemm_bf16_h5120_e384_t48x48_s8_w1_c5_x81_ws", "router_sqrtsoftplus_top6_e384_s8_padding",
            "_dispatch_topk_ids_hashed_kernel", "_record_expert_load_kernel", FUSED_TARGET, "gluon_mm_mxfp8_gfx950",
            "_silu_and_mul_fp8_group32_ue8m0", "CUDAFunctor_add<c10::BFloat16>"]
    names = (["fused_decode_input_prep_kernel", "_decode_window_kernel", "_mhc_init_kernel", FUSED_INSERT]
             + SLOT_LIST + [FUSED_MLA] + tail + [seam, FUSED_INSERT] + SLOT_LIST * 2 + [FUSED_MLA + "_x"] + tail
             + [seam, "_swa_rope_insert", "gluon_dsv41_selected_attention_waves_gfx950"] + tail
             + ["mhc_post_collapse_rmsnorm_h5120_post", "_verify_chain_target_sampled_kernel",
                "_apply_stop_conditions_kernel", "_dspark_anchors_kernel", "_reference_rmsnorm_kernel",
                "_decode_window_kernel", "_dispatch_topk_ids_hashed_kernel", "_record_expert_load_kernel",
                FUSED_DRAFT, "_block_step_kernel"])
    rows = _parts(_rows(names), dp8ep8)[0]
    p = [r["part"] for r in rows]
    assert [r["layer"] for r in rows if r["kernel"] == FUSED_TARGET] == [0, 1, 2]
    assert p[1] == "attention" and p[3] == "KV cache writes"
    assert p[4:22] == ["attention window list"] * 18
    i = names.index(FUSED_MLA + "_x")
    assert p[i - 36:i] == ["attention extra list"] * 18 + ["attention window list"] * 18
    for j in (22, i, names.index("gluon_dsv41_selected_attention_waves_gfx950")):
        assert p[j:j + 3] == ["attention", "dense projections", "norms+elementwise"]
        assert p[j + 3:j + 10] == ["router"] * 4 + ["routed experts", "shared expert", "shared expert"]
    assert p[-10:] == ["norms+elementwise", "sampling+verification", "sampling+verification"] + ["DSpark draft"] * 7
    assert all(r["layer"] == -1 for r in rows[-10:])


@pytest.mark.parametrize("seq", [SLOT_LIST[1:], SLOT_LIST * 2, SLOT_LIST[:8] + ["other"] + SLOT_LIST[9:],
                                 SLOT_LIST[:14] + SLOT_LIST[14:16][::-1] + SLOT_LIST[16:]])
def test_ts_dp8ep8_fused_list_needs_complete_sequence(dp8ep8, seq):
    names = (["_mhc_init_kernel", FUSED_INSERT] + seq + [FUSED_MLA, FUSED_INSERT] + SLOT_LIST + [FUSED_MLA + "_x",
             FUSED_TARGET, "_apply_stop_conditions_kernel", FUSED_DRAFT] + SLOT_LIST)
    rows = _parts(_rows(names), dp8ep8)[0]
    assert not any(r["part"].endswith(" list") for r in rows)
    assert all(r["part"] == "other" for r in rows[2:2 + len(seq)])
    assert all(r["part"] == "DSpark draft" for r in rows[-18:])


def test_ts_dp8ep8_fused_list_requires_one_queue_and_identical_passes(dp8ep8):
    names = ["_mhc_init_kernel", FUSED_INSERT] + SLOT_LIST * 2 + [FUSED_MLA + "_x", FUSED_TARGET]
    for key, value in (("queue", "2"), ("kernel", "other_arange_cuda_out(")):
        rows = _rows(names)
        rows[2][key] = value
        got = _parts(rows, dp8ep8)[0]
        assert {r["part"] for r in got[2:-2]} == {"other"}


def test_ts_dp8ep8_fused_interleaved_selection_table(dp8ep8):
    names = (["_mhc_init_kernel", FUSED_INSERT] + SLOT_LIST[:4] + ["_selection_table_active_kernel"]
             + SLOT_LIST[4:6] + ["direct_copy_kernel_cuda("] + SLOT_LIST[6:] + [FUSED_MLA, FUSED_TARGET])
    for lane in ("4", "", "2"):
        rows = _rows(names)
        for i, row in enumerate(rows):
            row["queue"] = lane if i in (6, 9) else "2"
        got = _parts(rows, dp8ep8)[0]
        assert got[6]["part"] == got[9]["part"] == "other"
        assert [r["kernel"] for r in got if r["part"] == "attention window list"] == (SLOT_LIST if lane == "4" else [])


def test_ts_dp8ep8_fused_model_and_collectives(dp8ep8, tmp_path):
    coll = re.compile(dp8ep8["collective_kernel"])
    assert coll.search(FUSED_TARGET) and coll.search(FUSED_DRAFT)
    assert not any(coll.search(n) for n in ("op_" + FUSED_TARGET, FUSED_TARGET.replace("x48", "x480"),
                                           FUSED_DRAFT.replace("top3", "top6"), "moe_fused_ep8x49"))
    names = ["fused_decode_input_prep_kernel", "_mhc_init_kernel", "gluon_dsv41_selected_attention_waves_gfx950",
             FUSED_TARGET, "_apply_stop_conditions_kernel", "_dspark_anchors_kernel", FUSED_DRAFT]
    bad = names.copy()
    bad[3], bad[-1] = bad[-1], bad[3]
    rows = _parts(_rows(bad), dp8ep8)[0]
    assert rows[3]["part"] == rows[-1]["part"] == "other"
    path = tmp_path / "1_kernel_trace.csv"
    _write_dp8ep8(path, names, delay_ns=10_000)
    res = kc.trace_windows([str(path)], dp8ep8, min_steps=1, step_records={"decode-only"})
    a, b = res["step_records"]
    assert a["parts"][kc.PEER_WAIT] == pytest.approx(.02)
    for rec in (a, b):
        assert sum(rec["parts"].values()) == pytest.approx(rec["kernel_ms"])
        assert sum(rec["parts_share"].values()) == pytest.approx(rec["busy_ms"])
    skew = kc.collective_skew([str(path)], dp8ep8, min_steps=1)
    assert {(x["collective"], x["layer"]) for x in skew["launches"]} == {("target", 0), ("draft", -1)}
    assert skew["chains"] == []
    legacy = dict(dp8ep8)
    legacy.pop("fused_ep8_layouts", None)
    assert kc.collective_skew([str(path)], legacy, min_steps=1) == skew
    assert kc.trace_windows([str(path)], legacy, min_steps=1, step_records={"decode-only"}) == res
    custom = dict(legacy, collective_kernel="^moe_fused_ep8x16_")
    selected = kc.trace_windows([str(path)], custom, min_steps=1, step_records={"decode-only"})
    assert selected["step_records"][0]["parts"][kc.PEER_WAIT] == pytest.approx(.01)
    only = kc.collective_skew([str(path)], dp8ep8, ("mine=^moe_fused_ep8x16_",), min_steps=1)
    assert [(x["collective"], x["layer"]) for x in only["launches"]] == [("mine", -1)]


def _petit_decode(seam):
    names = ["fused_decode_input_prep_kernel", "_mhc_init_kernel"]
    for draft, count in ((False, 40), (True, 3)):
        if draft:
            names += ["_verify_chain_target_sampled_kernel", "_apply_stop_conditions_kernel", "_dspark_block_kernel"]
        for i in range(count):
            if i:
                names.append("gluon_mhc_post_gfx950" if i == 1 and not draft else seam)
            names += (["_rmsnorm_fp8_group32_ue8m0", "gluon_dsv41_dense_prefill_sparse_k32_gfx950"] if draft else
                      ["_rmsnorm_fp8_group32_swa_insert", "gluon_dsv41_selected_attention_waves_gfx950"])
            names += [seam, "_sqrt_softplus_topk_kernel"]
            # The shared expert runs on a different queue.
            pair = ["MegaMoEStage12", "_silu_and_mul_fp8_group32_ue8m0"]
            names += (pair if i % 2 else pair[::-1]) + ["MegaMoECombine"]
        names.append("gluon_mhc_post_gfx950")
    return names + ["_block_step_kernel"]


@pytest.mark.parametrize("seam", ["gluon_mega_mhc_gfx950", "gluon_mhc_shifted_post_pre_norm_gfx950"])
def test_ts_dp8ep8_petit_ordinals(dp8ep8, seam):
    names = _petit_decode(seam)
    rows = _parts(_rows(names), dp8ep8)[0]
    for prefix in ("_rmsnorm_fp8", "gluon_dsv41_", "_silu_and_mul", "MegaMoEStage12", "MegaMoECombine"):
        anchors = [r for r in rows if r["kernel"].startswith(prefix)]
        assert [r["layer"] for r in anchors] == list(range(40)) + [-1] * 3
        assert [r.get("draft_layer") for r in anchors] == [None] * 40 + [0, 1, 2]
        assert all(r["part"] == "DSpark draft" for r in anchors[-3:])
    assert [r["layer"] for r in rows if r["kernel"] == seam][:4] == [0, 1, 2, 2]
    assert all(r["layer"] == -1 for r in rows[names.index("_verify_chain_target_sampled_kernel") - 1:])
    assert all("draft_layer" not in r for r in rows[-2:])
    legacy = dict(dp8ep8)
    legacy.pop("petit_layers", None)
    assert _parts(_rows(names), legacy)[0] == rows
    old = _parts(_rows(names), dict(dp8ep8, petit_decode=False))[0]
    for r, o in zip(rows, old, strict=True):
        assert {k: v for k, v in r.items() if k not in ("layer", "draft_layer")} == {
            k: v for k, v in o.items() if k != "layer"}


@pytest.mark.parametrize("fault", ["missing", "reordered", "duplicate", "unknown", "stop", "partial", "head", "two_stops"])
def test_ts_dp8ep8_petit_ordinals_ambiguous(dp8ep8, fault):
    names = _petit_decode("gluon_mega_mhc_gfx950")
    i = names.index("gluon_dsv41_selected_attention_waves_gfx950")
    if fault == "missing":
        names.remove("_silu_and_mul_fp8_group32_ue8m0")
    elif fault == "reordered":
        names[i - 1], names[i] = names[i], names[i - 1]
    elif fault == "duplicate":
        names.insert(i, names[i])
    elif fault == "unknown":
        names[i + 1] = "unknown_seam"
    elif fault == "stop":
        names.remove("_apply_stop_conditions_kernel")
    elif fault == "head":
        names.insert(names.index("_dspark_block_kernel"), "MegaMoECombine")
    elif fault == "two_stops":
        names.insert(names.index("_dspark_block_kernel"), "_apply_stop_conditions_kernel")
    else:
        names = names[:-4]
    rows = _parts(_rows(names), dp8ep8)[0]
    assert all(r["layer"] == -1 and "draft_layer" not in r for r in rows)
    assert all(r["layer_ambiguous"] for r in rows if r["kernel"].startswith("MegaMoE"))


def test_ts_dp8ep8_petit_ordinals_skew(dp8ep8, tmp_path):
    names = _petit_decode("gluon_mega_mhc_gfx950")
    path = tmp_path / "1_kernel_trace.csv"
    for complete in (True, False):
        if not complete:
            names.remove("_verify_chain_target_sampled_kernel")
        _write_dp8ep8(path, names)
        for selectors in (None, ("combine=^MegaMoECombine$",)):
            skew = kc.collective_skew([str(path)], dp8ep8, selectors, min_steps=1)
            name = "combine" if selectors else "MegaMoECombine"
            launches = [r for r in skew["launches"] if r["collective"] == name]
            if complete:
                assert [r["layer"] for r in launches] == list(range(40)) + [-1] * 3
                assert [r["launch"] for r in launches[-3:]] == [40, 41, 42]
            else:
                assert not launches


def test_ts_dp8ep8_model_inputs(dp8ep8, tmp_path):
    assert dp8ep8["petit_layers"] == {"target": 40, "draft": 3}
    assert dp8ep8["fused_ep8_layouts"] == {"target": "48", "draft": "16_top3"}
    for counts in ({"target": 39, "draft": 3}, {"target": 40, "draft": 4}):
        names = _petit_decode("gluon_mega_mhc_gfx950")
        rows = _parts(_rows(names), dict(dp8ep8, petit_layers=counts))[0]
        assert all(r["layer_ambiguous"] for r in rows[1:])

    names = ["fused_decode_input_prep_kernel", "_mhc_init_kernel", "gluon_dsv41_selected_attention_waves_gfx950",
             FUSED_DRAFT, "_apply_stop_conditions_kernel", FUSED_TARGET]
    swapped = dict(dp8ep8, fused_ep8_layouts={"draft": "48", "target": "16_top3"})
    path = tmp_path / "1_kernel_trace.csv"
    _write_dp8ep8(path, names)
    rows = _parts(_rows(names), swapped)[0]
    assert (rows[3]["part"], rows[-1]["part"]) == ("routed experts", "DSpark draft")
    skew = kc.collective_skew([str(path)], swapped, min_steps=1)
    assert {(x["collective"], x["layer"]) for x in skew["launches"]} == {("target", 0), ("draft", -1)}
    with pytest.raises(ValueError, match="distinct"):
        kc.classify_by_parts(_rows(names), dict(dp8ep8, fused_ep8_layouts={"target": "48", "draft": "48"}))


def test_ts_dp8ep8_legacy_inputs_follow_the_shipped_map(dp8ep8, monkeypatch):
    names = ["fused_decode_input_prep_kernel", "_mhc_init_kernel", "gluon_dsv41_selected_attention_waves_gfx950",
             FUSED_DRAFT, "_apply_stop_conditions_kernel", FUSED_TARGET]
    legacy = {k: v for k, v in dp8ep8.items() if k not in ("petit_layers", "fused_ep8_layouts")}
    monkeypatch.setattr(kc, "_dp8ep8_parts", lambda: {
        "fused_ep8_layouts": {"target": "16_top3", "draft": "48"}, "petit_layers": {"target": 39, "draft": 3}})
    for rows in (kc.classify(_rows(names), fused_ep8=True), kc.classify_by_parts(_rows(names), legacy)):
        assert (rows[3]["component"], rows[-1]["component"]) == ("routed MoE", "DSpark draft (+tail)")
    petit = _petit_decode("gluon_mega_mhc_gfx950")
    assert all(r["layer_ambiguous"] for r in kc.classify_by_parts(_rows(petit), legacy)[1:])
    assert kc.classify_by_parts(_rows(names), dp8ep8)[3]["component"] == "unresolved"
    assert kc.classify_by_parts(_rows(petit), dp8ep8)[1]["layer"] == 0


def test_ts_dp8ep8_requires_complete_model_pairs(dp8ep8, monkeypatch):
    fused = ["fused_decode_input_prep_kernel", "_mhc_init_kernel", FUSED_TARGET]
    petit = _petit_decode("gluon_mega_mhc_gfx950")
    for key, names, invalid in (("fused_ep8_layouts", fused, ("", 48)),
                                ("petit_layers", petit, (0, -1, True, "40"))):
        pair = dp8ep8[key]
        for bad in (None, {}, {"target": pair["target"]}, {"draft": pair["draft"]}, dict(pair, extra=1),
                    *(dict(pair, target=v) for v in invalid)):
            with pytest.raises(ValueError):
                kc.classify_by_parts(_rows(names), dict(dp8ep8, **{key: bad}))

    monkeypatch.setattr(kc, "_dp8ep8_parts", lambda: pytest.fail("unexpected DP8EP8 lookup"))
    disabled = dict(dp8ep8, fused_ep8=False, petit_decode=False)
    del disabled["petit_layers"], disabled["fused_ep8_layouts"]
    for names in (fused, petit):
        assert kc.classify_by_parts(_rows(names), disabled) == kc.classify_by_parts(_rows(names), dict(
            disabled, petit_layers={}, fused_ep8_layouts={}))
    assert kc.classify(_rows(fused)) == kc.classify_by_parts(_rows(fused), {})


def test_ts_dp8ep8_parts_mix_round():
    """parts-ts-dp8ep8.json (hybrid): a TokenSpeed DP8EP8 Mix round (one eager forward of prompt and decode rows, symbols as
    traced by r9-c-trace at 8ff75853) opens at compute_position_kernel (its _prep_tape_kernel merges into it), its target
    layers are read by the layer state machine with Petit's three launches; a layer that attends only through the prefill
    sparse attention stays a layer (not the head); the extend's router GEMM, Engram and window kernels get their parts by
    symbol; the draft's Petit MoE stays in the draft."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    layer = TS_DP8EP8_LAYER
    names = (["compute_position_kernel", "_prep_tape_kernel", "_vocab_shard_embedding_kernel", "_mhc_init_kernel"] + layer
             + ["gluon_mhc_post_gfx950", "_host_mxfp8_row_gather_kernel", "gluon_mm_mxfp8_gfx950", "_normalized_dot_gate_kernel"]
             + layer + ["gluon_mhc_post_gfx950", "_reference_rmsnorm_kernel", "Cijk_Alik_Bljk_BBS_lm_head", "gluon_argmax_gfx950",
                        "_apply_stop_conditions_kernel", "_dspark_anchors_kernel", "MegaMoEStage1", "gluon_dsv4_prefill_gfx950"])
    rows = kc.assign_parts(kc.classify_by_parts(_rows(names), spec), rules, default)
    parts = [r["part"] for r in rows]
    assert parts[:4] == ["glue", "glue", "glue", "norms+elementwise"]
    n = len(layer)
    for first in (4, 4 + n + 4):
        got = parts[first:first + n]
        assert got[6:8] == ["attention", "attention"]  # prefill sparse attention and the SWA window
        assert got[5] == "KV cache writes"
        assert got[14:17] == ["router", "router", "router"]
        assert got[17:22] == ["expert dispatch"] * 3 + ["routed experts", "expert combine"]
        assert got[22:26] == ["shared expert"] * 4
        assert "sampling+verification" not in got
    assert parts[4 + n + 1:4 + n + 4] == ["dense projections"] * 3  # Engram
    assert parts[-8:] == ["norms+elementwise", "norms+elementwise", "sampling+verification", "sampling+verification",
                          "sampling+verification", "DSpark draft", "DSpark draft", "DSpark draft"]
    assert "other" not in parts
    assert re.search(spec["collective_kernel"], "MegaMoEStage1") and re.search(spec["collective_kernel"], "MegaMoECombine")
    assert spec["anchor_merge_us"] == 1000 and "KV cache writes" in spec["rows"]


def test_ts_dp8ep8_parts_indexer_kernels():
    """parts-ts-dp8ep8.json: TokenSpeed's DeepSeek V4.1 indexer kernels (gluon_dsv41_index_*: the query tile, top-k
    select, block select) between the q projection and the SWA insert are indexer+topk, not norms+elementwise (the
    layer state machine's q-projection phase), and the layer's other kernels keep their parts."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    index = ["gluon_dsv41_index_qtile_gfx950", "gluon_dsv41_index_topk_select_gfx950",
             "gluon_dsv41_index_block_select_gfx950"]
    at = TS_DP8EP8_LAYER.index("_swa_rope_insert")
    head = ["compute_position_kernel", "_prep_tape_kernel", "_vocab_shard_embedding_kernel", "_mhc_init_kernel"]

    def parts(layer):
        return [r["part"] for r in kc.assign_parts(kc.classify_by_parts(_rows(head + layer), spec), rules, default)]

    plain = parts(TS_DP8EP8_LAYER)
    with_index = parts(TS_DP8EP8_LAYER[:at] + index + TS_DP8EP8_LAYER[at:])
    n = len(head) + at
    assert with_index[n:n + 3] == ["indexer+topk"] * 3
    assert with_index[:n] + with_index[n + 3:] == plain


# One target layer of a TokenSpeed DP8EP8 Mix round with upstream main 0eb81a54's names and its picks' (TS_DP8EP8_LAYER's
# order; the indexer kernels before the SWA insert, as test_ts_dp8ep8_parts_indexer_kernels places them): #4375's Gluon
# Q-norm quantize, in-place RoPE and SwiGLU quantize, main's indexer kernels, and the prefill attention as named after
# upstream #4211 (PREFILL_MAIN, one per layer); PREDECESSOR names each one's kernel in TS_DP8EP8_LAYER's build (None: a
# kernel that build had no launch for, which takes the indexer chain's part)
PREFILL_MAIN = ("gluon_dsv41_dense_prefill_sparse_k32_gfx950", "gluon_dsv41_dense_prefill_sparse_k64_gfx950",
                "gluon_dsv41_dense_prefill_gfx950", "_dsv41_dense_prefill_kernel")


def ts_dp8ep8_main_layer(prefill):
    return [
        "gluon_mhc_apply_pre_gfx950", "gluon_mm_mxfp8_gfx950", "gluon_rmsnorm_fp8_group32_ue8m0_gfx950",
        "gluon_mm_mxfp8_gfx950", "gluon_dsv41_rope_inplace_gfx950", "_rotate_index_query_heads",
        "_index_k_layernorm_rope_fp8_scatter_kernel", "_gather_index_k_workspace_kernel", "gluon_dsv41_index_qtile_gfx950",
        "gluon_dsv41_index_topk_select_gfx950", "_swa_rope_insert", prefill, "_decode_window_kernel",
        "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x320x64", "gluon_quantize_fp8_group32_ue8m0_gfx950",
        "gluon_mm_mxfp8_gfx950", "gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "gluon_mhc_mixes_project_gfx950",
        "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT192x96x64", "Cijk_SS_BiasS_HAS_ScaleAlphaVec_PostGSU4_VW4",
        "_sqrt_softplus_topk_kernel", "MegaMoEQuantizeMxFp4Kernel", "__amd_rocclr_copyBuffer", "MegaMoEStage1",
        "MegaMoEStage2", "MegaMoECombine", "gluon_quantize_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
        "gluon_silu_and_mul_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
        "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>, x>"]


PREDECESSOR = {"gluon_rmsnorm_fp8_group32_ue8m0_gfx950": "_rmsnorm_fp8_group32_ue8m0",
               "gluon_dsv41_rope_inplace_gfx950": "_rope_inplace_kernel",
               "gluon_silu_and_mul_fp8_group32_ue8m0_gfx950": "_silu_and_mul_fp8_group32_ue8m0",
               "_iris_mxfp8_row_gather_kernel": "_host_mxfp8_row_gather_kernel",
               "_rotate_index_query_heads": None, "_index_k_layernorm_rope_fp8_scatter_kernel": None,
               "_gather_index_k_workspace_kernel": None,
               **{name: "gluon_dsv4_prefill_sparse_k32_gfx950" for name in PREFILL_MAIN}}
ENGRAM_IRIS = ["gluon_mhc_post_gfx950", "_iris_mxfp8_row_gather_kernel", "gluon_mm_mxfp8_gfx950",
               "_normalized_dot_gate_kernel"]


def test_ts_dp8ep8_parts_main_names():
    """parts-ts-dp8ep8.json on a Mix round of four layers with main's and the picks' names (ts_dp8ep8_main_layer, one
    prefill attention of PREFILL_MAIN a layer, #4375's Iris Engram gather between layers 0 and 1): one sparse-MLA row per
    layer (the prefill attention; no layer folded into the head), no kernel in "other", and every renamed or new kernel in
    the part its predecessor had: the prefill attention attention, the Q-norm quantize norms+elementwise, the RoPE right
    after wq_b attention (the attention query's RoPE, ROPE_SITE_RULE), main's indexer kernels indexer+topk, the SwiGLU
    quantize the shared expert, the Iris gather dense projections."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    head = ["compute_position_kernel", "_prep_tape_kernel", "_vocab_shard_embedding_kernel", "_mhc_init_kernel"]
    tail = ["gluon_mhc_post_gfx950", "_reference_rmsnorm_kernel", "Cijk_Alik_Bljk_BBS_lm_head", "gluon_argmax_gfx950",
            "_apply_stop_conditions_kernel", "_dspark_anchors_kernel", "MegaMoEStage1", "gluon_dsv41_dense_prefill_gfx950"]
    layers = [ts_dp8ep8_main_layer(p) for p in PREFILL_MAIN]
    names = head + layers[0] + ENGRAM_IRIS + layers[1] + ["gluon_mhc_post_gfx950"] + layers[2] + ["gluon_mhc_post_gfx950"] \
        + layers[3] + tail
    rows = kc.assign_parts(kc.classify_by_parts(_rows(names), spec), rules, default)
    parts = [r["part"] for r in rows]
    assert "other" not in parts
    assert sorted({r["layer"] for r in rows if r["layer"] >= 0}) == [0, 1, 2, 3]
    for i, prefill in enumerate(PREFILL_MAIN):
        mla = [r["kernel"] for r in rows if r["layer"] == i and r["component"] == "sparse MLA"]
        assert mla == [prefill], (i, mla)
    part = {}
    for r in rows:
        if r["kernel"] in PREDECESSOR and r["component"] != "DSpark draft (+tail)":
            part.setdefault(r["kernel"], set()).add(r["part"])
    assert part == {**{p: {"attention"} for p in PREFILL_MAIN},
                    "gluon_rmsnorm_fp8_group32_ue8m0_gfx950": {"norms+elementwise"},
                    "gluon_dsv41_rope_inplace_gfx950": {"attention"}, "_rotate_index_query_heads": {"indexer+topk"},
                    "_index_k_layernorm_rope_fp8_scatter_kernel": {"indexer+topk"},
                    "_gather_index_k_workspace_kernel": {"indexer+topk"},
                    "gluon_silu_and_mul_fp8_group32_ue8m0_gfx950": {"shared expert"},
                    "_iris_mxfp8_row_gather_kernel": {"dense projections"}}
    # the same round with each kernel's predecessor (main's new indexer kernels left out) has the same parts
    old = [PREDECESSOR.get(n, n) for n in names]
    keep = [i for i, n in enumerate(old) if n is not None]
    old_parts = [r["part"] for r in kc.assign_parts(kc.classify_by_parts(_rows([old[i] for i in keep]), spec), rules,
                                                    default)]
    assert old_parts == [parts[i] for i in keep]
    assert parts[-2:] == ["DSpark draft", "DSpark draft"]


# The decode selected attention's launches as rocprofv3 records them (TokenSpeed gfx950,
# ops/gfx950/attention/dsv41/selected.py and selected_waves.py): the one-pass kernel keeps the four-pass kernel's
# name, the opt-in eight-wave kernel (TOKENSPEED_DSV41_SELECTED_WAVES=1) launches its own, and either is followed by
# the split reduce when the launcher splits the KV width
SELECTED_DEFAULT = ["gluon_dsv41_selected_attention_gfx950", "gluon_dsv41_selected_attention_reduce_gfx950"]
SELECTED_WAVES = ["gluon_dsv41_selected_attention_waves_gfx950", "gluon_dsv41_selected_attention_reduce_gfx950"]


def test_ts_dp8ep8_parts_selected_attention_by_name():
    """parts-ts-dp8ep8.json on a decode-only round (fused_decode_input_prep_kernel) of two layers whose attention is the
    decode selected attention, default (one pass) or eight-wave, split or not: the layer state machine names every
    selected-attention launch sparse MLA by its symbol (RX["mla"]), not by its position in the layer, so the part is
    attention; no other rule (the communication rule's all_?reduce, the collective kernels) takes the reduce, and
    the layer's other kernels keep the parts they have with the default kernel."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    head = ["fused_decode_input_prep_kernel", "_prep_tape_kernel", "_mhc_init_kernel"]
    names = sorted(set(SELECTED_DEFAULT + SELECTED_WAVES))
    for name in names:
        assert kc.RX["mla"].search(name), name
        assert not re.search(spec["collective_kernel"], name), name

    def layer(attention):
        base = ts_dp8ep8_main_layer("PREFILL")
        at = base.index("PREFILL")
        return base[:at] + attention + base[at + 2:]  # in place of the prefill attention and the SWA window

    def parts(attention):
        names = (head + layer(attention) + ["gluon_mhc_post_gfx950"] + layer(attention)
                 + ["_apply_stop_conditions_kernel"])
        return kc.assign_parts(kc.classify_by_parts(_rows(names), spec), rules, default)

    reference = [(r["component"], r["part"]) for r in parts(SELECTED_DEFAULT)]
    for attention in (SELECTED_DEFAULT, SELECTED_DEFAULT[:1], SELECTED_WAVES, SELECTED_WAVES[:1]):
        rows = parts(attention)
        mla = [r for r in rows if r["kernel"] in names]
        assert len(mla) == 2 * len(attention), attention
        assert {(r["component"], r["part"]) for r in mla} == {("sparse MLA", "attention")}, attention
        assert sorted({r["layer"] for r in mla}) == [0, 1]
        others = [(r["component"], r["part"]) for r in rows if r["kernel"] not in names]
        assert others == [x for x, r in zip(reference, parts(SELECTED_DEFAULT)) if r["kernel"] not in names], attention
        assert "other" not in [r["part"] for r in rows]


# One decode-only round of r2-trace2's traced start (TokenSpeed d7f09666 with --init-expert-location, DP8EP8 Gluon Petit,
# AgentX C=1024; its kept rocprofv3 trace 269772_kernel_trace.csv.gz, SHA-256
# 9e5f393036b3a1f82ae26b7f9184765c6c66e31c03953361846b2b7dacabdbf6), cut to its samples: the round's preparation (with
# the prep's clamp), _mhc_init_kernel and target layer 0 through its MoE (router GEMM, top-k, the placement map's clamp,
# int-to-long copy and gather, the shared expert's launches interleaved, Petit's dispatch, experts and combine), the stop
# conditions and the DSpark draft's clamp, one draft MoE (top-k to dispatch, no map) and the draft tail's clamps, and the
# next round's opening launch: its header and data lines (1-based after the header, the file's dispatch order) 432108,
# 432110-432111, 432130-432132, 432134-432135, 432137-432173, 433714-433721, 433755-433757, 433762-433763,
# 433855-433859, 433861 and 433872, verbatim
PLACEMENT_FIXTURE = os.path.join(HERE, "fixtures", "placement-map-gather", "269772_kernel_trace.csv")


def _ts_dp8ep8_without(match):
    """parts-ts-dp8ep8.json, and the same without its one rule whose kernel regex contains `match`."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    [rule] = [r for r in spec["parts"] if match in r.get("kernel", "")]
    return spec, dict(spec, parts=[r for r in spec["parts"] if r is not rule]), rule


def _fixture_step(fixture, spec, step_type):
    """The rows of a one-round trace fixture's only step, parted by spec; the step's type must be step_type."""
    [(_, _, _, _, ss)] = kc.typed_steps(kc.load_rocprof([fixture]), spec, min_steps=1)[0]
    [st] = ss
    assert st["type"] == step_type
    return st["rows"]


def test_ts_dp8ep8_placement_map_gather_is_router():
    """parts-ts-dp8ep8.json on a traced round of a static expert placement: the map from the router's ids to the rank's
    dispatch ids (DeepseekV4MoE's partial_logical_to_rank_dispatch_physical_map[topk_ids], clamped: three PyTorch
    launches) is router, where the layer state machine alone booked it by position as indexer+topk; only those three
    launches change part, the same symbols in the prep and the draft keep theirs (no top-k-to-dispatch stretch holds
    them), and no kernel is "other"."""
    spec, without, rule = _ts_dp8ep8_without("index_kernel_impl")
    assert rule["part"] == "router" and rule.get("between")
    rows, old = (_fixture_step(PLACEMENT_FIXTURE, s, "decode-only") for s in (spec, without))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    short = [re.search(r"launch_clamp_scalar|converting_copy_kernel_cuda<int, long>|index_kernel_impl", rows[i]["kernel"])
             for i in moved]
    assert [m.group(0) if m else rows[i]["kernel"] for m, i in zip(short, moved)] == [
        "launch_clamp_scalar", "converting_copy_kernel_cuda<int, long>", "index_kernel_impl"]
    assert {old[i]["part"] for i in moved} == {"indexer+topk"} and {rows[i]["part"] for i in moved} == {"router"}
    assert rows[moved[0] - 1]["kernel"] == "_sqrt_softplus_topk_kernel" and {rows[i]["layer"] for i in moved} == {0}
    assert rows[moved[-1] + 2]["kernel"] == "MegaMoEQuantizeMxFp4Kernel"  # the shared expert's quantize in between
    rx = re.compile(rule["kernel"])
    after, before = re.compile(rule["between"]["after"]), re.compile(rule["between"]["before"])
    outside = [i for i, r in enumerate(rows) if rx.search(r["kernel"]) and i not in moved]
    assert [rows[i]["part"] for i in outside] == ["glue", "DSpark draft", "DSpark draft", "DSpark draft"]
    assert not any(kc._between(rows, i, after, before) for i in outside)
    assert "other" not in {r["part"] for r in rows}
    router = sum(r["dur_us"] for r in rows if r["part"] == "router") - sum(r["dur_us"] for r in old if r["part"] == "router")
    assert router == pytest.approx(8.0 + 5.641 + 5.96)


# A traced start with redundant experts (TokenSpeed fba13e67 + Petit's weight policy, --ep-num-redundant-experts 32
# with a static placement, DP8EP8 Gluon Petit with TOKENSPEED_PETIT_FUSED_COMBINE=2, AgentX C=1024): its kept rank
# trace 890994_kernel_trace.csv.gz (SHA-256 90d2c50370e0ec22990b9a4d8be15425f160011462ac4db262ea0c8a87b4298a), cut to
# two rounds' samples, each its header, the round's opening through target layer 0's MoE (router GEMM, top-k, the
# replica choice, the shared expert's launches interleaved, Petit's dispatch, to the layer's gluon_mhc_post) and the
# next round's opening launch, verbatim: decode/ a decode-only round, data lines (1-based after the header, the file's
# dispatch order) 1500244-1500303 and 1501694 (MegaMoEStage12Combine); prefill/ a prefill-carrying round, data lines
# 1519118-1519237 and 1521387 (MegaMoEQuantizeMxFp4Kernel, MegaMoEStage1/2, MegaMoECombine). Each kept launch has the
# part it has in the uncut round.
REPLICA_HASH_FIXTURE = os.path.join(HERE, "fixtures", "replica-hash-choice")


@pytest.mark.parametrize("kind,step_type,old_part,dispatch,dur_us", [
    ("decode", "decode-only", "indexer+topk", "MegaMoEStage12Combine", 6.28),
    ("prefill", "prefill-carrying", "norms+elementwise", "MegaMoEQuantizeMxFp4Kernel", 86.601)])
def test_ts_dp8ep8_replica_hash_choice_is_router(kind, step_type, old_part, dispatch, dur_us):
    """parts-ts-dp8ep8.json on traced rounds of redundant experts: the replica choice by a per-route hash (DeepseekV41
    MoE's dispatch_topk_ids_hashed, one Triton launch _dispatch_topk_ids_hashed_kernel in place of the static map's
    three PyTorch launches) is router by the placement map's rule, between the router's top-k and Petit's dispatch,
    where the layer state machine alone booked it by position (indexer+topk in a decode-only round, norms+elementwise
    in a prefill-carrying one); it is the only launch that changes part, and no kernel is "other"."""
    alt = "|^_dispatch_topk_ids_hashed_kernel$"
    spec, _, rule = _ts_dp8ep8_without("index_kernel_impl")
    assert rule["part"] == "router" and rule.get("between") and rule["kernel"].endswith(alt)
    old_rule = dict(rule, kernel=rule["kernel"][:-len(alt)])
    before = dict(spec, parts=[old_rule if r is rule else r for r in spec["parts"]])
    fixture = os.path.join(REPLICA_HASH_FIXTURE, kind, "890994_kernel_trace.csv")
    rows, old = (_fixture_step(fixture, s, step_type) for s in (spec, before))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert [rows[i]["kernel"] for i in moved] == ["_dispatch_topk_ids_hashed_kernel"]
    [i] = moved
    assert (old[i]["part"], rows[i]["part"], rows[i]["layer"]) == (old_part, "router", 0)
    after_rx, before_rx = re.compile(rule["between"]["after"]), re.compile(rule["between"]["before"])
    marks = [j for j, r in enumerate(rows) if after_rx.search(r["kernel"]) or before_rx.search(r["kernel"])]
    prev, nxt = max(j for j in marks if j < i), min(j for j in marks if j > i)
    assert (rows[prev]["kernel"], rows[nxt]["kernel"]) == ("_sqrt_softplus_topk_kernel", dispatch)
    assert "other" not in {r["part"] for r in rows}
    router = sum(r["dur_us"] for r in rows if r["part"] == "router") - sum(r["dur_us"] for r in old if r["part"] == "router")
    assert router == pytest.approx(dur_us)


# r2-trace5's kept rank trace 1598482_kernel_trace.csv.gz (TokenSpeed 3cbe45aa with TOKENSPEED_DSV41_PREFILL_FP8=1),
# cut to its data lines 1179800, 1179801, 1179816, 1179848-1179924 and 1182620 (header kept): one prefill-carrying
# round's anchor, tape and prep clamp, the embedding and layer 0 from _mhc_init_kernel through the FP8 dense prefill and
# the router's map gather to MegaMoEQuantizeMxFp4Kernel, and the next round's anchor
FP8_CAST_FIXTURE = os.path.join(HERE, "fixtures", "fp8-prefill-key-cast", "1598482_kernel_trace.csv")


def test_ts_dp8ep8_fp8_prefill_key_cast_is_attention():
    """parts-ts-dp8ep8.json on a traced prefill-carrying round of the FP8 dense prefill: the cast of the batch's SWA
    keys into the E4M3 workspace (the BF16 clamp and the BF16-to-E4M3 copy, right before
    gluon_dsv41_dense_prefill_fp8_kernel) is attention by symbol, where the layer state machine alone booked it by
    position to the indexer chain (indexer+topk); only those two launches change part, the int clamps of the prep
    and of the placement map keep theirs, and no kernel is "other"."""
    spec, without, rule = _ts_dp8ep8_without("ConvertToFloat8E4M3fnOp")
    rows, old = (_fixture_step(FP8_CAST_FIXTURE, s, "prefill-carrying") for s in (spec, without))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert len(moved) == 2 and moved[1] == moved[0] + 1
    assert "launch_clamp_scalar" in rows[moved[0]]["kernel"] and "lambda(c10::BFloat16)" in rows[moved[0]]["kernel"]
    assert "ConvertToFloat8E4M3fnOp<c10::BFloat16>" in rows[moved[1]]["kernel"]
    assert {old[i]["part"] for i in moved} == {"indexer+topk"} and {rows[i]["part"] for i in moved} == {"attention"}
    assert {old[i]["component"] for i in moved} == {"aux: compressor + indexer chain"}
    assert {rows[i]["layer"] for i in moved} == {0}
    # the SWA insert and the workspace copy before, the indices fill and the FP8 dense prefill after
    assert rows[moved[0] - 2]["kernel"] == "_swa_rope_insert" and "index_copy_kernel_impl" in rows[moved[0] - 1]["kernel"]
    assert "FillFunctor<int>" in rows[moved[1] + 1]["kernel"]
    assert rows[moved[1] + 2]["kernel"] == "gluon_dsv41_dense_prefill_fp8_kernel"
    assert rows[moved[1] + 2]["part"] == "attention"
    # every other clamp of the round (prep, index stretch, placement map) is int or long and keeps its part
    clamps = [i for i, r in enumerate(rows) if "launch_clamp_scalar" in r["kernel"] and i not in moved]
    assert [rows[i]["part"] for i in clamps] == ["glue", "norms+elementwise", "router"]
    assert [rows[i]["part"] for i in clamps] == [old[i]["part"] for i in clamps]
    assert not any(re.search(rule["kernel"], rows[i]["kernel"]) for i in clamps)
    assert "other" not in {r["part"] for r in rows}
    gain = sum(r["dur_us"] for r in rows if r["part"] == "attention") - sum(r["dur_us"] for r in old if r["part"] == "attention")
    assert gain == pytest.approx(16.2 + 17.24)


# r2-trace5's kept rank trace 1598482_kernel_trace.csv.gz (TokenSpeed 3cbe45aa with TOKENSPEED_DSV41_PREFILL_FP8=1), cut
# to its data lines 1179800, 1179801, 1179848, 1179849, 1179986-1179990, 1180171-1180208 and 1182620 (header kept): one
# prefill-carrying round's anchor and tape, the embedding and _mhc_init_kernel, layer 2's opening (mHC seam, qkv_a and the
# Q norm) and its stretch from the SWA prefix gathers through the SWA insert, the history gather, the key cast, the FP8
# dense prefill, the decode rows' attention and the router's map gather to MegaMoEQuantizeMxFp4Kernel, and the next
# round's anchor (layers 0-1 and layer 2's index stretch left out: the state machine reads the cut layer as layer 0)
FP8_GATHER_FIXTURE = os.path.join(HERE, "fixtures", "fp8-prefill-history-gather", "1598482_kernel_trace.csv")


def test_ts_dp8ep8_fp8_prefill_history_gather_is_attention():
    """parts-ts-dp8ep8.json on a traced prefill-carrying round of the FP8 dense prefill: the gather of the batch's
    histories into the E4M3 workspace (_gather_kernel, after the SWA insert and the workspace copy, before the key cast
    and gluon_dsv41_dense_prefill_fp8_kernel) is attention by its 'between' rule, where the layer state machine alone
    booked it by position to the indexer chain (indexer+topk); the same symbol's SWA prefix gathers before the SWA
    insert keep their part (norms+elementwise), only that one launch changes part, and no kernel is "other"."""
    spec, without, rule = _ts_dp8ep8_without("_gather_unit_rows_kernel")
    assert rule["part"] == "attention" and rule.get("between")

    rows, old = (_fixture_step(FP8_GATHER_FIXTURE, s, "prefill-carrying") for s in (spec, without))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    gathers = [i for i, r in enumerate(rows) if r["kernel"] == "_gather_kernel"]
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert len(gathers) == 5 and moved == gathers[-1:]
    [m] = moved
    assert old[m]["part"] == "indexer+topk" and old[m]["component"] == "aux: compressor + indexer chain"
    assert rows[m]["part"] == "attention" and rows[m]["layer"] == 0
    assert rows[m]["dur_us"] == pytest.approx(628.646)
    # the SWA insert and the workspace copy before it; the key cast, the indices and the FP8 dense prefill after it
    assert rows[m - 2]["kernel"] == "_swa_rope_insert" and "index_copy_kernel_impl" in rows[m - 1]["kernel"]
    assert "launch_clamp_scalar" in rows[m + 1]["kernel"] and "ConvertToFloat8E4M3fnOp" in rows[m + 2]["kernel"]
    assert rows[m + 3]["kernel"] == "_prefill_indices_kernel" and "FillFunctor<int>" in rows[m + 4]["kernel"]
    assert rows[m + 5]["kernel"] == "gluon_dsv41_dense_prefill_fp8_kernel" and rows[m + 5]["part"] == "attention"
    # the four SWA prefix gathers (cache_gather into the BF16 workspace, before the SWA insert) keep their part
    assert [rows[i]["part"] for i in gathers[:4]] == ["norms+elementwise"] * 4 == [old[i]["part"] for i in gathers[:4]]
    assert {rows[i]["component"] for i in gathers[:4]} == {"q proj + rope"}
    assert "other" not in {r["part"] for r in rows}
    gain = sum(r["dur_us"] for r in rows if r["part"] == "attention") - sum(r["dur_us"] for r in old if r["part"] == "attention")
    assert gain == pytest.approx(628.646)


# r2-trace's kept TokenSpeed rank trace 2768466_kernel_trace.csv.gz of r2-trace-c1024-a1-ts-ktrace (TokenSpeed
# 50361f2e6663ec981628be969320f0bdba0cd1b5, DP8EP8 Gluon Petit with the FP8 dense prefill, AgentX C=1024; SHA-256
# 02edb6b741fd696b7ea8ca46f73d77d1efafb071aa92d72fe15eff7a5a5ead83), cut to its header and data lines (1-based after the
# header, the file's dispatch order) 41480, 41485, 41535, 42336-42361, 42391, 42396-42400 and 43692, verbatim: one
# prefill-carrying round's anchor, tape and _mhc_init_kernel, then model layer 2 (an indexer layer; the state machine
# reads it as layer 0) from its pre-attention seam through the q norm, the compressor and indexer key projection and
# key RoPE, the indexer's MXFP8 query GEMM, its hipBLASLt weights GEMM and the index query RoPE, wq_b and the attention
# query RoPE, the SWA insert, the FP8 dense prefill and the attention output's inverse RoPE, and the next round's anchor
ROPE_SITE_FIXTURE = os.path.join(HERE, "fixtures", "rope-site", "2768466_kernel_trace.csv")


def test_ts_dp8ep8_rope_inplace_booked_by_site(monkeypatch):
    """parts-ts-dp8ep8.json on a traced prefill-carrying round of a mixed batch: _rope_inplace_kernel is booked by its
    site (ROPE_SITE_RULE), where the layer state machine booked every launch by name to the indexer chain: after wq_b
    (a Gluon MXFP8 GEMM in the q-projection phase) the attention query's RoPE, component q proj + rope, part attention;
    after the FP8 dense prefill the attention output's inverse RoPE, component sparse MLA, part attention; after the
    indexer's hipBLASLt GEMMs (the key projection; the weights GEMM launched after the indexer's MXFP8 query GEMM) the
    indexer's key and query RoPE, indexer+topk. Only the two attention launches change part; no kernel is "other"."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rows = _fixture_step(ROPE_SITE_FIXTURE, spec, "prefill-carrying")
    monkeypatch.setattr(kc, "rope_site", lambda prev, phase: "aux: compressor + indexer chain")  # by name, as before
    old = _fixture_step(ROPE_SITE_FIXTURE, dict(spec, parts=[
        r for r in spec["parts"] if "rope_inplace" not in r.get("kernel", "")]), "prefill-carrying")
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    ropes = [i for i, r in enumerate(rows) if r["kernel"] == "_rope_inplace_kernel"]
    assert [(rows[i]["component"], rows[i]["part"]) for i in ropes] == [
        ("aux: compressor + indexer chain", "indexer+topk"), ("aux: compressor + indexer chain", "indexer+topk"),
        ("q proj + rope", "attention"), ("sparse MLA", "attention")]
    assert {(old[i]["component"], old[i]["part"]) for i in ropes} == {("aux: compressor + indexer chain", "indexer+topk")}
    assert [rows[i]["dur_us"] for i in ropes] == pytest.approx([26.92, 146.401, 338.364, 311.603])
    assert {rows[i]["layer"] for i in ropes} == {0}
    # each launch's site: the nearest earlier GEMM or prompt-row attention
    site = re.compile(kc.RX["rope_site"].pattern)
    sites = [next(rows[j]["kernel"] for j in range(i - 1, -1, -1) if site.search(rows[j]["kernel"])) for i in ropes]
    assert [s.split("_UserArgs")[0] for s in sites] == [
        "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV", "Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV", "gluon_mm_mxfp8_gfx950",
        "gluon_dsv41_dense_prefill_fp8_gfx950"]
    # the indexer's own MXFP8 query GEMM sits before the index query RoPE, with the weights GEMM between them
    assert rows[ropes[1] - 2]["kernel"] == "gluon_mm_mxfp8_gfx950"
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert moved == ropes[2:]
    assert "other" not in {r["part"] for r in rows}
    gain = sum(r["dur_us"] for r in rows if r["part"] == "attention") - sum(r["dur_us"] for r in old if r["part"] == "attention")
    assert gain == pytest.approx(338.364 + 311.603)


@pytest.mark.parametrize("name", ("parts.json", "parts-ts-dp2tp2.json", "parts-ts-dp8ep8.json"))
def test_rope_site_query_rope_is_attention_in_every_state_machine_map(name):
    """Every parts map read by the layer state machine books the attention query's RoPE (component q proj + rope,
    ROPE_SITE_RULE; _rope_inplace_kernel or #4375's gluon_dsv41_rope_inplace_gfx950) to attention, the q projection's
    other kernels as before; rope_site gives the three sites."""
    rules, default, _ = kc.load_parts(os.path.join(HERE, name))
    got = [next(r[0] for r in rules if kc._rule_holds(r, [{"kernel": k, "component": c}], 0))
           for k, c in (("_rope_inplace_kernel", "q proj + rope"), ("gluon_dsv41_rope_inplace_gfx950", "q proj + rope"),
                        ("gluon_mm_mxfp8_gfx950", "q proj + rope"), ("_rope_inplace_kernel", "sparse MLA"),
                        ("_rope_inplace_kernel", "aux: compressor + indexer chain"))]
    assert got == ["attention", "attention", "dense projections", "attention", "indexer+topk"]
    assert [kc.rope_site(p, ph) for p, ph in (("gluon_dsv41_dense_prefill_fp8_gfx950", "mla"),
                                              ("gluon_mm_mxfp8_gfx950", "qproj"), ("Cijk_Alik_Bljk_BBS", "qproj"),
                                              ("gluon_mm_mxfp8_gfx950", "pre_ffn"), (None, "qproj"))] == [
        "sparse MLA", "q proj + rope"] + ["aux: compressor + indexer chain"] * 3


# The same kept rank trace as ROPE_SITE_FIXTURE (r2-trace-c1024-a1-ts-ktrace's 2768466_kernel_trace.csv.gz, SHA-256
# 02edb6b741fd696b7ea8ca46f73d77d1efafb071aa92d72fe15eff7a5a5ead83), cut to its header and data lines (1-based after the
# header, the file's dispatch order) 665839-665917 and 667024, verbatim: one decode-only round of trace window 2 (the
# first whose router GEMM is main's Gluon a16w16 GEMM) from its opening (fused_decode_input_prep_kernel) through the
# prep, target layer 0 and layer 1's MoE to layer 2's pre-attention seam, and the next round's opening launch. Each kept
# launch has the component, layer and part it has in the uncut round, with either map.
ROUTER_GEMM_RECORDER_FIXTURE = os.path.join(HERE, "fixtures", "router-gemm-recorder", "2768466_kernel_trace.csv")


def test_ts_dp8ep8_router_gluon_gemm_and_expert_load_recorder_are_router():
    """parts-ts-dp8ep8.json on a traced decode-only round of main (r3-dk): main's Gluon router GEMM
    (gluon_mm_a16w16_medium_gfx950, dsv4_linear_fp32 at the rows where it does not take hipBLASLt) between the pre-FFN
    seam (gluon_mega_mhc_gfx950, with _iris_mxfp8_row_gather_kernel between in layer 0) and the router's top-k, and live
    placement's expert-load recorder (_record_expert_load_kernel, after the replica choice), are router, where the layer
    state machine alone booked them by position to the indexer chain (indexer+topk); vLLM's one launch for both,
    _eplb_place_experts_kernel, is router in parts-vllm-dep8-ee51a202.json. Only those four launches (two layers) change
    part, and no kernel is "other". The a16w16 GEMM elsewhere (an attention output projection's, the DSpark draft's)
    keeps its part: the rule needs the seam-to-top-k stretch and a component other than the draft's."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    new = [r for r in spec["parts"]
           if r.get("kernel") in ("^gluon_mm_a16w16_medium_gfx950$", "^_record_expert_load_kernel$")]
    assert [(r["part"], r["kernel"], bool(r.get("between"))) for r in new] == [
        ("router", "^gluon_mm_a16w16_medium_gfx950$", True), ("router", "^_record_expert_load_kernel$", False)]
    before = dict(spec, parts=[r for r in spec["parts"] if r not in new])
    rows, old = (_fixture_step(ROUTER_GEMM_RECORDER_FIXTURE, s, "decode-only") for s in (spec, before))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old] and len(rows) == 79
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert [rows[i]["kernel"] for i in moved] == ["gluon_mm_a16w16_medium_gfx950", "_record_expert_load_kernel"] * 2
    assert {old[i]["part"] for i in moved} == {"indexer+topk"} and {rows[i]["part"] for i in moved} == {"router"}
    assert {rows[i]["component"] for i in moved} == {"aux: compressor + indexer chain"}
    assert [rows[i]["layer"] for i in moved] == [0, 0, 1, 1]
    for i in moved[0::2]:  # the GEMM: right before the top-k, after the pre-FFN seam
        seam = max(j for j in range(i) if rows[j]["kernel"].startswith("gluon_mega_mhc"))
        assert "sqrt_softplus_topk" in rows[i + 1]["kernel"] and rows[seam]["component"] == "mHC seam pre-FFN"
        assert set(rows[j]["kernel"] for j in range(seam + 1, i)) <= {"_iris_mxfp8_row_gather_kernel"}
    for i in moved[1::2]:  # the recorder: after the replica choice, before Petit's dispatch
        assert (rows[i - 1]["kernel"], rows[i + 1]["kernel"]) == ("_dispatch_topk_ids_hashed_kernel",
                                                                 "_zero_padded_moe_rows_kernel")
    assert "other" not in {r["part"] for r in rows}
    gain = {p: sum(r["dur_us"] for r in rows if r["part"] == p) - sum(r["dur_us"] for r in old if r["part"] == p)
            for p in ("router", "indexer+topk")}
    assert gain["router"] == pytest.approx(17.24 + 5.2 + 14.241 + 5.52) and gain["router"] == pytest.approx(-gain["indexer+topk"])
    # the GEMM outside the seam-to-top-k stretch or in the draft keeps its part
    rules, default, _ = kc.load_parts(spec)
    layer = [{"kernel": k, "component": c} for k, c in (
        ("gluon_mega_mhc_gfx950", "mHC seam pre-FFN"), ("gluon_mm_a16w16_medium_gfx950", "aux: compressor + indexer chain"),
        ("gluon_sqrt_softplus_topk_gfx950", "router / top-k"),
        ("gluon_mm_a16w16_medium_gfx950", "aux: compressor + indexer chain"),
        ("gluon_mega_mhc_gfx950", "DSpark draft (+tail)"), ("gluon_mm_a16w16_medium_gfx950", "DSpark draft (+tail)"),
        ("gluon_sqrt_softplus_topk_gfx950", "DSpark draft (+tail)"),
        ("_record_expert_load_kernel", "qkv_a (+q/kv norm)"))]
    got = [r["part"] for r in kc.assign_parts([dict(r) for r in layer], rules, default)]
    assert got == ["norms+elementwise", "router", "router", "indexer+topk"] + ["DSpark draft"] * 3 + ["router"]


# r9-trace3's traced start (TokenSpeed b1c4ec8a with TOKENSPEED_DSV41_ROUTER_FUSED_REMAP=1 on set ALL: the router
# top-k writes Petit's slots and the shared expert forks before the router, DP8EP8 Gluon Petit with
# TOKENSPEED_PETIT_FUSED_COMBINE=2, AgentX C=1024): its kept rank trace 462922_kernel_trace.csv.gz (SHA-256
# 68ee848dc951e0feb8c6e2f3d3e02b6bff5ac8155194f1ef96effe9418028d2a), cut to two rounds' samples, each its header, the
# round's opening through target layer 0's MoE to layer 1's gluon_mhc_post, and the next round's opening launch,
# verbatim: decode/ a decode-only round, data lines (1-based after the header, the file's dispatch order)
# 1500713-1500771 and 1502085; prefill/ a prefill-carrying round, data lines 1514432-1514559 and 1516945. Each kept
# launch has the part it has in the uncut round.
SHARED_FORK_FIXTURE = os.path.join(HERE, "fixtures", "shared-fork-before-router")
# the pre-FFN seam that both shared-fork rules take as their "after" marker: gluon_mhc_apply_pre, or the fused post and
# apply-pre of TOKENSPEED_DSV41_MHC_POST_APPLY_PRE (TokenSpeed a5292c67 on)
SHARED_FORK_AFTER = "^gluon_mhc_apply_pre|^gluon_mhc_post_apply_pre"


@pytest.mark.parametrize("kind,step_type,router_at,moved_us", [
    ("decode", "decode-only", 3, (20.92, 4.04 + 49.72)),
    ("prefill", "prefill-carrying", 4, (936.89, 462.165 + 14024.988))])
def test_ts_dp8ep8_shared_fork_before_router(kind, step_type, router_at, moved_us):
    """parts-ts-dp8ep8.json on traced rounds of the router-fused remap, whose shared expert forks onto its stream before
    the router: its quantize and gate/up GEMM start between the layer's pre-FFN seam (gluon_mhc_apply_pre) and the
    router's top-k, where the layer state machine alone booked them by position to the indexer chain (indexer+topk), and
    they are the shared expert by their rule; the router GEMM (hipBLASLt Cijk_) sits router_at launches before the
    top-k (not at the "at" rule's 2) and is router by the rule whose stretch also holds a shared-expert launch. Only
    those three launches of layer 0 change part (the shared expert's later launches, after the MoE, were the shared
    expert already), and no kernel is "other"."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    new = [r for r in spec["parts"] if r.get("between", {}).get("after") == SHARED_FORK_AFTER]
    assert [(r["part"], "with" in r["between"]) for r in new] == [("shared expert", False), ("router", True)]
    before = dict(spec, parts=[r for r in spec["parts"] if r not in new])
    fixture = os.path.join(SHARED_FORK_FIXTURE, kind, "462922_kernel_trace.csv")
    rows, old = (_fixture_step(fixture, s, step_type) for s in (spec, before))
    assert [r["kernel"] for r in rows] == [r["kernel"] for r in old]
    moved = [i for i, (r, o) in enumerate(zip(rows, old)) if r["part"] != o["part"]]
    assert [re.sub(r"_(BSS|group32|gfx950).*", "", rows[i]["kernel"]) for i in moved] == [
        "Cijk_Alik_Bljk", "gluon_quantize_fp8", "gluon_mm_mxfp8"]
    assert {old[i]["part"] for i in moved} == {"indexer+topk"} and {rows[i]["layer"] for i in moved} == {0}
    assert [rows[i]["part"] for i in moved] == ["router", "shared expert", "shared expert"]
    assert {rows[i]["component"] for i in moved} == {"aux: compressor + indexer chain"}
    topk = next(i for i, r in enumerate(rows) if "sqrt_softplus_topk" in r["kernel"])
    seam = max(i for i in range(topk) if rows[i]["kernel"].startswith("gluon_mhc_apply_pre"))
    assert topk - moved[0] == router_at and seam < min(moved) and max(moved) < topk
    # the shared expert's launches after the MoE keep the state machine's shared expert; nothing else moved
    later = [i for i, r in enumerate(rows) if i > topk and re.search(r"^gluon_mm_mxfp8|_silu_and_mul", r["kernel"])
             and r["layer"] == 0]
    assert later and {rows[i]["part"] for i in later} == {old[i]["part"] for i in later} == {"shared expert"}
    assert "other" not in {r["part"] for r in rows}
    gain = [sum(r["dur_us"] for r in x if r["part"] == p) for p in ("router", "shared expert") for x in (rows, old)]
    assert (gain[0] - gain[1], gain[2] - gain[3]) == pytest.approx(moved_us)


def test_ts_dp8ep8_shared_fork_rules_keep_the_older_order():
    """The two rules of the shared expert forked before the router change nothing where the shared expert forks after
    the router (every build before the router-fused remap): a synthetic decode layer of that order, whose router GEMM
    sits right before the top-k and whose shared expert's quantize and GEMMs follow the top-k, has the same parts with
    and without them (its router GEMM stays with the indexer chain by position, as before); the same layer with the
    shared expert's quantize and GEMM moved before the top-k books them to the shared expert and the GEMM to router."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    new = [r for r in spec["parts"] if r.get("between", {}).get("after") == SHARED_FORK_AFTER]
    rules, default, _ = kc.load_parts(spec)
    rules0, _, _ = kc.load_parts(dict(spec, parts=[r for r in spec["parts"] if r not in new]))
    gemm = "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x128_MI16x16x1_SN_LDSB1_AFC1_AFEM1"
    head = ["fused_decode_input_prep_kernel", "_prep_tape_kernel", "_mhc_init_kernel", "gluon_mhc_post_gfx950",
            "gluon_mhc_mixes_project_gfx950", "gluon_mhc_mixes_reduce_gfx950", "gluon_mhc_apply_pre_gfx950",
            "gluon_mm_mxfp8_decode_gfx950", "gluon_rmsnorm_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
            "_swa_rope_insert", "gluon_dsv41_selected_attention_waves_gfx950", "gluon_quantize_fp8_group32_ue8m0_gfx950",
            "gluon_mm_mxfp8_gfx950", "gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950",
            "gluon_mhc_mixes_project_gfx950", "gluon_mhc_mixes_reduce_gfx950"]
    shared = ["gluon_quantize_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950"]
    tail = ["MegaMoEStage12Combine", "gluon_mm_mxfp8_reduce_gfx950", "gluon_silu_and_mul_fp8_group32_ue8m0_gfx950",
            "gluon_mm_mxfp8_gfx950", "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>>",
            "gluon_mhc_post_gfx950"]

    def parts(names, r):
        return [x["part"] for x in kc.assign_parts(kc.classify_by_parts(_rows(names), spec), r, default)]

    older = head + [gemm, "_sqrt_softplus_topk_kernel", "_dispatch_topk_ids_hashed_kernel"] + shared + tail
    assert parts(older, rules) == parts(older, rules0)
    assert parts(older, rules)[older.index(gemm)] == "indexer+topk"
    remap = head + [gemm] + shared + ["_sqrt_softplus_topk_kernel"] + tail
    got, was = parts(remap, rules), parts(remap, rules0)
    i = remap.index(gemm)
    assert got[i:i + 3] == ["router", "shared expert", "shared expert"] and was[i:i + 3] == ["indexer+topk"] * 3
    assert got[:i] + got[i + 3:] == was[:i] + was[i + 3:]
    # the issue order inside the stretch does not matter: the shared expert's quantize first, the router GEMM between
    swapped = head + shared[:1] + [gemm] + shared[1:] + ["_sqrt_softplus_topk_kernel"] + tail
    got = parts(swapped, rules)
    assert got[i:i + 3] == ["shared expert", "router", "shared expert"]


def test_ts_dp8ep8_shared_fork_behind_the_fused_seam():
    """The fused mHC post and apply-pre (TOKENSPEED_DSV41_MHC_POST_APPLY_PRE, TokenSpeed a5292c67 on by default: one
    gluon_mhc_post_apply_pre launch at each decode seam in place of gluon_mhc_post and gluon_mhc_apply_pre) is the
    pre-FFN seam of the shared-fork rules too: with the shared expert forked before the router
    (TOKENSPEED_DSV41_SHARED_JOIN_MAIN, on from 7c0fa0a4) its quantize and gate/up GEMM between the fused seam and the
    top-k are the shared expert and the router GEMM there is router, as behind gluon_mhc_apply_pre; with the old
    marker (gluon_mhc_apply_pre alone) all three stay with the indexer chain (r3-trace's traced start of TokenSpeed
    60722029: 35 gate/up GEMMs and quantizes a decode-only pass booked to indexer+topk). Nothing else moves, the
    post-MoE fused seam (the next layer's opening) does not open a stretch to the next layer's top-k (the pre-FFN seam
    in between is an "after" marker), and no kernel is "other"."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    old = dict(spec, parts=[dict(r, between=dict(r["between"], after="^gluon_mhc_apply_pre"))
                            if r.get("between", {}).get("after") == SHARED_FORK_AFTER else r for r in spec["parts"]])
    rules0, _, _ = kc.load_parts(old)
    gemm = "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_UserArgs_MT64x64x128_MI16x16x1_SN_LDSB1_AFC1_AFEM1"
    fused = "gluon_mhc_post_apply_pre_gfx950"
    layer = ["gluon_mhc_mixes_project_gfx950", "gluon_mhc_mixes_reduce_gfx950",
             "gluon_mm_mxfp8_decode_gfx950", "gluon_rmsnorm_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
             "_swa_rope_insert", "gluon_dsv41_selected_attention_waves_gfx950", "gluon_mm_mxfp8_gfx950",
             "gluon_mm_mxfp8_gfx950", fused, "gluon_mhc_mixes_project_gfx950", "gluon_mhc_mixes_reduce_gfx950"]
    shared = ["gluon_quantize_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950"]
    tail = ["MegaMoEStage12", "MegaMoECombine", "gluon_mm_mxfp8_reduce_gfx950",
            "gluon_silu_and_mul_fp8_group32_ue8m0_gfx950", "gluon_mm_mxfp8_gfx950",
            "void at::native::vectorized_elementwise_kernel<8, at::native::CUDAFunctor_add<c10::BFloat16>>", fused]
    head = ["fused_decode_input_prep_kernel", "_prep_tape_kernel", "_mhc_init_kernel", "gluon_mhc_post_gfx950"]
    names = head + layer + [gemm] + shared + ["_sqrt_softplus_topk_kernel"] + tail + layer + [gemm] + shared \
        + ["_sqrt_softplus_topk_kernel"] + tail

    def parts(r):
        rows = kc.assign_parts(kc.classify_by_parts(_rows(names), spec), r, default)
        return [x["part"] for x in rows], [x["layer"] for x in rows]

    got, layers = parts(rules)
    was, _ = parts(rules0)
    moved = [i for i, (g, w) in enumerate(zip(got, was)) if g != w]
    firsts = [i for i, n in enumerate(names) if n == gemm]
    assert moved == [j for i in firsts for j in (i, i + 1, i + 2)]
    assert [got[i] for i in moved] == ["router", "shared expert", "shared expert"] * 2
    assert {was[i] for i in moved} == {"indexer+topk"}
    assert sorted({layers[i] for i in moved}) == [0, 1]
    assert "other" not in got


def test_ts_dp8ep8_unit_rows_history_gather_is_attention():
    """parts-ts-dp8ep8.json on a synthetic FP8 prefill layer over E4M3 cache rows (TOKENSPEED_DSV41_KV_E4M3=1, TokenSpeed
    fbe1cb54: cache_gather launches _gather_unit_rows_kernel instead of _gather_kernel): each batch's history gather, the
    first after the SWA insert and the second after the first batch's gluon_dsv41_dense_prefill_fp8_kernel, is attention;
    the SWA prefix gathers before the SWA insert keep the state machine's part; and in the BF16 prefill
    (gluon_dsv41_dense_prefill_gfx950, no key cast: the baseline's layer) no gather of either name moves."""
    spec, without, rule = _ts_dp8ep8_without("_gather_unit_rows_kernel")
    rules, default, _ = kc.load_parts(spec)
    rules0, _, _ = kc.load_parts(without)
    clamp = "void at::native::vectorized_elementwise_kernel<8, launch_clamp_scalar(x)::{lambda(c10::BFloat16)#1}>"
    cast = "void at::native::vectorized_elementwise_kernel<8, at::native::ConvertToFloat8E4M3fnOp<c10::BFloat16>, x>"
    copy = "void at::native::index_elementwise_kernel<128, 4, at::native::index_copy_kernel_impl<at::native::OpaqueType<2> >>"
    fill = "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, x>"
    head = ["compute_position_kernel", "_prep_tape_kernel", "_vocab_shard_embedding_kernel", "_mhc_init_kernel",
            "gluon_mhc_apply_pre_gfx950", "gluon_mm_mxfp8_gfx950", "gluon_rmsnorm_fp8_group32_ue8m0_gfx950"]
    tail = ["_swa_rope_insert", "gluon_dsv41_selected_attention_waves_gfx950", "gluon_mm_mxfp8_gfx950",
            "gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "_sqrt_softplus_topk_kernel",
            "MegaMoEQuantizeMxFp4Kernel", "MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine"]

    def layer(g, prefill, key_cast):
        batch = [copy, g] + ([clamp, cast] if key_cast else []) + ["_prefill_indices_kernel", fill, prefill]
        return [g, g, "_swa_rope_insert"] + batch + batch + tail

    def parts(names, r):
        return [x["part"] for x in kc.assign_parts(kc.classify_by_parts(_rows(names), spec), r, default)]

    for g in ("_gather_unit_rows_kernel", "_gather_kernel"):
        names = head + layer(g, "gluon_dsv41_dense_prefill_fp8_kernel", True) * 2
        new, old = parts(names, rules), parts(names, rules0)
        at = [i for i, n in enumerate(names) if n == g]
        history = [i for i in at if names[i - 1] == copy]
        assert len(at) == 8 and len(history) == 4
        # the state machine alone: the first batch's gather in the indexer chain, the second's after the attention
        assert [new[i] for i in history] == ["attention"] * 4 and "attention" not in {old[i] for i in history}
        assert [old[i] for i in history[::2]] == ["indexer+topk"] * 2
        assert [new[i] for i in at if i not in history] == [old[i] for i in at if i not in history]
        assert "attention" not in {new[i] for i in at if i not in history}
        assert [i for i, (a, b) in enumerate(zip(new, old)) if a != b] == history
        # the BF16 prefill's layer: nothing moves
        bf16 = head + layer(g, "gluon_dsv41_dense_prefill_gfx950", False) * 2
        assert parts(bf16, rules) == parts(bf16, rules0)
        assert "attention" not in {parts(bf16, rules)[i] for i, n in enumerate(bf16) if n == g}
    assert re.search(rule["kernel"], "_gather_unit_rows_kernel") and not re.search(rule["kernel"], "_deepep_gather_kernel")
    assert not re.search(rule["kernel"], "_iris_mxfp8_row_gather_kernel")


def test_step_type_shape_min():
    """A step without the prefill marker whose query tokens exceed its decode rows by shape_min is a prefill step."""
    types = [("prefill-carrying", re.compile("^pf$"), None, {"prefill_tokens": 64})]
    rows = [dict(kernel="prep"), dict(kernel="hash")]
    assert kc.step_type(rows, types, "decode-only", {"prefill_tokens": 16000.0}) == "prefill-carrying"
    assert kc.step_type(rows, types, "decode-only", {"prefill_tokens": 14.0}) == "decode-only"
    assert kc.step_type(rows + [dict(kernel="pf")], types, "decode-only", {}) == "prefill-carrying"


def test_trace_memory_copies(tmp_path):
    """--copies: a window's memory copies of its agent per direction (count, bytes, summed and union ms, GB/s)."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "glue", "kernel": "^prep$"}], "rows": ["glue"], "default": "other", "anchor": "^prep$"}
    ks = [(s * 100_000, s * 100_000 + 1000, "prep", "Agent 1") for s in range(4)]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    c = tmp_path / "1_memory_copy_trace.csv"
    with open(c, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Direction", "Stream_Id", "Source_Agent_Id", "Destination_Agent_Id", "Correlation_Id",
                    "Start_Timestamp", "End_Timestamp", "Bytes"])
        w.writerow(["MEMORY_COPY", "MEMORY_COPY_DEVICE_TO_HOST", 1, "Agent 1", "Agent 0", 1, 10_000, 30_000, 2_000_000])
        w.writerow(["MEMORY_COPY", "MEMORY_COPY_DEVICE_TO_HOST", 1, "Agent 1", "Agent 0", 2, 20_000, 40_000, 2_000_000])
        w.writerow(["MEMORY_COPY", "MEMORY_COPY_HOST_TO_DEVICE", 1, "Agent 0", "Agent 2", 3, 20_000, 40_000, 1])
    res = kc.trace_windows([str(p)], spec, copies=kc.load_copies([str(c)]))
    cp = res["windows"][0]["copies"]
    assert list(cp) == ["MEMORY_COPY_DEVICE_TO_HOST"]
    d = cp["MEMORY_COPY_DEVICE_TO_HOST"]
    assert d["copies"] == 2 and d["bytes"] == 4_000_000 and d["sum_ms"] == pytest.approx(0.04)
    assert d["union_ms"] == pytest.approx(0.03) and d["gbps"] == pytest.approx(4e6 / 0.03 / 1e6)


def test_hybrid_classifier_ts_mix_round():
    """parts-ts-dp2tp2.json ("hybrid"): the decode graph step of a Mix round by TokenSpeed's layer state machine, the
    extend forward by symbol, the extend tail as DSpark draft."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp2tp2.json"))
    rules, default, _ = kc.load_parts(spec)
    seq = ["fused_decode_input_prep_kernel", "_mhc_init_kernel", "selected_attention", "_apply_stop_conditions_kernel",
           "compute_position_kernel", "gluon_mxfp4_moe_stage1_kernel", "ncclDevKernel_Generic_1",
           "gluon_dsv4_prefill_sparse_k32_gfx950", "gluon_mm_mxfp8_gfx950", "_apply_stop_conditions_kernel",
           "gluon_mxfp4_moe_stage1_kernel"]
    rows = kc.assign_parts(kc.classify_by_parts([dict(kernel=k, dur_us=1.0) for k in seq], spec), rules, default)
    comp = [r["component"] for r in rows]
    assert comp[4:9] == ["extend"] * 5 and comp[9:] == ["extend tail"] * 2
    assert comp[0] == "step glue (prep, metadata, embed)" and comp[2] == "sparse MLA"
    parts = [r["part"] for r in rows]
    assert parts[2] == "attention" and parts[5] == "routed experts" and parts[6] == "all-reduce/communication"
    assert parts[7] == "attention" and parts[8] == "dense projections" and parts[10] == "DSpark draft"


# One TokenSpeed Mix round (agentic-dp2tp2, b8546808): the decode rows' graph step, then the eager extend forward of
# the new tokens from compute_position_kernel, then its tail from the extend forward's stop conditions.
TS_MIX_STEP = [
    ("fused_decode_input_prep_kernel", "decode rows (graph step)"), ("_prep_tape_kernel", "decode rows (graph step)"),
    ("gluon_mxfp4_moe_stage1_kernel", "decode rows (graph step)"),
    ("_apply_stop_conditions_kernel", "decode rows (graph step)"),
    ("compute_position_kernel", "glue"), ("_prep_tape_kernel", "glue"), ("_vocab_shard_embedding_kernel", "glue"),
    ("_mhc_init_kernel", "norms+elementwise"), ("gluon_mm_mxfp8_gfx950", "dense projections"),
    ("_rmsnorm_fp8_group32_ue8m0", "norms+elementwise"), ("gluon_dsv41_index_qtile_gfx950", "indexer+topk"),
    ("gluon_dsv41_index_topk_select_gfx950", "indexer+topk"), ("_swa_rope_insert", "attention"),
    ("gluon_dsv4_prefill_sparse_k32_gfx950", "attention"), ("gluon_dsv41_selected_attention_gfx950", "attention"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT352x224x64_MI16x16x1", "dense projections"),
    ("void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::softplus_kernel", "router"),
    ("void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>", "router"),
    ("ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<5120ul>)", "all-reduce/communication"),
    ("_moe_sorting_stage1_kernel", "routed experts"), ("gluon_mxfp4_moe_stage1_kernel", "routed experts"),
    ("_silu_and_mul_fp8_group32_ue8m0", "routed experts"), ("gluon_mxfp4_moe_stage2_1x2_kernel", "routed experts"),
    ("gluon_mhc_post_gfx950", "norms+elementwise"), ("__amd_rocclr_copyBuffer", "glue"),
    ("gluon_argmax_split_fixed_block_gfx950", "sampling+verification"),
    ("_apply_stop_conditions_kernel", "DSpark draft"), ("gluon_mxfp4_moe_stage1_kernel", "DSpark draft"),
]


def test_region_part_ts_mix_round_extend_forward(tmp_path):
    """parts-ts-dp2tp2.json with --region-part 'decode=decode rows (graph step)': the decode rows' graph step is one
    part (no layer state machine), the extend forward's kernels go to the fixed parts by symbol (the RCCL MoE
    all-gather/reduce-scatter, the eager torch router, prefill sparse MLA, the indexer), and the tail after the extend
    forward's stop conditions is the DSpark draft; the part leads the rows."""
    path = os.path.join(HERE, "parts-ts-dp2tp2.json")
    spec = kc.region_parts_spec(kc.read_parts(path), {"decode": "decode rows (graph step)"})
    assert kc.parts_classifier(spec) == "hybrid" and spec["position_regions"] == []
    rows, rules, default, order = _parts(_rows([n for n, _ in TS_MIX_STEP]), spec)
    assert [r["component"] for r in rows] == ["decode"] * 4 + ["extend"] * 22 + ["extend tail"] * 2
    assert [r["part"] for r in rows] == [p for _, p in TS_MIX_STEP]
    assert order[0] == "decode rows (graph step)" and "idle gaps" in order
    with pytest.raises(ValueError):
        kc.region_parts_spec(kc.read_parts(path), {"prefill": "x"})
    with pytest.raises(ValueError):
        kc.region_parts_spec(kc.read_parts(os.path.join(HERE, "parts.json")), {"decode": "x"})
    step = tmp_path / "step_kernels.csv"
    _write_step(step, rows)
    pj = tmp_path / "parts.json"
    subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), str(step), "--parts", path,
                    "--region-part", "decode=decode rows (graph step)", "--wall-us", str(5.0 * len(rows)),
                    "--parts-json", str(pj)], check=True, capture_output=True)
    doc = json.load(open(pj))
    totals = doc["parts"]
    assert totals["decode rows (graph step)"]["kernels"] == 4 and totals["routed experts"]["kernels"] == 4
    assert doc["rows"][0] == "decode rows (graph step)"


def test_mean_parts(tmp_path):
    """--mean-parts averages one-step --parts-json files part by part (a part missing in a step counts 0) and
    keeps min/max, n_steps and the sources."""
    docs = [dict(parts={"attention": dict(kernels=2, traced_ms=1.0, net_ms=0.9), "idle gaps": dict(kernels=0,
                 traced_ms=0.5, net_ms=None)}, step=dict(wall_ms=4.0, busy_ms=3.5, kernels=10), rows=["attention",
                 "idle gaps"], holds={}),
            dict(parts={"attention": dict(kernels=4, traced_ms=3.0, net_ms=2.7), "router": dict(kernels=1,
                 traced_ms=0.2, net_ms=0.1), "idle gaps": dict(kernels=0, traced_ms=1.5, net_ms=None)},
                 step=dict(wall_ms=6.0, busy_ms=4.5, kernels=20), rows=["attention", "idle gaps"], holds={})]
    paths = []
    for i, d in enumerate(docs):
        p = tmp_path / f"p{i}.json"
        p.write_text(json.dumps(d))
        paths.append(str(p))
    out = tmp_path / "mean.json"
    r = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), *paths, "--mean-parts", str(out)],
                       check=True, capture_output=True, text=True)
    m = json.load(open(out))
    assert m["n_steps"] == 2 and m["sources"] == ["p0.json", "p1.json"]
    assert m["parts"]["attention"] == dict(kernels=3.0, traced_ms=2.0, net_ms=1.8, traced_ms_min=1.0, traced_ms_max=3.0)
    assert m["parts"]["router"]["traced_ms"] == 0.1 and m["parts"]["router"]["traced_ms_min"] == 0.0
    assert m["parts"]["idle gaps"]["net_ms"] is None
    assert m["step"]["wall_ms"] == 5.0 and m["step"]["kernels"] == 15
    assert "| attention | 3.0 | 2.000 | 1.000 | 3.000 |" in r.stdout
    out2 = tmp_path / "trim.json"
    subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), *paths, "--mean-parts", str(out2),
                    "--trim-wall", "1.1"], check=True, capture_output=True, text=True)
    t = json.load(open(out2))
    # walls 4 and 6: the median (upper middle) is 6, so nothing lies above 6.6
    assert t["n_steps"] == 2 and t["dropped"] == []
    out3 = tmp_path / "trim3.json"
    subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), *paths, paths[0], "--mean-parts",
                    str(out3), "--trim-wall", "1.2"], check=True, capture_output=True, text=True)
    t3 = json.load(open(out3))
    # walls 4, 6, 4: median 4, cut 4.8 drops the 6 ms step
    assert t3["n_steps"] == 2 and t3["dropped"] == ["p1.json"] and t3["parts"]["attention"]["traced_ms"] == 1.0


# SGLang 448180 (sglang-rocm v0.5.23) at C=64, 17-23 requests per DP rank (above 48 rows): symbols of the aiter path
# that parts-sglang.json took to 'other' before r3-prof-c64 (from its --parts-csv), each with its part, in a draft
# region then a target region
SGLANG_GEMM2_STEP = [
    ("assign_extend_cache_locs_uniform", "glue"),
    ("gemm2_a4w4_port_hmax8192_imax1152_bm32_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7",
     "DSpark draft"),
    ("bmm_a8w8_mxscale_t64x64x256_w2x2_nb3_sk1_b8_s32_32x32_xcd", "DSpark draft"),
    ("_verify_meta_kernel", "sampling+verification"),
    ("_index_q_rope_pack_kernel", "indexer+topk"),
    ("_ZN5aiter31inverse_rope_group_quant_kernelIDF16bDF16bLi512ELi64ELi32ELi8ELi1E", "attention"),
    ("bmm_a8w8_mxscale_t64x64x256_w2x2_nb3_sk1_b8_s32_32x32_xcd", "dense projections"),
    ("void aiter::mxfp4_moe_sort_kernel<256, 32, 24, 32>", "routed experts"),
    ("gemm2_a4w4_port_hmax8192_imax1152_bm32_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7",
     "routed experts"),
    ("moe_reduction_bf16_bf16_t4_n5120_m0e0_w0_s8_r5120_b1024", "routed experts"),
    ("void aiter::reduce_scatter_split_first_dim<std::bfloat16_t, 2>", "all-reduce/communication"),
    ("_batched_gemm_bf16_split_k_partial_kernel", "dense projections"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x112x64_MI16x16x1", "dense projections"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x64x128_MI16x16x1", "sampling+verification"),
    ("_softmax_temp_stats_kernel", "sampling+verification"), ("_simulated_bonus_row_select_kernel",
                                                               "sampling+verification"),
    ("_page_table_from_req_to_token_kernel", "glue"), ("_committed_swa_locations", "glue"),
]


def test_sglang_parts_gemm2_path():
    """parts-sglang.json on the aiter build of the 448180 image above 48 rows: gemm2_a4w4 and the other symbols the
    earlier map left in 'other' get their parts, the draft region's ones DSpark draft."""
    rows = _parts(_rows([n for n, _ in SGLANG_GEMM2_STEP]), os.path.join(HERE, "parts-sglang.json"))[0]
    assert [r["part"] for r in rows] == [p for _, p in SGLANG_GEMM2_STEP]


# One SGLang step holding a prefill forward (448180 recipe, from r3-prof-c64's --parts-csv), shortened: the DSpark
# decode round (draft, target), the eager prefill forward from compute_position_kernel, and its tail from the head GEMM
SGLANG_EXTEND_STEP = [
    ("assign_extend_cache_locs_uniform", "decode rows (graph step)"),
    ("mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x64x256_pm1_fp8q_sort_async_kw2_gui_v2out_v33", "decode rows (graph step)"),
    ("_verify_meta_kernel", "decode rows (graph step)"),
    ("gemm2_a4w4_port_hmax8192_imax1152_bm32_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7",
     "decode rows (graph step)"),
    ("compute_position_kernel", "glue"), ("_prefill_schedule_prep_kernel", "attention"),
    ("void aiter::add_rmsnorm_quant_kernel<std::bfloat16_t, std::bfloat16_t, 256, 24, false, false, true, 1, false>",
     "norms+elementwise"),
    ("flydsl_mxfp8_gemm_256x256_x4_k1280", "dense projections"), ("pa_mqa_logits_fp4_prefill_kernel_0", "indexer+topk"),
    ("void opus_mla_v4_prefill_a16w16_16mx8_32nx1_kernel<opus_mla_v4_prefill_a16w16_16mx8_32nx1_traits<16, 32, 512>>",
     "attention"),
    ("ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)", "all-reduce/communication"),
    ("void aiter::topk_gating_kernel_opt<hip_bfloat16, hip_bfloat16, 384, true, 0>", "router"),
    ("mfma_moe1_silu_mul_afp8_wfp4_fp8_t128x128x256_pm1_fp8q_sort_async_gui_v2out_v33", "routed experts"),
    ("gemm2_a4w4_port_hmax8192_imax1152_bm128_bn256_bk128_nt_atomic_a8_bhoist_apf_spart4x2_bf16lds_v2_biasabi7",
     "routed experts"),
    ("void sglang::mhc_boundary_hip::hc_boundary_prefill_kernel<true>", "norms+elementwise"),
    ("Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT256x16x128_MI16x16x1", "sampling+verification"),
    ("_partial_max_sumexp_kernel", "sampling+verification"),
    ("_gemm_afp8wfp8_kernel_BLOCK_SIZE_M_64_BLOCK_SIZE_N_64_BLOCK_SIZE_K_256", "DSpark draft"),
    ("alloc_extend_kernel", "glue"),
]


def test_sglang_extend_parts_by_region_and_symbol():
    """parts-sglang-extend.json: the decode round is one part, the prefill forward's kernels go to the fixed parts by
    symbol, and after the head GEMM the sampler, the draft's KV projections and the bookkeeping."""
    path = os.path.join(HERE, "parts-sglang-extend.json")
    rows = _parts(_rows([n for n, _ in SGLANG_EXTEND_STEP]), path)[0]
    assert [r["component"] for r in rows] == ["draft", "draft", "target", "target"] + ["extend"] * 11 + ["extend tail"] * 4
    assert [r["part"] for r in rows] == [p for _, p in SGLANG_EXTEND_STEP]


def test_collective_skew_arrival_wait_and_causes(tmp_path):
    """--collective-skew: two ranks' collectives paired by overlap; the late rank (longer attention) sets the arrival
    wait at the first collective, whose decomposition is its extra attention; at the second the late rank's longer
    stage-2 kernel is the cause; the chain spans the first collective's last arrival to the second's last end; each
    rank's step joins its batch line (lag 0) and its lateness follows its decode requests."""
    import datetime
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "expert dispatch", "kernel": "^coll1$"},
                      {"part": "routed experts", "kernel": "^st2$"}, {"part": "expert combine", "kernel": "^coll2$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "expert dispatch", "routed experts", "expert combine", "glue"], "default": "other",
            "anchor": "^prep$"}
    lay = {"Agent 1": [("prep", 0, 1), ("attn", 1, 11), ("coll1", 11, 41), ("st2", 41, 51), ("coll2", 51, 71)],
           "Agent 2": [("prep", 0, 1), ("attn", 1, 31), ("coll1", 31, 41), ("st2", 41, 66), ("coll2", 66, 71)]}
    ks = []
    t0 = 1_000_000_000
    for step in range(4):
        for agent, rows in lay.items():
            ks += [(t0 + step * 100_000 + a * 1000, t0 + step * 100_000 + b * 1000, n, agent) for n, a, b in rows]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    epoch = datetime.datetime(2026, 12, 5, tzinfo=datetime.timezone.utc).timestamp()
    log = tmp_path / "server.stderr.log"
    with open(log, "w") as f:
        for step in range(4):
            ts = datetime.datetime.fromtimestamp(epoch + 1 + step * 1e-4 - 5e-5, datetime.timezone.utc)
            for rank, running in ((0, 10), (1, 30)):
                f.write(f"[ts] {ts.strftime('%Y-%m-%dT%H:%M:%S.%fZ')}  INFO ts_control::batch_log: Decode batch. "
                        f"#dp-rank: {rank}, #running-req: {running}, avg_seq_len: 5.0, #queue-req: 0\n")
    res = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"), clock_offset=epoch,
                             rounds_log=str(log))
    g = {(x["collective"], x["layer_group"]): x for x in res["groups"]}
    c1 = g[("coll1", kc.SKEW_FIRST)]
    # 3 closed steps, one coll1 each: skew 20 us, late Agent 2; arrival wait (20 + 0) / 2 = 10 us per rank; the
    # min-duration split's wait (30 - 10 + 0) / 2 the same
    assert c1["instances"] == 3 and c1["late_rank"] == {"Agent 2": 3}
    assert c1["skew_us"]["p50"] == pytest.approx(20.0)
    assert c1["us_per_instance"]["arrival_wait"] == pytest.approx(10.0)
    assert c1["us_per_instance"]["peer_wait_min_duration"] == pytest.approx(10.0)
    assert c1["us_per_instance"]["last_arriver_duration"] == pytest.approx(10.0)
    # the first step's coll1 has no earlier collective: 2 decomposed instances, the late rank's extra attention
    d = c1["late_decomposition_us_per_instance"]
    assert c1["decomposed_instances"] == 2 and d["attention"] == pytest.approx(10.0)
    assert d["previous collective ends later"] == pytest.approx(0.0) and d["(sum = mean arrival wait)"] == pytest.approx(10.0)
    c2 = g[("coll2", kc.SKEW_FIRST)]
    assert c2["late_rank"] == {"Agent 2": 3} and c2["us_per_instance"]["arrival_wait"] == pytest.approx(7.5)
    assert c2["late_decomposition_us_per_instance"]["routed experts"] == pytest.approx(7.5)
    assert c2["sync_gap_us"]["p50"] == pytest.approx(5.0)
    ch = res["chains"][0]
    assert ch["last_arrival_to_last_end_us"] == pytest.approx(40.0) and ch["first_arrival_to_last_end_us"] == pytest.approx(60.0)
    causes = {(r["collective"], r["cause"]): r["ms_per_step"] for r in res["causes"]["decode-only"]["rows"]}
    # coll1: 10 us x 3 instances (scaled from the 2 decomposed) over 3 steps; coll2: 7.5 us
    assert causes[("coll1", "attention")] == pytest.approx(0.010)
    assert causes[("coll2", "routed experts")] == pytest.approx(0.0075)
    assert res["causes"]["decode-only"]["peer_wait_ms_per_step"] == pytest.approx(0.0175)
    pc = res["causes"]["decode-only"]["collectives_ms_per_step"]["coll1"]
    assert pc["launches"] == pytest.approx(1.0) and pc["last_arriver_duration"] == pytest.approx(0.010)
    assert pc["duration"] == pytest.approx(0.020) and pc["last_arrival_to_last_end"] == pytest.approx(0.010)
    rel = res["work_vs_lateness"][f"decode-only | coll1 | {kc.SKEW_FIRST}"]["log decode requests"]
    assert rel["pearson"] == pytest.approx(1.0) and rel["latest_rank_has_most"] == rel["steps"] == 3
    # lateness +-10 us against decode requests +-10: 1 us per request; spread 20
    assert rel["us_lateness_per_unit"] == pytest.approx(1.0) and rel["max_minus_min_mean"] == pytest.approx(20.0)
    assert res["log_check"]["Agent 1"]["line_kind_matches_step_type"] == res["log_check"]["Agent 1"]["steps"] == 3
    md = "\n".join(kc.skew_markdown(res))
    assert "coll1" in md and "peer wait" in md
    # the command line: the same result as JSON, the tables printed
    sp, sj = tmp_path / "parts.json", tmp_path / "skew.json"
    sp.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts", str(sp),
                          "--collective-skew", "--skew-collective", "coll1=^coll1$", "--skew-collective", "coll2=^coll2$",
                          "--skew-json", str(sj)], check=True, capture_output=True, text=True).stdout
    doc = json.loads(sj.read_text())
    assert doc["collectives"] == ["coll1=^coll1$", "coll2=^coll2$"] and doc["log_lag"] is None
    assert {(x["collective"], x["instances"]) for x in doc["groups"]} == {("coll1", 3), ("coll2", 3)}
    assert "| decode-only | coll1 |" in out


def test_per_rank_ending_collective_books_its_excess_to_its_own_part(tmp_path):
    """PER_RANK_END_RULE: a fused launch that ends per rank ('fused', the parts file's collective_per_rank_end, as Gluon
    Petit's MegaMoEStage12 after the rank's own stage two) books only its arrival wait as peer wait and its after-arrival
    excess (the late, busy rank's longer own compute) to its own part, in --trace and --collective-skew alike; a
    collective that ends together ('comb', as MegaMoECombine) keeps the min-duration split, which there equals the
    arrival wait; part + peer wait is unchanged per rank. parts-ts-dp8ep8.json flags MegaMoEStage12 only;
    parts-vllm-dep8.json flags nothing (moe_fused_ep combines in its own launch and ends together)."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "expert dispatch", "kernel": "^fused$"},
                      {"part": "expert combine", "kernel": "^comb$"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "expert dispatch", "expert combine", "glue"], "default": "other", "anchor": "^prep$",
            "collective_kernel": "^fused$|^comb$", "collective_per_rank_end": "^fused$"}
    # us in the step: Agent 2 arrives 10 us late at 'fused' and its own stage two runs 20 us longer; both meet at 'comb',
    # which ends together at 81
    lay = {"Agent 1": [("prep", 0, 1), ("attn", 1, 11), ("fused", 11, 41), ("comb", 41, 81)],
           "Agent 2": [("prep", 0, 1), ("attn", 1, 21), ("fused", 21, 71), ("comb", 71, 81)]}
    ks = []
    t0 = 1_000_000_000
    for step in range(4):
        for agent, rows in lay.items():
            ks += [(t0 + step * 100_000 + a * 1000, t0 + step * 100_000 + b * 1000, n, agent) for n, a, b in rows]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    parts = {}
    for label, sp in (("per rank", spec), ("min duration", {k: v for k, v in spec.items() if k != "collective_per_rank_end"})):
        res = kc.trace_windows([str(p)], sp)
        parts[label] = {w["agent"]: w["by_type"]["decode-only"]["parts"] for w in res["windows"]}
    # 3 closed steps. Per rank: fused arrival wait 10 / 0 us, its min-duration wait 0 / 20 us; comb's wait 30 / 0 us both ways
    a1, a2 = parts["per rank"]["Agent 1"], parts["per rank"]["Agent 2"]
    assert a1[kc.PEER_WAIT] == pytest.approx(3 * 0.040) and a1["expert dispatch"] == pytest.approx(3 * 0.020)
    assert a2.get(kc.PEER_WAIT, 0.0) == pytest.approx(0.0) and a2["expert dispatch"] == pytest.approx(3 * 0.050)
    assert a1["expert combine"] == a2["expert combine"] == pytest.approx(3 * 0.010)
    b1, b2 = parts["min duration"]["Agent 1"], parts["min duration"]["Agent 2"]
    assert b1[kc.PEER_WAIT] == pytest.approx(3 * 0.030) and b2[kc.PEER_WAIT] == pytest.approx(3 * 0.020)
    assert b2["expert dispatch"] == pytest.approx(3 * 0.030)
    for agent in ("Agent 1", "Agent 2"):
        x, y = parts["per rank"][agent], parts["min duration"][agent]
        assert x["expert dispatch"] + x.get(kc.PEER_WAIT, 0.0) == pytest.approx(y["expert dispatch"] + y.get(kc.PEER_WAIT, 0.0))
        assert x["expert combine"] == pytest.approx(y["expert combine"])
    # the skew: per instance fused's min-duration wait (0 + 20) / 2 = 10 us, its arrival wait (10 + 0) / 2 = 5 us booked,
    # 5 us to its own part; comb's (30 + 0) / 2 = 15 us either way and no per-rank-ending key
    res = kc.collective_skew([str(p)], spec, ("fused=^fused$", "comb=^comb$"))
    g = {x["collective"]: x for x in res["groups"]}
    f, c = g["fused"], g["comb"]
    assert f["instances"] == 3 and f["us_per_instance"]["arrival_wait"] == pytest.approx(5.0)
    assert f["us_per_instance"]["peer_wait_min_duration"] == pytest.approx(5.0)
    assert f["ms_per_rank_step"]["peer_wait_after_arrival"] == pytest.approx(0.0)
    assert f["per_rank_end"] == dict(instances=3, own_part_excess_ms_per_rank_step=pytest.approx(0.005),
                                     own_part_excess_us_per_instance=pytest.approx(5.0))
    assert "per_rank_end" not in c and c["us_per_instance"]["peer_wait_min_duration"] == pytest.approx(15.0)
    cs = res["causes"]["decode-only"]
    assert cs["peer_wait_ms_per_step"] == pytest.approx(0.020)
    assert cs["collectives_ms_per_step"]["fused"]["own_part_excess"] == pytest.approx(0.005)
    assert "own_part_excess" not in cs["collectives_ms_per_step"]["comb"]
    sp = kc.skew_cause_split(res, {"decode-only": 1.0})
    assert sp["types"]["decode-only"]["own_part_excess"] == pytest.approx(0.005) and sp["types"]["decode-only"]["peer_wait"] == pytest.approx(0.020)
    md = "\n".join(kc.skew_markdown(res) + kc.skew_cause_markdown(sp))
    assert "Per-rank-ending launches" in md and "| decode-only | fused |" in md and "own part" in md
    old = kc.collective_skew([str(p)], {k: v for k, v in spec.items() if k != "collective_per_rank_end"},
                             ("fused=^fused$", "comb=^comb$"))
    og = {x["collective"]: x for x in old["groups"]}
    assert og["fused"]["us_per_instance"]["peer_wait_min_duration"] == pytest.approx(10.0) and "per_rank_end" not in og["fused"]
    assert old["causes"]["decode-only"]["peer_wait_ms_per_step"] == pytest.approx(0.025)
    assert "Per-rank-ending" not in "\n".join(kc.skew_markdown(old))
    assert "own_part_excess" not in kc.skew_cause_split(old, {"decode-only": 1.0})["hour_share"]
    # the parts files: TokenSpeed's MegaMoEStage12 alone ends per rank; vLLM's fused launch ends together
    ts = re.compile(kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))["collective_per_rank_end"])
    assert ts.search("MegaMoEStage12")
    assert not any(ts.search(n) for n in ("MegaMoEStage1", "MegaMoEStage12Combine", "MegaMoECombine", "MegaMoECombineResidual"))
    assert "collective_per_rank_end" not in kc.read_parts(os.path.join(HERE, "parts-vllm-dep8.json"))


def test_per_rank_ending_collective_pairs_with_its_own_symbol(tmp_path):
    """PER_RANK_END_RULE in --trace: a per-rank-ending launch ('fused') pairs only with the peers' launches of its own
    symbol. Here both collectives are one part (as the DSpark draft books MegaMoEStage12 and MegaMoECombine), and the
    late rank's 'fused' ends 10 us from the early rank's 'comb' but 30 us from its 'fused': paired by the nearest end
    of the part it would take the early rank's 'comb' start as the last arrival and book 20 us of its own compute as
    peer wait."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "DSpark draft", "kernel": "^(fused|comb)$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "DSpark draft", "glue"], "default": "other", "anchor": "^prep$",
            "collective_kernel": "^fused$|^comb$", "collective_per_rank_end": "^fused$"}
    lay = {"Agent 1": [("prep", 0, 1), ("attn", 1, 11), ("fused", 11, 41), ("comb", 41, 81)],
           "Agent 2": [("prep", 0, 1), ("attn", 1, 21), ("fused", 21, 71), ("comb", 71, 81)]}
    ks = []
    t0 = 1_000_000_000
    for step in range(4):
        for agent, rows in lay.items():
            ks += [(t0 + step * 100_000 + a * 1000, t0 + step * 100_000 + b * 1000, n, agent) for n, a, b in rows]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], spec)
    parts = {w["agent"]: w["by_type"]["decode-only"]["parts"] for w in res["windows"]}
    # 3 closed steps: Agent 1 waits 10 us at 'fused' (arrival) and 30 us at 'comb'; Agent 2 arrives last and waits 0
    assert parts["Agent 1"][kc.PEER_WAIT] == pytest.approx(3 * 0.040)
    assert parts["Agent 2"].get(kc.PEER_WAIT, 0.0) == pytest.approx(0.0)
    assert parts["Agent 2"]["DSpark draft"] == pytest.approx(3 * 0.060)


def test_part_tables_show_the_traced_lds_as_static_and_the_joined_total():
    """analyze_trace.py LDS_RULE: a trace row's LDS is the descriptor's static size (0 for the Gluon selected attention,
    whose 100,352 B are dynamic); the table shows the joined total when --kernel-lds names the kernel, else the static
    size marked 's', and a step_kernels.csv of an older analyze_trace.py (lds_bytes only) is read as static."""
    lds_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "profiling", "fixtures", "lds",
                           "triton-cache")
    lds = kc.ANALYZE_TRACE.kernel_lds([lds_dir])
    assert lds == {"gluon_dsv41_selected_attention_gfx950": 100352}

    def rows(old):
        out = []
        for i, (name, static) in enumerate((("gluon_dsv41_selected_attention_gfx950", "0"), ("Cijk_gemm", "43008"))):
            r = dict(kernel=name, part="p", dur_us=10.0, offset_us=20.0 * i, gap_us=0.0, grid_wg="300", wg_size="256",
                     vgpr="64")
            r.update({"lds_bytes": static} if old else {"lds_static_bytes": static, "lds_bytes": ""})
            out.append(r)
        return out

    for old in (False, True):
        for joined in (None, lds):
            _totals, summary, table = kc.part_tables(rows(old), ["p"], 0.0, 256, None, joined)
            by = {t["kernel"]: t for t in table}
            attn = by["gluon_dsv41_selected_attention_gfx950"]
            assert (attn["lds_static_bytes"], by["Cijk_gemm"]["lds_static_bytes"]) == (0, 43008)
            assert attn["lds_bytes"] == (100352 if joined else None)
            assert by["Cijk_gemm"]["lds_bytes"] is None
            md = "\n".join(kc.parts_markdown(_totals, summary, table, ["p"]))
            assert ("| 100352 |" if joined else "| 0s |") in md and "| 43008s |" in md
            assert "Ns is the trace's static LDS only (dynamic not traced" in md


def _windows_side(windows):
    """A --trace-json-like result: windows = [(index, output_tokens, prefill_tokens, {type: (steps, wall, {part: ms})})]
    on one agent, aggregated over the profiling phase with --work-source client-log."""
    ws = []
    for i, out, pre, types in windows:
        by = {t: dict(steps=n, wall_ms=wall, busy_ms=wall, idle_ms=0.0, kernel_ms=sum(parts.values()), parts=dict(parts))
              for t, (n, wall, parts) in types.items()}
        ws.append(dict(agent="Agent 1", window_index=i, steps_span_s=1.0, by_type=by, symbols={},
                       aiperf=dict(output_tokens=out, output_tokens_by_phase={"profiling": out}),
                       rounds={"0": dict(prefill_tokens_est=pre)}))
    res = {"windows": ws}
    ag = res["aggregate"] = kc.trace_aggregate(res, "profiling")
    ag["work_source"] = "client-log"
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=ag["prefill_tokens"])
    return res


def test_compare_windows_and_verdict():
    """--compare-windows: the last side's excess share per part in each window alone (a window without a decode-only
    step skipped), with SD and range; --compare-verdict: holds within max(window SD, min pp) at the same top-3 rank."""
    ref = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 100.0, {"a": 50.0, "b": 50.0}),
                                               "prefill-carrying": (10, 200.0, {"a": 100.0, "b": 100.0})})])
    mid = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 150.0, {"a": 100.0, "b": 50.0}),
                                               "prefill-carrying": (10, 250.0, {"a": 150.0, "b": 100.0})})])
    # window 0: a's decode 10 ms a step (ref 5) on 1000 output tokens: (20 - 10) ms/1k x 1k = 10 ms excess of 300 ms
    # window 1: a's decode 12 ms a step; window 2 has no decode-only step (skipped)
    x = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 150.0, {"a": 100.0, "b": 50.0}),
                                             "prefill-carrying": (10, 150.0, {"a": 100.0, "b": 50.0})}),
                       (1, 1000.0, 1000.0, {"decode-only": (10, 170.0, {"a": 120.0, "b": 50.0}),
                                             "prefill-carrying": (10, 170.0, {"a": 120.0, "b": 50.0})}),
                       (2, 1000.0, 1000.0, {"prefill-carrying": (10, 170.0, {"a": 120.0, "b": 50.0})})])
    sides = [("ref", ref), ("mid", mid), ("x", x)]
    cmp = kc.compare_traces(sides)
    cw = kc.compare_windows(sides)
    assert cw["windows"] == [0, 1] and cw["skipped"] == [2]
    a = cw["parts"]["a"]["decode_share"]
    # w0: decode (200 - 100 ms/1k) x 1k = 100 ms over 300 ms; w1: (240 - 100) x 1k = 140 over 340
    assert cw["parts"]["a"]["per_window"]["0"]["decode_share"] == pytest.approx(100.0 / 300.0)
    assert cw["parts"]["a"]["per_window"]["1"]["decode_share"] == pytest.approx(140.0 / 340.0)
    assert a["range"] == pytest.approx(140.0 / 340.0 - 100.0 / 300.0)
    assert a["sd"] == pytest.approx(a["range"] / 2)
    assert kc.TOTAL_ROW in cw["parts"]
    by = {r["part"]: r for r in cmp["rows"]}
    e = by["a"]["excess_by_side"]["mid"]
    assert e["decode_share"] == pytest.approx(100.0 / 400.0) and e["prefill_share"] == pytest.approx(0.0)
    assert e["share"] == pytest.approx(e["decode_share"] + e["prefill_share"])
    v = kc.compare_verdict(cmp, cw, "mid", "x", min_pp=2.0)
    rows = {r["part"]: r for r in v["rows"]}
    # prefill: ref 50 ms/1k, x 0 in both windows: -50 ms; the total share is decode + prefill
    assert cw["parts"]["a"]["per_window"]["0"]["share"] == pytest.approx((100.0 - 50.0) / 300.0)
    assert rows["a"]["tolerance"] == pytest.approx(max(cw["parts"]["a"]["share"]["sd"], 0.02))
    assert rows["a"]["verdict"] == ("holds" if abs(rows["a"]["delta"]) <= rows["a"]["tolerance"] else "changed")
    assert rows["a"]["rank_prev"] == 1 and rows[kc.TOTAL_ROW]["rank_prev"] is None
    assert "**" in "\n".join(kc.compare_verdict_markdown(v)) and "w0" in "\n".join(kc.compare_windows_markdown(cw))


def test_compare_verdict_spread_se():
    """--verdict-spread se: the tolerance is the standard error of the window mean (the window SD / sqrt(the windows
    compare_windows kept)); a change above the SE but within the SD is changed under se and holds under sd. The sd
    markdown keeps its columns; the se markdown adds the SD and the window count."""
    ref = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 100.0, {"a": 50.0, "b": 50.0}),
                                               "prefill-carrying": (10, 100.0, {"a": 50.0, "b": 50.0})})])
    # one window: a's decode-only ms over 10 steps beside b's 50 ms, and a Mix round without a (a's prefill below ref's)
    w = lambda i, ms: (i, 1000.0, 1000.0, {"decode-only": (10, 50.0 + ms, {"a": ms, "b": 50.0}),
                                          "prefill-carrying": (10, 50.0, {"a": 0.0, "b": 50.0})})
    # mid: one window, a's excess share -25.0 %; x: windows of a's excess share -25.0 / -11.1 / -25.0 / -11.1 % (SD
    # 6.9 pp, SE over 4 windows 3.5 pp) and window 4 without a decode-only step (skipped, not counted); the whole of x
    # (window 4's prefill included) is -30.1 %: a change of -5.1 pp
    mid = _windows_side([w(0, 60.0)])
    x = _windows_side([w(0, 60.0), w(1, 80.0), w(2, 60.0), w(3, 80.0),
                       (4, 1000.0, 1000.0, {"prefill-carrying": (10, 50.0, {"a": 0.0, "b": 50.0})})])
    sides = [("ref", ref), ("mid", mid), ("x", x)]
    cmp = kc.compare_traces(sides)
    cw = kc.compare_windows(sides)
    assert cw["windows"] == [0, 1, 2, 3] and cw["skipped"] == [4]
    st = cw["parts"]["a"]["share"]
    assert st["n"] == 4
    sd = kc.compare_verdict(cmp, cw, "mid", "x", min_pp=0.0, spread="sd")
    se = kc.compare_verdict(cmp, cw, "mid", "x", min_pp=0.0, spread="se")
    rsd = {r["part"]: r for r in sd["rows"]}
    rse = {r["part"]: r for r in se["rows"]}
    a_sd, a_se = rsd["a"], rse["a"]
    assert a_se["spread"] == pytest.approx(st["sd"] / 2.0) and a_se["sd"] == pytest.approx(st["sd"])
    assert a_se["windows"] == 4 and a_se["tolerance"] == pytest.approx(st["sd"] / 2.0)
    assert a_sd["spread"] == pytest.approx(st["sd"]) and "windows" not in a_sd and "sd" not in a_sd
    # the change exceeds the SE but not the SD, at the same rank
    assert a_se["delta"] == pytest.approx(-0.3013698630136986 + 0.25) and st["sd"] == pytest.approx(0.25 / 3.6)
    assert a_se["spread"] < abs(a_se["delta"]) <= st["sd"] and a_se["same_rank"]
    assert a_sd["verdict"] == "holds" and a_se["verdict"] == "changed"
    # the total row is judged with its own SE over the same windows
    tot = cw["parts"][kc.TOTAL_ROW]["share"]
    assert rse[kc.TOTAL_ROW]["windows"] == 4
    assert rse[kc.TOTAL_ROW]["spread"] == pytest.approx(tot["sd"] / 2.0)
    # min_pp still floors the tolerance
    se2 = {r["part"]: r for r in kc.compare_verdict(cmp, cw, "mid", "x", min_pp=100.0, spread="se")["rows"]}
    assert se2["a"]["tolerance"] == pytest.approx(1.0) and se2["a"]["verdict"] == "holds"
    md_sd, md_se = kc.compare_verdict_markdown(sd), kc.compare_verdict_markdown(se)
    assert "| window sd (pp) | tolerance (pp) |" in md_sd[2] and md_sd[3] == "|" + "---|" * 8
    assert "| window SD (pp) | windows | SE (pp) | tolerance (pp) |" in md_se[2] and md_se[3] == "|" + "---|" * 10
    assert "SE = window SD / sqrt(windows)" in md_se[0]
    row_a = next(line for line in md_se if line.startswith("| a |"))
    assert row_a.count("|") == 11 and f"| {100 * st['sd']:.1f} | 4 | {100 * st['sd'] / 2.0:.1f} |" in row_a
    assert row_a.endswith("**changed** |")


def test_compare_verdict_against_the_reference(tmp_path):
    """--compare-verdict naming the reference: each part of the last side holds when its own excess share is within
    max(window spread, min pp), with no rank condition (rank_prev and same_rank None); its within flags, tolerances and
    excess shares are those of naming the reference's trace twice (a middle side "ref0") and judging against that copy,
    its verdict that copy's within flag. The markdown has no reference columns. The CLI takes the reference as PREV,
    with two sides too, and still refuses a label that is not a side before the last."""
    ref = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 100.0, {"a": 50.0, "b": 50.0, "c": 10.0}),
                                               "prefill-carrying": (10, 200.0, {"a": 100.0, "b": 100.0, "c": 10.0})})])
    w = lambda i, am, bm: (i, 1000.0, 1000.0, {"decode-only": (10, am + bm + 10.0, {"a": am, "b": bm, "c": 10.0}),
                                              "prefill-carrying": (10, 2 * am + bm + 10.0, {"a": 2 * am, "b": bm, "c": 10.0})})
    x = _windows_side([w(0, 100.0, 50.5), w(1, 120.0, 51.0), w(2, 90.0, 50.0)])
    for spread in ("sd", "range", "se"):
        cmp = kc.compare_traces([("ref", ref), ("x", x)])
        cw = kc.compare_windows([("ref", ref), ("x", x)])
        v = kc.compare_verdict(cmp, cw, "ref", "x", min_pp=2.0, spread=spread)
        twice = [("ref", ref), ("ref0", ref), ("x", x)]
        cmp0, cw0 = kc.compare_traces(twice), kc.compare_windows(twice)
        v0 = kc.compare_verdict(cmp0, cw0, "ref0", "x", min_pp=2.0, spread=spread)
        assert v["against_reference"] and "against_reference" not in v0
        rows, rows0 = {r["part"]: r for r in v["rows"]}, {r["part"]: r for r in v0["rows"]}
        assert set(rows) == set(rows0) and kc.TOTAL_ROW in rows
        for p, r in rows.items():
            r0 = rows0[p]
            assert r["within"] == r0["within"] and r["tolerance"] == pytest.approx(r0["tolerance"])
            assert r["delta"] == pytest.approx(r0["delta"]) and r["delta"] == pytest.approx(r["last"]["share"])
            assert r["prev"] == dict(decode_share=0.0, prefill_share=0.0, share=0.0)
            assert r["same_rank"] is None and r["rank_prev"] is None
            assert r["verdict"] == ("holds" if r["within"] else "changed")
        # the copy's ranks are all ties, so its rank condition could only flip parts by sort order
        assert {r["verdict"] for r in rows.values()} == {"holds", "changed"}
        md = kc.compare_verdict_markdown(v)
        assert md[0].startswith("x against the reference ref: holds = |excess share| within max(")
        assert "no rank condition" in md[0] and "| ref " not in md[2] and md[3].count("---|") == md[2].count("|") - 1
        assert all(line.count("|") == md[2].count("|") for line in md[4:])
    # the CLI: the reference as PREV with two sides; a label that is not a side before the last is refused
    rp, xp = tmp_path / "ref.json", tmp_path / "x.json"
    rp.write_text(json.dumps(ref))
    xp.write_text(json.dumps(x))
    run = lambda *extra: subprocess.run(
        [sys.executable, os.path.join(HERE, "kernel_components.py"), "--compare-traces", f"ref={rp}",
         "--compare-traces", f"x={xp}", "--compare-windows", *extra], capture_output=True, text=True)
    done = run("--compare-verdict", "ref")
    assert done.returncode == 0, done.stderr
    assert "x against the reference ref: holds = |excess share|" in done.stdout
    bad = run("--compare-verdict", "x")
    assert bad.returncode == 2 and "not the reference or a side between it and the last" in bad.stderr


def test_excess_units_fixed_basis():
    """--excess-units: each part's excess as (side - reference) ms per 1k of each kind with its window mean, SD and SE,
    and the fixed-mix share at a basis: at the last side's own basis the fixed-mix share is compare_traces' excess
    share; at another basis it is that excess re-weighted by the basis's work over the basis's rank time, not moved by
    the side's other parts. The min_pp tolerance in ms per 1k is min_pp x rank time / tokens, scaled by F; a part above
    it scaled to it keeps its decode / prefill split. compare_windows without a basis is unchanged."""
    ref = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 100.0, {"a": 50.0, "b": 50.0}),
                                               "prefill-carrying": (10, 200.0, {"a": 100.0, "b": 100.0})})])
    w = lambda i, am, bm: (i, 1000.0, 1000.0, {"decode-only": (10, am + bm, {"a": am, "b": bm}),
                                              "prefill-carrying": (10, 2 * am + bm, {"a": 2 * am, "b": bm})})
    x = _windows_side([w(0, 100.0, 50.0), w(1, 120.0, 50.0)])
    # the same part a, with b three times slower: a's per-1k excess is unchanged, its own-rank-time share falls
    y = _windows_side([w(0, 100.0, 150.0), w(1, 120.0, 150.0)])
    sides_x, sides_y = [("ref", ref), ("x", x)], [("ref", ref), ("y", y)]
    cx, cy = kc.compare_traces(sides_x), kc.compare_traces(sides_y)
    sx = cx["sides"][-1]
    basis = (sx["out"], sx["pre_tok"], sx["wall"])
    plain = kc.compare_windows(sides_x)
    assert "fixed_mix_share" not in plain["parts"]["a"] and "fixed_mix_share" not in plain["parts"]["a"]["per_window"]["0"]
    cwx, cwy = kc.compare_windows(sides_x, None, basis), kc.compare_windows(sides_y, None, basis)
    assert cwx["parts"]["a"]["share"] == plain["parts"]["a"]["share"]
    ux = kc.excess_units(cx, cwx, basis, min_pp=2.0, scales=(1.0, 0.5))
    uy = kc.excess_units(cy, cwy, basis, min_pp=2.0, scales=(1.0, 0.5))
    rx = {r["part"]: r for r in ux["rows"]}
    ry = {r["part"]: r for r in uy["rows"]}
    ax = {r["part"]: r for r in cx["rows"]}["a"]
    ay = {r["part"]: r for r in cy["rows"]}["a"]
    assert rx["a"]["units"]["fixed_mix_share"] == pytest.approx(ax["excess_share"])
    # y's a: the same per-1k excess, so the same fixed-mix share at x's basis, while its own share is smaller
    for k in kc.UNIT_KEYS:
        assert ry["a"]["units"][k] == pytest.approx(rx["a"]["units"][k])
    assert ay["excess_share"] < ax["excess_share"]
    d = rx["a"]["units"]["decode_excess_ms_per_1k"]
    assert d == pytest.approx(ax["x"]["decode_ms_per_1k_output"] - ax["ref"]["decode_ms_per_1k_output"])
    # per window: the window's per-1k figure minus the reference's; SE = SD / sqrt(2)
    pw = cwx["parts"]["a"]["per_window"]
    win = rx["a"]["window"]["decode_excess_ms_per_1k"]
    vals = [pw["0"]["decode_excess_ms_per_1k"], pw["1"]["decode_excess_ms_per_1k"]]
    assert win["mean"] == pytest.approx(sum(vals) / 2) and win["sd"] == pytest.approx(abs(vals[1] - vals[0]) / 2)
    assert win["se"] == pytest.approx(win["sd"] / 2 ** 0.5)
    t = ux["tolerance"]
    assert t[1.0]["decode_ms_per_1k"] == pytest.approx(0.02 * sx["wall"] / sx["out"] * 1e3)
    assert t[0.5]["prefill_ms_per_1k"] == pytest.approx(0.5 * 0.02 * sx["wall"] / sx["pre_tok"] * 1e3)
    a = rx["a"]["at_tolerance"]
    fm = rx["a"]["units"]["fixed_mix_share"]
    assert fm > 0.02
    assert a["decode_excess_ms_per_1k"] == pytest.approx(d * 0.02 / fm)
    assert a["decode_target_ms_per_1k"] == pytest.approx(ax["ref"]["decode_ms_per_1k_output"] + d * 0.02 / fm)
    assert (a["decode_excess_ms_per_1k"] * basis[0] + a["prefill_excess_ms_per_1k"] * basis[1]) / 1e3 / basis[2] == pytest.approx(0.02)
    tot = rx[kc.TOTAL_ROW]["units"]["fixed_mix_share"]
    assert tot == pytest.approx(sum(r["excess_share"] for r in cx["rows"]))
    md = "\n".join(kc.excess_units_markdown(ux))
    assert "fixed-mix share %" in md and "| 0.5000 |" in md and "last side decode target" in md


def test_ts_dp8ep8_main_head_before_draft_norm():
    """TokenSpeed main (traced at 4bd8be75): the target's final norm is fused into its last mHC collapse, so the LM head,
    argmax, chain verify and _apply_stop_conditions_kernel run inside the target region and _reference_rmsnorm_kernel
    is the DSpark draft's norm. The stop conditions end the target: the trailing seam and the verification are the head
    (sampling+verification), the draft's norm, layers and Petit launches are the DSpark draft, and every target layer
    keeps its sparse MLA row."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    rules, default, _ = kc.load_parts(spec)
    head = ["compute_position_kernel", "_prep_tape_kernel", "_vocab_shard_embedding_kernel", "_mhc_init_kernel"]
    layers = [ts_dp8ep8_main_layer(p) for p in PREFILL_MAIN]
    target = layers[0] + ["gluon_mhc_post_gfx950"] + layers[1]
    verify = ["gluon_mhc_post_gfx950", "gluon_mhc_apply_pre_gfx950", "Cijk_Alik_Bljk_BBS_lm_head", "gluon_argmax_gfx950",
              "_verify_chain_target_sampled_kernel", "_write_synthetic_outputs", "_apply_stop_conditions_kernel"]
    draft = ["_dspark_anchors_kernel", "gluon_mm_mxfp8_gfx950", "_reference_rmsnorm_kernel", "_dspark_rows_kernel",
             "gluon_dsv41_dense_prefill_sparse_k32_gfx950", "MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine",
             "_block_step_kernel", "_commit_ngram"]
    rows = kc.assign_parts(kc.classify_by_parts(_rows(head + target + verify + draft), spec), rules, default)
    n0 = len(head) + len(target)
    # the mHC collapse keeps the parts file's norms rule, as the seam before the final norm does in the older order
    assert [r["part"] for r in rows[n0:n0 + len(verify)]] == ["norms+elementwise"] * 2 + ["sampling+verification"] * 5
    assert {r["component"] for r in rows[n0:n0 + len(verify)]} == {"head + sampling/accept glue"}
    assert [r["part"] for r in rows[n0 + len(verify):]] == ["DSpark draft"] * len(draft)
    assert sorted({r["layer"] for r in rows if r["layer"] >= 0}) == [0, 1]
    assert "other" not in [r["part"] for r in rows]
    # the older order (final norm, head, stop conditions, draft) is unchanged by the rule
    old = head + target + ["gluon_mhc_post_gfx950", "_reference_rmsnorm_kernel", "Cijk_Alik_Bljk_BBS_lm_head",
                           "_apply_stop_conditions_kernel"] + draft[:2] + draft[3:]
    rows = kc.assign_parts(kc.classify_by_parts(_rows(old), spec), rules, default)
    assert {r["component"] for r in rows[n0:n0 + 4]} == {"head + sampling/accept glue"}
    assert [r["part"] for r in rows[n0 + 2:n0 + 4]] == ["sampling+verification"] * 2
    assert [r["part"] for r in rows[n0 + 4:]] == ["DSpark draft"] * (len(draft) - 1)


def test_compare_kernels_decode_decomposition():
    """--compare-kernels: a part's kernels per step type with dispatches per rank-step, and its decode ms per 1k output
    tokens decomposed into decode-only dispatches per rank-step x us per dispatch / output tokens per rank-step, the
    later side's factors as ratios to the reference's that multiply to the per-1k ratio."""
    def side(dec_steps, pre_steps, out_tok, syms):
        return {"aggregate": {"by_type": {"decode-only": {"steps": dec_steps}, "prefill-carrying": {"steps": pre_steps}},
                              "attribution": {"decode_steps": dec_steps, "prefill_steps": pre_steps,
                                              "output_tokens": out_tok, "rows": []},
                              "symbols": [dict(step_type=t, part=p, kernel=k, dispatches=n, total_ms=ms,
                                               us_per_dispatch=1e3 * ms / n) for t, p, k, n, ms in syms]}}
    # reference: 10 decode-only steps of 4 calls (3 at 50 us, 1 at 20 us), 10 prefill-carrying steps, 2,000 tokens
    ref = side(10, 10, 2000.0, [("decode-only", "attention", "a_x", 30, 1.5), ("decode-only", "attention", "a", 10, 0.2),
                                ("prefill-carrying", "attention", "p", 5, 5.0), ("decode-only", "other", "o", 9, 9.0)])
    # x: 20 decode-only steps of 4 calls at 400 us, 5 prefill-carrying steps, 2,500 tokens
    x = side(20, 5, 2500.0, [("decode-only", "attention", "sel", 80, 32.0)])
    ck = kc.compare_kernels([("ref", ref), ("x", x)], ["attention"])
    r, s = ck[0]["sides"]
    assert [k["kernel"] for k in r["kernels"]] == ["a_x", "a", "p"]
    assert r["kernels"][0]["per_rank_step"] == pytest.approx(3.0) and r["kernels"][2]["per_rank_step"] == pytest.approx(0.5)
    assert r["decode_dispatches_per_step"] == pytest.approx(4.0) and r["decode_us_per_dispatch"] == pytest.approx(42.5)
    assert r["decode_ms_per_step"] == pytest.approx(0.17) and r["output_tokens_per_rank_step"] == pytest.approx(100.0)
    assert r["decode_ms_per_1k_output"] == pytest.approx(1.7)
    assert s["decode_ms_per_step"] == pytest.approx(1.6) and s["output_tokens_per_rank_step"] == pytest.approx(100.0)
    q = s["ratio_to_reference"]
    assert q["dispatches_per_step"] == pytest.approx(1.0) and q["us_per_dispatch"] == pytest.approx(400 / 42.5)
    assert q["tokens_per_step_inverse"] == pytest.approx(1.0)
    assert q["ms_per_1k"] == pytest.approx(q["dispatches_per_step"] * q["us_per_dispatch"] * q["tokens_per_step_inverse"])
    md = "\n".join(kc.compare_kernels_markdown(ck))
    assert "| ref | decode-only | `a_x` | 30 | 3.00 | 1.5 | 50.0 |" in md and "ms per 1k x9.412" in md


def test_part_roles_per_kernel_and_role_shares():
    """--part-roles: a part's kernels per side with dispatches per rank-step of their step type, and per --role
    (first match wins, else 'other') the decode share (decode-only ms + prefill-carrying steps x the decode-only mean)
    and the prefill share (the rest, not clamped) per 1k output / prefill tokens; the roles add up to the part."""
    by = {"decode-only": dict(steps=10, wall_ms=1000.0, idle_ms=0.0, parts={"idx": 100.0}),
          "prefill-carrying": dict(steps=5, wall_ms=1000.0, idle_ms=0.0, parts={"idx": 300.0})}
    syms = [dict(step_type="decode-only", part="idx", kernel="score_a", dispatches=40, total_ms=60.0, us_per_dispatch=1500.0),
            dict(step_type="decode-only", part="idx", kernel="select_b", dispatches=20, total_ms=30.0, us_per_dispatch=1500.0),
            dict(step_type="decode-only", part="idx", kernel="misc", dispatches=10, total_ms=10.0, us_per_dispatch=1000.0),
            dict(step_type="prefill-carrying", part="idx", kernel="score_a", dispatches=5, total_ms=250.0, us_per_dispatch=50000.0),
            dict(step_type="prefill-carrying", part="idx", kernel="select_b", dispatches=5, total_ms=50.0, us_per_dispatch=10000.0),
            dict(step_type="decode-only", part="attention", kernel="attn", dispatches=10, total_ms=5.0, us_per_dispatch=500.0)]
    ag = {"windows": [0], "by_type": by, "output_tokens": 1000.0, "prefill_tokens": 10000.0, "symbols": syms,
          "work_source": "client-log"}
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=10000.0)
    pr = kc.part_roles([("x", {"aggregate": ag})], "idx", [("scoring", "^score"), ("select", "select")])
    s = pr["sides"][0]
    assert [k["kernel"] for k in s["kernels"]] == ["score_a", "select_b", "misc", "score_a", "select_b"]
    assert s["kernels"][0]["per_rank_step"] == pytest.approx(4.0) and s["kernels"][3]["per_rank_step"] == pytest.approx(1.0)
    r = {x["role"]: x for x in s["roles"]}
    assert list(r) == ["scoring", "select", "other"]
    # scoring: 6 ms per decode step; decode share 60 + 5 x 6 = 90 ms -> 90 ms per 1k output; prefill 250 - 30 = 220
    assert r["scoring"]["decode_ms_per_step"] == pytest.approx(6.0)
    assert r["scoring"]["decode_ms_per_1k_output"] == pytest.approx(90.0)
    assert r["scoring"]["prefill_ms_per_1k_prefill"] == pytest.approx(22.0)
    assert r["other"]["prefill_share_ms"] == pytest.approx(-5.0)  # not clamped
    part = {x["part"]: x for x in ag["attribution"]["rows"]}["idx"]
    assert sum(x["decode_share_ms"] for x in s["roles"]) == pytest.approx(part["decode_share_ms"])
    assert sum(x["prefill_share_ms"] for x in s["roles"]) == pytest.approx(part["prefill_share_ms"])
    md = "\n".join(kc.part_roles_markdown(pr))
    assert "| decode-only | scoring | `score_a` | 40 | 4.00 | 60.0 | 1500.0 |" in md
    assert "| scoring | 6.0000 | 90.0 | 220.0 | 90.000 | 22.000 |" in md


def test_part_roles_and_compare_kernels_name_the_unlisted_time():
    """The aggregate keeps each window's largest kernels only: --part-roles gives the part's time outside that list as
    its own role, so the roles add up to the part's attribution row, and leaves a prefill-only step's kernels out of the
    shares as trace_attribution does; --compare-kernels states the decode-only ms its figures leave out."""
    by = {"decode-only": dict(steps=10, wall_ms=1000.0, idle_ms=0.0, parts={"idx": 110.0}),
          "prefill-carrying": dict(steps=5, wall_ms=1000.0, idle_ms=0.0, parts={"idx": 320.0}),
          "prefill-only": dict(steps=2, wall_ms=500.0, idle_ms=0.0, parts={"idx": 40.0})}
    syms = [dict(step_type="decode-only", part="idx", kernel="score_a", dispatches=40, total_ms=60.0, us_per_dispatch=1500.0),
            dict(step_type="decode-only", part="idx", kernel="select_b", dispatches=20, total_ms=40.0, us_per_dispatch=2000.0),
            dict(step_type="prefill-carrying", part="idx", kernel="score_a", dispatches=5, total_ms=300.0, us_per_dispatch=60000.0),
            dict(step_type="prefill-only", part="idx", kernel="score_a", dispatches=2, total_ms=40.0, us_per_dispatch=20000.0)]
    ag = {"windows": [0], "by_type": by, "output_tokens": 1000.0, "prefill_tokens": 10000.0, "symbols": syms,
          "work_source": "client-log"}
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=10000.0)
    pr = kc.part_roles([("x", {"aggregate": ag})], "idx", [("scoring", "^score")])
    s = pr["sides"][0]
    assert [k["step_type"] for k in s["kernels"]] == ["decode-only", "decode-only", "prefill-carrying", "prefill-only"]
    r = {x["role"]: x for x in s["roles"]}
    assert list(r) == ["scoring", "other", kc.UNLISTED_ROLE]
    # 10 ms of decode-only and 20 ms of prefill-carrying time below the list: 1 ms a decode step, 20 - 5 x 1 prefill
    assert r[kc.UNLISTED_ROLE]["decode_ms_per_step"] == pytest.approx(1.0)
    assert r[kc.UNLISTED_ROLE]["prefill_share_ms"] == pytest.approx(15.0)
    # scoring: 6 ms a decode step, prefill share 300 - 5 x 6 (the prefill-only kernel in no share)
    assert r["scoring"]["prefill_share_ms"] == pytest.approx(270.0)
    part = {x["part"]: x for x in ag["attribution"]["rows"]}["idx"]
    assert sum(x["decode_share_ms"] for x in s["roles"]) == pytest.approx(part["decode_share_ms"])
    assert sum(x["prefill_share_ms"] for x in s["roles"]) == pytest.approx(part["prefill_share_ms"])
    ck = kc.compare_kernels([("x", {"aggregate": ag}), ("y", {"aggregate": ag})], ["idx"])
    x = ck[0]["sides"][0]
    assert x["decode_unlisted_ms"] == pytest.approx(10.0) and x["decode_ms_per_step"] == pytest.approx(10.0)
    md = "\n".join(kc.compare_kernels_markdown(ck))
    assert "x: 10.0 ms of idx's decode-only time (9.09 %) is in kernels below the trace's per-window kernel list" in md


def test_rounds_in_window_decode_line_tokens_and_accept():
    """rounds_in_window: a Decode line's committed tokens are its gen throughput x the gap to its rank's previous Decode
    line (TokenSpeed batch_log.rs log_decode); a line reporting avg_accept_len 0.00 (only Mix rounds since the rank's
    previous line) is not an acceptance and is left out of the mean."""
    import datetime
    epoch = datetime.datetime(2026, 12, 10, tzinfo=datetime.timezone.utc).timestamp()
    log = tmp = None
    import tempfile
    tmp = tempfile.mkdtemp()
    log = os.path.join(tmp, "server.stderr.log")
    lines = [(0.0, "Decode", 0.0, 0.0), (1.0, "Decode", 350.0, 3.5), (1.5, "Mix", None, None), (2.0, "Decode", 0.0, 0.0),
             (3.0, "Decode", 700.0, 3.5)]
    with open(log, "w") as g:
        for t, kind, tput, acc in lines:
            ts = datetime.datetime.fromtimestamp(epoch + t, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            if kind == "Mix":
                g.write(f"[ts] {ts}  INFO ts_control::batch_log: Mix batch. #dp-rank: 0, #new-seq: 1, #new-token: 1060, "
                        f"#cached-token: 0, #running-req: 11, #queue-req: 0\n")
            else:
                g.write(f"[ts] {ts}  INFO ts_control::batch_log: Decode batch. #dp-rank: 0, #running-req: 100, "
                        f"avg_seq_len: 5.0, gen throughput (token/s): {tput:.2f}, avg_accept_len: {acc:.2f}, "
                        f"accept_rate: 0.50, #queue-req: 0\n")
    kc._round_lines.cache_clear()
    r = kc.rounds_in_window(log, epoch + 0.5, epoch + 3.5)["0"]
    assert r["decode_lines"] == 3 and r["mix_lines"] == 1
    assert r["decode_generated_tokens"] == pytest.approx(350.0 + 0.0 + 700.0)
    assert r["decode_accept_mean"] == pytest.approx(3.5)
    # the Mix line's decode rows: (#running-req - #new-seq) x 6 verify tokens; 1060 - 60 = 1000 prefill tokens
    assert r["prefill_tokens_est"] == pytest.approx(1000.0)


def _work_side(out, pre, d_steps, d_rows, d_ms, p_steps, p_rows, p_ms, mix=None):
    """One window on one agent, aggregated as --work-source client-log: decode-only and prefill-carrying steps with part
    "a", the traced decode_requests shape (p_rows None: a TokenSpeed Mix round, no shape) and AgentX tokens out;
    mix = (Mix lines, Mix decode rows) logged in the window."""
    def by(steps, rows, ms):
        b = dict(steps=steps, wall_ms=2 * ms, busy_ms=2 * ms, idle_ms=0.0, kernel_ms=2 * ms, parts={"a": ms, "b": ms})
        b["shape"] = {"decode_requests": dict(steps=steps, sum=float(rows), median=rows / steps)} if rows is not None else {}
        return b
    rounds = {"0": dict(prefill_tokens_est=pre, mix_lines=0, extend_tokens=pre)}
    if mix:
        rounds["0"].update(mix_lines=mix[0], extend_tokens=pre + 6 * mix[1])
    w = dict(agent="Agent 1", window_index=0, steps_span_s=1.0, symbols={},
             by_type={"decode-only": by(d_steps, d_rows, d_ms), "prefill-carrying": by(p_steps, p_rows, p_ms)},
             aiperf=dict(output_tokens=out, output_tokens_by_phase={"profiling": out}), rounds=rounds)
    res = {"windows": [w]}
    ag = res["aggregate"] = kc.trace_aggregate(res, "profiling")
    ag["work_source"] = "client-log"
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=ag["prefill_tokens"])
    return res


def test_compare_work_rows_counts_decode_request_steps():
    """--compare-work rows: each side's output tokens are its traced decode request-steps (a TokenSpeed Mix round's from
    its logged Mix lines) x its acceptance, not the AgentX tokens the client log credits the window; decode-only-rows:
    the decode-only steps' mean x both step types' steps. Prefill tokens stay the saved attribution's; client-log (the
    default) is the saved attribution unchanged."""
    # ref (vLLM-like): 10 decode-only steps of 10 rows, 5 prefill-carrying steps of 12 rows; AgentX credits 1000 tokens
    ref = _work_side(1000.0, 1000.0, 10, 100, 50.0, 5, 60, 100.0)
    # x (TokenSpeed-like): 10 decode-only steps of 10 rows; 5 Mix rounds, 50 decode rows in the log's 5 Mix lines
    x = _work_side(525.0, 1000.0, 10, 100, 100.0, 5, None, 150.0, mix=(5, 50))
    dr = kc.decode_request_steps(x, mode="rows")
    assert dr["rows"] == pytest.approx(150.0) and dr["prefill_rows_log"] == pytest.approx(50.0) and dr["mix_rows_per_line"] == 10.0
    assert kc.decode_request_steps(ref, mode="rows")["rows"] == pytest.approx(160.0)
    assert kc.decode_request_steps(ref, mode="decode-only-rows")["rows"] == pytest.approx(150.0)
    sides = [("ref", ref), ("x", x)]
    base = kc.compare_traces(sides)
    work = {"ref": dict(mode="rows", acceptance=3.5), "x": dict(mode="rows", acceptance=3.5)}
    cmp = kc.compare_traces(sides, work=work)
    a0 = {r["part"]: r for r in base["rows"]}["a"]
    a = {r["part"]: r for r in cmp["rows"]}["a"]
    # decode share of a: ref 50 + 5 x 5 = 75 ms, x 100 + 5 x 10 = 150 ms
    assert a0["ref"]["decode_ms_per_1k_output"] == pytest.approx(75.0)
    assert a["ref"]["decode_ms_per_1k_output"] == pytest.approx(75.0 / 0.560)
    assert a["x"]["decode_ms_per_1k_output"] == pytest.approx(150.0 / 0.525)
    # x wall: 2 x 100 + 2 x 150 ms
    assert a["excess_by_side"]["x"]["decode_share"] == pytest.approx((150.0 - 75.0 / 0.560 * 0.525) / 500.0)
    assert a["ref"]["prefill_ms_per_1k_prefill"] == pytest.approx(a0["ref"]["prefill_ms_per_1k_prefill"])
    s = {d["label"]: d for d in cmp["sides"]}
    assert s["x"]["work_source"].startswith("rows x 3.5000") and s["x"]["work"]["agentx_output_tokens"] == 525.0
    md = "\n".join(kc.compare_markdown(cmp))
    assert "AgentX credited 1000, 6.250 per request-step" in md and "AgentX credited 525, 3.500 per request-step" in md
    # decode-only-rows: ref 15 steps x 10 rows (its prefill-carrying steps' 12 rows not counted), x 15 x 10
    cmp2 = kc.compare_traces(sides, work={k: dict(v, mode="decode-only-rows") for k, v in work.items()})
    a2 = {r["part"]: r for r in cmp2["rows"]}["a"]
    assert a2["ref"]["decode_ms_per_1k_output"] == pytest.approx(75.0 / 0.525)
    # one window: compare_windows under the same work equals the whole
    cw = kc.compare_windows(sides, work=work)
    assert cw["parts"]["a"]["per_window"]["0"]["decode_share"] == pytest.approx(a["excess_by_side"]["x"]["decode_share"])
    # client-log work is the saved attribution: byte for byte the default
    assert kc.compare_traces(sides, work={"ref": dict(mode="client-log"), "x": dict(mode="client-log")}) == base
    # the work table: AgentX tokens, request-steps and their product with the acceptance, per window and in total
    wt = kc.work_table(x, 3.5)
    assert wt["total"]["rows"] == pytest.approx(150.0) and wt["total"]["rows_x_acceptance"] == pytest.approx(525.0)
    assert wt["windows"][0]["agentx_per_row"] == pytest.approx(3.5)
    assert "| all |" in "\n".join(kc.work_table_markdown("x", wt))
    # a part's decode ms per 1k per window both ways: ref's 75 ms over 1000 AgentX tokens or over 160 rows x 3.5
    wr = kc.work_table(ref, 3.5, parts=("a",))
    assert wr["windows"][0]["decode_ms_per_1k_client_log"]["a"] == pytest.approx(75.0)
    assert wr["windows"][0]["decode_ms_per_1k_rows"]["a"] == pytest.approx(75.0 / 0.560)
    assert wr["total"]["decode_ms_per_1k_rows"]["a"] == pytest.approx(75.0 / 0.560)
    assert "| 0 | 75.00 / 133.93 |" in "\n".join(kc.work_table_markdown("ref", wr))


def test_step_work_mix_rounds_beside_a_few_traced_steps():
    """step_work: a prefill-carrying type whose steps are Mix rounds but for a few decode-only rounds typed
    prefill-carrying by their peers (which carry the traced shape) counts the Mix rounds at the logged Mix lines' mean,
    not the few traced steps' mean for all (the baseline's 410 steps: 2 traced of 73 rows, 36.5 a step, against the
    log's 88.9)."""
    by = {"decode-only": dict(steps=10, wall_ms=100.0, busy_ms=100.0, idle_ms=0.0, kernel_ms=100.0, parts={"a": 100.0},
                              shape={"decode_requests": dict(steps=10, sum=900.0)}),
          "prefill-carrying": dict(steps=10, wall_ms=500.0, busy_ms=500.0, idle_ms=0.0, kernel_ms=500.0, parts={"a": 500.0},
                                   shape={"decode_requests": dict(steps=2, sum=73.0)})}
    res = {"aggregate": {"windows": [0], "by_type": by, "attribution": {"prefill_tokens": 1000.0}},
           "windows": [{"window_index": 0, "agent": "Agent 2",
                        "rounds": {"0": {"mix_lines": 8, "extend_tokens": 1000 + 6 * 720, "prefill_tokens_est": 1000}}}]}
    w = kc.step_work(res)["prefill-carrying"]
    assert w["decode_requests"] == pytest.approx((73.0 + 8 * 90.0) / 10) and w["decode_requests_source"] == "trace + log Mix lines"
    assert kc.decode_request_steps(res, mode="rows")["rows"] == pytest.approx(900.0 + 73.0 + 8 * 90.0)


PINDEX_COLS = ["Kind", "Agent_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp", "Workgroup_Size_X",
               "Workgroup_Size_Y", "Grid_Size_X", "Grid_Size_Y"]


def write_pindex_trace(path, rows, agent="Agent 2", t0=0):
    """A rocprofv3 kernel trace of (name, workgroups x, workgroups y, us) dispatches 1 ms apart."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PINDEX_COLS)
        for i, (name, wx, wy, us) in enumerate(rows):
            s = t0 + 1_000_000 * (i + 1)
            wg = 128 if "qtile" in name else 256
            w.writerow(["KERNEL_DISPATCH", agent, name, s, s + int(us * 1000), wg, 1, wx * wg, wy])


PINDEX_ROWS = [
    (kc.PINDEX_PACK, 8192, 8, 70.0),                 # a ratio-2 window: 8,192 rows, 2 tiles, width 698 x 256
    (kc.PINDEX_QTILE, 1024, 698, 1500.0), (kc.PINDEX_SELECT, 4096, 1, 400.0),
    (kc.PINDEX_QTILE, 1024, 698, 1500.0), (kc.PINDEX_SELECT, 4096, 1, 400.0),
    (kc.PINDEX_PACK, 600, 8, 9.0),                   # decode rows on the per-row scorer: left out
    (kc.PINDEX_PER_ROW, 600, 23, 380.0), (kc.PINDEX_SELECT, 600, 1, 90.0),
    (kc.PINDEX_PACK, 2048, 8, 20.0),                 # a ratio-1 source window (block max)
    (kc.PINDEX_QTILE, 512, 100, 300.0), (kc.PINDEX_SELECT, 2048, 1, 100.0), (kc.PINDEX_BLOCK_MAX, 2048, 4, 10.0),
    (kc.PINDEX_SELECT, 2048, 1, 50.0),
]


def test_prefill_index_calls_ratio_start_and_model(tmp_path):
    """--prefill-index-calls (r2-idx-prefill's prefill_index_trace.py): a call per pack on an agent, the per-row
    scorer's calls left out, the ratio from block_max, width / start / key-rows from the grids, the models."""
    p = tmp_path / "1_kernel_trace.csv"
    write_pindex_trace(p, PINDEX_ROWS)
    cs = kc.pindex_calls(kc.load_rocprof([str(p)])["Agent 2"])
    assert [(c["ratio"], c["rows"], c["tiles"]) for c in cs] == [(2, 8192, 2), (1, 2048, 1)]
    two, one = cs
    assert two["width"] == 256 * 698 - 128 and two["start"] == 2 * (256 * 698 - 128) - 8192
    assert two["keyrows"] == pytest.approx(8192 * (two["start"] + 8193 / 2) / 2)
    assert one["start"] == 256 * 100 - 128 - 2048 and one["select_us"] == pytest.approx(160.0)
    res = kc.pindex_summary(cs, {2: 10.0, 1: 10.0})
    assert res["2"]["qtile_ms"] == pytest.approx(3.0) and res["2"]["select_ms"] == pytest.approx(0.8)
    assert res["2"]["model_qtile_ms"] == pytest.approx(10.0 * two["keyrows"] / 1e9)
    assert res["2"]["mean_position"] == pytest.approx(two["start"] + 4096)
    res = kc.pindex_summary(cs, None, {"m": (2, 5.0, 0.01)}, {2: 2})
    assert res["2"]["models_ms"]["m"] == pytest.approx((5.0 * two["keyrows"] / 1e6 + 0.01 * 8192) / 1e3)
    assert res["2"]["tokens"] == pytest.approx(4096) and "tokens" not in res["1"]
    assert res["2"]["per_1k_tokens_ms"]["qtile"] == pytest.approx(3.0 * 1e3 / 4096)
    ps, urow = kc.pindex_fit_model(2, 8192, 216.1, 44.086)
    assert ps == pytest.approx(44.086 * 2 / 8192 * 1e3)
    assert urow * 8192 + ps * 1e-6 * 8192 * 8193 / 4 == pytest.approx(216.1)


def write_pilayer_trace(path, rows, agent="Agent 2"):
    """A rocprofv3 kernel trace of (name, workgroups x, y, z, us) dispatches 1 ms apart, 64-thread workgroups."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(PINDEX_COLS + ["Workgroup_Size_Z", "Grid_Size_Z"])
        for i, (name, wx, wy, wz, us) in enumerate(rows):
            s = 1_000_000 * (i + 1)
            w.writerow(["KERNEL_DISPATCH", agent, name, s, s + int(us * 1000), 64, 1, wx * 64, wy, 1, wz])


def pilayer_ts_step(prompt=True):
    """One TokenSpeed step: three ratio-2 layers (a 100-row prefill32 window over 2 x 4,096 keys, then the 12-row
    decode call), the source (decode only) and four consumers (cand32), each closed by its MoE launch."""
    moe = [("MegaMoEStage1", 256, 1, 1, 100.0)]
    dec = [(kc.PINDEX_PACK, 12, 8, 1, 1.0), ("gluon_dsv41_index_walk32_gfx950", 4, 3, 1, 20.0),
           ("gluon_dsv41_index_two_level_gfx950", 12, 1, 1, 10.0)]
    win = [(kc.PINDEX_PACK, 100, 8, 1, 1.0), ("gluon_dsv41_index_prefill32_gfx950", 34, 2, 1, 50.0),
           (kc.PINDEX_SELECT, 100, 1, 1, 30.0)] if prompt else []
    cons = [(kc.PINDEX_PACK, 12, 8, 1, 1.0), ("gluon_dsv41_index_cand32_gfx950", 12, 16, 1, 5.0),
            (kc.PINDEX_SELECT, 12, 1, 1, 5.0)]
    return 3 * (win + dec + moe) + dec + moe + 4 * (cons + moe)


def test_prefill_index_layers_ts_and_vllm(tmp_path):
    """--prefill-index-layers (PILAYER_RULE): layer groups closed by the MoE launch, slots after the consumers, only
    steps whose slot 0 holds a prompt launch, prompt rows and key-rows from the grids, per-slot launches; vLLM's
    schedule launch joins the next layer and its consumers are told from its dense layers by the full scan."""
    p = tmp_path / "1_kernel_trace.csv"
    write_pilayer_trace(p, pilayer_ts_step() + pilayer_ts_step(False) + pilayer_ts_step() + pilayer_ts_step())
    res = kc.prefill_index_layers([str(p)], "ts", bin_width=1e6)
    assert res["steps"] == 3 and res["steps_seen"] == 4
    s = res["per_step"][0]
    assert s["prompt_rows"] == 100 and s["keyrows"] == 100 * 4096 * 2
    assert s["index_ms"] == pytest.approx(3 * 0.112 + 0.031 + 4 * 0.011)
    assert s["slot_ms"][0] == pytest.approx(0.112) and s["slot_ms"][4] == pytest.approx(0.011)
    assert res["per_slot"]["2"]["gluon_dsv41_index_prefill32_gfx950"]["launches_per_step"] == 1
    assert res["per_slot"]["20"][kc.PINDEX_PACK]["us_per_launch"] == pytest.approx(1.0)
    assert "gluon_dsv41_index_cand32_gfx950" in res["per_slot"]["36"]
    assert res["means"]["index_ms"] == pytest.approx(s["index_ms"]) and res["fits"]["index ms on key-rows (1e9)"] is None
    assert s["call_ms"] == pytest.approx({"topk_select window < 288 rows": 0.09 + 0.02, "two_level decode": 0.04})
    b = res["bins"][0]
    assert b["steps"] == 3 and b["class_ms"]["pack"] == pytest.approx(0.011) and b["ratio2_ms"] == pytest.approx(0.336)
    moe = [("megamoe_stage1_x", 256, 1, 1, 100.0)]
    pa = "_pa_mqa_logits_mxfp4_kernel_NUM_HEADS_32_HEAD_SIZE_128_PAGE_SIZE_64_BLOCK_KV_64_BLOCK_M_{}_PRESHUFFLE_1_GATHER_{}_B"
    dense = [(pa.format(3, 0), 10, 1, 2, 100.0), ("radix_topk_one_block_decode_mixed_k512", 30, 1, 1, 40.0),
             ("indexer_mxfp4_block_scores_h32", 12, 1, 1, 20.0)]
    cons = [("_prepare_candidates_kernel", 2, 1, 1, 5.0), (pa.format(1, 1), 1, 4, 64, 6.0),
            ("_remap_compact_topk_kernel", 1, 1, 1, 4.0)]
    step = [(kc.PILAYER_SCHED, 128, 1, 1, 5.0)] + moe + 3 * (dense + moe) + [dense[2]] + moe + 4 * (cons + moe)
    v = tmp_path / "2_kernel_trace.csv"
    write_pilayer_trace(v, step + step + step)
    res = kc.prefill_index_layers([str(v)], "vllm")
    assert res["steps"] == 3 and res["per_step"][0]["prompt_rows"] == 30
    assert res["per_step"][0]["keyrows"] == 30 * 4096 * 2 and res["per_step"][0]["slot_ms"][0] == pytest.approx(0.165)
    assert res["per_slot"]["24"]["_prepare_candidates_kernel"]["launches_per_step"] == 1
    tool = os.path.join(HERE, "kernel_components.py")
    done = subprocess.run([sys.executable, tool, "--trace", str(v), "--prefill-index-layers", "--index-engine", "vllm",
                           "--index-keyrow-bin", "0"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "engine vllm: 3 prefill-carrying rank-steps" in done.stdout and "key-rows bin" not in done.stdout


def test_prefill_index_calls_cli_windows_agents_and_refusals(tmp_path):
    """The CLI: --index-windows keeps an agent's kernels inside its windows (--aggregate-windows picks them), calls
    are cut per agent (two agents' traces, a .gz one), the JSON and the table; malformed options are usage errors."""
    import gzip
    a = tmp_path / "1_kernel_trace.csv"
    write_pindex_trace(a, PINDEX_ROWS)
    b = tmp_path / "2_kernel_trace.csv.gz"
    plain = tmp_path / "plain.csv"
    write_pindex_trace(plain, PINDEX_ROWS[:5], agent="Agent 3")
    with open(plain, "rb") as src, gzip.open(b, "wb") as dst:
        dst.write(src.read())
    win = tmp_path / "trace.json"
    win.write_text(json.dumps({"windows": [
        {"agent": "Agent 2", "window_index": 0, "steps_start_ns": 0, "steps_end_ns": 5_500_000},
        {"agent": "Agent 3", "window_index": 0, "steps_start_ns": 0, "steps_end_ns": 10_000_000},
        {"agent": "Agent 2", "window_index": 1, "steps_start_ns": 8_500_000, "steps_end_ns": 20_000_000}]}))
    tool = os.path.join(HERE, "kernel_components.py")

    def run(*args):
        return subprocess.run([sys.executable, tool, "--trace", str(a), str(b), "--prefill-index-calls", *args],
                              capture_output=True, text=True)
    out = tmp_path / "pi.json"
    done = run("--index-windows", str(win), "--aggregate-windows", "0", "--ps-per-keyrow", "2=10",
               "--index-fit-model", "fit=2:8192:216.1:44.086", "--prefill-index-json", str(out))
    assert done.returncode == 0, done.stderr
    res = json.loads(out.read_text())
    assert res["agents"] == 2 and list(res["per_ratio"]) == ["2"] and res["per_ratio"]["2"]["calls"] == 2
    assert res["models"]["fit"]["ratio"] == 2 and "models_ms" in res["per_ratio"]["2"]
    assert "| 2 | 2 | 4 | 16384 |" in done.stdout and "ratio 2: model fit" in done.stdout
    every = run("--index-windows", str(win))
    assert every.returncode == 0 and "| 1 | 1 | 1 | 2048 |" in every.stdout
    for bad in (["--ps-per-keyrow", "3=1"], ["--index-model", "m=2:1"], ["--index-fit-model", "f=2:0:1:1"],
                ["--index-layers", "2=0"]):
        done = run(*bad)
        assert done.returncode == 2 and bad[0] in done.stderr, done.stderr
    nope = subprocess.run([sys.executable, tool, "--prefill-index-calls"], capture_output=True, text=True)
    assert nope.returncode == 2 and "--prefill-index-calls needs --trace" in nope.stderr


def _metrics_export(ep="http://h:1/metrics"):
    """An AIPerf server_metrics_export.json of two engines on one endpoint (and a second endpoint to be ignored): 1 s
    timeslices from t = 100 s, the iteration records (count = steps, sum = tokens) and the three token counters."""
    ns = lambda t: int(t * 1e9)
    def series(engine, url, slices, stat):
        return dict(endpoint_url=url, labels={"engine": engine}, stats=stat,
                    timeslices=[dict(start_ns=ns(100 + i), end_ns=ns(101 + i), **x) for i, x in enumerate(slices)])
    it = lambda c, s_: dict(count=c, sum=s_)
    ctr = lambda v: dict(total=v, rate=v)
    m = {"vllm:iteration_tokens_total": [it(2, 300.0), it(4, 600.0), it(1, 100.0)],
         "vllm:prompt_tokens": [ctr(1000.0), ctr(2000.0), ctr(0.0)],
         "vllm:prompt_tokens_cached": [ctr(900.0), ctr(1800.0), ctr(0.0)],
         "vllm:generation_tokens": [ctr(200.0), ctr(400.0), ctr(100.0)]}
    metrics = {}
    for name, sl in m.items():
        hist = name.endswith("_total")
        stat = (dict(count=sum(x["count"] for x in sl), sum=sum(x["sum"] for x in sl)) if hist
                else dict(total=sum(x["total"] for x in sl)))
        metrics[name] = dict(type="histogram" if hist else "counter", series=[
            series(e, url, sl, stat) for url in (ep, "http://router:0/metrics") for e in ("0", "1")])
    return dict(metrics=metrics, input_config=dict(server_metrics=dict(urls=[ep])),
                summary=dict(phase_time_ranges=dict(profiling=dict(start_ns=ns(100), end_ns=ns(103)))))


def test_prefill_work_counts_both_ways_and_the_iteration_records():
    """--work-prefill / --work-metrics: per window the server log's and the trace's computed prefill tokens, their paired
    difference (mean, sample SD, SE) and rates; with an AIPerf export, the window's iteration records and counters summed
    over the configured endpoint's engines, each 1 s timeslice prorated by its overlap, and the whole profiling phase's
    computed prompt rate (prompt - cached over the phase) beside the trace's window mean rate."""
    ex = _metrics_export()
    # window [100.5, 102.0]: half of slice 0 and all of slice 1, two engines
    w = kc.server_metrics_window(ex, 100.5, 102.0)
    assert w["endpoint"] == "http://h:1/metrics"
    assert w["iteration_steps"] == pytest.approx(2 * (1.0 + 4.0)) and w["iteration_tokens"] == pytest.approx(2 * (150.0 + 600.0))
    assert w["computed_prompt"] == pytest.approx(2 * (50.0 + 200.0))
    assert w["iteration_minus_generation"] == pytest.approx(2 * (750.0 - 100.0 - 400.0))
    ph = kc.server_metrics_window(ex)
    assert ph["seconds"] == pytest.approx(3.0) and ph["computed_prompt"] == pytest.approx(2 * 300.0)
    assert kc.server_metrics_window(ex, 100.5, 102.0, "http://router:0/metrics")["endpoint"] == "http://router:0/metrics"
    res = {"aggregate": {"windows": [0, 1]},
           "window_table": [dict(window_index=0, utc_start=100.0, span_s=1.0, log_prompt_tokens=100.0, trace_prefill_tokens=150.0),
                            dict(window_index=1, utc_start=101.0, span_s=2.0, log_prompt_tokens=200.0, trace_prefill_tokens=230.0)]}
    pw = kc.prefill_work(res)
    assert [r["trace_minus_log"] for r in pw["windows"]] == pytest.approx([50.0, 30.0])
    assert pw["total"]["trace_over_log"] == pytest.approx(380.0 / 300.0)
    d = pw["summary"]["trace_minus_log"]
    assert d["mean"] == pytest.approx(40.0) and d["sd"] == pytest.approx(200 ** 0.5) and d["se"] == pytest.approx(10.0)
    assert pw["summary"]["trace_rate"]["mean"] == pytest.approx((150.0 + 115.0) / 2)
    assert "metrics" not in pw["windows"][0] and "profile" not in pw["summary"]
    pm = kc.prefill_work(res, ex)
    assert pm["windows"][0]["metrics"]["computed_prompt"] == pytest.approx(2 * 100.0)
    assert pm["total"]["metrics"]["computed_prompt"] == pytest.approx(2 * 100.0 + 2 * 200.0)
    assert pm["summary"]["profile_rate"] == pytest.approx(200.0)
    assert pm["summary"]["trace_rate_over_profile"] == pytest.approx(132.5 / 200.0)
    md = "\n".join(kc.prefill_work_markdown("v", pm))
    assert "| all | 3.00 | 300 | 380 | 80 | 1.267 |" in md and "= 200 per s" in md


def test_excess_units_both_windows_combines_the_two_sides_window_se():
    """--excess-both-windows: the reference's own window SE (its windows against the last side's whole trace) beside
    the last side's, combined as sqrt(SE_last^2 + SE_ref^2), and z = the whole excess / combined SE per unit; two equal
    traces give excess 0 and the same SE on both sides (combined = sqrt(2) x it); without cw_ref nothing changes."""
    w = lambda i, am, bm: (i, 1000.0, 1000.0, {"decode-only": (10, am + bm, {"a": am, "b": bm}),
                                              "prefill-carrying": (10, 2 * am + bm, {"a": 2 * am, "b": bm})})
    ref = _windows_side([w(0, 100.0, 50.0), w(1, 110.0, 50.0)])
    x = _windows_side([w(0, 100.0, 50.0), w(1, 140.0, 50.0)])
    sides = [("ref", ref), ("x", x)]
    cmp = kc.compare_traces(sides)
    s = cmp["sides"][-1]
    basis = (s["out"], s["pre_tok"], s["wall"])
    cw = kc.compare_windows(sides, None, basis)
    cw_ref = kc.compare_windows([sides[-1], sides[0]], None, basis)
    plain = kc.excess_units(cmp, cw, basis)
    both = kc.excess_units(cmp, cw, basis, cw_ref=cw_ref)
    assert "both_windows" not in plain["rows"][0] and "reference_windows" not in plain
    a = {r["part"]: r for r in both["rows"]}["a"]["both_windows"]["decode_excess_ms_per_1k"]
    # a's decode share per window = decode-only ms + 10 prefill-carrying steps x the decode-only step's a: x 200 and
    # 280 ms/1k (population SD 40, SE 40 / sqrt(2)), ref 200 and 220 (SD 10, SE 10 / sqrt(2)); whole excess 240 - 210
    assert a["se_last"] == pytest.approx(40 / 2 ** 0.5) and a["se_reference"] == pytest.approx(10 / 2 ** 0.5)
    assert a["se_combined"] == pytest.approx((1600 / 2 + 100 / 2) ** 0.5)
    assert a["z"] == pytest.approx(30.0 / (1600 / 2 + 100 / 2) ** 0.5)
    assert both["reference_windows"] == [0, 1]
    same = kc.compare_traces([("ref", ref), ("r2", ref)])
    cs = kc.excess_units(same, kc.compare_windows([("ref", ref), ("r2", ref)], None, basis), basis,
                         cw_ref=kc.compare_windows([("r2", ref), ("ref", ref)], None, basis))
    sa = {r["part"]: r for r in cs["rows"]}["a"]["both_windows"]["fixed_mix_share"]
    assert sa["z"] == pytest.approx(0.0) and sa["se_combined"] == pytest.approx(2 ** 0.5 * sa["se_last"])
    assert "both sides' window spread" in "\n".join(kc.excess_units_markdown(both))


def test_pool_windows_each_reference_alone_and_pooled(tmp_path):
    """--pool-windows: each reference's windows against the anchor's whole trace give that reference's own window SE
    (the same as --excess-both-windows' se_reference), every reference's windows pooled give one sample (its SD holds
    the two references' difference), and met_below = min_pp - the fixed-mix SE; the anchor does not move the spread;
    on the command line the section is added, and a lone side is a usage error."""
    w = lambda i, am, bm: (i, 1000.0, 1000.0, {"decode-only": (10, am + bm, {"a": am, "b": bm}),
                                              "prefill-carrying": (10, 2 * am + bm, {"a": 2 * am, "b": bm})})
    x = _windows_side([w(0, 100.0, 50.0), w(1, 140.0, 50.0)])
    r1 = _windows_side([w(0, 100.0, 50.0), w(1, 110.0, 50.0)])
    r2 = _windows_side([w(0, 120.0, 50.0), w(1, 120.0, 50.0), w(2, 130.0, 50.0)])
    basis = (1000.0, 1000.0, 1000.0)
    pw = kc.pool_windows([("x", x), ("r1", r1), ("r2", r2)], None, basis)
    assert pw["references"] == ["r1", "r2"] and pw["windows"] == {"r1": [0, 1], "r2": [0, 1, 2]}
    a = {r["part"]: r for r in pw["rows"]}["a"]["by_reference"]
    # a's decode ms/1k per window = (decode-only ms + 10 prefill-carrying steps x the step's a) / 1k output: 2 x am
    d1, d2 = [200.0, 220.0], [240.0, 240.0, 260.0]
    sd = lambda xs: (sum((v - sum(xs) / len(xs)) ** 2 for v in xs) / len(xs)) ** 0.5
    assert a["r1"]["decode_excess_ms_per_1k"]["se"] == pytest.approx(sd(d1) / 2 ** 0.5)
    assert a["r2"]["decode_excess_ms_per_1k"]["se"] == pytest.approx(sd(d2) / 3 ** 0.5)
    assert a["pooled"]["decode_excess_ms_per_1k"]["n"] == 5
    assert a["pooled"]["decode_excess_ms_per_1k"]["se"] == pytest.approx(sd(d1 + d2) / 5 ** 0.5)
    fm = a["r1"]["fixed_mix_share"]
    assert a["r1"]["met_below"] == pytest.approx(0.02 - fm["se"])
    # the same SE as --excess-both-windows' reference side
    cmp = kc.compare_traces([("r1", r1), ("x", x)])
    both = kc.excess_units(cmp, kc.compare_windows([("r1", r1), ("x", x)], None, basis), basis,
                           cw_ref=kc.compare_windows([("x", x), ("r1", r1)], None, basis))
    ref_se = {r["part"]: r for r in both["rows"]}["a"]["both_windows"]["fixed_mix_share"]["se_reference"]
    assert fm["se"] == pytest.approx(ref_se)
    # another anchor: the same spread
    other = kc.pool_windows([("r2", r2), ("r1", r1), ("r2b", r2)], None, basis)
    oa = {r["part"]: r for r in other["rows"]}["a"]["by_reference"]
    assert oa["r1"]["fixed_mix_share"]["se"] == pytest.approx(fm["se"])
    assert pw["rows"][-1]["part"] == kc.TOTAL_ROW
    assert "met below" in "\n".join(kc.pool_windows_markdown(pw))
    files = {}
    for lab, res in (("x", x), ("r1", r1), ("r2", r2)):
        files[lab] = tmp_path / f"{lab}.json"
        files[lab].write_text(json.dumps(res))
    tool = os.path.join(HERE, "kernel_components.py")
    run = lambda *labs: subprocess.run([sys.executable, tool, *[a_ for lab in labs for a_ in
                                        ("--compare-traces", f"{lab}={files[lab]}")], "--pool-windows",
                                        "--units-basis", "1000,1000,1000", "--compare-json", str(tmp_path / "pw.json")],
                                       capture_output=True, text=True)
    done = run("x", "r1", "r2")
    assert done.returncode == 0, done.stderr
    assert "(pool_windows)" in done.stdout
    got = json.loads((tmp_path / "pw.json").read_text())["pool_windows"]
    assert got["rows"][0]["by_reference"]["pooled"]["fixed_mix_share"]["n"] == 5
    lone = run("x")
    assert lone.returncode == 2 and "--pool-windows needs" in lone.stderr


def test_symbol_booking_by_name_or_position(tmp_path):
    """--symbol-booking: a build's symbols that the reference has not, with how parts-ts-dp8ep8.json books each: by name
    when a rule of the part names the symbol (with "between" noted) or the state machine gives the part's component by
    this symbol (an indexer kernel), by position when only the layer's phase or the region puts it there (the FP8 cast
    in the indexer chain without its rule, a GEMM in the draft) or the default part takes it; the CLI needs --parts."""
    spec = kc.read_parts(os.path.join(HERE, "parts-ts-dp8ep8.json"))
    cast = "void at::native::vectorized_elementwise_kernel<8, at::native::ConvertToFloat8E4M3fnOp<c10::BFloat16>, x>"
    gather = "void at::native::index_elementwise_kernel<128, 4, index_kernel_impl<at::native::OpaqueType<4> >>"
    assert kc.symbol_booking("gluon_dsv41_index_walk32_gfx950", "indexer+topk", spec) == (
        "name", "state machine: aux: compressor + indexer chain (index)")
    by, why = kc.symbol_booking(cast, "attention", spec)
    assert by == "name" and why.startswith("parts rule ") and not why.endswith("between")
    by, why = kc.symbol_booking(cast, "indexer+topk", spec)
    assert by == "position" and "aux: compressor + indexer chain" in why
    by, why = kc.symbol_booking(gather, "router", spec)
    assert by == "name" and why.endswith(" + between")
    by, why = kc.symbol_booking("Cijk_Alik_Bljk_MT16x16x256", "DSpark draft", spec)
    assert by == "position" and "DSpark draft (+tail)" in why
    assert kc.symbol_booking("mystery_kernel", "other", spec) == ("position", "default part")
    by, why = kc.symbol_booking("_prep_thing", "glue", spec)
    assert by == "position" and "prep" in why
    # Petit's launches, the fused ones included, are the expert dispatch by their own symbols
    for k, key in (("MegaMoEStage1", "petit_dispatch"), ("MegaMoEStage12", "petit_dispatch"),
                   ("MegaMoEStage12Combine", "petit_fused_moe")):
        assert kc.symbol_booking(k, "expert dispatch", spec) == (
            "name", f"state machine: expert dispatch (Petit stage 1) ({key})")

    def side(symbols):
        res = _windows_side([(0, 1000.0, 1000.0, {"decode-only": (10, 100.0, {"indexer+topk": 50.0}),
                                                   "prefill-carrying": (4, 100.0, {"indexer+topk": 50.0})})])
        res["aggregate"]["symbols"] = [dict(step_type=t, part=p, kernel=k, dispatches=d, total_ms=ms,
                                            us_per_dispatch=1e3 * ms / d) for t, p, k, d, ms in symbols]
        return res
    ref = side([("decode-only", "indexer+topk", "gluon_dsv41_index_qtile_gfx950", 40, 4.0)])
    new = side([("decode-only", "indexer+topk", "gluon_dsv41_index_qtile_gfx950", 40, 4.0),
                ("prefill-carrying", "indexer+topk", cast, 160, 1.5),
                ("decode-only", "router", gather, 400, 2.0)])
    ns = kc.new_symbols([("ref", ref), ("new", new)], spec)
    assert [(r["kernel"], r["booked_by"]) for r in ns["rows"]] == [(gather, "name"), (cast, "position")]
    assert ns["rows"][1]["per_step"] == pytest.approx(40.0) and ns["against"] == ["ref"]
    md = kc.new_symbols_markdown(ns)
    assert "| position |" in "\n".join(md)
    assert "a lower bound, not its total" in md[0]
    # a rule's regex alternation does not split the table's cells
    assert all(line.count(" | ") == md[2].count(" | ") for line in md[4:]) and "&#124;" in md[4]
    f_ref, f_new = tmp_path / "ref.json", tmp_path / "new.json"
    f_ref.write_text(json.dumps(ref))
    f_new.write_text(json.dumps(new))
    tool = os.path.join(HERE, "kernel_components.py")
    argv = [sys.executable, tool, "--compare-traces", f"ref={f_ref}", "--compare-traces", f"new={f_new}",
            "--symbol-booking"]
    done = subprocess.run(argv + ["--parts", os.path.join(HERE, "parts-ts-dp8ep8.json")], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
    assert "(new_symbols)" in done.stdout and "| prefill-carrying | indexer+topk | 1.5 | 160 | 40.000 | position |" in done.stdout
    refused = subprocess.run(argv, capture_output=True, text=True)
    assert refused.returncode == 2 and "--symbol-booking needs" in refused.stderr


def test_both_windows_and_work_prefill_options_on_the_command_line(tmp_path):
    """The command line: --excess-both-windows adds its table to --excess-units' and leaves the rest of the output as
    without it; it needs --excess-units; --work-prefill / --work-metrics need --work-table; --work-metrics names a
    side as LABEL=EXPORT; --work-metrics-endpoint needs --work-metrics (each a usage error, exit 2)."""
    w = lambda i, am, bm: (i, 1000.0, 1000.0, {"decode-only": (10, am + bm, {"a": am, "b": bm}),
                                              "prefill-carrying": (10, 2 * am + bm, {"a": 2 * am, "b": bm})})
    ref, x = tmp_path / "ref.json", tmp_path / "x.json"
    ref.write_text(json.dumps(_windows_side([w(0, 100.0, 50.0), w(1, 110.0, 50.0)])))
    x.write_text(json.dumps(_windows_side([w(0, 100.0, 50.0), w(1, 140.0, 50.0)])))
    tool = os.path.join(HERE, "kernel_components.py")
    run = lambda *extra: subprocess.run([sys.executable, tool, "--compare-traces", f"ref={ref}", "--compare-traces",
                                         f"x={x}", "--compare-windows", *extra], capture_output=True, text=True)
    plain, both = run("--excess-units"), run("--excess-units", "--excess-both-windows")
    assert plain.returncode == 0 and both.returncode == 0, both.stderr
    assert "both sides' window spread" in both.stdout and "both sides' window spread" not in plain.stdout
    cut = lambda t: re.sub(r"\n\nboth sides' window spread.*?\n\ntolerance", "\n\ntolerance", t, flags=re.S)
    assert cut(both.stdout) == plain.stdout
    for extra, msg in ((["--excess-both-windows"], "--excess-both-windows needs --excess-units"),
                       (["--work-prefill"], "need --work-table"),
                       (["--work-metrics", f"x={x}"], "need --work-table"),
                       (["--work-table", "--work-metrics", f"nope={x}"], "nope is not LABEL=EXPORT"),
                       (["--work-table", "--work-metrics-endpoint", "http://h:1/metrics"],
                        "--work-metrics-endpoint needs --work-metrics")):
        done = run(*extra)
        assert done.returncode == 2 and msg in done.stderr, (extra, done.stderr)


def test_collective_skew_pad_ladder_filler_against_wait(tmp_path):
    """--collective-skew --pad-ladder: each decode-only step's DP maximum of the traced decode requests (the step shape)
    rounded up to the next capture size is the padded batch; the filler (padded - live, summed over the ranks), its
    share of the padded rows, the padded-batch histogram and the arrival wait against the filler."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "expert dispatch", "kernel": "^coll1$"}, {"part": "routed experts", "kernel": "^st2$"},
                      {"part": "expert combine", "kernel": "^coll2$"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["expert dispatch", "routed experts", "expert combine", "glue"], "default": "other",
            "anchor": "^prep$", "step_shape": {"decode_requests": {"kernel": "^prep$", "from": "grid_wg"}}}
    live = [(3, 4), (4, 6), (2, 9), (1, 1)]   # requests of Agent 1, Agent 2 per step; the 4th step is not closed
    skew = [4, 14, 44, 0]                      # us by which Agent 2 enters coll2 late: arrival wait skew / 2
    rows = []
    t0 = 1_000_000_000
    for step in range(4):
        t = t0 + step * 100_000
        for agent, n in zip((1, 2), live[step]):
            late = skew[step] if agent == 2 else 0
            rows += [(t, t + 1000, "prep", agent, 256 * n), (t + 10_000, t + 20_000, "coll1", agent, 256),
                     (t + 20_000, t + 30_000 + late * 1000, "st2", agent, 256),
                     (t + 30_000 + late * 1000, t + 90_000, "coll2", agent, 256)]
    p = tmp_path / "1_kernel_trace.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                    "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size", "Scratch_Size", "VGPR_Count",
                    "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                    "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"])
        for i, (s, e, n, a, gx) in enumerate(rows):
            w.writerow(["KERNEL_DISPATCH", a, 1, 1, 1, i, i, n, i, s, e, 0, 0, 32, 0, 16, 256, 1, 1, gx, 1, 1])
    plain = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"))
    assert "dp_padding" not in plain and "pad_ladder" not in plain   # without the ladder: the result as before
    res = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"), pad_ladder=[16, 4, 8])
    assert res["pad_ladder"] == [4, 8, 16]
    assert [k for k in res if k not in ("dp_padding", "pad_ladder")] == list(plain)
    d = {(x["collective"]): x for x in res["dp_padding"]}["coll2"]
    # maxima 4, 6, 9 -> padded 4, 8, 16; filler 1, 6, 21 requests over the two ranks; waits 2, 7, 22 us
    assert d["steps"] == 3 and d["above_ladder"] == 0 and d["ranks"] == 2
    assert d["live_per_rank"] == pytest.approx(28 / 6) and d["dp_max"] == pytest.approx(19 / 3)
    assert d["padded"] == pytest.approx(28 / 3) and d["filler_per_rank"] == pytest.approx(28 / 6)
    assert d["filler_share"] == pytest.approx(28 / 56) and d["arrival_wait_us"] == pytest.approx(31 / 3)
    assert {k: v["steps"] for k, v in d["padded_hist"].items()} == {"4": 1, "8": 1, "16": 1}
    assert d["padded_hist"]["16"]["arrival_wait_us"] == pytest.approx(22.0)
    assert d["pearson_filler_wait"] == pytest.approx(1.0) and d["us_wait_per_filler_request"] == pytest.approx(1.0)
    assert d["fit"] is None   # fewer than 4 steps
    # coll2 runs from Agent 2's late start to 90 us on both: mean duration 60 - skew / 2, after the last arrival 60 - skew
    assert d["duration_us"] == pytest.approx(60 - 31 / 3) and d["after_last_arrival_us"] == pytest.approx(60 - 62 / 3)
    assert d["duration_fit"] is None
    # quartiles of 3 steps by filler (1, 6, 21 requests over two ranks): an empty first group, then one step each
    qs = d["filler_quartiles"]
    assert [x["steps"] for x in qs] == [1, 1, 1] and [x["filler_per_rank"] for x in qs] == pytest.approx([0.5, 3, 10.5])
    assert [x["arrival_wait_us"] for x in qs] == pytest.approx([2.0, 7.0, 22.0])
    # a step above the ladder counts apart; the least squares with enough steps recovers wait = 1 + filler
    s = kc._dp_padding_summary([(4, [3, 4], 2.0, 12.0, 5.0), (8, [4, 6], 7.0, 22.0, 5.0), (16, [2, 9], 22.0, 52.0, 5.0),
                                (8, [8, 8], 1.0, 10.0, 5.0), (None, [20, 1], 9.0, 0.0, 0.0)])
    # duration = 10 + 2 x filler: 2 us per filler request, nothing per live request; the tail is flat
    assert s["duration_fit"]["us_per_filler_request"] == pytest.approx(2.0)
    assert s["duration_fit"]["us_per_live_request"] == pytest.approx(0.0, abs=1e-9)
    assert s["after_last_arrival_fit"]["us_per_filler_request"] == pytest.approx(0.0, abs=1e-9)
    assert s["above_ladder"] == 1 and s["fit"]["us_per_filler_request"] == pytest.approx(1.0)
    assert s["fit"]["a_us"] == pytest.approx(1.0) and s["fit"]["us_per_live_request"] == pytest.approx(0.0, abs=1e-9)
    # attribution: coll2's wait fit gives 1 us per filler request; 28 / 3 filler requests a step, one instance a step
    att = {r["collective"]: r for r in kc.dp_padding_attribution(res)}
    assert att["coll2"]["layers"] == "target" and att["coll2"]["instances"] == pytest.approx(1.0)
    assert att["coll2"]["wait_ms"] == pytest.approx(0.0)   # fewer than 4 steps: no fit, nothing attributed
    res2 = dict(res, dp_padding=[dict(res["dp_padding"][1], fit=dict(a_us=1.0, us_per_filler_request=1.0,
                                                                         us_per_live_request=0.0))])
    att2 = kc.dp_padding_attribution(res2)
    assert att2[0]["wait_ms"] == pytest.approx(28 / 3 / 1e3)
    sj = tmp_path / "skew-pad.json"
    sj.write_text(json.dumps(res2))
    txt = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--skew-in", str(sj),
                          "--pad-attribution"], check=True, capture_output=True, text=True).stdout
    assert "Filler-attributable" in txt and "| decode-only | coll2 | target | 1.0 | 9.3 | 0.009 |" in txt
    md = "\n".join(kc.dp_padding_markdown(res))
    assert "| decode-only | coll2 |" in md and "16 (1: 22.0)" in md
    sp = tmp_path / "parts.json"
    sp.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts", str(sp),
                          "--collective-skew", "--skew-collective", "coll1=^coll1$", "--skew-collective", "coll2=^coll2$",
                          "--pad-ladder", "4,8,16"], check=True, capture_output=True, text=True).stdout
    assert "filler share" in out and "| decode-only | coll2 |" in out


def test_collective_skew_rows_spread_cause_c_per_extra_row(tmp_path):
    """--collective-skew --skew-rows: per decode-only step the ranks' traced decode requests against the first
    collective's arrival wait and cause C (the late rank's extra pre-segment in C's parts): here attention lasts 1 us a
    request, so the late rank's extra attention is 1 us per extra row; the first step has no previous collective (no
    pre-segment, no C); persistence of the late and most-rows rank; per rank."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "expert dispatch", "kernel": "^coll1$"},
                      {"part": "routed experts", "kernel": "^st2$"}, {"part": "expert combine", "kernel": "^coll2$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "expert dispatch", "routed experts", "expert combine", "glue"], "default": "other",
            "anchor": "^prep$", "step_shape": {"decode_requests": {"kernel": "^prep$", "from": "grid_wg"}}}
    live = [(3, 4), (4, 6), (2, 9), (5, 5), (1, 1)]   # Agent 1, Agent 2 requests per step; the 5th step is not closed
    rows = []
    t0 = 1_000_000_000
    for step, pair in enumerate(live):
        t = t0 + step * 100_000
        for agent, n in zip((1, 2), pair):
            rows += [(t, t + 1000, "prep", agent, 256 * n), (t + 2000, t + 2000 + n * 1000, "attn", agent, 256),
                     (t + 2000 + n * 1000, t + 40_000, "coll1", agent, 256), (t + 40_000, t + 50_000, "st2", agent, 256),
                     (t + 50_000, t + 90_000, "coll2", agent, 256)]
    p = tmp_path / "1_kernel_trace.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                    "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size", "Scratch_Size", "VGPR_Count",
                    "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                    "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"])
        for i, (s, e, n, a, gx) in enumerate(rows):
            w.writerow(["KERNEL_DISPATCH", a, 1, 1, 1, i, i, n, i, s, e, 0, 0, 32, 0, 16, 256, 1, 1, gx, 1, 1])
    plain = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"))
    assert "rows_spread" not in plain   # without --skew-rows: the result as before
    res = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"), rows_spread=True)
    assert [k for k in res if k != "rows_spread"] == list(plain)
    r = res["rows_spread"]
    # four closed steps: maxima 4, 6, 9, 5 over means 3.5, 5, 5.5, 5; extra rows 0.5, 1, 3.5, 0
    assert r["collective"] == "coll1" and r["steps"] == 4 and r["ranks"] == 2
    assert r["dp_max"] == pytest.approx(6.0) and r["live_per_rank"] == pytest.approx(4.75)
    assert r["extra_rows"]["mean"] == pytest.approx(1.25) and r["extra_rows"]["max"] == pytest.approx(3.5)
    # arrival wait = half the attention difference (two ranks): 0.5, 1, 3.5, 0 us a step
    assert r["arrival_wait_ms"] == pytest.approx(5e-3 / 4)
    # C from step 2 on (1, 3.5, 0 us): exactly 1 us (0.001 ms) per extra row, intercept 0
    assert r["c_ms"] == pytest.approx(4.5e-3 / 3)
    assert r["c_vs_extra_rows"]["points"] == 3 and r["c_vs_extra_rows"]["pearson"] == pytest.approx(1.0)
    assert r["c_vs_extra_rows"]["slope"] == pytest.approx(1e-3) and r["c_vs_extra_rows"]["intercept"] == pytest.approx(0, abs=1e-12)
    assert r["late_has_most_share"] == 1.0 and r["top_tied_share"] == 0.25
    # late: Agent 2, 2, 2, then Agent 1 on the tie; most rows: Agent 2 throughout (the tie to the higher name)
    assert r["consecutive_pairs"] == 3 and r["same_late_rank_next_step"] == pytest.approx(2 / 3)
    assert r["same_top_rank_next_step"] == 1.0 and r["top_rank_run_steps_mean"] == 4.0
    assert r["per_rank"]["2"]["top_share"] == 1.0 and r["per_rank"]["1"]["late_share"] == 0.25
    assert [b["steps"] for b in r["by_extra_rows"]] == [4, 0, 0, 0, 0, 0]
    md = "\n".join(kc.rows_spread_markdown(r))
    assert "| cause C | 3 | 1.000 | 0.0010 | 0.000 |" in md and "Persistence over 3 consecutive step pairs" in md
    assert "most-rows rank's extra rows" in md and "late rank's extra rows" not in md   # extra rows are max - mean
    sp = tmp_path / "parts.json"
    sp.write_text(json.dumps(spec))
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts", str(sp),
                          "--collective-skew", "--skew-collective", "coll1=^coll1$", "--skew-collective", "coll2=^coll2$",
                          "--skew-rows"], check=True, capture_output=True, text=True).stdout
    assert "Decode rows across the DP ranks per decode-only step (4 steps, 2 ranks" in out


def test_aligned_window_indices_drops_a_stray_record_of_one_rank():
    k = lambda t: dict(start=int(t * 1e9), end=int(t * 1e9) + 1000, kernel="x")
    win = lambda t0: [k(t0 + 0.01 * j) for j in range(5)]
    # in step: each rank's own order
    same = {"A": [win(0), win(100)], "B": [win(0.2), win(100.3)]}
    num, dropped = kc.aligned_window_indices(same, 1.0)
    assert num == {"A": [0, 1], "B": [0, 1]} and dropped == []
    # rank B has one stray kernel record 13 s after window 0: no index, and its later windows keep the joint index
    stray = {"A": [win(0), win(100), win(200)], "B": [win(0.2), [k(13.0)], win(100.3), win(200.1)],
             "C": [win(0.1), win(100.1), win(200.2)]}
    num, dropped = kc.aligned_window_indices(stray, 1.0)
    assert num == {"A": [0, 1, 2], "B": [0, None, 1, 2], "C": [0, 1, 2]}
    assert [(a, i, n) for a, i, n, _ in dropped] == [("B", 1, 1)]
    # a rank's window split in two inside one collection window: the larger keeps the index
    long = lambda t0: [k(t0 + 0.5 * j) for j in range(7)]   # a 3 s window, kernels 0.5 s apart
    split = {"A": [win(0), long(100)], "B": [win(0.2), [k(100.0)], long(101.5)], "C": [win(0.1), long(100.1)]}
    num, dropped = kc.aligned_window_indices(split, 1.0)
    assert num == {"A": [0, 1], "B": [0, None, 1], "C": [0, 1]} and dropped[0][:3] == ("B", 1, 1)


def test_static_dynamic_split_of_one_launch():
    """STATIC_DYNAMIC_RULE on two instances of two ranks: lateness (-5, 5) us then (-1, 1) us; the static lateness is
    (-3, 3), the wait 3 us, the dynamic part (what remains with the static part removed: (-2, 2) then (2, -2)) 2 us, so
    1 us is static; B is the static late rank and the late one in both; the static share of the variance 9 / 13."""
    sp = kc._sd_split([{"A": 0, "B": 10_000}, {"A": 0, "B": 2_000}], ["A", "B"])
    assert sp["wait_us"] == pytest.approx(3.0) and sp["dynamic_us"] == pytest.approx(2.0)
    assert sp["static_us"] == pytest.approx(1.0) and sp["static_alone_us"] == pytest.approx(3.0)
    assert sp["static_late_rank"] == "B" and sp["static_late_rank_is_late_share"] == 1.0
    assert sp["static_variance_share"] == pytest.approx(9 / 13)
    assert sp["rank_mean_lateness_us"] == {"A": pytest.approx(-3.0), "B": pytest.approx(3.0)}
    # a purely dynamic launch (the late rank alternates, no mean lateness): all of the wait is dynamic
    dyn = kc._sd_split([{"A": 0, "B": 4_000}, {"A": 4_000, "B": 0}], ["A", "B"])
    assert dyn["wait_us"] == pytest.approx(2.0) and dyn["static_us"] == pytest.approx(0.0)
    assert dyn["static_variance_share"] == pytest.approx(0.0)


def test_skew_arrival_ranks_last_share_lateness_and_own_wait():
    """--skew-arrival-ranks (ARRIVAL_RANKS_RULE): two launches of two steps on three ranks; C starts last in three of
    the four instances (30 us behind A, B 10 us behind A), B once (C then 20 us early); per rank the last-arriver share,
    lateness against the ranks' mean, behind the first and its own wait for the last summed per step; without the flag
    the summary has no arrival_by_rank key."""
    us = 1000
    late_c = ({"A": 0, "B": 10 * us, "C": 30 * us}, {"A": 50 * us, "B": 50 * us, "C": 50 * us}, "C")
    late_b = ({"A": 0, "B": 10 * us, "C": -10 * us}, {"A": 50 * us, "B": 50 * us, "C": 50 * us}, "B")
    sdi = {("decode-only", "c"): {0: dict(layer=0, group="plain", rows=[late_c, late_c]),
                                  1: dict(layer=1, group="plain", rows=[late_c, late_b])}}
    steps = {("decode-only", "c"): {(0, 0), (0, 1)}}
    assert "arrival_by_rank" not in kc._static_dynamic_summary(sdi, steps)["collectives"][0]
    ab = kc._static_dynamic_summary(sdi, steps, arrival=True)["collectives"][0]["arrival_by_rank"]
    assert ab["C"]["instances"] == 4 and ab["C"]["last_share"] == 0.75 and ab["B"]["last_share"] == 0.25
    assert ab["A"]["last_share"] == 0.0
    # C's lateness: +16.67 us three times (mean start 13.33), -10 once (mean 0)
    assert ab["C"]["lateness_us_mean"] == pytest.approx((3 * (30 - 40 / 3) - 10) / 4)
    assert ab["C"]["lateness_us_p50"] == pytest.approx(30 - 40 / 3)
    assert ab["B"]["behind_first_us_p50"] == pytest.approx(10.0) and ab["C"]["behind_first_us_p90"] == pytest.approx(30.0)
    # A waits 30 us three times and 10 us once over 2 steps: 0.05 ms a rank-step; C waits 0 + 20 us once: 0.01
    assert ab["A"]["wait_ms_per_step"] == pytest.approx(0.05) and ab["C"]["wait_ms_per_step"] == pytest.approx(0.01)
    md = "\n".join(kc.arrival_by_rank_markdown(dict(collectives=[dict(step_type="decode-only", collective="c", steps=2,
                                                                       arrival_by_rank=ab)])))
    assert "| C | 0.750 |" in md and "own wait for the last" in md


def test_static_dynamic_summary_per_rank_step_and_load_fits():
    """_static_dynamic_summary: three launches (layers 0-2) of two steps on two ranks; per launch the start and end
    splits, spreads and the last arriver's duration, summed as ms per rank-step; per rank the launches where it is the
    static late rank; with loads, the end lateness fits on the rank load excess and the hottest expert (LOAD_FIT_RULE):
    here rank 1's end lateness is exactly 100 us per unit of load excess."""
    us = 1000
    sdi = {("decode-only", "c"): {}}
    for occ, ex in enumerate((2, 4, 6)):   # rank B ends ex us later than A (static), A starts 1 us late
        sdi[("decode-only", "c")][occ] = dict(layer=occ, group="plain", rows=[
            ({"A": 1 * us, "B": 0}, {"A": 10 * us, "B": (10 + 2 * ex) * us}, "A") for _ in range(2)])
    steps = {("decode-only", "c"): {(0, 0), (0, 1)}}
    loads = {L: dict(loads=[1.0 - x, 1.0 + x], hottest=[0.1, 0.1 + x]) for L, x in enumerate((0.02, 0.04, 0.06))}
    sd = kc._static_dynamic_summary(sdi, steps, loads, {"A": 0, "B": 1})
    c = sd["collectives"][0]
    assert c["ranks"] == 2 and c["steps"] == 2 and len(c["launches"]) == 3
    L0 = c["launches"][0]
    assert L0["start"]["wait_us"] == pytest.approx(0.5) and L0["start"]["static_us"] == pytest.approx(0.5)
    assert L0["end"]["wait_us"] == pytest.approx(2.0) and L0["end"]["dynamic_us"] == pytest.approx(0.0)
    assert L0["end_spread_us"] == pytest.approx(4.0) and L0["start_spread_us"] == pytest.approx(1.0)
    assert L0["last_arriver_duration_us"] == pytest.approx(9.0)
    assert L0["after_last_arrival_us"] == {"A": pytest.approx(9.0), "B": pytest.approx(13.0)}
    # end waits 2, 4, 6 us, one instance a step each: 0.012 ms per rank-step
    assert c["ms_per_rank_step"]["end_wait_ms"] == pytest.approx(0.012)
    assert c["ms_per_rank_step"]["end_static_ms"] == pytest.approx(0.012) and c["ms_per_rank_step"]["launches"] == 3
    assert c["per_rank"]["B"]["end_static_late_launches"] == 3 and c["per_rank"]["A"]["start_static_late_launches"] == 3
    f = c["load_fits"]
    # rank B: lateness +2, +4, +6 us at load excess 0.02, 0.04, 0.06; rank A the mirror: 100 us per unit
    assert f["end_lateness_us_vs_rank_load_excess"]["pearson"] == pytest.approx(1.0)
    assert f["end_lateness_us_vs_rank_load_excess"]["us_per_unit"] == pytest.approx(100.0)
    assert f["end_wait_us_vs_busiest_excess"]["us_per_unit"] == pytest.approx(100.0)
    assert L0["load_busiest_over_mean"] == pytest.approx(1.02) and L0["hottest_over_mean_rank_load"] == pytest.approx(0.12)
    assert "end_lateness_us_vs_load_excess_and_hottest" in f
    # STATIC_PREDICT_RULE: the plane fit applied to a placement that halves every rank's excess and hottest expert
    half = {L: dict(loads=[1.0 - x / 2, 1.0 + x / 2], hottest=[0.1, 0.1 + x / 2]) for L, x in enumerate((0.02, 0.04, 0.06))}
    pr = kc.static_predict(sd, "half", half)
    assert len(pr) == 1 and pr[0]["launches"] == 3 and pr[0]["label"] == "half"
    assert pr[0]["predicted_static_wait_ms"] == pytest.approx(pr[0]["fit_static_wait_ms"] / 2)
    assert pr[0]["predicted_end_static_ms"] == pytest.approx(0.006) and pr[0]["predicted_end_wait_ms"] == pytest.approx(0.006)
    assert pr[0]["measured_end_static_covered_ms"] == pytest.approx(0.012) and pr[0]["fit_r2"] == pytest.approx(1.0)
    assert "| half | decode-only | c | 3 (1.000) |" in "\n".join(kc.static_predict_markdown(pr))
    # a launch without loads (a draft layer) keeps its measured static part; a weak fit predicts nothing
    sdi[("decode-only", "c")][3] = dict(layer=-1, group="draft", rows=[
        ({"A": 0, "B": 0}, {"A": 0, "B": 4 * us}, "A") for _ in range(2)])
    sd2 = kc._static_dynamic_summary(sdi, steps, loads, {"A": 0, "B": 1})
    pr2 = kc.static_predict(sd2, "half", half)[0]
    assert pr2["measured_end_static_ms"] == pytest.approx(0.014)   # the draft launch: 2 us, all static
    assert pr2["predicted_end_static_ms"] == pytest.approx(0.002 + 0.006)
    del sdi[("decode-only", "c")][3]
    # agent_ranks: B (rank 1) is the end static late rank and holds the hottest expert in every launch
    hr = kc.static_predict(sd, "half", half, agent_ranks={"A": 0, "B": 1})[0]
    assert hr["launches_late_rank_holds_hottest"] == 3 and hr["static_share_late_rank_holds_hottest"] == pytest.approx(1.0)
    assert "in 3 of 3 launches, 1.000 of their measured end static part" in "\n".join(kc.static_predict_markdown([hr]))
    # hot_scale: the hottest-expert term scaled under the predicted placement (its coefficient is about 0 here)
    hs = kc.static_predict(sd, "same-loads-hot-half", loads, hot_scale=0.5)[0]
    assert hs["hot_scale"] == 0.5 and hs["predicted_static_wait_ms"] <= hs["fit_static_wait_ms"] + 1e-12
    weak = json.loads(json.dumps(sd))
    weak["collectives"][0]["load_fits"]["end_lateness_us_vs_load_excess_and_hottest"]["r2"] = 0.1
    assert kc.static_predict(weak, "half", half) == []
    # a parts file that books no layer (-1, vLLM's): the launch index stands for the layer with launch_layers
    for L in sdi[("decode-only", "c")].values():
        L["layer"] = -1
    assert "load_fits" not in kc._static_dynamic_summary(sdi, steps, loads, {"A": 0, "B": 1})["collectives"][0]
    by_launch = kc._static_dynamic_summary(sdi, steps, loads, {"A": 0, "B": 1}, launch_layers=True)["collectives"][0]
    assert by_launch["load_fits"]["end_lateness_us_vs_rank_load_excess"]["us_per_unit"] == pytest.approx(100.0)
    md = "\n".join(kc.static_dynamic_markdown(sd))
    assert "| decode-only | c | 3.0 | 0.002 / 0.002 / 0.000 / 0.002 | 0.012 / 0.012 / 0.000 / 0.012 |" in md
    assert "end_lateness_us_vs_rank_load_excess | 6 | 1.000 | 100.0 |" in md


def test_skew_in_predicts_from_a_saved_static_dynamic(tmp_path):
    """--skew-in SKEW_JSON --skew-static-predict LABEL=JSON: STATIC_PREDICT_RULE from a saved --skew-static result,
    without the trace; refused for a result without static_dynamic."""
    us = 1000
    sdi = {("decode-only", "c"): {occ: dict(layer=occ, group="plain", rows=[
        ({"A": 0, "B": 0}, {"A": 10 * us, "B": (10 + 2 * ex) * us}, "A") for _ in range(2)])
        for occ, ex in enumerate((2, 4, 6))}}
    loads = {L: dict(loads=[1.0 - x, 1.0 + x], hottest=[0.1, 0.1 + x]) for L, x in enumerate((0.02, 0.04, 0.06))}
    sd = kc._static_dynamic_summary(sdi, {("decode-only", "c"): {(0, 0), (0, 1)}}, loads, {"A": 0, "B": 1})
    saved = tmp_path / "skew.json"
    saved.write_text(json.dumps({"static_dynamic": sd}))
    half = tmp_path / "half.json"
    half.write_text(json.dumps({"rows": [dict(layer=L, rank_loads_after=[1.0 - x / 2, 1.0 + x / 2],
                                              rank_hottest_after=[0.1, 0.1 + x / 2])
                                         for L, x in enumerate((0.02, 0.04, 0.06))]}))
    out_json = tmp_path / "pred.json"
    out = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--skew-in", str(saved),
                          "--skew-static-predict", f"half={half}", "--skew-static-load-kind", "total",
                          "--skew-static-predict-json", str(out_json)], check=True, capture_output=True, text=True).stdout
    assert "| half | decode-only | c | 3 (1.000) |" in out
    assert json.loads(out_json.read_text())[0]["predicted_end_static_ms"] == pytest.approx(0.006)
    saved.write_text(json.dumps({"groups": []}))
    bad = subprocess.run([sys.executable, os.path.join(HERE, "kernel_components.py"), "--skew-in", str(saved),
                          "--skew-static-predict", f"half={half}"], capture_output=True, text=True)
    assert bad.returncode == 2 and "has no static_dynamic" in bad.stderr


def test_static_predict_of_the_draft_launches_from_the_drafts_loads(tmp_path):
    """STATIC_PREDICT_RULE over the DSpark draft's launches (layer < 0, the k-th draft layer k), given the draft's rank
    loads under the measured and a predicted draft placement: the target layers' plane fit (here 100 us per unit of
    load excess, intercept 0) applied to both; a draft placement that halves the excess halves the draft launch's
    measured static part (2 us -> 1 us a step) and the target's prediction is unchanged; without the draft's loads the
    draft keeps its measured part (as before); from the CLI with --skew-in, the measured side read as the JSON's before."""
    us = 1000
    sdi = {("decode-only", "c"): {}}
    for occ, ex in enumerate((2, 4, 6)):
        sdi[("decode-only", "c")][occ] = dict(layer=occ, group="plain", rows=[
            ({"A": 1 * us, "B": 0}, {"A": 10 * us, "B": (10 + 2 * ex) * us}, "A") for _ in range(2)])
    sdi[("decode-only", "c")][3] = dict(layer=-1, group="draft", rows=[
        ({"A": 0, "B": 0}, {"A": 0, "B": 4 * us}, "A") for _ in range(2)])
    steps = {("decode-only", "c"): {(0, 0), (0, 1)}}
    loads = {L: dict(loads=[1.0 - x, 1.0 + x], hottest=[0.1, 0.1 + x]) for L, x in enumerate((0.02, 0.04, 0.06))}
    sd = kc._static_dynamic_summary(sdi, steps, loads, {"A": 0, "B": 1})
    half = {L: dict(loads=[1.0 - x / 2, 1.0 + x / 2], hottest=[0.1, 0.1 + x / 2]) for L, x in enumerate((0.02, 0.04, 0.06))}
    measured = {0: dict(loads=[0.96, 1.04], hottest=[0.1, 0.14])}
    halved = {0: dict(loads=[0.98, 1.02], hottest=[0.1, 0.12])}
    without = kc.static_predict(sd, "half", half)[0]
    assert without["predicted_end_static_ms"] == pytest.approx(0.002 + 0.006) and "draft_launches" not in without
    pr = kc.static_predict(sd, "half", half, draft_loads=halved, draft_measured=measured)[0]
    assert pr["launches"] == 3 and pr["draft_launches"] == 1
    assert pr["draft_measured_end_static_ms"] == pytest.approx(0.002)
    assert pr["draft_predicted_static_wait_ms"] == pytest.approx(pr["draft_fit_static_wait_ms"] / 2)
    assert pr["draft_predicted_end_static_ms"] == pytest.approx(0.001)
    assert pr["predicted_end_static_ms"] == pytest.approx(0.001 + 0.006)
    assert [r.get("draft_layer") for r in pr["per_launch"]] == [None, None, None, 0]
    assert "The DSpark draft's launches" in "\n".join(kc.static_predict_markdown([pr]))
    same = kc.static_predict(sd, "same", loads, draft_loads=measured, draft_measured=measured)[0]
    assert same["predicted_end_static_ms"] == pytest.approx(same["measured_end_static_ms"])
    saved = tmp_path / "skew.json"
    saved.write_text(json.dumps({"static_dynamic": sd}))
    tgt = tmp_path / "half.json"
    tgt.write_text(json.dumps({"rows": [dict(layer=L, rank_loads_after=v["loads"], rank_hottest_after=v["hottest"])
                                        for L, v in half.items()]}))
    drf = tmp_path / "draft.json"
    drf.write_text(json.dumps({"rows": [dict(layer=0, rank_loads_before=measured[0]["loads"],
                                             rank_hottest_before=measured[0]["hottest"],
                                             rank_loads_after=halved[0]["loads"], rank_hottest_after=halved[0]["hottest"])]}))
    cli = [sys.executable, os.path.join(HERE, "kernel_components.py"), "--skew-in", str(saved), "--skew-static-load-kind",
           "total", "--skew-static-predict", f"half={tgt}"]
    out_json = tmp_path / "pred.json"
    subprocess.run(cli + ["--skew-static-draft-loads", str(drf), "--skew-static-predict-draft", f"half={drf}",
                          "--skew-static-predict-json", str(out_json)], check=True, capture_output=True, text=True)
    got = json.loads(out_json.read_text())[0]
    assert got["draft_predicted_end_static_ms"] == pytest.approx(0.001)
    assert got["predicted_end_static_ms"] == pytest.approx(0.007)
    for extra, says in ((["--skew-static-predict-draft", f"half={drf}"], "needs --skew-static-draft-loads"),
                        (["--skew-static-draft-loads", str(drf)], "no --skew-static-predict-draft"),
                        (["--skew-static-draft-loads", str(drf), "--skew-static-predict-draft", f"other={drf}"],
                         "no --skew-static-predict of that label")):
        bad = subprocess.run(cli + extra, capture_output=True, text=True)
        assert bad.returncode == 2 and says in bad.stderr, bad.stderr


def test_collective_skew_static_split_leaves_the_result_unchanged_without_it(tmp_path):
    """--skew-static adds static_dynamic only: every other key of the result is the one without it; its start wait is
    the groups' arrival wait (STATIC_DYNAMIC_RULE: the mean of the latest lateness is the arrival wait)."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "expert dispatch", "kernel": "^coll1$"},
                      {"part": "routed experts", "kernel": "^st2$"}, {"part": "expert combine", "kernel": "^coll2$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "expert dispatch", "routed experts", "expert combine", "glue"], "default": "other",
            "anchor": "^prep$"}
    ks = []
    t0 = 1_000_000_000
    for step, (a1, a2) in enumerate(((10, 30), (12, 20), (10, 25), (11, 30))):
        t = t0 + step * 100_000
        for agent, att in (("Agent 1", a1), ("Agent 2", a2)):
            ks += [(t, t + 1000, "prep", agent), (t + 1000, t + att * 1000, "attn", agent),
                   (t + att * 1000, t + 41_000, "coll1", agent), (t + 41_000, t + 51_000 + (5000 if agent == "Agent 1" else 0),
                                                                  "st2", agent),
                   (t + 51_000 + (5000 if agent == "Agent 1" else 0), t + 71_000, "coll2", agent)]
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    plain = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"))
    res = kc.collective_skew([str(p)], spec, ("coll1=^coll1$", "coll2=^coll2$"), static_split=True)
    assert "static_dynamic" not in plain and [k for k in res if k != "static_dynamic"] == list(plain)
    assert json.dumps({k: v for k, v in res.items() if k != "static_dynamic"}, sort_keys=True) == \
        json.dumps(plain, sort_keys=True)
    sd = {c["collective"]: c for c in res["static_dynamic"]["collectives"]}
    aw = {g["collective"]: g["ms_per_rank_step"]["arrival_wait"] for g in res["groups"] if g["step_type"] == "decode-only"}
    for name in ("coll1", "coll2"):
        assert sd[name]["ms_per_rank_step"]["start_wait_ms"] == pytest.approx(aw[name])
    # coll2: Agent 1's stage 2 always 5 us longer, so it arrives 5 us late in every step: all static, 2.5 us a step
    assert sd["coll2"]["ms_per_rank_step"]["start_static_ms"] == pytest.approx(0.0025)
    assert sd["coll2"]["launches"][0]["start"]["static_late_rank"] == "Agent 1"


def test_rows_spread_skips_a_window_without_every_rank():
    st = lambda t, n: dict(start=t, shape=dict(decode_requests=n), line=None)
    per = {0: {"A": dict(steps=[st(0, 10)]), "B": dict(steps=[st(0, 14)])},
           1: {"A": dict(steps=[st(10**9, 12)])}}
    rs = lambda: dict(type="decode-only", n=1, late={"A": 1.0, "B": 2.0}, c=0.0, cn=0, aw=1e6)
    out = kc._rows_spread_summary({(0, 0): rs(), (1, 0): rs()}, per, "decode-only", "MegaMoEStage1")
    assert out["steps"] == 1 and out["ranks"] == 2 and out["per_rank"]["B"]["live_mean"] == 14


def _gap_res(out, d_steps, d_rows, d_parts, p_steps, p_rows, p_parts, syms, mix=None):
    """One window on one agent for --decompose-gap: decode-only and prefill-carrying steps with their booked part ms,
    the traced decode_requests shape (p_rows None: a TokenSpeed Mix round, its rows from mix = (lines, rows)), the
    decode-only kernels syms [(part, kernel, dispatches, total_ms)] and AgentX tokens out."""
    def by(steps, rows, parts):
        ms = sum(parts.values())
        b = dict(steps=steps, wall_ms=ms, busy_ms=ms, idle_ms=0.0, kernel_ms=ms, parts=dict(parts))
        b["shape"] = {"decode_requests": dict(steps=steps, sum=float(rows), median=rows / steps)} if rows is not None else {}
        return b
    rounds = {"0": dict(prefill_tokens_est=100.0, mix_lines=0, extend_tokens=100.0)}
    if mix:
        rounds["0"].update(mix_lines=mix[0], extend_tokens=100.0 + 6 * mix[1])
    w = dict(agent="Agent 1", window_index=0, steps_span_s=1.0, rounds=rounds,
             symbols={"decode-only": [dict(part=p, kernel=k, dispatches=n, total_ms=ms) for p, k, n, ms in syms]},
             by_type={"decode-only": by(d_steps, d_rows, d_parts), "prefill-carrying": by(p_steps, p_rows, p_parts)},
             aiperf=dict(output_tokens=out, output_tokens_by_phase={"profiling": out}))
    res = {"windows": [w]}
    ag = res["aggregate"] = kc.trace_aggregate(res, "profiling")
    ag["work_source"] = "client-log"
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=ag["prefill_tokens"])
    return res


def test_decompose_gap_kernel_and_normalization_terms_add_up():
    """--decompose-gap: the last side's decode ms per 1k of a row (a --group) minus each reference's is split exactly
    into kernel terms by symbol (with each part's booked-minus-listed time, the paired-end split to peer wait) and the
    normalization factors r_d, m, a, c of n = 1000 (decode-only + prefill-carrying rank-steps) / output tokens;
    --gap-rows-fit adds the kernel at equal rows from two references' line."""
    # vLLM-like references: one fused launch, 40 a step; 2 ms a step of it moved to peer wait
    v1 = _gap_res(1146.4, 10, 790, {"fused": 135.0, "peer": 6.0}, 1, 80, {"fused": 20.0},
                  [("fused", "moe_fused_bm128", 400, 141.0)])
    v2 = _gap_res(1000.0, 10, 560, {"fused": 110.0}, 1, 58, {"fused": 15.0}, [("fused", "moe_fused_bm64", 400, 110.0)])
    # TokenSpeed-like: dispatch + combine + zeroing, Mix rounds' rows from the log
    ts = _gap_res(1000.0, 10, 760, {"disp": 122.0, "comb": 8.0, "zero": 3.0, "peer": 40.0}, 1, None, {"disp": 30.0},
                  [("disp", "MegaMoEStage12", 400, 144.0), ("comb", "MegaMoECombine", 400, 27.0),
                   ("zero", "_zero_padded_moe_rows_kernel", 400, 3.0)], mix=(1, 75))
    groups = {"MoE": ["fused", "disp", "comb", "zero"]}
    acc = {"v1": 3.51, "v2": 3.51, "ts": 3.505}
    dg = kc.decompose_gap([("v1", v1), ("v2", v2), ("ts", ts)], "MoE", groups, acc, rows_fit=("v1", "v2"))
    s = {x["label"]: x for x in dg["sides"]}
    # b = booked ms a decode-only rank-step; n = 1000 x 11 steps / tokens; V = b x n = the attribution's decode figure
    assert s["v1"]["b"] == pytest.approx(13.5) and s["ts"]["b"] == pytest.approx(13.3)
    assert s["v1"]["n"] == pytest.approx(11000 / 1146.4) and s["ts"]["decode_ms_per_1k"] == pytest.approx(13.3 * 11.0)
    for x in dg["sides"]:
        q = x["factors"]
        assert x["closure"] == pytest.approx(0.0, abs=1e-9)
        assert x["n"] == pytest.approx(1000.0 / (q["r_d"] * q["m"] * q["a"] * q["c"]))
    # ts: 760 rows over 10 decode-only steps + 75 Mix rows; m = 835 / (76 x 11)
    assert s["ts"]["factors"]["r_d"] == pytest.approx(76.0) and s["ts"]["factors"]["m"] == pytest.approx(835 / 836)
    assert s["ts"]["factors"]["c"] == pytest.approx(1000.0 / (835 * 3.505))
    for c in dg["comparisons"]:
        assert c["kernel_total"] + c["normalization_total"] == pytest.approx(c["gap"])
        assert abs(c["residual"]) < 1e-9
        lv = kc._log_mean(s["ts"]["decode_ms_per_1k"], s[c["reference"]]["decode_ms_per_1k"])
        assert c["kernel_total"] == pytest.approx(lv * math.log(s["ts"]["b"] / s[c["reference"]]["b"]))
        t = {(x["part"], x["kernel"]): x for x in c["kernel_terms"]}
        # the dispatch's split: 122 booked - 144 listed = -2.2 ms a step, scaled like every kernel term
        assert t[("disp", "")]["last"]["ms_per_step"] == pytest.approx(-2.2)
        assert t[("disp", "")]["ms_per_1k"] == pytest.approx(-2.2 * c["kernel_scale"])
        assert t[("zero", "_zero_padded_moe_rows_kernel")]["ms_per_1k"] == pytest.approx(0.3 * c["kernel_scale"])
        eq = c["equal_rows"]
        assert sum(x["ms_per_1k"] for x in eq["terms"]) == pytest.approx(c["gap"])
        # the line through v1 (79, 13.5) and v2 (56, 11.0): 2.5 / 23 ms a row
        assert eq["slope"] == pytest.approx(2.5 / 23)
        assert eq["b_ref_at_last_rows"] == pytest.approx(s[c["reference"]]["b"] + 2.5 / 23 * (76.0 - s[c["reference"]]["factors"]["r_d"]))
    assert kc._log_mean(2.0, 2.0) == 2.0
    md = "\n".join(kc.decompose_gap_markdown(dg))
    assert "#### ts minus v1" in md and "| booked minus listed (to peer wait; below the list) | disp |" in md
    assert "At equal rows (the line through v1 and v2" in md
    with pytest.raises(ValueError, match="needs --acceptance"):
        kc.decompose_gap([("v1", v1), ("ts", ts)], "MoE", groups, {"v1": 3.51})


def _rank_windows(agents, rounds_by_window):
    """Windows of the given agents, each with one decode-only and one prefill-carrying step type, the AgentX tokens
    and the rounds of three DP ranks (rounds_by_window: index -> (output tokens, {dp: (decode tokens, prefill)}))."""
    ws = []
    for i, (out, rounds) in rounds_by_window.items():
        for a in agents:
            by = {"decode-only": dict(steps=10, wall_ms=100.0, busy_ms=100.0, idle_ms=0.0, kernel_ms=100.0,
                                      parts={"a": 100.0}),
                  "prefill-carrying": dict(steps=1, wall_ms=50.0, busy_ms=50.0, idle_ms=0.0, kernel_ms=50.0,
                                           parts={"a": 50.0})}
            ws.append(dict(agent=a, window_index=i, steps_span_s=1.0, by_type=by, symbols={},
                           aiperf=dict(output_tokens=out, output_tokens_by_phase={"profiling": out}),
                           rounds={q: dict(decode_generated_tokens=d, prefill_tokens_est=p) for q, (d, p) in rounds.items()}))
    return {"windows": ws}


def test_trace_aggregate_credits_only_traced_ranks_work():
    """TRACED_RANKS_RULE: with a DP rank's kernel trace missing, each window's AgentX tokens are scaled by the traced
    DP ranks' share of the Decode lines' committed tokens and the prefill tokens are the traced ranks' only; with
    every rank traced the aggregate is unchanged (no traced_rank_work key)."""
    rw = {0: (1000.0, {"0": (300.0, 10.0), "1": (300.0, 20.0), "2": (400.0, 30.0)}),
          1: (500.0, {"0": (100.0, 5.0), "1": (100.0, 5.0), "2": (0.0, 40.0)})}
    full = kc.trace_aggregate(_rank_windows(["Agent 2", "Agent 3", "Agent 4"], rw), "profiling")
    assert full["output_tokens"] == 1500.0 and full["prefill_tokens"] == 110.0
    assert "traced_rank_work" not in full
    part = kc.trace_aggregate(_rank_windows(["Agent 2", "Agent 3"], rw), "profiling")
    # window 0: 600 of 1000 committed tokens on DP 0-1; window 1: 200 of 200
    assert part["output_tokens"] == pytest.approx(1000.0 * 0.6 + 500.0 * 1.0)
    assert part["prefill_tokens"] == 40.0
    t = part["traced_rank_work"]
    assert t["traced"] == ["0", "1"] and t["windows"] == {"0": pytest.approx(0.6), "1": pytest.approx(1.0)}
    assert t["decode_share"] == pytest.approx(1100.0 / 1500.0) and t["prefill_share"] == pytest.approx(40.0 / 110.0)
    # agents named out of order map by agent_ranks: Agent 3 is DP 2 here, so DP 1 is the missing one
    res = _rank_windows(["Agent 2", "Agent 3"], rw)
    res["agent_ranks"] = {"Agent 2": 0, "Agent 3": 2}
    alt = kc.trace_aggregate(res, "profiling")
    assert alt["output_tokens"] == pytest.approx(1000.0 * 0.7 + 500.0 * 0.5)
    assert alt["prefill_tokens"] == 85.0 and alt["traced_rank_work"]["traced"] == ["0", "2"]


def test_collective_skew_late_split_against_mean_median_earliest(tmp_path):
    """--collective-skew --skew-late-split: the last arriver's pre-segment against the ranks' mean, the median-arrival
    rank and the earliest rank (LATE_SPLIT_RULE): attention lasts 1 us a request and a 'topk' kernel 2 us on every
    rank, so against each reference the late rank's extra time is all attention, its rows add up to the late start
    minus the reference's start, and the cross-rank slope of attention is 1 us per row (topk's 0); per launch the same;
    without the flag the result and the markdown are unchanged."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "indexer+topk", "kernel": "^topk$"},
                      {"part": "expert dispatch", "kernel": "^coll1$"},
                      {"part": "routed experts", "kernel": "^st2$"}, {"part": "expert combine", "kernel": "^coll2$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "indexer+topk", "expert dispatch", "routed experts", "expert combine", "glue"],
            "default": "other", "anchor": "^prep$",
            "step_shape": {"decode_requests": {"kernel": "^prep$", "from": "grid_wg"}}}
    live = [(3, 4, 9), (4, 6, 5), (2, 9, 4), (5, 5, 8), (1, 1, 1)]   # three agents' requests a step; the 5th not closed
    rows = []
    t0 = 1_000_000_000
    for step, trio in enumerate(live):
        t = t0 + step * 100_000
        for agent, n in zip((1, 2, 3), trio):
            a = t + 2000 + n * 1000
            rows += [(t, t + 1000, "prep", agent, 256 * n), (t + 2000, a, "attn", agent, 256),
                     (a, a + 2000, "topk", agent, 256), (a + 2000, t + 40_000, "coll1", agent, 256),
                     (t + 40_000, t + 50_000, "st2", agent, 256), (t + 50_000, t + 90_000, "coll2", agent, 256)]
    p = tmp_path / "1_kernel_trace.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                    "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size", "Scratch_Size", "VGPR_Count",
                    "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                    "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"])
        for i, (s, e, n, a, gx) in enumerate(rows):
            w.writerow(["KERNEL_DISPATCH", a, 1, 1, 1, i, i, n, i, s, e, 0, 0, 32, 0, 16, 256, 1, 1, gx, 1, 1])
    colls = ("coll1=^coll1$", "coll2=^coll2$")
    plain = kc.collective_skew([str(p)], spec, colls)
    res = kc.collective_skew([str(p)], spec, colls, late_split=True)
    assert "late_split" not in plain and [k for k in res if k != "late_split"] == list(plain)
    assert json.dumps({k: v for k, v in res.items() if k != "late_split"}, sort_keys=True) == json.dumps(plain, sort_keys=True)
    ls = res["late_split"]
    assert ls["references"] == ["mean", "median", "earliest"]
    (g,) = [g for g in ls["groups"] if g["collective"] == "coll1"]
    # steps 2-4 have a pre-segment (the previous step's coll2): requests (4, 6, 5), (2, 9, 4), (5, 5, 8)
    # late rank's extra attention against mean / median / earliest: (6-5, 6-5, 6-4), (9-5, 9-4, 9-2), (8-6, 8-5, 8-5)
    assert g["decomposed_instances"] == 3
    exp = {"mean": (1 + 4 + 2) / 3, "median": (1 + 5 + 3) / 3, "earliest": (2 + 7 + 3) / 3}
    for r, v in exp.items():
        rr = g["refs"][r]["rows_us_per_instance"]
        assert rr["attention"] == pytest.approx(v) and rr.get("indexer+topk", 0.0) == pytest.approx(0.0)
        assert rr[kc.LATE_SUM] == pytest.approx(v)
        assert sum(x for k, x in rr.items() if k != kc.LATE_SUM) == pytest.approx(rr[kc.LATE_SUM])
        assert g["refs"][r]["cause_c_us_per_instance"] == pytest.approx(v)
    # the mean reference is collective_skew's own decomposition
    (og,) = [x for x in res["groups"] if x["collective"] == "coll1"]
    assert g["refs"]["mean"]["rows_us_per_instance"]["attention"] == pytest.approx(
        og["late_decomposition_us_per_instance"]["attention"])
    assert g["refs"]["median"]["kernels_us_per_instance"][0] == {"part": "attention", "kernel": "attn",
                                                                 "us": pytest.approx(3.0)}
    (b,) = [b for b in ls["launches"] if b["collective"] == "coll1"]
    assert b["launch"] == 0 and b["refs"]["earliest"]["rows_us_per_instance"]["attention"] == pytest.approx(4.0)
    sl = {(r["layer_group"], r["part"], r["kernel"]): r for r in ls["kernel_slopes"]}
    att = sl[(kc.LATE_STEP_GROUP, "attention", "attn")]
    assert att["steps"] == 3 and att["points"] == 9 and att["rows"]["us_per_row"] == pytest.approx(1.0)
    assert att["rows"]["pearson"] == pytest.approx(1.0) and att["rows"]["ms_per_rank_step_per_row"] == pytest.approx(1e-3)
    assert sl[(kc.LATE_STEP_GROUP, "indexer+topk", "topk")]["rows"]["us_per_row"] is None   # no spread: no slope
    assert att["context"]["us_per_1k_tokens"] is None and att["plane"] is None   # no rounds log: no context
    assert sl[(kc.LATE_STEP_GROUP, "(cause C parts)", None)]["rows"]["us_per_row"] == pytest.approx(1.0)
    md = "\n".join(kc.late_split_markdown(ls))
    assert "Late rank's pre-segment against three references" in md and "| decode-only | coll1 | **all** |" in md
    sp = tmp_path / "parts.json"
    sp.write_text(json.dumps(spec))
    cmd = [sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts", str(sp),
           "--collective-skew", "--skew-collective", colls[0], "--skew-collective", colls[1]]
    env = dict(os.environ, PYTHONHASHSEED="0")   # the existing by-kernel lists order exact ties by set order
    base = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env).stdout
    full = subprocess.run(cmd + ["--skew-late-split"], check=True, capture_output=True, text=True, env=env).stdout
    assert full.startswith(base.rstrip("\n")) and "Late rank's pre-segment against three references" in full[len(base):]


def test_collective_skew_late_rank_work_tells_slower_from_more_work(tmp_path):
    """--skew-late-rank-work (LATE_RANK_WORK_RULE): agents 1 and 2 spend 1 us a request in attention, agent 3 1.5 us;
    the other ranks' line predicts agent 3's excess from its rows alone, so its residual is the extra 0.5 us a
    request times its mean requests (5, 4, 8 in the three decomposed steps), its time per row 1.5 us; topk (2 us on
    every rank) leaves no residual; without the flag the late split is unchanged key for key."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "attention", "kernel": "^attn$"}, {"part": "indexer+topk", "kernel": "^topk$"},
                      {"part": "expert dispatch", "kernel": "^coll1$"},
                      {"part": "routed experts", "kernel": "^st2$"}, {"part": "expert combine", "kernel": "^coll2$"},
                      {"part": "glue", "kernel": "^prep$"}],
            "rows": ["attention", "indexer+topk", "expert dispatch", "routed experts", "expert combine", "glue"],
            "default": "other", "anchor": "^prep$",
            "step_shape": {"decode_requests": {"kernel": "^prep$", "from": "grid_wg"}}}
    live = [(3, 4, 9), (4, 6, 5), (2, 9, 4), (5, 5, 8), (1, 1, 1)]
    us_per_request = {1: 1000, 2: 1000, 3: 1500}
    rows = []
    t0 = 1_000_000_000
    for step, trio in enumerate(live):
        t = t0 + step * 100_000
        for agent, n in zip((1, 2, 3), trio):
            a = t + 2000 + n * us_per_request[agent]
            rows += [(t, t + 1000, "prep", agent, 256 * n), (t + 2000, a, "attn", agent, 256),
                     (a, a + 2000, "topk", agent, 256), (a + 2000, t + 40_000, "coll1", agent, 256),
                     (t + 40_000, t + 50_000, "st2", agent, 256), (t + 50_000, t + 90_000, "coll2", agent, 256)]
    p = tmp_path / "1_kernel_trace.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Kernel_Id", "Kernel_Name",
                    "Correlation_Id", "Start_Timestamp", "End_Timestamp", "LDS_Block_Size", "Scratch_Size", "VGPR_Count",
                    "Accum_VGPR_Count", "SGPR_Count", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
                    "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"])
        for i, (s, e, n, a, gx) in enumerate(rows):
            w.writerow(["KERNEL_DISPATCH", a, 1, 1, 1, i, i, n, i, s, e, 0, 0, 32, 0, 16, 256, 1, 1, gx, 1, 1])
    colls = ("coll1=^coll1$", "coll2=^coll2$")
    plain = kc.collective_skew([str(p)], spec, colls, late_split=True)
    res = kc.collective_skew([str(p)], spec, colls, late_split=True, late_rank_work=True)
    strip = lambda ls: {k: ([{kk: vv for kk, vv in r.items() if kk != "per_rank"} for r in v] if k == "kernel_slopes"
                            else v) for k, v in ls.items() if k != "rank_work_rule"}
    assert "rank_work_rule" not in plain["late_split"]
    assert json.dumps(strip(res["late_split"]), sort_keys=True) == json.dumps(plain["late_split"], sort_keys=True)
    sl = {(r["layer_group"], r["part"], r["kernel"]): r for r in res["late_split"]["kernel_slopes"]}
    att = sl[(kc.LATE_STEP_GROUP, "attention", None)]["per_rank"]
    a3 = att["3"]
    assert a3["points"] == 3 and a3["rows"] == pytest.approx(17 / 3) and a3["context_k"] is None
    assert a3["us_per_row"] == pytest.approx(1.5) and att["1"]["us_per_row"] == pytest.approx(1.0)
    assert a3["others_fit"]["kind"] == "rows" and a3["others_fit"]["us_per_row"] == pytest.approx(1.0)
    assert a3["residual_us"] == pytest.approx(0.5 * 17 / 3) and a3["residual_ms_per_rank_step"] == pytest.approx(0.5 * 17 / 3e3)
    assert att["1"]["residual_us"] < 0 and att["2"]["residual_us"] < 0
    topk = sl[(kc.LATE_STEP_GROUP, "indexer+topk", None)]["per_rank"]
    assert all(v["residual_us"] is None or v["residual_us"] == pytest.approx(0.0) for v in topk.values())
    md = "\n".join(kc.late_rank_work_markdown(res["late_split"]))
    assert "| (the whole step) | attention | 3 | 3 |" in md and "+2.8" in md
    kat = sl[(kc.LATE_STEP_GROUP, "attention", "attn")]["per_rank"]["3"]   # the whole step's kernels too
    assert kat["residual_us"] == pytest.approx(0.5 * 17 / 3)
    md0 = "\n".join(kc.late_rank_work_markdown(res["late_split"], kernel_min_us=0.0))
    assert "Kernels of the whole step" in md0 and "| attention | `attn` |" in md0 and "+2.8" in md0.split("`attn`")[1]
    rg = kc.late_rank_groups(res["late_split"], [("fast", ["1", "2"]), ("slow", ["3"])])
    (att_g,) = [r for r in rg["parts"] if r["part"] == "attention"]
    assert att_g["groups"]["slow"]["residual_us"] == pytest.approx(0.5 * 17 / 3)
    assert att_g["last_minus_first_residual_us"] == pytest.approx(
        0.5 * 17 / 3 - (att["1"]["residual_us"] + att["2"]["residual_us"]) / 2)
    res["late_split"]["rank_groups"] = rg
    assert "| attention | " in "\n".join(kc.late_rank_work_markdown(res["late_split"])).split("Rank groups")[1]
    assert "counterfactual" not in res["late_split"]   # without --skew-static: no counterfactual
    cf = kc.collective_skew([str(p)], spec, colls, late_split=True, late_rank_work=True,
                            static_split=True)["late_split"]["counterfactual"]
    sc = cf["scenarios"]
    assert cf["measured_wait_ms"] > 0 and set(sc) == {"speed equalized", "work equalized", "both"}
    assert sc["speed equalized"]["gain_ms"] > 0 and sc["both"]["wait_ms"] <= cf["measured_wait_ms"]
    assert sc["both"]["gain_ms"] == pytest.approx(cf["measured_wait_ms"] - sc["both"]["wait_ms"])
    sp = tmp_path / "parts.json"
    sp.write_text(json.dumps(spec))
    cmd = [sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts", str(sp),
           "--collective-skew", "--skew-collective", colls[0], "--skew-collective", colls[1]]
    env = dict(os.environ, PYTHONHASHSEED="0")
    bad = subprocess.run(cmd + ["--skew-late-rank-work"], capture_output=True, text=True, env=env)
    assert bad.returncode == 2 and "--skew-late-rank-work extends --skew-late-split" in bad.stderr
    bad = subprocess.run(cmd + ["--skew-late-split", "--skew-late-rank-groups", "a=1"], capture_output=True, text=True,
                         env=env)
    assert bad.returncode == 2 and "--skew-late-rank-groups extends --skew-late-rank-work" in bad.stderr
    grouped = subprocess.run(cmd + ["--skew-late-split", "--skew-late-rank-work", "--skew-late-rank-groups", "fast=1,2",
                                    "--skew-late-rank-groups", "slow=3"], check=True, capture_output=True, text=True,
                             env=env).stdout
    assert "Rank groups" in grouped and "slow - fast residual us (share)" in grouped
    base = subprocess.run(cmd + ["--skew-late-split"], check=True, capture_output=True, text=True, env=env).stdout
    full = subprocess.run(cmd + ["--skew-late-split", "--skew-late-rank-work"], check=True, capture_output=True,
                          text=True, env=env).stdout
    assert full.startswith(base.rstrip("\n")) and "Per-rank time at equal work" in full[len(base):]


def test_launch_timeline_mark_classes(tmp_path):
    """--launch-timeline-mark-classes: the marks' positions per arrival class and per rank (the early rank's combine
    mark starts 4 us later on its own clock); without it the result is unchanged key for key."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "shared expert", "kernel": "^(quant|gemm1|reduce|gemm2)$"},
                      {"part": "moe", "kernel": "^MegaMoE"}, {"part": "glue", "kernel": "^prep$|^add$"}],
            "rows": ["shared expert", "moe", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    _timeline_trace(p, {"Agent 1": 10_000, "Agent 2": 14_000}, combine=True)
    plain = kc.launch_timeline([str(p)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",))
    res = kc.launch_timeline([str(p)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",), mark_classes=True)
    v = res["types"]["decode-only"]
    assert json.dumps({t: {k: x for k, x in w.items() if not k.startswith("marks_by_")} for t, w in res["types"].items()},
                      sort_keys=True) == json.dumps(plain["types"], sort_keys=True)
    assert "marks_by_class" not in plain["types"]["decode-only"]
    (e,) = v["marks_by_class"]["early 0-5 us"]
    (l,) = v["marks_by_class"]["last arriver"]
    assert e["start_us"] == pytest.approx(20.0) and l["start_us"] == pytest.approx(16.0) and e["launches"] == 4
    assert v["marks_by_class"]["all"][0]["start_us"] == pytest.approx(18.0)
    assert v["marks_by_rank"]["Agent 2"][0]["end_us"] == pytest.approx(19.0)
    assert "Marks by arrival class" in "\n".join(kc.launch_timeline_markdown(res))


def test_launch_timeline_lanes_resume_against_the_gate_and_the_part(tmp_path):
    """--launch-timeline-lanes: the resume kernel (the add) runs on the shared expert's lane (queue 4), not on the
    gate's (the MoE launch on queue 1); the trace has no Correlation_Id, so the graph segment reads '-'; the shared
    expert ends after the gate here. A trace whose add follows the combine on its own queue in the same
    Correlation_Id reads 'yes / no / same'. Without the option the result is unchanged key for key."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "shared expert", "kernel": "^(quant|gemm1|reduce|gemm2)$"},
                      {"part": "moe", "kernel": "^MegaMoE"}, {"part": "glue", "kernel": "^prep$|^add$"}],
            "rows": ["shared expert", "moe", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    _timeline_trace(p, {"Agent 1": 10_000, "Agent 2": 14_000}, combine=True)
    plain = kc.launch_timeline([str(p)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",))
    res = kc.launch_timeline([str(p)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",), lanes=True)
    assert json.dumps({t: {k: x for k, x in w.items() if k != "resume_lanes"} for t, w in res["types"].items()},
                      sort_keys=True) == json.dumps(plain["types"], sort_keys=True)
    assert "resume_lanes" not in plain["types"]["decode-only"] and "lanes_rule" not in plain
    rl = res["types"]["decode-only"]["resume_lanes"]
    assert rl["launches"] == 8 and rl["all"]["resume_gap_us"] == pytest.approx(3.0)   # add at 36, the combine ends 33
    (c,) = rl["classes"]
    assert (c["gate_lane"], c["part_lane"], c["segment"], c["share"]) == ("no", "yes", "-", 1.0)
    assert rl["part_end"] == [dict(label="part ended after the gate", share=1.0, launches=8, per_rank_step=1.0,
                                   resume_gap_us=pytest.approx(3.0), resume_gap_us_p10_p50_p90=[pytest.approx(3.0)] * 3,
                                   resume_ms_per_rank_step=pytest.approx(0.003))]
    assert rl["kernels"][0]["gate"] == "MegaMoECombine" and rl["kernels"][0]["kernel"] == "add"
    assert "| no | yes | - | 1.000 |" in "\n".join(kc.launch_timeline_markdown(res))
    # the add on the combine's queue in its Correlation_Id, the shared expert done before the combine ends
    q = tmp_path / "2_kernel_trace.csv"
    with open(q, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Correlation_Id", "Kernel_Name", "Start_Timestamp",
                    "End_Timestamp", "Workgroup_Size_X", "Grid_Size_X"])
        for step in range(5):
            t = 1_000_000_000 + step * 100_000
            for s_, e, n, qq, corr in ((t, t + 1000, "prep", 1, 7), (t + 2000, t + 4000, "quant", 4, 8),
                                       (t + 5000, t + 9000, "gemm1", 4, 8), (t + 10_000, t + 30_000, "MegaMoEStage12", 1, 7),
                                       (t + 30_000, t + 33_000, "MegaMoECombine", 1, 7), (t + 34_000, t + 35_000, "add", 1, 7)):
                w.writerow(["KERNEL_DISPATCH", "Agent 1", qq, 20, corr, n, s_, e, 256, 512])
    r2 = kc.launch_timeline([str(q)], spec, "^MegaMoEStage1", marks=("^MegaMoECombine$",), lanes=True)
    rl2 = r2["types"]["decode-only"]["resume_lanes"]
    (c2,) = rl2["classes"]
    assert (c2["gate_lane"], c2["part_lane"], c2["segment"]) == ("yes", "no", "same")
    assert rl2["part_end"][0]["label"] == "part ended before the gate" and rl2["all"]["resume_gap_us"] == pytest.approx(1.0)


PETIT_ADD = "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, int>"


def _petit_layer_trace(path, calls=6):
    """A petit_layer.py --shared-expert fork trace (default order, one rank): per call k, the shared expert forked
    before MegaMoEStage12_k on queue 4 (quantize at -30 us, gate/up GEMM -25 to +40), Stage12 on queue 1 (0 to 290),
    SwiGLU (250) and the down GEMM (256 to 280) on queue 4, the combine on queue 1 (290 to 300), the BF16 add on
    queue 4 (312); calls 400 us apart."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        rows = []
        for c in range(calls):
            t = 1_000_000_000 + c * 400_000
            rows += [(t - 30_000, t - 26_000, "gluon_quantize_fp8_group32_kernel", 4),
                     (t - 25_000, t + 40_000, "gluon_mm_mxfp8_kernel", 4), (t, t + 290_000, "MegaMoEStage12", 1),
                     (t + 250_000, t + 255_000, "gluon_silu_and_mul_kernel", 4),
                     (t + 256_000, t + 280_000, "gluon_mm_mxfp8_kernel", 4),
                     (t + 290_000, t + 300_000, "MegaMoECombine", 1), (t + 312_000, t + 314_000, PETIT_ADD, 4)]
        for s_, e, n, q in sorted(rows):
            w.writerow(["KERNEL_DISPATCH", "Agent 1", q, 20, n, s_, e, 256, 512])


def test_launch_timeline_part_window_takes_the_shared_expert_forked_before_the_anchor(tmp_path):
    """--launch-timeline-part-window on parts-petit-layer.json: the shared expert of call k starts before
    MegaMoEStage12_k, the step anchor, so it lies in step k - 1 and by default joins call k - 1's group (at +370 us);
    with a 50-us window it joins call k's (at -30), the last step gives up call 5's kernels (its step is unclosed) and
    the first step has none from before it. The resume gap is the add's either way; the part's last kernel is then the
    down GEMM, ending before the gate. Default 0: the result is unchanged key for key."""
    spec = kc.read_parts(os.path.join(HERE, "parts-petit-layer.json"))
    p = tmp_path / "1_kernel_trace.csv"
    _petit_layer_trace(p)
    args = ([str(p)], spec, "^MegaMoEStage1")
    kw = dict(marks=("^MegaMoECombine",), lanes=True)
    plain = kc.launch_timeline(*args, **kw)
    assert json.dumps(kc.launch_timeline(*args, part_window_us=0.0, **kw), sort_keys=True) == \
        json.dumps(plain, sort_keys=True)
    assert "part_window_us" not in plain and "Part window" not in "\n".join(kc.launch_timeline_markdown(plain))
    v = plain["types"]["decode-only"]
    by = {r["label"]: r for r in v["positions"]}
    assert v["rank_steps"] == 5 and by["gluon_quantize_fp8_group32_kernel#0"]["start_us"] == pytest.approx(370.0)
    assert by["gluon_quantize_fp8_group32_kernel#0"]["launches"] == 5   # every call's group took the next call's
    assert v["classes"]["all"]["part_kernels"] == pytest.approx(4.0)
    assert v["resume_lanes"]["part_end"][0]["label"] == "part ended after the gate"   # the next call's GEMM
    res = kc.launch_timeline(*args, part_window_us=50.0, **kw)
    assert res["part_window_us"] == 50.0 and res["part_window_rule"] == kc.LAUNCH_TIMELINE_PART_WINDOW_RULE
    w = res["types"]["decode-only"]
    by = {r["label"]: r for r in w["positions"]}
    q = by["gluon_quantize_fp8_group32_kernel#0"]
    assert q["launches"] == 4 and q["start_us"] == pytest.approx(-30.0)   # calls 1-4; call 0's is in no step
    assert by["gluon_silu_and_mul_kernel#0"]["launches"] == 5
    assert by["gluon_silu_and_mul_kernel#0"]["start_us"] == pytest.approx(250.0)
    assert w["classes"]["all"]["part_kernels"] == pytest.approx((2 + 4 * 4) / 5)
    assert w["classes"]["all"]["resume_gap_us"] == pytest.approx(12.0) == v["classes"]["all"]["resume_gap_us"]
    assert w["classes"]["all"]["tail_us"] == pytest.approx(-10.0)   # the down GEMM ends 10 us before Stage12
    assert v["classes"]["all"]["tail_us"] == pytest.approx(150.0)   # by default the next call's GEMM (to +440)
    (pe,) = w["resume_lanes"]["part_end"]
    assert pe["label"] == "part ended before the gate" and pe["launches"] == 5
    assert all(r["start_us"] < 300.0 for r in w["positions"])   # no next call's kernel left in a group
    assert "Part window 50 us" in "\n".join(kc.launch_timeline_markdown(res))
    with pytest.raises(ValueError):
        kc.launch_timeline(*args, part_window_us=-1.0)
    # steps from the combine: the next call's quantize and GEMM lie in Stage12's own step, beyond a 10-us reach
    comb = ([str(p)], dict(spec, anchor="^MegaMoECombine$"), "^MegaMoEStage1")
    lab = "gluon_quantize_fp8_group32_kernel#0"
    rows = kc.launch_timeline(*comb, reach_us=10.0)["types"]["decode-only"]["positions"]
    assert lab not in {r["label"] for r in rows}
    q = {r["label"]: r for r in kc.launch_timeline(*comb, reach_us=10.0, part_window_us=50.0)["types"][
        "decode-only"]["positions"]}[lab]
    assert q["launches"] == 5 and q["start_us"] == pytest.approx(-30.0)
    cli = [sys.executable, os.path.join(HERE, "kernel_components.py"), "--trace", str(p), "--parts",
           os.path.join(HERE, "parts-petit-layer.json"), "--launch-timeline", "^MegaMoEStage1",
           "--launch-timeline-mark", "^MegaMoECombine"]
    out = subprocess.run(cli + ["--launch-timeline-part-window", "50"], check=True, capture_output=True, text=True)
    assert "Part window 50 us" in out.stdout
    bad = subprocess.run(cli + ["--launch-timeline-part-window", "-1"], capture_output=True, text=True)
    assert bad.returncode == 2 and "must be >= 0" in bad.stderr

def _steps_side(dec, pre, dreq, pre_tok, prefill_shape=None, symbols=(), windows=()):
    """A --trace-json result for compare_steps / rebook tests: dec / pre (steps, wall_ms, idle_ms, {part: ms summed})."""
    by = {}
    for t, (n, wall, idle, parts) in (("decode-only", dec), ("prefill-carrying", pre)):
        shape = {"decode_requests": {"steps": n, "sum": dreq[t] * n}} if dreq.get(t) else {}
        if t == "prefill-carrying" and prefill_shape:
            shape["prefill_tokens"] = {"steps": prefill_shape[0], "sum": prefill_shape[1]}
        by[t] = dict(steps=n, wall_ms=wall * n, idle_ms=idle * n, parts=dict(parts), shape=shape,
                     kernel_ms=sum(parts.values()), busy_ms=sum(parts.values()))
    ag = {"windows": [0], "by_type": by, "output_tokens": 1000.0, "prefill_tokens": pre_tok,
          "symbols": [dict(s) for s in symbols]}
    ag["attribution"] = kc.trace_attribution(ag, prefill_tokens=pre_tok, output_tokens=1000.0)
    return {"windows": list(windows), "aggregate": ag}


def test_compare_steps_rows_fit_and_trace_prefill():
    """--steps-rows-fit A,B: the reference's decode cost per part is the line through two traces of that engine at
    different rows (STEPS_ROWS_FIT_RULE); --steps-prefill trace: prefill tokens from the trace's prefill_tokens shape
    when it covers at least 90 % of the type's steps (STEPS_PREFILL_RULE)."""
    # reference A: 80 rows, attention 8 ms a decode-only step; B: 60 rows, 7 ms: line 7 + 0.05 x (r - 60)
    a = _steps_side((10, 20.0, 0.0, {"attention": 80.0}), (2, 100.0, 0.0, {"attention": 2 * 8.0 + 400.0}),
                    {"decode-only": 80, "prefill-carrying": 80}, 1000.0, prefill_shape=(2, 40000.0))
    b = _steps_side((10, 18.0, 0.0, {"attention": 70.0}), (2, 90.0, 0.0, {"attention": 2 * 7.0 + 300.0}),
                    {"decode-only": 60, "prefill-carrying": 60}, 1000.0)
    x = _steps_side((4, 30.0, 0.0, {"attention": 40.0}), (2, 120.0, 0.0, {"attention": 2 * 30.0}),
                    {"decode-only": 70, "prefill-carrying": 70}, 2000.0)
    sides = [("a", a), ("b", b), ("x", x)]
    cs = kc.compare_steps(sides, {"decode-only": 0.5, "prefill-carrying": 0.5}, rows_fit=("a", "b"), prefill="trace")
    att = {r["part"]: r for r in cs["rows"]}["attention"]["sides"]["x"]
    # decode-only: x 10 ms at 70 rows against the line's 7.5 (not 8 / 80 x 70 = 7.0)
    assert att["decode-only"]["ref_equiv_ms"] == pytest.approx(7.5)
    assert att["decode-only"]["excess_ms"] == pytest.approx(2.5)
    # a's prefill share 400 ms over the trace's 40,000 tokens (not the log's 1,000): 0.01 ms a token; x's 1,000 tokens
    # a step (its log tokens, no shape) cost 10 ms beside the line's 7.5 at its 70 rows
    assert cs["work"]["a"]["prefill-carrying"]["prefill_tokens"] == pytest.approx(20000.0)
    assert cs["work"]["x"]["prefill-carrying"]["prefill_tokens"] == pytest.approx(1000.0)
    assert att["prefill-carrying"]["ref_equiv_ms"] == pytest.approx(7.5 + 0.01 * 1000.0)
    assert cs["rows_fit"]["lines"]["attention"]["slope"] == pytest.approx(0.05)
    assert "the line through a and b" in "\n".join(kc.compare_steps_markdown(cs))
    # default: unchanged (per request, the log's tokens)
    cs0 = kc.compare_steps(sides, {"decode-only": 0.5, "prefill-carrying": 0.5})
    att0 = {r["part"]: r for r in cs0["rows"]}["attention"]["sides"]["x"]
    assert att0["decode-only"]["ref_equiv_ms"] == pytest.approx(7.0) and "rows_fit" not in cs0
    with pytest.raises(ValueError):
        kc.compare_steps([("a", a), ("a2", a), ("x", x)], {}, rows_fit=("a", "a2"))


def test_rebook_moves_kernels_between_parts():
    """--rebook FROM:REGEX=TO: matching kernels' ms leave FROM and join TO per step type, in the aggregate and the
    windows, and the attribution is recomputed; nothing else changes (REBOOK_RULE)."""
    syms = [dict(step_type="decode-only", part="indexer+topk", kernel="Cijk_Alik_router", dispatches=40, total_ms=6.0,
                 us_per_dispatch=150.0),
            dict(step_type="decode-only", part="indexer+topk", kernel="walk32", dispatches=10, total_ms=10.0,
                 us_per_dispatch=1000.0),
            dict(step_type="prefill-carrying", part="indexer+topk", kernel="Cijk_Alik_router", dispatches=8,
                 total_ms=4.0, us_per_dispatch=500.0)]
    win = {"window_index": 0, "agent": "Agent 2",
           "by_type": {"decode-only": {"steps": 10, "parts": {"indexer+topk": 16.0}}},
           "symbols": {"decode-only": [dict(syms[0]), dict(syms[1])]}}
    res = _steps_side((10, 20.0, 0.0, {"indexer+topk": 16.0, "router": 2.0}),
                      (2, 100.0, 0.0, {"indexer+topk": 8.0, "router": 1.0}), {"decode-only": 50}, 1000.0,
                      symbols=syms, windows=[win])
    new, moves = kc.rebook_side(res, [("indexer+topk", "^Cijk_", "router")])
    by = new["aggregate"]["by_type"]
    assert by["decode-only"]["parts"]["indexer+topk"] == pytest.approx(10.0)
    assert by["decode-only"]["parts"]["router"] == pytest.approx(8.0)
    assert by["prefill-carrying"]["parts"]["router"] == pytest.approx(5.0)
    assert new["windows"][0]["by_type"]["decode-only"]["parts"]["router"] == pytest.approx(6.0)
    rows = {r["part"]: r for r in new["aggregate"]["attribution"]["rows"]}
    assert rows["router"]["decode_ms_per_step"] == pytest.approx(0.8)
    assert [(m["step_type"], m["ms"]) for m in moves] == [("decode-only", 6.0), ("prefill-carrying", 4.0)]
    assert res["aggregate"]["by_type"]["decode-only"]["parts"]["router"] == pytest.approx(2.0)  # input untouched
    assert by["decode-only"]["wall_ms"] == res["aggregate"]["by_type"]["decode-only"]["wall_ms"]
    assert "| s | `indexer+topk:^Cijk_=router` | decode-only | 1 | 4.00 | 0.6000 |" in "\n".join(
        kc.rebook_markdown({"s": moves}))
    assert all("unlisted_ms" not in m for m in moves)


def test_rebook_names_the_kernels_below_the_window_lists(capsys):
    """r3-tk3: a FROM kernel below a window's 4 x --top cut is not searched; the move says how many ms were not."""
    sym = dict(step_type="decode-only", part="norms+elementwise", kernel="big", dispatches=10, total_ms=9.0,
               us_per_dispatch=900.0)
    win = {"window_index": 0, "agent": "Agent 2", "by_type": {"decode-only": {"steps": 10, "parts": {"norms+elementwise": 9.5}}},
           "symbols": {"decode-only": [dict(sym)]}, "symbols_cut": {"decode-only": {"norms+elementwise": [1, 0.5]}}}
    res = _steps_side((10, 20.0, 0.0, {"norms+elementwise": 9.5}), (1, 10.0, 0.0, {}), {"decode-only": 50}, 1000.0,
                      symbols=[sym], windows=[win])
    _, moves = kc.rebook_side(res, [("norms+elementwise", "^big$", "router")])
    assert moves[0]["ms"] == pytest.approx(9.0) and moves[0]["unlisted_ms"] == pytest.approx(0.5)
    assert "0.500 ms of norms+elementwise kernels, decode-only, are below the windows' kernel lists" in \
        capsys.readouterr().err


def test_symbol_sums_and_rank_work():
    """--symbol-sum NAME=REGEX: matching kernels by part per step type with their share of the wall (SYMBOL_SUM_RULE);
    --rank-work: the largest DP rank's prefill tokens over the mean per window, from a trace's per-agent shape or a
    TokenSpeed window's logged rounds (RANK_WORK_RULE)."""
    syms = [dict(step_type="decode-only", part="dense projections", kernel="Cijk_wo_a", dispatches=400, total_ms=20.0,
                 us_per_dispatch=50.0),
            dict(step_type="decode-only", part="router", kernel="Cijk_gate", dispatches=400, total_ms=6.0,
                 us_per_dispatch=15.0),
            dict(step_type="decode-only", part="dense projections", kernel="gluon_mm", dispatches=100, total_ms=9.0,
                 us_per_dispatch=90.0)]
    res = _steps_side((10, 40.0, 0.0, {"dense projections": 29.0, "router": 6.0}), (1, 500.0, 0.0, {}),
                      {"decode-only": 70}, 1000.0, symbols=syms)
    ss = kc.symbol_sums([("ts", res)], [("hipBLASLt", "^Cijk_")])["ts"]["hipBLASLt"]["decode-only"]
    assert ss["ms"] == pytest.approx(2.6) and ss["dispatches"] == pytest.approx(80.0)
    assert ss["parts"]["router"]["ms"] == pytest.approx(0.6) and ss["share"] == pytest.approx(2.6 / 40.0)
    assert "**all parts**" in "\n".join(kc.symbol_sums_markdown({"ts": {"hipBLASLt": {"decode-only": ss}}}))
    vwin = lambda agent, tok: {"window_index": 0, "agent": agent,
                               "by_type": {"prefill-carrying": {"steps": 2, "shape": {"prefill_tokens": {"sum": tok}}}}}
    v = {"windows": [vwin("Agent 2", 60000.0), vwin("Agent 3", 20000.0)]}
    rw = kc.rank_work(v)
    assert rw["pooled_ratio"] == pytest.approx(1.5) and rw["source"] == "trace shape"
    t = {"windows": [{"window_index": 0, "agent": "Agent 2", "rounds": {"0": {"prefill_tokens_est": 30.0},
                                                                         "1": {"prefill_tokens_est": 10.0}}},
                     {"window_index": 0, "agent": "Agent 3", "rounds": {"0": {"prefill_tokens_est": 99.0},
                                                                         "1": {"prefill_tokens_est": 1.0}}}]}
    rt = kc.rank_work(t)  # the first agent's record of a window
    assert rt["windows"][0]["ratio"] == pytest.approx(1.5) and rt["source"] == "log rounds"
    assert "| v | 0 | 60000, 20000 | 1.500 |" in "\n".join(kc.rank_work_markdown({"v": rw}))


def _bins_spec():
    return {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "comm", "kernel": "nccl"}, {"part": "glue", "kernel": "prep"},
                      {"part": "gemm", "kernel": "^gemm"}],
            "rows": ["comm", "glue", "gemm"], "default": "other", "anchor": "^prep$", "collective_kernel": "nccl",
            "step_types": [{"type": "prefill-carrying", "kernel": "^pf$"}], "step_type_default": "decode-only",
            "step_type_scope": "dp", "dp_step_tol_us": 5}


def test_step_records_book_each_rank_step_as_the_aggregate(tmp_path):
    """--step-records: one record per rank-step of the asked joint type; its parts (the peer wait split per launch),
    idle and overlap add up to its wall, and the records sum to the aggregate's parts (STEP_RECORDS_RULE)."""
    ks = []
    for step in range(5):
        t = step * 100_000
        for agent, (g0, g1) in (("Agent 1", (2000, 30_000)), ("Agent 2", (2000, 10_000))):
            ks.append((t, t + 1000, "prep", agent))
            if step % 2 == 1:
                ks.append((t + 1000, t + 2000, "pf", agent))
            ks.append((t + g0, t + g1, "gemm_a", agent))
            ks.append((t + g1 + 1000 if agent == "Agent 2" else t + g1, t + 50_000, "ncclDevKernel", agent))
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], _bins_spec(), clock_offset=10.0, step_records={"prefill-carrying"})
    recs = res["step_records"]
    assert len(recs) == 4 and {r["joint_type"] for r in recs} == {"prefill-carrying"}   # steps 1 and 3, 2 ranks
    for r in recs:
        assert sum(r["parts"].values()) + r["idle_ms"] - r["overlap_ms"] == pytest.approx(r["wall_ms"])
        assert sum(r["parts_share"].values()) + r["idle_ms"] == pytest.approx(r["wall_ms"])
        assert r["start_utc_epoch"] == pytest.approx(r["start_ns"] / 1e9 + 10.0)
        assert r["symbols"]["gemm\tgemm_a"][0] == 1
    a1 = [r for r in recs if r["agent"] == "Agent 1"]
    # Agent 1's launch runs 30..50 us, Agent 2's 11..50: the shorter (20 us) is the transfer, Agent 2 waits 19 us
    assert all(r["parts"]["comm"] == pytest.approx(0.020) for r in recs)
    assert all(r["parts"].get(kc.PEER_WAIT, 0.0) == pytest.approx(0.0) for r in a1)
    w1 = next(w for w in res["windows"] if w["agent"] == "Agent 2")["by_type"]["prefill-carrying"]
    a2 = [r for r in recs if r["agent"] == "Agent 2"]
    for q in ("comm", "gemm", kc.PEER_WAIT):
        assert sum(r["parts"].get(q, 0.0) for r in a2) == pytest.approx(w1["parts"].get(q, 0.0))
    assert "pid" not in recs[0]
    tagged = kc.trace_windows([str(p)], _bins_spec(), clock_offset=10.0, step_records={"prefill-carrying"},
                              record_pids=True)
    assert [r.pop("pid") for r in tagged["step_records"]] == [1] * 4
    assert tagged == res
    assert "step_records" not in kc.trace_windows([str(p)], _bins_spec())


def _bins_record(agent, wi, start_ns, tokens, wall, gemm, wait, kernel="gemm_a"):
    return dict(agent=agent, window_index=wi, start_ns=start_ns, start_utc_epoch=1000.0 + start_ns / 1e9,
                wall_ms=wall, busy_ms=wall, kernel_ms=wall, idle_ms=0.0, overlap_ms=0.0, type="prefill-carrying",
                joint_type="prefill-carrying", shape={"prefill_tokens": tokens, "decode_requests": 10.0},
                parts={"gemm": gemm, kc.PEER_WAIT: wait, "glue": wall - gemm - wait},
                symbols={"gemm\t" + kernel: [3, gemm]})


def test_decode_bins_require_each_rank_shape_and_allow_zero_rows():
    recs = [_bins_record(str(i), 0, 0, 0, 30, 20, 1) for i in range(2)]
    with pytest.raises(ValueError, match="decode-only"):
        kc.step_passes(recs, decode_rows=True)
    for r, n in zip(recs, (0, 9)):
        r.update(joint_type="decode-only", shape={"decode_requests": n})
    ps, info = kc.step_passes(recs, decode_rows=True)
    assert (ps[0]["T"], ps[0]["Tmax"], ps[0]["tmax_rank"]) == (9, 9, 1)
    assert not kc.step_passes(recs)[0]
    recs[0]["shape"] = {}
    ps, info = kc.step_passes(recs, decode_rows=True)
    assert not ps and info["missing_rows"] == 1


def _dep8_records(tmp_path, iterations=(15368,), decode=False):
    log = tmp_path / "server.stdout.log"
    records, lines = [], []
    for dp in range(8):
        lines.append(f"vllm-step-anchor dp={dp} wall=998 sync_us=90 pid={123 + dp}")
        n = 79 + dp
        ctx, tokens = (0, 0) if decode else (6, 22138)
        for j, i in enumerate(iterations):
            t = 1000 + .010 * j + .0001 * dp
            lines.append(f"vllm-step dp={dp} i={i} start={t} end={t + .010} gpu_ms=10 ctx_reqs={ctx} "
                         f"ctx_tokens={tokens} gen_reqs={n} gen_tokens={6*n} dummy=0 read=1001")
        r = _bins_record(f"Agent {10 - dp}", 0, 3000000 + 100000 * dp, 0 if decode else 22114, 10, 5, 1)
        r["pid"] = 123 + dp
        r["shape"].update(decode_requests=n + ctx, query_tokens=768 if decode else 22624 + 32 * dp)
        if decode:
            r["joint_type"] = "decode-only"
        records.append(r)
    log.write_text("\n".join(lines))
    return log, records


def test_vllm_indexed_work_and_prep(tmp_path):
    log, records = _dep8_records(tmp_path)
    prep = _bins_record("Agent 10", 0, 0, 0, 3, 1, 0)
    prep.update(pid=123, shape={}, joint_type="prefill-only")
    records.append(prep)
    proxy, _ = kc.step_passes(records, prep_ms=100)
    ps, info = kc.step_passes(records, prep_ms=100, vllm_log=log)
    p, = ps
    assert info["merged_prep"] == 1 and info["agent_ranks"]["Agent 10"] == 0
    assert p["iteration"] == 15368 and p["rows"][0] == 79 and p["context_requests"][0] == 6
    assert p["tokens"][0] == 22138 and p["rejection_rows"][0] == 85 and p["inferred_prompt"][0] == 22114
    assert p["wall_ms"] == proxy[0]["wall_ms"] and p["views"]["mean"] == proxy[0]["views"]["mean"]
    assert info["windows"][0]["rows"] == sum(range(79, 87))
    assert "inferred" in info["work_source"]


def test_vllm_identical_neighbors_need_a_unique_sequence(tmp_path):
    log, records = _dep8_records(tmp_path, (40, 41), decode=True)
    following = [dict(r, start_ns=r["start_ns"] + 10000000, start_utc_epoch=r["start_utc_epoch"] + .010)
                 for r in records]
    ps, _ = kc.step_passes(records + following, decode_rows=True, vllm_log=log)
    assert [p["iteration"] for p in ps] == [40, 41]
    _, info = kc.step_passes(following, decode_rows=True, vllm_log=log)
    assert info["dropped"] == {"ambiguous": 1}


def test_vllm_duplicate_pass_and_grid_warning(tmp_path):
    log, records = _dep8_records(tmp_path)
    records[0]["symbols"]["verify\t_rejection_kernel"] = [1, 0]
    assert "Inferred" in kc.step_passes(records)[1]["shape_warning"]
    duplicate = [dict(r, start_ns=r["start_ns"] + 12000000, start_utc_epoch=r["start_utc_epoch"] + .012)
                 for r in records]
    ps, info = kc.step_passes(records + duplicate, vllm_log=log)
    assert not ps and info["dropped"] == {"reused_or_reversed": 2}


def test_vllm_decode_rows_and_split_edge(tmp_path):
    log, records = _dep8_records(tmp_path, decode=True)
    clipped = [dict(r, window_index=1) for r in records[:-1]]
    ps, info = kc.step_passes(records + clipped, decode_rows=True, vllm_log=log)
    assert len(ps) == 1 and ps[0]["T"] == sum(range(79, 87)) and info["few_rank_records"] == 7
    assert ps[0]["query_slots"][0] == 768 and ps[0]["generation_tokens"][0] == 474


@pytest.mark.parametrize("fault", ["ambiguous", "fragment", "wrong_grid", "wrong_end", "no_clock", "no_pid",
                                   "rank_swap", "missing_timer", "gap", "duplicate"])
def test_vllm_no_substitution(tmp_path, fault):
    indices = {"ambiguous": (1, 2), "gap": (1, 3), "duplicate": (1, 1)}.get(fault, (1,))
    log, records = _dep8_records(tmp_path, indices)
    if fault == "fragment":
        records[0]["shape"] = {}
    if fault == "wrong_grid":
        records[0]["shape"]["decode_requests"] = 79
    if fault == "wrong_end":
        records[0]["wall_ms"] = 100
    if fault == "rank_swap":
        records[0]["pid"], records[1]["pid"] = records[1]["pid"], records[0]["pid"]
    if fault == "missing_timer":
        log.write_text(log.read_text().split("vllm-step dp=7")[0])
    if fault in ("no_pid", "no_clock"):
        del records[0]["pid" if fault == "no_pid" else "start_utc_epoch"]
    if fault in ("no_pid", "no_clock", "missing_timer", "gap", "duplicate"):
        with pytest.raises(ValueError, match="needs|timer"):
            kc.step_passes(records, vllm_log=log)
    else:
        ps, info = kc.step_passes(records, vllm_log=log)
        reason = {"ambiguous": "ambiguous", "fragment": "missing_body"}.get(fault, "unmatched")
        assert not ps and info["dropped"] == {reason: 1}


def test_step_bins_passes_tokens_setter_and_excess(tmp_path):
    """--step-bins: ranks within the tolerance form a pass (a pass short of ranks is dropped), tokens from the shape
    (B) or the server log's round before the pass (A), the setter is the rank with the least peer wait; per bin A - B,
    the fits through T and the served-distribution excess (binned and fitted) (STEP_BINS_RULE)."""
    a_recs, b_recs = [], []
    # A: two passes of 2 ranks; gemm = 1 + 0.001 x T a rank's own share; B: gemm = 0.0005 x T
    for i, toks in enumerate(((10_000, 30_000), (20_000, 60_000))):
        t0 = i * 1_000_000_000
        T = sum(toks)
        for r, (agent, tk) in enumerate(zip(("A0", "A1"), toks)):
            a_recs.append(_bins_record(agent, 0, t0 + 1000 * r, 0.0, 100.0 + T / 1000, 1.0 + 0.001 * T,
                                       0.0 if r == 1 else 5.0))
            b_recs.append(_bins_record("B" + str(r), 0, t0 + 1000 * r, float(tk), 90.0 + T / 1000, 0.0005 * T,
                                       0.0 if r == 0 else 3.0))
    a_recs.append(_bins_record("A0", 0, 5_000_000_000, 0.0, 50.0, 1.0, 0.0))   # alone: dropped
    log = tmp_path / "server.log"
    with open(log, "w") as f:
        for i, toks in enumerate(((10_000, 30_000), (20_000, 60_000))):
            for q, tk in enumerate(toks):
                ts = dt.datetime.fromtimestamp(1000.0 + i - 0.040, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                f.write(f"[ts] {ts}  INFO ts_control::batch_log: Mix batch. #dp-rank: {q}, #new-seq: 2, "
                        f"#new-token: {tk + 6 * 4}, #cached-token: 0, #running-req: 6, #queue-req: 0\n")
    kc._round_lines.cache_clear()
    rounds = kc._bins_log_rounds(str(log))
    assert [sorted(r[1].values()) for r in rounds] == [[10_000, 30_000], [20_000, 60_000]]
    pa, ia = kc.step_passes(a_recs, rounds=rounds, sums=[("G", re.compile("^gemm"))],
                            rebook=[("glue", re.compile("x"), "gemm")])
    pb, ib = kc.step_passes(b_recs)
    assert ia["few_ranks"] == 1 and len(pa) == 2 and len(pb) == 2
    assert pa[0]["T"] == 40_000 and pa[0]["Tmax"] == 30_000 and pa[0]["tmax_rank"] == 1
    assert pa[0]["log_lag_ms"] == pytest.approx(40.0, abs=0.01) and pa[0]["setter_rank"] == 1
    assert pb[1]["T"] == 80_000 and pb[1]["setter_rank"] == 0
    assert pa[0]["views"]["setter"]["sym: G"] == pytest.approx(1.0 + 0.001 * 40_000)
    sb = kc.step_bins([("A", pa, ia), ("B", pb, ib)], weights={"40000-80000": 0.5, "80000-120000": 0.5})
    by = {b["bin"]: b for b in sb["bins"]["sum_tokens"]}
    assert by["40000-80000"]["sides"]["A"]["passes"] == 1 and "80000-120000" in by
    fa, fb = sb["fits"]["A"]["setter"]["gemm"], sb["fits"]["B"]["setter"]["gemm"]
    assert fa["intercept"] == pytest.approx(1.0) and 1e3 * fa["slope"] == pytest.approx(1.0)
    assert 1e3 * fb["slope"] == pytest.approx(0.5)
    sv = sb["served"]["B"]["setter"]["gemm"]
    # binned: 0.5 x (41 - 20) + 0.5 x (81 - 40) = 31; fitted at A's bin T (40k, 80k): the same lines, the same 31
    assert sv["binned"] == pytest.approx(31.0) and sv["fitted"] == pytest.approx(31.0) and sv["binned_share"] == 1.0
    assert sb["served"]["B"]["setter"]["wall"]["binned"] == pytest.approx(10.0)
    assert sb["sides"]["A"]["setter_is_tmax"] == 1.0 and sb["sides"]["B"]["setter_is_tmax"] == 0.0
    md = "\n".join(kc.step_bins_markdown(sb))
    assert "## bins by sum_tokens" in md and "| gemm |" in md


def test_busy_shares_split_concurrent_time_fairly():
    """BUSY_SHARE_RULE: two kernels overlapping 10 us each get 5 of it; the shares add up to the busy union; a clip
    to [lo, hi] cuts them."""
    ks = [dict(start=0, end=30_000), dict(start=20_000, end=40_000), dict(start=50_000, end=60_000)]
    sh = kc.busy_shares_ns(ks)
    assert sh == [pytest.approx(25_000), pytest.approx(15_000), pytest.approx(10_000)]
    assert sum(sh) == pytest.approx(kc.busy_union_ns(ks))
    assert kc.busy_shares_ns(ks, 25_000, 55_000) == [pytest.approx(2_500), pytest.approx(12_500), pytest.approx(5_000)]


def test_step_records_share_books_the_concurrent_kernel_once(tmp_path):
    """--step-records parts_share: an auxiliary-stream kernel wholly beside the main one gets half of their common time,
    the collective's share splits into its part and the peer wait as its duration does (BUSY_SHARE_RULE)."""
    ks = []
    for step in range(4):
        t = step * 100_000
        for agent, c0 in (("Agent 1", 40_000), ("Agent 2", 20_000)):
            ks.append((t, t + 1000, "prep", agent))
            ks.append((t + 1000, t + 2000, "pf", agent))
            ks.append((t + 2000, t + 20_000, "gemm_a", agent))
            ks.append((t + c0, t + 60_000, "ncclDevKernel", agent))
            if agent == "Agent 2":
                ks.append((t + 30_000, t + 50_000, "gemm_aux", agent))   # beside the collective
    p = tmp_path / "1_kernel_trace.csv"
    _write_rocprof(p, ks)
    res = kc.trace_windows([str(p)], _bins_spec(), step_records={"prefill-carrying"})
    a2 = [r for r in res["step_records"] if r["agent"] == "Agent 2"]
    assert len(a2) == 3
    for r in a2:
        # comm 40 us (20 transfer + 20 wait), 20 us of it beside gemm_aux: share 30 us, 15 transfer + 15 wait
        assert r["parts_share"]["gemm"] == pytest.approx(0.018 + 0.010)
        assert r["parts_share"]["comm"] == pytest.approx(0.015) and r["parts_share"][kc.PEER_WAIT] == pytest.approx(0.015)
        assert r["symbols"]["gemm\tgemm_aux"][2] == pytest.approx(0.010)
        assert sum(r["parts_share"].values()) + r["idle_ms"] == pytest.approx(r["wall_ms"])


def test_readme_books_copybuffer_before_stage1_only_with_direct_routes_off():
    """r3-copy: the README called every __amd_rocclr_copyBuffer launch before MegaMoEStage1 Petit's dispatch
    preparation, which r3-mixparts' handoff relied on; at the EP8 default (direct routes) Petit issues none and a Mix
    pass's copies are the MIXED attention's prompt rows. The MegaMoE sentence names the condition and the copies'
    owner, and keeps the position booking the code does."""
    text = open(os.path.join(HERE, "README.md"), encoding="utf-8").read()
    assert "`__amd_rocclr_copyBuffer` launches before it that prepare it" not in text
    sentence = text[text.index("(`MegaMoEStage1` the expert dispatch"):text.index("`MegaMoEStage2` the routed experts")]
    for words in ("`TOKENSPEED_PETIT_DIRECT_ROUTES` off", "at the default Petit issues none",
                  "MIXED attention's prompt-row copies", "booked as the dispatch by position"):
        assert words in sentence, words


def test_copy_sites_by_site_call_bytes_and_anchor_position(tmp_path):
    """--copy-sites: every __amd_rocclr_copyBuffer launch by the kernel before it, the HIP call that issued it (joined by
    Correlation_Id) and its bytes bound (COPY_BYTES_RULE: grid x 16 below the 131,072-item cap); with an anchor, the
    copies directly after an anchor launch (a skipped kernel between allowed), per step and by the anchor's position."""
    us = 1000
    kernels, api = [], []
    corr = 0

    def launch(name, start, end, grid, fn="hipLaunchKernel"):
        nonlocal corr
        corr += 1
        kernels.append((start, end, name, grid, corr))
        api.append(("HIP_RUNTIME_API", fn, 101, 7, corr, start - 5 * us, start - 4 * us))

    for step in range(2):
        t = 1_000_000_000 + step * 100_000 * us  # steps 100 ms apart
        for layer in range(4):  # 4 prompt attentions a step; positions 0-1 copy 2 MiB+, 2-3 copy 196,608 B
            t0 = t + layer * 1000 * us
            launch("gluon_dsv41_dense_prefill_fp8_kernel", t0, t0 + 300 * us, 4096)
            launch("_pack_kernel", t0 + 301 * us, t0 + 302 * us, 64)
            grid = 131072 if layer < 2 else 12288
            launch("__amd_rocclr_copyBuffer", t0 + 303 * us, t0 + (403 if layer < 2 else 313) * us, grid,
                   "hipMemcpyAsync")
            launch("gluon_dsv41_selected_attention_waves_gfx950", t0 + 320 * us, t0 + 330 * us, 512)
            launch("__amd_rocclr_copyBuffer", t0 + 331 * us, t0 + 336 * us, 4096, "hipMemcpyAsync")
        launch("__amd_rocclr_copyBuffer", t + 5000 * us, t + 5006 * us, 512, "hipMemcpyWithStream")
    kp, ap_ = tmp_path / "101_kernel_trace.csv", tmp_path / "101_hip_api_trace.csv"
    with open(kp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Stream_Id", "Correlation_Id", "Kernel_Name", "Start_Timestamp",
                    "End_Timestamp", "Workgroup_Size_X", "Grid_Size_X"])
        for s_, e, n, g, c in kernels:
            w.writerow(["KERNEL_DISPATCH", "Agent 1", 0, c, n, s_, e, 512, g])
    with open(ap_, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Domain", "Function", "Process_Id", "Thread_Id", "Correlation_Id", "Start_Timestamp",
                    "End_Timestamp"])
        w.writerows(api)
    assert kc.copy_bytes_bound(12288) == 196608 and kc.copy_bytes_bound(131072) is None
    assert kc.parse_edges("0,2", ()) == (0, 2) and kc.parse_edges("", (0, 5)) == (0, 5)
    for bad in ("2,1", "0,0", "0,x"):
        with pytest.raises(ValueError):
            kc.parse_edges(bad, ())
    res = kc.copy_sites(kc.load_rocprof([str(kp)]), kc.load_host_api([str(ap_)]), anchor="dense_prefill",
                        skip="^_pack_kernel$", edges=kc.parse_edges("0,2", ()))
    r = res["Agent 1"]
    assert r["copies"] == 2 * (4 * 2 + 1)
    sites = {(s["after"], s["hip_call"], s["bytes_at_most"]): (s["launches"], s["ms"]) for s in r["sites"]}
    assert sites[("_pack_kernel", "hipMemcpyAsync", None)] == (4, pytest.approx(4 * 0.1))
    assert sites[("_pack_kernel", "hipMemcpyAsync", 196608)] == (4, pytest.approx(4 * 0.01))
    assert sites[("gluon_dsv41_selected_attention_waves_gfx950", "hipMemcpyAsync", 65536)][0] == 8
    assert sites[("__amd_rocclr_copyBuffer", "hipMemcpyWithStream", 8192)][0] == 2
    aa = r["after_anchor"]
    assert aa["steps"] == 2 and aa["copies"] == 8
    assert aa["ms_per_step"]["max"] == pytest.approx(2 * 0.1 + 2 * 0.01)
    assert aa["by_bin"]["0-2"] == {"copies": 4, "ms": pytest.approx(0.4), "us_mean": pytest.approx(100.0)}
    assert aa["by_bin"]["2+"]["copies"] == 4 and aa["by_bin"]["2+"]["us_mean"] == pytest.approx(10.0)
    md = "\n".join(kc.copy_sites_markdown(res))
    assert "| `_pack_kernel` | hipMemcpyAsync | >= 2 MiB | 4 | 0.400 | 100.0 |" in md


def test_prefill_index_call_ms_splits_the_radix_select_route():
    """PILAYER_CALL_RULE: the row selects the radix select takes by default (288+ rows; candidate rows after
    cand32, 16,384 columns, or the block select after block_max over the scorer width / 8, at most 36,864 columns)
    are counted again under their route key; plain rows and wider block selects are not."""
    def call(rows, *ks):
        return [(kc.PINDEX_PACK, rows, 8, 1, 1.0), *ks]

    def k(name, wx, wy, us):
        return {"kernel": name, "wg_x": wx, "wg_y": wy, "start": 0, "end": int(us * 1000)}
    group = [k(n, wx, wy, us) for n, wx, wy, _, us in (
        call(300, ("gluon_dsv41_index_prefill32_gfx950", 100, 9, 1, 50.0), (kc.PINDEX_SELECT, 300, 1, 1, 30.0))
        + call(500, ("gluon_dsv41_index_prefill32_gfx950", 167, 20, 1, 50.0), (kc.PINDEX_SELECT, 500, 1, 1, 7.0),
               (kc.PINDEX_BLOCK_MAX, 500, 4, 1, 2.0), (kc.PINDEX_SELECT, 500, 1, 1, 11.0))
        + call(500, ("gluon_dsv41_index_prefill32_gfx950", 167, 80, 1, 50.0), (kc.PINDEX_SELECT, 500, 1, 1, 9.0),
               (kc.PINDEX_BLOCK_MAX, 500, 4, 1, 2.0), (kc.PINDEX_SELECT, 500, 1, 1, 19.0))
        + call(301, ("gluon_dsv41_index_cand32_gfx950", 12, 16, 1, 5.0), (kc.PINDEX_SELECT, 301, 1, 1, 13.0))
        + call(200, ("gluon_dsv41_index_cand32_gfx950", 12, 16, 1, 5.0), (kc.PINDEX_SELECT, 200, 1, 1, 3.0)))]
    got = kc._pilayer_call_ms([group])
    assert got == pytest.approx({"topk_select window >= 288 rows": 0.030 + 0.007 + 0.011 + 0.009 + 0.019 + 0.013,
                                 "radix route >= 288 rows, block select": 0.011,
                                 "radix route >= 288 rows, candidates": 0.013,
                                 "topk_select window < 288 rows": 0.003})


def _straddle_trace(path, rows=(300, 300, 600, 600, 600)):
    """Two ranks, one Petit-shaped layer a step: the shared expert's GEMM1 (queue 4, 100 workgroups) runs into the
    fused MoE launch (queue 1) by 2 x step us on Agent 1 (the last arriver, 1 us after Agent 2) and not at all on
    Agent 2; each launch ends 20 us after the last arrival plus the last arriver's straddle (slope 1); a
    one-workgroup-a-row mark (zero) before the launch carries the step's rows."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Kind", "Agent_Id", "Queue_Id", "Stream_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
                    "Workgroup_Size_X", "Grid_Size_X"])
        out = []
        for step in range(len(rows) + 1):
            t = 1_000_000_000 + step * 100_000
            r = rows[step] if step < len(rows) else rows[-1]
            x = 2_000 * step
            for agent, start, straddle in (("Agent 1", 11_000, x), ("Agent 2", 10_000, 0)):
                out += [(t, t + 1000, "prep", 4, agent, 256), (t + 2000, t + 4000, "quant", 4, agent, 256),
                        (t + 4000, t + start + straddle, "gemm1", 4, agent, 100 * 256),
                        (t + start - 3000, t + start - 1000, "zero", 1, agent, r * 256),
                        (t + start, t + 11_000 + x + 20_000, "MegaMoEStage12", 1, agent, 256 * 256),
                        (t + 40_000 + x, t + 45_000 + x, "reduce", 4, agent, 256)]
        for s_, e, n, q, a, g in sorted(out):
            w.writerow(["KERNEL_DISPATCH", a, q, 20, n, s_, e, 256, g])


def test_launch_timeline_straddle_fits_the_anchor_against_the_part_running_into_it(tmp_path):
    """--launch-timeline-straddle: X is how far GEMM1 runs into the launch (2 x step us on the last arriver, 0 on the
    other rank), Y the launch's end minus the last arrival and Z the layer's section after the last arrival; Z rises
    one for one with the last arriver's straddle (dZ/dX = 1) in each rows bin from the zero mark's workgroups, the
    reaching launches' GEMM1 holds 100 workgroups; without the option the result is unchanged key for key."""
    spec = {"classifier": "symbol", "regions": [{"region": "step", "start": "^prep$"}],
            "parts": [{"part": "shared expert", "kernel": "^(quant|gemm1|reduce)$"},
                      {"part": "moe", "kernel": "^MegaMoE|^zero$"}, {"part": "glue", "kernel": "^prep$"}],
            "rows": ["shared expert", "moe", "glue"], "default": "other", "anchor": "^prep$"}
    p = tmp_path / "1_kernel_trace.csv"
    _straddle_trace(p)
    args = ([str(p)], spec, "^MegaMoEStage12$")
    plain = kc.launch_timeline(*args, marks=("^zero$",))
    res = kc.launch_timeline(*args, marks=("^zero$",), straddle_rx="^gemm1$", rows_rx="^zero$", rows_edges=(512,))
    assert "straddle" not in plain
    assert json.dumps({k: v for k, v in res.items() if k != "straddle"}, sort_keys=True) == \
        json.dumps(plain, sort_keys=True)
    s = res["straddle"]
    assert s["rule"] == kc.LAUNCH_TIMELINE_STRADDLE_RULE and s["rows_edges"] == [512]
    b = s["types"]["decode-only"]["bins"]
    assert sorted(b) == ["<512", ">=512", "all rows"]
    lo, hi, al = b["<512"], b[">=512"], b["all rows"]
    assert lo["launches"] == 4 and hi["launches"] == 6 and al["launches"] == 10   # steps 0-1 and 2-4, two ranks
    assert lo["rows"] == pytest.approx(300.0) and hi["rows"] == pytest.approx(600.0)
    assert al["z_fit"]["b"] == pytest.approx(1.0) and al["z_fit"]["a"] == pytest.approx(20.0)
    assert al["last_arrivers"] == 5 and hi["z_fit"]["b"] == pytest.approx(1.0)
    assert al["reaching_wg"] == pytest.approx(100.0) and al["reaching_share"] == pytest.approx(0.4)
    # Y: the last arriver's own end minus its start (20 + X), the early rank's end minus the last arrival (20 + X too)
    assert al["y_us"] == pytest.approx(20.0 + 4.0) and al["x_us"] == pytest.approx(2.0)
    assert lo["z_fit"] is None   # two last arrivers: no fit
    bins = {r["bin"]: r for r in al["x_bins"]}
    assert bins["0-2"]["launches"] == 6 and bins["5-10"]["z_us"] == pytest.approx(27.0)
    md = "\n".join(kc.launch_timeline_markdown(res))
    assert "Straddle (" in md and "| all rows | 10 |" in md
    assert "Straddle (" not in "\n".join(kc.launch_timeline_markdown(plain))


def test_symbol_sum_part_counts_only_the_parts_own_launches():
    """--symbol-sum-part: a kernel both the target layers and the DSpark draft launch is summed for the draft alone."""
    rec = {"parts": {"dense projections": 3.0, "DSpark draft": 1.0}, "parts_share": {"dense projections": 2.5,
           "DSpark draft": 0.75}, "idle_ms": 0.25, "overlap_ms": 0.5,
           "symbols": {"dense projections\tgluon_mm_mxfp8_gfx950": [4, 3.0, 2.5],
                       "DSpark draft\tgluon_mm_mxfp8_gfx950": [1, 0.75, 0.5],
                       "DSpark draft\t_block_step_kernel": [5, 0.25, 0.25]}}
    sums = [("gemm", re.compile("^gluon_mm_mxfp8")), ("markov", re.compile("_block_step_kernel"))]
    both = kc._record_rows(rec, (), sums, "share")
    assert both["sym: gemm"] == 3.0 and both["sym: markov"] == 0.25
    draft = kc._record_rows(rec, (), sums, "share", "DSpark draft")
    assert draft["sym: gemm"] == 0.5 and draft["sym: markov"] == 0.25
    assert kc._record_rows(rec, (), sums, "kernel", "DSpark draft")["sym: gemm"] == 0.75
    assert draft["DSpark draft"] == 0.75 and draft["(idle)"] == 0.25


def test_capture_work_requires_explicit_width(monkeypatch, capsys):
    pair = ["--capture-work", "point", "trace", "steps", "parts", "--controls", "h1", "h2"]
    for extra in ([], ["--bins-verify-rows", "5"]):
        monkeypatch.setattr(sys, "argv", ["kernel_components.py", *pair, *pair, *extra])
        with pytest.raises(SystemExit) as exc:
            kc.main()
        assert exc.value.code == 2
        assert "--capture-work requires --bins-verify-rows 6" in capsys.readouterr().err
    with pytest.raises(ValueError, match="6 verification rows"):
        kc.capture_work([], [], 50, 5)
    monkeypatch.setattr(sys, "argv", ["kernel_components.py", *pair, *pair, "--bins-verify-rows", "6"])
    monkeypatch.setattr(kc, "capture_work", lambda captures, controls, slack, width: (slack, width))
    assert kc.main() == (50, 6)


def test_capture_dispatch_lag_and_grid(capsys):
    def row(t, n, p=0):
        return dict(t=t, g=[n]*8, p=[p]*8, active=8, ms=20)

    def interval(ms, n=None):
        x = dict(start_utc_epoch=ms/1000, start_ns=ms*10**6, wall_ms=20,
                 type="decode-only" if n else "prefill-carrying", shape={"decode_requests": n})
        return dict(start_utc_epoch=x["start_utc_epoch"], records=[dict(x) for _ in range(8)])

    rows = [row(.01, 2), row(.03, 3, 42), row(.05, 4), row(.07, 4)]
    passes = [interval(32, 2), interval(52)]
    assert kc._capture_dispatches(passes, rows, 3) == rows[:2]
    assert "alignment 0 2 2" in capsys.readouterr().out
    passes[0]["records"][4]["shape"] = {"decode_requests": 3}
    with pytest.raises(ValueError, match="0 compatible"):
        kc._capture_dispatches(passes, rows, 3)
    with pytest.raises(ValueError, match="2 compatible"):
        kc._capture_dispatches([interval(32, 2)], [row(.01, 2)] * 4, 30)
    with pytest.raises(ValueError, match="uninterrupted"):
        kc._capture_dispatches([interval(32, 2), interval(54)], rows, 5)
    with pytest.raises(ValueError, match="boundary"):
        kc._capture_dispatches([interval(32, 2)], [*rows[:2], row(.09, 4)], 5)


def test_capture_common_cells_exclude_unobserved_and_balance_repeats():
    a, b = [dict(k=1, ms=2), dict(k=2, ms=6), dict(k=2, ms=6)], [dict(k=1), dict(k=2), dict(k=3)]
    groups, control = kc._capture_cells([a, b], lambda r: r["k"])
    assert kc._capture_means(groups, ["ms"]) == "4.0000"
    assert control == [[b[0]], [b[1]]]


def test_capture_hour_minimum_applies_to_every_control_but_not_the_trace(capsys):
    sys.path.insert(0, os.path.join(HERE, "..", "serving"))
    import batch_log as bl
    row = dict(G=70, gm=30, P=10000, pm=9000, ms=5, alt=4, live=11, trace_ms=6)
    samples = {k: [row] * 10 for k in "abcd"}
    samples.update(T=[row], V=[dict(row, G=1)])
    kc._capture_hour_support("M", samples, bl)
    text = capsys.readouterr().out
    assert "covered M T 1 1:70:10000:5.0000 6" in text
    assert "covered M V 0 0:0:0:0.0000 0" in text
    samples["c"].pop()
    kc._capture_hour_support("M", samples, bl)
    assert "covered M T 0 0:0:0:0.0000 0" in capsys.readouterr().out
