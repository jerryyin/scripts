"""Non-GPU tests of kernel_components.py: position-based component assignment of a traced decode step (pytest)."""
import csv
import os
import subprocess
import sys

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
    rows = kc.classify([dict(rank="r0", kernel=n, dur_us=5.0, gap_us=0.0, offset_us=6.0 * j) for j, n in enumerate(names)])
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
    rows = kc.classify([dict(rank="r0", kernel=n, dur_us=5.0, gap_us=0.0, offset_us=6.0 * j) for j, n in enumerate(names)])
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
