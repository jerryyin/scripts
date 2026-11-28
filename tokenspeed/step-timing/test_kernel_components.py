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
