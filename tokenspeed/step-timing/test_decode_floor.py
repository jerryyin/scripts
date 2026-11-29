"""Non-GPU tests of decode_floor.py: header-only weight accounting, TP sharding, distinct experts, KV/indexer, comm."""
import json
import os
import struct
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_floor as df  # noqa: E402

CFG = {"text_config": {
    "hidden_size": 64, "num_hidden_layers": 4, "n_routed_experts": 8, "num_experts_per_tok": 2,
    "dspark_n_routed_experts": 4, "dspark_num_experts_per_tok": 1, "num_attention_heads": 8, "head_dim": 32,
    "sliding_window": 16, "compress_ratios": [0, 2, 1, 1, 0], "kv_source_layer_ids": [1, 2],
    "index_source_layer_ids": [1, 2, 3], "index_topk": 8, "index_n_heads": 2, "index_head_dim": 16,
    "candidate_topk_blocks": 4, "candidate_block_size": 2, "dspark_target_layer_ids": [3],
    "engram_layer_ids": [], "num_nextn_predict_layers": 1}}


def write_ckpt(path, tensors):
    """A checkpoint of headers only (data offsets are recorded, the data region is left empty)."""
    header, off = {}, 0
    for name, (dt, shape) in tensors.items():
        n = df.numel(shape) * df.DTYPE_BYTES[dt]
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    blob = json.dumps(header).encode()
    with open(os.path.join(path, "model-00001-of-00001.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)) + blob)
    json.dump({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}},
              open(os.path.join(path, "model.safetensors.index.json"), "w"))
    json.dump(CFG, open(os.path.join(path, "config.json"), "w"))


TENSORS = {"head.weight": ("BF16", [100, 64]), "embed.weight": ("BF16", [100, 64]),
           "vision.x.weight": ("BF16", [1000, 1000])}
for l in range(4):
    TENSORS[f"layers.{l}.attn.wq_a.weight"] = ("F8_E4M3", [32, 64])
    TENSORS[f"layers.{l}.attn.wq_b.weight"] = ("F8_E4M3", [256, 32])
    TENSORS[f"layers.{l}.ffn.gate.weight"] = ("BF16", [8, 64])
    for e in range(8):
        TENSORS[f"layers.{l}.ffn.experts.{e}.w1.weight"] = ("I8", [16, 32])
        TENSORS[f"layers.{l}.ffn.experts.{e}.w1.scale"] = ("F8_E8M0", [16, 2])
TENSORS["mtp.0.ffn.experts.0.w1.weight"] = ("I8", [16, 32])


def run(tmp_path, *extra):
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "f.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "4",
                    "--out-json", str(out), *extra]) == 0
    res = json.load(open(out))
    return res, {r["part"]: r for r in res["parts"]}


def test_distinct_experts():
    assert df.distinct_experts(384, 6, 1) == pytest.approx(6.0)
    assert df.distinct_experts(384, 6, 6) == pytest.approx(34.62, abs=0.01)
    assert df.distinct_experts(384, 6, 96) == pytest.approx(299.33, abs=0.01)
    assert df.distinct_experts(8, 2, 0) == 0.0


def test_classify_sharding():
    assert df.classify("layers.3.attn.wq_b.weight", 4) == ("dense projections", 4, "weight")
    assert df.classify("layers.3.attn.wq_a.scale", 4) == ("dense projections", 1, "weight")
    assert df.classify("layers.3.attn.indexer.wq_b.weight", 4) == ("indexer+topk", 1, "weight")
    assert df.classify("layers.3.ffn.experts.7.w2.weight", 4) == ("routed experts", 4, "expert")
    assert df.classify("mtp.1.ffn.shared_experts.w1.weight", 4) == ("DSpark draft", 4, "weight")
    assert df.classify("head.weight", 4) == ("sampling+verification", 4, "head")
    assert df.classify("vision.blocks.0.weight", 4) is None


def test_weights_kv_comm(tmp_path):
    res, p = run(tmp_path)
    rows = 6
    # dense: wq_a replicated 32*64 + wq_b column 256*32/4 per layer, 4 layers, FP8
    assert p["dense projections"]["bytes"] == 4 * (32 * 64 + 256 * 32 // 4)
    assert p["dense projections"]["flops_by_dtype"]["fp8"] == 4 * 2 * rows * (32 * 64 + 256 * 32 // 4)
    # experts: per expert (16*32 I8 + 16*2 scale)/4 per GPU, distinct of 8 top-2 with 6 rows, 4 layers
    d = df.distinct_experts(8, 2, rows)
    assert p["routed experts"]["bytes"] == round(4 * d * (16 * 32 + 16 * 2) / 4)
    assert p["routed experts"]["flops_by_dtype"]["fp4"] == 4 * 2 * rows * 2 * (16 * 32 * 2) / 4
    # head (vocab-parallel) read by the verify and again by the draft
    assert p["sampling+verification"]["bytes"] == 100 * 64 * 2 // 4
    # attention KV: window 16 rows x 528 per layer, + rows x min(8, 100/ratio) x 288 on compressed layers
    assert p["attention"]["bytes"] == 4 * 16 * 528 + 3 * rows * 8 * 288
    # indexer: full-scan layers 1 (ratio 2: 50 rows) and 2 (ratio 1: 100), candidate layer 3 (4*2 = 8)
    assert p["indexer+topk"]["bytes"] == sum(n * 68 + rows * n * 8 for n in (50, 100, 8))
    # comm: 2 per layer + 2 head collectives, rows x hidden x 2 B
    ar = p["all-reduce/communication"]
    assert ar["comm_count"] == 2 * 4 + 2 and ar["comm_bytes"] == 10 * rows * 64 * 2
    assert ar["floor_comm_ms"] == pytest.approx(10 * (rows * 64 * 2 / 76.8e9 * 1e3 + 2 * 2.0e-3))
    assert res["total"]["persistent_launches"] == 2 * (4 + 1)
    for r in res["parts"]:
        assert r["floor_ms"] == max(r["floor_bw_ms"], r["floor_compute_ms"], r["floor_comm_ms"])


def test_override_and_ts_parts(tmp_path):
    parts = tmp_path / "ts.json"
    json.dump({"parts": {"routed experts": {"kernels": 12, "net_ms": 0.5}}}, open(parts, "w"))
    _, p = run(tmp_path, "--distinct-experts", "3", "--ts-parts", str(parts))
    r = p["routed experts"]
    assert r["bytes"] == round(4 * 3 * (16 * 32 + 16 * 2) / 4)
    assert r["floor_launch_ms"] == pytest.approx(12 * 1.5e-3)
    assert r["ts_over_floor"] == pytest.approx(0.5 / r["floor_ms"])
    assert r["ts_implied_max_distinct_experts"] == pytest.approx(0.5e-3 * 8e12 / ((16 * 32 + 16 * 2) / 4) / 4)


def test_ref_parts_table(tmp_path, capsys):
    """--ref-parts: the floor, TokenSpeed and a reference engine per part; the reference's monokernel rows carry the
    floor of the parts they hold, and a part with no kernels of its own is shown as held."""
    ts = tmp_path / "ts.json"
    json.dump({"parts": {"routed experts": {"kernels": 12, "net_ms": 0.5}, "glue": {"kernels": 3, "net_ms": 0.01}}},
              open(ts, "w"))
    ref = tmp_path / "vllm.json"
    json.dump({"parts": {"routed experts": {"kernels": 0, "traced_ms": 0.0, "net_ms": 0.0},
                         "mono:k2": {"kernels": 4, "traced_ms": 0.25, "net_ms": 0.2},
                         "glue": {"kernels": 2, "traced_ms": 0.03, "net_ms": 0.02},
                         "idle gaps": {"kernels": 0, "traced_ms": 0.004, "net_ms": None}},
               "step": {"kernels": 6, "idle_fraction": 0.01},
               "holds": {"mono:k2": ["routed experts", "router"], "mono:ffn": ["routed experts"]}}, open(ref, "w"))
    res, p = run(tmp_path, "--ts-parts", str(ts), "--ref-parts", f"vllm={ref}", "--markdown")
    out = capsys.readouterr().out
    held = p["routed experts"]["floor_ms"] + p["router"]["floor_ms"]
    assert "| part | floor ms | TS net ms | vllm net ms |" in out
    assert f"| routed experts | {p['routed experts']['floor_ms']:.4f} | 0.500 | in mono:k2 |" in out
    assert f"| mono:k2 (vllm; holds routed experts, router) | {held:.4f} (held parts) | | 0.200 |" in out
    assert "mono:ffn" not in out  # a launch the reference never ran gets no row
    assert "| idle gaps (traced) | | | 0.004 |" in out and "| **parts net sum** |" in out and "| 0.220 |" in out
    assert "6 launches, idle 1.0%" in out
