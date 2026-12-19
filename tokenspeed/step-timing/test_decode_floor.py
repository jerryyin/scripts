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


def test_ep_layout(tmp_path):
    """--ep 4 --tp 1: weights replicated per rank, experts split E/4 and touched by all ranks' rows, no all-reduce,
    dispatch and combine as their own parts with an off-rank share over 3 links."""
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "ep.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1", "--ep", "4",
                    "--out-json", str(out)]) == 0
    res = json.load(open(out))
    p = {r["part"]: r for r in res["parts"]}
    rows, ep, K, E, H = 6, 4, 2, 8, 64
    assert [r["part"] for r in res["parts"]] == df.parts_of(4)
    assert df.parts_of(1) == df.PARTS and df.parts_of(4)[3:5] == ["expert dispatch", "expert combine"]
    # dense replicated: wq_a + whole wq_b per layer
    assert p["dense projections"]["bytes"] == 4 * (32 * 64 + 256 * 32)
    # head replicated
    assert p["sampling+verification"]["bytes"] == 100 * 64 * 2
    # experts: whole experts, the distinct of a rank's E/4 under all ranks' rows
    d = df.distinct_experts(E, K, rows * ep) / ep
    assert res["phase"]["distinct_experts_target"] == pytest.approx(d)
    assert res["phase"]["distinct_experts_source"].startswith("uniform routing: an upper bound")
    assert "uniform routing: an upper bound" in p["routed experts"]["formula"]
    assert p["routed experts"]["bytes"] == round(4 * d * (16 * 32 + 16 * 2))
    assert p["routed experts"]["flops_by_dtype"]["fp4"] == 4 * 2 * rows * K * (16 * 32 * 2)
    # attention: all 8 heads on the rank
    assert p["attention"]["flops"] == sum(rows * 8 * (16 + s) * 4 * 32 for s in (0, 8, 8, 8))
    # no all-reduce; dispatch and combine per layer
    assert p["all-reduce/communication"]["comm_count"] == 0 and p["all-reduce/communication"]["floor_ms"] == 0
    sent = rows * K * H * 2 * 3 / 4
    for part in ("expert dispatch", "expert combine"):
        assert p[part]["comm_count"] == 4 and p[part]["comm_bytes"] == round(4 * sent)
        assert p[part]["floor_comm_ms"] == pytest.approx(4 * (sent / 3 / 76.8e9 * 1e3 + 2 * 2.0e-3))
        assert p[part]["floor_ms"] == p[part]["floor_comm_ms"]
    # the draft's one stage dispatches and combines its 5 rows, each at the draft's own top-k (dspark top-1)
    dsent = 5 * 1 * H * 2 * 3 / 4
    assert p["DSpark draft"]["comm_count"] == 2 and p["DSpark draft"]["comm_bytes"] == round(2 * dsent)
    with pytest.raises(ValueError):
        df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "4", "--ep", "4"])


def test_attn_dp_moe_tp(tmp_path):
    """--attn-dp 2 --tp 1: attention and dense whole per rank, experts split 2 ways serving both ranks' rows, the MoE's
    all-gather and reduce-scatter instead of the TP all-reduces."""
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "f.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1", "--attn-dp", "2",
                    "--out-json", str(out)]) == 0
    res = json.load(open(out))
    p = {r["part"]: r for r in res["parts"]}
    rows = 6
    assert res["phase"]["attn_dp"] == 2
    # dense whole: wq_a 32*64 + wq_b 256*32 per layer
    assert p["dense projections"]["bytes"] == 4 * (32 * 64 + 256 * 32)
    assert df.classify("layers.0.ffn.experts.1.w1.weight", 1, 2) == ("routed experts", 2, "expert")
    # experts: 2 x rows routed rows; flops 2 x (2 rows) x top-2 x 16*32*2 (I8 holds two FP4) elements / 2 slices
    assert p["routed experts"]["flops_by_dtype"]["fp4"] == pytest.approx(4 * 2.0 * rows * 2 * 2 * (16 * 32 * 2) / 2)
    assert res["phase"]["distinct_experts_target"] == pytest.approx(df.distinct_experts(8, 2, 2 * rows))
    # comm: one all-gather and one reduce-scatter per layer of rows x 64 x 2 B to the one peer
    assert p["all-reduce/communication"]["comm_count"] == 2 * 4
    assert p["all-reduce/communication"]["comm_bytes"] == 2 * 4 * rows * 64 * 2
    with pytest.raises(ValueError):
        df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "2", "--attn-dp", "2"])


def test_attn_dp_routed_bytes_and_comm_floor(tmp_path):
    """--attn-dp 2 --tp 1 (TokenSpeed DP2TP2, MoE TP 2): attention and dense replicated per rank on its own batch; routed experts read 1/2 of every
    expert the 2 ranks' gathered rows touch, flops on the gathered rows; an all-gather and a reduce-scatter per
    layer, each receiving the peer's rows over one link."""
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "mtp.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1", "--attn-dp", "2",
                    "--out-json", str(out)]) == 0
    res = json.load(open(out))
    p = {r["part"]: r for r in res["parts"]}
    rows, M, K, E, H = 6, 2, 2, 8, 64
    assert res["phase"]["attn_dp"] == 2
    assert p["dense projections"]["bytes"] == 4 * (32 * 64 + 256 * 32)
    d = df.distinct_experts(E, K, rows * M)
    assert res["phase"]["distinct_experts_target"] == pytest.approx(d)
    assert p["routed experts"]["bytes"] == round(4 * d * (16 * 32 + 16 * 2) / M)
    assert p["routed experts"]["flops_by_dtype"]["fp4"] == 4 * 2 * rows * M * K * (16 * 32 * 2) / M
    ar = p["all-reduce/communication"]
    assert ar["comm_count"] == 2 * 4 and ar["comm_bytes"] == 2 * 4 * rows * H * 2 * (M - 1)
    assert ar["floor_comm_ms"] == pytest.approx(2 * 4 * (rows * H * 2 / 76.8e9 * 1e3 + 2 * 2.0e-3))
    with pytest.raises(ValueError):
        df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "2", "--attn-dp", "2"])


def test_extend_round(tmp_path):
    """--extend-tokens 40 --extend-seqs 2 --prefix 60 with 1 decode request riding: rows 40 + 6; the head computes
    2 + 6 rows; new tokens attend window + min(topk, (P + 10)/ratio) and read each sequence's distinct KV rows once;
    the indexer scans (P + 10)/ratio rows per new token on full-scan layers, reading index K once per sequence."""
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "ext.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1",
                    "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60", "--out-json", str(out)]) == 0
    res = json.load(open(out))
    p = {r["part"]: r for r in res["parts"]}
    N, S, P, n, dec = 40, 2, 60, 20, 6
    rows = N + dec
    assert res["phase"]["rows"] == rows and res["phase"]["extend_tokens"] == N and res["phase"]["prefix"] == P
    assert p["dense projections"]["flops_by_dtype"]["fp8"] == 4 * 2 * rows * (32 * 64 + 256 * 32)
    assert p["sampling+verification"]["flops"] == 2 * (S + dec) * 100 * 64
    # attention: decode part as a step, plus per layer the extend's distinct rows and writes (ratios 0, 2, 1, 1)
    dec_b = 4 * 16 * 528 + 3 * dec * 8 * 288
    ext_b = 0.0
    for r in (0, 2, 1, 1):
        sel = min(8, (P + n / 2) / r) if r else 0
        ext_b += S * ((16 + n) * 528 + (min(n * sel, (P + n) / r) * 288 if r else 0)) + N * (528 + (288 / r if r else 0))
    assert p["attention"]["bytes"] == round(dec_b + ext_b)
    ext_f = sum(N * 8 * (16 + (min(8, (P + n / 2) / r) if r else 0)) * 4 * 32 for r in (0, 2, 1, 1))
    dec_f = sum(dec * 8 * (16 + s) * 4 * 32 for s in (0, 8, 8, 8))
    assert p["attention"]["flops"] == round(dec_f + ext_f)
    # indexer: full-scan layers 1 (ratio 2) and 2 (ratio 1), candidate layer 3 (8 candidates)
    ifl = sum(2 * dec * 2 * 16 * m for m in (50, 100, 8))
    ifl += 2 * N * 2 * 16 * (P + n / 2) / 2 + 2 * N * 2 * 16 * (P + n / 2) / 1 + 2 * N * 2 * 16 * min(8, P + n / 2)
    assert p["indexer+topk"]["flops"] == round(ifl)
    # every expert touched by 46 rows of top-2 of 8: nearly all 8
    assert res["phase"]["distinct_experts_target"] == pytest.approx(df.distinct_experts(8, 2, rows))


def test_extend_round_ced_narrowing(tmp_path, monkeypatch):
    """With candidate_source_layer_id 2: layers 0-1 and layer 2's attention on all 46 rows, layer 2's FFN and
    layer 3 on the decoder view's rows (2 sequences x --extend-decoder-rows 3 + 6 decode rows = 12)."""
    cfg = json.loads(json.dumps(CFG))
    cfg["text_config"]["candidate_source_layer_id"] = 2
    monkeypatch.setattr(sys.modules[__name__], "CFG", cfg)
    write_ckpt(str(tmp_path), TENSORS)
    out = tmp_path / "ced.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1",
                    "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60", "--extend-decoder-rows", "3",
                    "--out-json", str(out)]) == 0
    res = json.load(open(out))
    p = {r["part"]: r for r in res["parts"]}
    full, narrow = 46, 2 * 3 + 6
    attn_rows = [full, full, full, narrow]
    ffn_rows = [full, full, narrow, narrow]
    assert p["dense projections"]["flops_by_dtype"]["fp8"] == sum(2 * r * (32 * 64 + 256 * 32) for r in attn_rows)
    assert p["routed experts"]["flops_by_dtype"]["fp4"] == sum(2 * r * 2 * (16 * 32 * 2) for r in ffn_rows)
    d = [df.distinct_experts(8, 2, r) for r in ffn_rows]
    assert res["phase"]["distinct_experts_target"] == pytest.approx(sum(d) / 4)
    assert p["routed experts"]["bytes"] == round(sum(d) * (16 * 32 + 16 * 2))
    # with --attn-dp 2 the MoE serves both ranks' rows of each layer and its all-gather and reduce-scatter carry them
    out2 = tmp_path / "ced-dp.json"
    assert df.main(["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1", "--attn-dp", "2",
                    "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60", "--extend-decoder-rows", "3",
                    "--out-json", str(out2)]) == 0
    res2 = json.load(open(out2))
    p2 = {r["part"]: r for r in res2["parts"]}
    assert p2["routed experts"]["flops_by_dtype"]["fp4"] == sum(2 * r * 2 * 2 * (16 * 32 * 2) / 2 for r in ffn_rows)
    assert p2["dense projections"]["flops_by_dtype"]["fp8"] == p["dense projections"]["flops_by_dtype"]["fp8"]
    ar = p2["all-reduce/communication"]
    assert ar["comm_count"] == 2 * 4 and ar["comm_bytes"] == 2 * sum(ffn_rows) * 64 * 2
    assert ar["floor_comm_ms"] == pytest.approx(sum(2 * (r * 64 * 2 / 76.8e9 * 1e3 + 2 * 2.0e-3) for r in ffn_rows))


def test_ref_parts_table_extend_sum(tmp_path, capsys):
    """An extend step's 'decode rows (graph step)' is no floor part: neither TokenSpeed's nor the reference's parts
    net sum holds it; it gets its own row with both values, as does a reference's 'other', and the step walls are
    listed."""
    ts = tmp_path / "ts.json"
    json.dump({"parts": {"routed experts": {"kernels": 12, "net_ms": 0.5},
                         "decode rows (graph step)": {"kernels": 9, "net_ms": 2.0}},
               "step": {"wall_ms": 3.0}}, open(ts, "w"))
    ref = tmp_path / "sglang.json"
    json.dump({"parts": {"routed experts": {"kernels": 4, "traced_ms": 0.4, "net_ms": 0.4},
                         "decode rows (graph step)": {"kernels": 7, "traced_ms": 1.0, "net_ms": 1.0},
                         "idle gaps": {"kernels": 0, "traced_ms": 0.1, "net_ms": None}},
               "step": {"kernels": 11, "idle_fraction": 0.07, "wall_ms": 1.5}}, open(ref, "w"))
    # a kernel the reference's parts file left in 'other' is listed beside the sum, not hidden in it
    doc = json.load(open(ref))
    doc["parts"]["other"] = {"kernels": 1, "traced_ms": 0.05, "net_ms": 0.05}
    json.dump(doc, open(ref, "w"))
    run(tmp_path, "--ts-parts", str(ts), "--ref-parts", f"sglang={ref}", "--markdown")
    out = capsys.readouterr().out
    assert [c for c in out.splitlines() if c.startswith("| **parts net sum**")][0].endswith("| 0.500 | 0.400 |")
    assert "| decode rows (graph step) (outside the floor's parts, not summed) | | 2.000 | 1.000 |" in out
    assert "| step wall (mean) | | 3.000 | 1.500 |" in out
    assert "| other (outside the floor's parts, not summed) | |  | 0.050 |" in out


def test_ep_extend_exchange_ced_rows_and_dedup(tmp_path, monkeypatch):
    """--ep 4 extend round with candidate_source_layer_id 2: the dispatch and combine carry each MoE layer's own rows
    (the CED decoder layers' narrowed rows), and --exchange-dedup sends a row once to each other rank holding any of
    its top-k experts: (ep-1) x (1 - C(E - E/ep, k) / C(E, k)) copies instead of k x (ep-1)/ep."""
    cfg = json.loads(json.dumps(CFG))
    cfg["text_config"]["candidate_source_layer_id"] = 2
    monkeypatch.setattr(sys.modules[__name__], "CFG", cfg)
    write_ckpt(str(tmp_path), TENSORS)
    base = ["--checkpoint", str(tmp_path), "--batch", "1", "--context", "100", "--tp", "1", "--ep", "4",
            "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60", "--extend-decoder-rows", "3"]
    out = tmp_path / "a.json"
    assert df.main(base + ["--out-json", str(out)]) == 0
    p = {r["part"]: r for r in json.load(open(out))["parts"]}
    ffn_rows = [46, 46, 12, 12]
    H, K, ep = 64, 2, 4
    assert p["expert dispatch"]["comm_bytes"] == round(sum(r * K * (ep - 1) / ep * H * 2 for r in ffn_rows))
    assert p["expert dispatch"]["floor_comm_ms"] == pytest.approx(
        sum(r * K * (ep - 1) / ep * H * 2 / (ep - 1) / 76.8e9 * 1e3 + 2 * 2.0e-3 for r in ffn_rows))
    out2 = tmp_path / "b.json"
    assert df.main(base + ["--exchange-dedup", "--combine-dtype-bytes", "1", "--out-json", str(out2)]) == 0
    p2 = {r["part"]: r for r in json.load(open(out2))["parts"]}
    c = 3 * (1 - (6 / 8) * (5 / 7))  # 8 experts, 2 a rank, top-2: the expected other ranks a row reaches
    assert p2["expert dispatch"]["comm_bytes"] == round(sum(r * c * H * 2 for r in ffn_rows))
    assert p2["expert combine"]["comm_bytes"] == round(sum(r * c * H * 1 for r in ffn_rows))
    # the draft (dspark 4 experts, top-1): one copy goes off-rank with probability 3/4 with or without dedup
    assert p2["DSpark draft"]["comm_bytes"] == round(2 * 5 * 0.75 * H * 2 - 5 * 0.75 * H)


def test_attn_dtype_and_index_scores(tmp_path):
    """--attn-dtype fp8 books the attention MACs at the FP8 peak; --index-score-bytes 0 drops the decode rows' score
    write and read-back (a fused top-k)."""
    _, p = run(tmp_path)
    _, q = run(tmp_path, "--attn-dtype", "fp8", "--index-score-bytes", "0")
    assert q["attention"]["flops_by_dtype"] == {"fp8": p["attention"]["flops"]}
    assert q["attention"]["floor_compute_ms"] == pytest.approx(p["attention"]["floor_compute_ms"] * 2516.0 / 5033.0)
    rows = 6  # scores: full-scan layers 1 (100/2 = 50 rows) and 2 (100), candidate layer 3 (8), 8 B each
    assert p["indexer+topk"]["bytes"] - q["indexer+topk"]["bytes"] == rows * (50 + 100 + 8) * 8


def test_pass_bound(tmp_path, capsys):
    """--pass-spec: each rank bounded at its own shape; the pass bound is the slowest rank's; serial sums the part
    floors, overlapped is max(sum bw, sum compute, sum exchange); achievable divides by the fractions; a prompt-carrying
    pass has its fixed part (no prompt tokens) and slope; a trace's per-step parts are grouped beside the floors."""
    write_ckpt(str(tmp_path), TENSORS)
    trace = tmp_path / "trace.json"
    json.dump({"aggregate": {"by_type": {"prefill-carrying": {
        "steps": 2, "wall_ms": 20.0, "busy_ms": 19.0, "idle_ms": 1.0, "kernel_ms": 23.0,
        "parts": {"attention": 4.0, "KV cache writes": 2.0, "MoE fused (dispatch+experts+combine)": 6.0,
                  "peer wait (in collectives)": 2.0, "dense projections": 8.0, "shared expert": 1.0}}}}}, open(trace, "w"))
    spec = tmp_path / "spec.json"
    common = {"tp": 1, "ep": 4, "extend_seqs": 2, "prefix": 60, "extend_decoder_rows": 3}
    json.dump({"name": "mix", "measured_ms": 50.0, "measured_source": "a test", "common": common,
               "ranks": {"light": {"batch": 1, "context": 100, "extend_tokens": 10},
                         "heavy": {"batch": 2, "context": 100, "extend_tokens": 40}},
               "trace": {"json": "trace.json", "step_type": "prefill-carrying"}}, open(spec, "w"))
    out = tmp_path / "pass.json"
    assert df.main(["--checkpoint", str(tmp_path), "--pass-spec", str(spec), "--compute-achievable", "0.5",
                    "--hbm-achievable", "0.8", "--link-achievable", "0.9", "--out-json", str(out), "--markdown"]) == 0
    md = capsys.readouterr().out
    res = json.load(open(out))["passes"][0]
    assert res["critical_rank"] == "heavy"
    # the heavy rank is the plain tool at its shape
    one = tmp_path / "one.json"
    args = ["--checkpoint", str(tmp_path), "--tp", "1", "--ep", "4", "--batch", "2", "--context", "100",
            "--extend-seqs", "2", "--prefix", "60", "--extend-decoder-rows", "3"]
    assert df.main(args + ["--extend-tokens", "40", "--out-json", str(one)]) == 0
    plain = json.load(open(one))
    h = res["ranks"]["heavy"]
    assert h["serial_ms"] == pytest.approx(plain["total"]["floor_ms"])
    assert h["overlapped_ms"] == pytest.approx(max(plain["total"]["floor_bw_ms"], plain["total"]["floor_compute_ms"],
                                                   plain["total"]["floor_comm_ms"]))
    assert h["serial_achievable_ms"] == pytest.approx(sum(
        max(r["floor_bw_ms"] / 0.8, r["floor_compute_ms"] / 0.5, r["floor_comm_ms"] / 0.9) for r in plain["parts"]))
    assert res["bound"]["serial_ms"] == pytest.approx(h["serial_ms"])
    assert h["serial_ms"] >= res["ranks"]["light"]["serial_ms"]
    # fixed part: the same rank with no prompt tokens; slope per 1k prompt tokens
    assert df.main(args + ["--extend-tokens", "0", "--out-json", str(one)]) == 0
    fixed = json.load(open(one))["total"]["floor_ms"]
    assert h["fixed"]["serial_ms"] == pytest.approx(fixed)
    assert h["slope_per_1k"]["serial_ms"] == pytest.approx((h["serial_ms"] - fixed) / 40 * 1e3)
    assert res["gap"]["serial_ms"]["ms"] == pytest.approx(50.0 - h["serial_ms"])
    assert res["gap"]["serial_ms"]["ratio"] == pytest.approx(50.0 / h["serial_ms"])
    # the trace: per rank-step, grouped (attention + KV writes; the fused MoE and its peer wait with the MoE parts)
    t = res["trace"]
    assert t["wall_ms"] == 10.0 and t["overlap_ms"] == 2.0
    assert t["groups"]["attention (+ KV writes)"]["measured_ms"] == 3.0
    assert t["groups"]["MoE: experts + exchange (+ peer wait)"]["measured_ms"] == 4.0
    moe_floor = sum(h["parts"][x]["floor_ms"] for x in ("routed experts", "expert dispatch", "expert combine"))
    assert t["groups"]["MoE: experts + exchange (+ peer wait)"]["floor_ms"] == pytest.approx(moe_floor)
    assert t["groups"]["glue (+ idle)"]["measured_ms"] == 0.5
    assert "### mix" in md and "| heavy (critical) |" in md and "measured 50.00 ms (a test)" in md
    with pytest.raises(ValueError):
        json.dump({"name": "bad", "ranks": {"r": {"batch": 1, "context": 10, "bogus": 1}}}, open(spec, "w"))
        df.main(["--checkpoint", str(tmp_path), "--pass-spec", str(spec)])


def test_gemm_bound_mode(tmp_path, capsys):
    """--gemm: bytes and FLOPs of one MXFP8 and one BF16-to-FP32 GEMM, the bound, two engines' timing files
    (a TokenSpeed suite result and amd_kernels_bench.py output), the delta and its per-pass prediction."""
    b = df.gemm_bound(32768, 1280, 600, "mxfp8", df_args())
    assert b["weight_bytes"] == 32768 * 1280 + 1024 * 40
    assert b["activation_bytes"] == 600 * 1280 + 600 * 40 and b["out_bytes"] == 2 * 600 * 32768
    assert b["flops"] == 2 * 600 * 32768 * 1280
    assert abs(b["bw_us"] - b["bytes"] / 8.0e12 * 1e6) < 1e-9
    assert abs(b["achievable_us"] - b["bw_us"] / 0.79) < 1e-9 and b["bound_by"] == "bytes"
    r = df.gemm_bound(384, 5120, 31083, "bf16f32", df_args())
    assert r["bytes"] == 2 * 384 * 5120 + 2 * 31083 * 5120 + 4 * 31083 * 384
    ts = {"cases": [
        {"id": "s.gemm.mm/wq_b-m600-n32768-k1280-mxfp8",
         "definition": {"parameters": {"M": 600, "N": 32768, "K": 1280}},
         "result": {"samples_us": [50.0, 52.0, 51.0]}},
        {"id": "s.gemm.mm/wq_b-m600-n32768-k1280-mxfp8-decode-cfg-n8192-k1280",
         "definition": {"parameters": {"M": 600, "N": 32768, "K": 1280}},
         "result": {"samples_us": [45.0]}},
        {"id": "s.gemm.dsv4_linear_fp32/router-m600-n384-k5120-served",
         "definition": {"parameters": {"M": 600, "N": 384, "K": 5120}},
         "result": {"samples_us": [20.0]}}]}
    (tmp_path / "ts.json").write_text(json.dumps(ts))
    vl = [{"subcommand": "dense-gemm", "entry": "aiter", "n": 32768, "k": 1280, "rows": 600,
           "samples_us": [40.0, 41.0, 42.0]},
          {"subcommand": "router", "part": "gemm", "rows": 600, "layout": {"n": 384, "k": 5120},
           "samples_us": [15.0]}]
    (tmp_path / "v1.jsonl").write_text("\n".join(json.dumps(x) for x in vl))
    (tmp_path / "v2.json").write_text(json.dumps([dict(vl[0], samples_us=[44.0, 44.0, 44.0])]))
    out = tmp_path / "g.json"
    assert df.main(["--gemm", "wq_b=32768,1280,mxfp8,40", "--gemm", "router=384,5120,bf16f32,40",
                    "--gemm-rows", "600", "--gemm-measured", f"ts={tmp_path / 'ts.json'}",
                    "--gemm-measured", f"vllm={tmp_path / 'v1.jsonl'}", "--gemm-measured",
                    f"vllm={tmp_path / 'v2.json'}", "--gemm-delta", "ts-vllm", "--per-ms", "0.2671",
                    "--out-json", str(out), "--markdown"]) == 0
    res = json.loads(out.read_text())
    wq = next(p for p in res["points"] if p["name"] == "wq_b")
    assert wq["series"]["ts"]["p50_us"] == 51.0 and wq["series"]["ts:decode-cfg-n8192-k1280"]["p50_us"] == 45.0
    v = wq["series"]["vllm"]
    assert v["reps"] == 2 and v["samples"] == 6 and v["p50_us"] == 44.0
    assert (v["rep_p50_min_us"], v["rep_p50_max_us"]) == (41.0, 44.0)
    assert wq["delta_us"] == 7.0 and abs(wq["delta_ms_per_pass"] - 0.28) < 1e-12
    ro = next(p for p in res["points"] if p["name"] == "router")
    assert ro["delta_us"] == 5.0 and abs(ro["delta_ms_per_pass"] - 0.2) < 1e-12
    assert abs(res["sums"]["600"]["delta_ms_per_pass"] - 0.48) < 1e-12
    assert abs(res["sums"]["600"]["delta_ms_per_token"] - 0.48 * 0.2671) < 1e-12
    md = capsys.readouterr().out
    assert "| wq_b | 32768 x 1280 | 600 |" in md and "| 600 | 0.480 | 0.128 |" in md


def test_gemm_best_picks_a_sweeps_fastest_forced_config(tmp_path, capsys):
    """--gemm-best: the expanded sweep cases' "_N" index leaves their series ("" served, "t128x128s1" a forced tile);
    per point the fastest series of the label against the served one, over the repetitions' p50 ranges."""
    def suite(rep):
        cases = []
        for i, (m, served, tile, other) in enumerate(((600, 60.0, 50.0, 70.0), (768, 60.0, 59.0, 70.0),
                                                       (800, 50.0, 55.0, 70.0))):
            for name, us in (("", served), ("-t128x128s1", tile + rep), ("-t64x64s1", other)):
                cases.append({"id": f"s.gemm.mm/wo_b-n5120-k8192-mxfp8{name}_{i}",
                              "definition": {"parameters": {"M": m, "N": 5120, "K": 8192}},
                              "result": {"samples_us": [us, us, us]}})
        return {"cases": cases}
    for rep in (0, 1, 2):
        (tmp_path / f"r{rep}.json").write_text(json.dumps(suite(rep)))
    assert set(df.gemm_measured_points(str(tmp_path / "r0.json"))) == {
        (5120, 8192, m, s) for m in (600, 768, 800) for s in ("", "t128x128s1", "t64x64s1")}
    out = tmp_path / "b.json"
    assert df.main(["--gemm", "wo_b=5120,8192,mxfp8,40", "--gemm-rows", "600,768,800", "--gemm-best", "ts",
                    *[a for r in (0, 1, 2) for a in ("--gemm-measured", f"ts={tmp_path / f'r{r}.json'}")],
                    "--out-json", str(out), "--markdown"]) == 0
    best = {p["m"]: p["best"] for p in json.loads(out.read_text())["points"]}
    assert best[600] == {"series": "ts:t128x128s1", "p50_us": 51.0, "served_p50_us": 60.0, "gain_us": 9.0,
                         "verdict": "faster"}
    # 59-61 us against 60: the fastest p50 at 768 rows is the served one
    assert best[768]["series"] == "ts" and best[768]["verdict"] == "served"
    assert best[800]["series"] == "ts" and best[800]["gain_us"] == 0.0
    md = capsys.readouterr().out
    assert "| best series | best p50 us | gain us | verdict |" in md
    assert "| ts:t128x128s1 | 51.0 | 9.0 | faster |" in md


def test_gemm_best_overlap_when_the_repetitions_overlap():
    series = {"ts": {"p50_us": 50.0, "rep_p50_min_us": 49.0, "rep_p50_max_us": 51.0},
              "ts:t128x128s1": {"p50_us": 49.5, "rep_p50_min_us": 48.0, "rep_p50_max_us": 50.0},
              "vllm": {"p50_us": 40.0, "rep_p50_min_us": 40.0, "rep_p50_max_us": 40.0}}
    assert df.gemm_best(series, "ts") == {"series": "ts:t128x128s1", "p50_us": 49.5, "served_p50_us": 50.0,
                                          "gain_us": 0.5, "verdict": "overlap"}


def df_args(**kw):
    import argparse
    base = dict(hbm_tbps=8.0, hbm_achievable=0.79, fp8_tflops=5033.0, bf16_tflops=2516.0, compute_achievable=1.0)
    base.update(kw)
    return argparse.Namespace(**base)


def test_gemm_row_shares_predict_a_pass_from_old_and_new_heads(tmp_path, capsys):
    """--gemm-row-shares with --gemm-stat rep-median, --gemm-delta-rows and a draft's ROWS_SCALE: the prediction of
    request r2-ts-dense (its one-off predict_gain.py), on its report's old/new table (fixtures/
    r2-ts-dense-served-rows.json: 14 rows x 9 shapes, median [min..max] of 3 repetitions, each repetition one file).
    predict_gain.py printed on the same numbers: wq_a_wkv 12.02 us weighted, 0.481 ms a pass; draft wo_b 9.05,
    0.027; sum 2.372 ms a pass, 0.634 ms per output token; at 592 rows 2.745 (0.733)."""
    with open(os.path.join(HERE, "fixtures", "r2-ts-dense-served-rows.json")) as fh:
        fx = json.load(fh)
    args = ["--gemm-rows", ",".join(map(str, fx["rows"])), "--gemm-stat", "rep-median", "--gemm-delta", "old-new",
            "--per-ms", "0.2671", "--gemm-row-shares", "257-512=45331/465109,513-768=357720/465109,769-1024=680/465109"]
    launches = {"wq_a_wkv": 40, "wq_b": 40, "wo_b": 40, "idx_wq_b": 8, "shared_gate_up": 40, "shared_down": 40,
                "engram_wkv": 2, "dspark_context_wkv": 1, "dspark_main_proj": 1}
    for name, s in fx["shapes"].items():
        ranges = "+".join(f"{lo}-{hi}" for lo, hi in fx["changed"][name])
        args += ["--gemm", f"{name}={s['n']},{s['k']},mxfp8,{launches[name]}", "--gemm-delta-rows", f"{name}={ranges}"]
        if launches[name] == 40:  # the DSpark draft's 3 stages at 5 rows a request against the target's 6
            args += ["--gemm", f"draft_{name}={s['n']},{s['k']},mxfp8,3,5/6",
                     "--gemm-delta-rows", f"draft_{name}={ranges}"]
    for side in ("old", "new"):
        for r in range(3):  # repetition r: the table's min, median, max
            cases = [{"id": f"dsv41.dense/{name}-m{m}-served",
                      "definition": {"parameters": {"M": m, "N": s["n"], "K": s["k"]}},
                      "result": {"samples_us": [[v[1], v[0], v[2]][r]]}}
                     for name, s in fx["shapes"].items()
                     for m, o, nw in zip(fx["rows"], s["old"], s["new"])
                     for v in [(nw or o) if side == "new" else o]]
            path = tmp_path / f"{side}-r{r}.json"
            path.write_text(json.dumps({"cases": cases}))
            args += ["--gemm-measured", f"{side}={path}"]
    out = tmp_path / "w.json"
    assert df.main(args + ["--out-json", str(out), "--markdown"]) == 0
    res = json.loads(out.read_text())
    w = res["weighted"]["gemms"]
    assert w["wq_a_wkv"]["bucket_mean_delta_us"][0] == 0.0  # 257-512 rows: the selection is unchanged there
    assert (round(w["wq_a_wkv"]["weighted_delta_us"], 2), round(w["wq_a_wkv"]["ms_per_pass"], 3)) == (12.02, 0.481)
    assert (round(w["draft_wo_b"]["weighted_delta_us"], 2), round(w["draft_wo_b"]["ms_per_pass"], 3)) == (9.05, 0.027)
    assert round(w["engram_wkv"]["weighted_delta_us"], 2) == 19.91
    assert (round(res["weighted"]["ms_per_pass"], 3), round(res["weighted"]["ms_per_token"], 3)) == (2.372, 0.634)
    assert (round(res["sums"]["592"]["delta_ms_per_pass"], 3), round(res["sums"]["592"]["delta_ms_per_token"], 3)) \
        == (2.745, 0.733)
    draft = next(p for p in res["points"] if p["name"] == "draft_wo_b" and p["m"] == 592)
    assert draft["gemm_m"] == 493  # round(592 x 5/6), interpolated between the 448 and 512 rows
    assert "| **sum** | | | | | 2.372 | 0.634 |" in capsys.readouterr().out


def test_gemm_row_shares_need_a_delta_and_rows_in_every_bucket(tmp_path):
    ts = {"cases": [{"id": "s/x-m300-served", "definition": {"parameters": {"M": 300, "N": 64, "K": 64}},
                     "result": {"samples_us": [10.0]}}]}
    (tmp_path / "a.json").write_text(json.dumps(ts))
    base = ["--gemm", "x=64,64,mxfp8,1", "--gemm-rows", "300", "--gemm-measured", f"a={tmp_path / 'a.json'}"]
    with pytest.raises(SystemExit):
        df.main(base + ["--gemm-row-shares", "257-512=1"])
    with pytest.raises(SystemExit):
        df.main(base + ["--gemm-measured", f"b={tmp_path / 'a.json'}", "--gemm-delta", "a-b",
                        "--gemm-row-shares", "257-512=0.5,513-768=0.5"])
    with pytest.raises(SystemExit):
        df.main(base + ["--gemm-delta-rows", "y=1-2"])
    with pytest.raises(SystemExit):
        df.main(base + ["--gemm-delta-rows", "x=9-2"])


def test_gemm_row_shares_take_a_zero_launch_gemm_without_rows_in_a_bucket(tmp_path, capsys):
    """r3-mxfp8's call: a GEMM of LAUNCHES 0 (tp4_8192x1280, no part of the pass) measured only at <= 512 rows was
    refused ("has no delta at rows 513-768") though it adds nothing; it is now listed with ms a pass 0, its empty
    buckets "-" and no weighted delta, beside a GEMM with launches whose prediction is unchanged. A GEMM with
    launches still needs a delta in every bucket."""
    def side(us, rows):
        return [{"id": f"s/{n}-m{m}-served", "definition": {"parameters": {"M": m, "N": nn, "K": 64}},
                 "result": {"samples_us": [us + m / 100]}} for n, nn, ms in (("x", 64, (300, 600)), ("z", 128, rows))
                for m in ms]
    (tmp_path / "a.json").write_text(json.dumps({"cases": side(20.0, (300,))}))
    (tmp_path / "b.json").write_text(json.dumps({"cases": side(10.0, (300,))}))
    base = ["--gemm", "x=64,64,mxfp8,40", "--gemm-rows", "300,600", "--gemm-measured", f"a={tmp_path / 'a.json'}",
            "--gemm-measured", f"b={tmp_path / 'b.json'}", "--gemm-delta", "a-b", "--per-ms", "0.2671",
            "--gemm-row-shares", "257-512=0.25,513-768=0.75"]
    out = tmp_path / "w.json"
    assert df.main(base + ["--out-json", str(out)]) == 0
    alone = json.loads(out.read_text())["weighted"]
    assert df.main(base + ["--gemm", "z=128,64,mxfp8,0", "--out-json", str(out), "--markdown"]) == 0
    w = json.loads(out.read_text())["weighted"]
    assert w["gemms"]["z"] == {"bucket_mean_delta_us": [10.0, None], "weighted_delta_us": None, "launches": 0.0,
                               "rows_scale": 1.0, "delta_rows": None, "ms_per_pass": 0.0, "ms_per_token": 0.0}
    assert w["gemms"]["x"] == alone["gemms"]["x"] and w["ms_per_pass"] == alone["ms_per_pass"] == 0.4
    assert "| z | 0.00 | 1.0000 | 10.0 / - | - | 0.000 | 0.000 |" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # the same shape with launches: refused as before
        df.main(base + ["--gemm", "z=128,64,mxfp8,1"])


def test_mix_share_adds_the_following_mix_prediction(tmp_path, capsys):
    """--mix-share S: the following-Mix ms per output token, fixed-Mix / (1 - S), per GEMM and summed
    (FOLLOWING_MIX_RULE); refused without --per-ms and --gemm-row-shares or outside 0 <= S < 1."""
    def side(us):
        return {"cases": [{"id": f"s/x-m{m}-served", "definition": {"parameters": {"M": m, "N": 64, "K": 64}},
                           "result": {"samples_us": [us + m / 100]}} for m in (300, 600)]}
    (tmp_path / "a.json").write_text(json.dumps(side(20.0)))
    (tmp_path / "b.json").write_text(json.dumps(side(10.0)))
    base = ["--gemm", "x=64,64,mxfp8,40", "--gemm-rows", "300,600", "--gemm-measured", f"a={tmp_path / 'a.json'}",
            "--gemm-measured", f"b={tmp_path / 'b.json'}", "--gemm-delta", "a-b"]
    shares = ["--gemm-row-shares", "257-512=0.25,513-768=0.75"]
    out = tmp_path / "w.json"
    assert df.main(base + shares + ["--per-ms", "0.2671", "--mix-share", "0.5", "--out-json", str(out),
                                    "--markdown"]) == 0
    w = json.loads(out.read_text())["weighted"]
    # delta 10 us at every row: 10 x 40 / 1000 = 0.4 ms a pass, 0.10684 fixed-Mix, x 2 following-Mix
    assert abs(w["ms_per_pass"] - 0.4) < 1e-12 and abs(w["ms_per_token"] - 0.4 * 0.2671) < 1e-12
    assert w["following_mix_factor"] == 2.0 and abs(w["ms_per_token_following_mix"] - 0.8 * 0.2671) < 1e-12
    assert abs(w["gemms"]["x"]["ms_per_token_following_mix"] - 0.8 * 0.2671) < 1e-12
    md = capsys.readouterr().out
    assert "ms / token following-Mix |" in md and "| **sum** | | | | | 0.400 | 0.107 | 0.214 |" in md
    # without --mix-share the table is unchanged
    assert df.main(base + shares + ["--per-ms", "0.2671", "--markdown"]) == 0
    assert "following-Mix" not in capsys.readouterr().out
    for bad in (["--per-ms", "0.2671", "--mix-share", "1.0"], ["--mix-share", "0.5"],
                ["--per-ms", "0.2671", "--mix-share", "-0.1"]):
        with pytest.raises(SystemExit):
            df.main(base + shares + bad)
    with pytest.raises(SystemExit):
        df.main(base + ["--per-ms", "0.2671", "--mix-share", "0.5"])


def test_gemm_pick_keeps_a_segments_served_selection_unless_a_tile_wins_every_row(tmp_path, capsys):
    """--gemm-pick: per segment the forced series faster than served at every measured row (disjoint repetitions,
    gain >= the margin) with the least summed p50; its gain feeds the sums and --gemm-row-shares."""
    rows = (300, 400, 600, 700)
    # served, t128x128s1 (wins 300-400 by 10 us, ties at 600), t64x64s1 (wins 600 by 4 us but 700 by 0.5 us only,
    # below the 1 us margin; loses at 300)
    us = {300: (60.0, 50.0, 70.0), 400: (62.0, 52.0, 61.0), 600: (70.0, 70.0, 66.0), 700: (72.0, 71.5, 71.5)}

    def suite(rep):
        cases = []
        for i, m in enumerate(rows):
            for name, v in zip(("", "-t128x128s1", "-t64x64s1"), us[m]):
                cases.append({"id": f"s.gemm.mm/wo_b-n5120-k8192-mxfp8{name}_{i}",
                              "definition": {"parameters": {"M": m, "N": 5120, "K": 8192}},
                              "result": {"samples_us": [v + 0.1 * rep] * 3}})
        return {"cases": cases}
    for rep in (0, 1, 2):
        (tmp_path / f"r{rep}.json").write_text(json.dumps(suite(rep)))
    out = tmp_path / "p.json"
    assert df.main(["--gemm", "wo_b=5120,8192,mxfp8,40", "--gemm-rows", ",".join(map(str, rows)),
                    "--gemm-best", "ts", "--gemm-pick", "257-512,513-768", "--gemm-pick-margin", "1",
                    *[a for r in (0, 1, 2) for a in ("--gemm-measured", f"ts={tmp_path / f'r{r}.json'}")],
                    "--gemm-row-shares", "257-512=0.25,513-768=0.75", "--per-ms", "0.2671",
                    "--out-json", str(out), "--markdown"]) == 0
    res = json.loads(out.read_text())
    segs = res["picks"]["gemms"]["wo_b"]
    assert [(s["lo"], s["hi"], s["pick"]) for s in segs] == [(257, 512, "ts:t128x128s1"), (513, 768, None)]
    assert segs[0]["qualified"] == ["ts:t128x128s1"] and segs[1]["qualified"] == []
    assert (segs[0]["min_gain_us"], segs[0]["max_gain_us"]) == (10.0, 10.0)
    delta = {p["m"]: p["delta_us"] for p in res["points"]}
    assert delta == {300: 10.0, 400: 10.0, 600: 0.0, 700: 0.0}
    w = res["weighted"]["gemms"]["wo_b"]
    assert abs(w["weighted_delta_us"] - 2.5) < 1e-9 and abs(w["ms_per_pass"] - 0.1) < 1e-9
    md = capsys.readouterr().out
    assert "| wo_b | 257-512 | 2 | ts:t128x128s1 | 122.2 | 102.2 | 10.0..10.0 | t128x128s1 |" in md
    assert "| wo_b | 513-768 | 2 | served |" in md


def test_gemm_pick_refuses_a_delta_or_a_missing_label():
    for extra in (["--gemm-delta", "a-b", "--gemm-best", "ts"], []):
        with pytest.raises(SystemExit):
            df.main(["--gemm", "wo_b=5120,8192,mxfp8,40", "--gemm-rows", "600", "--gemm-pick", "257-768", *extra])


def test_gemm_delta_verdict_counts_disjoint_repetitions_at_the_acting_rows(tmp_path, capsys):
    """DELTA_VERDICT_RULE: B lower, higher or overlapping A at each point by disjoint per-file p50s; the acting-row
    counts follow --gemm-delta-rows (a row outside them, here 64, is counted under 'all' only)."""
    reps = {  # (old, new) per-file p50 at rows 32, 64, 128 of one N x K
        32: ([10.0, 10.2, 10.1], [9.0, 9.1, 9.2]),     # lower
        64: ([10.0, 10.2, 10.1], [10.5, 10.6, 10.4]),  # higher, outside the acting rows
        128: ([10.0, 10.4, 10.2], [10.3, 9.9, 10.1]),  # overlap
    }
    args = ["--gemm", "g=1024,4096,mxfp8,40", "--gemm-rows", "32,64,128", "--gemm-delta", "old-new",
            "--gemm-delta-rows", "g=1-32+100-200", "--gemm-delta-verdict"]
    for side, i in (("old", 0), ("new", 1)):
        for r in range(3):
            cases = [{"id": f"x/g-m{m}-mxfp8", "definition": {"parameters": {"M": m, "N": 1024, "K": 4096}},
                      "result": {"samples_us": [v[i][r]]}} for m, v in reps.items()]
            path = tmp_path / f"{side}-{r}.json"
            path.write_text(json.dumps({"cases": cases}))
            args += ["--gemm-measured", f"{side}={path}"]
    out = tmp_path / "v.json"
    assert df.main(args + ["--out-json", str(out), "--markdown"]) == 0
    res = json.loads(out.read_text())
    v = res["verdicts"]["gemms"]["g"]
    assert v["all"] == {"lower": 1, "overlap": 1, "higher": 1}
    assert v["acting"] == {"lower": 1, "overlap": 1, "higher": 0} and v["acting_higher_rows"] == []
    assert [p["delta_verdict"] for p in res["points"]] == ["lower", "higher", "overlap"]
    text = capsys.readouterr().out
    assert "| g | 1 / 1 / 1 | 1 / 1 / 0 | - |" in text and "| **acting rows** | | 1 / 1 / 0 | |" in text
    with pytest.raises(SystemExit):
        df.main(["--gemm", "g=1024,4096,mxfp8", "--gemm-rows", "32", "--gemm-delta-verdict"])
    assert "--gemm-delta-verdict needs --gemm-delta" in capsys.readouterr().err


def test_gemm_delta_verdict_names_an_acting_row_where_b_is_higher(tmp_path, capsys):
    """DELTA_VERDICT_RULE on r2-preshuffle's case: one row of each verdict inside --gemm-delta-rows and a row above
    them; the acting row where B is higher (600) is listed in JSON and markdown, the row outside (700, higher too) is
    counted under 'all' only."""
    rows = (300, 400, 600, 700)
    us = {300: ((50.0, 51.0, 52.0), (40.0, 41.0, 42.0)), 400: ((50.0, 51.0, 52.0), (49.0, 51.5, 50.0)),
          600: ((50.0, 51.0, 52.0), (53.0, 54.0, 55.0)), 700: ((50.0, 51.0, 52.0), (60.0, 61.0, 62.0))}
    args = ["--gemm", "wo_b=5120,8192,mxfp8,40", "--gemm-rows", ",".join(map(str, rows)), "--gemm-delta", "old-new",
            "--gemm-delta-verdict", "--gemm-delta-rows", "wo_b=257-650"]
    for label, i in (("old", 0), ("new", 1)):
        for rep in range(3):
            cases = [{"id": f"s.gemm.mm/wo_b-n5120-k8192-mxfp8_{j}",
                      "definition": {"parameters": {"M": m, "N": 5120, "K": 8192}},
                      "result": {"samples_us": [us[m][i][rep]] * 3}} for j, m in enumerate(rows)]
            path = tmp_path / f"{label}{rep}.json"
            path.write_text(json.dumps({"cases": cases}))
            args += ["--gemm-measured", f"{label}={path}"]
    out = tmp_path / "v.json"
    assert df.main(args + ["--out-json", str(out), "--markdown"]) == 0
    res = json.loads(out.read_text())
    assert {p["m"]: p["delta_verdict"] for p in res["points"]} == {
        300: "lower", 400: "overlap", 600: "higher", 700: "higher"}
    v = res["verdicts"]["gemms"]["wo_b"]
    assert v["all"] == {"lower": 1, "overlap": 1, "higher": 2}
    assert v["acting"] == {"lower": 1, "overlap": 1, "higher": 1} and v["acting_higher_rows"] == [600]
    assert res["verdicts"]["acting"] == {"lower": 1, "overlap": 1, "higher": 1}
    assert "| wo_b | 1 / 1 / 2 | 1 / 1 / 1 | 600 |" in capsys.readouterr().out


def test_gemm_series_takes_a_grouped_suites_tail_as_the_served_series(tmp_path, capsys):
    """GEMM_SERIES_RULE: the grouped wo_a bucket suite's expanded case IDs leave the series 'quant-buckets'; without
    --gemm-series no label has a served series and --gemm-delta finds nothing, with it the delta, the verdicts and
    the row-share prediction apply. A forced-tile series of the same file is kept beside it."""
    cid = "dsv41_flash.dep8.grouped_fp8_projection/wo_a-fp8-decode-g8-n1024-k4096-quant-buckets"
    rows = (384, 450, 600)
    us = {"old": {384: (30.0, 30.5, 31.0), 450: (34.0, 34.5, 35.0), 600: (40.0, 40.5, 41.0)},
          "new": {384: (27.0, 27.5, 28.0), 450: (34.2, 34.4, 34.9), 600: (36.0, 36.5, 37.0)}}
    files = []
    for label in ("old", "new"):
        for rep in range(3):
            cases = [{"id": f"{cid}_{i}", "definition": {"parameters": {"groups": 8, "M": m, "N": 1024, "K": 4096}},
                      "result": {"samples_us": [us[label][m][rep]] * 5}} for i, m in enumerate(rows)]
            cases.append({"id": f"{cid.replace('-buckets', '-sweep-64x128x256-w1x4-b3')}_0",
                          "definition": {"parameters": {"groups": 8, "M": 450, "N": 1024, "K": 4096}},
                          "result": {"samples_us": [33.0] * 5}})
            path = tmp_path / f"{label}{rep}.json"
            path.write_text(json.dumps({"cases": cases}))
            files += ["--gemm-measured", f"{label}={path}"]
    keys = df.gemm_measured_points(str(tmp_path / "old0.json"))
    assert {s for (_, _, _, s) in keys} == {"quant-buckets", "quant-sweep-64x128x256-w1x4-b3"}
    base = ["--gemm", "wo_a=1024,4096,mxfp8,40", "--gemm-rows", ",".join(map(str, rows)), *files,
            "--gemm-delta", "old-new"]
    out = tmp_path / "d.json"
    with pytest.raises(SystemExit):  # without it no point has both served series: refused, not an empty delta
        df.main(base)
    assert "no point has both labels' served series" in capsys.readouterr().err
    shares = ["--gemm-row-shares", "257-512=0.5,513-768=0.5", "--per-ms", "0.25"]
    for series in (["--gemm-series", "quant-buckets"],
                   ["--gemm-series", "old=quant-buckets", "--gemm-series", "new=quant-buckets"]):
        assert df.main(base + series + ["--gemm-delta-verdict", *shares, "--out-json", str(out)]) == 0
        res = json.loads(out.read_text())
        pts = {p["m"]: p for p in res["points"]}
        assert {m: round(p["delta_us"], 3) for m, p in pts.items()} == {384: 3.0, 450: 0.1, 600: 4.0}
        assert {m: p["delta_verdict"] for m, p in pts.items()} == {384: "lower", 450: "overlap", 600: "lower"}
        assert set(pts[450]["series"]) == {"old", "new", "old:quant-sweep-64x128x256-w1x4-b3",
                                           "new:quant-sweep-64x128x256-w1x4-b3"}
        assert res["verdicts"]["acting"] == {"lower": 2, "overlap": 1, "higher": 0}
        assert "weighted" in res
    for bad in (["--gemm-series", "quant"],  # no such series in the file
                ["--gemm-series", "other=quant-buckets"],  # no such label
                ["--gemm-series", "=quant-buckets"],
                ["--gemm-series", "quant-buckets", "--gemm-series", "quant-buckets"]):
        with pytest.raises(SystemExit):
            df.main(base + bad)
    both = {"cases": [{"id": f"{cid}_0", "definition": {"parameters": {"M": 450, "N": 1024, "K": 4096}},
                       "result": {"samples_us": [1.0]}},
                      {"id": "x/wo_a-n1024-k4096-mxfp8", "definition": {"parameters": {"M": 450, "N": 1024, "K": 4096}},
                       "result": {"samples_us": [1.0]}}]}
    (tmp_path / "both.json").write_text(json.dumps(both))
    with pytest.raises(SystemExit):  # a served series beside NAME at one point
        df.main(["--gemm", "wo_a=1024,4096,mxfp8", "--gemm-rows", "450", "--gemm-measured",
                 f"a={tmp_path / 'both.json'}", "--gemm-series", "quant-buckets"])
    assert "has a served series beside" in capsys.readouterr().err


def test_mhc_seam_bounds_and_fold_condition(tmp_path, capsys):
    """MHC_RULE: the byte formulas at 6.32 TB/s, _mhc_mixes_config's splits and the fold's split condition."""
    assert [df.mhc_splits(t, 5120) for t in (6, 450, 592, 1024, 8192, 22408, 32768)] == [160, 64, 64, 32, 8, 4, 2]
    assert [df.mhc_fold_bitwise(t, 5120) for t in (592, 7000, 8192, 14336, 22408, 32768)] == [
        True, False, True, False, True, False]
    out = tmp_path / "mhc.json"
    assert df.main(["--mhc-rows", "450,22408", "--mhc-hidden", "5120", "--out-json", str(out), "--markdown"]) == 0
    table = capsys.readouterr().out
    assert "| 450 | 64 | 6.57 | 3.68 | 1.50 | 4.02 / 3.65 | 15.78 / 15.40 | 7.68 / 7.30 |" in table
    assert "| 22408 | 4 | 327.04 | 146.96 | 1.76 | 200.31 / 181.59 |" in table
    rows = json.load(open(out))["rows"]
    assert round(rows[1]["fuse_saves_layer"], 2) == 290.45
    assert round(rows[1]["attention"]["folded_seam"], 2) == 387.04
    # The staged fold (r5-mhc): the folded post, the in-place norm, the reduce.
    assert df.main(["--mhc-rows", "592", "--mhc-hidden", "5120", "--out-json", str(out), "--markdown"]) == 0
    assert "| 10.51 / 2.41, 10.51 / 1.92 | 14.43 / 13.93 |" in capsys.readouterr().out
    staged = json.load(open(out))["rows"][0]
    assert round(staged["attention"]["fold_kernel"], 2) == 10.51
    assert round(staged["ffn"]["staged_fold_seam"], 2) == 13.93
    assert df.main(["--mhc-scan", "16384", "--mhc-hidden", "5120"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "rows 1-6400: splits 160..16, fold bitwise True",
        "rows 6401-7936: splits 10..10, fold bitwise False",
        "rows 7937-13056: splits 8..8, fold bitwise True",
        "rows 13057-16128: splits 5..5, fold bitwise False",
        "rows 16129-16384: splits 4..4, fold bitwise True",
    ]
    for bad in (["--mhc-rows", "0", "--mhc-hidden", "5120"], ["--mhc-rows", "x", "--mhc-hidden", "5120"],
                ["--mhc-scan", "0", "--mhc-hidden", "5120"], ["--mhc-rows", "8", "--mhc-hidden", "100"],
                ["--mhc-rows", "8"], ["--mhc-scan", "8"]):  # --mhc-hidden is required
        with pytest.raises(SystemExit):
            df.main(bad)


def test_index_dtype_follows_the_index_row_format(tmp_path):
    """--index-dtype auto prices the indexer's scoring MACs at the MXFP4 peak when an index row is MXFP4 codes of the
    head dim (head_dim / 2 + head_dim / 32 bytes: 68 for 128, TokenSpeed's v41 index cache) and at the FP8 peak
    otherwise (132 for 128: FP8 codes and an FP32 scale); an explicit dtype wins."""
    assert df.index_dtype("auto", 68, 128) == "fp4" and df.index_dtype("auto", 132, 128) == "fp8"
    assert df.index_dtype("fp8", 68, 128) == "fp8" and df.index_dtype("fp4", 132, 128) == "fp4"
    _, p8 = run(tmp_path)  # the fixture's head dim is 16: a 68-byte row is not its MXFP4 row, so fp8
    _, p4 = run(tmp_path, "--index-row-bytes", "8")  # 16 / 2 + 16 // 32 = 8: MXFP4
    _, pf = run(tmp_path, "--index-dtype", "fp4")
    assert set(p8["indexer+topk"]["flops_by_dtype"]) == {"fp8"} and set(p4["indexer+topk"]["flops_by_dtype"]) == {"fp4"}
    assert pf["indexer+topk"]["flops_by_dtype"] == {"fp4": p8["indexer+topk"]["flops"]}
    assert pf["indexer+topk"]["floor_compute_ms"] == pytest.approx(
        p8["indexer+topk"]["floor_compute_ms"] * 5033.0 / 10066.0)


def test_prompt_rows_book_their_logits(tmp_path):
    """An extend round's prompt tokens write and read back --index-score-bytes per scored index row, as decode rows
    do: N * (P + N/S/2) / ratio on full-scan layers and N * min(candidates, (P + N/S/2) / ratio) on candidate layers;
    --index-score-bytes 0 drops both."""
    _, p = run(tmp_path, "--tp", "1", "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60")
    _, q = run(tmp_path, "--tp", "1", "--extend-tokens", "40", "--extend-seqs", "2", "--prefix", "60",
               "--index-score-bytes", "0")
    N, P, n, dec = 40, 60, 20, 6
    scanned_dec = 50 + 100 + 8  # full-scan layers 1 (ratio 2) and 2 (ratio 1) over 100, candidate layer 3 (8)
    scanned_ext = N * ((P + n / 2) / 2 + (P + n / 2) / 1 + min(8, P + n / 2))
    assert p["indexer+topk"]["bytes"] - q["indexer+topk"]["bytes"] == round((dec * scanned_dec + scanned_ext) * 8)


def test_rule_texts_name_no_campaign_request():
    """The rules written into the outputs (MHC_RULE into --mhc-rows' JSON) state the method, not the campaign
    requests or runs it came from."""
    import re
    for rule in (df.MHC_RULE, df.GEMM_BOUND_RULE, df.PASS_BOUND_RULE):
        assert not re.search(r"\b(?:r\d+|c\d+)-[a-z][a-z0-9-]*\b|dsv41-mi355", rule), rule


def test_gemm_series_replace_compares_one_forced_tile_across_labels(tmp_path, capsys):
    """GEMM_SERIES_RULE with --gemm-series-replace: a decode-tile sweep's file holds the served selection and forced
    tiles at the same rows; the forced tile NAME takes the served series' place (refused without the flag), so
    --gemm-delta and its verdicts compare that tile of two trees."""
    cid = "dsv41_flash.dep8_decode_tiles.gemm.mm/wo_b-n5120-k8192-mxfp8"
    us = {"old": (54.0, 54.2, 54.4), "new": (51.8, 51.9, 52.0)}
    files = []
    for label in ("old", "new"):
        for rep in range(3):
            cases = [{"id": f"{cid}_0", "definition": {"parameters": {"M": 592, "N": 5120, "K": 8192}},
                      "result": {"samples_us": [60.0] * 5}},
                     {"id": f"{cid}-d128x128x128w1x4b4s1_0",
                      "definition": {"parameters": {"M": 592, "N": 5120, "K": 8192}},
                      "result": {"samples_us": [us[label][rep]] * 5}}]
            path = tmp_path / f"{label}{rep}.json"
            path.write_text(json.dumps({"cases": cases}))
            files += ["--gemm-measured", f"{label}={path}"]
    base = ["--gemm", "wo_b=5120,8192,mxfp8,40", "--gemm-rows", "592", *files, "--gemm-series",
            "d128x128x128w1x4b4s1", "--gemm-delta", "old-new", "--gemm-delta-verdict"]
    with pytest.raises(SystemExit):
        df.main(base)
    assert "has a served series beside" in capsys.readouterr().err
    out = tmp_path / "d.json"
    assert df.main(base + ["--gemm-series-replace", "--out-json", str(out)]) == 0
    res = json.loads(out.read_text())
    (point,) = res["points"]
    assert point["series"]["old"]["p50_us"] == 54.2 and point["series"]["new"]["p50_us"] == 51.9
    assert res["verdicts"]["acting"] == {"lower": 1, "overlap": 0, "higher": 0}
