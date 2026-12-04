#!/usr/bin/env python3
"""First-principles floor per part of a DeepSeek V4.1 decode step (verify round + DSpark draft), per GPU, CPU only.

decode_floor.py --checkpoint DIR --batch B --context L --tp N [--ep M] [--rows-per-seq 6] [--draft-rows 5]
                [--ts-parts PARTS_JSON] [--ref-parts NAME=PARTS_JSON ...] [--out-json FILE] [--markdown]
                [hardware and layout options]

Reads only the checkpoint's config.json and its safetensors headers (8-byte length + JSON; never tensor data)
and computes, for each part of the decode gap table (the rows of parts.json), per GPU per step:
  bytes   weights the part streams from HBM (header shapes x dtype bytes, scales included, divided as
          TokenSpeed shards them at --tp: wq_b/wo_a column, wo_b row, shared expert and routed experts TP,
          LM head and Markov head vocab-parallel; wq_a+wkv, compressor, indexer, router, Engram wkv, mHC
          replicated), routed experts scaled to the expected distinct experts E*(1-(1-k/E)^rows) of uniform
          top-k routing, sparse-MLA KV (top-k compressed rows per verify row + the SWA window per sequence),
          indexer K rows over the compressed context (full-scan layers) or the candidate set (candidate
          layers) with the score write+read, embedding/Engram/Markov gathers, the draft's own weights and window;
  flops   2 x rows x weight elements per GEMM (2 x routes x expert elements for the experts), attention
          QK+PV over the selected and window rows, indexer scoring over the scanned rows;
  comm    all-reduces of rows x hidden x 2 B: bandwidth floor over one link (one-shot pull: each GPU reads its
          tp-1 peers over tp-1 distinct links in parallel) plus a latency floor of --ar-hops x --hop-us;
  floor   max(bytes / HBM, flops / dtype peak, comm), and a launch floor = TokenSpeed launches of the part
          (from --ts-parts, kernel_components.py --parts-json) x --min-kernel-us, beside the step's launch
          floor of a persistent design with --persistent-launches-per-layer launches per layer.
--ep M (M > 1, with --tp 1) is the expert-parallel layout with data-parallel attention (TokenSpeed's Petit EP:
--attn-tp-size 1 --dense-tp-size 1 --data-parallel-size M --ep-size M): --batch is the batch of one rank (its own
requests, so KV and indexer reads are of its own sequences); attention, indexer, dense projections, router, shared
expert, LM head and the Markov head are replicated per rank (all heads, no shard); routed experts are split E/M per
rank, whole, and a rank streams the expected distinct experts of its own E/M that the M x rows routed rows of all
ranks touch, (E/M)*(1-(1-k/E)^(M*rows)) (flops: the rows*k routes a rank serves under balanced routing); there is no
all-reduce; the tokens travel instead in two new parts per layer, "expert dispatch" (rows x k x hidden x
--dispatch-dtype-bytes, the share (M-1)/M off-rank, sent over M-1 links in parallel) and "expert combine"
(rows x k x hidden x --combine-dtype-bytes back), each with a latency floor of --ar-hops x --hop-us; the draft's
experts, dispatch and combine likewise go into "DSpark draft".
--attn-dp M (M > 1, with --tp 1) is the attention-data-parallel layout with tensor-parallel MoE over the same M ranks
(TokenSpeed DP2TP2: --attn-tp-size 1 --dense-tp-size 1 --data-parallel-size M --moe-tp-size M; vLLM --data-parallel-size
M without --enable-expert-parallel): --batch is one rank's batch; attention, indexer, dense projections, router, LM
head and Markov head are whole per rank (no shard, no head collectives); the routed and shared experts are split M
ways by columns, and every rank runs its slice for the rows of all M ranks (distinct experts under M x rows routed
rows, flops of M x rows x top-k routes / M); the MoE's tokens travel in one all-gather (in) and one reduce-scatter
(out) of rows x hidden x --ar-dtype-bytes per rank per MoE layer, each (M-1)/M of a rank's M x rows block over M-1
links in parallel plus --ar-hops x --hop-us; the draft's MoE likewise, in "DSpark draft" (per MoE layer of the
extend round below, its own rows: CED narrowing included).
--extend-tokens N makes the phase an extend (prefill or mixed) round instead of a decode step: N new prompt tokens of
--extend-seqs S sequences (N/S each), each after --prefix P cached tokens (default --context), with --batch decode
requests riding in the same round (0: a pure prefill round; their verify rows and DSpark draft as in a decode step).
Its rows are N + batch x rows-per-seq; weights are read once; the LM head computes S + batch x rows-per-seq rows;
the CED decoder (the config's candidate_source_layer_id on: that layer's FFN and every later layer) runs only on
S x --extend-decoder-rows + batch x rows-per-seq rows (TokenSpeed models/deepseek_v41.py: each prompt's last window
plus every decode row), its routed experts on the distinct experts of those rows;
a new token attends the SWA window and min(index_topk, (P + N/S/2)/ratio) compressed rows (its mean position), and
the sparse-MLA KV bytes are each sequence's distinct rows, min(N/S x selected, (P + N/S)/ratio) compressed and
window + N/S SWA rows, read once; the indexer scores (P + N/S/2)/ratio rows per new token on full-scan layers and
min(candidates, that) on candidate layers, reading each sequence's index K rows once (the scores are not
materialized: a fused top-k); the round writes its new tokens' SWA, compressed and index rows. With --attn-dp M,
--batch and --extend-tokens are one rank's and every rank is taken to run the same round.
Hardware defaults are AMD Instinct MI355X specification values (see README); every one is an option.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "F8_E5M2": 1}
PARTS = ["attention", "indexer+topk", "routed experts", "router", "shared expert", "dense projections",
         "all-reduce/communication", "norms+elementwise", "sampling+verification", "DSpark draft", "glue"]
EP_PARTS = ["expert dispatch", "expert combine"]  # the expert-parallel layout's token movement (--ep)


def parts_of(ep: int) -> list[str]:
    """The parts of a layout: --ep > 1 adds expert dispatch and combine after the routed experts."""
    if ep <= 1:
        return list(PARTS)
    i = PARTS.index("routed experts") + 1
    return PARTS[:i] + EP_PARTS + PARTS[i:]


def read_headers(checkpoint: str) -> dict[str, tuple[str, list[int]]]:
    """{tensor name: (dtype, shape)} from every shard the index names (headers only)."""
    index = json.load(open(os.path.join(checkpoint, "model.safetensors.index.json")))
    tensors: dict[str, tuple[str, list[int]]] = {}
    for shard in sorted(set(index["weight_map"].values())):
        with open(os.path.join(checkpoint, shard), "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for name, spec in header.items():
            if name != "__metadata__":
                tensors[name] = (spec["dtype"], list(spec["shape"]))
    return tensors


def distinct_experts(n_experts: int, top_k: int, rows: int) -> float:
    """Expected distinct experts touched by `rows` rows, each a uniform top-k subset of n_experts."""
    return n_experts * (1.0 - (1.0 - top_k / n_experts) ** rows) if rows > 0 else 0.0


def classify(name: str, tp: int, moe_tp: int | None = None) -> tuple[str, int, str] | None:
    """(part, shard divisor, kind) of a checkpoint tensor in TokenSpeed's TP layout; None = not in decode.

    kind: weight (streamed whole), expert (scaled by distinct experts), gather (rows looked up),
    head (vocab-parallel LM head, also read by the draft)."""
    if name.startswith(("vision", "aligner", "image_")):
        return None
    if name == "embed.weight":
        return ("glue", 1, "gather")
    if name == "head.weight":
        return ("sampling+verification", tp, "head")
    if name == "norm.weight":
        return ("norms+elementwise", 1, "weight")
    draft = name.startswith("mtp.")
    moe = moe_tp or tp
    if not (draft or name.startswith("layers.")):
        return ("glue", 1, "weight")
    rules = [
        (r"\.engram\.embed\.", "dense projections", 1, "gather"),
        (r"\.engram\.wkv\.", "dense projections", 1, "weight"),
        (r"\.engram\.", "norms+elementwise", 1, "weight"),
        (r"\.attn\.(compressor|indexer)\.", "indexer+topk", 1, "weight"),
        (r"\.attn\.(wq_a|wkv)\.", "dense projections", 1, "weight"),
        (r"\.attn\.(wq_b|wo_a|wo_b)\.", "dense projections", tp, "weight"),
        (r"\.attn\.attn_sink", "attention", tp, "weight"),
        (r"\.ffn\.experts\.", "routed experts", moe, "expert"),
        (r"\.ffn\.gate\.", "router", 1, "weight"),
        (r"\.ffn\.shared_experts\.", "shared expert", moe, "weight"),
        (r"\.markov_head\.embed\.", "DSpark draft", 1, "gather"),
        (r"\.markov_head\.head\.", "DSpark draft", tp, "weight"),
        (r"\.main_proj\.", "dense projections", 1, "weight"),
        (r"(\.hc_|_norm\.|\.norm\.|\.confidence_head\.)", "norms+elementwise", 1, "weight"),
    ]
    for pattern, part, shard, kind in rules:
        if re.search(pattern, name):
            return ("DSpark draft" if draft else part, shard, kind)
    return ("DSpark draft" if draft else "glue", 1, "weight")


def numel(shape: list[int]) -> int:
    return math.prod(shape) if shape else 1


def compute(args, cfg: dict, tensors: dict) -> dict:
    tc = cfg.get("text_config", cfg)
    tp, B, L = args.tp, args.batch, args.context
    ep = args.ep or 1
    if ep > 1 and tp != 1:
        raise ValueError("--ep > 1 is the data-parallel-attention layout: pass --tp 1")
    adp = getattr(args, "attn_dp", 1) or 1
    if adp > 1 and (tp != 1 or ep > 1):
        raise ValueError("--attn-dp > 1 is the attention-DP layout with MoE TP over its ranks: pass --tp 1, no --ep")
    parts = parts_of(ep)
    split = ep if ep > 1 else 1  # ranks the routed experts are split over, whole (the TP layout: 1)
    mrows = adp  # rows of how many ranks each rank's MoE slice serves (attention-DP + MoE TP: all M ranks')
    N, S = args.extend_tokens, max(args.extend_seqs, 1)
    P = args.prefix if args.prefix is not None else L
    n_seq = N / S if N else 0.0  # new tokens per extending sequence
    rows = B * args.rows_per_seq + N
    head_rows = (S + B * args.rows_per_seq) if N else rows
    drows = B * args.draft_rows
    H, n_layers = tc["hidden_size"], tc["num_hidden_layers"]
    # CED: the layers from the candidate source on run only on the decoder view's rows (each extending sequence's
    # last window, --extend-decoder-rows, and every decode row); the candidate source layer takes all rows into its
    # attention and narrows before its FFN. A decode step keeps every row in every layer.
    cs = tc.get("candidate_source_layer_id", n_layers) if N else n_layers
    narrow = min(S * args.extend_decoder_rows, N) + B * args.rows_per_seq
    rows_attn = [rows if l <= cs else narrow for l in range(n_layers)]
    rows_ffn = [rows if l < cs else narrow for l in range(n_layers)]
    q_ext = [N if l <= cs else min(S * args.extend_decoder_rows, N) for l in range(n_layers)]
    E, K = tc["n_routed_experts"], tc["num_experts_per_tok"]
    ED, KD = tc.get("dspark_n_routed_experts", E), tc.get("dspark_num_experts_per_tok", K)
    heads_local = tc["num_attention_heads"] // tp
    d_head, window = tc["head_dim"], tc.get("sliding_window", 128)
    ratios = tc["compress_ratios"][:n_layers]
    kv_src, idx_src = set(tc["kv_source_layer_ids"]), set(tc["index_source_layer_ids"])
    topk, ih, idim = tc["index_topk"], tc["index_n_heads"], tc["index_head_dim"]
    cand = tc["candidate_topk_blocks"] * tc["candidate_block_size"]
    n_draft = len(tc.get("dspark_target_layer_ids", [])) or tc.get("num_nextn_predict_layers", 0)
    peak = {"fp4": args.fp4_tflops, "fp8": args.fp8_tflops, "bf16": args.bf16_tflops, "fp32": args.fp32_tflops}
    acc = {p: {"bytes": 0.0, "flops": {k: 0.0 for k in peak}, "comm_bytes": 0.0, "comm_count": 0,
               "terms": []} for p in parts}

    def add(part, nbytes, flops=0.0, dt="bf16", term=None):
        acc[part]["bytes"] += nbytes
        acc[part]["flops"][dt] += flops
        if term:
            acc[part]["terms"].append(term)

    # ---- weights from the headers
    expert_bytes = {"target": 0.0, "draft": 0.0}
    expert_elems = {"target": 0.0, "draft": 0.0}
    summary: dict[tuple[str, str], list[float]] = {}
    for name, (dt, shape) in tensors.items():
        c = classify(name, tp, adp if adp > 1 else None)
        if c is None:
            continue
        part, shard, kind = c
        nb = numel(shape) * DTYPE_BYTES.get(dt, 2)
        is_scale = name.endswith(".scale")
        elems = 0 if is_scale or len(shape) < 2 else numel(shape) * (2 if dt in ("I8", "U8") else 1)
        fdt = {"F8_E4M3": "fp8", "I8": "fp4", "U8": "fp4", "F32": "fp32"}.get(dt, "bf16")
        nrows = drows if name.startswith("mtp.") else rows
        m = re.match(r"layers\.(\d+)\.", name)
        if m and int(m.group(1)) < n_layers:
            li = int(m.group(1))
            nrows = rows_ffn[li] if part in ("routed experts", "shared expert", "router") else rows_attn[li]
        if kind == "head":
            nrows = head_rows
        if kind == "expert":
            key = "draft" if name.startswith("mtp.") else "target"
            expert_bytes[key] += nb / shard
            expert_elems[key] += elems / shard
            continue
        if kind == "gather":
            # rows looked up: embedding = one hidden row per verify row; Engram = heads x n-gram orders per row
            if name == "embed.weight":
                per = shape[1] * DTYPE_BYTES[dt]
                b = (rows + drows) * per
            elif ".engram." in name:
                per = (shape[1] if len(shape) > 1 else 1) * DTYPE_BYTES[dt]
                b = rows * tc.get("engram_n_heads", 8) * (tc.get("engram_max_ngram_size", 4) - 1) * per
            else:  # Markov bigram table: one row per draft row
                per = (shape[1] if len(shape) > 1 else 1) * DTYPE_BYTES[dt]
                b = drows * per
            add(part, b)
            summary.setdefault((part, "gathers"), [0, 0])[0] += b
            continue
        b = nb / shard
        f = 2.0 * nrows * (mrows if ".shared_experts." in name else 1) * elems / shard  # target's and draft's
        add(part, b, f, fdt)
        s = summary.setdefault((part, "weights"), [0, 0])
        s[0] += b
        s[1] += f
        if kind == "head" and args.draft_reads_head:
            add("DSpark draft", b, 2.0 * drows * elems / shard, fdt)
            summary.setdefault(("DSpark draft", "LM head re-read"), [0, 0])[0] += b

    per_layer_expert = expert_bytes["target"] / n_layers if n_layers else 0
    # a rank holds E/split whole experts; all split ranks' rows route into them
    d_l = [args.distinct_experts if args.distinct_experts is not None
           else distinct_experts(E, K, rows_ffn[l] * split * mrows) / split for l in range(n_layers)]
    d_t = sum(d_l) / n_layers if n_layers else 0.0
    if adp > 1:
        where = f"distinct of {E} experts, each a 1/{adp} slice (rows={rows} x {adp} ranks, top-{K})"
    elif ep > 1:
        where = f"distinct of its {E // ep} local experts (rows={rows} x {ep} ranks, top-{K} of {E})"
    else:
        where = f"distinct of {E} experts (rows={rows}, top-{K})"
    b = per_layer_expert / E * sum(d_l)
    f = 2.0 * sum(rows_ffn) * mrows * K * (expert_elems["target"] / n_layers / E)
    if N and cs < n_layers:
        where += f"; CED: layers {cs}.. on {narrow} rows ({d_l[-1]:.1f} distinct), d_t is the layer mean"
    # Uniform routing touches the most distinct experts a row count can: a skewed router touches fewer, so its
    # floor is an upper bound unless --distinct-experts gives a measured count.
    d_source = ("given: --distinct-experts" if args.distinct_experts is not None
                else "uniform routing: an upper bound (a skewed router touches fewer; give --distinct-experts)")
    where += f"; {d_source}"
    add("routed experts", b, f, "fp4",
        f"{n_layers} layers x {d_t:.1f} {where} x "
        f"{per_layer_expert / E / 1e6:.3f} MB/expert/GPU (MXFP4 + E8M0 scales, /{adp if adp > 1 else tp})")
    d_d = 0.0
    if n_draft:
        per_draft_expert = expert_bytes["draft"] / n_draft / ED
        d_d = distinct_experts(ED, KD, drows * split * mrows) / split
        add("DSpark draft", per_draft_expert * d_d * n_draft,
            2.0 * drows * mrows * KD * expert_elems["draft"] / n_draft / ED * n_draft, "fp4",
            f"draft experts: {n_draft} stages x {d_d:.1f} distinct of {ED // split} (rows={drows}"
            f"{f' x {ep} ranks' if ep > 1 else ''}, top-{KD}) x {per_draft_expert / 1e6:.3f} MB/expert/GPU")
    for (part, what), (bb, ff) in sorted(summary.items()):
        acc[part]["terms"].append(f"{what}: {bb / 1e6:.2f} MB, {ff / 1e9:.3f} GFLOP")

    # ---- KV: sparse MLA (per layer) and the indexer
    gr, sr, ir = args.global_row_bytes, args.swa_row_bytes, args.index_row_bytes
    attn_dot = 2.0 * 2 * d_head  # QK and PV, 2 flops per MAC
    kv_b = kv_f = 0.0
    n_ratio = {0: 0, 1: 0, 2: 0}
    drows_v = B * args.rows_per_seq  # the decode requests' verify rows (all rows in a decode step)
    for layer, r in enumerate(ratios):
        n_ratio[r] = n_ratio.get(r, 0) + 1
        sel = min(topk, L // r) if r else 0
        kv_b += B * window * sr + drows_v * sel * gr
        kv_f += drows_v * heads_local * (window + sel) * attn_dot
        if N:
            q = q_ext[layer] if layer < len(q_ext) else N  # the layer's extend query rows (CED: narrowed)
            esel = min(topk, (P + n_seq / 2) / r) if r else 0.0
            kv_b += S * ((window + min(n_seq, q / S)) * sr
                         + (min(q / S * esel, (P + n_seq) / r) * gr if r else 0.0))
            kv_b += N * (sr + (gr / r if r else 0.0)) if layer <= cs else 0.0  # new SWA / compressed rows written
            kv_f += q * heads_local * (window + esel) * attn_dot
    ext = ""
    if N:
        ext = (f"; extend: {S} seq x {n_seq:.0f} new tokens after {P} cached: per layer S*({window}+N/S)*{sr} B (SWA) + "
               f"S*min(N/S*sel, (P+N/S)/ratio)*{gr} B (distinct compressed rows, sel = min({topk}, (P+N/S/2)/ratio)) "
               f"+ N*({sr}+{gr}/ratio) B written; flops N*{heads_local} heads*(window+sel)*2*2*{d_head}")
    add("attention", kv_b, kv_f, "bf16",
        f"KV: per layer B*{window}*{sr} B (SWA window) + rows*min({topk}, L/ratio)*{gr} B (selected compressed "
        f"rows); layers by ratio {n_ratio}; flops rows*{heads_local} heads*(window+sel)*2*2*{d_head}" + ext)
    ib = ifl = 0.0
    full = [l for l in sorted(idx_src) if l in kv_src and l < n_layers]
    cands = [l for l in sorted(idx_src) if l not in kv_src and l < n_layers]
    for l in full:
        n = L // ratios[l]
        ib += B * n * ir + drows_v * n * 4 * 2
        ifl += 2.0 * drows_v * ih * idim * n
        if N:
            q = q_ext[l]
            ib += S * (P + n_seq) / ratios[l] * ir + N * ir / ratios[l]
            ifl += 2.0 * q * ih * idim * (P + n_seq / 2) / ratios[l]
    for l in cands:
        n = min(cand, L // ratios[l])
        ib += B * n * ir + drows_v * n * 4 * 2
        ifl += 2.0 * drows_v * ih * idim * n
        if N:
            q = q_ext[l]
            en = min(cand, (P + n_seq / 2) / ratios[l])
            ib += S * min(q / S * en, (P + n_seq) / ratios[l]) * ir
            ifl += 2.0 * q * ih * idim * en
    ext = ""
    if N:
        ext = (f"; extend: full-scan layers S*(P+N/S)/ratio*{ir} B read once + N*{ir}/ratio written, flops "
               f"2*N*{ih}*{idim}*(P+N/S/2)/ratio; candidate layers min({cand}, (P+N/S/2)/ratio) per token; scores "
               f"not materialized")
    add("indexer+topk", ib, ifl, "fp8",
        f"index K: full-scan layers {full}: B*(L/ratio)*{ir} B + rows*(L/ratio)*8 B scores; candidate layers "
        f"{cands}: B*{cand}*{ir} B + rows*{cand}*8 B; flops 2*rows*{ih}*{idim}*scanned" + ext)
    if n_draft:
        db = n_draft * B * (window + args.draft_rows) * sr
        dfl = n_draft * drows * heads_local * (window + args.draft_rows) * attn_dot
        add("DSpark draft", db, dfl, "bf16",
            f"draft window attention: {n_draft} stages x B*({window}+{args.draft_rows})*{sr} B")

    # ---- communication
    ar_bytes = rows * H * args.ar_dtype_bytes
    d_ar_bytes = drows * H * args.ar_dtype_bytes
    n_target = 2 * n_layers + len(tc.get("engram_layer_ids", [])) + args.head_collectives
    n_dr = 2 * n_draft + args.draft_head_collectives
    link = args.link_gbps * 1e9
    lat = args.ar_hops * args.hop_us * 1e-3  # ms: the hop latency floor of one collective or one exchange
    def one(nb):  # ms: the cheaper of a one-shot pull and a two-shot (reduce-scatter + all-gather)
        return min(nb / link * 1e3 + lat, 2 * (nb / tp) / link * 1e3 + 2 * lat)
    comm = {"all-reduce/communication": (n_target, ar_bytes), "DSpark draft": (n_dr, d_ar_bytes)}
    comm_ms = {}
    if adp > 1:
        comm = {}
        for part, lrows in (("all-reduce/communication", rows_ffn), ("DSpark draft", [drows] * n_draft)):
            nl = len(lrows)
            if not nl:
                continue
            sizes = "/".join(map(str, sorted(set(lrows))))
            for what in ("all-gather", "reduce-scatter"):
                ms = 0.0
                for nrows in lrows:  # each MoE layer's rows (an extend round's CED layers: the narrowed rows)
                    sent = nrows * H * args.ar_dtype_bytes * (adp - 1)  # a rank's rows to each of the M-1 peers
                    per_link = sent / (adp - 1)
                    ms += per_link / link * 1e3 + lat
                    acc[part]["comm_bytes"] += sent
                acc[part]["comm_count"] += nl
                comm_ms[part] = comm_ms.get(part, 0.0) + ms
                acc[part]["terms"].append(
                    f"MoE {what}: {nl} layers x (rows {sizes} x {H} x {args.ar_dtype_bytes} B to each of {adp - 1} "
                    f"peers) over {adp - 1} links of {args.link_gbps} GB/s + {args.ar_hops} hops x {args.hop_us} us "
                    f"= {ms:.3f} ms")
    if ep > 1:
        comm = {}
        for part, nrows, nl, dtb in (("expert dispatch", rows, n_layers, args.dispatch_dtype_bytes),
                                     ("expert combine", rows, n_layers, args.combine_dtype_bytes),
                                     ("DSpark draft", drows, n_draft, args.dispatch_dtype_bytes),
                                     ("DSpark draft", drows, n_draft, args.combine_dtype_bytes)):
            sent = nrows * K * H * dtb * (ep - 1) / ep  # off-rank share of the routed copies
            per_link = sent / (ep - 1)                   # spread over the ep-1 peer links in parallel
            ms = nl * (per_link / link * 1e3 + lat)
            acc[part]["comm_bytes"] += nl * sent
            acc[part]["comm_count"] += nl
            comm_ms[part] = comm_ms.get(part, 0.0) + ms
            acc[part]["terms"].append(
                f"{nl} x {sent:.0f} B off-rank (rows {nrows} x top-{K} x {H} x {dtb} B x {ep - 1}/{ep}) over "
                f"{ep - 1} links of {args.link_gbps} GB/s + {args.ar_hops} hops x {args.hop_us} us = "
                f"{(per_link / link * 1e3 + lat) * 1e3:.2f} us each")
    for part, (n, nb) in comm.items():
        acc[part]["comm_bytes"] += n * nb
        acc[part]["comm_count"] += n
        comm_ms[part] = n * one(nb)
        acc[part]["terms"].append(
            f"{n} collectives x {nb} B (rows x {H} x {args.ar_dtype_bytes}); each min(one-shot {nb / link * 1e6:.2f} us "
            f"over one {args.link_gbps} GB/s link + {args.ar_hops} hops x {args.hop_us} us, two-shot "
            f"{2 * nb / tp / link * 1e6:.2f} us + {2 * args.ar_hops} hops) = {one(nb) * 1e3:.2f} us")

    ts, ts_doc = {}, {}
    if args.ts_parts:
        ts_doc = json.load(open(args.ts_parts))
        ts = ts_doc["parts"]
    hbm = args.hbm_tbps * 1e12
    out = []
    for part in parts:
        a = acc[part]
        bw = a["bytes"] / hbm * 1e3
        cp = sum(a["flops"][k] / (peak[k] * 1e12) for k in peak) * 1e3
        cm = comm_ms.get(part, 0.0)
        kernels = ts.get(part, {}).get("kernels")
        launch = kernels * args.min_kernel_us * 1e-3 if kernels else 0.0
        floor = max(bw, cp, cm)
        row = {"part": part, "bytes": round(a["bytes"]), "flops": round(sum(a["flops"].values())),
               "flops_by_dtype": {k: round(v) for k, v in a["flops"].items() if v},
               "comm_bytes": round(a["comm_bytes"]), "comm_count": a["comm_count"],
               "floor_bw_ms": bw, "floor_bw_achievable_ms": bw / args.hbm_achievable,
               "floor_compute_ms": cp, "floor_comm_ms": cm, "floor_launch_ms": launch,
               "ts_launches": kernels, "floor_ms": floor,
               "floor_with_ts_launches_ms": max(floor, launch),
               "ts_net_ms": ts.get(part, {}).get("net_ms"), "formula": "; ".join(a["terms"])}
        if part == "routed experts" and per_layer_expert:
            # the most distinct experts per layer TokenSpeed's measured time allows at the spec bandwidth
            row["expert_bytes_per_layer_per_expert"] = per_layer_expert / E
            if row["ts_net_ms"] is not None:
                row["ts_implied_max_distinct_experts"] = (
                    row["ts_net_ms"] * 1e-3 * hbm / (per_layer_expert / E) / n_layers)
        if row["ts_net_ms"] is not None:
            row["ts_over_floor"] = row["ts_net_ms"] / floor if floor else None
            row["ts_minus_floor_ms"] = row["ts_net_ms"] - floor
        out.append(row)
    step_launches = args.persistent_launches_per_layer * (n_layers + n_draft)
    total = {k: sum(r[k] for r in out) for k in ("bytes", "flops", "comm_bytes", "floor_bw_ms",
                                                    "floor_bw_achievable_ms", "floor_compute_ms",
                                                    "floor_comm_ms", "floor_launch_ms", "floor_ms",
                                                    "floor_with_ts_launches_ms")}
    total["ts_net_ms"] = sum(r["ts_net_ms"] or 0 for r in out) if ts else None
    total["persistent_launches"] = step_launches
    total["persistent_launch_floor_ms"] = step_launches * args.min_kernel_us * 1e-3
    return {"phase": {"batch": B, "context": L, "tp": tp, "ep": ep, "attn_dp": adp, "rows": rows, "draft_rows": drows,
                      "extend_tokens": N, "extend_seqs": S if N else 0, "prefix": P if N else None,
                      "distinct_experts_target": d_t, "distinct_experts_draft": d_d,
                      "distinct_experts_source": d_source},
            "hardware": {k: getattr(args, k) for k in ("hbm_tbps", "hbm_achievable", "fp4_tflops", "fp8_tflops",
                                                       "bf16_tflops", "fp32_tflops", "link_gbps", "hop_us",
                                                       "ar_hops", "min_kernel_us")},
            "parts": out, "total": total,
            "ts_doc": {"parts": ts, "step": ts_doc.get("step", {})} if args.ts_parts else {}}


def markdown(res: dict) -> str:
    lines = ["| part | bytes MB | GFLOP | comm KB (n) | bw ms | compute ms | comm ms | launch ms (TS n) | floor ms | "
             "TS net ms | TS/floor |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(res["parts"], key=lambda r: -(r.get("ts_minus_floor_ms") or 0)):
        lines.append(
            f"| {r['part']} | {r['bytes'] / 1e6:.1f} | {r['flops'] / 1e9:.2f} | {r['comm_bytes'] / 1e3:.0f} "
            f"({r['comm_count']}) | {r['floor_bw_ms']:.4f} | {r['floor_compute_ms']:.4f} | {r['floor_comm_ms']:.4f} | "
            f"{r['floor_launch_ms']:.3f} ({r['ts_launches']}) | {r['floor_ms']:.4f} | "
            f"{r['ts_net_ms'] if r['ts_net_ms'] is None else round(r['ts_net_ms'], 3)} | "
            f"{'' if r.get('ts_over_floor') is None else round(r['ts_over_floor'], 1)} |")
    t = res["total"]
    lines.append(f"| **step** | {t['bytes'] / 1e6:.1f} | {t['flops'] / 1e9:.2f} | {t['comm_bytes'] / 1e3:.0f} | "
                 f"{t['floor_bw_ms']:.4f} | {t['floor_compute_ms']:.4f} | {t['floor_comm_ms']:.4f} | "
                 f"{t['floor_launch_ms']:.3f} | {t['floor_ms']:.4f} | "
                 f"{'' if t['ts_net_ms'] is None else round(t['ts_net_ms'], 3)} | |")
    return "\n".join(lines)


def ref_table(res: dict, refs: list) -> str:
    """Per part: the floor, TokenSpeed's net ms (--ts-parts) and each reference engine's net ms (--ref-parts
    NAME=FILE, kernel_components.py --parts-json of the same phase). A reference's own rows (e.g. vLLM's monokernel
    launches, mono:*) are listed after the fixed parts with the floor of the fixed parts they hold (the parts file's
    "holds"); a part held by a launch is marked 'in <launch>' when the reference has no kernels of its own there."""
    names = [n for n, _ in refs]
    data = {n: json.load(open(f)) for n, f in refs}
    floor = {r["part"]: r["floor_ms"] for r in res["parts"]}
    ts = {r["part"]: r.get("ts_net_ms") for r in res["parts"]}
    fmt = lambda v: "" if v is None else f"{v:.3f}"
    lines = ["| part | floor ms | TS net ms | " + " | ".join(f"{n} net ms" for n in names) + " |",
             "|---|---|---|" + "---|" * len(names)]
    for part in [r["part"] for r in res["parts"]]:
        cells = []
        for n in names:
            d = data[n]["parts"].get(part)
            held = [k for k, v in data[n].get("holds", {}).items() if part in v
                    and (data[n]["parts"].get(k) or {}).get("kernels")]
            if d and d.get("kernels"):
                cells.append(fmt(d["net_ms"]) + (f" (+ in {', '.join(held)})" if held else ""))
            else:
                cells.append(f"in {', '.join(held)}" if held else fmt(d and d.get("net_ms")))
        lines.append(f"| {part} | {floor[part]:.4f} | {fmt(ts.get(part))} | " + " | ".join(cells) + " |")
    for n in names:
        for k, v in data[n].get("holds", {}).items():
            d = data[n]["parts"].get(k) or {}
            if not d.get("kernels"):
                continue
            hf = sum(floor.get(p, 0.0) for p in v)
            cells = [fmt(d["net_ms"]) if m == n else "" for m in names]
            lines.append(f"| {k} ({n}; holds {', '.join(v)}) | {hf:.4f} (held parts) | | " + " | ".join(cells) + " |")
    idle = ["" if not data[n]["parts"].get("idle gaps") else fmt(data[n]["parts"]["idle gaps"]["traced_ms"])
            for n in names]
    lines.append("| idle gaps (traced) | | | " + " | ".join(idle) + " |")
    # the sum covers what TokenSpeed's sum covers: the floor's parts and the reference's own launches holding them
    # (a part outside both, e.g. an extend step's 'decode rows (graph step)', is listed below and not summed)
    fixed = set(floor) | {k for n in names for k in data[n].get("holds", {})}
    net = [fmt(sum((v.get("net_ms") or 0.0) for k, v in data[n]["parts"].items() if k in fixed)) for n in names]
    t = res["total"]
    lines.append(f"| **parts net sum** | {t['floor_ms']:.4f} | {fmt(t.get('ts_net_ms'))} | " + " | ".join(net) + " |")
    ts_doc = res.get("ts_doc") or {}
    extra = sorted({k for d in [ts_doc] + [data[n] for n in names] for k, v in d.get("parts", {}).items()
                    if k not in fixed and k != "idle gaps" and (v or {}).get("kernels")})
    for k in extra:
        tv = (ts_doc.get("parts", {}).get(k) or {}).get("net_ms")
        cells = [fmt((data[n]["parts"].get(k) or {}).get("net_ms")) for n in names]
        lines.append(f"| {k} (outside the floor's parts, not summed) | | {fmt(tv)} | " + " | ".join(cells) + " |")
    walls = [fmt(data[n].get("step", {}).get("wall_ms")) for n in names]
    lines.append(f"| step wall (mean) | | {fmt(ts_doc.get('step', {}).get('wall_ms'))} | " + " | ".join(walls) + " |")
    st = [f"{data[n]['step']['kernels']} launches, idle {data[n]['step']['idle_fraction'] * 100:.1f}%" for n in names]
    lines.append("| launches per step, idle fraction | | | " + " | ".join(st) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--tp", type=int, required=True, help="tensor-parallel degree of the layout")
    p.add_argument("--ep", type=int, default=1, help="expert-parallel degree with data-parallel attention "
                   "(needs --tp 1; --batch is then per rank): see the module docstring")
    p.add_argument("--attn-dp", type=int, default=1, help="attention-DP degree with tensor-parallel MoE over its ranks "
                   "(needs --tp 1; --batch is then per rank): see the module docstring")
    p.add_argument("--dispatch-dtype-bytes", type=float, default=2.0,
                   help="--ep: bytes per hidden element a dispatched token carries (2: BF16)")
    p.add_argument("--combine-dtype-bytes", type=float, default=2.0,
                   help="--ep: bytes per hidden element of an expert output returned by the combine (2: BF16)")
    p.add_argument("--extend-tokens", type=int, default=0, help="an extend round of N new prompt tokens instead of a "
                   "decode step (--batch decode requests ride along; 0 allowed): see the module docstring")
    p.add_argument("--extend-seqs", type=int, default=1, help="--extend-tokens: sequences the new tokens belong to")
    p.add_argument("--prefix", type=int, help="--extend-tokens: cached tokens ahead of each extending sequence "
                   "(default --context)")
    p.add_argument("--extend-decoder-rows", type=int, default=128, help="--extend-tokens: rows per extending sequence "
                   "the CED decoder layers (from the config's candidate_source_layer_id on) keep (default 128, the "
                   "prompt's last window; 1 for a chunk that leaves its prompt open)")
    p.add_argument("--rows-per-seq", type=int, default=6, help="verify rows per sequence (1 + speculative)")
    p.add_argument("--draft-rows", type=int, default=5, help="DSpark draft rows per sequence (block size)")
    p.add_argument("--distinct-experts", type=float, help="override the uniform-routing expected distinct "
                   "routed experts per layer (e.g. a count measured from the router's top-k ids)")
    p.add_argument("--draft-reads-head", type=int, default=1, help="1: the draft re-reads the shared LM head")
    # TokenSpeed v41 cache format (runtime/layers/attention/deepseek_v41_geometry.py V41_CACHE_FORMATS['v41'])
    p.add_argument("--global-row-bytes", type=int, default=288)
    p.add_argument("--swa-row-bytes", type=int, default=528)
    p.add_argument("--index-row-bytes", type=int, default=68)
    # AMD Instinct MI355X specification
    p.add_argument("--hbm-tbps", type=float, default=8.0)
    p.add_argument("--hbm-achievable", type=float, default=0.79,
                   help="achievable fraction of --hbm-tbps (default: TokenSpeed's marginal routed-MoE weight streaming "
                   "on MI355X, 0.1587 ms/GB = 6.3 TB/s)")
    p.add_argument("--fp4-tflops", type=float, default=10066.0, help="MXFP4 dense matrix")
    p.add_argument("--fp8-tflops", type=float, default=5033.0, help="FP8 dense matrix")
    p.add_argument("--bf16-tflops", type=float, default=2516.0, help="BF16 dense matrix")
    p.add_argument("--fp32-tflops", type=float, default=157.3, help="FP32 matrix")
    p.add_argument("--link-gbps", type=float, default=76.8, help="one Infinity Fabric link, one direction")
    p.add_argument("--hop-us", type=float, default=2.0, help="assumed GPU-to-GPU hop latency")
    p.add_argument("--ar-hops", type=int, default=2, help="hops per one-shot all-reduce (signal + pull)")
    p.add_argument("--ar-dtype-bytes", type=int, default=2)
    p.add_argument("--head-collectives", type=int, default=2)
    p.add_argument("--draft-head-collectives", type=int, default=6)
    p.add_argument("--min-kernel-us", type=float, default=1.5)
    p.add_argument("--persistent-launches-per-layer", type=int, default=2)
    p.add_argument("--ts-parts", help="kernel_components.py --parts-json of the same phase")
    p.add_argument("--ref-parts", action="append", default=[], metavar="NAME=PARTS_JSON",
                   help="a reference engine's kernel_components.py --parts-json of the same phase (repeatable): "
                   "--markdown adds a table of the floor, TokenSpeed and each reference per part")
    p.add_argument("--out-json")
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args(argv)
    cfg = json.load(open(os.path.join(args.checkpoint, "config.json")))
    res = compute(args, cfg, read_headers(args.checkpoint))
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(res, fh, indent=1)
            fh.write("\n")
    print(markdown(res) if args.markdown else json.dumps(res["total"], indent=1))
    if args.markdown and args.ref_parts:
        print()
        print(ref_table(res, [tuple(r.split("=", 1)) for r in args.ref_parts]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
