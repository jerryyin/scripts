#!/usr/bin/env python3
"""First-principles floor per part of a DeepSeek V4.1 decode step (verify round + DSpark draft), per GPU, CPU only.

decode_floor.py --checkpoint DIR --batch B --context L --tp N [--ep M] [--rows-per-seq 6] [--draft-rows 5]
                [--ts-parts PARTS_JSON] [--ref-parts NAME=PARTS_JSON ...] [--out-json FILE] [--markdown]
                [hardware and layout options]
decode_floor.py --checkpoint DIR --pass-spec PASSES_JSON [--compute-achievable F] [--link-achievable F]
                [--out-json FILE] [--markdown] [hardware options]
decode_floor.py --mhc-rows T[,T...] --mhc-hidden H [--markdown] [--out-json FILE] [hardware options]
decode_floor.py --mhc-scan N --mhc-hidden H
decode_floor.py --gemm NAME=N,K,DTYPE[,LAUNCHES[,ROWS_SCALE]] [--gemm ...] --gemm-rows M[,M...]
                [--gemm-measured LABEL=FILE ...] [--gemm-series [LABEL=]NAME ...] [--gemm-stat pooled|rep-median]
                [--gemm-delta A-B]
                [--gemm-delta-verdict] [--gemm-delta-rows NAME=LO-HI[+LO-HI...] ...] [--gemm-row-shares LO-HI=SHARE[,...]]
                [--per-ms F] [--mix-share S]
                [--gemm-best LABEL [--gemm-pick LO-HI[,LO-HI...]] [--gemm-pick-margin US]]
                [--compute-achievable F] [--out-json FILE] [--markdown] [hardware options]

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
min(candidates, that) on candidate layers, reading each sequence's index K rows once and writing and reading back
--index-score-bytes per scored (token, index row) pair (the FP32 logits the select reads; 0: a fused top-k); the
round writes its new tokens' SWA, compressed and index rows. With --attn-dp M,
--batch and --extend-tokens are one rank's and every rank is taken to run the same round.
--pass-spec JSON bounds a kind of pass at its served shapes (PASS_BOUND_RULE): every rank shape given (decode requests
and their mean context, prompt tokens, sequences, prefix, CED decoder rows; any compute() option by its PASS_SHAPE_KEYS
name) is computed as above, the rank's serial bound sums its part floors and its overlapped bound is max(sum bytes /
HBM, sum FLOP time, sum exchange time); the pass bound is its slowest rank's; --hbm-achievable, --compute-achievable and
--link-achievable give the achievable bound; a prompt-carrying pass also gets its fixed part (no prompt tokens) and
slope per 1k prompt tokens; with "measured_ms" the gap (ms, ratio) and with "trace" a kernel_components.py --trace
JSON's per-step parts of one step type beside the floors by GAP_GROUPS. --exchange-dedup counts a row once per other
rank holding any of its top-k experts (the least exchange); the EP exchange carries each MoE layer's own rows (the CED
decoder layers' narrowed rows in an extend round) and the draft's at the draft's top-k. --attn-dtype fp8 books the
attention MACs at the FP8 peak; --index-score-bytes 0 drops the materialized scores of decode and prompt rows (a
fused top-k). The indexer's scoring MACs are booked at the peak of the index cache's dtype (--index-dtype; auto:
fp4, the MXFP4 rate, when --index-row-bytes is an MXFP4 row of the index head dim, head_dim / 2 code bytes plus one
E8M0 scale a 32, as TokenSpeed's v41 cache's 68-byte rows of 128 dims; fp8 otherwise, e.g. the 132-byte FP8 rows).
--gemm bounds single GEMMs (GEMM_BOUND_RULE), no checkpoint needed: NAME is a projection [N, K] of DTYPE mxfp8
(E4M3 codes, one E8M0 scale per 32 x 32 weight block and per 32 activation elements, BF16 out, at --fp8-tflops) or
bf16f32 (BF16 x and weight, FP32 out, at --bf16-tflops), at each --gemm-rows M: bytes = weight + activation + output
once, FLOPs = 2 M N K, floor = max(bytes / --hbm-tbps, FLOPs / peak), achievable = max(bytes / (HBM x
--hbm-achievable), FLOPs / (peak x --compute-achievable)). --gemm-measured LABEL=FILE (repeatable) reads timings: a
TokenSpeed benchmark-suite result (tokenspeed_kernel.benchmark.ci: cases with definition.parameters M, N, K and
result.samples_us; the series is the case ID's tail after "-mxfp8" or the router's "-served", e.g. a
"-decode-cfg-n8192-k1280" alias or a "-t128x128s1" forced tile, empty for the served selection, less the "_N" a
suite's list parameters append to an expanded case's ID) or amd_kernels_bench.py dense-gemm / router output
(JSON, a list, or JSON lines; the series is the entry or part, empty for aiter and for the router's gemm part); several
files of one LABEL pool their samples per (N, K, M, series), each file one repetition. --gemm-series [LABEL=]NAME
(repeatable; without LABEL every label without its own) takes series NAME as the label's served (empty) series
(GEMM_SERIES_RULE): a suite whose served case ID has a tail, e.g. the grouped wo_a's
"wo_a-fp8-decode-g8-n1024-k4096-quant-buckets_N" (series "quant-buckets"), so --gemm-delta, --gemm-delta-verdict,
--gemm-row-shares and --gemm-best apply to it; --gemm-delta where no point has both labels' served series is
refused, naming the series found. Per point it gives each series'
p50 of the pooled samples with the spread of the per-file p50s (min..max), the multiple of the achievable bound, and
with --gemm-delta A-B (the two labels' empty series) the difference in us; LAUNCHES (per pass) times --per-ms makes
it a prediction: delta x LAUNCHES / 1000 = ms a pass, x --per-ms = ms per output token. --gemm-delta-verdict adds
each point's verdict of B against A, 'lower', 'higher' or 'overlap' by the disjoint per-file p50 ranges, and their
counts per GEMM at every row and at its --gemm-delta-rows (DELTA_VERDICT_RULE). --gemm-best LABEL picks, per
point, LABEL's fastest series (by pooled p50) against its served (empty) series: the gain in us and the verdict
'faster' when the best series' largest per-file p50 is below the served series' smallest, 'served' when the served
series is the fastest, else 'overlap' (a sweep's choice of forced configs, e.g. decode_config / large_tile_config).
--gemm-pick LO-HI[,LO-HI...] (with --gemm-best LABEL, no --gemm-delta) chooses per GEMM and row segment a selection
table's entry (GEMM_PICK_RULE): the forced series faster than the served one at every measured row of the segment
(disjoint per-file p50 ranges and at least --gemm-pick-margin us, default 0.5), the least summed p50 among them, else
the served selection; the pick's gain is each point's delta (0 where the served selection stays), so the sums and
--gemm-row-shares predict the table's change.
A prediction over a pass's row distribution (GEMM_WEIGHT_RULE): --gemm-stat rep-median takes each series' value as
the median over files of each file's median (range_compare.py's median of medians) instead of the pooled p50;
--gemm-delta-rows NAME=LO-HI[+LO-HI...] counts NAME's delta only at rows in those ranges (the rows a selection change
acts on; 0 elsewhere, the noise of an unchanged selection); a GEMM's ROWS_SCALE (a number or P/Q, e.g. 5/6 for a
draft running 5 rows a request against the target's 6) runs it at round(M x ROWS_SCALE) for each pass row M, its delta
interpolated linearly between the measured rows of its N x K (0 outside them); --gemm-row-shares LO-HI=SHARE,...
(the pass's share of launches per row bucket, e.g. from a trace) gives per GEMM the weighted delta = sum over buckets of
SHARE x the mean delta at the --gemm-rows in the bucket, x LAUNCHES / 1000 = ms a pass, x --per-ms = ms per output
token, and their sum; every bucket needs a delta of each GEMM, but for a GEMM of LAUNCHES 0 (no part of the pass, e.g.
a shape measured only at <= 512 rows): its ms a pass is 0, a bucket without rows has no mean ("-") and its weighted
delta is given only when every bucket has one. --mix-share S (with --per-ms; S the share of the time per output token spent in Mix passes, e.g.
0.5) adds the following-Mix prediction of a decode-only change (FOLLOWING_MIX_RULE): ms per output token / (1 - S),
the upper end when a shorter decode-only pass brings the next Mix pass sooner with fewer prompt tokens; --per-ms's
fixed-Mix figure stays the lower end.
Hardware defaults are AMD Instinct MI355X specification values (see README); every one is an option.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import statistics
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



def index_dtype(option: str, row_bytes: int, head_dim: int) -> str:
    """The dtype whose matrix peak prices the indexer's scoring MACs (--index-dtype): ``option`` unless "auto"; auto
    is "fp4" when an index row of ``row_bytes`` is MXFP4 codes of ``head_dim`` (head_dim / 2 code bytes plus one E8M0
    scale byte a 32: 68 for 128, TokenSpeed's v41 index cache, whose MXFP4 queries score it at the MXFP4 rate), else
    "fp8" (e.g. the 132-byte FP8 rows: 128 E4M3 codes and an FP32 scale)."""
    if option != "auto":
        return option
    return "fp4" if row_bytes == head_dim // 2 + head_dim // 32 else "fp8"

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
    adt = getattr(args, "attn_dtype", "bf16")  # the dtype of the attention MACs (--attn-dtype)
    add("attention", kv_b, kv_f, adt,
        f"KV: per layer B*{window}*{sr} B (SWA window) + rows*min({topk}, L/ratio)*{gr} B (selected compressed "
        f"rows); layers by ratio {n_ratio}; flops rows*{heads_local} heads*(window+sel)*2*2*{d_head}" + ext)
    ib = ifl = 0.0
    sb = getattr(args, "index_score_bytes", 8.0)  # a scoring row's logit write + read per scanned row (0: fused top-k)
    idt = index_dtype(getattr(args, "index_dtype", "auto"), args.index_row_bytes, idim)
    full = [l for l in sorted(idx_src) if l in kv_src and l < n_layers]
    cands = [l for l in sorted(idx_src) if l not in kv_src and l < n_layers]
    for l in full:
        n = L // ratios[l]
        ib += B * n * ir + drows_v * n * sb
        ifl += 2.0 * drows_v * ih * idim * n
        if N:
            q = q_ext[l]
            ib += S * (P + n_seq) / ratios[l] * ir + N * ir / ratios[l] + q * (P + n_seq / 2) / ratios[l] * sb
            ifl += 2.0 * q * ih * idim * (P + n_seq / 2) / ratios[l]
    for l in cands:
        n = min(cand, L // ratios[l])
        ib += B * n * ir + drows_v * n * sb
        ifl += 2.0 * drows_v * ih * idim * n
        if N:
            q = q_ext[l]
            en = min(cand, (P + n_seq / 2) / ratios[l])
            ib += S * min(q / S * en, (P + n_seq) / ratios[l]) * ir + q * en * sb
            ifl += 2.0 * q * ih * idim * en
    ext = ""
    if N:
        ext = (f"; extend: full-scan layers S*(P+N/S)/ratio*{ir} B read once + N*{ir}/ratio written + "
               f"N*(P+N/S/2)/ratio*{sb:g} B logits, flops 2*N*{ih}*{idim}*(P+N/S/2)/ratio; candidate layers "
               f"min({cand}, (P+N/S/2)/ratio) per token, logits likewise")
    add("indexer+topk", ib, ifl, idt,
        f"index K: full-scan layers {full}: B*(L/ratio)*{ir} B + rows*(L/ratio)*{sb:g} B scores; candidate layers "
        f"{cands}: B*{cand}*{ir} B + rows*{cand}*{sb:g} B; flops 2*rows*{ih}*{idim}*scanned at the {idt} peak"
        + ext)
    if n_draft:
        db = n_draft * B * (window + args.draft_rows) * sr
        dfl = n_draft * drows * heads_local * (window + args.draft_rows) * attn_dot
        add("DSpark draft", db, dfl, adt,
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

        def copies(n_exp, k):
            """Off-rank copies of one row's routes: k x (ep-1)/ep, or with --exchange-dedup the expected distinct
            other ranks its top-k experts sit on (each rank holding n_exp/ep of them; a row is sent once to a rank
            and its outputs there are summed before they return): (ep-1) x (1 - C(n_exp - n_exp/ep, k) / C(n_exp, k))."""
            if not getattr(args, "exchange_dedup", False):
                return k * (ep - 1) / ep
            per = n_exp / ep
            none = math.prod((n_exp - per - i) / (n_exp - i) for i in range(int(k)))
            return (ep - 1) * (1.0 - none)

        # each MoE layer's rows (an extend round's CED decoder layers: the narrowed rows), the draft's per stage
        for part, lrows, dtb, n_exp, k in (
                ("expert dispatch", rows_ffn, args.dispatch_dtype_bytes, E, K),
                ("expert combine", rows_ffn, args.combine_dtype_bytes, E, K),
                ("DSpark draft", [drows] * n_draft, args.dispatch_dtype_bytes, ED, KD),
                ("DSpark draft", [drows] * n_draft, args.combine_dtype_bytes, ED, KD)):
            nl = len(lrows)
            if not nl:
                continue
            c = copies(n_exp, k)
            ms = 0.0
            for nrows in lrows:
                sent = nrows * c * H * dtb      # off-rank copies of the layer's rows
                per_link = sent / (ep - 1)      # spread over the ep-1 peer links in parallel
                ms += per_link / link * 1e3 + lat
                acc[part]["comm_bytes"] += sent
            acc[part]["comm_count"] += nl
            comm_ms[part] = comm_ms.get(part, 0.0) + ms
            sizes = "/".join(f"{x:g}" for x in sorted(set(lrows)))
            acc[part]["terms"].append(
                f"{nl} layers x rows {sizes} x {c:.3f} off-rank copies ("
                f"{'distinct other ranks of' if getattr(args, 'exchange_dedup', False) else f'{ep - 1}/{ep} of'} "
                f"top-{k} of {n_exp}) x {H} x {dtb} B over {ep - 1} links of {args.link_gbps} GB/s + "
                f"{args.ar_hops} hops x {args.hop_us} us each = {ms:.3f} ms")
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


# ---- a bound per kind of pass at the served shapes (--pass-spec)
PASS_BOUND_RULE = (
    "a kind of pass is bounded at its served shapes, rank by rank: each rank's floor per part is compute() at that "
    "rank's shape (its decode requests and their mean context, its prompt tokens, sequences, prefix and CED decoder "
    "rows), max(bytes / HBM, FLOPs / dtype peak, exchange bytes / link + hop latency); the rank's serial bound sums the "
    "parts (no part overlaps another), its overlapped bound is max(sum of bytes / HBM, sum of FLOP time, sum of "
    "exchange time) (every part overlapping every other: the least any schedule can take); the pass is as long as its "
    "slowest rank (attention-DP ranks meet in every MoE exchange), so the pass bound is the maximum over the given ranks "
    "(a rank shape built from means is a bound of the mean pass, from per-round maxima an envelope of the slowest rank); "
    "'achievable' divides bytes by --hbm-achievable, FLOPs by --compute-achievable and exchange bytes by "
    "--link-achievable; a pass with prompt tokens also gets its fixed part (the same rank with no prompt tokens: weights "
    "read once, the decode rows riding) and its slope (bound minus fixed, per 1k prompt tokens)")

# the gap table's groups: a measured part (kernel_components.py --trace parts) and a floor part fall in one group
GAP_GROUPS = {
    "attention": "attention (+ KV writes)", "KV cache writes": "attention (+ KV writes)",
    "indexer+topk": "indexer+topk",
    "routed experts": "MoE: experts + exchange (+ peer wait)", "expert dispatch": "MoE: experts + exchange (+ peer wait)",
    "expert combine": "MoE: experts + exchange (+ peer wait)",
    "MoE fused (dispatch+experts+combine)": "MoE: experts + exchange (+ peer wait)",
    "peer wait (in collectives)": "MoE: experts + exchange (+ peer wait)",
    "all-reduce/communication": "MoE: experts + exchange (+ peer wait)",
    "router": "router", "shared expert": "shared expert", "dense projections": "dense projections",
    "norms+elementwise": "norms+elementwise", "sampling+verification": "sampling+verification",
    "DSpark draft": "DSpark draft", "glue": "glue (+ idle)", "(idle)": "glue (+ idle)",
}
PASS_SHAPE_KEYS = ("batch", "context", "extend_tokens", "extend_seqs", "prefix", "extend_decoder_rows",
                   "rows_per_seq", "draft_rows", "distinct_experts", "dispatch_dtype_bytes", "combine_dtype_bytes",
                   "attn_dtype", "index_score_bytes", "index_dtype", "exchange_dedup", "ep", "tp", "attn_dp")


def rank_bounds(res: dict, args) -> dict:
    """Serial and overlapped bounds of one compute() result, at the peak and at the achievable fractions."""
    ca = getattr(args, "compute_achievable", 1.0)
    la = getattr(args, "link_achievable", 1.0)
    ser = ser_a = bw = cp = cm = 0.0
    parts = {}
    for r in res["parts"]:
        a = max(r["floor_bw_ms"] / args.hbm_achievable, r["floor_compute_ms"] / ca, r["floor_comm_ms"] / la)
        parts[r["part"]] = {"bytes": r["bytes"], "flops": r["flops"], "flops_by_dtype": r["flops_by_dtype"],
                            "comm_bytes": r["comm_bytes"], "bw_ms": r["floor_bw_ms"],
                            "compute_ms": r["floor_compute_ms"], "comm_ms": r["floor_comm_ms"],
                            "floor_ms": r["floor_ms"], "achievable_ms": a}
        ser += r["floor_ms"]
        ser_a += a
        bw += r["floor_bw_ms"]
        cp += r["floor_compute_ms"]
        cm += r["floor_comm_ms"]
    return {"parts": parts, "serial_ms": ser, "serial_achievable_ms": ser_a,
            "overlapped_ms": max(bw, cp, cm),
            "overlapped_achievable_ms": max(bw / args.hbm_achievable, cp / ca, cm / la),
            "bw_ms": bw, "compute_ms": cp, "comm_ms": cm,
            "bytes": res["total"]["bytes"], "flops": res["total"]["flops"], "comm_bytes": res["total"]["comm_bytes"],
            "phase": res["phase"]}


def trace_parts(path: str, step_type: str) -> dict:
    """Per-step part ms of one step type of a kernel_components.py --trace JSON (aggregate.by_type): GPU ms summed
    over the ranks / rank-steps; plus the step wall, busy and the concurrent kernels' overlap (kernel - busy)."""
    bt = json.load(open(path))["aggregate"]["by_type"][step_type]
    n = bt["steps"]
    out = {"steps": n, "wall_ms": bt["wall_ms"] / n, "busy_ms": bt["busy_ms"] / n,
           "overlap_ms": (bt["kernel_ms"] - bt["busy_ms"]) / n,
           "parts": {k: v / n for k, v in bt["parts"].items()}}
    if bt.get("idle_ms") is not None:
        out["parts"]["(idle)"] = bt["idle_ms"] / n
    return out


def pass_bound(args, cfg: dict, tensors: dict, spec: dict, base_dir: str = ".") -> dict:
    """One kind of pass (PASS_BOUND_RULE). spec: {"name", "measured_ms", "measured_source", "common": {shape keys},
    "ranks": {label: {shape keys}}, optional "trace": {"json": PATH, "step_type": TYPE, "rank": LABEL} (the measured
    parts, set beside rank LABEL's floors: default the critical rank)}."""
    import copy
    ranks = {}
    for label, shape in spec["ranks"].items():
        a = copy.copy(args)
        for k, v in {**spec.get("common", {}), **shape}.items():
            if k not in PASS_SHAPE_KEYS:
                raise ValueError(f"pass {spec.get('name')}: unknown shape key {k!r} (one of {PASS_SHAPE_KEYS})")
            setattr(a, k, v)
        if a.extend_tokens and a.prefix is None:
            a.prefix = a.context
        rb = rank_bounds(compute(a, cfg, tensors), a)
        if a.extend_tokens:
            a0 = copy.copy(a)
            a0.extend_tokens = 0
            fb = rank_bounds(compute(a0, cfg, tensors), a0)
            rb["fixed"] = {k: fb[k] for k in ("serial_ms", "serial_achievable_ms", "overlapped_ms",
                                              "overlapped_achievable_ms")}
            rb["slope_per_1k"] = {k: (rb[k] - fb[k]) / a.extend_tokens * 1e3 for k in rb["fixed"]}
            rb["fixed_parts"] = {p: v["floor_ms"] for p, v in fb["parts"].items()}
        ranks[label] = rb
    crit = max(ranks, key=lambda k: ranks[k]["serial_ms"])
    out = {"name": spec.get("name"), "rule": PASS_BOUND_RULE, "ranks": ranks, "critical_rank": crit,
           "bound": {k: ranks[crit][k] for k in ("serial_ms", "serial_achievable_ms", "overlapped_ms",
                                                   "overlapped_achievable_ms")},
           "hardware": {k: getattr(args, k) for k in ("hbm_tbps", "hbm_achievable", "fp4_tflops", "fp8_tflops",
                                                      "bf16_tflops", "fp32_tflops", "link_gbps", "hop_us", "ar_hops")},
           "achievable": {"hbm": args.hbm_achievable, "compute": getattr(args, "compute_achievable", 1.0),
                          "link": getattr(args, "link_achievable", 1.0)}}
    m = spec.get("measured_ms")
    if m is not None:
        out["measured_ms"] = m
        out["measured_source"] = spec.get("measured_source")
        out["gap"] = {k: {"ms": m - v, "ratio": m / v if v else None} for k, v in out["bound"].items()}
    tr = spec.get("trace")
    if tr:
        tp = trace_parts(tr["json"] if os.path.isabs(tr["json"]) else os.path.join(base_dir, tr["json"]),
                         tr["step_type"])
        tr_rank = tr.get("rank", crit)  # the rank shape the trace's per-step parts (a mean over ranks) stand for
        groups: dict[str, dict] = {}
        for p, v in ranks[tr_rank]["parts"].items():
            g = groups.setdefault(GAP_GROUPS.get(p, p), {"floor_ms": 0.0, "achievable_ms": 0.0, "measured_ms": 0.0})
            g["floor_ms"] += v["floor_ms"]
            g["achievable_ms"] += v["achievable_ms"]
        for p, v in tp["parts"].items():
            g = groups.setdefault(GAP_GROUPS.get(p, p), {"floor_ms": 0.0, "achievable_ms": 0.0, "measured_ms": 0.0})
            g["measured_ms"] += v
        for g in groups.values():
            g["gap_ms"] = g["measured_ms"] - g["floor_ms"]
        out["trace"] = {"source": tr, "rank": tr_rank, "steps": tp["steps"], "wall_ms": tp["wall_ms"], "busy_ms": tp["busy_ms"],
                        "overlap_ms": tp["overlap_ms"], "groups": groups,
                        "measured_sum_ms": sum(g["measured_ms"] for g in groups.values()),
                        "floor_sum_ms": sum(g["floor_ms"] for g in groups.values())}
    return out


def pass_markdown(res: dict) -> str:
    """Per kind of pass: the rank table, the critical rank's parts (bytes, FLOPs, exchange, times), the gap and, with a
    trace, the measured parts against the floor by group."""
    f = lambda v, d=3: "" if v is None else f"{v:.{d}f}"
    L = [f"### {res['name']}", "",
         "| rank | decode req | context | prompt tok | seqs | prefix | rows | serial ms | serial achv ms | "
         "overlapped ms | overlapped achv ms | fixed serial ms | slope ms/1k prompt |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["ranks"].items():
        ph = r["phase"]
        prefix = "" if ph["prefix"] is None else f"{ph['prefix']:g}"
        L.append(f"| {k}{' (critical)' if k == res['critical_rank'] else ''} | {ph['batch']:g} | {ph['context']:g} | "
                 f"{ph['extend_tokens']:g} | {ph['extend_seqs']:g} | {prefix} | "
                 f"{ph['rows']:g} | {f(r['serial_ms'])} | {f(r['serial_achievable_ms'])} | {f(r['overlapped_ms'])} | "
                 f"{f(r['overlapped_achievable_ms'])} | {f(r.get('fixed', {}).get('serial_ms'))} | "
                 f"{f(r.get('slope_per_1k', {}).get('serial_ms'))} |")
    c = res["ranks"][res["critical_rank"]]
    L += ["", f"critical rank `{res['critical_rank']}`, per part:", "",
          "| part | bytes MB | GFLOP (dtype) | exchange MB | bw ms | compute ms | exchange ms | floor ms | achievable ms |"
          + (" fixed ms |" if "fixed_parts" in c else ""),
          "|---|---|---|---|---|---|---|---|---|" + ("---|" if "fixed_parts" in c else "")]
    for p, v in c["parts"].items():
        fl = ", ".join(f"{k} {x / 1e9:.1f}" for k, x in v["flops_by_dtype"].items())
        L.append(f"| {p} | {v['bytes'] / 1e6:.1f} | {v['flops'] / 1e9:.1f}{f' ({fl})' if fl else ''} | "
                 f"{v['comm_bytes'] / 1e6:.2f} | {f(v['bw_ms'])} | {f(v['compute_ms'])} | {f(v['comm_ms'])} | "
                 f"{f(v['floor_ms'])} | {f(v['achievable_ms'])} |"
                 + (f" {f(c['fixed_parts'][p])} |" if "fixed_parts" in c else ""))
    L.append(f"| **pass** | {c['bytes'] / 1e6:.1f} | {c['flops'] / 1e9:.1f} | {c['comm_bytes'] / 1e6:.2f} | "
             f"{f(c['bw_ms'])} | {f(c['compute_ms'])} | {f(c['comm_ms'])} | {f(c['serial_ms'])} | "
             f"{f(c['serial_achievable_ms'])} |" + (f" {f(c['fixed']['serial_ms'])} |" if "fixed" in c else ""))
    if "gap" in res:
        L += ["", f"measured {res['measured_ms']:.2f} ms ({res.get('measured_source') or ''})", "",
              "| bound | ms | gap ms | measured / bound |", "|---|---|---|---|"]
        for k, v in res["bound"].items():
            L.append(f"| {k} | {f(v)} | {f(res['gap'][k]['ms'], 2)} | {f(res['gap'][k]['ratio'], 2)} |")
    if "trace" in res:
        t = res["trace"]
        L += ["", f"measured parts per {t['source']['step_type']} rank-step against rank `{t['rank']}`'s floors "
              f"({t['steps']} rank-steps; wall "
              f"{t['wall_ms']:.2f} ms, busy {t['busy_ms']:.2f}, concurrent kernels' overlap {t['overlap_ms']:.2f}):", "",
              "| group | floor ms | achievable ms | measured GPU ms | measured - floor |", "|---|---|---|---|---|"]
        for g, v in sorted(t["groups"].items(), key=lambda kv: -kv[1]["gap_ms"]):
            L.append(f"| {g} | {f(v['floor_ms'])} | {f(v['achievable_ms'])} | {f(v['measured_ms'])} | "
                     f"{f(v['gap_ms'])} |")
        L.append(f"| **sum** (parts overlap: sum - wall = {t['measured_sum_ms'] - t['wall_ms']:.2f}) | "
                 f"{f(t['floor_sum_ms'])} | | {f(t['measured_sum_ms'])} | {f(t['measured_sum_ms'] - t['floor_sum_ms'])} |")
    return "\n".join(L)


GEMM_BOUND_RULE = ("one GEMM's floor: max(weight + activation + output bytes once / HBM, 2 M N K / dtype peak); "
                   "mxfp8: 1-byte codes, a 1-byte E8M0 scale per 32 x 32 weight block and per 32 activation "
                   "elements, BF16 out, FP8 peak; bf16f32: 2-byte x and weight, FP32 out, BF16 peak; achievable "
                   "divides HBM by --hbm-achievable and the peak by --compute-achievable")
GEMM_DTYPES = ("mxfp8", "bf16f32")
GEMM_SERIES_RULE = ("--gemm-series [LABEL=]NAME: in each timing file of LABEL (every label without its own NAME when "
                    "LABEL is omitted) series NAME is the served series, its other series kept; refused when a file "
                    "has no series NAME or has NAME and a served series at one point, or LABEL is no --gemm-measured "
                    "label; with --gemm-series-replace a file's own served series gives way to NAME where both "
                    "exist (a sweep's forced tile compared across labels as their served series)")


GEMM_PICK_RULE = ("per GEMM and --gemm-pick segment: a forced series of the --gemm-best label qualifies when at "
                  "every measured row of the segment its largest per-file p50 is below the served series' smallest "
                  "(disjoint repetitions) and its p50 is at least --gemm-pick-margin us below the served p50; the "
                  "qualifying series with the least summed p50 over the segment's rows is the pick, else the served "
                  "selection stays; the pick's delta (served - pick p50) is counted at the segment's rows, 0 "
                  "elsewhere")


GEMM_WEIGHT_RULE = ("per GEMM: weighted delta = sum over row buckets of SHARE x the mean delta (A - B) at the "
                    "pass rows in the bucket (a ROWS_SCALE GEMM's delta at round(M x ROWS_SCALE), interpolated over "
                    "its N x K's measured rows, 0 outside them; 0 at rows outside its --gemm-delta-rows); ms a pass "
                    "= weighted delta x LAUNCHES / 1000; ms per output token = ms a pass x --per-ms")
FOLLOWING_MIX_RULE = ("following-Mix ms per output token = fixed-Mix ms per output token (ms a pass x --per-ms) / "
                      "(1 - --mix-share): a decode-only change shortens the cycle, so the next Mix pass comes sooner "
                      "with fewer prompt tokens and is shorter too (upper end; the closed loop takes some back)")


def _fraction(text: str) -> float:
    num, _, den = text.partition("/")
    return float(num) / float(den) if den else float(num)


def parse_gemm(text: str) -> dict:
    """--gemm NAME=N,K,DTYPE[,LAUNCHES[,ROWS_SCALE]]."""
    name, _, rest = text.partition("=")
    parts = rest.split(",")
    if not name or len(parts) not in (3, 4, 5) or parts[2] not in GEMM_DTYPES:
        raise ValueError(f"--gemm {text!r}: NAME=N,K,DTYPE[,LAUNCHES[,ROWS_SCALE]] with DTYPE in {GEMM_DTYPES}")
    n, k = int(parts[0]), int(parts[1])
    launches = float(parts[3]) if len(parts) >= 4 else None
    scale = _fraction(parts[4]) if len(parts) == 5 else 1.0
    if n < 1 or k < 1 or (launches is not None and launches < 0) or not scale > 0:
        raise ValueError(f"--gemm {text!r}: N, K positive, LAUNCHES >= 0, ROWS_SCALE > 0")
    return {"name": name, "n": n, "k": k, "dtype": parts[2], "launches": launches, "rows_scale": scale}


def _row_ranges(text: str, what: str) -> list:
    """LO-HI[+LO-HI...] (inclusive)."""
    out = []
    for part in text.split("+"):
        lo, sep, hi = part.partition("-")
        if not sep or not lo.strip().isdigit() or not hi.strip().isdigit() or int(lo) > int(hi):
            raise ValueError(f"{what} {text!r}: LO-HI[+LO-HI...], LO <= HI")
        out.append((int(lo), int(hi)))
    return out


def parse_row_shares(text: str) -> list:
    """--gemm-row-shares LO-HI=SHARE[,LO-HI=SHARE...]: [((lo, hi), share)]."""
    out = []
    for part in text.split(","):
        rng, sep, share = part.partition("=")
        if not sep:
            raise ValueError(f"--gemm-row-shares {text!r}: LO-HI=SHARE[,LO-HI=SHARE...]")
        (lo_hi,) = _row_ranges(rng, "--gemm-row-shares")
        out.append((lo_hi, _fraction(share)))
    return out


def _interp(pairs: list, m: float) -> float:
    """Linear interpolation of sorted (row, value) pairs at m; 0 outside them (GEMM_WEIGHT_RULE)."""
    if not pairs or m < pairs[0][0] or m > pairs[-1][0]:
        return 0.0
    rows = [r for r, _ in pairs]
    i = bisect.bisect_left(rows, m)
    if rows[i] == m:
        return pairs[i][1]
    (lo, a), (hi, b) = pairs[i - 1], pairs[i]
    return a + (b - a) * (m - lo) / (hi - lo)


def gemm_bound(n: int, k: int, m: int, dtype: str, args) -> dict:
    """GEMM_BOUND_RULE for one [M, K] x [N, K]^T GEMM, in us."""
    if dtype == "mxfp8":
        w = n * k + math.ceil(n / 32) * math.ceil(k / 32)
        a = m * k + m * math.ceil(k / 32)
        o, peak = 2 * m * n, args.fp8_tflops
    else:
        w, a, o, peak = 2 * n * k, 2 * m * k, 4 * m * n, args.bf16_tflops
    flops = 2 * m * n * k
    bw = (w + a + o) / (args.hbm_tbps * 1e12) * 1e6
    cp = flops / (peak * 1e12) * 1e6
    ca = getattr(args, "compute_achievable", 1.0)
    return {"weight_bytes": w, "activation_bytes": a, "out_bytes": o, "bytes": w + a + o, "flops": flops,
            "bw_us": bw, "compute_us": cp, "floor_us": max(bw, cp),
            "achievable_us": max(bw / args.hbm_achievable, cp / ca),
            "bound_by": "bytes" if bw / args.hbm_achievable >= cp / ca else "compute"}


def _json_rows(path: str) -> list:
    text = open(path).read()
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return doc if isinstance(doc, list) else [doc]


def gemm_measured_points(path: str) -> dict:
    """{(N, K, M, series): samples_us} of one timing file (see --gemm-measured)."""
    out = {}
    for row in _json_rows(path):
        if "cases" in row:  # a TokenSpeed benchmark-suite result
            for case in row["cases"]:
                p = case["definition"]["parameters"]
                res = case.get("result") or {}
                if not res.get("samples_us"):
                    continue
                cid = case["id"]
                tail = cid.split("-mxfp8", 1)[1] if "-mxfp8" in cid else cid.split("-served", 1)[1] \
                    if "-served" in cid else cid.rsplit("-k" + str(p["K"]), 1)[-1]
                tail = re.sub(r"_\d+$", "", tail)  # an expanded sweep case's index
                out[(p["N"], p["K"], p["M"], tail.lstrip("-"))] = list(res["samples_us"])
        elif row.get("subcommand") == "dense-gemm":
            series = "" if row["entry"] == "aiter" else row["entry"]
            out[(row["n"], row["k"], row["rows"], series)] = list(row["samples_us"])
        elif row.get("subcommand") == "router":
            series = "" if row["part"] == "gemm" else row["part"]
            out[(row["layout"]["n"], row["layout"]["k"], row["rows"], series)] = list(row["samples_us"])
    return out


def parse_gemm_series(specs: list, labels: set) -> dict:
    """--gemm-series [LABEL=]NAME ...: {LABEL: NAME}, "" the default for labels without their own (GEMM_SERIES_RULE)."""
    out = {}
    for spec in specs:
        label, sep, name = spec.rpartition("=")
        if not name or (sep and not label):
            raise ValueError(f"--gemm-series {spec!r}: [LABEL=]NAME with a non-empty NAME")
        if sep and label not in labels:
            raise ValueError(f"--gemm-series {spec!r}: {label!r} is no --gemm-measured label")
        if label in out:
            raise ValueError(f"--gemm-series {spec!r}: {'LABEL ' + label if label else 'the default'} given twice")
        out[label] = name
    return out


def served_series(points: dict, name: str, path: str, replace: bool = False) -> dict:
    """One timing file's points (gemm_measured_points) with series NAME as the served one (GEMM_SERIES_RULE;
    replace: the file's own served series dropped where NAME exists)."""
    if not any(s == name for (_, _, _, s) in points):
        have = sorted({s for (_, _, _, s) in points})
        raise ValueError(f"--gemm-series {name}: {path} has no series {name!r} (its series: {have})")
    out = {}
    for (n, k, m, s), samples in points.items():
        if s == "" and (n, k, m, name) in points:
            if replace:
                continue
            raise ValueError(f"--gemm-series {name}: {path} has a served series beside {name!r} at N={n} K={k} M={m}")
        out[(n, k, m, "" if s == name else s)] = samples
    return out


def _p50(values: list) -> float:
    srt = sorted(values)
    return srt[len(srt) // 2]


def _series_value(reps: list, stat: str) -> float:
    """A series' value from its files' samples: the pooled p50, or (rep-median) the median of per-file medians."""
    if stat == "rep-median":
        return statistics.median(statistics.median(r) for r in reps)
    return _p50([x for r in reps for x in r])


def gemm_table(args) -> dict:
    """--gemm: bounds per projection and row count, the measured series beside them, and the delta's prediction."""
    gemms = [parse_gemm(t) for t in args.gemm]
    rows = [int(x) for x in str(args.gemm_rows).split(",") if x.strip()]
    measured = {}  # label -> {(n, k, m, series): [per-file samples]}
    series_of = parse_gemm_series(getattr(args, "gemm_series", None) or [],
                                  {spec.partition("=")[0] for spec in args.gemm_measured})
    for spec in args.gemm_measured:
        label, _, path = spec.partition("=")
        pts = gemm_measured_points(path)
        name = series_of.get(label, series_of.get(""))
        if name:
            pts = served_series(pts, name, path, bool(getattr(args, "gemm_series_replace", False)))
        for key, samples in pts.items():
            measured.setdefault(label, {}).setdefault(key, []).append(samples)
    delta = args.gemm_delta.split("-", 1) if args.gemm_delta else None
    stat = getattr(args, "gemm_stat", None) or "pooled"
    delta_rows = {}
    for spec in getattr(args, "gemm_delta_rows", None) or []:
        name, sep, rng = spec.partition("=")
        if not sep or name not in {g["name"] for g in gemms}:
            raise ValueError(f"--gemm-delta-rows {spec!r}: NAME=LO-HI[+LO-HI...] with NAME a --gemm")
        delta_rows.setdefault(name, []).extend(_row_ranges(rng, "--gemm-delta-rows"))
    shares = parse_row_shares(args.gemm_row_shares) if getattr(args, "gemm_row_shares", None) else None
    segments = _row_ranges(args.gemm_pick.replace(",", "+"), "--gemm-pick") if getattr(args, "gemm_pick", None) \
        else None
    if segments and (delta or not args.gemm_best):
        raise ValueError("--gemm-pick needs --gemm-best and excludes --gemm-delta")
    if segments and any(g["rows_scale"] != 1.0 for g in gemms):
        raise ValueError("--gemm-pick takes no ROWS_SCALE GEMM")
    if shares and not (delta or segments):
        raise ValueError("--gemm-row-shares needs --gemm-delta or --gemm-pick")
    verdict = getattr(args, "gemm_delta_verdict", False)
    if verdict and not delta:
        raise ValueError("--gemm-delta-verdict needs --gemm-delta")

    def series_at(n: int, k: int, m: int, achievable_us: float) -> dict:
        out = {}
        for label, table in measured.items():
            for (tn, tk, mm, series), reps in sorted(table.items()):
                if (tn, tk, mm) != (n, k, m):
                    continue
                per = [_p50(r) for r in reps]
                value = _series_value(reps, stat)
                out[label + (":" + series if series else "")] = {
                    "p50_us": value, "rep_p50_min_us": min(per), "rep_p50_max_us": max(per),
                    "reps": len(reps), "samples": sum(len(r) for r in reps), "x_achievable": value / achievable_us}
        return out

    def counted(name: str, m: int) -> bool:
        return name not in delta_rows or any(lo <= m <= hi for lo, hi in delta_rows[name])

    points = []
    for g in gemms:
        scaled = g["rows_scale"] != 1.0
        pairs = []  # (measured row, counted delta) of this N x K, for a ROWS_SCALE GEMM's interpolation
        if delta and scaled:
            for m in rows:
                ser = series_at(g["n"], g["k"], m, 1.0)
                if all(d in ser for d in delta):
                    pairs.append((m, ser[delta[0]]["p50_us"] - ser[delta[1]]["p50_us"] if counted(g["name"], m)
                                  else 0.0))
        for m in rows:
            gm = round(m * g["rows_scale"]) if scaled else m
            b = gemm_bound(g["n"], g["k"], gm, g["dtype"], args)
            pt = {"name": g["name"], "n": g["n"], "k": g["k"], "m": m, "dtype": g["dtype"], **b,
                  "series": series_at(g["n"], g["k"], gm, b["achievable_us"])}
            if scaled:
                pt["gemm_m"] = gm
            if args.gemm_best and args.gemm_best in pt["series"]:
                pt["best"] = gemm_best(pt["series"], args.gemm_best)
            d_us = None
            if delta and scaled:
                d_us = _interp(pairs, gm)
            elif delta and all(d in pt["series"] for d in delta):
                d_us = pt["series"][delta[0]]["p50_us"] - pt["series"][delta[1]]["p50_us"]
                if verdict:
                    pt["delta_verdict"] = delta_verdict(pt["series"][delta[0]], pt["series"][delta[1]])
                if not counted(g["name"], m):
                    d_us, pt["delta_outside_rows"] = 0.0, True
            if d_us is not None:
                pt["delta_us"] = d_us
                if g["launches"] is not None:
                    pt["launches"] = g["launches"]
                    pt["delta_ms_per_pass"] = d_us * g["launches"] / 1000.0
                    if args.per_ms is not None:
                        pt["delta_ms_per_token"] = pt["delta_ms_per_pass"] * args.per_ms
            points.append(pt)
    if delta and measured and not any("delta_us" in p for p in points):
        found = sorted({s for p in points for s in p["series"]})
        raise ValueError(f"--gemm-delta {args.gemm_delta}: no point has both labels' served series (found: {found}); "
                         "a suite whose served case ID keeps a tail needs --gemm-series NAME")
    picks = gemm_pick(gemms, points, args.gemm_best, segments, args.gemm_pick_margin, args.per_ms) \
        if segments else None
    sums = {}
    for m in rows:
        sel = [p for p in points if p["m"] == m and "delta_ms_per_pass" in p]
        if sel:
            sums[m] = {"delta_ms_per_pass": sum(p["delta_ms_per_pass"] for p in sel),
                       "names": [p["name"] for p in sel]}
            if args.per_ms is not None:
                sums[m]["delta_ms_per_token"] = sums[m]["delta_ms_per_pass"] * args.per_ms
    res = {"rule": GEMM_BOUND_RULE, "hardware": {k: getattr(args, k) for k in (
        "hbm_tbps", "hbm_achievable", "fp8_tflops", "bf16_tflops", "compute_achievable")},
        "delta": args.gemm_delta, "per_ms": args.per_ms, "best": args.gemm_best, "stat": stat,
        "points": points, "sums": sums}
    if picks is not None:
        res["picks"] = picks
    if verdict:
        res["verdicts"] = gemm_delta_verdicts(gemms, points)
    if shares:
        res["weighted"] = gemm_weighted(gemms, points, shares, args.per_ms, delta_rows,
                                        getattr(args, "mix_share", None))
    return res


def gemm_pick(gemms: list, points: list, label: str, segments: list, margin: float, per_ms) -> dict:
    """--gemm-pick: GEMM_PICK_RULE per GEMM and segment; sets each point's delta to its segment pick's gain."""
    out = {"rule": GEMM_PICK_RULE, "label": label, "margin_us": margin, "gemms": {}}
    for g in gemms:
        segs = []
        for lo, hi in segments:
            pts = [p for p in points if p["name"] == g["name"] and lo <= p["m"] <= hi and label in p["series"]]
            if not pts:
                continue
            names = set.intersection(*({s for s in p["series"] if s.startswith(label + ":")} for p in pts))
            qualified = {}
            for name in sorted(names):
                ok = all(disjoint_faster(p["series"][name], p["series"][label])
                         and p["series"][label]["p50_us"] - p["series"][name]["p50_us"] >= margin for p in pts)
                if ok:
                    qualified[name] = sum(p["series"][name]["p50_us"] for p in pts)
            pick = min(qualified, key=lambda s: (qualified[s], s)) if qualified else None
            gains = [p["series"][label]["p50_us"] - p["series"][pick]["p50_us"] for p in pts] if pick else []
            segs.append({"lo": lo, "hi": hi, "rows": [p["m"] for p in pts], "pick": pick,
                         "served_sum_us": sum(p["series"][label]["p50_us"] for p in pts),
                         "pick_sum_us": qualified.get(pick), "min_gain_us": min(gains) if gains else None,
                         "max_gain_us": max(gains) if gains else None, "qualified": sorted(qualified)})
            for p in pts:
                d_us = p["series"][label]["p50_us"] - p["series"][pick]["p50_us"] if pick else 0.0
                p["delta_us"], p["pick"] = d_us, pick
                if g["launches"] is not None:
                    p["launches"] = g["launches"]
                    p["delta_ms_per_pass"] = d_us * g["launches"] / 1000.0
                    if per_ms is not None:
                        p["delta_ms_per_token"] = p["delta_ms_per_pass"] * per_ms
        out["gemms"][g["name"]] = segs
    return out


def gemm_pick_markdown(picks: dict) -> list:
    L = ["", f"Picks of {picks['label']} ({picks['rule']}; margin {picks['margin_us']:g} us):", "",
         "| GEMM | rows | measured rows | pick | served sum us | pick sum us | gain us min..max | qualified |",
         "|---|---|---|---|---|---|---|---|"]
    for name, segs in picks["gemms"].items():
        for s in segs:
            gain = "-" if s["pick"] is None else f"{s['min_gain_us']:.1f}..{s['max_gain_us']:.1f}"
            pick_sum = "-" if s["pick_sum_us"] is None else f"{s['pick_sum_us']:.1f}"
            qualified = ", ".join(x.split(":", 1)[1] for x in s["qualified"]) or "-"
            L.append(f"| {name} | {s['lo']}-{s['hi']} | {len(s['rows'])} | {s['pick'] or 'served'} | "
                     f"{s['served_sum_us']:.1f} | {pick_sum} | {gain} | {qualified} |")
    return L


def gemm_weighted(gemms: list, points: list, shares: list, per_ms, delta_rows: dict, mix_share=None) -> dict:
    """--gemm-row-shares: GEMM_WEIGHT_RULE per GEMM with LAUNCHES and a delta, and the sum; with --mix-share the
    following-Mix ms per output token beside the fixed-Mix one (FOLLOWING_MIX_RULE)."""
    out = {"rule": GEMM_WEIGHT_RULE, "shares": [[lo, hi, s] for (lo, hi), s in shares], "gemms": {},
           "ms_per_pass": 0.0}
    follow = None if mix_share is None or per_ms is None else 1.0 / (1.0 - mix_share)
    if follow is not None:
        out.update(mix_share=mix_share, following_mix_factor=follow, following_mix_rule=FOLLOWING_MIX_RULE)
    for g in gemms:
        pts = [p for p in points if p["name"] == g["name"] and "delta_us" in p]
        if g["launches"] is None or not pts:
            continue
        means, weighted = [], 0.0
        for (lo, hi), share in shares:
            sel = [p["delta_us"] for p in pts if lo <= p["m"] <= hi]
            if not sel and g["launches"] == 0:  # no part of the pass: a bucket without rows is no refusal
                means.append(None)
                continue
            if not sel:
                raise ValueError(f"--gemm-row-shares: {g['name']} has no delta at rows {lo}-{hi}")
            means.append(statistics.mean(sel))
            weighted += share * means[-1]
        if None in means:
            weighted = None
        rec = {"bucket_mean_delta_us": means, "weighted_delta_us": weighted, "launches": g["launches"],
               "rows_scale": g["rows_scale"], "delta_rows": delta_rows.get(g["name"]),
               "ms_per_pass": 0.0 if weighted is None else weighted * g["launches"] / 1000.0}
        if per_ms is not None:
            rec["ms_per_token"] = rec["ms_per_pass"] * per_ms
        if follow is not None:
            rec["ms_per_token_following_mix"] = rec["ms_per_token"] * follow
        out["gemms"][g["name"]] = rec
        out["ms_per_pass"] += rec["ms_per_pass"]
    if per_ms is not None:
        out["ms_per_token"] = out["ms_per_pass"] * per_ms
    if follow is not None:
        out["ms_per_token_following_mix"] = out["ms_per_token"] * follow
    return out


DELTA_VERDICT_RULE = ("--gemm-delta-verdict: at each point B of --gemm-delta A-B is 'lower' when B's largest per-file p50 "
                      "is below A's smallest, 'higher' when B's smallest is above A's largest, else 'overlap' (disjoint "
                      "repetitions, disjoint_faster as --gemm-best); counted per GEMM over every point and over the "
                      "points inside its --gemm-delta-rows (the rows a change acts on; every row of a GEMM without "
                      "them); a ROWS_SCALE GEMM's interpolated delta has no verdict")
VERDICTS = ("lower", "overlap", "higher")


def delta_verdict(a: dict, b: dict) -> str:
    """DELTA_VERDICT_RULE for one point: B against A, by disjoint_faster both ways."""
    return "lower" if disjoint_faster(b, a) else "higher" if disjoint_faster(a, b) else "overlap"


def gemm_delta_verdicts(gemms: list, points: list) -> dict:
    """--gemm-delta-verdict: each GEMM's verdict counts at every row and at its acting rows, and the acting
    rows where B is higher (DELTA_VERDICT_RULE)."""
    def count(sel: list) -> dict:
        return {v: sum(p["delta_verdict"] == v for p in sel) for v in VERDICTS}

    out = {"rule": DELTA_VERDICT_RULE, "gemms": {}}
    for g in gemms:
        pts = [p for p in points if p["name"] == g["name"] and "delta_verdict" in p]
        acting = [p for p in pts if not p.get("delta_outside_rows")]
        out["gemms"][g["name"]] = {"all": count(pts), "acting": count(acting),
                                   "acting_higher_rows": [p["m"] for p in acting if p["delta_verdict"] == "higher"]}
    out["acting"] = {v: sum(x["acting"][v] for x in out["gemms"].values()) for v in VERDICTS}
    return out


def disjoint_faster(a: dict, served: dict) -> bool:
    """A series is faster than the served one when its largest per-file p50 is below the served series'
    smallest (disjoint repetitions); --gemm-best's verdict 'faster', --gemm-pick's qualification and
    --gemm-delta-verdict's 'lower' and 'higher'."""
    return a["rep_p50_max_us"] < served["rep_p50_min_us"]


def gemm_best(series: dict, label: str) -> dict:
    """--gemm-best: LABEL's fastest series at one point against its served (empty) series."""
    served = series[label]
    own = {s: v for s, v in series.items() if s == label or s.startswith(label + ":")}
    name = min(own, key=lambda s: (own[s]["p50_us"], s != label, s))
    best = own[name]
    verdict = "served" if name == label else "faster" if disjoint_faster(best, served) else "overlap"
    return {"series": name, "p50_us": best["p50_us"], "served_p50_us": served["p50_us"],
            "gain_us": served["p50_us"] - best["p50_us"], "verdict": verdict}


def gemm_markdown(res: dict) -> str:
    f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    labels = sorted({s for p in res["points"] for s in p["series"]})
    cols = (["GEMM", "N x K", "M", "MB", "GFLOP", "floor us", "achievable us", "by"]
            + [f"{s} p50 [rep p50 min..max] (x ach.)" for s in labels]
            + ["delta us", "launches", "ms a pass", "ms / token"]
            + (["B vs A"] if res.get("verdicts") else [])
            + (["best series", "best p50 us", "gain us", "verdict"] if res.get("best") else []))
    L = [f"Bound: {res['rule']}; hardware {res['hardware']}", "", "| " + " | ".join(cols) + " |",
         "|" + "---|" * len(cols)]
    for p in res["points"]:
        cells = []
        for s in labels:
            v = p["series"].get(s)
            cells.append("-" if v is None else f"{v['p50_us']:.1f} [{v['rep_p50_min_us']:.1f}..{v['rep_p50_max_us']:.1f}]"
                         f" ({v['x_achievable']:.2f})")
        L.append(f"| {p['name']} | {p['n']} x {p['k']} | {p['m']} | {p['bytes'] / 1e6:.1f} | {p['flops'] / 1e9:.1f} | "
                 f"{f(p['floor_us'])} | {f(p['achievable_us'])} | {p['bound_by']} | "
                 + "".join(c + " | " for c in cells)
                 + f"{f(p.get('delta_us'))} | {f(p.get('launches'), 2)} | {f(p.get('delta_ms_per_pass'), 3)} | "
                 f"{f(p.get('delta_ms_per_token'), 3)} |"
                 + ("" if not res.get("verdicts") else f" {p.get('delta_verdict', '-')} |")
                 + ("" if not res.get("best") else " - | - | - | - |" if "best" not in p else
                    f" {p['best']['series']} | {p['best']['p50_us']:.1f} | {p['best']['gain_us']:.1f} | "
                    f"{p['best']['verdict']} |"))
    if res["sums"]:
        L += ["", "| M | sum ms a pass | sum ms / token | GEMMs |", "|---|---|---|---|"]
        for m, v in res["sums"].items():
            L.append(f"| {m} | {v['delta_ms_per_pass']:.3f} | {f(v.get('delta_ms_per_token'), 3)} | "
                     f"{', '.join(v['names'])} |")
    if res.get("picks"):
        L += gemm_pick_markdown(res["picks"])
    vd = res.get("verdicts")
    if vd:
        L += ["", f"Verdicts of {res['delta'].split('-', 1)[1]} against {res['delta'].split('-', 1)[0]} "
              f"({vd['rule']}):", "", "| GEMM | all: lower / overlap / higher | acting rows: lower / overlap / higher "
              "| acting rows higher |", "|---|---|---|---|"]
        for name, v in vd["gemms"].items():
            a, c = v["all"], v["acting"]
            L.append(f"| {name} | {a['lower']} / {a['overlap']} / {a['higher']} | {c['lower']} / {c['overlap']} / "
                     f"{c['higher']} | {', '.join(map(str, v['acting_higher_rows'])) or '-'} |")
        t = vd["acting"]
        L.append(f"| **acting rows** | | {t['lower']} / {t['overlap']} / {t['higher']} | |")
    w = res.get("weighted")
    if w:
        buckets = " / ".join(f"{lo}-{hi}" for lo, hi, _ in w["shares"])
        L += ["", f"Weighted by row shares {', '.join(f'{lo}-{hi}: {s:.6f}' for lo, hi, s in w['shares'])} "
              f"({w['rule']}):", "",
              f"| GEMM | launches | rows scale | mean delta us {buckets} | weighted delta us | ms a pass | ms / token |"
              + (" ms / token following-Mix |" if "following_mix_factor" in w else ""),
              "|---|---|---|---|---|---|---|" + ("---|" if "following_mix_factor" in w else "")]
        follow = lambda v: (f" {f(v.get('ms_per_token_following_mix'), 3)} |"  # noqa: E731
                            if "following_mix_factor" in w else "")
        for name, v in w["gemms"].items():
            L.append(f"| {name} | {f(v['launches'], 2)} | {v['rows_scale']:.4f} | "
                     f"{' / '.join(f(x) for x in v['bucket_mean_delta_us'])} | {f(v['weighted_delta_us'], 2)} | "
                     f"{v['ms_per_pass']:.3f} | {f(v.get('ms_per_token'), 3)} |" + follow(v))
        L.append(f"| **sum** | | | | | {w['ms_per_pass']:.3f} | {f(w.get('ms_per_token'), 3)} |" + follow(w))
        if "following_mix_factor" in w:
            L += ["", f"Following-Mix: x {w['following_mix_factor']:.4f} at --mix-share {w['mix_share']:g} "
                  f"({w['following_mix_rule']})"]
    return "\n".join(L)


# ---- mHC seam byte bounds (MHC_RULE) ------------------------------------------------------------------------------
MHC_RULE = (
    "DeepSeek V4.1's hc=4 mHC seam on gfx950 (TokenSpeed tokenspeed-kernel-amd ops/gfx950/mhc.py), per kernel, bytes "
    "at --hbm-tbps x --hbm-achievable with the --min-kernel-us floor; TH = T x H: post 18TH + 80T; mixes project "
    "8TH + 96H x 4 (the FP32 [24, 4H] weight) + 100 s T; mixes reduce 100 s T + 96T; apply-pre 10TH + 2H + 16T (+ TH + "
    "TH/32 with the attention's group-32 codes and scales); the fused post + apply-pre 20TH + 96T + 2H (+ the codes); "
    "the folded seam (the projection inside the fused launch, the reduce kept) the fused bytes + the weight + 2 x 100 s "
    "T. s is _mhc_mixes_config's split count. A fold keeps the projection's bits when no split spans a stream: the "
    "tiles a split takes (4H / 64 / s) divide a stream's H / 64 tiles. "
    "The staged fold (the norm needs a whole row in apply-pre's layout, so the folded launch stores the collapsed "
    "layer input and a second launch normalizes it in place) is three launches: the folded post 20TH + 96T + the "
    "weight + 100 s T, the norm 4TH + 2H (+ the codes), the reduce")


def mhc_splits(tokens: int, hidden: int) -> int:
    """mhc.py's _mhc_mixes_config split count: 64-row blocks up to 1,024 tokens (at least 160 CTAs up to 256 tokens,
    512 above), 256-row blocks above (at least 256 CTAs); the least divisor of the 64-wide K tiles that reaches it."""
    k_tiles = 4 * hidden // 64
    block_m, min_ctas = (64, 160 if tokens <= 256 else 512) if tokens <= 1024 else (256, 256)
    blocks = -(-tokens // block_m)
    return next((d for d in range(1, k_tiles + 1) if k_tiles % d == 0 and blocks * d >= min_ctas), k_tiles)


def mhc_fold_bitwise(tokens: int, hidden: int) -> bool:
    """MHC_RULE's fold condition: a split's tiles divide one stream's tiles."""
    return (hidden // 64) % (4 * hidden // 64 // mhc_splits(tokens, hidden)) == 0


def mhc_seam_bounds(tokens: int, args, hidden: int) -> dict:
    """Each mHC seam kernel's bound in us at ``tokens`` rows (MHC_RULE), attention (codes) and FFN."""
    bw = args.hbm_tbps * 1e12 * args.hbm_achievable
    us = lambda b: max(b / bw * 1e6, args.min_kernel_us)
    th, s, weight = tokens * hidden, mhc_splits(tokens, hidden), 24 * 4 * hidden * 4
    codes = th + th // 32
    post, project, reduce = 18 * th + 80 * tokens, 8 * th + weight + 100 * s * tokens, 100 * s * tokens + 96 * tokens
    out = {"rows": tokens, "splits": s, "post": us(post), "project": us(project), "reduce": us(reduce),
           "fold_bitwise": mhc_fold_bitwise(tokens, hidden)}
    for name, q in (("attention", codes), ("ffn", 0)):
        apply, fused = 10 * th + 2 * hidden + 16 * tokens + q, 20 * th + 96 * tokens + 2 * hidden + q
        out[name] = {"apply_pre": us(apply), "four_kernel": us(post) + us(project) + us(reduce) + us(apply),
                     "fused": us(fused), "fused_seam": us(fused) + us(project) + us(reduce),
                     "folded_seam": us(fused + weight + 2 * 100 * s * tokens) + us(reduce),
                     "fold_kernel": us(20 * th + 96 * tokens + weight + 100 * s * tokens),
                     "fold_norm": us(4 * th + 2 * hidden + q),
                     "fuse_saves": us(post) + us(apply) - us(fused)}
    for name in ("attention", "ffn"):
        o = out[name]
        o["staged_fold_seam"] = o["fold_kernel"] + o["fold_norm"] + out["reduce"]
    out["fuse_saves_layer"] = out["attention"]["fuse_saves"] + out["ffn"]["fuse_saves"]
    return out


def mhc_markdown(rows: list) -> str:
    pair = lambda r, key: f"{r['attention'][key]:.2f} / {r['ffn'][key]:.2f}"
    lines = ["| rows | s | post | project | reduce | apply-pre attn / FFN | four-kernel seam attn / FFN | fused kernel "
             "attn / FFN | fused seam | folded seam (+ reduce) | staged fold: fold / norm attn / FFN | staged fold seam "
             "(+ reduce) | fusing saves a layer | fold bitwise |",
             "|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---:|---|"]
    for r in rows:
        lines.append(f"| {r['rows']} | {r['splits']} | {r['post']:.2f} | {r['project']:.2f} | {r['reduce']:.2f} | "
                     f"{pair(r, 'apply_pre')} | {pair(r, 'four_kernel')} | {pair(r, 'fused')} | "
                     f"{pair(r, 'fused_seam')} | {pair(r, 'folded_seam')} | {r['attention']['fold_kernel']:.2f} / "
                     f"{r['attention']['fold_norm']:.2f}, {r['ffn']['fold_kernel']:.2f} / {r['ffn']['fold_norm']:.2f} | "
                     f"{pair(r, 'staged_fold_seam')} | {r['fuse_saves_layer']:.2f} | "
                     f"{r['fold_bitwise']} |")
    return "\n".join(lines)


def mhc_scan(limit: int, hidden: int) -> list:
    """Row ranges 1..limit of equal fold_bitwise, with their split counts."""
    ranges, start = [], 1
    for t in range(2, limit + 2):
        if t > limit or mhc_fold_bitwise(t, hidden) != mhc_fold_bitwise(start, hidden):
            ranges.append({"rows": [start, t - 1], "splits": [mhc_splits(start, hidden), mhc_splits(t - 1, hidden)],
                           "fold_bitwise": mhc_fold_bitwise(start, hidden)})
            start = t
    return ranges


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", help="required but with --gemm")
    p.add_argument("--batch", type=int, help="decode requests (per rank under --ep/--attn-dp); required without "
                   "--pass-spec, a default of every rank shape with it")
    p.add_argument("--context", type=int, help="tokens of context a decode request has (the mean); as --batch")
    p.add_argument("--tp", type=int, help="tensor-parallel degree of the layout (required without --pass-spec; "
                   "with it the default of every rank shape, 1 when not given)")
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
    p.add_argument("--attn-dtype", choices=("bf16", "fp8"), default="bf16",
                   help="the dtype of the attention MACs (QK and PV; the draft's window attention too): its peak rate")
    p.add_argument("--index-score-bytes", type=float, default=8.0,
                   help="bytes a scoring row (a decode verify row or a prompt token) writes and reads back per scanned "
                   "index row (8: FP32 logits written and read once; 0: a fused top-k that never materializes them)")
    p.add_argument("--index-dtype", choices=("auto", "fp4", "fp8"), default="auto",
                   help="the peak the indexer's scoring MACs are booked at (auto: fp4 when --index-row-bytes is an "
                   "MXFP4 row of the index head dim, head_dim / 2 + head_dim / 32 bytes, else fp8)")
    p.add_argument("--exchange-dedup", action="store_true",
                   help="--ep: a row goes once to each other rank holding any of its top-k experts and returns summed "
                   "(expected distinct ranks), not once per routed copy")
    p.add_argument("--pass-spec", action="append", default=[], metavar="JSON",
                   help="a kind of pass at its served shapes (PASS_BOUND_RULE; repeatable): {\"name\", \"measured_ms\", "
                   "\"measured_source\", \"common\": {shape}, \"ranks\": {label: {shape}}, \"trace\": {\"rank\": LABEL, \"json\": "
                   "kernel_components.py --trace JSON, \"step_type\": TYPE}}, shape keys PASS_SHAPE_KEYS; or a JSON "
                   "list of such passes; --out-json then holds the passes, --markdown their tables")
    p.add_argument("--compute-achievable", type=float, default=1.0,
                   help="--pass-spec: achievable fraction of every matrix peak (the achievable bound's FLOP rate)")
    p.add_argument("--link-achievable", type=float, default=1.0,
                   help="--pass-spec: achievable fraction of --link-gbps (the achievable bound's exchange rate)")
    p.add_argument("--gemm", action="append", default=[], metavar="NAME=N,K,DTYPE[,LAUNCHES]",
                   help="bound one GEMM (GEMM_BOUND_RULE; repeatable): see the module docstring")
    p.add_argument("--gemm-rows", help="--gemm: row counts M, a comma list")
    p.add_argument("--gemm-measured", action="append", default=[], metavar="LABEL=FILE",
                   help="--gemm: a timing file (TokenSpeed suite result or amd_kernels_bench.py output; repeatable)")
    p.add_argument("--gemm-series", action="append", default=[], metavar="[LABEL=]NAME",
                   help="--gemm: take series NAME (a case ID's tail, e.g. quant-buckets) as LABEL's served series, "
                   "without LABEL every label's without its own (GEMM_SERIES_RULE; repeatable)")
    p.add_argument("--gemm-series-replace", action="store_true",
                   help="--gemm-series: a file's own served series gives way to NAME where both exist "
                   "(GEMM_SERIES_RULE), e.g. one forced decode tile of two trees compared as their served series")
    p.add_argument("--gemm-delta", metavar="A-B", help="--gemm: difference of two labels' served series")
    p.add_argument("--gemm-stat", choices=("pooled", "rep-median"), default="pooled",
                   help="--gemm: a series' value, the pooled p50 (default) or the median of per-file medians")
    p.add_argument("--gemm-delta-rows", action="append", default=[], metavar="NAME=LO-HI[+LO-HI...]",
                   help="--gemm: count NAME's delta only at these rows, 0 elsewhere (repeatable)")
    p.add_argument("--gemm-delta-verdict", action="store_true",
                   help="--gemm with --gemm-delta: each point's disjoint-repetition verdict of B against A and their "
                   "counts per GEMM, at all rows and at --gemm-delta-rows (DELTA_VERDICT_RULE)")
    p.add_argument("--gemm-row-shares", metavar="LO-HI=SHARE[,...]",
                   help="--gemm: weight each GEMM's delta by the pass's row shares (GEMM_WEIGHT_RULE)")
    p.add_argument("--gemm-best", metavar="LABEL", help="--gemm: per point LABEL's fastest series against its served "
                   "series (gain, verdict)")
    p.add_argument("--gemm-pick", metavar="LO-HI[,LO-HI...]", help="--gemm with --gemm-best: per GEMM and row segment "
                   "the forced series faster than the served one at every measured row (GEMM_PICK_RULE); its gain is "
                   "the delta of --gemm-row-shares and the sums")
    p.add_argument("--gemm-pick-margin", type=float, default=0.5, metavar="US",
                   help="--gemm-pick: the least gain at every row (default 0.5 us)")
    p.add_argument("--per-ms", type=float, help="--gemm: ms per output token of 1 ms a pass (e.g. 0.2671)")
    p.add_argument("--mix-share", type=float, metavar="S", help="--gemm-row-shares with --per-ms: the share of the "
                   "time per output token in Mix passes (0 <= S < 1); adds the following-Mix ms per output token, "
                   "fixed-Mix / (1 - S) (FOLLOWING_MIX_RULE)")
    p.add_argument("--mhc-rows", metavar="T[,T...]", help="the mHC seam kernels' byte bounds at these rows (MHC_RULE)")
    p.add_argument("--mhc-scan", type=int, metavar="N", help="MHC_RULE's fold condition over rows 1..N, as ranges")
    p.add_argument("--mhc-hidden", type=int, help="--mhc-rows / --mhc-scan, required: the model's hidden size (a "
                   "multiple of 64; DeepSeek V4.1's is 5120)")
    p.add_argument("--out-json")
    p.add_argument("--markdown", action="store_true")
    args = p.parse_args(argv)
    if args.mhc_rows or args.mhc_scan is not None:
        if args.mhc_hidden is None:
            p.error("--mhc-rows / --mhc-scan need --mhc-hidden (DeepSeek V4.1: 5120)")
        if args.mhc_hidden <= 0 or args.mhc_hidden % 64:
            p.error("--mhc-hidden must be a positive multiple of 64")
        if args.mhc_scan is not None:
            if args.mhc_scan <= 0:
                p.error("--mhc-scan needs N > 0")
            for r in mhc_scan(args.mhc_scan, args.mhc_hidden):
                print(f"rows {r['rows'][0]}-{r['rows'][1]}: splits {r['splits'][0]}..{r['splits'][1]}, "
                      f"fold bitwise {r['fold_bitwise']}")
        if args.mhc_rows:
            try:
                rows = [int(t) for t in args.mhc_rows.split(",")]
            except ValueError:
                p.error("--mhc-rows: a comma list of row counts")
            if any(t <= 0 for t in rows):
                p.error("--mhc-rows: row counts above 0")
            res = [mhc_seam_bounds(t, args, args.mhc_hidden) for t in rows]
            if args.out_json:
                with open(args.out_json, "w") as fh:
                    json.dump({"rule": MHC_RULE, "rows": res}, fh, indent=1)
                    fh.write("\n")
            print(mhc_markdown(res) if args.markdown else json.dumps(res, indent=1))
        return 0
    if args.gemm:
        if not args.gemm_rows:
            p.error("--gemm needs --gemm-rows")
        if args.mix_share is not None and not (0 <= args.mix_share < 1 and args.per_ms is not None
                                               and args.gemm_row_shares):
            p.error("--mix-share needs 0 <= S < 1, --per-ms and --gemm-row-shares")
        try:
            res = gemm_table(args)
        except ValueError as error:
            p.error(str(error))
        if args.out_json:
            with open(args.out_json, "w") as fh:
                json.dump(res, fh, indent=1)
                fh.write("\n")
        print(gemm_markdown(res) if args.markdown else json.dumps(res["sums"], indent=1))
        return 0
    if not args.checkpoint:
        p.error("--checkpoint is required without --gemm")
    cfg = json.load(open(os.path.join(args.checkpoint, "config.json")))
    if args.pass_spec:
        tensors = read_headers(args.checkpoint)
        args.batch = args.batch or 0
        args.context = args.context or 0
        args.tp = args.tp or 1
        passes = []
        for path in args.pass_spec:
            doc = json.load(open(path))
            for spec in (doc if isinstance(doc, list) else [doc]):
                passes.append(pass_bound(args, cfg, tensors, spec, os.path.dirname(os.path.abspath(path))))
        if args.out_json:
            with open(args.out_json, "w") as fh:
                json.dump({"rule": PASS_BOUND_RULE, "passes": passes}, fh, indent=1)
                fh.write("\n")
        if args.markdown:
            print("\n\n".join(pass_markdown(r) for r in passes))
        else:
            print(json.dumps([{"name": r["name"], "bound": r["bound"], "measured_ms": r.get("measured_ms"),
                               "gap": r.get("gap")} for r in passes], indent=1))
        return 0
    if args.batch is None or args.context is None or args.tp is None:
        p.error("--batch, --context and --tp are required without --pass-spec")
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
