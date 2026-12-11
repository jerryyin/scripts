#!/usr/bin/env python3
"""Time vLLM's ROCm DeepSeek V4.1 kernels (the `amd_kernels` package its image ships) alone on one GPU.

vLLM's deepseek_v41 ROCm backend (models/deepseek_v41/amd/akr_kernels.py) calls two `amd_kernels` entries this
times at a stated decode shape; the image ships the package without its benchmark scripts:

  amd_kernels_bench.py sparse-mla [--requests 83] [--rows-per-request 6] [--context 196608] [--ratio 2]
                       [--window 128] [--topk 512] [--block 64] [--live-rows L] [--launched-rows N]
                       [common options]
      amd_kernels.attention.sparse_mla_decode on R requests x Q rows (T = R x Q), 64 heads x 512, per-tensor E4M3 q
      and KV: each row attends a sliding window of --window rows (a ring of ring_rows() per request, page aligned)
      and --topk compressed rows (context // ratio per request, page aligned) spread evenly over its visible
      history (spread_rows); the shape TokenSpeed's dep8_decode suite times (mla_layout() gives every size).
      --ratio 0 is an SWA-only layer: no extra list (extra_cache None, the kernel without `_x`). --live-rows L
      (default R x Q) keeps only the first L rows live and --launched-rows N (default max(R x Q, L)) launches N rows
      (cut or padded): rows past L have empty lists, as a captured decode graph's padded rows do, so a served mean
      such as 539 live rows launched as 676 is timed as such (TokenSpeed's live_rows / query_rows). The JSON's
      "case" names the shape r<ratio>-l<live>-q<launched> (one key column for numerics/range_compare.py, which
      reads the --out files of several runs concatenated as JSON Lines).
  amd_kernels_bench.py sparse-mla-prefill --requests PREFIX:TOKENS[,PREFIX:TOKENS...] [--ratio 2] [--window 128]
                       [--topk 512] [--block 64] [--pool-gib 2.5] [--selection spread|shared] [--q-dtype fp8|bf16]
                       [common options]
      aiter's sparse MLA (aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd) as vLLM's DeepSeek V4.1 ROCm prefill
      calls it (models/deepseek_v4/amd/rocm.py _forward_prefill_aiter -> _plain_fp8_sparse_mla: per-tensor E4M3 q and
      both caches at unit scale, dot_precision fp8, qk_rope_head_dim 0, has_invalid False, the attention sink, plain
      BF16 store), which launches the Gluon _sparse_mla_fp8 kernel: one served prefill step of requests each with
      PREFIX cached tokens and a TOKENS chunk (positions PREFIX .. PREFIX + TOKENS - 1). Each query reads its window
      of min(position + 1, --window) SWA rows (the request's rows from max(0, PREFIX - window + 1), page aligned in
      the SWA cache) and min((position + 1) // ratio, --topk) compressed rows spread evenly over its visible history
      (spread_rows; (PREFIX + TOKENS) // ratio rows a request, page aligned), as ragged slot lists without holes;
      --selection shared instead gives every query of a request the rows spread over the history visible to its
      chunk's first query (the full reuse of a chunk whose queries select alike; spread, the default, reuses none
      once the history outgrows --topk), as TokenSpeed's dsv41_dense_prefill `selection` does. --q-dtype bf16 (a
      diagnostic, not vLLM's call) passes BF16 q, which the kernel quantizes in its prologue with one E4M3 scale per
      head (Program.q_bf16), as TokenSpeed's BF16 q would need; the case name then ends in -qbf16.
      --ratio 0 is an SWA-only layer (no extra list). Both caches are views of one --pool-gib GiB allocation (the
      compressed one placed at its end) under one scale, as vLLM's KV pool is: aiter then reads both lists in one
      loop with 64-bit addressing (ADDR64), the kernel vLLM's trace shows
      (_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1). The JSON's "case" is
      p<ratio>-t<tokens>-n<requests>[-shared][-qbf16] and its runtime names aiter's version. With --cache-dir aiter's
      JIT dir and FlyDSL runtime cache go below it (aiter_private_dirs, as for prefill-indexer).
  amd_kernels_bench.py indexer --mode dense|source|consumer|walk|consumer-scores (--entries N | --entries-list L)
                       --max-ctx N [--requests 83] [--next-n 6] [--page-entries 64|128] [common options]
      amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 (MXFP4, 32 heads x 128, top-512) on the package's own
      random_inputs, every request at N compressed index entries (--entries-list: request i at the i-th of a comma
      list or a JSON list file of entries, which sets --requests), --page-entries entries a page (vLLM serves 64 at
      compression ratio 2, 128 at ratio 1), --max-ctx the launch's static bound (vLLM's: max model length //
      compression ratio): dense = indexer_topk, source = indexer_topk with the 2,048 candidate blocks written,
      consumer = indexer_candidate_topk on a source call's candidates, walk = indexer_block_scores (the dense and
      source layers' block-maxima walk alone), consumer-scores = the consumer's candidate scorer
      (kernel_cand_logits) alone, as the consumer launches it.
  amd_kernels_bench.py prefill-indexer --chunk C --start S [--ratio 2] [--page-entries 64|128] [--part logits|topk|both]
                       [--source] [--topk 512] [common options]
      vLLM's dense prefill indexer for one request's prefill chunk (vllm/v1/attention/ops/rocm_paged_mxfp4_indexer.py
      _dense_prefill, the calls a chunk of the served image launches), not amd_kernels: aiter's Gluon
      paged_mxfp4_mqa_logits over the chunk's C rows at positions S .. S + C - 1 (varlen: query_start_loc [0, C], row
      r's exclusive compressed key bound row_ends[r] = (S + r + 1) // ratio, FP32 logits [C, (S + C) // ratio],
      clean_logits off, the preshuffled MXFP4 cache read in place in --page-entries pages: vLLM serves 64 at ratio 2,
      128 at ratio 1), then the per-row top-k vLLM's _topk picks (aiter's top_k_per_row_decode from 128 rows and a
      width of at least k, else vLLM's torch.ops._C.top_k_per_row_decode). --part times the logits launch, the
      top-k over its logits, or both in one call; --source is the candidate-source layer: the same launch also
      writes the 8-token block maxima (calc_block_scores) and the top-k part adds the candidate top-2,048 over them
      before the top-k; --start and --part take comma lists, timed in one process (--out: a JSON list, one object
      a case). Random MXFP4 bytes with e8m0 scales near 1 (timing only, no reference). The JSON's "case"
      names the shape r<ratio>-c<chunk>-s<start>[-source] and "layout" its sizes (indexer_prefill_layout: rows,
      logits width, pages, keys scored = sum of row_ends, rows a launch within --logits-mb [512,
      VLLM_SPARSE_INDEXER_MAX_LOGITS_MB as served], launches). With --cache-dir aiter's JIT dir and FlyDSL runtime
      cache go below it too (aiter_private_dirs), so the image's package is never written.
  common: [--samples 30] [--warmup 5] [--seed S] [--flush-mib 512] [--cache-dir DIR] [--out FILE]

Timing (profiling/dist_timing.py): --warmup eager calls, each after an L2 flush, then the call captured as a graph
(graph_capture) and --samples replays, each after an untimed --flush-mib MiB flush (time_calls before=l2_flush()),
CUDA/HIP events; prints (and with --out writes) JSON (describe()): "kernel" the amd_kernels entry timed (the
indexer's with its mode), "subcommand", the arguments, p50 (the sample at rank n // 2), min, max, every sample
(us), the shape and the runtime (torch, HIP, amd_kernels version, HIP_VISIBLE_DEVICES). --cache-dir points HOME,
XDG_CACHE_HOME, FLYDSL_AUTOTUNE_CACHE_DIR and TRITON_CACHE_DIR below DIR before torch or amd_kernels is imported
(FlyDSL compiles and autotunes into HOME's caches); without it the environment's values are used. Run it with the
image runtime's Python (serving/prepare_runtime.py --kind image --engine vllm unpacks one; source its
runtime.env and use $RT_PYTHON) on a leased GPU. Argument parsing and the shape arithmetic need no GPU, torch or
amd_kernels (test_amd_kernels_bench.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILING = os.path.join(os.path.dirname(os.path.dirname(HERE)), "profiling")
HEADS, HEAD_DIM = 64, 512          # sparse_mla_decode_fp8kv_h64_d512_rot64
INDEXER_TOPK, INDEXER_CANDIDATES, INDEXER_PAGE = 512, 2048, 64


# ------------------------------------------------------------------------------------- shape arithmetic (no GPU)

def ring_rows(window: int, rows_per_request: int, block: int) -> int:
    """Rows of a request's sliding-window ring: window + its rows, page aligned, plus one page."""
    return (math.ceil((window + rows_per_request) / block) + 1) * block


def history_rows(context: int, ratio: int, block: int) -> int:
    """Rows of a request's compressed field: context // ratio, page aligned."""
    return math.ceil(context // ratio / block) * block


def spread_rows(visible: int, width: int) -> list[int]:
    """The compressed rows a decode row selects: min(visible, width) rows spread evenly over its visible history
    (row col x visible // n for col < n); the torch build computes the same for every row at once."""
    n = min(visible, width)
    return [col * visible // max(n, 1) for col in range(n)]


def row_positions(context: int, rows_per_request: int) -> list[int]:
    """Positions of a request's decode rows: the last rows_per_request of the context."""
    return [context - rows_per_request + i for i in range(rows_per_request)]


def served_rows(requests: int, rows_per_request: int, live_rows=None, launched_rows=None) -> tuple[int, int]:
    """(live, launched) rows: live defaults to every row of the requests and must leave each request a live row;
    launched defaults to max(requests x rows, live) and must be >= live."""
    tokens = requests * rows_per_request
    live = tokens if live_rows is None else live_rows
    if not (requests - 1) * rows_per_request < live <= tokens:
        raise ValueError("live rows must be in ((requests - 1) x rows per request, requests x rows per request]")
    launched = max(tokens, live) if launched_rows is None else launched_rows
    if launched < live:
        raise ValueError("launched rows must be >= live rows")
    return live, launched


def mla_layout(requests: int, rows_per_request: int, context: int, ratio: int, window: int, topk: int,
               block: int, live_rows=None, launched_rows=None) -> dict:
    """Every size of the sparse-mla call: rows (launched; live), ring and history rows per request, cache pages,
    the window and selected rows per decode row of a request and in total over the live rows, and the bytes of q
    and the two E4M3 caches. Ratio 0: no extra list (SWA-only)."""
    if min(requests, rows_per_request, window, topk, block) < 1 or ratio < 0 or context < rows_per_request:
        raise ValueError("requests, rows per request, window, topk and block must be >= 1, ratio >= 0, "
                         "context >= rows per request")
    live, launched = served_rows(requests, rows_per_request, live_rows, launched_rows)
    pos = row_positions(context, rows_per_request)
    ring = ring_rows(window, rows_per_request, block)
    hist = history_rows(context, ratio, block) if ratio else 0
    swa = [min(p + 1, window) for p in pos]
    sel = [min((p + 1) // ratio, topk) for p in pos] if ratio else [0] * rows_per_request
    per_row = [i % rows_per_request for i in range(live)]
    return {"rows": launched, "live_rows": live, "ring_rows": ring, "history_rows": hist,
            "main_cache_pages": requests * ring // block, "extra_cache_pages": requests * hist // block,
            "window_rows_per_row": swa, "selected_rows_per_row": sel,
            "main_indices": sum(swa[i] for i in per_row), "extra_indices": sum(sel[i] for i in per_row),
            "q_bytes": launched * HEADS * HEAD_DIM, "main_cache_bytes": requests * ring * HEAD_DIM,
            "extra_cache_bytes": requests * hist * HEAD_DIM}


def prefill_requests(text: str) -> list[tuple[int, int]]:
    """--requests: PREFIX:TOKENS pairs, comma separated (PREFIX >= 0 cached tokens, TOKENS >= 1 chunk tokens)."""
    pairs = []
    for item in text.split(","):
        prefix, tokens = (int(x) for x in item.split(":"))
        if prefix < 0 or tokens < 1:
            raise ValueError("--requests needs PREFIX >= 0 and TOKENS >= 1")
        pairs.append((prefix, tokens))
    if not pairs:
        raise ValueError("--requests needs at least one PREFIX:TOKENS")
    return pairs


def mla_prefill_layout(requests: list, ratio: int, window: int, topk: int, block: int,
                       selection: str = "spread") -> dict:
    """Every size of the prefill call: tokens, per request the SWA rows held (window prefix + chunk, page aligned)
    and compressed rows ((prefix + tokens) // ratio, page aligned), cache pages, and the window and selected keys
    summed over the tokens (the lengths of the two ragged lists)."""
    if min(window, topk, block) < 1 or ratio < 0:
        raise ValueError("window, topk and block must be >= 1, ratio >= 0")
    swa_rows, hist_rows, main, extra = [], [], 0, 0
    for prefix, tokens in requests:
        begin = max(0, prefix - window + 1)
        swa_rows.append(math.ceil((prefix - begin + tokens) / block) * block)
        hist_rows.append(math.ceil((prefix + tokens) // ratio / block) * block if ratio else 0)
        for p in range(prefix, prefix + tokens):
            main += min(p + 1, window)
            seen = prefix if selection == "shared" else p
            extra += min((seen + 1) // ratio, topk) if ratio else 0
    return {"tokens": sum(t for _, t in requests), "requests": len(requests), "swa_rows": swa_rows,
            "history_rows": hist_rows, "main_cache_pages": sum(swa_rows) // block,
            "extra_cache_pages": sum(hist_rows) // block, "main_indices": main, "extra_indices": extra,
            "q_bytes": sum(t for _, t in requests) * HEADS * HEAD_DIM,
            "main_cache_bytes": sum(swa_rows) * HEAD_DIM, "extra_cache_bytes": sum(hist_rows) * HEAD_DIM}


def indexer_layout(requests: int, next_n: int, entries, max_ctx: int, page: int = INDEXER_PAGE) -> dict:
    """Sizes of the indexer call: rows, pages per request, the top-k output and the candidate blocks; ``entries``
    one count for every request or a list of one a request."""
    per = list(entries) if isinstance(entries, (list, tuple)) else [entries] * requests
    if min([requests, next_n] + per) < 1 or max(per) > max_ctx or len(per) != requests:
        raise ValueError("requests, next_n and entries must be >= 1, entries <= max_ctx, one entry count a request")
    rows = requests * next_n
    pages = [math.ceil(e / page) for e in per]
    return {"rows": rows, "pages_per_request": pages[0] if len(set(pages)) == 1 else pages,
            "entries_total": sum(per), "entries_max": max(per), "page_entries": page,
            "topk_out_shape": [rows, INDEXER_TOPK], "candidates_shape": [rows, INDEXER_CANDIDATES]}


def prefill_launch_rows(width: int, logits_mb: int) -> int:
    """Rows of one logits launch: vLLM's split_prefill_chunks max_rows, the FP32 [rows, width] logits within
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (512 served, the default); a request wider than that is cut on its rows."""
    return max(1, (logits_mb << 20) // (4 * max(width, 1)))


def indexer_prefill_layout(chunk: int, start: int, ratio: int, page: int, source: bool = False,
                           logits_mb: int = 512) -> dict:
    """Sizes of one request's dense prefill indexer chunk (prefill-indexer): C rows at positions start .. start +
    C - 1, row r bounded by (start + r + 1) // ratio compressed keys; the logits width (start + C) // ratio (vLLM's
    plan.width for one request), the pages that cover it, the keys scored (sum of the rows' bounds), the rows a
    launch takes within the logits budget and the launches; --source adds the 8-token block maxima's width."""
    if min(chunk, ratio, page, logits_mb) < 1 or start < 0 or (start + chunk) // ratio < 1:
        raise ValueError("chunk, ratio, page entries and logits MiB must be >= 1, start >= 0, and the chunk must see "
                         "a key")
    width = (start + chunk) // ratio
    # sum over r of (start + r + 1) // ratio, exactly
    keys = sum((start + r + 1) // ratio for r in range(chunk))
    step = min(chunk, prefill_launch_rows(width, logits_mb))
    out = {"rows": chunk, "start": start, "ratio": ratio, "width": width, "page_entries": page,
           "pages": math.ceil(width / page), "keys_scored": keys, "logits_mb": logits_mb, "rows_per_launch": step,
           "launches": math.ceil(chunk / step)}
    if source:
        out["block_width"] = math.ceil(width / 8)
    return out


def entries_list(text: str) -> list[int]:
    """--entries-list: a comma list of integers, or a file holding a JSON list of them."""
    if os.path.isfile(text):
        with open(text) as fh:
            return [int(x) for x in json.load(fh)]
    return [int(x) for x in text.split(",") if x.strip()]


# --------------------------------------------------------------------------------------------------- arguments

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kernel", required=True)

    def common(p, seed):
        p.add_argument("--samples", type=int, default=30, help="timed graph replays")
        p.add_argument("--warmup", type=int, default=5, help="eager calls before the graph capture")
        p.add_argument("--seed", type=int, default=seed)
        p.add_argument("--flush-mib", type=int, default=512, help="L2 flush buffer zeroed before every call")
        p.add_argument("--cache-dir", help="HOME, XDG_CACHE_HOME, FLYDSL_AUTOTUNE_CACHE_DIR and TRITON_CACHE_DIR "
                                           "below this directory (else the environment's)")
        p.add_argument("--out", help="also write the JSON here")
    m = sub.add_parser("sparse-mla", help="amd_kernels.attention.sparse_mla_decode")
    m.add_argument("--requests", type=int, default=83)
    m.add_argument("--rows-per-request", type=int, default=6, help="decode rows a request feeds (1 + DSpark 5)")
    m.add_argument("--context", type=int, default=196608)
    m.add_argument("--ratio", type=int, default=2, help="compression ratio of the selected field (0: SWA-only)")
    m.add_argument("--window", type=int, default=128)
    m.add_argument("--topk", type=int, default=512)
    m.add_argument("--block", type=int, default=64)
    m.add_argument("--live-rows", type=int, help="live rows (default requests x rows per request)")
    m.add_argument("--launched-rows", type=int, help="launched rows, >= live (default max(R x Q, live))")
    common(m, 7001)
    pf = sub.add_parser("sparse-mla-prefill", help="aiter sparse_mla_fwd (Gluon _sparse_mla_fp8), vLLM's prefill")
    pf.add_argument("--requests", type=prefill_requests, required=True, help="PREFIX:TOKENS[,PREFIX:TOKENS...]")
    pf.add_argument("--ratio", type=int, default=2, help="compression ratio of the selected field (0: SWA-only)")
    pf.add_argument("--window", type=int, default=128)
    pf.add_argument("--topk", type=int, default=512)
    pf.add_argument("--block", type=int, default=64)
    pf.add_argument("--selection", choices=("spread", "shared"), default="spread",
                    help="spread: each query over its own visible history; shared: its chunk's first query's rows")
    pf.add_argument("--q-dtype", choices=("fp8", "bf16"), default="fp8",
                    help="fp8: vLLM's per-tensor E4M3 q; bf16: quantized in the kernel's prologue (diagnostic)")
    pf.add_argument("--pool-gib", type=float, default=2.5,
                    help="the one allocation holding both caches (>= 2 GiB: 64-bit addressing, as served)")
    common(pf, 7201)
    i = sub.add_parser("indexer", help="amd_kernels.indexer.indexer_mxfp4_h32_d128_top512")
    i.add_argument("--mode", choices=("dense", "source", "consumer", "walk", "consumer-scores"), required=True)
    i.add_argument("--requests", type=int, default=83)
    i.add_argument("--next-n", type=int, default=6)
    e = i.add_mutually_exclusive_group(required=True)
    e.add_argument("--entries", type=int, help="compressed index entries of every request")
    e.add_argument("--entries-list", type=entries_list,
                   help="entries of each request: a comma list or a JSON list file (sets --requests)")
    i.add_argument("--page-entries", type=int, choices=(64, 128), default=INDEXER_PAGE,
                   help="entries a cache page (vLLM: 64 at ratio 2, 128 at ratio 1)")
    i.add_argument("--max-ctx", type=int, required=True, help="the launch's static bound (max model len // ratio)")
    common(i, 7101)
    pf = sub.add_parser("prefill-indexer", help="vLLM's dense prefill indexer chunk: aiter paged_mxfp4_mqa_logits + "
                                                "top_k_per_row_decode")
    pf.add_argument("--chunk", type=int, required=True, help="the request's rows in the chunk")
    pf.add_argument("--start", type=entries_list, required=True,
                    help="the chunk's first position in its request; a comma list times each in one process")
    pf.add_argument("--ratio", type=int, choices=(1, 2), default=2, help="the layer's compression ratio")
    pf.add_argument("--page-entries", type=int, choices=(64, 128), help="entries a cache page (default 64 at ratio 2, "
                                                                         "128 at ratio 1, as vLLM serves)")
    pf.add_argument("--part", type=lambda t: [x for x in t.split(",") if x], default=["both"],
                    help="logits, topk or both; a comma list times each in one process")
    pf.add_argument("--source", action="store_true", help="the candidate-source layer (block maxima + top-2,048)")
    pf.add_argument("--topk", type=int, default=INDEXER_TOPK)
    pf.add_argument("--logits-mb", type=int, default=512, help="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (default 512, as "
                                                               "served): rows a launch takes")
    common(pf, 7301)
    a = ap.parse_args(argv)
    if a.samples < 1 or a.warmup < 0 or a.flush_mib < 0:
        ap.error("--samples >= 1, --warmup >= 0, --flush-mib >= 0")
    if a.kernel == "indexer" and a.entries_list is not None:
        a.requests = len(a.entries_list)
    if a.kernel == "prefill-indexer":
        if a.page_entries is None:
            a.page_entries = 64 if a.ratio == 2 else 128
        bad = [x for x in a.part if x not in ("logits", "topk", "both")]
        if bad or not a.part or not a.start:
            ap.error(f"--part takes logits, topk or both (got {bad or a.part}); --start at least one position")
        a.starts, a.parts = list(a.start), list(a.part)
        try:
            a.layouts = {s: indexer_prefill_layout(a.chunk, s, a.ratio, a.page_entries, a.source, a.logits_mb)
                         for s in a.starts}
        except ValueError as e:
            ap.error(str(e))
        a.start, a.part, a.layout = a.starts[0], a.parts[0], a.layouts[a.starts[0]]
        return a
    try:
        if a.kernel == "sparse-mla":
            a.layout = mla_layout(a.requests, a.rows_per_request, a.context, a.ratio, a.window, a.topk, a.block,
                                  a.live_rows, a.launched_rows)
        elif a.kernel == "sparse-mla-prefill":
            a.layout = mla_prefill_layout(a.requests, a.ratio, a.window, a.topk, a.block, a.selection)
            need = (a.layout["main_cache_bytes"] + a.layout["extra_cache_bytes"]) / 2**30
            if a.pool_gib < need:
                raise ValueError(f"--pool-gib {a.pool_gib} is below the caches' {need:.3f} GiB")
        else:
            a.layout = indexer_layout(a.requests, a.next_n, a.entries_list or a.entries, a.max_ctx, a.page_entries)
    except ValueError as e:
        ap.error(str(e))
    return a


def case_name(a) -> str:
    """The sparse-mla shape as one key: r<ratio>-l<live rows>-q<launched rows>; prefill-indexer's
    r<ratio>-c<chunk>-s<start>[-source]; sparse-mla-prefill's p<ratio>-t<tokens>-n<requests>[-shared][-qbf16]."""
    if a.kernel == "prefill-indexer":
        return f"r{a.ratio}-c{a.chunk}-s{a.start}" + ("-source" if a.source else "")
    if a.kernel == "sparse-mla-prefill":
        shared = "-shared" if a.selection == "shared" else ""
        qbf16 = "-qbf16" if a.q_dtype == "bf16" else ""
        return f"p{a.ratio}-t{a.layout['tokens']}-n{a.layout['requests']}{shared}{qbf16}"
    return f"r{a.ratio}-l{a.layout['live_rows']}-q{a.layout['rows']}"


def describe(a) -> dict:
    """The result JSON's head: "kernel" the amd_kernels entry timed (the indexer's with its --mode), "subcommand"
    the subcommand, the arguments (but --out, --cache-dir), "case" for sparse-mla, and the layout. The subcommand's
    argparse key is also named "kernel"; it goes under "subcommand" so it does not overwrite the entry."""
    entry = ("amd_kernels.attention.sparse_mla_decode" if a.kernel == "sparse-mla" else
             f"aiter paged_mxfp4_mqa_logits + top_k_per_row_decode ({a.part})" if a.kernel == "prefill-indexer" else
             "aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd (fp8 dots)" if a.kernel == "sparse-mla-prefill"
             else f"amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 ({a.mode})")
    args = {k: v for k, v in vars(a).items() if k not in ("kernel", "out", "cache_dir", "layout", "layouts", "starts",
                                                           "parts")}
    if a.kernel == "sparse-mla-prefill":
        args["requests"] = ",".join(f"{p}:{t}" for p, t in a.requests)
    if a.kernel in ("sparse-mla", "prefill-indexer", "sparse-mla-prefill"):
        args["case"] = case_name(a)
    return {"kernel": entry, "subcommand": a.kernel, **args, "layout": a.layout}


def aiter_private_dirs(cache_dir):
    """aiter writes beside its package unless told otherwise: at import it makes <aiter>/jit/build (its JIT dir is the
    package's own when writable) and points FlyDSL's runtime cache at <aiter>/jit/flydsl_cache. A runtime unpacked from
    an image is read only to its users, so with --cache-dir prefill-indexer and sparse-mla-prefill give aiter its own:
    AITER_JIT_DIR = DIR/aiter-jit holding symlinks to the image's prebuilt modules (<aiter>/jit/*.so, found without
    importing aiter) and FLYDSL_RUNTIME_CACHE_DIR = DIR/flydsl-runtime (empty: FlyDSL compiles what the run needs there,
    not a copy of the image's 200 MB cache). aiter's Triton kernels build Triton's launcher with the image's gcc, which
    looks for the image's multiarch Python headers in the host's /usr/include: a runtime prepared before
    prepare_runtime.py wrote its include shim has none on CPATH, so with RT_ROOTFS set and no shim on CPATH one is built
    below DIR (prepare_runtime.build_include_shim) and put first on CPATH. Returns the variables (empty without a cache
    dir or an aiter package)."""
    import importlib.util
    if not cache_dir:
        return {}
    spec = importlib.util.find_spec("aiter")
    if spec is None or not spec.submodule_search_locations:
        return {}
    jit = os.path.join(list(spec.submodule_search_locations)[0], "jit")
    d = os.path.abspath(cache_dir)
    own, fly = os.path.join(d, "aiter-jit"), os.path.join(d, "flydsl-runtime")
    os.makedirs(own, exist_ok=True)
    for name in os.listdir(jit):
        link = os.path.join(own, name)
        if name.endswith(".so") and not os.path.lexists(link):
            os.symlink(os.path.join(jit, name), link)
    os.makedirs(fly, exist_ok=True)
    env = {"AITER_JIT_DIR": own, "FLYDSL_RUNTIME_CACHE_DIR": fly}
    rootfs = os.environ.get("RT_ROOTFS")
    cpath = os.environ.get("CPATH", "")
    if rootfs and "include-shim" not in cpath:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "serving"))
        from pathlib import Path
        from prepare_runtime import build_include_shim
        if build_include_shim(Path(rootfs), Path(d)):
            env["CPATH"] = os.path.join(d, "include-shim") + (":" + cpath if cpath else "")
    return env


def cache_env(cache_dir):
    """The variables --cache-dir sets (before torch and amd_kernels are imported)."""
    if not cache_dir:
        return {}
    d = os.path.abspath(cache_dir)
    return {"HOME": d, "XDG_CACHE_HOME": os.path.join(d, ".cache"),
            "FLYDSL_AUTOTUNE_CACHE_DIR": os.path.join(d, "flydsl-autotune"), "TRITON_CACHE_DIR": os.path.join(d, "triton")}


# -------------------------------------------------------------------------------------------------------- GPU

def sparse_mla_call(a, torch, dev):
    from amd_kernels.attention import sparse_mla_decode
    g = torch.Generator(device=dev).manual_seed(a.seed)
    R, Q, L = a.requests, a.rows_per_request, a.layout
    T, live = L["rows"], L["live_rows"]

    def fit(x, fill):
        """Rows past the live ones set to fill, then cut or padded to the launched rows."""
        x = x.clone()
        x[live:] = fill
        if T <= x.shape[0]:
            return x[:T].contiguous()
        return torch.cat((x, x.new_full((T - x.shape[0], *x.shape[1:]), fill)))

    req = fit(torch.arange(R, device=dev).repeat_interleave(Q), 0)
    pos = fit((a.context - Q + torch.arange(Q, device=dev)).repeat(R), 0)
    is_live = torch.arange(T, device=dev) < live

    def fp8(shape):
        out = torch.empty(shape, dtype=torch.float8_e4m3fn, device=dev)
        flat = out.view(-1)
        step = 1 << 26
        for s in range(0, flat.numel(), step):
            n = min(step, flat.numel() - s)
            flat[s:s + n] = torch.randn(n, device=dev, generator=g).to(torch.float8_e4m3fn)
        return out

    ring, hist = L["ring_rows"], L["history_rows"]
    main_cache = fp8((L["main_cache_pages"], a.block, HEAD_DIM))
    swa_len = (pos + 1).clamp_max(a.window) * is_live
    col = torch.arange(a.window, device=dev)
    wpos = (pos - swa_len + 1)[:, None] + col[None, :]
    main_idx = req[:, None] * ring + wpos.remainder(ring)
    main_indices = main_idx[col[None, :] < swa_len[:, None]].to(torch.int32).contiguous()
    main_indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
    main_indptr[1:] = torch.cumsum(swa_len, 0).to(torch.int32)
    extra_cache = extra_indptr = extra_indices = None
    if a.ratio:
        extra_cache = fp8((L["extra_cache_pages"], a.block, HEAD_DIM))
        visible = (pos + 1) // a.ratio
        lens = visible.clamp_max(a.topk) * is_live
        sc = torch.arange(a.topk, dtype=torch.int64, device=dev)
        rows = sc[None, :] * visible[:, None] // lens.clamp_min(1)[:, None]  # spread_rows, every row at once
        keep = sc[None, :] < lens[:, None]
        extra_indices = (rows + (req * hist)[:, None])[keep].to(torch.int32).contiguous()
        extra_indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
        extra_indptr[1:] = torch.cumsum(lens, 0).to(torch.int32)
    assert main_indices.numel() == L["main_indices"]
    assert (extra_indices.numel() if a.ratio else 0) == L["extra_indices"]
    q = fp8((T, HEADS, HEAD_DIM))
    sink = torch.randn(HEADS, device=dev, generator=g, dtype=torch.float32)
    one = torch.ones(1, device=dev, dtype=torch.float32)
    cos_sin = torch.randn((a.context, 64), device=dev, generator=g, dtype=torch.float32)
    out_codes = torch.empty((T, HEADS * HEAD_DIM), dtype=torch.uint8, device=dev)
    out_scales = torch.empty((T, HEADS * HEAD_DIM // 32), dtype=torch.uint8, device=dev)
    args = (q, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices, sink,
            HEAD_DIM ** -0.5, one, one, pos, cos_sin, out_codes, out_scales)
    return lambda: sparse_mla_decode(*args)


def sparse_mla_prefill_call(a, torch, dev):
    """vLLM's prefill call (_plain_fp8_sparse_mla) on a step of a.requests; see the header."""
    from aiter.ops.triton.attention.sparse_mla import sparse_mla_fwd
    g = torch.Generator(device=dev).manual_seed(a.seed)
    L, B = a.layout, a.block
    pool = torch.empty(int(a.pool_gib * 2**30), dtype=torch.uint8, device=dev)
    main_bytes, extra_bytes = L["main_cache_bytes"], L["extra_cache_bytes"]

    def fill(t):
        flat = t.view(-1)
        step = 1 << 26
        for s in range(0, flat.numel(), step):
            n = min(step, flat.numel() - s)
            flat[s:s + n] = torch.randn(n, device=dev, generator=g).to(torch.float8_e4m3fn).view(torch.uint8)

    main_cache = pool[:main_bytes].view(-1, B, HEAD_DIM)
    fill(main_cache)
    main_cache = main_cache.view(torch.float8_e4m3fn)
    extra_cache = None
    if a.ratio:
        off = (pool.numel() - extra_bytes) // HEAD_DIM * HEAD_DIM  # at the pool's end: past 2 GiB
        extra_cache = pool[off:off + extra_bytes].view(-1, B, HEAD_DIM)
        fill(extra_cache)
        extra_cache = extra_cache.view(torch.float8_e4m3fn)
    main_idx, main_len, extra_idx, extra_len = [], [], [], []
    swa_base = hist_base = 0
    for (prefix, tokens), swa_rows, hist_rows in zip(a.requests, L["swa_rows"], L["history_rows"]):
        begin = max(0, prefix - a.window + 1)
        pos = torch.arange(prefix, prefix + tokens, device=dev)
        wl = (pos + 1).clamp_max(a.window)
        col = torch.arange(a.window, device=dev)
        rows = (pos - wl + 1)[:, None] + col[None, :]
        main_idx.append((swa_base + rows - begin)[col[None, :] < wl[:, None]])
        main_len.append(wl)
        if a.ratio:
            visible = (pos + 1) // a.ratio
            if a.selection == "shared":
                visible = visible[:1].expand_as(visible)
            lens = visible.clamp_max(a.topk)
            sc = torch.arange(a.topk, device=dev)
            sel = sc[None, :] * visible[:, None] // lens.clamp_min(1)[:, None]  # spread_rows
            extra_idx.append((hist_base + sel)[sc[None, :] < lens[:, None]])
            extra_len.append(lens)
        swa_base += swa_rows
        hist_base += hist_rows

    def ragged(idx, lens):
        indptr = torch.zeros(L["tokens"] + 1, dtype=torch.int32, device=dev)
        indptr[1:] = torch.cumsum(torch.cat(lens), 0).to(torch.int32)
        return indptr, torch.cat(idx).to(torch.int32).contiguous()

    main_indptr, main_indices = ragged(main_idx, main_len)
    extra_indptr = extra_indices = None
    if a.ratio:
        extra_indptr, extra_indices = ragged(extra_idx, extra_len)
    assert main_indices.numel() == L["main_indices"]
    assert (extra_indices.numel() if a.ratio else 0) == L["extra_indices"]
    T = L["tokens"]
    q = torch.randn((T, HEADS, HEAD_DIM), device=dev, generator=g).to(
        torch.bfloat16 if a.q_dtype == "bf16" else torch.float8_e4m3fn)
    sink = torch.randn(HEADS, device=dev, generator=g, dtype=torch.float32)
    one = torch.ones(1, device=dev, dtype=torch.float32)
    out = torch.empty((T, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=dev)

    def call():
        sparse_mla_fwd(q, main_cache, main_indptr, main_indices, HEAD_DIM ** -0.5, kv_scale=one,
                       kv_lora_rank=HEAD_DIM, qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8",
                       q_scale=one, out=out, attn_sink=sink, extra_kv=extra_cache, extra_indptr=extra_indptr,
                       extra_indices=extra_indices)
    return call


def indexer_call(a, torch, dev):
    from amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 import (host, indexer_block_scores,
                                                                     indexer_candidate_topk, indexer_topk,
                                                                     random_inputs)
    lengths = a.entries_list or [a.entries] * a.requests
    q, qs, w, cache, bt, ends = random_inputs(lengths, a.next_n, a.page_entries, dev, seed=a.seed)
    rows = q.shape[0]
    assert rows == a.layout["rows"]
    out = torch.empty(rows, INDEXER_TOPK, dtype=torch.int32, device=dev)
    cand = torch.empty(rows, INDEXER_CANDIDATES, dtype=torch.int32, device=dev)
    if a.mode in ("consumer", "consumer-scores"):
        indexer_topk(q, qs, w, cache, bt, ends, out, next_n=a.next_n, max_ctx=a.max_ctx, candidates_out=cand)
        torch.cuda.synchronize()
    if a.mode == "consumer-scores":  # the scorer _select_from_candidates launches (min_end 0: every row)
        logits = host._workspace(q.device, rows, INDEXER_CANDIDATES * host.BLOCK, True)  # tokens per block
        exe = host._cand_logits_exe(a.next_n, a.page_entries, 0, INDEXER_CANDIDATES)

    def call():
        if a.mode == "dense":
            indexer_topk(q, qs, w, cache, bt, ends, out, next_n=a.next_n, max_ctx=a.max_ctx)
        elif a.mode == "source":
            indexer_topk(q, qs, w, cache, bt, ends, out, next_n=a.next_n, max_ctx=a.max_ctx, candidates_out=cand)
        elif a.mode == "walk":
            indexer_block_scores(q, qs, w, cache, bt, ends, next_n=a.next_n, max_ctx=a.max_ctx)
        elif a.mode == "consumer-scores":
            host._run(exe, q.data_ptr(), qs.data_ptr(), w.data_ptr(), cache.data_ptr(), bt.data_ptr(),
                      ends.data_ptr(), cand.data_ptr(), logits.data_ptr(), cache.stride(0), bt.stride(0),
                      logits.stride(0), rows, torch.cuda.current_stream())
        else:
            indexer_candidate_topk(q, qs, w, cache, bt, ends, cand, out, next_n=a.next_n, max_ctx=a.max_ctx)
    return call


def prefill_indexer_call(a, torch, dev):
    """vLLM's _dense_prefill for one request's chunk, cut into launches of layout["rows_per_launch"] rows as
    split_prefill_chunks cuts a request wider than the logits budget (module docstring, prefill-indexer). --part
    topk runs every launch's top-k over one logits buffer that one untimed scorer launch filled for all its rows to
    the full width (row bounds = width, so every column a launch's top-k reads holds a score; with --source the
    block maxima likewise), timed after an L2 flush: the select alone, its input read from memory."""
    from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa
    from aiter.ops.topk import top_k_per_row_decode
    L = a.layout
    T, width, page, pages, step = L["rows"], L["width"], L["page_entries"], L["pages"], L["rows_per_launch"]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    heads, dim = 32, 128

    def rbytes(shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, device=dev, dtype=torch.int32, generator=g).to(torch.uint8)

    q = rbytes((T, heads, dim // 2))
    q_scale = rbytes((T, heads, dim // 32), 124, 128)            # e8m0 2^-3 .. 2^0
    weights = torch.randn((T, heads), device=dev, generator=g, dtype=torch.float32)
    # [pages, page entries, 1, 64 B values + 4 B scales], values then scales within a page (pa._split_cache)
    flat = torch.empty((pages, page * (dim // 2 + dim // 32)), dtype=torch.uint8, device=dev)
    flat[:, :page * dim // 2] = rbytes((pages, page * dim // 2))
    flat[:, page * dim // 2:] = rbytes((pages, page * dim // 32), 124, 128)
    kv = flat.view(pages, page, 1, dim // 2 + dim // 32)
    block_table = torch.randperm(pages, device=dev, generator=g).to(torch.int32)[None, :].contiguous()
    context_lens = torch.tensor([width], dtype=torch.int32, device=dev)
    row_ends = ((a.start + torch.arange(T, device=dev) + 1) // a.ratio).to(torch.int32)
    logits = torch.empty((step, width), dtype=torch.float32, device=dev)
    out = torch.empty((T, a.topk), dtype=torch.int32, device=dev)
    pieces = [(lo, min(lo + step, T)) for lo in range(0, T, step)]
    qsl = {n: torch.tensor([0, n], dtype=torch.int32, device=dev) for n in {hi - lo for lo, hi in pieces}}
    scores = block_ends = cand = None
    if a.source:
        scores = torch.empty((step, L["block_width"]), dtype=torch.float32, device=dev)
        block_ends = ((row_ends + 7) // 8).to(torch.int32)
        cand = torch.empty((T, INDEXER_CANDIDATES), dtype=torch.int32, device=dev)

    def vtopk(x, lengths, dst, k):   # vLLM's _topk (rocm_paged_mxfp4_indexer.py)
        rows = x.shape[0]
        if x.shape[1] >= k and not (rows < 128 and k < 2048):
            top_k_per_row_decode(x, 1, lengths.reshape(-1), dst, rows, x.stride(0), x.stride(1), k=k)
        else:
            import vllm._C  # noqa: F401
            import vllm._C_stable_libtorch  # noqa: F401  (registers torch.ops._C.top_k_per_row_decode)
            torch.ops._C.top_k_per_row_decode(x, 1, lengths, dst, rows, x.stride(0), x.stride(1), k)

    def scores_call(lo, hi, ends=None):
        n = hi - lo
        extra = {} if scores is None else dict(calc_block_scores=True, block_scores=scores[:n], candidate_block_size=8)
        pa.paged_mxfp4_mqa_logits(q[lo:hi], q_scale[lo:hi], kv, weights[lo:hi], context_lens, block_table, width,
                                  out_logits=logits[:n], clean_logits=False,
                                  row_ends=row_ends[lo:hi] if ends is None else ends,
                                  query_start_loc=qsl[n], **extra)

    def topk_call(lo, hi):
        n = hi - lo
        if scores is not None:
            vtopk(scores[:n], block_ends[lo:hi], cand[lo:hi], INDEXER_CANDIDATES)
        vtopk(logits[:n], row_ends[lo:hi], out[lo:hi], a.topk)

    if a.part == "topk":
        full = torch.full((step,), width, dtype=torch.int32, device=dev)
        qsl.setdefault(step, torch.tensor([0, step], dtype=torch.int32, device=dev))
        scores_call(0, step, full)  # every row scored to the full width: no unwritten column is read
        torch.cuda.synchronize()
        return lambda: [topk_call(lo, hi) for lo, hi in pieces]
    if a.part == "logits":
        return lambda: [scores_call(lo, hi) for lo, hi in pieces]
    return lambda: [(scores_call(lo, hi), topk_call(lo, hi)) for lo, hi in pieces]


def time_one(a, torch, dev, dist_timing):
    """One case of a: its call, --warmup eager calls, then graph replays (a prefill-indexer call that cannot be
    captured runs eagerly, and its "timing" says so); the result dict."""
    call = (sparse_mla_call(a, torch, dev) if a.kernel == "sparse-mla" else
            sparse_mla_prefill_call(a, torch, dev) if a.kernel == "sparse-mla-prefill" else
            prefill_indexer_call(a, torch, dev) if a.kernel == "prefill-indexer" else indexer_call(a, torch, dev))
    flush = dist_timing.l2_flush(a.flush_mib << 20)
    for _ in range(a.warmup):
        flush()
        call()
    timing = "graph replay, L2 flush before each, CUDA/HIP events"
    try:
        graph = dist_timing.graph_capture(call)
        replay = graph.replay
    except Exception as error:  # noqa: BLE001 - a launcher that cannot be captured is timed eagerly, and said so
        if a.kernel != "prefill-indexer":
            raise
        torch.cuda.synchronize()
        replay = call
        timing = f"eager calls (graph capture failed: {type(error).__name__}), L2 flush before each, CUDA/HIP events"
    samples = dist_timing.time_calls(replay, a.samples, before=flush)
    try:
        from importlib.metadata import version
        ak = version("amd_kernels")
    except Exception as error:  # noqa: BLE001 - record, never fail a measurement on metadata
        ak = f"unknown ({type(error).__name__})"
    try:
        from importlib.metadata import version
        aiter_version = version("amd-aiter")
    except Exception as error:  # noqa: BLE001 - record, never fail a measurement on metadata
        aiter_version = f"unknown ({type(error).__name__})"
    return {**describe(a), "timing": timing,
            "runtime": {**dist_timing.runtime_versions(), "amd_kernels": ak, "aiter": aiter_version,
                        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES")},
            **dist_timing.samples_us(samples)}


def main(argv=None):
    """One JSON object a case; prefill-indexer with several --start or --part values times each (starts outer,
    parts inner) in this process, prints one line a case and writes --out as a JSON list of them (one case: the
    object itself), which numerics/range_compare.py reads whatever the file's suffix."""
    a = parse_args(argv)
    os.environ.update(cache_env(a.cache_dir))
    if a.kernel in ("prefill-indexer", "sparse-mla-prefill"):
        os.environ.update(aiter_private_dirs(a.cache_dir))
    sys.path.insert(0, PROFILING)
    import dist_timing
    import torch
    dev = torch.device("cuda")
    cases = ([(s, p) for s in a.starts for p in a.parts] if a.kernel == "prefill-indexer" else [None])
    lines = []
    for case in cases:
        if case is not None:
            a.start, a.part = case
            a.layout = a.layouts[a.start]
        lines.append(json.dumps(time_one(a, torch, dev, dist_timing)))
        print(lines[-1], flush=True)
        if len(cases) > 1:
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as fh:
            fh.write((lines[0] if len(lines) == 1 else "[" + ",\n".join(lines) + "]") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
