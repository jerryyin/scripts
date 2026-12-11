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
    a = ap.parse_args(argv)
    if a.samples < 1 or a.warmup < 0 or a.flush_mib < 0:
        ap.error("--samples >= 1, --warmup >= 0, --flush-mib >= 0")
    if a.kernel == "indexer" and a.entries_list is not None:
        a.requests = len(a.entries_list)
    try:
        a.layout = (mla_layout(a.requests, a.rows_per_request, a.context, a.ratio, a.window, a.topk, a.block,
                               a.live_rows, a.launched_rows)
                    if a.kernel == "sparse-mla" else
                    indexer_layout(a.requests, a.next_n, a.entries_list or a.entries, a.max_ctx, a.page_entries))
    except ValueError as e:
        ap.error(str(e))
    return a


def case_name(a) -> str:
    """The sparse-mla shape as one key: r<ratio>-l<live rows>-q<launched rows>."""
    return f"r{a.ratio}-l{a.layout['live_rows']}-q{a.layout['rows']}"


def describe(a) -> dict:
    """The result JSON's head: "kernel" the amd_kernels entry timed (the indexer's with its --mode), "subcommand"
    the subcommand, the arguments (but --out, --cache-dir), "case" for sparse-mla, and the layout. The subcommand's
    argparse key is also named "kernel"; it goes under "subcommand" so it does not overwrite the entry."""
    entry = ("amd_kernels.attention.sparse_mla_decode" if a.kernel == "sparse-mla" else
             f"amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 ({a.mode})")
    args = {k: v for k, v in vars(a).items() if k not in ("kernel", "out", "cache_dir", "layout")}
    if a.kernel == "sparse-mla":
        args["case"] = case_name(a)
    return {"kernel": entry, "subcommand": a.kernel, **args, "layout": a.layout}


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


def main(argv=None):
    a = parse_args(argv)
    os.environ.update(cache_env(a.cache_dir))
    sys.path.insert(0, PROFILING)
    import dist_timing
    import torch
    dev = torch.device("cuda")
    call = sparse_mla_call(a, torch, dev) if a.kernel == "sparse-mla" else indexer_call(a, torch, dev)
    flush = dist_timing.l2_flush(a.flush_mib << 20)
    for _ in range(a.warmup):
        flush()
        call()
    graph = dist_timing.graph_capture(call)
    samples = dist_timing.time_calls(graph.replay, a.samples, before=flush)
    try:
        from importlib.metadata import version
        ak = version("amd_kernels")
    except Exception as error:  # noqa: BLE001 - record, never fail a measurement on metadata
        ak = f"unknown ({type(error).__name__})"
    res = {**describe(a), "timing": "graph replay, L2 flush before each, CUDA/HIP events",
           "runtime": {**dist_timing.runtime_versions(), "amd_kernels": ak,
                       "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES")},
           **dist_timing.samples_us(samples)}
    text = json.dumps(res)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
