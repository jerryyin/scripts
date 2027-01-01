#!/usr/bin/env python3
"""Time vLLM's ROCm DeepSeek V4.1 kernels (the `amd_kernels` package its image ships) alone on one GPU.

The routes are those of the image InferenceX 04b7240 pins for vLLM's DeepSeek V4.1 Flash MI355X DEP8 entry,
vllm/vllm-openai-rocm:nightly-124544149d2b97548cbac09ded95dbe51da9255f, digest
sha256:fa6a0f2be0cde031fd4969c6df9538cc35804bcb0de27a9e4c4587aff61a566d (vLLM 0.36.0rc1.dev217, amd_kernels
20261215.1+4e5d7fd, aiter 0.1.31.post1), served at DEP8 C=1024 with every amd_kernels route on (kernel-config
amd_kernels.enabled), indexer_sparse_logits, block size 128, max model length 1,048,576, an FP8 E4M3 KV cache and
DSpark (6 rows a request). Its routes are vllm/model_executor/amd_kernels_routes.py
(AmdKernelsRoutes: a route is on unless disabled; the op's own `<op>_blocker` / `prepare_<op>` decides the shapes) and
vllm/models/deepseek_v41/amd/akr_*.py (akr_routes.py: a route serves decode-sized steps of 1-MAX_ROWS = 1,024 rows; a
prompt-carrying step keeps the stock kernels). The earlier image 656af39d's akr_kernels.py, akr_config.py and
akr_eplb.py are gone. Per subcommand, what that image serves at DEP8 C=1024 (decode steps of 426-570 rows a rank, p10
to p90, at most 762, in TokenSpeed's served hours: r1-shapes) and what the bench times:
  sparse-mla          route sparse_mla (akr_mla.sparse_mla_decode -> amd_kernels.attention.sparse_mla_decode, whose
                      blocker takes 1-768 rows); above 768 rows aiter's sparse_mla_fwd with the inverse-RoPE + MXFP8
                      store. Timed: sparse_mla_decode (--contexts-list: a step's per-request contexts). Not timed:
                      the writer (route rope_insert, amd_kernels.attention.rope_fp8_kv_insert).
  sparse-mla-prefill  aiter's sparse_mla_fwd through _plain_fp8_sparse_mla, with inv_rope_positions and out_mxfp8 on
                      gfx950 (rocm.py _alloc_attn_out). Timed: that call with --store mxfp8 (the BF16 store, the
                      default, is the call without the epilogue).
  indexer             route indexer (akr_indexer._run_decode -> amd_kernels.indexer.prepare_mxfp4_indexer_topk:
                      indexer_mxfp4_h32_d128_top512 indexer_topk / indexer_candidate_topk with ragged= slot lists and
                      the shared scores= workspace) at 1-768 decode rows (dense layers with rows longer than 262,144
                      entries from 128 rows); above, aiter's paged_mxfp4_mqa_logits + _topk (stock decode). Timed: the
                      entries (--ragged: the route's call). Not timed: the stock decode path, the query's
                      fused_indexer_q_rope_quant.
  prefill-indexer     stock: v1/attention/ops/rocm_paged_mxfp4_indexer.py _dense_prefill over vLLM's chunks, and for
                      the candidate consumers (indexer_sparse_logits) _gather_prefill on chunks 1.5 pools wide.
                      Timed: one request's chunk, a step (--requests) and the consumer (--consumer).
  wo-a                route wo_a (akr_mla.wo_a -> amd_kernels.gemm.prepare_mxfp8_grouped_gemm, MXFP8 out) at 1-1,024
                      rows; route wo_b replaces wo_a's MXFP8 epilogue + AITER's wo_b with wo_a's BF16 output + the
                      dense entry from 769 rows (WO_B_MIN_ROWS); above 1,024 rows rocm_mxfp8_wo_a_bmm. Timed:
                      wo_a only ("served" selects grouped-mxfp8 through 1,024), never the wo_b multiply.
  o-proj              rocm.py _o_proj with wo_a and wo_b enabled, TP=1, no codes request or reduce-scatter.
                      Timed: synthetic inverse-rotated MXFP8 input through BF16 wo_b. At 65-768 rows grouped
                      MXFP8 feeds AITER. At 769-1,024 eligible rows grouped BF16 feeds the prepared dense entry
                      including shuffled quantization. Excludes attention, rotation and input quantization.
                      Refuses possible fused mhc_wo_b rows (1-64) and non-decode sizes.
  dense-gemm          route dense_gemm (akr_attn.dense_gemm / indexer_wq_b -> akr_routes.mxfp8_linear ->
                      prepare_mxfp8_linear on the stock linear's preshuffled weight) and wq_b, where the prepared
                      linear's blocker (_rows_blocker) takes the rows; else AITER's stock GEMM. Timed: the stock call
                      (aiter) and the entry (akr-linear, akr-gemm), "akr_blocker" the route's answer.
  router              route router (akr_moe.router_topk -> amd_kernels.moe.prepare_router_topk, the shuffled gate) at
                      1-1,024 rows; above, the stock gate GEMM and topk_hash_softplus_sqrt; the replica choice is
                      vLLM's EPLB (lpt_2d, 8 redundant experts: eplb_map_and_record). Timed: both, gemm, topk,
                      torch-mm, prompt-topk; remap needs image 656af39d's akr_eplb.py and exits 2 here. Not timed:
                      eplb_map_and_record.
  mhc                 route mhc_seam (akr_mhc.AkrMhc -> amd_kernels.norm.mhc_post_pre_rmsnorm, whose blocker takes
                      1-288 and 513-720 rows, any rows up to 4,096 with the DSpark aux mean); else aiter's mega mHC
                      (_aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8). Timed: seam and mega. Not timed: the
                      fused routes mhc_wo_b / mhc_ffn (prepare_mxfp8_postmix_gemm + mhc_gate_finish) and mhc_tail.
The image ships amd_kernels without its benchmark scripts; this times its entries:

  amd_kernels_bench.py sparse-mla [--requests 83] [--rows-per-request 6] [--context 196608 | --contexts-list L]
                       [--ratio 2] [--window 128] [--topk 512] [--block 64] [--live-rows L] [--launched-rows N]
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
      reads the --out files of several runs concatenated as JSON Lines). --contexts-list (a comma list or a JSON
      list file, as indexer's --entries-list; it sets --requests) gives request i the i-th context: its rows'
      positions, window and selected rows and its own compressed history (placed after the earlier requests'), so a
      decode step with the served context distribution is timed; the layout then holds "contexts", per-request
      "history_rows" and per-row lists a request, and the case ends in -cmean<mean context>. --check
      (SPARSE_MLA_CHECK_RULE) checks one call's output, before timing, against amd_kernels' own reference
      (sparse_mla_decode_fp8kv_h64_d512_rot64/reference.py): the fp64 attention of each live row over its listed keys
      and the sink, the inverse RoPE, then the cosine of the kernel's dequantized MXFP8 row to it (passed when the
      smallest is at least the package's COS_MIN, 0.9999) and the fraction of codes and scale bytes equal to the
      reference's own MXFP8 quantization; "check" holds them (or "error" when the reference cannot run).
  amd_kernels_bench.py sparse-mla-prefill --requests PREFIX:TOKENS[,PREFIX:TOKENS...] [--ratio 2] [--window 128]
                       [--topk 512] [--block 64] [--pool-gib 2.5] [--selection spread|shared] [--q-dtype fp8|bf16]
                       [--store bf16|mxfp8] [common options]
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
      --store mxfp8 is the store image fa6a0f2b serves on gfx950 (rocm.py _alloc_attn_out: the attention output is
      wo_a's MXFP8 input): inv_rope_positions (each query's position) with a [max position, 64] FP32 cos/sin table
      and out_mxfp8 (E4M3 [T, 32768], E8M0 [T, 1024]) in place of out, so the launch rotates and quantizes in its
      store; the case ends in -mxfp8. The default, bf16, is the call without that epilogue.
      --ratio 0 is an SWA-only layer (no extra list). Both caches are views of one --pool-gib GiB allocation (the
      compressed one placed at its end) under one scale, as vLLM's KV pool is: aiter then reads both lists in one
      loop with 64-bit addressing (ADDR64), the kernel vLLM's trace shows
      (_sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_1_HEAD_BLOCKS_1). The JSON's "case" is
      p<ratio>-t<tokens>-n<requests>[-shared][-qbf16] and its runtime names aiter's version. With --cache-dir aiter's
      JIT dir and FlyDSL runtime cache go below it (aiter_private_dirs, as for prefill-indexer).
  amd_kernels_bench.py indexer --mode dense|source|consumer|walk|consumer-scores (--entries N | --entries-list L)
                       --max-ctx N [--requests 83] [--next-n 6] [--page-entries 64|128] [--ragged] [common options]
      amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 (MXFP4, 32 heads x 128, top-512) on the package's own
      random_inputs, every request at N compressed index entries (--entries-list: request i at the i-th of a comma
      list or a JSON list file of entries, which sets --requests), --page-entries entries a page (vLLM serves 64 at
      compression ratio 2, 128 at ratio 1), --max-ctx the launch's static bound (vLLM's: max model length //
      compression ratio): dense = indexer_topk, source = indexer_topk with the 2,048 candidate blocks written,
      consumer = indexer_candidate_topk on a source call's candidates, walk = indexer_block_scores (the dense and
      source layers' block-maxima walk alone), consumer-scores = the consumer's candidate scorer
      (kernel_cand_logits) alone, as the consumer launches it. --ragged (dense, source, consumer; 1-768 rows) is the
      call image fa6a0f2b's indexer route makes (akr_indexer._run_decode): ragged= slot lists for the sparse attention
      (mxfp4_indexer_ragged over [1,024 x 512] slots, indptr and lens sliced to the rows, every row valid, the index
      block table and --page-entries as the slot table and page) and, dense and source, scores= one shared
      [1,024, mxfp4_indexer_scores_cols(max_ctx)] FP32 workspace (None on the token path).
  amd_kernels_bench.py prefill-indexer (--chunk C --start S | --requests PREFIX:TOKENS[,...]) [--ratio 2]
                       [--page-entries 64|128] [--part logits|topk|both|pool] [--source | --consumer [--gather off]]
                       [--topk 512] [common options]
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
      a case). Random MXFP4 bytes with e8m0 scales near 1 (no reference for the logits; --check-rows N compares the
      top-k selections with torch.topk over the logits the launch wrote: PREFILL_INDEXER_CHECK_RULE). The JSON's "case"
      names the shape r<ratio>-c<chunk>-s<start>[-source] and "layout" its sizes (indexer_prefill_layout: rows,
      logits width, pages, keys scored = sum of row_ends, rows a launch within --logits-mb [512,
      VLLM_SPARSE_INDEXER_MAX_LOGITS_MB as served], launches). With --cache-dir aiter's JIT dir and FlyDSL runtime
      cache go below it too (aiter_private_dirs), so the image's package is never written.
      --requests PREFIX:TOKENS,... (as sparse-mla-prefill takes) is a prefill step of several requests: vLLM's
      split_prefill_chunks over them (prefill_step_chunks: requests join a chunk in order while its rows fit the
      logits budget at its widest context, a request too wide is cut on its rows), each chunk one varlen launch over
      its requests (query_start_loc, each request's context (PREFIX + TOKENS) // ratio and block-table row; logits
      [rows, widest context]) and _topk over its rows (prefill_indexer_step_call); one request gives the --chunk /
      --start layout's launches. --consumer is a candidate-consumer layer with indexer_sparse_logits on (InferenceX
      04b7240's DEP8 recipe): a chunk at least GATHER_MIN_CUT_PREFILL = 1.5 pools (2,048 candidate blocks x 8 =
      16,384 columns) wide gathers: its request's rows (joined across the chunks that cut them, at most --logits-mb
      // (4 x 16,384) rows a launch, plan_gather_launches) run aiter's build_candidate_gather (the pool, built once a
      launch for every consumer layer: --part pool times it alone), paged_mxfp4_mqa_logits(use_gather=True) over
      the pool and vLLM's _compact_topk; narrower chunks run the dense launch, vLLM's apply_candidate_mask (part of
      the logits part) and _topk. The source's candidates are spread_candidates (min(blocks, 2,048) block ids spread
      over each row's visible blocks). --gather off is indexer_sparse_logits off (dense + mask only). Their layout
      (indexer_prefill_step_layout) lists the chunks and gather launches with the top-k kernel each takes
      (VLLM_TOPK_RULE, checked against the image's _topk; compact_topk_kernel); the case is
      r<ratio>-t<tokens>-n<requests>[-source|-consumer][-nogather] (--chunk/--start: r<ratio>-c<chunk>-s<start>...).
      --check-rows takes the one-request dense mode only.
  amd_kernels_bench.py wo-a --rows M[,M...] [--part SEQ[,SEQ...]] [--timing graph|eager[,...]] [--check]
                       [common options]
      DeepSeek V4.1's grouped wo_a at attention DP (8 groups x K 4,096 -> N 1,024 a rank, E4M3 weight with the
      checkpoint's 32 x 32 E8M0 block scales, AITER's (16, 16) preshuffle as vLLM keeps it) as vLLM's ROCm model
      runs it (models/deepseek_v41/amd/rocm.py DeepseekV41ROCMAiterMLAAttention._o_proj): its input arrives as
      MXFP8 codes and row-major 1 x 32 E8M0 scales from the attention (the sparse-MLA decode reduce or the prefill
      store quantize it), so vLLM launches no input quantize. A SEQ is atoms joined by "+", run in that order on one
      stream, the GEMMs reading the codes the previous input-quant wrote (else the prepared codes):
        grouped-mxfp8  amd_kernels.gemm.mxfp8_grouped_gemm_mxfp8 (mxfp8_grouped_g8_n1024_k4096 with its MXFP8
                       epilogue: codes and scales for wo_b), the wo_a route at 1-1,024 rows (akr_mla.wo_a ->
                       prepare_mxfp8_grouped_gemm, akr_routes.MAX_ROWS);
        grouped-bf16   amd_kernels.gemm.mxfp8_grouped_gemm, BF16 out (route wo_b's, akr_mla.wo_a_wo_b, at 769-1,024
                       rows, before the dense entry on wo_b, which this does not time);
        aiter-bmm      aiter batched_gemm_a8w8_mxscale_bpreshuffle, BF16 out, as rocm_mxfp8_wo_a_bmm runs it above
                       1,024 rows (v1/attention/ops/rocm_aiter_mla_sparse.py _aiter_wo_a_bmm, one chunk below 65,536
                       rows);
        out-quant      vLLM's mxfp8_e4m3_quantize of the previous atom's BF16 [M, 8,192]: wo_b's input quantize
                       above 8 rows (model_executor/kernels/linear/mxfp8/rocm_block32_gemm.py
                       _rocm_mxfp8_block32_gemm_quant_impl);
        input-quant    vLLM's mxfp8_e4m3_quantize of the BF16 input [M, 32,768] (vLLM fuses it upstream; the
                       launch a producer without that fusion would add);
      and "served" (default) selects the wo_a-only sequence: grouped-mxfp8 up to 1,024 rows, aiter-bmm+out-quant
      above. It does not model the preceding wo_a_wo_b decision. Use o-proj for the composed projection.
      --timing graph (default) times graph replays, eager one eager call a sample (vLLM's prompt step runs eagerly
      in the served Mix pass), each after the L2 flush. --check compares each SEQ's output (dequantized when MXFP8)
      with two FP32 references on the same inputs, rounded to BF16: "kernel", the product of the dequantized codes
      the GEMM read and the dequantized weight (amd_kernels' grouped_gemm_reference contract), and "bf16_input", the
      same weight on the BF16 input before its MXFP8 quantization (what a BF16 wo_a computes from that input and
      weight): max abs error, relative L2 and cosine of each, the reference's max abs value. Inputs: x ~ N(0, 1)
      BF16 [M, 32,768], quantized by amd_kernels' reference quantize_mxfp8 (exact, as the producer's epilogue);
      weight codes ~ N(0, 1) cast to E4M3, block exponents uniform in 120..124 (scales 2^-7..2^-3). The JSON (one
      object a rows x part x timing case) names the case w<rows>-<part>-<timing> and its "layout" the work:
      wo_a_layout (FLOPs 2 x M x 8 x 4,096 x 1,024; bytes of the BF16 and the FP8 forms) and its bound at the
      peaks and achievable fractions decode_floor.py uses (--hbm-tbps 8.0 x --hbm-achievable 0.79, --bf16-tflops
      2,516, --fp8-tflops 5,033).
  amd_kernels_bench.py o-proj --rows M[,M...] [common options]
      The standalone output projection on gfx950. Uses wo-a's prepared input and weight and dense-gemm's seeded
      block weight (seed + M) for wo_b. The route record names the actual calls and any preparation or row
      blocker. A declined dense entry leaves grouped codes for AITER. If grouped output itself is declined,
      the stock batched GEMM, row-major quantizer and AITER run. Only the pinned preshuffled layouts are
      supported. Every row is checked before timing against the image's grouped and dense torch references.
      "composed" compares against the independent chain, "wo_b" against the actual intermediate. Only the
      individual entries have published tolerances. A failed stage check leaves the case untimed.
  amd_kernels_bench.py dense-gemm --n N --k K --rows M[,M...] [--entry aiter|akr-linear|akr-gemm]
                       [--check-rows R] [common options]
      One MXFP8 dense projection of vLLM's DeepSeek V4.1 ROCm model (a 32 x 32 block-scaled E4M3 weight [N, K],
      E8M0 block scales [N / 32, K / 32], BF16 out) at each row count M, as the served image calls it:
      aiter (the default) is the stock linear's call, RocmDotScaledMxfp8LinearKernel.apply_weights on a
      QuantizedActivation -> rocm_mxfp8_block32_gemm -> _aiter_gemm: aiter.gemm_a8w8_blockscale_bpreshuffle on
      row-major E4M3 codes [M, K] and E8M0 scales [M, K / 32], the (16, 16)-preshuffled weight and the block
      scales (one call: every DEP8 shape stays below FLYDSL_MAX_BYTES' row chunk), which picks its FlyDSL kernel
      from aiter's tuned table per (M, N, K, "32x32"); the JSON's "aiter_row" names the row picked. akr-linear is
      amd_kernels.gemm.mxfp8_common.gemm.mxfp8_linear on BF16 x [M, K] (its activation quantizer included; the
      dense_gemm route's call for wq_a_wkv on the layer input), akr-gemm is mxfp8_gemm on the row-major codes
      (the route's call on norm_dual's codes, e.g. the indexer wq_b), both on the weight as prepare_mxfp8_linear
      prepares it (preshuffle_mxfp8_weight of the per-row scales); "akr_blocker" is the route's answer
      (akr_linear_blocker: the prepared linear's _rows_blocker in image fa6a0f2b)
      (None: the route serves M; else vLLM runs the stock call). Inputs are seeded: x ~ N(0, 1) BF16, quantized by
      amd_kernels' reference quantize_mxfp8; the weight ~ N(0, 0.02) quantized per 32 x 32 block. Each output is
      checked against amd_kernels' reference (mxfp8_gemm_reference, exact dequantization, FP32 sums, one BF16
      rounding) on its first --check-rows rows (default 1024): "check" holds cos, rel_l2, max_abs and whether it
      meets the package's COS_MIN / REL_L2_MAX. The JSON's "case" is <entry>-m<M>-n<N>-k<K>.
  amd_kernels_bench.py router --rows M[,M...] [--part both|gemm|torch-mm|topk|prompt-topk|remap] [--check-rows R]
                       [--dump DIR] [common options]
      vLLM's DeepSeek V4.1 router gate (bf16 x [M, 5120] @ gate [384, 5120]^T, FP32 logits): both is the
      router route's call (akr_moe.router_topk -> prepare_router_topk's RouterTopk -> amd_kernels.moe.router_topk
      with the load-time shuffled gate, weight_shuffled=True, a padding mask, top 6, scale 1.5: the GEMM launch
      router_gemm_bf16_h5120_e384_* and the top-6 launch), gemm its first launch alone (the package's
      host._gemm_exe at host._tile(M, shuffled), writing the FP32 k-slice partials), torch-mm the stock router
      above the route's 1,024 rows (gate_linear.fp32_router_gemm_dispatch_impl on ROCm: torch.mm(x, W.T,
      out_dtype=float32), hipBLASLt). "check": the logits (gemm: the partials summed; torch-mm: the output)
      against x.float() @ W.float().T (max_abs, rel_l2), and for both the ids' agreement with the package's
      router_topk_reference. The JSON's "case" is router-<part>-m<M>.
      The route after the gate, on seeded FP32 logits N(0, 1) [M, 384] and the bias linspace(-0.05, 0.05) (TokenSpeed's
      moe.topk bench inputs), top 6, renormalized, scale 1.5: topk is the router route's second launch alone
      (router_sqrtsoftplus_top6_e384_s<ksp>_padding, the package's host._topk_exe at host._tile(M, shuffled)'s ksp
      k-slices: the logits in slice 0, zeros in the others, so it reads the served bytes and sums the logits exactly);
      prompt-topk vLLM's stock router top-k above the route's 1,024 rows (fused_topk_bias_router.py
      vllm_topk_softplus_sqrt -> _custom_ops.topk_hash_softplus_sqrt, topkGatingSoftplusSqrt); remap the hashed
      replica choice after the top-k under an expert plan with replicas (akr_eplb.py LayerPerm.remap, _remap_kernel;
      only image 656af39d ships akr_eplb.py: without it remap exits 2 with a message, before any GPU work)
      over seeded distinct logical ids [M, 6] and a seeded plan of 384 + 32 slots (32 seeded experts with a second
      replica, the slots shuffled: remap_plan), salted as layer 5 of EP rank 0 of 8. "check" (topk, prompt-topk):
      the ids against the torch contract (sqrt(softplus), x past 20; the 6 largest score + bias, ties to the lower
      id), rows equal in order, and the weights' largest absolute difference; (remap) the routes equal to
      LayerPerm.remap_reference. --dump DIR writes each case's inputs and outputs once (the check call) as raw
      little-endian files DIR/<case>.<name>.<f32|i32> with DIR/<case>.dump.json naming them (rows, experts, top_k,
      scale; remap: salt, max_replicas, the plan's l2p [384, R] and count tables), which the toolkit's
      tokenspeed/kernel-outputs/dsv41_router_outputs.py reads to run TokenSpeed's kernels on the same inputs.
  amd_kernels_bench.py mhc --rows M[,M...] [--path seam,mega] [--no-quant] [--no-check] [common options]
      DeepSeek V4.1's mHC seam as vLLM's ROCm backend runs it (models/deepseek_v41/amd/akr_mhc.py AkrMhc.pre ->
      amd_kernels.norm.mhc_post_pre_rmsnorm where seam_ok, else _aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8):
      at M rows, 4 streams x 5,120, one launch does the previous sublayer's post-mix into the streams, the gate
      projection fn [24, 20480] FP32, the pre/post/Sinkhorn comb gates (20 rounds), the collapse with the carried
      pre gate and the RMSNorm, and (quant, as served) the layer input's MXFP8 codes and E8M0 bytes. --path seam is
      amd_kernels.norm.mhc_post_pre_rmsnorm (mhc_seam_h5120_*; its blocker (_SEAM_ROWS) serves it at 1-288 and
      513-720 rows, MHC_MAX_ROWS 4,096), mega aiter's mega_mhc (mega_mhc_kernel, out_dtype mxfp8, row-major scales;
      the other rows, the prompt pass's among them); both take the bf16 hi/lo packed fn of their own packer.
      Constants as DeepSeek-V4.1-Flash's config: rms_eps = norm_eps = 1e-20, hc_eps 1e-6, hc_post_mult 2,
      sinkhorn 20. Inputs seeded: streams, sublayer output and norm weight N(0,1) bf16, fn N(0,1) x 0.01, scale
      [0.7, 1.1, 0.5], base N(0,1) x 0.01, post 2 x U(0,1), comb U(0,1) row-normalized, carried pre U(0,1).
      Unless --no-check every output is compared, before timing, with amd_kernels' torch contract
      (norm/mhc_post_pre_rmsnorm_h5120/reference.py, mhc_post_pre_rmsnorm_reference and quantize_mxfp8_reference):
      "check" holds each output's max abs error and min per-row cosine (the contract's tolerance: cosine >=
      0.99999) and the MXFP8 codes' dequantized error against the reference's. The layout (mhc_layout) holds the
      seam's fused HBM bytes. Several --rows and --path run in one process (rows outer), --out a JSON list.
  common: [--samples 30] [--warmup 5] [--seed S] [--flush-mib 512] [--device-time off|profiler] [--cache-dir DIR]
          [--out FILE]
      --flush-mib: the L2 flush before every timed call is 512 MiB by default, while TokenSpeed's benchmark timer
      (tokenspeed_kernel.benchmark) flushes 256 MiB. A comparison with TokenSpeed's kernels passes --flush-mib 256
      (TokenSpeed's size); the default stays 512, which earlier recipes name.
      --device-time profiler (default off): after the event-timed replays, --samples more replays (each after the
      same flush) run under torch.profiler (kineto: the GPU's own kernel records, ROCm's tracer under HIP), and the
      result's "device" holds each kernel's device duration beside the event timing (DEVICE_TIME_RULE): the flush's
      kernels are found by profiling one flush alone first (name and grid) and split the profiled timeline into one
      replay a flush; a replay's "kernel_sum" is the sum of its kernels' durations (no launch or graph gaps),
      "span" its first kernel's start to its last kernel's end, and "kernels" each kernel name's launches a
      replay and p50 / min / max duration over every launch. Graph-replay events time a launch's gaps and the
      replay's own overhead too (about 4 us hid a router GEMM's difference, r3-router): a kernel under about 20 us
      is compared by "device". "device" holds "error" instead when a replay count does not match.

Timing (profiling/dist_timing.py), one path for every subcommand (time_one): --warmup eager calls, each after an L2
flush, then (wo-a --check, o-proj, dense-gemm, router, mhc unless --no-check) one more call whose output is
checked against the reference ("check" in the JSON), then the call captured as a graph
(graph_capture) and --samples replays (wo-a --timing eager: --samples eager calls), each after an untimed
--flush-mib MiB flush (time_calls before=l2_flush()), CUDA/HIP events. A subcommand's comma lists (prefill-indexer
--start/--part; --rows and the variants of the --rows subcommands) are cases timed one after the other in one
process (parse_args' a.cases). It prints (and with --out writes) JSON (describe()): "kernel" the amd_kernels entry
timed (the indexer's with its mode), "subcommand", the arguments, p50 (the sample at rank n // 2), min, max, every
sample (us), the shape and the runtime (torch, HIP, amd_kernels version, HIP_VISIBLE_DEVICES,
HIP_FORCE_DEV_KERNARG). --cache-dir points HOME, XDG_CACHE_HOME, FLYDSL_AUTOTUNE_CACHE_DIR and TRITON_CACHE_DIR
below DIR before torch or amd_kernels is imported (FlyDSL compiles and autotunes into HOME's caches); without it the
environment's values are used. Run it with the image runtime's Python (serving/prepare_runtime.py --kind image
--engine vllm unpacks one; source its runtime.env and use $RT_PYTHON) on a leased GPU. Argument parsing and the
shape arithmetic need no GPU, torch or amd_kernels (test_amd_kernels_bench.py).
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


SUBCOMMANDS = ("sparse-mla", "sparse-mla-prefill", "indexer", "prefill-indexer", "wo-a", "o-proj", "dense-gemm",
               "router", "mhc")


def served_route(name: str) -> str:
    """The module docstring's line for subcommand `name` under "Per subcommand": what image fa6a0f2b serves at DEP8
    C=1024 and what the bench times (its --help description)."""
    table = __doc__.split("what the bench times:\n", 1)[1].split("\nThe image ships", 1)[0].splitlines()
    out, keep = [], False
    for line in table:
        head = line[2:22].strip() if line.startswith("  ") and not line.startswith("   ") else None
        if head:
            keep = head == name
        if keep:
            out.append(line[22:].strip())
    if not out:
        raise KeyError(name)
    return " ".join(out)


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


def mla_layout(requests: int, rows_per_request: int, context, ratio: int, window: int, topk: int,
               block: int, live_rows=None, launched_rows=None) -> dict:
    """Every size of the sparse-mla call: rows (launched; live), ring and history rows per request, cache pages,
    the window and selected rows per decode row of a request and in total over the live rows, and the bytes of q
    and the two E4M3 caches. Ratio 0: no extra list (SWA-only). ``context`` one count for every request, or a list
    of one a request (--contexts-list: "contexts" is added, and "history_rows", "window_rows_per_row" and
    "selected_rows_per_row" hold one entry a request, each a list for the per-row ones)."""
    per = list(context) if isinstance(context, (list, tuple)) else None
    ctxs = per if per is not None else [context]
    if per is not None and len(per) != requests:
        raise ValueError("--contexts-list needs one context a request")
    if min(requests, rows_per_request, window, topk, block) < 1 or ratio < 0 or min(ctxs) < rows_per_request:
        raise ValueError("requests, rows per request, window, topk and block must be >= 1, ratio >= 0, "
                         "context >= rows per request")
    live, launched = served_rows(requests, rows_per_request, live_rows, launched_rows)
    ring = ring_rows(window, rows_per_request, block)
    hists, swas, sels = [], [], []
    for c in ctxs:
        pos = row_positions(c, rows_per_request)
        hists.append(history_rows(c, ratio, block) if ratio else 0)
        swas.append([min(p + 1, window) for p in pos])
        sels.append([min((p + 1) // ratio, topk) for p in pos] if ratio else [0] * rows_per_request)
    if per is None:  # one context: every request alike
        hists, swas, sels = hists * requests, swas * requests, sels * requests
    row_of = [(i // rows_per_request, i % rows_per_request) for i in range(live)]
    out = {"rows": launched, "live_rows": live, "ring_rows": ring,
           "history_rows": hists if per is not None else hists[0],
           "main_cache_pages": requests * ring // block, "extra_cache_pages": sum(hists) // block,
           "window_rows_per_row": swas if per is not None else swas[0],
           "selected_rows_per_row": sels if per is not None else sels[0],
           "main_indices": sum(swas[r][q] for r, q in row_of), "extra_indices": sum(sels[r][q] for r, q in row_of),
           "q_bytes": launched * HEADS * HEAD_DIM, "main_cache_bytes": requests * ring * HEAD_DIM,
           "extra_cache_bytes": sum(hists) * HEAD_DIM}
    if per is not None:
        out["contexts"] = per
    return out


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


INDEXER_ROUTE_MAX_ROWS, AKR_MAX_ROWS = 768, 1024  # amd_kernels mxfp4_indexer_topk _ROWS; akr_routes.MAX_ROWS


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


# DeepSeek V4.1's two-level indexer: candidate blocks of 8 entries, 2,048 of them a row (the config's
# candidate_block_size and candidate_topk_blocks), so a consumer's pool is 16,384 columns; image fa6a0f2b's
# builder gathers a prefill chunk once its width is 1.5 pools (backends/mla/rocm_paged_mxfp4_indexer.py
# _GATHER_MIN_CUT_PREFILL) with attention_config.indexer_sparse_logits on (InferenceX 04b7240's recipe sets it)
CANDIDATE_BLOCK, GATHER_MIN_CUT_PREFILL = 8, 1.5
PREFILL_INDEXER_PARTS = ("logits", "topk", "both")
PREFILL_CONSUMER_PARTS = ("logits", "topk", "both", "pool")


def compact_topk_kernel(rows: int, cols: int, k: int) -> str:
    """The top-k image fa6a0f2b's _compact_topk runs on a consumer's gathered [rows, cols] logits: vLLM's fused
    torch.ops._C.top_k_per_row_decode_remap at k 512 below 128 rows, else VLLM_TOPK_RULE's then the slot remap."""
    if k == 512 and rows < 128:  # _compact_topk: k == 512 and _vllm_topk(rows, k)
        return "vllm-remap"
    return vllm_topk_kernel(rows, cols, k) + "+remap"


def prefill_step_chunks(requests: list, ratio: int, logits_mb: int) -> list:
    """vLLM's split_prefill_chunks (image fa6a0f2b, backends/mla/rocm_paged_mxfp4_indexer.py) over a step's prefill
    requests (PREFIX, TOKENS), each request's compressed context (PREFIX + TOKENS) // ratio: requests join a chunk in
    order while its rows stay within the logits budget at the chunk's widest context (rows <= budget // (4 x width));
    a request too wide to launch whole is cut on its rows. One dict a chunk (one launch): "requests" [first, end),
    "rows" [first, end) over the step's rows, "width" the widest context of its requests."""
    budget = logits_mb << 20

    def max_rows(width):
        return max(1, budget // (4 * max(width, 1)))
    ctx = [(p + t) // ratio for p, t in requests]
    first = [sum(t for _, t in requests[:i]) for i in range(len(requests))]
    chunks, end = [], 0
    while end < len(requests):
        start, rows, width = end, 0, 0
        while end < len(requests):
            q, w = requests[end][1], max(width, ctx[end])
            if rows and rows + q > max_rows(w):
                break
            rows, width = rows + q, w
            end += 1
        step = max_rows(width)
        chunks.extend({"requests": [start, end], "rows": [first[start] + lo, first[start] + min(lo + step, rows)],
                       "width": width} for lo in range(0, rows, step))
    return chunks


def prefill_gather_launches(requests: list, chunks: list, gather_rows: int) -> list:
    """vLLM's plan_gather_launches: the rows of the chunks that gather, a request's rows joined again across the
    chunks that cut them and launched at most gather_rows a launch; one dict a launch: "request", "rows"."""
    first = [sum(t for _, t in requests[:i]) for i in range(len(requests))]
    runs, last = [], None
    for c in chunks:
        if not c["gather"]:
            last = None
            continue
        t0, t1 = c["rows"]
        for r in range(*c["requests"]):
            lo, hi = max(first[r], t0), min(first[r] + requests[r][1], t1)
            if hi <= lo:
                continue
            if last != (r, lo):
                runs.append([r, lo, hi])
            runs[-1][2] = hi
            last = (r, hi)
    return [{"request": r, "rows": [lo, min(lo + gather_rows, hi)]} for r, a, hi in runs
            for lo in range(a, hi, gather_rows)]


def indexer_prefill_step_layout(requests: list, ratio: int, page: int, source: bool = False, consumer: bool = False,
                                gather=None, logits_mb: int = 512, topk: int = INDEXER_TOPK) -> dict:
    """Sizes of a prefill step's indexer launches (prefill-indexer --requests, and --consumer): the rows, each
    request's context width (PREFIX + TOKENS) // ratio and its pages, the keys scored (row r of a request bounded by
    (PREFIX + r + 1) // ratio), the chunks (prefill_step_chunks, one scorer launch each, with the top-k kernel
    VLLM_TOPK_RULE picks for its rows and width; --source: its block-maxima width and the candidate top-2,048's
    kernel). --consumer: a chunk "gather"s when gather is not "off" and its width is at least GATHER_MIN_CUT_PREFILL
    pools of CANDIDATE_BLOCK x 2,048 columns; its rows then run as prefill_gather_launches (at most
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB // (4 x pool) rows a launch, compact_topk_kernel), the other chunks as a dense
    launch masked to the candidates. "launches" counts the scorer launches."""
    if not requests or min(ratio, page, logits_mb, topk) < 1:
        raise ValueError("at least one request; ratio, page entries, logits MiB and topk must be >= 1")
    if any((p + t) // ratio < 1 for p, t in requests):
        raise ValueError("every request must see a key: (PREFIX + TOKENS) // ratio >= 1")
    widths = [(p + t) // ratio for p, t in requests]
    chunks = prefill_step_chunks(requests, ratio, logits_mb)
    pool = INDEXER_CANDIDATES * CANDIDATE_BLOCK
    for c in chunks:
        n = c["rows"][1] - c["rows"][0]
        c["gather"] = bool(consumer and gather != "off" and c["width"] >= GATHER_MIN_CUT_PREFILL * pool)
        c["topk"] = vllm_topk_kernel(n, c["width"], topk)
        if source:
            c["block_width"] = math.ceil(c["width"] / CANDIDATE_BLOCK)
            c["candidates_topk"] = vllm_topk_kernel(n, c["block_width"], INDEXER_CANDIDATES)
    out = {"rows": sum(t for _, t in requests), "requests": len(requests),
           "request_list": [list(r) for r in requests], "ratio": ratio, "page_entries": page, "widths": widths,
           "pages": [math.ceil(w / page) for w in widths],
           "keys_scored": sum((p + r + 1) // ratio for p, t in requests for r in range(t)), "logits_mb": logits_mb,
           "chunks": chunks}
    dense = [c for c in chunks if not c["gather"]]
    out["launches"] = len(dense)
    if consumer:
        gather_rows = max(1, (logits_mb << 20) // (4 * pool))
        launches = prefill_gather_launches(requests, chunks, gather_rows)
        for g in launches:
            g["topk"] = compact_topk_kernel(g["rows"][1] - g["rows"][0], pool, topk)
        out.update({"pool_cols": pool, "gather_min_width": GATHER_MIN_CUT_PREFILL * pool, "gather_rows": gather_rows,
                    "gather_launches": launches})
        out["launches"] += len(launches)
    return out


def entries_list(text: str) -> list[int]:
    """--entries-list: a comma list of integers, or a file holding a JSON list of them."""
    if os.path.isfile(text):
        with open(text) as fh:
            return [int(x) for x in json.load(fh)]
    return [int(x) for x in text.split(",") if x.strip()]


def comma_list(text: str) -> list[str]:
    """A comma list of names (prefill-indexer --part, wo-a --timing): the non-empty items, in order."""
    return [x for x in text.split(",") if x]


MX_BLOCK = 32  # MXFP8: one E8M0 scale byte per 32 elements of a row, and per 32 x 32 block of a block-scaled weight


def mxfp8_bytes(rows: int, cols: int) -> int:
    """Bytes of an MXFP8 activation [rows, cols]: one E4M3 code an element and one E8M0 byte per 32 of a row."""
    return rows * cols + rows * (cols // MX_BLOCK)


def mxfp8_block_weight_bytes(n: int, k: int, groups: int = 1) -> int:
    """Bytes of `groups` E4M3 weights [n, k] with one E8M0 byte per 32 x 32 block (the checkpoint's form)."""
    return groups * (n * k + (n // MX_BLOCK) * (k // MX_BLOCK))


WO_A_GROUPS, WO_A_N, WO_A_K = 8, 1024, 4096
WO_B_N, WO_B_K = 5120, WO_A_GROUPS * WO_A_N
WO_B_MIN_ROWS = 769  # akr_mla.wo_a_wo_b, independent of dense-gemm's own coverage
WO_B_POSTMIX_MAX_ROWS = 64  # mxfp8_common.postmix._ROWS[(5120, 8192, False)]
WO_A_ATOMS = ("grouped-mxfp8", "grouped-bf16", "aiter-bmm", "out-quant", "input-quant")
WO_A_GROUPED_MAX_ROWS = 1024  # amd_kernels' MAX_M and akr_routes.MAX_ROWS (image fa6a0f2b)
# decode_floor.py's MI355X defaults
HBM_TBPS, HBM_ACHIEVABLE, BF16_TFLOPS, FP8_TFLOPS = 8.0, 0.79, 2516.0, 5033.0


def wo_a_parts(text: str) -> list[str]:
    """--part: comma-separated SEQs, each atoms joined by '+', or 'served'."""
    seqs = [x for x in text.split(",") if x]
    for seq in seqs:
        bad = [atom for atom in seq.split("+") if atom not in WO_A_ATOMS] if seq != "served" else []
        if bad or not seq:
            raise ValueError(f"--part: unknown atom(s) {bad} (atoms: {', '.join(WO_A_ATOMS)}, or 'served')")
    if not seqs:
        raise ValueError("--part needs at least one SEQ")
    return seqs


def wo_a_served(m: int) -> str:
    """The wo_a-only sequence (ignores wo_a_wo_b): the amd_kernels grouped MXFP8 GEMM with its MXFP8 epilogue
    up to 1,024 rows, else AITER's batched GEMM (BF16) and wo_b's input quantize."""
    if m < 1:
        raise ValueError("rows must be >= 1")
    return "grouped-mxfp8" if m <= WO_A_GROUPED_MAX_ROWS else "aiter-bmm+out-quant"


def wo_a_atoms(seq: str, m: int) -> list[str]:
    """The atoms of a SEQ at m rows; a GEMM atom outside its row range is an error."""
    atoms = (wo_a_served(m) if seq == "served" else seq).split("+")
    if m > WO_A_GROUPED_MAX_ROWS and any(a.startswith("grouped-") for a in atoms):
        raise ValueError(f"{seq}: the amd_kernels grouped GEMM serves 1..{WO_A_GROUPED_MAX_ROWS} rows, not {m}")
    if "out-quant" in atoms and not any(a in ("grouped-bf16", "aiter-bmm") for a in atoms[:atoms.index("out-quant")]):
        raise ValueError(f"{seq}: out-quant needs a BF16-out GEMM before it")
    return atoms


def wo_a_layout(m: int) -> dict:
    """The work of one wo_a call at m rows: FLOPs, the bytes of the BF16 form (BF16 weight, input and output) and of
    the FP8 form (E4M3 weight with 32 x 32 E8M0 scales, MXFP8 input and output with 1 x 32 scales), and the bound
    max(bytes / HBM, FLOPs / matrix peak) of each at the peaks and at decode_floor.py's achievable HBM fraction."""
    if m < 1:
        raise ValueError("rows must be >= 1")
    g, n, k = WO_A_GROUPS, WO_A_N, WO_A_K
    flops = 2 * m * g * n * k
    w_bf16, w_fp8 = 2 * g * n * k, mxfp8_block_weight_bytes(n, k, g)
    x_bf16, x_fp8 = 2 * m * g * k, mxfp8_bytes(m, g * k)
    y_bf16, y_fp8 = 2 * m * g * n, mxfp8_bytes(m, g * n)
    out = {"rows": m, "groups": g, "n": n, "k": k, "flops": flops,
           "bytes_bf16": w_bf16 + x_bf16 + y_bf16, "bytes_fp8": w_fp8 + x_fp8 + y_fp8,
           "weight_bytes_bf16": w_bf16, "weight_bytes_fp8": w_fp8}
    for form, peak in (("bf16", BF16_TFLOPS), ("fp8", FP8_TFLOPS)):
        mem = out[f"bytes_{form}"] / (HBM_TBPS * 1e12) * 1e6
        cmp = flops / (peak * 1e12) * 1e6
        out[f"bound_{form}_us"] = max(mem, cmp)
        out[f"bound_{form}_achievable_us"] = max(mem / HBM_ACHIEVABLE, cmp)
        out[f"bound_{form}_term"] = "hbm" if mem / HBM_ACHIEVABLE >= cmp else "matrix"
    return out


DENSE_ENTRIES = ("aiter", "akr-linear", "akr-gemm")
ROUTER_PARTS = ("both", "gemm", "torch-mm", "topk", "prompt-topk", "remap")
ROUTER_ROUTE_PARTS = ("topk", "prompt-topk", "remap")
ROUTER_HIDDEN, ROUTER_EXPERTS, ROUTER_TOPK = 5120, 384, 6
ROUTER_SCALE, ROUTER_REDUNDANT, ROUTER_REMAP_LAYER, ROUTER_REMAP_RANK, ROUTER_EP = 1.5, 32, 5, 0, 8


def remap_plan(experts: int, redundant: int, seed: int) -> list:
    """The remap part's seeded expert plan: phys2log of experts + redundant slots, every expert once and `redundant`
    seeded experts twice, the slots in a seeded order (no GPU; Python's random.Random(seed))."""
    import random
    rng = random.Random(seed)
    hot = rng.sample(range(experts), redundant)
    slots = list(range(experts)) + hot
    rng.shuffle(slots)
    return slots


AKR_EPLB_IMAGE = ("vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616@sha256:"
                  "656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961")


def akr_eplb_path():
    """vllm/models/deepseek_v41/amd/akr_eplb.py of the vllm package this Python finds (importlib.util.find_spec on
    the top-level package: vllm itself is not imported), or None without a vllm package."""
    import importlib.util
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "models", "deepseek_v41", "amd", "akr_eplb.py")


def remap_refusal():
    """None when router --part remap can run (akr_eplb.py present), else the message it exits with."""
    path = akr_eplb_path()
    if path is not None and os.path.isfile(path):
        return None
    where = "no vllm package is importable" if path is None else f"{path} is absent"
    return (f"router --part remap: {where}. LayerPerm.remap (_remap_kernel) lives in vLLM's "
            f"vllm/models/deepseek_v41/amd/akr_eplb.py, which only image {AKR_EPLB_IMAGE} ships; the pinned image "
            "vllm/vllm-openai-rocm:nightly-124544149d2b97548cbac09ded95dbe51da9255f (sha256:fa6a0f2b) maps expert "
            "replicas with vLLM's EPLB (model_executor/layers/fused_moe/eplb_triton.py eplb_map_and_record), which "
            "this bench does not time. Run remap with that image's runtime Python.")


def router_route_layout(m: int, part: str) -> dict:
    """Sizes of one route case: the FP32 logits and bias read (remap: the int32 ids read and written), the int32
    ids and FP32 weights written; vLLM's top-6 launch reads ksp slices of partials (its record's "ksp")."""
    if m < 1:
        raise ValueError("--rows must be positive")
    e, k = ROUTER_EXPERTS, ROUTER_TOPK
    if part == "remap":
        return {"rows": m, "experts": e, "top_k": k, "slots": e + ROUTER_REDUNDANT, "ids_bytes": 4 * m * k,
                "bytes": 2 * 4 * m * k}
    return {"rows": m, "experts": e, "top_k": k, "logits_bytes": 4 * m * e, "out_bytes": 8 * m * k,
            "bytes": 4 * m * e + 4 * e + 8 * m * k}


def dense_gemm_layout(m: int, n: int, k: int) -> dict:
    """Sizes of one dense-gemm case: operand and output bytes as the GEMM reads and writes them (E4M3 codes,
    E8M0 scales, BF16 out), the FLOPs, and the weight's scale blocks. N and K must be whole 32 x 32 blocks."""
    if m < 1 or n < 1 or k < 1:
        raise ValueError("--rows, --n and --k must be positive")
    if n % MX_BLOCK or k % MX_BLOCK:
        raise ValueError(f"N {n} and K {k} must be multiples of {MX_BLOCK} (32 x 32 scale blocks)")
    w_bytes, x_bytes, out_bytes = mxfp8_block_weight_bytes(n, k), mxfp8_bytes(m, k), 2 * m * n
    return {"rows": m, "n": n, "k": k, "weight_bytes": w_bytes, "activation_bytes": x_bytes, "out_bytes": out_bytes,
            "bytes": w_bytes + x_bytes + out_bytes, "flops": 2 * m * n * k,
            "weight_scale_shape": [n // MX_BLOCK, k // MX_BLOCK]}


def o_proj_layout(m: int) -> dict:
    """Standalone decode projection, with no attention producer or fused postmix."""
    if not WO_B_POSTMIX_MAX_ROWS < m <= WO_A_GROUPED_MAX_ROWS:
        raise ValueError(f"o-proj: unsupported {m} rows (1..{WO_B_POSTMIX_MAX_ROWS} may fuse wo_b into postmix, "
                         f"above {WO_A_GROUPED_MAX_ROWS} outside decode)")
    a, b = wo_a_layout(m), dense_gemm_layout(m, WO_B_N, WO_B_K)
    width = WO_A_GROUPS * WO_A_K
    return {"rows": m, "attention_codes": [m, width], "attention_scales": [m, width // MX_BLOCK],
            "wo_a_weight": [WO_B_K, WO_A_K], "wo_a_scales": [WO_A_GROUPS, WO_A_N // MX_BLOCK, WO_A_K // MX_BLOCK],
            "wo_b_weight": [WO_B_N, WO_B_K], "wo_b_block_scales": b["weight_scale_shape"],
            "output_bf16": [m, WO_B_N], "flops": a["flops"] + b["flops"]}


def router_layout(m: int) -> dict:
    """Sizes of one router case: BF16 x and gate read, FP32 logits written, FLOPs."""
    if m < 1:
        raise ValueError("--rows must be positive")
    h, e = ROUTER_HIDDEN, ROUTER_EXPERTS
    return {"rows": m, "n": e, "k": h, "weight_bytes": 2 * e * h, "activation_bytes": 2 * m * h,
            "out_bytes": 4 * m * e, "bytes": 2 * e * h + 2 * m * h + 4 * m * e, "flops": 2 * m * e * h}


MHC_STREAMS, MHC_HIDDEN, MHC_MIX, MHC_SEAM_MAX_ROWS = 4, 5120, 24, 4096


def mhc_layout(rows: int, quant: bool) -> dict:
    """The seam's sizes at `rows`: its fused HBM bytes (read streams + sublayer output, write new streams + layer
    input (+ E4M3 codes and one E8M0 byte per 32 columns), the FP32 gate weight once and the FP32 gates written)."""
    streams = rows * MHC_STREAMS * MHC_HIDDEN * 2
    row = rows * MHC_HIDDEN * 2
    quant_bytes = mxfp8_bytes(rows, MHC_HIDDEN) if quant else 0
    weight = MHC_MIX * MHC_STREAMS * MHC_HIDDEN * 4
    gates = rows * MHC_MIX * 4 * 2
    return {"rows": rows, "streams": MHC_STREAMS, "hidden": MHC_HIDDEN, "quant": quant,
            "fused_bytes": streams + row + streams + row + quant_bytes + weight + gates}


# ------------------------------------------------------------------------------- device time (no GPU to summarize)

DEVICE_TIME_MODES = ("off", "profiler")
DEVICE_TIME_RULE = ("one profiled replay a flush: the flush's kernels (name and grid, from one flush profiled "
                    "alone) split the kernel records; kernel_sum = the sum of a replay's kernel durations, span = "
                    "its first start to its last end; p50 the sample at rank n // 2")


def stats_us(values: list) -> dict:
    """p50 (the sample at rank n // 2, as dist_timing.samples_us), min, max and every value, in us."""
    if not values:
        raise ValueError("no values")
    srt = sorted(values)
    return {"p50_us": srt[len(srt) // 2], "min_us": srt[0], "max_us": srt[-1], "samples_us": list(values)}


def trace_kernels(trace) -> list:
    """The GPU kernel records of a Chrome trace (torch.profiler's export_chrome_trace: a dict with "traceEvents" or
    the event list itself): events of category "kernel" (any case) with a duration, as {"name", "ts", "dur" (us),
    "grid" (args.grid as a tuple, else None)}, sorted by start."""
    events = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
    out = []
    for ev in events:
        if str(ev.get("cat", "")).lower() != "kernel" or ev.get("ph") not in (None, "X") or "dur" not in ev:
            continue
        grid = (ev.get("args") or {}).get("grid")
        out.append({"name": ev.get("name", ""), "ts": float(ev["ts"]), "dur": float(ev["dur"]),
                    "grid": tuple(grid) if isinstance(grid, (list, tuple)) else None})
    return sorted(out, key=lambda k: k["ts"])


def kernel_signature(kernel: dict) -> tuple:
    return kernel["name"], kernel["grid"]


def device_summary(kernels: list, flush_signatures, samples: int) -> dict:
    """DEVICE_TIME_RULE over one profile of `samples` (flush, replay) pairs: kernels (trace_kernels, sorted) whose
    signature is a flush's start a replay, the kernels after it up to the next flush are that replay's (any before
    the first flush are dropped and counted). "error" instead of the timings when no flush signature is known, the
    flushes found are not `samples`, or a replay has no kernel."""
    flush_signatures = set(flush_signatures)
    result = {"source": "torch.profiler kernel records (kineto)", "rule": DEVICE_TIME_RULE, "samples": samples,
              "flush_kernels": sorted({name for name, _ in flush_signatures})}
    if not flush_signatures:
        return {**result, "error": "no flush kernel found in the flush's own profile"}
    replays, before = [], 0
    for k in kernels:
        if kernel_signature(k) in flush_signatures:
            replays.append([])
        elif replays:
            replays[-1].append(k)
        else:
            before += 1
    result["kernels_before_first_flush"] = before
    if len(replays) != samples or any(not r for r in replays):
        return {**result, "error": f"{len(replays)} flushes found for {samples} replays; replays without a kernel: "
                                   f"{sum(1 for r in replays if not r)}"}
    names = {}
    for r in replays:
        for k in r:
            names.setdefault(k["name"], []).append(k["dur"])
    kernel_rows = [{"name": name, "launches_per_sample": len(durs) / samples,
                    **{key: value for key, value in stats_us(durs).items() if key != "samples_us"}}
                   for name, durs in names.items()]
    return {**result,
            "kernel_sum": stats_us([sum(k["dur"] for k in r) for r in replays]),
            "span": stats_us([max(k["ts"] + k["dur"] for k in r) - r[0]["ts"] for r in replays]),
            "kernels": sorted(kernel_rows, key=lambda row: -row["p50_us"] * row["launches_per_sample"])}


# --------------------------------------------------------------------------------------------------- arguments

SERVED = "Image fa6a0f2b at DEP8 C=1024 (the module docstring's routes): "


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kernel", required=True)

    def common(p, seed):
        p.add_argument("--samples", type=int, default=30, help="timed graph replays")
        p.add_argument("--warmup", type=int, default=5, help="eager calls before the graph capture")
        p.add_argument("--seed", type=int, default=seed)
        p.add_argument("--flush-mib", type=int, default=512, help="L2 flush buffer zeroed before every call")
        p.add_argument("--device-time", choices=DEVICE_TIME_MODES, default="off",
                       help="profiler: also each kernel's device duration from torch.profiler's kernel records")
        p.add_argument("--cache-dir", help="HOME, XDG_CACHE_HOME, FLYDSL_AUTOTUNE_CACHE_DIR and TRITON_CACHE_DIR "
                                           "below this directory (else the environment's)")
        p.add_argument("--out", help="also write the JSON here")

    def row_counts(p):
        p.add_argument("--rows", dest="rows_list", type=entries_list, required=True, metavar="M[,M...]",
                       help="rows M a call: a comma list or a JSON list file, one case each (rows outer)")
    m = sub.add_parser("sparse-mla", description=SERVED + served_route("sparse-mla"),
                        help="amd_kernels.attention.sparse_mla_decode")
    m.add_argument("--requests", type=int, default=83)
    m.add_argument("--rows-per-request", type=int, default=6, help="decode rows a request feeds (1 + DSpark 5)")
    ctx = m.add_mutually_exclusive_group()
    ctx.add_argument("--context", type=int, default=196608, help="every request's context (tokens)")
    ctx.add_argument("--contexts-list", type=entries_list,
                     help="each request's context: a comma list or a JSON list file (sets --requests)")
    m.add_argument("--ratio", type=int, default=2, help="compression ratio of the selected field (0: SWA-only)")
    m.add_argument("--window", type=int, default=128)
    m.add_argument("--topk", type=int, default=512)
    m.add_argument("--block", type=int, default=64)
    m.add_argument("--live-rows", type=int, help="live rows (default requests x rows per request)")
    m.add_argument("--launched-rows", type=int, help="launched rows, >= live (default max(R x Q, live))")
    m.add_argument("--check", dest="mla_check", action="store_true",
                   help="check one call's output against amd_kernels' reference (SPARSE_MLA_CHECK_RULE)")
    common(m, 7001)
    pf = sub.add_parser("sparse-mla-prefill", description=SERVED + served_route("sparse-mla-prefill"),
                         help="aiter sparse_mla_fwd (Gluon _sparse_mla_fp8), vLLM's prefill")
    pf.add_argument("--requests", type=prefill_requests, required=True, help="PREFIX:TOKENS[,PREFIX:TOKENS...]")
    pf.add_argument("--ratio", type=int, default=2, help="compression ratio of the selected field (0: SWA-only)")
    pf.add_argument("--window", type=int, default=128)
    pf.add_argument("--topk", type=int, default=512)
    pf.add_argument("--block", type=int, default=64)
    pf.add_argument("--selection", choices=("spread", "shared"), default="spread",
                    help="spread: each query over its own visible history; shared: its chunk's first query's rows")
    pf.add_argument("--q-dtype", choices=("fp8", "bf16"), default="fp8",
                    help="fp8: vLLM's per-tensor E4M3 q; bf16: quantized in the kernel's prologue (diagnostic)")
    pf.add_argument("--store", choices=("bf16", "mxfp8"),
                    help="bf16 (default): a BF16 output; mxfp8: the store image fa6a0f2b serves on gfx950, inverse "
                         "RoPE and MXFP8 codes and scales for wo_a (_alloc_attn_out, _plain_fp8_sparse_mla's "
                         "inv_rope_positions and out_mxfp8)")
    pf.add_argument("--pool-gib", type=float, default=2.5,
                    help="the one allocation holding both caches (>= 2 GiB: 64-bit addressing, as served)")
    common(pf, 7201)
    i = sub.add_parser("indexer", description=SERVED + served_route("indexer"),
                        help="amd_kernels.indexer.indexer_mxfp4_h32_d128_top512")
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
    i.add_argument("--ragged", action="store_true",
                   help="dense, source, consumer: the indexer route's call (akr_indexer._run_decode), which also "
                        "writes the sparse attention's ragged slot lists and (dense, source) takes the shared "
                        "block-maxima workspace")
    common(i, 7101)
    pf = sub.add_parser("prefill-indexer", description=SERVED + served_route("prefill-indexer"),
                         help="vLLM's dense prefill indexer chunk: aiter paged_mxfp4_mqa_logits + "
                              "top_k_per_row_decode")
    pf.add_argument("--chunk", type=int, help="the request's rows in the chunk (with --start)")
    pf.add_argument("--start", type=entries_list,
                    help="the chunk's first position in its request; a comma list times each in one process")
    pf.add_argument("--requests", type=prefill_requests, metavar="PREFIX:TOKENS[,PREFIX:TOKENS...]",
                    help="a prefill step of several requests instead of --chunk/--start (vLLM's chunks over them)")
    pf.add_argument("--consumer", action="store_true",
                    help="a candidate-consumer layer: the candidate-pool gather where the chunk is wide enough, else "
                         "the dense launch masked to the candidates")
    pf.add_argument("--gather", choices=("auto", "off"),
                    help="--consumer: auto (default, indexer_sparse_logits on, as served) or off (dense + mask only)")
    pf.add_argument("--ratio", type=int, choices=(1, 2), default=2, help="the layer's compression ratio")
    pf.add_argument("--page-entries", type=int, choices=(64, 128), help="entries a cache page (default 64 at ratio 2, "
                                                                         "128 at ratio 1, as vLLM serves)")
    pf.add_argument("--part", type=comma_list, default=["both"],
                    help="logits, topk or both (--consumer also pool); a comma list times each in one process")
    pf.add_argument("--source", action="store_true", help="the candidate-source layer (block maxima + top-2,048)")
    pf.add_argument("--topk", type=int, default=INDEXER_TOPK)
    pf.add_argument("--logits-mb", type=int, default=512, help="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (default 512, as "
                                                               "served): rows a launch takes")
    pf.add_argument("--check-rows", type=int, default=0,
                    help="--part both: N rows of the last launch whose top-k (and with --source candidate top-2,048) "
                         "are compared with torch.topk over the logits (block maxima) the launch wrote "
                         "(PREFILL_INDEXER_CHECK_RULE); 0, the default, no check")
    common(pf, 7301)
    w = sub.add_parser("wo-a", description=SERVED + served_route("wo-a"),
                        help="vLLM's grouped MXFP8 wo_a (amd_kernels grouped GEMM or AITER's batched GEMM) "
                             "with its quantizes")
    row_counts(w)
    w.add_argument("--part", dest="parts", type=wo_a_parts, default=["served"], metavar="SEQ[,SEQ...]",
                   help="atoms joined by '+', or served (the default)")
    w.add_argument("--timing", dest="timings", type=comma_list, default=["graph"], metavar="graph|eager[,...]",
                   help="graph and/or eager (comma list)")
    w.add_argument("--check", dest="reference_check", action="store_true",
                   help="error of each SEQ against the FP32 references")
    common(w, 7401)
    o = sub.add_parser("o-proj", description=SERVED + served_route("o-proj"),
                       help="decode wo_a through BF16 wo_b, from prepared attention codes and scales")
    row_counts(o)
    common(o, 7401)
    g = sub.add_parser("dense-gemm", description=SERVED + served_route("dense-gemm"),
                        help="vLLM's MXFP8 dense projection (aiter stock call or amd_kernels entry)")
    g.add_argument("--n", type=int, required=True, help="weight rows N (output features)")
    g.add_argument("--k", type=int, required=True, help="weight columns K (input features)")
    row_counts(g)
    g.add_argument("--entry", choices=DENSE_ENTRIES, default="aiter")
    g.add_argument("--check-rows", type=int, default=1024, help="rows checked against the reference")
    common(g, 7401)
    r = sub.add_parser("router", description=SERVED + served_route("router"),
                        help="vLLM's router gate: amd_kernels router_topk, its GEMM alone, or torch.mm")
    row_counts(r)
    r.add_argument("--part", choices=ROUTER_PARTS, default="both")
    r.add_argument("--check-rows", type=int, default=1024, help="rows checked against the reference")
    r.add_argument("--dump", help="topk, prompt-topk, remap: write each case's inputs and outputs below this directory")
    common(r, 7501)
    mh = sub.add_parser("mhc", description=SERVED + served_route("mhc"),
                         help="DeepSeek V4.1's mHC seam: amd_kernels mhc_post_pre_rmsnorm or aiter mega_mhc")
    row_counts(mh)
    mh.add_argument("--path", dest="paths", type=comma_list, default=["seam", "mega"], metavar="seam|mega[,...]",
                    help="seam (amd_kernels), mega (aiter); a comma list times each")
    mh.add_argument("--no-quant", dest="quant", action="store_false",
                    help="BF16 layer input only (vLLM serves the MXFP8 outputs: quant)")
    mh.add_argument("--no-check", dest="reference_check", action="store_false",
                    help="skip the reference check")
    common(mh, 7401)
    a = ap.parse_args(argv)
    if a.samples < 1 or a.warmup < 0 or a.flush_mib < 0:
        ap.error("--samples >= 1, --warmup >= 0, --flush-mib >= 0")
    a.cases = [{}]
    if a.kernel in ROW_KERNELS:
        if not a.rows_list or min(a.rows_list) < 1:
            ap.error("--rows: at least one row count, each >= 1")
        try:
            a.cases = row_cases(a)
        except ValueError as e:
            ap.error(str(e))
        vars(a).update(a.cases[0])
        return a
    if a.kernel == "indexer" and a.entries_list is not None:
        a.requests = len(a.entries_list)
    if a.kernel == "indexer" and a.ragged:
        if a.mode not in ("dense", "source", "consumer"):
            ap.error("--ragged takes --mode dense, source or consumer (the route's calls)")
        if not 1 <= a.requests * a.next_n <= INDEXER_ROUTE_MAX_ROWS:
            ap.error(f"--ragged: the indexer route serves 1-{INDEXER_ROUTE_MAX_ROWS} decode rows (mxfp4_indexer_topk "
                     "_ROWS); above them vLLM runs aiter's stock decode indexer, which this bench does not time")
    if a.kernel == "prefill-indexer":
        if a.page_entries is None:
            a.page_entries = 64 if a.ratio == 2 else 128
        if (a.requests is None) == (a.chunk is None or a.start is None) or (
                a.requests is not None and (a.chunk is not None or a.start is not None)):
            ap.error("give --chunk with --start (one request's chunk), or --requests PREFIX:TOKENS,... (a step)")
        if a.consumer and a.source:
            ap.error("--consumer and --source are different layers")
        if a.gather is not None and not a.consumer:
            ap.error("--gather takes --consumer")
        if a.requests is not None or a.consumer:
            return prefill_indexer_step_args(ap, a)
        bad = [x for x in a.part if x not in PREFILL_INDEXER_PARTS]
        if bad or not a.part or not a.start:
            ap.error(f"--part takes logits, topk or both (got {bad or a.part}); --start at least one position")
        a.starts, a.parts = list(a.start), list(a.part)
        if a.check_rows < 0:
            ap.error("--check-rows >= 0")
        try:
            a.layouts = {s: indexer_prefill_layout(a.chunk, s, a.ratio, a.page_entries, a.source, a.logits_mb)
                         for s in a.starts}
        except ValueError as e:
            ap.error(str(e))
        a.cases = [{"start": s, "part": p, "layout": a.layouts[s]} for s in a.starts for p in a.parts]
        vars(a).update(a.cases[0])
        return a
    try:
        if a.kernel == "sparse-mla":
            if a.contexts_list is not None:
                a.requests, a.context = len(a.contexts_list), None
            a.layout = mla_layout(a.requests, a.rows_per_request,
                                  a.context if a.contexts_list is None else a.contexts_list, a.ratio, a.window,
                                  a.topk, a.block, a.live_rows, a.launched_rows)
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


ROW_KERNELS = ("wo-a", "o-proj", "dense-gemm", "router", "mhc")


def prefill_indexer_step_args(ap, a):
    """parse_args for prefill-indexer --requests (one step) or --consumer: one case a part (with --chunk/--start
    --consumer, a start and a part, starts outer), each with indexer_prefill_step_layout's layout."""
    allowed = PREFILL_CONSUMER_PARTS if a.consumer else PREFILL_INDEXER_PARTS
    bad = [x for x in a.part if x not in allowed]
    if bad or not a.part or (a.requests is None and not a.start):
        ap.error(f"--part takes {', '.join(allowed)} (got {bad or a.part}); --start at least one position")
    if a.check_rows:
        ap.error("--check-rows takes the one-request dense chunk (--chunk/--start without --consumer)")
    a.parts = list(a.part)
    steps = [(None, a.requests)] if a.requests is not None else [(s, [(s, a.chunk)]) for s in a.start]
    if a.requests is None and a.chunk < 1:
        ap.error("--chunk >= 1")
    try:
        a.layouts = {s: indexer_prefill_step_layout(reqs, a.ratio, a.page_entries, a.source, a.consumer, a.gather,
                                                    a.logits_mb, a.topk) for s, reqs in steps}
    except ValueError as e:
        ap.error(str(e))
    if "pool" in a.parts and not all(L.get("gather_launches") for L in a.layouts.values()):
        ap.error("--part pool: no chunk of this step gathers (its widths are below gather_min_width, or --gather off)")
    a.starts = [s for s, _ in steps]
    a.cases = [{"start": s, "part": p, "layout": a.layouts[s]} for s in a.starts for p in a.parts]
    vars(a).update(a.cases[0])
    return a


def row_cases(a) -> list[dict]:
    """The cases of a --rows subcommand (rows outer, then its variants), each a dict of the attributes one case sets:
    "rows" (that count), the variant, and its "layout". A ValueError names a refused combination."""
    if a.kernel == "wo-a":
        bad = [t for t in a.timings if t not in ("graph", "eager")]
        if bad or not a.timings:
            raise ValueError(f"--timing takes graph or eager (got {bad or a.timings})")
        return [{"rows": m, "part": seq, "timing_mode": t, "atoms": wo_a_atoms(seq, m), "layout": wo_a_layout(m)}
                for m in a.rows_list for seq in a.parts for t in a.timings]
    if a.kernel == "o-proj":
        return [{"rows": m, "layout": o_proj_layout(m)} for m in a.rows_list]
    if a.kernel in ("dense-gemm", "router"):
        if a.check_rows < 1:
            raise ValueError("--check-rows >= 1")
        if a.kernel == "router" and a.dump and a.part not in ROUTER_ROUTE_PARTS:
            raise ValueError(f"--dump takes the route parts {', '.join(ROUTER_ROUTE_PARTS)} (got {a.part})")
        return [{"rows": m, "layout": dense_gemm_layout(m, a.n, a.k) if a.kernel == "dense-gemm" else
                 router_route_layout(m, a.part) if a.part in ROUTER_ROUTE_PARTS else router_layout(m)}
                for m in a.rows_list]
    if a.kernel == "mhc":
        bad = [x for x in a.paths if x not in ("seam", "mega")]
        if bad or not a.paths:
            raise ValueError(f"--path takes seam or mega (got {bad or a.paths})")
        over = [m for m in a.rows_list if m > MHC_SEAM_MAX_ROWS]
        if over and a.paths == ["seam"]:
            raise ValueError(f"--path seam serves at most {MHC_SEAM_MAX_ROWS} rows (got {over})")
        return [{"rows": m, "mhc_path": p, "layout": mhc_layout(m, a.quant)} for m in a.rows_list for p in a.paths
                if not (p == "seam" and m > MHC_SEAM_MAX_ROWS)]
    raise ValueError(f"{a.kernel} takes no --rows")


def case_name(a) -> str:
    """The sparse-mla shape as one key: r<ratio>-l<live rows>-q<launched rows>; prefill-indexer's
    r<ratio>-c<chunk>-s<start>[-source]; sparse-mla-prefill's p<ratio>-t<tokens>-n<requests>[-shared][-qbf16]."""
    if a.kernel == "wo-a":
        return f"w{a.rows}-{a.part}-{a.timing_mode}"
    if a.kernel == "o-proj":
        return f"o-proj-m{a.rows}"
    if a.kernel == "dense-gemm":
        return f"{a.entry}-m{a.rows}-n{a.n}-k{a.k}"
    if a.kernel == "router":
        return f"router-{a.part}-m{a.rows}"
    if a.kernel == "mhc":
        return f"{a.mhc_path}-m{a.rows}" + ("" if a.quant else "-bf16")
    if a.kernel == "prefill-indexer":
        kind = ("-source" if a.source else "") + ("-consumer" if a.consumer else "") + (
            "-nogather" if a.gather == "off" else "")
        if a.requests is not None:
            return f"r{a.ratio}-t{a.layout['rows']}-n{a.layout['requests']}{kind}"
        return f"r{a.ratio}-c{a.chunk}-s{a.start}{kind}"
    if a.kernel == "sparse-mla-prefill":
        shared = "-shared" if a.selection == "shared" else ""
        qbf16 = "-qbf16" if a.q_dtype == "bf16" else ""
        mxfp8 = "-mxfp8" if a.store == "mxfp8" else ""
        return f"p{a.ratio}-t{a.layout['tokens']}-n{a.layout['requests']}{shared}{qbf16}{mxfp8}"
    ctx = a.layout.get("contexts")
    mean = f"-cmean{sum(ctx) // len(ctx)}" if ctx else ""
    return f"r{a.ratio}-l{a.layout['live_rows']}-q{a.layout['rows']}{mean}"


DENSE_ENTRY_NAMES = {
    "aiter": "aiter.gemm_a8w8_blockscale_bpreshuffle (vLLM rocm_mxfp8_block32_gemm, 32x32 block scales)",
    "akr-linear": "amd_kernels.gemm.mxfp8_common.gemm.mxfp8_linear (bf16 x)",
    "akr-gemm": "amd_kernels.gemm.mxfp8_common.gemm.mxfp8_gemm (row-major codes)"}
ROUTER_PART_NAMES = {
    "both": "amd_kernels.moe.router_topk (shuffled gate: GEMM + top-6)",
    "gemm": "amd_kernels.moe router_sqrtsoftplus_top6_h5120_e384 GEMM launch (shuffled gate)",
    "torch-mm": "torch.mm(x, W.T, out_dtype=float32) (vLLM's stock router above 1,024 rows)",
    "topk": "amd_kernels.moe router_sqrtsoftplus_top6_h5120_e384 top-6 launch (padding mask)",
    "prompt-topk": "vllm _custom_ops.topk_hash_softplus_sqrt (topkGatingSoftplusSqrt, vLLM's router above 1,024 rows)",
    "remap": "vllm akr_eplb LayerPerm.remap (_remap_kernel, 32 redundant experts)"}
DESCRIBE_SKIP = ("kernel", "out", "cache_dir", "dump", "layout", "layouts", "starts", "parts", "cases", "rows_list", "timings",
                 "paths")
# options added after a subcommand's results were first recorded: left out of the result while unset (None or
# False), so every earlier command's JSON keeps its keys
DESCRIBE_SKIP_UNSET = ("contexts_list", "requests", "consumer", "gather", "ragged", "store", "mla_check")


def describe(a) -> dict:
    """The result JSON's head: "kernel" the amd_kernels entry timed (the indexer's with its --mode), "subcommand"
    the subcommand, the arguments (but --out, --cache-dir and the lists a case is taken from: the case's own values
    are there), "case" for every subcommand but indexer, and the layout. The subcommand's argparse key is also named
    "kernel"; it goes under "subcommand" so it does not overwrite the entry."""
    entry = ("vLLM wo_a: " + " + ".join(a.atoms) if a.kernel == "wo-a" else
             "vLLM _o_proj (wo_a + wo_b)" if a.kernel == "o-proj" else
             DENSE_ENTRY_NAMES[a.entry] if a.kernel == "dense-gemm" else
             ROUTER_PART_NAMES[a.part] if a.kernel == "router" else
             "amd_kernels.norm.mhc_post_pre_rmsnorm" if a.kernel == "mhc" and a.mhc_path == "seam" else
             "aiter.ops.mega_mhc.mega_mhc" if a.kernel == "mhc" else
             "amd_kernels.attention.sparse_mla_decode" if a.kernel == "sparse-mla" else
             f"aiter paged_mxfp4_mqa_logits (candidate gather) + vLLM _compact_topk ({a.part})"
             if a.kernel == "prefill-indexer" and a.consumer else
             f"aiter paged_mxfp4_mqa_logits + top_k_per_row_decode ({a.part})" if a.kernel == "prefill-indexer" else
             "aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd (fp8 dots"
             + (", inverse RoPE + MXFP8 store)" if a.store == "mxfp8" else ")") if a.kernel == "sparse-mla-prefill"
             else f"amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 ({a.mode}"
                  + (", ragged" if getattr(a, "ragged", False) else "") + ")")
    args = {k: v for k, v in vars(a).items()
            if k not in DESCRIBE_SKIP and not (k in DESCRIBE_SKIP_UNSET and v in (None, False))}
    if a.kernel == "sparse-mla-prefill" or (a.kernel == "prefill-indexer" and a.requests is not None):
        args["requests"] = ",".join(f"{p}:{t}" for p, t in a.requests)
    if a.kernel != "indexer":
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
    ctxs = L.get("contexts") or [a.context] * R   # --contexts-list: one context a request
    ctx = torch.tensor(ctxs, dtype=torch.int64, device=dev)
    pos = fit(ctx.repeat_interleave(Q) - Q + torch.arange(Q, device=dev).repeat(R), 0)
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
    hists = hist if isinstance(hist, list) else [hist] * R
    hist_base = torch.tensor([sum(hists[:r]) for r in range(R)], dtype=torch.int64, device=dev)  # request r's rows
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
        extra_indices = (rows + hist_base[req][:, None])[keep].to(torch.int32).contiguous()
        extra_indptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
        extra_indptr[1:] = torch.cumsum(lens, 0).to(torch.int32)
    assert main_indices.numel() == L["main_indices"]
    assert (extra_indices.numel() if a.ratio else 0) == L["extra_indices"]
    q = fp8((T, HEADS, HEAD_DIM))
    sink = torch.randn(HEADS, device=dev, generator=g, dtype=torch.float32)
    one = torch.ones(1, device=dev, dtype=torch.float32)
    cos_sin = torch.randn((max(ctxs), 64), device=dev, generator=g, dtype=torch.float32)
    out_codes = torch.empty((T, HEADS * HEAD_DIM), dtype=torch.uint8, device=dev)
    out_scales = torch.empty((T, HEADS * HEAD_DIM // 32), dtype=torch.uint8, device=dev)
    args = (q, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices, sink,
            HEAD_DIM ** -0.5, one, one, pos, cos_sin, out_codes, out_scales)
    call = lambda: sparse_mla_decode(*args)  # noqa: E731
    if not getattr(a, "mla_check", False):
        return call

    def check(_):
        """SPARSE_MLA_CHECK_RULE on the codes and scales the call wrote."""
        try:
            import importlib
            ref = importlib.import_module("amd_kernels.attention.sparse_mla_decode_fp8kv_h64_d512_rot64.reference")
            att = ref.attention_reference(q, 1.0, main_cache, main_indptr, main_indices, extra_cache, extra_indptr,
                                          extra_indices, 1.0, sink, HEAD_DIM ** -0.5)
            want = ref.inverse_rope(att, pos, cos_sin).flatten(1).double()[:live]
            got = ref.dequant(out_codes, out_scales).double()[:live]
            cos = torch.nn.functional.cosine_similarity(got, want, dim=1)
            codes, scales = ref.epilogue_reference(att, pos, cos_sin)
            return {"reference": "amd_kernels sparse_mla_decode_fp8kv_h64_d512_rot64 reference.py (fp64 attention, "
                                 "inverse RoPE, MXFP8)", "rows": live, "cos_min": cos.min().item(),
                    "cos_min_required": ref.COS_MIN, "passed": bool(cos.min().item() >= ref.COS_MIN),
                    "codes_equal_fraction": (codes[:live] == out_codes[:live]).float().mean().item(),
                    "scales_equal_fraction": (scales[:live] == out_scales[:live]).float().mean().item()}
        except Exception as error:  # noqa: BLE001 - a failed check is recorded, the timing goes on
            return {"error": f"{type(error).__name__}: {error}"[:300], "passed": False}
    return call, check, {}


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
    store = {}
    if a.store == "mxfp8":  # the served gfx950 store: inverse RoPE at each query's position, MXFP8 rows for wo_a
        out = None
        positions = torch.cat([torch.arange(p, p + t, device=dev) for p, t in a.requests])
        cos_sin = torch.randn((max(p + t for p, t in a.requests), 64), device=dev, generator=g, dtype=torch.float32)
        store = dict(inv_rope_positions=positions, inv_rope_cos_sin_cache=cos_sin,
                     out_mxfp8=(torch.empty((T, HEADS * HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev),
                                torch.empty((T, HEADS * HEAD_DIM // 32), dtype=torch.uint8, device=dev)))

    def call():
        sparse_mla_fwd(q, main_cache, main_indptr, main_indices, HEAD_DIM ** -0.5, kv_scale=one,
                       kv_lora_rank=HEAD_DIM, qk_rope_head_dim=0, has_invalid=False, dot_precision="fp8",
                       q_scale=one, out=out, attn_sink=sink, extra_kv=extra_cache, extra_indptr=extra_indptr,
                       extra_indices=extra_indices, **store)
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

    route = {}
    if getattr(a, "ragged", False):  # akr_indexer._run_decode's call: Buffers' slices, is_valid, the slot table
        from amd_kernels.indexer import mxfp4_indexer_ragged, mxfp4_indexer_scores_cols
        i32 = torch.int32
        route["ragged"] = mxfp4_indexer_ragged(
            slots=torch.zeros(AKR_MAX_ROWS * INDEXER_TOPK, dtype=i32, device=dev)[:rows * INDEXER_TOPK],
            indptr=torch.zeros(AKR_MAX_ROWS + 1, dtype=i32, device=dev)[:rows + 1],
            lens=torch.zeros(AKR_MAX_ROWS, dtype=i32, device=dev)[:rows],
            is_valid=torch.ones(rows, dtype=i32, device=dev), slot_block_table=bt, slot_block_size=a.page_entries)
        cols = mxfp4_indexer_scores_cols(a.max_ctx)
        if cols is not None and a.mode != "consumer":
            route["scores"] = torch.empty(AKR_MAX_ROWS, cols, dtype=torch.float32, device=dev)

    def call():
        if a.mode == "dense":
            indexer_topk(q, qs, w, cache, bt, ends, out, next_n=a.next_n, max_ctx=a.max_ctx, **route)
        elif a.mode == "source":
            indexer_topk(q, qs, w, cache, bt, ends, out, next_n=a.next_n, max_ctx=a.max_ctx, candidates_out=cand,
                         **route)
        elif a.mode == "walk":
            indexer_block_scores(q, qs, w, cache, bt, ends, next_n=a.next_n, max_ctx=a.max_ctx)
        elif a.mode == "consumer-scores":
            host._run(exe, q.data_ptr(), qs.data_ptr(), w.data_ptr(), cache.data_ptr(), bt.data_ptr(),
                      ends.data_ptr(), cand.data_ptr(), logits.data_ptr(), cache.stride(0), bt.stride(0),
                      logits.stride(0), rows, torch.cuda.current_stream())
        else:
            indexer_candidate_topk(q, qs, w, cache, bt, ends, cand, out, next_n=a.next_n, max_ctx=a.max_ctx, **route)
    return call


def prefill_indexer_call(a, torch, dev):
    """vLLM's _dense_prefill for one request's chunk, cut into launches of layout["rows_per_launch"] rows as
    split_prefill_chunks cuts a request wider than the logits budget (module docstring, prefill-indexer). --part
    topk runs every launch's top-k over one logits buffer that one untimed scorer launch filled for all its rows to
    the full width (row bounds = width, so every column a launch's top-k reads holds a score; with --source the
    block maxima likewise), timed after an L2 flush: the select alone, its input read from memory."""
    if getattr(a, "requests", None) is not None or getattr(a, "consumer", False):
        return prefill_indexer_step_call(a, torch, dev)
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

    def vtopk(x, lengths, dst, k):   # vLLM's _topk (rocm_paged_mxfp4_indexer.py; VLLM_TOPK_RULE)
        rows = x.shape[0]
        if vllm_topk_kernel(rows, x.shape[1], k) == "aiter":
            top_k_per_row_decode(x, 1, lengths.reshape(-1), dst, rows, x.stride(0), x.stride(1), k=k)
        else:
            load_vllm_ops()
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
        fn = lambda: [topk_call(lo, hi) for lo, hi in pieces]  # noqa: E731
    elif a.part == "logits":
        fn = lambda: [scores_call(lo, hi) for lo, hi in pieces]  # noqa: E731
    else:
        fn = lambda: [(scores_call(lo, hi), topk_call(lo, hi)) for lo, hi in pieces]  # noqa: E731
    if not getattr(a, "check_rows", 0):
        return fn
    if a.part != "both":
        return fn, None, {}

    def check(_):
        lo, hi = pieces[-1]
        try:
            res = {"rule": PREFILL_INDEXER_CHECK_RULE,
                   "topk": prefill_indexer_check(torch, logits[:hi - lo], row_ends[lo:hi], out[lo:hi], a.topk,
                                                 a.check_rows, lo)}
            if a.source:
                res["candidates"] = prefill_indexer_check(torch, scores[:hi - lo], block_ends[lo:hi], cand[lo:hi],
                                                          INDEXER_CANDIDATES, a.check_rows, lo)
            res["passed"] = all(v["rows_exact_up_to_ties"] == v["rows"] for k, v in res.items()
                                if k in ("topk", "candidates"))
            return res
        except Exception as error:  # noqa: BLE001 - a failed check is recorded, the timing goes on
            return {"rule": PREFILL_INDEXER_CHECK_RULE, "error": f"{type(error).__name__}: {error}"}
    return fn, check, {}


def prefill_step_rows(torch, requests: list, ratio: int, dev):
    """Each row of a step's requests (PREFIX, TOKENS) in order: its request and its exclusive compressed key bound
    (PREFIX + r + 1) // ratio, as int64 / int32 tensors on dev."""
    req = torch.cat([torch.full((t,), i, dtype=torch.int64) for i, (_, t) in enumerate(requests)])
    pos = torch.cat([torch.arange(p, p + t, dtype=torch.int64) for p, t in requests])
    return req.to(dev), ((pos + 1) // ratio).to(torch.int32).to(dev)


def spread_candidates(torch, row_ends, blocks: int = INDEXER_CANDIDATES, block: int = CANDIDATE_BLOCK):
    """A candidate source's lists for rows bounded by row_ends: min(visible blocks, `blocks`) distinct block ids
    spread evenly over each row's visible blocks ceil(end / block) (spread_rows), -1 padded, [rows, blocks] int32."""
    nb = (row_ends.to(torch.int64) + block - 1) // block
    n = nb.clamp_max(blocks)
    sc = torch.arange(blocks, dtype=torch.int64, device=row_ends.device)
    ids = sc[None, :] * nb[:, None] // n.clamp_min(1)[:, None]
    return torch.where(sc[None, :] < n[:, None], ids, torch.full_like(ids, -1)).to(torch.int32).contiguous()


def prefill_indexer_step_call(a, torch, dev):
    """prefill-indexer --requests / --consumer: vLLM's indexer over a prefill step as image fa6a0f2b launches it
    (v1/attention/ops/rocm_paged_mxfp4_indexer.py). Every dense chunk (layout "chunks") is one varlen launch of
    paged_mxfp4_mqa_logits over its rows and requests (query_start_loc, each request's compressed context and block
    table row; --source with the block maxima), FP32 logits [rows, chunk width], then _topk (VLLM_TOPK_RULE; --source
    the candidate top-2,048 first) or, --consumer, apply_candidate_mask to the candidates before it
    (_dense_prefill). --consumer's gathering chunks run as "gather_launches" (_gather_prefill): the request's pool
    (aiter build_candidate_gather, built once a launch and reused by every consumer layer), the gather launch over
    its pool columns, and _compact_topk. Inputs: random MXFP4 bytes with e8m0 scales near 1, each request's pages a
    seeded permutation of its own; the source's candidates spread_candidates. Parts: logits (the scorer launches;
    with --consumer the mask too), topk (the selects, over logits one untimed scorer pass wrote at the full width,
    masked for consumers), both, pool (--consumer: build_candidate_gather of every launch alone). Logits share one
    buffer sized for the largest chunk, as vLLM's allocator reuses one."""
    from aiter.ops.triton.attention import pa_mqa_logits_mxfp4 as pa
    from aiter.ops.topk import top_k_per_row_decode
    L = a.layout
    reqs = [tuple(r) for r in L["request_list"]]
    T, page, ratio = L["rows"], L["page_entries"], L["ratio"]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    heads, dim = 32, 128
    nbytes = dim // 2 + dim // 32

    def rbytes(shape, lo=0, hi=256):
        return torch.randint(lo, hi, shape, device=dev, dtype=torch.int32, generator=g).to(torch.uint8)

    q = rbytes((T, heads, dim // 2))
    q_scale = rbytes((T, heads, dim // 32), 124, 128)            # e8m0 2^-3 .. 2^0
    weights = torch.randn((T, heads), device=dev, generator=g, dtype=torch.float32)
    total = sum(L["pages"])
    flat = torch.empty((total, page * nbytes), dtype=torch.uint8, device=dev)
    flat[:, :page * dim // 2] = rbytes((total, page * dim // 2))
    flat[:, page * dim // 2:] = rbytes((total, page * dim // 32), 124, 128)
    kv = flat.view(total, page, 1, nbytes)
    perm = torch.randperm(total, device=dev, generator=g).to(torch.int32)
    block_table = torch.zeros((len(reqs), max(L["pages"])), dtype=torch.int32, device=dev)
    off = 0
    for i, n in enumerate(L["pages"]):
        block_table[i, :n] = perm[off:off + n]
        off += n
    context_lens = torch.tensor(L["widths"], dtype=torch.int32, device=dev)
    first = [sum(t for _, t in reqs[:i]) for i in range(len(reqs))] + [T]
    _, row_ends = prefill_step_rows(torch, reqs, ratio, dev)
    dense = [c for c in L["chunks"] if not c["gather"]]
    logits = torch.empty(max([(c["rows"][1] - c["rows"][0]) * c["width"] for c in dense] or [1]),
                         dtype=torch.float32, device=dev)
    out = torch.empty((T, a.topk), dtype=torch.int32, device=dev)
    scores = block_ends = cand = None
    if a.source:
        scores = torch.empty(max((c["rows"][1] - c["rows"][0]) * c["block_width"] for c in dense),
                             dtype=torch.float32, device=dev)
        block_ends = ((row_ends + CANDIDATE_BLOCK - 1) // CANDIDATE_BLOCK).to(torch.int32)
        cand = torch.empty((T, INDEXER_CANDIDATES), dtype=torch.int32, device=dev)
    if a.consumer:
        cand = spread_candidates(torch, row_ends)
    mask = compact_topk = None
    if a.consumer and dense:
        from vllm.model_executor.kernels.attention.dsa.candidate_blocks import apply_candidate_mask as mask
    if a.consumer and L.get("gather_launches"):
        from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import _compact_topk as compact_topk

    def vtopk(x, lengths, dst, k):   # vLLM's _topk (VLLM_TOPK_RULE)
        rows = x.shape[0]
        if vllm_topk_kernel(rows, x.shape[1], k) == "aiter":
            top_k_per_row_decode(x, 1, lengths.reshape(-1), dst, rows, x.stride(0), x.stride(1), k=k)
        else:
            torch.ops._C.top_k_per_row_decode(x, 1, lengths, dst, rows, x.stride(0), x.stride(1), k)

    load_vllm_ops()
    plans = []
    for c in dense:
        (t0, t1), (r0, r1), w = c["rows"], c["requests"], c["width"]
        qsl = (torch.tensor(first[r0:r1 + 1], dtype=torch.int32, device=dev).clamp(t0, t1) - t0).contiguous()
        view = logits[:(t1 - t0) * w].view(t1 - t0, w)
        sview = None if scores is None else scores[:(t1 - t0) * c["block_width"]].view(t1 - t0, c["block_width"])
        plans.append((t0, t1, r0, r1, w, qsl, view, sview))

    def scorer(plan, ends=None):
        t0, t1, r0, r1, w, qsl, view, sview = plan
        extra = {} if sview is None else dict(calc_block_scores=True, block_scores=sview,
                                               candidate_block_size=CANDIDATE_BLOCK)
        pa.paged_mxfp4_mqa_logits(q[t0:t1], q_scale[t0:t1], kv, weights[t0:t1], context_lens[r0:r1],
                                  block_table[r0:r1], w, out_logits=view, clean_logits=False,
                                  row_ends=row_ends[t0:t1] if ends is None else ends, query_start_loc=qsl, **extra)
        if mask is not None:
            mask(view, None, row_ends[t0:t1], cand[t0:t1], CANDIDATE_BLOCK)

    def select(plan):
        t0, t1, _, _, _, _, view, sview = plan
        if sview is not None:
            vtopk(sview, block_ends[t0:t1], cand[t0:t1], INDEXER_CANDIDATES)
        vtopk(view, row_ends[t0:t1], out[t0:t1], a.topk)

    pool_cols = L.get("pool_cols", 0)
    launches = []
    for gl in L.get("gather_launches", []):
        (t0, t1), i = gl["rows"], gl["request"]
        launches.append((t0, t1, i, block_table[i:i + 1]))
    compact = torch.empty(max([t1 - t0 for t0, t1, _, _ in launches] or [1]) * max(pool_cols, 1),
                          dtype=torch.float32, device=dev)

    def build_pool(gl):
        t0, t1, i, bt = gl
        return pa.build_candidate_gather(cand[t0:t1], row_ends[t0:t1], bt.expand(t1 - t0, -1), kv, heads, dim,
                                         CANDIDATE_BLOCK)

    pools = [build_pool(gl) for gl in launches] if a.part != "pool" else []

    def gather_scorer(gl, pool):
        t0, t1, i, bt = gl
        n = t1 - t0
        gather, slot_ends = pool
        pa.paged_mxfp4_mqa_logits(q[t0:t1].view(1, n, heads, dim // 2), q_scale[t0:t1].view(1, n, heads, dim // 32),
                                  kv, weights[t0:t1], context_lens[i:i + 1], bt, pool_cols,
                                  out_logits=compact[:n * pool_cols].view(n, pool_cols), clean_logits=False,
                                  row_ends=slot_ends, use_gather=True, candidates=gather)

    def gather_select(gl, pool):
        t0, t1, _, _ = gl
        gather, slot_ends = pool
        compact_topk(compact[:(t1 - t0) * pool_cols].view(t1 - t0, pool_cols), slot_ends, out[t0:t1],
                     gather["positions"], CANDIDATE_BLOCK)

    if a.part == "pool":
        return lambda: [build_pool(gl) for gl in launches]
    if a.part == "topk":
        for plan in plans:   # every column a select reads holds a score (masked for consumers), untimed
            full = torch.full((plan[1] - plan[0],), plan[4], dtype=torch.int32, device=dev)
            scorer(plan, full)
        for gl, pool in zip(launches, pools):
            gather_scorer(gl, pool)
        torch.cuda.synchronize()
        return lambda: ([select(p) for p in plans], [gather_select(gl, pool) for gl, pool in zip(launches, pools)])
    if a.part == "logits":
        return lambda: ([scorer(p) for p in plans], [gather_scorer(gl, pool) for gl, pool in zip(launches, pools)])
    return lambda: ([(scorer(p), select(p)) for p in plans],
                    [(gather_scorer(gl, pool), gather_select(gl, pool)) for gl, pool in zip(launches, pools)])


VLLM_TOPK_RULE = (
    "vLLM's _topk (v1/attention/ops/rocm_paged_mxfp4_indexer.py, image fa6a0f2b l.580-618): aiter's "
    "top_k_per_row_decode when the logits are at least k wide and not (kernel rows < 128 and k < 2048), else vLLM's "
    "torch.ops._C.top_k_per_row_decode; kernel rows = the rows of the call, or its step_rows argument (a decode "
    "step's rows when the logits hold one TP rank's slice; _dense_prefill passes none)")


def vllm_topk_kernel(rows: int, width: int, k: int, step_rows=None) -> str:
    """VLLM_TOPK_RULE: "aiter" or "vllm", the top-k the image's _topk launches on [rows, width] logits for k."""
    kernel_rows = rows if step_rows is None else step_rows
    return "aiter" if width >= k and not (kernel_rows < 128 and k < 2048) else "vllm"


def load_vllm_ops() -> list:
    """vLLM's custom ops as its ROCm platform loads them: vllm._C guarded (vllm/platforms/interface.py
    import_kernels: try / except ImportError; image fa6a0f2b ships no vllm._C, only vllm/_C_stable_libtorch.abi3.so),
    then vllm._C_stable_libtorch (platforms/rocm.py), which registers torch.ops._C.top_k_per_row_decode and
    top_k_per_row_decode_remap. Returns the modules loaded."""
    loaded = []
    try:
        import vllm._C  # noqa: F401
        loaded.append("vllm._C")
    except ImportError:
        pass
    import vllm._C_stable_libtorch  # noqa: F401
    loaded.append("vllm._C_stable_libtorch")
    return loaded


PREFILL_INDEXER_CHECK_RULE = (
    "prefill-indexer --check-rows N (--part both): after one call, N rows spread evenly over the last launch's rows; "
    "row r's reference is torch.topk (k = min(K, bound)) over the FP32 values the launch wrote for it, columns "
    "[0, bound) (logits: bound = row_ends[r], K = --topk; candidates: the 8-token block maxima, bound = "
    "ceil(row_ends[r] / 8), K = 2,048); its selection is the kernel's output row without -1 entries. overlap = "
    "|selection & reference| / k; a row is exact up to ties when it holds k distinct in-range columns, each with a "
    "value >= the reference's k-th (a tie at the boundary may pick either column). Reported: rows, the mean and "
    "minimum overlap and the rows exact up to ties; passed when every checked row is.")


def prefill_indexer_check(torch, values, bounds, picks, k, n, first_row=0):
    """PREFILL_INDEXER_CHECK_RULE over one launch: values [rows, width] FP32 the launch wrote, bounds [rows] its
    rows' exclusive column bounds, picks [rows, >= k] the kernel's selections (-1 padded); n rows spread evenly."""
    rows = values.shape[0]
    take = sorted({int(i * (rows - 1) / max(1, n - 1)) for i in range(min(n, rows))}) if rows else []
    overlaps, exact = [], 0
    for i in take:
        b = int(bounds[i])
        kk = min(k, b)
        if kk <= 0:
            continue
        x = values[i, :b].float()
        ref_vals, ref_idx = torch.topk(x, kk)
        sel = picks[i, :k].long()
        sel = sel[sel >= 0]
        ref_set, sel_list = set(ref_idx.tolist()), sel.tolist()
        overlaps.append(len(ref_set & set(sel_list)) / kk)
        ok = (len(sel_list) == kk and len(set(sel_list)) == kk and all(0 <= c < b for c in sel_list)
              and bool((x[sel] >= ref_vals[-1]).all()))
        exact += ok
    return {"rows": len(overlaps), "first_row": first_row + (take[0] if take else 0), "k": k,
            "mean_overlap": sum(overlaps) / len(overlaps) if overlaps else None,
            "min_overlap": min(overlaps) if overlaps else None, "rows_exact_up_to_ties": exact}


_WO_A_INPUTS = {}


def wo_a_inputs(a, torch, dev):
    """The seeded operands of one row count (kept across the parts and timings of that count): BF16 x, its MXFP8
    codes and scales, the E4M3 weight codes row-major and preshuffled, and its 32 x 32 exponents."""
    key = (a.rows, a.seed)
    if key in _WO_A_INPUTS:
        return _WO_A_INPUTS[key]
    _WO_A_INPUTS.clear()
    from amd_kernels.gemm.mxfp8_common.reference import quantize_mxfp8
    from aiter.ops.shuffle import shuffle_weight
    g = torch.Generator(device=dev).manual_seed(a.seed)
    G, N, K, B = WO_A_GROUPS, WO_A_N, WO_A_K, MX_BLOCK
    x = torch.randn((a.rows, G * K), device=dev, generator=g, dtype=torch.float32).to(torch.bfloat16)
    codes = torch.empty((a.rows, G * K), dtype=torch.float8_e4m3fn, device=dev)
    scales = torch.empty((a.rows, G * K // B), dtype=torch.uint8, device=dev)
    step = max(1, (1 << 24) // (G * K))
    for lo in range(0, a.rows, step):  # the reference quantizer in FP32, a slice at a time
        c, e = quantize_mxfp8(x[lo:lo + step])
        codes[lo:lo + step], scales[lo:lo + step] = c, e
    w = torch.randn((G * N, K), device=dev, generator=g, dtype=torch.float32).to(torch.float8_e4m3fn)
    w_exp = torch.randint(120, 125, (G, N // B, K // B), device=dev, generator=g, dtype=torch.int32).to(torch.uint8)
    w_shuf = shuffle_weight(w, layout=(16, 16))
    _WO_A_INPUTS[key] = (x, codes, scales, w, w_shuf, w_exp)
    return _WO_A_INPUTS[key]


def wo_a_call(a, torch, dev):
    """One SEQ at a.rows rows: (call, check, {}), the call returning its output ((codes, scales) for an MXFP8 output,
    else BF16 [M, 8,192]), check (with --check) wo_a_check on that output."""
    import amd_kernels.gemm as ak_gemm
    x, codes, scales, w, w_shuf, w_exp = wo_a_inputs(a, torch, dev)
    G, N, K, B = WO_A_GROUPS, WO_A_N, WO_A_K, MX_BLOCK
    atoms = a.atoms
    quant = None
    if "input-quant" in atoms or "out-quant" in atoms:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize as quant
    if any(atom.startswith("grouped-") for atom in atoms):
        ak_gemm.warmup_mxfp8_grouped_gemm(dev, G, N, K)  # before any capture, as vLLM's post_load does
    if "aiter-bmm" in atoms:
        from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale_bpreshuffle as aiter_bmm

    def run():
        xc, xs, out = codes, scales, None
        for atom in atoms:
            if atom == "input-quant":
                xc, xs = quant(x)
            elif atom == "grouped-mxfp8":
                out = ak_gemm.mxfp8_grouped_gemm_mxfp8(xc, xs, w_shuf, w_exp)
            elif atom == "grouped-bf16":
                out = ak_gemm.mxfp8_grouped_gemm(xc, xs, w_shuf, w_exp)
            elif atom == "aiter-bmm":
                out = aiter_bmm(xc.view(a.rows, G, K), w_shuf.view(G, N, K), xs.view(a.rows, G, K // B), w_exp,
                                torch.bfloat16).view(-1, G * N)
            elif atom == "out-quant":
                out = quant(out)
        return out
    return run, ((lambda out: wo_a_check(a, torch, out)) if a.reference_check else None), {}


def error_stats(chunks) -> dict:
    """max_abs, rel_l2 and cos of the outputs against their references and the reference's max abs value, summed
    over (got, ref) chunks of rows (each made FP32: a large output is compared a slice at a time), and the rows."""
    err2 = ref2 = got2 = dot = max_abs = ref_max = 0.0
    rows = 0
    for got, ref in chunks:
        g, r = got.float(), ref.float()
        d = g - r
        err2 += float((d * d).sum())
        ref2 += float((r * r).sum())
        got2 += float((g * g).sum())
        dot += float((g * r).sum())
        max_abs = max(max_abs, float(d.abs().max()))
        ref_max = max(ref_max, float(r.abs().max()))
        rows += g.shape[0]
    return {"max_abs": max_abs, "rel_l2": math.sqrt(err2 / ref2) if ref2 else 0.0,
            "cos": dot / math.sqrt(got2 * ref2) if got2 and ref2 else 0.0, "ref_max_abs": ref_max, "rows": rows}


def wo_a_check(a, torch, out) -> dict:
    """--check: the SEQ's output against the FP32 references (see the header), every row (error_stats)."""
    from amd_kernels.gemm.mxfp8_common.reference import dequantize_mxfp8
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096.reference import dequantize_weight
    x, codes, scales, w, _, w_exp = wo_a_inputs(a, torch, out[0].device if isinstance(out, tuple) else out.device)
    G, N, K = WO_A_GROUPS, WO_A_N, WO_A_K
    got = dequantize_mxfp8(*out) if isinstance(out, tuple) else out.float()
    wf = dequantize_weight(w, w_exp)
    step = max(1, (1 << 22) // (G * K))

    def chunks(src):
        for lo in range(0, a.rows, step):
            hi = min(a.rows, lo + step)
            xin = dequantize_mxfp8(codes[lo:hi], scales[lo:hi]) if src == "codes" else x[lo:hi].float()
            ref = torch.einsum("mgk,gnk->mgn", xin.view(hi - lo, G, K), wf).reshape(hi - lo, G * N)
            yield got[lo:hi], ref.to(torch.bfloat16)
    return {"output": "mxfp8 (dequantized)" if isinstance(out, tuple) else "bf16",
            "kernel": error_stats(chunks("codes")), "bf16_input": error_stats(chunks("x"))}


def mxfp8_block32_weight(torch, n, k, gen, dev):
    """A seeded E4M3 weight [N, K] ~ N(0, 0.02) quantized per 32 x 32 block as the checkpoint stores it: codes and
    E8M0 block exponents [N / 32, K / 32] (the reference's rule: e = clamp(ceil(log2(amax / 448)) + 127, 0, 254))."""
    w = torch.randn(n, k, generator=gen, device=dev, dtype=torch.float32) * 0.02
    blocks = w.view(n // MX_BLOCK, MX_BLOCK, k // MX_BLOCK, MX_BLOCK)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(torch.finfo(torch.float32).tiny)
    e = (amax / 448.0).log2().ceil().add(127).clamp(0, 254)
    codes = (blocks * torch.exp2(127 - e)[:, None, :, None]).view(n, k).to(torch.float8_e4m3fn)
    return codes, e.to(torch.uint8)


def akr_linear_blocker(G, m: int, n: int, k: int, out_dtype, prequant: bool):
    """The dense_gemm route's answer at M x N x K (None: the route serves it), from amd_kernels.gemm.mxfp8_common.gemm
    `G`: image fa6a0f2b's prepared linear asks G._rows_blocker(m, n, k, out_dtype, prequant) (Mxfp8Linear.blocker;
    its mxfp8_linear_blocker takes tensors, x, weight, weight_scale), image 656af39d's G.mxfp8_linear_blocker took
    (m, n, k, out_dtype, prequant)."""
    rows = getattr(G, "_rows_blocker", None)
    if rows is not None:
        return rows(m, n, k, out_dtype, prequant)
    return G.mxfp8_linear_blocker(m, n, k, out_dtype, prequant)


def dense_gemm_call(a, torch, dev):
    """The dense-gemm case: (call, check, record), check the output against amd_kernels' reference on --check-rows
    rows, record "aiter_row" (aiter's tuned row for M, N, K, 32x32) and "akr_blocker" (the amd_kernels route's
    answer)."""
    from amd_kernels.gemm.mxfp8_common import reference as ref
    m, n, k = a.rows, a.n, a.k
    gen = torch.Generator(device=dev).manual_seed(a.seed + m)
    w_codes, w_exp = mxfp8_block32_weight(torch, n, k, gen, dev)
    w_rows = w_exp.repeat_interleave(MX_BLOCK, dim=0)
    x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
    x_codes, x_exp = ref.quantize_mxfp8(x)
    e8m0 = torch.float8_e8m0fnu
    record = {"aiter_row": None, "akr_blocker": None}
    if a.entry == "aiter":
        from aiter import gemm_a8w8_blockscale_bpreshuffle
        from aiter.ops.shuffle import shuffle_weight
        try:
            from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
            row = get_mxscale_bpreshuffle_config(m, n, k, "32x32")
            record["aiter_row"] = None if row is None else {
                key: (v if isinstance(v, (int, float, str)) else str(v)) for key, v in dict(row).items()}
        except Exception as error:  # noqa: BLE001 - record, never fail a measurement on the lookup
            record["aiter_row"] = f"lookup failed: {type(error).__name__}: {error}"
        w_sh = shuffle_weight(w_codes, layout=(16, 16))
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

        def call():
            gemm_a8w8_blockscale_bpreshuffle(x_codes, w_sh, x_exp.view(e8m0), w_exp.view(e8m0), torch.bfloat16,
                                             out=out)
            return out
    else:
        from amd_kernels.gemm.mxfp8_common import gemm as G
        w_p, ws_p = G.preshuffle_mxfp8_weight(w_codes, w_rows)
        record["akr_blocker"] = akr_linear_blocker(G, m, n, k, torch.bfloat16, a.entry == "akr-gemm")
        G.warmup_mxfp8_gemm_weight(w_p, ws_p, max(m, 1024), torch.bfloat16)
        if a.entry == "akr-linear":
            def call():
                return G.mxfp8_linear(x, w_p, ws_p, torch.bfloat16)
        else:
            def call():
                return G.mxfp8_gemm(x_codes, x_exp, w_p, ws_p, torch.bfloat16)

    def check(got):
        c = min(a.check_rows, m)
        want = ref.mxfp8_gemm_reference(x_codes[:c], x_exp[:c], w_codes, w_rows)
        res = {**error_stats([(got[:c], want)]), "reference": "amd_kernels mxfp8_gemm_reference",
               "cos_min": ref.COS_MIN, "rel_l2_max": ref.REL_L2_MAX}
        res["ok"] = res["cos"] >= ref.COS_MIN and res["rel_l2"] <= ref.REL_L2_MAX
        return res
    return call, check, record


def o_proj_check(grouped_ref, ref, codes, scales, wa, sa, wb, sb, z, out):
    """Check both entries against their own inputs, and the chain from the original codes independently."""
    def stage(got, want, limit):
        stats = error_stats([(got, want)])
        return {**stats, "cos_min": ref.COS_MIN, "rel_l2_max": limit,
                "ok": stats["cos"] >= ref.COS_MIN and stats["rel_l2"] <= limit}

    rows = sb.repeat_interleave(MX_BLOCK, dim=0)
    expected = grouped_ref.grouped_gemm_reference(codes, scales, wa, sa)
    if isinstance(z, tuple):
        first = stage(ref.dequantize_mxfp8(*z), ref.dequantize_mxfp8(*ref.quantize_mxfp8(expected)),
                      grouped_ref.QUANT_REL_L2_MAX)
        dense = ref.mxfp8_gemm_reference(*z, wb, rows)
    else:
        first = stage(z, expected, grouped_ref.REL_L2_MAX)
        dense = ref.mxfp8_linear_reference(z, wb, rows)
    second = stage(out, dense, ref.REL_L2_MAX)
    composed = ref.mxfp8_linear_reference(expected, wb, rows)
    return {"wo_a": first, "wo_b": second, "ok": first["ok"] and second["ok"],
            "composed": error_stats([(out, composed)])}


def o_proj_call(a, torch, dev):
    """Pinned _o_proj with both routes enabled, one TP rank, no codes request or reduce-scatter."""
    import amd_kernels.gemm as gemm
    from amd_kernels.gemm.mxfp8_common import reference as ref
    from amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096 import reference as grouped_ref
    from aiter import gemm_a8w8_blockscale_bpreshuffle
    from aiter.ops.batched_gemm_op_a8w8 import lookup_mxscale_bmm_config
    from aiter.ops.gemm_op_a8w8 import get_mxscale_bpreshuffle_config
    from aiter.ops.shuffle import shuffle_weight

    m, n, k = a.rows, WO_B_N, WO_B_K
    layout = a.layout
    if not gemm.available():
        raise ValueError("o-proj: unsupported runtime, requires gfx950 with FlyDSL")
    # rocm_native._flydsl_fallback and rocm_aiter_ops.is_mxfp8_block32_bpreshuffle_gemm_tuned
    for probe in (1, 8192):
        if not lookup_mxscale_bmm_config(WO_A_GROUPS, probe, WO_A_N, WO_A_K, w_scale_block="32x32",
                                          bpreshuffle=True) or not get_mxscale_bpreshuffle_config(probe, n, k, "32x32"):
            raise ValueError(f"o-proj: unsupported AITER preshuffle (missing 32x32 tuning at M={probe})")
    _, codes, scales, wa, wa_sh, sa = wo_a_inputs(a, torch, dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed + m)
    wb, sb = mxfp8_block32_weight(torch, n, k, gen, dev)
    wb_sh = shuffle_weight(wb, layout=(16, 16))

    def require(name, value, shape, dtype):
        if (list(value.shape) != shape or value.dtype != dtype or not value.is_contiguous()
                or value.device != codes.device):
            raise ValueError(f"o-proj: expected contiguous {name} {shape} {dtype} on {codes.device}")

    fp8 = torch.float8_e4m3fn
    require("attention codes", codes, layout["attention_codes"], fp8)
    require("attention scales", scales, layout["attention_scales"], torch.uint8)
    require("wo_a weight", wa_sh, layout["wo_a_weight"], fp8)
    require("wo_a scales", sa, layout["wo_a_scales"], torch.uint8)
    require("wo_b weight", wb_sh, layout["wo_b_weight"], fp8)
    require("wo_b scales", sb, layout["wo_b_block_scales"], torch.uint8)

    grouped = gemm.prepare_mxfp8_grouped_gemm(wa_sh, sa, WO_A_GROUPS)
    reason = grouped if isinstance(grouped, str) else grouped.blocker(codes, scales)
    record = {"experiment": "isolated output projection", "wo_a_blocker": reason,
              "wo_b_min_rows": WO_B_MIN_ROWS, "wo_b_blocker": "not queried",
              "excluded": "attention, inverse RoPE and input quantization"}
    dense = None
    if reason is not None:
        # Both routes decline. With preshuffled weights _o_proj falls through to AITER's batched GEMM.
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        bmm_row = lookup_mxscale_bmm_config(WO_A_GROUPS, m, WO_A_N, WO_A_K, w_scale_block="32x32", bpreshuffle=True)
        if not bmm_row:
            raise ValueError(f"o-proj: unsupported AITER wo_a at {m} rows")
        record["bmm_row"] = {key: str(value) for key, value in bmm_row.items()}
        stock = argparse.Namespace(rows=m, seed=a.seed, atoms=["aiter-bmm"], reference_check=False)
        bmm, _, _ = wo_a_call(stock, torch, dev)
        grouped = None
    elif m >= WO_B_MIN_ROWS:
        dense = gemm.prepare_mxfp8_linear(wb, sb, weight_preshuffled=wb_sh, max_num_tokens=WO_A_GROUPED_MAX_ROWS)
        # Only the blocker sees the attention width. The call gets [M, 8192].
        record["wo_b_blocker"] = dense if isinstance(dense, str) else dense.blocker(codes)
        if record["wo_b_blocker"] is not None:
            dense = None

    if dense is not None:
        grouped = gemm.prepare_mxfp8_grouped_gemm(wa_sh, sa, WO_A_GROUPS, mxfp8_out=False)
        problem = grouped if isinstance(grouped, str) else grouped.blocker(codes, scales)
        if problem is not None:
            raise ValueError(f"o-proj: unsupported grouped BF16 entry: {problem}")
        from amd_kernels.gemm.mxfp8_n5120_k8192 import kernel
        row = kernel.row(kernel.LINEAR, m)
        if not row or row[0] != "common" or not row[2] or row[3][0] != "decode":
            raise ValueError(f"o-proj: unsupported dense row {row}")
        tile = kernel.common_config(row[3]).tile_m
        padded = math.ceil(m / tile) * tile
        record.update(atoms=["grouped-bf16", "mxfp8_e4m3_quantize_shuffled", "decode"],
                      dense_row=row, shuffled_codes=[padded, k],
                      shuffled_scales=[math.ceil(padded / 32) * 32, k // MX_BLOCK])
    else:
        row = get_mxscale_bpreshuffle_config(m, n, k, "32x32")
        if not row:
            raise ValueError(f"o-proj: unsupported AITER wo_b at {m} rows")
        record["aiter_row"] = {key: str(value) for key, value in row.items()}
        record["atoms"] = ["grouped-mxfp8", "aiter"] if grouped is not None else ["aiter-bmm", "out-quant", "aiter"]

    def run():
        z = grouped(codes, scales) if grouped is not None else bmm()
        if dense is not None or grouped is None:
            require("wo_a BF16", z, [m, k], torch.bfloat16)
        if dense is not None:
            out = dense(z)
        else:
            xc, xs = z if grouped is not None else mxfp8_e4m3_quantize(z)
            require("wo_b codes", xc, [m, k], fp8)
            require("wo_b scales", xs, [m, k // MX_BLOCK], torch.uint8)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            gemm_a8w8_blockscale_bpreshuffle(xc, wb_sh, xs.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu),
                                             torch.bfloat16, out=out)
        require("wo_b BF16", out, layout["output_bf16"], torch.bfloat16)
        return z, out

    def check(outputs):
        return o_proj_check(grouped_ref, ref, codes, scales, wa, sa, wb, sb, *outputs)
    return run, check, record


def topk_contract(torch, logits, bias, top_k: int, scale: float):
    """The sqrt-softplus top-k's torch contract: (ids int64 [M, k], weights FP32 [M, k]), ties to the lower id."""
    scores = torch.where(logits > 20.0, logits, torch.nn.functional.softplus(logits)).sqrt()
    ids = (scores + bias).argsort(dim=1, descending=True, stable=True)[:, :top_k]
    picked = scores.gather(1, ids)
    return ids, picked / picked.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny) * scale


def dump_case(a, record: dict, arrays: dict) -> None:
    """--dump: each array's raw bytes as DIR/<case>.<name>.<f32|i32> and DIR/<case>.dump.json naming them."""
    if not a.dump:
        return
    os.makedirs(a.dump, exist_ok=True)
    case = case_name(a)
    files = {}
    for name, t in arrays.items():
        suffix = {4: "f32" if t.is_floating_point() else "i32"}[t.element_size()]
        path = os.path.join(a.dump, f"{case}.{name}.{suffix}")
        t.detach().contiguous().cpu().numpy().tofile(path)
        files[name] = {"file": os.path.basename(path), "shape": list(t.shape), "dtype": suffix}
    with open(os.path.join(a.dump, f"{case}.dump.json"), "w") as fh:
        json.dump({"case": case, "part": a.part, **record, "files": files}, fh, indent=1, sort_keys=True)
        fh.write("\n")


def router_route_call(a, torch, dev):
    """The route parts (topk, prompt-topk, remap): (call, check, record); the check also writes --dump."""
    import struct
    m, e, k = a.rows, ROUTER_EXPERTS, ROUTER_TOPK
    gen = torch.Generator(device=dev).manual_seed(a.seed + m)
    if a.part == "remap":
        import importlib.util
        import numpy as np
        import vllm
        # akr_eplb.py by its path: importing vllm.models.deepseek_v41 would build the whole ROCm model package
        path = os.path.join(os.path.dirname(vllm.__file__), "models", "deepseek_v41", "amd", "akr_eplb.py")
        spec = importlib.util.spec_from_file_location("akr_eplb", path)
        akr_eplb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(akr_eplb)
        perm = akr_eplb.LayerPerm(np.asarray(remap_plan(e, ROUTER_REDUNDANT, a.seed)), layer=ROUTER_REMAP_LAYER,
                                  rank=ROUTER_REMAP_RANK, world=ROUTER_EP)
        ids = torch.rand(m, e, generator=gen, device=dev).topk(k, dim=1).indices.to(torch.int32).contiguous()
        l2p, count = perm.tables(ids.device)  # allocated before the graph capture

        def call():
            return perm.remap(ids)

        def check(out):
            ref = perm.remap_reference(ids.cpu().numpy())
            got = out.cpu().numpy()
            record = {"rows": m, "experts": e, "top_k": k, "salt": int(perm.salt), "max_replicas": int(perm.max_rep),
                      "slots": int(perm.n_slots), "layer": ROUTER_REMAP_LAYER, "rank": ROUTER_REMAP_RANK}
            dump_case(a, record, {"in": ids, "l2p": l2p.view(e, perm.max_rep), "count": count, "out": out})
            return {"routes": int(got.size), "routes_equal_reference": int((got == ref).sum()), "salt": int(perm.salt),
                    "max_replicas": int(perm.max_rep), "reference": "LayerPerm.remap_reference"}
        return call, check, {}
    logits = torch.randn(m, e, generator=gen, device=dev, dtype=torch.float32)
    bias = torch.linspace(-0.05, 0.05, e, device=dev, dtype=torch.float32)
    weights = torch.empty((m, k), dtype=torch.float32, device=dev)
    ids = torch.empty((m, k), dtype=torch.int32, device=dev)
    record = {}
    if a.part == "topk":
        import amd_kernels.moe  # noqa: F401 - the package's entry registration
        from amd_kernels.moe.router_sqrtsoftplus_top6_h5120_e384 import host
        ksp = host._tile(m, True)[2]
        partials = torch.zeros((ksp, m, e), dtype=torch.float32, device=dev)
        partials[0].copy_(logits)
        pad = torch.zeros(m, dtype=torch.bool, device=dev)
        exe = host._topk_exe(ksp, True)
        scale_bits = struct.unpack("<i", struct.pack("<f", ROUTER_SCALE))[0]
        record = {"ksp": ksp, "partials_bytes": 4 * ksp * m * e}

        def call():
            host._run_compiled(exe, partials.data_ptr(), bias.data_ptr(), pad.data_ptr(), weights.data_ptr(),
                               ids.data_ptr(), m, scale_bits, torch.cuda.current_stream())
            return weights, ids
    else:
        from vllm import _custom_ops as ops
        token_expert = torch.empty((m, k), dtype=torch.int32, device=dev)

        def call():
            ops.topk_hash_softplus_sqrt(weights, ids, token_expert, logits, True, ROUTER_SCALE, bias, None, None,
                                        is_padding=None)
            return weights, ids

    def check(out):
        got_w, got_ids = out
        ref_ids, ref_w = topk_contract(torch, logits, bias, k, ROUTER_SCALE)
        dump_case(a, {"rows": m, "experts": e, "top_k": k, "scale": ROUTER_SCALE, "renormalize": True, **record},
                  {"logits": logits, "bias": bias, "ids": got_ids, "weights": got_w})
        return {"rows": m, "ids_rows_equal": int((got_ids.long() == ref_ids).all(dim=1).sum().item()),
                "weights_max_abs": (got_w - ref_w).abs().max().item(), "reference": "topk_contract", **record}
    return call, check, record


def router_call(a, torch, dev):
    """The router case: (call, check, {}), check the logits against FP32 x @ W^T on --check-rows rows (gemm: the
    partials summed, with the tile), with both the ids against the package's reference."""
    if a.part in ROUTER_ROUTE_PARTS:
        return router_route_call(a, torch, dev)
    m, h, e = a.rows, ROUTER_HIDDEN, ROUTER_EXPERTS
    gen = torch.Generator(device=dev).manual_seed(a.seed + m)
    x = torch.randn(m, h, generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn(e, h, generator=gen, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    bias = torch.randn(e, generator=gen, device=dev, dtype=torch.float32) * 0.01
    c = min(a.check_rows, m)
    if a.part == "torch-mm":
        def call():
            return torch.mm(x, w.T, out_dtype=torch.float32)
        return call, (lambda got: error_stats([(got[:c], x[:c].float() @ w.float().T)])), {}
    import amd_kernels.moe as moe
    from amd_kernels.moe.router_sqrtsoftplus_top6_h5120_e384 import host, reference as rref
    w_sh = moe.router_shuffle_gate(w, ROUTER_TOPK)
    pad = torch.zeros(m, dtype=torch.bool, device=dev)
    if a.part == "both":
        def call():
            return moe.router_topk(x, w_sh, bias, ROUTER_TOPK, 1.5, is_padding=pad, weight_shuffled=True)

        def check(out):
            weights, ids = out
            ref_w, ref_ids = rref.router_topk_reference(x[:c], w, bias, 1.5)
            same = (ids[:c].long().sort(dim=1).values == ref_ids.long().sort(dim=1).values).all(dim=1)
            return {"rows": c, "ids_rows_equal": int(same.sum().item()),
                    "weights_max_abs": (weights[:c] - ref_w.float()).abs().max().item(),
                    "reference": "router_topk_reference"}
        return call, check, {}
    tile = host._tile(m, True)
    partials = torch.empty((tile[2], m, e), dtype=torch.float32, device=dev)
    exe = host._gemm_exe(*tile, True)

    def call():
        host._run_compiled(exe, x.data_ptr(), w_sh.data_ptr(), partials.data_ptr(), m, x.stride(0),
                           torch.cuda.current_stream())
        return partials
    return call, (lambda got: {**error_stats([(got.sum(0)[:c], x[:c].float() @ w.float().T)]),
                               "tile": list(tile)}), {}


def mhc_inputs(a, torch, dev):
    """The seam's seeded inputs at a.rows rows (the header's distributions)."""
    m, n, h = a.rows, MHC_STREAMS, MHC_HIDDEN
    g = torch.Generator(device=dev).manual_seed(a.seed)
    bf = dict(device=dev, dtype=torch.bfloat16, generator=g)
    f32 = dict(device=dev, dtype=torch.float32, generator=g)
    residual = torch.randn(m, n, h, **bf)
    sublayer = torch.randn(m, h, **bf)
    norm_weight = torch.randn(h, **bf)
    fn = torch.randn(MHC_MIX, n * h, **f32).mul_(0.01)
    scale = torch.tensor([0.7, 1.1, 0.5], device=dev, dtype=torch.float32)
    base = torch.randn(MHC_MIX, **f32).mul_(0.01)
    post = 2.0 * torch.rand(m, n, 1, **f32)
    comb = torch.rand(m, n, n, **f32)
    comb = comb / comb.sum(-1, keepdim=True)
    pre = torch.rand(m, n, **f32)
    return dict(residual=residual, sublayer=sublayer, norm_weight=norm_weight, fn=fn, scale=scale, base=base,
                post=post, comb=comb, pre=pre)


MHC_EPS = dict(rms_eps=1e-20, hc_pre_eps=1e-6, hc_sinkhorn_eps=1e-6, hc_post_mult=2.0, norm_eps=1e-20,
               sinkhorn_repeat=20)


def mhc_call(a, torch, dev):
    """(call, check, {}): one seam launch on preallocated inputs, returning (residual_out, post, comb, layer_input,
    next_pre[, codes, scales]); check (unless --no-check) mhc_check on them."""
    x = mhc_inputs(a, torch, dev)
    e = MHC_EPS
    residual_out = torch.empty_like(x["residual"])
    if a.mhc_path == "seam":
        from amd_kernels.norm import mhc_pack_gate_weight, mhc_post_pre_rmsnorm
        packed = mhc_pack_gate_weight(x["fn"])

        def call():
            return mhc_post_pre_rmsnorm(
                x["residual"], packed, x["scale"], x["base"], x["norm_weight"], rms_eps=e["rms_eps"],
                hc_pre_eps=e["hc_pre_eps"], hc_sinkhorn_eps=e["hc_sinkhorn_eps"], hc_post_mult=e["hc_post_mult"],
                norm_eps=e["norm_eps"], sinkhorn_repeat=e["sinkhorn_repeat"], pre_mix=x["pre"],
                sublayer_out=x["sublayer"], post_mix=x["post"], comb_mix=x["comb"], residual_out=residual_out,
                quant=a.quant)
    else:
        from aiter.ops.mega_mhc import mega_mhc, mega_mhc_shuffle_fn
        packed = mega_mhc_shuffle_fn(x["fn"])

        def call():
            _, post, comb, layer, next_pre = mega_mhc(
                x["residual"], packed, x["scale"], x["base"], e["rms_eps"], e["hc_pre_eps"], e["hc_sinkhorn_eps"],
                e["hc_post_mult"], e["sinkhorn_repeat"], x["pre"], sublayer_out=x["sublayer"],
                post_layer_mix=x["post"].reshape(a.rows, MHC_STREAMS), comb_res_mix=x["comb"],
                norm_weight=x["norm_weight"], norm_eps=e["norm_eps"], residual_out=residual_out,
                w_preshuffle_bf16=True, out_dtype="mxfp8" if a.quant else "bf16", scale_row_major=a.quant)
            if a.quant:
                norm, codes, scales = layer
                return residual_out, post, comb, norm, next_pre, codes, scales
            return residual_out, post, comb, layer, next_pre
    return call, ((lambda out: mhc_check(a, torch, x, out)) if a.reference_check else None), {}


def mhc_check(a, torch, x, out) -> dict:
    """Each output against amd_kernels' torch contract: max abs error and min per-row cosine; the MXFP8 codes as
    dequantized values against the reference's quantization of the reference layer input."""
    import importlib
    ref = importlib.import_module("amd_kernels.norm.mhc_post_pre_rmsnorm_h5120.reference")
    e = MHC_EPS
    want = ref.mhc_post_pre_rmsnorm_reference(
        x["residual"], x["fn"], x["scale"], x["base"], e["rms_eps"], e["hc_pre_eps"], e["hc_sinkhorn_eps"],
        e["hc_post_mult"], e["sinkhorn_repeat"], x["pre"], x["sublayer"], x["post"], x["comb"], x["norm_weight"],
        e["norm_eps"])
    names = ("residual_out", "post", "comb", "layer_input", "next_pre")
    got = list(out[:5])
    want = list(want)
    if a.quant:
        names += ("mxfp8_dequantized",)
        got.append(ref.dequantize_mxfp8(out[5].reshape(a.rows, MHC_HIDDEN), out[6].reshape(a.rows, -1)))
        want.append(ref.dequantize_mxfp8(*ref.quantize_mxfp8_reference(want[3])))
    result, ok = {}, True
    for name, g, w in zip(names, got, want):
        g2, w2 = g.float().reshape(a.rows, -1), w.float().reshape(a.rows, -1)
        cos = torch.nn.functional.cosine_similarity(g2, w2, dim=1, eps=1e-30)
        r = {**error_stats([(g2, w2)]), "min_row_cosine": float(cos.min())}
        r["passed"] = bool(r["min_row_cosine"] >= 0.99999 and math.isfinite(r["max_abs"]))
        ok = ok and r["passed"]
        result[name] = r
    return {"tolerance": "per-row cosine >= 0.99999 (reference.py)", "passed": ok, "outputs": result}


BUILDERS = {"sparse-mla": "sparse_mla_call", "sparse-mla-prefill": "sparse_mla_prefill_call",
            "indexer": "indexer_call", "prefill-indexer": "prefill_indexer_call", "wo-a": "wo_a_call",
            "o-proj": "o_proj_call", "dense-gemm": "dense_gemm_call", "router": "router_call", "mhc": "mhc_call"}
# the subcommands that import aiter: aiter_private_dirs with --cache-dir
AITER_KERNELS = ("prefill-indexer", "sparse-mla-prefill", "wo-a", "o-proj", "dense-gemm", "router", "mhc")


def build_call(a, torch, dev):
    """(call, check, record) of the case: its subcommand's builder (BUILDERS, looked up by name) returns the call, or
    a (call, check, record) tuple when the subcommand checks its output: check (or None) turns one call's output into
    the result's "check", record holds further result fields."""
    built = globals()[BUILDERS[a.kernel]](a, torch, dev)
    return (built, None, None) if callable(built) else built


def profiled_kernels(torch, fn) -> list:
    """trace_kernels of one torch.profiler session (GPU activity only) around fn() and a device sync; the trace is
    written below TMPDIR and read back (the Chrome export holds each kernel's grid)."""
    import tempfile
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.json")
        prof.export_chrome_trace(path)
        with open(path) as fh:
            return trace_kernels(json.load(fh))


def device_times(torch, replay, flush, samples: int) -> dict:
    """--device-time profiler: the flush profiled alone, three times (its kernels' signatures), then `samples`
    (flush, replay) pairs in one profile, summarized by device_summary."""
    signatures = {kernel_signature(k) for k in profiled_kernels(torch, lambda: [flush() for _ in range(3)])}

    def pairs():
        for _ in range(samples):
            flush()
            replay()
    return device_summary(profiled_kernels(torch, pairs), signatures, samples)


def device_times_or_error(torch, replay, flush, samples: int) -> dict:
    """device_times, or {"error": ...} when the profiler fails: the event timing of the case stands either way."""
    try:
        return device_times(torch, replay, flush, samples)
    except Exception as error:  # noqa: BLE001 - a profiler failure never loses the case's event samples
        return {"source": "torch.profiler kernel records (kineto)", "error": f"{type(error).__name__}: {error}"}


def time_one(a, torch, dev, dist_timing):
    """One case of a, the one timing path of every subcommand: its call, --warmup eager calls, each after the L2
    flush; the reference check on one more call when the subcommand has one; then graph replays (eager calls with
    a case's timing_mode "eager"; a prefill-indexer call that cannot be captured runs eagerly, and its "timing" says
    so); with --device-time profiler as many more replays under the profiler ("device", device_times); the result
    dict."""
    call, check, record = build_call(a, torch, dev)
    flush = dist_timing.l2_flush(a.flush_mib << 20)
    for _ in range(a.warmup):
        flush()
        call()
    checked = {}
    if record is not None:  # a subcommand with a check: "check" is in its result, None when not asked for
        checked["check"] = None
        if check is not None:
            out = call()
            torch.cuda.synchronize()
            checked["check"] = check(out)
            del out
            if a.kernel == "o-proj" and not checked["check"]["ok"]:
                return {**describe(a), **record, **checked, "timing": "not timed: failed stage check"}
    timing = "graph replay, L2 flush before each, CUDA/HIP events"
    if getattr(a, "timing_mode", "graph") == "eager":
        replay = call
        timing = "eager calls (as vLLM's prompt step runs), L2 flush before each, CUDA/HIP events"
    else:
        try:
            graph = dist_timing.graph_capture(call)
            replay = graph.replay
        except Exception as error:  # noqa: BLE001 - a launcher that cannot be captured is timed eagerly, said so
            if a.kernel != "prefill-indexer":
                raise
            torch.cuda.synchronize()
            replay = call
            timing = (f"eager calls (graph capture failed: {type(error).__name__}), L2 flush before each, "
                      "CUDA/HIP events")
    samples = dist_timing.time_calls(replay, a.samples, before=flush)
    if getattr(a, "device_time", "off") == "profiler":
        checked["device"] = device_times_or_error(torch, replay, flush, a.samples)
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
    return {**describe(a), **(record or {}), "timing": timing, **checked,
            "runtime": {**dist_timing.runtime_versions(), "amd_kernels": ak, "aiter": aiter_version,
                        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
                        "HIP_FORCE_DEV_KERNARG": os.environ.get("HIP_FORCE_DEV_KERNARG")},
            **dist_timing.samples_us(samples)}


def main(argv=None):
    """One JSON object a case (parse_args' a.cases: prefill-indexer's starts outer and parts inner, a --rows
    subcommand's rows outer and its variants inner), all timed in this process; prints one line a case and writes
    --out as a JSON list of them (one case: the object itself), which numerics/range_compare.py reads whatever the
    file's suffix."""
    a = parse_args(argv)
    if a.kernel == "router" and a.part == "remap":
        refusal = remap_refusal()
        if refusal is not None:  # before torch or any GPU work: a clear message, no traceback
            print(refusal, file=sys.stderr, flush=True)
            return 2
    os.environ.update(cache_env(a.cache_dir))
    if a.kernel in AITER_KERNELS:
        os.environ.update(aiter_private_dirs(a.cache_dir))
    sys.path.insert(0, PROFILING)
    import dist_timing
    import torch
    dev = torch.device("cuda")
    lines = []
    for case in a.cases:
        vars(a).update(case)
        lines.append(json.dumps(time_one(a, torch, dev, dist_timing)))
        print(lines[-1], flush=True)
        if len(a.cases) > 1:
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as fh:
            fh.write((lines[0] if len(lines) == 1 else "[" + ",\n".join(lines) + "]") + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
