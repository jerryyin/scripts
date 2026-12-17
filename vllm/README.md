# vLLM

Work that depends on vLLM itself (its image, its runtime, the kernel packages it calls). Serving vLLM as a reference
engine (recipes, configurations, the server job) is `serving/`'s; generic timing and traces are `profiling/`'s.

| Path | Contents |
| --- | --- |
| `amd-kernels/amd_kernels_bench.py` | Time vLLM's ROCm DeepSeek V4.1 kernels alone on one GPU, from the `amd_kernels` package the vLLM image ships without its benchmark scripts: `sparse-mla` (`amd_kernels.attention.sparse_mla_decode` at R requests x Q decode rows, 64 heads x 512, per-tensor E4M3 q and KV, a 128-row sliding window and 512 compressed rows spread over each row's history at a compression ratio; the shape of TokenSpeed's `dep8_decode` suite; `--ratio 0` an SWA-only layer with no compressed list, `--live-rows L` / `--launched-rows N` the served live rows and the rows a padded decode graph launches, rows past L with empty lists; the JSON's `case` names the shape `r<ratio>-l<live>-q<launched>`) and `indexer --mode dense\|source\|consumer\|walk\|consumer-scores` (`indexer_mxfp4_h32_d128_top512`'s `indexer_topk` / with candidates / `indexer_candidate_topk` / the block-maxima walk `indexer_block_scores` alone / the consumer's candidate scorer alone, on the package's `random_inputs`, `--entries` for every request or `--entries-list` one a request, `--page-entries` 64 or 128, `--max-ctx` the launch bound) `sparse-mla-prefill` (aiter's `sparse_mla_fwd`, the Gluon `_sparse_mla_fp8` kernel, as vLLM's prefill calls it through `_plain_fp8_sparse_mla`: per-tensor E4M3 q and both caches in one `--pool-gib` allocation, 64-bit addressing as served, `--requests PREFIX:TOKENS,...` one served prefill step, each query's window and `--topk` compressed rows spread over its visible history or, `--selection shared`, its chunk's first query's; `--q-dtype bf16` a diagnostic; `case` `p<ratio>-t<tokens>-n<requests>`, `mla_prefill_layout`) and `prefill-indexer` (vLLM's dense prefill indexer for one request's chunk, `rocm_paged_mxfp4_indexer.py` `_dense_prefill`: aiter's Gluon `paged_mxfp4_mqa_logits` over `--chunk` rows at `--start` (varlen, row bounds `(S + r + 1) // ratio`, FP32 logits, cut into launches of the `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` budget, `--logits-mb`, 512 as served) and the per-row top-k vLLM's `_topk` picks, aiter's `top_k_per_row_decode`; `--part logits,topk,both` times each apart, `--source` adds the block maxima and the candidate top-2,048; comma lists of `--start` / `--part` run in one process, `--out` a JSON list; with `--cache-dir` aiter's JIT dir and FlyDSL runtime cache go below it, and a runtime prepared without `prepare_runtime.py`'s include shim gets one there on `CPATH`, `aiter_private_dirs`; `--part topk` times the select alone over logits one untimed launch scored to the full width). Graph replay with an untimed L2 flush before each, CUDA/HIP events, through `profiling/dist_timing.py`; JSON with `kernel` (the `amd_kernels` entry timed, the indexer's with its mode), `subcommand`, the arguments, p50 (the sample at rank n // 2), min, max, every sample (us), the shape (`mla_layout` / `indexer_layout`) and the runtime. `--cache-dir DIR` puts `HOME`, `XDG_CACHE_HOME`, `FLYDSL_AUTOTUNE_CACHE_DIR` and `TRITON_CACHE_DIR` below DIR. Runs with the image runtime's Python (`serving/prepare_runtime.py --kind image --engine vllm`, then `source runtime.env`, `$RT_PYTHON`) on a leased GPU; also the program under `profiling/prof.sh trace` / `att`. `wo-a --rows M[,M...] [--part SEQ[,SEQ...]] [--timing graph,eager] [--check]`: DeepSeek V4.1's grouped wo_a (8 groups x K 4,096 -> N 1,024, the checkpoint's E4M3 weight with 32 x 32 E8M0 scales in AITER's (16, 16) preshuffle) as vLLM's ROCm `_o_proj` runs it: `served` is the amd_kernels grouped MXFP8 GEMM with its MXFP8 epilogue (`grouped-mxfp8`) up to 1,024 rows and AITER's `batched_gemm_a8w8_mxscale_bpreshuffle` (`aiter-bmm`) plus wo_b's `mxfp8_e4m3_quantize` (`out-quant`) above; atoms join with `+` (`input-quant`: the quantize of a BF16 input vLLM fuses upstream); `--check` gives each output's error against FP32 references on the quantized codes and on the BF16 input; the JSON's layout has `wo_a_layout` (FLOPs, BF16 and FP8 bytes, bounds at decode_floor.py's MI355X peaks). Test: `test_amd_kernels_bench.py` (CPU: parsing, `--help` without torch, the shape arithmetic) |
| `eplb/expert_plan.py` | Read a vLLM DeepSeek V4.1 expert placement plan (EPLB), the `.npz` with `phys2log` [layers, slots] vLLM's image ships (e.g. `vllm/models/deepseek_v41/amd/configs/expert_plan_S49.npz`): `replicas PLAN.npz [--json OUT]` prints the plan's layers, experts and slots and, per distinct histogram (most layers first), how many layers have it as `{replicas: experts}`; `read_plan` and `replica_histograms` are importable for other jobs on the format. numpy only, no GPU, no vLLM. Test: `test_expert_plan.py` |

Example (DEP8 C=1024 decode: 83 requests x 6 rows, context 196,608; the indexer's dense layer at ratio 2 of a
1,048,576-token model length):

```bash
source "$RT/runtime.env"
"$RT_PYTHON" vllm/amd-kernels/amd_kernels_bench.py sparse-mla --requests 83 --rows-per-request 6 --context 196608 \
  --ratio 2 --cache-dir "$W/home-vllm" --out "$W/sparse-mla-b83.json"
"$RT_PYTHON" vllm/amd-kernels/amd_kernels_bench.py indexer --mode dense --entries 98304 --max-ctx 524288 \
  --cache-dir "$W/home-vllm" --out "$W/indexer-dense.json"
```

Tests: `cd vllm/amd-kernels && python3 -m pytest -q test_amd_kernels_bench.py` (no GPU).

Replicas per expert of vLLM's shipped plan (copied out of the image the plan belongs to):

```bash
python3 vllm/eplb/expert_plan.py replicas expert_plan_S49.npz --json replicas.json
```

Tests: `cd vllm/eplb && python3 -m pytest -q test_expert_plan.py` (no GPU).
