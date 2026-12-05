# vLLM

Work that depends on vLLM itself (its image, its runtime, the kernel packages it calls). Serving vLLM as a reference
engine (recipes, configurations, the server job) is `serving/`'s; generic timing and traces are `profiling/`'s.

| Path | Contents |
| --- | --- |
| `amd-kernels/amd_kernels_bench.py` | Time vLLM's ROCm DeepSeek V4.1 kernels alone on one GPU, from the `amd_kernels` package the vLLM image ships without its benchmark scripts: `sparse-mla` (`amd_kernels.attention.sparse_mla_decode` at R requests x Q decode rows, 64 heads x 512, per-tensor E4M3 q and KV, a 128-row sliding window and 512 compressed rows spread over each row's history at a compression ratio; the shape of TokenSpeed's `dep8_decode` suite) and `indexer --mode dense\|source\|consumer` (`indexer_mxfp4_h32_d128_top512`'s `indexer_topk` / with candidates / `indexer_candidate_topk` on the package's `random_inputs`, `--entries` per request, `--max-ctx` the launch bound). Graph replay with an untimed L2 flush before each, CUDA/HIP events, through `profiling/dist_timing.py`; JSON with p50 (the sample at rank n // 2), min, max, every sample (us), the shape (`mla_layout` / `indexer_layout`) and the runtime. `--cache-dir DIR` puts `HOME`, `XDG_CACHE_HOME`, `FLYDSL_AUTOTUNE_CACHE_DIR` and `TRITON_CACHE_DIR` below DIR. Runs with the image runtime's Python (`serving/prepare_runtime.py --kind image --engine vllm`, then `source runtime.env`, `$RT_PYTHON`) on a leased GPU; also the program under `profiling/prof.sh trace` / `att`. Test: `test_amd_kernels_bench.py` (CPU: parsing, `--help` without torch, the shape arithmetic) |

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
