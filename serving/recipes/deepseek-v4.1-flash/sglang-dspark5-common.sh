# shellcheck shell=bash
# SGLang `sglang.launch_server` for DeepSeek V4.1 Flash with DSpark (block size 5), InferenceX's recipe.
# Sourced by sglang-dspark5-tp2.sh / sglang-dspark5-tp4.sh / sglang-dspark5-dp2tp2.sh; never run directly.
# A port of lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/sglang-dspark5-common.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16 with recipe_log_detail (below).
#
# Source of every flag and variable below (verbatim, YAML key -> --key): InferenceX
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/mi355x-fp4-mtp/agentic.yaml at
# InferenceX commit d490919c996b5169a3e9345ae3c64e32ccfba357 (amd-master.yaml entry
# dsv41flash-fp4-mi355x-sglang-agentic-dspark, image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111).
# recipe_base_argv is its `base.roles.agg.args`, recipe_env its `base.roles.agg.env`; each layout script's
# recipe_conc_overrides is its `override_tp<N>_c<C>` block.
#
# Environment: ../reference-recipe-common.sh (MODEL_PATH, SERVER_HOST, SERVER_PORT, GPU_IDS, RECIPE_CONC,
# --print-argv), and
#   SGLANG_ENV_FILE    the image runtime's runtime.env (prepare_runtime.py --kind image); sourced first,
#                      it sets RT_PYTHON and the image's environment
#   SGLANG_PYTHON      the engine's Python (default: $RT_PYTHON from SGLANG_ENV_FILE)
#   RECIPE_SYNTHETIC_ACCEPTANCE off (default) | AL -> InferenceX's forced acceptance for an SGLang role
#                      (inferencex-e2e/infx/srt_slurm/synthetic_acceptance.py, engine "sglang"):
#                      SGLANG_SIMULATE_ACC_LEN=AL SGLANG_SIMULATE_ACC_METHOD=match-expected
#                      SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
#   RECIPE_DECODE_LOG_INTERVAL off (default: SGLang's own 40, as InferenceX serves) | N -> --decode-log-interval N:
#                      a "Decode batch" line every N decode rounds per DP rank. 1 logs every round, the exact
#                      prefill / decode / idle split of tokenspeed/serving/e2e_decompose.py --engine sglang
#                      --decode-log-interval 1 (a breakdown run's setting, never a reported point's)
# The image is an SGLang source checkout: at the first start it builds the Rust extensions it does not
# ship (sglang-mm, rust_tree_core) with the image's cargo into $HOME/.cache/sglang
# (srt/rust_extensions/loader.py, SGLANG_RUST_BUILD_MODE auto; "never" fails on rust_tree_core). The toolkit's
# image runtime.env leaves HOME to the caller (the image's /root is RT_HOME; an older runtime.env made HOME the
# image's /root, so the build stayed in the runtime); CARGO_BUILD_JOBS (image: 4) bounds it. With
# RECIPE_STATE_DIR (../reference-recipe-common.sh) HOME, and so this cache, is below that directory, seeded from
# the runtime home's (RT_HOME's) built extensions, and the runtime is only read.

# shellcheck source=../reference-recipe-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../reference-recipe-common.sh"
RECIPE_MODEL_NAME="DeepSeek V4.1 Flash"
RECIPE_ENGINE=SGLANG
RECIPE_PORT_FLAG=--port

recipe_base_argv() {
  RECIPE_ARGV=(
    -m sglang.launch_server
    --model-path "${MODEL_PATH}"
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --trust-remote-code
    --tensor-parallel-size 2
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 5
    --enforce-shared-experts-fusion
    --fp8-gemm-backend aiter
    --cuda-graph-max-bs-decode 64
    --enable-decoder-swa-bounded-replay
    --cuda-graph-backend-prefill disabled
    --reasoning-parser auto
    --tool-call-parser auto
    --watchdog-timeout 3600
    --enable-metrics
  )
  RECIPE_ENV=(
    PYTHONNOUSERSITE=1
    PYTHONUNBUFFERED=1
    SGLANG_TIMEOUT_KEEP_ALIVE=900
    SGLANG_DEFAULT_THINKING=1
    SGLANG_DSV41_REASONING_EFFORT=high
    SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
    SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
    SGLANG_USE_AITER=1
    SGLANG_USE_ROCM700A=0
    TRITON_HIP_USE_ASYNC_COPY=0
    ROCM_QUICK_REDUCE_QUANTIZATION=INT8
    SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true
    SGLANG_OPT_HIP_FLYDSL_MXFP8=1
    SGLANG_HIP_FP4_INDEXER_ROWGROUP=1
    TORCH_BLAS_PREFER_HIPBLASLT=1
    HSA_NO_SCRATCH_RECLAIM=0
    GPU_MAX_HW_QUEUES=2
  )
}

recipe_synthetic_acceptance() {
  local al=${RECIPE_SYNTHETIC_ACCEPTANCE:-off}
  [[ $al == off ]] && return
  recipe_check_acceptance "$al"
  RECIPE_ENV+=(
    SGLANG_SIMULATE_ACC_LEN="$al"
    SGLANG_SIMULATE_ACC_METHOD=match-expected
    SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
  )
}

recipe_log_detail() {
  local n=${RECIPE_DECODE_LOG_INTERVAL:-off}
  [[ $n == off ]] && return
  recipe_check_count RECIPE_DECODE_LOG_INTERVAL "$n"
  recipe_set --decode-log-interval "$n"
  RECIPE_LOG_DETAIL_RESOLVED="decode_log_interval=$n"
}
