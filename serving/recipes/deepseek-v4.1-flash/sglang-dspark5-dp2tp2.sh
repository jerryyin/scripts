#!/usr/bin/env bash
set -euo pipefail
# SGLang TP2 with DP2 attention on two GPUs behind the SGLang Model Gateway (sglang-router), InferenceX's
# override_tp2_c32_dp and override_tp2_c64_dp blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/mi355x-fp4-mtp/agentic.yaml
# (InferenceX d490919c996b5169a3e9345ae3c64e32ccfba357, unchanged at 8f78c2b88e044fb16b52116aeb833295b76a0841;
# amd-master.yaml entry dsv41flash-fp4-mi355x-sglang-agentic-dspark, search space `tp: 2, dp-attn: true,
# conc-list: [32, 64]`, image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; InferenceX's published point
# 448180 is C=64). Environment and --print-argv: sglang-dspark5-common.sh and ../reference-recipe-common.sh, and
#   RECIPE_ROUTER_METRICS_PORT  the gateway's Prometheus port (default SERVER_PORT + 2; srt-slurm's
#                      SGLANG_ROUTER_METRICS_PORT 29000, which srt-slurm adds with --prometheus-host 0.0.0.0)
#   RECIPE_NCCL_PORT   the engine's --nccl-port (default SERVER_PORT + 3; srt-slurm allocates one per worker)
# The gateway is the image's sglang_router (`<engine python> -m sglang_router.launch_router`), started once the
# engine answers /health (srt-slurm sglang.py wait_for_workers_before_start). The benchmark side of these blocks
# (AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true, AGENTIC_WARMUP_GRACE_PERIOD=3600) is the client's.
source "$(dirname "${BASH_SOURCE[0]}")/sglang-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1
  recipe_set --tensor-parallel-size 2
  recipe_set --data-parallel-size 2
  recipe_flag --enable-dp-attention
  recipe_flag --enable-dp-lm-head
  recipe_flag --enable-prefill-delayer
  recipe_flag --enable-dp-attention-local-control-broadcast
  recipe_set --tokenizer-worker-num 2
  recipe_set --prefill-delayer-token-usage-low-watermark 0.7
  recipe_set --load-balance-method total_requests
  case $conc in
    32) recipe_set --mem-fraction-static 0.80; recipe_set --chunked-prefill-size 32768
        recipe_set --prefill-decode-interval 32; recipe_set --swa-prefix-tails 2048; recipe_set --max-running-requests 64 ;;
    64) recipe_set --mem-fraction-static 0.85; recipe_set --chunked-prefill-size 32768
        recipe_set --prefill-decode-interval 16; recipe_set --swa-prefix-tails 4096; recipe_set --max-running-requests 64 ;;
    *) echo "RECIPE_CONC=$conc: the DP2 attention recipe has override_tp2_c32_dp, override_tp2_c64_dp" >&2; exit 2 ;;
  esac
  recipe_env_set SGLANG_SHARED_EXPERT_TP1=1
  recipe_env_set SGLANG_DP_USE_GATHERV=1
  recipe_env_set SGLANG_DP_USE_REDUCE_SCATTER=1
  recipe_env_set SGLANG_AITER_CAPTURE_COPY_IN=1
  recipe_env_set GPU_MAX_HW_QUEUES=5
  recipe_env_set SGLANG_HIP_DSV41_INDEX_K_PAGE8=1
  recipe_set --nccl-port "${RECIPE_NCCL_PORT:-$((SERVER_PORT + 3))}"
  RECIPE_DATA_PARALLEL_SIZE=2
  # frontend: sglang-router (the recipe's args, then srt-slurm's managed --prometheus-port/--prometheus-host).
  RECIPE_FRONTEND=(sglang_router.launch_router --policy cache_aware --request-id-headers x-correlation-id
    --dp-aware --connect-timeout-secs 900 --request-timeout-secs 14400 --disable-health-check --disable-retries
    --prometheus-port "${RECIPE_ROUTER_METRICS_PORT:-$((SERVER_PORT + 2))}" --prometheus-host 127.0.0.1)
  RECIPE_FRONTEND_WAIT=1
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
