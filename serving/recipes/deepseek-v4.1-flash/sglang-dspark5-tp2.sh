#!/usr/bin/env bash
set -euo pipefail
# SGLang TP2 on two GPUs, InferenceX's override_tp2_c<C> blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/sglang/mi355x-fp4-mtp/agentic.yaml
# (InferenceX d490919c996b5169a3e9345ae3c64e32ccfba357). Environment and --print-argv: sglang-dspark5-common.sh.
# Ported from lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/sglang-dspark5-tp2.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16; added: the override_tp2_c64 block (TP2 without DP attention,
# no monokernel-backend); DP attention at C=32, 64 is sglang-dspark5-dp2tp2.sh.
source "$(dirname "${BASH_SOURCE[0]}")/sglang-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1
  recipe_set --tensor-parallel-size 2
  recipe_set --chunked-prefill-size 16384
  case $conc in
    1) recipe_set --mem-fraction-static 0.70; recipe_set --prefill-decode-interval 192; recipe_set --schedule-policy lpm
       recipe_set --swa-prefix-tails 128; recipe_set --max-running-requests 2 ;;
    2) recipe_set --mem-fraction-static 0.70; recipe_set --prefill-decode-interval 192; recipe_set --schedule-policy lpm
       recipe_set --swa-prefix-tails 128; recipe_set --max-running-requests 4 ;;
    4) recipe_set --mem-fraction-static 0.70; recipe_set --prefill-decode-interval 192; recipe_set --schedule-policy lpm
       recipe_set --swa-prefix-tails 256; recipe_set --max-running-requests 1 ;;
    8) recipe_set --mem-fraction-static 0.70; recipe_set --prefill-decode-interval 192; recipe_set --schedule-policy lpm
       recipe_set --swa-prefix-tails 512; recipe_set --max-running-requests 16 ;;
    16) recipe_set --mem-fraction-static 0.80; recipe_set --prefill-decode-interval 96
        recipe_set --swa-prefix-tails 1024; recipe_set --max-running-requests 4 ;;
    32) recipe_set --mem-fraction-static 0.80; recipe_set --prefill-decode-interval 8
        recipe_set --swa-prefix-tails 2048; recipe_set --max-running-requests 8; recipe_set --tokenizer-backend fastokens ;;
    64) recipe_set --mem-fraction-static 0.85; recipe_set --prefill-decode-interval 4; recipe_set --swa-prefix-tails 4096
        recipe_set --max-running-requests 128; recipe_set --cuda-graph-max-bs-decode 128
        return ;;  # override_tp2_c64 sets no monokernel-backend
    *) echo "RECIPE_CONC=$conc: the TP2 recipe has override_tp2_c1, c2, c4, c8, c16, c32, c64 (DP attention: sglang-dspark5-dp2tp2.sh)" >&2; exit 2 ;;
  esac
  recipe_set --monokernel-backend amd
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
