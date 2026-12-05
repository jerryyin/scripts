#!/usr/bin/env bash
set -euo pipefail
# Environment: MODEL_PATH SERVER_HOST SERVER_PORT, and TS_BIN GPU_IDS to start (GPU_IDS =
# the admitted physical GPU IDs, exported as HIP_VISIBLE_DEVICES; two of them). Variants and
# --print-argv: see tokenspeed-dspark5-common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"

# Layout TP2: the TP4 baseline (tokenspeed-dspark5-tp4ep1.sh) on two GPUs: attention TP2 /
# MoE TP2 / token exchange = sum across GPUs, with the two Engram tables in host memory.
RECIPE_LAYOUT=tp2
recipe_baseline_argv
recipe_set --attn-tp-size 2   # models/deepseek_v41.py DeepseekV41Model: 64 heads, 8 o_groups, 32 index heads divide by 2
recipe_set --dense-tp-size 2  # shared-expert intermediate 2304 / 2 = 1152, whole FP8 blocks of 32
recipe_set --moe-tp-size 2    # DeepseekV41Model.__init__: attention TP == MoE TP x EP (2 == 2 x 1)
recipe_engram_host_table      # on the GPU at TP2 they would leave no KV cache (common script)
recipe_main "${BASH_SOURCE[0]}" "$@"
