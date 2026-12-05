#!/usr/bin/env bash
set -euo pipefail
# Environment: MODEL_PATH SERVER_HOST SERVER_PORT, and TS_BIN GPU_IDS to start (GPU_IDS =
# the admitted physical GPU IDs, exported as HIP_VISIBLE_DEVICES; two of them). Variants and
# --print-argv: see tokenspeed-dspark5-common.sh.
source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"

# Layout DP2 attention + MoE TP2: attention DP2 / MoE TP2 (every expert, half its intermediate
# dimension per GPU) / token exchange = all-gather before the MoE and reduce-scatter after it
# (recipe_attention_dp), the InferenceX SGLang/ATOM enable-dp-attention two-GPU layout with TP MoE.
# Needs TokenSpeed 377b44e4bab7557d99521f8dc69c821a919019ed "feat(dsv41): admit attention DP over
# MoE TP when the MoE group spans every rank" or later; earlier commits refuse it in
# DeepseekV41Model.__init__ (models/deepseek_v41.py).
RECIPE_LAYOUT=dp2tp2
recipe_baseline_argv
recipe_attention_dp 2
recipe_set --moe-tp-size 2                        # MoE TP2 over both ranks: intermediate 2304 / 2 = 1152 a GPU
# --ep-size stays 1.
recipe_main "${BASH_SOURCE[0]}" "$@"
