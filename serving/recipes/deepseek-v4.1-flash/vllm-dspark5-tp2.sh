#!/usr/bin/env bash
set -euo pipefail
# vLLM TP2 on two GPUs, InferenceX's override_tp2_c<C> blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml
# (InferenceX d490919c996b5169a3e9345ae3c64e32ccfba357). Environment and --print-argv: vllm-dspark5-common.sh.
# Ported from lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/vllm-dspark5-tp2.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16; unchanged but for this note.
source "$(dirname "${BASH_SOURCE[0]}")/vllm-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1
  recipe_set --tensor-parallel-size 2
  recipe_set --engram-config '{"cpu_offload":true}'
  case $conc in
    1|2|4) recipe_set --max-cudagraph-capture-size 8; recipe_set --max-num-batched-tokens 32768; recipe_set --max-num-seqs 1 ;;
    8) recipe_set --max-cudagraph-capture-size 16; recipe_set --max-num-batched-tokens 8192; recipe_set --max-num-seqs 2 ;;
    16) recipe_set --max-cudagraph-capture-size 1024; recipe_set --max-num-batched-tokens 8192; recipe_set --max-num-seqs 4 ;;
    32) recipe_set --max-cudagraph-capture-size 1024; recipe_set --max-num-batched-tokens 8192; recipe_set --max-num-seqs 8 ;;
    64) recipe_set --max-cudagraph-capture-size 1024; recipe_set --max-num-batched-tokens 16384 ;;
    *) echo "RECIPE_CONC=$conc: the TP2 recipe has override_tp2_c1, c2, c4, c8, c16, c32, c64" >&2; exit 2 ;;
  esac
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
