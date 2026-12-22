# shellcheck shell=bash
# ATOM `atom.entrypoints.openai_server` for DeepSeek V4.1 Flash with DSpark (five drafts), InferenceX's recipe.
# Sourced by the layout scripts beside it; never run directly.
# A port of lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/atom-dspark5-common.sh at
# e152d753a10439aa59da424e11bc0bcfea554f2e (jerryyin <zhuoryin@amd.com>, c68e37c61510 "InferenceX's ATOM DSpark recipe
# at TP2 and TP4", 602b3b269cd7 "one shared part of the reference-engine recipes"); its TP2 and TP4 layouts are not
# ported (recipe_c1 is theirs).
#
# Source of every flag and variable below (verbatim, YAML key -> --key): InferenceX
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/atom/mi355x-fp4-mtp/agentic.yaml at
# InferenceX commit d490919c996b5169a3e9345ae3c64e32ccfba357 (amd-master.yaml entry
# dsv41flash-fp4-mi355x-atom-agentic-dspark, image rocm/atom-dev:nightly_202611101510 =
# rocm/atom-dev@sha256:160a4ec49379e7f1980a4e783254366b1d5c643b012abca57a21c0bcbbfe83a7). Its `base` block
# (lines 1-52) is the same at 2948ce28a40aaf9fd9207ad9e370989c19fd2d48 but for the frontend's image
# (rocm/atom-dev:nightly_202612050750@sha256:926389878ea2f309ad10158597e9ae7d3a394a426f80724247a4e4b1d687d8b0), which
# atom-dspark5-dep8.sh serves.
# recipe_base_argv is its `base.roles.agg.args`, recipe_env its `base.roles.agg.env`; each layout script's
# recipe_conc_overrides is its `override_tp<N>_c<C>` block. The tensor-parallel size is the role's GPU count
# (infx/srt_slurm/single_node.py "ATOM TP"). ATOM's HTTP port is --server-port (--port is its engine port).
#
# Environment: ../reference-recipe-common.sh (MODEL_PATH, SERVER_HOST, SERVER_PORT, GPU_IDS, RECIPE_CONC,
# --print-argv), and
#   ATOM_ENV_FILE      the image runtime's runtime.env (prepare_runtime.py --kind image); sourced first
#   ATOM_PYTHON        the engine's Python (default: $RT_PYTHON from ATOM_ENV_FILE)
#   RECIPE_CONC        a concurrency without an override block runs the base
#   RECIPE_SYNTHETIC_ACCEPTANCE off (default) | AL -> --spec-decode-acceptance-length AL, InferenceX's forced
#                      acceptance for an ATOM role (infx/srt_slurm/synthetic_acceptance.py)

# shellcheck source=../reference-recipe-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../reference-recipe-common.sh"
RECIPE_MODEL_NAME="DeepSeek V4.1 Flash"
RECIPE_ENGINE=ATOM
RECIPE_PORT_FLAG=--server-port

recipe_base_argv() {
  RECIPE_ARGV=(
    -m atom.entrypoints.openai_server
    --model "${MODEL_PATH}"
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --trust-remote-code
    --kv_cache_dtype fp8
    --index-cache-dtype fp4
    --gpu-memory-utilization 0.9
    --max-num-batched-tokens 16384
    --attn-prefill-chunk-size 16384
    --enable_prefix_caching
    --block-size 16
    --state-checkpoint-interval-tokens 8192
    --level 3
    --cudagraph-mode FULL
    --cudagraph-capture-sizes '[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,48,64,128]'
    --method dspark
    --num-speculative-tokens 5
    --tool-call-parser dsml_v41
    --timeout-keep-alive 900
  )
  RECIPE_ENV=(
    OMP_NUM_THREADS=4
    ATOM_NUMA_BIND=0
    ATOM_DISABLE_MMAP=true
    AITER_LOG_LEVEL=WARNING
  )
}

# override_tp<N>_c1 (both layouts): DSpark's block-drafter warmup needs two sequences.
recipe_c1() {
  recipe_set --max-num-seqs 2
  recipe_set --cudagraph-capture-sizes '[1,2]'
  RECIPE_ENV+=(ATOM_ENABLE_PREFILL_DELAYER=1 ATOM_PREFILL_DECODE_INTERVAL=1000000)
}

recipe_synthetic_acceptance() {
  local al=${RECIPE_SYNTHETIC_ACCEPTANCE:-off}
  [[ $al == off ]] && return
  recipe_check_acceptance "$al"
  recipe_set --spec-decode-acceptance-length "$al"
}
