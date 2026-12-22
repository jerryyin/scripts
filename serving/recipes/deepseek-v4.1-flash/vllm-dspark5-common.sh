# shellcheck shell=bash
# vLLM `vllm serve` for DeepSeek V4.1 Flash with DSpark (five drafts), InferenceX's recipe.
# Sourced by vllm-dspark5-tp2.sh / vllm-dspark5-tp4.sh / vllm-dspark5-dp2.sh; never run directly.
# A port of lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/vllm-dspark5-common.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16 with recipe_log_detail (below).
#
# Source of every flag and variable below (verbatim, YAML key -> --key): InferenceX
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml at
# InferenceX commit d490919c996b5169a3e9345ae3c64e32ccfba357 (amd-master.yaml entry
# dsv41flash-fp4-mi355x-vllm-agentic-dspark, image
# vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32).
# recipe_base_argv is its `base.roles.agg.args`, recipe_env its `base.roles.agg.env`; each layout script's
# recipe_conc_overrides is its `override_tp<N>_c<C>` block.
#
# Environment: ../reference-recipe-common.sh (MODEL_PATH, SERVER_HOST, SERVER_PORT, GPU_IDS, RECIPE_CONC,
# --print-argv), and
#   VLLM_ENV_FILE      the image runtime's runtime.env (prepare_runtime.py --kind image); sourced first,
#                      it sets RT_PYTHON and the image's environment
#   VLLM_PYTHON        the engine's Python (default: $RT_PYTHON from VLLM_ENV_FILE)
#   RECIPE_SYNTHETIC_ACCEPTANCE off (default) | AL -> InferenceX's forced acceptance for a vLLM role
#                      (inferencex-e2e/infx/srt_slurm/synthetic_acceptance.py, engine "vllm"): the
#                      speculative config's rejection_sample_method becomes "synthetic" and
#                      synthetic_acceptance_length AL is appended
#   RECIPE_LOG_STATS_INTERVAL off (default: vLLM's own 10 s, as InferenceX's MI355X recipe serves) | N ->
#                      VLLM_LOG_STATS_INTERVAL=N (seconds between the periodic stats lines that
#                      tokenspeed/serving/e2e_decompose.py --engine vllm summarizes; InferenceX's GB200/GB300/B300
#                      AgentX recipes set 1). It adds no per-step record: vLLM's prefill/decode time stays missing
#   RECIPE_ITERATION_DETAILS off (default, as InferenceX serves) | on -> --enable-logging-iteration-details
#                      (vLLM ObservabilityConfig.enable_logging_iteration_details): vLLM times every engine step with
#                      two GPU events on the output worker (vllm/v1/worker/iteration_timing.py; config/vllm.py
#                      gpu_iteration_timing: one API server, mp executor, device type cuda, which ROCm is) and ships
#                      the records to the frontend in SchedulerStats.iteration_records. Every layout here serves the
#                      Rust frontend (VLLM_USE_RUST_FRONTEND=1, vllm-rs), and whether it prints them depends on the
#                      image: the deepseek-v41-flash-8a13616 image's vllm-rs prints no Iteration line (its binary
#                      holds no such format; dsv41-mi355-c64-384's r9-c-trace-vllm served the flag and its server
#                      log holds none), so `on` adds the GPU timing and logs no step there; the nightly-124544149
#                      image's prints one "Engine 00N: Iteration(k): ..." line on stderr per DP engine step
#                      (src/engine-core-client/src/metrics.rs:132: requests, tokens, elapsed GPU ms, KV usage, no
#                      wall-clock time; r1-ref-up 2026-12-22, vllm-dspark5-dep8-ee51a202.sh at C=256: 493,168 lines,
#                      134,690,077 B in 1,150 s of serving). Kept, not refused (the traced-start jobs of
#                      dsv41-mi355-dep8-top3's emit-trace-jobs.sh set it); a per-step record with wall-clock times
#                      needs RECIPE_STEP_RECORD=on, which sets this flag too (the hook reads the IterationTimer vLLM
#                      makes only with it), so on the nightly-124544149 image it writes both kinds of line
#   RECIPE_STEP_RECORD off (default, as InferenceX serves) | on -> vLLM's per-step record printed by the engine's own
#                      processes: --enable-logging-iteration-details (the GPU-timed records above) plus
#                      VLLM_STEP_RECORD=1 and ../vllm-step-record first on the engine's PYTHONPATH (before a
#                      layout's own RECIPE_ENGINE_PYTHONPATH)
#                      (RECIPE_ENGINE_PYTHONPATH of ../reference-recipe-common.sh, the record's "engine_pythonpath";
#                      not the router's), whose sitecustomize.py prints, per DP engine, one `vllm-step` line per
#                      step (GPU start and end in Unix seconds from one anchor event per worker, vLLM's elapsed_ms,
#                      context and generation requests and tokens, dummy) and one `vllm-delayer` line per prefill
#                      delayer decision change or release (its reason), or on vLLM main (the nightly-124544149 image
#                      of vllm-dspark5-dep8-ee51a202.sh) one `vllm-hold` line per change of the cross-DP prefill
#                      hold's decision (DP rank 0); read by tokenspeed/serving/batch_log.py
#                      vllm-steps. The served vLLM must have vllm/v1/worker/iteration_timing.py (the
#                      deepseek-v41-flash-8a13616 image's vLLM main 647a76866 has it): the hook refuses the engine's
#                      start (ImportError) otherwise. Composes with RECIPE_LOG_STATS_INTERVAL: the variant's
#                      log_detail joins both with "+

# shellcheck source=../reference-recipe-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../reference-recipe-common.sh"
RECIPE_MODEL_NAME="DeepSeek V4.1 Flash"
RECIPE_ENGINE=VLLM
RECIPE_PORT_FLAG=--port

recipe_speculative_config() {
  local al=${RECIPE_SYNTHETIC_ACCEPTANCE:-off}
  if [[ $al == off ]]; then
    echo '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}'
    return
  fi
  recipe_check_acceptance "$al"
  echo "{\"method\": \"dspark\", \"num_speculative_tokens\": 5, \"draft_sample_method\": \"probabilistic\", \"rejection_sample_method\": \"synthetic\", \"enable_adaptive_verification\": false, \"synthetic_acceptance_length\": $al}"
}

recipe_base_argv() {
  RECIPE_ARGV=(
    -m vllm.entrypoints.cli.main serve "${MODEL_PATH}"
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --language-model-only
    --tokenizer-mode deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --reasoning-parser deepseek_v41
    --moe-backend aiter
    --gpu-memory-utilization 0.9
    --attention-config '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
    --block-size 128
    --speculative-config "$(recipe_speculative_config)"
    --max-model-len 1048576
    --monokernel
    --disable-uvicorn-access-log
  )
  RECIPE_ENV=(
    VLLM_ROCM_USE_AITER=1
    VLLM_ROCM_USE_AITER_MOE=1
    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
    AITER_TRITON_LOG_LEVEL=ERROR
    VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True
    VLLM_USE_BREAKABLE_CUDAGRAPH=1
    OMP_NUM_THREADS=1
    VLLM_USE_RUST_FRONTEND=1
    PYTHONUNBUFFERED=1
  )
}

# The speculative config carries the forced acceptance (recipe_speculative_config, in recipe_base_argv).
recipe_synthetic_acceptance() { :; }

recipe_log_detail() {
  local n=${RECIPE_LOG_STATS_INTERVAL:-off} it=${RECIPE_ITERATION_DETAILS:-off} sr=${RECIPE_STEP_RECORD:-off} parts=()
  if [[ $n != off ]]; then
    recipe_check_count RECIPE_LOG_STATS_INTERVAL "$n"
    recipe_env_set VLLM_LOG_STATS_INTERVAL="$n"
    parts+=("log_stats_interval=$n")
  fi
  case $it in
    off) ;;
    on) recipe_flag --enable-logging-iteration-details; parts+=(iteration_details) ;;
    *) echo "RECIPE_ITERATION_DETAILS must be off or on: $it" >&2; exit 2 ;;
  esac
  case $sr in
    off) ;;
    on)
      recipe_flag --enable-logging-iteration-details
      recipe_env_set VLLM_STEP_RECORD=1
      # first on the engine's path, before what the layout put there (vllm-dspark5-dep8-ee51a202.sh: the router)
      RECIPE_ENGINE_PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../vllm-step-record" && pwd)${RECIPE_ENGINE_PYTHONPATH:+:$RECIPE_ENGINE_PYTHONPATH}
      parts+=(step_record) ;;
    *) echo "RECIPE_STEP_RECORD must be off or on: $sr" >&2; exit 2 ;;
  esac
  ((${#parts[@]})) || return 0
  RECIPE_LOG_DETAIL_RESOLVED=$(IFS=+; echo "${parts[*]}")
}
