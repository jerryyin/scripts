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
#   ATOM_ENGINE_WRAP   off (default) | a command prefix before the engine's Python (../reference-recipe-common.sh
#                      <ENGINE>_ENGINE_WRAP), e.g. "<toolkit>/profiling/prof.sh trace" with PROF_TRACE_OUT and
#                      PROF_TRACE_EXTRA for a traced start; absent from --print-argv and the record. It wraps
#                      `python3 -m atom.entrypoints.openai_server ...` only, never atomesh (RECIPE_FRONTEND) or the
#                      Mooncake master and owners (recipe_service_add). What rocprofv3 then reaches (ATOM 55f811b4): it
#                      injects its tool by environment (LD_PRELOAD, ROCP_TOOL_LIBRARIES), which every child inherits,
#                      and the engine's processes are all children of that Python: the API server and CoreManager
#                      (atom/entrypoints/openai/api_server.py main, model_engine/engine_core_mgr.py CoreManager), one
#                      EngineCore-DP<r> process a DP rank (launch_engine_core, multiprocessing spawn: the scheduler),
#                      each of which spawns its ModelRunner0/1 worker (model_engine/async_proc.py AsyncIOProcManager,
#                      tp_world_size 1 under --enable-dp-attention: the process on the GPU, whose kernels the trace
#                      holds), and the --api-server-count 4 front-end workers ATOM-APIServer-<i>
#                      (_start_frontend_workers, spawned with LD_PRELOAD=<jemalloc>:<the inherited LD_PRELOAD>, so the
#                      tool's library stays loaded in them). The front-end workers tokenize and stream on the CPU and
#                      dispatch no kernel; a kernel trace records dispatches only, so they add no row to it and are
#                      not excluded (their cost is the tool library's load at their start); no wrap can drop them
#                      without changing ATOM (they inherit the engine process's environment)
#   RECIPE_THROUGHPUT_LOG_STEPS off (default, as InferenceX serves: ATOM's engine-status line every
#                      --throughput-log-interval 10 s per DP engine) | N -> --throughput-log-interval-steps N: the line
#                      "Engine RRR: step S: Avg prompt throughput: P tokens/s, Avg generation throughput: G tokens/s,
#                      Running: R reqs, Waiting: W reqs, GPU KV cache usage: K%, Prefix cache hit rate: H%" every N
#                      forwards of each DP engine (atom/model_engine/engine_stats.py maybe_log_throughput; S the
#                      cumulative forward count, dummies included, equal across DP ranks while they run in lockstep;
#                      P and G the window's scheduled prompt and committed tokens over its busy wall time). At N=1 one
#                      line per forward: the forward's kind (P > 0: it carried prompt tokens) and, with
#                      RECIPE_LOG_MORE=on, its loop time from consecutive lines. Cost: the per-pass check and counters
#                      run with the default too; a closed window adds len(running)/len(waiting), the KV-use and hit-rate
#                      reads (O(1)) and one log record (format and write to the server log), every N forwards; no
#                      device work, no synchronization. Read by tokenspeed/serving/batch_log.py atom-steps
#   RECIPE_DEVICE_TIMER off (default, as InferenceX serves) | on -> ATOM_ENABLE_METRICS_DEVICE_TIMER=1: the
#                      atom:gpu_forward_seconds histogram (labels dp_rank, pp_rank, tp_rank, engine_role) of each real
#                      target forward's device time, two reused timing events recorded around run_model
#                      (atom/metrics/gpu.py GPUForwardMetrics.measure), polled without blocking (event query, FIFO,
#                      at most 256 pending) at the next forward and by a 1 s poll RPC, then one histogram observation
#                      (prometheus multiprocess file); no synchronization; dummy forwards are not timed. Read from the
#                      AgentX client's server_metrics_export.json by batch_log.py step-makeup --engine atom
#   RECIPE_LOG_MORE    off (default, as InferenceX serves: "[atom HH:MM:SS] message", whole seconds) | on ->
#                      ATOM_LOG_MORE=1: every atom log record is "[atom LEVEL] YYYY-MM-DD HH:MM:SS.<ms> - <process
#                      name>:<pid> - <file>:<line> - <function>" and the message on the next line (atom/utils/__init__.py
#                      getLogger; <ms> is an integer of milliseconds, not zero-padded), which gives the engine-status
#                      lines their millisecond times; formatting only
# The three are recorded as the variant's log_detail, joined with "+" (e.g. throughput_log_steps=1+device_timer+log_more).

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

# The opt-in per-step records (header): off by default, so the published argv and environment are unchanged.
recipe_log_detail() {
  local n=${RECIPE_THROUGHPUT_LOG_STEPS:-off} timer=${RECIPE_DEVICE_TIMER:-off} more=${RECIPE_LOG_MORE:-off} parts=()
  if [[ $n != off ]]; then
    recipe_check_count RECIPE_THROUGHPUT_LOG_STEPS "$n"
    recipe_set --throughput-log-interval-steps "$n"
    parts+=("throughput_log_steps=$n")
  fi
  case $timer in
    off) ;;
    on) recipe_env_set ATOM_ENABLE_METRICS_DEVICE_TIMER=1; parts+=(device_timer) ;;
    *) echo "RECIPE_DEVICE_TIMER must be off or on: $timer" >&2; exit 2 ;;
  esac
  case $more in
    off) ;;
    on) recipe_env_set ATOM_LOG_MORE=1; parts+=(log_more) ;;
    *) echo "RECIPE_LOG_MORE must be off or on: $more" >&2; exit 2 ;;
  esac
  ((${#parts[@]})) || return 0
  RECIPE_LOG_DETAIL_RESOLVED=$(IFS=+; echo "${parts[*]}")
}
