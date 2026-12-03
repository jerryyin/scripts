#!/usr/bin/env bash
set -euo pipefail
# vLLM with attention data parallelism over two GPUs (TP1 x DP2; the MoE layers run tensor-parallel over the two
# DP ranks, as vLLM does without --enable-expert-parallel) behind vllm-router, InferenceX's override_dp2_c128,
# override_dp2_umbp_c256 and override_dp2_umbp_c384 blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml
# (InferenceX d490919c996b5169a3e9345ae3c64e32ccfba357, the same file at df54b9520c64d8b5bd5bcd5a4e38168a4e8917b5;
# amd-master.yaml entry dsv41flash-fp4-mi355x-vllm-agentic-dspark-umbp, image
# vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32;
# InferenceX's published points 448416 (C=128), 448419 (C=256) and 448422 (C=384)).
# Environment and --print-argv: vllm-dspark5-common.sh and ../reference-recipe-common.sh, and
#   VLLM_ROUTER_PATH   directory holding vllm-router 0.1.14 installed with `pip install --target` (InferenceX's
#                      setup_script vllm-router.sh installs vllm-router==${ROUTER_VERSION}); put first on the
#                      router's PYTHONPATH, the router runs as `<engine python> -m vllm_router.launch_router`
#   RECIPE_UMBP_DIR    directory of the UMBP server's socket and log (C=256, 384; default
#                      ${TMPDIR:-/tmp}/umbp-${SERVER_PORT}; InferenceX: /umbp-host/umbp, a host /dev/shm mount;
#                      an AF_UNIX path, so keep it short)
#   RECIPE_UMBP_DRAM_BYTES  the UMBP DRAM pool (C=256, 384; default 449000000000, InferenceX's UMBP_DRAM_CAPACITY,
#                      "449 GB in bytes", faulted in at start on 4 KiB pages)
#   RECIPE_ROUTER_METRICS_PORT  the router's Prometheus port (default SERVER_PORT + 2; InferenceX: 18000)
# The router's srt-slurm-managed arguments are --intra-node-data-parallel-size 2 (one vllm serve of DP2 behind
# one URL, srt-slurm vllm_router.py get_managed_frontend_args) and --worker-startup-timeout-secs 3600 (the
# recipe's health_check: 360 attempts x 10 s); --worker-urls, --host and --port are recipe_frontend_endpoints'.
source "$(dirname "${BASH_SOURCE[0]}")/vllm-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1 dir sock
  case $conc in
    128|256|384) ;;
    *) echo "RECIPE_CONC=$conc: the DP2 recipe has override_dp2_c128, override_dp2_umbp_c256, override_dp2_umbp_c384" >&2; exit 2 ;;
  esac
  recipe_set --tensor-parallel-size 1
  recipe_set --data-parallel-size 2
  recipe_set --engram-config '{"cpu_offload":true}'
  recipe_set --max-cudagraph-capture-size 1024
  recipe_set --max-num-batched-tokens 16384
  recipe_drop --monokernel    # "The DP2 points were tuned without mono decode." (monokernel: null)
  recipe_set --prefill-schedule-interval 11
  recipe_set --kv-cache-dtype fp8_e4m3
  RECIPE_DATA_PARALLEL_SIZE=2
  if [[ $conc != 128 ]]; then
    dir=${RECIPE_UMBP_DIR:-${TMPDIR:-/tmp}/umbp-${SERVER_PORT}}
    sock="unix://${dir}/standalone.grpc.sock"
    recipe_set --kv-transfer-config "{\"kv_connector\":\"UMBPStoreConnector\",\"kv_role\":\"kv_both\",\"kv_load_failure_policy\":\"recompute\",\"kv_connector_extra_config\":{\"mode\":\"standalone\",\"endpoint\":\"${sock}\"}}"
    # services: umbp-server (start: before_workers); the binary ships inside the MoRI package of the image.
    RECIPE_SERVICE=(bash -c 'P=$("$0" -c "import mori, os; print(os.path.dirname(mori.__file__))") && LD_LIBRARY_PATH=$P:$LD_LIBRARY_PATH exec $P/umbp_standalone_server "$1"' '@ENGINE_PYTHON@' "$sock")
    RECIPE_SERVICE_ENV=(
      UMBP_STANDALONE_ADDRESS="$sock"
      UMBP_DRAM_CAPACITY="${RECIPE_UMBP_DRAM_BYTES:-449000000000}"
      UMBP_DRAM_USE_HUGEPAGES=0
      UMBP_SSD_ENABLED=0
      MORI_UMBP_LOG_LEVEL=INFO
    )
    RECIPE_SERVICE_READY='\[StandaloneServer\] listening'
    RECIPE_SERVICE_TIMEOUT=1800
    RECIPE_SERVICE_PREAMBLE=$dir
    RECIPE_SERVICE_LOG=$dir/umbp-server.log
  fi
  # frontend: vllm-router, policy consistent_hash (setup_script vllm-router.sh raises RLIMIT_MEMLOCK for the worker).
  RECIPE_FRONTEND=(vllm_router.launch_router --policy consistent_hash --prometheus-host 127.0.0.1
    --prometheus-port "${RECIPE_ROUTER_METRICS_PORT:-$((SERVER_PORT + 2))}" --request-timeout-secs 14400
    --disable-retries --intra-node-data-parallel-size 2 --worker-startup-timeout-secs 3600)
  RECIPE_FRONTEND_PYTHONPATH=${VLLM_ROUTER_PATH:-}
  RECIPE_RAISE_MEMLOCK=1
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
