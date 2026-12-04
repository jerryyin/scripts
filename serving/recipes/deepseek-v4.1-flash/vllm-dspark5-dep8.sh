#!/usr/bin/env bash
set -euo pipefail
# vLLM DEP8 on eight GPUs: TP1 x DP8 attention with expert parallelism over the eight ranks (AITER MegaMoE over a
# MoRI all-to-all, static expert placement), one `vllm serve` behind vllm-router; InferenceX's override_dep8_c256,
# override_dep8_c512 and override_dep8_c1024 blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml at InferenceX
# f848810587f66ca6c768aecfdfcff405bc1816f4 (#5195, the head of the sweep that published 448801 C=256, 448802 C=512
# and 448799 C=1024, actions run 45218564620; 47e883bb99d2aadd3be6239a3bfa4502adf71612 holds the same server and
# router settings, lines 387-520); amd-master.yaml entry dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8
# {gpus-per-worker 8, tp 8, ep 8, dp-attn true, kv-offloading none, conc-list [256, 512, 1024], router vllm-router
# 0.1.14}, image vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 (tag only in InferenceX; resolved 2026-12-03 to
# @sha256:656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961: vLLM main 647a76866 plus the
# dsv41f-amd-kernels branch 8a136163b6, amd-kernels 528ec21d5f, Python 3.14).
# **This layout needs that image's runtime**: night 1's nightly-9c1d45c2 image has no --prefill-schedule-policy,
# --prefill-max-wait-ms or KernelConfig amd_kernels (extra fields forbidden), no expert_plan_S49.npz and no
# /opt/dsv41f/lib/listen_backlog_shim.so, so its vLLM refuses this argv at start.
# Environment and --print-argv: vllm-dspark5-common.sh and ../reference-recipe-common.sh, and
#   VLLM_ROUTER_PATH   directory holding vllm-router 0.1.14 installed with `pip install --target` (an abi3 wheel,
#                      cp38-abi3: one install serves Python 3.12 and 3.14; InferenceX's setup_script vllm-router.sh
#                      pip-installs vllm-router==0.1.14 into the image's python3); put first on the router's
#                      PYTHONPATH, the router runs as `<engine python> -m vllm_router.launch_router`
#   RECIPE_ROUTER_METRICS_PORT  the router's Prometheus port (default SERVER_PORT + 2; InferenceX: 18000)
# Line numbers below are agentic.yaml's at f848810587f6 (override_dep8_c256 367-409, _c512 411-453, _c1024
# 455-497; base 1-71). Server (roles.agg.args, each block):
#   tensor-parallel-size 1 (384), data-parallel-size 8 (385), enable-expert-parallel true (386), all2all-backend
#   mori (387), moe-backend aiter_mega_moe (388; replaces base's aiter, 33), engram-config
#   {"cpu_offload":false,"embedding_across_dp":true} (389), max-num-seqs 128 (390, 434) / 160 at C=1024 (478),
#   max-num-batched-tokens 32768 (391), prefill-schedule-interval 96 (392), prefill-schedule-policy delayer (393),
#   prefill-max-wait-ms 5000 (394), long-prefill-token-threshold 8192 (395), max-cudagraph-capture-size 1024 (396),
#   kv-cache-dtype fp8_e4m3 (398), kernel-config {"amd_kernels":{"enabled":true,"expert_perm":"expert_plan_S49.npz"}}
#   (400; replaces base's {"amd_kernels":{"enabled":false}}, 54, which the toolkit's base argv, InferenceX
#   d490919c's, does not carry: here it is appended, argv order aside the same flags), monokernel null (402: base's
#   --monokernel, 51, dropped); every other base arg (25-55) and the speculative config unchanged.
# Engine env (roles.agg.env): base's nine (57-68) plus MORI_SHMEM_HEAP_SIZE 64G (404), VLLM_RPC_TIMEOUT 600000 (405),
#   VLLM_RANDOMIZE_DP_DUMMY_INPUTS 1 (406).
# Frontend (frontend, 368-379): vllm-router, policy consistent_hash, prometheus-host 127.0.0.1, prometheus-port
#   (18000), request-timeout-secs 14400, disable-retries; env LD_PRELOAD /opt/dsv41f/lib/listen_backlog_shim.so
#   (the image's; @RT_ROOTFS@ resolves it in an unpacked runtime) and LISTEN_BACKLOG_MIN 4096 ("vllm-router 0.1.14
#   listens with a backlog of 128, which resets connections in the AgentX warm-up burst"). The srt-slurm-managed
#   router arguments (utils/srt-slurm 9736dd51a3c4facd93a1c2db169b640a4507823f, src/srtctl/frontends/vllm_router.py
#   get_managed_frontend_args) are --intra-node-data-parallel-size 8 (one `vllm serve` of DP8 on one node behind one
#   URL) and --worker-startup-timeout-secs 3600 (health_check 360 attempts x 10 s, 18-20); --worker-urls, --host and
#   --port are recipe_frontend_endpoints'. setup_script vllm-router.sh (f848810587f6) raises the worker's
#   RLIMIT_MEMLOCK to its hard limit (RECIPE_RAISE_MEMLOCK=1). On one node srt-slurm adds no data-parallel flag
#   beyond the recipe's (src/srtctl/backends/vllm.py: --host/--port only).
source "$(dirname "${BASH_SOURCE[0]}")/vllm-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1 seqs
  case $conc in
    256|512) seqs=128 ;;
    1024) seqs=160 ;;
    *) echo "RECIPE_CONC=$conc: the DEP8 recipe has override_dep8_c256, override_dep8_c512, override_dep8_c1024" >&2; exit 2 ;;
  esac
  recipe_set --tensor-parallel-size 1
  recipe_set --data-parallel-size 8
  recipe_flag --enable-expert-parallel
  recipe_set --all2all-backend mori
  recipe_set --moe-backend aiter_mega_moe
  recipe_set --engram-config '{"cpu_offload":false,"embedding_across_dp":true}'
  recipe_set --max-num-seqs "$seqs"
  recipe_set --max-num-batched-tokens 32768
  recipe_set --prefill-schedule-interval 96
  recipe_set --prefill-schedule-policy delayer
  recipe_set --prefill-max-wait-ms 5000
  recipe_set --long-prefill-token-threshold 8192
  recipe_set --max-cudagraph-capture-size 1024
  recipe_set --kv-cache-dtype fp8_e4m3
  recipe_set --kernel-config '{"amd_kernels":{"enabled":true,"expert_perm":"expert_plan_S49.npz"}}'
  recipe_drop --monokernel    # "Mono decode is off for the data-parallel layout." (monokernel: null)
  recipe_env_set MORI_SHMEM_HEAP_SIZE=64G
  recipe_env_set VLLM_RPC_TIMEOUT=600000
  recipe_env_set VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1
  RECIPE_DATA_PARALLEL_SIZE=8
  # frontend: vllm-router, policy consistent_hash (setup_script vllm-router.sh raises RLIMIT_MEMLOCK for the worker).
  RECIPE_FRONTEND=(vllm_router.launch_router --policy consistent_hash --prometheus-host 127.0.0.1
    --prometheus-port "${RECIPE_ROUTER_METRICS_PORT:-$((SERVER_PORT + 2))}" --request-timeout-secs 14400
    --disable-retries --intra-node-data-parallel-size 8 --worker-startup-timeout-secs 3600)
  RECIPE_FRONTEND_PYTHONPATH=${VLLM_ROUTER_PATH:-}
  RECIPE_FRONTEND_ENV=(LD_PRELOAD=@RT_ROOTFS@/opt/dsv41f/lib/listen_backlog_shim.so LISTEN_BACKLOG_MIN=4096)
  RECIPE_RAISE_MEMLOCK=1
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
