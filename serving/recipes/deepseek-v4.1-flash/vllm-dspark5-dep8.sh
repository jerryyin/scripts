#!/usr/bin/env bash
set -euo pipefail
# vLLM DEP8 on eight GPUs: TP1 x DP8 attention with expert parallelism over the eight ranks (AITER MegaMoE over a
# MoRI all-to-all, static expert placement), one `vllm serve` behind vllm-router; InferenceX's override_dep8_c256,
# override_dep8_c512 and override_dep8_c1024 blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml at InferenceX
# 47e883bb99d2aadd3be6239a3bfa4502adf71612, the producing commit of 448801 C=256, 448802 C=512 and 448799 C=1024
# (actions run 45218564620 attempt 2, 2026-12-03, PR #5195's head; its utils/srt-slurm gitlink pins
# 2d9079c678e059c41d9186bbb7b14a16c414b8bc). #5195's merge f848810587f66ca6c768aecfdfcff405bc1816f4 holds the same
# server and router settings (its agentic.yaml differs only by the binder's `workers: 1` and `gpus:` fields) but
# another setup_script vllm-router.sh (below) and srt-slurm 9736dd51a3c4facd93a1c2db169b640a4507823f.
# amd-master.yaml entry dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8 {tp 8, ep 8, dp-attn true, kv-offloading none,
# conc-list [256, 512, 1024], router vllm-router 0.1.14}, image vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 (tag
# only in InferenceX; resolved 2026-12-03 and again 2026-12-22 to
# @sha256:656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961, created 2026-11-23: vLLM main 647a76866
# plus the dsv41f-amd-kernels branch 8a136163b6, amd-kernels 528ec21d5f, Python 3.14).
# **This layout needs that image's runtime**: the nightly-9c1d45c2 image has no --prefill-schedule-policy,
# --prefill-max-wait-ms or KernelConfig amd_kernels (extra fields forbidden), no expert_plan_S49.npz and no
# /opt/dsv41f/lib/listen_backlog_shim.so, so its vLLM refuses this argv at start.
# Environment and --print-argv: vllm-dspark5-common.sh and ../reference-recipe-common.sh, and
#   VLLM_ROUTER_PATH   directory holding vllm-router 0.1.14 installed with `pip install --target` (an abi3 wheel,
#                      cp38-abi3: one install serves Python 3.12 and 3.14; InferenceX's setup_script vllm-router.sh
#                      pip-installs vllm-router==0.1.14 into the image's python3); put first on the router's
#                      PYTHONPATH, the router runs as `<engine python> -m vllm_router.launch_router` (the
#                      `vllm-router` console script's module)
#   RECIPE_ROUTER_METRICS_PORT  the router's Prometheus port (default SERVER_PORT + 2; InferenceX: 18000)
# Line numbers below are agentic.yaml's at 47e883bb99d2 (override_dep8_c256 387-430, _c512 432-475, _c1024
# 477-520; base 1-72). Server (roles.agg.args, each block):
#   tensor-parallel-size 1 (405), data-parallel-size 8 (406), enable-expert-parallel true (407), all2all-backend
#   mori (408), moe-backend aiter_mega_moe (409; replaces base's aiter, 34), engram-config
#   {"cpu_offload":false,"embedding_across_dp":true} (410), max-num-seqs 128 (411, 456) / 160 at C=1024 (501),
#   max-num-batched-tokens 32768 (412), prefill-schedule-interval 96 (413), prefill-schedule-policy delayer (414),
#   prefill-max-wait-ms 5000 (415), long-prefill-token-threshold 8192 (416), max-cudagraph-capture-size 1024 (417),
#   kv-cache-dtype fp8_e4m3 (419), kernel-config {"amd_kernels":{"enabled":true,"expert_perm":"expert_plan_S49.npz"}}
#   (421; replaces base's {"amd_kernels":{"enabled":false}}, 55, which the toolkit's base argv, InferenceX
#   d490919c's, does not carry: here it is appended, argv order aside the same flags), monokernel null (423: base's
#   --monokernel, 52, dropped); every other base arg (26-56) and the speculative config unchanged.
# Engine env (roles.agg.env): base's nine (58-69) plus MORI_SHMEM_HEAP_SIZE 64G (425), VLLM_RPC_TIMEOUT 600000 (426),
#   VLLM_RANDOMIZE_DP_DUMMY_INPUTS 1 (427); and VLLM_ENGINE_READY_TIMEOUT_S 3600, which InferenceX's
#   benchmarks/runtime_settings.sh exports in the launching job and srun passes to every step (srt-slurm
#   src/srtctl/core/slurm.py: srun's full-environment propagation; base comment, 17: "The engine may take the full
#   VLLM_ENGINE_READY_TIMEOUT_S to become ready"; the image's vLLM defaults it to 600 s, and a fresh DEP8 start's
#   whole load window here took 635 s). runtime_settings.sh's other exports reach no vLLM code of the image.
# Frontend (frontend, 388-399): vllm-router, policy consistent_hash, prometheus-host 127.0.0.1, prometheus-port
#   (18000), request-timeout-secs 14400, disable-retries; env LD_PRELOAD /opt/dsv41f/lib/listen_backlog_shim.so
#   (the image's; @RT_ROOTFS@ resolves it in an unpacked runtime) and LISTEN_BACKLOG_MIN 4096 ("vllm-router 0.1.14
#   listens with a backlog of 128, which resets connections in the AgentX warm-up burst"). The srt-slurm-managed
#   router arguments (srt-slurm 2d9079c678e0, src/srtctl/frontends/vllm_router.py) are
#   --intra-node-data-parallel-size 8 (one `vllm serve` of DP8 on one node behind one URL) and
#   --worker-startup-timeout-secs 3600 (health_check 360 attempts x 10 s, 18-20); --worker-urls, --host and --port
#   are recipe_frontend_endpoints'. setup_script vllm-router.sh (400) at 47e883bb99d2 only pip-installs the router:
#   it does not raise RLIMIT_MEMLOCK (f848810587f6's does), so this layout leaves RECIPE_RAISE_MEMLOCK at 0. On one
#   node srt-slurm adds --host 0.0.0.0, --port and --device-ids 0,1,2,3,4,5,6,7 (src/srtctl/backends/vllm.py; all
#   eight GPUs, as GPU_IDS gives them here) and no data-parallel flag beyond the recipe's.
# `emit_record_diff.py published` (serving/) renders this published job and compares it with an emitted one.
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
  recipe_env_set VLLM_ENGINE_READY_TIMEOUT_S=3600   # runtime_settings.sh's export, inherited by the published job
  RECIPE_DATA_PARALLEL_SIZE=8
  # frontend: vllm-router, policy consistent_hash (setup_script vllm-router.sh at 47e883bb99d2 leaves RLIMIT_MEMLOCK).
  RECIPE_FRONTEND=(vllm_router.launch_router --policy consistent_hash --prometheus-host 127.0.0.1
    --prometheus-port "${RECIPE_ROUTER_METRICS_PORT:-$((SERVER_PORT + 2))}" --request-timeout-secs 14400
    --disable-retries --intra-node-data-parallel-size 8 --worker-startup-timeout-secs 3600)
  RECIPE_FRONTEND_PYTHONPATH=${VLLM_ROUTER_PATH:-}
  RECIPE_FRONTEND_ENV=(LD_PRELOAD=@RT_ROOTFS@/opt/dsv41f/lib/listen_backlog_shim.so LISTEN_BACKLOG_MIN=4096)
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
