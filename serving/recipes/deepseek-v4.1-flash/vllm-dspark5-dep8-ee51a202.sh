#!/usr/bin/env bash
set -euo pipefail
# vLLM DEP8 on eight GPUs as InferenceX's 2026-12-21 rows serve it: TP1 x DP8 attention with expert parallelism over
# the eight ranks (AITER MegaMoE over a MoRI all-to-all, every amd_kernels route on, dynamic lpt_2d EPLB), the cross-DP
# prefill hold, one `vllm serve` behind vllm-router 0.1.18.1; InferenceX's override_dep8_c256, override_dep8_c512 and
# override_dep8_c1024 blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/mi355x-fp4-mtp/agentic.yaml at InferenceX
# ee51a2022960c2d1ca199b1085e93b1c13bf05a5 (PR #5416's head, the producing commit of 450084 C=256, 450085 C=512 and
# 450081 C=1024, actions run 50246232215, 2026-12-18; file SHA-256
# d72e23a925c04a8eace71b07a7b8a702186f9e2c58672f24e0e52e1b355cbaa9; its utils/srt-slurm gitlink pins
# ecadb98b869fd2820708ce2f1a3c42ec18a1fa3f); amd-master.yaml entry dsv41flash-fp4-mi355x-vllm-agentic-dspark-dep8
# {gpus-per-worker 8, tp 8, ep 8, dp-attn true, kv-offloading none, conc-list [256, 512, 1024, 1280], router vllm-router
# 0.1.18.1}, runner cluster:mi355x-amds, image
# vllm/vllm-openai-rocm:nightly-124544149d2b97548cbac09ded95dbe51da9255f@sha256:fa6a0f2be0cde031fd4969c6df9538cc35804bcb0de27a9e4c4587aff61a566d
# (vLLM main 124544149d, 0.36.0rc1.dev217+g124544149.rocm101, Python 3.14; config
# sha256:c6fc3d16be5278c5c544bae07d8be18cd4aac2df557b240cfab9fec6a298c44e). The 47e883bb99d2 recipe of the replaced rows
# 448801/448802/448799 stays vllm-dspark5-dep8.sh, unchanged.
# **This layout needs that image's runtime**: the deepseek-v41-flash-8a13616 image (vllm-dspark5-dep8.sh's) has no
# lpt_2d EPLB policy and the nightly-124544149 one has no --prefill-schedule-policy delayer and no expert_perm.
# Environment and --print-argv: vllm-dspark5-common.sh and ../reference-recipe-common.sh, and
#   VLLM_ROUTER_PATH   directory holding vllm-router 0.1.18.1 installed with `pip install --no-deps --target` (an abi3
#                      wheel, cp38-abi3) together with the one dependency the image's Python 3.14 lacks, orjson (a
#                      cp314 manylinux wheel, 3.13.0, in the same --target: 0.1.18.1's launch_router imports mini_lb,
#                      which imports orjson, so the router exits at start without it); its other Requires-Dist
#                      (setproctitle, aiohttp, uvicorn, fastapi, requests>=2.25.0) are the image's: put first on the
#                      router's PYTHONPATH (the
#                      router runs as `<engine python> -m vllm_router.launch_router`, the `vllm-router` console
#                      script's module) and on the engine's (RECIPE_ENGINE_PYTHONPATH, the record's
#                      "engine_pythonpath"): InferenceX's setup_script vllm-router.sh pip-installs the router into the
#                      image's python3, which the engine runs too, and 0.1.18.1 registers a vllm.general_plugins entry
#                      point (vllm-router-kv-aware: vllm_router.worker_kv_layout.engine_layout.init_kv_general_plugin,
#                      which adds one utility method to EngineCore and changes no step) that vLLM's
#                      load_general_plugins runs in every engine process; its vllm.endpoint_plugins entry loads only
#                      when named in VLLM_PLUGINS (unset in both jobs)
#   RECIPE_ROUTER_METRICS_PORT  the router's Prometheus port (default SERVER_PORT + 2; InferenceX: 18000)
# Line numbers below are agentic.yaml's at ee51a2022960 (base 1-72, override_dep8_c256 211-255, _c512 257-301, _c1024
# 303-349). Server (roles.agg.args, each block): tensor-parallel-size 1 (224), data-parallel-size 8 (225),
#   enable-expert-parallel true (226), all2all-backend mori (227), moe-backend aiter_mega_moe (228; replaces base's
#   aiter, 33), engram-config {"cpu_offload":false,"embedding_across_dp":true} (229), max-num-seqs 128 (230, 276) / 160
#   at C=1024 (324), max-num-batched-tokens 32768 (231), enable-prefill-hold true (233), prefill-hold-ttft-weight 0.15
#   at C=256 (234) / 0.16 at C=512 (280) and C=1024 (328), prefill-hold-max-wait 1.5 at C=256 (235) / 1.0 at C=512
#   (281) / 3.0 at C=1024 (329), long-prefill-token-threshold 8192 (236), max-cudagraph-capture-size 1024 (237),
#   kv-cache-dtype fp8_e4m3 (239), kernel-config {"amd_kernels":{"enabled":true}} (241; replaces base's
#   {"amd_kernels":{"enabled":false}}, 54, which the toolkit's base argv, InferenceX d490919c's, does not carry: here
#   it is appended, argv order aside the same flags), enable-eplb true (243), eplb-config
#   {"policy":"lpt_2d","num_redundant_experts":8,"window_size":1000,"step_interval":1000} (244), monokernel null (246:
#   base's --monokernel, 51, dropped); every other base arg (25-55) and the speculative config unchanged (the base block
#   differs from 47e883bb's only by the binder field `workers: 1`).
# Engine env (roles.agg.env): base's nine (57-68) plus MORI_SHMEM_HEAP_SIZE 64G (248), VLLM_RPC_TIMEOUT 600000 (249),
#   VLLM_RANDOMIZE_DP_DUMMY_INPUTS 1 (250), UCX_TLS self,sm,rocm_copy,rocm_ipc,tcp (252: "EPLB moves experts within
#   the node over NIXL; keep its UCX transports off the RDMA NICs"); and two exports of the launching job that srun
#   passes to every step (srt-slurm src/srtctl/core/slurm.py: --export=ALL): VLLM_ENGINE_READY_TIMEOUT_S 3600
#   (InferenceX benchmarks/runtime_settings.sh, the same file as at 47e883bb; base comment 17) and MORI_RDMA_TC 104 (the
#   mi355x-amds cluster's env, configs/runners.yaml `env: {MORI_RDMA_TC: '@fabric.rdma-tc'}` with fabric rdma-tc 104,
#   applied by InferenceX's launch policy runtime_env; MoRI reads it for its RDMA queue pairs only).
#   runtime_settings.sh's other exports reach no vLLM code of the image.
# Frontend (frontend, 212-219 / 304-313): vllm-router, policy consistent_hash, prometheus-host 127.0.0.1,
#   prometheus-port (18000), request-timeout-secs 14400, disable-retries, and at C=1024 only listen-backlog 4096 (313:
#   "Accept-queue depth for the warm-up burst of new connections (vllm-project/router#712, in 0.1.18.1); the kernel
#   caps it at net.core.somaxconn"); no frontend env (47e883bb's LD_PRELOAD listen-backlog shim is gone). The
#   srt-slurm-managed router arguments (ecadb98b869f, src/srtctl/frontends/vllm_router.py) are
#   --intra-node-data-parallel-size 8 and --worker-startup-timeout-secs 3600 (health_check 360 x 10 s, 18-20);
#   --worker-urls, --host and --port are recipe_frontend_endpoints'. setup_script vllm-router.sh (220) at ee51a2022960
#   pip-installs the router and raises the worker's soft RLIMIT_MEMLOCK to its hard limit (RECIPE_RAISE_MEMLOCK=1). On
#   one node srt-slurm adds --host 0.0.0.0, --port 6100 and --device-ids 0,1,2,3,4,5,6,7 (src/srtctl/backends/vllm.py;
#   all eight GPUs, as GPU_IDS gives them here) and no data-parallel flag beyond the recipe's.
# No deviation this host forces is known for this layout: it has no RDMA transport (MoRI's all-to-all is intra-node,
# EPLB's expert moves go over NIXL with UCX_TLS's intra-node transports and tcp) and no locked-memory need the 8 MiB limit
# refuses (no UMBP pool; the MoRI heap is device memory). `emit_record_diff.py published --cluster mi355x-amds`
# (serving/) renders the published job to compare.
source "$(dirname "${BASH_SOURCE[0]}")/vllm-dspark5-common.sh"

recipe_conc_overrides() {
  local conc=$1 seqs weight wait backlog=()
  case $conc in
    256) seqs=128 weight=0.15 wait=1.5 ;;
    512) seqs=128 weight=0.16 wait=1.0 ;;
    1024) seqs=160 weight=0.16 wait=3.0 backlog=(--listen-backlog 4096) ;;
    *) echo "RECIPE_CONC=$conc: the ee51a202 DEP8 recipe here has override_dep8_c256, override_dep8_c512, override_dep8_c1024" >&2; exit 2 ;;
  esac
  recipe_set --tensor-parallel-size 1
  recipe_set --data-parallel-size 8
  recipe_flag --enable-expert-parallel
  recipe_set --all2all-backend mori
  recipe_set --moe-backend aiter_mega_moe
  recipe_set --engram-config '{"cpu_offload":false,"embedding_across_dp":true}'
  recipe_set --max-num-seqs "$seqs"
  recipe_set --max-num-batched-tokens 32768
  recipe_flag --enable-prefill-hold
  recipe_set --prefill-hold-ttft-weight "$weight"
  recipe_set --prefill-hold-max-wait "$wait"
  recipe_set --long-prefill-token-threshold 8192
  recipe_set --max-cudagraph-capture-size 1024
  recipe_set --kv-cache-dtype fp8_e4m3
  recipe_set --kernel-config '{"amd_kernels":{"enabled":true}}'
  recipe_flag --enable-eplb
  recipe_set --eplb-config '{"policy":"lpt_2d","num_redundant_experts":8,"window_size":1000,"step_interval":1000}'
  recipe_drop --monokernel    # "Mono decode is off for the data-parallel layout." (monokernel: null)
  recipe_env_set MORI_SHMEM_HEAP_SIZE=64G
  recipe_env_set VLLM_RPC_TIMEOUT=600000
  recipe_env_set VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1
  recipe_env_set UCX_TLS=self,sm,rocm_copy,rocm_ipc,tcp
  recipe_env_set VLLM_ENGINE_READY_TIMEOUT_S=3600   # runtime_settings.sh's export, inherited by the published job
  recipe_env_set MORI_RDMA_TC=104                   # the mi355x-amds cluster's env, inherited by the published job
  RECIPE_DATA_PARALLEL_SIZE=8
  RECIPE_FRONTEND=(vllm_router.launch_router --policy consistent_hash --prometheus-host 127.0.0.1
    --prometheus-port "${RECIPE_ROUTER_METRICS_PORT:-$((SERVER_PORT + 2))}" --request-timeout-secs 14400
    --disable-retries "${backlog[@]}" --intra-node-data-parallel-size 8 --worker-startup-timeout-secs 3600)
  RECIPE_FRONTEND_PYTHONPATH=${VLLM_ROUTER_PATH:-}
  # the router pip-installed into the image's python3 is the engine's too (header: its general plugin)
  RECIPE_ENGINE_PYTHONPATH=${VLLM_ROUTER_PATH:-}
  # setup_script vllm-router.sh at ee51a2022960 raises the worker's soft RLIMIT_MEMLOCK to its hard limit
  RECIPE_RAISE_MEMLOCK=1
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
