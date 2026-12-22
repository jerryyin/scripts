#!/usr/bin/env bash
set -euo pipefail
# ATOM DEP8 on eight GPUs: TP8 with data-parallel attention over the eight ranks and expert parallelism (MegaMoE, online
# EPLB), four API servers behind ATOM's atomesh frontend, KV offload to a Mooncake Store (a master and two owners of
# 256 GiB host DRAM each); InferenceX's override_dep8_c256 and override_dep8_c512 blocks of
# inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/atom/mi355x-fp4-mtp/agentic.yaml at InferenceX
# 2948ce28a40aaf9fd9207ad9e370989c19fd2d48 (the published rows 448969 C=256 and 448973 C=512; base lines 1-52,
# override_dep8_c128 157-252 whose anchors &mc_store and &dep8_agg the C=256 (254-264) and C=512 (278-288) blocks
# reuse); amd-master.yaml entry dsv41flash-fp4-mi355x-atom-agentic-dspark {gpus-per-worker 8, tp 8, ep 8, dp-attn true,
# kv-offloading dram, kv-offload-backend mooncake 206d6340a8b578f44519ccef90bdbfe8483d0231, spec-decoding draft_model,
# conc-list [128, 256, 384, 512]}, runner cluster:mi355x-amds, image
# rocm/atom-dev:nightly_202612050750@sha256:926389878ea2f309ad10158597e9ae7d3a394a426f80724247a4e4b1d687d8b0 (ATOM
# 0.1.12.dev101+g55f811b4c, /app/ATOM at 55f811b4c3d6f53ef0fefedee13c0abdf67a6159; Mooncake 0.3.14).
# The commands are srt-slurm's at the gitlink 2948ce28 pins (inferencex-e2e/utils/srt-slurm
# 26d75be98faec44ada73833ea96d5c49e67996b9): src/srtctl/backends/atom.py build_worker_command (`env ATOM_HOST_IP=<node
# ip> python3 -m atom.entrypoints.openai_server --model M --host 0.0.0.0 --server-port 6100 -tp 8` then the role's args
# sorted by key, `--key value`, `true` a bare flag), cli/mixins/worker_stage.py (worker env HEAD_NODE_IP and the role env,
# each value through str.format_map, so the recipe's `{{...}}` becomes `{...}`; setup_script run by the worker's shell
# first), frontends/atomesh.py + static_router.py (`atomesh launch --worker-urls http://<node ip>:6100 --host 0.0.0.0
# --port 8000 --backend atom`, started once every worker answers /health: wait_for_workers_before_start), and
# cli/mixins/service_stage.py (each `services` entry in the job's image with only its own env, `{node_ip}` the node's
# address on the cluster's network interface, its `preamble` before the command, started one after another before the
# workers, each waited for on its `readiness`). `@fabric.rdma-gid-index` is the mi355x-amds cluster's 1
# (configs/runners.yaml srt-slurm.fabric at 2948ce28), and that cluster's env MORI_RDMA_TC '@fabric.rdma-tc' is 104.
#
# Environment and --print-argv: atom-dspark5-common.sh and ../reference-recipe-common.sh, and
#   RECIPE_NODE_IP     srt-slurm's {node_ip} and worker IP (the Mooncake owners' --host and MC_TCP_BIND_ADDRESS, the
#                      engine's ATOM_HOST_IP and HEAD_NODE_IP; default: the first address `hostname -I` prints)
#   RECIPE_ENGINE_PORT the engine's --server-port behind the frontend (default SERVER_PORT + 1; InferenceX: 6100); the
#                      frontend serves SERVER_PORT (InferenceX: 8000)
#   RECIPE_FRONTEND_METRICS_PORT  atomesh's --prometheus-port (default SERVER_PORT + 2; InferenceX sets none: atomesh's
#                      default 29000)
#   RECIPE_MOONCAKE_DIR  the directory of the Mooncake services' logs (mc-master.log, mc-owner-numa0.log,
#                      mc-owner-numa1.log; recorded as each service's log). Default: SERVER_RUN_DIR/mooncake when
#                      SERVER_RUN_DIR is set (manage_server.py run gives the server command and its --print-argv record
#                      the run's directory there, so serving/keep_point.sh keeps the logs with the point), else
#                      ${TMPDIR:-/tmp}/atom-mooncake-SERVER_PORT
# The Mooncake ports are InferenceX's, fixed: master RPC 26051, owners 26052 and 26053, HTTP metadata 26080, metrics
# 26090. Opt-in deviations this host forces, each off by default (the record is then the published one) and recorded in
# the record's variant when set:
#   RECIPE_MOONCAKE_PROTOCOL  rdma (default, as published) | tcp -> Mooncake's TCP transport, for a host without RDMA
#                      devices: each owner's --protocol=rdma becomes --protocol=tcp and its
#                      --device_names=rdma0,...,rdma7 is dropped (mooncake_client's default device_names is empty and
#                      its default protocol tcp), and the engine's ATOM_KV_OFFLOAD_EXTRA_CONFIG
#                      "mooncake_store.protocol":"rdma" becomes "tcp" (atom/kv_transfer/offload/mooncake_store/config.py
#                      accepts rdma and tcp). The RDMA-only settings stay as published: MC_GID_INDEX, MC_NUM_QP_PER_EP,
#                      MC_ENABLE_DEST_DEVICE_AFFINITY and MOONCAKE_DISABLE_HIP_DMABUF are read only by Mooncake's RDMA
#                      transport, MC_MAX_MR_SIZE only splits registrations, the owners' `ulimit -l` preamble and
#                      setup_script (RECIPE_RAISE_MEMLOCK) raise nothing where the soft limit is the hard one. The TCP
#                      transport registers no memory with a NIC and locks none (tcp_transport.cpp registerLocalMemory
#                      records metadata only; no Mooncake binary of the image imports mlock), so the 8 MiB
#                      locked-memory limit forces nothing more.
#   RECIPE_KV_OFFLOAD  mooncake_store (default, as published) | off -> no KV offload, for a host where the Store cannot
#                      run: ATOM_KV_OFFLOAD and ATOM_KV_OFFLOAD_EXTRA_CONFIG unset, no Mooncake service started, and,
#                      since ATOM refuses --dp-load-balance share_cache without a shared offload tier
#                      (engine_core_mgr.py "share_cache needs an offload tier every DP rank shares"), --dp-load-balance
#                      prefix_spread (ATOM's prefix-affinity rule without a tier) and no --dp-share-cache-lockstep.
#                      Not with RECIPE_MOONCAKE_PROTOCOL=tcp
# The Mooncake Store's TCP settings, opt-in deviations a TCP Store may need (r1-atom-why: over TCP each engine
# client's one I/O thread ran at 0.84-0.87 of a core, loads queued 250 deep and outlived their 10 s lease), each off by
# default and recorded in the variant when set. Mooncake 0.3.14 at 206d6340 (the image's /app/mooncake, built into
# mooncake/_store.cpython-312-x86_64-linux-gnu.so, which the engine's Store clients load, and /usr/local/bin/
# mooncake_client, the owners) reads the two MC_ variables once, in TcpTransport's constructor
# (mooncake-transfer-engine/src/transport/tcp_transport/tcp_transport.cpp 320-387; out-of-range values log a
# warning and fall back to the default, so the recipe refuses them); mooncake_master runs no transfer engine (its
# binary holds neither name) and gets neither:
#   RECIPE_MC_TCP_IO_THREADS  off (default, as published: Mooncake's default 1) | N (1-32) -> MC_NUM_TCP_IO_THREADS=N
#                      in the engine's environment (every ATOM process inherits it: each DP rank's ModelRunner Store
#                      client, which moves the KV data, and its scheduler's lookup client) and in both owners' service
#                      environment. The TCP transport's I/O pool (TcpIoPool, one asio io_context a thread; "TcpTransport:
#                      I/O pool started with N thread(s)" in each process's log) runs every session of the process: the
#                      initiator's lanes are spread round-robin over the threads (nextLaneExecutor), the owner's accepted
#                      connections too (doAccept), and a GPU buffer's copy through the pageable staging buffer
#                      (tcp_transport_session_impl.h TcpStagingBuffer) runs on the session's thread. With the default 4
#                      lanes a peer and two owners an engine client has 8 lanes, so at most 8 threads of its pool carry
#                      transfers. Only with RECIPE_MOONCAKE_PROTOCOL=tcp: over RDMA the data path is the RDMA transport
#   RECIPE_MC_TCP_LANES_PER_PEER  off (default, as published: Mooncake's default 4) | N (1-16) ->
#                      MC_TCP_LANES_PER_PEER=N in the engine's environment only: the connection lanes (one socket each,
#                      kept open) an initiator opens to one peer (tcp_transport_lane_impl.h: a PeerConnectionGroup of
#                      lanes_per_peer lanes, made on a process's first transfer to that peer), i.e. how many transfers
#                      to one owner run at once; the owners only accept connections, so they are not given it. Only with
#                      RECIPE_MOONCAKE_PROTOCOL=tcp
#   RECIPE_MC_KV_LEASE_TTL_MS  off (default, as published: --default_kv_lease_ttl=10000) | N (milliseconds) -> the
#                      master's --default_kv_lease_ttl=N (mooncake-store/src/master.cpp: the read lease the master grants
#                      an object on each lookup and existence check, master_service.cpp GrantReadLease; while leased it
#                      is not evicted). A Store client that finishes a read after its lease expired drops the data and
#                      fails the key (client_service.cpp BatchGet: "lease_expired_before_data_transfer_completed",
#                      LEASE_EXPIRED; ATOM then falls back to prefill), whatever the transport, so it is not tied to TCP
#   RECIPE_MOONCAKE_LOAD_POOL_MIB, RECIPE_MOONCAKE_SAVE_POOL_MIB  off (default, as published: 1024 and 256) | N (MiB)
#                      -> "mooncake_store.load_pool_mib":N / "mooncake_store.save_pool_mib":N in the engine's
#                      ATOM_KV_OFFLOAD_EXTRA_CONFIG (atom/kv_transfer/offload/mooncake_store/config.py, ATOM 55f811b4):
#                      each DP rank's registered transfer pool in its GPU's HBM (kv_store/pool.py TransferPool), whose
#                      load (save) region's slots bound the chunks that rank's loads (saves) hold at once (one load
#                      thread's window is a quarter of the region's slots, pool.window); a Store get or put moves through
#                      a slot over either transport, so not tied to TCP. The pool is taken from the KV budget before the
#                      KV cache is sized (model_runner.py "Reserving X GB for KV connector buffers",
#                      kv_store/worker.py kv_budget_reserve_bytes), so it moves the KV pool by its change
# None of these with RECIPE_KV_OFFLOAD=off (no Store).
#   RECIPE_ENGRAM_UVA  on (default, as published: ATOM_ENGRAM_UVA unset, ATOM's default 1) | off -> ATOM_ENGRAM_UVA=0,
#                      the Engram tables read by the host gather path, for a host where the UVA path's registration
#                      stalls. Under DP attention ATOM page-locks one shared copy of the Engram tables a node
#                      (atom/model_ops/engram/host_memory.py _PageRuns): it mlock2()s the range, then registers it with
#                      HIP. Where RLIMIT_MEMLOCK is below the tables (this host: 8 MiB soft and hard, no CAP_IPC_LOCK)
#                      the mlock is refused with the warning "engram: mlock of N GiB refused ...; reclaim can then
#                      stall the GPU queues under host memory pressure" and the registration stands unlocked: the
#                      published form runs, without the lock InferenceX's raised limit gave it. This variable is the
#                      fallback if that registration stalls; it is not a fix of the lock
source "$(dirname "${BASH_SOURCE[0]}")/atom-dspark5-common.sh"

RECIPE_DEP8_CAPTURE_SIZES='[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,56,64,72,80,96,128]'

# srt-slurm's {node_ip}: the address the node's other processes reach it at.
recipe_node_ip() {
  if [[ -n ${RECIPE_NODE_IP:-} ]]; then echo "$RECIPE_NODE_IP"; return; fi
  local ip
  ip=$(hostname -I 2>/dev/null | awk '{print $1}') || ip=""
  echo "${ip:-127.0.0.1}"
}

# recipe_mooncake_dir: RECIPE_MOONCAKE_DIR, else the run's directory's mooncake/ (SERVER_RUN_DIR), else below TMPDIR.
recipe_mooncake_dir() {
  if [[ -n ${RECIPE_MOONCAKE_DIR:-} ]]; then echo "$RECIPE_MOONCAKE_DIR"
  elif [[ -n ${SERVER_RUN_DIR:-} ]]; then echo "${SERVER_RUN_DIR%/}/mooncake"
  else echo "${TMPDIR:-/tmp}/atom-mooncake-${SERVER_PORT}"; fi
}

# The Mooncake Store of &mc_store (agentic.yaml 166-205): the master, then the owners on NUMA nodes 0 and 1.
recipe_mooncake_services() {
  local ip=$1 protocol=$2 dir node port devices=() owner_extra=()
  dir=$(recipe_mooncake_dir)
  [[ $protocol == rdma ]] && devices=(--device_names=rdma0,rdma1,rdma2,rdma3,rdma4,rdma5,rdma6,rdma7)
  local numa_exec=@RT_ROOTFS@/app/ATOM/.github/scripts/atomesh/numa_exec.py
  local mc_env=(HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 MC_NUM_QP_PER_EP=1 MC_GID_INDEX=1)
  local lease=${RECIPE_MC_KV_LEASE_TTL_MS:-off}
  [[ $lease == off ]] && lease=10000
  [[ ${RECIPE_MC_TCP_IO_THREADS:-off} == off ]] || owner_extra+=("MC_NUM_TCP_IO_THREADS=${RECIPE_MC_TCP_IO_THREADS}")
  # mc-master: readiness port 26051, 300 s
  recipe_service_add mc-master port:26051 300 "" "$dir/mc-master.log" -- "${mc_env[@]}" -- \
    @ENGINE_PYTHON@ "$numa_exec" 1 mooncake_master --rpc_port=26051 --rpc_thread_num=32 \
    --enable_http_metadata_server=true --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=26080 \
    --metrics_port=26090 "--default_kv_lease_ttl=$lease" --eviction_high_watermark_ratio=0.90 --eviction_ratio=0.05 \
    --allocation_strategy=random --memory_allocator=offset --client_ttl=10
  # mc-owner-numa0/1: 256 GiB each; readiness log "Starting real client service", 1800 s every 5 s
  for node in 0 1; do
    port=$((26052 + node))
    recipe_service_add "mc-owner-numa$node" 'log:Starting real client service' 1800 \
      'ulimit -l unlimited 2>/dev/null || ulimit -S -l "$(ulimit -H -l)"' "$dir/mc-owner-numa$node.log" -- \
      "${mc_env[@]}" GLIBC_TUNABLES=glibc.malloc.hugetlb=1 MC_MAX_MR_SIZE=68719476736 "MC_TCP_BIND_ADDRESS=$ip" \
      "${owner_extra[@]}" -- \
      @ENGINE_PYTHON@ "$numa_exec" "$node" mooncake_client "--host=$ip" "--port=$port" \
      --master_server_address=127.0.0.1:26051 --metadata_server=http://127.0.0.1:26080/metadata "--protocol=$protocol" \
      "${devices[@]}" --global_segment_size=274877906944 --local_buffer_size=0 --threads=4
  done
}

recipe_conc_overrides() {
  local conc=$1 ip protocol=${RECIPE_MOONCAKE_PROTOCOL:-rdma} offload=${RECIPE_KV_OFFLOAD:-mooncake_store}
  case $conc in
    256|512) ;;
    *) echo "RECIPE_CONC=$conc: the DEP8 recipe here has override_dep8_c256 and override_dep8_c512" >&2; exit 2 ;;
  esac
  case $protocol in rdma|tcp) ;; *) echo "RECIPE_MOONCAKE_PROTOCOL must be rdma or tcp: $protocol" >&2; exit 2 ;; esac
  case $offload in mooncake_store|off) ;; *) echo "RECIPE_KV_OFFLOAD must be mooncake_store or off: $offload" >&2; exit 2 ;; esac
  case ${RECIPE_ENGRAM_UVA:-on} in on|off) ;; *) echo "RECIPE_ENGRAM_UVA must be on or off: ${RECIPE_ENGRAM_UVA}" >&2; exit 2 ;; esac
  if [[ $offload == off && $protocol != rdma ]]; then
    echo "RECIPE_MOONCAKE_PROTOCOL=$protocol names the Store's transport; RECIPE_KV_OFFLOAD=off starts no Store" >&2; exit 2
  fi
  recipe_check_store_settings "$protocol" "$offload"
  local load_pool=${RECIPE_MOONCAKE_LOAD_POOL_MIB:-off} save_pool=${RECIPE_MOONCAKE_SAVE_POOL_MIB:-off}
  [[ $load_pool == off ]] && load_pool=1024
  [[ $save_pool == off ]] && save_pool=256
  ip=$(recipe_node_ip)
  # srt-slurm's worker command: -tp is the role's GPU count; roles.agg.args of &dep8_agg (217-230) over base's
  recipe_set -tp 8
  recipe_flag --enable-dp-attention
  recipe_flag --enable-expert-parallel
  recipe_set --moe-backend mega
  recipe_set --prefill-admit-policy adaptive
  recipe_set --api-server-count 4
  recipe_set --dp-load-balance share_cache
  recipe_flag --dp-share-cache-lockstep
  recipe_flag --enable-eplb
  recipe_set --eplb-config '{"num_redundant_experts":0,"load_window_size":200,"rebalance_interval":800,"rebalance_layers_per_chunk":4}'
  recipe_set --cudagraph-capture-sizes "$RECIPE_DEP8_CAPTURE_SIZES"
  # roles.agg.env of &dep8_env (231-252), values as srt-slurm's format_map renders them, @fabric resolved
  RECIPE_ENV+=(
    GPU_MAX_HW_QUEUES=5
    MORI_SHMEM_HEAP_SIZE=16G
    ATOM_DP_SESSION_AFFINITY=0
    ATOM_DP_LB_REQ_EQUIV=512
    ATOM_ENABLE_PREFILL_DELAYER=1
    ATOM_PREFILL_DECODE_INTERVAL=0
    ATOM_FRONTEND_PREFIX_HASH=1
    ATOM_DP_LM_HEAD_MODE=off
    ATOM_PRELOAD=0
    ATOM_KV_OFFLOAD=mooncake_store
    "ATOM_KV_OFFLOAD_EXTRA_CONFIG={\"mooncake_store.master\":\"127.0.0.1:26051\",\"mooncake_store.metadata\":\"http://127.0.0.1:26080/metadata\",\"mooncake_store.protocol\":\"$protocol\",\"mooncake_store.load_pool_mib\":$load_pool,\"mooncake_store.save_pool_mib\":$save_pool}"
    MOONCAKE_DISABLE_HIP_DMABUF=0
    MC_NUM_QP_PER_EP=1
    MC_MAX_MR_SIZE=1073741824
    MC_GID_INDEX=1
    MC_ENABLE_DEST_DEVICE_AFFINITY=1
    OFFLOAD_MIN_LOAD_TOKENS=512
    OFFLOAD_MIN_SAVE_TOKENS=512
    OFFLOAD_MAX_PENDING_SAVES=8
    AITER_MEGA_SHARED_IN=1
    ATOM_GRAPH_SIDE_STREAMS=0
    # srt-slurm's worker environment (HEAD_NODE_IP; ATOM_HOST_IP, the command's `env` prefix) and the mi355x-amds
    # cluster's env (MORI_RDMA_TC, its @fabric.rdma-tc)
    "HEAD_NODE_IP=$ip"
    "ATOM_HOST_IP=$ip"
    MORI_RDMA_TC=104
  )
  RECIPE_DATA_PARALLEL_SIZE=8
  # setup_script raise-memlock-soft-limit.sh: the worker's soft RLIMIT_MEMLOCK raised to its hard limit
  RECIPE_RAISE_MEMLOCK=1
  if [[ $offload == mooncake_store ]]; then
    recipe_mooncake_services "$ip" "$protocol"
  else
    local kept=() kv
    for kv in "${RECIPE_ENV[@]}"; do
      [[ ${kv%%=*} == ATOM_KV_OFFLOAD || ${kv%%=*} == ATOM_KV_OFFLOAD_EXTRA_CONFIG ]] || kept+=("$kv")
    done
    RECIPE_ENV=("${kept[@]}")
    recipe_set --dp-load-balance prefix_spread
    recipe_drop --dp-share-cache-lockstep
    RECIPE_VARIANT+=(kv_offload=off)
  fi
  [[ $protocol == rdma ]] || RECIPE_VARIANT+=("mooncake_protocol=$protocol")
  recipe_store_settings
  if [[ ${RECIPE_ENGRAM_UVA:-on} == off ]]; then
    recipe_env_set ATOM_ENGRAM_UVA=0
    RECIPE_VARIANT+=(engram_uva=off)
  fi
  # frontend: atomesh (frontend.type atomesh, its own image the job's), `atomesh launch`, once the engine is healthy
  RECIPE_FRONTEND=(atomesh launch)
  RECIPE_FRONTEND_EXEC=1
  RECIPE_FRONTEND_WAIT=1
}

# recipe_check_store_settings PROTOCOL OFFLOAD: refuse a Store setting (header) out of range, without a Store, or (the
# two TCP transport settings) over RDMA.
recipe_check_store_settings() {
  local protocol=$1 offload=$2 name value max
  for name in RECIPE_MC_TCP_IO_THREADS:32 RECIPE_MC_TCP_LANES_PER_PEER:16 RECIPE_MC_KV_LEASE_TTL_MS: \
              RECIPE_MOONCAKE_LOAD_POOL_MIB: RECIPE_MOONCAKE_SAVE_POOL_MIB:; do
    max=${name#*:} name=${name%%:*} value=${!name:-off}
    [[ $value == off ]] && continue
    if [[ ! $value =~ ^[1-9][0-9]*$ ]] || { [[ -n $max ]] && ((value > max)); }; then
      echo "$name must be off or an integer from 1${max:+ to $max}: $value" >&2; exit 2
    fi
    if [[ $offload == off ]]; then
      echo "$name sets the Mooncake Store; RECIPE_KV_OFFLOAD=off starts no Store" >&2; exit 2
    fi
    if [[ $name == RECIPE_MC_TCP_* && $protocol != tcp ]]; then
      echo "$name sets Mooncake's TCP transport: only with RECIPE_MOONCAKE_PROTOCOL=tcp" >&2; exit 2
    fi
  done
}

# recipe_store_settings: the Store settings set (header) into the engine's environment and the variant; the owners'
# and the master's part is recipe_mooncake_services'.
recipe_store_settings() {
  if [[ ${RECIPE_MC_TCP_IO_THREADS:-off} != off ]]; then
    recipe_env_set "MC_NUM_TCP_IO_THREADS=${RECIPE_MC_TCP_IO_THREADS}"
    RECIPE_VARIANT+=("mc_tcp_io_threads=${RECIPE_MC_TCP_IO_THREADS}")
  fi
  if [[ ${RECIPE_MC_TCP_LANES_PER_PEER:-off} != off ]]; then
    recipe_env_set "MC_TCP_LANES_PER_PEER=${RECIPE_MC_TCP_LANES_PER_PEER}"
    RECIPE_VARIANT+=("mc_tcp_lanes_per_peer=${RECIPE_MC_TCP_LANES_PER_PEER}")
  fi
  [[ ${RECIPE_MC_KV_LEASE_TTL_MS:-off} == off ]] || RECIPE_VARIANT+=("mc_kv_lease_ttl_ms=${RECIPE_MC_KV_LEASE_TTL_MS}")
  [[ ${RECIPE_MOONCAKE_LOAD_POOL_MIB:-off} == off ]] ||
    RECIPE_VARIANT+=("mooncake_load_pool_mib=${RECIPE_MOONCAKE_LOAD_POOL_MIB}")
  [[ ${RECIPE_MOONCAKE_SAVE_POOL_MIB:-off} == off ]] ||
    RECIPE_VARIANT+=("mooncake_save_pool_mib=${RECIPE_MOONCAKE_SAVE_POOL_MIB}")
  return 0
}

# srt-slurm's atomesh command (StaticRouterFrontend.build_router_command, then AtomeshFrontend's managed --backend atom):
# the worker URL at the node's address, the frontend's host and port; then the toolkit's metrics port.
recipe_frontend_endpoints() {
  RECIPE_FRONTEND+=(--worker-urls "http://${SERVER_HOST}:${RECIPE_ENGINE_PORT_RESOLVED}"
    --host "${SERVER_HOST}" --port "${SERVER_PORT}" --backend atom
    --prometheus-port "${RECIPE_FRONTEND_METRICS_PORT:-$((SERVER_PORT + 2))}")
}

# The admitted GPUs (manage_server.py start passes GPU_IDS; recipe_main exports them as HIP_VISIBLE_DEVICES).
[[ ${1:-} == --print-argv ]] || : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
recipe_main "${BASH_SOURCE[0]}" "$@"
