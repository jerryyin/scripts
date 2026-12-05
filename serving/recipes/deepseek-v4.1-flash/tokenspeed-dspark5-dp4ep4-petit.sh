#!/usr/bin/env bash
set -euo pipefail
# Environment: MODEL_PATH SERVER_HOST SERVER_PORT, and TS_BIN GPU_IDS to start (GPU_IDS =
# the admitted physical GPU IDs, exported as HIP_VISIBLE_DEVICES). Variants and
# --print-argv: see tokenspeed-dspark5-common.sh. Citations are TokenSpeed e8fd096e;
# server_args.py = python/tokenspeed/runtime/utils/server_args.py.
source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"

# Layout EP4 (Petit): attention DP4 (each request on one GPU) / MoE EP4 (96 of 384 experts
# per GPU) / token exchange = Gluon Petit, for the target and the DSpark draft MoE.
RECIPE_LAYOUT=ep4-petit
recipe_baseline_argv
recipe_set --attn-tp-size 1                       # server_args.py:2564-2567 Petit needs attention TP1
recipe_insert_after --attn-tp-size \
  --data-parallel-size 4 \
  --dist-init-addr "${DIST_INIT_ADDR:-127.0.0.1:31890}" # attention DP4; DP>1 needs it: server_args.py:5045-5050
recipe_set --dense-tp-size 1                      # server_args.py:2564-2567 Petit needs dense TP1
recipe_set --moe-tp-size 1                        # layers/moe/expert.py:312-315; server_args.py:1361-1362
recipe_set --ep-size 4                            # layers/moe/expert.py:316-327 world_size = ep_size in (4, 8)
recipe_insert_after --ep-size --dtype bfloat16    # server_args.py:2559-2563 Petit needs --dtype bfloat16
recipe_set --moe-backend gluon_petit              # the layout's MoE backend
recipe_set --draft-moe-backend gluon_petit        # server_args.py:2537-2552 every active MoE backend must match
recipe_insert_after --draft-moe-backend \
  --all2all-backend gluon_petit \
  --engram-host-table \
  --engram-host-table-layout sharded              # all2all: server_args.py:2553-2557; Engram: memory at attention TP1
# Default chunk 1024, bound 4096: Petit's per-rank capacity at EP4 is sized from the server after
# TokenSpeed a0792eef0723f25076d4fe9fe2c6a9b76bd049a4 (46671ec2c8286eeb6fc7efad4a7e76d4aed57f15
# "Size Gluon Petit's per-rank token capacity from the server, up to 7808 rows at EP4"); at a0792eef
# itself the server refuses a chunk or --max-prefill-tokens above 1024 (server_args.py:2819-2829).
RECIPE_LAYOUT_PREFILL_CHUNK=1024
RECIPE_LAYOUT_MAX_PREFILL_CHUNK=4096
RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY='Gluon Petit MegaMoE admits at most 4096 prefill tokens per rank with the TokenSpeed commits after a0792eef0723f25076d4fe9fe2c6a9b76bd049a4 this layout runs; a0792eef itself refuses more than 1024 (server_args.py:2819-2829)'
# --max-num-seqs is per server: each DP rank runs 16 // 4 = 4 (engine/rust_host.py:1224).
recipe_main "${BASH_SOURCE[0]}" "$@"
