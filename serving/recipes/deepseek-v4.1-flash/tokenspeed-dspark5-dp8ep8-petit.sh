#!/usr/bin/env bash
set -euo pipefail
# Environment: MODEL_PATH SERVER_HOST SERVER_PORT, and TS_BIN GPU_IDS to start (GPU_IDS =
# the admitted physical GPU IDs, exported as HIP_VISIBLE_DEVICES; eight of them). Variants and
# --print-argv: see tokenspeed-dspark5-common.sh. Citations are TokenSpeed 2062980e3;
# server_args.py = python/tokenspeed/runtime/utils/server_args.py.
source "$(dirname "${BASH_SOURCE[0]}")/tokenspeed-dspark5-common.sh"

# Layout EP8 (Petit): tokenspeed-dspark5-dp4ep4-petit.sh with 8 for 4. Attention DP8 (each
# request on one GPU) / MoE EP8 (48 of 384 experts per GPU) / token exchange = Gluon Petit, for
# the target and the DSpark draft MoE.
RECIPE_LAYOUT=ep8-petit
recipe_baseline_argv
recipe_set --attn-tp-size 1                       # server_args.py:3062-3065 Petit needs attention TP1
recipe_insert_after --attn-tp-size \
  --data-parallel-size 8 \
  --dist-init-addr "${DIST_INIT_ADDR:-127.0.0.1:31890}" # attention DP8; DP>1 needs it: server_args.py:6019-6023
recipe_set --dense-tp-size 1                      # server_args.py:3062-3065 Petit needs dense TP1
recipe_set --moe-tp-size 1                        # layers/moe/expert.py:343-346
recipe_set --ep-size 8                            # layers/moe/expert.py:347-357 world_size = ep_size in (4, 8)
recipe_insert_after --ep-size --dtype bfloat16    # server_args.py:3057-3061 Petit needs --dtype bfloat16
recipe_set --moe-backend gluon_petit              # the layout's MoE backend
recipe_set --draft-moe-backend gluon_petit        # server_args.py:3025-3054 every active MoE backend must match
recipe_insert_after --draft-moe-backend \
  --all2all-backend gluon_petit \
  --engram-host-table \
  --engram-host-table-layout sharded              # all2all: server_args.py:3025-3054; Engram: memory at attention TP1
# Default chunk 1024 and bound 2624: amd-tracking's values, kept so the argv stays its own; they
# describe TokenSpeed before upstream #4071. At 2062980e3 the server refuses a chunk or
# --max-prefill-tokens above 1024 at EP8 (server_args.py:3080-3099; gluon.py:3063 raises the
# capacity only at EP4), and 2624 is the largest 32-row capacity whose DSv4.1 Flash target Petit
# heap stays below 2^32 bytes at EP8, admitted by TokenSpeed
# d88939ca1c3789bf4a48a7c858407ab9ba63ab29 "perf(amd): raise Gluon Petit's per-rank capacity at
# EP8 for DeepSeek V4.1 Flash". Upstream main from a04b90128 (#4071, "perf(amd): size Gluon
# Petit's per-rank token capacity from the server"; read at 0eb81a5445517af6bda91c2456b3fab7acf32f3f)
# has neither limit: engine/rank_setup.py:220-264 resolve_chunked_prefill_size sizes Petit's
# capacity from the served models (gluon_petit_model_capacity, :235), fills an unset chunk with
# min(8192, capacity) and refuses a --chunked-prefill-size (:251) or a decode batch (:261) above
# it. With the Gluon Petit per-row descriptors (5288117bbc57956706d0002bbafa560aeacf5417, "lift
# Gluon Petit's 4 GiB workspace and 17-bit receive-count limits": 61,664 tokens a rank for DSv4.1
# Flash at EP8) a 32,768-token step fits, so on such a build RECIPE_PETIT_CHUNK_BOUND=32768 with
# RECIPE_PREFILL_CHUNK=32768 is the setting; the 2624 bound below binds only a build without them.
RECIPE_LAYOUT_PREFILL_CHUNK=1024
RECIPE_LAYOUT_MAX_PREFILL_CHUNK=2624
RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY='Gluon Petit admits at most 2624 prefill tokens per rank at EP8 from TokenSpeed d88939ca1c3789bf4a48a7c858407ab9ba63ab29 "perf(amd): raise Gluon Petit'"'"'s per-rank capacity at EP8 for DeepSeek V4.1 Flash" (the DSv4.1 Flash target heap reaches 2^32 bytes above it); 2062980e3 itself refuses more than 1024 at EP8 (server_args.py:3080-3099)'
# --max-num-seqs is per server: each DP rank runs 16 // 8 = 2 (engine/rust_host.py:1396).
recipe_main "${BASH_SOURCE[0]}" "$@"
