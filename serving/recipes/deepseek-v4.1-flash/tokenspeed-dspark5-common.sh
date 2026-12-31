# shellcheck shell=bash
# TokenSpeed `ts serve` for DeepSeek V4.1 Flash with DSpark (five drafts) on 2, 4 or 8 GPUs.
# Sourced by the layout recipes tokenspeed-dspark5-<layout>.sh; never run directly.
#
# Toolkit port (jerryyin/scripts serving/recipes/deepseek-v4.1-flash/) of lightseekorg/amd-tracking
# apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/tokenspeed-dspark5-common.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16, identical to it but for the observability and serving-limit
# variants (recipe_apply_observability_variant with the device-memory records and watchdog of
# recipe_memory_records_variant, the header's last group but one, and their two items in recipe_json),
# the expert-placement variants (recipe_apply_expert_placement_variant, the header's last group but one, and its item
# in recipe_json) and the Petit sub-batch variant (recipe_apply_petit_sub_batch_variant, its own header group, and
# its item in recipe_json), the shared-expert stream variable's refusal (RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM on and
# capture-only, which no TokenSpeed this campaign serves reads; recipe_apply_env_variant) and the serial shared expert
# (RECIPE_SHARED_EXPERT_SERIAL, recipe_apply_env_variant, the header's server-environment group, its item in
# recipe_json), the ROCTx host ranges (RECIPE_NVTX, recipe_apply_observability_variant)
# and the rank host variants (RECIPE_NUMA_AFFINITY, RECIPE_GC_YOUNG_INTERVAL, RECIPE_GC_GEN0_THRESHOLD;
# recipe_apply_host_variant, its own header group, and its item in recipe_json), the eight-wave selected
# attention (RECIPE_SELECTED_WAVES; recipe_apply_selected_waves_variant, its own header group, and its item in
# recipe_json), the balanced CSA2 indexer (RECIPE_INDEX_BALANCED_SELECT, RECIPE_INDEX_BALANCED_SCORE;
# recipe_apply_index_balanced_variant, its own header group, and its items in recipe_json), the KV row format
# (RECIPE_KV_E4M3; recipe_apply_kv_e4m3_variant, its own header group, and its item in recipe_json) and the device-memory
# variants (RECIPE_GPU_MEMORY_UTILIZATION, RECIPE_TORCH_MEMORY_RESERVE_GIB, RECIPE_HSA_NO_SCRATCH_RECLAIM,
# RECIPE_PYTORCH_ALLOC_CONF; recipe_apply_memory_variant, its own header group, and their items in
# recipe_json), the Petit chunk bound (RECIPE_PETIT_CHUNK_BOUND; recipe_apply_petit_chunk_bound, its own header
# group; no item in recipe_json) and the per-request prefill cap (RECIPE_LONG_PREFILL_TOKEN_THRESHOLD; the last flag
# and item of recipe_apply_scheduler_variant, documented with the scheduler variants) and the Engram storage
# variants (RECIPE_ENGRAM_HOST_TABLE, RECIPE_ENGRAM_HOST_TABLE_LAYOUT, RECIPE_ENGRAM_IRIS_SHARDS;
# recipe_apply_engram_variant, their own header
# group, and their items in recipe_json),
# each off by default and adding no flag, env or variant_id item when off: every existing configuration's
# --print-argv record (argv, env, variant, variant_id, layout) is amd-tracking's byte for byte, only its recipe
# and common paths and digests differ (serving/capture-equivalence.sh same-port), but for a configuration that sets
# RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=on (amd-tracking's *-sharedaux and agentic-ep4-petit-affine-fp8), which the
# port refuses (exit 2, the reason on stderr) where amd-tracking exports the dead variable. The layout recipes beside it
# (dp2tp2, tp2ep1, dp4ep4-petit, dp8ep8-petit) and ../tokenspeed-recipe-common.sh are amd-tracking's unchanged, but
# for dp8ep8-petit's comment on its chunk bound (comment lines only: upstream main sizes Gluon Petit from the server).
#
# The TP4 baseline (attention TP4 / MoE TP4 / all-reduce) is written once, in
# recipe_baseline_argv. A layout recipe sets RECIPE_LAYOUT, edits only the flags that
# differ from TP4 with recipe_set / recipe_insert_after or a shared layout step
# (recipe_engram_host_table, recipe_attention_dp), and calls recipe_main "$@".
#
# Environment (all recipes):
#   MODEL_PATH, SERVER_HOST, SERVER_PORT   required
#   TS_BIN, GPU_IDS                        required to start; not needed for --print-argv
#   RECIPE_KV_CACHE_DTYPE  fp8 (default) | bf16   -> --kv-cache-dtype fp8 | bfloat16
#   RECIPE_PREFILL_CHUNK   default (the layout's own) | positive integer N
#                          -> --chunked-prefill-size N --max-prefill-tokens N, in every layout (under
#                          attention DP, dp2ep2 and dp2tp2, each rank's chunk); only the Gluon Petit
#                          layouts bound it (RECIPE_LAYOUT_MAX_PREFILL_CHUNK; RECIPE_PETIT_SUB_BATCH lifts that
#                          bound, RECIPE_PETIT_CHUNK_BOUND replaces it)
#   Retained-KV decode variants (the decode harness run_nightly_tiered.py needs them; every
#   layout applies them identically, after its layout flags):
#   RECIPE_PREFIX_CACHING  off (default) | on  -> --enable-prefix-caching replaces
#                          --disable-prefix-caching (server_args.py; the harness re-sends
#                          each prefilled conversation and decodes from its cached prefix)
#   RECIPE_NAN_DETECTION   off (default) | on  -> adds --enable-nan-detection (server_args.py)
#   RECIPE_MAX_NUM_SEQS    default | N  -> --max-num-seqs N, the server-wide request slots; under
#                          attention DP each rank gets N // dp (engine/rust_host.py), so N
#                          must be a multiple of the layout's --data-parallel-size
#   RECIPE_CUDAGRAPH_MAX_BS default | N -> --max-cudagraph-capture-size N and
#                          --cudagraph-capture-sizes 1 2 4 .. (powers of two < N) N; N <= the
#                          server's --max-num-seqs. The engine captures per rank up to the per-rank
#                          capture cap min(N, max_num_seqs // dp) (execution/forward_step.py
#                          get_batch_sizes_to_capture), variant cudagraph_max_bs_per_rank
#   RECIPE_CUDAGRAPH_SIZES default | N1,N2,... -> replace --cudagraph-capture-sizes with ascending
#                          positive per-rank request counts up to the capture cap. Excludes DENSE_BS.
#   RECIPE_CUDAGRAPH_DENSE_BS default | N | max -> every batch size 1..N added to
#                          --cudagraph-capture-sizes (the list RECIPE_CUDAGRAPH_MAX_BS or the layout
#                          resolved, sorted, sizes above N kept), so a decode batch of 3, 5, 6 or 7 runs
#                          its own graph instead of padding up to the next captured size (the engine
#                          bisects the ladder, execution/forward_step.py get_batch_sizes_to_capture);
#                          max is the per-rank capture cap (RECIPE_CUDAGRAPH_MAX_BS above). N above
#                          that cap is refused (the engine would drop the sizes); named as
#                          cudagraph_dense_bs=N (N resolved) at the end of variant and variant_id
#   Agentic serving variants (InferenceX AgentX traffic: OpenAI chat with tools, thinking text and
#   Prometheus counters; every layout applies them identically, after its layout flags):
#   RECIPE_PARSERS         passthrough (default) | deepseek_v41 -> --reasoning-parser and
#                          --tool-call-parser deepseek_v41 (the gateway splits reasoning_content and
#                          tool_calls out of the DeepSeek V4.1 text; the engine defers JSON grammars past
#                          the reasoning channel: cli/_argsplit.py fans --reasoning-parser out to both,
#                          runtime/grammar/reasoning_structural_tag.py)
#   RECIPE_METRICS         off (default) | on -> --enable-metrics --metrics-host SERVER_HOST
#                          --metrics-port SERVER_PORT+1 (server_args.py --enable-metrics/--metrics-port:
#                          the engine's Prometheus /metrics, whose tokenspeed:spec_decode_* counters
#                          InferenceX's infx/results/agentic/spec_decode.py reads for acceptance)
#   RECIPE_IDLE_CONNECTION_TIMEOUT default | N -> --idle-connection-timeout-secs N for the SMG gateway
#                          (`ts serve` passes it through; SMG's default closes a keep-alive connection
#                          idle 90 s, under the gaps between turns of one AgentX session, where
#                          InferenceX's SGLang recipes raise Uvicorn's keep-alive to 900 s,
#                          SGLANG_TIMEOUT_KEEP_ALIVE)
#   RECIPE_SYNTHETIC_ACCEPTANCE off (default) | AL -> InferenceX's synthetic DSpark acceptance: the flags
#                          its AgentX planner emits for a TokenSpeed role (InferenceX
#                          inferencex-e2e/infx/srt_slurm/synthetic_acceptance.py, worker_engine ==
#                          "tokenspeed"): --synthetic-acceptance-length AL and --sampling-backend greedy
#                          (greedy verifies by exact match; a synthetic length is itself the rejection
#                          method). The planner also drops --enable-speculative-sampling and
#                          --speculative-rejection-sample-method, which no recipe here sets. AL is the
#                          mean accepted length including the target token, in
#                          [1, num_speculative_tokens + 1] = [1, 6] (server_args.py
#                          --synthetic-acceptance-length, sampling/backends/base.py). Benchmark only:
#                          the generated text is not valid output.
#   RECIPE_SESSION_AFFINITY off (default) | correlation-id | correlation-id-min-load |
#                          correlation-id-p2c-tokens; correlation-id -> --policy consistent_hashing in place of
#                          round_robin, and --routing-key-headers x-correlation-id after it: the SMG
#                          gateway keys every request carrying the same X-Correlation-ID to one
#                          attention-DP rank (its consistent-hash ring owner), so later turns of one
#                          AgentX session reach the rank that holds their prefix. SMG registers each
#                          attention-DP rank as a worker of its own (smg-project/smg#8070, in
#                          tokenspeed-smg from 1.16.0.post20261203), so --policy picks the rank:
#                          round_robin alternates ranks per request, and SMG's --grouped-dp-sticky acts
#                          only on a worker that groups ranks, so it does nothing here. consistent_hashing
#                          keeps a keyed request on its ring owner whatever its load (SMG lifts the
#                          worker-overload veto for a policy that routes by session key), where
#                          --routing-key-override drops its pin once a rank queues
#                          --worker-overload-waiting-requests. SMG reads the key only from the headers
#                          --routing-key-headers names (default x-smg-routing-key); AIPerf sends
#                          X-Correlation-ID, the stable conversation-instance id, on every request
#                          (aiperf transports/base_transports.py), with no client setting. The flags reach
#                          SMG through cli/_argsplit.py's gateway fall-through (`smg launch --help`).
#                          Refused without attention DP (--data-parallel-size > 1): one rank has nothing
#                          to keep. Off keeps round_robin, which spreads requests evenly over the ranks.
#                          correlation-id-min-load -> --policy manual --routing-key-headers x-correlation-id
#                          --assignment-mode min_load --disable-worker-overload-protection: the same key
#                          pins a session, but a new key goes to the rank with the fewest requests in
#                          flight (SMG's assignment mode) instead of its ring owner, so the ranks' decode
#                          rows follow load, not the hash; overload protection off keeps every pin (SMG
#                          drops a manual or override pin once a rank queues
#                          --worker-overload-waiting-requests, 8 by default, and DP8 ranks queue more).
#                          correlation-id-p2c-tokens -> --policy power_of_two --power-of-two-load-metric
#                          resident_tokens:1024 --routing-key-headers x-correlation-id --routing-key-override
#                          --assignment-mode delegate --disable-worker-overload-protection: SMG's sticky-session
#                          override pins every key, and a new key goes where power_of_two sends it: the one
#                          of two ranks holding fewer resident context tokens (plus 1,024 a request), so the
#                          placement follows the ranks' decode context, not their request count.
#   Scheduler variants (how a prompt's prefill rounds share the engine with running decodes; every
#   layout applies them identically, after its layout flags, inserted after --chunked-prefill-size's
#   value). Each is an engine ServerArgs flag (server_args.py add_cli_args), so `ts serve` routes it to
#   the engine only (cli/_argsplit.py: a flag prepare_server_args accepts). Unset (the default) adds no
#   flag, so the server's own default holds and the argv is unchanged; a set value is named in variant
#   and variant_id (key=value, earlier ids unchanged). 0, the server's "off", is refused (leave the
#   variable unset); every recipe here runs --disaggregation-mode null, which the interval flags need
#   (ServerArgs.validate, validate_prefill_delay):
#   RECIPE_MIXED_BATCH     off (default) | on -> --enable-mixed-batch (store_true, default False):
#                          prefill and decode requests in one round. The server refuses it only with
#                          query-context parallelism, V4.1 KVP and draft trees (server_args.py
#                          validate_qcp, _validate_tree_speculation;
#                          layers/attention/configs/deepseek_v41.py), which no recipe here sets
#                          (--speculative-eagle-topk 1)
#   RECIPE_PREFILL_DECODE_MIN_INTERVAL default | N -> --prefill-decode-min-interval N (int, default
#                          0 = off): at least N decode rounds after every round that runs a prefill
#                          chunk, so a long prompt's chunks alternate with decode rounds instead of
#                          holding every decode back to back
#   RECIPE_PREFILL_DECODE_INTERVAL default | N -> --prefill-decode-interval N (int, default 0 = off):
#                          N decode rounds owed after each prefill round, no prompt held back more than
#                          N decode rounds in total
#   RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS default | M -> --max-consecutive-prefill-rounds M (int,
#                          default 0 = unbounded): the most back-to-back prefill rounds an overdue prompt
#                          may suspend the interval for; refused without RECIPE_PREFILL_DECODE_INTERVAL
#                          (ServerArgs.validate)
#   RECIPE_PREFILL_INTERVAL_MIN_DECODING default | N (toolkit port only) -> --prefill-interval-min-decoding N
#                          (int, server default 0 = always owed): the decode interval is owed only while at least N
#                          requests are ready to decode; below it the round cap still ends a run of prefill rounds
#                          that hold a decode back. Refused without RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS (the server
#                          refuses it without --max-consecutive-prefill-rounds, ServerArgs.validate). Named
#                          prefill_interval_min_decoding=N after max_consecutive_prefill_rounds
#   RECIPE_PREFILL_ATTEMPT_INTERVAL default | R, RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL default | R2 ->
#                          --prefill-attempt-interval R --prefill-any-attempt-interval R2 (int, default
#                          None = prefill planned every round): the attention-DP prefill-delay gate
#                          (docs/design/prefill-delay.md), ALL point every R rounds, ANY point every R2.
#                          Set together, R2 >= R; refused with either RECIPE_PREFILL_DECODE_* interval
#                          (ServerArgs.validate_prefill_delay, prefill_delay)
#   RECIPE_PREFILL_SINGLE_ROUND off (default) | on -> --prefill-single-round (store_true, default
#                          False): one prefill round per gate window; needs the two attempt intervals
#                          (ServerArgs.prefill_delay). These three gate variables are refused without
#                          attention DP (--data-parallel-size > 1): without a DP group only the gate's
#                          batching effect remains (prefill-delay.md section 3)
#   RECIPE_PREFILL_CHUNK_BALANCE default | ALPHA | ALPHA:KEEP (toolkit port only) -> --prefill-chunk-balance
#                          VALUE (server default: off): at the gate's prefill rounds each rank's prompt chunk is
#                          capped at ALPHA x the round's mean chunk, the rest carried to the next prefill pass,
#                          oldest first; :KEEP holds no token back more than KEEP passes (candidate S1 of
#                          dsv41-mi355-dep8-catch-up-vllm, request r2-s1; batch_log.py itl-budget --hold-replay's
#                          /ALPHA[:KEEP] replays it). ALPHA a decimal > 1, KEEP a whole number. Like
#                          RECIPE_PREFILL_SINGLE_ROUND it needs the gate (RECIPE_PREFILL_ATTEMPT_INTERVAL and
#                          RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL) and is refused with a --disaggregation-mode other
#                          than null (the server refuses it in both cases). Named prefill_chunk_balance=VALUE after
#                          the gate's items
#   RECIPE_PREFILL_HOLD_MS default | MS | MS@FLOOR (toolkit port only) -> --prefill-hold-ms VALUE (server default:
#                          off): a time hold at the attention-DP prefill-delay gate, which opens a prefill window only
#                          when at least FLOOR rounds and MS of the DP group's time have passed since the last prefill
#                          round, so the windows come at an even spacing instead of a spread one (candidate S5 of
#                          dsv41-mi355-dep8-catch-up-vllm, request r2-s5; batch_log.py itl-budget --hold-replay
#                          LABEL=MS@FLOOR replays it). MS a decimal >= 0, FLOOR a whole number > 0 (the server's
#                          default 1). Like RECIPE_PREFILL_CHUNK_BALANCE it needs the gate (RECIPE_PREFILL_ATTEMPT_INTERVAL
#                          and RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL turn it on; with the hold their values no longer time a
#                          window) and is refused without attention DP (--data-parallel-size > 1) and with a
#                          --disaggregation-mode other than null, as the server refuses it (TokenSpeed 6806fcab,
#                          ServerArgs.prefill_hold_setting). Its flag follows the gate's flags and
#                          --prefill-chunk-balance; named prefill_hold_ms=VALUE after the gate's items and
#                          prefill_chunk_balance
#   RECIPE_PREFILL_COST_HOLD off (default) | on -> --prefill-cost-hold (EXPERIMENT, needs a TokenSpeed build
#                          with synchronized learned release). DP8 EP8 Petit only. Both attempt intervals enable
#                          the gate but the policy chooses when to release. Use mixed batches, FIFO, no fixed
#                          hold, single round or chunk balance. Named prefill_cost_hold=on after the gate's items.
#   RECIPE_SHORT_PREFILL_FIRST off (default) | on -> --enable-short-prefill-first (store_true,
#                          default False): new prompts with less uncached work first, with
#                          oldest-request starvation protection
#   RECIPE_SHORT_PREFILL_AGING default | wait-rounds | none (toolkit port only) -> --short-prefill-aging X
#                          (server default bypass: the oldest prompt promoted after eight later admissions;
#                          wait-rounds: from its fourth eligible prefill round a waiting prompt ranks at no more than
#                          one chunk of work; none: no aging). Refused without RECIPE_SHORT_PREFILL_FIRST=on (the
#                          server refuses aging without short-prefill-first scheduling, ServerArgs.validate); bypass
#                          is refused as the server's default (leave the variable unset). The legacy
#                          --enable-short-prefill-first is --prefill-scheduling-policy short-prefill-first
#                          (tokenspeed-scheduler scheduler.cpp MakePrefillPolicy), so the policy flag has no variable
#                          of its own. Named short_prefill_aging=X after short_prefill_first=on
#   RECIPE_DECODE_LOG_INTERVAL default | N -> --decode-log-interval N (int, default 40): a decode
#                          batch line every N decode rounds (diagnostic; the engine reads it as u64,
#                          tokenspeed-engine/crates/ts-host BatchLogConfig decode_log_interval)
#   RECIPE_LONG_PREFILL_TOKEN_THRESHOLD default | N (toolkit port only) -> --long-prefill-token-threshold N
#                          (int, server default 0 = off): at most N prompt tokens of one request in a step while more
#                          than one request is running or waiting, applied to running requests' next chunks and to
#                          new admissions alike (vLLM's long_prefill_token_threshold; InferenceX's DeepSeek V4.1
#                          vLLM recipe serves 8192 under a 32768-token step). With N set the server's Prefill/Mix
#                          batch lines end with ", #capped-req: K" (requests the cap shortened in that step; read by
#                          tokenspeed/serving/batch_log.py step-makeup). N <= the step budget (the resolved
#                          RECIPE_PREFILL_CHUNK): a larger N never caps. Named long_prefill_threshold=N, the last
#                          scheduler item; needs a TokenSpeed build that has the flag (the server refuses it otherwise)
#   Prefill-graph variants (how a prefill round launches its forward; every layout applies them
#   identically, after its layout flags). Unset (the default) keeps the baseline's
#   --disable-prefill-graph, so the argv is unchanged; a set value is named in variant and variant_id
#   (key=value, after the scheduler variants, earlier ids unchanged):
#   RECIPE_PREFILL_GRAPH   off (default) | on -> drops --disable-prefill-graph: an extend forward of at
#                          most the largest token bucket replays TokenSpeed's breakable prefill CUDA graph,
#                          padded up to the next captured bucket, and larger forwards run eager
#                          (execution/prefill_graph.py get_prefill_token_buckets). Under attention DP
#                          (--data-parallel-size > 1) the recipe only drops the flag and refuses it without
#                          RECIPE_LANGUAGE_MODEL_ONLY=on (TokenSpeed keeps the graph off for a multimodal
#                          model under DP, execution/prefill_graph.py PrefillGraph.__init__, and V4.1 Flash
#                          is one); whether a DP prefill round then replays the graph, runs eager or the
#                          server refuses to start is decided by the TokenSpeed commit served (its
#                          PrefillGraph.__init__ and DeepseekV41Model.__init__), not by the recipe
#   RECIPE_LANGUAGE_MODEL_ONLY off (default) | on -> --language-model-only (store_true, default False):
#                          the vision encoder is not built and requests with image inputs are refused
#                          (configs/model_config.py); text-only serving (AgentX) is unchanged
#   RECIPE_PREFILL_GRAPH_MAX_TOKENS default | N -> --prefill-graph-max-tokens N, the largest captured token
#                          bucket (server default min(8192, chunked-prefill size),
#                          execution/model_executor.py _resolve_prefill_graph_max_tokens); N <= the
#                          prefill chunk; needs RECIPE_PREFILL_GRAPH=on
#   RECIPE_PREFILL_GRAPH_SIZES default | N1,N2,... -> --prefill-graph-capture-token-sizes N1 N2 ...: an
#                          explicit ladder of total new-token capacities per forward (server default: a
#                          ~12.5%-stride ladder from 16, about 56 buckets up to 8192); ascending, each <= the
#                          largest bucket, which the server always adds; needs RECIPE_PREFILL_GRAPH=on
#   Server-environment variants (no flag changes; the variable reaches every rank through the
#   server's environment, and --print-argv reports it under "env"):
#   RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM off (default); on and capture-only are refused (exit 2; on a layout
#                          without Gluon Petit with amd-tracking's reason, on a Petit layout naming the switch
#                          below): amd-tracking's on exported TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM=1
#                          (TokenSpeed 2062980e3c35304535b9c69a2c95bccf174ddbd1 "perf(dsv4): opt-in shared expert
#                          on the aux stream under Gluon Petit") and the port's capture-only also
#                          TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY=1, but no file of the TokenSpeed this
#                          campaign serves reads either (git grep PETIT_SHARED_EXPERT_AUX finds nothing at
#                          b6949c1e0b54c1a04f402c45fd9c7c79026463fe, at bf318a512e192fc01d94d84e00ee84d13675e1ab
#                          or at the baseline 4bd8be75700b1c6fe06ba5aa345dc5ec77434701): there DeepseekV4MoE forks a
#                          Gluon Petit layer's shared expert onto the auxiliary stream in every forward, eager and
#                          captured, and TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL (RECIPE_SHARED_EXPERT_SERIAL) is the
#                          switch that changes it. Both variables stay in the unset list, so the server never
#                          inherits them from a caller. The TokenSpeed commits of earlier campaigns' measured
#                          *-sharedaux layouts (serving/config/kv-capacity, e.g. f6e1f5d2a72efbe67cdfe96c34462497f435ad74)
#                          did read it: their records keep their meaning, and such a commit is served with the
#                          toolkit at 440fbdfb79f78c1cdba95f7d90efcb17fbc44959 (or amd-tracking's recipe), which
#                          still exports it.
#   RECIPE_SHARED_EXPERT_SERIAL off (default) | on -> on exports TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1:
#                          a Gluon Petit DeepSeek V4.1 MoE layer runs its shared expert on the main stream after
#                          the routed experts, eager and captured, with no auxiliary-stream fork (TokenSpeed
#                          bf318a512e192fc01d94d84e00ee84d13675e1ab "dsv41: TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL,
#                          the shared expert after Petit on one stream", deepseek_v41_moe.py
#                          shared_expert_serial_enabled: "1" serial, any other value the forked default; read
#                          when a layer is built, on Gluon Petit layers only). Refused unless the recipe's
#                          --moe-backend is gluon_petit (no other backend reads it); off unsets the variable so
#                          the server never inherits it. Named shared_expert_serial=on at the end of variant and
#                          variant_id; off adds no flag, env or variant_id item. A TokenSpeed without the commit
#                          ignores the variable (the forked order).
#   Gluon Petit fusion switches (server-environment variants like the one above; each is an opt-in
#   TokenSpeed switch read once at import, off by default, and each is refused unless the recipe's
#   --moe-backend is gluon_petit, so TP4, TP8 and every non-Petit layout cannot change; off unsets
#   the variable, so the server never inherits it). TokenSpeed commits "gluon petit: opt-in C1, read
#   the router's top-k ids/weights in place" (f303f72112982fc6cc4d24d1f368dc29da557c40), "... C5, a
#   32x128 stage-1 tile at decode counts" (cb364b2bdf756ccc0a19b8b2577e33bdce5563de, with the
#   selector), "... C5b, a 32x128 stage-2 tile" (0aea591c8cb91a1452b3a99c102d4cb30334f26a) and
#   "... C3, the post add folded into Combine" (e6eb21f0adc0a58483336e1cd4ddfbb7206d2264); on a
#   TokenSpeed without the switch the variable is ignored by the server:
#   RECIPE_PETIT_FUSE_PREP off | on -> TOKENSPEED_PETIT_FUSE_PREP=1 (C1: Petit reads the router's
#                          top-k ids and weights in place; tokenspeed-kernel ops/moe/gluon.py)
#   RECIPE_PETIT_STAGE1_N128 off | on -> TOKENSPEED_PETIT_STAGE1_N128=1 (C5: 32x128 Stage1 tile at
#                          small per-rank row counts; gluon_petit lib/moe/rocm/mega_moe.py)
#   RECIPE_PETIT_STAGE1_N128_SELECT rows (default) | experts -> experts exports
#                          TOKENSPEED_PETIT_STAGE1_N128_SELECT=experts (C5's tile chosen by the
#                          expected received experts, not the row count); needs
#                          RECIPE_PETIT_STAGE1_N128=on (TokenSpeed reads it only then)
#   RECIPE_PETIT_STAGE2_N128 off | on -> TOKENSPEED_PETIT_STAGE2_N128=1 (C5b: 32x128 Stage2 tile)
#   RECIPE_PETIT_FUSE_POST off | on -> TOKENSPEED_PETIT_FUSE_POST=1 (C3: the MoE post add folded into
#                          Petit's combine; models/deepseek_v41_moe.py; not bit-exact, gate on GSM8K)
#   RECIPE_PETIT_FUSION    none (default) | fused -> fused turns on every switch of
#                          RECIPE_PETIT_FUSED_SET below (C1 + C5 + selector + C5b + C3; the one place
#                          to drop a switch whose gate fails); a switch of the set given explicitly
#                          with another value is refused. --print-argv names the set and every
#                          switch it resolved to (variant petit_fusion and petit_* keys).
#   RECIPE_PETIT_TRACE, RECIPE_PETIT_DROP_ADMIT, RECIPE_PETIT_COMBINE_NOBARRIER (Petit's per-hop
#                          trace, C6 and C7) are refused: the TokenSpeed these recipes serve has no
#                          code for them. Their TokenSpeed variables are still unset at start.
#   Fixed server environment of the Gluon Petit backend (not a variant): a recipe whose
#   --moe-backend is gluon_petit exports TOKENSPEED_JIT_COMPILE_CHECK=off. TokenSpeed's
#   scheduler installs its JIT compile monitor unless the variable is off (default warn:
#   python/tokenspeed/runtime/utils/env.py:341, utils/jit_compile_check.py:54-67, called at
#   engine/rust_host.py:1295; TokenSpeed 4b76ebcc), and Petit's MegaMoE kernel object is not
#   JSON-serialisable by the monitor's jit cache hook, so every rank dies at the first cold
#   compile of MegaMoEStage1. Every other recipe leaves the variable as inherited
#   (its argv, env and --print-argv record are unchanged).
#   Decode monokernel variants (TokenSpeed c503fd1781bd0ced6978781699557557f44dafde and later; an earlier
#   TokenSpeed's server refuses --decode-monokernel for DeepSeek V4.1 ("no decode monokernel for ...") or
#   lacks its TP2 layout or a stage switch: serve them with a TokenSpeed that has them, its python,
#   tokenspeed-kernel/python and tokenspeed-kernel-amd/python first on PYTHONPATH). Every layout applies them
#   identically, after its layout flags; off (the default) adds no flag and exports nothing, so the argv,
#   env and variant_id are unchanged; on is named at the end of variant and variant_id (key=on, after the
#   dense-capture key). Citations: python/tokenspeed/runtime/utils/server_args.py and
#   python/tokenspeed/runtime/models/deepseek_v41_monokernel.py at that commit:
#   RECIPE_DECODE_MONOKERNEL off (default) | on -> --decode-monokernel after --draft-moe-backend's value:
#                          each decoder layer's decode or DSpark verify step of at most SERVED_MAX_ROWS = 12
#                          token rows a rank runs as the K1 + K2 persistent launches (inside the decode
#                          CUDA graph of its batch size; every other forward, prefill, mixed rounds and larger
#                          steps, keeps the regular path, forward_chain). A verify step carries 1 + 5 drafts
#                          = 6 rows a request, so the monokernel serves decode batches of 1 and 2 requests;
#                          a captured batch of 3 or more pads to 18+ rows and runs the regular graph. The
#                          draft keeps its regular layers (DRAFT_MONOKERNEL_TARGETS has no DSpark draft).
#                          The server refuses any layout but attention TP4 or TP2 over MoE TP of the same
#                          ranks with EP 1, no attention DP and no context or pipeline parallelism
#                          (server_args.py _deepseek_v41_monokernel_layout); the recipe refuses the same:
#                          --attn-tp-size 2 or 4, --moe-tp-size equal to it, --ep-size 1, no
#                          --data-parallel-size > 1 (tp2 and tp4 only)
#   RECIPE_MONOKERNEL_MOE  off (default) | on -> TOKENSPEED_DSV41_MONOKERNEL_MOE=1: the MoE (router, shared
#                          expert, routed MXFP4 experts, MoE all-reduce) chained into K2 (CHAINED_MOE, TP4
#                          and TP2)
#   RECIPE_MONOKERNEL_K2I  off (default) | on -> TOKENSPEED_DSV41_MONOKERNEL_K2I=1: the index sources' score
#                          and selection as one K2i launch (K2I)
#   RECIPE_MONOKERNEL_FUSED_ATTN off (default) | on -> TOKENSPEED_DSV41_MONOKERNEL_FUSED_ATTN=1: K2's
#                          decode-shaped attention variant (FUSED_ATTN; held to a stated tolerance, not to
#                          the regular attention's bits: gate on GSM8K)
#                          The three stage switches are read once at import by the monokernel layers only, so
#                          each is refused without RECIPE_DECODE_MONOKERNEL=on (the server would ignore it);
#                          exported in this order after every other server variable, named
#                          monokernel_moe / monokernel_k2i / monokernel_fused_attn. Off unsets the variable on
#                          start, so the server never inherits one from the caller.
#   Observability and serving-limit variants (toolkit port only; every layout applies them identically, last, after
#   its layout flags; off or default, the default, adds no flag, so the argv, env and variant_id are unchanged; a set
#   value is named at the end of variant and variant_id, after the monokernel items, except a per-run address, named
#   in variant only). Engine flags (server_args.py add_cli_args) reach the engine through `ts serve`'s argument split
#   (cli/_argsplit.py rule 7, a flag prepare_server_args accepts); gateway flags fall through to the SMG gateway
#   (rule 8). Citations: TokenSpeed 7a4ac5058ec817770c60c446fbb844bb7de45dbd (users/jerryyin/dsv41-baseline) and
#   8ff7585305fe7639c60b1eda2fa4ac7ad7623c43 (the campaign build), python/tokenspeed/runtime/utils/server_args.py
#   (lines of 7a4ac505, then 8ff75853); SMG tokenspeed-smg 1.16.0.post20261204 / 1.16.0.post20261121, smg/router_args.py:
#   RECIPE_OTLP_TRACES_ENDPOINT off (default) | http(s)://HOST:PORT/PATH -> --otlp-traces-endpoint URL
#                          --trace-sample-ratio R after --sampling-backend's value (engine; server_args.py:4983/4960,
#                          4994/4971): each finished request exported as one OTLP/HTTP JSON span by the attention-TP
#                          rank 0 of each DP rank (ts-host lib.rs TraceConfig, ts-control trace.rs), e.g. to the
#                          toolkit's serving/otlp_sink.py. Named otlp_traces=on and trace_sample_ratio=R in variant
#                          and variant_id, the URL (a per-run port) as otlp_traces_endpoint in variant only
#   RECIPE_TRACE_SAMPLE_RATIO default (1 with an endpoint) | R in (0, 1] -> the ratio above (a share of requests by a
#                          hash of the rid, trace.rs). Refused without RECIPE_OTLP_TRACES_ENDPOINT, and 0 (the
#                          host builds no publisher at 0 and traces nothing, ts-host lib.rs)
#   RECIPE_LOG_REQUEST_STATS off (default) | on -> --enable-log-request-stats after --sampling-backend's value
#                          (engine; server_args.py:4914/4891): one per-request summary line at each finish or abort,
#                          measured on the host. Named log_request_stats=on
#   RECIPE_NVTX            off (default) | on -> --enable-nvtx after --sampling-backend's value (engine;
#                          server_args.py --enable-nvtx, execution/factory.py set_nvtx_enabled): TokenSpeed's
#                          nvtx_range host ranges (round_execute, execute_forward_op, forward_step, target_forward,
#                          drafter:dspark, ...), on ROCm as ROCTx ranges that `rocprofv3 --marker-trace` records
#                          (TokenSpeed "feat(profiling): nvtx_range emits ROCTx ranges on ROCm"; before it the
#                          flag is a no-op on ROCm). The server never inherits TOKENSPEED_NVTX from the caller,
#                          on or off. Named nvtx=on
#   RECIPE_MEMORY_LOG      off (default) | on -> --memory-log after --sampling-backend's value (engine; TokenSpeed
#                          "feat(memory): per-step device-memory records and a pre-abort watchdog",
#                          execution/memory_delta.py StepMemoryLog): one `MemoryStep:` record a forward step a rank
#                          (allocator allocated/reserved and their peaks since the previous record, driver-used bytes,
#                          retries, OOMs, segments, largest free cached block, the step's kind and size) and one
#                          `MemoryStatic:` record a rank when serving begins; read by the toolkit's
#                          tokenspeed/serving/batch_log.py memory. A TokenSpeed without the commit refuses the flag.
#                          Named memory_log=on
#   RECIPE_MEMORY_LOG_LARGEST_FREE default (the engine's 50) | N >= 0 -> --memory-log-largest-free-interval N after
#                          --memory-log: the largest free cached block read from an allocator snapshot every Nth record
#                          (0 never). Refused without RECIPE_MEMORY_LOG=on. Named memory_log_largest_free=N
#   RECIPE_MEMORY_WATCHDOG_GIB off (default) | G > 0 -> --memory-watchdog-gib G --memory-watchdog-dir DIR after
#                          --sampling-backend's value (engine; MemoryWatchdog): every rank records the allocator's
#                          memory history from startup and a thread polls free device memory (every 25 ms), dumping
#                          the history (*.pickle), memory_stats() and the last step records (*.json) to DIR below G GiB
#                          free, rate-limited (the first crossing, then every 120 s or a further 1 GiB drop, at most
#                          32 dumps, 4 file sets kept a rank). Named memory_watchdog_gib=G; DIR in variant only
#   RECIPE_MEMORY_WATCHDOG_DIR (required with RECIPE_MEMORY_WATCHDOG_GIB, refused without) an absolute directory, e.g.
#                          <run dir>/memory-watchdog (the server's working directory is the caller's, not the run
#                          directory). Named memory_watchdog_dir in variant only
#   RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S default (120) | S > 0 -> --memory-watchdog-min-interval-s S after the
#                          watchdog's flags: seconds between dumps while free memory stays low. Refused without
#                          RECIPE_MEMORY_WATCHDOG_GIB. Named memory_watchdog_min_interval_s=S
#   RECIPE_MEMORY_WATCHDOG_HISTORY default (python: each allocation's Python stack, the last 100,000 events) |
#                          python | all | off -> --memory-watchdog-history-stacks python|all, or for off
#                          --memory-watchdog-history-entries 0 (no history: dumps hold the segments, not who allocated
#                          them, and allocations pay nothing), after the watchdog's flags. Recording a stack costs every
#                          allocation (eager prefill steps make thousands). Refused without RECIPE_MEMORY_WATCHDOG_GIB.
#                          Named memory_watchdog_history=V
#   RECIPE_KVSTORE         off (default: the baseline's --disable-kvstore --kvstore-ratio 0) | R > 0 -> drops
#                          --disable-kvstore and sets --kvstore-ratio R (engine; server_args.py:4519-4530/4490-4501,
#                          _handle_kvstore: KVStore Host L2 on, R host LCM blocks per device block, capped to the
#                          node's available host memory). Named kvstore=R
#   RECIPE_SEED            default | N -> --seed N (unsigned 32-bit engine seed, including zero)
#   RECIPE_TRUST_REMOTE_CODE on (default) | off -> off removes --trust-remote-code from engine and gateway
#   RECIPE_ENGINE_STARTUP_TIMEOUT default | N -> --engine-startup-timeout N (seconds to engine readiness)
#   RECIPE_WORKER_STARTUP_TIMEOUT_SECS default | N -> --worker-startup-timeout-secs N (gateway worker wait)
#   RECIPE_MAX_CONCURRENT_REQUESTS default | N -> --max-concurrent-requests N (gateway admission permits)
#   RECIPE_RATE_LIMIT_TOKENS_PER_SECOND default | N -> --rate-limit-tokens-per-second N (requests/s)
#   RECIPE_RETRACTION_SNAPSHOT_RATIO default (engine sizing) | 0 -> --retraction-snapshot-ratio 0 after
#                          --kvstore-ratio. Disables the pinned host snapshot pool independently of KVStore.
#                          Under capacity pressure the engine aborts the victim (TokenSpeed d59ca2b9,
#                          server_args.py retraction_snapshot_pool_disabled). Empty values are refused.
#                          Named retraction_snapshot_ratio=0
#   RECIPE_REQUEST_TIMEOUT_SECS default (SMG's 1800 s, router_args.py:686/664) | N -> --request-timeout-secs N after
#                          --policy's value (gateway; router_args.py:2378/2267: the body read and each attempt at a
#                          worker, 504 past it). Named request_timeout_secs=N
#   RECIPE_DISABLE_RETRIES off (default) | on -> --disable-retries after --policy's value (gateway;
#                          router_args.py:2655/2544, SMG's own default False, :436/425). Named disable_retries=on.
#                          `ts serve` already appends --disable-retries to the gateway's argv when it is absent
#                          (cli/serve_smg.py _DEFAULT_SMG_DISABLE_FLAGS, _gateway_args_with_smg_disable_defaults,
#                          lines 114-118 and 239-261 in both builds), so on these builds on only states it in the argv
#                          and the record; retries are off either way
#   RECIPE_DIST_INIT_ADDR  default | HOST:PORT -> --dist-init-addr HOST:PORT (engine; server_args.py:5206/5170): its
#                          PORT is the torch.distributed TCP store (execution/distributed_initializer.py:203-204,
#                          tcp://dist_init_addr) and the engine's control ports derive from it (PortArgs.init_new,
#                          server_args.py:6854-6944/6810-6900: the cluster PORT .. PORT + max(6, DP + 4), DP the
#                          attention-DP size; a busy cluster moves up by 10), so a job can keep them in its own port
#                          block. An attention-DP layout's --dist-init-addr takes it in place of
#                          DIST_INIT_ADDR; a layout without attention DP gets it after --attn-tp-size's value (without
#                          it the engine derives them from its own random --port, PortArgs.init_new). The NCCL port
#                          (--port + rand(100, 1000)) stays the engine's. Named dist_init_addr in variant only
#   Expert-placement variants (toolkit port only; the Gluon Petit layouts, whose DeepSeek V4.1 MoE takes a static
#   permutation of its 384 experts over the EP ranks: TokenSpeed's "serve a static expert permutation under Gluon
#   Petit", and for the per-step-kind counts "count the expert load of decode-only and prefill-carrying steps
#   apart"; a TokenSpeed without them refuses either flag set under Gluon Petit). Applied last; off (the default)
#   adds no flag, so the argv, env and variant_id are unchanged; a set value is named at the end of variant and
#   variant_id:
#   RECIPE_EXPERT_LOAD_RECORD off (default) | on -> --expert-distribution-recorder-mode stat (per-layer, per-expert
#                          routed-row counters; an EXPERT_LOAD profile, the gateway's POST /start_profile
#                          {"activities": ["EXPERT_LOAD"], "output_dir": DIR} then /stop_profile, writes one
#                          *.expert-load.pt a rank; with the step-kind commit each record also holds the
#                          counts of decode-only and prefill-carrying steps apart, logical_count_by_step_kind,
#                          and a DSpark draft's record goes beside it as *.draft-expert-load.pt). Named
#                          expert_load_record=on
#   RECIPE_EXPERT_PLACEMENT trivial (default) | FILE.pt -> --init-expert-location FILE.pt: a pinned permutation
#                          (physical_to_logical_map, `tokenspeed expert-placement --records DIR --algorithm
#                          vector_lpt --objectives 2d --out FILE.pt`, decode and prefill load as two objectives;
#                          deepseek_refined plans the total). Named expert_placement=sha256:<the file's SHA-256>
#                          (the path is per host)
#   RECIPE_EP_REDUNDANT_EXPERTS off (default) | N -> --ep-num-redundant-experts N: the placement holds N redundant
#                          experts (replicas of hot experts; `tokenspeed expert-placement ... --redundant-experts N
#                          --out FILE.pt`), so it needs RECIPE_EXPERT_PLACEMENT, a plan of that many more slots,
#                          unless RECIPE_EPLB=on: live rebalancing may start from TokenSpeed's own trivial placement
#                          of the E + N slots (no --init-expert-location: ExpertLocationMetadata.init_trivial, slot p
#                          holding expert p mod E, so experts 0..N-1 get a second slot on the last ranks) and moves
#                          the slots by its first committed plan.
#                          Gluon Petit serves 32 at EP8 (416 slots; under a static placement each route takes a
#                          replica by vLLM's per-route hash, under RECIPE_EPLB=on by main's per-row hash in the
#                          routing launch, or by the per-route hash again with RECIPE_EPLB_ROUTE_HASH=on) on a
#                          TokenSpeed whose Gluon Petit serves replicas; any other count or tree refuses it at start.
#                          It costs device memory the KV pool loses (N / EP more experts a rank and layer). Named
#                          ep_redundant_experts=N
#   RECIPE_DRAFT_EXPERT_PLACEMENT trivial (default) | FILE.pt -> --init-draft-expert-location FILE.pt: the DSpark
#                          draft's own pinned permutation of its 128 experts over its 3 MoE layers
#                          (physical_to_logical_map [3, 128], `tokenspeed expert-placement --records
#                          <the 8 *.draft-expert-load.pt files> --algorithm vector_lpt --objectives 2d --out FILE.pt`;
#                          TokenSpeed "--init-draft-expert-location pins a DSpark draft's placement", a TokenSpeed
#                          without it refuses the flag as unknown). Named draft_expert_placement=sha256:<the file's
#                          SHA-256>, after the target's items. Beside RECIPE_EP_REDUNDANT_EXPERTS it needs a TokenSpeed
#                          whose draft placement keeps its own 128 slots while the target holds the redundant ones
#                          ("a DSpark draft plan beside the target's redundant experts"); an older tree refuses
#                          --init-draft-expert-location with --ep-num-redundant-experts at start
#   RECIPE_EPLB off (default) | on -> live expert rebalancing (TokenSpeed main's --enable-eplb, bool, default False;
#                          its checks, server_args.py validate_expert_placement_options at main 2e9b2d76: it needs
#                          --expert-distribution-recorder-mode stat, a static --ep-dispatch-algorithm and
#                          --eplb-rebalance-num-iterations N > 0, and refuses any --eplb-* option without it):
#                          --expert-distribution-recorder-mode stat (once, also with RECIPE_EXPERT_LOAD_RECORD=on),
#                          --enable-eplb, the options below, and the explicit draft choice --no-eplb-balance-draft
#                          (--eplb-balance-draft with RECIPE_EPLB_BALANCE_DRAFT=on; main's flag is a
#                          BooleanOptionalAction, default None, required with --enable-eplb when the draft supports
#                          online placement). RECIPE_EXPERT_PLACEMENT stays the seed placement (--init-expert-location
#                          seeds the first placement). A TokenSpeed whose Gluon Petit does not take live rebalancing
#                          (main at 2e9b2d76: layers/moe/expert.py refuses enable_eplb under Petit) refuses it at
#                          start. Named eplb=on
#   RECIPE_EPLB_INTERVAL N -> --eplb-rebalance-num-iterations N (int, default None: required with --enable-eplb;
#                          forwards between two load snapshots, real and DP-idle forwards both count). Needed with
#                          RECIPE_EPLB=on. Named eplb_interval=N
#   RECIPE_EPLB_WINDOW default | W -> --eplb-window-size W (int, default None = the full interval; the last W forwards
#                          of each interval are sampled, 1 <= W <= N). Named eplb_window=W
#   RECIPE_EPLB_LAYERS_PER_CHUNK default | L -> --eplb-rebalance-layers-per-chunk L (int, default None = min(8, the
#                          target's MoE layers); MoE layers moved per scheduling round, L >= 1). Named
#                          eplb_layers_per_chunk=L
#   RECIPE_EPLB_ALGORITHM auto (default) | deepseek | deepseek_hierarchical | vector_lpt -> --eplb-algorithm A (str,
#                          default "auto": the planner of the snapshot's load, ts-control eplb/algorithm.rs
#                          Algorithm::resolve; auto is hierarchical when the model's expert groups divide over the
#                          nodes; vector_lpt, the two-goal planner (decode-only and prefill-carrying steps' loads
#                          apart, per GPU the larger of the two normalised loads), only on a TokenSpeed with
#                          dsv41-mi355-dep8-rebuild-on-main r2-eplb-dev2's series, compiled engine reinstalled: main's
#                          refuses it at startup). Named eplb_algorithm=A
#   RECIPE_EPLB_BALANCE_DRAFT off (default) | on -> --eplb-balance-draft in place of --no-eplb-balance-draft (the
#                          DSpark draft gets its own redundant slots, staging buffer and chunks). Named
#                          eplb_balance_draft=on
#   RECIPE_EPLB_ROUTE_HASH off (default) | on -> on exports TOKENSPEED_PETIT_EPLB_ROUTE_HASH=1 in the server's
#                          environment (every rank inherits it): the replica choice under live rebalancing. A
#                          TokenSpeed that carries that switch (the dsv41-mi355-dep8-rebuild-on-main branch from
#                          21d9403979d30da448d5f9febd69e0c8e6ff8a42 "dsv41 Petit EPLB: TOKENSPEED_PETIT_EPLB_ROUTE_HASH,
#                          the per-route hashed replica under live rebalancing"; at
#                          cad14b96420eb3f76a4b7f73ae1844886f58343c python/tokenspeed/runtime/utils/env.py:461
#                          TOKENSPEED_PETIT_EPLB_ROUTE_HASH = EnvBool(False), read when a layer is built,
#                          python/tokenspeed/runtime/models/deepseek_v41_moe.py:570 DeepseekV4MoE.__init__, only on a
#                          Gluon Petit layer under --enable-eplb) gives each such layer petit_eplb_route_hash: every
#                          route takes a replica of the live placement by PR 3's per-route hash
#                          (dispatch_topk_ids_hashed, vLLM's, as a static placement with replicas does) instead of
#                          main's per-row hash (dispatch_topk_ids_eplb, row t of source rank r taking column
#                          ((t + r) * 2654435769) mod 2^32 mod copies), and is counted once at that slot
#                          (_forward_routed_experts). Without it such a TokenSpeed keeps main's per-row hash; a
#                          TokenSpeed without the switch (main) ignores the variable. Needs RECIPE_EPLB=on: refused
#                          without it (TokenSpeed reads the switch only under --enable-eplb). Without
#                          RECIPE_EP_REDUNDANT_EXPERTS every expert has one slot and both hashes choose it. Adds no
#                          flag. Named eplb_route_hash=on after the other RECIPE_EPLB_* items; off adds nothing. Off
#                          refuses TOKENSPEED_PETIT_EPLB_ROUTE_HASH in the caller's environment (set
#                          RECIPE_EPLB_ROUTE_HASH=on instead, or unset it), so the record names every rank's replica
#                          choice. Which TokenSpeed commits read TOKENSPEED_PETIT_EPLB_ROUTE_HASH: the
#                          dsv41-mi355-dep8-rebuild-on-main branch from 21d9403979d30da448d5f9febd69e0c8e6ff8a42 through
#                          bea2a7bf2dce0bf3fc81256ca67d3de0370b1049 (a937d3a1d2cf632283240fd1bf2567a9f81573a4, the
#                          branch before the dispatch rework, among them), and no other: the rework's
#                          29e021475bfcea59750883656b0b6b42ba65b828 "dsv41 Petit EPLB: the per-route hash is Gluon
#                          Petit's only replica choice under --enable-eplb" makes the per-route hash the only choice
#                          under --enable-eplb and drops the switch, so from it on the variable exports a name nothing
#                          reads (on and off serve the same replica choice there: leave it unset); main never read it.
#                          Kept for the commits that read it: every emission made with it re-emits unchanged at its
#                          pinned toolkit commit
#   RECIPE_EPLB_MIN_BALANCE_GAIN default | G -> --eplb-min-balance-gain G after the draft's flag
#                          (--no-eplb-balance-draft or --eplb-balance-draft): a layer takes its replanned row only when
#                          that lowers its expected busiest/mean rank load on the sampled window (the planner's
#                          objectives) by more than G; the other layers keep their live rows and move nothing (rank 0
#                          logs "Expert rebalance <model>: K of L layers keep their live rows"). Default (unset): every
#                          replan is committed. A TokenSpeed that carries the flag (the dsv41-mi355-dep8-rebuild-on-main
#                          branch from 55dde97d11fde3576e482bf0979837e8e9f54665 "dsv41 EPLB: --eplb-min-balance-gain,
#                          a live replan moves only the layers it balances better"; at
#                          523e2827d36e17ce757a9d9a8e47bd232387631d
#                          python/tokenspeed/runtime/utils/server_args.py:724 eplb_min_balance_gain: float | None =
#                          None, :5706 --eplb-min-balance-gain type=float, :4039 refused unless a finite number >= 0,
#                          :4063 refused without --enable-eplb) takes it; main (2e9b2d76) has no such flag and refuses it
#                          at start. G is a decimal >= 0 (digits and an optional fraction: 0.02, 0.01, 0); any other
#                          value is refused. Needs RECIPE_EPLB=on: refused without it. Named eplb_min_gain=G after the
#                          other RECIPE_EPLB_* items (eplb_route_hash=on included); default adds nothing
#   RECIPE_EPLB_STEADY_STRIDE default | N -> N (an integer >= 2) exports TOKENSPEED_EPLB_STEADY_STRIDE=N in the
#                          server's environment (every rank inherits it): after the first 12 live rebalances
#                          (STEADY_AFTER_REBALANCES) only every N-th is planned and moved, the others declined with no
#                          counter read, no move and no host wait, so the plan that is served counts every forward since
#                          the last planned one (an interval of N x RECIPE_EPLB_INTERVAL once the placement has
#                          converged, the first 12 at RECIPE_EPLB_INTERVAL). A TokenSpeed that carries the switch
#                          (dsv41-mi355-dep8-catch-up-vllm r3-e1's diff: python/tokenspeed/runtime/utils/env.py
#                          TOKENSPEED_EPLB_STEADY_STRIDE = EnvInt(0), read once by
#                          python/tokenspeed/runtime/moe/expert_location_updater.py ExpertLocationUpdater) takes it; one
#                          without it ignores the variable. Needs RECIPE_EPLB=on: refused without it, and any value but
#                          default or an integer >= 2 is refused. Adds no flag. Named eplb_steady_stride=N after every
#                          other RECIPE_EPLB_* item (eplb_min_gain=G included); default adds nothing. The server never
#                          inherits TOKENSPEED_EPLB_STEADY_STRIDE from the caller (RECIPE_UNSET_ENV)
#                          Every RECIPE_EPLB_* item follows the placement items above, in this order; a
#                          RECIPE_EPLB_* other than its default without RECIPE_EPLB=on is refused, as TokenSpeed
#                          refuses the flags without --enable-eplb.
#                          Any of them adds --ep-dispatch-algorithm static (TokenSpeed requires an explicit algorithm
#                          with a placement and DeepSeek V4 takes static only), all after --ep-size's value; refused
#                          unless the recipe's --moe-backend is gluon_petit
#   Petit sub-batch variant (toolkit port only; the Gluon Petit layouts: TokenSpeed "feat(moe): Gluon Petit splits a
#   call into sub-batches every rank agrees on" and "feat(dsv41): --gluon-petit-sub-batch-tokens serves prefill chunks
#   above Petit's capacity"; a TokenSpeed without them refuses the flag as unknown). The last flag variant; off (the default)
#   adds no flag and keeps the layout's chunk bound, so the argv, env and variant_id are unchanged; a set value is
#   named at the end of variant and variant_id:
#   RECIPE_PETIT_SUB_BATCH off (default) | N -> --gluon-petit-sub-batch-tokens N after --all2all-backend's value: each
#                          MoE layer's Petit call runs as calls of at most N tokens a rank (every rank as many as the
#                          rank with the most tokens needs), and Petit's capacity is sized for N, so RECIPE_PREFILL_CHUNK
#                          may exceed the layout's bound (RECIPE_LAYOUT_MAX_PREFILL_CHUNK, 2624 at EP8), which bounds N
#                          instead. The server also refuses N below a decode step's tokens a rank (max_num_seqs / DP x
#                          6 verify rows; 1008 at RECIPE_MAX_NUM_SEQS=1344 on DP8) and prefill graphs, so the recipe
#                          refuses it with RECIPE_PREFILL_GRAPH=on and unless --moe-backend is gluon_petit. Named
#                          petit_sub_batch=N. Not pool-neutral: the chunk it admits moves the V4.1 attention reserve
#                          out of the KV pool, so serving/config/kv-capacity's pool_neutral_recipe_env leaves it in
#                          the layout match and a job with it reads its own layout's entry (none until one is measured)
#   Rank host variants (toolkit port only; server-environment variants: no flag changes, the variable reaches every
#   rank through the server's environment, --print-argv reports it under "env", and off unsets it, so the server
#   never inherits it from the caller). On a TokenSpeed without the switch the variable is ignored by the server:
#   RECIPE_NUMA_AFFINITY   off (default) | on -> TOKENSPEED_ROCM_NUMA_AFFINITY=1: each AMD rank pins every thread to
#                          its GPU's NUMA-local CPUs (sysfs PCI numa_node / local_cpulist) at distributed init, before
#                          the model and its Engram host tables are built, so the tables are faulted in on the GPU's
#                          node (TokenSpeed utils/common.py _set_rocm_numa_cpu_affinity, "feat(amd): opt-in NUMA-local
#                          CPU affinity for ROCm ranks"). Named numa_affinity=on
#   RECIPE_GC_YOUNG_INTERVAL off (default) | N -> TOKENSPEED_GC_YOUNG_INTERVAL=N: every rank collects Python's young
#                          garbage generations every N forwarded rounds, in the same round, and CPython's own young
#                          collections are held off by a generation-0 threshold of 100,000 (TokenSpeed
#                          engine/gc_hooks.py, "perf(engine): opt-in young-generation collections in the same round on
#                          every rank"). Named gc_young_interval=N
#   RECIPE_GC_GEN0_THRESHOLD default | N -> TOKENSPEED_GC_GEN0_THRESHOLD=N: the generation-0 threshold while serving
#                          (default: CPython's 700, or 100,000 with RECIPE_GC_YOUNG_INTERVAL); alone it raises the
#                          threshold and leaves the collections automatic. Named gc_gen0_threshold=N
#   Selected-attention kernel variant (toolkit port only; a server-environment variant like the rank host variants,
#   on every layout, all DeepSeek V4.1: no flag changes, --print-argv reports it under "env", and off unsets it, so
#   the server never inherits it from the caller; on a TokenSpeed without the switch the variable is ignored):
#   RECIPE_SELECTED_WAVES  off (default) | on -> TOKENSPEED_DSV41_SELECTED_WAVES=1: every rank's DeepSeek V4.1
#                          decode selected attention on gfx950 launches the eight-wave DMA-ring kernel in place of
#                          the four-wave one wherever selected_waves_plan admits the shape (whole 64-head blocks, at
#                          most 256 SWA and 1024 global slots a row; other shapes keep the four-wave kernel); read
#                          once at import (TokenSpeed tokenspeed-kernel-amd ops/gfx950/attention/dsv41/selected.py
#                          and selected_waves.py, "feat(dsv41): opt-in eight-wave gfx950 selected attention with a
#                          DMA ring"). Named selected_waves=on, after the host variants. Which TokenSpeed commits read
#                          TOKENSPEED_DSV41_SELECTED_WAVES: the throughput and C=1024 campaigns' branches from that
#                          commit on (users/jerryyin/dsv41-dep8-top3, users/jerryyin/dsv41-dep8-token-time) and the
#                          dsv41-mi355-dep8-rebuild-on-main branch from 130429571e63a6ecde622eee2133247381062f18
#                          "perf(dsv41): the eight-wave gfx950 selected attention, BF16 and FP8 modes, behind switches"
#                          through 9ae0f942cea72d697c749af3ae0aa3006ed5413b (a937d3a1 among them); not main, and not
#                          the dispatch rework from 58b0f3e37f03f7a005c3898886ee915441b76050 "dsv41 attention: fold FP8
#                          attention's sub-switches, drop the losing modes", where the E4M3 rows alone choose the
#                          eight-wave FP8 kernel (FP8_ATTENTION_REGIONS, forced by TOKENSPEED_DSV41_KV_E4M3 through
#                          RECIPE_KV_E4M3) and the variable exports a name nothing reads. Kept for the commits that
#                          read it
#   Indexer balance variants (toolkit port only; server-environment variants like the selected-attention one, on
#   every layout: no flag changes, --print-argv reports them under "env", and off unsets them, so the server never
#   inherits them from the caller; on a TokenSpeed without the switches the variables are ignored):
#   RECIPE_INDEX_BALANCED_SELECT off (default) | on -> TOKENSPEED_DSV41_INDEX_BALANCED_SELECT=1: every rank's gfx950
#                          CSA2 row select cuts a Full tile's decode and verify rows (each reading its own request's
#                          history) into ceil(1024 / rows) column slices of their own live widths (at most 16), so a
#                          launch no longer lasts as long as its widest row; same ids, order, ties and lengths. Read
#                          once at import (TokenSpeed tokenspeed-kernel-amd ops/gfx950/attention/dsv41/indexer.py,
#                          "perf(dsv41): opt-in balanced gfx950 CSA2 row selection for decode rows"). Named
#                          index_balanced_select=on, after selected_waves
#   RECIPE_INDEX_BALANCED_SCORE off (default) | on -> TOKENSPEED_DSV41_INDEX_BALANCED_SCORE=1: every rank's gfx950
#                          per-row CSA2 scorer sizes a decode tile's Full grid for 32,768 CTAs (twice the default),
#                          so the widest row's last CTAs wait half as long; the same logits bits. Read once at import
#                          (same file, "perf(dsv41): opt-in balanced gfx950 CSA2 Full scoring for decode rows").
#                          Named index_balanced_score=on, after index_balanced_select
#   KV row format variant (toolkit port only; a server-environment variant on every layout: no flag changes,
#   --print-argv reports it under "env"):
#   RECIPE_KV_E4M3         off (default) | on | v41: the SWA and global KV row format, read once at server start
#                          (the format sizes the cache). TokenSpeed
#                          python/tokenspeed/runtime/layers/attention/configs/deepseek_v41.py v41_e4m3_cache_format.
#                          off adds nothing, so the served TokenSpeed's own default holds: since "perf(dsv41): E4M3
#                          attention KV rows by default on gfx950 at attention DP 8 with MoE EP 8"
#                          (3dbf41a9db1b4a14196f8a38b7013bb4eac2b3f5, v41_kv_e4m3_default_layout) the E4M3 rows on
#                          gfx950 at DP8/EP8 (dp8ep8-petit) and the V4.1 rows elsewhere; before it, the V4.1 rows;
#                          on the rebuilt branch with FP8 attention by default ("dsv41 attention: FP8 attention
#                          region table and its forcing switch", FP8_ATTENTION_REGIONS) the E4M3 rows on gfx950
#                          wherever a rank attends at least 64 query heads without KV parallelism (dp8ep8-petit and
#                          dp4ep4-petit; not tp2ep1 or dp2tp2, 32 heads a rank) and the V4.1 rows elsewhere.
#                          TokenSpeed sizes the pool from the rows it resolves (the recipe computes no pool), so
#                          off needs no change there; a KV-capacity entry binds to its TokenSpeed commits, and a
#                          tree whose default changed is another commit range.
#                          on -> TOKENSPEED_DSV41_KV_E4M3=1: the E4M3 rows on every layout, 512 E4M3 codes at unit
#                          scale (vLLM's per-tensor FP8 rows) in place of the V4.1 rows: a global token costs 1,480
#                          parent bytes instead of 920 with DSpark, so the same pool holds about 38 % fewer tokens
#                          (DP8 C=1024: token_capacity 92,487,680 a rank against 148,467,840); "feat(dsv41): opt-in
#                          E4M3 unit-scale attention KV rows (TOKENSPEED_DSV41_KV_E4M3=1)"
#                          (ea43704e0e0e229b803a32ac6ca295496a9478ef); the server refuses it off gfx950 and with KV
#                          parallelism; a TokenSpeed without the commit ignores it.
#                          v41 -> TOKENSPEED_DSV41_KV_E4M3=0: the V4.1 rows on every layout, the E4M3 default's off
#                          switch (any value other than 1 keeps the V4.1 rows; a TokenSpeed without the variable
#                          serves them anyway), so at DP8/EP8 on gfx950 the same pool holds about 60 % more tokens.
#                          Not pool-neutral, so it is a RECIPE_* variable: the KV-capacity table
#                          (serving/config/kv-capacity) keys on recipe_env. off with TOKENSPEED_DSV41_KV_E4M3 in the
#                          caller's environment is refused (set RECIPE_KV_E4M3=on or v41 instead), so a job's own
#                          environment cannot change the pool behind a recipe_env that does not say so. Named
#                          kv_e4m3=on or kv_e4m3=v41, after the indexer balance variants. From the dispatch rework's
#                          9ae0f942cea72d697c749af3ae0aa3006ed5413b "dsv41 attention: FP8 attention region table and its
#                          forcing switch" on, TOKENSPEED_DSV41_KV_E4M3 is FP8 attention's forcing switch, not only the
#                          row format: on (=1) forces the E4M3 rows, the FP8 prefill workspace and the eight-wave FP8
#                          decode on every layout (a server off gfx950 or with KV parallelism refuses to start), v41
#                          (=0) forces main's V4.1 rows and BF16 attention everywhere, and off serves the region's
#                          default (the E4M3 rows and FP8 attention at DP8/EP8, above) with nothing set
#   Device-memory variants (toolkit port only; on every layout; named last, in this order):
#   RECIPE_GPU_MEMORY_UTILIZATION default | F -> --gpu-memory-utilization F in place of the baseline's 0.9: the
#                          fraction of each GPU's memory the server may take, model weights and KV pool included,
#                          so a lower F leaves the rest for transients (a large prefill chunk's activations,
#                          kernel scratch) and shrinks the KV pool (server_args.py --gpu-memory-utilization). F is
#                          a decimal in (0, 1), written 0.NN (for example 0.85); named gpu_memory_utilization=F,
#                          last. A KV-capacity table entry measured at 0.9 does not hold for another F
#   RECIPE_TORCH_MEMORY_RESERVE_GIB off (default) | G > 0 -> --torch-memory-reserve-gib G after
#                          --gpu-memory-utilization's value (engine; TokenSpeed "feat(memory): --torch-memory-reserve-gib
#                          caps PyTorch's allocator below a reserve", execution/torch_memory_cap.py): once serving's static
#                          memory is in place (KV pool, workspaces, CUDA-graph pools) each rank caps PyTorch's caching
#                          allocator at the bytes it reserves then plus the free memory beyond G GiB
#                          (set_per_process_memory_fraction), so G GiB stay free for memory outside it (kernel scratch
#                          the runtime maps at dispatch, RCCL buffers). At the cap the allocator frees its cached blocks
#                          and retries, then raises an out-of-memory error instead of growing until the runtime aborts.
#                          One `TorchMemoryCap:` line a rank. Applied after the KV pool is sized, so the pool is
#                          unchanged (serving/config/kv-capacity pool_neutral_recipe_env). A TokenSpeed without the commit
#                          refuses the flag. Named torch_memory_reserve_gib=G
#   RECIPE_HSA_NO_SCRATCH_RECLAIM default (unset: ROCr's own, reclaim on) | 0 | 1 -> HSA_NO_SCRATCH_RECLAIM=V in the
#                          server's environment (no flag): read by ROCr (libhsa-runtime64); 1 keeps the scratch a queue
#                          was given for a kernel's private segment mapped once a dispatch needed it, instead of letting
#                          the runtime reclaim it and map it again at a later dispatch (which fails with
#                          HSA_STATUS_ERROR_OUT_OF_RESOURCES when the device has 0 bytes free then). vLLM's ROCm image
#                          sets 1, amd-tracking's SGLang recipe 0. Scratch kept from startup is memory the KV pool is
#                          sized beside, so not pool-neutral. default unsets it, so the server never inherits it from
#                          the caller. Named hsa_no_scratch_reclaim=V
#   RECIPE_PYTORCH_ALLOC_CONF default | OPT:VAL[,OPT:VAL...] -> PYTORCH_HIP_ALLOC_CONF=VALUE in the server's environment
#                          (no flag), PyTorch's caching-allocator options on ROCm, e.g. expandable_segments:True; and
#                          PYTORCH_CUDA_ALLOC_CONF unset, which PyTorch would read first (c10/hip/HIPAllocatorConfig.h:
#                          PYTORCH_CUDA_ALLOC_CONF, then PYTORCH_HIP_ALLOC_CONF, then PYTORCH_ALLOC_CONF). TokenSpeed's
#                          launcher appends its pinned-host defaults to the variable it finds first
#                          (utils/launcher.py set_pinned_allocator_default), here this one. OPT is lowercase letters
#                          and '_', VAL letters, digits, '_' and '.'. Changes how startup's allocations are placed, so
#                          not pool-neutral. default unsets PYTORCH_HIP_ALLOC_CONF, so the server never inherits it.
#                          Named pytorch_alloc_conf=VALUE with each ',' written '+' (variant_id separates items by ',')
#   Petit chunk-bound variant (toolkit port only; the Gluon Petit layouts):
#   RECIPE_PETIT_CHUNK_BOUND layout (default) | N -> the recipe bounds RECIPE_PREFILL_CHUNK (and RECIPE_PETIT_SUB_BATCH)
#                          by N instead of the layout's RECIPE_LAYOUT_MAX_PREFILL_CHUNK (2624 at EP8), for a TokenSpeed
#                          whose Gluon Petit admits more rows a rank (per-row buffer descriptors: no 32-bit heap
#                          ceiling). Adds no flag, env or variant_id item: the bound is the recipe's refusal only, and
#                          the server still refuses a chunk above its own Petit capacity
#                          (server_args.py validate_petit_moe_options)
#   Engram storage variant (toolkit port only; the attention-DP layouts of at least four ranks, dp4ep4-petit and
#   dp8ep8-petit). Citations: TokenSpeed upstream main 0eb81a5445517af6bda91c2456b3fab7acf32f3f and pull request
#   #4375 at its head 76ac2c0090e2197429ab2f267d26e68c75a63c65 ("feat(dsv41): enable attention DP + MoE EP on MI355X
#   with Gluon Petit, Iris and Gluon"), python/tokenspeed/runtime/models/deepseek_v41.py and deepseek_v41_engram.py:
#   RECIPE_ENGRAM_HOST_TABLE on (default) | off -> off leaves the layout's --engram-host-table
#                          --engram-host-table-layout sharded out of the argv, so the two Engram tables (layers 1 and
#                          14, 202.7 GB, recipe_engram_host_table) are held in device memory, as vLLM holds them.
#                          Which device storage then serves them is the served TokenSpeed's choice: at main the model
#                          takes the host branch only with the flag (deepseek_v41.py:4434-4435, `elif host_table and
#                          config.engram_layer_ids`) and otherwise keeps engram_storage None, "ordinary GPU storage
#                          sharded across attention TP" (deepseek_v41_engram.py:898), i.e. both whole tables on every
#                          rank at attention TP1; #4375 adds after the host branch `elif config.engram_layer_ids and
#                          EngramIrisShards.serves(mapping)` (deepseek_v41.py:4439-4442 at its head), whose serves()
#                          (deepseek_v41_engram.py:902-912) holds on AMD under attention DP (mapping.attn.has_dp) when
#                          one Iris heap maps the world (iris_maps_world(), the answer of discover_iris_world, which
#                          main's execution/distributed_initializer.py:272-275 runs at every AMD start): each world
#                          rank then holds 1/world of each table's rows in a dedicated Iris heap (25.3 GB a rank at
#                          DP8, 50.7 GB at DP4) and gathers the rest from their owners (_iris_mxfp8_row_gather_kernel).
#                          #4375 needs no other flag for it (its server_args.py hunks add only the automatic Petit
#                          route and a checkpoint field), and --engram-group-size, which would take the branch before
#                          both, stays unset. So serve off with a TokenSpeed that has #4375 (main without it puts the
#                          whole 202.7 GB on every rank), and where that TokenSpeed keeps the shards behind
#                          TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS, with RECIPE_ENGRAM_IRIS_SHARDS=on (below). Refused without attention DP (--data-parallel-size 1, tp2ep1:
#                          serves() is false and the tables are sharded over attention TP2, 101.4 GB a rank, which with
#                          the 144 GB of MoE TP2 experts leaves no KV cache, recipe_engram_host_table) and at
#                          --data-parallel-size 2 (dp2tp2: the Iris shards are the same 101.4 GB a rank beside the same
#                          MoE TP2 experts). Named engram_host_table=off, last in variant and variant_id; on adds
#                          nothing. Not pool-neutral: the tables' device share leaves the KV pool
#   RECIPE_ENGRAM_HOST_TABLE_LAYOUT sharded (default) | shared | auto -> the word after the layout's
#                          --engram-host-table-layout (with RECIPE_ENGRAM_HOST_TABLE=on, where it puts that flag; every
#                          layout does). Citations: TokenSpeed main 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231,
#                          python/tokenspeed/runtime/utils/server_args.py (--engram-host-table-layout, choices
#                          auto|shared|sharded, default auto) and models/deepseek_v41_engram.py: sharded (the recipe's
#                          own) gives each rank its attention-TP share of both tables in anonymous memory (the whole
#                          202.8 GB a rank at attention TP1) and keeps the lookup all-reduce; shared keeps one full copy
#                          per host (RowShardedEngramEmbedding: every row, no all-reduce), which with several ranks
#                          and no NVIDIA cuMem (resolve_engram_host_alloc, host_memory.platform_supported) is a file one
#                          writer rank (LOCAL_RANK 0) creates and every rank maps and registers (_allocate_mmap_rows) in
#                          the first of /dev/shm, /scratch, /tmp and the temporary directory with the table's bytes plus
#                          1 GiB free (_host_table_dir; --engram-host-table-dir, unset here, overrides), one table at a
#                          time: 101.4 GB each of the two; auto is TokenSpeed's own choice, sharded at attention TP > 1,
#                          else shared (resolve_engram_host_alloc), so shared at DEP8. Named
#                          engram_host_table_layout=VALUE, last in variant and variant_id, only when not sharded:
#                          sharded or unset adds nothing. shared and auto refused with RECIPE_ENGRAM_HOST_TABLE=off
#                          (no host table to lay out). Both layouts keep the tables in host memory; at attention TP1
#                          they differ in the host bytes (one copy a host against one a rank) and their backing (a
#                          shared file against anonymous memory), at attention TP > 1 also in the lookup all-reduce
#   RECIPE_ENGRAM_IRIS_SHARDS off (default) | on -> on exports TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS=1 in the server's
#                          environment (every rank inherits it). A TokenSpeed that carries #4375's Iris row shards
#                          behind that switch (the dsv41-mi355-dep8-rebuild-on-main branch from
#                          4de9895979bcaf422a4966f58d2b2c2e2a940eec "dsv41 Engram: TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS,
#                          PR 1's Iris row shards behind a switch", python/tokenspeed/runtime/models/deepseek_v41_engram.py
#                          engram_iris_shards_enabled: on only when the variable is "1", read when the model is built)
#                          takes EngramIrisShards.serves (on AMD, under attention DP, one Iris heap mapping the world)
#                          only under it: without it such a TokenSpeed keeps main's layout, both whole tables on every
#                          rank's GPU at attention TP1. Needs RECIPE_ENGRAM_HOST_TABLE=off (with --engram-host-table the
#                          host branch is taken first and the switch would do nothing): refused with the table on, and
#                          so on every layout the table's off refuses (tp2ep1, dp2tp2). Named engram_iris_shards=on
#                          right after engram_host_table=off in variant and variant_id; off adds nothing. Off refuses
#                          TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS in the caller's environment (set
#                          RECIPE_ENGRAM_IRIS_SHARDS=on instead, or unset it), so the record names every rank's
#                          Engram storage. A TokenSpeed without the switch (main) ignores the variable. From the
#                          dispatch rework's 4b727c520b5d198ec04cac4b50e287b5bfe58a3e "dsv41 Engram: ENGRAM_REGIONS, the
#                          Iris row shards by default in their region" on, the shards are the default in their region
#                          (gfx950, DeepSeek V4.1, attention DP 8 at 64 heads a rank) with nothing set, and
#                          TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS is that pull request's forcing switch ("1" the shards
#                          wherever they can run, refused at build elsewhere; "0" main's layout everywhere): on still
#                          exports "1", and off then serves the region's default, so a DEP8 start there needs only
#                          RECIPE_ENGRAM_HOST_TABLE=off
#   RECIPE_PRINT_ARGV=1 or first argument --print-argv: print one JSON line
#     {"schema_version":1,"layout":...,"variant":{...},"variant_id":...,"argv":[...],...}
#     on stdout and exit 0 without starting anything.
#   RECIPE_FORCE_REJECTED=1  start a layout that e8fd096e code is known to reject
#                            (only to record the verbatim error on a GPU).
# On start the same JSON line is written to stderr (the server log) before exec.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "tokenspeed-dspark5-common.sh is sourced by a layout recipe; run one of tokenspeed-dspark5-*.sh" >&2
  exit 2
fi

recipe_die() {
  echo "recipe ${RECIPE_LAYOUT:-?}: $*" >&2
  exit 2
}

recipe_baseline_argv() {
  # TP4 = team recipe tokenspeed-dspark5-tp4ep1.sh at amd-tracking 0fbff9bb with the
  # e8fd096e start fix: --disable-prefix-caching (server_args.py:4242) replaces the
  # gateway-rejected --no-enable-prefix-caching, and --control-port is dropped
  # ("[smg] __main__.py: error: unrecognized arguments: --no-enable-prefix-caching
  # --control-port 31861").
  : "${MODEL_PATH:?set MODEL_PATH}"
  : "${SERVER_HOST:?set SERVER_HOST}"
  : "${SERVER_PORT:?set SERVER_PORT}"
  # DSpark weights are bundled with the base model; five drafts give six verify rows.
  TS_ARGV=(
    serve
    --model "${MODEL_PATH}"
    --tokenizer "${MODEL_PATH}"
    --served-model-name deepseek-ai/DeepSeek-V4.1-Flash
    --attn-tp-size 4
    --dense-tp-size 4
    --moe-tp-size 4
    --ep-size 1
    --max-model-len 65536
    --max-num-seqs 16
    --max-prefill-tokens 8192
    --chunked-prefill-size 8192
    --gpu-memory-utilization 0.9
    --disable-prefill-graph
    --max-cudagraph-capture-size 16
    --cudagraph-capture-sizes 1 2 4 8 16
    --trust-remote-code
    --attention-use-fp4-indexer-cache
    --moe-backend auto
    --draft-moe-backend auto
    --kv-cache-dtype fp8
    --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
    --speculative-eagle-topk 1
    --sampling-backend greedy
    --disable-prefix-caching
    --disable-kvstore
    --kvstore-ratio 0
    --reasoning-parser passthrough
    --tool-call-parser passthrough
    --disable-health-check
    --host "${SERVER_HOST}"
    --port "${SERVER_PORT}"
    --policy round_robin
    --engine-startup-timeout 7200
    --gateway-startup-timeout 600
  )
}

# recipe_set FLAG [VALUE...]: replace the value(s) of FLAG, which must be in TS_ARGV.
recipe_set() {
  local flag="$1" found=0 i=0 out=()
  shift
  while ((i < ${#TS_ARGV[@]})); do
    if [[ "${TS_ARGV[i]}" == "${flag}" ]]; then
      found=1
      out+=("${flag}" "$@")
      i=$((i + 1))
      while ((i < ${#TS_ARGV[@]})) && [[ "${TS_ARGV[i]}" != --* ]]; do i=$((i + 1)); done
    else
      out+=("${TS_ARGV[i]}")
      i=$((i + 1))
    fi
  done
  ((found)) || recipe_die "recipe_set: ${flag} is not in the TP4 baseline"
  TS_ARGV=("${out[@]}")
}

# recipe_insert_after ANCHOR TOKEN...: insert TOKENs after ANCHOR's value(s).
recipe_insert_after() {
  local anchor="$1" found=0 i=0 out=() flag
  shift
  for flag in "$@"; do
    [[ "${flag}" == --* ]] || continue
    local t
    for t in "${TS_ARGV[@]}"; do
      [[ "${t}" == "${flag}" ]] && recipe_die "recipe_insert_after: ${flag} already set"
    done
  done
  while ((i < ${#TS_ARGV[@]})); do
    out+=("${TS_ARGV[i]}")
    if [[ "${TS_ARGV[i]}" == "${anchor}" ]]; then
      found=1
      i=$((i + 1))
      while ((i < ${#TS_ARGV[@]})) && [[ "${TS_ARGV[i]}" != --* ]]; do
        out+=("${TS_ARGV[i]}")
        i=$((i + 1))
      done
      out+=("$@")
    else
      i=$((i + 1))
    fi
  done
  ((found)) || recipe_die "recipe_insert_after: ${anchor} is not in the argv"
  TS_ARGV=("${out[@]}")
}

recipe_get() { # recipe_get FLAG -> first value of FLAG in TS_ARGV
  local values
  values="$(recipe_get_all "$1")" || return 1
  printf '%s' "${values%%$'\n'*}"
}

recipe_get_all() { # recipe_get_all FLAG -> every value of FLAG in TS_ARGV, one a line
  local i found=0
  for ((i = 0; i < ${#TS_ARGV[@]}; i++)); do
    if ((found)); then
      [[ "${TS_ARGV[i]}" == --* ]] && break
      printf '%s\n' "${TS_ARGV[i]}"
    elif [[ "${TS_ARGV[i]}" == "$1" ]]; then
      found=1
    fi
  done
  ((found))
}

recipe_dp_size() { # recipe_dp_size -> the layout's attention-DP size (--data-parallel-size, 1 without it)
  recipe_get --data-parallel-size || echo 1
}

# Layout steps shared by the two-GPU recipes.
#
# recipe_engram_host_table: the two Engram tables (layers 1 and 14: 2 x [384M, 256] FP8 codes +
# E8M0 scales, 202.7 GB) in host memory. On the GPU they are row-sharded across attention TP: at
# TP2 101.4 GB a rank, which with the 144 GB of routed experts a rank leaves no KV cache under
# --gpu-memory-utilization 0.9 of 288 GB; at attention TP1 the whole table a rank.
# --engram-host-table gathers them through UVA; --engram-host-table-layout sharded
# (models/deepseek_v41_engram.py resolve_engram_host_layout) gives each attention-TP rank its own
# anonymous host shard and needs no shared file in /dev/shm.
recipe_engram_host_table() {
  recipe_insert_after --trust-remote-code --engram-host-table --engram-host-table-layout sharded
}

# recipe_attention_dp N: ordinary attention DP over N ranks (each request on one GPU) with the MoE
# between an all-gather of every DP rank's rows and a reduce-scatter of the partial sums
# (distributed/comm_manager.py pre_moe_comm, post_moe_comm), no all2all backend. Attention and
# dense TP1 (models/deepseek_v41.py DeepseekV41Model.__init__); --data-parallel-size N with the
# --dist-init-addr DP>1 needs (server_args.py PortArgs.init_new); the Engram tables in host memory
# (recipe_engram_host_table); --force-deterministic-rsag keeps every collective on NCCL, off the
# default route's AMD Triton RSAG kernels, whose symmetric-memory rendezvous (tokenspeed_kernel
# ops/communication/triton.py _alloc_symm, torch symm_mem.rendezvous) crashes every rank in the
# first startup warmup. The baseline's --disable-prefill-graph stays unless RECIPE_PREFILL_GRAPH=on
# (see the header).
# The layout recipe then sets the MoE split (--moe-tp-size, --ep-size). --max-num-seqs is per
# server: each DP rank runs max_num_seqs // N (engine/rust_host.py).
recipe_attention_dp() {
  recipe_set --attn-tp-size 1
  recipe_insert_after --attn-tp-size \
    --data-parallel-size "$1" \
    --dist-init-addr "${DIST_INIT_ADDR:-127.0.0.1:31890}"
  recipe_set --dense-tp-size 1
  recipe_engram_host_table
  recipe_insert_after --engram-host-table-layout --force-deterministic-rsag
}

# Defaults a layout recipe may override before recipe_main.
RECIPE_LAYOUT_PREFILL_CHUNK="${RECIPE_LAYOUT_PREFILL_CHUNK:-}"   # empty: TP4's 8192
RECIPE_LAYOUT_MAX_PREFILL_CHUNK=""     # upper bound on the chunk; empty: none
RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY=""
RECIPE_LAYOUT_REJECTED=""              # verbatim reason when e8fd096e rejects the layout

# Petit chunk-bound variant (see the header): replace the layout's chunk bound and its reason with
# RECIPE_PETIT_CHUNK_BOUND=N; layout (the default) keeps them. Called once, before the bound is read.
recipe_apply_petit_chunk_bound() {
  local value="${RECIPE_PETIT_CHUNK_BOUND:-layout}"
  [[ "${value}" == layout ]] && return 0
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_PETIT_CHUNK_BOUND=${value}: expected layout or a positive integer (Petit rows a rank)"
  [[ -n "${RECIPE_LAYOUT_MAX_PREFILL_CHUNK}" ]] ||
    recipe_die "RECIPE_PETIT_CHUNK_BOUND=${value}: layout ${RECIPE_LAYOUT} has no Petit chunk bound to replace"
  RECIPE_LAYOUT_MAX_PREFILL_CHUNK="${value}"
  RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY="RECIPE_PETIT_CHUNK_BOUND=${value}: the Gluon Petit capacity a rank the served TokenSpeed admits at this EP size"
}

recipe_apply_variant() {
  local kv="${RECIPE_KV_CACHE_DTYPE:-fp8}" chunk="${RECIPE_PREFILL_CHUNK:-default}" refusal bound
  case "${kv}" in
    fp8) RECIPE_KV_FLAG=fp8 ;;
    bf16) RECIPE_KV_FLAG=bfloat16 ;; # --kv-cache-dtype choices, server_args.py:2993
    *) recipe_die "RECIPE_KV_CACHE_DTYPE=${kv}: expected fp8 or bf16" ;;
  esac
  recipe_set --kv-cache-dtype "${RECIPE_KV_FLAG}"
  if [[ "${chunk}" == default ]]; then
    chunk="${RECIPE_LAYOUT_PREFILL_CHUNK:-$(recipe_get --chunked-prefill-size)}"
  fi
  # Petit sub-batches lift the layout's chunk bound; recipe_apply_petit_sub_batch_variant bounds N by it instead.
  recipe_apply_petit_chunk_bound
  bound="${RECIPE_LAYOUT_MAX_PREFILL_CHUNK}"
  [[ "${RECIPE_PETIT_SUB_BATCH:-off}" == off ]] || bound=""
  refusal="$(recipe_prefill_chunk_refusal "${chunk}" "${bound}" "${RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY}")"
  [[ -z "${refusal}" ]] || recipe_die "${refusal}"
  recipe_set --max-prefill-tokens "${chunk}"
  recipe_set --chunked-prefill-size "${chunk}"
  RECIPE_VARIANT_KV="${kv}"
  RECIPE_VARIANT_CHUNK="${chunk}"
  recipe_apply_decode_variant
  recipe_apply_agentic_variant
  recipe_apply_scheduler_variant
  recipe_apply_prefill_graph_variant
  recipe_apply_env_variant
  recipe_apply_monokernel_variant
  recipe_apply_observability_variant
  recipe_apply_expert_placement_variant
  recipe_apply_petit_sub_batch_variant
  recipe_apply_host_variant
  recipe_apply_selected_waves_variant
  recipe_apply_index_balanced_variant
  recipe_apply_kv_e4m3_variant
  recipe_apply_memory_variant
  recipe_apply_engram_variant
}

# Decode monokernel variants (see the header): RECIPE_VARIANT_MONO holds the key=on items, which recipe_json
# names last in variant and variant_id; the stage switches' variables are appended to RECIPE_SERVER_ENV, and
# RECIPE_UNSET_ENV (below) unsets every one of them on start.
RECIPE_MONOKERNEL_STAGES=(MOE K2I FUSED_ATTN) # RECIPE_MONOKERNEL_<S> -> TOKENSPEED_DSV41_MONOKERNEL_<S>=1
recipe_apply_monokernel_variant() {
  local mono="${RECIPE_DECODE_MONOKERNEL:-off}" stage name value attn moe ep dp
  RECIPE_VARIANT_MONO=()
  case "${mono}" in off | on) ;; *) recipe_die "RECIPE_DECODE_MONOKERNEL=${mono}: expected off or on" ;; esac
  for stage in "${RECIPE_MONOKERNEL_STAGES[@]}"; do
    name="RECIPE_MONOKERNEL_${stage}"
    value="${!name:-off}"
    case "${value}" in off | on) ;; *) recipe_die "${name}=${value}: expected off or on" ;; esac
    [[ "${value}" == off || "${mono}" == on ]] ||
      recipe_die "${name}=on: TOKENSPEED_DSV41_MONOKERNEL_${stage} is read only by the decode monokernel layers; it needs RECIPE_DECODE_MONOKERNEL=on"
  done
  [[ "${mono}" == on ]] || return 0
  attn="$(recipe_get --attn-tp-size)"
  moe="$(recipe_get --moe-tp-size)"
  ep="$(recipe_get --ep-size)"
  dp="$(recipe_dp_size)"
  ((dp == 1)) ||
    recipe_die "RECIPE_DECODE_MONOKERNEL=on: the DeepSeek V4.1 monokernel serves attention TP, not attention DP (--data-parallel-size ${dp}; server_args.py _deepseek_v41_monokernel_layout)"
  [[ "${attn}" == 2 || "${attn}" == 4 ]] ||
    recipe_die "RECIPE_DECODE_MONOKERNEL=on: the DeepSeek V4.1 monokernel serves attention TP4 or TP2, not TP${attn} (server_args.py _deepseek_v41_monokernel_layout)"
  [[ "${ep}" == 1 && "${moe}" == "${attn}" ]] ||
    recipe_die "RECIPE_DECODE_MONOKERNEL=on: the DeepSeek V4.1 monokernel serves MoE TP${attn} over the attention ranks, not MoE TP${moe} x EP${ep} (expert parallelism keeps the regular path; server_args.py _deepseek_v41_monokernel_layout)"
  recipe_insert_after --draft-moe-backend --decode-monokernel
  RECIPE_VARIANT_MONO+=("decode_monokernel=on")
  for stage in "${RECIPE_MONOKERNEL_STAGES[@]}"; do
    name="RECIPE_MONOKERNEL_${stage}"
    [[ "${!name:-off}" == on ]] || continue
    RECIPE_SERVER_ENV+=("TOKENSPEED_DSV41_MONOKERNEL_${stage}=1")
    RECIPE_VARIANT_MONO+=("monokernel_${stage,,}=on")
  done
}

# Scheduler variants (see the header): RECIPE_VARIANT_SCHED holds the key=value items not at their
# default, which recipe_json names in variant and variant_id (earlier ids unchanged).
recipe_apply_scheduler_variant() {
  local mixed="${RECIPE_MIXED_BATCH:-off}" short="${RECIPE_SHORT_PREFILL_FIRST:-off}"
  local single="${RECIPE_PREFILL_SINGLE_ROUND:-off}" flags=() name gate=0
  RECIPE_VARIANT_SCHED=()
  for name in RECIPE_PREFILL_DECODE_MIN_INTERVAL RECIPE_PREFILL_DECODE_INTERVAL \
    RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS RECIPE_PREFILL_ATTEMPT_INTERVAL \
    RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL RECIPE_DECODE_LOG_INTERVAL RECIPE_PREFILL_INTERVAL_MIN_DECODING; do
    recipe_positive_or_default "${name}" "${!name:-default}"
  done
  local min="${RECIPE_PREFILL_DECODE_MIN_INTERVAL:-default}"
  local interval="${RECIPE_PREFILL_DECODE_INTERVAL:-default}"
  local rounds="${RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS:-default}"
  local attempt="${RECIPE_PREFILL_ATTEMPT_INTERVAL:-default}"
  local any="${RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL:-default}"
  local logn="${RECIPE_DECODE_LOG_INTERVAL:-default}"
  local mindec="${RECIPE_PREFILL_INTERVAL_MIN_DECODING:-default}" aging="${RECIPE_SHORT_PREFILL_AGING:-default}"
  case "${mixed}" in
    off) ;;
    on) flags+=(--enable-mixed-batch); RECIPE_VARIANT_SCHED+=("mixed_batch=on") ;;
    *) recipe_die "RECIPE_MIXED_BATCH=${mixed}: expected off or on" ;;
  esac
  case "${single}" in off | on) ;; *) recipe_die "RECIPE_PREFILL_SINGLE_ROUND=${single}: expected off or on" ;; esac
  local balance="${RECIPE_PREFILL_CHUNK_BALANCE:-default}" disagg
  if [[ "${balance}" != default ]]; then
    [[ "${balance}" =~ ^([0-9]+(\.[0-9]+)?)(:([0-9]+))?$ ]] &&
      awk -v a="${BASH_REMATCH[1]}" 'BEGIN { exit !(a + 0 > 1) }' ||
      recipe_die "RECIPE_PREFILL_CHUNK_BALANCE=${balance}: expected 'default', ALPHA or ALPHA:KEEP (ALPHA a decimal > 1, KEEP a whole number)"
    [[ "${attempt}" != default ]] ||
      recipe_die "RECIPE_PREFILL_CHUNK_BALANCE=${balance}: needs the prefill gate, RECIPE_PREFILL_ATTEMPT_INTERVAL and RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL (the server refuses --prefill-chunk-balance without --prefill-attempt-interval)"
    disagg="$(recipe_get --disaggregation-mode)" || disagg=null
    [[ "${disagg}" == null ]] ||
      recipe_die "RECIPE_PREFILL_CHUNK_BALANCE=${balance}: --disaggregation-mode ${disagg}: the server refuses --prefill-chunk-balance with disaggregation (the prefill gate is a fused engine's)"
  fi
  local hold="${RECIPE_PREFILL_HOLD_MS:-default}"
  if [[ "${hold}" != default ]]; then
    [[ "${hold}" =~ ^([0-9]+(\.[0-9]+)?)(@([0-9]+))?$ ]] &&
      awk -v floor="${BASH_REMATCH[4]:-1}" 'BEGIN { exit !(floor + 0 >= 1) }' ||
      recipe_die "RECIPE_PREFILL_HOLD_MS=${hold}: expected 'default', MS or MS@FLOOR (MS a decimal >= 0, FLOOR a whole number > 0)"
    (($(recipe_dp_size) > 1)) ||
      recipe_die "RECIPE_PREFILL_HOLD_MS=${hold}: the prefill hold is the attention-DP prefill gate's; this layout has no --data-parallel-size > 1 (the server refuses --prefill-hold-ms without attention DP)"
    [[ "${attempt}" != default ]] ||
      recipe_die "RECIPE_PREFILL_HOLD_MS=${hold}: needs the prefill gate, RECIPE_PREFILL_ATTEMPT_INTERVAL and RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL (the server refuses --prefill-hold-ms without --prefill-attempt-interval)"
    disagg="$(recipe_get --disaggregation-mode)" || disagg=null
    [[ "${disagg}" == null ]] ||
      recipe_die "RECIPE_PREFILL_HOLD_MS=${hold}: --disaggregation-mode ${disagg}: the server refuses --prefill-hold-ms with disaggregation (the prefill gate is a fused engine's)"
  fi
  case "${short}" in off | on) ;; *) recipe_die "RECIPE_SHORT_PREFILL_FIRST=${short}: expected off or on" ;; esac
  if [[ "${min}" != default ]]; then
    flags+=(--prefill-decode-min-interval "${min}")
    RECIPE_VARIANT_SCHED+=("prefill_decode_min_interval=${min}")
  fi
  if [[ "${interval}" != default ]]; then
    flags+=(--prefill-decode-interval "${interval}")
    RECIPE_VARIANT_SCHED+=("prefill_decode_interval=${interval}")
  fi
  if [[ "${rounds}" != default ]]; then
    [[ "${interval}" != default ]] ||
      recipe_die "RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS=${rounds}: needs RECIPE_PREFILL_DECODE_INTERVAL (the server refuses --max-consecutive-prefill-rounds without --prefill-decode-interval, server_args.py:3331)"
    flags+=(--max-consecutive-prefill-rounds "${rounds}")
    RECIPE_VARIANT_SCHED+=("max_consecutive_prefill_rounds=${rounds}")
  fi
  if [[ "${mindec}" != default ]]; then
    [[ "${rounds}" != default ]] ||
      recipe_die "RECIPE_PREFILL_INTERVAL_MIN_DECODING=${mindec}: needs RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS (the server refuses --prefill-interval-min-decoding without --max-consecutive-prefill-rounds, ServerArgs.validate)"
    flags+=(--prefill-interval-min-decoding "${mindec}")
    RECIPE_VARIANT_SCHED+=("prefill_interval_min_decoding=${mindec}")
  fi
  [[ "${attempt}" == default && "${any}" == default && "${single}" == off ]] || gate=1
  if ((gate)); then
    (($(recipe_dp_size) > 1)) ||
      recipe_die "RECIPE_PREFILL_ATTEMPT_INTERVAL, RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL and RECIPE_PREFILL_SINGLE_ROUND set the attention-DP prefill gate; this layout has no --data-parallel-size > 1"
    [[ "${attempt}" != default && "${any}" != default ]] ||
      recipe_die "RECIPE_PREFILL_ATTEMPT_INTERVAL=${attempt} RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=${any}: set both (the server refuses one without the other, and --prefill-single-round without both, server_args.py:3467-3484)"
    ((any >= attempt)) ||
      recipe_die "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=${any} < RECIPE_PREFILL_ATTEMPT_INTERVAL=${attempt}: the server needs any >= attempt (server_args.py:3444)"
    [[ "${min}" == default && "${interval}" == default ]] ||
      recipe_die "the prefill gate (RECIPE_PREFILL_ATTEMPT_INTERVAL) cannot be combined with RECIPE_PREFILL_DECODE_INTERVAL or RECIPE_PREFILL_DECODE_MIN_INTERVAL (server_args.py:3454-3463)"
    flags+=(--prefill-attempt-interval "${attempt}" --prefill-any-attempt-interval "${any}")
    RECIPE_VARIANT_SCHED+=("prefill_attempt_interval=${attempt}" "prefill_any_attempt_interval=${any}")
    if [[ "${single}" == on ]]; then
      flags+=(--prefill-single-round)
      RECIPE_VARIANT_SCHED+=("prefill_single_round=on")
    fi
    if [[ "${balance}" != default ]]; then
      flags+=(--prefill-chunk-balance "${balance}")
      RECIPE_VARIANT_SCHED+=("prefill_chunk_balance=${balance}")
    fi
    if [[ "${hold}" != default ]]; then
      flags+=(--prefill-hold-ms "${hold}")
      RECIPE_VARIANT_SCHED+=("prefill_hold_ms=${hold}")
    fi
  fi
  local cost="${RECIPE_PREFILL_COST_HOLD-off}"
  case "${cost}" in
    off) ;;
    on)
      ((gate)) ||
        recipe_die "RECIPE_PREFILL_COST_HOLD=on: needs RECIPE_PREFILL_ATTEMPT_INTERVAL and RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL"
      [[ "${hold}" == default && "${single}" == off && "${balance}" == default ]] ||
        recipe_die "RECIPE_PREFILL_COST_HOLD=on: replaces RECIPE_PREFILL_HOLD_MS, RECIPE_PREFILL_SINGLE_ROUND and RECIPE_PREFILL_CHUNK_BALANCE"
      # EP8 coordinates the eight attention ranks, one worker each.
      [[ "${RECIPE_LAYOUT}" == ep8-petit && "$(recipe_dp_size)" == 8 && "$(recipe_get --ep-size)" == 8 &&
         "$(recipe_get --attn-tp-size)" == 1 && "$(recipe_get --pipeline-parallel-size || echo 1)" == 1 &&
         "$(recipe_get --query-context-parallel-size || echo 1)" == 1 ]] ||
        recipe_die "RECIPE_PREFILL_COST_HOLD=on: needs DP8 EP8 Petit with attention TP1 and no pipeline or query split"
      [[ "${mixed}" == on && "${short}" == off && "$(recipe_get --disaggregation-mode || echo null)" == null &&
         "$(recipe_get --prefill-scheduling-policy || echo fifo)" == fifo ]] ||
        recipe_die "RECIPE_PREFILL_COST_HOLD=on: needs fused FIFO mixed batches (RECIPE_MIXED_BATCH=on, RECIPE_SHORT_PREFILL_FIRST=off)"
      flags+=(--prefill-cost-hold)
      RECIPE_VARIANT_SCHED+=("prefill_cost_hold=on")
      ;;
    *) recipe_die "RECIPE_PREFILL_COST_HOLD=${cost}: expected off or on" ;;
  esac
  if [[ "${short}" == on ]]; then
    flags+=(--enable-short-prefill-first)
    RECIPE_VARIANT_SCHED+=("short_prefill_first=on")
  fi
  case "${aging}" in
    default) ;;
    wait-rounds | none)
      [[ "${short}" == on ]] ||
        recipe_die "RECIPE_SHORT_PREFILL_AGING=${aging}: needs RECIPE_SHORT_PREFILL_FIRST=on (the server refuses --short-prefill-aging without short-prefill-first scheduling, ServerArgs.validate)"
      flags+=(--short-prefill-aging "${aging}")
      RECIPE_VARIANT_SCHED+=("short_prefill_aging=${aging}")
      ;;
    bypass) recipe_die "RECIPE_SHORT_PREFILL_AGING=bypass: bypass is the server's default; leave the variable unset (default) instead" ;;
    *) recipe_die "RECIPE_SHORT_PREFILL_AGING=${aging}: expected default, wait-rounds or none" ;;
  esac
  if [[ "${logn}" != default ]]; then
    flags+=(--decode-log-interval "${logn}")
    RECIPE_VARIANT_SCHED+=("decode_log_interval=${logn}")
  fi
  # the per-request prefill cap (toolkit port only; see the header)
  local cap="${RECIPE_LONG_PREFILL_TOKEN_THRESHOLD:-default}"
  if [[ "${cap}" != default ]]; then
    [[ ! "${cap}" =~ ^0+$ ]] ||
      recipe_die "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=${cap}: 0 is the server's off; leave the variable unset (default) instead"
    [[ "${cap}" =~ ^[1-9][0-9]*$ ]] ||
      recipe_die "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=${cap}: expected 'default' or a positive integer (prompt tokens of one request a step)"
    ((cap <= RECIPE_VARIANT_CHUNK)) ||
      recipe_die "RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=${cap} > the step budget ${RECIPE_VARIANT_CHUNK} (RECIPE_PREFILL_CHUNK): a cap above the step never caps"
    flags+=(--long-prefill-token-threshold "${cap}")
    RECIPE_VARIANT_SCHED+=("long_prefill_threshold=${cap}")
  fi
  ((${#flags[@]} == 0)) || recipe_insert_after --chunked-prefill-size "${flags[@]}"
}

# Prefill-graph variants (see the header): RECIPE_VARIANT_PGRAPH holds the key=value items not at their
# default, which recipe_json names in variant and variant_id after the scheduler variants.
recipe_apply_prefill_graph_variant() {
  local graph="${RECIPE_PREFILL_GRAPH:-off}" max="${RECIPE_PREFILL_GRAPH_MAX_TOKENS:-default}"
  local list="${RECIPE_PREFILL_GRAPH_SIZES:-default}" chunk top sizes=() s prev=0 i out=()
  local lmonly="${RECIPE_LANGUAGE_MODEL_ONLY:-off}"
  RECIPE_VARIANT_PGRAPH=()
  case "${graph}" in off | on) ;; *) recipe_die "RECIPE_PREFILL_GRAPH=${graph}: expected off or on" ;; esac
  case "${lmonly}" in
    off) ;;
    on)
      recipe_insert_after --gpu-memory-utilization --language-model-only
      RECIPE_VARIANT_PGRAPH+=("language_model_only=on")
      ;;
    *) recipe_die "RECIPE_LANGUAGE_MODEL_ONLY=${lmonly}: expected off or on" ;;
  esac
  recipe_positive_or_default RECIPE_PREFILL_GRAPH_MAX_TOKENS "${max}"
  if [[ "${graph}" == off ]]; then
    [[ "${max}" == default && "${list}" == default ]] ||
      recipe_die "RECIPE_PREFILL_GRAPH_MAX_TOKENS and RECIPE_PREFILL_GRAPH_SIZES shape the prefill graph; they need RECIPE_PREFILL_GRAPH=on"
    return 0
  fi
  (($(recipe_dp_size) == 1)) || [[ "${lmonly}" == on ]] ||
    recipe_die "RECIPE_PREFILL_GRAPH=on: attention DP (--data-parallel-size $(recipe_dp_size)) keeps the prefill graph off for a multimodal model (execution/prefill_graph.py PrefillGraph.__init__); set RECIPE_LANGUAGE_MODEL_ONLY=on"
  chunk="$(recipe_get --chunked-prefill-size)"
  top=$((chunk < 8192 ? chunk : 8192))
  if [[ "${max}" != default ]]; then
    ((max <= chunk)) ||
      recipe_die "RECIPE_PREFILL_GRAPH_MAX_TOKENS=${max} > the prefill chunk ${chunk}: the server clamps the largest bucket to the chunk (execution/prefill_graph.py get_prefill_token_buckets)"
    top="${max}"
  fi
  if [[ "${list}" != default ]]; then
    [[ "${list}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] ||
      recipe_die "RECIPE_PREFILL_GRAPH_SIZES=${list}: expected 'default' or a comma-separated list of positive integers"
    IFS=, read -r -a sizes <<<"${list}"
    for s in "${sizes[@]}"; do
      ((s > prev)) || recipe_die "RECIPE_PREFILL_GRAPH_SIZES=${list}: expected ascending sizes"
      ((s <= top)) ||
        recipe_die "RECIPE_PREFILL_GRAPH_SIZES=${list}: ${s} > the largest bucket ${top} (the server drops it, execution/prefill_graph.py get_prefill_token_buckets)"
      prev="${s}"
    done
  fi
  for ((i = 0; i < ${#TS_ARGV[@]}; i++)); do
    [[ "${TS_ARGV[i]}" == --disable-prefill-graph ]] || out+=("${TS_ARGV[i]}")
  done
  ((${#out[@]} < ${#TS_ARGV[@]})) || recipe_die "RECIPE_PREFILL_GRAPH=on: --disable-prefill-graph is not in the argv"
  TS_ARGV=("${out[@]}")
  RECIPE_VARIANT_PGRAPH+=("prefill_graph=on")
  local flags=()
  if [[ "${max}" != default ]]; then
    flags+=(--prefill-graph-max-tokens "${max}")
    RECIPE_VARIANT_PGRAPH+=("prefill_graph_max_tokens=${max}")
  fi
  if [[ "${list}" != default ]]; then
    flags+=(--prefill-graph-capture-token-sizes "${sizes[@]}")
    RECIPE_VARIANT_PGRAPH+=("prefill_graph_sizes=${list//,/-}")
  fi
  ((${#flags[@]} == 0)) || recipe_insert_after --gpu-memory-utilization "${flags[@]}"
}

# Agentic serving variants (see the header): RECIPE_VARIANT_AGENTIC holds the key=value items not at
# their default, which recipe_json names in variant and variant_id (earlier ids unchanged).
recipe_apply_agentic_variant() {
  local parsers="${RECIPE_PARSERS:-passthrough}" metrics="${RECIPE_METRICS:-off}"
  local idle="${RECIPE_IDLE_CONNECTION_TIMEOUT:-default}"
  RECIPE_VARIANT_AGENTIC=()
  case "${parsers}" in
    passthrough) ;;
    deepseek_v41)
      recipe_set --reasoning-parser deepseek_v41
      recipe_set --tool-call-parser deepseek_v41
      RECIPE_VARIANT_AGENTIC+=("parsers=deepseek_v41")
      ;;
    *) recipe_die "RECIPE_PARSERS=${parsers}: expected passthrough or deepseek_v41" ;;
  esac
  case "${metrics}" in
    off) ;;
    on)
      recipe_insert_after --sampling-backend --enable-metrics \
        --metrics-host "${SERVER_HOST}" --metrics-port "$((SERVER_PORT + 1))"
      RECIPE_VARIANT_AGENTIC+=("metrics=on")
      ;;
    *) recipe_die "RECIPE_METRICS=${metrics}: expected off or on" ;;
  esac
  recipe_positive_or_default RECIPE_IDLE_CONNECTION_TIMEOUT "${idle}"
  if [[ "${idle}" != default ]]; then
    recipe_insert_after --policy --idle-connection-timeout-secs "${idle}"
    RECIPE_VARIANT_AGENTIC+=("idle_connection_timeout=${idle}")
  fi
  local synthetic="${RECIPE_SYNTHETIC_ACCEPTANCE:-off}" width
  if [[ "${synthetic}" != off ]]; then
    width=$(($(recipe_get --speculative-config | sed -n 's/.*"num_speculative_tokens":\([0-9][0-9]*\).*/\1/p') + 1))
    [[ "${synthetic}" =~ ^[0-9]+(\.[0-9]+)?$ ]] &&
      awk -v a="${synthetic}" -v w="${width}" 'BEGIN { exit !(a >= 1 && a <= w) }' ||
      recipe_die "RECIPE_SYNTHETIC_ACCEPTANCE=${synthetic}: expected off or a mean accepted length in [1, ${width}]"
    recipe_set --sampling-backend greedy
    recipe_insert_after --sampling-backend --synthetic-acceptance-length "${synthetic}"
    RECIPE_VARIANT_AGENTIC+=("synthetic_acceptance=${synthetic}")
  fi
  local affinity="${RECIPE_SESSION_AFFINITY:-off}" policy route=()
  # each value's gateway policy and the flags after it (the header's RECIPE_SESSION_AFFINITY)
  case "${affinity}" in
    off) return 0 ;;
    correlation-id) policy=consistent_hashing route=(--routing-key-headers x-correlation-id) ;;
    correlation-id-min-load)
      policy=manual
      route=(--routing-key-headers x-correlation-id --assignment-mode min_load --disable-worker-overload-protection)
      ;;
    correlation-id-p2c-tokens)
      policy=power_of_two
      route=(--power-of-two-load-metric resident_tokens:1024 --routing-key-headers x-correlation-id
        --routing-key-override --assignment-mode delegate --disable-worker-overload-protection)
      ;;
    *) recipe_die "RECIPE_SESSION_AFFINITY=${affinity}: expected off, correlation-id, correlation-id-min-load or correlation-id-p2c-tokens" ;;
  esac
  (($(recipe_dp_size) > 1)) ||
    recipe_die "RECIPE_SESSION_AFFINITY=${affinity}: keeps a session on one attention-DP rank; this layout has no --data-parallel-size > 1"
  recipe_set --policy "${policy}"
  recipe_insert_after --policy "${route[@]}"
  RECIPE_VARIANT_AGENTIC+=("session_affinity=${affinity}")
}

# Variables recipe_main removes from the inherited environment before it exports RECIPE_SERVER_ENV,
# so the server never inherits them from the caller.
RECIPE_UNSET_ENV=(TOKENSPEED_LOG_SPEC_ACCEPT_LENGTHS TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM
  TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY TOKENSPEED_NVTX TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL
  "${RECIPE_MONOKERNEL_STAGES[@]/#/TOKENSPEED_DSV41_MONOKERNEL_}")

# Gluon Petit fusion switches: RECIPE_PETIT_SWITCHES, RECIPE_PETIT_UNPORTED, RECIPE_PETIT_UNSET_ENV
# and recipe_apply_petit_switches, and the prefill chunk check recipe_prefill_chunk_refusal
# (recipe_apply_variant), are the shared TokenSpeed recipe machinery (../tokenspeed-recipe-common.sh,
# its Petit part only); this recipe defines its fused set.
# shellcheck source=../tokenspeed-recipe-common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../tokenspeed-recipe-common.sh" --petit-switches
# RECIPE_PETIT_FUSION=fused: the switches it turns on (suffix=value). Edit only here to change the set.
RECIPE_PETIT_FUSED_SET=(FUSE_PREP=on STAGE1_N128=on STAGE1_N128_SELECT=experts STAGE2_N128=on FUSE_POST=on)
RECIPE_UNSET_ENV+=("${RECIPE_PETIT_UNSET_ENV[@]}")

# Server-environment variants: RECIPE_SERVER_ENV holds the NAME=VALUE pairs recipe_main exports.
recipe_apply_env_variant() {
  local aux="${RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM:-off}" backend
  backend="$(recipe_get --moe-backend || true)"
  RECIPE_SERVER_ENV=()
  # Petit cannot run under TokenSpeed's JIT compile monitor (see the header): fixed, not a variant.
  if [[ "${backend}" == gluon_petit ]]; then
    RECIPE_SERVER_ENV+=(TOKENSPEED_JIT_COMPILE_CHECK=off)
  fi
  case "${aux}" in
    off) ;;
    on | capture-only)
      # amd-tracking's reason first on a layout without Gluon Petit (its records unchanged there)
      [[ "${backend}" == gluon_petit ]] ||
        recipe_die "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=${aux}: only the Gluon Petit MoE backend reads TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM; this recipe uses --moe-backend ${backend:-?}"
      recipe_die "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=${aux}: the TokenSpeed this recipe serves reads neither TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM nor TOKENSPEED_PETIT_SHARED_EXPERT_AUX_CAPTURE_ONLY (none at b6949c1e0b54c1a04f402c45fd9c7c79026463fe, bf318a512e192fc01d94d84e00ee84d13675e1ab or 4bd8be75700b1c6fe06ba5aa345dc5ec77434701: a Gluon Petit layer forks its shared expert onto the auxiliary stream in every forward); the switch is TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL: RECIPE_SHARED_EXPERT_SERIAL=on runs it serially after Petit, unset keeps the forked default. An earlier TokenSpeed that reads the variable (2062980e3c35304535b9c69a2c95bccf174ddbd1's line) is served with the toolkit at 440fbdfb79f78c1cdba95f7d90efcb17fbc44959 or amd-tracking's recipe"
      ;;
    *) recipe_die "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=${aux}: expected off, on or capture-only" ;;
  esac
  RECIPE_VARIANT_AUX="${aux}"
  local serial="${RECIPE_SHARED_EXPERT_SERIAL:-off}"
  RECIPE_VARIANT_SERIAL=()
  case "${serial}" in
    off) ;;
    on)
      [[ "${backend}" == gluon_petit ]] ||
        recipe_die "RECIPE_SHARED_EXPERT_SERIAL=on: only a Gluon Petit layer reads TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL; this recipe uses --moe-backend ${backend:-?}"
      RECIPE_SERVER_ENV+=(TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL=1)
      RECIPE_VARIANT_SERIAL=("shared_expert_serial=on")
      ;;
    *) recipe_die "RECIPE_SHARED_EXPERT_SERIAL=${serial}: expected off or on" ;;
  esac
  recipe_apply_petit_switches "${backend}"
}

recipe_positive_or_default() { # NAME VALUE: VALUE is 'default' or a positive integer
  [[ "$2" == default || "$2" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "$1=$2: expected 'default' or a positive integer"
}

recipe_apply_decode_variant() {
  local pc="${RECIPE_PREFIX_CACHING:-off}" nan="${RECIPE_NAN_DETECTION:-off}"
  local seqs="${RECIPE_MAX_NUM_SEQS:-default}" graph="${RECIPE_CUDAGRAPH_MAX_BS:-default}"
  local len="${RECIPE_MAX_MODEL_LEN:-default}" dp sizes=() b cap
  dp="$(recipe_dp_size)"
  case "${pc}" in
    off) ;;
    on) recipe_rename --disable-prefix-caching --enable-prefix-caching ;;
    *) recipe_die "RECIPE_PREFIX_CACHING=${pc}: expected off or on" ;;
  esac
  case "${nan}" in
    off) ;;
    on) recipe_insert_after --sampling-backend --enable-nan-detection ;;
    *) recipe_die "RECIPE_NAN_DETECTION=${nan}: expected off or on" ;;
  esac
  recipe_positive_or_default RECIPE_MAX_NUM_SEQS "${seqs}"
  recipe_positive_or_default RECIPE_CUDAGRAPH_MAX_BS "${graph}"
  recipe_positive_or_default RECIPE_MAX_MODEL_LEN "${len}"
  [[ "${seqs}" == default ]] && seqs="$(recipe_get --max-num-seqs)"
  ((seqs % dp == 0)) ||
    recipe_die "max-num-seqs ${seqs} is not a multiple of data-parallel-size ${dp}: each rank gets max_num_seqs // dp slots (engine/rust_host.py:1224)"
  recipe_set --max-num-seqs "${seqs}"
  if [[ "${graph}" == default ]]; then
    graph="$(recipe_get --max-cudagraph-capture-size)"
  else
    for ((b = 1; b < graph; b *= 2)); do sizes+=("${b}"); done
    sizes+=("${graph}")
    recipe_set --max-cudagraph-capture-size "${graph}"
    recipe_set --cudagraph-capture-sizes "${sizes[@]}"
  fi
  ((graph <= seqs)) ||
    recipe_die "cudagraph max batch ${graph} > max-num-seqs ${seqs}: no decode batch can exceed the server's slots"
  [[ "${len}" == default ]] && len="$(recipe_get --max-model-len)"
  recipe_set --max-model-len "${len}"
  cap=$((graph < seqs / dp ? graph : seqs / dp)) # the per-rank capture cap (see the header)
  RECIPE_VARIANT_DECODE="${pc} ${nan} ${seqs} ${graph} ${len} ${dp} ${cap}"
  recipe_apply_decode_capture "${graph}" "$((seqs / dp))" "${cap}"
}

# recipe_apply_decode_capture GRAPH PER_RANK_SEQS CAP: replace the decode ladder or add every batch size through N.
recipe_apply_decode_capture() {
  local dense="${RECIPE_CUDAGRAPH_DENSE_BS:-default}" cap="$3" sizes
  local list="${RECIPE_CUDAGRAPH_SIZES-default}" s prev=0
  RECIPE_VARIANT_GRAPH=()
  if [[ "${list}" != default ]]; then
    [[ "${dense}" == default ]] ||
      recipe_die "RECIPE_CUDAGRAPH_SIZES and RECIPE_CUDAGRAPH_DENSE_BS are mutually exclusive"
    [[ "${list}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] ||
      recipe_die "RECIPE_CUDAGRAPH_SIZES=${list}: expected 'default' or comma-separated positive integers"
    IFS=, read -r -a sizes <<<"${list}"
    for s in "${sizes[@]}"; do
      ((s > prev && s <= cap)) ||
        recipe_die "RECIPE_CUDAGRAPH_SIZES=${list}: expected ascending sizes up to per-rank cap ${cap}"
      prev="${s}"
    done
    recipe_set --cudagraph-capture-sizes "${sizes[@]}"
    RECIPE_VARIANT_GRAPH+=("cudagraph_sizes=${list//,/-}")
    return 0
  fi
  [[ "${dense}" == default ]] && return 0
  [[ "${dense}" == max ]] && dense="${cap}"
  [[ "${dense}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_CUDAGRAPH_DENSE_BS=${dense}: expected 'default', 'max' or a positive integer"
  ((dense <= cap)) ||
    recipe_die "RECIPE_CUDAGRAPH_DENSE_BS=${dense} > ${cap}, the per-rank capture cap min(cudagraph max batch $1, max-num-seqs // data-parallel-size = $2): the engine drops every capture size above it (execution/forward_step.py get_batch_sizes_to_capture)"
  mapfile -t sizes < <({ recipe_get_all --cudagraph-capture-sizes; seq 1 "${dense}"; } | sort -n -u)
  recipe_set --cudagraph-capture-sizes "${sizes[@]}"
  RECIPE_VARIANT_GRAPH+=("cudagraph_dense_bs=${dense}")
}

# Observability and serving-limit variants (see the header; toolkit port only): RECIPE_VARIANT_OBS holds the key=value
# items recipe_json names last in variant and variant_id, RECIPE_VARIANT_OBS_RECORD those it names in variant only (a
# per-run endpoint or address). Off or default adds nothing, so every earlier record is unchanged.
recipe_apply_observability_variant() {
  local endpoint="${RECIPE_OTLP_TRACES_ENDPOINT:-off}" ratio="${RECIPE_TRACE_SAMPLE_RATIO:-default}"
  local stats="${RECIPE_LOG_REQUEST_STATS:-off}" kvstore="${RECIPE_KVSTORE:-off}" nvtx="${RECIPE_NVTX:-off}"
  local snapshot="${RECIPE_RETRACTION_SNAPSHOT_RATIO-default}"
  local timeout="${RECIPE_REQUEST_TIMEOUT_SECS:-default}" retries="${RECIPE_DISABLE_RETRIES:-off}"
  local dist="${RECIPE_DIST_INIT_ADDR:-default}" engine=() gateway=() out=() i
  RECIPE_VARIANT_OBS=()
  RECIPE_VARIANT_OBS_RECORD=()
  if [[ "${endpoint}" == off ]]; then
    [[ "${ratio}" == default ]] ||
      recipe_die "RECIPE_TRACE_SAMPLE_RATIO=${ratio}: needs RECIPE_OTLP_TRACES_ENDPOINT (without an endpoint the engine exports no span)"
  else
    local url='^https?://[A-Za-z0-9.-]+(:[0-9]+)?(/[^[:space:]]*)?$'
    [[ "${endpoint}" =~ ${url} ]] ||
      recipe_die "RECIPE_OTLP_TRACES_ENDPOINT=${endpoint}: expected off or an http(s)://HOST:PORT/PATH URL (the engine POSTs OTLP/HTTP JSON to it, ts-control trace.rs)"
    [[ "${ratio}" == default ]] && ratio=1
    [[ "${ratio}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v r="${ratio}" 'BEGIN { exit !(r > 0 && r <= 1) }' ||
      recipe_die "RECIPE_TRACE_SAMPLE_RATIO=${ratio}: expected 'default' (1) or a share in (0, 1]; at 0 the engine builds no exporter and traces nothing (ts-host lib.rs)"
    engine+=(--otlp-traces-endpoint "${endpoint}" --trace-sample-ratio "${ratio}")
    RECIPE_VARIANT_OBS+=("otlp_traces=on" "trace_sample_ratio=${ratio}")
    RECIPE_VARIANT_OBS_RECORD+=("otlp_traces_endpoint=${endpoint}")
  fi
  case "${stats}" in
    off) ;;
    on) engine+=(--enable-log-request-stats); RECIPE_VARIANT_OBS+=("log_request_stats=on") ;;
    *) recipe_die "RECIPE_LOG_REQUEST_STATS=${stats}: expected off or on" ;;
  esac
  case "${nvtx}" in
    off) ;;
    on) engine+=(--enable-nvtx); RECIPE_VARIANT_OBS+=("nvtx=on") ;;
    *) recipe_die "RECIPE_NVTX=${nvtx}: expected off or on" ;;
  esac
  local seed="${RECIPE_SEED-default}" trust="${RECIPE_TRUST_REMOTE_CODE-on}" name value key
  if [[ "${seed}" != default ]]; then
    [[ "${seed}" =~ ^(0|[1-9][0-9]{0,9})$ ]] && ((seed <= 4294967295)) ||
      recipe_die "RECIPE_SEED=${seed}: expected 'default' or an unsigned 32-bit integer"
    engine+=(--seed "${seed}")
    RECIPE_VARIANT_OBS+=("seed=${seed}")
  fi
  case "${trust}" in
    on) ;;
    off) recipe_drop --trust-remote-code; RECIPE_VARIANT_OBS+=("trust_remote_code=off") ;;
    *) recipe_die "RECIPE_TRUST_REMOTE_CODE=${trust}: expected on or off" ;;
  esac
  for name in RECIPE_ENGINE_STARTUP_TIMEOUT RECIPE_WORKER_STARTUP_TIMEOUT_SECS RECIPE_MAX_CONCURRENT_REQUESTS \
    RECIPE_RATE_LIMIT_TOKENS_PER_SECOND; do
    value="${!name-default}"
    recipe_positive_or_default "${name}" "${value}"
    [[ "${value}" == default ]] && continue
    key="${name#RECIPE_}"
    key="${key,,}"
    if [[ "${name}" == RECIPE_ENGINE_STARTUP_TIMEOUT ]]; then
      recipe_set --engine-startup-timeout "${value}"
    else
      gateway+=("--${key//_/-}" "${value}")
    fi
    RECIPE_VARIANT_OBS+=("${key}=${value}")
  done
  recipe_memory_records_variant
  ((${#engine[@]} == 0)) || recipe_insert_after --sampling-backend "${engine[@]}"
  if [[ "${kvstore}" != off ]]; then
    [[ "${kvstore}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v k="${kvstore}" 'BEGIN { exit !(k > 0) }' ||
      recipe_die "RECIPE_KVSTORE=${kvstore}: expected off or a KVStore ratio > 0 (--kvstore-ratio: host L2 blocks per device block)"
    for ((i = 0; i < ${#TS_ARGV[@]}; i++)); do
      [[ "${TS_ARGV[i]}" == --disable-kvstore ]] || out+=("${TS_ARGV[i]}")
    done
    ((${#out[@]} < ${#TS_ARGV[@]})) || recipe_die "RECIPE_KVSTORE=${kvstore}: --disable-kvstore is not in the argv"
    TS_ARGV=("${out[@]}")
    recipe_set --kvstore-ratio "${kvstore}"
    RECIPE_VARIANT_OBS+=("kvstore=${kvstore}")
  fi
  case "${snapshot}" in
    default) ;;
    0)
      recipe_insert_after --kvstore-ratio --retraction-snapshot-ratio 0
      RECIPE_VARIANT_OBS+=("retraction_snapshot_ratio=0")
      ;;
    *) recipe_die "RECIPE_RETRACTION_SNAPSHOT_RATIO=${snapshot}: expected 'default' or 0" ;;
  esac
  recipe_positive_or_default RECIPE_REQUEST_TIMEOUT_SECS "${timeout}"
  if [[ "${timeout}" != default ]]; then
    gateway+=(--request-timeout-secs "${timeout}")
    RECIPE_VARIANT_OBS+=("request_timeout_secs=${timeout}")
  fi
  case "${retries}" in
    off) ;;
    on) gateway+=(--disable-retries); RECIPE_VARIANT_OBS+=("disable_retries=on") ;;
    *) recipe_die "RECIPE_DISABLE_RETRIES=${retries}: expected off or on" ;;
  esac
  ((${#gateway[@]} == 0)) || recipe_insert_after --policy "${gateway[@]}"
  if [[ "${dist}" != default ]]; then
    local hostport='^[A-Za-z0-9.-]+:([0-9]{4,5})$'
    [[ "${dist}" =~ ${hostport} ]] && ((10#${BASH_REMATCH[1]} >= 1024 && 10#${BASH_REMATCH[1]} <= 65535)) ||
      recipe_die "RECIPE_DIST_INIT_ADDR=${dist}: expected 'default' or HOST:PORT with PORT in 1024-65535"
    if recipe_get --dist-init-addr >/dev/null; then
      recipe_set --dist-init-addr "${dist}"
    else
      recipe_insert_after --attn-tp-size --dist-init-addr "${dist}"
    fi
    RECIPE_VARIANT_OBS_RECORD+=("dist_init_addr=${dist}")
  fi
}

# recipe_memory_records_variant: RECIPE_MEMORY_LOG, RECIPE_MEMORY_LOG_LARGEST_FREE, RECIPE_MEMORY_WATCHDOG_GIB,
# RECIPE_MEMORY_WATCHDOG_DIR, RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S and RECIPE_MEMORY_WATCHDOG_HISTORY (see the header), called by
# recipe_apply_observability_variant: appends their flags to its engine array and their items to RECIPE_VARIANT_OBS
# (the directory to RECIPE_VARIANT_OBS_RECORD). All unset adds nothing.
recipe_memory_records_variant() {
  local log="${RECIPE_MEMORY_LOG:-off}" largest="${RECIPE_MEMORY_LOG_LARGEST_FREE:-default}"
  local gib="${RECIPE_MEMORY_WATCHDOG_GIB:-off}" dir="${RECIPE_MEMORY_WATCHDOG_DIR:-}"
  local interval="${RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S:-default}" history="${RECIPE_MEMORY_WATCHDOG_HISTORY:-default}"
  case "${log}" in
    off)
      [[ "${largest}" == default ]] ||
        recipe_die "RECIPE_MEMORY_LOG_LARGEST_FREE=${largest}: needs RECIPE_MEMORY_LOG=on" ;;
    on)
      engine+=(--memory-log)
      RECIPE_VARIANT_OBS+=("memory_log=on")
      if [[ "${largest}" != default ]]; then
        [[ "${largest}" =~ ^(0|[1-9][0-9]*)$ ]] ||
          recipe_die "RECIPE_MEMORY_LOG_LARGEST_FREE=${largest}: expected 'default' or an integer >= 0 (records between two largest-free reads; 0 never)"
        engine+=(--memory-log-largest-free-interval "${largest}")
        RECIPE_VARIANT_OBS+=("memory_log_largest_free=${largest}")
      fi ;;
    *) recipe_die "RECIPE_MEMORY_LOG=${log}: expected off or on" ;;
  esac
  if [[ "${gib}" == off ]]; then
    [[ -z "${dir}" ]] || recipe_die "RECIPE_MEMORY_WATCHDOG_DIR=${dir}: needs RECIPE_MEMORY_WATCHDOG_GIB"
    [[ "${interval}" == default ]] ||
      recipe_die "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S=${interval}: needs RECIPE_MEMORY_WATCHDOG_GIB"
    [[ "${history}" == default ]] ||
      recipe_die "RECIPE_MEMORY_WATCHDOG_HISTORY=${history}: needs RECIPE_MEMORY_WATCHDOG_GIB"
    return 0
  fi
  [[ "${gib}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v g="${gib}" 'BEGIN { exit !(g > 0) }' ||
    recipe_die "RECIPE_MEMORY_WATCHDOG_GIB=${gib}: expected off or GiB of free device memory > 0"
  [[ "${dir}" == /* && "${dir}" != *[[:space:]]* ]] ||
    recipe_die "RECIPE_MEMORY_WATCHDOG_DIR=${dir:-(unset)}: RECIPE_MEMORY_WATCHDOG_GIB needs an absolute directory without spaces for its dumps (e.g. <run dir>/memory-watchdog)"
  engine+=(--memory-watchdog-gib "${gib}" --memory-watchdog-dir "${dir}")
  RECIPE_VARIANT_OBS+=("memory_watchdog_gib=${gib}")
  RECIPE_VARIANT_OBS_RECORD+=("memory_watchdog_dir=${dir}")
  if [[ "${interval}" != default ]]; then
    [[ "${interval}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v s="${interval}" 'BEGIN { exit !(s > 0) }' ||
      recipe_die "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S=${interval}: expected 'default' (120) or seconds > 0"
    engine+=(--memory-watchdog-min-interval-s "${interval}")
    RECIPE_VARIANT_OBS+=("memory_watchdog_min_interval_s=${interval}")
  fi
  case "${history}" in
    default) ;;
    python | all) engine+=(--memory-watchdog-history-stacks "${history}") ;;
    off) engine+=(--memory-watchdog-history-entries 0) ;;
    *) recipe_die "RECIPE_MEMORY_WATCHDOG_HISTORY=${history}: expected default, python, all or off" ;;
  esac
  [[ "${history}" == default ]] || RECIPE_VARIANT_OBS+=("memory_watchdog_history=${history}")
}

# Expert-placement variants (see the header): RECIPE_VARIANT_PLACEMENT holds the variant items, named last.
recipe_apply_expert_placement_variant() {
  local record="${RECIPE_EXPERT_LOAD_RECORD:-off}" plan="${RECIPE_EXPERT_PLACEMENT:-trivial}" flags=() backend
  local redundant="${RECIPE_EP_REDUNDANT_EXPERTS:-off}"
  local draft_plan="${RECIPE_DRAFT_EXPERT_PLACEMENT:-trivial}"
  RECIPE_VARIANT_PLACEMENT=()
  case "${record}" in
    off) ;;
    on) flags+=(--expert-distribution-recorder-mode stat); RECIPE_VARIANT_PLACEMENT+=("expert_load_record=on") ;;
    *) recipe_die "RECIPE_EXPERT_LOAD_RECORD=${record}: expected off or on" ;;
  esac
  if [[ "${plan}" != trivial ]]; then
    [[ "${plan}" == *.pt && -f "${plan}" ]] ||
      recipe_die "RECIPE_EXPERT_PLACEMENT=${plan}: expected trivial or an existing .pt placement file (tokenspeed expert-placement --out)"
    flags+=(--init-expert-location "${plan}")
    RECIPE_VARIANT_PLACEMENT+=("expert_placement=sha256:$(sha256sum "${plan}" | cut -d' ' -f1)")
  fi
  if [[ "${redundant}" != off ]]; then
    [[ "${redundant}" =~ ^[1-9][0-9]*$ ]] ||
      recipe_die "RECIPE_EP_REDUNDANT_EXPERTS=${redundant}: expected off or a positive count of redundant experts"
    # A trivial seed of E + N slots only under live rebalancing, which moves them (TokenSpeed's init_trivial).
    [[ "${plan}" != trivial || "${RECIPE_EPLB:-off}" == on ]] ||
      recipe_die "RECIPE_EP_REDUNDANT_EXPERTS=${redundant}: needs RECIPE_EXPERT_PLACEMENT, a placement with that many redundant experts (tokenspeed expert-placement --redundant-experts ${redundant} --out FILE.pt), or RECIPE_EPLB=on to start live rebalancing from the trivial placement of that many more slots"
    flags+=(--ep-num-redundant-experts "${redundant}")
    RECIPE_VARIANT_PLACEMENT+=("ep_redundant_experts=${redundant}")
  fi
  if [[ "${draft_plan}" != trivial ]]; then
    [[ "${draft_plan}" == *.pt && -f "${draft_plan}" ]] ||
      recipe_die "RECIPE_DRAFT_EXPERT_PLACEMENT=${draft_plan}: expected trivial or an existing .pt placement file (tokenspeed expert-placement --records <*.draft-expert-load.pt> --out)"
    flags+=(--init-draft-expert-location "${draft_plan}")
    RECIPE_VARIANT_PLACEMENT+=("draft_expert_placement=sha256:$(sha256sum "${draft_plan}" | cut -d' ' -f1)")
  fi
  recipe_apply_eplb_variant "${record}"
  ((${#flags[@]} > 0)) || return 0
  backend="$(recipe_get --moe-backend || true)"
  [[ "${backend}" == gluon_petit ]] ||
    recipe_die "RECIPE_EXPERT_LOAD_RECORD, RECIPE_EXPERT_PLACEMENT, RECIPE_EP_REDUNDANT_EXPERTS and RECIPE_DRAFT_EXPERT_PLACEMENT: TokenSpeed serves a DeepSeek V4.1 expert placement only under --moe-backend gluon_petit; this recipe uses ${backend:-?}"
  recipe_insert_after --ep-size "${flags[@]}" --ep-dispatch-algorithm static
}

# Live expert rebalancing (see the header): called by recipe_apply_expert_placement_variant with its record value; adds
# to that function's flags and RECIPE_VARIANT_PLACEMENT (RECIPE_EPLB_ROUTE_HASH=on to RECIPE_SERVER_ENV, no flag;
# RECIPE_EPLB_MIN_BALANCE_GAIN's flag after the draft's). RECIPE_EPLB off (the default) with every RECIPE_EPLB_* at
# its default adds nothing; any of them set without RECIPE_EPLB=on is refused.
recipe_apply_eplb_variant() {
  local record="$1" eplb="${RECIPE_EPLB:-off}" interval="${RECIPE_EPLB_INTERVAL:-}"
  local window="${RECIPE_EPLB_WINDOW:-default}" chunk="${RECIPE_EPLB_LAYERS_PER_CHUNK:-default}"
  local algorithm="${RECIPE_EPLB_ALGORITHM:-auto}" draft="${RECIPE_EPLB_BALANCE_DRAFT:-off}" backend
  local route_hash="${RECIPE_EPLB_ROUTE_HASH:-off}" min_gain="${RECIPE_EPLB_MIN_BALANCE_GAIN:-default}"
  local stride="${RECIPE_EPLB_STEADY_STRIDE:-default}"
  case "${eplb}" in off | on) ;; *) recipe_die "RECIPE_EPLB=${eplb}: expected off or on" ;; esac
  [[ "${stride}" == default || "${stride}" =~ ^([2-9]|[1-9][0-9]+)$ ]] ||
    recipe_die "RECIPE_EPLB_STEADY_STRIDE=${stride}: expected default or an integer N >= 2 (TOKENSPEED_EPLB_STEADY_STRIDE: every N-th live rebalance planned after the first 12)"
  case "${draft}" in off | on) ;; *) recipe_die "RECIPE_EPLB_BALANCE_DRAFT=${draft}: expected off or on" ;; esac
  case "${route_hash}" in
    off)
      [[ -z "${TOKENSPEED_PETIT_EPLB_ROUTE_HASH+set}" ]] ||
        recipe_die "TOKENSPEED_PETIT_EPLB_ROUTE_HASH=${TOKENSPEED_PETIT_EPLB_ROUTE_HASH} is set in the caller's environment: it chooses every rank's replica under live rebalancing, so set RECIPE_EPLB_ROUTE_HASH=on instead (or unset it)"
      ;;
    on) ;;
    *) recipe_die "RECIPE_EPLB_ROUTE_HASH=${route_hash}: expected off or on" ;;
  esac
  case "${algorithm}" in
    auto | deepseek | deepseek_hierarchical | vector_lpt) ;;
    *) recipe_die "RECIPE_EPLB_ALGORITHM=${algorithm}: expected auto, deepseek, deepseek_hierarchical or vector_lpt (TokenSpeed --eplb-algorithm)" ;;
  esac
  [[ -z "${interval}" || "${interval}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_EPLB_INTERVAL=${interval}: expected a positive count of forwards (--eplb-rebalance-num-iterations N > 0)"
  [[ "${window}" == default || "${window}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_EPLB_WINDOW=${window}: expected default or a positive count of forwards (--eplb-window-size W)"
  [[ "${chunk}" == default || "${chunk}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_EPLB_LAYERS_PER_CHUNK=${chunk}: expected default or a positive count of MoE layers (--eplb-rebalance-layers-per-chunk L)"
  [[ "${min_gain}" == default || "${min_gain}" =~ ^[0-9]+(\.[0-9]+)?$ ]] ||
    recipe_die "RECIPE_EPLB_MIN_BALANCE_GAIN=${min_gain}: expected default or a decimal G >= 0 such as 0.02 (--eplb-min-balance-gain G, a finite number >= 0)"
  if [[ "${eplb}" == off ]]; then
    [[ -z "${interval}" && "${window}" == default && "${chunk}" == default && "${algorithm}" == auto && "${draft}" == off ]] ||
      recipe_die "RECIPE_EPLB_INTERVAL, RECIPE_EPLB_WINDOW, RECIPE_EPLB_LAYERS_PER_CHUNK, RECIPE_EPLB_ALGORITHM and RECIPE_EPLB_BALANCE_DRAFT need RECIPE_EPLB=on (TokenSpeed: \"Online EPLB options have no effect without --enable-eplb\")"
    [[ "${route_hash}" == off ]] ||
      recipe_die "RECIPE_EPLB_ROUTE_HASH=on needs RECIPE_EPLB=on (TokenSpeed reads TOKENSPEED_PETIT_EPLB_ROUTE_HASH only on a Gluon Petit layer under --enable-eplb)"
    [[ "${min_gain}" == default ]] ||
      recipe_die "RECIPE_EPLB_MIN_BALANCE_GAIN=${min_gain} needs RECIPE_EPLB=on (TokenSpeed: \"Online EPLB options have no effect without --enable-eplb\")"
    [[ "${stride}" == default ]] ||
      recipe_die "RECIPE_EPLB_STEADY_STRIDE=${stride} needs RECIPE_EPLB=on (TokenSpeed reads TOKENSPEED_EPLB_STEADY_STRIDE only in the live rebalancer)"
    return 0
  fi
  [[ -n "${interval}" ]] ||
    recipe_die "RECIPE_EPLB=on needs RECIPE_EPLB_INTERVAL (TokenSpeed: --enable-eplb requires --eplb-rebalance-num-iterations N > 0, no default)"
  if [[ "${window}" != default ]] && ((window > interval)); then
    recipe_die "RECIPE_EPLB_WINDOW=${window} > RECIPE_EPLB_INTERVAL=${interval}: --eplb-window-size must be in [1, --eplb-rebalance-num-iterations]"
  fi
  backend="$(recipe_get --moe-backend || true)"
  [[ "${backend}" == gluon_petit ]] ||
    recipe_die "RECIPE_EPLB=on: the recipe serves DeepSeek V4.1 live rebalancing only under --moe-backend gluon_petit; this recipe uses ${backend:-?}"
  [[ "${record}" == on ]] || flags+=(--expert-distribution-recorder-mode stat)
  flags+=(--enable-eplb --eplb-rebalance-num-iterations "${interval}")
  RECIPE_VARIANT_PLACEMENT+=("eplb=on" "eplb_interval=${interval}")
  if [[ "${window}" != default ]]; then
    flags+=(--eplb-window-size "${window}")
    RECIPE_VARIANT_PLACEMENT+=("eplb_window=${window}")
  fi
  if [[ "${chunk}" != default ]]; then
    flags+=(--eplb-rebalance-layers-per-chunk "${chunk}")
    RECIPE_VARIANT_PLACEMENT+=("eplb_layers_per_chunk=${chunk}")
  fi
  if [[ "${algorithm}" != auto ]]; then
    flags+=(--eplb-algorithm "${algorithm}")
    RECIPE_VARIANT_PLACEMENT+=("eplb_algorithm=${algorithm}")
  fi
  if [[ "${draft}" == on ]]; then
    flags+=(--eplb-balance-draft)
    RECIPE_VARIANT_PLACEMENT+=("eplb_balance_draft=on")
  else
    flags+=(--no-eplb-balance-draft)
  fi
  recipe_env_switch RECIPE_EPLB_ROUTE_HASH TOKENSPEED_PETIT_EPLB_ROUTE_HASH eplb_route_hash=on \
    RECIPE_VARIANT_PLACEMENT
  if [[ "${min_gain}" != default ]]; then
    flags+=(--eplb-min-balance-gain "${min_gain}")
    RECIPE_VARIANT_PLACEMENT+=("eplb_min_gain=${min_gain}")
  fi
  if [[ "${stride}" != default ]]; then
    RECIPE_SERVER_ENV+=("TOKENSPEED_EPLB_STEADY_STRIDE=${stride}")
    RECIPE_VARIANT_PLACEMENT+=("eplb_steady_stride=${stride}")
  fi
}

# Petit sub-batch variant (see the header): RECIPE_VARIANT_SUBBATCH holds its item, named last.
recipe_apply_petit_sub_batch_variant() {
  local sub="${RECIPE_PETIT_SUB_BATCH:-off}" backend bound="${RECIPE_LAYOUT_MAX_PREFILL_CHUNK}"
  RECIPE_VARIANT_SUBBATCH=()
  [[ "${sub}" != off ]] || return 0
  [[ "${sub}" =~ ^[1-9][0-9]*$ ]] ||
    recipe_die "RECIPE_PETIT_SUB_BATCH=${sub}: expected off or a positive integer (tokens a rank per Petit call)"
  backend="$(recipe_get --moe-backend || true)"
  [[ "${backend}" == gluon_petit ]] ||
    recipe_die "RECIPE_PETIT_SUB_BATCH=${sub}: TokenSpeed splits only Gluon Petit MoE calls, only under --moe-backend gluon_petit; this recipe uses ${backend:-?}"
  if [[ -n "${bound}" ]] && ((sub > bound)); then
    recipe_die "RECIPE_PETIT_SUB_BATCH=${sub} > ${bound}: ${RECIPE_LAYOUT_MAX_PREFILL_CHUNK_WHY}"
  fi
  [[ " ${TS_ARGV[*]} " == *" --disable-prefill-graph "* ]] ||
    recipe_die "RECIPE_PETIT_SUB_BATCH=${sub}: TokenSpeed refuses Petit sub-batches with prefill graphs (--gluon-petit-sub-batch-tokens requires --disable-prefill-graph); leave RECIPE_PREFILL_GRAPH off"
  recipe_insert_after --all2all-backend --gluon-petit-sub-batch-tokens "${sub}"
  RECIPE_VARIANT_SUBBATCH+=("petit_sub_batch=${sub}")
}

# recipe_env_switch VAR ENV ITEM ITEMS: the one on/off server-environment switch. VAR off (default) | on; on appends
# ENV=1 to RECIPE_SERVER_ENV and ITEM to the array named ITEMS; any other value is refused.
recipe_env_switch() {
  local name="$1" env="$2" item="$3" value="${!1:-off}"
  local -n items="$4"
  case "${value}" in
    off) ;;
    on) RECIPE_SERVER_ENV+=("${env}=1"); items+=("${item}") ;;
    *) recipe_die "${name}=${value}: expected off or on" ;;
  esac
}

# Rank host variants (see the header): RECIPE_VARIANT_HOST holds their items, named last; their variables are
# appended to RECIPE_SERVER_ENV, and RECIPE_UNSET_ENV unsets every one of them on start.
RECIPE_UNSET_ENV+=(TOKENSPEED_ROCM_NUMA_AFFINITY TOKENSPEED_GC_YOUNG_INTERVAL TOKENSPEED_GC_GEN0_THRESHOLD)
RECIPE_UNSET_ENV+=(TOKENSPEED_EPLB_STEADY_STRIDE)  # RECIPE_EPLB_STEADY_STRIDE's (recipe_apply_eplb_variant)
recipe_apply_host_variant() {
  local young="${RECIPE_GC_YOUNG_INTERVAL:-off}" gen0="${RECIPE_GC_GEN0_THRESHOLD:-default}"
  RECIPE_VARIANT_HOST=()
  recipe_env_switch RECIPE_NUMA_AFFINITY TOKENSPEED_ROCM_NUMA_AFFINITY numa_affinity=on RECIPE_VARIANT_HOST
  if [[ "${young}" != off ]]; then
    [[ "${young}" =~ ^[1-9][0-9]*$ ]] ||
      recipe_die "RECIPE_GC_YOUNG_INTERVAL=${young}: expected off or a positive integer (forwarded rounds)"
    RECIPE_SERVER_ENV+=("TOKENSPEED_GC_YOUNG_INTERVAL=${young}")
    RECIPE_VARIANT_HOST+=("gc_young_interval=${young}")
  fi
  recipe_positive_or_default RECIPE_GC_GEN0_THRESHOLD "${gen0}"
  if [[ "${gen0}" != default ]]; then
    RECIPE_SERVER_ENV+=("TOKENSPEED_GC_GEN0_THRESHOLD=${gen0}")
    RECIPE_VARIANT_HOST+=("gc_gen0_threshold=${gen0}")
  fi
}

# Selected-attention kernel variant (see the header): RECIPE_VARIANT_WAVES holds its item, named last; its variable
# is appended to RECIPE_SERVER_ENV, and RECIPE_UNSET_ENV unsets it on start.
RECIPE_UNSET_ENV+=(TOKENSPEED_DSV41_SELECTED_WAVES)
recipe_apply_selected_waves_variant() {
  RECIPE_VARIANT_WAVES=()
  recipe_env_switch RECIPE_SELECTED_WAVES TOKENSPEED_DSV41_SELECTED_WAVES selected_waves=on RECIPE_VARIANT_WAVES
}

# Indexer balance variants (see the header): RECIPE_VARIANT_INDEX_BALANCE holds their items, named last; their
# variables are appended to RECIPE_SERVER_ENV, and RECIPE_UNSET_ENV unsets them on start.
RECIPE_UNSET_ENV+=(TOKENSPEED_DSV41_INDEX_BALANCED_SELECT TOKENSPEED_DSV41_INDEX_BALANCED_SCORE)
recipe_apply_index_balanced_variant() {
  RECIPE_VARIANT_INDEX_BALANCE=()
  recipe_env_switch RECIPE_INDEX_BALANCED_SELECT TOKENSPEED_DSV41_INDEX_BALANCED_SELECT index_balanced_select=on \
    RECIPE_VARIANT_INDEX_BALANCE
  recipe_env_switch RECIPE_INDEX_BALANCED_SCORE TOKENSPEED_DSV41_INDEX_BALANCED_SCORE index_balanced_score=on \
    RECIPE_VARIANT_INDEX_BALANCE
}

# KV row format variant (see the header): RECIPE_VARIANT_KV_E4M3 holds its item, named last; its variable is appended
# to RECIPE_SERVER_ENV (on: =1, v41: =0). Off refuses the variable in the caller's environment rather than unsetting
# it, so a job that set it by hand learns that its recipe_env must name it.
recipe_apply_kv_e4m3_variant() {
  RECIPE_VARIANT_KV_E4M3=()
  local value="${RECIPE_KV_E4M3:-off}"
  if [[ "${value}" == off && -n "${TOKENSPEED_DSV41_KV_E4M3+set}" ]]; then
    if [[ "${TOKENSPEED_DSV41_KV_E4M3}" == 1 ]]; then
      recipe_die "TOKENSPEED_DSV41_KV_E4M3=${TOKENSPEED_DSV41_KV_E4M3} is set in the caller's environment: it sizes the KV pool, so set RECIPE_KV_E4M3=on instead (or unset it)"
    fi
    recipe_die "TOKENSPEED_DSV41_KV_E4M3=${TOKENSPEED_DSV41_KV_E4M3} is set in the caller's environment: it sizes the KV pool, so set RECIPE_KV_E4M3=v41 instead (the V4.1 rows; or unset it)"
  fi
  case "${value}" in
    off | on) recipe_env_switch RECIPE_KV_E4M3 TOKENSPEED_DSV41_KV_E4M3 kv_e4m3=on RECIPE_VARIANT_KV_E4M3 ;;
    v41) RECIPE_SERVER_ENV+=("TOKENSPEED_DSV41_KV_E4M3=0"); RECIPE_VARIANT_KV_E4M3+=("kv_e4m3=v41") ;;
    *) recipe_die "RECIPE_KV_E4M3=${value}: expected off, on or v41" ;;
  esac
}

# Device-memory variants (see the header): RECIPE_VARIANT_MEMORY holds their items, named last; the runtime and
# allocator variables are appended to RECIPE_SERVER_ENV, and RECIPE_UNSET_ENV unsets them on start.
RECIPE_UNSET_ENV+=(HSA_NO_SCRATCH_RECLAIM PYTORCH_HIP_ALLOC_CONF)
recipe_apply_memory_variant() {
  local fraction="${RECIPE_GPU_MEMORY_UTILIZATION:-default}" reserve="${RECIPE_TORCH_MEMORY_RESERVE_GIB:-off}"
  local reclaim="${RECIPE_HSA_NO_SCRATCH_RECLAIM:-default}" conf="${RECIPE_PYTORCH_ALLOC_CONF:-default}"
  local option='[a-z_]+:[A-Za-z0-9_.]+'
  RECIPE_VARIANT_MEMORY=()
  if [[ "${fraction}" != default ]]; then
    [[ "${fraction}" =~ ^0\.[0-9]*[1-9]$ ]] ||
      recipe_die "RECIPE_GPU_MEMORY_UTILIZATION=${fraction}: expected 'default' or a decimal in (0, 1) such as 0.85, with no trailing zero"
    recipe_set --gpu-memory-utilization "${fraction}"
    RECIPE_VARIANT_MEMORY+=("gpu_memory_utilization=${fraction}")
  fi
  if [[ "${reserve}" != off ]]; then
    [[ "${reserve}" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v g="${reserve}" 'BEGIN { exit !(g > 0) }' ||
      recipe_die "RECIPE_TORCH_MEMORY_RESERVE_GIB=${reserve}: expected off or GiB of device memory > 0 the allocator leaves free"
    recipe_insert_after --gpu-memory-utilization --torch-memory-reserve-gib "${reserve}"
    RECIPE_VARIANT_MEMORY+=("torch_memory_reserve_gib=${reserve}")
  fi
  case "${reclaim}" in
    default) ;;
    0 | 1)
      RECIPE_SERVER_ENV+=("HSA_NO_SCRATCH_RECLAIM=${reclaim}")
      RECIPE_VARIANT_MEMORY+=("hsa_no_scratch_reclaim=${reclaim}") ;;
    *) recipe_die "RECIPE_HSA_NO_SCRATCH_RECLAIM=${reclaim}: expected default, 0 or 1" ;;
  esac
  if [[ "${conf}" != default ]]; then
    [[ "${conf}" =~ ^${option}(,${option})*$ ]] ||
      recipe_die "RECIPE_PYTORCH_ALLOC_CONF=${conf}: expected default or OPT:VAL[,OPT:VAL...] (OPT lowercase letters and '_', VAL letters, digits, '_' and '.'), e.g. expandable_segments:True"
    RECIPE_SERVER_ENV+=("PYTORCH_HIP_ALLOC_CONF=${conf}")
    RECIPE_UNSET_ENV+=(PYTORCH_CUDA_ALLOC_CONF)
    RECIPE_VARIANT_MEMORY+=("pytorch_alloc_conf=${conf//,/+}")
  fi
}

# recipe_drop FLAG: remove FLAG and its value(s) from TS_ARGV; FLAG must be in it.
recipe_drop() {
  local flag="$1" found=0 i=0 out=()
  while ((i < ${#TS_ARGV[@]})); do
    if [[ "${TS_ARGV[i]}" == "${flag}" ]]; then
      found=1
      i=$((i + 1))
      while ((i < ${#TS_ARGV[@]})) && [[ "${TS_ARGV[i]}" != --* ]]; do i=$((i + 1)); done
    else
      out+=("${TS_ARGV[i]}")
      i=$((i + 1))
    fi
  done
  ((found)) || recipe_die "recipe_drop: ${flag} is not in the argv"
  TS_ARGV=("${out[@]}")
}

# Engram storage variants (see the header): RECIPE_VARIANT_ENGRAM holds their item, named last.
recipe_apply_engram_variant() {
  local table="${RECIPE_ENGRAM_HOST_TABLE:-on}" layout="${RECIPE_ENGRAM_HOST_TABLE_LAYOUT:-sharded}" dp
  local iris="${RECIPE_ENGRAM_IRIS_SHARDS:-off}"
  RECIPE_VARIANT_ENGRAM=()
  case "${table}" in
    on | off) ;;
    *) recipe_die "RECIPE_ENGRAM_HOST_TABLE=${table}: expected on or off" ;;
  esac
  case "${layout}" in
    sharded | shared | auto) ;;
    *) recipe_die "RECIPE_ENGRAM_HOST_TABLE_LAYOUT=${layout}: expected sharded, shared or auto (TokenSpeed --engram-host-table-layout)" ;;
  esac
  case "${iris}" in
    off)
      [[ -z "${TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS+set}" ]] ||
        recipe_die "TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS=${TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS} is set in the caller's environment: it chooses every rank's Engram storage, so set RECIPE_ENGRAM_IRIS_SHARDS=on instead (or unset it)"
      ;;
    on)
      [[ "${table}" == off ]] ||
        recipe_die "RECIPE_ENGRAM_IRIS_SHARDS=on: needs RECIPE_ENGRAM_HOST_TABLE=off (with --engram-host-table the host table is taken first and TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS does nothing)"
      ;;
    *) recipe_die "RECIPE_ENGRAM_IRIS_SHARDS=${iris}: expected off or on" ;;
  esac
  if [[ "${table}" == on ]]; then
    [[ "${layout}" == sharded ]] && return 0
    recipe_get --engram-host-table-layout >/dev/null ||
      recipe_die "RECIPE_ENGRAM_HOST_TABLE_LAYOUT=${layout}: the layout puts no --engram-host-table-layout in its argv"
    recipe_set --engram-host-table-layout "${layout}"
    RECIPE_VARIANT_ENGRAM+=("engram_host_table_layout=${layout}")
    return 0
  fi
  [[ "${layout}" == sharded ]] ||
    recipe_die "RECIPE_ENGRAM_HOST_TABLE_LAYOUT=${layout}: needs RECIPE_ENGRAM_HOST_TABLE=on (off leaves --engram-host-table and its layout out of the argv)"
  dp="$(recipe_dp_size)"
  ((dp > 1)) ||
    recipe_die "RECIPE_ENGRAM_HOST_TABLE=off: TokenSpeed shards the Engram tables over an Iris heap only under attention DP (#4375 EngramIrisShards.serves: mapping.attn.has_dp); without it they are sharded over attention TP (101.4 GB a rank at TP2, which with the 144 GB of MoE TP2 experts leaves no KV cache)"
  ((dp > 2)) ||
    recipe_die "RECIPE_ENGRAM_HOST_TABLE=off: at --data-parallel-size ${dp} the Iris shards hold 101.4 GB a rank, which with the 144 GB of MoE TP2 experts leaves no KV cache"
  recipe_drop --engram-host-table
  recipe_drop --engram-host-table-layout
  RECIPE_VARIANT_ENGRAM+=("engram_host_table=off")
  recipe_env_switch RECIPE_ENGRAM_IRIS_SHARDS TOKENSPEED_DSV41_ENGRAM_IRIS_SHARDS engram_iris_shards=on \
    RECIPE_VARIANT_ENGRAM
}

# recipe_rename OLD NEW: rename flag OLD (no value) to NEW.
recipe_rename() {
  local i
  for ((i = 0; i < ${#TS_ARGV[@]}; i++)); do
    [[ "${TS_ARGV[i]}" == "$1" ]] && { TS_ARGV[i]="$2"; return 0; }
  done
  recipe_die "recipe_rename: $1 is not in the argv"
}

recipe_json() {
  local self="$1"
  python3 - "${RECIPE_LAYOUT}" "${RECIPE_VARIANT_KV}" "${RECIPE_VARIANT_CHUNK}" \
    "${self}" "${BASH_SOURCE[0]}" "${GPU_IDS-}" "${RECIPE_LAYOUT_REJECTED}" \
    "${RECIPE_VARIANT_DECODE}" "${RECIPE_PREFIX_CACHING:-off}" "${RECIPE_NAN_DETECTION:-off}" \
    "${RECIPE_MAX_NUM_SEQS:-default}" "${RECIPE_CUDAGRAPH_MAX_BS:-default}" \
    "${RECIPE_MAX_MODEL_LEN:-default}" "${RECIPE_VARIANT_AUX}" \
    "$(printf '%s\n' "${RECIPE_SERVER_ENV[@]}")" "${RECIPE_VARIANT_FUSION}" \
    "$(printf '%s\n' "${RECIPE_VARIANT_PETIT[@]}" "${RECIPE_VARIANT_AGENTIC[@]}" \
      "${RECIPE_VARIANT_SCHED[@]}" "${RECIPE_VARIANT_PGRAPH[@]}" "${RECIPE_VARIANT_GRAPH[@]}" \
      "${RECIPE_VARIANT_MONO[@]}" "${RECIPE_VARIANT_OBS[@]}" "${RECIPE_VARIANT_PLACEMENT[@]}" \
      "${RECIPE_VARIANT_SUBBATCH[@]}" "${RECIPE_VARIANT_HOST[@]}" "${RECIPE_VARIANT_WAVES[@]}" \
      "${RECIPE_VARIANT_INDEX_BALANCE[@]}" "${RECIPE_VARIANT_KV_E4M3[@]}" "${RECIPE_VARIANT_MEMORY[@]}" \
      "${RECIPE_VARIANT_ENGRAM[@]}" "${RECIPE_VARIANT_SERIAL[@]}")" \
    "$(printf '%s\n' "${RECIPE_VARIANT_OBS_RECORD[@]}")" \
    "${TS_ARGV[@]}" <<'PY'
import hashlib, json, os, sys
layout, kv, chunk, recipe, common, gpu_ids, rejected, decode, *rest = sys.argv[1:]
requested, aux, server_env, fusion, petit, record_only, argv = (
    rest[:5], rest[5], rest[6], rest[7], rest[8], rest[9], rest[10:])
digest = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
pc, nan, seqs, graph, length, dp, cap = decode.split()
names = ("prefix_caching", "nan_detection", "max_num_seqs", "cudagraph_max_bs", "max_model_len")
# variant_id names only what differs from the recipe's defaults, so earlier ids are unchanged.
extra = "".join(f",{n}={v}" for n, v, r in zip(names, (pc, nan, seqs, graph, length), requested)
                if r not in ("off", "default"))
variant = {"kv_cache_dtype": kv, "prefill_chunk": int(chunk), "prefix_caching": pc,
           "nan_detection": nan, "max_num_seqs": int(seqs), "cudagraph_max_bs": int(graph),
           "max_model_len": int(length), "data_parallel_size": int(dp),
           "max_num_seqs_per_rank": int(seqs) // int(dp),
           "cudagraph_max_bs_per_rank": int(cap)}
# env: every variable recipe_main exports (RECIPE_SERVER_ENV), in export order. Variants among
# them are named in variant and variant_id only when on; the Gluon Petit backend's fixed
# TOKENSPEED_JIT_COMPILE_CHECK=off is not a variant, so it appears in env only.
env = {"HIP_VISIBLE_DEVICES": gpu_ids or None}
env.update(item.split("=", 1) for item in server_env.splitlines() if item)
if aux in ("on", "capture-only"):
    variant["petit_shared_expert_aux_stream"] = aux
    extra += f",petit_shared_expert_aux_stream={aux}"
# Petit fusion switches: named only when not at their default (earlier ids unchanged); a named set
# first, then every switch it resolved to, in the recipe's export order.
if fusion != "none":
    variant["petit_fusion"] = fusion
    extra += f",petit_fusion={fusion}"
for item in petit.splitlines():
    if item:
        key, value = item.split("=", 1)
        variant[key] = value
        extra += f",{key}={value}"
# the observability variants' per-run endpoint and address: in variant only (toolkit port; none when off)
for item in record_only.splitlines():
    if item:
        key, value = item.split("=", 1)
        variant[key] = value
print(json.dumps({
    "schema_version": 1,
    "layout": layout,
    "variant": variant,
    "variant_id": f"kv={kv},chunk={chunk}{extra}",
    "recipe": os.path.abspath(recipe), "recipe_sha256": digest(recipe),
    "common": os.path.abspath(common), "common_sha256": digest(common),
    "env": env,
    "rejected_at_e8fd096e": rejected or None,
    "argv": argv,
}, separators=(",", ":")))
PY
}

# recipe_main SELF [--print-argv]
recipe_main() {
  local self="$1"
  shift
  local print="${RECIPE_PRINT_ARGV:-0}"
  if (($# > 0)); then
    [[ "$1" == --print-argv && $# -eq 1 ]] || recipe_die "usage: $(basename "${self}") [--print-argv]"
    print=1
  fi
  : "${RECIPE_LAYOUT:?layout recipe must set RECIPE_LAYOUT}"
  recipe_apply_variant
  if [[ "${print}" == 1 ]]; then
    recipe_json "${self}"
    exit 0
  fi
  : "${TS_BIN:?set TS_BIN to the ts executable in the pinned runtime}"
  : "${GPU_IDS:?set GPU_IDS to the admitted physical GPU IDs}"
  if [[ -n "${RECIPE_LAYOUT_REJECTED}" && "${RECIPE_FORCE_REJECTED:-0}" != 1 ]]; then
    recipe_die "layout rejected at TokenSpeed e8fd096e: ${RECIPE_LAYOUT_REJECTED} (set RECIPE_FORCE_REJECTED=1 to start anyway)"
  fi
  export HIP_VISIBLE_DEVICES="${GPU_IDS}"
  unset "${RECIPE_UNSET_ENV[@]}"
  ((${#RECIPE_SERVER_ENV[@]} == 0)) || export "${RECIPE_SERVER_ENV[@]}"
  echo "recipe-resolved $(recipe_json "${self}")" >&2
  exec "${TS_BIN}" "${TS_ARGV[@]}"
}
