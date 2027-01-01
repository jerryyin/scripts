#!/usr/bin/env python3
"""Parse a TokenSpeed server log: batch lines and request-finish lines.

Shared by the sustained, end-to-end and correctness tools in this directory.

parse_line(text) returns None for any other line, else a dict with "ts" (epoch seconds or None),
"subsec", "tz_explicit", "line" and "kind":
  "Prefill" | "Mix" | "Decode"  from `ts_control::batch_log` lines, with the fields of FIELD_RES
                                that are present ("dp_rank" defaults to 0 for single-rank logs);
  "Finish"                      from `Req: RID Finish! RequestStats(...)`, with "rid" and "stats"
                                (numbers as int/float, quoted strings unquoted, None as None), or from
                                `Req: RID Finish! Accept_num_tokens_avg: X` with stats {"acc_len": X}.
acceptance_by_rid(paths) maps each request id to its acceptance: the acc_len of its Finish line, either form.
LogTail follows a growing log from its current end.
dp_spread(events, windows) sums "#new-seq" of "Prefill batch." lines per attention-DP rank inside each
named time window [start, end) (in_windows); dp_tokens(events, windows) sums the Prefill and Mix lines'
tokens and line counts the same way (--tokens below).

What the batch-line fields count (TokenSpeed tokenspeed-engine/crates/ts-control/src/batch_log.rs, the same
from 1be88db0 to 377b44e4): a line is written per dispatched round that holds extend (prefill) rows,
"Prefill" when every row extends, "Mix" when decode rows ride along. "#new-seq" is the round's extend rows,
so a prompt chunked over k rounds counts k times; "#new-token" is the tokens every row feeds the round
(extend chunks plus, on a Mix line, the decode rows' tokens); "#cached-token" is the prefix-cache tokens
ahead of the extend rows the rank logs for the first time (a request's first chunk), 0 for later chunks.
The lines carry no request id, so requests per rank cannot be counted exactly from them.

usage: batch_log.py LOG   prints the count of each kind (a quick check that a log parses)
       batch_log.py dp-spread LOG --window NAME=START[,END] [--window ...] [--json]
                    [--tokens [--requests NAME=N ...]]
           new-sequence rows per DP rank in each window; START/END are ISO 8601 times (UTC when no offset
           is given, e.g. 2026-11-12T23:05:00Z) or epoch seconds, as prefix-share --json prints its window
           (window.start, window.end; every mode's NAME=START,END and line-gaps' START,END take both); a window
           without START counts nothing, one without END
           runs to the end of the log. Prints "NAME rank0=K rank1=K ... total=K" per window. K is the sum of
           "#new-seq" over Prefill lines, i.e. prefill rows, not requests: a chunked prompt counts once
           per chunk (over-counting), and a request whose chunks all ran in Mix rounds is not counted
           (under-counting). It shows how evenly placement spread prefill work, not request counts.
           --tokens adds dp_tokens per window and rank (and "all") over its Prefill and Mix lines: new_seq
           (as above) and mix_new_seq (#new-seq of Mix lines), prefilled (#new-token: prompt tokens
           computed, plus the decode rows' tokens on Mix lines) and cached (#cached-token: prompt tokens
           served from the prefix cache), cached_share = cached / (cached + prefilled) (a lower bound of
           the prompt tokens' cache share, as prefilled includes those decode tokens), and the line counts
           prefill_lines, mix_lines and hit_lines (lines with #cached-token > 0), i.e. whether later turns
           of a session reach the rank that holds their prefix. --requests NAME=N (a window's request
           count from the client, e.g. AIPerf's profiled requests) adds prefilled and cached tokens per
           request on that window's "all" row. With --json the output is {"spread": ..., "tokens": ...}.
       batch_log.py line-gaps THRESHOLD_S LOG [LOG ...] [--window START,END] [--summary S[,S...]]
                    [--out-json PATH]
           per log and attention-DP rank, every gap above THRESHOLD_S seconds between consecutive
           Prefill/Mix/Decode lines of that rank, with both lines' kinds and log timestamps (the times of
           prefill-chunk stalls, e.g. as bounds of a GPU-activity window). --window keeps the gaps whose
           two lines both lie in [START, END] (ISO 8601, e.g. an AIPerf profiling window); --summary adds,
           per log and rank and for each threshold S (>= THRESHOLD_S), the count and summed seconds of the
           kept gaps of at least S s ("summary" in --out-json, which then holds {"gaps", "summary"}); a rank with
           batch lines in the window and no kept gap gets its row with n=0 (after the ranks with gaps).
       batch_log.py prefill LOG [LOG ...] (--benchmark-json BJ | --window NAME=START,END ...
                    --prompt-tokens L --requests B) [--chunk-cost] [--tail] [--out-json PATH]
           prefill points (one wave of B simultaneous requests of L prompt tokens, one output token)
           read from the server log. Windows come from an amd-tracking run_evalscope_matrix.py
           benchmark.json (each result's started_at/finished_at; L = prompt_tokens, B = concurrency;
           once any phase name repeats, as the matrix repeats them across concurrencies, every point
           is named PHASE/cB, a phase that does not repeat included)
           or from --window. Per point and attention-DP rank: Prefill/Mix chunks, prefill tokens,
           requests (tokens / L), chunk time (median of same-rank Prefill->Prefill line gaps, i.e.
           round-dispatch to next round-dispatch), p10/p90, by chunk size, prefill span and tok/s.
           A point is valid when the ranks' prefill tokens sum to B*L and no prompt token came from
           the prefix cache. The cache check uses the RequestStats lines when the window has any (B of
           them, each with prompt_tokens == L and cache_tokens == 0); a server that logs no RequestStats
           (e.g. TokenSpeed e8fd096e, whose Finish! lines carry Accept_num_tokens_avg instead) is
           checked from the "#cached-token" of every Prefill/Mix batch line in the window (all present
           and 0). "validity_source" names the source used ("requeststats", "prefill-lines" or "none").
           Per point it also gives the batching: steps (Prefill/Mix lines), present_max (most requests
           the scheduler held at once, max of #running-req + #queue-req over the steps) and the per-step
           sequence "new_seq/new_token" in log order (e.g. 1/8000 2/8192 2/8192 1/7616).
           --chunk-cost pools the chunk gaps of valid points by (chunk tokens, new sequences,
           whether the chunk completes a request, B=1 or B>=4); --tail gives each valid point's
           final prefill step (last Prefill line to last Finish line) by tail-chunk size and a
           least-squares line final_step_ms = fixed + per_token x tail_tokens over group medians.
       batch_log.py interval-fit LOG [LOG ...] --window NAME=START,END [--decode-log-interval 40] [--no-lockstep]
                    [--trim-mad 4] [--peer-tol-ms 50] [--out-json PATH]
           prefill round cost and each rank's own prefill / peer-wait / decode split from a log written with any
           decode log interval N (interval_fit): the engine counts every round and logs every Prefill/Mix round
           but a decode round only when its count is a multiple of N, so two consecutive Decode lines of a rank
           enclose exactly N*k rounds, p of them its Prefill/Mix lines and k-1 <= p; with attention DP, q more are
           rounds in which only a peer prefilled (this rank decodes for as long as the peer's chunk). Fits
           T = sum over prefill rounds (fixed + per_request x #new-seq + per_new_token x #new-token
           + per_cached_token x #cached-token) + decode rounds x (d0 + d1 x #running-req) and states whether the
           fit is valid (INTERVAL_FIT_VALID: e2e_decompose.py uses a valid fit in place of its unattributed time).
           This mode is the one prefill round-cost fit over a serving log; e2e_decompose.py --chunk-fit fits the
           chunk-time line of synthetic prefill points for its what-ifs.
       batch_log.py round-sizes LOG [LOG ...] --window NAME=START,END [--out-json PATH]   (one window a call)
           per rank, how big prefill rounds are (round_sizes: full-budget share, rounds under 1024/4096 new tokens,
           #new-seq and tokens per request medians, queue after the round) and the Prefill->Prefill gap by
           #new-token bin (gap_envelope; p10 approaches the round's own time). Prefix-cache shares per rank are
           dp-spread --tokens'.
       batch_log.py dp-transitions LOG [LOG ...] --window NAME=START,END [--tol-s 0.02] [--ranks N]
           attention-DP rounds by kind, one letter per rank (P: every row extends, M: decode rows ride along, -: no
           Prefill/Mix line), and the kind of the round after each all-Prefill round (dp_transitions), as JSON.
       batch_log.py dp-rows LOG --window NAME=START,END [--tol-s 0.02] [--ranks N] [--bin-s S] [--caps N,N,...]
                    [--json]
       batch_log.py dp-rows --server-metrics EXPORT [--engine vllm|tokenspeed] [--metric M] [--phase profiling|warmup]
                    [--endpoint URL_SUBSTRING] [--json]
       batch_log.py dp-rows --route-sim PROFILE_EXPORT --ranks N [--policy hash|min_load|min_group|min_tokens|p2c_tokens]
                    [--seeds K] [--step-s 1] [--json]
           decode rows across the attention-DP ranks (dp_rows, dp_rows_summary): per round of the batch lines (every
           rank's line paired within --tol-s; decode-only when every line is a Decode line, else mix; rows =
           #running-req, less #new-seq on a Prefill/Mix line; needs --decode-log-interval 1) the DP maximum, mean,
           max / mean, the padding to the maximum a rank, the most loaded rank's extra rows (percentiles, bins), the
           max - min, which rank holds the most rows and whether the next round keeps it, per rank its rows, share as
           the maximum and its Decode lines' #running-req and #queue-req, and the contexts (#running-req x avg_seq_len)
           of decode-only rounds; --bin-s S the same over each rank's rows averaged in S-second bins. With
           --server-metrics the same per time slice of AIPerf's running-requests gauge per rank (vLLM's engine label,
           TokenSpeed's dp_rank; dp_rows_metrics), the like-for-like view of an engine without per-round lines.
           --caps N,N,... (per-rank running caps) adds the decode-only rounds' rows clipped at each cap and the share
           of rows above it (a static what-if on the logged timeline). --route-sim replays an AIPerf profile export's
           sessions over N ranks under a session-affine placement (dp_rows_route_sim: a session placed at its first
           request and kept; hash, or min_load / min_group / min_tokens / p2c_tokens by the ranks' load then) and gives
           the same summary per --step-s sample, one row per seed (--seeds, hash and p2c_tokens). A model: the
           replay holds the request timeline fixed. LOG --window NAME=START[,END] [--window ...] [--budget N] [--json]
                    [--pool-tokens N [--other-pool-tokens M]]
           per window and attention-DP rank, what bounds the scheduler (pressure): line counts by kind (Prefill, Mix,
           Decode); request slots (#running-req of Decode lines, median/max; the most rows any round held; in a
           prefill-bound window, Decode lines x --decode-log-interval < Prefill + Mix lines, the Decode lines sample
           the ramp and drain, not the steady state, and stderr says so with the Prefill/Mix lines' #running-req,
           pressure_running_notes) and queue
           (#queue-req median/max and the share of lines with a queue); decode rows per Mix line (#running-req -
           #new-seq, median/max); the KV pool from the Decode lines' #pages(active/cached/total) (peak pages held by
           running requests and with the prefix cache's own pages, as pages, shares of the pool and log times,
           active share median and 99th percentile, active+cached ("held") share median and 99th percentile over
           the Decode lines; with --pool-tokens N, the pool's token capacity a rank such as server-capacity.json's
           token_capacity_per_rank, the peaks and 99th percentiles as tokens, share x N; with --other-pool-tokens M,
           another pool's token capacity for the same content such as a cache format whose rows cost more bytes a
           token, how far the held and active tokens exceed M at peak and 99th percentile, 0 when they never do,
           the share of Decode lines whose held tokens exceed M and the first such line's time: what that pool
           would have had to evict from its prefix cache, or retract, under the same load); the full-budget round
           time by kind (gap from a Prefill or Mix line with
           #new-token >= the budget to the rank's next batch line when that is one too: back-to-back full rounds,
           n/p10/median/p90 ms; budget = --budget, default the rank's largest #new-token in the window). Per window
           (lines without a DP rank): scheduler retractions (`[Scheduler] retract: suspended request` and `forced
           retraction ... refused` lines) and the finished requests' prompt, prefix-cached and new tokens from
           `event=ts_request_finished` lines (cached_share exact per request, where dp-spread --tokens' is a lower
           bound). Left to their owners: prefilled/cached tokens per rank from batch lines (dp-spread --tokens),
           decode-only round time (e2e_decompose.py --step-table clean gaps), prefill round sizes and the
           Prefill->Prefill gap by size (round-sizes), the prefill / peer-wait / decode split (interval-fit).
           --engine vllm [--log-year Y] (vLLM logs no per-round line; vllm_pressure): per window and engine ("all":
           the Rust frontend's sum over engines) the periodic stats lines' running and waiting requests and GPU KV
           cache use (median/max), mean prefix-cache hit rate and prompt / generation throughput, and the
           SpecDecoding lines' tokens (engine_logs.vllm_log_summary), e.g. over agentx_probe.py settle --windows-out
           bins.
       batch_log.py step-makeup LOG --window START,END [--verify-rows N] [--threshold T] [--no-memory]
                    [--chunk-positions CAP] [--json]
       batch_log.py step-makeup --engine vllm --server-metrics EXPORT [--threshold T] [--prefill-step-min-tokens M]
       batch_log.py step-makeup --engine atom --server-metrics EXPORT [--window START,END | --window-from-aiperf PE]
           what a prefill-carrying step holds, per rank and over all ranks (step_makeup, STEP_MAKEUP_RULE): steps and
           a second, prompt tokens a step (mean, p10, median, p90, max), requests with prompt tokens a step (#new-seq:
           every extend row, a running request's chunk or a new admission), capped steps and requests from a capped
           log's #capped-req, and at --threshold T the steps a per-request cap would have capped (STEP_CAP_RULE: exact
           where the line decides, else bounds); the window's MemoryStep records (--memory-log) are checked against
           the lines. --engine vllm: the same from vLLM's Prometheus histograms (engine_logs.vllm_step_makeup).
           --engine atom: ATOM's atom: histograms per DP rank (engine_logs.atom_step_makeup, ATOM_STEP_MAKEUP_RULE):
           forwards carrying prompt tokens and decode rows, prompt tokens a prompt forward, decode rows and context a
           decode forward, and with ATOM_ENABLE_METRICS_DEVICE_TIMER=1 (the toolkit recipe's RECIPE_DEVICE_TIMER=on)
           every real forward and its device time, so decode-only, mixed and prompt-only forwards exactly (bounds
           without); the speculative steps and acceptance; the KV offload store's loads, saves, failures and
           in-flight operations, and the prefix-cache hit split into HBM and store (ATOM_OFFLOAD_RULE).
           --chunk-positions CAP adds the computed prefill chunks' positions in their requests (CHUNK_POSITIONS_RULE:
           finished-request lines split at the per-request cap; token-weighted start percentiles, the mean
           position of a computed token, chunk sizes): the position sweep of a prefill indexer bench.
       batch_log.py atom-steps LOG... (--window START,END | --window-from-aiperf PROFILE_EXPORT) [--log-date YYYY-MM-DD]
                    [--log-utc-offset +HH:MM] [--run-record RUN_JSON] [--server-metrics EXPORT] [--json]
           ATOM's engine-status lines per DP engine (engine_logs.atom_steps, ATOM_STEPS_RULE): lines, mode (time: every
           --throughput-log-interval s, InferenceX's 10; steps: every N forwards, the toolkit recipe's
           RECIPE_THROUGHPUT_LOG_STEPS=N), forwards (the lines' step counts, dummies included), mean loop time a
           forward, and at N=1 each forward's kind (prompt-carrying, decode-only, empty) with, at millisecond stamps
           (RECIPE_LOG_MORE=on), its loop time and estimated prompt and committed tokens; running, waiting, KV use and
           prefix hit; --server-metrics adds step-makeup --engine atom over the window's seconds.
       batch_log.py vllm-steps LOG... (--window START,END | --window-from-aiperf PROFILE_EXPORT) [--release-window S]
                    [--json]
           vLLM's per-step records (serving/recipes/vllm-step-record/sitecustomize.py, served with the toolkit recipe's
           RECIPE_STEP_RECORD=on: vllm-step, vllm-step-anchor and vllm-delayer lines) per DP engine over the window
           (vllm_steps, VLLM_STEPS_RULE): steps by kind (prompt, i.e. vLLM's Mix; decode-only; dummy) with each kind's
           count, rate, seconds and length (mean, p50, p90, p99 of vLLM's GPU-timed elapsed ms), the decode-only time
           share and time not in a step (gate's columns where they mean the same), prompt tokens and requests a prompt
           step, decode rows and tokens a step, prompt-step spacing in steps and seconds, gaps between steps and
           missing timer indices, how each prompt step was released (VLLM_RELEASE_RULE: inferred from the latest
           delayer FIRE line before its start, with the lag), and the engines' alignment (VLLM_ALIGN_RULE).
           --dp-steps [--fit-max-ms 1000] [--small-tokens 64] [--short-ms 20] [--acceptance A] adds the DP steps
           (vllm_dp_steps, VLLM_DP_STEPS_RULE), matched by timer index for synchronized ranks with --index-ranks N:
           the engines' matched steps by kind with mean and max length, wall span, the gap after, summed and largest
           prompt tokens and decode rows, the engine each DP step waits for (last to start, last to end, longest), the
           prompt-step fits (summed and largest prompt tokens, and each engine's own) and decode-only fits (summed and
           largest rows, and each engine's own) with residuals, and per engine the records without a decode row and
           the records of at most --small-tokens tokens, and the steps weighted by decode rows as a decoding request
           sees them (row-weighted ms, step rate and the rows' share in steps under --short-ms), pooled over the
           engines too, and with --acceptance the decode ms per output token they predict, split by step kind.
           --carried-view (with --dp-steps; itl-budget --timeline --carried-view the same over TokenSpeed's passes)
           adds the passes as a decoding request carries them (carried_view, CARRIED_VIEW_RULE): rows pass-, time- and
           row-weighted, the ranks' balance with its imbalance cost, the extend passes' prompt tokens against their
           rows and the seconds since the previous extend pass, and the extend passes binned by the largest rank's and
           the summed prompt tokens and by decode rows.
           --phase-marks NAME=PATH [--phase-bin-s 0.025] (repeatable) adds the decode-only steps by their phase after
           a periodic activity's marks (a gpu_admission.py samples.jsonl(.gz), a lease status log, or epoch seconds):
           per phase bin the steps' mean ms and rows, and steps starting inside a sampler read against the rest
           (phase_marks, VLLM_PHASE_MARKS_RULE).
       batch_log.py carried-compare --a JSON [--a JSON ...] --b JSON [--b JSON ...] [--labels A,B] [--key K] [--show]
                    [--json FILE]
           two engines' hours of carried views (CARRIED_COMPARE_RULE): per extend-pass bin each side's mean ms over
           its hours with the sd across hours, A - B and A's row share, the excess at A's served distribution, and
           the sides' rows, balance and extend-pass figures; --show also renders each hour's view.
       batch_log.py trace-steps STEPS_CSV LOG --dp-rank N [--rank LABEL] [--lead-ms 5] [--out CSV]
           the batch lines behind each step of a kernel trace: STEPS_CSV is profiling/analyze_trace.py's steps.csv
           written with --clock-offset (its start_utc column); every Prefill/Mix/Decode line of DP rank N
           timestamped in [step start - lead, next step start - lead) belongs to that step (TokenSpeed writes a
           round's line as it dispatches it, within ~1.5 ms after the round's first kernel; SGLang's sub-second
           times are estimates, see engine_logs.refine_sglang_times, so check its matches against the trace).
           Per step: rank, step, start_utc, wall_us, n_kernels, kinds (the lines' kinds joined, '-' none), lines,
           running (#running-req), new_seq, new_token, cached_token (summed over the step's Prefill/Mix lines),
           avg_seq_len, line_utc (the first line's time), lag_ms (line minus step start) and line_offsets_ms
           (every line of the step as KIND@ms after its start: a Mix round's step also holds the next round's line,
           written once the Mix round's decode rows are done, where the line rule ends the Mix round).
           --grid-index INDEX_CSV (analyze_trace.py --detail-steps ... --detail-grid REGEX detail/index.csv, a kernel
           launched one workgroup per new token): for each step with a grid_match G, the Prefill/Mix line of the rank
           with #new-token == G nearest in time within --grid-tol-s (default 3) gives grid_new_token, grid_new_seq,
           grid_cached_token, grid_running and grid_line_utc (how SGLang's extend steps get their lines, whose
           times are too coarse for the window rule).
       batch_log.py memory LOG [LOG ...] [--window START,END] [--bin-s 60] [--before 10] [--rank R ...] [--json]
           the device-memory records of a TokenSpeed server run with --memory-log (TokenSpeed
           execution/memory_delta.py; the recipe's RECIPE_MEMORY_LOG=on): one `MemoryStep:` record per forward
           step a rank (key=value: t epoch seconds, rank, dp_rank, gpu, step, kind prefill|mixed|decode|idle,
           extend_tokens, decode_rows, decode_tokens, reqs, alloc, alloc_peak, reserved, reserved_peak,
           device_used, device_total, inactive_split, segments, retries, ooms, largest_free(_step), wd_min_free,
           cost_us, prev_log_us; the peaks since the previous record), one `MemoryStatic:` a rank at serving start
           (kv_arena, fixed_workspace, graph_pool_reserved/allocated, petit_heap_reserved/physical, weights,
           draft_weights, vmm_weights, weights_allocated, draft_weights_allocated, weights_loaded,
           draft_weights_loaded, alloc, reserved, device_used) and
           `MemoryWatchdog: dump|status` lines. Per
           rank (global rank): the static terms; the timeline in --bin-s bins (steps, kinds, min/max of
           allocated, reserved, the reserved peak, device used, fragmentation = reserved - allocated, outside =
           device used - reserved, and the watchdog's lowest free); the peak of device used (the larger of a
           record's device_used and device_total - wd_min_free, the watchdog's lowest free between records) and
           the peak of the reserved peak, each with its step's makeup; the decomposition at each peak into
           weights (weights_allocated + draft_weights_allocated, the allocator bytes each weight load added, when the
           static record has them; else weights_loaded + draft_weights_loaded, the driver's free bytes across each load,
           which also hold what loading created outside the allocator; else the memory summary's weights +
           draft_weights - vmm_weights, which miss weights held outside parameters and buffers) + KV arena + fixed
           workspaces + CUDA-graph pools (allocated) + the rest of what was allocated when serving began (startup_rest:
           the static record's alloc less those terms, negative when they overlap) + PyTorch working memory since then
           (working_since_start: allocated less that alloc, exact; without a static record one torch_working term,
           allocated less the others) + fragmentation (reserved - allocated) + outside the allocator (device used -
           reserved: Gluon Petit's physical heap and the rest: kernel scratch, communication buffers, the HIP
           context), which sums to device used by construction; allocator retries and OOMs (last values and the
           first step each rose); the --before records before the device-used peak; the watchdog's dumps; and the
           logger's own cost (median and p99 of cost_us and prev_log_us, and the largest-free reads' cost).
           --window keeps records in [START, END] (ISO 8601, UTC without an offset); --json prints the whole result.
       batch_log.py memory LOG [LOG ...] --predict-utilization U1,U2,... [--utilization U] [--free-from LOG]
                           [--graph-bytes R] [--workspace-bytes W] [--draw MIN,MAX] [--weight-bytes B] [--json]
           a TokenSpeed DeepSeek V4.1 start's KV pool, free memory after start and (with --draw) hour minimum free at
           other --gpu-memory-utilization values, from the start's logged terms (no --memory-log needed):
           start_memory_terms reads T0 (the lowest `Init comm buff end. Avail mem=X GB`, the free memory the
           utilization multiplies), the start's utilization (ServerArgs gpu_memory_utilization, or --utilization), the
           `CUDA-graph memory reserve: R bytes`, the `Cache resident:` parent_bytes, parents, arena_bytes,
           fixed_workspace_bytes and budget_bytes, and each rank's `Device free` / `Device total` of its first
           `Device memory summary`; predict_utilization applies START_PREDICT_RULE (dsv41-mi355-c64-384 round 16's
           code-only method). --free-from takes free after start (and its utilization) from another start's log,
           --graph-bytes / --workspace-bytes the predicted start's terms in place of LOG's, --draw an hour's free after
           start minus its minimum free (GiB), --weight-bytes the device bytes the predicted start adds before its
           cache profile (redundant experts' replicas), which its KV pool loses.
       batch_log.py memory-dump PICKLE [PICKLE ...] [--top 10] [--frames 4] [--json]
           a TokenSpeed memory watchdog dump (--memory-watchdog-gib: memwatch-*.pickle, torch's
           _dump_snapshot, read with pickle alone, no torch; its .json beside it when present): the trigger (time,
           free bytes) and memory_stats (allocated, reserved, active, inactive split, segments, device
           allocations, retries, OOMs, all-stream syncs); bytes per block state (active_allocated: live tensors;
           active_pending_free: freed by Python but held until an event of another stream that used the block,
           Tensor.record_stream, completes, counted in reserved and not in allocated; inactive: cached free); per
           (stream, pool, segment type) the segments, reserved, live, pending-free and cached-free bytes and the
           largest cached-free block; the cached-free blocks' size distribution (count, total, largest, buckets);
           the largest live and the pending-free blocks grouped by size and allocation site (the first --frames
           frames outside torch); and, from the allocator history (device_traces, with
           --memory-watchdog-history-entries > 0), its span, the new segments (segment_alloc) per site, and the
           most bytes pending free at once with the live bytes then (relative to the history's start). --json
           prints the whole result.
       batch_log.py gate LOG --window START,END [--attempt 10] [--any 16] [--verify-rows N] [--budget N]
                    [--max-batch N] [--watermark 0.9] [--parts 3] [--peer-tol-ms 20] [--stall-ms 1000]
                    [--name NAME] [--json]
       batch_log.py gate --compare [LABEL=]A.json [LABEL=]B.json [--compare ...] [--repeat X.json Y.json ...]
                    [--ramp-parts 1] [--json]
           replays TokenSpeed's attention-DP prefill-delay gate (--prefill-attempt-interval / --prefill-any-attempt-interval,
           docs/design/prefill-delay.md; gate_rounds) over a log written with --decode-log-interval 1 and classifies
           every decode-only round (no rank extends) by cause (GATE_CAUSES): no-prefill-work, all-blocked-empty-queue (a
           decoding rank without prefill work fails the ALL vote; prefill waits for an ANY point), interval-wait (every
           decoding rank has work, the round is no attempt point), kv-watermark, batch-full (a rank at --max-batch),
           opened-no-extend. The vote of round t is read from each rank's line of round t-1 (the probe rides that round's
           all-gather): want = #queue-req > 0 below the watermark, or a full-budget chunk (resident). Per window and per
           --parts slice: rounds and seconds of mixed, decode-only and stall (>= --stall-ms, default 1 s: at a large
           prefill chunk a full-budget Mix round itself takes over 1 s, so set it above that) rounds, the decode-only time per
           cause, the decode-only runs (length histogram, ended at an ALL or ANY point), per rank the share of rounds it
           decoded without prefill work, the decode-only rounds it (alone) blocked, medians of #queue-req, of present
           requests (#running-req + #queue-req: the rank's sessions in a request) and of #running-req, its first chunks
           with a prefix hit and prompt tokens; and the prompt-entry rate (Mix rounds/s x prompt tokens a rank per Mix
           round = #new-token - verify rows x decode rows). Markdown tables, or the JSON with --json.
           --compare A B (instead of LOG) compares two starts' `gate --json` results bin by bin (gate_compare: the
           same --parts over windows of one length, the same --stall-ms): per part A minus B of the decode-only and
           mixed round medians, and over the parts after the first --ramp-parts (default 1, the ramp after the
           warm-up) the parts where A is longer, the mean and sd of A - B and each side's own mean and sd; --repeat X Y
           (pooled over its pairs) the RMS of X - Y over those parts, the same set's run-to-run spread
           (gate_repeat_rms).
       batch_log.py gate --equal-work decode|mix --weights [LABEL=]R.json --compare [LABEL=]X.json [LABEL=]Y.json
                    [--repeat ...] [--group NAME=BIN,...] [--min-rounds 100] [--median-decimals D]
                    [--pool NAME=[LABEL=]R1.json,[LABEL=]R2.json[,...]]... [--json]
           the same comparison at equal work instead of in time bins (gate_equal_work, GATE_EQUAL_WORK_RULE): each
           run's pass medians per bin of work (decode: the decode-only kinds of e2e_decompose.py --step-kinds
           --out-json, LABEL its run; mix: itl-budget --out-json's Mix bins by summed prompt tokens), weighted by the
           --weights run's rounds per bin: per --compare pair and --group sum n_ref x (med_X - med_Y) / sum n_ref with
           every term, and per group the --repeat pairs' weighted differences and their RMS. --pool NAME=... is a
           pseudo-run of repeats (per bin every member holds, the mean of their medians), usable as a --compare side,
           with its members' pair RMS and the SE of the difference, RMS / sqrt(2) x sqrt(1 + 1/n), beside each pair.
       batch_log.py rebalance LOG --slot-bytes N [--layers-per-chunk 8] [--window START,END] [--span 1]
                    [--context-rounds 50] [--size-tol 0.1] [--peer-tol-ms 20] [--log-utc-offset +HH:MM] [--json]
                    [--out-json PATH] [--by-age K]
           TokenSpeed's live expert rebalances (main's --enable-eplb) tied to the rounds they ran in (rebalance_table):
           the Rust controller's lines (EPLB recording window closed forward= sampled_forwards=; Expert rebalance
           <model>: snapshot of R routes over L layers; balancedness min A mean B; ... committed placement moves N
           local slots; expected balancedness min A mean B; Expert rebalance K applied; one copy a rank, UTC to the
           microsecond; with --eplb-min-balance-gain G, EP rank 0's Expert rebalance <model>: K of L layers keep their
           live rows (the replan lowers their expected busiest/mean by G or less), each rebalance's "hold" and a line
           after the first table) and the Python updater's (Expert rebalance layer L: I slots in, O slots out, C same-GPU, F
           free-riders, one line a rank for each layer it exchanges by P2P, local time to the second; the startup
           staging line) grouped into rebalances and chunks of --layers-per-chunk layers. Per rebalance: the window's
           forwards, observed (snapshot) and expected (commit) balancedness and their inverses (busiest/mean of the
           worst layer and of the layers' mean balancedness), moved slots (every rank's commit copy) and bytes
           (per model from the updater, --slot-bytes for old logs), per chunk its P2P and local bytes; and
           the Snapshot, Commit and each ApplyChunk round (one blocking op a round after the Commit, the last the
           round of the 'applied' line) with its excess over the median of the same rank's rounds of the same kind and
           size (--size-tol) among --context-rounds on each side, per rank and max, summed over --span rounds around
           it (rebalance_cost; rounds from dp_rounds at lag 0, so --decode-log-interval 1), the rebalance's cost (sum
           of the ops' max) and its share of the interval (forwards x the median round). Where TokenSpeed logs each
           rebalance's cost itself (the updater's cost lines: Expert rebalance K MODEL snapshot / chunk C layers ...:
           EP rank R received I slots, ..., wrote B bytes, ...; apply H ms host, D ms device / chunk C balance,
           busiest/mean per layer ...), each rebalance's "logged" block and two more tables: per chunk the ranks'
           slots and bytes, the busiest rank's received slots and the slowest rank's host and device milliseconds,
           and per series (observed / expected, total / decode / prefill) each layer's busiest/mean, mean and max
           over the layers (summarize_rebalance_cost). A rebalance with no 'applied' line (a log of the updater's lines
           alone, or one still running) whose cost lines all name one K takes that K (k_from "logged"). A negative
           --log-utc-offset is given as -05:00 or --log-utc-offset=-05:00 (every mode: join_utc_offset). Markdown, or
           --json. --by-age K adds what a rebalance buys and costs (rebalance_by_age, REBALANCE_AGE_RULE): each layer's
           observed busiest/mean by the age of its live row (rebalances since it was last replanned), the series'
           observed and expected means over the rebalances of k >= K, and the fits of the net cost on the transfer's
           device milliseconds and of a chunk's device milliseconds on its busiest rank's received slots.
       batch_log.py rounds LOG --window START,END [--verify-rows N] [--peer-tol-ms 20] [--lag 1] [--out-json PATH]
                            [--petit-sub-batch N [--calls-summary]]
           one row per batch line in [START, END) (round_rows): rank, kind, utc, round (its attention-DP round,
           dp_rounds: every rank's line within --peer-tol-ms of the round's first line), step_ms (the round's time,
           dp_rounds: the gap between the dispatches of rounds i+LAG and i+LAG+1, --lag 1 by default, ROUND_LAG; the
           round's time when every round is logged, i.e. at --decode-log-interval 1; None when the log ends first),
           running, new_seq, new_token, cached_token, avg_seq_len, queue, decode_rows (#running-req - #new-seq on a
           Prefill/Mix line, #running-req on a Decode line), prompt_tokens (a Prefill/Mix line's #new-token less N
           verify rows per decode row, with --verify-rows N: the prompt tokens the round computed; 0 on a Decode line)
           and peer_kinds (per kind, how many other ranks' lines of that kind the round holds: whether the ranks ran
           the same kind of round in lockstep). step_proxy.py measure reads its step kinds from these rows, and
           e2e_decompose.py --step-kinds its rounds from dp_rounds. --petit-sub-batch N (TokenSpeed
           --gluon-petit-sub-batch-tokens N; needs --verify-rows) adds per row moe_rows (the MoE rows the line's rank
           fed the round: #new-token on a Prefill/Mix line, verify rows x #running-req on a Decode line), round_moe_rows
           (their maximum over the round's ranks, the count every rank agrees on) and petit_calls (max(1,
           ceil(round_moe_rows / N)), the Petit calls each MoE layer of the round made), and --calls-summary prints
           instead, per petit_calls value, the rounds, their Mix and Prefill lines, the lines (and Mix lines) above N
           prompt tokens and the largest prompt tokens (any line, Mix lines) and #new-token a rank (petit_calls_summary).
       batch_log.py prefix-share LOG [LOG ...] --aiperf-dir DIR --gpus N [--verify-rows N] [--slices K] [--json]
           the prefix-cache share an AIPerf profiling window reached, cached / (new + cached) over its Prefill and Mix
           lines, beside AIPerf's theoretical share. Definition: the prefix_share docstring (--help) and serving/README.md.
       batch_log.py prefix-share --engine vllm --aiperf-dir DIR --gpus N [--server-metrics EXPORT] [--metrics-endpoint S]
                                 [--json]
           the same headline for a vLLM run, from its Prometheus counters over the profiling phase (AIPerf's
           server_metrics_export.json, as e2e_decompose.py --engine vllm reads them): cached = vllm:prompt_tokens_by_source
           local_cache_hit + external_kv_transfer, computed = local_compute, summed over the engines (DP ranks), beside
           AIPerf's theoretical share and vLLM's own prefix_cache_hits / prefix_cache_queries. VLLM_PREFIX_RULE.
       batch_log.py prefix-misses LOG [LOG ...] --aiperf-dir DIR [--slices K] [--low-hit F] [--page N] [--json]
           where that window's recomputed prompt tokens are, per request, by class, agent depth and turn, with the attention-DP
           rank join and the KV pool against the misses. Definition: the prefix_misses, miss_requests, miss_ranks and
           miss_pool docstrings (--help).
       batch_log.py ttft-parts LOG [LOG ...] --aiperf-dir DIR [--spans OTLP_JSONL] [--bin-s 300] [--tail-q 0.9]
                    [--verify-rows N] [--budget N] [--request-cap N] [--page N] [--join-passes 6] [--join-budget 20000]
                    [--rows-out CSV] [--json]
           where each profiling request's time to first token goes (ttft_parts, TTFT_PARTS_RULE): pre (client to server
           accept), to_open (to the next attention-DP prefill round), behind (the openings that passed it over), prefill
           (first chunk to first token) and post, with the rounds it was passed over and the chunk rounds its prompt took;
           p50/p90/p99 and mean per part over all requests and over the tail (TTFT >= the --tail-q quantile); what the tail
           holds (class, new tokens, chunks, rank, the rank's #queue-req at accept, time bin: tail rate and share); per
           attention-DP rank (round_rank_join, RANK_JOIN_RULE: from the spans' first-chunk rounds, else miss_ranks) the
           requests and new prompt tokens routed to it against the prompt tokens it computed, its #queue-req and TTFT;
           per --bin-s bin TTFT, the parts, offered against computed prompt tokens, prefill openings and each rank's
           median #queue-req; the prefill openings a second against the budget (admissible prompt tokens a rank); and
           each rank's utilization, its computed prompt tokens / (prefill openings x budget), over the window and per
           bin with the bin's full-budget Prefill/Mix lines (by_rank).
           Without --spans the first chunk is estimated from the first token (FIRST_CHUNK_ESTIMATE_RULE, --request-cap N: the
           server's --long-prefill-token-threshold) and kept where the rank join confirms its round.
       batch_log.py ttft-parts --engine atom --server-metrics EXPORT [LOG ...] [--phase profiling|warmup]
                    [--max-pending-saves 8] [--json]
           ATOM (no per-request event in its log): where the time to first token goes from the atom: metrics
           (engine_logs.atom_ttft_parts, ATOM_TTFT_PARTS_RULE): per DP rank the arrivals, the mean queue (receipt to
           first forward) and its Little's-law parts (waiting for a Store load, waiting for prefill, running), in-flight
           requests and computed prompt tokens; TTFT; the offload Store's loads, failures, pending loads and saves
           against the save cap; prompt tokens by source (GPU prefix, Store, computed); share_cache placement and its
           stale hints; with the server log, the Store's failure lines (lease expiries, loads fallen back to prefill,
           abandoned saves) and the Engram mlock refusals.
       batch_log.py gateway-workers GATEWAY_DIR [--window START,END] [--json | --json-out PATH]
           the gateway's own requests per attention-DP rank worker from its /metrics snapshots (metrics-YYYYmmddTHHMMSSZ.txt), per
           snapshot and interpolated over a window. Definition: serving/README.md.
       batch_log.py pool-audit LOG --steps JSON --aiperf PROFILE_EXPORT --window START,END --forced K --counter A
           [--peer-tol-ms 20] [--band LO HI] [--validate-replay]: step and client windows, token denominators,
           fit residuals and a replay from first token, optionally checked against paired request times and row counts.
       batch_log.py books --ts LABEL=ITL_JSON --ref LABEL=STEPS_JSON --ref-itl ITL_JSON --request-times RT_JSON
                    [--steer-fit A,B,...] [--side-hour NAME=SIDES:HOURS]... [--hour] [--spread NAME=ENGINE:A,B]...
                    [--even-spread ENGINE=NAME]... [--even-ref LABEL] [--read LABEL]... --rungs R,...
                    [--min-passes 30] [--out-json PATH]
           both engines' rounds side by side (BOOKS_RULE): the per-round table (count, rate, length, work summed, a
           rank and on the busiest rank, time outside rounds, acceptance), each kind at equal work by fits (with SE)
           and by bins, the gap's pieces (decode-only and prompt-carrying at equal work, cadence and work a round,
           busiest-GPU imbalance, host gaps, the rest) in pooled ms per output token and ITL p90 ms, priced in total
           tok/s/GPU (request_times.py STEER_RULE) and P90 interactivity, the reference's model from its rounds, the
           P90 model, the spreads and the gap in each score against the rungs.
       batch_log.py rank --itl ITL_JSON --books BOOKS_JSON --candidates JSON --served LO,HI --budget N [--sum LABEL=ID,...]...
                    [--spacing ID=REPLAY_JSON:LABEL:NODE_H:ENG_D]... [--hour] [--no-solve]
                    [--even-spread ENGINE=NAME]... [--even-ref LABEL] [--out-json PATH]
           candidate changes as closed-loop predictions (RANK_RULE): each predicted with the prompt-carrying round
           held fixed (A), following its load (B) and following the closed loop's prompt arrival (Bc), in pooled ms,
           P90 interactivity and total tok/s/GPU (STEER_RULE closed loop), discounted by the served-to-benchmark range,
           ranked by gain on the lower score ratio per cost; sums judged against even with the shortfall per score and
           the extra decode-only or prompt-carrying ms a round that would close it. A cadence candidate's spacing
           (RANK_SPACING_RULE; --spacing builds it from an itl-budget --hold-replay result) prices a time hold's
           change of spacing spread at a mean interval from the replay's ms a token and tail-band ITL p90.
       batch_log.py joint-work --tokenspeed POINT --vllm POINT --ranks N --verify-rows N --hold-ms MS
           Repeat each engine's point for independent runs. Compare sending and full profiles, including drain.
           Requires every dispatch logged at overlap depth one and synchronized indexed timers including dummies.
           D/M/P/I = decode-only/mixed/prompt-only/idle. Matching includes timed, fully participating D and M
           rounds at the stated verify width. Durations include waits. See joint_support and _joint_key for cells.
       batch_log.py request-work POINT --sent-end-ns NS --ranks N --verify-rows N [--engine tokenspeed|vllm]
           Join AIPerf exports to server finishes, including unexported work. NS is the profiling sent_end_ns in
           aiperf.log. Use a drained warmup and a log with every dispatch and full precision acceptance averages.
           vLLM defaults to indexed dispatch and endpoint totals. With --events-dir DIR --requests-out FILE
           [--batches-out FILE], join the closed engine observer instead. NS defaults to the recorded sending end then.
           With --membership, test per-rank allocations on synthetic overlap runs, including indexed vLLM
           timers with sticky correlation-ID routing. See README for assumptions and counter checks.
       batch_log.py startup LOG [--engine tokenspeed|vllm] [--json]
           what a server's startup log says shapes a step, one row per finding with the log line it came from
           (STARTUP_RULES, STARTUP_RULE): TokenSpeed (read up to its first batch line): the decode-graph batch
           sizes captured, the prefill breakable graph's encoder token buckets and decoder row buckets, the
           prefill delay gate, the in-flight depth (overlap schedule), expert placement, the parallel layout,
           all-reduce and BLAS fallbacks, the sync-debug mode, KV cache profile, single-request limit and every
           WARNING; vLLM (the engine's lines, vllm-router's skipped): version, non-default args, compilation and
           CUDA-graph mode, breakable graphs, prefill and decode capture sizes, decoder replay, chunked prefill
           and its budget, async scheduling, the backends table, all-reduce and all2all backends, expert
           placement, fused-EP coverage, KV cache size, graph-capture time and memory, and every WARNING (counted
           over ranks, numbers folded to N except the JIT-during-inference ones, which name their kernel). A rule
           that matches several times keeps its first or last match (STARTUP_RULES' mode; a TokenSpeed start
           captures a sampled ladder before the serving one, so its capture rows keep the last) or every
           distinct match ("all").
"""
import bisect, collections, datetime as dt, math, os, re, statistics, sys, time

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "numerics"))
from range_compare import percentile  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TS_PATTERNS = [
    # ISO 8601 (Rust tracing default), e.g. 2026-11-06T22:30:01.123456Z
    (re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?)(Z|[+-]\d{2}:?\d{2})?"), "iso"),
    # python logging, e.g. 2026-11-06 17:22:37,194
    (re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:[,.](\d+))?"), "py"),
]
NUM = r"([-+]?\d+(?:\.\d+)?)"
FIELD_RES = {
    "dp_rank": re.compile(r"#dp-rank: (\d+)"),
    "new_seq": re.compile(r"#new-seq: (\d+)"),
    "new_token": re.compile(r"#new-token: (\d+)"),
    "cached_token": re.compile(r"#cached-token: (\d+)"),
    "running": re.compile(r"#running-req: (\d+)"),
    "queue": re.compile(r"#queue-req: (\d+)"),
    "avg_seq_len": re.compile(r"avg_seq_len: " + NUM),
    "gen_tput": re.compile(r"gen throughput \(token/s\): " + NUM),
    "avg_accept_len": re.compile(r"avg_accept_len: " + NUM),
    "accept_rate": re.compile(r"accept_rate: " + NUM),
    "page_ratio": re.compile(r"page ratio: " + NUM),
    "capped": re.compile(r"#capped-req: (\d+)"),
}
KIND_RE = re.compile(r"\b(Prefill|Mix|Decode) batch\.")
FINISH_RE = re.compile(r"Req: (\S+) Finish! RequestStats\((.*)\)")
# TokenSpeed builds whose Finish! line carries only the request's mean accepted tokens per verify step
# (e.g. 1be88db0: "Req: RID Finish! Accept_num_tokens_avg: 3.4"); parsed as a Finish event whose stats
# hold only "acc_len" (0 for a request that never ran a verify step, e.g. one output token).
FINISH_ACC_RE = re.compile(r"Req: (\S+) Finish! Accept_num_tokens_avg: " + NUM)
STAT_RE = re.compile(r"(\w+)=('[^']*'|[^,()]+)")


def parse_ts(line):
    """Return (epoch_seconds_or_None, has_subsecond, tz_explicit)."""
    for pat, kind in TS_PATTERNS:
        m = pat.search(line)
        if not m:
            continue
        if kind == "iso":
            s, tz = m.group(1), m.group(2)
            sub = "." in s
            fmt = "%Y-%m-%dT%H:%M:%S.%f" if sub else "%Y-%m-%dT%H:%M:%S"
            d = dt.datetime.strptime(s, fmt)
            if tz:
                tzs = "+00:00" if tz == "Z" else tz
                d = d.replace(tzinfo=dt.datetime.strptime(tzs.replace(":", ""), "%z").tzinfo)
                return d.timestamp(), sub, True
            return time.mktime(d.timetuple()) + d.microsecond / 1e6, sub, False
        s, frac = m.group(1), m.group(2)
        d = dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        t = time.mktime(d.timetuple())  # local time
        if frac:
            t += int(frac) / (10 ** len(frac))
        return t, bool(frac), False
    return None, False, False


def stat_value(text):
    v = text.strip()
    if v.startswith("'") and v.endswith("'"):
        return v[1:-1]
    if v == "None":
        return None
    try:
        return float(v) if "." in v else int(v)
    except ValueError:
        return v


def parse_line(raw):
    line = ANSI.sub("", raw.rstrip("\n"))
    m = KIND_RE.search(line)
    fm = FINISH_RE.search(line)
    fa = None if (m or fm) else FINISH_ACC_RE.search(line)
    if not m and not fm and not fa:
        return None
    ts, sub, tzx = parse_ts(line)
    ev = {"ts": ts, "subsec": sub, "tz_explicit": tzx, "line": line}
    if m:
        ev["kind"] = m.group(1)
        for k, r in FIELD_RES.items():
            mm = r.search(line)
            if mm:
                v = mm.group(1)
                ev[k] = float(v) if "." in v else int(v)
        ev.setdefault("dp_rank", 0)
    elif fm:
        ev["kind"] = "Finish"
        ev["rid"] = fm.group(1)
        ev["stats"] = {k: stat_value(v) for k, v in STAT_RE.findall(fm.group(2))}
    else:
        ev["kind"] = "Finish"
        ev["rid"] = fa.group(1)
        ev["stats"] = {"acc_len": float(fa.group(2))}
    return ev


def parse_lines(lines, engine=None, utc_offset=None, interval=40):
    """parse_line over lines (engine None or "tokenspeed"). engine "sglang" reads SGLang's scheduler batch lines
    instead (engine_logs.parse_sglang_lines: the same event fields, times refined below a second from the lines'
    throughput fields; utc_offset "+HH:MM" names the server's local time, None this process's TZ; interval is the
    server's --decode-log-interval). vLLM writes no per-round line: e2e_decompose.py --engine vllm reads its
    Prometheus metrics."""
    if engine in (None, "tokenspeed"):
        return [e for e in (parse_line(l) for l in lines) if e is not None]
    import engine_logs
    if engine == "sglang":
        return engine_logs.parse_sglang_lines(lines, engine_logs.utc_offset_s(utc_offset), interval)
    raise SystemExit(f"--engine {engine}: no per-round batch lines to read (vLLM: e2e_decompose.py --engine vllm "
                     "--server-metrics reads its Prometheus metrics)")


def load_events(paths, engine=None, utc_offset=None, interval=40):
    """parse_lines over each log in paths, in order (the modes that read several logs)."""
    events = []
    for log in paths:
        with open(log, errors="replace") as fh:
            events += parse_lines(fh, engine, utc_offset, interval)
    return events


def apply_record_time_zone(a, logs):
    """The log's time zone from the server's run record, when --log-utc-offset is not given: --run-record FILE, else
    the run.json or server.json beside the first log (serving/manage_server.py's server_time_zone: the server's TZ
    name and UTC offset at its start) becomes this process's TZ, so the naive local timestamps of TokenSpeed's,
    SGLang's and vLLM's logs read as the server wrote them when aligned to an AIPerf window. A record without
    server_time_zone (older runs) leaves this process's TZ; --run-record naming one is an error. Returns a note."""
    import json
    if getattr(a, "log_utc_offset", None):
        return None
    given = getattr(a, "run_record", None)
    logs = [logs] if isinstance(logs, str) else list(logs or [])
    paths = [given] if given else [os.path.join(os.path.dirname(os.path.abspath(logs[0])), n)
                                   for n in ("run.json", "server.json")] if logs else []
    for path in paths:
        try:
            with open(path) as fh:
                zone = json.load(fh).get("server_time_zone")
        except (OSError, ValueError, AttributeError):
            zone = None
        if not zone:
            continue
        if zone.get("name"):
            os.environ["TZ"] = zone["name"]
        elif zone.get("utc_offset"):
            sign, hh, mm = zone["utc_offset"][0], zone["utc_offset"][1:3], zone["utc_offset"][4:6]
            os.environ["TZ"] = f"SRV{'-' if sign == '+' else '+'}{hh}:{mm}"  # POSIX: east of UTC is negative
        else:
            continue
        time.tzset()
        note = f"log times read in {os.environ['TZ']} ({zone.get('utc_offset')} at start), server_time_zone of {path}"
        print(note, file=sys.stderr)
        return note
    if given:
        raise SystemExit(f"--run-record {given}: no server_time_zone (give --log-utc-offset)")
    return None


def join_utc_offset(argv):
    """argv with each `--log-utc-offset -HH:MM` written `--log-utc-offset=-HH:MM`: argparse takes a value starting
    with '-' for an option and stopped (exit 2, "expected one argument") on a negative offset given apart
    (r2c-eplb-prep: rebalance --log-utc-offset -05:00)."""
    out, i = [], 0
    argv = list(argv)
    while i < len(argv):
        if argv[i] == "--log-utc-offset" and i + 1 < len(argv) and re.fullmatch(r"-\d{2}:\d{2}", argv[i + 1]):
            out.append(f"--log-utc-offset={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def add_engine_args(ap, interval=True, vllm=False):
    """--engine / --log-utc-offset (and --decode-log-interval for the SGLang Decode-line times) of every mode; vllm
    (pressure and prefix-share) adds --engine vllm and --log-year."""
    ap.add_argument("--engine", choices=("tokenspeed", "sglang", "vllm") if vllm else ("tokenspeed", "sglang"),
                    default="tokenspeed",
                    help="the server whose log this is (default tokenspeed; sglang: scheduler 'Prefill batch, ' / "
                         "'Decode batch, ' lines, DP rank from the line prefix)" + (
                             "; vllm: its periodic stats lines (no per-round line), summarized per window by "
                             "engine_logs.vllm_log_summary" if vllm else ""))
    if vllm:
        ap.add_argument("--log-year", type=int, help="year of vLLM's MM-DD stamps (default: the first window's)")
    ap.add_argument("--log-utc-offset", metavar="+HH:MM",
                    help="UTC offset of the log's naive local timestamps (SGLang's; default the run record's time zone, "
                         "else this process's TZ)")
    ap.add_argument("--run-record", metavar="RUN_JSON",
                    help="manage_server.py run.json / server.json whose server_time_zone the log's local times use "
                         "(default: the one beside the log, when it has one)")
    if interval:
        ap.add_argument("--decode-log-interval", type=int, default=40,
                        help="the server's decode log interval (SGLang default 40), for --engine sglang Decode-line times")


def engine_events(a, paths):
    return load_events(paths, a.engine, a.log_utc_offset, a.decode_log_interval)


def batch_lines(events, start, end):
    """The Prefill, Mix and Decode events timestamped in [start, end), in time order (log order on ties): the
    rounds prefill_rounds and interval_fit read."""
    return sorted((e for e in events if e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"] is not None
                   and start <= e["ts"] < end), key=lambda e: e["ts"])


# TokenSpeed writes a round's batch line when it dispatches the round, and its overlap scheduler dispatches round i+1
# once round i-1's results are in: the gap after round i+1's line is round i's GPU time (at DP8 C=1024 the gap after
# the first Mix line that follows decode rounds is decode-sized, 92.2 ms, the gap after the next one Mix-sized,
# 151.0 ms, over 602 transitions). Every reader of a round's time takes this lag (dp_rounds).
ROUND_LAG = 1
ROUND_LINE_KINDS = ("Prefill", "Mix", "Decode")


def dp_rounds(events, tol_s=0.02, lag=ROUND_LAG):
    """The attention-DP rounds of a log, the one pairing and timing of rounds: every rank's Prefill/Mix/Decode lines in
    time order (log order on ties) paired into rounds by prefill_round_clusters (a rank's line within tol_s of the
    round's first line; the ranks dispatch a round within a millisecond of each other), each round timed by the gap
    between the dispatches of rounds i+lag and i+lag+1 (ROUND_LAG; lag 0: the gap after the round's own lines, which
    under TokenSpeed's overlap scheduler is the previous round's time). Returns [{"ts": the round's first line,
    "lines": {rank: line}, "ms": its time, None when the log ends first}]. Every round is seen only when every round
    is logged (--decode-log-interval 1); above 1 a logged round's gap can hold unlogged decode-only rounds."""
    lines = sorted((e for e in events if e.get("kind") in ROUND_LINE_KINDS and e.get("ts") is not None),
                   key=lambda e: e["ts"])
    clusters = prefill_round_clusters(lines, tol_s)
    starts = [c[0] for c in clusters]
    out = []
    for i, (t, by, _) in enumerate(clusters):
        j = i + lag
        out.append({"ts": t, "lines": by, "ms": (starts[j + 1] - starts[j]) * 1e3 if j + 1 < len(starts) else None})
    return out


def line_decode_rows(e):
    """The decode rows of a batch line's round: #running-req on a Decode line, #running-req - #new-seq on a
    Prefill/Mix line (round_rows, gate_rounds)."""
    running = e.get("running") or 0
    return running if e["kind"] == "Decode" else max(running - (e.get("new_seq") or 0), 0)


def line_prompt_tokens(e, verify_rows):
    """The prompt tokens a batch line's round computed: on a Prefill/Mix line #new-token less verify_rows tokens per
    decode row (line_decode_rows), on a Decode line 0 (round_rows, gate_rounds)."""
    if e["kind"] == "Decode":
        return 0
    return max((e.get("new_token") or 0) - verify_rows * line_decode_rows(e), 0)


def line_moe_rows(e, verify_rows):
    """The MoE rows a batch line's rank fed its round: verify_rows per decode row (line_decode_rows) plus the prompt
    tokens (line_prompt_tokens), i.e. #new-token on a Prefill/Mix line and verify_rows x #running-req on a Decode
    line (round_rows --petit-sub-batch)."""
    return verify_rows * line_decode_rows(e) + line_prompt_tokens(e, verify_rows)


def petit_calls_summary(rows, sub_batch):
    """Per petit_calls value of round_rows(..., sub_batch=N) rows: the rounds, their Mix and Prefill lines, the lines
    (and the Mix lines) whose prompt_tokens exceed N, and the largest prompt_tokens (of any line, of a Mix line) and
    new_token of a line (the --calls-summary of the rounds mode)."""
    out = {}
    for r in rows:
        s = out.setdefault(r["petit_calls"], {"petit_calls": r["petit_calls"], "rounds": set(), "mix_lines": 0,
                                               "prefill_lines": 0, "lines_above_sub_batch_prompt": 0,
                                               "mix_lines_above_sub_batch_prompt": 0, "max_prompt_tokens": 0,
                                               "max_mix_prompt_tokens": 0, "max_new_token": 0})
        s["rounds"].add(r["round"])
        s["mix_lines"] += r["kind"] == "Mix"
        s["prefill_lines"] += r["kind"] == "Prefill"
        s["lines_above_sub_batch_prompt"] += (r["prompt_tokens"] or 0) > sub_batch
        s["mix_lines_above_sub_batch_prompt"] += r["kind"] == "Mix" and (r["prompt_tokens"] or 0) > sub_batch
        if r["kind"] == "Mix":
            s["max_mix_prompt_tokens"] = max(s["max_mix_prompt_tokens"], r["prompt_tokens"] or 0)
        s["max_prompt_tokens"] = max(s["max_prompt_tokens"], r["prompt_tokens"] or 0)
        s["max_new_token"] = max(s["max_new_token"], r["new_token"] or 0)
    return [dict(s, rounds=len(s["rounds"])) for _, s in sorted(out.items())]


def round_rows(events, start, end, verify_rows=None, peer_tol_s=0.02, lag=ROUND_LAG, sub_batch=None):
    """One row per Prefill/Mix/Decode line in [start, end), in time order (the `rounds` mode): the line's fields,
    round (the index of its dp_rounds round over all of events, paired within peer_tol_s), step_ms = that round's
    time (dp_rounds at lag; lines after `end` time the window's last rounds), decode_rows, prompt_tokens (with
    verify_rows: #new-token - verify_rows x decode_rows on a Prefill/Mix line, 0 on a Decode line; None without
    verify_rows) and peer_kinds {kind: the other ranks' lines of that kind in the same round}; with sub_batch N (needs
    verify_rows) moe_rows, round_moe_rows and petit_calls (line_moe_rows; the rounds mode's --petit-sub-batch)."""
    if sub_batch is not None and verify_rows is None:
        raise ValueError("sub_batch needs verify_rows")
    rows = []
    for k, rnd in enumerate(dp_rounds(events, peer_tol_s, lag)):
        round_moe = None if sub_batch is None else max(line_moe_rows(o, verify_rows) for o in rnd["lines"].values())
        for e in rnd["lines"].values():
            if not (start <= e["ts"] < end):
                continue
            rank, kind = e["dp_rank"], e["kind"]
            running, new_seq = e.get("running", 0), e.get("new_seq", 0)
            decode_rows = line_decode_rows(e)
            prompt = None if verify_rows is None else line_prompt_tokens(e, verify_rows)
            peers = {x: sum(1 for r, o in rnd["lines"].items() if r != rank and o["kind"] == x)
                     for x in ROUND_LINE_KINDS}
            rows.append({"rank": rank, "kind": kind, "ts": e["ts"],
                         "utc": dt.datetime.fromtimestamp(e["ts"], dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                         "round": k, "step_ms": rnd["ms"],
                         "running": running, "new_seq": new_seq, "new_token": e.get("new_token"),
                         "cached_token": e.get("cached_token"), "avg_seq_len": e.get("avg_seq_len"),
                         "queue": e.get("queue"), "decode_rows": decode_rows, "prompt_tokens": prompt,
                         "peer_kinds": peers})
            if sub_batch is not None:
                rows[-1].update(moe_rows=line_moe_rows(e, verify_rows), round_moe_rows=round_moe,
                                petit_calls=max(1, -(-round_moe // sub_batch)))
    rows.sort(key=lambda r: r["ts"])
    return rows


def rounds_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py rounds", description="one row per batch line in a window "
                                 "(round_rows): its round time, decode rows, prompt tokens and lockstep peers")
    ap.add_argument("log")
    ap.add_argument("--window", required=True, help="START,END (ISO 8601; UTC without an offset)")
    ap.add_argument("--verify-rows", type=int, help="tokens a decode row feeds a round (speculative verify rows)")
    ap.add_argument("--peer-tol-ms", type=float, default=20.0,
                    help="a rank's line within this of a round's first line is in that round (dp_rounds)")
    ap.add_argument("--lag", type=int, default=ROUND_LAG, choices=(0, 1),
                    help="1 (default, ROUND_LAG): a round's time is the gap after the next round's dispatch "
                         "(TokenSpeed's overlap scheduler); 0: the gap after its own lines")
    ap.add_argument("--petit-sub-batch", type=int, metavar="N",
                    help="TokenSpeed --gluon-petit-sub-batch-tokens N: add moe_rows, round_moe_rows and petit_calls "
                         "(needs --verify-rows)")
    ap.add_argument("--calls-summary", action="store_true",
                    help="with --petit-sub-batch: print petit_calls_summary instead of the rows")
    ap.add_argument("--out-json")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if a.petit_sub_batch is not None and (a.verify_rows is None or a.petit_sub_batch < 1):
        ap.error("--petit-sub-batch needs --verify-rows and a positive N")
    if a.calls_summary and a.petit_sub_batch is None:
        ap.error("--calls-summary needs --petit-sub-batch")
    apply_record_time_zone(a, [a.log])
    _, start, end = closed_window(ap, "rounds=" + a.window)
    rows = round_rows(engine_events(a, [a.log]), start, end, a.verify_rows, a.peer_tol_ms / 1e3, a.lag,
                      a.petit_sub_batch)
    if a.calls_summary:
        rows = petit_calls_summary(rows, a.petit_sub_batch)
    text = json.dumps(rows, indent=1)
    if a.out_json:
        with open(a.out_json, "w") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


# TokenSpeed main's live expert rebalancing lines (--enable-eplb; 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231): the Rust
# controller's tracing lines (tokenspeed-engine/crates/ts-control/src/eplb/mod.rs: begin_snapshot 369, on_snapshot 430,
# on_commit 535, on_chunk_applied 594; ISO 8601 UTC with microseconds, one copy per rank and no rank field) and the
# Python updater's (python/tokenspeed/runtime/moe/expert_location_updater.py: _move_weights 238, only for a layer whose
# rank exchanges slots by P2P; build_expert_location_updater 302; python logging "[%(asctime)s<prefix>] %(message)s"
# with datefmt "%Y-%m-%d %H:%M:%S", so local time to the second and no rank under attention TP 1).
EPLB_WINDOW_RE = re.compile(r"EPLB recording window closed")
EPLB_FORWARD_RE = re.compile(r"(?<![\w])forward=(\d+)")
EPLB_SAMPLED_RE = re.compile(r"(?<![\w])sampled_forwards=(\d+)")
EPLB_SNAPSHOT_RE = re.compile(r"Expert rebalance (\w+): snapshot of (\d+) routes over (\d+) layers; balancedness min "
                              + NUM + " mean " + NUM)
EPLB_COMMIT_RE = re.compile(r"Expert rebalance (\w+): committed placement moves (\d+) local slots; expected "
                            r"balancedness min " + NUM + " mean " + NUM)
EPLB_APPLIED_RE = re.compile(r"Expert rebalance (\d+) applied")
# --eplb-min-balance-gain G (dsv41-mi355-dep8-rebuild-on-main r2c-eplb-churn, TokenSpeed 55dde97d ts-control eplb/mod.rs,
# EP rank 0's solver after the plan, before the commit): the layers whose replan does not lower their expected
# busiest/mean by more than G keep their live rows and move nothing.
EPLB_HOLD_RE = re.compile(r"Expert rebalance (\w+): (\d+) of (\d+) layers keep their live rows \(the replan lowers "
                          r"their expected busiest/mean by (" + NUM[1:-1] + r") or less\)")
EPLB_LAYER_RE = re.compile(r"Expert rebalance layer (\d+): (\d+) slots in, (\d+) slots out, (\d+) same-GPU, (\d+) "
                           r"free-riders(?: \(plan ([0-9a-f]+)\))?")
EPLB_STAGING_RE = re.compile(r"Expert rebalance: staging buffer of " + NUM + r" MiB reserved; P2P channels warmed over "
                             r"(\d+) EP ranks")
# The cost lines TokenSpeed's Python updater writes where a live rebalance runs (dsv41-mi355-dep8-rebuild-on-main
# r2-eplb-dev2's series, python/tokenspeed/runtime/moe/expert_location_updater.py note_snapshot and log_chunk): each
# carries its rebalance index k (the controller's 'applied' count), the model and the EP rank, and its own UTC time to the
# microsecond (the Python stamp is whole seconds). The snapshot line, one a rank: the routes it counted (per step kind
# when the counters split them) and how the group's load was taken (summed over the EP gloo group in a timed all-reduce,
# or already the group's). The chunk line, one a rank and chunk: its slots received / sent / same-GPU / free-riders,
# bytes written into its slots and sent, the slot's bytes, and the apply's host and device milliseconds. The balance
# line, EP rank 0 a chunk: each chunk layer's busiest rank over the mean rank, observed in the snapshot and expected under
# the committed rows, in total and per step kind.
EPLB_COST_SNAPSHOT_RE = re.compile(r"Expert rebalance (\d+) (\w+) snapshot: EP rank (\d+) counted (\d+) routes"
                                   r"(?: \(([^)]*)\))?; load (.*); at (\S+)")
EPLB_COST_REDUCE_RE = re.compile(r"summed over (\d+) EP ranks in " + NUM + " ms")
EPLB_COST_CHUNK_RE = re.compile(r"Expert rebalance (\d+) (\w+) chunk (\d+) layers ([\d,]+): EP rank (\d+) received (\d+) "
                                r"slots, sent (\d+), same-GPU (\d+), free-riders (\d+); wrote (\d+) bytes, sent (\d+) bytes "
                                r"\((\d+) a slot\); apply " + NUM + r" ms host, (-|[-+]?\d+(?:\.\d+)?) ms device; "
                                r"started (\S+)")
EPLB_COST_BALANCE_RE = re.compile(r"Expert rebalance (\d+) (\w+) chunk (\d+) balance( \(rank-local load\))?, "
                                  r"busiest/mean per layer ([\d,]+): (.*)$")
EPLB_COST_SERIES_RE = re.compile(r"(observed|expected) (\w+) ([-+\w.,]+)")


def parse_rebalance_line(raw):
    """One live-rebalancing line (EPLB_*_RE) as a dict with "ts" (epoch seconds; a Python line's is to the second, in
    this process's TZ) and "event": window (forward, sampled_forwards), snapshot (model, routes, layers, min, mean),
    commit (model, moved, min, mean), applied (k), hold (model, kept, layers, min_gain), layer (layer, slots_in, slots_out, same_gpu, free_riders, plan) or
    staging (mib, ep_ranks); None for any other line."""
    line = ANSI.sub("", raw.rstrip("\n"))
    if "EPLB" not in line and "Expert rebalance" not in line:
        return None
    ts = parse_ts(line)[0]
    cost = parse_rebalance_cost_line(line, ts)
    if cost is not None:
        return cost
    if EPLB_WINDOW_RE.search(line):
        f, s = EPLB_FORWARD_RE.search(line), EPLB_SAMPLED_RE.search(line)
        return {"ts": ts, "event": "window", "forward": int(f.group(1)) if f else None,
                "sampled_forwards": int(s.group(1)) if s else None}
    m = EPLB_SNAPSHOT_RE.search(line)
    if m:
        return {"ts": ts, "event": "snapshot", "model": m.group(1), "routes": int(m.group(2)),
                "layers": int(m.group(3)), "min": float(m.group(4)), "mean": float(m.group(5))}
    m = EPLB_COMMIT_RE.search(line)
    if m:
        return {"ts": ts, "event": "commit", "model": m.group(1), "moved": int(m.group(2)),
                "min": float(m.group(3)), "mean": float(m.group(4))}
    m = EPLB_APPLIED_RE.search(line)
    if m:
        return {"ts": ts, "event": "applied", "k": int(m.group(1))}
    m = EPLB_HOLD_RE.search(line)
    if m:
        return {"ts": ts, "event": "hold", "model": m.group(1), "kept": int(m.group(2)), "layers": int(m.group(3)),
                "min_gain": float(m.group(4))}
    m = EPLB_LAYER_RE.search(line)
    if m:
        return {"ts": ts, "event": "layer", "layer": int(m.group(1)), "slots_in": int(m.group(2)),
                "slots_out": int(m.group(3)), "same_gpu": int(m.group(4)), "free_riders": int(m.group(5)),
                "plan": m.group(6)}
    m = EPLB_STAGING_RE.search(line)
    if m:
        return {"ts": ts, "event": "staging", "mib": float(m.group(1)), "ep_ranks": int(m.group(2))}
    return None


def _iso_epoch(text):
    """An ISO 8601 time with its offset (the cost lines' UTC stamps) in epoch seconds, or None."""
    try:
        return dt.datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def parse_rebalance_cost_line(line, ts=None):
    """One of TokenSpeed's rebalance cost lines (EPLB_COST_*_RE) as a dict with "ts" (the line's own UTC time: the
    snapshot's 'at', the chunk's 'started'; the balance line's log stamp) and "event": snapshot_cost (k, model, rank,
    routes, split {kind: routes}, reduce_ranks, reduce_ms, load), chunk_cost (k, model, chunk, layers, rank,
    received, sent, same_gpu, free_riders, bytes_written, bytes_sent, slot_bytes, host_ms, device_ms) or
    chunk_balance (k, model, chunk, layers, rank_local, series {"observed total": [per layer], ...}); None for any
    other line."""
    m = EPLB_COST_SNAPSHOT_RE.search(line)
    if m:
        split = {}
        for part in (m.group(5) or "").split(", "):
            if part:
                kind, _, routes = part.rpartition(" ")
                split[kind] = int(routes)
        r = EPLB_COST_REDUCE_RE.search(m.group(6))
        return {"ts": _iso_epoch(m.group(7)), "event": "snapshot_cost", "k": int(m.group(1)), "model": m.group(2),
                "rank": int(m.group(3)), "routes": int(m.group(4)), "split": split, "load": m.group(6),
                "reduce_ranks": int(r.group(1)) if r else None, "reduce_ms": float(r.group(2)) if r else None}
    m = EPLB_COST_CHUNK_RE.search(line)
    if m:
        return {"ts": _iso_epoch(m.group(15)), "event": "chunk_cost", "k": int(m.group(1)), "model": m.group(2),
                "chunk": int(m.group(3)), "layers": [int(x) for x in m.group(4).split(",")], "rank": int(m.group(5)),
                "received": int(m.group(6)), "sent": int(m.group(7)), "same_gpu": int(m.group(8)),
                "free_riders": int(m.group(9)), "bytes_written": int(m.group(10)), "bytes_sent": int(m.group(11)),
                "slot_bytes": int(m.group(12)), "host_ms": float(m.group(13)),
                "device_ms": None if m.group(14) == "-" else float(m.group(14))}
    m = EPLB_COST_BALANCE_RE.search(line)
    if m:
        series = {}
        for part in m.group(6).split("; "):
            sm = EPLB_COST_SERIES_RE.fullmatch(part.strip())
            if sm:
                series[f"{sm.group(1)} {sm.group(2)}"] = [float(v) for v in sm.group(3).split(",")]
        return {"ts": ts, "event": "chunk_balance", "k": int(m.group(1)), "model": m.group(2),
                "chunk": int(m.group(3)), "layers": [int(x) for x in m.group(5).split(",")],
                "rank_local": bool(m.group(4)), "series": series}
    return None


def rebalance_events(lines):
    """parse_rebalance_line over lines, in log order."""
    return [e for e in (parse_rebalance_line(l) for l in lines) if e is not None]


def inverse(x):
    """1 / x (None for 0 or None): balancedness = mean rank load / busiest rank load, so its inverse is busiest/mean."""
    return 1.0 / x if x else None


REBALANCE_COST_EVENTS = ("snapshot_cost", "chunk_cost", "chunk_balance")  # the updater's lines, each naming k


def group_rebalances(events, layers_per_chunk=8, slot_bytes=None):
    """The live-rebalancing events of a log (rebalance_events, log order) grouped into rebalances. Every rank writes
    its own copy of each Rust line, so a rebalance's window, snapshot and commit are the copies seen since the last
    'applied' line, and its 'applied' copies close it (the copies of one rebalance share k); a cost line naming the
    same k among those copies stays in it (REBALANCE_COST_EVENTS: the ranks write theirs at their own pace).
    Returns (staging, rebalances): staging the startup lines; per rebalance k (the applied count; None while unfinished), per model the
    copies' window forwards, observed (snapshot) and expected (commit) balancedness with their inverses, the commit
    copies' moved slots (one per rank, unattributed), and the Python per-layer lines in chunks of layers_per_chunk
    layers (layer // layers_per_chunk): their slot counts summed over the ranks' lines and their log times.
    Pass slot_bytes to include byte estimates with that fallback for logs without chunk costs."""
    staging = [e for e in events if e["event"] == "staging"]
    out, cur = [], None

    def fresh():
        return {"k": None, "window": [], "snapshot": [], "commit": [], "applied": [], "layer": [], "snapshot_cost": [],
                "chunk_cost": [], "chunk_balance": [], "hold": []}

    def own_cost_line(e):
        # a rank's cost line written after another rank's 'applied' copy (the ranks' lines interleave) names its
        # rebalance: it stays with that rebalance rather than closing it (r3-place: 135 groups for l2's 29)
        return e["event"] in REBALANCE_COST_EVENTS and e.get("k") == cur["applied"][0]["k"]

    for e in events:
        if e["event"] == "staging":
            continue
        if cur is None or (cur["applied"] and e["event"] != "applied" and not own_cost_line(e)):
            if cur is not None:
                out.append(cur)
            cur = fresh()
        if e["event"] == "applied" and cur["applied"] and e["k"] != cur["applied"][0]["k"]:
            out.append(cur)
            cur = fresh()
        cur[e["event"]].append(e)
    if cur is not None:
        out.append(cur)
    return staging, [summarize_rebalance(r, layers_per_chunk, slot_bytes) for r in out]


def summarize_rebalance(r, layers_per_chunk, slot_bytes=None):
    """One group_rebalances group as its summary (see there). k is the 'applied' lines' count; a group without one
    whose cost lines (the updater's, each naming its rebalance index) all name one k takes that k, marked k_from
    "logged" (fixtures/eplb-cost: the updater's lines alone printed k None, r2c-eplb-prep)."""
    def times(es):
        ts = sorted(e["ts"] for e in es if e["ts"] is not None)
        return {"first": ts[0], "last": ts[-1], "copies": len(es)} if ts else {"first": None, "last": None,
                                                                              "copies": len(es)}
    logged_k = {e["k"] for e in r["snapshot_cost"] + r["chunk_cost"] + r["chunk_balance"]}
    res = {"k": r["applied"][0]["k"] if r["applied"] else None,
           "window": dict(times(r["window"]), forward=sorted({e["forward"] for e in r["window"]}),
                          sampled_forwards=sorted({e["sampled_forwards"] for e in r["window"]})),
           "applied": times(r["applied"]), "models": {}}
    if not r["applied"] and len(logged_k) == 1:
        res.update(k=next(iter(logged_k)), k_from="logged")
    for e in r["snapshot"] + r["commit"] + r["hold"]:
        m = res["models"].setdefault(e["model"], {"snapshot": [], "commit": [], "hold": []})
        m[e["event"]].append(e)
    for name, m in res["models"].items():
        snap, com, hold = m["snapshot"], m["commit"], m["hold"]
        res["models"][name] = {
            "snapshot": dict(times(snap), routes=sorted({e["routes"] for e in snap}),
                             layers=sorted({e["layers"] for e in snap}),
                             min=snap[0]["min"] if snap else None, mean=snap[0]["mean"] if snap else None,
                             busiest_over_mean_worst=inverse(snap[0]["min"]) if snap else None,
                             busiest_over_mean_of_mean=inverse(snap[0]["mean"]) if snap else None,
                             agree=len({(e["min"], e["mean"], e["routes"]) for e in snap}) <= 1),
            "commit": dict(times(com), moved_per_copy=sorted(e["moved"] for e in com),
                           moved_slots=sum(e["moved"] for e in com),
                           min=com[0]["min"] if com else None, mean=com[0]["mean"] if com else None,
                           busiest_over_mean_worst=inverse(com[0]["min"]) if com else None,
                           busiest_over_mean_of_mean=inverse(com[0]["mean"]) if com else None,
                           agree=len({(e["min"], e["mean"]) for e in com}) <= 1),
            # --eplb-min-balance-gain's line (EP rank 0 alone): the layers that kept their live rows; None without it
            "hold": (dict(times(hold), kept=hold[0]["kept"], layers=hold[0]["layers"], min_gain=hold[0]["min_gain"],
                          agree=len({(e["kept"], e["layers"], e["min_gain"]) for e in hold}) <= 1)
                     if hold else None)}
    chunks = {}
    for e in r["layer"]:
        c = chunks.setdefault(e["layer"] // layers_per_chunk, {"chunk": e["layer"] // layers_per_chunk, "lines": 0,
                                                               "layers": set(), "slots_in": 0, "slots_out": 0,
                                                               "same_gpu": 0, "free_riders": 0, "ts": []})
        c["lines"] += 1
        c["layers"].add(e["layer"])
        for key in ("slots_in", "slots_out", "same_gpu", "free_riders"):
            c[key] += e[key]
        if e["ts"] is not None:
            c["ts"].append(e["ts"])
    res["chunks"] = [dict(c, layers=sorted(c["layers"]), first=min(c["ts"]) if c["ts"] else None,
                          last=max(c["ts"]) if c["ts"] else None, ts=None) for _, c in sorted(chunks.items())]
    for c in res["chunks"]:
        del c["ts"]
    res["logged"] = summarize_rebalance_cost(r["snapshot_cost"], r["chunk_cost"], r["chunk_balance"])
    if slot_bytes is not None:
        _rebalance_bytes(res, r["chunk_cost"], layers_per_chunk, slot_bytes)
    return res


def _rebalance_bytes(rb, costs, layers_per_chunk, fallback):
    """Compute bytes for commit copies and unlabelled layer lines within one update. Unknown estimates are None."""
    sizes = {}
    seen = set()
    for e in costs:
        name, size = e["model"], e["slot_bytes"]
        key = name, e["chunk"], e["rank"]
        written = e["received"] + e["same_gpu"] + e["free_riders"]
        if (e["k"] != rb["k"] or key in seen or size <= 0 or sizes.get(name, size) != size
                or e["bytes_written"] != written * size or e["bytes_sent"] != e["sent"] * size):
            size = None
        sizes[name] = size
        seen.add(key)
    for name, model in rb["models"].items():
        commit = model["commit"]
        size = sizes.setdefault(name, None if costs else fallback)
        commit["moved_bytes"] = commit["moved_slots"] * size if commit["copies"] and size is not None else None

    # Layer lines have no model. Updater chunk numbers are per model, so match by layer range and counts.
    unique = set(sizes.values()) or {fallback}
    for c in rb["chunks"]:
        received = sent = local = None
        if len(unique) == 1 and None not in unique:
            size, = unique
            received = c["slots_in"] * size
            sent = c["slots_out"] * size
            local = (c["same_gpu"] + c["free_riders"]) * size
        elif None not in unique:
            rows = [e for e in costs if all(i // layers_per_chunk == c["chunk"] for i in e["layers"])]
            if (set(c["layers"]).issubset(i for e in rows for i in e["layers"])
                    and sum(e["received"] for e in rows) == c["slots_in"]
                    and sum(e["sent"] for e in rows) == c["slots_out"]
                    and all(sum(e[k] for e in rows) == c[k] for k in ("same_gpu", "free_riders"))):
                received = sum(e["received"] * e["slot_bytes"] for e in rows)
                sent = sum(e["bytes_sent"] for e in rows)
                local = sum(e["bytes_written"] for e in rows) - received
        c.update(bytes_received=received, bytes_sent=sent, bytes_local=local)


def _series_summary(values):
    finite = [v for v in values if v == v]
    return {"mean": sum(finite) / len(finite) if finite else None, "max": max(finite) if finite else None,
            "layers": len(values)}


def summarize_rebalance_cost(snaps, chunks, balances):
    """A rebalance's cost lines (parse_rebalance_cost_line) as its logged cost, per model: the snapshot's per-rank
    routes and split and the all-reduce's slowest rank; per chunk (in chunk order) its layers, the ranks' lines, slots
    and bytes summed over the ranks, the slowest rank's host and device milliseconds and the busiest rank's received
    slots; the rebalance's sums (bytes written, the chunks' slowest host and device milliseconds); and per series
    ("observed total", "expected decode", ...) every layer's busiest/mean from the balance lines with its mean and max
    over the layers. Empty when the log has no cost lines (main's own updater writes none)."""
    out = {}
    for e in snaps:
        m = out.setdefault(e["model"], {"snapshot": [], "chunks": {}, "balance": {}})
        m["snapshot"].append(e)
    for e in chunks + balances:
        m = out.setdefault(e["model"], {"snapshot": [], "chunks": {}, "balance": {}})
        c = m["chunks"].setdefault(e["chunk"], {"chunk": e["chunk"], "layers": e["layers"], "ranks": {},
                                                "balance": None})
        if e["event"] == "chunk_cost":
            c["ranks"][e["rank"]] = e
        else:
            c["balance"] = e
    res = {}
    for name, m in out.items():
        snap = m["snapshot"]
        reduce = [e["reduce_ms"] for e in snap if e["reduce_ms"] is not None]
        model = {"snapshot": {"ranks": len(snap), "routes": {e["rank"]: e["routes"] for e in snap},
                              "split": {e["rank"]: e["split"] for e in snap},
                              "reduce_ms_max": max(reduce) if reduce else None,
                              "load": sorted({e["load"].split(" in ")[0] for e in snap})},
                 "chunks": [], "balance_by_layer": {}}
        for _, c in sorted(m["chunks"].items()):
            ranks = c["ranks"].values()
            host = [e["host_ms"] for e in ranks]
            device = [e["device_ms"] for e in ranks if e["device_ms"] is not None]
            row = {"chunk": c["chunk"], "layers": c["layers"], "ranks": len(c["ranks"]),
                   "slot_bytes": sorted({e["slot_bytes"] for e in ranks})}
            for key in ("received", "sent", "same_gpu", "free_riders", "bytes_written", "bytes_sent"):
                row[key] = sum(e[key] for e in ranks)
            row["most_received"] = max((e["received"] for e in ranks), default=None)
            row["host_ms_max"] = max(host) if host else None
            row["device_ms_max"] = max(device) if device else None
            row["started"] = min((e["ts"] for e in ranks if e["ts"] is not None), default=None)
            if c["balance"] is not None:
                row["balance"] = {k: _series_summary(v) for k, v in c["balance"]["series"].items()}
                row["rank_local"] = c["balance"]["rank_local"]
                for k, v in c["balance"]["series"].items():
                    model["balance_by_layer"].setdefault(k, {}).update(zip(c["layers"], v))
            model["chunks"].append(row)
        for key in ("bytes_written", "bytes_sent", "received"):
            model[key] = sum(c[key] for c in model["chunks"])
        for key in ("host_ms_max", "device_ms_max"):
            vals = [c[key] for c in model["chunks"] if c[key] is not None]
            model[key.replace("_max", "_sum_of_max")] = sum(vals) if vals else None
        model["balance"] = {k: _series_summary([v[x] for x in sorted(v)]) for k, v in model["balance_by_layer"].items()}
        res[name] = model
    return res


def round_size(e):
    """A batch line's size for rebalance_cost's reference rounds: decode rows on a Decode line, #new-token on a
    Prefill/Mix line."""
    return line_decode_rows(e) if e["kind"] == "Decode" else (e.get("new_token") or 0)


def rebalance_cost(rounds, t, context=50, size_tol=0.1, span=1, exclude=()):
    """The cost to the step of an op the engine ran in the round holding time t (the last round dispatched at or before
    t, rounds = dp_rounds(..., lag=0): each round's time is the gap from its dispatch to the next). Per rank with a
    line in that round, for each round j in [k - span, k + span] (the op delays the dispatch after it, and the
    overlap scheduler can push part of it into a neighbour), the round's time less the median time of that rank's
    rounds of the same kind and a size within size_tol (round_size) among the `context` rounds on each side, rounds
    in `exclude` (other ops' rounds) left out. Returns {"round": k, "ts": its dispatch, "ms": its time, "per_rank":
    {rank: {"kind", "size", "excess_ms" (round k), "excess_span_ms" (summed over the span), "reference_rounds"}},
    "max_excess_ms", "max_excess_span_ms"}, or None when t precedes every round."""
    starts = [r["ts"] for r in rounds]
    k = bisect.bisect_right(starts, t) - 1
    if k < 0:
        return None
    per_rank = {}
    for rank in sorted(rounds[k]["lines"]):
        span_excess, own, refs_k = 0.0, None, 0
        for j in range(max(0, k - span), min(len(rounds), k + span + 1)):
            if j != k and j in exclude:  # another op's round: its own cost
                continue
            e = rounds[j]["lines"].get(rank)
            if e is None or rounds[j]["ms"] is None:
                continue
            size = round_size(e)
            ref = [rounds[i]["ms"] for i in range(max(0, j - context), min(len(rounds), j + context + 1))
                   if i not in exclude and abs(i - k) > span and rounds[i]["ms"] is not None
                   and rank in rounds[i]["lines"] and rounds[i]["lines"][rank]["kind"] == e["kind"]
                   and abs(round_size(rounds[i]["lines"][rank]) - size) <= size_tol * max(size, 1)]
            if not ref:
                continue
            x = rounds[j]["ms"] - statistics.median(ref)
            span_excess += x
            if j == k:
                own, refs_k = x, len(ref)
        e = rounds[k]["lines"][rank]
        per_rank[rank] = {"kind": e["kind"], "size": round_size(e), "excess_ms": own, "excess_span_ms": span_excess,
                          "reference_rounds": refs_k}
    own = [v["excess_ms"] for v in per_rank.values() if v["excess_ms"] is not None]
    return {"round": k, "ts": rounds[k]["ts"], "ms": rounds[k]["ms"], "per_rank": per_rank,
            "max_excess_ms": max(own) if own else None,
            "max_excess_span_ms": max(v["excess_span_ms"] for v in per_rank.values()) if per_rank else None}


def rebalance_block_cost(rounds, a, b, context=50, size_tol=0.1, exclude=()):
    """The cost to the step of the ops the engine ran in rounds a..b, net of where the overlap scheduler puts it
    (rounds = dp_rounds(..., lag=ROUND_LAG), the same rounds as rebalance_table's lag-0 ones). An op that blocks on
    the device (the updater's stream synchronize after a chunk, the snapshot's copy to the host) runs behind the
    forward dispatched last: after a prompt-carrying round it waits for that whole forward, which then lands in the
    round before (lag 1) or the op's own round (lag 0) instead of its own, and rebalance_cost, weighing each round
    against rounds of its own kind, counts that forward as the op's. Here: the time of rounds a - 1 .. b + 1 together,
    less, per rank, the sum over those rounds of the median time of that rank's rounds of the same kind and a size
    within size_tol (round_size) among the `context` rounds on each side, none in `exclude` (every op's round and its
    neighbours) or in the block. Returns {"rounds": [a - 1, b + 1], "after_prompt": ops of the block that ran after a
    prompt-carrying round, "ms", "per_rank": {rank: {"excess_ms", "missing_references"}}, "max_excess_ms"}, or None
    when the block runs past the rounds or a round in it has no time."""
    lo, hi = a - 1, b + 1
    if lo < 0 or hi >= len(rounds) or any(rounds[j]["ms"] is None for j in range(lo, hi + 1)):
        return None
    block = range(lo, hi + 1)
    total = sum(rounds[j]["ms"] for j in block)
    per_rank = {}
    for rank in sorted({r for j in block for r in rounds[j]["lines"]}):
        expected, missing = 0.0, 0
        for j in block:
            e = rounds[j]["lines"].get(rank)
            if e is None:
                missing += 1
                continue
            size = round_size(e)
            ref = [rounds[i]["ms"] for i in range(max(0, j - context), min(len(rounds), j + context + 1))
                   if i not in exclude and not lo <= i <= hi and rounds[i]["ms"] is not None
                   and rank in rounds[i]["lines"] and rounds[i]["lines"][rank]["kind"] == e["kind"]
                   and abs(round_size(rounds[i]["lines"][rank]) - size) <= size_tol * max(size, 1)]
            if ref:
                expected += statistics.median(ref)
            else:
                missing += 1
        per_rank[rank] = {"excess_ms": total - expected if not missing else None, "missing_references": missing}
    own = [v["excess_ms"] for v in per_rank.values() if v["excess_ms"] is not None]
    after = sum(any(e["kind"] in ("Prefill", "Mix") for e in rounds[k]["lines"].values()) for k in range(a, b + 1))
    return {"rounds": [lo, hi], "after_prompt": after, "ms": total, "per_rank": per_rank,
            "max_excess_ms": max(own) if own else None}


def rebalance_table(log_lines, layers_per_chunk=8, slot_bytes=None, tol_s=0.02, context=50, size_tol=0.1,
                    span=1, window=None, host_factor=2.0):
    """The `rebalance` mode: group_rebalances over the log's lines, each rebalance tied to the batch-line rounds it ran
    in (dp_rounds at lag 0; every round is logged only at --decode-log-interval 1). Per rebalance: the Snapshot's
    round (the round holding the first snapshot line), the Commit's (the first commit line) and the ApplyChunks', one
    a round after the Commit's (the controller queues Commit then every ApplyChunk, the engine runs one blocking device
    op a round), the last one the round holding the first 'applied' line; a chunk count that disagrees with those
    rounds is flagged (chunk_rounds_match false) and each chunk keeps its own rounds' cost; per op rebalance_cost, its
    sum over the ops (max over ranks of each op's span excess) and that sum's share of the rebalance interval
    (interval forwards x the median round). Bytes: every commit copy's moved slots x the model's logged slot size
    (slot_bytes is required for updates without chunk costs), per chunk the P2P bytes received and sent and the bytes
    the same-GPU copies and free-riders write. window (start, end) keeps the rebalances whose commit falls inside.
    Net of overlap (rebalance_block_cost): the snapshot round and the commit through the last chunk as blocks,
    their summed excess (net_cost_ms) and the ops that ran after a prompt-carrying round; and over the window (the
    whole log without one) the host gaps as itl-budget counts them (decode-only rounds, timed at ROUND_LAG, of
    host_factor x their median or more), with how many lie in a kept rebalance's blocks."""
    if type(slot_bytes) is not int or slot_bytes < 1:
        raise ValueError("rebalance_table requires positive slot_bytes")
    lines = list(log_lines)
    events = parse_lines(lines)
    staging, rebalances = group_rebalances(rebalance_events(lines), layers_per_chunk, slot_bytes)
    rounds = dp_rounds(events, tol_s, lag=0)
    rounds_lag = dp_rounds(events, tol_s, lag=ROUND_LAG)  # the same rounds, timed as the step sees them
    starts = [r["ts"] for r in rounds]
    median_ms = statistics.median([r["ms"] for r in rounds if r["ms"] is not None]) if rounds else None

    def round_of(t):
        return bisect.bisect_right(starts, t) - 1 if t is not None and starts else None

    ops = []
    for rb in rebalances:
        target = rb["models"].get("target") or next(iter(rb["models"].values()), {})
        snap_t = (target.get("snapshot") or {}).get("first")
        commit_t = (target.get("commit") or {}).get("first")
        applied_t = rb["applied"]["first"]
        rb["snapshot_round"], rb["commit_round"] = round_of(snap_t), round_of(commit_t)
        rb["applied_round"] = round_of(applied_t)
        n = len(rb["chunks"])
        chunk_rounds = []
        if rb["commit_round"] is not None and rb["applied_round"] is not None:
            chunk_rounds = list(range(rb["commit_round"] + 1, rb["applied_round"] + 1))
        rb["chunk_rounds_match"] = bool(chunk_rounds) and (n == 0 or len(chunk_rounds) == n)
        rb["chunk_rounds"] = chunk_rounds
        ops.append(rb)
    exclude = set()
    for rb in ops:
        exclude.update(x for x in [rb["snapshot_round"], rb["commit_round"]] + rb["chunk_rounds"] if x is not None)
    near_ops = {j for k in exclude for j in (k - 1, k, k + 1)}
    out = []
    for rb in ops:
        commit_t = rb["models"].get("target", {}).get("commit", {}).get("first") if rb["models"] else None
        if window is not None and (commit_t is None or not window[0] <= commit_t < window[1]):
            continue
        cost = {}
        for name, k in (("snapshot", rb["snapshot_round"]), ("commit", rb["commit_round"])):
            cost[name] = None if k is None else rebalance_cost(rounds, rounds[k]["ts"], context, size_tol, span,
                                                               exclude)
        cost["chunks"] = [rebalance_cost(rounds, rounds[k]["ts"], context, size_tol, span, exclude)
                          for k in rb["chunk_rounds"]]
        for i, c in enumerate(rb["chunks"]):
            c["cost"] = cost["chunks"][i] if i < len(cost["chunks"]) and rb["chunk_rounds_match"] else None
        parts = [cost["snapshot"], cost["commit"]] + cost["chunks"]
        total = sum(p["max_excess_span_ms"] for p in parts if p and p["max_excess_span_ms"] is not None)
        # the same ops net of the overlap shift: the snapshot's round, and the commit's through the last chunk's
        blocks = [(k, k) for k in [rb["snapshot_round"]] if k is not None]
        if rb["commit_round"] is not None:
            blocks.append((rb["commit_round"], rb["chunk_rounds"][-1] if rb["chunk_rounds"] else rb["commit_round"]))
        net = [rebalance_block_cost(rounds_lag, a, b, context, size_tol, near_ops) for a, b in blocks]
        forwards = rb["window"]["forward"]
        rb.update(snapshot_cost=cost["snapshot"], commit_cost=cost["commit"], chunk_costs=cost["chunks"],
                  cost_ms=total, net_costs=net,
                  net_cost_ms=(sum(q["max_excess_ms"] for q in net)
                               if net and all(q and q["max_excess_ms"] is not None for q in net) else None),
                  ops_after_prompt=sum(q["after_prompt"] for q in net if q))
        out.append(rb)
    for prev, rb in zip([None] + out[:-1], out):
        f0 = prev["window"]["forward"][0] if prev and prev["window"]["forward"] else None
        f1 = rb["window"]["forward"][0] if rb["window"]["forward"] else None
        rb["interval_forwards"] = f1 - f0 if f0 is not None and f1 is not None else f1
        rb["cost_share"] = (rb["cost_ms"] / (rb["interval_forwards"] * median_ms)
                            if rb["interval_forwards"] and median_ms else None)
    nets = [rb["net_cost_ms"] for rb in out if rb["net_cost_ms"] is not None]
    span_lo, span_hi = window if window is not None else (float("-inf"), float("inf"))
    decode = [i for i, r in enumerate(rounds_lag) if span_lo <= r["ts"] < span_hi and r["ms"] is not None
              and all(e["kind"] == "Decode" for e in r["lines"].values())]
    dmed = statistics.median([rounds_lag[i]["ms"] for i in decode]) if decode else None
    gaps = [i for i in decode if rounds_lag[i]["ms"] >= host_factor * dmed]
    spans = [q["rounds"] for rb in out for q in rb["net_costs"] if q]
    in_blocks = [i for i in gaps if any(lo <= i <= hi for lo, hi in spans)]
    host_gaps = {"factor": host_factor, "decode_median_ms": dmed, "n": len(gaps),
                 "s": sum(rounds_lag[i]["ms"] for i in gaps) / 1e3, "in_rebalance_blocks": len(in_blocks),
                 "in_rebalance_blocks_s": sum(rounds_lag[i]["ms"] for i in in_blocks) / 1e3,
                 "outside": [{"round": i, "ms": rounds_lag[i]["ms"]} for i in gaps if i not in in_blocks]}
    # each gap's excess over the decode-only median, in and outside the rebalances' blocks (r1-books2)
    host_gaps["excess_s"] = sum(rounds_lag[i]["ms"] - dmed for i in gaps) / 1e3 if gaps else 0.0
    host_gaps["outside_excess_s"] = sum(x["ms"] - dmed for x in host_gaps["outside"]) / 1e3 if gaps else 0.0
    return {"slot_bytes": slot_bytes, "layers_per_chunk": layers_per_chunk, "rounds": len(rounds),
            "median_round_ms": median_ms, "staging": staging, "rebalances": out,
            "cost_ms": sum(rb["cost_ms"] for rb in out), "net_cost_ms": sum(nets), "net_rebalances": len(nets),
            "host_gaps": host_gaps, "totals": rebalance_totals(out, window, slot_bytes)}


def rebalance_totals(rebalances, window=None, slot_bytes=None):
    """The kept rebalances' totals: their count, first and last k, the applied plan's moved slots (the target model's
    commit, else the first model's) summed, in GB and their median, the net cost (rebalance_block_cost) summed over
    those that have one and its median, and with a window (start, end) the net cost's share of it. r3-final and
    r3-final2 (dsv41-mi355-dep8-rebuild-on-main) computed these for a profile window with an inline one-liner.
    Commit records without a moved_bytes field require slot_bytes. An explicit None stays unknown."""
    slots, moved = [], []
    for rb in rebalances:
        model = rb["models"].get("target") or next(iter(rb["models"].values()), None)
        commit = model["commit"] if model else {"moved_slots": 0, "moved_bytes": 0}
        slots.append(commit["moved_slots"])
        if "moved_bytes" in commit:
            moved.append(commit["moved_bytes"])
        else:
            if type(slot_bytes) is not int or slot_bytes < 1:
                raise ValueError("rebalance_totals requires positive slot_bytes for slot-only commits")
            moved.append(commit["moved_slots"] * slot_bytes)
    nets = [rb["net_cost_ms"] for rb in rebalances if rb.get("net_cost_ms") is not None]
    span_ms = (window[1] - window[0]) * 1e3 if window is not None else None
    # the expert balance each plan met and left (r1-books2): the live plan's balance on the window's routes at the
    # snapshot (observed min / mean of 1 / (busiest over mean) per layer), the committed plan's expected balance, and the
    # layers the gain gate kept (--eplb-min-balance-gain), medians over the kept rebalances
    bal = {"snapshot_mean": [], "commit_mean": [], "snapshot_busiest_over_mean": [], "commit_busiest_over_mean": [],
           "layers_kept": []}
    for rb in rebalances:
        model = rb["models"].get("target") or next(iter(rb["models"].values()), None)
        if not model:
            continue
        for key, part, field in (("snapshot_mean", "snapshot", "mean"), ("commit_mean", "commit", "mean"),
                                 ("snapshot_busiest_over_mean", "snapshot", "busiest_over_mean_of_mean"),
                                 ("commit_busiest_over_mean", "commit", "busiest_over_mean_of_mean")):
            v = (model.get(part) or {}).get(field)
            if v is not None:
                bal[key].append(v)
        if model.get("hold"):
            bal["layers_kept"].append(model["hold"]["kept"])
    balance = {f"median_{k}": (statistics.median(v) if v else None) for k, v in bal.items()}
    return {"rebalances": len(rebalances), **balance,
            "first_k": rebalances[0]["k"] if rebalances else None,
            "last_k": rebalances[-1]["k"] if rebalances else None,
            "moved_slots": sum(slots), "moved_gb": sum(moved) / 1e9 if None not in moved else None,
            "median_moved_slots": statistics.median(slots) if slots else None,
            "net_cost_ms": sum(nets), "net_rebalances": len(nets),
            "median_net_cost_ms": statistics.median(nets) if nets else None,
            "window_ms": span_ms,
            "net_cost_share_of_window": sum(nets) / span_ms if span_ms and nets else None}


REBALANCE_AGE_RULE = (
    "rebalance --by-age K (r3-e1, dsv41-mi355-dep8-catch-up-vllm): what a live rebalance buys and costs, from the kept "
    "rebalances' own lines (no expert counts needed). Age: per layer, the rebalances since its live row was last "
    "replanned, counted over the kept rebalances in order (a layer replans at a rebalance when some rank logged a "
    "P2P line for it, the updater's 'Expert rebalance layer L: ...'; the gain gate's kept layers log none; unknown "
    "until a layer first replans). Per series of the updater's balance lines (observed decode, prefill, total: the "
    "busiest rank over the mean rank of each layer on the window just counted, under the live row) the layers' "
    "values by age at each rebalance of k >= K, age 1 a row planned from the window before; and per series the mean "
    "over layers of each rebalance's observed and expected (the committed rows on the same window, in sample) "
    "values, their mean and median over the rebalances of k >= K. Cost: per rebalance the chunks' slowest-rank device "
    "milliseconds summed (the updater's cost lines), the busiest rank's received slots summed over the chunks and "
    "the replanned layers, and least-squares fits of the net cost (rebalance_block_cost) on the device milliseconds "
    "(intercept: the snapshot, the commit and the chunk rounds' fixed cost; slope: how much of the transfer the "
    "rounds wait for) and of each chunk's device milliseconds on its busiest rank's received slots (ms a slot), each "
    "with its standard errors; and the medians over k >= K of those, of the net cost's two blocks (the snapshot's "
    "round; the commit's through the last chunk's), of the snapshot's load all-reduce and of the bytes written.")


def _ols(xs, ys):
    """Least squares y = b0 + b1 x: (b0, b1, se0, se1, n), None for fewer than 3 points or no spread in x."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    b1 = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    b0 = my - b1 * mx
    s2 = sum((y - b0 - b1 * x) ** 2 for x, y in zip(xs, ys)) / (n - 2)
    return {"b0": b0, "b1": b1, "se_b0": math.sqrt(s2 * (1 / n + mx * mx / sxx)), "se_b1": math.sqrt(s2 / sxx),
            "rmse": math.sqrt(s2), "n": n}


def rebalance_by_age(rebalances, from_k=11, model="target", max_age=8):
    """REBALANCE_AGE_RULE over rebalance_table's kept rebalances (in order): {"from_k", "by_age": {series: [{"age",
    "n", "mean", "median"}]} (ages above max_age pooled into max_age), "per_rebalance": [{"k", "replanned_layers",
    "device_ms", "busiest_slots", "moved_slots", "net_cost_ms", series means}], "series": {series: {"mean", "median",
    "n"}}, "net_on_device": _ols, "chunk_device_on_slots": _ols, "max_age"} (the markdown names the pooled age max_age+)."""
    age, by_age, per, chunk_x, chunk_y = {}, {}, [], [], []
    kinds = ("observed decode", "observed prefill", "observed total", "expected decode", "expected prefill",
             "expected total")
    for rb in rebalances:
        logged = (rb.get("logged") or {}).get(model) or {}
        balance = logged.get("balance_by_layer") or {}
        replanned = {layer for c in rb.get("chunks") or [] for layer in c["layers"]}
        k = rb.get("k")
        if k is not None and k >= from_k:
            for series in ("observed decode", "observed prefill", "observed total"):
                for layer, value in (balance.get(series) or {}).items():
                    a = age.get(int(layer))
                    if a is not None and value == value:
                        by_age.setdefault(series, {}).setdefault(min(a, max_age), []).append(value)
        for layer in {int(x) for x in (balance.get("observed total") or {})} | replanned | set(age):
            if layer in replanned:
                age[layer] = 1
            elif age.get(layer) is not None:
                age[layer] += 1
        chunks = logged.get("chunks") or []
        for c in chunks:
            if c.get("device_ms_max") is not None and c.get("most_received") is not None:
                chunk_x.append(c["most_received"])
                chunk_y.append(c["device_ms_max"])
        m = (rb.get("models") or {}).get(model) or {}
        blocks = [q.get("max_excess_ms") if q else None for q in rb.get("net_costs") or []]
        row = {"k": k, "replanned_layers": len(replanned), "device_ms": logged.get("device_ms_sum_of_max"),
               "busiest_slots": sum(c.get("most_received") or 0 for c in chunks),
               "moved_slots": (m.get("commit") or {}).get("moved_slots"), "net_cost_ms": rb.get("net_cost_ms"),
               # rebalance_table's two blocks: the snapshot's round, the commit's through the last chunk's
               "net_snapshot_ms": blocks[0] if len(blocks) == 2 else None,
               "net_apply_ms": blocks[1] if len(blocks) == 2 else None,
               "reduce_ms": (logged.get("snapshot") or {}).get("reduce_ms_max"),
               "bytes_written": logged.get("bytes_written")}
        for series in kinds:
            v = [x for x in (balance.get(series) or {}).values() if x == x]
            row[series] = sum(v) / len(v) if v else None
        per.append(row)
    kept = [r for r in per if r["k"] is not None and r["k"] >= from_k]
    series = {}
    for s in kinds:
        v = [r[s] for r in kept if r[s] is not None]
        series[s] = {"mean": sum(v) / len(v) if v else None, "median": statistics.median(v) if v else None,
                     "n": len(v)}
    fit_rows = [r for r in per if r["device_ms"] is not None and r["net_cost_ms"] is not None]
    return {"from_k": from_k, "max_age": max_age, "rule": REBALANCE_AGE_RULE,
            "by_age": {s: [{"age": a, "n": len(v), "mean": sum(v) / len(v), "median": statistics.median(v)}
                           for a, v in sorted(ages.items())] for s, ages in by_age.items()},
            "per_rebalance": per, "series": series,
            "net_on_device": _ols([r["device_ms"] for r in fit_rows], [r["net_cost_ms"] for r in fit_rows]),
            "chunk_device_on_slots": _ols(chunk_x, chunk_y)}


def rebalance_age_markdown(age):
    """rebalance_by_age as markdown: the age table, the series means and the two fits."""
    rows = [f"### Balance by the live row's age and the cost fits (rebalance --by-age {age['from_k']})", "",
            "| series | " + " | ".join(f"age {a['age']}{'+' if a['age'] == age.get('max_age') else ''}"
                                      for a in age["by_age"].get("observed decode", [])) + " |"]
    rows.append("|---|" + "---|" * len(age["by_age"].get("observed decode", [])))
    for s in ("observed decode", "observed prefill", "observed total"):
        rows.append(f"| {s} | " + " | ".join(f"{a['mean']:.4f} (n {a['n']})" for a in age["by_age"].get(s, [])) + " |")
    rows += ["", "| series (layers' mean a rebalance, k >= %d) | mean | median | rebalances |" % age["from_k"],
             "|---|---|---|---|"]
    for s, v in age["series"].items():
        rows.append(f"| {s} | {_rb_fmt(v['mean'], '%.4f')} | {_rb_fmt(v['median'], '%.4f')} | {v['n']} |")
    for name, f, what in (("net_on_device", age["net_on_device"], "net cost ms = b0 + b1 x device ms"),
                          ("chunk_device_on_slots", age["chunk_device_on_slots"],
                           "chunk device ms = b0 + b1 x the busiest rank's received slots")):
        rows.append("" if f is None else
                    f"\n{what}: b0 {f['b0']:.3f} (SE {f['se_b0']:.3f}), b1 {f['b1']:.4f} (SE {f['se_b1']:.4f}), "
                    f"rmse {f['rmse']:.2f}, n {f['n']}")
    per = [r for r in age["per_rebalance"] if r["k"] is not None and r["k"] >= age["from_k"]]
    if per:
        def med(key, fmt):
            if key == "gb_written":
                v = [r["bytes_written"] / 1e9 for r in per if r.get("bytes_written") is not None]
            else:
                v = [r[key] for r in per if r.get(key) is not None]
            return _rb_fmt(statistics.median(v) if v else None, fmt)
        rows.append(f"\nMedians over the rebalances of k >= {age['from_k']}: replanned layers "
                    f"{med('replanned_layers', '%g')}, moved slots {med('moved_slots', '%g')}, busiest rank's received "
                    f"slots {med('busiest_slots', '%g')}, device ms {med('device_ms', '%.1f')}, net cost ms "
                    f"{med('net_cost_ms', '%.1f')} (snapshot block {med('net_snapshot_ms', '%.1f')}, commit through "
                    f"the last chunk {med('net_apply_ms', '%.1f')}), the snapshot's load all-reduce ms "
                    f"{med('reduce_ms', '%.2f')}, GB written {med('gb_written', '%.2f')}")
    return "\n".join(rows)


def _rb_fmt(x, fmt="%.3f"):
    return "-" if x is None else fmt % x


def rebalance_markdown(res):
    """rebalance_table as two markdown tables: one row per rebalance and model, one per chunk."""
    def gb(value):
        return _rb_fmt(value / 1e9 if value is not None else None)

    rows = ["| rebalance | model | forward | sampled | routes | observed min / mean | 1/min / 1/mean | moved slots "
            "(per rank) | moved GB | expected min / mean | 1/min / 1/mean | snapshot ms | commit ms | chunks ms | "
            "cost ms | share | net cost ms | ops after a prompt round |", "|" + "---|" * 18]
    for rb in res["rebalances"]:
        for name, m in rb["models"].items():
            s, c = m["snapshot"], m["commit"]
            chunks = " ".join(_rb_fmt(x["max_excess_span_ms"] if x else None, "%.1f") for x in rb["chunk_costs"])
            rows.append("| " + " | ".join([
                str(rb["k"]), name, ",".join(map(str, rb["window"]["forward"])),
                ",".join(map(str, rb["window"]["sampled_forwards"])), ",".join(map(str, s["routes"])),
                f"{_rb_fmt(s['min'])} / {_rb_fmt(s['mean'])}",
                f"{_rb_fmt(s['busiest_over_mean_worst'], '%.4f')} / {_rb_fmt(s['busiest_over_mean_of_mean'], '%.4f')}",
                f"{c['moved_slots']} ({','.join(map(str, c['moved_per_copy']))})", gb(c["moved_bytes"]),
                f"{_rb_fmt(c['min'])} / {_rb_fmt(c['mean'])}",
                f"{_rb_fmt(c['busiest_over_mean_worst'], '%.4f')} / {_rb_fmt(c['busiest_over_mean_of_mean'], '%.4f')}",
                _rb_fmt((rb["snapshot_cost"] or {}).get("max_excess_span_ms"), "%.1f"),
                _rb_fmt((rb["commit_cost"] or {}).get("max_excess_span_ms"), "%.1f"), chunks or "-",
                _rb_fmt(rb["cost_ms"], "%.1f"), _rb_fmt(rb["cost_share"], "%.5f"),
                _rb_fmt(rb.get("net_cost_ms"), "%.1f"), str(rb.get("ops_after_prompt", "-"))]) + " |")
    holds = [(rb["k"], name, m["hold"]) for rb in res["rebalances"] for name, m in rb["models"].items()
             if m.get("hold")]
    if holds:
        rows += ["", "Layers that kept their live rows (--eplb-min-balance-gain): " + "; ".join(
            f"rebalance {k} {name} {h['kept']} of {h['layers']} (G {h['min_gain']:g})" for k, name, h in holds) + "."]
    rows += ["", "| rebalance | chunk | layers with P2P lines | lines | in | out | same-GPU | free-riders | received GB | "
             "sent GB | local GB | round | round ms | excess ms per rank | max | span max |", "|" + "---|" * 16]
    for rb in res["rebalances"]:
        for c in rb["chunks"]:
            cost = c.get("cost") or {}
            per = " ".join(f"{r}:{_rb_fmt(v['excess_ms'], '%.1f')}" for r, v in cost.get("per_rank", {}).items())
            rows.append("| " + " | ".join([
                str(rb["k"]), str(c["chunk"]), ",".join(map(str, c["layers"])), str(c["lines"]), str(c["slots_in"]),
                str(c["slots_out"]), str(c["same_gpu"]), str(c["free_riders"]), gb(c["bytes_received"]),
                gb(c["bytes_sent"]), gb(c["bytes_local"]), str(cost.get("round", "-")),
                _rb_fmt(cost.get("ms"), "%.1f"), per or "-", _rb_fmt(cost.get("max_excess_ms"), "%.1f"),
                _rb_fmt(cost.get("max_excess_span_ms"), "%.1f")]) + " |")
    if "net_cost_ms" in res:
        rows += ["", f"Summed cost of {len(res['rebalances'])} rebalances: {_rb_fmt(res['cost_ms'], '%.1f')} ms "
                     f"(round excess, rebalance_cost); {_rb_fmt(res['net_cost_ms'], '%.1f')} ms over the "
                     f"{res['net_rebalances']} with every block's net cost (rebalance_block_cost)."]
        t = res.get("totals")
        if t:
            share = t["net_cost_share_of_window"]
            rows += ["", f"Totals of the {t['rebalances']} kept rebalances (k {t['first_k']} to {t['last_k']}): "
                         f"{t['moved_slots']} moved slots ({_rb_fmt(t['moved_gb'], '%.1f')} GB, median "
                         f"{_rb_fmt(t['median_moved_slots'], '%g')}), net cost {_rb_fmt(t['net_cost_ms'], '%.1f')} ms "
                         f"over {t['net_rebalances']} (median {_rb_fmt(t['median_net_cost_ms'], '%.1f')} ms)"
                         + ("" if share is None else
                            f", {100 * share:.3f} % of the {t['window_ms'] / 1e3:.1f} s window") + "."]
            if t.get("median_snapshot_mean") is not None:
                rows += ["", "Expert balance, medians over the kept rebalances: the live plan at the snapshot "
                             f"(observed mean) {_rb_fmt(t['median_snapshot_mean'], '%.4f')}, busiest over mean "
                             f"{_rb_fmt(t['median_snapshot_busiest_over_mean'], '%.4f')}; the committed plan (expected "
                             f"mean) {_rb_fmt(t['median_commit_mean'], '%.4f')}, busiest over mean "
                             f"{_rb_fmt(t['median_commit_busiest_over_mean'], '%.4f')}; layers the gain gate kept "
                             f"{_rb_fmt(t['median_layers_kept'], '%g')}."]
        g = res.get("host_gaps")
        if g and g["decode_median_ms"] is not None:
            rows += ["", f"Host gaps (decode-only rounds >= {g['factor']:g} x the {g['decode_median_ms']:.1f} ms median): "
                         f"{g['n']} ({g['s']:.2f} s), {g['in_rebalance_blocks']} of them "
                         f"({g['in_rebalance_blocks_s']:.2f} s) in the rebalances' blocks; outside: "
                         + (", ".join(f"round {x['round']} {x['ms']:.1f} ms" for x in g["outside"]) or "none")
                         + (f"; excess over the median {g['excess_s']:.2f} s, outside the blocks "
                            f"{g['outside_excess_s']:.2f} s" if "excess_s" in g else "") + "."]
    logged = [(rb, name, m) for rb in res["rebalances"] for name, m in (rb.get("logged") or {}).items()]
    if logged:
        rows += ["", "| rebalance | model | chunk | layers | ranks | received | sent | same-GPU | free-riders | written GB "
                 "| sent GB | busiest rank received | host ms max | device ms max | balance mean (observed -> expected) |",
                 "|" + "---|" * 15]
        for rb, name, m in logged:
            for c in m["chunks"]:
                bal = c.get("balance") or {}
                kinds = sorted({k.split(" ", 1)[1] for k in bal})
                text = ", ".join(f"{kind} {_rb_fmt((bal.get('observed ' + kind) or {}).get('mean'), '%.4f')} -> "
                                 f"{_rb_fmt((bal.get('expected ' + kind) or {}).get('mean'), '%.4f')}" for kind in kinds)
                rows.append("| " + " | ".join([
                    str(rb["k"]), name, str(c["chunk"]), ",".join(map(str, c["layers"])), str(c["ranks"]),
                    str(c["received"]), str(c["sent"]), str(c["same_gpu"]), str(c["free_riders"]),
                    _rb_fmt(c["bytes_written"] / 1e9), _rb_fmt(c["bytes_sent"] / 1e9), str(c["most_received"]),
                    _rb_fmt(c["host_ms_max"], "%.1f"), _rb_fmt(c["device_ms_max"], "%.1f"), text or "-"]) + " |")
        rows += ["", "| rebalance | model | series | mean busiest/mean over layers | max | layers |", "|" + "---|" * 6]
        for rb, name, m in logged:
            for series, v in sorted(m["balance"].items()):
                rows.append(f"| {rb['k']} | {name} | {series} | {_rb_fmt(v['mean'], '%.4f')} | "
                            f"{_rb_fmt(v['max'], '%.4f')} | {v['layers']} |")
    return "\n".join(rows)


def rebalance_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py rebalance", description=(
        "TokenSpeed's live expert rebalances (--enable-eplb) read from a server log and tied to the batch-line rounds "
        "they ran in (rebalance_table): per rebalance the window's forwards, observed and expected balancedness and "
        "their inverses, moved slots and bytes, and the excess time of the Snapshot, Commit and each ApplyChunk round "
        "per rank and its max. Needs every round logged (--decode-log-interval 1) for the round times."))
    ap.add_argument("log")
    ap.add_argument("--slot-bytes", type=int, required=True,
                    help="fallback bytes per slot for updates without chunk costs")
    ap.add_argument("--layers-per-chunk", type=int, default=8,
                    help="the server's --eplb-rebalance-layers-per-chunk (default 8: main's min(8, 40 layers))")
    ap.add_argument("--window", help="START,END: keep the rebalances whose commit falls inside (ISO 8601); the totals "
                    "line then gives the net cost's share of the window")
    ap.add_argument("--peer-tol-ms", type=float, default=20.0, help="dp_rounds' pairing of the ranks' lines")
    ap.add_argument("--context-rounds", type=int, default=50,
                    help="reference rounds on each side of an op's round (rebalance_cost)")
    ap.add_argument("--size-tol", type=float, default=0.1,
                    help="a reference round's size within this share of the op round's (decode rows or #new-token)")
    ap.add_argument("--span", type=int, default=1, help="rounds on each side of an op's round its excess sums over")
    ap.add_argument("--host-factor", type=float, default=2.0,
                    help="a host gap: a decode-only round of this many times their median or more (itl-budget's)")
    ap.add_argument("--json", action="store_true", help="print the table as JSON")
    ap.add_argument("--out-json")
    ap.add_argument("--by-age", type=int, metavar="K",
                    help="also the balance by the live row's age and the cost fits over the rebalances of k >= K "
                         "(REBALANCE_AGE_RULE; JSON key by_age, a markdown section after the tables)")
    ap.add_argument("--log-utc-offset", metavar="+HH:MM",
                    help="UTC offset of the Python lines' local times, e.g. +00:00, -05:00 or --log-utc-offset=-05:00 "
                         "(default: the run record's time zone, else this process's TZ); the Rust lines carry UTC")
    ap.add_argument("--run-record", metavar="RUN_JSON",
                    help="manage_server.py run.json / server.json whose server_time_zone the Python lines use")
    a = ap.parse_args(join_utc_offset(argv))
    if a.log_utc_offset:
        if not re.fullmatch(r"[+-]\d{2}:\d{2}", a.log_utc_offset):
            ap.error("--log-utc-offset: +HH:MM or -HH:MM")
        sign, hh, mm = a.log_utc_offset[0], a.log_utc_offset[1:3], a.log_utc_offset[4:6]
        os.environ["TZ"] = f"SRV{'-' if sign == '+' else '+'}{hh}:{mm}"  # POSIX: east of UTC is negative
        time.tzset()
    if a.slot_bytes < 1 or a.layers_per_chunk < 1 or a.context_rounds < 1 or a.span < 0:
        ap.error("--slot-bytes, --layers-per-chunk and --context-rounds must be positive, --span >= 0")
    apply_record_time_zone(a, [a.log])
    window = None
    if a.window:
        _, start, end = closed_window(ap, "rebalance=" + a.window)
        window = (start, end)
    with open(a.log, errors="replace") as fh:
        res = rebalance_table(fh, a.layers_per_chunk, a.slot_bytes, a.peer_tol_ms / 1e3, a.context_rounds,
                              a.size_tol, a.span, window, a.host_factor)
    if a.by_age is not None:
        res["by_age"] = rebalance_by_age(res["rebalances"], a.by_age)
    if a.out_json:
        with open(a.out_json, "w") as fh:
            fh.write(json.dumps(res, indent=1) + "\n")
    text = json.dumps(res, indent=1) if a.json else rebalance_markdown(res)
    if a.by_age is not None and not a.json:
        text += "\n\n" + rebalance_age_markdown(res["by_age"])
    print(text)
    return 0


def acceptance_by_rid(paths):
    """{rid: acceptance} from the server logs at paths: the acc_len of each Finish line (RequestStats, or
    Accept_num_tokens_avg), a request's mean tokens per speculative verify step; a RequestStats line whose
    acc_len is not a number (None without speculative decoding) gives none."""
    out = {}
    for path in paths:
        with open(path, errors="replace") as fh:
            for e in parse_lines(fh):
                v = e["stats"].get("acc_len") if e["kind"] == "Finish" else None
                if isinstance(v, (int, float)):
                    out[e["rid"]] = float(v)
    return out


class LogTail:
    """Lines appended to PATH after construction; poll() returns all complete lines so far."""

    def __init__(self, path):
        self.path = path; self.f = open(path, "r", errors="replace")
        self.f.seek(0, 2); self.start_offset = self.f.tell(); self.lines = []; self.buf = ""

    def poll(self):
        data = self.f.read()
        if data:
            data = self.buf + data
            parts = data.split("\n"); self.buf = parts.pop()
            self.lines.extend(p + "\n" for p in parts)
        return self.lines


def in_windows(events, windows, kinds):
    """(window name, event) for each timestamped event of `kinds` in each window (name, start_epoch_or_None,
    end_epoch_or_None) with start <= ts < end, in log order; a window without start holds nothing, one without
    end runs to the end of the log. The window rule of dp_spread and dp_tokens."""
    for e in events:
        if e["kind"] not in kinds or e["ts"] is None:
            continue
        for name, start, end in windows:
            if start is not None and e["ts"] >= start and (end is None or e["ts"] < end):
                yield name, e


def dp_spread(events, windows):
    """{window name: {dp_rank: sum of #new-seq}} over the Prefill events in each window (in_windows). #new-seq is the
    round's extend rows: a chunked prompt counts once per chunk, Mix rounds are not read (module docstring)."""
    counts = {name: {} for name, _, _ in windows}
    for name, e in in_windows(events, windows, ("Prefill",)):
        if "new_seq" in e:
            counts[name][e["dp_rank"]] = counts[name].get(e["dp_rank"], 0) + e["new_seq"]
    return counts


TOKEN_KEYS = ("new_seq", "mix_new_seq", "new_token", "cached_token", "prefill_lines", "mix_lines", "hit_lines")


def dp_tokens(events, windows):
    """{window name: {dp_rank: {key: sum}}} over the Prefill and Mix events in each window (in_windows), keys
    TOKEN_KEYS: new_seq / mix_new_seq the #new-seq of Prefill / Mix lines (extend rows: a chunked prompt
    counts once per chunk), new_token and cached_token the sums of #new-token and #cached-token over both
    (a chunked prompt continues on later lines; #cached-token is nonzero only on a request's first chunk;
    #new-token of a Mix line includes its decode rows' tokens), and the Prefill, Mix and cache-hit line
    counts. See the module docstring for what each field counts."""
    out = {name: {} for name, _, _ in windows}
    for name, e in in_windows(events, windows, ("Prefill", "Mix")):
        r = out[name].setdefault(e["dp_rank"], dict.fromkeys(TOKEN_KEYS, 0))
        mix = e["kind"] == "Mix"
        r["mix_new_seq" if mix else "new_seq"] += e.get("new_seq") or 0
        r["mix_lines" if mix else "prefill_lines"] += 1
        r["new_token"] += e.get("new_token") or 0
        r["cached_token"] += e.get("cached_token") or 0
        r["hit_lines"] += 1 if (e.get("cached_token") or 0) > 0 else 0
    return out


def dp_token_totals(ranks):
    """{key: sum over the DP ranks} of one window's dp_tokens entry ({dp_rank: {key: sum}}), keys TOKEN_KEYS."""
    return {k: sum(r[k] for r in ranks.values()) for k in TOKEN_KEYS}


def render_dp_tokens(tokens, requests=None):
    """One row per window and rank plus an "all" row; requests {window: N} adds per-request figures to "all"."""
    rows = []
    for name, ranks in tokens.items():
        tot = dp_token_totals(ranks)
        for label, r in [(f"rank{k}", ranks[k]) for k in sorted(ranks)] + [("all", tot)]:
            seen = r["new_token"] + r["cached_token"]
            row = (f"{name} {label} new_seq={r['new_seq']} mix_new_seq={r['mix_new_seq']} prefilled={r['new_token']} "
                   f"cached={r['cached_token']} cached_share={r['cached_token'] / seen if seen else 0:.3f} "
                   f"prefill_lines={r['prefill_lines']} mix_lines={r['mix_lines']} hit_lines={r['hit_lines']}")
            n = (requests or {}).get(name)
            if label == "all" and n:
                row += (f" requests={n} prefilled_per_request={r['new_token'] / n:.0f}"
                        f" cached_per_request={r['cached_token'] / n:.0f}")
            rows.append(row)
    return "\n".join(rows)


def parse_window(text):
    """NAME=START[,END] -> (name, start_epoch_or_None, end_epoch_or_None); each bound as parse_time reads it."""
    name, _, span = text.partition("=")
    if not name or not _:
        raise ValueError(f"expected NAME=START[,END], got {text!r}")
    bounds = []
    for part in (span.split(",") + [""])[:2]:
        part = part.strip()
        if not part:
            bounds.append(None)
            continue
        bounds.append(parse_time(part))
    return name, bounds[0], bounds[1]


def closed_window(ap, text, error="--window needs START and END"):
    """parse_window for a mode whose window needs START and END (prefill, round-sizes, interval-fit); argparse error
    `error` otherwise."""
    name, start, end = parse_window(text)
    if start is None or end is None:
        ap.error(error)
    return name, start, end


def render_dp_spread(counts):
    return "\n".join(f"{name} " + " ".join(f"rank{r}={c[r]}" for r in sorted(c)) + f" total={sum(c.values())}"
                     for name, c in counts.items())


def dp_spread_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py dp-spread",
                                 description="#new-seq (prefill rows: a chunked prompt counts once per chunk) per attention-DP rank "
                                             "per time window, from Prefill lines")
    ap.add_argument("log")
    ap.add_argument("--window", action="append", required=True, metavar="NAME=START[,END]")
    ap.add_argument("--json", action="store_true", help="print {window: {rank: count}} as JSON instead")
    ap.add_argument("--tokens", action="store_true",
                    help="also prefilled and prefix-cached prompt tokens and line counts per rank over Prefill and "
                         "Mix lines (dp_tokens); with --json the output is {\"spread\": ..., \"tokens\": ...}")
    ap.add_argument("--requests", action="append", default=[], metavar="NAME=N",
                    help="with --tokens: window NAME served N requests (from the client); adds per-request tokens")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    apply_record_time_zone(a, a.log)
    windows = [parse_window(w) for w in a.window]
    requests = {}
    for text in a.requests:
        name, _, n = text.partition("=")
        if not _ or name not in {w[0] for w in windows} or not n.isdigit():
            ap.error(f"--requests expects NAME=N for a --window NAME, got {text!r}")
        requests[name] = int(n)
    if requests and not a.tokens:
        ap.error("--requests needs --tokens")
    events = engine_events(a, [a.log])
    counts = dp_spread(events, windows)
    spread = {n: {str(r): k for r, k in sorted(c.items())} for n, c in counts.items()}
    if not a.tokens:
        print(json.dumps(spread) if a.json else render_dp_spread(counts))
        return 0
    tokens = dp_tokens(events, windows)
    if a.json:
        print(json.dumps({"spread": spread, "tokens": {n: {str(r): v for r, v in sorted(t.items())}
                                                       for n, t in tokens.items()}, "requests": requests}))
    else:
        print(render_dp_spread(counts))
        print(render_dp_tokens(tokens, requests))
    return 0


def line_gaps(paths, threshold, engine=None, utc_offset=None, interval=40, counts=None, seen=None):
    """Per log and rank, every gap > threshold s between consecutive Prefill/Mix/Decode lines of that rank
    (batch_log.parse_line; no #dp-rank -> rank 0), with both lines' kinds and timestamps as written in the log.
    Gives timestamps to the prefill-chunk stalls e2e_decompose.py only counts (prefill_stalls), e.g. as
    activity-window bounds. With a dict `counts`, sets counts[path] to the number of timestamped batch lines
    read from that log (0: no gap can be found in it, the result is empty, not "no gaps"). With a dict `seen`, sets
    seen["LOG rank R"] to the epoch times of that rank's timestamped batch lines (the ranks a summary covers)."""
    iso = next(p for p, kind in TS_PATTERNS if kind == "iso")
    counts = {} if counts is None else counts
    out = []
    for path in paths:
        prev = {}
        counts[path] = 0
        for e in parse_lines(open(path, errors="replace"), engine, utc_offset, interval):
            if e["kind"] == "Finish" or e["ts"] is None:
                continue
            counts[path] += 1
            m = iso.search(e["line"]); r = e["dp_rank"]
            if seen is not None:
                seen.setdefault(f"{os.path.basename(path)} rank {r}", []).append(e["ts"])
            text = m.group(0) if m else dt.datetime.fromtimestamp(e["ts"], dt.timezone.utc).isoformat()
            if r in prev and e["ts"] - prev[r][0] > threshold:
                out.append({"log": os.path.basename(path), "rank": r, "from_kind": prev[r][1], "to_kind": e["kind"],
                            "from_utc": prev[r][2], "to_utc": text, "gap_s": e["ts"] - prev[r][0]})
            prev[r] = (e["ts"], e["kind"], text)
    return out


EPOCH_SECONDS = re.compile(r"\d+(\.\d+)?")


def parse_time(text):
    """Epoch seconds of a time as the module usage defines it (ISO 8601, UTC when it carries no offset, or epoch seconds):
    digits with an optional fraction are epoch seconds, except eight digits and no fraction, which stay ISO 8601's basic
    date (20261112)."""
    text = text.strip()
    if EPOCH_SECONDS.fullmatch(text) and not (len(text) == 8 and text.isdigit()):
        return float(text)
    t = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).timestamp()


def line_gaps_in_window(gaps, start, end):
    """The gaps of line_gaps whose two lines both lie in [start, end] (epoch seconds)."""
    return [g for g in gaps if start <= parse_time(g["from_utc"]) and parse_time(g["to_utc"]) <= end]


def line_gaps_summary(gaps, thresholds, ranks=()):
    """Per "LOG rank R" and threshold S: the count and summed seconds of the gaps of at least S s. The ranks with a
    gap come first, in gap order; every other "LOG rank R" of `ranks` (e.g. those with batch lines in the window)
    follows with n=0, so a rank without a gap is a row, not an absence."""
    keys = list(dict.fromkeys([f"{g['log']} rank {g['rank']}" for g in gaps] + list(ranks)))
    out = {}
    for key in keys:
        sel = [g for g in gaps if f"{g['log']} rank {g['rank']}" == key]
        out[key] = {f">={t:g}s": {"n": sum(1 for g in sel if g["gap_s"] >= t),
                                  "sum_s": sum(g["gap_s"] for g in sel if g["gap_s"] >= t)} for t in thresholds}
    return out


def line_gap_lines(gaps):
    return [f"{g['log']} rank {g['rank']} {g['from_kind']} -> {g['to_kind']} {g['from_utc']} -> {g['to_utc']} "
            f"{g['gap_s']:.2f}s" for g in gaps]


def line_gaps_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py line-gaps",
                                 description="per log and rank, every gap above THRESHOLD_S between consecutive batch lines")
    ap.add_argument("threshold", type=float, metavar="THRESHOLD_S")
    ap.add_argument("log", nargs="+")
    ap.add_argument("--out-json")
    ap.add_argument("--window", metavar="START,END",
                    help="keep the gaps whose two lines lie in [START, END] (ISO 8601; UTC without an offset)")
    ap.add_argument("--summary", metavar="S[,S...]",
                    help="per log and rank, the count and summed seconds of the gaps of at least each S s")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    apply_record_time_zone(a, a.log)
    counts, seen = {}, {}
    gaps = line_gaps(a.log, a.threshold, a.engine, a.log_utc_offset, a.decode_log_interval, counts, seen)
    for path, n in counts.items():
        if n == 0:
            print(f"batch_log.py line-gaps: warning: no batch line (timestamped Prefill/Mix/Decode) found in {path}; "
                  f"its gap result is empty, not \"no gaps\" (wrong log, or the server's decode-log-interval hiding them?)",
                  file=sys.stderr)
    if a.window:
        start, sep, end = a.window.partition(",")
        if not sep:
            ap.error("--window needs START,END")
        lo, hi = parse_time(start), parse_time(end)
        gaps = line_gaps_in_window(gaps, lo, hi)
        seen = {k: [t for t in v if lo <= t <= hi] for k, v in seen.items()}
    summary = None
    if a.summary:
        thresholds = [float(x) for x in a.summary.split(",")]
        if min(thresholds) < a.threshold:
            ap.error("--summary thresholds must be at least THRESHOLD_S")
        logs = list(dict.fromkeys(os.path.basename(x) for x in a.log))
        summary = line_gaps_summary(gaps, thresholds, sorted(
            (k for k, v in seen.items() if v),
            key=lambda k: (logs.index(k.rsplit(" rank ", 1)[0]), int(k.rsplit(" ", 1)[1]))))
    if a.out_json:
        json.dump(gaps if summary is None else {"gaps": gaps, "summary": summary}, open(a.out_json, "w"), indent=1)
    print("\n".join(line_gap_lines(gaps)))
    for key, row in (summary or {}).items():
        print(f"summary {key} " + " ".join(f"{t}: n={v['n']} sum={v['sum_s']:.1f}s" for t, v in row.items()))
    return 0


def prefill_point(events, prompt_tokens, requests, start=None, end=None):
    """Server-side metrics of one prefill point from parsed events in [start, end) (see `prefill` in
    the module docstring). Chunk time = gap from a rank's Prefill/Mix line to its next line (lines are
    written when a round is dispatched); without a following Prefill/Mix line, the median of gaps to
    any next line, else the median RequestStats prefill_ms (an upper bound: includes queueing)."""
    ev = sorted((e for e in events if e["ts"] is not None and (start is None or e["ts"] >= start)
                 and (end is None or e["ts"] < end)), key=lambda e: e["ts"])
    pf = [e for e in ev if e["kind"] in ("Prefill", "Mix")]
    fin = [e for e in ev if e["kind"] == "Finish"]
    ranks = {}
    for r in sorted({e["dp_rank"] for e in pf}):
        P = [e for e in pf if e["dp_rank"] == r]
        allr = [e for e in ev if e.get("dp_rank") == r and e["kind"] != "Finish"]
        gaps = [{"chunk_tokens": a.get("new_token", 0), "new_seq": a.get("new_seq", 0),
                 "dt_s": b["ts"] - a["ts"], "next_kind": b["kind"]}
                for a, b in zip(allr, allr[1:]) if a["kind"] in ("Prefill", "Mix")]
        pp = [g["dt_s"] for g in gaps if g["next_kind"] in ("Prefill", "Mix")]
        if pp:
            med, src = statistics.median(pp), "prefill->prefill line gaps"
        elif gaps:
            med, src = statistics.median(g["dt_s"] for g in gaps), "prefill->any next line gaps"
        else:
            pm = [float(e["stats"].get("prefill_ms") or 0) / 1e3 for e in fin]
            med, src = (statistics.median(pm) if pm else None), "RequestStats prefill_ms median (upper bound)"
        tok = sum(e.get("new_token", 0) for e in P)
        span = P[-1]["ts"] - P[0]["ts"] + (med or 0)
        by = {}
        for g in gaps:
            if g["next_kind"] in ("Prefill", "Mix"):
                by.setdefault(g["chunk_tokens"], []).append(g["dt_s"])
        ranks[str(r)] = {
            "chunks": len(P), "prefill_tokens": tok, "requests_by_tokens": tok / prompt_tokens,
            "first_prefill_line_s": P[0]["ts"], "last_prefill_line_s": P[-1]["ts"],
            "last_chunk_tokens": P[-1].get("new_token", 0),
            "chunk_time_median_s": med, "chunk_time_source": src,
            "chunk_time_p10_s": percentile(pp, .1), "chunk_time_p90_s": percentile(pp, .9),
            "chunk_time_by_tokens": {str(k): {"n": len(v), "median_s": statistics.median(v)}
                                     for k, v in sorted(by.items())},
            "prefill_span_s": span, "prefill_tok_per_s": tok / span if span else None,
            "chunk_gaps": gaps}
    stats = [e["stats"] for e in fin]
    total = sum(x["prefill_tokens"] for x in ranks.values())
    longest = max((x["prefill_span_s"] for x in ranks.values()), default=0)
    rs_ok = len(stats) == requests and all(
        stat_int(s, "prompt_tokens") == prompt_tokens and stat_int(s, "cache_tokens") == 0 for s in stats)
    cached = [e.get("cached_token") for e in pf]
    lines_ok = bool(pf) and all(c == 0 for c in cached)
    if stats:
        source, cache_ok = "requeststats", rs_ok
    elif pf and all(c is not None for c in cached):
        source, cache_ok = "prefill-lines", lines_ok
    else:
        source, cache_ok = "none", False
    return {"prompt_tokens": prompt_tokens, "requests": requests, "ranks": ranks,
            "prefill_tokens_total": total, "prefill_tokens_expected": requests * prompt_tokens,
            "prefill_tokens_ok": total == requests * prompt_tokens,
            "requeststats_n": len(stats),
            "requeststats_prompt_tokens": sorted({stat_int(s, "prompt_tokens") for s in stats}),
            "requeststats_cache_tokens": sorted({stat_int(s, "cache_tokens") for s in stats}),
            "requeststats_ok": rs_ok,
            "prefill_lines_cached_tokens": sorted({-1 if c is None else c for c in cached}),
            "prefill_lines_cached_token_sum": sum(c or 0 for c in cached),
            "prefill_lines_ok": lines_ok,
            "validity_source": source,
            "cache_tokens": (sorted({stat_int(s, "cache_tokens") for s in stats}) if source == "requeststats"
                             else sorted({-1 if c is None else c for c in cached})),
            "steps": len(pf),
            "present_max": max((e.get("running", 0) + e.get("queue", 0) for e in pf), default=0),
            "steps_seq": [f'{e.get("new_seq", 0)}/{e.get("new_token", 0)}' for e in pf],
            "last_finish_s": max((e["ts"] for e in fin), default=None),
            "server_tok_per_s_all_ranks": total / longest if longest > 0 else None,
            "valid": total == requests * prompt_tokens and cache_ok}


def stat_int(stats, key):
    v = stats.get(key)
    return int(v) if isinstance(v, (int, float)) else -1


def chunk_cost(points):
    """Chunk gaps of valid points pooled by (chunk tokens, new seq, completes a request, batch class);
    requests are taken as prefilled in order on each rank."""
    pool = {}
    for p in points:
        if not p["valid"]:
            continue
        for rank in p["ranks"].values():
            done = 0
            for g in rank["chunk_gaps"]:
                before, done = done, done + g["chunk_tokens"]
                if g["next_kind"] not in ("Prefill", "Mix"):
                    continue
                completes = done // p["prompt_tokens"] > before // p["prompt_tokens"]
                key = (g["chunk_tokens"], g["new_seq"], "final" if completes else "intermediate",
                       "B1" if p["requests"] == 1 else "B>=4")
                pool.setdefault(key, []).append(g["dt_s"])
    return [{"chunk_tokens": k[0], "new_seq": k[1], "completes_request": k[2], "batch_class": k[3], "n": len(v),
             "median_ms": 1e3 * statistics.median(v), "p10_ms": 1e3 * percentile(v, .1),
             "p90_ms": 1e3 * percentile(v, .9), "tok_per_s": k[0] / statistics.median(v)}
            for k, v in sorted(pool.items())]


def tail(points):
    """Final prefill step of each valid point (last Prefill line of any rank to the last Finish line;
    ranks step together) by tail-chunk size, and a line through the group medians per batch class."""
    rows = []
    for name, p in points.items():
        if not p["valid"] or not p["ranks"] or p["last_finish_s"] is None:
            continue
        sizes = sorted({r["last_chunk_tokens"] for r in p["ranks"].values()})
        last = max(r["last_prefill_line_s"] for r in p["ranks"].values())
        rows.append({"point": name, "L": p["prompt_tokens"], "B": p["requests"], "tail_tokens": sizes,
                     "final_step_ms": 1e3 * (p["last_finish_s"] - last)})
    groups = {}
    for r in rows:
        if len(r["tail_tokens"]) == 1:
            groups.setdefault((r["tail_tokens"][0], "B1" if r["B"] == 1 else "B>=4"), []).append(r["final_step_ms"])
    summary = [{"tail_tokens": k[0], "batch_class": k[1], "n": len(v), "median_ms": statistics.median(v),
                "min_ms": min(v), "max_ms": max(v)} for k, v in sorted(groups.items())]
    fits = {}
    for bc in ("B1", "B>=4"):
        pts = [(x["tail_tokens"], x["median_ms"]) for x in summary if x["batch_class"] == bc]
        if len({x for x, _ in pts}) > 1:
            mx, my = statistics.mean(x for x, _ in pts), statistics.mean(y for _, y in pts)
            b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
            fits[bc] = {"fixed_ms": my - b * mx, "per_token_ms": b}
    return {"rows": rows, "summary": summary, "fit_group_medians": fits}


def prefill_main(argv):
    import argparse, json, os
    ap = argparse.ArgumentParser(prog="batch_log.py prefill", description="prefill points from the server log")
    ap.add_argument("log", nargs="+")
    ap.add_argument("--benchmark-json", help="amd-tracking run_evalscope_matrix.py benchmark.json (phase windows, "
                    "prompt_tokens, concurrency)")
    ap.add_argument("--window", action="append", default=[], metavar="NAME=START,END")
    ap.add_argument("--prompt-tokens", type=int); ap.add_argument("--requests", type=int)
    ap.add_argument("--chunk-cost", action="store_true"); ap.add_argument("--tail", action="store_true")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    if bool(a.benchmark_json) == bool(a.window):
        ap.error("give --benchmark-json or --window")
    if a.window and not (a.prompt_tokens and a.requests):
        ap.error("--window needs --prompt-tokens and --requests")
    events = load_events(a.log)
    specs = []
    if a.benchmark_json:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from e2e_decompose import phase_windows
        bj = json.load(open(a.benchmark_json))
        # one point per result; the matrix reuses phase names across concurrencies (measured-1 at c1, c2, ...),
        # so once any phase name repeats every name gets "/c<concurrency>" (e2e_decompose.py phase_windows labels
        # only the repeated names, PHASE-cC; only its times are used here, so this tool's names stay as they were)
        names = [r["phase"] for r in bj["results"]]
        dup = len(set(names)) < len(names)
        specs = [(f'{r["phase"]}/c{int(r["concurrency"])}' if dup else r["phase"], s, e, int(bj["prompt_tokens"]),
                  int(r["concurrency"])) for r, (_, _, s, e) in zip(bj["results"], phase_windows(a.benchmark_json))]
    for w in a.window:
        name, s, e = closed_window(ap, w, f"--window {w!r}: prefill windows need START and END")
        specs.append((name, s, e, a.prompt_tokens, a.requests))
    points = {name: prefill_point(events, L, B, s, e) for name, s, e, L, B in specs}
    res = {"points": points}
    print("| point | L | B | valid | cache_tokens | validity source | steps | present max | step new_seq/new_token "
          "| ranks: requests / chunks / chunk ms median | server tok/s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, p in points.items():
        ranks = "; ".join(f"r{k} {v['requests_by_tokens']:g}/{v['chunks']}/"
                          + ("-" if v["chunk_time_median_s"] is None else f"{1e3 * v['chunk_time_median_s']:.2f}")
                          for k, v in p["ranks"].items())
        tps = p["server_tok_per_s_all_ranks"]
        print(f"| {name} | {p['prompt_tokens']} | {p['requests']} | {p['valid']} | {p['cache_tokens']} | "
              f"{p['validity_source']} | {p['steps']} | {p['present_max']} | {' '.join(p['steps_seq'])} | "
              f"{ranks} | {'-' if tps is None else f'{tps:.0f}'} |")
    if a.chunk_cost:
        res["chunk_cost"] = chunk_cost(points.values())
        print("\n| chunk tokens | new seq | completes a request | batch | n | median ms | p10 ms | p90 ms | tok/s |")
        print("|---|---|---|---|---|---|---|---|---|")
        for c in res["chunk_cost"]:
            print(f"| {c['chunk_tokens']} | {c['new_seq']} | {c['completes_request']} | {c['batch_class']} | {c['n']} | "
                  f"{c['median_ms']:.2f} | {c['p10_ms']:.2f} | {c['p90_ms']:.2f} | {c['tok_per_s']:.0f} |")
    if a.tail:
        res["tail"] = tail(points)
        print("\n| tail tokens | batch | n | final step median ms | min | max |\n|---|---|---|---|---|---|")
        for t in res["tail"]["summary"]:
            print(f"| {t['tail_tokens']} | {t['batch_class']} | {t['n']} | {t['median_ms']:.1f} | {t['min_ms']:.1f} | {t['max_ms']:.1f} |")
        for bc, v in res["tail"]["fit_group_medians"].items():
            print(f"fit {bc}: final_step_ms = {v['fixed_ms']:.1f} + {v['per_token_ms'] * 1e3:.2f} ms per 1000 tokens")
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=1)
    return 0 if all(p["valid"] for p in points.values()) else 3


def prefill_rounds(events, start, end):
    """Every Prefill/Mix line of every rank in [start, end), in time order per rank, with its gap to the rank's next
    batch line (dt_s, next_kind) and its fields (new_seq, new_token, cached_token, queue, running)."""
    ev = batch_lines(events, start, end)
    rounds = []
    for r in sorted({e["dp_rank"] for e in ev}):
        L = [e for e in ev if e["dp_rank"] == r]
        for a, b in zip(L, L[1:] + [None]):
            if a["kind"] not in ("Prefill", "Mix"):
                continue
            rounds.append({"rank": r, "ts": a["ts"], "kind": a["kind"],
                           "dt_s": None if b is None else b["ts"] - a["ts"],
                           "next_kind": None if b is None else b["kind"],
                           "new_seq": a.get("new_seq", 0), "new_token": a.get("new_token", 0),
                           "cached_token": a.get("cached_token", 0), "queue": a.get("queue", 0),
                           "running": a.get("running", 0)})
    return rounds


def round_sizes(rounds):
    """How big prefill rounds are, per rank: rounds, the budget (largest #new-token seen) and the share of rounds at
    it with their share of the tokens, the share under 1024 and under 4096 new tokens, the median and P90 of #new-seq,
    the medians of #new-token and new tokens per request, the share followed by another Prefill/Mix line and the
    share showing #queue-req > 0. Prefix-cache shares are dp-spread --tokens' (cached_share, hit_lines)."""
    import numpy as np
    out = {}
    for r in sorted({g["rank"] for g in rounds}):
        R = [g for g in rounds if g["rank"] == r]
        nt = np.array([g["new_token"] for g in R], float); ns = np.array([g["new_seq"] for g in R], float)
        top = nt.max()
        out[str(r)] = {"rounds": len(R), "budget": int(top), "share_full_budget": float((nt >= top).mean()),
                       "token_share_in_full_budget_rounds": float(nt[nt >= top].sum() / nt.sum()) if nt.sum() else 0.0,
                       "share_lt_1024": float((nt < 1024).mean()), "share_lt_4096": float((nt < 4096).mean()),
                       "median_new_seq": float(np.median(ns)), "p90_new_seq": float(np.percentile(ns, 90)),
                       "median_new_token": float(np.median(nt)),
                       "median_tokens_per_request": float(np.median(nt / np.maximum(ns, 1))),
                       "share_next_prefill": float(np.mean([g["next_kind"] in ("Prefill", "Mix") for g in R])),
                       "share_queue_gt0": float(np.mean([g["queue"] > 0 for g in R]))}
    return out


def gap_envelope(rounds, bins=(1, 512, 1024, 2048, 4096, 8192, 1 << 30)):
    """Prefill->Prefill gaps of each rank by #new-token bin [lo, hi): n, p10, median, p90 (ms). With a decode log
    interval above 1 a gap holds the round plus any unlogged decode rounds before the next prefill round, so p10 is
    near the round's own time (an upper bound of it) and the spread above it is hidden decode and peer-wait."""
    import numpy as np
    out = []
    for r in sorted({g["rank"] for g in rounds}):
        for lo, hi in zip(bins, bins[1:]):
            v = [1e3 * g["dt_s"] for g in rounds if g["rank"] == r and g["next_kind"] in ("Prefill", "Mix")
                 and lo <= g["new_token"] < hi]
            if v:
                out.append({"rank": r, "lo": lo, "hi": hi, "n": len(v), "p10_ms": float(np.percentile(v, 10)),
                            "median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90))})
    return out


def round_sizes_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py round-sizes",
                                 description="prefill round sizes and the Prefill->Prefill gap envelope by size per rank")
    ap.add_argument("log", nargs="+")
    # One window a call: repeated, argparse kept only the last, silently.
    ap.add_argument("--window", required=True, action="append", metavar="NAME=START,END")
    ap.add_argument("--out-json")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if len(a.window) > 1:
        ap.error(f"--window given {len(a.window)} times; round-sizes takes one window a call")
    apply_record_time_zone(a, a.log)
    events = engine_events(a, a.log)
    name, s, e = closed_window(ap, a.window[0])
    rounds = prefill_rounds(events, s, e)
    res = {"window": name, "sizes": round_sizes(rounds), "envelope": gap_envelope(rounds)}
    print(f"== {name} prefill rounds={len(rounds)}")
    for r, z in res["sizes"].items():
        print(f" rank{r}: " + " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in z.items()))
    for b in res["envelope"]:
        print(f" rank{b['rank']} gap #new-token [{b['lo']},{b['hi']}): n={b['n']} p10={b['p10_ms']:.0f} "
              f"median={b['median_ms']:.0f} p90={b['p90_ms']:.0f} ms")
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=1)
    return 0


# when an interval fit may stand in for a line-gap split (interval_fit "valid"; e2e_decompose.py reads it)
INTERVAL_FIT_VALID = {"min_ranks": 2, "min_intervals": 20, "max_dropped_share": 0.2, "min_r2": 0.95,
                      "min_coverage": 0.8}
IFIT_NAMES = ("fixed_per_round", "per_request", "per_new_token", "per_cached_token", "decode_round",
              "decode_per_running")


def prefill_round_clusters(lines, tol_s):
    """Global rounds from every rank's lines (time-ordered; Prefill/Mix, or every batch line for dp_rounds): the
    lines split, in their order, into runs each of distinct ranks within tol_s of the run's first line (attention-DP
    ranks step together, one line per rank per round), the fewest such rounds and among those the least summed
    spread (PAIRING_RULE). Returns [(ts, {rank: line}, widest line)], the widest line being the one with the most
    #new-token (the round lasts as long as its slowest rank)."""
    lines = list(lines)
    n = len(lines)
    best = [(0, 0.0)] + [None] * n  # per prefix: (rounds, summed spread)
    cut = [0] * (n + 1)  # the start of the prefix's last round
    for i in range(1, n + 1):
        ranks, last = set(), lines[i - 1]["ts"]
        for j in range(i - 1, -1, -1):  # the last round lines[j:i], shortest first
            e = lines[j]
            if e["dp_rank"] in ranks or last - e["ts"] > tol_s:
                break
            ranks.add(e["dp_rank"])
            cand = (best[j][0] + 1, best[j][1] + (last - e["ts"]))
            if best[i] is None or cand <= best[i]:  # ties: the longer last round, as the greedy pairing chose
                best[i], cut[i] = cand, j
    out, i = [], n
    while i > 0:
        j = cut[i]
        by, widest = {}, lines[j]
        for e in lines[j:i]:
            by[e["dp_rank"]] = e
            if e.get("new_token", 0) > widest.get("new_token", 0):
                widest = e
        out.append((lines[j]["ts"], by, widest))
        i = j
    return out[::-1]


# PAIRING_RULE: the ranks' lines are cut, in time order, into rounds of distinct ranks each within tol_s of its first
# line, the fewest rounds and among those the least summed spread (last line - first line of each round): a dynamic
# program over the cuts. The greedy pairing it replaces (a round takes each other rank's next line within tol_s of
# its first) gave as many rounds but could lock out of phase: a rank's lone line followed, within tol_s, by every
# rank's next round paired rank r of each round with rank r' of the round before until a gap above tol_s (r3-tk-flaky:
# the step proxy's fake, rounds 4-12 ms apart under 20 ms; TokenSpeed's own logs where a Decode line came 15 ms before
# a run of Prefill rounds 1.7 ms apart). Where the greedy pairing is in phase the two agree.


def interval_fit(events, start, end, interval=40, peer_tol_s=0.05, trim_mad=4.0, lockstep=True, count_rule="tokenspeed",
                 lag=ROUND_LAG):
    """Exact-count fit of prefill round cost from the round counter behind Decode lines. The engine counts every
    dispatched round and writes a Decode line only on a decode round whose count is a multiple of `interval`
    (tokenspeed-engine/crates/ts-control/src/batch_log.rs log_dispatch); Prefill/Mix rounds are always logged. So
    two consecutive Decode lines a, b of a rank enclose exactly interval*k rounds [a, b), p of them its Prefill/Mix
    lines, and the k-1 multiples of `interval` inside are its prefill rounds: ceil((p+q)/interval) <= k <= p+1.
    With lockstep (more than one rank: attention-DP ranks step together, so a rank's decode round lasts its peers'
    concurrent prefill round) q more rounds are prefill rounds of peers only (prefill_round_clusters). Model:
      T = sum over the p + q prefill rounds of (a + b*new_seq + c*new_token + e*cached_token)
          + (interval*k - p - q) * (d0 + d1*running)
    a round shared with peers taking the widest line's row. k is the allowed integer nearest the current fit; the fit
    is repeated, and intervals whose residual exceeds trim_mad x max(MAD, 1 ms) (a rank idle between waves, stalls) are dropped.
    Returns coefficients (coef_s, IFIT_NAMES), R^2, residuals, per rank the split of its kept intervals' time into
    own prefill (per term), peer-wait (rounds of peers' prefill) and decode, the kept intervals (kept_spans,
    [start, end] epoch seconds per rank), and the verdict of INTERVAL_FIT_VALID (valid, invalid_reasons).
    count_rule "sglang": SGLang counts decode rounds only (forward_ct_decode) and logs every `interval`-th, so two
    consecutive Decode lines enclose exactly `interval` decode rounds plus the rank's p own prefill rounds (k = 1);
    under lockstep q of those decode rounds last a peer's prefill round, so nd = interval - q.
    At interval 1 (count_rule "tokenspeed") every round is logged, and an interval's time is that of its rounds
    [a, b) as dp_rounds times them (each at ROUND_LAG: TokenSpeed writes a line at dispatch and its overlap scheduler
    dispatches round i+1 once round i-1's results are in, so the gap from line a to line b is the rounds [a-1, b-1));
    k is then the dp_rounds count from a to b, and an interval whose rounds have no time (the log ends) is left out
    (lag 0: the line-to-line gaps, the fit before the lag was known)."""
    import math, bisect, numpy as np
    ev = batch_lines(events, start, end)
    lagged = interval == 1 and count_rule == "tokenspeed" and lag > 0
    if lagged:
        dpr = dp_rounds(events, lag=lag)
        round_of = {id(line): i for i, r in enumerate(dpr) for line in r["lines"].values()}
        cum_ms = [0.0]
        for r in dpr:
            cum_ms.append(cum_ms[-1] + r["ms"] if r["ms"] is not None and cum_ms[-1] is not None else None)
    ranks = sorted({e["dp_rank"] for e in ev})
    multi = lockstep and len(ranks) > 1
    clusters = prefill_round_clusters([e for e in ev if e["kind"] in ("Prefill", "Mix")], peer_tol_s) if multi else []
    cts = [c[0] for c in clusters]
    row = lambda g: np.array([1.0, g.get("new_seq", 0), g.get("new_token", 0), g.get("cached_token", 0)])  # noqa: E731
    rows = []
    for r in ranks:
        L = [e for e in ev if e["dp_rank"] == r]
        D = [i for i, e in enumerate(L) if e["kind"] == "Decode"]
        for i0, i1 in zip(D, D[1:]):
            a, b = L[i0], L[i1]
            own = L[i0 + 1:i1]
            x, xp, q = np.zeros(4), np.zeros(4), 0
            if multi:
                # rounds opened in [a - tol, b): own ones (its line is one of own; a round opened up to tol before a
                # holds an own line dispatched after a) and peers' alone in [a - tol/2, b - tol/2) (the ranks dispatch
                # a round within tol/2 of each other, so a peer's line up to tol/2 before a is round a's)
                mine = {id(e) for e in own}; seen = set(); h = peer_tol_s / 2
                for ts, members, wide in clusters[bisect.bisect_left(cts, a["ts"] - peer_tol_s):bisect.bisect_left(cts, b["ts"])]:
                    if r in members:
                        if id(members[r]) in mine:
                            x += row(wide); seen.add(id(members[r]))
                    elif a["ts"] - h <= ts < b["ts"] - h:
                        q += 1; xp += row(wide)
                for e in own:
                    if id(e) not in seen:
                        x += row(e)
            else:
                for e in own:
                    x += row(e)
            p = len(own)
            k_lo, k_hi = (1, 1) if count_rule == "sglang" else (max(1, math.ceil((p + q) / interval)), p + 1)
            T = b["ts"] - a["ts"]
            if lagged:
                # the rounds [a, b) of dp_rounds: their times, own prefill rounds (r's line extends) and peer-only ones
                # (r decodes while a peer extends), each at its widest extending line, as prefill_round_clusters takes
                ia, ib = round_of.get(id(a)), round_of.get(id(b))
                if ia is None or ib is None or cum_ms[ib] is None:
                    continue
                T, k_lo, k_hi = (cum_ms[ib] - cum_ms[ia]) / 1e3, ib - ia, ib - ia
                x, xp, q = np.zeros(4), np.zeros(4), 0
                for rd in dpr[ia:ib]:
                    ext = [e for e in rd["lines"].values() if e["kind"] != "Decode"]
                    if not ext:
                        continue
                    wide = max(ext, key=lambda e: e.get("new_token", 0))
                    if rd["lines"].get(r) is not None and rd["lines"][r]["kind"] != "Decode":
                        x += row(wide)
                    elif multi:
                        q += 1
                        xp += row(wide)
            rows.append({"rank": r, "t0": a["ts"], "t1": b["ts"], "T": T, "p": p, "q": q,
                         "x_own": x, "x_peer": xp, "running": a.get("running", 0),
                         "ks": list(range(k_lo, max(k_lo, k_hi) + 1)), "count_conflict": k_lo > k_hi})
    if len(rows) < 10:
        return {"n": len(rows), "error": "too few Decode-line intervals", "valid": False,
                "invalid_reasons": ["too few Decode-line intervals"]}
    td0 = np.median([w["T"] / interval for w in rows if w["p"] == 0 and w["q"] == 0] or [0.03])
    coef = np.array([0.1, 0.0, 25e-6, 0.0, td0, 0.0])
    keep = np.ones(len(rows), bool)
    for _ in range(6):
        X, y = [], []
        for w in rows:
            pre, npre = w["x_own"] + w["x_peer"], w["p"] + w["q"]
            best = None
            for k in w["ks"]:
                nd = max(interval - w["q"], 0) if count_rule == "sglang" else max(interval * k - npre, 0)
                pred = pre @ coef[:4] + nd * (coef[4] + coef[5] * w["running"])
                if best is None or abs(w["T"] - pred) < abs(w["T"] - best[1]):
                    best = (k, pred, nd)
            w["k"], w["nd"] = best[0], best[2]
            X.append(list(pre) + [w["nd"], w["nd"] * w["running"]]); y.append(w["T"])
        X, y = np.array(X, float), np.array(y, float)
        coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        res = y - X @ coef
        mad = max(float(np.median(np.abs(res[keep] - np.median(res[keep])))), 1e-3)  # >= 1 ms: dispatch jitter
        keep = np.abs(res - np.median(res[keep])) <= trim_mad * mad
    coef = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    res = (y - X @ coef)[keep]
    yk = y[keep]
    split, spans = {}, {}
    for w, kp in zip(rows, keep):
        if not kp:
            continue
        s = split.setdefault(str(w["rank"]), {"intervals": 0, "time_s": 0.0, "prefill_rounds": 0, "peer_wait_rounds": 0,
                                              "decode_rounds": 0, "prefill_s": {n: 0.0 for n in IFIT_NAMES[:4]},
                                              "peer_wait_s": 0.0, "decode_s": 0.0})
        s["intervals"] += 1; s["time_s"] += w["T"]; s["prefill_rounds"] += w["p"]; s["peer_wait_rounds"] += w["q"]
        s["decode_rounds"] += int(w["nd"])
        for n, c, v in zip(IFIT_NAMES[:4], coef[:4], w["x_own"]):
            s["prefill_s"][n] += float(c * v)
        s["peer_wait_s"] += float(w["x_peer"] @ coef[:4])
        s["decode_s"] += float(w["nd"] * (coef[4] + coef[5] * w["running"]))
        spans.setdefault(str(w["rank"]), []).append([w["t0"], w["t1"]])
    ss = float(((yk - yk.mean()) ** 2).sum())
    out = {"n": int(keep.sum()), "dropped_by_trim": int((~keep).sum()), "interval": interval, "lockstep": multi,
           "count_rule": count_rule, **({"round_lag": lag} if lagged else {}),
           "ranks": len(ranks), "window_s": end - start,
           "count_conflicts": sum(w["count_conflict"] for w in rows),
           "coef_s": {n: float(c) for n, c in zip(IFIT_NAMES, coef)}, "r2": 1 - float((res ** 2).sum()) / ss if ss else None,
           "residual_ms": {"rms": 1e3 * float(np.sqrt((res ** 2).mean())), "p10": 1e3 * float(np.percentile(res, 10)),
                           "p50": 1e3 * float(np.percentile(res, 50)), "p90": 1e3 * float(np.percentile(res, 90)),
                           "abs_p90": 1e3 * float(np.percentile(np.abs(res), 90))},
           "mean_interval_s": float(yk.mean()), "running_max": max(w["running"] for w in rows), "split": split,
           "kept_spans": spans}
    out["invalid_reasons"] = interval_fit_invalid(out, ranks)
    out["valid"] = not out["invalid_reasons"]
    return out


def interval_fit_invalid(f, ranks):
    """Why an interval fit may not stand in for the line-gap split (INTERVAL_FIT_VALID; empty when valid): fewer than
    min_ranks ranks (one replica: its idle time between turns falls inside Decode-line intervals and the fit puts it
    into prefill), fewer than min_intervals kept intervals or more than max_dropped_share dropped, R^2 below min_r2,
    a rank whose kept intervals cover less than min_coverage of the window, or a non-physical fit: a one-request
    prefill round (fixed + per_request) or the cost per new token not positive, a decode round at no running request
    or at the largest batch not positive, or a negative term in a rank's split."""
    V, c, why = INTERVAL_FIT_VALID, f["coef_s"], []
    if len(ranks) < V["min_ranks"] or not f["lockstep"]:
        why.append(f"{len(ranks)} rank(s), lockstep {f['lockstep']}: idle time inside intervals is fitted as prefill")
    if f["n"] < V["min_intervals"]:
        why.append(f"{f['n']} kept intervals < {V['min_intervals']}")
    if f["dropped_by_trim"] > V["max_dropped_share"] * (f["n"] + f["dropped_by_trim"]):
        why.append(f"{f['dropped_by_trim']} of {f['n'] + f['dropped_by_trim']} intervals dropped")
    if f["r2"] is None or f["r2"] < V["min_r2"]:
        why.append(f"R2 {f['r2']} < {V['min_r2']}")
    for r in ranks:
        s = f["split"].get(str(r))
        cov = s["time_s"] / f["window_s"] if s and f["window_s"] > 0 else 0.0
        if cov < V["min_coverage"]:
            why.append(f"rank {r} kept intervals cover {cov:.2f} of the window < {V['min_coverage']}")
        if s and (sum(s["prefill_s"].values()) < 0 or s["peer_wait_s"] < 0 or s["decode_s"] < 0):
            why.append(f"rank {r} has a negative prefill, peer-wait or decode time")
    if c["fixed_per_round"] + c["per_request"] <= 0 or c["per_new_token"] <= 0:
        why.append("one-request prefill round or per-new-token cost not positive")
    if min(c["decode_round"], c["decode_round"] + c["decode_per_running"] * f["running_max"]) <= 0:
        why.append(f"decode round not positive between 0 and {f['running_max']} running requests")
    return why


def interval_fit_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py interval-fit", description=interval_fit.__doc__.split("\n")[0])
    ap.add_argument("log", nargs="+")
    ap.add_argument("--window", required=True, metavar="NAME=START,END")
    ap.add_argument("--decode-log-interval", type=int, default=40)
    ap.add_argument("--no-lockstep", action="store_true")
    ap.add_argument("--trim-mad", type=float, default=4.0)
    ap.add_argument("--peer-tol-ms", type=float, default=50.0)
    ap.add_argument("--out-json")
    add_engine_args(ap, interval=False)
    a = ap.parse_args(argv)
    apply_record_time_zone(a, a.log)
    events = engine_events(a, a.log)
    name, s, e = closed_window(ap, a.window)
    f = interval_fit(events, s, e, a.decode_log_interval, a.peer_tol_ms / 1e3, a.trim_mad, not a.no_lockstep,
                     count_rule=a.engine)
    print(f"== {name} interval-fit (n={f.get('n')}, trimmed {f.get('dropped_by_trim')}, lockstep {f.get('lockstep')}, "
          f"valid {f['valid']}{'' if f['valid'] else ': ' + '; '.join(f['invalid_reasons'])})")
    if "error" in f:
        print(" ", f["error"]); return 1
    c = f["coef_s"]
    print(f" T = rounds x ({c['fixed_per_round']*1e3:.2f} ms + {c['per_request']*1e3:.2f} ms/request + "
          f"{c['per_new_token']*1e6:.2f} us/new token + {c['per_cached_token']*1e9:.3f} ns/cached token) + decode rounds x "
          f"({c['decode_round']*1e3:.2f} ms + {c['decode_per_running']*1e3:.3f} ms/running)  R2={f['r2']:.3f}")
    print(" residual ms: " + " ".join(f"{k}={v:.0f}" for k, v in f["residual_ms"].items())
          + f" (mean interval {f['mean_interval_s']:.2f} s, round-count conflicts {f['count_conflicts']})")
    for r, s_ in f["split"].items():
        pf = sum(s_["prefill_s"].values())
        print(f" rank{r}: {s_['intervals']} intervals {s_['time_s']:.1f}s; prefill {s_['prefill_rounds']} rounds {pf:.1f}s ("
              + ", ".join(f"{k} {v:.1f}s" for k, v in s_["prefill_s"].items())
              + f"); peer-wait {s_['peer_wait_rounds']} rounds {s_['peer_wait_s']:.1f}s; decode {s_['decode_rounds']} rounds {s_['decode_s']:.1f}s")
    if a.out_json:
        json.dump(f, open(a.out_json, "w"), indent=1)
    return 0


# dp-transitions: a rank's letter in a round's kind (no line in the round: DP_NO_LINE)
DP_ROUND_LETTER = {"Prefill": "P", "Mix": "M"}
DP_NO_LINE = "-"


def dp_transitions(events, start, end, tol_s=0.02, ranks=None):
    """Attention-DP round kinds from the Prefill/Mix lines in [start, end), and what follows an all-Prefill round.
    Rounds pair the ranks' lines (prefill_round_clusters, tol_s); a rank without a line in a round decoded or idled
    (a Decode line is written only every --decode-log-interval rounds, so decode-only rounds are not seen). A round's
    kind is one letter per rank in `ranks` order (default: every rank with a batch line in the window): P (every row
    extends), M (decode rows ride along), - (no line). An all-P round is the only kind in which every rank runs an
    extend-only batch (what a prefill path gated on all ranks extending needs). Returns {"ranks": [...],
    "rounds": n, "kinds": {kind: n}, "after_all_prefill": {next kind: n}}, the next round being the next one with a
    line (all-P included)."""
    ev = batch_lines(events, start, end)
    if ranks is None:
        ranks = sorted({e["dp_rank"] for e in ev})
    rounds = prefill_round_clusters([e for e in ev if e["kind"] in DP_ROUND_LETTER], tol_s)
    kinds = ["".join(DP_ROUND_LETTER[by[r]["kind"]] if r in by else DP_NO_LINE for r in ranks) for _, by, _ in rounds]
    every = DP_ROUND_LETTER["Prefill"] * len(ranks)
    after = collections.Counter(b for a, b in zip(kinds, kinds[1:]) if a == every)
    return {"ranks": list(ranks), "rounds": len(rounds), "kinds": dict(collections.Counter(kinds)),
            "after_all_prefill": dict(after)}


def dp_transitions_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py dp-transitions", description=dp_transitions.__doc__.split("\n")[0])
    ap.add_argument("log", nargs="+")
    ap.add_argument("--window", required=True, metavar="NAME=START,END")
    ap.add_argument("--tol-s", type=float, default=0.02, help="pairing tolerance of the ranks' lines in a round (s)")
    ap.add_argument("--ranks", type=int, help="ranks 0..N-1 (default: the ranks with a batch line in the window)")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    apply_record_time_zone(a, a.log)
    name, s, e = closed_window(ap, a.window)
    res = dp_transitions(engine_events(a, a.log), s, e, a.tol_s, None if a.ranks is None else tuple(range(a.ranks)))
    print(json.dumps({"window": name, **res}, sort_keys=True))
    return 0


# dp-rows: decode rows across the attention-DP ranks, per round from the batch lines or per time slice from an engine's
# Prometheus gauge (the one reader of either; kernel_components.py --skew-rows is the traced steps' form)
DP_ROWS_BINS = (0, 5, 10, 15, 20, 30)


def _q(xs, q):
    """The q-quantile (0..1) of xs at the nearest rank (index q x (n - 1) rounded), None when empty; dp-rows' and
    memory's percentiles."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))] if xs else None


def dp_rows_summary(samples, ranks, bins=DP_ROWS_BINS):
    """samples: [(group, {rank: rows}, {rank: context or None} or None)] in time order, `group` breaking runs (a
    window, a phase). Per sample the DP maximum, mean, max / mean, the padding to the maximum (max - rows, mean over
    the ranks: the filler a padded graph feeds each rank), the extra rows of the most loaded rank (max - mean) and the
    max - min; which rank holds the most rows (ties: the lowest rank) and whether the next sample keeps it; with
    contexts, the most-context rank's extra context (k tokens) and whether it is a most-rows rank. Returns the means,
    percentiles of the extra rows, samples by extra-row bins, persistence and per rank its mean rows and share of
    samples as (a tied) maximum."""
    S = [(g, r, c) for g, r, c in samples if len(r) == len(ranks)]
    out = dict(samples=len(S), ranks=list(ranks))
    if not S:
        return out
    n = len(ranks)
    mx = [max(r.values()) for _, r, _ in S]
    mn = [sum(r.values()) / n for _, r, _ in S]
    ex = [a - b for a, b in zip(mx, mn)]
    sp = [max(r.values()) - min(r.values()) for _, r, _ in S]
    top = [min(k for k in ranks if r[k] == m) for (_, r, _), m in zip(S, mx)]
    same = pairs = 0
    runs, run = [], 1
    for i in range(len(S) - 1):
        if S[i + 1][0] != S[i][0]:
            runs.append(run)
            run = 1
            continue
        pairs += 1
        if top[i + 1] == top[i]:
            same += 1
            run += 1
        else:
            runs.append(run)
            run = 1
    runs.append(run)
    out.update(rows_per_rank=sum(mn) / len(S), dp_max=sum(mx) / len(S),
               max_over_mean=sum(mx) / sum(mn) if sum(mn) else None,
               max_over_mean_sample_mean=(lambda v: sum(v) / len(v) if v else None)([a / b for a, b in zip(mx, mn) if b]),
               padding_per_rank=sum(ex) / len(S), padding_share=sum(ex) / sum(mx) if sum(mx) else None,
               extra_rows=dict(mean=sum(ex) / len(ex), p10=_q(ex, .1), p50=_q(ex, .5), p90=_q(ex, .9), p99=_q(ex, .99),
                               max=max(ex)),
               max_minus_min=dict(mean=sum(sp) / len(sp), p50=_q(sp, .5), p90=_q(sp, .9)),
               consecutive_pairs=pairs, same_top_rank_next=same / pairs if pairs else None,
               top_rank_run_mean=sum(runs) / len(runs))
    edges = list(bins) + [float("inf")]
    out["by_extra_rows"] = [dict(lo=lo, hi=None if hi == float("inf") else hi,
                                 share=sum(1 for x in ex if lo <= x < hi) / len(ex)) for lo, hi in zip(edges, edges[1:])]
    cx = [(c, r) for _, r, c in S if c and None not in c.values() and len(c) == n]
    if cx:
        cex = [max(c.values()) - sum(c.values()) / n for c, _ in cx]
        out["context"] = dict(samples=len(cx), k_tokens_per_rank=sum(sum(c.values()) / n for c, _ in cx) / len(cx),
                              extra_k_tokens=dict(mean=sum(cex) / len(cex), p50=_q(cex, .5), p90=_q(cex, .9)),
                              max_over_mean=sum(max(c.values()) for c, _ in cx) / sum(sum(c.values()) / n for c, _ in cx),
                              context_top_is_rows_top=sum(r[max(ranks, key=lambda k: c[k])] == max(r.values())
                                                          for c, r in cx) / len(cx))
    out["per_rank"] = {str(k): dict(rows_mean=sum(r[k] for _, r, _ in S) / len(S),
                                    top_share=sum(r[k] == m for (_, r, _), m in zip(S, mx)) / len(S)) for k in ranks}
    if cx:
        for k in ranks:
            out["per_rank"][str(k)].update(context_k_mean=sum(c[k] for c, _ in cx) / len(cx),
                                           context_top_share=sum(max(ranks, key=lambda j: c[j]) == k for c, _ in cx) / len(cx))
    return out


def dp_rows(events, start, end, tol_s=0.02, ranks=None, bin_s=None, caps=()):
    """Decode rows per attention-DP rank per round from TokenSpeed's batch lines in [start, end) (every round is seen
    only at --decode-log-interval 1): rounds pair the ranks' Prefill/Mix/Decode lines (prefill_round_clusters, tol_s);
    a round with a line from every rank of `ranks` (default: every rank with a batch line in the window) is
    decode-only when every line is a Decode line, else mix; its rows are line_decode_rows (#running-req on a Decode
    line, less #new-seq on a Prefill/Mix line) and, in a decode-only round, each rank's context #running-req x
    avg_seq_len (k tokens). dp_rows_summary per kind; per rank also its Decode lines' mean #running-req and
    #queue-req; with bin_s, each rank's rows averaged over its decode-only rounds in bin_s-second bins (the slow part of
    the spread, as a 1 s gauge sees it) and summarised the same way ("bins"); each cap in `caps` (a per-rank running
    limit, e.g. --max-num-seqs / DP size) clips the decode-only rounds' rows at it ("caps": the DP maximum, padding
    and extra rows of the clipped rounds, and the share of rows above the cap, which would wait instead: a static
    what-if on this timeline, not a prediction of the queueing it adds)."""
    ev = batch_lines(events, start, end)
    if ranks is None:
        ranks = sorted({e["dp_rank"] for e in ev})
    rounds = prefill_round_clusters(ev, tol_s)
    kinds = {"decode-only": [], "mix": []}
    incomplete = 0
    binned = collections.defaultdict(lambda: collections.defaultdict(list))
    for ts, by, _ in rounds:
        if any(r not in by for r in ranks):
            incomplete += 1
            continue
        dec = all(by[r]["kind"] == "Decode" for r in ranks)
        rows = {r: line_decode_rows(by[r]) for r in ranks}
        ctx = ({r: rows[r] * by[r]["avg_seq_len"] / 1e3 if by[r].get("avg_seq_len") is not None else None for r in ranks}
               if dec else None)
        kinds["decode-only" if dec else "mix"].append((0, rows, ctx))
        if bin_s and dec:
            for r in ranks:
                binned[int((ts - start) // bin_s)][r].append(rows[r])
    res = {"ranks": list(ranks), "rounds": len(rounds), "rounds_without_every_rank": incomplete,
           "kinds": {k: dp_rows_summary(v, ranks) for k, v in kinds.items()}}
    dl = [e for e in ev if e["kind"] == "Decode"]
    res["decode_lines"] = {str(r): dict(lines=sum(1 for e in dl if e["dp_rank"] == r),
                                        running_mean=(lambda v: sum(v) / len(v) if v else None)(
                                            [e.get("running") or 0 for e in dl if e["dp_rank"] == r]),
                                        queue_mean=(lambda v: sum(v) / len(v) if v else None)(
                                            [e.get("queue") or 0 for e in dl if e["dp_rank"] == r])) for r in ranks}
    if caps:
        dec = kinds["decode-only"]
        tot = sum(sum(r.values()) for _, r, _ in dec) or 1
        res["caps"] = {str(c): dict(dp_rows_summary([(g, {k: min(v, c) for k, v in r.items()}, None) for g, r, _ in dec],
                                                     ranks),
                                    rows_above_cap_share=sum(max(0, v - c) for _, r, _ in dec for v in r.values()) / tot)
                       for c in caps}
    if bin_s:
        res["bin_s"] = bin_s
        res["bins"] = dp_rows_summary([(0, {r: sum(v[r]) / len(v[r]) for r in ranks if v.get(r)}, None)
                                       for _, v in sorted(binned.items())], ranks)
    return res


def dp_rows_route_sim(records, ranks, policy, seed=0, step_s=1.0, window=None):
    """What a gateway policy would have done to the decode rows across the ranks with one AgentX point's sessions,
    holding its request timeline fixed (records: aiperf_request_records, every phase, so the warm-up's placements
    carry into the profile). A session (x_correlation_id) is placed on its first request and kept (session affinity):
    policy "hash" on a hash of the id and seed (uniform, as a consistent-hash ring owner; not the gateway's own ring),
    "min_load" on the rank with the fewest requests in flight (started, not ended) at that moment, "min_group" on the
    rank with the fewest sessions placed so far (ties: the lowest rank), "min_tokens" on the rank whose in-flight
    requests hold the fewest input tokens (isl), "p2c_tokens" on the one of two ranks drawn by seed with the fewer
    in-flight input tokens. Each request then counts as a decode row of its rank, and its isl as that row's context,
    from its first token (start + TTFT) to its end. Every step_s seconds of `window` (default: the profiling
    records' first start to that plus the span to their last end) each rank's rows are sampled: dp_rows_summary over
    the samples, beside the placements' requests and sessions per rank. A model: under another placement the timeline
    itself would change (queueing on a loaded rank, TTFT), which this does not follow."""
    import hashlib, heapq, random
    recs = sorted((r for r in records if r["start"] is not None and r["end"] is not None and r["cid"]),
                  key=lambda r: r["start"])
    n = len(ranks)
    place, keys, live, ends = {}, [0] * n, [0] * n, []
    reqs, toks = [0] * n, [0.0] * n
    rng = random.Random(seed)
    for r in recs:
        while ends and ends[0][0] <= r["start"]:
            _, k, w = heapq.heappop(ends)
            live[k] -= 1
            toks[k] -= w
        k = place.get(r["cid"])
        if k is None:
            if policy == "hash":
                k = int(hashlib.sha256(f"{seed}:{r['cid']}".encode()).hexdigest(), 16) % n
            elif policy == "min_load":
                k = min(range(n), key=lambda i: (live[i], i))
            elif policy == "min_group":
                k = min(range(n), key=lambda i: (keys[i], i))
            elif policy == "min_tokens":
                k = min(range(n), key=lambda i: (toks[i], i))
            elif policy == "p2c_tokens":
                k = min(rng.sample(range(n), 2), key=lambda i: (toks[i], i))
            else:
                raise ValueError(f"route-sim policy {policy!r}: hash, min_load, min_group, min_tokens or p2c_tokens")
            place[r["cid"]] = k
            keys[k] += 1
        w = float(r.get("isl") or 0)
        live[k] += 1
        toks[k] += w
        reqs[k] += 1
        heapq.heappush(ends, (r["end"], k, w))
        r["_rank"] = k
    prof = [r for r in recs if r["phase"] == "profiling"]
    if window is None:
        if not prof:
            raise ValueError("route-sim: no profiling records (give a window)")
        w0 = min(r["start"] for r in prof)
        window = (w0, max(r["end"] for r in prof))
    t0, t1 = window
    nb = int((t1 - t0) // step_s) + 1
    diff = [[0] * (nb + 1) for _ in range(n)]
    cdiff = [[0.0] * (nb + 1) for _ in range(n)]
    for r in recs:
        a = r["start"] + (r["ttft_s"] or 0.0)
        b = r["end"]
        if b <= t0 or a >= t1:
            continue
        i0 = max(0, int(-(-(a - t0) // step_s)))
        i1 = min(nb, int(-(-(b - t0) // step_s)))
        if i1 > i0:
            diff[r["_rank"]][i0] += 1
            diff[r["_rank"]][i1] -= 1
            w = float(r.get("isl") or 0) / 1e3
            cdiff[r["_rank"]][i0] += w
            cdiff[r["_rank"]][i1] -= w
    cur, ccur = [0] * n, [0.0] * n
    samples = []
    for i in range(nb):
        for k in range(n):
            cur[k] += diff[k][i]
            ccur[k] += cdiff[k][i]
        samples.append((0, {ranks[k]: cur[k] for k in range(n)}, {ranks[k]: ccur[k] for k in range(n)}))
    res = dp_rows_summary(samples, ranks)
    res.update(policy=policy, seed=seed, step_s=step_s, window=[t0, t1], sessions=len(place),
               placed={str(ranks[k]): dict(sessions=keys[k], requests=reqs[k]) for k in range(n)})
    return res


def dp_rows_metrics(path, metric, label, phase="profiling", endpoint=None):
    """Per time slice of an AIPerf server_metrics_export.json gauge (e.g. vllm:num_requests_running by `engine`,
    tokenspeed:num_requests_running by `dp_rank`), each rank's slice average: dp_rows_summary over the slices of
    `phase` ("profiling": the export's metrics; "warmup": its warmup_metrics), from one endpoint (`endpoint`, a
    substring, or the first whose series carry `label`)."""
    import json
    with open(path) as fh:
        d = json.load(fh)
    m = d.get("metrics" if phase == "profiling" else "warmup_metrics") or {}
    ser = [x for x in (m.get(metric) or {}).get("series", []) if label in (x.get("labels") or {})]
    eps = sorted({x.get("endpoint_url") for x in ser}, key=lambda u: (endpoint is not None and endpoint not in (u or ""), u or ""))
    if not eps:
        raise SystemExit(f"{path}: no {metric} series with label {label!r} in {phase}")
    ep = eps[0]
    by = collections.defaultdict(dict)
    ranks = []
    for x in ser:
        if x.get("endpoint_url") != ep:
            continue
        r = int(x["labels"][label])
        ranks.append(r)
        for t in x.get("timeslices", []):
            if t.get("avg") is not None:
                by[t["start_ns"]][r] = t["avg"]
    ranks = sorted(set(ranks))
    res = dp_rows_summary([(0, by[t], None) for t in sorted(by)], ranks)
    res.update(metric=metric, label=label, phase=phase, endpoint=ep,
               slice_s=(lambda ts: (ts[1] - ts[0]) / 1e9 if len(ts) > 1 else None)(sorted(by)))
    return res


def render_dp_rows(name, s):
    f = lambda v, nd=2: "-" if v is None else f"{v:,.{nd}f}"
    if not s.get("samples"):
        return [f"| {name} | 0 | - | - | - | - | - | - | - | - |"]
    e, m = s["extra_rows"], s["max_minus_min"]
    return [f"| {name} | {s['samples']} | {f(s['rows_per_rank'], 1)} | {f(s['dp_max'], 1)} | {f(s['max_over_mean'], 3)} "
            f"({f(s['max_over_mean_sample_mean'], 3)}) | {f(s['padding_per_rank'], 1)} ({f(s['padding_share'], 3)}) | "
            f"{f(e['p10'], 1)} / {f(e['p50'], 1)} / {f(e['p90'], 1)} / {f(e['p99'], 1)} / {f(e['max'], 1)} | "
            f"{f(m['mean'], 1)} / {f(m['p50'], 1)} | {f(s['same_top_rank_next'], 3)} | {f(s['top_rank_run_mean'], 2)} |"]


def dp_rows_markdown(res):
    head = ["| kind | samples | rows a rank | DP max | max / mean (sample mean) | padding a rank (share of max) | "
            "extra rows of the most loaded rank p10 / p50 / p90 / p99 / max | max - min mean / p50 | same most-loaded rank "
            "next sample | its run, samples |", "|---|---|---|---|---|---|---|---|---|---|"]
    out = list(head)
    if "kinds" in res:
        parts = list(res["kinds"].items())
    else:
        sl = "-" if res.get("slice_s") is None else f"{res['slice_s']:.2f}"
        parts = [(f"{res['metric']} ({res['phase']}, {sl} s slices)", res)]
    for k, s in parts:
        out += render_dp_rows(k, s)
    if res.get("bins"):
        out += render_dp_rows(f"decode-only, {res['bin_s']:g} s bins", res["bins"])
    for c, x in (res.get("caps") or {}).items():
        out += render_dp_rows(f"decode-only, rows capped at {c} a rank ({x['rows_above_cap_share']:.4f} of rows above)", x)
    for k, s in parts:
        if s.get("context"):
            c = s["context"]
            out += ["", f"{k}: context (rows x avg_seq_len) {c['k_tokens_per_rank']:,.1f} k tokens a rank, max / mean "
                    f"{c['max_over_mean']:.3f}, extra of the most-context rank mean / p50 / p90 {c['extra_k_tokens']['mean']:,.1f} / "
                    f"{c['extra_k_tokens']['p50']:,.1f} / {c['extra_k_tokens']['p90']:,.1f} k; the most-context rank is a "
                    f"most-rows rank in {c['context_top_is_rows_top']:.3f} of {c['samples']} rounds"]
        if s.get("by_extra_rows"):
            out += ["", f"{k}: share of samples by the most loaded rank's extra rows: " + ", ".join(
                f"[{b['lo']}, {'inf' if b['hi'] is None else b['hi']}) {b['share']:.3f}" for b in s["by_extra_rows"])]
    rows = list(parts)
    if rows and rows[0][1].get("per_rank"):
        out += ["", "| rank | " + " | ".join(f"{k}: rows mean, most-rows share" for k, _ in rows) +
                (" | Decode lines: #running-req mean, #queue-req mean |" if res.get("decode_lines") else " |"),
                "|---|" + "---|" * (len(rows) + (1 if res.get("decode_lines") else 0))]
        for r in rows[0][1]["per_rank"]:
            cells = [f"{s['per_rank'][r]['rows_mean']:.1f}, {s['per_rank'][r]['top_share']:.3f}"
                     + (f"; context {s['per_rank'][r]['context_k_mean']:,.0f} k, most-context share "
                        f"{s['per_rank'][r]['context_top_share']:.3f}" if "context_k_mean" in s["per_rank"][r] else "")
                     if s.get("per_rank") else "-" for _, s in rows]
            if res.get("decode_lines"):
                dl = res["decode_lines"][r]
                cells.append(f"{dl['running_mean']:.1f}, {dl['queue_mean']:.2f}" if dl["lines"] else "-")
            out.append(f"| {r} | " + " | ".join(cells) + " |")
    return out


def dp_rows_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py dp-rows", description="decode rows across the attention-DP ranks: "
                                 "per round from TokenSpeed's batch lines (dp_rows) or per time slice from an AIPerf "
                                 "server-metrics export's running-requests gauge (dp_rows_metrics)")
    ap.add_argument("log", nargs="*")
    ap.add_argument("--window", metavar="NAME=START,END", help="the log's window (needed with a log)")
    ap.add_argument("--tol-s", type=float, default=0.02, help="pairing tolerance of the ranks' lines in a round (s)")
    ap.add_argument("--ranks", type=int, help="ranks 0..N-1 (default: the ranks with a batch line in the window)")
    ap.add_argument("--bin-s", type=float, help="also each rank's rows averaged over BIN_S-second bins of decode-only rounds")
    ap.add_argument("--caps", default="", help="comma-separated per-rank running caps: the decode-only rounds' rows clipped at each")
    ap.add_argument("--server-metrics", metavar="EXPORT", help="instead of a log: AIPerf's server_metrics_export.json")
    ap.add_argument("--metric", help="the gauge (default ENGINE:num_requests_running)")
    ap.add_argument("--phase", default="profiling", choices=("profiling", "warmup"))
    ap.add_argument("--endpoint", help="the scraped endpoint (a substring; default the first carrying the rank label)")
    ap.add_argument("--route-sim", metavar="PROFILE_EXPORT",
                    help="instead of a log: AIPerf's profile_export.jsonl, the decode rows a session-affine policy would "
                         "give (dp_rows_route_sim; --policy, --seeds, --step-s; --ranks N required: the ranks 0..N-1)")
    ap.add_argument("--policy", default="hash", choices=("hash", "min_load", "min_group", "min_tokens", "p2c_tokens"))
    ap.add_argument("--seeds", type=int, default=1,
                    help="--route-sim --policy hash or p2c_tokens: seeds 0..SEEDS-1, each summarised")
    ap.add_argument("--step-s", type=float, default=1.0, help="--route-sim: sample interval (s)")
    ap.add_argument("--json", action="store_true")
    add_engine_args(ap, vllm=True)
    a = ap.parse_args(argv)
    if a.route_sim:
        if not a.ranks:
            ap.error("--route-sim needs --ranks N (the attention-DP ranks to place sessions on)")
        recs = aiperf_request_records(a.route_sim)
        rk = list(range(a.ranks))
        sims = [dp_rows_route_sim([dict(r) for r in recs], rk, a.policy, sd, a.step_s)
                for sd in range(a.seeds if a.policy in ("hash", "p2c_tokens") else 1)]
        if a.json:
            print(json.dumps(sims, indent=1, sort_keys=True))
        else:
            out = []
            for i, x in enumerate(sims):
                x = dict(x, metric=f"route-sim {x['policy']} seed {x['seed']}", phase="profiling", slice_s=x["step_s"])
                md = dp_rows_markdown(x)
                out += [md[0] + " context max / mean, most-context rank's extra k tokens |", md[1] + "---|"] if i == 0 else []
                c = x.get("context") or {}
                out += [md[2] + (f" {c['max_over_mean']:.3f}, {c['extra_k_tokens']['mean']:,.1f} |" if c else " - |")]
            print("\n".join(out))
        return 0
    if a.server_metrics:
        eng = a.engine or "tokenspeed"
        if eng not in ("vllm", "tokenspeed"):
            ap.error("--server-metrics reads vllm or tokenspeed gauges")
        res = dp_rows_metrics(a.server_metrics, a.metric or f"{eng}:num_requests_running",
                              "engine" if eng == "vllm" else "dp_rank", a.phase, a.endpoint)
    else:
        if not a.log or not a.window:
            ap.error("a log needs --window NAME=START,END (or give --server-metrics)")
        if a.engine == "vllm":
            ap.error("a vLLM log has no per-round batch line per rank: give --server-metrics with --engine vllm")
        apply_record_time_zone(a, a.log)
        name, st, en = closed_window(ap, a.window)
        res = dict(window=name, **dp_rows(engine_events(a, a.log), st, en, a.tol_s,
                                          None if a.ranks is None else tuple(range(a.ranks)), a.bin_s,
                                          tuple(int(x) for x in a.caps.split(",") if x)))
    print(json.dumps(res, indent=1, sort_keys=True) if a.json else "\n".join(dp_rows_markdown(res)))
    return 0


# pressure: the Decode lines' KV pages (held by running requests / held only by the prefix cache / the pool), read
# from the line (not a FIELD_RES number), and two kinds of line parse_line does not return (other modes never see them)
PAGES_RE = re.compile(r"#pages\(active/cached/total\): (\d+)/(\d+)/(\d+)")
RETRACT_RE = re.compile(r"\[Scheduler\] (retract: suspended request|forced retraction of request \S+ refused)")
REQ_FINISHED_RE = re.compile(r"\bevent=ts_request_finished\b")


def decode_pages(e):
    """(active, cached, total) pages of a Decode event's `#pages(active/cached/total)`; None without that field or with an empty pool."""
    m = PAGES_RE.search(e["line"])
    return tuple(int(x) for x in m.groups()) if m and int(m.group(3)) else None


def pressure_events(lines):
    """Events of the lines parse_line leaves out, for pressure(): "Retract" / "RetractRefused" from the scheduler's
    `[Scheduler] retract: suspended request ...` / `forced retraction of request RID refused ...` lines
    (tokenspeed-scheduler csrc/scheduler/operations/forward.cpp, spdlog: local time, no DP rank), and
    "RequestFinished" from ts-control's `event=ts_request_finished` lines (prompt_tokens, completion_tokens and
    cached_tokens of the request; no DP rank)."""
    out = []
    for raw in lines:
        line = ANSI.sub("", raw.rstrip("\n"))
        rm = RETRACT_RE.search(line)
        if rm:
            out.append({"ts": parse_ts(line)[0], "line": line,
                        "kind": "Retract" if rm.group(1).startswith("retract") else "RetractRefused"})
        elif REQ_FINISHED_RE.search(line):
            ev = {"ts": parse_ts(line)[0], "line": line, "kind": "RequestFinished"}
            for k, r in REQ_FIELD_RES.items():
                m = r.search(line)
                ev[k] = int(m.group(1)) if m else None
            out.append(ev)
    return out


# request_lines: ts-control's per-request lines (tokenspeed-engine/crates/ts-control/src/output.rs, tracing fields
# key=value after the message; quoted strings for rid and finish_reason). Neither names a DP rank at 7a4ac505 or
# 8ff75853; a line that does (dp_rank=N, dp-rank=N or attn_dp_rank=N) gives it.
REQ_EVENT_RE = re.compile(r"\bevent=(ts_request_accepted|ts_request_finished)\b")
REQ_RID_RE = re.compile(r'(?<![\w.])rid="([^"]*)"')
REQ_RANK_RE = re.compile(r"(?<![\w.])(?:attn_dp_rank|dp_rank|dp-rank)=(\d+)")
REQ_REASON_RE = re.compile(r'(?<![\w.])finish_reason="?([^"\s]+)"?')
REQ_INT_KEYS = ("input_tokens", "max_new_tokens", "prompt_tokens", "completion_tokens", "cached_tokens")
REQ_INT_RES = {k: re.compile(r"(?<![\w.'\"])" + k + r"=(\d+)") for k in REQ_INT_KEYS}
REQ_FIELD_RES = {k: REQ_INT_RES[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}  # pressure_events'


def request_lines(lines):
    """One event per `event=ts_request_accepted` / `event=ts_request_finished` line: {"ts", "kind" ("accepted" |
    "finished"), "rid", "dp_rank" (None when the line names none), "finish_reason" (finished lines) and the integer
    fields of REQ_INT_KEYS the line has (accepted: input_tokens, max_new_tokens; finished: prompt_tokens,
    completion_tokens, cached_tokens)}. A line without a rid is skipped."""
    out = []
    for raw in lines:
        if "event=ts_request_" not in raw:
            continue
        line = ANSI.sub("", raw.rstrip("\n"))
        m = REQ_EVENT_RE.search(line)
        rid = REQ_RID_RE.search(line)
        if not m or not rid:
            continue
        rank = REQ_RANK_RE.search(line)
        ev = {"ts": parse_ts(line)[0], "kind": m.group(1)[len("ts_request_"):], "rid": rid.group(1),
              "dp_rank": int(rank.group(1)) if rank else None}
        if ev["kind"] == "finished":
            reason = REQ_REASON_RE.search(line)
            ev["finish_reason"] = reason.group(1) if reason else None
        for k, r in REQ_INT_RES.items():
            v = r.search(line)
            if v:
                ev[k] = int(v.group(1))
        out.append(ev)
    return out


def _summ_ms(xs):
    return {"n": len(xs), "p10_ms": None if not xs else 1e3 * percentile(xs, .1),
            "median_ms": None if not xs else 1e3 * percentile(xs, .5),
            "p90_ms": None if not xs else 1e3 * percentile(xs, .9)}


def _utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def finished_token_sums(events, windows, kind):
    """{window name: {"requests_finished", "prompt_tokens", "cached_tokens", "new_tokens" (prompt - cached), "cached_share"
    (cached / prompt, None without prompt tokens)}} over the events of `kind` in each window (in_windows) that carry
    prompt_tokens / cached_tokens: pressure_events' "RequestFinished" (pressure) or request_lines' "finished"
    (prefix_share); a missing field counts 0."""
    out = {name: dict.fromkeys(("requests_finished", "prompt_tokens", "cached_tokens"), 0) for name, _, _ in windows}
    for name, e in in_windows(events, windows, (kind,)):
        a = out[name]
        a["requests_finished"] += 1
        a["prompt_tokens"] += e.get("prompt_tokens") or 0
        a["cached_tokens"] += e.get("cached_tokens") or 0
    for a in out.values():
        a["new_tokens"] = a["prompt_tokens"] - a["cached_tokens"]
        a["cached_share"] = a["cached_tokens"] / a["prompt_tokens"] if a["prompt_tokens"] else None
    return out


def pressure(events, windows, extra=(), budget=None, pool_tokens=None, other_pool_tokens=None):
    """{window name: {"ranks": {dp_rank: stats}, "all": stats}} for `pressure` (module docstring). `events` are
    parse_lines output, `extra` pressure_events output; both are windowed by in_windows. Decode lines are written
    every --decode-log-interval rounds, so with an interval above 1 the Decode-line peaks are lower bounds."""
    out = {name: {"ranks": {}, "all": {}} for name, _, _ in windows}
    seq = {name: {} for name, _, _ in windows}
    for name, e in in_windows(events, windows, ("Prefill", "Mix", "Decode")):
        seq[name].setdefault(e["dp_rank"], []).append(e)
    for name, ranks in seq.items():
        for rank, ev in sorted(ranks.items()):
            ev = sorted(ev, key=lambda e: e["ts"])
            dec = [e for e in ev if e["kind"] == "Decode"]
            mix = [e for e in ev if e["kind"] == "Mix"]
            run = [e["running"] for e in dec if "running" in e]
            que = [e["queue"] for e in ev if "queue" in e]
            rows = [e.get("running", 0) - e.get("new_seq", 0) for e in mix]
            r = {"lines": {k: sum(e["kind"] == k for e in ev) for k in ("Prefill", "Mix", "Decode")},
                 "running": {"median": percentile(run, .5), "max": max(run, default=None)},
                 "rows_max": max((e.get("running", 0) for e in ev), default=None),
                 "queue": {"median": percentile(que, .5), "max": max(que, default=None),
                           "share_gt0": sum(q > 0 for q in que) / len(que) if que else None},
                 "mix_decode_rows": {"median": percentile(rows, .5), "max": max(rows, default=None)}}
            kv = {"pages_total": None, "decode_lines_with_pages": 0, "active_max": None, "active_max_utc": None,
                  "held_max": None, "held_max_utc": None}
            act, held = [], []
            for e in dec:
                pages = decode_pages(e)
                if pages is None:
                    continue
                a, c, t = pages
                kv["pages_total"] = t; kv["decode_lines_with_pages"] += 1; act.append(a / t)
                held.append(((a + c) / t, e["ts"]))
                if kv["active_max"] is None or a > kv["active_max"]:
                    kv["active_max"], kv["active_max_utc"] = a, _utc(e["ts"])
                if kv["held_max"] is None or a + c > kv["held_max"]:
                    kv["held_max"], kv["held_max_utc"] = a + c, _utc(e["ts"])
            t = kv["pages_total"]
            kv["active_share_max"] = kv["active_max"] / t if t else None
            kv["active_share_median"] = percentile(act, .5)
            kv["held_share_max"] = kv["held_max"] / t if t else None
            kv["active_share_p99"] = percentile(act, .99)
            kv["held_share_median"] = percentile([h for h, _ in held], .5)
            kv["held_share_p99"] = percentile([h for h, _ in held], .99)
            if pool_tokens:
                tok = {"pool": pool_tokens}
                for k in ("active_share_max", "active_share_p99", "held_share_max", "held_share_p99"):
                    tok[k.replace("_share", "")] = None if kv[k] is None else round(kv[k] * pool_tokens)
                if other_pool_tokens:
                    lim = other_pool_tokens / pool_tokens  # the other pool as a share of this one
                    over = [(h, when) for h, when in held if h > lim]
                    tok["other_pool"] = other_pool_tokens
                    for k in ("active_max", "active_p99", "held_max", "held_p99"):
                        tok[k[:-4] + "_over_other" + k[-4:]] = (
                            None if tok[k] is None else max(0, tok[k] - other_pool_tokens))
                    tok["held_over_other_lines_share"] = len(over) / len(held) if held else None
                    tok["held_over_other_first_utc"] = _utc(min(w for _, w in over)) if over else None
                kv["tokens"] = tok
            r["kv"] = kv
            tu = [(e["token_usage"], e["ts"]) for e in ev if isinstance(e.get("token_usage"), (int, float))]
            if tu:  # SGLang lines (--engine sglang) carry the KV pool's use as "full token usage" instead of pages
                top = max(tu, key=lambda x: x[0])
                r["kv_token_usage"] = {"lines": len(tu), "max": top[0], "max_utc": _utc(top[1]),
                                       "median": percentile([x for x, _ in tu], .5)}
            ext = [e.get("new_token", 0) for e in ev if e["kind"] in ("Prefill", "Mix")]
            b = budget if budget is not None else max(ext, default=None)
            full = {"Prefill": [], "Mix": []}
            if b:
                for x, y in zip(ev, ev[1:]):
                    if (x["kind"] in ("Prefill", "Mix") and y["kind"] in ("Prefill", "Mix")
                            and x.get("new_token", 0) >= b and y.get("new_token", 0) >= b):
                        full[x["kind"]].append(y["ts"] - x["ts"])
            r["full_budget"] = {"budget": b, "prefill": _summ_ms(full["Prefill"]), "mix": _summ_ms(full["Mix"])}
            out[name]["ranks"][rank] = r
    for name, fin in finished_token_sums(extra, windows, "RequestFinished").items():
        out[name]["all"] = {"retract": 0, "retract_refused": 0, **fin}
    for name, e in in_windows(extra, windows, ("Retract", "RetractRefused")):
        out[name]["all"]["retract" if e["kind"] == "Retract" else "retract_refused"] += 1
    return out


def pressure_running_notes(res, events, windows, interval):
    """One note per window and rank whose request slots ("running", read from Decode lines) do not describe the
    steady state: a prefill-bound rank, whose Decode lines x interval (the decode-only rounds they stand for) are
    fewer than its Prefill + Mix lines (its Decode lines, and so "running", come from the ramp and drain, not the
    steady state). The note gives the Prefill/Mix lines' #running-req median/max (every round logs its resident
    requests) beside the Decode lines'."""
    pm = {}
    for name, e in in_windows(events, windows, ("Prefill", "Mix")):
        if "running" in e:
            pm.setdefault((name, e["dp_rank"]), []).append(e["running"])
    notes = []
    for name, w in res.items():
        for rank, r in w["ranks"].items():
            L = r["lines"]
            if L["Decode"] * interval >= L["Prefill"] + L["Mix"]:
                continue
            run = pm.get((name, rank), [])
            fm = lambda x: "-" if x is None else f"{x:g}"  # noqa: E731
            notes.append(f"batch_log.py pressure: note: window {name} rank {rank} is prefill-bound ({L['Decode']} Decode "
                         f"lines x interval {interval} < {L['Prefill'] + L['Mix']} Prefill/Mix lines): its running "
                         f"med/max {fm(r['running']['median'])}/{fm(r['running']['max'])} is read from Decode lines "
                         f"(ramp and drain); the Prefill/Mix lines' #running-req med/max is "
                         f"{fm(percentile(run, .5))}/{fm(max(run, default=None))} ({len(run)} lines)")
    return notes


def render_pressure(res):
    f = lambda x, p=".3f": "-" if x is None else (f"{x:{p}}" if isinstance(x, float) else str(x))  # noqa: E731
    g = lambda s: f"{f(s['p10_ms'], '.1f')}/{f(s['median_ms'], '.1f')}/{f(s['p90_ms'], '.1f')} ({s['n']})"  # noqa: E731
    out = ["| window | rank | Prefill/Mix/Decode lines | running med/max | rows max | queue med/max (share>0) | "
           "Mix decode rows med/max | KV active peak pages (share) | KV active+cached peak pages (share) | pool pages | "
           "budget | full-budget Prefill ms p10/med/p90 (n) | full-budget Mix ms p10/med/p90 (n) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, w in res.items():
        for rank, r in w["ranks"].items():
            L, kv, q = r["lines"], r["kv"], r["queue"]
            out.append(f"| {name} | {rank} | {L['Prefill']}/{L['Mix']}/{L['Decode']} | {f(r['running']['median'], 'g')}/"
                       f"{f(r['running']['max'])} | {f(r['rows_max'])} | {f(q['median'], 'g')}/{f(q['max'])} ({f(q['share_gt0'])}) | "
                       f"{f(r['mix_decode_rows']['median'], 'g')}/{f(r['mix_decode_rows']['max'])} | "
                       f"{f(kv['active_max'])} ({f(kv['active_share_max'], '.4f')}) | {f(kv['held_max'])} "
                       f"({f(kv['held_share_max'], '.4f')}) | {f(kv['pages_total'])} | {f(r['full_budget']['budget'])} | "
                       f"{g(r['full_budget']['prefill'])} | {g(r['full_budget']['mix'])} |")
    rows = [(name, rank, r["kv"]["tokens"]) for name, w in res.items() for rank, r in w["ranks"].items()
            if "tokens" in r["kv"]]
    if rows:
        out += ["", "| window | rank | pool tokens | active tokens peak / p99 | held tokens peak / p99 | other pool tokens | "
                "held over other peak / p99 | active over other peak | Decode lines held over other | first over other |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for name, rank, k in rows:
            out.append(f"| {name} | {rank} | {k['pool']} | {f(k['active_max'])} / {f(k['active_p99'])} | "
                       f"{f(k['held_max'])} / {f(k['held_p99'])} | {f(k.get('other_pool'))} | "
                       f"{f(k.get('held_over_other_max'))} / {f(k.get('held_over_other_p99'))} | "
                       f"{f(k.get('active_over_other_max'))} | {f(k.get('held_over_other_lines_share'), '.4f')} | "
                       f"{f(k.get('held_over_other_first_utc'))} |")
    for name, w in res.items():
        a = w["all"]
        out.append(f"{name} all: retract={a['retract']} retract_refused={a['retract_refused']} "
                   f"requests_finished={a['requests_finished']} prompt_tokens={a['prompt_tokens']} "
                   f"cached_tokens={a['cached_tokens']} new_tokens={a['new_tokens']} cached_share={f(a['cached_share'], '.4f')}")
    return "\n".join(out)


def pressure_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py pressure",
                                 description="line counts by kind, request slots, queue, decode rows per Mix line, KV pages, "
                                             "full-budget round times per attention-DP rank, and retractions and "
                                             "request-level prefix-cache tokens per time window")
    ap.add_argument("log")
    ap.add_argument("--window", action="append", required=True, metavar="NAME=START[,END]")
    ap.add_argument("--budget", type=int, help="round token budget for the full-budget round times (default: the "
                                               "rank's largest #new-token in the window)")
    ap.add_argument("--pool-tokens", type=int, help="the KV pool's token capacity a rank (server-capacity.json's "
                                                    "token_capacity_per_rank): the KV peaks and 99th percentiles as tokens")
    ap.add_argument("--other-pool-tokens", type=int,
                    help="with --pool-tokens: another pool's token capacity for the same content (e.g. a cache format "
                         "whose rows cost more bytes a token); how far the held and active tokens exceed it")
    ap.add_argument("--json", action="store_true", help="print the result as JSON instead of a table")
    add_engine_args(ap, vllm=True)
    a = ap.parse_args(argv)
    if a.other_pool_tokens is not None and a.pool_tokens is None:
        ap.error("--other-pool-tokens needs --pool-tokens")
    if any(x is not None and x <= 0 for x in (a.pool_tokens, a.other_pool_tokens)):
        ap.error("--pool-tokens and --other-pool-tokens must be positive")
    if a.engine == "vllm" and a.pool_tokens is not None:
        ap.error("--pool-tokens reads TokenSpeed's #pages(active/cached/total); not with --engine vllm")
    apply_record_time_zone(a, a.log)
    windows = [parse_window(w) for w in a.window]
    with open(a.log, errors="replace") as fh:
        lines = fh.readlines()
    if a.engine == "vllm":
        res = vllm_pressure(lines, windows, a.log_utc_offset, a.log_year)
        print(json.dumps(res, indent=1) if a.json else render_vllm_pressure(res))
        return 0
    events = parse_lines(lines, a.engine, a.log_utc_offset, a.decode_log_interval)
    res = pressure(events, windows, pressure_events(lines), a.budget, a.pool_tokens, a.other_pool_tokens)
    for note in pressure_running_notes(res, events, windows, a.decode_log_interval):
        print(note, file=sys.stderr)
    if a.json:
        print(json.dumps({n: {"ranks": {str(k): v for k, v in w["ranks"].items()}, "all": w["all"]}
                          for n, w in res.items()}, indent=1))
    else:
        print(render_pressure(res))
    return 0


def vllm_pressure(lines, windows, utc_offset=None, year=None):
    """pressure --engine vllm: vLLM logs no per-round line, only periodic stats lines (every VLLM_LOG_STATS_INTERVAL s,
    default 10; per engine core, or the Rust frontend's sum over engines as "all"). Per window (NAME, START, END epoch;
    a missing START or END is open): engine_logs.vllm_log_summary of those lines: running and waiting requests and GPU
    KV cache use (median, max), mean prompt and generation throughput and prefix-cache hit rates, and the SpecDecoding
    lines' accepted / drafted tokens. ``year`` completes the MM-DD stamps (default the first window's year in UTC)."""
    import engine_logs
    starts = [s for _, s, _ in windows if s is not None]
    if year is None:
        year = dt.datetime.fromtimestamp(starts[0], dt.timezone.utc).year if starts else dt.datetime.now().year
    events = engine_logs.parse_vllm_lines(lines, year, engine_logs.utc_offset_s(utc_offset))
    if not events:
        raise SystemExit("--engine vllm: the log holds no vLLM stats or SpecDecoding line (is it a vLLM server's log?)")
    return {name: engine_logs.vllm_log_summary(events, (-math.inf if start is None else start,
                                                         math.inf if end is None else end))
            for name, start, end in windows}


def render_vllm_pressure(res):
    """vllm_pressure as a markdown table, one row per window and engine ("all": the frontend's sum over engines)."""
    f = lambda x, d=0: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    out = ["| window | engine | stats lines | running med/max | waiting med/max | GPU KV cache used % med/max | "
           "prefix-cache hit % mean | prompt tok/s mean | generation tok/s mean |", "|" + "---|" * 9]
    for name, per in res.items():
        for eng, s in sorted(per.items()):
            out.append(f"| {name} | {eng} | {s['stats_lines']} | {f(s['running']['median'])}/{f(s['running']['max'])} | "
                       f"{f(s['waiting']['median'])}/{f(s['waiting']['max'])} | {f(s['kv_used_pct']['median'], 1)}/"
                       f"{f(s['kv_used_pct']['max'], 1)} | {f(s['prefix_hit_pct_mean'], 1)} | {f(s['prompt_tput_mean'])} | "
                       f"{f(s['gen_tput_mean'])} |")
    return "\n".join(out)


def grid_lines(out, events, dp_rank, index_rows, tol_s=3.0):
    """Adds grid_* fields to trace_steps rows: per step listed in index_rows (analyze_trace.py detail/index.csv) with
    a grid_match G, the rank's Prefill/Mix line with new_token == G nearest to the step's start within tol_s."""
    def utc(text):
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
    ext = [e for e in events if e.get("kind") in ("Prefill", "Mix") and e.get("ts") is not None
           and e.get("dp_rank", 0) == dp_rank]
    grid = {str(r["step"]): r.get("grid_match", "") for r in index_rows}
    for o in out:
        g = grid.get(str(o["step"]), "")
        o.update(grid_new_token="", grid_new_seq="", grid_cached_token="", grid_running="", grid_line_utc="")
        if g in ("", None):
            continue
        t = utc(o["start_utc"])
        cands = [e for e in ext if e.get("new_token") == int(g) and abs(e["ts"] - t) <= tol_s]
        if cands:
            e = min(cands, key=lambda e: abs(e["ts"] - t))
            o.update(grid_new_token=e.get("new_token", ""), grid_new_seq=e.get("new_seq", ""),
                     grid_cached_token=e.get("cached_token", ""), grid_running=e.get("running", ""),
                     grid_line_utc=_utc(e["ts"]))
    return out


def trace_steps(steps, events, dp_rank, rank=None, lead_s=0.005):
    """The batch lines of DP rank dp_rank behind each analyze_trace.py step (rows of steps.csv with start_utc; rank
    selects one trace rank's rows): a line belongs to the step whose window [start - lead_s, next start - lead_s)
    holds its time. Returns one dict per step (trace_steps' fields in the usage)."""
    rows = [r for r in steps if rank is None or r["rank"] == rank]
    def utc(text):
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
    starts = [utc(r["start_utc"]) for r in rows]
    lines = sorted((e for e in events if e.get("kind") in ("Prefill", "Mix", "Decode") and e.get("ts") is not None
                    and e.get("dp_rank", 0) == dp_rank), key=lambda e: e["ts"])
    out, j = [], 0
    for i, r in enumerate(rows):
        lo = starts[i] - lead_s
        hi = (starts[i + 1] - lead_s) if i + 1 < len(rows) else lo + float(r["wall_us"]) / 1e6
        while j < len(lines) and lines[j]["ts"] < lo:
            j += 1
        mine = []
        while j < len(lines) and lines[j]["ts"] < hi:
            mine.append(lines[j])
            j += 1
        ext = [e for e in mine if e["kind"] in ("Prefill", "Mix")]
        def total(k):
            return sum(e.get(k, 0) or 0 for e in ext) if ext else ""
        first = mine[0] if mine else None
        out.append(dict(rank=r["rank"], step=r["step"], start_utc=r["start_utc"], wall_us=r["wall_us"],
                        n_kernels=r["n_kernels"], kinds="+".join(e["kind"] for e in mine) or "-", lines=len(mine),
                        running=first.get("running", "") if first else "", new_seq=total("new_seq"),
                        new_token=total("new_token"), cached_token=total("cached_token"),
                        avg_seq_len=next((e.get("avg_seq_len") for e in mine if e.get("avg_seq_len") is not None), ""),
                        line_utc=_utc(first["ts"]) if first else "",
                        lag_ms=f"{(first['ts'] - starts[i]) * 1e3:.2f}" if first else "",
                        line_offsets_ms=";".join(f"{e['kind']}@{(e['ts'] - starts[i]) * 1e3:.1f}" for e in mine)))
    return out


TRACE_STEP_FIELDS = ["rank", "step", "start_utc", "wall_us", "n_kernels", "kinds", "lines", "running", "new_seq",
                     "new_token", "cached_token", "avg_seq_len", "line_utc", "lag_ms", "line_offsets_ms"]
GRID_FIELDS = ["grid_new_token", "grid_new_seq", "grid_cached_token", "grid_running", "grid_line_utc"]


def trace_steps_main(argv):
    import argparse, csv
    ap = argparse.ArgumentParser(prog="batch_log.py trace-steps",
                                 description="the batch lines of one attention-DP rank behind each step of a kernel "
                                             "trace (analyze_trace.py steps.csv with --clock-offset)")
    ap.add_argument("steps_csv")
    ap.add_argument("log")
    ap.add_argument("--dp-rank", type=int, required=True, help="the DP rank whose lines the traced rank wrote")
    ap.add_argument("--rank", help="the steps.csv rank label to read (default: every row)")
    ap.add_argument("--lead-ms", type=float, default=5.0, help="a line up to this long before a step's first kernel "
                                                              "still belongs to it (default 5)")
    ap.add_argument("--out", help="CSV to write (default stdout)")
    ap.add_argument("--grid-index", help="analyze_trace.py detail/index.csv with grid_match (new tokens per step)")
    ap.add_argument("--grid-tol-s", type=float, default=3.0, help="--grid-index: largest |line - step start| (s)")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    apply_record_time_zone(a, a.log)
    steps = list(csv.DictReader(open(a.steps_csv)))
    if steps and "start_utc" not in steps[0]:
        raise SystemExit(f"{a.steps_csv}: no start_utc column (run analyze_trace.py with --clock-offset)")
    events = engine_events(a, [a.log])
    res = trace_steps(steps, events, a.dp_rank, a.rank, a.lead_ms / 1e3)
    if a.grid_index:
        res = grid_lines(res, events, a.dp_rank, list(csv.DictReader(open(a.grid_index))), a.grid_tol_s)
    fh = open(a.out, "w", newline="") if a.out else sys.stdout
    w = csv.DictWriter(fh, fieldnames=TRACE_STEP_FIELDS + (GRID_FIELDS if a.grid_index else []))
    w.writeheader()
    w.writerows(res)
    return 0


# The prefill-delay gate (TokenSpeed docs/design/prefill-delay.md, tokenspeed-engine/crates/ts-control/src/event_loop.rs
# PrefillDelay::attempt_points / EventLoop::prefill_allowed, tokenspeed-scheduler/csrc/scheduler/scheduler.cpp
# Scheduler::ProbePrefillGate): the counter is the rounds since the last round in which any rank extended; round c is an
# ANY point when c != 0 and c % any == 0 (it opens when any rank wants prefill) and an ALL point when c % attempt == 0,
# except with --prefill-single-round the round right after an extend (c == 0) while any rank would decode (it opens
# when every rank that would decode wants prefill; PrefillDelay::attempt_points); a round that is both reads the ANY
# rule (EventLoop::prefill_allowed); every other round plans decode only, whatever the ranks want. A rank wants
# prefill when it holds a resident prompt chunk, or a waiting prompt (#queue-req counts Submitted, Prefetching,
# PeerLooking, Retracted and Restoring requests) while its KV pool is at most 0.9 full (kPrefillWatermark). The vote of
# round t reads the probes every rank published in round t-1's batch all-gather, so the log line of round t-1 (its
# #queue-req, written as the round planned) stands for the probe.
GATE_CAUSES = (
    ("no-prefill-work", "no rank had prefill work (every queue empty, no resident chunk): decode-only with or "
                        "without the gate"),
    ("all-blocked-empty-queue", "an ALL point (no ANY point) where some rank had prefill work but a decoding rank had "
                                "none (empty queue, no resident chunk): the ALL condition fails, prefill waits for the "
                                "next point"),
    ("interval-wait", "some rank had prefill work, but the round was neither an ANY point nor an (effective) ALL "
                      "point: the gate's interval between points holds it"),
    ("kv-watermark", "no rank had prefill work but waiting prompts above the 0.9 KV watermark, or at an ALL point a "
                     "decoding rank's only work was such prompts"),
    ("batch-full", "a rank with work was at its batch-size cap (--max-num-seqs / DP)"),
    ("opened-no-extend", "an attempt point the vote passes (from the previous round's lines), yet no rank extended "
                         "(stale probe, a prompt still prefetching, an admission refusal)"),
)


def gate_rounds(events, start, end, attempt=10, any_interval=16, verify_rows=None, budget=None, max_batch=None,
                watermark=0.9, parts=3, peer_tol_s=0.02, lag=ROUND_LAG, stall_ms=1000.0, single_round=False):
    """Replay the attention-DP prefill-delay gate over the rounds of [start, end) (dp_rounds over all of events, every
    round logged: --decode-log-interval 1) and classify every decode-only round (no rank extends) by cause, GATE_CAUSES:
    the probe of round t is read from each rank's line of round t-1 (want = #queue-req > 0 and the rank's last page
    ratio <= watermark, or a resident chunk = a Prefill/Mix line whose #new-token reached the budget; decodes = decode
    rows > 0), the counter c from the rounds since the last round with an extend, its attempt points by TokenSpeed's
    rule (single_round: --prefill-single-round, no ALL point at c == 0 while a rank decodes). With prefill work, a
    decode-only round that is no attempt point is interval-wait; at an attempt point one with a rank at max_batch and no
    blocker counts as batch-full, at an ALL point (no ANY point) one whose blocker's queue waits above the watermark as
    kv-watermark, one with another blocker as all-blocked-empty-queue; every other attempt point as opened-no-extend.
    Time is the rounds' step ms (dp_rounds; a round without a time counts its kind's median). Returns per window and per
    part (parts equal slices of [start, end)): rounds and seconds by class (mixed: some rank extends; decode-only;
    stall: a round of stall_ms or more, default 1 s), decode-only rounds and seconds per cause with shares, decode-only runs (length histogram,
    how each ended: at an ALL point, an ANY point or other), per rank: share of rounds it had no prefill work while
    decoding, rounds it alone blocked ALL, medians of #queue-req and of present requests (#running-req + #queue-req),
    first chunks with a prefix hit (lines with #cached-token > 0); the Mix rounds' prompt-entry rate: Mix rounds per s,
    prompt tokens a rank per Mix round (#new-token - verify_rows x decode rows) and prompt tokens per s (all ranks)."""
    rounds = dp_rounds(events, peer_tol_s, lag)
    if budget is None:
        budget = max((e.get("new_token") or 0 for r in rounds for e in r["lines"].values()
                      if e["kind"] != "Decode"), default=0)
    ranks = sorted({k for r in rounds for k in r["lines"]})
    span = (end - start) / max(parts, 1)
    last_ratio = {k: 0.0 for k in ranks}
    c = 0
    rows = []
    prev = None
    for r in rounds:
        L = r["lines"]
        extends = any(e["kind"] != "Decode" for e in L.values())
        for k, e in L.items():
            if e.get("page_ratio") is not None:
                last_ratio[k] = e["page_ratio"]
        if start <= r["ts"] < end:
            row = {"ts": r["ts"], "ms": r["ms"], "c": c, "extends": extends, "lines": L, "prev": prev,
                   "ratio": dict(last_ratio)}
            rows.append(row)
        c = 0 if extends else c + 1
        prev = L
    med = {}
    for kind in (True, False):
        ms = [x["ms"] for x in rows if x["extends"] == kind and x["ms"] is not None and x["ms"] < stall_ms]
        med[kind] = statistics.median(ms) if ms else 0.0

    def probe(row):
        """(want, decodes, queue, batch-full, above watermark) per rank from the previous round's lines."""
        out = {}
        for k in ranks:
            e = (row["prev"] or {}).get(k)
            if e is None:
                out[k] = (False, False, 0, False, False)
                continue
            q = e.get("queue") or 0
            running = e.get("running") or 0
            drows = line_decode_rows(e)
            resident = e["kind"] != "Decode" and budget and (e.get("new_token") or 0) >= budget
            high = row["ratio"].get(k, 0.0) > watermark
            want = bool(resident) or (q > 0 and not high)
            out[k] = (want, drows > 0, q, bool(max_batch) and running >= max_batch, q > 0 and high)
        return out

    def classify(row):
        p = probe(row)
        c = row["c"]
        decoding = any(p[k][1] for k in ranks)
        any_point = c != 0 and c % any_interval == 0
        all_point = c % attempt == 0 and not (single_round and c == 0 and decoding)
        wants = [k for k in ranks if p[k][0]]
        blockers = [k for k in ranks if p[k][1] and not p[k][0]]
        # the blockers returned are the ranks that held the round: decoding ranks without work at an ALL point
        if not wants:
            if any(p[k][4] for k in ranks):
                return "kv-watermark", []
            return "no-prefill-work", []
        if not any_point and not all_point:
            return "interval-wait", []
        if any(p[k][3] for k in wants) and not blockers:
            return "batch-full", []
        if blockers and not any_point:  # an ALL point; at an ANY point one want opens the gate
            if any(p[k][4] for k in blockers):
                return "kv-watermark", blockers
            return "all-blocked-empty-queue", blockers
        return "opened-no-extend", []

    def ms(row):
        return row["ms"] if row["ms"] is not None else med[row["extends"]]

    def summarize(sel, seconds):
        out = {"rounds": len(sel), "seconds": seconds}
        # the slice's own round medians, by the rule of the window's (a stall left out), e.g. per 600-s part
        out["medians_ms"] = {}
        for kind, label in ((True, "mixed"), (False, "decode_only")):
            v = [x["ms"] for x in sel if x["extends"] == kind and x["ms"] is not None and x["ms"] < stall_ms]
            out["medians_ms"][label] = statistics.median(v) if v else None
        mixed = [x for x in sel if x["extends"]]
        dec = [x for x in sel if not x["extends"]]
        stall = [x for x in sel if (x["ms"] or 0) >= stall_ms]
        t_m, t_d, t_s = (sum(ms(x) for x in g if (x["ms"] or 0) < stall_ms) / 1e3 for g in (mixed, dec, sel))
        t_stall = sum(x["ms"] for x in stall) / 1e3
        total_t = t_s + t_stall
        out["classes"] = {"mixed": {"rounds": len(mixed), "s": t_m, "per_s": len(mixed) / seconds},
                          "decode_only": {"rounds": len(dec), "s": t_d, "per_s": len(dec) / seconds},
                          "stall": {"rounds": len(stall), "s": t_stall}}
        out["decode_only_time_share"] = t_d / total_t if total_t else None
        causes = collections.OrderedDict((name, {"rounds": 0, "s": 0.0}) for name, _ in GATE_CAUSES)
        blockers = collections.Counter()
        sole = collections.Counter()
        for x in dec:
            name, b = classify(x)
            causes[name]["rounds"] += 1
            causes[name]["s"] += ms(x) / 1e3 if (x["ms"] or 0) < stall_ms else 0.0
            for k in b:
                blockers[k] += 1
            if len(b) == 1:
                sole[b[0]] += 1
        for v in causes.values():
            v["share_of_decode_only_s"] = v["s"] / t_d if t_d else None
            v["share_of_time"] = v["s"] / total_t if total_t else None
        out["causes"] = causes
        # decode-only runs: lengths and the point that ended each
        runs, cur = [], 0
        for x in sel:
            if x["extends"]:
                if cur:
                    runs.append(cur)
                cur = 0
            else:
                cur += 1
        ends = collections.Counter()
        for n in runs:
            ends["any" if n % any_interval == 0 else "all" if n % attempt == 0 else "other"] += 1
        hist = collections.Counter(min(n, 40) for n in runs)
        out["decode_only_runs"] = {"n": len(runs), "ended_at": dict(ends),
                                   "length_hist": {str(k): v for k, v in sorted(hist.items())},
                                   "per_s": len(runs) / seconds}
        # mixed rounds: prompt entry
        prompt = [line_prompt_tokens(e, verify_rows or 0) for x in mixed for e in x["lines"].values()]
        n_ranks = max(len(ranks), 1)
        out["prompt_entry"] = {"mix_rounds_per_s": len(mixed) / seconds,
                               "prompt_tokens_per_rank_per_mix_round": (sum(prompt) / len(mixed) / n_ranks)
                               if mixed else None,
                               "prompt_tokens_per_s": sum(prompt) / seconds, "verify_rows": verify_rows,
                               "budget": budget,
                               "mix_decode_rows_median": statistics.median(
                                   [line_decode_rows(e) for x in mixed for e in x["lines"].values()
                                    if e["kind"] != "Decode"] or [0])}
        per_rank = {}
        for k in ranks:
            lines = [x["lines"][k] for x in sel if k in x["lines"]]
            prob = [probe(x)[k] for x in sel if x["prev"] is not None]
            per_rank[str(k)] = {
                "no_work_while_decoding_share": (sum(1 for p in prob if p[1] and not p[0]) / len(prob)) if prob else None,
                "blocked_decode_only_rounds": blockers[k], "sole_blocker_rounds": sole[k],
                "queue_median": statistics.median([e.get("queue") or 0 for e in lines]) if lines else None,
                "present_median": statistics.median([(e.get("running") or 0) + (e.get("queue") or 0) for e in lines])
                if lines else None,
                "running_median": statistics.median([e.get("running") or 0 for e in lines]) if lines else None,
                "first_chunks_with_hit": sum(1 for e in lines if e["kind"] != "Decode" and (e.get("cached_token") or 0) > 0),
                "prompt_tokens": sum(line_prompt_tokens(e, verify_rows or 0) for e in lines)}
        out["per_rank"] = per_rank
        pres = [v["present_median"] for v in per_rank.values() if v["present_median"] is not None]
        out["present_spread"] = {"min": min(pres), "max": max(pres), "max_over_mean": max(pres) / (sum(pres) / len(pres))
                                 } if pres else None
        return out

    res = {"window": [start, end], "attempt": attempt, "any": any_interval, "single_round": single_round,
           "budget": budget, "ranks": ranks,
           "max_batch": max_batch, "watermark": watermark, "stall_ms": stall_ms,
           "medians_ms": {"mixed": med[True], "decode_only": med[False]},
           "all": summarize(rows, end - start), "parts": []}
    for i in range(parts if parts > 1 else 0):
        lo, hi = start + i * span, start + (i + 1) * span
        res["parts"].append(dict(summarize([x for x in rows if lo <= x["ts"] < hi], hi - lo), start=lo, end=hi))
    return res


def render_gate(res, name=""):
    out = []
    a = res["all"]

    def block(title, s):
        cl = s["classes"]
        out.append(f"{title}: rounds {s['rounds']}, mixed {cl['mixed']['rounds']} ({cl['mixed']['per_s']:.3f}/s, "
                   f"{cl['mixed']['s']:.1f} s), decode-only {cl['decode_only']['rounds']} "
                   f"({cl['decode_only']['per_s']:.3f}/s, {cl['decode_only']['s']:.1f} s), stall {cl['stall']['rounds']} "
                   f"({cl['stall']['s']:.1f} s); decode-only time share {s['decode_only_time_share']:.4f}")
        pe = s["prompt_entry"]
        ppr = pe["prompt_tokens_per_rank_per_mix_round"]
        out.append(f"  prompt entry: {pe['mix_rounds_per_s']:.3f} Mix rounds/s x "
                   f"{ppr if ppr is None else round(ppr, 1)} prompt tokens a rank per Mix round "
                   f"(budget {pe['budget']}, verify rows {pe['verify_rows']}, Mix decode rows median "
                   f"{pe['mix_decode_rows_median']}) = {pe['prompt_tokens_per_s']:.0f} prompt tokens/s, all ranks")
        out.append("  | cause | rounds | s | share of decode-only s | share of time |")
        out.append("  |---|---|---|---|---|")
        for k, v in s["causes"].items():
            sh = v["share_of_decode_only_s"]
            st = v["share_of_time"]
            out.append(f"  | {k} | {v['rounds']} | {v['s']:.1f} | {'-' if sh is None else f'{sh:.4f}'} | "
                       f"{'-' if st is None else f'{st:.4f}'} |")
        r = s["decode_only_runs"]
        out.append(f"  decode-only runs: {r['n']} ({r['per_s']:.3f}/s), ended at {r['ended_at']}, lengths "
                   f"{r['length_hist']}")
        out.append("  | rank | no work while decoding | blocked rounds | sole blocker | queue median | present median "
                   "| running median | first chunks with hit | prompt tokens |")
        out.append("  |---|---|---|---|---|---|---|---|---|")
        for k, v in s["per_rank"].items():
            nw = v["no_work_while_decoding_share"]
            out.append(f"  | {k} | {'-' if nw is None else f'{nw:.4f}'} | {v['blocked_decode_only_rounds']} | "
                       f"{v['sole_blocker_rounds']} | {v['queue_median']} | {v['present_median']} | "
                       f"{v['running_median']} | {v['first_chunks_with_hit']} | {v['prompt_tokens']} |")
        ps = s["present_spread"]
        if ps:
            out.append(f"  present requests a rank (median): min {ps['min']}, max {ps['max']}, max/mean "
                       f"{ps['max_over_mean']:.3f}")

    out.append(f"## {name} gate {res['attempt']}/{res['any']}{' single-round' if res.get('single_round') else ''}, "
               f"budget {res['budget']}, medians mixed "
               f"{res['medians_ms']['mixed']:.1f} ms / decode-only {res['medians_ms']['decode_only']:.1f} ms")
    block("window", a)
    for i, p in enumerate(res["parts"]):
        block(f"part {i + 1}/{len(res['parts'])}", p)
        m = p["medians_ms"]
        out.append("  medians mixed " + ("-" if m["mixed"] is None else f"{m['mixed']:.1f}") + " ms / decode-only "
                   + ("-" if m["decode_only"] is None else f"{m['decode_only']:.3f}") + " ms")
    return "\n".join(out)


GATE_COMPARE_CLASSES = ("decode_only", "mixed")


def gate_part_medians(res, label="gate"):
    """The window's and each part's {"mixed", "decode_only"} round medians (ms, None without rounds) of a gate_rounds
    result (`gate --json`); ValueError naming label when its parts carry no medians (a gate before per-part medians)."""
    rows = [res["all"]] + list(res["parts"])
    if any("medians_ms" not in p for p in rows):
        raise ValueError(f"{label}: its parts carry no round medians (made by a gate without per-part medians; run "
                         f"gate --json again)")
    return [dict(p["medians_ms"]) for p in rows]


def _gate_mean_sd(v):
    m = sum(v) / len(v) if v else None
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
    return m, sd


def gate_check_bins(a, b, la, lb):
    """ValueError unless two gate_rounds results have the same bins: as many parts, of the same length, and the same
    --stall-ms (the medians' rule)."""
    na, nb = len(a["parts"]), len(b["parts"])
    if na != nb:
        raise ValueError(f"{la} has {na} parts, {lb} {nb}: compare the same bins (the same --parts)")
    sa, sb = a["window"][1] - a["window"][0], b["window"][1] - b["window"][0]
    if abs(sa - sb) > 1e-6 * max(abs(sa), abs(sb), 1.0):
        raise ValueError(f"{la}'s window is {sa:g} s, {lb}'s {sb:g} s: compare the same bins (windows of one length)")
    if a.get("stall_ms") != b.get("stall_ms"):
        raise ValueError(f"{la} has --stall-ms {a.get('stall_ms')}, {lb} {b.get('stall_ms')}: one medians rule")


def gate_compare(a, b, ramp_parts=1, la="A", lb="B"):
    """Two starts' gate results (gate_rounds, e.g. two `gate --json` over profiles of one length with one --parts and
    --stall-ms; gate_check_bins), bin by bin: per part (and the window) each side's decode-only and mixed round
    medians and A minus B; over the parts after the first ramp_parts (the ramp after the warm-up), per class the
    parts where A is longer, the mean and sd (n - 1) of A - B, and each side's own mean and sd of its medians (the
    workload's bin-to-bin pattern, which the paired difference takes out). A part without a median has no
    difference and stays out of the summary. ValueError on bins that differ or ramp_parts outside 0..parts - 1."""
    gate_check_bins(a, b, la, lb)
    n = len(a["parts"])
    if not 0 <= ramp_parts < max(n, 1):
        raise ValueError(f"--ramp-parts {ramp_parts}: expected 0 to {max(n - 1, 0)} ({n} parts)")
    ma, mb = gate_part_medians(a, la), gate_part_medians(b, lb)
    span = (a["window"][1] - a["window"][0]) / max(n, 1)
    rows = []
    for i, (x, y) in enumerate(zip(ma, mb)):
        row = {"part": "window" if i == 0 else f"{i}/{n}", "ramp": 0 < i <= ramp_parts,
               "start_s": 0.0 if i == 0 else (i - 1) * span, "seconds": a["window"][1] - a["window"][0] if i == 0
               else span}
        for c in GATE_COMPARE_CLASSES:
            row[c] = {"a": x[c], "b": y[c], "a_minus_b": None if x[c] is None or y[c] is None else x[c] - y[c]}
        rows.append(row)
    post = [r for r in rows[1:] if not r["ramp"]]
    summary = {"parts": [r["part"] for r in post]}
    for c in GATE_COMPARE_CLASSES:
        d = [r[c]["a_minus_b"] for r in post if r[c]["a_minus_b"] is not None]
        mean, sd = _gate_mean_sd(d)
        own = {}
        for side in ("a", "b"):
            om, osd = _gate_mean_sd([r[c][side] for r in post if r[c][side] is not None])
            own[side] = {"mean": om, "sd": osd}
        summary[c] = {"n": len(d), "a_longer": sum(1 for v in d if v > 0), "mean": mean, "sd": sd, "own": own}
    return {"a": la, "b": lb, "parts": n, "part_s": span, "stall_ms": a.get("stall_ms"), "ramp_parts": ramp_parts,
            "rows": rows, "post_ramp": summary}


def gate_repeat_rms(pairs, ramp_parts=1):
    """The same set's run-to-run spread to read a gate_compare difference against: per class the RMS of X - Y over the
    parts after the first ramp_parts, pooled over pairs [(x_res, y_res, x_label, y_label), ...] (each pair the same
    bins, gate_check_bins); parts without a median stay out."""
    sq = {c: [] for c in GATE_COMPARE_CLASSES}
    for x, y, lx, ly in pairs:
        cmp = gate_compare(x, y, ramp_parts, lx, ly)
        for r in cmp["rows"][1:]:
            if not r["ramp"]:
                for c in GATE_COMPARE_CLASSES:
                    if r[c]["a_minus_b"] is not None:
                        sq[c].append(r[c]["a_minus_b"] ** 2)
    out = {"pairs": [f"{lx}-{ly}" for _, _, lx, ly in pairs], "ramp_parts": ramp_parts}
    for c in GATE_COMPARE_CLASSES:
        out[c] = {"n": len(sq[c]), "rms": math.sqrt(sum(sq[c]) / len(sq[c])) if sq[c] else None}
    return out


def render_gate_compare(cmp=None, rep=None):
    def f(v, d, sign=False):
        return "-" if v is None else (f"{v:+.{d}f}" if sign else f"{v:.{d}f}")

    out = []
    for c in cmp or []:
        A, B = c["a"], c["b"]
        out.append(f"## gate compare {A} - {B}: round medians per part ({c['parts']} parts of {c['part_s']:g} s, "
                   f"--stall-ms {c['stall_ms']:g}; the first {c['ramp_parts']} the ramp)")
        out.append(f"| part | {A} decode-only ms | {B} decode-only ms | {A} - {B} | {A} mixed ms | {B} mixed ms | "
                   f"{A} - {B} |")
        out.append("|---|---|---|---|---|---|---|")
        for r in c["rows"]:
            d, m = r["decode_only"], r["mixed"]
            out.append(f"| {r['part']}{' (ramp)' if r['ramp'] else ''} | {f(d['a'], 3)} | {f(d['b'], 3)} | "
                       f"{f(d['a_minus_b'], 3, True)} | {f(m['a'], 1)} | {f(m['b'], 1)} | {f(m['a_minus_b'], 1, True)} |")
        s = c["post_ramp"]
        where = (f"parts {s['parts'][0].split('/')[0]}-{s['parts'][-1]}" if s["parts"] else "no parts")
        for k, name in (("decode_only", "decode-only"), ("mixed", "mixed")):
            v = s[k]
            out.append(f"{A} - {B} after the ramp ({where}): {name} {A} longer in {v['a_longer']} of {v['n']}, mean "
                       f"{f(v['mean'], 3, True)} ms, sd {f(v['sd'], 3)}")
        for side, lab in (("a", A), ("b", B)):
            out.append(f"{lab} own after the ramp: " + "; ".join(
                f"{name} mean {f(s[k]['own'][side]['mean'], 3)}, sd {f(s[k]['own'][side]['sd'], 3)}"
                for k, name in (("decode_only", "decode-only"), ("mixed", "mixed"))))
    if rep:
        out.append(f"## gate repeats {' '.join(rep['pairs'])}, after the first {rep['ramp_parts']} part(s): RMS "
                   f"decode-only {f(rep['decode_only']['rms'], 3)} ms, mixed {f(rep['mixed']['rms'], 2)} ms "
                   f"(n={rep['decode_only']['n']})")
    return "\n".join(out)


def gate_json_loader(ap, what="gate --json result"):
    """The reader of --compare / --repeat specs: load(spec) -> (document, label) for LABEL=PATH or PATH (label: the
    file name without .json), each file read once; a file that is not JSON is ap.error naming `what`."""
    import json
    cache = {}

    def load(spec):
        label, path = spec.split("=", 1) if "=" in spec else (os.path.basename(spec).removesuffix(".json"), spec)
        if path not in cache:
            try:
                with open(path) as fh:
                    cache[path] = json.load(fh)
            except (OSError, ValueError) as e:
                ap.error(f"{spec}: not a readable {what} ({e})")
        return cache[path], label

    return load


GATE_EQUAL_WORK_RULE = (
    "Pass medians at equal work: each run's medians per bin of work, a decode-only kind of e2e_decompose.py "
    "--step-kinds (dec-gN-cX: the largest rank's decode requests and its context, the round's step ms) or a Mix bin "
    "of itl-budget's by_sum fit (the round's prompt tokens summed over its ranks, the round's ms). A bin is weighed "
    "when the weights run and both runs of the first --compare pair (without one, the first --repeat pair) hold at "
    "least --min-rounds rounds in it; a pair X, Y then weighs every such bin of a group that X, Y and the weights run "
    "all hold: sum_k n_ref,k x (med_X,k - med_Y,k) / sum_k n_ref,k, n_ref the weights run's rounds (the same work "
    "mix for every pair). --median-decimals D rounds each median to D decimals first, as the owners' tables print "
    "them (1: 0.1 ms), and the repeats' RMS then from their weighted differences as printed (3 decimals), so every "
    "printed figure can be recomputed from the printed ones. The repeats' RMS per group is sqrt(mean of the --repeat "
    "pairs' squared weighted differences), the run-to-run spread to read a --compare difference against. "
    "--pool NAME=R1,R2[,...] is a pseudo-run of n repeats: in each bin that every member holds at --min-rounds or "
    "more its median is the mean of the members' medians and its rounds their sum (a bin some member holds in fewer "
    "is left out of the pool and listed), so X - NAME weighs X against the repeats' mean (with every bin pooled, the "
    "mean of the n differences X - R_i). Beside each --compare pair with a pool: per group the RMS of the weighted "
    "differences of every pair of its members (as the --repeat RMS, a pair's difference has variance 2 s^2) and the "
    "standard error of X - mean(R) as one run against the mean of n, SE = RMS / sqrt(2) x sqrt(1 + 1/n)."
)


def equal_work_bins(doc, label, work, spec="run"):
    """{bin: (rounds, median ms)} of one run for gate_equal_work. work "decode": doc an e2e_decompose.py --step-kinds
    --out-json document ({"labels", "runs"}), the run named label (or its only run), its decode-only kinds (class
    "decode", step_ms median); work "mix": doc an itl-budget --out-json / --json result, its mix_fit by_sum bins keyed
    by their lower edge (summed prompt tokens; p50). ValueError when the run or its bins are missing."""
    if work == "decode":
        if not isinstance(doc, dict) or "runs" not in doc:
            raise ValueError(f"{spec}: not an e2e_decompose.py --step-kinds --out-json document (no runs)")
        labels = list(doc.get("labels") or [])
        if label in labels:
            run = doc["runs"][labels.index(label)]
        elif len(doc["runs"]) == 1:
            run = doc["runs"][0]
        else:
            raise ValueError(f"{spec}: no run labelled {label} (its runs: {', '.join(labels)})")
        return {k: (int(v["rounds"]), float(v["step_ms"]["median"])) for k, v in (run.get("kinds") or {}).items()
                if v.get("class") == "decode" and v.get("rounds") and v["step_ms"].get("median") is not None}
    try:
        bins = doc["mix_fit"]["by_sum"]["bins"]
    except (KeyError, TypeError):
        raise ValueError(f"{spec}: not an itl-budget --out-json result (no mix_fit by_sum bins)") from None
    return {int(b["lo"]): (int(b["n"]), float(b["p50"])) for b in bins if b.get("n") and b.get("p50") is not None}


def _equal_work_key(k):
    """Bins in work order: Mix bins by their lower edge; decode kinds by request edge, then context, then name."""
    if isinstance(k, int):
        return (k, 0, "")
    p = k.split("-")
    g = re.sub(r"\D", "", p[1]) if len(p) > 1 else ""
    c = re.sub(r"\D", "", p[2].split("k")[0]) if len(p) > 2 else ""
    return (int(g) if g else 0, int(c) if c else 0, k)


def equal_work_pool(runs, members, min_rounds):
    """--pool's pseudo-run (GATE_EQUAL_WORK_RULE): ({bin: (sum of rounds, mean of medians)} over the bins every member
    holds at min_rounds or more, [(bin, [member rounds, 0 where absent])] of the bins left out)."""
    keys = sorted({k for m in members for k in runs[m]}, key=_equal_work_key)
    bins, left = {}, []
    for k in keys:
        held = [runs[m].get(k, (0, 0.0)) for m in members]
        if all(n >= min_rounds for n, _ in held):
            bins[k] = (sum(n for n, _ in held), sum(v for _, v in held) / len(held))
        else:
            left.append((k, [n for n, _ in held]))
    return bins, left


def gate_equal_work(runs, compare, repeat, weights, groups=None, min_rounds=100, decimals=None, work="decode",
                    pools=None, window_s=None):
    """GATE_EQUAL_WORK_RULE over runs {label: equal_work_bins}: compare and repeat [(X, Y), ...] labels, weights the
    reference run's label, groups [(name, [bin, ...])] (default one group "all" of every weighed bin), pools
    [(name, [member label, ...])] pseudo-runs of repeats (equal_work_pool). Per --compare pair and group the terms
    [bin, n_ref, med_X, med_Y, delta], sum n x delta, sum n and the weighted difference, and with a pool in the pair
    its members' pair RMS and the SE of the difference; per group the --repeat pairs' weighted differences and their
    RMS. window_s, the weights run's window in seconds: each pair's sum n x delta also as its share of that window
    (share_of_window), the first-order share of the window the difference takes at the weights run's round counts.
    ValueError on an unknown label, no pair, min_rounds below 1 or window_s not above 0."""
    pairs = list(compare or []) + list(repeat or [])
    if not pairs:
        raise ValueError("--equal-work needs a --compare or --repeat pair")
    if min_rounds < 1:
        raise ValueError(f"--min-rounds {min_rounds}: expected at least 1")
    if window_s is not None and not window_s > 0:
        raise ValueError(f"--weights-window-s {window_s}: expected above 0")
    pool_left = {}
    if pools:
        runs = dict(runs)
        for name, members in pools:
            if name in runs:
                raise ValueError(f"--pool {name}: the name of a run already")
            if not members or len(set(members)) != len(members):
                raise ValueError(f"--pool {name}: needs one or more distinct members")
            for m in members:
                if m not in runs:
                    raise ValueError(f"--pool {name}: no run labelled {m}")
            runs[name], pool_left[name] = equal_work_pool(runs, members, min_rounds)
    for lab in [weights] + [x for p in pairs for x in p]:
        if lab not in runs:
            raise ValueError(f"no run labelled {lab}")
    first = pairs[0]
    rnd = (lambda v: round(v, decimals)) if decimals is not None else (lambda v: v)
    keys = sorted({k for lab in runs for k in runs[lab]}, key=_equal_work_key)
    weighed = [k for k in keys if all(runs[lab].get(k, (0, 0.0))[0] >= min_rounds for lab in (weights, *first))]
    if groups is None:
        groups = [("all", list(weighed))]
    left_out = {name: [k for k in ks if k not in weighed] for name, ks in groups}

    def weigh(x, y, ks):
        terms, num, den = [], 0.0, 0
        for k in ks:
            if k in weighed and k in runs[x] and k in runs[y]:
                n = runs[weights][k][0]
                mx, my = rnd(runs[x][k][1]), rnd(runs[y][k][1])
                d = rnd(mx - my)
                terms.append({"bin": k, "n_ref": n, "x_ms": mx, "y_ms": my, "delta_ms": d})
                num += n * d
                den += n
        return {"x": x, "y": y, "terms": terms, "sum_n_delta": num, "sum_n": den,
                "weighted_ms": num / den if den else None,
                "share_of_window": num / (window_s * 1e3) if window_s is not None and den else None}

    out = {"rule": GATE_EQUAL_WORK_RULE, "work": work, "weights": weights, "min_rounds": min_rounds,
           "min_rounds_of": [weights, *first], "median_decimals": decimals, "weighed_bins": weighed,
           "weights_window_s": window_s,
           "groups": [{"name": n, "bins": ks, "left_out": left_out[n]} for n, ks in groups],
           "medians": {lab: {str(k): list(v) for k, v in runs[lab].items()} for lab in runs},
           "compare": [], "repeats": []}
    pool_of = dict(pools or [])
    if pools:
        out["pools"] = [{"name": n, "members": list(ms), "left_out": [[k, rs] for k, rs in pool_left[n]]}
                        for n, ms in pools]

    def pool_spread(name, ks):
        ms = pool_of[name]
        ds = [weigh(x, y, ks) for i, x in enumerate(ms) for y in ms[i + 1:]]
        vals = [d["weighted_ms"] if decimals is None else round(d["weighted_ms"], 3) for d in ds
                if d["weighted_ms"] is not None]
        rms = math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None
        return {"pairs": [{"pair": f"{d['x']}-{d['y']}", "weighted_ms": d["weighted_ms"]} for d in ds],
                "rms_ms": rms, "n_pairs": len(vals),
                "se_ms": None if rms is None else rms / math.sqrt(2) * math.sqrt(1 + 1 / len(ms))}

    for x, y in compare or []:
        c = {"pair": f"{x}-{y}", "groups": {n: weigh(x, y, ks) for n, ks in groups}}
        for name in dict.fromkeys(z for z in (x, y) if z in pool_of):
            c.setdefault("pools", []).append({"name": name, "n": len(pool_of[name]),
                                              "groups": {n: pool_spread(name, ks) for n, ks in groups}})
        out["compare"].append(c)
    if repeat:
        for name, ks in groups:
            ds = [weigh(x, y, ks) for x, y in repeat]
            # as printed (--median-decimals): the RMS of the differences at the 3 decimals they print with
            vals = [d["weighted_ms"] if decimals is None else round(d["weighted_ms"], 3) for d in ds
                    if d["weighted_ms"] is not None]
            out["repeats"].append({"group": name, "pairs": [{"pair": f"{d['x']}-{d['y']}",
                                                             "weighted_ms": d["weighted_ms"]} for d in ds],
                                   "rms_ms": math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None,
                                   "n": len(vals)})
    return out


def render_gate_equal_work(res, labels):
    """Markdown of gate_equal_work: the medians table of the weighed bins (ms and rounds per run), then per --compare
    pair and group the weighted difference with each term, then per group the repeats' differences and RMS."""
    dec = res["median_decimals"]
    fm = (lambda v: f"{v:.{dec}f}") if dec is not None else (lambda v: f"{v:.3f}")
    fd = (lambda v: f"{v:+.{dec}f}") if dec is not None else (lambda v: f"{v:+.3f}")
    unit = "ms a decode-only pass" if res["work"] == "decode" else "ms a Mix pass"
    name = "decode-only kind" if res["work"] == "decode" else "summed prompt tokens from"
    w, of = res["weights"], res["min_rounds_of"]
    out = [f"## gate equal-work {res['work']}: pass medians ms (rounds), weights {w}; bins where "
           f"{', '.join(dict.fromkeys(of))} hold at least {res['min_rounds']} rounds"
           + (f"; medians at {dec} decimal(s)" if dec is not None else ""),
           f"| {name} | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for k in res["weighed_bins"]:
        cells = []
        for lab in labels:
            v = res["medians"][lab].get(str(k))
            cells.append("-" if v is None else f"{fm(round(v[1], dec) if dec is not None else v[1])} ({v[0]:,})")
        out.append(f"| {k if isinstance(k, str) else format(k, ',')} | " + " | ".join(cells) + " |")
    for g in res["groups"]:
        if g["left_out"]:
            out.append(f"group {g['name']}: left out (under {res['min_rounds']} rounds in "
                       f"{', '.join(dict.fromkeys(of))}): {', '.join(map(str, g['left_out']))}")
    for p in res.get("pools", []):
        left = "; ".join(f"{k} ({', '.join(f'{m} {n:,}' for m, n in zip(p['members'], rs))})"
                         for k, rs in p["left_out"])
        out.append(f"pool {p['name']} = mean of {', '.join(p['members'])}: left out (a member under "
                   f"{res['min_rounds']} rounds): {left or 'none'}")

    def line(d):
        if not d["sum_n"]:
            return "no bins"
        terms = " + ".join(f"{t['n_ref']:,} x ({fd(t['delta_ms'])})" for t in d["terms"])
        share = d.get("share_of_window")
        return (f"({terms}) / {d['sum_n']:,} = {d['sum_n_delta']:,.1f} / {d['sum_n']:,} = "
                f"**{d['weighted_ms']:+.3f} {unit}**"
                + ("" if share is None else f"; {d['sum_n_delta']:,.1f} ms over {w}'s {res['weights_window_s']:g} s "
                                            f"window = {100 * share:+.3f} %"))

    for c in res["compare"]:
        for gname, d in c["groups"].items():
            beside = ""
            for p in c.get("pools", []):
                ps = p["groups"][gname]
                if ps["rms_ms"] is None:
                    beside += f"; pool {p['name']} of {p['n']}: no member pairs, no SE"
                else:
                    beside += (f"; pool {p['name']} of {p['n']}: members' pair RMS {ps['rms_ms']:.3f} ms "
                               f"(n={ps['n_pairs']}), SE = RMS / sqrt(2) x sqrt(1 + 1/{p['n']}) = "
                               f"**{ps['se_ms']:.3f} ms**")
            out.append(f"{d['x']} - {d['y']}, {gname} (weights {w}): {line(d)}{beside}")
    for r in res["repeats"]:
        rms = "-" if r["rms_ms"] is None else f"{r['rms_ms']:.3f}"
        out.append(f"repeats, {r['group']} (weights {w}): " + ", ".join(
            f"{p['pair']} {'-' if p['weighted_ms'] is None else format(p['weighted_ms'], '+.3f')}" for p in r["pairs"])
            + f"; RMS **{rms} ms** (n={r['n']})")
    return "\n".join(out)


def gate_equal_work_main(ap, a):
    """gate --equal-work decode|mix: read the owners' per-run bin medians (--compare / --repeat / --weights
    [LABEL=]PATH: e2e_decompose.py --step-kinds --out-json, LABEL its run; itl-budget --out-json) and print
    gate_equal_work."""
    import json
    if a.log is not None or a.window is not None:
        ap.error("--equal-work reads the owners' JSON results, not a log: give no LOG and no --window")
    if not a.weights:
        ap.error("--equal-work needs --weights [LABEL=]PATH, the run whose rounds weigh each bin")
    what = ("e2e_decompose.py --step-kinds --out-json document" if a.equal_work == "decode"
            else "itl-budget --out-json result")
    load = gate_json_loader(ap, what)
    runs, labels = {}, []
    try:
        def read(spec):
            doc, label = load(spec)
            bins = equal_work_bins(doc, label, a.equal_work, spec)
            if label in runs and runs[label] != bins:
                raise ValueError(f"{spec}: label {label} names another run already")
            runs[label] = bins
            if label not in labels:
                labels.append(label)
            return label

        pools = []
        for p in a.pool:
            pname, sep, items = p.partition("=")
            specs = [x.strip() for x in items.split(",") if x.strip()]
            if not sep or not pname or not specs:
                raise ValueError(f"--pool {p!r}: expected NAME=[LABEL=]PATH,[LABEL=]PATH,...")
            if pname in dict(pools):
                raise ValueError(f"--pool {pname}: named twice")
            pools.append((pname, specs))
        pooled = dict(pools)

        def side(spec):  # a pool's name stands for its pseudo-run
            if spec in pooled:
                if spec not in labels:
                    labels.append(spec)
                return spec
            return read(spec)

        compare = [(side(x), side(y)) for x, y in a.compare or []]
        repeat = [(side(x), side(y)) for x, y in a.repeat or []]
        weights = side(a.weights)
        pools = [(pname, [read(x) for x in specs]) for pname, specs in pools]
        groups = None
        if a.group:
            groups = []
            for g in a.group:
                gname, sep, items = g.partition("=")
                if not sep or not gname or not items:
                    raise ValueError(f"--group {g!r}: expected NAME=BIN,BIN,...")
                ks = [x.strip() for x in items.split(",") if x.strip()]
                if a.equal_work == "mix":
                    try:
                        ks = [int(x) for x in ks]
                    except ValueError:
                        raise ValueError(f"--group {g!r}: a Mix bin is its lower edge in summed prompt tokens") from None
                groups.append((gname, ks))
        res = gate_equal_work(runs, compare, repeat, weights, groups, a.min_rounds, a.median_decimals, a.equal_work,
                              pools or None, a.weights_window_s)
    except (ValueError, KeyError, TypeError) as e:
        print(f"batch_log.py gate: {e}", file=sys.stderr)
        return 2
    res["labels"] = labels
    print(json.dumps(res, indent=1) if a.json else render_gate_equal_work(res, labels))
    return 0


def gate_compare_main(ap, a):
    """gate --compare / --repeat: read `gate --json` results (LABEL=PATH or PATH, label its file name without
    .json) and print gate_compare per --compare pair and gate_repeat_rms over the --repeat pairs."""
    import json
    if a.log is not None or a.window is not None:
        ap.error("--compare and --repeat read `gate --json` results, not a log: give no LOG and no --window")
    load = gate_json_loader(ap)

    try:
        cmp = []
        for x, y in a.compare or []:
            (rx, lx), (ry, ly) = load(x), load(y)
            cmp.append(gate_compare(rx, ry, a.ramp_parts, lx, ly))
        rep = None
        if a.repeat:
            pairs = []
            for x, y in a.repeat:
                (rx, lx), (ry, ly) = load(x), load(y)
                pairs.append((rx, ry, lx, ly))
            rep = gate_repeat_rms(pairs, a.ramp_parts)
    except (ValueError, KeyError, TypeError) as e:
        print(f"batch_log.py gate: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"compare": cmp, "repeats": rep}, indent=1))
    else:
        print(render_gate_compare(cmp, rep))
    return 0


def gate_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py gate", description="replay the attention-DP prefill-delay gate "
                                 "and classify every decode-only round by cause (gate_rounds)")
    ap.add_argument("log", nargs="?", help="the server log (not with --compare / --repeat)")
    ap.add_argument("--window", help="START,END (ISO 8601; UTC without an offset); required with LOG")
    ap.add_argument("--attempt", type=int, default=10, help="--prefill-attempt-interval (ALL points)")
    ap.add_argument("--any", type=int, default=16, dest="any_interval", help="--prefill-any-attempt-interval")
    ap.add_argument("--single-round", action="store_true", help="--prefill-single-round: the round after an extend "
                    "round is no ALL point while any rank would decode")
    ap.add_argument("--verify-rows", type=int, help="tokens a decode row feeds a round (speculative verify rows)")
    ap.add_argument("--budget", type=int, help="tokens a round may hold a rank (default: the largest #new-token)")
    ap.add_argument("--max-batch", type=int, help="requests a rank may run (--max-num-seqs / DP); default no check")
    ap.add_argument("--watermark", type=float, default=0.9, help="KV page ratio above which new prompts do not vote")
    ap.add_argument("--parts", type=int, default=3, help="equal slices of the window (default 3: thirds), each with "
                    "its own mixed and decode-only round medians")
    ap.add_argument("--peer-tol-ms", type=float, default=20.0)
    ap.add_argument("--stall-ms", type=float, default=1000.0,
                    help="a round of this many ms or more is a stall, outside the mixed and decode-only classes "
                         "(default 1000; above a full-budget Mix round's time when the prefill chunk is large)")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--compare", nargs=2, action="append", metavar=("A", "B"),
                    help="instead of a log: two starts' `gate --json` results ([LABEL=]PATH, the same --parts over "
                         "windows of one length and the same --stall-ms), bin by bin: per part A minus B of the "
                         "decode-only and mixed round medians, and after the ramp the parts where A is longer, the "
                         "mean and sd (gate_compare); repeatable")
    ap.add_argument("--repeat", nargs=2, action="append", metavar=("X", "Y"),
                    help="two `gate --json` results of the same set ([LABEL=]PATH): the RMS of X minus Y over the "
                         "parts after the ramp, pooled over every --repeat pair, the run-to-run spread to read a "
                         "--compare difference against (gate_repeat_rms); repeatable")
    ap.add_argument("--ramp-parts", type=int, default=1,
                    help="with --compare / --repeat: the first parts, the ramp after the warm-up, left out of the "
                         "counts, means, sds and RMS (default 1)")
    ew = ap.add_argument_group("pass medians at equal work (--equal-work; GATE_EQUAL_WORK_RULE)")
    ew.add_argument("--equal-work", choices=("decode", "mix"),
                    help="--compare / --repeat / --weights read per-run bin medians instead of `gate --json`: decode, "
                         "e2e_decompose.py --step-kinds --out-json ([LABEL=]PATH, LABEL its run's --label), its "
                         "decode-only kinds; mix, itl-budget --out-json, its by_sum Mix bins (summed prompt tokens). "
                         "Prints per --compare pair and --group the weighted difference sum n_ref x (med_X - med_Y) / "
                         "sum n_ref with each term, and per group the --repeat pairs' differences and RMS "
                         "(gate_equal_work)")
    ew.add_argument("--weights", metavar="[LABEL=]PATH", help="with --equal-work: the run whose rounds weigh each bin")
    ew.add_argument("--group", action="append", default=[], metavar="NAME=BIN,BIN,...",
                    help="with --equal-work: a group of bins weighed together (decode: kind names, e.g. "
                         "dec-g88-c128k-256k; mix: bins' lower edges in summed prompt tokens); repeatable; default "
                         "one group 'all' of every weighed bin")
    ew.add_argument("--min-rounds", type=int, default=100,
                    help="with --equal-work: a bin is weighed when the weights run and both runs of the first pair "
                         "hold at least this many rounds in it (default 100)")
    ew.add_argument("--median-decimals", type=int, metavar="D",
                    help="with --equal-work: round each median to D decimals before differencing, as the owners' "
                         "tables print them (1: 0.1 ms), and take the repeats' RMS from their weighted differences as "
                         "printed (3 decimals); default unrounded")
    ew.add_argument("--weights-window-s", type=float, metavar="S",
                    help="with --equal-work: the weights run's window in seconds; each pair's sum n x delta is also "
                         "given as its share of that window, the first-order share of the window the difference "
                         "takes at the weights run's round counts (times the run's ms per output token, its share of "
                         "a token)")
    ew.add_argument("--pool", action="append", default=[], metavar="NAME=[LABEL=]PATH,[LABEL=]PATH,...",
                    help="with --equal-work: a pseudo-run NAME of repeats, usable in --compare / --repeat / --weights: "
                         "per bin every member holds at --min-rounds or more, the mean of their medians (the others "
                         "left out and listed); beside each --compare pair with NAME the members' pair RMS and "
                         "SE = RMS / sqrt(2) x sqrt(1 + 1/n) (GATE_EQUAL_WORK_RULE); repeatable")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if a.equal_work:
        return gate_equal_work_main(ap, a)
    if a.weights or a.group or a.median_decimals is not None or a.pool:
        ap.error("--weights, --group, --median-decimals and --pool go with --equal-work")
    if a.compare or a.repeat:
        return gate_compare_main(ap, a)
    missing = [n for n, v in (("log", a.log), ("--window", a.window)) if v is None]
    if missing:
        ap.error("the following arguments are required: " + ", ".join(missing))
    if a.stall_ms <= 0:
        ap.error(f"--stall-ms {a.stall_ms:g}: expected a positive number of milliseconds")
    apply_record_time_zone(a, [a.log])
    _, start, end = closed_window(ap, "gate=" + a.window)
    events = engine_events(a, [a.log])
    res = gate_rounds(events, start, end, a.attempt, a.any_interval, a.verify_rows, a.budget,
                      a.max_batch, a.watermark, a.parts, a.peer_tol_ms / 1e3, stall_ms=a.stall_ms,
                      single_round=a.single_round)
    if not res["all"]["rounds"]:
        # nothing to replay: say which window was empty and where the log's rounds are (e.g. a window read in the
        # wrong time zone) instead of rendering None shares
        ts = [e["ts"] for e in events if e.get("kind") in ROUND_LINE_KINDS and e.get("ts") is not None]
        where = (f"its {len(ts)} Prefill/Mix/Decode lines run {_utc(min(ts))} to {_utc(max(ts))}" if ts
                 else "it has no Prefill/Mix/Decode line")
        print(f"batch_log.py gate: window {_utc(start)},{_utc(end)} holds no rounds of {a.log}; {where}",
              file=sys.stderr)
        return 3
    print(json.dumps(res, indent=1) if a.json else render_gate(res, a.name))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# itl-budget: the inter-token latency a decoding request sees, as a budget of attention-DP rounds

ITL_BUDGET_RULE = (
    "Rounds are dp_rounds (every rank's lines paired within --peer-tol-ms, each timed at ROUND_LAG: round i runs from the "
    "dispatch of round i+lag to that of round i+lag+1), over a log written with --decode-log-interval 1. A round is "
    "mixed when any rank's line extends (Prefill/Mix), decode-only otherwise; a round of --stall-ms or more is also "
    "counted as a stall, and a decode-only round of --host-factor x the decode-only median or more as a host gap (its "
    "excess over the median is time outside the decode step). Per rank: own-extend rounds (its line is Prefill/Mix), "
    "peer-held rounds (its line is Decode in a mixed round) and decode-only rounds, each at the round's time; its own "
    "gap (its line of round i+lag+1 less its line of round i+lag) shows whether a rank that only decodes waits for a "
    "peer's prefill. A decoding request gets ACCEPTANCE tokens a round, so the rebuilt ITL is the mean round over "
    "ACCEPTANCE; per request (AIPerf profiling records without error and with an inter_token_latency) the rounds "
    "dispatched in its decode window [start + TTFT, end) give its rebuilt ITL (their mean time / ACCEPTANCE), its "
    "realized tokens a round ((OSL - 1) / rounds) and its Mix rounds. Each inter-chunk gap (inter_chunk_latency, "
    "arrival times start + TTFT + cumulative gaps) is a mixed gap when mixed rounds' run time covers half of it or "
    "more; its tokens are the request's (OSL - 1) / chunks. The no-Mix counterfactual (a prediction) replaces each "
    "mixed gap by the decode gaps' median. The Mix-round fits are least squares of a mixed round's time (below "
    "--fit-max-ms) on its largest rank's prompt tokens (#new-token less --verify-rows per decode row) and on the "
    "prompt tokens summed over its ranks (the MoE exchange carries every rank's rows), each with its round-time bins.")


def aiperf_chunk_records(export, phase="profiling"):
    """AIPerf profile_export.jsonl records (aiperf_request_records with chunks) of `phase` without error that have a
    start, an end and a time to first token, as {"start", "end" (epoch s), "ttft_s", "osl", "itl_ms" (None when absent:
    OSL < 2), "icl_ms" ([] when absent), "isl"}, for itl_budget."""
    return [{k: r[k] for k in ("start", "end", "ttft_s", "osl", "itl_ms", "icl_ms", "isl")}
            for r in aiperf_request_records(export, chunks=True)
            if r["phase"] == phase and not r["error"] and r["start"] and r["end"] and r["ttft_s"] is not None]


def _stats_ms(xs):
    """n, p10, median, p90, mean of xs (milliseconds already)."""
    return {"n": len(xs), "p10": percentile(xs, .1), "p50": percentile(xs, .5), "p90": percentile(xs, .9),
            "mean": (sum(xs) / len(xs)) if xs else None}


def _line_fit(xs, ys):
    """Least squares y = a + b x: a, b, r2, n (None when fewer than 3 points or no spread in x)."""
    n = len(xs)
    if n < 3:
        return {"n": n, "a": None, "b": None, "r2": None}
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"n": n, "a": None, "b": None, "r2": None}
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    res = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    return {"n": n, "a": a, "b": b, "r2": (1 - res / ss) if ss else None}


ITL_BAND_RULE = (
    "Per request (AIPerf records without error, OSL >= 2, with inter_chunk_latency), its ITL (AIPerf's "
    "inter_token_latency: (request_latency - TTFT) / (OSL - 1), the value whose 90th percentile over requests is the "
    "dashboard's ITL p90, InferenceX infx/results/agentic/request_metrics.py) is split into the time of its short "
    "chunk gaps (< --long-gap-ms: decode-only passes) and of its long ones (a prompt-carrying pass in the gap), each "
    "over its OSL - 1 tokens, S_r + L_r, and its tail, ITL_r - S_r - L_r (time after the last chunk). Over a set of "
    "requests (all, or the band of requests whose ITL lies between the LO and HI quantiles of every request's ITL, "
    "linear-interpolation percentiles as InferenceX's): the means of S_r, L_r and the tail, short and long gaps per "
    "token c_s = mean(ns_r / tok_r), c_l = mean(nl_r / tok_r), and the CHUNK_SPLIT_RULE terms of the set's mean gap ITL "
    "mean(S_r + L_r) = ((1 - s) x mS + s x mL) / k with k = 1 / (c_s + c_l) tokens a chunk, s = c_l / (c_s + c_l) the "
    "long gaps' share, mS = mean(S_r) / c_s and mL = mean(L_r) / c_l the gap lengths as these requests weigh them "
    "(exact); and what the requests are: OSL, ISL and TTFT, long gaps a request (0, 1, 2, 3+), long gaps per 1,000 "
    "tokens, and per answer-length bin (2-99, 100-299, 300-999, 1000-2999, 3000+) the requests, share of the set, mean "
    "ITL and mean L_r.")
ITL_BAND_BINS = ((2, 100), (100, 300), (300, 1000), (1000, 3000), (3000, None))


def itl_band(records, long_gap_ms=250.0, lo=0.85, hi=0.95):
    """ITL_BAND_RULE over every request ("all") and the [lo, hi] quantile band of per-request ITL ("band")."""
    measured = [r["itl_ms"] for r in records if r["itl_ms"] is not None and r["osl"] >= 2]
    qlo, qhi, p90 = percentile(measured, lo), percentile(measured, hi), percentile(measured, .9)
    per = []
    for r in records:
        if r["itl_ms"] is None or r["osl"] < 2 or not r["icl_ms"]:
            continue
        tok = r["osl"] - 1
        sh = [g for g in r["icl_ms"] if g < long_gap_ms]
        lg = [g for g in r["icl_ms"] if g >= long_gap_ms]
        per.append({"itl": r["itl_ms"], "tok": tok, "ns": len(sh), "nl": len(lg), "S": sum(sh) / tok,
                    "L": sum(lg) / tok, "osl": r["osl"], "isl": r.get("isl"), "ttft_s": r.get("ttft_s")})
    for p in per:
        p["tail"] = p["itl"] - p["S"] - p["L"]

    def summ(ps):
        n = len(ps)
        if not n:
            return {"requests": 0}
        m = lambda f: sum(f(p) for p in ps) / n  # noqa: E731
        cs, cl = m(lambda p: p["ns"] / p["tok"]), m(lambda p: p["nl"] / p["tok"])
        sbar, lbar, tbar = m(lambda p: p["S"]), m(lambda p: p["L"]), m(lambda p: p["tail"])
        nl = collections.Counter(min(p["nl"], 3) for p in ps)
        bins = []
        for blo, bhi in ITL_BAND_BINS:
            b = [p for p in ps if p["osl"] >= blo and (bhi is None or p["osl"] < bhi)]
            bins.append({"lo": blo, "hi": bhi, "requests": len(b), "share": len(b) / n,
                         "itl_mean_ms": sum(p["itl"] for p in b) / len(b) if b else None,
                         "long_ms_per_token_mean": sum(p["L"] for p in b) / len(b) if b else None,
                         "long_gaps_per_request": sum(p["nl"] for p in b) / len(b) if b else None})
        isl = [float(p["isl"]) for p in ps if p["isl"] is not None]
        ttft = [1e3 * p["ttft_s"] for p in ps if p["ttft_s"] is not None]
        return {"requests": n, "itl_mean_ms": m(lambda p: p["itl"]), "itl_ms": _stats99([p["itl"] for p in ps]),
                "short_ms_per_token": sbar, "long_ms_per_token": lbar, "tail_ms_per_token": tbar,
                "gap_itl_mean_ms": sbar + lbar, "short_gaps_per_token": cs, "long_gaps_per_token": cl,
                "terms": {"s": cl / (cs + cl), "short_gap_ms": sbar / cs if cs else 0.0,
                          "long_gap_ms": lbar / cl if cl else 0.0, "tokens_per_chunk": 1.0 / (cs + cl)},
                "long_gaps_a_request": {("3+" if k == 3 else str(k)): nl[k] / n for k in range(4)},
                "long_gaps_per_1000_tokens": 1e3 * cl, "with_long_gap_share": sum(1 for p in ps if p["nl"]) / n,
                "osl": _stats99([float(p["osl"]) for p in ps]), "isl": _stats99(isl), "ttft_ms": _stats99(ttft),
                "osl_bins": bins}
    band = [p for p in per if qlo <= p["itl"] <= qhi]
    return {"rule": ITL_BAND_RULE, "long_gap_ms": long_gap_ms, "lo": lo, "hi": hi, "itl_lo_ms": qlo, "itl_hi_ms": qhi,
            "itl_p90_ms": p90, "p90_interactivity": 1e3 / p90 if p90 else None, "requests_measured": len(measured),
            "all": summ(per), "band": summ(band)}


def render_itl_band(b, name=""):
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    out = [f"## {name} per-request ITL split by kind of gap (long >= {b['long_gap_ms']:g} ms; ITL_BAND_RULE): ITL p90 "
           f"{f(b['itl_p90_ms'], 3)} ms (P90 interactivity {f(b['p90_interactivity'])}), band q{b['lo']:g}-q{b['hi']:g} = "
           f"[{f(b['itl_lo_ms'], 3)}, {f(b['itl_hi_ms'], 3)}] ms", "",
           "| set | requests | ITL mean ms | short ms/token | long ms/token | tail ms/token | short gaps/token | long gaps "
           "/1000 tokens | short gap ms | long gap ms | tokens a chunk | with a long gap | long gaps a request 0/1/2/3+ | "
           "OSL mean/p50 | ISL mean | TTFT mean ms |", "|" + "---|" * 16]
    for key in ("all", "band"):
        x = b[key]
        if not x.get("requests"):
            out.append(f"| {key} | 0 |" + " |" * 14)
            continue
        t, g = x["terms"], x["long_gaps_a_request"]
        out.append(f"| {key} | {x['requests']} | {f(x['itl_mean_ms'], 3)} | {f(x['short_ms_per_token'], 3)} | "
                   f"{f(x['long_ms_per_token'], 3)} | {f(x['tail_ms_per_token'], 4)} | {f(x['short_gaps_per_token'], 4)} | "
                   f"{f(x['long_gaps_per_1000_tokens'], 3)} | {f(t['short_gap_ms'])} | {f(t['long_gap_ms'], 1)} | "
                   f"{f(t['tokens_per_chunk'], 4)} | {f(x['with_long_gap_share'], 4)} | {g['0']:.3f}/{g['1']:.3f}/"
                   f"{g['2']:.3f}/{g['3+']:.3f} | {f(x['osl']['mean'], 1)}/{f(x['osl']['p50'], 0)} | "
                   f"{f(x['isl']['mean'], 0)} | {f(x['ttft_ms']['mean'], 1)} |")
    out += ["", "| set | OSL bin | requests | share | ITL mean ms | long ms/token | long gaps a request |",
            "|---|---|---|---|---|---|---|"]
    for key in ("all", "band"):
        for bn in b[key].get("osl_bins", []):
            out.append(f"| {key} | {bn['lo']}-{bn['hi'] or 'max'} | {bn['requests']} | {f(bn['share'], 4)} | "
                       f"{f(bn['itl_mean_ms'], 3)} | {f(bn['long_ms_per_token_mean'], 3)} | "
                       f"{f(bn['long_gaps_per_request'], 3)} |")
    return "\n".join(out)


BAND_SELECTION_RULE = (
    "In a band split's length_parts, the band selection of a gap-length term is (1 - s) (short) or s (long) x (the "
    "band's gap length less every request's, this run's, minus the same for the reference) / k, this run's band s and "
    "k: the part of the band's gap-length difference that comes from the band's requests having met longer (or "
    "shorter) gaps than the hour's average decoding request, on either side, e.g. the prompt-carrying passes with the "
    "most prompt tokens; the rest is what neither the fits nor that selection explain.")
BAND_SPLIT_RULE = (
    "The ITL p90 difference of two runs (both itl_band at one --long-gap-ms and band) = the band's mean gap ITL "
    "difference, split by CHUNK_SPLIT_RULE's substitution of the reference band's terms in order (short-gap length, "
    "long-gap length, long-gap share, tokens a chunk), + the tail difference (time after the last chunk) + the "
    "band offset ((p90 - band ITL mean) this less the reference's: how far the band's mean stands from its p90); "
    "exact by construction. With --step-split, each length term is split further as step_split splits its pass "
    "lengths (equal_work and work_ms_a_pass, per model): at equal work = (1 - s) (short) or s (long) x that "
    "pass-level difference / k, this run's s and k, the rest the remainder (length_parts).")


def band_split(this, ref, label="ref"):
    """This run's ITL p90 minus REF's by BAND_SPLIT_RULE (both itl_band results)."""
    if this["long_gap_ms"] != ref["long_gap_ms"] or (this["lo"], this["hi"]) != (ref["lo"], ref["hi"]):
        raise ValueError("band_split: the two results use different --long-gap-ms or bands")
    a, b = this["band"], ref["band"]
    ta, tb = a["terms"], b["terms"]
    cur = [ta["s"], ta["short_gap_ms"], ta["long_gap_ms"], ta["tokens_per_chunk"]]
    P = lambda s, ms, ml, k: ((1 - s) * ms + s * ml) / k  # noqa: E731
    terms = []
    for name, idx, val in (("short_gap_length", 1, tb["short_gap_ms"]), ("long_gap_length", 2, tb["long_gap_ms"]),
                           ("long_gap_share", 0, tb["s"]), ("tokens_per_chunk", 3, tb["tokens_per_chunk"])):
        nxt = list(cur)
        nxt[idx] = val
        terms.append({"term": name, "this": [ta["s"], ta["short_gap_ms"], ta["long_gap_ms"],
                                             ta["tokens_per_chunk"]][idx], "ref": val, "ms": P(*cur) - P(*nxt)})
        cur = nxt
    terms.append({"term": "tail", "this": a["tail_ms_per_token"], "ref": b["tail_ms_per_token"],
                  "ms": a["tail_ms_per_token"] - b["tail_ms_per_token"]})
    off_a, off_b = this["itl_p90_ms"] - a["itl_mean_ms"], ref["itl_p90_ms"] - b["itl_mean_ms"]
    terms.append({"term": "band_offset", "this": off_a, "ref": off_b, "ms": off_a - off_b})
    d = this["itl_p90_ms"] - ref["itl_p90_ms"]
    # the band's gap lengths over every request's (BAND_SELECTION_RULE): how much longer the gaps the band's requests
    # met were than the hour's, on each side
    sel = {k: [a["terms"][f] - this["all"]["terms"][f], b["terms"][f] - ref["all"]["terms"][f]]
           for k, f in (("short_gap_length", "short_gap_ms"), ("long_gap_length", "long_gap_ms"))}
    return {"rule": BAND_SPLIT_RULE, "ref": label, "this_p90_ms": this["itl_p90_ms"], "ref_p90_ms": ref["itl_p90_ms"],
            "difference_ms": d, "sum_of_terms_ms": sum(t["ms"] for t in terms), "terms": terms, "selection": sel,
            "this_s": ta["s"], "this_k": ta["tokens_per_chunk"], "band": [this["lo"], this["hi"]]}


def length_parts(split, s0, k0, ss, value_key):
    """A client-side split's short- and long-gap length terms (chunk_split's ms_per_token, band_split's ms) split as
    step_split ss splits the decode-only and Mix pass lengths (BAND_SPLIT_RULE): {term: {equal_work, work, rest}}."""
    by = {t["term"]: t for t in ss["terms"]}
    out = {"model": ss.get("model", "sum")}
    for term, pas, w in (("short_gap_length", "decode_only_length", 1 - s0), ("long_gap_length", "mix_length", s0)):
        t = next(x for x in split["terms"] if x["term"] == term)
        p = by.get(pas) or {}
        if "equal_work_ms_a_pass" not in p:
            out[term] = {"total": t[value_key], "split": "no fit"}
            continue
        eq, wk = w * p["equal_work_ms_a_pass"] / k0, w * p["work_ms_a_pass"] / k0
        out[term] = {"total": t[value_key], "equal_work": eq, "work": wk, "rest": t[value_key] - eq - wk,
                     "equal_work_ms_a_pass": p["equal_work_ms_a_pass"], "work_ms_a_pass": p["work_ms_a_pass"]}
        sel = (split.get("selection") or {}).get(term)
        if sel is not None:  # a band split: the band's selection of longer gaps (BAND_SELECTION_RULE)
            out[term]["band_selection"] = w * (sel[0] - sel[1]) / k0
            out[term]["band_selection_ms_a_gap"] = sel
            out[term]["rest"] -= out[term]["band_selection"]
    return out


def render_length_parts(lps, name=""):
    out = [f"## {name}: gap-length terms at equal work and load (length_parts, BAND_SPLIT_RULE), ms per token", "",
           "| fits | term | total | at equal work | load (work carried) | rest |", "|---|---|---|---|---|---|"]
    for lp in lps:
        for term in ("short_gap_length", "long_gap_length"):
            x = lp[term]
            if "equal_work" in x:
                out.append(f"| {lp['model']} | {term} | {x['total']:.3f} | {x['equal_work']:.3f} | {x['work']:.3f} | "
                           f"{x['rest']:.3f} |")
            else:
                out.append(f"| {lp['model']} | {term} | {x['total']:.3f} | no fit | | |")
    return "\n".join(out)


def render_band_split(bs, name=""):
    out = [f"## {name} ITL p90 against {bs['ref']} (BAND_SPLIT_RULE, band q{bs['band'][0]:g}-q{bs['band'][1]:g}): "
           f"{bs['this_p90_ms']:.3f} - {bs['ref_p90_ms']:.3f} = {bs['difference_ms']:.3f} ms (terms sum "
           f"{bs['sum_of_terms_ms']:.3f})", "", "| term (in substitution order) | this | ref | ms |", "|---|---|---|---|"]
    for t in bs["terms"]:
        out.append(f"| {t['term']} | {t['this']:.4f} | {t['ref']:.4f} | {t['ms']:.3f} |")
    for lp in bs.get("length_parts", []):
        out += ["", f"length terms by the {lp['model']}-work fits (ms; band selection: BAND_SELECTION_RULE, the band's "
                "gap over the hour's, this / ref ms a gap):", "",
                "| term | total | at equal work | load (work carried) | band selection | rest |", "|---|---|---|---|---|---|"]
        for term in ("short_gap_length", "long_gap_length"):
            x = lp[term]
            if "equal_work" in x:
                bsel = (f"{x['band_selection']:.3f} ({x['band_selection_ms_a_gap'][0]:.2f} / "
                        f"{x['band_selection_ms_a_gap'][1]:.2f})" if "band_selection" in x else "")
                out.append(f"| {term} | {x['total']:.3f} | {x['equal_work']:.3f} | {x['work']:.3f} | {bsel} | "
                           f"{x['rest']:.3f} |")
            else:
                out.append(f"| {term} | {x['total']:.3f} | no fit | | | |")
    return "\n".join(out)


CLOSED_LOOP_PREDICT_RULE = (
    "A prediction from one TokenSpeed run's --timeline (an inference, not a measurement): the pass cycle I = N x d + M "
    "(N decode-only passes of d ms between two extend passes of M ms; every pass gives a decoding request k tokens, so "
    "the pooled ITL follows I / ((N + 1) k)); the extend pass M = a + b x Tmax, the timeline's extend_by_max_tokens fit, "
    "with Tmax = phi x T / n (phi the largest rank's prompt tokens over the ranks' mean, n ranks), so M = a + beta x T, "
    "beta = b phi / n. A change (d: + ms a decode-only pass; a: + ms the extend fit's intercept; b: the fit's slope; "
    "phi: the balance; n_between: N; interval_s: the extend passes' spacing, N then following) is predicted twice: (A) "
    "the extend pass held fixed (its prompt tokens T as measured, M moved only by a, b and phi at that T; N as given); "
    "(B) the extend pass following its load (prompt tokens arrive at the measured rate rho, T = rho x I, so I = (N d + "
    "a) / (1 - beta rho) and M = a + beta rho I; with interval_s, I is set and N = (I - M) / d). Each is applied as a "
    "ratio to its own baseline (A: the measured I; B: the model's I at the measured inputs) on the measured pooled ITL; "
    "the ITL p90 moves by the --band's gap identity with the band's short gaps x d'/d and long-gap share x (N + 1)/(N' "
    "+ 1), twice: the tail band (itl_p90_ms, P90 interactivity) with the long gaps x M90'/M90, the extend pass p90 "
    "under the spec, and the mean band (itl_p90_ms_mean_band) with the long gaps x M'/M (the p90 requests' long gaps "
    "are the tail rounds, which a balance change may leave where they are: r2-s2r, S1 1.3 on H2 moved the mean round "
    "0.919x and the p90 round 0.998x). M90 is the timeline's extend (mix) pass p90 at the summed prompt tokens T90 the "
    "extend_by_sum_tokens fit gives it, its busiest rank at min(budget, phi T90 / n); under the spec M90' = M90 + (a' "
    "- a) + b' min(budget, phi' T90 L / n) - b min(budget, phi T90 / n), L = T'/T of the prediction (1 in A, the "
    "load in B), so a balance change moves the tail only where its busiest rank is under the budget (a timeline without "
    "the mix p90 or the summed fit: tail = mean band, tail_basis 'mean'); with --predict-cycle TTFT,DECODE,PAUSE (seconds a request, request_times.py's cycle) "
    "requests per second and so total tok/s/GPU move by cycle / (TTFT + DECODE x ITL'/ITL + PAUSE), TTFT, the pause, "
    "busy sessions, rho and the decode rows held (what the closed loop takes back is not in it). Tmax' over --predict-"
    "budget (a rank's prompt-token budget) is flagged: such a pass cannot carry its tokens. A spec's rho_x (rank's "
    "RANK_RULE) multiplies rho in (B) only: the prompt arrival the closed loop brings.")


def closed_loop_predict(tl, spec, band=None, cycle=None, budget=32768, label="what-if"):
    """CLOSED_LOOP_PREDICT_RULE: spec {d, a, b, phi, n_between, interval_s} over a --timeline result tl."""
    summ, rec = tl["summary"], tl["reconciliation"]
    kd, km, kp = summ["kinds"]["decode-only"], summ["kinds"]["mix"], summ["kinds"]["prefill-only"]
    cv = summ["carried_view"]["extend"]
    nr = len(summ["ranks"])
    d, n_ext = kd["mean"], km["n"] + kp["n"]
    m = 1e3 * (km["s"] + kp["s"]) / n_ext
    nb, k = summ["cadence"]["decode_only_between"]["mean"], rec["acceptance"]
    fit = summ["fits"]["extend_by_max_tokens"]
    a, b = fit["a"], fit["b"]
    t, tmax, rho = cv["tokens_plain_mean"], cv["tokens_max_rank_plain_mean"], cv["prompt_tokens_per_s"] / 1e3
    phi = tmax / (t / nr)
    beta = b * phi / nr
    spec = {k: v for k, v in spec.items() if k != "resolved_from"} | {"resolved_from": spec.get("resolved_from", [])}
    rho_b = rho * spec.get("rho_x", 1.0)
    d2, a2 = d + spec.get("d", 0.0), a + spec.get("a", 0.0)
    b2, phi2 = spec.get("b", b), spec.get("phi", phi)
    beta2 = b2 * phi2 / nr
    n2 = spec.get("n_between", nb)
    base = {"d_ms": d, "M_ms": m, "N": nb, "k": k, "a_ms": a, "b_ms_per_token": b, "T": t, "Tmax": tmax, "phi": phi,
            "rho_tokens_per_ms": rho, "beta_rho": beta * rho, "ranks": nr}
    # (A) the extend pass held fixed: its tokens as measured
    ma = m + (a2 - a) + (beta2 - beta) * t
    if "interval_s" in spec:
        n2a = (1e3 * spec["interval_s"] - ma) / d2
    else:
        n2a = n2
    ia, i0 = n2a * d2 + ma, nb * d + m
    pred = {"A": {"I_ms": ia, "M_ms": ma, "N": n2a, "d_ms": d2, "T": t, "Tmax": t * phi2 / nr,
                  "itl_ratio": (ia / (n2a + 1)) / (i0 / (nb + 1)), "M_base_ms": m}}
    # (B) the extend pass following its load
    ib0 = (nb * d + a) / (1 - beta * rho)
    mb0 = a + beta * rho * ib0
    if "interval_s" in spec:
        ib = 1e3 * spec["interval_s"]
        mb = a2 + beta2 * rho_b * ib
        n2b = (ib - mb) / d2
    else:
        n2b = n2
        ib = (n2b * d2 + a2) / (1 - beta2 * rho_b) if beta2 * rho_b < 1 else float("inf")
        mb = a2 + beta2 * rho_b * ib
    pred["B"] = {"I_ms": ib, "M_ms": mb, "N": n2b, "d_ms": d2, "T": rho_b * ib, "Tmax": rho_b * ib * phi2 / nr,
                 "itl_ratio": (ib / (n2b + 1)) / (ib0 / (nb + 1)), "M_base_ms": mb0, "I_base_ms": ib0}
    # the tail: the extend pass p90 under the spec (CLOSED_LOOP_PREDICT_RULE)
    m90, sfit = km.get("p90"), summ["fits"].get("extend_by_sum_tokens") or {}
    tail = None
    if m90 and sfit.get("b") and sfit.get("a") is not None and (m90 - sfit["a"]) / sfit["b"] > 0:
        t90 = (m90 - sfit["a"]) / sfit["b"]
        tail = {"M90_ms": m90, "T90": t90, "Tmax90": min(budget, phi * t90 / nr)}
        base["tail"] = tail
    for key, x in pred.items():
        if tail:
            load = x["T"] / (t if key == "A" else rho * ib0)
            tm = min(budget, phi2 * tail["T90"] * load / nr)
            x["M90_ms"] = m90 + (a2 - a) + b2 * tm - b * tail["Tmax90"]
            x["Tmax90"], x["tail_ratio"], x["tail_basis"] = tm, x["M90_ms"] / m90, "p90"
        else:
            x["tail_ratio"], x["tail_basis"] = x["M_ms"] / x["M_base_ms"], "mean"
    meas = rec.get("measured_pooled_ms_per_token")
    for x in pred.values():
        x["over_budget"] = x["Tmax"] > budget
        x["pooled_itl_ms"] = meas * x["itl_ratio"] if meas is not None else None
        if band:
            x["itl_p90_ms_mean_band"] = band_itl_p90(band, nb, x["N"], x["d_ms"] / d, x["M_ms"] / x["M_base_ms"])
            x["p90_interactivity_mean_band"] = 1e3 / x["itl_p90_ms_mean_band"]
            x["itl_p90_ms"] = band_itl_p90(band, nb, x["N"], x["d_ms"] / d, x["tail_ratio"])
            x["p90_interactivity"] = 1e3 / x["itl_p90_ms"]
            x["p90_interactivity_ratio"] = band["itl_p90_ms"] / x["itl_p90_ms"]
        if cycle:
            ttft, dec, pause = cycle
            x["throughput_ratio"] = (ttft + dec + pause) / (ttft + dec * x["itl_ratio"] + pause)
    return {"rule": CLOSED_LOOP_PREDICT_RULE, "label": label, "spec": spec, "baseline": base, "budget": budget,
            "measured_pooled_ms": meas, "measured_itl_p90_ms": band["itl_p90_ms"] if band else None,
            "predictions": pred}


PREDICT_REF_RULE = (
    "--predict values read from the first --step-split reference (a vLLM vllm-steps --dp-steps --json; its fits on "
    "the largest engine's work, STEP_SPLIT_MAX_RULE): d:ref = minus the decode-only pass length at equal work at this "
    "run's x (the reference's fit there less this run's); mix:ref = the extend pass on the reference's prompt_by_max_tokens "
    "fit (a moved to its intercept, b its slope); phi:ref = the reference's prompt DP steps' mean largest prompt tokens "
    "over their mean summed prompt tokens / engines; interval_s:ref = 1 / the reference's prompt DP steps a second.")


def resolve_predict_ref(spec, tl, ref, sx):
    """PREDICT_REF_RULE: spec's 'ref' values from a vllm-steps --dp-steps result and the max-model step split sx."""
    out = {k: v for k, v in spec.items() if v != "ref"}
    dp = ref["dp_steps"]
    kp = dp["kinds"]["prompt"]
    if spec.get("d") == "ref":
        t = next(x for x in sx["terms"] if x["term"] == "decode_only_length")
        out["d"] = -t["equal_work_at_this_x_ms_a_pass"]
    if spec.get("mix") == "ref":
        f = dp["fits"]["prompt_by_max_tokens"]
        out["a"] = f["a"] - tl["summary"]["fits"]["extend_by_max_tokens"]["a"]
        out["b"] = f["b"]
    if spec.get("phi") == "ref":
        n = len(ref.get("ranks") or {}) or len(dp["engines"])
        out["phi"] = kp["max_prompt_tokens"]["mean"] / (kp["sum_prompt_tokens"]["mean"] / n)
    if spec.get("interval_s") == "ref":
        out["interval_s"] = 1.0 / kp["per_s"]
    for k in ("a", "b", "n_between"):
        if spec.get(k) == "ref":
            raise KeyError(f"{k}:ref (use mix:ref)")
    out["resolved_from"] = sorted(k for k, v in spec.items() if v == "ref")
    return out


def render_closed_loop_predict(cp, name=""):
    f = lambda v, dd=3: "-" if v is None else f"{v:.{dd}f}"  # noqa: E731
    b = cp["baseline"]
    out = [f"## {name} {cp['label']} (CLOSED_LOOP_PREDICT_RULE; spec {cp['spec']}): baseline d {b['d_ms']:.3f} ms, M "
           f"{b['M_ms']:.2f} ms, N {b['N']:.2f}, k {b['k']:.4f}, extend fit {b['a_ms']:.2f} + {b['b_ms_per_token']:.6f} x "
           f"Tmax, T {b['T']:,.0f}, Tmax {b['Tmax']:,.0f}, phi {b['phi']:.4f}, rho {b['rho_tokens_per_ms']:.3f} tokens/ms, "
           f"beta x rho {b['beta_rho']:.4f}; measured pooled ITL {f(cp['measured_pooled_ms'])} ms, ITL p90 "
           f"{f(cp['measured_itl_p90_ms'])} ms" + (
               f"; tail: extend p90 {b['tail']['M90_ms']:.1f} ms at T90 {b['tail']['T90']:,.0f}, Tmax90 "
               f"{b['tail']['Tmax90']:,.0f}" if b.get("tail") else "; tail: no mix p90 or summed fit (tail = mean band)"),
           "",
           "| prediction | I ms | M ms | N | d ms | T | Tmax | over budget | ITL ratio | pooled ITL ms | M90 ms (tail ratio) "
           "| ITL p90 ms tail / mean band | P90 interactivity tail (ratio) / mean band | total tok/s/GPU ratio |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, x in cp["predictions"].items():
        out.append(f"| {key} | {x['I_ms']:.1f} | {x['M_ms']:.1f} | {x['N']:.2f} | {x['d_ms']:.3f} | {x['T']:,.0f} | "
                   f"{x['Tmax']:,.0f} | {x['over_budget']} | {x['itl_ratio']:.4f} | {f(x['pooled_itl_ms'])} | "
                   f"{f(x.get('M90_ms'), 1)} ({x['tail_ratio']:.4f}, {x['tail_basis']}) | "
                   f"{f(x.get('itl_p90_ms'))} / {f(x.get('itl_p90_ms_mean_band'))} | "
                   f"{f(x.get('p90_interactivity'), 2)} ({f(x.get('p90_interactivity_ratio'), 4)}) / "
                   f"{f(x.get('p90_interactivity_mean_band'), 2)} | {f(x.get('throughput_ratio'), 4)} |")
    return "\n".join(out)


def chunk_gaps(records, long_gap_ms=250.0):
    """Any engine's per-request ITL from AIPerf records alone (aiperf_chunk_records), with each inter-chunk gap
    classed by its length: long (>= long_gap_ms) or short. Per class: gaps, share of gaps and of decode time, p10 /
    p50 / p90 ms; the requests with a long gap; and the short-only counterfactual (a prediction: each long gap replaced
    by the short gaps' median) as per-request ITL p50 / p90 and P90 interactivity (1000 / p90 ITL ms)."""
    measured, cls, per_req = [], {"long": [], "short": []}, []
    tokens = 0.0
    for r in records:
        if r["itl_ms"] is None or r["osl"] < 2:
            continue
        measured.append(r["itl_ms"])
        if r["icl_ms"]:
            for g in r["icl_ms"]:
                cls["long" if g >= long_gap_ms else "short"].append(g)
            per_req.append((r["osl"] - 1, r["icl_ms"]))
            tokens += r["osl"] - 1
    smed = percentile(cls["short"], .5)
    alt = [sum(g if g < long_gap_ms else smed for g in icl) / toks for toks, icl in per_req] if smed is not None else []
    n = len(cls["long"]) + len(cls["short"])
    tot = sum(cls["long"]) + sum(cls["short"])
    return {"long_gap_ms": long_gap_ms, "requests": len(measured), "aiperf_itl_ms": _stats_ms(measured),
            "aiperf_p90_interactivity": 1e3 / percentile(measured, .9) if measured else None,
            "requests_with_long_gap": sum(1 for _, icl in per_req if any(g >= long_gap_ms for g in icl)),
            "requests_with_chunks": len(per_req),
            "pooled_itl_ms": tot / tokens if tokens else None,
            "classes": {k: dict(_stats_ms(v), share_of_gaps=len(v) / n if n else None,
                                share_of_decode_time=sum(v) / tot if tot else None,
                                ms_per_token_of_all=sum(v) / tokens if tokens else None) for k, v in cls.items()},
            "short_only_prediction_itl_ms": _stats_ms(alt),
            "short_only_prediction_p90_interactivity": 1e3 / percentile(alt, .9) if alt else None}


def render_chunk_gaps(cg, name=""):
    f1 = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    a, so = cg["aiperf_itl_ms"], cg["short_only_prediction_itl_ms"]
    out = [f"## {name} chunk gaps (long >= {cg['long_gap_ms']:g} ms): requests {cg['requests']}, AIPerf ITL mean/p50/p90 "
           f"{f1(a['mean'], 2)}/{f1(a['p50'], 2)}/{f1(a['p90'], 2)} ms (P90 interactivity "
           f"{f1(cg['aiperf_p90_interactivity'], 2)}); requests with a long gap {cg['requests_with_long_gap']} of "
           f"{cg['requests_with_chunks']}; short-only prediction {f1(so['mean'], 2)}/{f1(so['p50'], 2)}/{f1(so['p90'], 2)} "
           f"ms ({f1(cg['short_only_prediction_p90_interactivity'], 2)})",
           f"pooled ITL (all gaps / all tokens after the first chunk) {f1(cg['pooled_itl_ms'], 2)} ms",
           "| gap class | n | share of gaps | share of decode time | p10 ms | p50 ms | p90 ms | mean ms | ms of pooled ITL |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, v in cg["classes"].items():
        out.append(f"| {k} | {v['n']} | {f1(v['share_of_gaps'], 4)} | {f1(v['share_of_decode_time'], 4)} | {f1(v['p10'])} | "
                   f"{f1(v['p50'])} | {f1(v['p90'])} | {f1(v['mean'])} | {f1(v['ms_per_token_of_all'], 2)} |")
    return "\n".join(out)


def itl_budget(events, start, end, records=None, acceptance=None, verify_rows=6, stall_ms=1000.0, host_factor=2.0,
               peer_tol_s=0.02, lag=ROUND_LAG, fit_max_ms=3000.0, fit_bin=4096, predict_tokens=(8192, 16384, 32768),
               long_gap_ms=250.0, scales=()):
    """The round budget of [start, end) and the ITL it rebuilds (ITL_BUDGET_RULE). records: aiperf_chunk_records;
    scales: (label, decode factor, mixed factor) what-ifs, each request's chunk gaps of a class times its factor (a
    prediction at the same rounds and cadence, e.g. another build's round times over this one's);
    with records also chunk_gaps (gaps classed by length, as for an engine without rounds)."""
    import bisect
    rounds = dp_rounds(events, peer_tol_s, lag)
    starts = [r["ts"] for r in rounds]
    sel = [i for i, r in enumerate(rounds) if start <= r["ts"] < end and r["ms"] is not None]
    ranks = sorted({k for i in sel for k in rounds[i]["lines"]})
    span = end - start
    mixed = {i for i in sel if any(e["kind"] != "Decode" for e in rounds[i]["lines"].values())}
    ms_of = {i: rounds[i]["ms"] for i in sel}
    dec_ms = [ms_of[i] for i in sel if i not in mixed]
    mix_ms = [ms_of[i] for i in sel if i in mixed]
    dec_med = percentile(dec_ms, .5) or 0.0
    covered = sum(ms_of.values()) / 1e3

    def cls(ms_list):
        s = sum(ms_list) / 1e3
        return dict(_stats_ms(ms_list), per_s=len(ms_list) / span, s=s, share=s / span)

    host = [m for m in dec_ms if m >= host_factor * dec_med]
    budget = {"window_s": span, "rounds": len(sel), "rounds_per_s": len(sel) / span, "covered_s": covered,
              "outside_rounds_s": span - covered, "mean_round_ms": 1e3 * covered / len(sel) if sel else None,
              "decode_only": cls(dec_ms), "mixed": cls(mix_ms),
              "stall": {"stall_ms": stall_ms,
                        "mixed": {"n": sum(1 for m in mix_ms if m >= stall_ms),
                                  "s": sum(m for m in mix_ms if m >= stall_ms) / 1e3},
                        "decode_only": {"n": sum(1 for m in dec_ms if m >= stall_ms),
                                        "s": sum(m for m in dec_ms if m >= stall_ms) / 1e3}},
              "host_gaps": {"factor": host_factor, "decode_median_ms": dec_med, "n": len(host),
                            "s": sum(host) / 1e3, "excess_s": sum(m - dec_med for m in host) / 1e3,
                            "max_ms": max(host) if host else None}}
    # lockstep: dispatch spread within a round and each rank's own gap
    pos = {}
    for i, r in enumerate(rounds):
        for k, e in r["lines"].items():
            pos[(k, i)] = e["ts"]
    present = collections.Counter(len(rounds[i]["lines"]) for i in sel)
    spread = {True: [], False: []}
    own_spread = {True: [], False: []}
    own = {k: {"decode-only": [], "peer-held": [], "own-extend": []} for k in ranks}
    light_heavy = {"light": [], "heavy": [], "rounds": 0}
    for i in sel:
        L = rounds[i]["lines"]
        m = i in mixed
        spread[m].append(1e3 * (max(e["ts"] for e in L.values()) - min(e["ts"] for e in L.values())))
        gaps = {}
        for k in L:
            a, b = pos.get((k, i + lag)), pos.get((k, i + lag + 1))
            if a is not None and b is not None:
                gaps[k] = 1e3 * (b - a)
        if len(gaps) > 1:
            own_spread[m].append(max(gaps.values()) - min(gaps.values()))
        for k, e in L.items():
            if k not in gaps:
                continue
            kind = "own-extend" if e["kind"] != "Decode" else ("peer-held" if m else "decode-only")
            own[k][kind].append(gaps[k])
        if m and len(L) == len(ranks):
            toks = {k: line_prompt_tokens(e, verify_rows) for k, e in L.items()}
            hi, lo = max(toks, key=toks.get), min(toks, key=toks.get)
            if toks[lo] <= 0.25 * toks[hi] and hi in gaps and lo in gaps:
                light_heavy["rounds"] += 1
                light_heavy["light"].append(gaps[lo])
                light_heavy["heavy"].append(gaps[hi])
    lockstep = {"ranks_per_round": dict(sorted(present.items())),
                "dispatch_spread_ms": {"mixed": _stats_ms(spread[True]), "decode_only": _stats_ms(spread[False])},
                "own_gap_spread_ms": {"mixed": _stats_ms(own_spread[True]), "decode_only": _stats_ms(own_spread[False])},
                "unbalanced_mixed_rounds": {"rounds": light_heavy["rounds"],
                                            "light_rank_own_gap_ms": _stats_ms(light_heavy["light"]),
                                            "heavy_rank_own_gap_ms": _stats_ms(light_heavy["heavy"])}}
    # per rank
    per_rank = {}
    for k in ranks:
        groups = {"decode-only": [], "peer-held": [], "own-extend": [], "absent": []}
        running, mix_rows, acc = [], [], []
        for i in sel:
            e = rounds[i]["lines"].get(k)
            if e is None:
                groups["absent"].append(ms_of[i])
                continue
            groups["own-extend" if e["kind"] != "Decode" else ("peer-held" if i in mixed else "decode-only")].append(
                ms_of[i])
            if e["kind"] == "Decode":
                running.append(e.get("running") or 0)
                if e.get("avg_accept_len") and (e.get("running") or 0) > 0:
                    acc.append((e["avg_accept_len"], e["running"]))
            else:
                mix_rows.append(line_decode_rows(e))
        wsum = sum(w for _, w in acc)
        per_rank[str(k)] = {
            **{g: cls(v) for g, v in groups.items()},
            "own_gap_ms": {g: _stats_ms(v) for g, v in own[k].items()},
            "decode_batch": dict(_stats_ms([float(x) for x in running]), max=max(running) if running else None),
            "mix_decode_rows": _stats_ms([float(x) for x in mix_rows]),
            "decode_line_acceptance": (sum(a * w for a, w in acc) / wsum) if wsum else None}
    # Mix-round time against prompt tokens
    xs, xsum, ys = [], [], []
    for i in sorted(mixed):
        if ms_of[i] < fit_max_ms:
            toks = [line_prompt_tokens(e, verify_rows) for e in rounds[i]["lines"].values()]
            xs.append(max(toks))
            xsum.append(sum(toks))
            ys.append(ms_of[i])
    nr = max(len(ranks), 1)
    fit = {"fit_max_ms": fit_max_ms, "decode_only_median_ms": dec_med, "ranks": nr}
    for key, xv, width in (("by_max", xs, fit_bin), ("by_sum", xsum, fit_bin * nr)):
        f = _line_fit(xv, ys)
        bins = collections.defaultdict(list)
        for x, y in zip(xv, ys):
            bins[int(x // width)].append(y)
        f["x"] = ("the largest rank's prompt tokens in the round" if key == "by_max"
                  else "the round's prompt tokens summed over its ranks")
        f["bins"] = [{"lo": b * width, "hi": (b + 1) * width, **_stats_ms(v)} for b, v in sorted(bins.items())]
        # a step budget of T tokens a rank with every rank full: T (by_max) or T x ranks (by_sum)
        f["predicted_ms"] = {str(t): (f["a"] + f["b"] * t * (1 if key == "by_max" else nr)) if f["b"] is not None
                             else None for t in predict_tokens}
        fit[key] = f
    res = {"rule": ITL_BUDGET_RULE, "window": [start, end], "ranks": ranks, "verify_rows": verify_rows,
           "budget": budget, "lockstep": lockstep, "per_rank": per_rank, "mix_fit": fit}
    if acceptance is None:
        ws = [(v["decode_line_acceptance"], v["decode_batch"]["n"]) for v in per_rank.values()
              if v["decode_line_acceptance"]]
        acceptance = sum(a * n for a, n in ws) / sum(n for _, n in ws) if ws else None
        acc_source = "Decode lines (running-weighted avg_accept_len)"
    else:
        acc_source = "given"
    A = acceptance
    itl = {"acceptance": A, "acceptance_source": acc_source}
    if A:
        n = len(sel) or 1
        itl["rebuilt_mean_itl_ms"] = budget["mean_round_ms"] / A if budget["mean_round_ms"] else None
        itl["rebuilt_parts_ms"] = {"decode_only": budget["decode_only"]["s"] * 1e3 / n / A,
                                   "mixed": budget["mixed"]["s"] * 1e3 / n / A}
        itl["rebuilt_no_mix_ms"] = dec_med / A
    res["itl"] = itl
    if records is None:
        return res
    # per request: rounds in the decode window
    sel_ts = [starts[i] for i in sel]
    sel_ms = [ms_of[i] for i in sel]
    sel_mix = [1 if i in mixed else 0 for i in sel]
    cum_ms, cum_mix = [0.0], [0]
    for m, x in zip(sel_ms, sel_mix):
        cum_ms.append(cum_ms[-1] + m)
        cum_mix.append(cum_mix[-1] + x)
    # mixed rounds' run time as a cumulative function of wall time (run interval [start i+lag, start i+lag+1))
    knots_t, knots_v = [], []
    acc_v = 0.0
    for i in sorted(mixed):
        j = i + lag
        if j + 1 >= len(starts):
            continue
        a, b = starts[j], starts[j + 1]
        if knots_t and a < knots_t[-1]:
            a = knots_t[-1]
        if b <= a:
            continue
        knots_t += [a, b]
        knots_v += [acc_v, acc_v + (b - a)]
        acc_v += b - a

    def M(t):
        p = bisect.bisect_right(knots_t, t)
        if p == 0:
            return 0.0
        if p >= len(knots_t):
            return knots_v[-1]
        t0, t1, v0, v1 = knots_t[p - 1], knots_t[p], knots_v[p - 1], knots_v[p]
        return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)

    measured, rebuilt, realized, chunks_per_round, mix_rounds, noplain = [], [], [], [], [], []
    gaps = {"mixed": [], "decode": []}
    tokens = {"mixed": 0.0, "decode": 0.0}
    per_req_gaps = []
    for r in records:
        if r["itl_ms"] is None or r["osl"] < 2:
            continue
        t0, t1 = r["start"] + r["ttft_s"], r["end"]
        lo, hi = bisect.bisect_left(sel_ts, t0), bisect.bisect_left(sel_ts, t1)
        nr = hi - lo
        measured.append(r["itl_ms"])
        if nr > 0:
            rebuilt.append((cum_ms[hi] - cum_ms[lo]) / nr / A if A else None)
            mix_rounds.append(cum_mix[hi] - cum_mix[lo])
            if nr >= 10:
                realized.append((r["osl"] - 1) / nr)
                if r["icl_ms"]:
                    chunks_per_round.append(len(r["icl_ms"]) / nr)
        icl = r["icl_ms"]
        if not icl:
            continue
        tpc = (r["osl"] - 1) / len(icl)
        t = t0
        mine = []
        for g in icl:
            b = t + g / 1e3
            kind = "mixed" if (M(b) - M(t)) >= 0.5 * (b - t) and b > t else "decode"
            gaps[kind].append(g)
            tokens[kind] += tpc
            mine.append((kind, g))
            t = b
        per_req_gaps.append((r["osl"] - 1, mine))
    dmed = percentile(gaps["decode"], .5)
    mmed = percentile(gaps["mixed"], .5)
    scales = [scale_factors(sc, dmed, mmed) for sc in scales]
    scaled = {lab: [] for lab, _, _ in scales}
    for toks, mine in per_req_gaps:
        if dmed is not None:  # without a decode gap there is no decode median to put the mixed gaps at
            noplain.append(sum(g if k == "decode" else dmed for k, g in mine) / toks)
        for lab, fd, fm in scales:
            scaled[lab].append(sum(g * (fd if k == "decode" else fm) for k, g in mine) / toks)
    rebuilt = [x for x in rebuilt if x is not None]
    nall = len(gaps["mixed"]) + len(gaps["decode"])
    sall = sum(gaps["mixed"]) + sum(gaps["decode"])
    itl.update({
        "requests": len(measured),
        "aiperf_itl_ms": _stats_ms(measured),
        "aiperf_p90_interactivity": 1e3 / percentile(measured, .9) if measured else None,
        "rebuilt_request_itl_ms": _stats_ms(rebuilt),
        "rebuilt_p90_interactivity": 1e3 / percentile(rebuilt, .9) if rebuilt else None,
        "realized_tokens_per_round": _stats_ms(realized),
        "chunks_per_round": _stats_ms(chunks_per_round),
        "mix_rounds_per_request": dict(_stats_ms([float(x) for x in mix_rounds]),
                                       share_with_one_or_more=(sum(1 for x in mix_rounds if x) / len(mix_rounds))
                                       if mix_rounds else None),
        "chunk_gaps": {k: dict(_stats_ms(v), share_of_gaps=len(v) / nall if nall else None,
                               share_of_decode_time=sum(v) / sall if sall else None,
                               ms_per_token=(sum(v) / tokens[k]) if tokens[k] else None)
                       for k, v in gaps.items()},
        "no_mix_prediction_itl_ms": _stats_ms(noplain),
        "no_mix_prediction_p90_interactivity": 1e3 / percentile(noplain, .9) if noplain else None})
    itl["scaled_predictions"] = {lab: dict(_stats_ms(scaled[lab]), decode_factor=fd, mixed_factor=fm,
                                           p90_interactivity=1e3 / percentile(scaled[lab], .9) if scaled[lab] else None)
                                 for lab, fd, fm in scales}
    res["chunk_gaps"] = chunk_gaps(records, long_gap_ms)
    return res


def render_itl_budget(res, name=""):
    out = []
    f1 = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    b = res["budget"]
    out.append(f"## {name} itl-budget: window {b['window_s']:.1f} s, {b['rounds']} rounds ({b['rounds_per_s']:.3f}/s), "
               f"mean round {f1(b['mean_round_ms'])} ms, outside rounds {b['outside_rounds_s']:.2f} s")
    out.append("| class | rounds | per s | p10 ms | p50 ms | p90 ms | mean ms | s | share of window |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for c in ("decode_only", "mixed"):
        v = b[c]
        out.append(f"| {c} | {v['n']} | {v['per_s']:.3f} | {f1(v['p10'])} | {f1(v['p50'])} | {f1(v['p90'])} | "
                   f"{f1(v['mean'])} | {v['s']:.1f} | {v['share']:.4f} |")
    st, hg = b["stall"], b["host_gaps"]
    out.append(f"stalls >= {st['stall_ms']:g} ms: mixed {st['mixed']['n']} ({st['mixed']['s']:.1f} s), decode-only "
               f"{st['decode_only']['n']} ({st['decode_only']['s']:.1f} s); host gaps (decode-only >= {hg['factor']:g} x "
               f"{hg['decode_median_ms']:.1f} ms): {hg['n']} ({hg['s']:.1f} s, excess {hg['excess_s']:.1f} s, max "
               f"{f1(hg['max_ms'])} ms)")
    ls = res["lockstep"]
    out.append(f"lockstep: ranks per round {ls['ranks_per_round']}; dispatch spread ms p50/p90 mixed "
               f"{f1(ls['dispatch_spread_ms']['mixed']['p50'], 2)}/{f1(ls['dispatch_spread_ms']['mixed']['p90'], 2)}, "
               f"decode-only {f1(ls['dispatch_spread_ms']['decode_only']['p50'], 2)}/"
               f"{f1(ls['dispatch_spread_ms']['decode_only']['p90'], 2)}; own-gap spread across ranks ms p50/p90 mixed "
               f"{f1(ls['own_gap_spread_ms']['mixed']['p50'], 2)}/{f1(ls['own_gap_spread_ms']['mixed']['p90'], 2)}, "
               f"decode-only {f1(ls['own_gap_spread_ms']['decode_only']['p50'], 2)}/"
               f"{f1(ls['own_gap_spread_ms']['decode_only']['p90'], 2)}")
    ub = ls["unbalanced_mixed_rounds"]
    out.append(f"unbalanced mixed rounds (lightest rank <= 1/4 of the heaviest's prompt tokens): {ub['rounds']}; own gap "
               f"p50 light {f1(ub['light_rank_own_gap_ms']['p50'])} ms, heavy {f1(ub['heavy_rank_own_gap_ms']['p50'])} ms")
    out.append("| rank | decode-only n / p50 / p90 ms / share | peer-held n / p50 ms / share | own-extend n / p50 / p90 ms "
               "/ share | absent n | own gap p50 ms: decode-only / peer-held / own-extend | decode batch p50 / p90 / max "
               "| Mix decode rows p50 | Decode-line acceptance |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in res["per_rank"].items():
        d, p, o, g = v["decode-only"], v["peer-held"], v["own-extend"], v["own_gap_ms"]
        db = v["decode_batch"]
        out.append(f"| {k} | {d['n']} / {f1(d['p50'])} / {f1(d['p90'])} / {d['share']:.4f} | {p['n']} / {f1(p['p50'])} / "
                   f"{p['share']:.4f} | {o['n']} / {f1(o['p50'])} / {f1(o['p90'])} / {o['share']:.4f} | "
                   f"{v['absent']['n']} | {f1(g['decode-only']['p50'])} / {f1(g['peer-held']['p50'])} / "
                   f"{f1(g['own-extend']['p50'])} | {f1(db['p50'], 0)} / {f1(db['p90'], 0)} / {db['max']} | "
                   f"{f1(v['mix_decode_rows']['p50'], 0)} | {f1(v['decode_line_acceptance'], 3)} |")
    ft = res["mix_fit"]
    for key in ("by_max", "by_sum"):
        f = ft[key]
        slope = "-" if f["b"] is None else f"{f['b'] * 1e3:.3f}"
        out.append(f"Mix-round fit {key} (rounds below {ft['fit_max_ms']:g} ms, x = {f['x']}): ms = {f1(f['a'])} + "
                   f"{slope} us x tokens, R2 {f1(f['r2'], 3)}, n {f['n']}; predicted ms at a step budget a rank "
                   f"(every rank full) {', '.join(f'{k}: {f1(v)}' for k, v in f['predicted_ms'].items())}; "
                   f"decode-only median {f1(ft['decode_only_median_ms'])}")
        out.append("| prompt tokens | rounds | p10 ms | p50 ms | p90 ms |")
        out.append("|---|---|---|---|---|")
        for x in f["bins"]:
            out.append(f"| [{x['lo']}, {x['hi']}) | {x['n']} | {f1(x['p10'])} | {f1(x['p50'])} | {f1(x['p90'])} |")
    it = res["itl"]
    out.append(f"ITL: acceptance {f1(it['acceptance'], 4)} ({it['acceptance_source']}); rebuilt mean "
               f"{f1(it.get('rebuilt_mean_itl_ms'), 2)} ms = decode-only {f1((it.get('rebuilt_parts_ms') or {}).get('decode_only'), 2)}"
               f" + mixed {f1((it.get('rebuilt_parts_ms') or {}).get('mixed'), 2)}; decode-only median / acceptance "
               f"{f1(it.get('rebuilt_no_mix_ms'), 2)} ms")
    if "requests" in it:
        a, r, n = it["aiperf_itl_ms"], it["rebuilt_request_itl_ms"], it["no_mix_prediction_itl_ms"]
        out.append(f"requests {it['requests']}: AIPerf ITL mean/p50/p90 {f1(a['mean'], 2)}/{f1(a['p50'], 2)}/"
                   f"{f1(a['p90'], 2)} ms (P90 interactivity {f1(it['aiperf_p90_interactivity'], 2)}); rebuilt "
                   f"{f1(r['mean'], 2)}/{f1(r['p50'], 2)}/{f1(r['p90'], 2)} ms ({f1(it['rebuilt_p90_interactivity'], 2)}); "
                   f"no-Mix prediction {f1(n['mean'], 2)}/{f1(n['p50'], 2)}/{f1(n['p90'], 2)} ms "
                   f"({f1(it['no_mix_prediction_p90_interactivity'], 2)})")
        rt, cr, mr = it["realized_tokens_per_round"], it["chunks_per_round"], it["mix_rounds_per_request"]
        out.append(f"realized tokens a round p10/p50/p90 {f1(rt['p10'], 3)}/{f1(rt['p50'], 3)}/{f1(rt['p90'], 3)}; chunks a "
                   f"round p50 {f1(cr['p50'], 3)}; Mix rounds a request mean/p50/p90 {f1(mr['mean'], 2)}/{f1(mr['p50'], 0)}/"
                   f"{f1(mr['p90'], 0)}, share with one or more {f1(mr['share_with_one_or_more'], 4)}")
        out.append("| chunk gap | n | share of gaps | share of decode time | p10 ms | p50 ms | p90 ms | ms a token |")
        out.append("|---|---|---|---|---|---|---|---|")
        for k, v in it["chunk_gaps"].items():
            out.append(f"| {k} | {v['n']} | {f1(v['share_of_gaps'], 4)} | {f1(v['share_of_decode_time'], 4)} | "
                       f"{f1(v['p10'])} | {f1(v['p50'])} | {f1(v['p90'])} | {f1(v['ms_per_token'], 2)} |")
        for lab, v in (it.get("scaled_predictions") or {}).items():
            out.append(f"prediction {lab} (decode gaps x {v['decode_factor']:g}, mixed gaps x {v['mixed_factor']:g}): ITL "
                       f"mean/p50/p90 {f1(v['mean'], 2)}/{f1(v['p50'], 2)}/{f1(v['p90'], 2)} ms, P90 interactivity "
                       f"{f1(v['p90_interactivity'], 2)}")
    if "chunk_gaps" in res:
        out.append(render_chunk_gaps(res["chunk_gaps"], name))
    return "\n".join(out)


def scale_factors(scale, decode_p50, mixed_p50):
    """(label, decode factor, mixed factor) of a what-if: given as numbers, or from another run's JSON (`ref`: an
    itl-budget JSON's chunk-gap medians, decode and mixed, or a chunk_gaps JSON's short and long medians) over this
    window's chunk-gap medians; `which` "decode" scales the decode gaps only (mixed factor 1), "mixed" the mixed gaps
    only (decode factor 1)."""
    label, ref, which = scale
    if not isinstance(ref, dict):
        return scale
    if "itl" in ref:
        od, om = ref["itl"]["chunk_gaps"]["decode"]["p50"], ref["itl"]["chunk_gaps"]["mixed"]["p50"]
    else:
        od, om = ref["classes"]["short"]["p50"], ref["classes"]["long"]["p50"]
    fd = 1.0 if which == "mixed" else od / decode_p50
    fm = 1.0 if which == "decode" else om / mixed_p50
    return label, fd, fm


def parse_scale_gaps(ap, text):
    """LABEL=DECODE:MIXED -> (label, decode factor, mixed factor); argparse error otherwise."""
    label, _, f = text.partition("=")
    try:
        d, m = (float(x) for x in f.split(":"))
    except ValueError:
        ap.error(f"--scale-gaps {text!r}: expected LABEL=DECODE:MIXED")
    if not label or d <= 0 or m <= 0:
        ap.error(f"--scale-gaps {text!r}: expected LABEL=DECODE:MIXED with positive factors")
    return label, d, m


def parse_scale_from(ap, text):
    """LABEL=JSON[:decode|:mixed] -> (label, the JSON, "decode", "mixed" or "both"); argparse error otherwise."""
    import json
    label, _, rest = text.partition("=")
    path, which = rest, "both"
    for suffix in (":decode", ":mixed"):
        if rest.endswith(suffix):
            path, which = rest[: -len(suffix)], suffix[1:]
    if not label or not os.path.exists(path):
        ap.error(f"--scale-from {text!r}: expected LABEL=JSON[:decode|:mixed] with an existing JSON")
    with open(path) as fh:
        return label, json.load(fh), which


def itl_budget_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py itl-budget", description="the inter-token latency a decoding "
                                 "request sees as a budget of attention-DP rounds (itl_budget, ITL_BUDGET_RULE)")
    ap.add_argument("log", nargs="?", help="the TokenSpeed server log (written with --decode-log-interval 1); "
                    "without it only --aiperf's chunk gaps (chunk_gaps), e.g. for an engine without round lines")
    ap.add_argument("--window", help="START,END (ISO 8601; UTC without an offset); needed with LOG")
    ap.add_argument("--aiperf", metavar="PROFILE_EXPORT", help="AIPerf profile_export.jsonl: per-request and per-chunk "
                    "ITL against the rounds")
    ap.add_argument("--long-gap-ms", type=float, default=250.0, help="chunk_gaps: a gap of this many ms or more is long")
    ap.add_argument("--scale-gaps", action="append", default=[], metavar="LABEL=DECODE:MIXED",
                    help="a what-if (prediction): each request's decode chunk gaps x DECODE and mixed ones x MIXED "
                         "(repeatable)")
    ap.add_argument("--scale-from", action="append", default=[], metavar="LABEL=JSON[:decode|:mixed]",
                    help="a what-if (prediction) whose factors are another run's chunk-gap medians (an itl-budget "
                         "--out-json: decode, mixed; a chunk-gaps-only --out-json: short, long) over this window's; "
                         ":decode scales the decode gaps only, :mixed the mixed ones only (repeatable)")
    ap.add_argument("--acceptance", type=float, help="tokens a decoding request gets a round (default: the Decode "
                    "lines' running-weighted avg_accept_len)")
    ap.add_argument("--verify-rows", type=int, default=6)
    ap.add_argument("--stall-ms", type=float, default=1000.0)
    ap.add_argument("--host-factor", type=float, default=2.0)
    ap.add_argument("--peer-tol-ms", type=float, default=20.0)
    ap.add_argument("--fit-max-ms", type=float, default=3000.0)
    ap.add_argument("--decode-fit-max-ms", type=float, metavar="MS",
                    help="--timeline: the decode-only round-level fits' own bound in place of --fit-max-ms (e.g. 60: "
                         "the host-gap passes left out of the decode-only fits, every Mix pass kept in the Mix fits)")
    ap.add_argument("--fit-bin", type=int, default=4096)
    ap.add_argument("--predict-tokens", default="8192,16384,32768")
    ap.add_argument("--name", default="")
    ap.add_argument("--timeline", action="store_true",
                    help="also the window's passes per kind and per rank (pass_timeline, PASS_TIMELINE_RULE: kinds, "
                         "lengths with p99, cadence, carried work, per-rank fits with residuals, dispatch skew, the "
                         "imbalance estimate and the pooled ms per output token reconciled with --aiperf) and, with "
                         "--aiperf, what the stream chunks carry (chunk_detail: tokens a chunk, chunks a decode second, "
                         "gaps by length); without LOG only the latter")
    ap.add_argument("--carried-view", action="store_true",
                    help="with --timeline: also the passes as a decoding request carries them (carried_view, "
                         "CARRIED_VIEW_RULE: time-weighted rows, the ranks' balance, the extend passes' prompt tokens "
                         "against their rows and spacing, and the extend passes by token and row bins)")
    ap.add_argument("--hold-replay", metavar="LABEL=MS[@FLOOR][/ALPHA[:KEEP][<TOKENS]]", action="append", default=[],
                    help="with --carried-view: the Mix intervals replayed under the prefill-delay gate held MS ms "
                         "(--prefill-hold-ms), never before FLOOR rounds (default --hold-floor), against the count "
                         "gate (hold_replay, HOLD_REPLAY_RULE); MS 'match': the hold whose mean interval is the count "
                         "gate's; 'count': the count gate at FLOOR; 'cost': vLLM's cost-based prefill hold "
                         "(--hold-cost-weight, --hold-cost-max-wait, --hold-cost-model); /ALPHA: each rank's prompt "
                         "chunk capped at ALPHA x the round's mean chunk, the rest carried (per-rank queue, "
                         "QUEUE_REPLAY_RULE), never below what it has carried KEEP extend passes; <TOKENS: the cap only "
                         "in a pass whose summed tokens the ranks would run are below TOKENS (a cap in light rounds "
                         "only); repeatable. Needs --hold-mix-slope and --acceptance")
    ap.add_argument("--hold-max-slope", type=float, default=0.0, metavar="US",
                    help="--hold-replay: the extend pass's us a busiest-rank prompt token (e.g. the by-max Mix fit's "
                         "slope), added to --hold-mix-slope's term (QUEUE_REPLAY_RULE; turns on the per-rank queue); "
                         "with it --hold-mix-slope may be 0")
    ap.add_argument("--hold-cost-weight", type=float,
                    help="required for a cost replay: vLLM's --prefill-hold-ttft-weight")
    ap.add_argument("--hold-cost-max-wait", type=float,
                    help="required for a cost replay: vLLM's --prefill-hold-max-wait in seconds")
    ap.add_argument("--hold-cost-model", metavar="F,A,B",
                    help="--hold-replay cost: the extend pass's extra ms over a decode-only pass, F + A x busiest-rank "
                         "ktok + B x summed ktok (default: the window's non-negative least-squares fit)")
    ap.add_argument("--hold-floor", type=int, default=14,
                    help="--hold-replay: the count gate's rounds between windows (--prefill-attempt-interval with "
                         "--prefill-any-attempt-interval equal and --prefill-single-round), default 14")
    ap.add_argument("--hold-mix-slope", metavar="US[,US...]",
                    help="--hold-replay: the extend pass's us a summed prompt token (e.g. the Mix fit's slope); "
                         "several, comma-separated, give one replay each")
    ap.add_argument("--hold-cap", type=int, default=262144,
                    help="--hold-replay: the most summed prompt tokens an extend pass takes (ranks x the per-rank "
                         "budget, default 8 x 32768)")
    ap.add_argument("--chunk-split", metavar="LABEL=JSON", action="append", default=[],
                    help="with --aiperf: this run's pooled ITL minus another run's (an itl-budget --out-json with "
                         "chunk_gaps at the same --long-gap-ms, e.g. another engine's from --aiperf alone) split into "
                         "short-gap length, long-gap length, long-gap share and tokens a chunk (chunk_split, "
                         "CHUNK_SPLIT_RULE); repeatable: one split per reference and their mean (split_mean)")
    ap.add_argument("--step-split", metavar="LABEL=JSON", action="append", default=[],
                    help="with LOG and --timeline: this run's pooled ms per output token, rebuilt from its passes, "
                         "minus a vLLM run's rebuilt from its DP steps (a batch_log.py vllm-steps --dp-steps "
                         "--acceptance A --json) or another TokenSpeed run's rebuilt from its passes (its itl-budget "
                         "--timeline --out-json), split into decode-only pass length (at equal rows, the rows carried, "
                         "the rest), Mix pass length (at equal summed prompt tokens, the tokens carried, the rest), "
                         "the Mix passes' share of decode rows (cadence) and acceptance, with the cadence, edges and "
                         "gaps beside it (step_split, STEP_SPLIT_RULE); repeatable: one split per reference and "
                         "their mean (split_mean)")
    ap.add_argument("--step-split-pool", metavar="NAME=[LABEL=]JSON,[LABEL=]JSON[,...]", action="append", default=[],
                    help="with LOG and --timeline: this run's decode-only and Mix pass lengths at equal work against "
                         "the mean of several other TokenSpeed runs' (their itl-budget --timeline --out-json, e.g. a "
                         "configuration's repeats), every run's fit read at this run's x, with the references' sd and "
                         "SE = sd sqrt(1 + 1/n) (step_split_pool, STEP_SPLIT_POOL_RULE); repeatable")
    ap.add_argument("--band", metavar="LO,HI",
                    help="with --aiperf: each request's ITL split into its short- and long-gap time, over every request "
                         "and over the requests whose ITL lies between the LO and HI quantiles (e.g. 0.85,0.95 around "
                         "the p90), with what those requests are (itl_band, ITL_BAND_RULE); with --chunk-split against a "
                         "reference that has one too, the ITL p90 difference split (band_split, BAND_SPLIT_RULE)")
    ap.add_argument("--step-split-model", default="sum", choices=("sum", "max", "both"),
                    help="--step-split: the fits each length term is split by: summed work (sum, default), the largest "
                         "rank's (max: STEP_SPLIT_MAX_RULE; kept as step_split_max) or both; with --chunk-split and "
                         "--band, each such split also splits the client's gap-length terms (length_parts)")
    ap.add_argument("--predict", metavar="LABEL=K:V[,K:V...]", action="append", default=[],
                    help="with LOG, --timeline and --carried-view: a change's predicted pooled ITL, ITL p90 (with --band) "
                         "and total tok/s/GPU ratio (with --predict-cycle), the extend pass held fixed (A) and following "
                         "its load (B) (closed_loop_predict, CLOSED_LOOP_PREDICT_RULE); K: d (ms added to a decode-only "
                         "pass), a (ms added to the extend fit's intercept), b (the extend fit's slope, ms a largest-rank "
                         "token), phi (largest rank's prompt tokens over the mean), n_between (decode-only passes between "
                         "extend passes), interval_s (the extend passes' spacing); repeatable")
    ap.add_argument("--predict-cycle", metavar="TTFT_S,DECODE_S,PAUSE_S",
                    help="--predict: the request cycle's TTFT, decode and pause seconds (request_times.py's "
                         "throughput split cycle) for the total tok/s/GPU ratio")
    ap.add_argument("--predict-budget", type=int, default=32768,
                    help="--predict: a rank's prompt-token budget a pass (default 32768), above which Tmax is flagged")
    ap.add_argument("--split-json", metavar="FILE",
                    help="--chunk-split / --step-split: the splits and their means as JSON (batch_log.py split-mean "
                         "averages such files, e.g. over hours)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--out-json")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if a.chunk_split and (not a.aiperf or any("=" not in x for x in a.chunk_split)):
        ap.error("--chunk-split LABEL=JSON needs --aiperf")
    predicts = []
    for x in a.predict:
        lab, sep, body = x.partition("=")
        try:
            if not sep or not lab or not body:
                raise ValueError
            spec = {kk: (vv if vv == "ref" else float(vv)) for kk, vv in (item.split(":", 1) for item in body.split(","))}
        except ValueError:
            ap.error(f"--predict {x!r}: LABEL=K:V[,K:V...]")
        if set(spec) - {"d", "a", "b", "phi", "n_between", "interval_s", "mix", "rho_x"}:
            ap.error(f"--predict {x!r}: keys d, a, b, phi, n_between, interval_s, mix, rho_x")
        if any(vv == "ref" for vv in spec.values()) and not a.step_split:
            ap.error(f"--predict {x!r}: a value 'ref' needs --step-split (its first reference)")
        if "mix" in spec and spec["mix"] != "ref":
            ap.error(f"--predict {x!r}: mix takes only 'ref'")
        if a.log is None or not a.timeline or not a.carried_view:
            ap.error("--predict needs LOG, --timeline and --carried-view")
        predicts.append((lab, spec))
    pcycle = None
    if a.predict_cycle:
        try:
            pcycle = tuple(float(v) for v in a.predict_cycle.split(","))
            if len(pcycle) != 3:
                raise ValueError
        except ValueError:
            ap.error("--predict-cycle TTFT_S,DECODE_S,PAUSE_S")
    band = None
    if a.band is not None:
        try:
            band = tuple(float(x) for x in a.band.split(","))
            if len(band) != 2 or not 0.0 <= band[0] < band[1] <= 1.0:
                raise ValueError
        except ValueError:
            ap.error("--band LO,HI: two quantiles, 0 <= LO < HI <= 1")
        if not a.aiperf:
            ap.error("--band needs --aiperf")
    if a.step_split and (a.log is None or not a.timeline or any("=" not in x for x in a.step_split)):
        ap.error("--step-split LABEL=JSON needs LOG and --timeline")
    pools = []
    for x in a.step_split_pool:
        pname, sep, items = x.partition("=")
        paths = [p for p in items.split(",") if p]
        if a.log is None or not a.timeline or not sep or not pname or not paths:
            ap.error("--step-split-pool NAME=JSON,JSON[,...] needs LOG and --timeline")
        pools.append((pname, paths))
    hold = None
    if a.hold_replay:
        if not a.carried_view or a.hold_mix_slope is None or a.acceptance is None or a.hold_floor < 1:
            ap.error("--hold-replay needs --carried-view, --hold-mix-slope, --acceptance and --hold-floor >= 1")
        holds = []
        for item in a.hold_replay:
            lab, sep, val = item.partition("=")
            val, sl, al = val.partition("/")
            al, lt, lv = al.partition("<")
            ms, at, fl = val.partition("@")
            try:
                if not sep or not lab:
                    raise ValueError
                hv = (ms if ms in ("match", "cost") else None if ms == "count" else float(ms))
                al, kc, kp = al.partition(":")
                if lt and not sl:
                    raise ValueError
                holds.append((lab, hv, int(fl) if at else None, float(al) if sl else None, int(kp) if kc else None,
                              int(lv) if lt else None))
            except ValueError:
                ap.error(f"--hold-replay {item!r}: LABEL=MS[@FLOOR][/ALPHA[:KEEP][<TOKENS]] (MS a number, match, count "
                         "or cost)")
            if ((isinstance(holds[-1][1], float) and holds[-1][1] < 0) or (holds[-1][2] is not None and holds[-1][2] < 1)
                    or (holds[-1][3] is not None and holds[-1][3] < 1) or (holds[-1][4] is not None and holds[-1][4] < 1)
                    or (holds[-1][4] is not None and holds[-1][3] is None)
                    or (holds[-1][5] is not None and holds[-1][5] < 1)):
                ap.error(f"--hold-replay {item!r}: MS >= 0, FLOOR >= 1, ALPHA >= 1, KEEP >= 1 (with ALPHA), TOKENS >= 1")
        try:
            slopes = [float(x) for x in a.hold_mix_slope.split(",")]
        except ValueError:
            ap.error("--hold-mix-slope: US[,US...]")
        if any(x < 0 or (x == 0 and a.hold_max_slope <= 0) for x in slopes) or a.hold_max_slope < 0:
            ap.error("--hold-mix-slope: each US above 0 (or 0 with --hold-max-slope above 0)")
        cmodel = None
        if a.hold_cost_model:
            try:
                cmodel = tuple(float(x) for x in a.hold_cost_model.split(","))
                if len(cmodel) != 3 or min(cmodel) < 0:
                    raise ValueError
            except ValueError:
                ap.error("--hold-cost-model F,A,B: three numbers >= 0")
        cost = {"weight": a.hold_cost_weight, "max_wait_s": a.hold_cost_max_wait, "model": cmodel}
        if any(h[1] == "cost" for h in holds):
            try:
                _require_hold_cost(cost)
            except ValueError as e:
                ap.error(str(e))
        if any(v is not None and v <= 0 for v in (a.hold_cost_weight, a.hold_cost_max_wait)):
            ap.error("--hold-cost-weight and --hold-cost-max-wait: above 0")
        hold = [{"holds": holds, "floor": a.hold_floor, "mix_slope_ms": x / 1e3, "acceptance": a.acceptance,
                 "cap": a.hold_cap, "max_slope_ms": a.hold_max_slope / 1e3, "verify_rows": a.verify_rows,
                 "cost": cost} for x in slopes]
    records = aiperf_chunk_records(a.aiperf) if a.aiperf else None
    if a.log is None:
        if records is None:
            ap.error("give LOG --window, or --aiperf alone")
        res = chunk_gaps(records, a.long_gap_ms)
        text = render_chunk_gaps(res, a.name)
        if a.timeline:
            res["chunk_detail"] = chunk_detail(records)
            text += "\n\n" + render_chunk_detail(res["chunk_detail"], a.name)
    else:
        if not a.window:
            ap.error("LOG needs --window")
        apply_record_time_zone(a, [a.log])
        _, start, end = closed_window(ap, "itl=" + a.window)
        events = engine_events(a, [a.log])
        res = itl_budget(events, start, end, records, a.acceptance, a.verify_rows, a.stall_ms,
                         a.host_factor, a.peer_tol_ms / 1e3, fit_max_ms=a.fit_max_ms, fit_bin=a.fit_bin,
                         predict_tokens=tuple(int(x) for x in a.predict_tokens.split(",")), long_gap_ms=a.long_gap_ms,
                         scales=tuple(parse_scale_gaps(ap, x) for x in a.scale_gaps)
                         + tuple(parse_scale_from(ap, x) for x in a.scale_from))
        text = render_itl_budget(res, a.name)
        if a.timeline:
            res["timeline"] = pass_timeline(events, start, end, a.verify_rows, a.acceptance,
                                            a.peer_tol_ms / 1e3, host_factor=a.host_factor, stall_ms=a.stall_ms,
                                            fit_max_ms=a.fit_max_ms, records=records, carried=a.carried_view,
                                            hold=hold, decode_fit_max_ms=a.decode_fit_max_ms)
            text += "\n\n" + render_pass_timeline(res["timeline"], a.name)
            if a.carried_view:
                text += "\n\n" + render_carried_view(res["timeline"]["summary"]["carried_view"], a.name)
            for hr in res["timeline"]["summary"]["carried_view"]["hold_replay"] if hold else []:
                text += "\n\n" + render_hold_replay(hr, a.name)
            if records is not None:
                res["chunk_detail"] = chunk_detail(records)
                text += "\n\n" + render_chunk_detail(res["chunk_detail"], a.name)
    if band is not None:
        res["itl_band"] = itl_band(records, a.long_gap_ms, band[0], band[1])
        text += "\n\n" + render_itl_band(res["itl_band"], a.name)
        if hold and a.log is not None and a.timeline:
            # each replayed cadence's ITL p90 by the band identity, rendered again with it
            for hr in res["timeline"]["summary"]["carried_view"]["hold_replay"]:
                text += "\n\n" + render_hold_replay(hold_replay_band(hr, res["itl_band"]), a.name + " (with ITL p90)")
    splits = {}
    for x in a.chunk_split:
        lab, path = x.split("=", 1)
        with open(path) as fh:
            ref = json.load(fh)
        cs = chunk_split(res.get("chunk_gaps") or res, ref.get("chunk_gaps") or ref, lab)
        splits.setdefault("chunk_split", []).append(cs)
        text += "\n\n" + render_chunk_split(cs, a.name)
        if band is not None and ref.get("itl_band"):
            try:
                cs["band_split"] = band_split(res["itl_band"], ref["itl_band"], lab)
            except ValueError as e:
                ap.error(str(e))
    models = ("sum", "max") if a.step_split_model == "both" else (a.step_split_model,)
    for x in a.step_split:
        lab, path = x.split("=", 1)
        with open(path) as fh:
            ref = json.load(fh)
        for model in models:
            ss = step_split(res["timeline"], ref[0] if isinstance(ref, list) else ref, lab, model)
            splits.setdefault("step_split" if model == "sum" else "step_split_max", []).append(ss)
            text += "\n\n" + render_step_split(ss, a.name)
    # the client's gap-length terms split as the step splits split the pass lengths (one --step-split reference)
    if a.step_split and splits.get("chunk_split"):
        for cs in splits["chunk_split"]:
            # each model's step split against the reference of the same label (else that model's first)
            sss = [next((x for x in splits.get(k, []) if x["ref"] == cs["ref"]), splits[k][0])
                   for k in ("step_split", "step_split_max") if splits.get(k)]
            s0, _, _, k0, _ = _chunk_terms(res.get("chunk_gaps") or res)
            cs["length_parts"] = [length_parts(cs, s0, k0, ss, "ms_per_token") for ss in sss]
            text += "\n\n" + render_length_parts(cs["length_parts"], f"{a.name} pooled ITL against {cs['ref']}")
            if cs.get("band_split"):
                bs = cs["band_split"]
                bs["length_parts"] = [length_parts(bs, bs["this_s"], bs["this_k"], ss, "ms") for ss in sss]
    for cs in splits.get("chunk_split", []):
        if cs.get("band_split"):
            text += "\n\n" + render_band_split(cs["band_split"], a.name)
    for lab, spec in predicts:
        if any(vv == "ref" for vv in spec.values()):
            with open(a.step_split[0].split("=", 1)[1]) as fh:
                ref0 = json.load(fh)
            sx = step_split(res["timeline"], ref0[0] if isinstance(ref0, list) else ref0, "ref", "max")
            try:
                spec = resolve_predict_ref(spec, res["timeline"], ref0[0] if isinstance(ref0, list) else ref0, sx)
            except (KeyError, TypeError, ZeroDivisionError) as e:
                ap.error(f"--predict {lab}: the reference lacks {e}")
        cp = closed_loop_predict(res["timeline"], spec, res.get("itl_band"), pcycle, a.predict_budget, lab)
        res.setdefault("closed_loop_predict", []).append(cp)
        text += "\n\n" + render_closed_loop_predict(cp, a.name)
    for pname, paths in pools:
        refs = []
        for item in paths:
            lab, path = item.split("=", 1) if "=" in item else (os.path.basename(item).removesuffix(".json"), item)
            with open(path) as fh:
                refs.append((lab, json.load(fh)))
        try:
            sp = step_split_pool(res["timeline"], refs, pname)
        except ValueError as e:
            ap.error(str(e))
        res.setdefault("step_split_pool", []).append(sp)
        text += "\n\n" + render_step_split_pool(sp, a.name)
    if splits:
        # one --chunk-split keeps its result where it was (res["chunk_split"], a dict)
        if "chunk_split" in splits:
            res["chunk_split"] = splits["chunk_split"][0] if len(splits["chunk_split"]) == 1 else splits["chunk_split"]
        if "step_split" in splits:
            res["step_split"] = splits["step_split"]
        if "step_split_max" in splits:
            res["step_split_max"] = splits["step_split_max"]
        means = {k: split_mean(v) for k, v in splits.items() if len(v) > 1}
        for k, m in means.items():
            text += "\n\n" + render_split_mean(m, f"{a.name} {k}")
        if a.split_json:
            with open(a.split_json, "w") as fh:
                json.dump({"name": a.name, "splits": splits, "means": means}, fh, indent=1)
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1) if a.json else text)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# itl-budget --timeline: the window's passes per kind and per attention-DP rank

PASS_TIMELINE_RULE = (
    "Passes are dp_rounds timed at ROUND_LAG (round i runs from the dispatch of round i+lag to that of round i+lag+1; "
    "exact only at --decode-log-interval 1; a line is written at dispatch, so a round's time holds its GPU time and any "
    "host time before the next dispatch, which the log cannot separate). Kinds: mix (some rank extends and some rank "
    "has decode rows), prefill-only (some rank extends, no rank has decode rows), decode-only (every line Decode). A "
    "rank's own kind of a round: own-extend (its line Prefill/Mix), peer-held (its line Decode in an extend round), "
    "decode-only, absent (no line). Carried work: prompt tokens (line_prompt_tokens), new rows (#new-seq), decode rows "
    "(line_decode_rows), the Decode lines' avg_seq_len (context) and avg_accept_len (decode-row weighted). Cadence: "
    "decode-only rounds between consecutive extend rounds and the seconds between their dispatches (window), and "
    "between a rank's own extends. Fits (rounds below --fit-max-ms): least squares of the round time on the rank's "
    "prompt tokens over its own-extend rounds, on the largest and the summed ranks' prompt tokens over extend rounds, "
    "and of the decode-only round time on the rank's, the largest and the summed decode rows, each with residual rms "
    "and p10/p50/p90 (residual = measured - fitted). Skew: each line's dispatch offset after its round's first line, "
    "the rank last to dispatch (ties count for each), the rank holding the most prompt tokens (extend rounds) or decode "
    "rows (decode-only rounds), and the imbalance cost estimate: the by-max fit's slope x (max - mean over ranks), "
    "summed over rounds (an inference: the time the round would lose were the work spread evenly, at the fitted cost). "
    "Reconciliation: predicted pooled decode ms per output token = sum(ms x R) / (A x sum(R)), R a round's decode rows "
    "summed over its ranks (each decoding request waits the whole round for A tokens), A the acceptance, and each "
    "kind's part of it; with --aiperf, the profiling records' (without error, OSL >= 2) measured pooled "
    "sum(end - start - TTFT) / sum(OSL - 1), the rounds dispatched in each record's decode window [start + TTFT, end) "
    "(their mean time and the realized tokens a round, sum(OSL - 1) / rounds) and the chunks a round.")
CHUNK_EDGES_MS = (0, 20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 250, 400, 500, 550, 600, 650, 700, 1000, 2000)


def _stats99(xs):
    """_stats_ms of xs plus its p99 and max."""
    return dict(_stats_ms(xs), p99=percentile(xs, .99), max=max(xs) if xs else None)


def _fit_resid(xs, ys):
    """_line_fit plus the residuals (y - fitted): rms, p10, p50, p90 and the means of x and y."""
    f = _line_fit(xs, ys)
    f.update(rms=None, res_p10=None, res_p50=None, res_p90=None,
             x_mean=(sum(xs) / len(xs)) if xs else None, y_mean=(sum(ys) / len(ys)) if ys else None)
    if f["b"] is not None:
        res = [y - f["a"] - f["b"] * x for x, y in zip(xs, ys)]
        f.update(rms=math.sqrt(sum(r * r for r in res) / len(res)), res_p10=percentile(res, .1),
                 res_p50=percentile(res, .5), res_p90=percentile(res, .9))
    return f


def chunk_detail(records, edges=CHUNK_EDGES_MS):
    """What an engine's stream chunks carry, from AIPerf records alone (aiperf_chunk_records, OSL >= 2 with
    inter_chunk_latency): tokens after the first chunk, chunks after the first, tokens a chunk (pooled and per request),
    chunks a second of decode (pooled: chunks / the gaps' time), and the gaps by length (EDGES ms bins: count, share of
    gaps, share of gap time)."""
    import bisect
    toks = chunks = 0
    gap_s = 0.0
    tpc = []
    hist_n = [0] * len(edges)
    hist_ms = [0.0] * len(edges)
    for r in records:
        icl = r["icl_ms"]
        if r["osl"] < 2 or not icl:
            continue
        toks += r["osl"] - 1
        chunks += len(icl)
        tpc.append((r["osl"] - 1) / len(icl))
        for g in icl:
            b = max(bisect.bisect_right(edges, g) - 1, 0)
            hist_n[b] += 1
            hist_ms[b] += g
            gap_s += g / 1e3
    tot_ms = sum(hist_ms)
    return {"requests": len(tpc), "tokens_after_first": toks, "chunks_after_first": chunks,
            "tokens_per_chunk_pooled": toks / chunks if chunks else None, "tokens_per_chunk": _stats99(tpc),
            "chunks_per_decode_s": chunks / gap_s if gap_s else None,
            "gap_hist": [{"lo": edges[b], "hi": edges[b + 1] if b + 1 < len(edges) else None, "n": hist_n[b],
                          "share_n": hist_n[b] / chunks if chunks else None,
                          "share_time": hist_ms[b] / tot_ms if tot_ms else None}
                         for b in range(len(edges)) if hist_n[b]]}


CHUNK_SPLIT_RULE = (
    "pooled ITL = sum of chunk gaps / tokens after the first chunk = ((1 - s) x mS + s x mL) / k, with s the long "
    "gaps' share of gaps, mS and mL the short and long gaps' mean ms and k the tokens a chunk (sum(n x mean) / pooled "
    "/ n, so the identity is exact on chunk_gaps' own figures); the difference between this run and REF is split by "
    "substituting REF's terms one at a time in this order: short-gap length (decode-only pass), long-gap length "
    "(prompt-carrying pass), long-gap share (cadence), tokens a chunk (acceptance); 'alone' is each term substituted "
    "by itself into this run's (an arithmetic split, not a measurement).")


def _chunk_terms(cg):
    """(s, mS, mL, k, pooled) of a chunk_gaps result (CHUNK_SPLIT_RULE)."""
    lo, sh = cg["classes"]["long"], cg["classes"]["short"]
    n = lo["n"] + sh["n"]
    tot = (lo["mean"] or 0.0) * lo["n"] + (sh["mean"] or 0.0) * sh["n"]
    pooled = cg["pooled_itl_ms"]
    return lo["n"] / n, sh["mean"] or 0.0, lo["mean"] or 0.0, tot / pooled / n, pooled


def chunk_split(cg, ref, label="ref"):
    """This run's pooled ITL minus REF's (both chunk_gaps results at one --long-gap-ms) split into the four terms of
    CHUNK_SPLIT_RULE."""
    if cg["long_gap_ms"] != ref["long_gap_ms"]:
        raise ValueError("chunk_split: the two results use different --long-gap-ms")
    s0, a0, b0, k0, p0 = _chunk_terms(cg)
    s1, a1, b1, k1, p1 = _chunk_terms(ref)
    P = lambda s, a, b, k: ((1 - s) * a + s * b) / k  # noqa: E731
    steps, cur = [], (s0, a0, b0, k0)
    for name, idx, val in (("short_gap_length", 1, a1), ("long_gap_length", 2, b1), ("long_gap_share", 0, s1),
                           ("tokens_per_chunk", 3, k1)):
        nxt = list(cur)
        nxt[idx] = val
        alone = list((s0, a0, b0, k0))
        alone[idx] = val
        steps.append({"term": name, "this": (s0, a0, b0, k0)[idx], "ref": val,
                      "ms_per_token": P(*cur) - P(*nxt), "alone_ms_per_token": P(s0, a0, b0, k0) - P(*alone)})
        cur = tuple(nxt)
    return {"rule": CHUNK_SPLIT_RULE, "ref": label, "this_pooled_ms": p0, "ref_pooled_ms": p1,
            "difference_ms": p0 - p1, "identity_check_ms": [P(s0, a0, b0, k0), P(s1, a1, b1, k1)], "terms": steps}


def render_chunk_split(cs, name=""):
    out = [f"## {name} pooled ITL against {cs['ref']}: {cs['this_pooled_ms']:.3f} - {cs['ref_pooled_ms']:.3f} = "
           f"{cs['difference_ms']:.3f} ms per token (identity {cs['identity_check_ms'][0]:.3f} / "
           f"{cs['identity_check_ms'][1]:.3f})", "",
           "| term (in substitution order) | this | ref | ms per token | alone |", "|---|---|---|---|---|"]
    for t in cs["terms"]:
        out.append(f"| {t['term']} | {t['this']:.4f} | {t['ref']:.4f} | {t['ms_per_token']:.3f} | "
                   f"{t['alone_ms_per_token']:.3f} |")
    return "\n".join(out)


STEP_SPLIT_RULE = (
    "Both engines' pooled decode ms per output token rebuilt from their own pass records as "
    "P = (s x LM + (1 - s) x LD) / k: s the Mix (vLLM: prompt-carrying) passes' share of the decode rows the passes "
    "carry, LM and LD the Mix and decode-only passes' row-weighted mean ms, k the acceptance (TokenSpeed: --timeline's "
    "reconciliation, s x LM = its Mix part x k; vLLM: vllm-steps --dp-steps' row_weighted_dp_steps, each DP step by "
    "its own kind as TokenSpeed books its rounds, which needs --acceptance). The difference is split by substituting the reference's terms one at a time in this order: "
    "decode-only length (1 - s) x (LD - LD_ref) / k, Mix length s x (LM - LM_ref) / k, the Mix share of rows "
    "(cadence as the requests see it) (s - s_ref) x (LM_ref - LD_ref) / k, acceptance. Each length term is split by "
    "the two engines' own round-level fits (decode-only ms on summed decode rows, Mix ms on summed prompt tokens): "
    "'at equal work' = this run's fit minus the reference's at the reference's x, 'work carried' = this run's "
    "fit at its own x minus at the reference's, 'rest' = the term less both (the fits' residuals as the rows weigh "
    "them); all three in the term's ms per token. x is the kind's decode-row-weighted mean work (sum(x r) / sum(r), "
    "r the pass's summed decode rows; for decode-only passes sum(r^2) / sum(r)), at which a linear fit gives the "
    "row-weighted length the requests see (a record without it: the plain mean, and the row weighting lands in rest). Beside it: each side's measured-minus-rebuilt (this run: "
    "AIPerf's pooled ms per token against the passes; the edges of each request's window and time outside passes), "
    "this run's host-gap excess (inside its decode-only term), the reference's time outside steps, and the cadence: "
    "decode-only passes between Mix passes and seconds between them (this run), DP steps a second, steps between "
    "prompt DP steps and the engines' own prompt spacing (reference). An arithmetic split of two measurements, not a "
    "measurement. With another TokenSpeed run's itl-budget --timeline result as the reference (two builds or settings of "
    "one engine), its s, LM, LD, k, fits and x are read as this run's are, and the cadence beside it is both runs' own.")


STEP_SPLIT_MAX_RULE = (
    "--step-split-model max: the same split with each engine's fits of the pass time on the largest rank's work (decode-"
    "only: its decode rows; Mix / prompt: its prompt tokens; TokenSpeed decode_by_max_rows and extend_by_max_tokens, vLLM "
    "decode_by_max_rows and prompt_by_max_tokens) and x the largest rank's work weighted by the pass's summed decode "
    "rows (sum(Xmax x R) / sum(R)); the step that waits for its slowest rank follows that rank's load.")


def _fit_at(fit, x):
    return None if not fit or x is None or fit.get("a") is None else fit["a"] + fit["b"] * x


def _ts_split_side(tl, model="sum"):
    """One TokenSpeed --timeline result's STEP_SPLIT_RULE terms: the Mix share of decode rows s, the Mix and decode-only
    row-weighted lengths LM and LD, acceptance k, the rebuilt P, the round-level fits and the row-weighted work x (the
    plain mean where a record predates it; xw False then). model "max": the fits on the largest rank's decode rows and
    prompt tokens, and x the largest rank's row-weighted work."""
    rec, summ = tl.get("reconciliation"), tl["summary"]
    if not rec:
        raise ValueError("step_split: needs --timeline's reconciliation")
    k = rec["acceptance"]
    parts = rec["parts_ms_per_token"]
    s = summ["kinds"]["mix"]["n"] * rec["rows_per_round"]["mix"] / rec["decode_rows_summed"]
    cd, cm = summ["carried"]["decode-only"], summ["carried"]["mix"]
    if model == "max":
        return {"s": s, "lm": (parts["mix"] + parts.get("prefill-only", 0.0)) * k / s,
                "ld": parts["decode-only"] * k / (1 - s), "k": k, "p": rec["predicted_pooled_ms_per_token"],
                "fd": summ["fits"]["decode_by_max_rows"], "fm": summ["fits"]["extend_by_max_tokens"],
                "xr": cd.get("decode_rows_max_row_weighted") or cd["decode_rows_max_rank"]["mean"],
                "xt": cm.get("prompt_tokens_max_row_weighted") or cm["prompt_tokens_max_rank"]["mean"],
                "xw": bool(cd.get("decode_rows_max_row_weighted") and cm.get("prompt_tokens_max_row_weighted"))}
    return {"s": s, "lm": (parts["mix"] + parts.get("prefill-only", 0.0)) * k / s,
            "ld": parts["decode-only"] * k / (1 - s), "k": k, "p": rec["predicted_pooled_ms_per_token"],
            "fd": summ["fits"]["decode_by_sum_rows"], "fm": summ["fits"]["extend_by_sum_tokens"],
            "xr": cd.get("decode_rows_sum_row_weighted") or cd["decode_rows_sum"]["mean"],
            "xt": cm.get("prompt_tokens_sum_row_weighted") or cm["prompt_tokens_sum"]["mean"],
            "xw": bool(cd.get("decode_rows_sum_row_weighted") and cm.get("prompt_tokens_sum_row_weighted"))}


def step_split(tl, vs, label="ref", model="sum"):
    """A TokenSpeed --timeline result against a vllm-steps --dp-steps result, or against another TokenSpeed run's
    itl-budget --timeline --out-json (its "timeline"; two builds or settings of one engine), by STEP_SPLIT_RULE; model
    "sum" (the fits on summed decode rows and prompt tokens) or "max" (on the largest rank's: STEP_SPLIT_MAX_RULE)."""
    if model not in ("sum", "max"):
        raise ValueError(f"step_split: model {model!r} is not sum or max")
    rec, summ = tl["reconciliation"], tl["summary"]
    this = _ts_split_side(tl, model)
    k0, s0, lm0, ld0, p0 = this["k"], this["s"], this["lm"], this["ld"], this["p"]
    f0, g0, xr0, xt0 = this["fd"], this["fm"], this["xr"], this["xt"]
    ts_ref = isinstance(vs.get("timeline"), dict) and "reconciliation" in vs["timeline"]
    if ts_ref:
        ref = _ts_split_side(vs["timeline"], model)
        k1, s1, lm1, ld1, p1 = ref["k"], ref["s"], ref["lm"], ref["ld"], ref["p"]
        f1, g1, xr1, xt1 = ref["fd"], ref["fm"], ref["xr"], ref["xt"]
        weighting = "TokenSpeed passes by their own kind (another itl-budget --timeline result)"
        xw = this["xw"] and ref["xw"]
    else:
        dp = vs.get("dp_steps") or {}
        # the DP steps' own kinds (row_weighted_dp_steps), as TokenSpeed's rounds are booked; a record without them:
        # the engines' own kinds (row_weighted_pooled)
        pw = dp.get("row_weighted_dp_steps") or {}
        weighting = "DP steps by their own kind"
        if "per_token" not in pw:
            pw, weighting = dp.get("row_weighted_pooled") or {}, "engine steps by the engine's own kind"
        if not rec or "per_token" not in pw:
            raise ValueError("step_split: needs --timeline's reconciliation and vllm-steps --dp-steps --acceptance, or "
                             "another itl-budget --timeline --out-json")
        k1 = pw["per_token"]["acceptance"]
        s1, lm1, ld1 = pw["prompt"]["row_share"], pw["prompt"]["ms"], pw["decode_only"]["ms"]
        p1 = pw["per_token"]["ms_per_token"]
        # x: the decode-row-weighted mean work (_row_weighted_work, _row_weighted_max), at which a linear fit gives
        # the row-weighted length; the plain mean where a record predates it
        kd_, kp_ = dp["kinds"]["decode_only"], dp["kinds"]["prompt"]
        if model == "max":
            f1, g1 = dp["fits"]["decode_by_max_rows"], dp["fits"]["prompt_by_max_tokens"]
            xr1 = kd_.get("max_decode_rows_row_weighted") or kd_["max_decode_rows"]["mean"]
            xt1 = kp_.get("max_prompt_tokens_row_weighted") or kp_["max_prompt_tokens"]["mean"]
            xw = this["xw"] and bool(kd_.get("max_decode_rows_row_weighted")
                                     and kp_.get("max_prompt_tokens_row_weighted"))
        else:
            f1, g1 = dp["fits"]["decode_by_sum_rows"], dp["fits"]["prompt_by_sum_tokens"]
            xr1 = kd_.get("sum_decode_rows_row_weighted") or kd_["sum_decode_rows"]["mean"]
            xt1 = kp_.get("sum_prompt_tokens_row_weighted") or kp_["sum_prompt_tokens"]["mean"]
            xw = this["xw"] and bool(kd_.get("sum_decode_rows_row_weighted")
                                     and kp_.get("sum_prompt_tokens_row_weighted"))
    P = lambda s, lm, ld, k: (s * lm + (1 - s) * ld) / k  # noqa: E731
    terms = []
    cur = [s0, lm0, ld0, k0]
    for name, idx, val in (("decode_only_length", 2, ld1), ("mix_length", 1, lm1), ("mix_row_share", 0, s1),
                           ("acceptance", 3, k1)):
        nxt = list(cur)
        nxt[idx] = val
        t = {"term": name, "this": [s0, lm0, ld0, k0][idx], "ref": val, "ms_per_token": P(*cur) - P(*nxt)}
        fits_at = None
        if name in ("decode_only_length", "mix_length"):
            fa, fb, xa, xb, w = (f0, f1, xr0, xr1, 1 - s0) if idx == 2 else (g0, g1, xt0, xt1, s0)
            fits_at = (_fit_at(fa, xb), _fit_at(fb, xb), _fit_at(fa, xa), _fit_at(fb, xa))
            if None in fits_at:  # a degenerate fit (one work value): the term stays whole, unsplit
                t.update(x_this=xa, x_ref=xb, split="no fit")
        if fits_at and None not in fits_at:
            eq = _fit_at(fa, xb) - _fit_at(fb, xb)
            work = _fit_at(fa, xa) - _fit_at(fa, xb)
            t.update(x_this=xa, x_ref=xb, fit_this=[fa["a"], fa["b"]], fit_ref=[fb["a"], fb["b"]],
                     equal_work_ms_a_pass=eq, equal_work_at_this_x_ms_a_pass=_fit_at(fa, xa) - _fit_at(fb, xa),
                     work_ms_a_pass=work, rest_ms_a_pass=([s0, lm0, ld0, k0][idx] - val) - eq - work,
                     equal_work_ms_per_token=w * eq / k0, work_ms_per_token=w * work / k0)
            t["rest_ms_per_token"] = t["ms_per_token"] - t["equal_work_ms_per_token"] - t["work_ms_per_token"]
        terms.append(t)
        cur = nxt
    cad = summ["cadence"]
    cadence = {"this_decode_only_between": cad["decode_only_between"]["mean"],
               "this_seconds_between": cad["seconds_between"]["mean"], "this_mix_per_s": summ["kinds"]["mix"]["per_s"]}
    if ts_ref:
        rs = vs["timeline"]["summary"]
        outside = []
        cadence.update(ref_decode_only_between=rs["cadence"]["decode_only_between"]["mean"],
                       ref_seconds_between=rs["cadence"]["seconds_between"]["mean"],
                       ref_mix_per_s=rs["kinds"]["mix"]["per_s"])
    else:
        eng = (vs.get("ranks") or {}).values()
        outside = [e.get("not_in_a_step_share") for e in eng if e.get("not_in_a_step_share") is not None]
        spacing = [e["prompt_spacing_steps"]["mean"] for e in eng if (e.get("prompt_spacing_steps") or {}).get("mean")]
        kp, kd = dp["kinds"]["prompt"], dp["kinds"]["decode_only"]
        cadence.update(ref_prompt_dp_steps_per_s=kp["per_s"],
                       ref_dp_steps_between_prompt=(kd["steps"] + kp["steps"]) / kp["steps"] if kp["steps"] else None,
                       ref_engine_prompt_spacing_steps_mean=sum(spacing) / len(spacing) if spacing else None)
    return {"rule": STEP_SPLIT_RULE if model == "sum" else STEP_SPLIT_RULE + " " + STEP_SPLIT_MAX_RULE, "model": model,
            "fits_r2": {"this_decode": f0.get("r2"), "this_mix": g0.get("r2"), "ref_decode": f1.get("r2"),
                        "ref_mix": g1.get("r2")},
            "ref": label, "ref_engine": "tokenspeed" if ts_ref else "vllm",
            "this_rebuilt_ms": p0, "ref_rebuilt_ms": p1,
            "difference_ms": p0 - p1, "identity_check_ms": [P(s0, lm0, ld0, k0), P(s1, lm1, ld1, k1)],
            "terms": terms, "x": "row-weighted" if xw else "mean (a record without the row-weighted work)",
            "ref_weighting": weighting,
            "this_measured_ms": rec.get("measured_pooled_ms_per_token"),
            "this_measured_minus_rebuilt_ms": (rec["measured_pooled_ms_per_token"] - p0
                                               if rec.get("measured_pooled_ms_per_token") is not None else None),
            "this_host_gap_excess_ms_per_token": rec.get("host_gap_excess_ms_per_token"),
            "ref_outside_steps_share_mean": sum(outside) / len(outside) if outside else None,
            "ref_measured_ms": (vs["timeline"]["reconciliation"].get("measured_pooled_ms_per_token") if ts_ref else None),
            "ref_host_gap_excess_ms_per_token": (vs["timeline"]["reconciliation"].get("host_gap_excess_ms_per_token")
                                                 if ts_ref else None),
            "cadence": cadence}


def render_step_split(ss, name=""):
    wt = ss.get("ref_weighting", "engine steps by the engine's own kind")
    what = "passes" if ss.get("ref_engine") == "tokenspeed" else "DP steps"
    out = [f"## {name} pooled ms per output token rebuilt from passes against {ss['ref']}'s {what} ({wt}; fits on "
           f"{'the largest rank' if ss.get('model') == 'max' else 'summed'} work): "
           f"{ss['this_rebuilt_ms']:.3f} - {ss['ref_rebuilt_ms']:.3f} = {ss['difference_ms']:.3f} (identity "
           f"{ss['identity_check_ms'][0]:.3f} / {ss['identity_check_ms'][1]:.3f})", "",
           "| term (in substitution order) | this | ref | ms per token | at equal work | work carried | rest |",
           "|---|---|---|---|---|---|---|"]
    for t in ss["terms"]:
        if "equal_work_ms_per_token" in t:
            out.append(f"| {t['term']} | {t['this']:.4f} | {t['ref']:.4f} | {t['ms_per_token']:.3f} | "
                       f"{t['equal_work_ms_per_token']:.3f} | {t['work_ms_per_token']:.3f} | {t['rest_ms_per_token']:.3f} |")
        else:
            out.append(f"| {t['term']} | {t['this']:.4f} | {t['ref']:.4f} | {t['ms_per_token']:.3f} | | | |")
    what_x = ("the largest rank's decode rows; the largest rank's prompt tokens" if ss.get("model") == "max"
              else "summed decode rows; summed prompt tokens")
    out += ["", f"x is the {ss.get('x', 'mean')} work of the pass kind ({what_x}):", "",
            "| length term | fit this (a ms + b ms/unit) | fit ref | x this | x ref | ms a pass: at equal work (ref's x) "
            "/ at this x / work carried / rest |", "|---|---|---|---|---|---|"]
    for t in ss["terms"]:
        if "fit_this" in t:
            out.append(f"| {t['term']} | {t['fit_this'][0]:.2f} + {t['fit_this'][1]:.6f} | {t['fit_ref'][0]:.2f} + "
                       f"{t['fit_ref'][1]:.6f} | {t['x_this']:,.1f} | {t['x_ref']:,.1f} | {t['equal_work_ms_a_pass']:.2f} / "
                       f"{t['equal_work_at_this_x_ms_a_pass']:.2f} / {t['work_ms_a_pass']:.2f} / {t['rest_ms_a_pass']:.2f} |")
    c = ss["cadence"]
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"  # noqa: E731
    if ss.get("ref_engine") == "tokenspeed":
        rm, rh = ss.get("ref_measured_ms"), ss.get("ref_host_gap_excess_ms_per_token")
        out += ["", f"beside it: this run measured {f(ss['this_measured_ms'])} ms (measured - rebuilt "
                f"{f(ss['this_measured_minus_rebuilt_ms'])}), ref measured {f(rm)} ms (measured - rebuilt "
                f"{f(None if rm is None else rm - ss['ref_rebuilt_ms'])}); host-gap excess this {f(ss['this_host_gap_excess_ms_per_token'])}, "
                f"ref {f(rh)} ms per token (inside decode_only_length); cadence: this {f(c['this_decode_only_between'], 2)} "
                f"decode-only passes between Mix passes, {f(c['this_seconds_between'])} s, {f(c['this_mix_per_s'])} Mix "
                f"passes a second; ref {f(c['ref_decode_only_between'], 2)}, {f(c['ref_seconds_between'])} s, "
                f"{f(c['ref_mix_per_s'])}"]
        return "\n".join(out)
    out += ["", f"beside it: this run measured {f(ss['this_measured_ms'])} ms (measured - rebuilt "
            f"{f(ss['this_measured_minus_rebuilt_ms'])}), host-gap excess {f(ss['this_host_gap_excess_ms_per_token'])} "
            f"ms per token (inside decode_only_length); ref time outside steps {f(ss['ref_outside_steps_share_mean'], 5)} "
            f"of the window (engines' mean); cadence: this {f(c['this_decode_only_between'], 2)} decode-only passes "
            f"between Mix passes, {f(c['this_seconds_between'])} s, {f(c['this_mix_per_s'])} Mix passes a second; ref "
            f"{f(c['ref_prompt_dp_steps_per_s'])} prompt DP steps a second, {f(c['ref_dp_steps_between_prompt'], 2)} DP "
            f"steps a prompt DP step, engines' own prompt spacing {f(c['ref_engine_prompt_spacing_steps_mean'], 2)} steps"]
    return "\n".join(out)


STEP_SPLIT_POOL_RULE = (
    "A TokenSpeed run's pass lengths at equal work against a pool of n other TokenSpeed runs (e.g. the pooled repeats "
    "of a configuration), each an itl-budget --timeline --out-json: per pass kind (decode-only: ms on summed decode "
    "rows; Mix: ms on summed prompt tokens) every run's round-level fit (step_split's) is evaluated at one common work "
    "point, this run's row-weighted x; d = this run's fit at x minus the mean of the references' fits at x, the "
    "references' sample sd s at x (n - 1 degrees of freedom) and SE = s x sqrt(1 + 1/n), one run against the mean of "
    "n; d in ms per output token is d x the kind's share of decode rows (Mix s, decode-only 1 - s) / this run's "
    "acceptance, as step_split's 'at equal work'. Unlike --step-split's mean of splits, which evaluates each pair at "
    "its own reference's x, every reference here is read at the same x. Read the decode-only row from runs whose fit "
    "leaves the host-gap passes out (--fit-max-ms 68) and the Mix row from runs fitted over every Mix pass "
    "(--fit-max-ms 3000), as r5-split did; a kind whose fit is degenerate in any run has no figures.")


def step_split_pool(tl, refs, name="pool"):
    """STEP_SPLIT_POOL_RULE: tl a TokenSpeed --timeline result, refs [(label, itl-budget --timeline --out-json)]."""
    this = _ts_split_side(tl)
    sides = []
    for lab, doc in refs:
        doc = doc[0] if isinstance(doc, list) else doc
        if not (isinstance(doc.get("timeline"), dict) and "reconciliation" in doc["timeline"]):
            raise ValueError(f"--step-split-pool {name}: {lab} is not an itl-budget --timeline --out-json result")
        sides.append((lab, _ts_split_side(doc["timeline"])))
    rows = []
    for kind, fit, xk, share in (("decode-only", "fd", "xr", 1 - this["s"]), ("Mix", "fm", "xt", this["s"])):
        x = this[xk]
        mine = _fit_at(this[fit], x)
        at = [(lab, _fit_at(r[fit], x), r[xk]) for lab, r in sides]
        row = {"kind": kind, "x": x, "this_ms": mine, "refs": [{"label": lab, "ms_at_x": v, "own_x": ox}
                                                               for lab, v, ox in at]}
        vals = [v for _, v, _ in at]
        if mine is None or None in vals:
            row["split"] = "no fit"
        else:
            n = len(vals)
            mean = sum(vals) / n
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else None
            row.update(mean_ms=mean, d_ms=mine - mean, sd_ms=sd, n=n,
                       se_ms=None if sd is None else sd * math.sqrt(1 + 1 / n),
                       d_ms_per_token=share * (mine - mean) / this["k"])
        rows.append(row)
    return {"rule": STEP_SPLIT_POOL_RULE, "pool": name, "refs": [lab for lab, _ in refs], "rows": rows,
            "x": "row-weighted" if this["xw"] and all(r["xw"] for _, r in sides) else
                 "mean (a record without the row-weighted work)"}


def render_step_split_pool(sp, name=""):
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    labs = sp["refs"]
    out = [f"## {name} pass length at equal work against pool {sp['pool']} (the mean of {len(labs)} runs' fits at "
           f"this run's {sp['x']} x; STEP_SPLIT_POOL_RULE)", "",
           "| pass kind | x (this run) | this | " + " | ".join(labs) + " | mean | this - mean | sd | "
           "SE = sd sqrt(1 + 1/n) | this - mean, ms per output token |",
           "|---" * (len(labs) + 8) + "|"]
    for r in sp["rows"]:
        refs = " | ".join(f(x["ms_at_x"]) for x in r["refs"])
        if r.get("split") == "no fit":
            out.append(f"| {r['kind']} | {r['x']:,.1f} | {f(r['this_ms'])} | {refs} | no fit | | | | |")
            continue
        out.append(f"| {r['kind']} | {r['x']:,.1f} | {r['this_ms']:.3f} | {refs} | {r['mean_ms']:.3f} | "
                   f"{r['d_ms']:+.3f} | {f(r['sd_ms'])} | {f(r['se_ms'])} | {r['d_ms_per_token']:+.4f} |")
    return "\n".join(out)


SPLIT_MEAN_RULE = (
    "The mean over splits (several references, or several runs' --split-json files) of each term's ms per token "
    "(and of its parts at equal work, work carried and rest), and of the totals; each split's own terms sum to its "
    "difference, so the means do too. n is the number of splits averaged.")


def split_mean(splits):
    """The term-by-term mean of chunk_split or step_split results (SPLIT_MEAN_RULE)."""
    n = len(splits)
    keys = ("ms_per_token", "equal_work_ms_per_token", "work_ms_per_token", "rest_ms_per_token", "alone_ms_per_token",
            "this", "ref")
    terms = []
    for i, t in enumerate(splits[0]["terms"]):
        row = {"term": t["term"]}
        for k in keys:
            v = [s["terms"][i].get(k) for s in splits]
            if all(x is not None for x in v):
                row[k] = sum(v) / n
        terms.append(row)
    pick = (("this_pooled_ms", "ref_pooled_ms") if "this_pooled_ms" in splits[0] else ("this_rebuilt_ms", "ref_rebuilt_ms"))
    return {"rule": SPLIT_MEAN_RULE, "n": n, "refs": [s["ref"] for s in splits],
            "this_ms": sum(s[pick[0]] for s in splits) / n, "ref_ms": sum(s[pick[1]] for s in splits) / n,
            "difference_ms": sum(s["difference_ms"] for s in splits) / n, "terms": terms}


def render_split_mean(m, name=""):
    out = [f"## {name}: mean over {m['n']} splits ({', '.join(m['refs'])}): {m['this_ms']:.3f} - {m['ref_ms']:.3f} = "
           f"{m['difference_ms']:.3f} ms per token", "",
           "| term | this (mean) | ref (mean) | ms per token | at equal work | work carried | rest |", "|---|---|---|---|---|---|---|"]
    f = lambda t, k, d=3: f"{t[k]:.{d}f}" if k in t else ""  # noqa: E731
    for t in m["terms"]:
        out.append(f"| {t['term']} | {f(t, 'this', 4)} | {f(t, 'ref', 4)} | {f(t, 'ms_per_token')} | "
                   f"{f(t, 'equal_work_ms_per_token')} | {f(t, 'work_ms_per_token')} | {f(t, 'rest_ms_per_token')} |")
    return "\n".join(out)


def split_mean_main(argv):
    """batch_log.py split-mean JSON... [--kind chunk_split|step_split] [--label L]: the mean of several itl-budget
    --split-json files' splits (e.g. two hours against the same references), term by term (SPLIT_MEAN_RULE)."""
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py split-mean", description=split_mean_main.__doc__)
    ap.add_argument("files", nargs="+", help="itl-budget --split-json files")
    ap.add_argument("--kind", choices=("chunk_split", "step_split"), default="chunk_split")
    ap.add_argument("--per-file-mean", action="store_true",
                    help="average each file's own mean (its references) instead of every split of every file")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    allsp = []
    for p in a.files:
        with open(p) as fh:
            d = json.load(fh)
        sp = d["splits"].get(a.kind) or []
        if a.per_file_mean and len(sp) > 1:
            m = d["means"][a.kind]
            allsp.append({"ref": d.get("name") or p, "this_pooled_ms": m["this_ms"], "ref_pooled_ms": m["ref_ms"],
                          "difference_ms": m["difference_ms"], "terms": m["terms"]})
        else:
            allsp += [dict(x, ref=f"{d.get('name') or p}:{x['ref']}") for x in sp]
    m = split_mean(allsp)
    print(json.dumps(m, indent=1) if a.json else render_split_mean(m, a.name or a.kind))
    return 0


def _row_weighted_work(pairs):
    """The work of a kind of pass as the decoding requests see it (STEP_SPLIT_RULE's x): from (summed prompt tokens,
    summed decode rows) per pass, the decode-row-weighted means sum(tokens x rows) / sum(rows) and sum(rows^2) / sum(rows),
    the x at which a linear fit of the pass time gives the row-weighted pass length."""
    w = sum(r for _, r in pairs)
    return {"prompt_tokens_sum_row_weighted": sum(t * r for t, r in pairs) / w if w else None,
            "decode_rows_sum_row_weighted": sum(r * r for _, r in pairs) / w if w else None}


def _row_weighted_max(triples):
    """The largest rank's work as the decoding requests see it (STEP_SPLIT_RULE's x for --step-split-model max): from
    (largest rank's prompt tokens, largest rank's decode rows, summed decode rows R) per pass, the R-weighted means
    sum(Tmax x R) / sum(R) and sum(Rmax x R) / sum(R)."""
    w = sum(r for _, _, r in triples)
    return {"prompt_tokens_max_row_weighted": sum(t * r for t, _, r in triples) / w if w else None,
            "decode_rows_max_row_weighted": sum(m * r for _, m, r in triples) / w if w else None}


CARRIED_VIEW_RULE = (
    "carried_view (itl-budget --timeline --carried-view; vllm-steps --dp-steps --carried-view): one engine's passes "
    "(TokenSpeed's dp_rounds, vLLM's DP steps) as a decoding request carries them. A pass is extend when some rank "
    "computes prompt tokens (TokenSpeed mix and prefill-only, vLLM prompt DP steps), else decode-only; R its decode "
    "rows summed over ranks, T its prompt tokens summed, Tmax the largest rank's, Rmax the largest rank's rows, n the "
    "ranks. Rows: per kind and over all passes the pass mean, the time-weighted mean sum(ms x R) / sum(ms) (Little's "
    "requests in decode, as a client's rate x mean decode time counts them) and the row-weighted sum(R^2) / sum(R). "
    "Balance (decode-only passes): the means of Rmax and R / n, their ratio, the row-weighted mean of Rmax - R / n "
    "(sum(R x (Rmax - R/n)) / sum(R)), fits of the pass ms on Rmax and on R and the imbalance cost: the Rmax fit's "
    "slope x that excess (ms a pass, inferred: the time lost against an even spread at the fitted cost). Extend "
    "passes: the plain and row-weighted means of T, their difference = cov(T, R) / mean(R), Pearson r(T, R), the "
    "seconds since the previous extend pass's start (S) with r(T, S), r(S, R), cov(S, R) / mean(R) and the fit T = c + rate x S, the prompt tokens a "
    "second over the window, and bins of extend passes by Tmax, by T and by R (EDGES) with each bin's passes, rows "
    "and share of the extend passes' rows, mean and median ms, mean T, Tmax, R and S; and decode_bins: the balance's "
    "decode-only passes by R and by Rmax (DECODE EDGES, 50 rows and 8 rows wide) with each bin's passes, mean and "
    "median ms and mean R and Rmax (batch_log.py books' equal work by bins). carried-compare reads such "
    "views of two engines' hours.")
CARRIED_EDGES = {
    "max_tokens": (0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 32769, 1 << 40),
    "sum_tokens": (0, 40000, 80000, 120000, 160000, 200000, 240000, 280000, 1 << 40),
    "rows": (0, 450, 500, 550, 600, 650, 700, 750, 1 << 30),
}
# decode_bins (BOOKS_RULE's equal work by bins): decode-only passes by summed rows and by the largest rank's rows
DECODE_EDGES = {
    "sum_rows": tuple(range(0, 1601, 50)) + (1 << 30,),
    "max_rows": tuple(range(0, 201, 8)) + (1 << 30,),
}


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def _cov_over_mean(pairs):
    """cov(x, y) / mean(y) over (x, y) pairs: how much a y-weighted mean of x exceeds its plain mean."""
    n = len(pairs)
    if n < 2:
        return None
    mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    return sum((x - mx) * (y - my) for x, y in pairs) / n / my if my else None


def carried_view(passes, span_s, edges=None, fit_max_ms=None, hold=None, decode_fit_max_ms=None):
    """CARRIED_VIEW_RULE over passes: dicts with kind ('extend' or 'decode-only'), ms, t0 (s), T, Tmax, R, Rmax, n;
    passes of fit_max_ms or longer are left out of the fits and the bins (not of the rows); decode_fit_max_ms, when
    given, bounds the decode-only balance's passes and fits instead (itl-budget / vllm-steps --decode-fit-max-ms,
    e.g. TokenSpeed's host-gap passes left out of the balance). hold: hold_replay's
    keyword arguments (holds, floor, mix_slope_ms, acceptance, cap), or a list of such, its result (or list of
    results) under "hold_replay"."""
    edges = edges or CARRIED_EDGES
    short = (lambda p: True) if fit_max_ms is None else (lambda p: p["ms"] < fit_max_ms)  # noqa: E731
    ext = sorted((p for p in passes if p["kind"] == "extend"), key=lambda p: p["t0"])
    dec = [p for p in passes if p["kind"] == "decode-only"]

    def rows(ps):
        ms = sum(p["ms"] for p in ps)
        r = sum(p["R"] for p in ps)
        return {"passes": len(ps), "s": ms / 1e3, "mean": r / len(ps) if ps else None,
                "time_weighted": sum(p["ms"] * p["R"] for p in ps) / ms if ms else None,
                "row_weighted": sum(p["R"] ** 2 for p in ps) / r if r else None}
    dshort = short if decode_fit_max_ms is None else (lambda p: p["ms"] < decode_fit_max_ms)  # noqa: E731
    out = {"rule": CARRIED_VIEW_RULE, "span_s": span_s, "fit_max_ms": fit_max_ms,
           "decode_fit_max_ms": decode_fit_max_ms,
           "rows": {"all": rows(passes), "decode-only": rows(dec), "extend": rows(ext)}}
    dr = [p for p in dec if p["R"] > 0 and p["n"] and dshort(p)]
    rsum = sum(p["R"] for p in dr)
    fmax = _fit_resid([p["Rmax"] for p in dr], [p["ms"] for p in dr])
    fsum = _fit_resid([p["R"] for p in dr], [p["ms"] for p in dr])
    excess_rw = sum(p["R"] * (p["Rmax"] - p["R"] / p["n"]) for p in dr) / rsum if rsum else None
    mean_max = sum(p["Rmax"] for p in dr) / len(dr) if dr else None
    mean_rank = sum(p["R"] / p["n"] for p in dr) / len(dr) if dr else None
    out["balance"] = {
        "passes": len(dr), "ranks": max((p["n"] for p in dr), default=None), "mean_max_rows": mean_max,
        "mean_rank_rows": mean_rank, "max_over_mean": mean_max / mean_rank if mean_rank else None,
        "excess_rows_mean": (sum(p["Rmax"] - p["R"] / p["n"] for p in dr) / len(dr)) if dr else None,
        "excess_rows_row_weighted": excess_rw, "fit_by_max_rows": fmax, "fit_by_sum_rows": fsum,
        "imbalance_ms_row_weighted": fmax["b"] * excess_rw if fmax["b"] is not None and excess_rw is not None else None}
    secs = [None] + [b["t0"] - a["t0"] for a, b in zip(ext, ext[1:])]
    T = [p["T"] for p in ext]
    R = [p["R"] for p in ext]
    rs = sum(R)
    with_s = [(p["T"], s) for p, s in zip(ext, secs) if s is not None]
    tfit = _fit_resid([s for _, s in with_s], [t for t, _ in with_s])
    plain = sum(T) / len(T) if T else None
    rw = sum(t * r for t, r in zip(T, R)) / rs if rs else None
    out["extend"] = {
        "passes": len(ext), "per_s": len(ext) / span_s if span_s else None,
        "prompt_tokens_per_s": sum(T) / span_s if span_s else None,
        "tokens_plain_mean": plain, "tokens_row_weighted": rw,
        "cov_over_mean_rows": (rw - plain) if rw is not None and plain is not None else None,
        "rows_mean": rs / len(R) if R else None, "r_tokens_rows": _pearson(T, R),
        "seconds_between": _stats99([s for _, s in with_s]), "r_tokens_seconds": _pearson(
            [t for t, _ in with_s], [s for _, s in with_s]), "fit_tokens_by_seconds": tfit,
        "r_seconds_rows": _pearson([s for s in secs if s is not None], [p["R"] for p, s in zip(ext, secs) if s is not None]),
        "cov_seconds_rows_over_mean_rows": _cov_over_mean([(s, p["R"]) for p, s in zip(ext, secs) if s is not None]),
        "tokens_max_rank_plain_mean": sum(p["Tmax"] for p in ext) / len(ext) if ext else None,
        "tokens_max_rank_row_weighted": sum(p["Tmax"] * p["R"] for p in ext) / rs if rs else None}
    bins = {}
    for key, field in (("max_tokens", "Tmax"), ("sum_tokens", "T"), ("rows", "R")):
        e = edges[key]
        rowsout = []
        for lo, hi in zip(e, e[1:]):
            idx = [i for i, p in enumerate(ext) if lo <= p[field] < hi and short(p)]
            if not idx:
                continue
            ps = [ext[i] for i in idx]
            ss = [secs[i] for i in idx if secs[i] is not None]
            br = sum(p["R"] for p in ps)
            rowsout.append({"lo": lo, "hi": hi, "passes": len(ps), "rows": br, "row_share": br / rs if rs else None,
                            "ms_mean": sum(p["ms"] for p in ps) / len(ps),
                            "ms_p50": percentile([p["ms"] for p in ps], .5),
                            "ms_row_weighted": sum(p["ms"] * p["R"] for p in ps) / br if br else None,
                            "T_mean": sum(p["T"] for p in ps) / len(ps),
                            "Tmax_mean": sum(p["Tmax"] for p in ps) / len(ps),
                            "R_mean": br / len(ps), "S_mean": sum(ss) / len(ss) if ss else None})
        bins[key] = rowsout
    out["extend_bins"] = bins
    # decode_bins: the decode-only passes (the balance's: R > 0, under decode_fit_max_ms) by summed rows (R) and by the
    # largest rank's rows (Rmax), each bin's passes, mean and median ms and mean R and Rmax (BOOKS_RULE equal work)
    dbins = {}
    for key, field in (("sum_rows", "R"), ("max_rows", "Rmax")):
        e = DECODE_EDGES[key]
        rowsout = []
        for lo, hi in zip(e, e[1:]):
            ps = [p for p in dr if lo <= p[field] < hi]
            if not ps:
                continue
            rowsout.append({"lo": lo, "hi": hi, "passes": len(ps), "ms_mean": sum(p["ms"] for p in ps) / len(ps),
                            "ms_p50": percentile([p["ms"] for p in ps], .5),
                            "R_mean": sum(p["R"] for p in ps) / len(ps),
                            "Rmax_mean": sum(p["Rmax"] for p in ps) / len(ps)})
        dbins[key] = rowsout
    out["decode_bins"] = dbins
    if hold:   # one hold_replay, or a list of them (one per extend slope)
        out["hold_replay"] = (hold_replay(passes, fit_max_ms=fit_max_ms, **hold) if isinstance(hold, dict)
                              else [hold_replay(passes, fit_max_ms=fit_max_ms, **h) for h in hold])
    return out


HOLD_REPLAY_RULE = (
    "hold_replay (itl-budget --timeline --carried-view --hold-replay): the recorded Mix intervals replayed under "
    "TokenSpeed's prefill-delay gate held in time (--prefill-hold-ms H with --prefill-attempt-interval F: while ranks "
    "decode, a window opens at round q since the last prefill round when q - 1 >= F and the group's time since that "
    "round, read at round q - 1's gather, is at least H) against the count gate's window every F + 1 rounds (the "
    "served 14/14 single-round gate). An interval is an extend pass, the decode-only passes after it and the next "
    "extend pass; each is replayed on its own, first order: its passes' recorded ms and rows are held (a replayed "
    "interval longer than the record continues with the interval's mean decode-only pass), its prompt tokens "
    "arrive at its own recorded rate (next extend pass's T over the interval's seconds S), so the next extend pass "
    "carries T x S' / S (at most --hold-cap summed tokens) at its recorded rows and lasts its ms + slope x (T' - T). "
    "Intervals holding a pass of fit_max_ms or longer, or with no decode-only pass, are left out (counted). Per "
    "cadence: decode-only passes an interval, S' (mean, p10, p50, p90), r(S', R) and cov(S', R) / mean R with R the "
    "next extend pass's rows, the extend passes' plain and row-weighted T', the extend share of rows s, the "
    "row-weighted (and plain) decode-only and extend ms, the decode-only rows plain and row-weighted, the prompt's "
    "mean wait sum(S'^2) / (2 sum(S')) (arrivals spread over "
    "the interval) and the pooled ms per output token sum(ms x R) / (k x sum(R)) with its change from the count "
    "cadence, split exactly as dP = (ds (LM0 - LD0) + (1 - s') dLD + s' dLM) / k (the extend share of rows, the "
    "decode-only and the extend pass), and against the count gate at the same mean interval (its ms a token "
    "interpolated linearly between the counts F to F + 6 by their mean intervals). A hold 'match' is the one "
    "(bisected to 0.01 ms) whose mean interval is the count gate's. Not captured: the closed loop (rows, arrivals and the decode passes follow the cadence), backlog "
    "carried past the cap, and each interval's effect on the next (the per-rank queue, QUEUE_REPLAY_RULE, keeps "
    "the carried tokens across intervals and adds the cost-based release and the balanced chunk).")


QUEUE_REPLAY_RULE = (
    "hold_replay's per-rank queue (--hold-replay LABEL=RELEASE[@FLOOR][/ALPHA], RELEASE a hold in ms, match, count or "
    "cost; used when a cadence balances (ALPHA) or releases by cost, or with --hold-max-slope): each extend pass's "
    "prompt tokens arrive per rank at the rank's own recorded rate (its tokens in the next extend pass over the "
    "interval's recorded seconds S) into the rank's queue, which also keeps what earlier replayed passes carried "
    "(intervals in time order); at release after S' a rank would run y = min(queue, B), B its budget (--hold-cap / "
    "ranks less --verify-rows x its decode rows in that pass, at least its recorded tokens); with ALPHA (S1, a balanced "
    "chunk: no rank's chunk above ALPHA x the round's mean chunk) it runs min(y, ceil(ALPHA x mean over ranks of y)) "
    "and the rest waits for the next extend pass (oldest tokens first; with :KEEP the cap never holds back tokens "
    "already carried KEEP extend passes, which bounds a token's extra wait to KEEP intervals; with <TOKENS the cap acts only in a pass whose summed y is below TOKENS). The pass lasts its ms + slope x (T' - T) + max slope x (Tmax' - "
    "Tmax) (the run's own fits' summed and busiest-rank prompt-token slopes). cost (vLLM's PrefillHoldPolicy, "
    "vllm/v1/core/sched/dp_prefill_hold.py, as the reference serves it): from FLOOR decode-only passes on, at each "
    "gather (read as the time hold reads it) the group releases when held >= --hold-cost-max-wait T (deadline) or "
    "when rent + w x q x min(t_dec, T - held) >= 0.5 x D x (F x max(0, 1 - S / sum B) + a x max(0, M - S / ranks)) "
    "/ 1e3 (cost): M and S the busiest rank's and the summed tokens the ranks would run then (ktok, after the ALPHA "
    "cap), D the latest pass's decode rows, q the queued requests (linear over S from the previous extend pass's "
    "waiting and capped requests to the next pass's started and waiting ones), rent the sum of w x q x each held "
    "pass's seconds (the queue also counts the replay's carried tokens as requests of the window's prompt tokens a "
    "Prefill/Mix row, sum T / sum #new-seq), held the time since the previous extend pass ended, t_dec the interval's mean decode-only pass, w "
    "--hold-cost-weight, and (F ms, a, b ms a ktok) --hold-cost-model or the non-negative least-squares fit of the "
    "window's extend passes' ms less its mean decode-only pass on (Tmax, T) in ktok (the window's own, for vLLM's "
    "online fit). Per cadence also: the decode-only passes between at p90, the busiest over mean prompt tokens "
    "mean(Tmax') / (mean(T') / ranks), the extend passes' p90 ms (with --band also the ITL p90 with the long gaps x its ratio to the count gate's, the tail rounds the p90 requests see), the carried tokens a pass, the share of passes that carry, the carry left at "
    "the end, the carried tokens' extra wait sum(carry in x S') / sum(arrivals) (token-weighted) and the prompt's whole "
    "wait (the interval's and that), the mean carry in the first and second half of the window (a queue that "
    "does not settle grows between them: open loop, its wait then has no bound), the releases by reason, the mean "
    "held s and, for cost, the queued requests and the stall cost at the releasing gather. Not captured beyond "
    "HOLD_REPLAY_RULE's: requests' own boundaries (waits are token-weighted), backlog a recorded pass at its budget "
    "already held that the log does not show, vLLM's no_local_decode and blocked releases and its online fit's "
    "forgetting window.")


def _solve_lin(a, b):
    """Gaussian elimination with partial pivoting; None when singular."""
    n = len(b)
    m = [list(r) + [v] for r, v in zip(a, b)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(m[i][k]))
        if abs(m[p][k]) < 1e-12:
            return None
        m[k], m[p] = m[p], m[k]
        for i in range(n):
            if i != k:
                f = m[i][k] / m[k][k]
                for j in range(k, n + 1):
                    m[i][j] -= f * m[k][j]
    return [m[i][n] / m[i][i] for i in range(n)]


def _normal_equations(cols, ys):
    """Return XᵀX and Xᵀy for the columns of X, including the intercept."""
    return ([[sum(u * v for u, v in zip(left, right)) for right in cols] for left in cols],
            [sum(u * y for u, y in zip(col, ys)) for col in cols])


def nnls3(xs, ys):
    """min sum (y - F - a x1 - b x2)^2 with F, a, b >= 0, exact over the 7 subsets of (1, x1, x2) (the active sets of
    vLLM's _Cost3D); returns {F, a, b, n, rms}."""
    cols = [[1.0] * len(xs), [x[0] for x in xs], [x[1] for x in xs]]
    g, gy = _normal_equations(cols, ys)
    best = None
    for mask in range(1, 8):
        idx = [i for i in range(3) if mask >> i & 1]
        sol = _solve_lin([[g[i][j] for j in idx] for i in idx], [gy[i] for i in idx])
        if sol is None or any(v < 0 for v in sol):
            continue
        c = [0.0, 0.0, 0.0]
        for i, v in zip(idx, sol):
            c[i] = v
        sse = sum((y - c[0] - c[1] * x[0] - c[2] * x[1]) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[0]:
            best = (sse, c)
    if best is None:
        return {"F": 0.0, "a": 0.0, "b": 0.0, "n": len(ys), "rms": None}
    return {"F": best[1][0], "a": best[1][1], "b": best[1][2], "n": len(ys),
            "rms": math.sqrt(best[0] / len(ys)) if ys else None}


def fit2(x1s, x2s, ys):
    """Least squares y = a + b1 x1 + b2 x2 (e.g. an extend pass on its summed and its busiest rank's prompt tokens):
    {a, b1, b2, n, rms, r2}, None coefficients when singular."""
    n = len(ys)
    if n < 3:
        return {"a": None, "b1": None, "b2": None, "n": n, "rms": None, "r2": None}
    cols = [[1.0] * n, [float(x) for x in x1s], [float(x) for x in x2s]]
    sol = _solve_lin(*_normal_equations(cols, ys))
    if sol is None:
        return {"a": None, "b1": None, "b2": None, "n": n, "rms": None, "r2": None}
    res = [y - sol[0] - sol[1] * u - sol[2] * v for u, v, y in zip(cols[1], cols[2], ys)]
    my = sum(ys) / n
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum(r * r for r in res)
    return {"a": sol[0], "b1": sol[1], "b2": sol[2], "n": n, "rms": math.sqrt(sse / n),
            "r2": 1 - sse / sst if sst else None}


def fit3(x1s, x2s, x3s, ys):
    """Least squares y = a + b1 x1 + b2 x2 + b3 x3 (e.g. an extend pass on its summed and its busiest rank's prompt
    tokens and its summed decode rows): {a, b1, b2, b3, n, rms, r2}, None coefficients when singular."""
    n = len(ys)
    none = {"a": None, "b1": None, "b2": None, "b3": None, "n": n, "rms": None, "r2": None}
    if n < 4:
        return none
    cols = [[1.0] * n] + [[float(x) for x in xs] for xs in (x1s, x2s, x3s)]
    sol = _solve_lin(*_normal_equations(cols, ys))
    if sol is None:
        return none
    res = [y - sum(sol[j] * cols[j][i] for j in range(4)) for i, y in enumerate(ys)]
    my = sum(ys) / n
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum(r * r for r in res)
    return {"a": sol[0], "b1": sol[1], "b2": sol[2], "b3": sol[3], "n": n, "rms": math.sqrt(sse / n),
            "r2": 1 - sse / sst if sst else None}


def band_itl_p90(band, n0, n1, d_ratio, m_ratio):
    """CLOSED_LOOP_PREDICT_RULE's band identity: the ITL p90 (ms) when the long-gap share moves as (n0 + 1) / (n1 + 1)
    (decode-only passes between extend passes), the short gaps x d_ratio and the long gaps x m_ratio."""
    bt = band["band"]["terms"]
    g0 = ((1 - bt["s"]) * bt["short_gap_ms"] + bt["s"] * bt["long_gap_ms"]) / bt["tokens_per_chunk"]
    s2 = bt["s"] * (n0 + 1) / (n1 + 1)
    g1 = ((1 - s2) * bt["short_gap_ms"] * d_ratio + s2 * bt["long_gap_ms"] * m_ratio) / bt["tokens_per_chunk"]
    return band["itl_p90_ms"] + g1 - g0


def hold_replay_band(hr, band):
    """Each cadence of a hold_replay result with its ITL p90 and P90 interactivity by the band identity (band_itl_p90)
    against the replay's count gate (its decode-only passes between, decode-only and extend ms means)."""
    base = hr["count"]
    for r in [base] + hr["holds"]:
        if not r.get("intervals") or not base.get("intervals"):
            continue
        p = band_itl_p90(band, base["decode_only_between"], r["decode_only_between"],
                         r["decode_only_ms_mean"] / base["decode_only_ms_mean"],
                         r["extend_ms_mean"] / base["extend_ms_mean"])
        r["itl_p90_ms"], r["p90_interactivity"] = p, 1e3 / p
        if r.get("extend_ms_p90") and base.get("extend_ms_p90"):
            # the same identity with the long gaps x the extend passes' p90 ratio (the tail rounds the p90 requests see)
            q = band_itl_p90(band, base["decode_only_between"], r["decode_only_between"],
                             r["decode_only_ms_mean"] / base["decode_only_ms_mean"],
                             r["extend_ms_p90"] / base["extend_ms_p90"])
            r["itl_p90_ms_tail"], r["p90_interactivity_tail"] = q, 1e3 / q
    hr["band_itl_p90_ms"] = band["itl_p90_ms"]
    return hr


def _require_hold_cost(cost):
    if not cost or cost.get("weight") is None or cost.get("max_wait_s") is None:
        raise ValueError("cost replay needs --hold-cost-weight and --hold-cost-max-wait")


def hold_replay(passes, holds, floor=14, mix_slope_ms=None, acceptance=None, cap=262144, fit_max_ms=None,
                max_slope_ms=0.0, cost=None, verify_rows=0):
    """HOLD_REPLAY_RULE over carried_view's passes. holds: [(label, hold, floor or None for the default floor[,
    alpha])], hold a ms value, None for the count gate, 'match' or 'cost'; alpha (QUEUE_REPLAY_RULE) None or the
    balanced chunk's cap over the round's mean chunk; mix_slope_ms: the extend pass's ms per summed prompt token;
    max_slope_ms: its ms per busiest-rank prompt token (QUEUE_REPLAY_RULE); cost: {weight, max_wait_s, model
    (F, a, b) or None for the window's fit}; acceptance: k."""
    if mix_slope_ms is None or not acceptance or (not mix_slope_ms and not max_slope_ms):
        raise ValueError("hold_replay: needs the extend slope (ms a summed prompt token) and the acceptance")
    holds = [tuple(h) + (None,) * (6 - len(h)) for h in holds]
    per_rank = bool(max_slope_ms) or any(h[1] == "cost" or h[3] is not None for h in holds)
    seq = sorted(passes, key=lambda p: p["t0"])
    ext = [i for i, p in enumerate(seq) if p["kind"] == "extend"]
    intervals, left_out = [], {"stall": 0, "no_decode": 0}
    for a, b in zip(ext, ext[1:]):
        dec = seq[a + 1:b]
        if not dec:
            left_out["no_decode"] += 1
            continue
        if fit_max_ms is not None and any(p["ms"] >= fit_max_ms for p in seq[a:b + 1]):
            left_out["stall"] += 1
            continue
        intervals.append((seq[a], dec, seq[b]))
    if per_rank and any("Tr" not in p for p in seq):
        raise ValueError("hold_replay: a per-rank replay (ALPHA, cost, --hold-max-slope) needs the passes' Tr, Rr, Q, "
                         "Qw and Qc (pass_timeline's carried view)")
    model = None
    if any(h[1] == "cost" for h in holds):
        _require_hold_cost(cost)
        dms = [p["ms"] for p in seq if p["kind"] == "decode-only" and (fit_max_ms is None or p["ms"] < fit_max_ms)]
        dmean = sum(dms) / len(dms) if dms else 0.0
        if cost.get("model"):
            f_, a_, b_ = cost["model"]
            model = {"F": f_, "a": a_, "b": b_, "source": "given"}
        else:
            ep = [p for p in seq if p["kind"] == "extend" and (fit_max_ms is None or p["ms"] < fit_max_ms)]
            model = dict(nnls3([(p["Tmax"] / 1e3, p["T"] / 1e3) for p in ep], [p["ms"] - dmean for p in ep]),
                         source="window fit")
        model["decode_only_mean_ms"] = dmean
        # prompt tokens a queued request (row) brings: the carried backlog counts as queued requests at this size
        ep_all = [p for p in seq if p["kind"] == "extend"]
        qn = sum(p.get("Q") or 0 for p in ep_all)
        model["tokens_per_queued"] = sum(p["T"] for p in ep_all) / qn if qn else None

    def summ(rows, hold, fl, alpha):
        dms_r = sum(m * r for x in rows for m, r in x["dec"])
        dr = sum(r for x in rows for _, r in x["dec"])
        ems_r = sum(x["ms"] * x["R"] for x in rows)
        er = sum(x["R"] for x in rows)
        S = [x["S"] for x in rows]
        sp = [(x["S"], x["R"]) for x in rows]
        out = {"hold_ms": hold, "floor": fl, "intervals": len(rows),
               "decode_only_between": sum(x["n"] for x in rows) / len(rows) if rows else None,
               "decode_only_between_p90": percentile([float(x["n"]) for x in rows], .9) if rows else None,
               "seconds_between": _stats99(S), "r_seconds_rows": _pearson(S, [x["R"] for x in rows]),
               "cov_seconds_rows_over_mean_rows": _cov_over_mean(sp),
               "tokens_plain_mean": sum(x["T"] for x in rows) / len(rows) if rows else None,
               "tokens_row_weighted": sum(x["T"] * x["R"] for x in rows) / er if er else None,
               "capped": sum(1 for x in rows if x["capped"]),
               "extend_share_of_rows": er / (er + dr) if er + dr else None,
               "decode_only_ms_row_weighted": dms_r / dr if dr else None,
               "extend_ms_row_weighted": ems_r / er if er else None,
               "decode_only_ms_mean": (sum(m for x in rows for m, _ in x["dec"]) / sum(len(x["dec"]) for x in rows)
                                       if rows else None),
               "decode_only_rows_mean": dr / sum(len(x["dec"]) for x in rows) if rows else None,
               "decode_only_rows_row_weighted": (sum(r * r for x in rows for _, r in x["dec"]) / dr) if dr else None,
               "extend_ms_mean": sum(x["ms"] for x in rows) / len(rows) if rows else None,
               "extend_ms_p90": percentile([float(x["ms"]) for x in rows], .9) if rows else None,
               "prompt_wait_s": sum(v * v for v in S) / (2 * sum(S)) if S else None,
               "ms_per_token": (dms_r + ems_r) / (acceptance * (dr + er)) if dr + er else None}
        if per_rank and rows:
            nr = len(rows[0]["run"])
            tm = sum(x["Tmax"] for x in rows) / len(rows)
            arr = sum(x["arr"] for x in rows)
            out.update({"alpha": alpha, "per_rank": True, "ranks": nr, "tokens_max_rank_mean": tm,
                        "busiest_over_mean": tm / (out["tokens_plain_mean"] / nr) if out["tokens_plain_mean"] else None,
                        "carried_tokens_mean": sum(x["carry"] for x in rows) / len(rows),
                        "carrying_share": sum(1 for x in rows if x["carry"] > 0) / len(rows),
                        "carry_end": rows[-1]["carry"], "arrivals": arr,
                        "carry_wait_s": sum(x["carry_in"] * x["S"] for x in rows) / arr if arr else None,
                        "carry_halves": [sum(x["carry"] for x in rows[:len(rows) // 2]) / max(1, len(rows) // 2),
                                         sum(x["carry"] for x in rows[len(rows) // 2:])
                                         / max(1, len(rows) - len(rows) // 2)],
                        "queued_at_release_mean": (sum(x["q"] for x in rows if x.get("q") is not None)
                                                   / max(1, sum(1 for x in rows if x.get("q") is not None)))
                        if any(x.get("q") is not None for x in rows) else None,
                        "stall_cost_at_release_mean": (sum(x["buy"] for x in rows if x.get("buy") is not None)
                                                       / max(1, sum(1 for x in rows if x.get("buy") is not None)))
                        if any(x.get("buy") is not None for x in rows) else None,
                        "releases": dict(collections.Counter(x["why"] for x in rows)),
                        "held_s_mean": (sum(x["held"] for x in rows if x["held"] is not None)
                                        / max(1, sum(1 for x in rows if x["held"] is not None)))})
            out["prompt_wait_total_s"] = out["prompt_wait_s"] + (out["carry_wait_s"] or 0.0)
        return out

    def one(hold_ms, fl):
        rows = []
        for mix, dec, nxt in intervals:
            s_rec = mix["ms"] + sum(p["ms"] for p in dec)
            d_mean = sum(p["ms"] for p in dec) / len(dec)
            r_mean = sum(p["R"] for p in dec) / len(dec)
            ms_of = lambda i: dec[i]["ms"] if i < len(dec) else d_mean  # noqa: E731
            held, n = mix["ms"], 0      # n decode-only passes run; held: time at the start of the latest pass
            while True:
                # deciding round q = n + 1 reads round q - 1 = n (the extend pass is round 0, held there is 0)
                if n >= fl and (hold_ms is None or (held if n > 0 else 0.0) >= hold_ms):
                    break
                if n > 0:
                    held += ms_of(n - 1)
                n += 1
                if n > 100000:
                    raise ValueError("hold_replay: no release in 100,000 passes")
            # n decode-only passes ran (rounds 1..n), the extend pass is round n + 1
            run = [(ms_of(i), dec[i]["R"] if i < len(dec) else r_mean) for i in range(n)]
            s_new = mix["ms"] + sum(m for m, _ in run)
            t_new = min(cap, nxt["T"] * s_new / s_rec) if s_rec > 0 else nxt["T"]
            rows.append({"n": n, "S": s_new / 1e3, "R": nxt["R"], "T": t_new,
                         "ms": nxt["ms"] + mix_slope_ms * (t_new - nxt["T"]), "dec": run,
                         "capped": nxt["T"] * s_new / s_rec > cap if s_rec > 0 else False})
        return summ(rows, hold_ms, fl, None)

    def one_rank(hold, fl, alpha, keep=None, light=None):
        """QUEUE_REPLAY_RULE: the intervals in time order with each rank's queue kept across them; keep: the extend
        passes a token may be carried (None: no bound); light: the ALPHA cap only in a pass whose summed tokens the
        ranks would run are below it (None: every pass)."""
        rows, segs = [], None    # segs: each rank's carried tokens, oldest first, as [age in extend passes, tokens]
        w = cost["weight"] if model else 0.0
        for mix, dec, nxt in intervals:
            nr = len(nxt["Tr"])
            segs = segs if segs is not None and len(segs) == nr else [[] for _ in range(nr)]
            carry = [sum(t for _, t in sg) for sg in segs]
            must = [sum(t for g, t in sg if keep is not None and g >= keep) for sg in segs]
            s_rec = mix["ms"] + sum(p["ms"] for p in dec)
            d_mean = sum(p["ms"] for p in dec) / len(dec)
            r_mean = sum(p["R"] for p in dec) / len(dec)
            ms_of = lambda i: dec[i]["ms"] if i < len(dec) else d_mean  # noqa: E731
            rows_of = lambda i: dec[i]["R"] if i < len(dec) else r_mean  # noqa: E731
            budget = [max(cap / nr - verify_rows * nxt["Rr"][r], nxt["Tr"][r]) for r in range(nr)]
            rate = [nxt["Tr"][r] / s_rec if s_rec > 0 else 0.0 for r in range(nr)]
            qa, qb = mix["Qw"] + mix["Qc"], nxt["Q"] + nxt["Qw"]
            tpq = model.get("tokens_per_queued") if model else None
            backlog_q = sum(carry) / tpq if tpq else 0.0

            def qf(e):   # queued requests at time e of the interval: the recorded line, and the replay's own backlog
                return (max(0.0, qa + (qb - qa) * e / s_rec) if s_rec > 0 else qb) + backlog_q

            def would_run(e):
                y = [min(carry[r] + rate[r] * e, budget[r]) for r in range(nr)]
                if alpha is not None and (light is None or sum(y) < light):   # the cap, never below KEEP's carry
                    c = math.ceil(alpha * sum(y) / nr)
                    y = [min(v, max(c, must[r])) for r, v in enumerate(y)]
                return y
            held, n, rent, why = mix["ms"], 0, 0.0, None
            while True:
                t_read = held if n > 0 else 0.0
                if n >= fl:
                    if hold is None:
                        why = "count"
                        break
                    if hold == "cost":
                        h = max(0.0, t_read - mix["ms"]) / 1e3
                        if h >= cost["max_wait_s"]:
                            why = "deadline"
                            break
                        y = would_run(t_read)
                        m_k, s_k, btot = max(y) / 1e3, sum(y) / 1e3, sum(budget) / 1e3
                        buy = 0.5 * (rows_of(n - 1) if n > 0 else mix["R"]) * (
                            model["F"] * max(0.0, 1 - s_k / btot) + model["a"] * max(0.0, m_k - s_k / nr)) / 1e3
                        q = qf(t_read)
                        if rent + w * q * min(d_mean / 1e3, cost["max_wait_s"] - h) >= buy:
                            why = "cost"
                            break
                    elif t_read >= hold:
                        why = "time"
                        break
                if n > 0:
                    if hold == "cost" and held >= mix["ms"]:   # a held pass: its seconds pay rent at its queue
                        q = qf(held)
                        rent += w * q * ms_of(n - 1) / 1e3
                    held += ms_of(n - 1)
                n += 1
                if n > 100000:
                    raise ValueError("hold_replay: no release in 100,000 passes")
            q_rel = buy_rel = None
            if hold == "cost":   # the queue and the stall cost read at the releasing gather
                t_read = held if n > 0 else 0.0
                y0 = would_run(t_read)
                q_rel = qf(t_read)
                buy_rel = 0.5 * (rows_of(n - 1) if n > 0 else mix["R"]) * (
                    model["F"] * max(0.0, 1 - sum(y0) / sum(budget)) + model["a"] * max(
                        0.0, (max(y0) - sum(y0) / nr) / 1e3)) / 1e3
            run_dec = [(ms_of(i), rows_of(i)) for i in range(n)]
            s_new = mix["ms"] + sum(m for m, _ in run_dec)
            carry_in = sum(carry)
            y = would_run(s_new)
            queue = [carry[r] + rate[r] * s_new for r in range(nr)]
            for r in range(nr):   # FIFO: the oldest carried tokens run first, the rest age one extend pass
                sg = segs[r] + [[0, rate[r] * s_new]]
                left, keep_sg = y[r], []
                for g, t in sg:
                    used = min(t, left)
                    left -= used
                    if t - used > 1e-9:
                        keep_sg.append([g + 1, t - used])
                segs[r] = keep_sg
            carry = [sum(t for _, t in sg) for sg in segs]
            t_new, tmax_new = sum(y), max(y)
            rows.append({"n": n, "S": s_new / 1e3, "R": nxt["R"], "T": t_new, "Tmax": tmax_new, "run": y,
                         "ms": nxt["ms"] + mix_slope_ms * (t_new - nxt["T"]) + max_slope_ms * (tmax_new - nxt["Tmax"]),
                         "dec": run_dec, "capped": any(queue[r] > budget[r] + 1e-9 for r in range(nr)),
                         "carry": sum(carry), "carry_in": carry_in, "arr": sum(rate) * s_new, "why": why,
                         "q": q_rel, "buy": buy_rel,
                         "held": (max(0.0, (held if n > 0 else 0.0) - mix["ms"]) / 1e3) if hold == "cost" else None})
        res = summ(rows, hold, fl, alpha)
        res["keep"] = keep
        res["light"] = light
        return res

    def run(hold, fl, alpha=None, keep=None, light=None):
        return one_rank(hold, fl, alpha, keep, light) if per_rank else one(hold, fl)

    base = run(None, floor)
    # the count gate at longer counts: its ms a token against its mean interval, for a hold's same-interval reference
    counts = [base] + [run(None, n) for n in range(floor + 1, floor + 7)]
    by_floor = [{"floor": c["floor"], "seconds_mean": c["seconds_between"]["mean"], "ms_per_token": c["ms_per_token"]}
                for c in counts]
    out = {"rule": HOLD_REPLAY_RULE, "floor": floor, "mix_slope_ms": mix_slope_ms, "acceptance": acceptance,
           "cap": cap, "left_out": left_out, "count": base, "count_by_floor": by_floor, "holds": []}
    if per_rank:
        out.update({"queue_rule": QUEUE_REPLAY_RULE, "max_slope_ms": max_slope_ms, "verify_rows": verify_rows})
    if model:
        out["cost"] = {"weight": cost["weight"], "max_wait_s": cost["max_wait_s"], "model": model}
    if not intervals:
        return out
    s0 = base["seconds_between"]["mean"]

    def at_interval(sec):  # the count gate's ms a token at a mean interval, linear between its integer counts
        for a, b in zip(by_floor, by_floor[1:]):
            if a["seconds_mean"] <= sec <= b["seconds_mean"] and b["seconds_mean"] > a["seconds_mean"]:
                w = (sec - a["seconds_mean"]) / (b["seconds_mean"] - a["seconds_mean"])
                return a["ms_per_token"] + w * (b["ms_per_token"] - a["ms_per_token"])
        return None
    k = acceptance
    for label, hold_ms, fl, alpha, keep, light in holds:
        fl = floor if fl is None else fl
        if hold_ms == "match":   # the hold whose mean interval is the count gate's (bisection to 0.01 ms)
            lo, hi = 0.0, 20000.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if run(mid, fl, alpha, keep, light)["seconds_between"]["mean"] < s0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 0.01:
                    break
            hold_ms = hi
        r = run(hold_ms, fl, alpha, keep, light)
        r["label"] = label
        r["d_ms_per_token"] = r["ms_per_token"] - base["ms_per_token"]
        # the change split exactly: P = ((1 - s) LD + s LM) / k, so dP = (ds (LM0 - LD0) + (1 - s1) dLD + s1 dLM) / k
        s_0, s_1 = base["extend_share_of_rows"], r["extend_share_of_rows"]
        ld0, lm0 = base["decode_only_ms_row_weighted"], base["extend_ms_row_weighted"]
        r["d_parts"] = {"extend_share": (s_1 - s_0) * (lm0 - ld0) / k,
                        "decode_only_ms": (1 - s_1) * (r["decode_only_ms_row_weighted"] - ld0) / k,
                        "extend_ms": s_1 * (r["extend_ms_row_weighted"] - lm0) / k}
        ref = at_interval(r["seconds_between"]["mean"])
        r["count_at_same_interval_ms_per_token"] = ref
        r["d_vs_count_at_same_interval"] = None if ref is None else r["ms_per_token"] - ref
        out["holds"].append(r)
    return out


def _hold_label(x):
    h = x["hold_ms"]
    what = ("count" if h is None else "cost" if h == "cost" else f"hold {h:g} ms")
    bal = "" if x.get("alpha") is None else f", chunk cap {x['alpha']:g} x mean" + (
        "" if x.get("keep") is None else f", carried at most {x['keep']}") + (
        "" if x.get("light") is None else f", only below {x['light']:,} summed tokens")
    return f"{x['label']} ({what}, floor {x['floor']}{bal})"


def render_hold_replay(hr, name=""):
    f = lambda v, d=1: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    out = [f"### {name} Mix intervals replayed under a time-held gate (HOLD_REPLAY_RULE)", "",
           f"count gate: a window every {hr['floor']} + 1 rounds; extend slope {hr['mix_slope_ms'] * 1e3:.3f} us a "
           f"summed prompt token, acceptance {hr['acceptance']}, cap {hr['cap']:,}; left out: "
           f"{hr['left_out']['stall']} intervals with a stall, {hr['left_out']['no_decode']} without a decode-only pass",
           "", "| cadence | intervals | decode-only between | S' mean / p10 / p50 / p90 s | r(S', R) | cov(S', R)/mean R s | "
           "T' plain | T' row-weighted | capped | extend share of rows | decode-only ms (rw) | extend ms (rw) | "
           "prompt wait s | ms a token | change | of it: share / decode-only / extend | against the count at that interval |",
           "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    rows = [(f"count ({hr['floor']})", hr["count"])] + [(_hold_label(x), x) for x in hr["holds"]]
    for lab, r in rows:
        sb = r["seconds_between"]
        chg = "-" if "d_ms_per_token" not in r else f"{r['d_ms_per_token']:+.4f}"
        parts = "-" if "d_parts" not in r else " / ".join(f"{r['d_parts'][q]:+.4f}" for q in (
            "extend_share", "decode_only_ms", "extend_ms"))
        vs = r.get("d_vs_count_at_same_interval")
        vs = "-" if vs is None else f"{vs:+.4f}"
        out.append(f"| {lab} | {r['intervals']:,} | {f(r['decode_only_between'], 2)} | "
                   + " / ".join(f(sb[q], 3) for q in ("mean", "p10", "p50", "p90"))
                   + f" | {f(r['r_seconds_rows'], 3)} | {f(r['cov_seconds_rows_over_mean_rows'], 5)} | "
                   f"{f(r['tokens_plain_mean'], 0)} | {f(r['tokens_row_weighted'], 0)} | {r['capped']:,} | "
                   f"{f(r['extend_share_of_rows'], 4)} | {f(r['decode_only_ms_row_weighted'], 3)} | "
                   f"{f(r['extend_ms_row_weighted'], 2)} | {f(r['prompt_wait_s'], 3)} | {f(r['ms_per_token'], 4)} | "
                   f"{chg} | {parts} | {vs} |")
    out += ["", "count gate by count: " + "; ".join(f"{c['floor']}: S {f(c['seconds_mean'], 4)} s, "
                                                    f"{f(c['ms_per_token'], 4)} ms a token" for c in hr["count_by_floor"])]
    if hr.get("queue_rule") or hr.get("band_itl_p90_ms") is not None:
        if hr.get("queue_rule"):
            c = hr.get("cost")
            out += ["", f"per-rank queue (QUEUE_REPLAY_RULE): busiest-rank slope {hr['max_slope_ms'] * 1e3:.3f} us a "
                    f"token, verify rows {hr['verify_rows']}"
                    + ("" if not c else f"; cost: w {c['weight']:g}, max wait {c['max_wait_s']:g} s, F "
                       f"{c['model']['F']:.2f} ms, a {c['model']['a']:.3f}, b {c['model']['b']:.3f} ms a ktok "
                       f"({c['model']['source']}), decode-only mean {c['model']['decode_only_mean_ms']:.3f} ms")]
        out += ["", "| cadence | decode-only between mean / p90 | extend ms mean | T' mean | Tmax' mean | busiest over "
                "mean | carried tokens a pass | share carrying | carry at end | carry 1st / 2nd half | carried wait s | "
                "prompt wait s (all) | releases | held s | queued / stall cost at release | ITL p90 ms | P90 "
                "interactivity | extend ms p90 | ITL p90 ms (P90), long gaps at the extend p90 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|---:|---:|---:|---|"]
        for lab, r in rows:
            rel = "-" if not r.get("releases") else ", ".join(f"{k_} {v:,}" for k_, v in sorted(r["releases"].items()))
            out.append(f"| {lab} | {f(r['decode_only_between'], 2)} / {f(r.get('decode_only_between_p90'), 0)} | "
                       f"{f(r['extend_ms_mean'], 2)} | {f(r['tokens_plain_mean'], 0)} | "
                       f"{f(r.get('tokens_max_rank_mean'), 0)} | {f(r.get('busiest_over_mean'), 4)} | "
                       f"{f(r.get('carried_tokens_mean'), 0)} | {f(r.get('carrying_share'), 3)} | "
                       f"{f(r.get('carry_end'), 0)} | "
                       + ("-" if not r.get("carry_halves") else " / ".join(f(v, 0) for v in r["carry_halves"]))
                       + f" | {f(r.get('carry_wait_s'), 4)} | "
                       f"{f(r.get('prompt_wait_total_s', r['prompt_wait_s']), 4)} | {rel} | {f(r.get('held_s_mean'), 3)} | "
                       f"{f(r.get('queued_at_release_mean'), 1)} / {f(r.get('stall_cost_at_release_mean'), 2)} | "
                       f"{f(r.get('itl_p90_ms'), 3)} | {f(r.get('p90_interactivity'), 3)} | "
                       f"{f(r.get('extend_ms_p90'), 1)} | {f(r.get('itl_p90_ms_tail'), 3)} "
                       f"({f(r.get('p90_interactivity_tail'), 2)}) |")
    return "\n".join(out)


def render_carried_view(cv, name=""):
    f = lambda v, d=1: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    r, b, x = cv["rows"], cv["balance"], cv["extend"]
    out = [f"### {name} carried work (CARRIED_VIEW_RULE)", "",
           "| passes | n | s | mean R | time-weighted R | row-weighted R |", "|---|---:|---:|---:|---:|---:|"]
    for k in ("all", "decode-only", "extend"):
        out.append(f"| {k} | {r[k]['passes']:,} | {f(r[k]['s'])} | {f(r[k]['mean'])} | {f(r[k]['time_weighted'])} | "
                   f"{f(r[k]['row_weighted'])} |")
    fm, fs = b["fit_by_max_rows"], b["fit_by_sum_rows"]
    out += ["", f"balance (decode-only, {b['passes']:,} passes, {b['ranks']} ranks): mean Rmax {f(b['mean_max_rows'], 2)}, "
            f"mean R/n {f(b['mean_rank_rows'], 2)}, max/mean {f(b['max_over_mean'], 4)}, Rmax - R/n mean {f(b['excess_rows_mean'], 2)} (row-weighted "
            f"{f(b['excess_rows_row_weighted'], 2)}); fit on Rmax {f(fm['a'], 3)} + {f(fm['b'], 4)} ms/row "
            f"(R2 {f(fm['r2'], 3)}), on R {f(fs['a'], 3)} + {f(fs['b'], 5)} (R2 {f(fs['r2'], 3)}); imbalance "
            f"{f(b['imbalance_ms_row_weighted'], 3)} ms a pass", "",
            f"extend passes {x['passes']:,} ({f(x['per_s'], 4)}/s), prompt tokens {f(x['prompt_tokens_per_s'], 0)}/s; "
            f"T plain {f(x['tokens_plain_mean'], 0)}, row-weighted {f(x['tokens_row_weighted'], 0)} (cov/mean R "
            f"{f(x['cov_over_mean_rows'], 0)}), r(T, R) {f(x['r_tokens_rows'], 3)}; S mean/p10/p50/p90 "
            + "/".join(f(x["seconds_between"][q], 3) for q in ("mean", "p10", "p50", "p90"))
            + f" s, r(T, S) {f(x['r_tokens_seconds'], 3)}, r(S, R) {f(x['r_seconds_rows'], 3)} (cov/mean R "
            f"{f(x['cov_seconds_rows_over_mean_rows'], 5)} s), T = {f(x['fit_tokens_by_seconds']['a'], 0)} + "
            f"{f(x['fit_tokens_by_seconds']['b'], 0)} x S; Tmax plain {f(x['tokens_max_rank_plain_mean'], 0)}, "
            f"row-weighted {f(x['tokens_max_rank_row_weighted'], 0)}"]
    for key in ("max_tokens", "sum_tokens", "rows"):
        out += ["", f"extend passes by {key}", "| bin | passes | row share | ms mean | ms p50 | T | Tmax | R | S |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for z in cv["extend_bins"][key]:
            out.append(f"| [{z['lo']:,}, {z['hi']:,}) | {z['passes']:,} | {f(z['row_share'], 4)} | {f(z['ms_mean'])} | "
                       f"{f(z['ms_p50'])} | {f(z['T_mean'], 0)} | {f(z['Tmax_mean'], 0)} | {f(z['R_mean'])} | "
                       f"{f(z['S_mean'], 3)} |")
    return "\n".join(out)


CARRIED_COMPARE_RULE = (
    "carried-compare: per bin of carried_view's extend_bins (the same edges on both sides), each side's hours' mean of "
    "the bin's mean ms, their sample sd across hours (run-to-run spread) and A - B; over the bins both sides hold, "
    "each side's row-weighted ms at either side's mean row shares (an index decomposition: the excess at equal work "
    "at A's and at B's distribution, and the distribution's part at either side's ms; A's row share covered stated); "
    "a least-squares line of A - B on A's bin mean (tokens or rows) over the bins from --fit-from; and the sides' "
    "balance, rows and extend-pass figures, each a mean over hours")


def _carried_of(res):
    for path in (("timeline", "summary", "carried_view"), ("dp_steps", "carried_view"), ("carried_view",)):
        x = res
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
        if x:
            return x
    raise ValueError("no carried_view in the JSON (itl-budget --timeline --carried-view --out-json, or vllm-steps "
                     "--dp-steps --carried-view --json)")


def carried_compare(a_views, b_views, key="max_tokens", fit_from=0):
    """CARRIED_COMPARE_RULE over lists of carried_view dicts for sides A and B."""
    field = {"max_tokens": "Tmax_mean", "sum_tokens": "T_mean", "rows": "R_mean"}[key]

    def side(views):
        per = collections.defaultdict(list)
        share = collections.defaultdict(list)
        xs = collections.defaultdict(list)
        for v in views:
            for z in v["extend_bins"][key]:
                per[(z["lo"], z["hi"])].append(z["ms_mean"])
                share[(z["lo"], z["hi"])].append(z["row_share"] or 0.0)
                xs[(z["lo"], z["hi"])].append(z[field])
        return per, share, xs
    pa, sa, xa = side(a_views)
    pb, sb, xb = side(b_views)
    sd = lambda xs: statistics.stdev(xs) if len(xs) > 1 else None  # noqa: E731
    bins, cov = [], 0.0
    idx = {"aa": 0.0, "ab": 0.0, "ba": 0.0, "bb": 0.0}  # side's ms at a side's row shares, bins both hold
    fx, fy = [], []
    for k in sorted(set(pa) | set(pb)):
        ma = sum(pa[k]) / len(pa[k]) if pa.get(k) else None
        mb = sum(pb[k]) / len(pb[k]) if pb.get(k) else None
        wa = sum(sa[k]) / len(a_views) if sa.get(k) else 0.0
        wb = sum(sb[k]) / len(b_views) if sb.get(k) else 0.0
        x_a = sum(xa[k]) / len(xa[k]) if xa.get(k) else None
        x_b = sum(xb[k]) / len(xb[k]) if xb.get(k) else None
        d = ma - mb if ma is not None and mb is not None else None
        if d is not None:
            cov += wa
            idx["aa"] += wa * ma
            idx["ab"] += wb * ma
            idx["ba"] += wa * mb
            idx["bb"] += wb * mb
            if k[0] >= fit_from:
                fx.append(x_a)
                fy.append(d)
        bins.append({"lo": k[0], "hi": k[1], "a_ms": ma, "a_sd": sd(pa.get(k, [])), "a_hours": len(pa.get(k, [])),
                     "b_ms": mb, "b_sd": sd(pb.get(k, [])), "b_hours": len(pb.get(k, [])), "a_row_share": wa,
                     "b_row_share": wb, "a_minus_b": d, "a_x": x_a, "b_x": x_b})
    ex = idx["aa"] - idx["ba"]
    mean = lambda vs, f: sum(f(v) for v in vs) / len(vs)  # noqa: E731
    summ = lambda vs: {  # noqa: E731
        "rows_time_weighted": mean(vs, lambda v: v["rows"]["all"]["time_weighted"]),
        "decode_rows_row_weighted": mean(vs, lambda v: v["rows"]["decode-only"]["row_weighted"]),
        "max_over_mean": mean(vs, lambda v: v["balance"]["max_over_mean"]),
        "excess_rows_row_weighted": mean(vs, lambda v: v["balance"]["excess_rows_row_weighted"]),
        "imbalance_ms_row_weighted": mean(vs, lambda v: v["balance"]["imbalance_ms_row_weighted"] or 0.0),
        "tokens_plain_mean": mean(vs, lambda v: v["extend"]["tokens_plain_mean"]),
        "tokens_row_weighted": mean(vs, lambda v: v["extend"]["tokens_row_weighted"]),
        "r_tokens_rows": mean(vs, lambda v: v["extend"]["r_tokens_rows"] or 0.0),
        "seconds_between": mean(vs, lambda v: v["extend"]["seconds_between"]["mean"]),
        "prompt_tokens_per_s": mean(vs, lambda v: v["extend"]["prompt_tokens_per_s"])}
    return {"rule": CARRIED_COMPARE_RULE, "key": key, "bins": bins, "excess_at_a_ms": ex, "a_share_covered": cov,
            "excess_at_b_ms": idx["ab"] - idx["bb"], "a_at_a_ms": idx["aa"], "a_at_b_ms": idx["ab"],
            "b_at_a_ms": idx["ba"], "b_at_b_ms": idx["bb"],
            "distribution_at_a_prices_ms": idx["aa"] - idx["ab"], "distribution_at_b_prices_ms": idx["ba"] - idx["bb"],
            "fit_from": fit_from, "difference_fit": _fit_resid(fx, fy), "a": summ(a_views), "b": summ(b_views)}


def render_carried_compare(c, la="A", lb="B"):
    f = lambda v, d=1: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    out = [f"extend passes by {c['key']}: {la} against {lb} (CARRIED_COMPARE_RULE)",
           f"| bin | {la} ms (sd, hours) | {lb} ms (sd, hours) | {la} - {lb} | {la} row share | {lb} row share |",
           "|---|---:|---:|---:|---:|---:|"]
    for z in c["bins"]:
        out.append(f"| [{z['lo']:,}, {z['hi']:,}) | {f(z['a_ms'])} ({f(z['a_sd'])}, {z['a_hours']}) | {f(z['b_ms'])} "
                   f"({f(z['b_sd'])}, {z['b_hours']}) | {f(z['a_minus_b'])} | {f(z['a_row_share'], 4)} | "
                   f"{f(z['b_row_share'], 4)} |")
    out.append(f"excess at {la}'s served distribution: {f(c['excess_at_a_ms'], 2)} ms a pass over {f(c['a_share_covered'], 4)} "
               f"of {la}'s rows; at {lb}'s: {f(c['excess_at_b_ms'], 2)}")
    out.append(f"row-weighted ms: {la} at {la}'s shares {f(c['a_at_a_ms'], 2)}, at {lb}'s {f(c['a_at_b_ms'], 2)}; {lb} at "
               f"{la}'s {f(c['b_at_a_ms'], 2)}, at {lb}'s {f(c['b_at_b_ms'], 2)}; the distribution ({la}'s shares less "
               f"{lb}'s) at {la}'s ms {f(c['distribution_at_a_prices_ms'], 2)}, at {lb}'s ms "
               f"{f(c['distribution_at_b_prices_ms'], 2)}")
    df = c["difference_fit"]
    out.append(f"{la} - {lb} against {la}'s bin mean (bins from {c['fit_from']:,}): {f(df['a'], 2)} ms + "
               f"{f(None if df['b'] is None else df['b'] * 1000, 4)} ms per 1,000 (n {df['n']}, R2 {f(df['r2'], 3)})")
    out += ["", f"| figure (mean over hours) | {la} | {lb} |", "|---|---:|---:|"]
    for k in c["a"]:
        out.append(f"| {k} | {f(c['a'][k], 4)} | {f(c['b'][k], 4)} |")
    return "\n".join(out)


def carried_compare_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py carried-compare", description=CARRIED_COMPARE_RULE)
    ap.add_argument("--a", action="append", required=True, metavar="JSON", help="side A's hours (repeatable)")
    ap.add_argument("--b", action="append", required=True, metavar="JSON", help="side B's hours (repeatable)")
    ap.add_argument("--labels", default="A,B")
    ap.add_argument("--key", action="append", choices=tuple(CARRIED_EDGES), help="bins (default: all)")
    ap.add_argument("--show", action="store_true", help="also render each hour's carried view")
    ap.add_argument("--fit-from", type=float, default=0, metavar="LO",
                    help="fit A - B on A's bin mean over the bins from LO (default 0: all bins both sides hold)")
    ap.add_argument("--json", metavar="FILE")
    a = ap.parse_args(argv)
    load = lambda p: _carried_of(json.load(open(p)))  # noqa: E731
    av, bv = [load(p) for p in a.a], [load(p) for p in a.b]
    la, lb = (a.labels.split(",") + ["B"])[:2]
    if a.show:
        for lab, paths, views in ((la, a.a, av), (lb, a.b, bv)):
            for path, v in zip(paths, views):
                print(render_carried_view(v, f"{lab} {os.path.basename(os.path.dirname(path)) or path} {path}") + "\n")
    res = {k: carried_compare(av, bv, k, a.fit_from) for k in (a.key or CARRIED_EDGES)}
    print("\n\n".join(render_carried_compare(c, la, lb) for c in res.values()))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1)
    return 0


def pass_timeline(events, start, end, verify_rows=6, acceptance=None, peer_tol_s=0.02, lag=ROUND_LAG,
                  host_factor=2.0, stall_ms=1000.0, fit_max_ms=3000.0, records=None, carried=False, hold=None,
                  decode_fit_max_ms=None):
    """The passes of [start, end) per kind and per attention-DP rank (PASS_TIMELINE_RULE); records:
    aiperf_chunk_records for the measured side of the reconciliation; hold: carried_view's hold (hold_replay);
    decode_fit_max_ms: the round-level decode-only fits' own bound (default fit_max_ms), e.g. below the host gaps."""
    dfit_max = fit_max_ms if decode_fit_max_ms is None else decode_fit_max_ms
    import bisect
    rounds = dp_rounds(events, peer_tol_s, lag)
    sel = [i for i, r in enumerate(rounds) if start <= r["ts"] < end and r["ms"] is not None]
    span = end - start
    ranks = sorted({k for i in sel for k in rounds[i]["lines"]})
    kinds = ("mix", "prefill-only", "decode-only")
    info = {}
    for i in sel:
        L = rounds[i]["lines"]
        rows = {k: line_decode_rows(e) for k, e in L.items()}
        toks = {k: line_prompt_tokens(e, verify_rows) for k, e in L.items()}
        ext = any(e["kind"] != "Decode" for e in L.values())
        t0 = min(e["ts"] for e in L.values())
        info[i] = {"kind": "decode-only" if not ext else ("mix" if sum(rows.values()) > 0 else "prefill-only"),
                   "ms": rounds[i]["ms"], "rows": rows, "toks": toks, "t0": t0,
                   "off": {k: 1e3 * (e["ts"] - t0) for k, e in L.items()}}
    dec = [info[i]["ms"] for i in sel if info[i]["kind"] == "decode-only"]
    dmed = percentile(dec, .5) or 0.0

    def cls(ms):
        s = sum(ms) / 1e3
        return dict(_stats99(ms), per_s=len(ms) / span, s=s, share=s / span)

    covered = sum(info[i]["ms"] for i in sel) / 1e3
    host = [i for i in sel if info[i]["kind"] == "decode-only" and info[i]["ms"] >= host_factor * dmed]
    window = {"window_s": span, "rounds": len(sel), "ranks": ranks, "covered_s": covered,
              "outside_rounds_s": span - covered, "decode_only_median_ms": dmed,
              "kinds": {k: cls([info[i]["ms"] for i in sel if info[i]["kind"] == k]) for k in kinds},
              "host_gaps": {"factor": host_factor, "n": len(host), "s": sum(info[i]["ms"] for i in host) / 1e3,
                            "excess_s": sum(info[i]["ms"] - dmed for i in host) / 1e3,
                            "max_ms": max((info[i]["ms"] for i in host), default=None)},
              "stalls": {k: {"stall_ms": stall_ms,
                             "n": sum(1 for i in sel if info[i]["kind"] == k and info[i]["ms"] >= stall_ms),
                             "s": sum(info[i]["ms"] for i in sel if info[i]["kind"] == k
                                      and info[i]["ms"] >= stall_ms) / 1e3} for k in kinds},
              "carried": {k: {"prompt_tokens_sum": _stats99([float(sum(info[i]["toks"].values())) for i in sel
                                                              if info[i]["kind"] == k]),
                              "prompt_tokens_max_rank": _stats99([float(max(info[i]["toks"].values())) for i in sel
                                                                  if info[i]["kind"] == k]),
                              "decode_rows_sum": _stats99([float(sum(info[i]["rows"].values())) for i in sel
                                                           if info[i]["kind"] == k]),
                              "decode_rows_max_rank": _stats99([float(max(info[i]["rows"].values())) for i in sel
                                                                if info[i]["kind"] == k]),
                              **_row_weighted_work([(float(sum(info[i]["toks"].values())),
                                                     float(sum(info[i]["rows"].values()))) for i in sel
                                                    if info[i]["kind"] == k]),
                              **_row_weighted_max([(float(max(info[i]["toks"].values())),
                                                    float(max(info[i]["rows"].values())),
                                                    float(sum(info[i]["rows"].values()))) for i in sel
                                                   if info[i]["kind"] == k])} for k in kinds}}
    ext_pos = [p for p, i in enumerate(sel) if info[i]["kind"] != "decode-only"]
    runs = [float(b - a - 1) for a, b in zip(ext_pos, ext_pos[1:])]
    secs = [info[sel[b]]["t0"] - info[sel[a]]["t0"] for a, b in zip(ext_pos, ext_pos[1:])]
    hist = collections.Counter(int(x) for x in runs)
    window["cadence"] = {"extend_rounds": len(ext_pos), "decode_only_between": _stats99(runs),
                         "decode_only_between_hist": {str(k): v for k, v in hist.most_common(8)},
                         "seconds_between": _stats99(secs)}
    # round-level fits
    ext_fit = [i for i in sel if info[i]["kind"] != "decode-only" and info[i]["ms"] < fit_max_ms]
    dec_fit = [i for i in sel if info[i]["kind"] == "decode-only" and info[i]["ms"] < dfit_max]
    fits = {"extend_by_max_tokens": _fit_resid([max(info[i]["toks"].values()) for i in ext_fit],
                                               [info[i]["ms"] for i in ext_fit]),
            "extend_by_sum_tokens": _fit_resid([sum(info[i]["toks"].values()) for i in ext_fit],
                                               [info[i]["ms"] for i in ext_fit]),
            "decode_by_max_rows": _fit_resid([max(info[i]["rows"].values()) for i in dec_fit],
                                             [info[i]["ms"] for i in dec_fit]),
            "decode_by_sum_rows": _fit_resid([sum(info[i]["rows"].values()) for i in dec_fit],
                                             [info[i]["ms"] for i in dec_fit])}
    window["fits"] = fits
    # both prompt-token terms at once (QUEUE_REPLAY_RULE's --hold-mix-slope and --hold-max-slope)
    window["extend_fit_sum_and_max"] = fit2([sum(info[i]["toks"].values()) for i in ext_fit],
                                            [max(info[i]["toks"].values()) for i in ext_fit],
                                            [info[i]["ms"] for i in ext_fit])
    # and with the pass's summed decode rows as a third term (what a capped round carries beside its prompt tokens)
    window["extend_fit_sum_max_rows"] = fit3([sum(info[i]["toks"].values()) for i in ext_fit],
                                             [max(info[i]["toks"].values()) for i in ext_fit],
                                             [sum(info[i]["rows"].values()) for i in ext_fit],
                                             [info[i]["ms"] for i in ext_fit])
    window["decode_fit_max_ms"] = dfit_max
    if carried:
        window["carried_view"] = carried_view(
            [{"kind": "decode-only" if info[i]["kind"] == "decode-only" else "extend", "ms": info[i]["ms"],
              "t0": info[i]["t0"], "T": sum(info[i]["toks"].values()), "Tmax": max(info[i]["toks"].values()),
              "R": sum(info[i]["rows"].values()), "Rmax": max(info[i]["rows"].values()), "n": len(info[i]["rows"]),
              # per rank (window's ranks, 0 where a rank has no line) and the lines' request counts, for hold_replay's
              # per-rank queue (QUEUE_REPLAY_RULE)
              "Tr": [info[i]["toks"].get(k, 0) for k in ranks], "Rr": [info[i]["rows"].get(k, 0) for k in ranks],
              "Q": sum(e.get("new_seq") or 0 for e in rounds[i]["lines"].values() if e["kind"] != "Decode"),
              "Qw": sum(e.get("queue") or 0 for e in rounds[i]["lines"].values()),
              "Qc": sum(e.get("capped") or 0 for e in rounds[i]["lines"].values())}
             for i in sel], span, fit_max_ms=fit_max_ms, hold=hold, decode_fit_max_ms=decode_fit_max_ms)
    # the imbalance cost estimate (by-max slopes x (max - mean))
    bt, br = fits["extend_by_max_tokens"]["b"], fits["decode_by_max_rows"]["b"]
    imb = {}
    for name, idx, b, key in (("extend", [i for i in sel if info[i]["kind"] != "decode-only"], bt, "toks"),
                              ("decode-only", [i for i in sel if info[i]["kind"] == "decode-only"], br, "rows")):
        cost = [b * (max(info[i][key].values()) - sum(info[i][key].values()) / len(info[i][key])) if b else 0.0
                for i in idx]
        imb[name] = {"s": sum(cost) / 1e3, "share": sum(cost) / 1e3 / span, "ms_per_round": _stats99(cost),
                     "slope": b, "_cost": dict(zip(idx, cost))}
    # per rank
    per_rank = {}
    acc_all = []
    for k in ranks:
        g = {x: [] for x in ("own-extend", "peer-held", "decode-only", "absent")}
        own_tok, own_seq, own_rows, ph_rows, do_rows, ctx, acc, own_idx = [], [], [], [], [], [], [], []
        fx, fy, dx, dy = [], [], [], []
        off = {"extend": [], "decode-only": []}
        last = {"extend": 0, "decode-only": 0}
        first = {"extend": 0, "decode-only": 0}
        nr = {"extend": 0, "decode-only": 0}
        most = {"extend_tokens": 0, "decode_rows": 0}
        for p, i in enumerate(sel):
            r = info[i]
            e = rounds[i]["lines"].get(k)
            if e is None:
                g["absent"].append(r["ms"])
                continue
            ext_round = r["kind"] != "decode-only"
            if e["kind"] != "Decode":
                g["own-extend"].append(r["ms"])
                own_tok.append(float(r["toks"][k]))
                own_seq.append(float(e.get("new_seq") or 0))
                own_rows.append(float(r["rows"][k]))
                own_idx.append(p)
                if r["ms"] < fit_max_ms:
                    fx.append(r["toks"][k])
                    fy.append(r["ms"])
            elif ext_round:
                g["peer-held"].append(r["ms"])
                ph_rows.append(float(r["rows"][k]))
            else:
                g["decode-only"].append(r["ms"])
                do_rows.append(float(r["rows"][k]))
                if r["ms"] < fit_max_ms:
                    dx.append(r["rows"][k])
                    dy.append(r["ms"])
                if e.get("avg_seq_len") is not None:
                    ctx.append(float(e["avg_seq_len"]))
                if e.get("avg_accept_len") and r["rows"][k] > 0:
                    acc.append((e["avg_accept_len"], r["rows"][k]))
            key = "extend" if ext_round else "decode-only"
            if len(r["off"]) > 1:
                off[key].append(r["off"][k])
                nr[key] += 1
                last[key] += r["off"][k] == max(r["off"].values())
                first[key] += r["off"][k] == 0.0
            if ext_round and r["toks"][k] > 0 and r["toks"][k] == max(r["toks"].values()):
                most["extend_tokens"] += 1
            if not ext_round and r["rows"][k] == max(r["rows"].values()):
                most["decode_rows"] += 1
        acc_all += acc
        wsum = sum(w for _, w in acc)
        between = [float(b - a - 1) for a, b in zip(own_idx, own_idx[1:])]
        between_s = [info[sel[b]]["t0"] - info[sel[a]]["t0"] for a, b in zip(own_idx, own_idx[1:])]
        per_rank[str(k)] = {
            "kinds": {x: cls(v) for x, v in g.items()},
            "carried": {"own_extend_prompt_tokens": _stats99(own_tok), "own_extend_new_seq": _stats99(own_seq),
                        "own_extend_decode_rows": _stats99(own_rows), "peer_held_decode_rows": _stats99(ph_rows),
                        "decode_only_rows": _stats99(do_rows), "decode_only_context": _stats99(ctx),
                        "decode_line_acceptance": (sum(a * w for a, w in acc) / wsum) if wsum else None},
            "cadence": {"rounds_between_own_extends": _stats99(between), "seconds_between_own_extends":
                        _stats99(between_s)},
            "fits": {"own_extend_by_own_tokens": _fit_resid(fx, fy), "decode_only_by_own_rows": _fit_resid(dx, dy)},
            "skew": {key: {"rounds": nr[key], "offset_ms": _stats99(off[key]), "last": last[key],
                           "last_share": last[key] / nr[key] if nr[key] else None, "first": first[key]}
                     for key in nr},
            "most_work": {"extend_rounds_with_most_prompt_tokens": most["extend_tokens"],
                          "decode_only_rounds_with_most_rows": most["decode_rows"]}}
    spread = {key: _stats99([max(info[i]["off"].values()) for i in sel if len(info[i]["off"]) > 1
                             and (info[i]["kind"] != "decode-only") == (key == "extend")])
              for key in ("extend", "decode-only")}
    # reconciliation
    if acceptance is None:
        w = sum(x for _, x in acc_all)
        acceptance, src = ((sum(a * x for a, x in acc_all) / w) if w else None), "Decode lines (row-weighted)"
    else:
        src = "given"
    A = acceptance
    R = {i: sum(info[i]["rows"].values()) for i in sel}
    SR = sum(R.values())
    rec = {"acceptance": A, "acceptance_source": src, "decode_rows_summed": SR}
    if A and SR:
        den = A * SR
        rec["predicted_pooled_ms_per_token"] = sum(info[i]["ms"] * R[i] for i in sel) / den
        rec["unweighted_mean_round_over_acceptance"] = 1e3 * covered / len(sel) / A
        rec["parts_ms_per_token"] = {k: sum(info[i]["ms"] * R[i] for i in sel if info[i]["kind"] == k) / den
                                     for k in kinds}
        rec["host_gap_excess_ms_per_token"] = sum((info[i]["ms"] - dmed) * R[i] for i in host) / den
        rec["imbalance_ms_per_token"] = {n: sum(c * R[i] for i, c in v["_cost"].items()) / den for n, v in imb.items()}
        rec["rows_per_round"] = {k: (sum(R[i] for i in sel if info[i]["kind"] == k)
                                     / max(1, sum(1 for i in sel if info[i]["kind"] == k))) for k in kinds}
    for v in imb.values():
        del v["_cost"]
    if records is not None:
        starts = [info[i]["t0"] for i in sel]
        cum = [0.0]
        for i in sel:
            cum.append(cum[-1] + info[i]["ms"])
        dec_s = toks = 0.0
        seen_ms = 0.0
        seen_n = seen_tok = chunks = 0
        for r in records:
            if r["osl"] < 2:
                continue
            t0, t1 = r["start"] + r["ttft_s"], r["end"]
            dec_s += t1 - t0
            toks += r["osl"] - 1
            lo, hi = bisect.bisect_left(starts, t0), bisect.bisect_left(starts, t1)
            if hi > lo:
                seen_n += hi - lo
                seen_ms += cum[hi] - cum[lo]
                seen_tok += r["osl"] - 1
                chunks += len(r["icl_ms"])
        rec.update({"requests_osl2": sum(1 for r in records if r["osl"] >= 2),
                    "measured_pooled_ms_per_token": 1e3 * dec_s / toks if toks else None,
                    "rounds_seen": seen_n, "mean_round_seen_ms": seen_ms / seen_n if seen_n else None,
                    "realized_tokens_per_round": seen_tok / seen_n if seen_n else None,
                    "rounds_seen_ms_per_token": seen_ms / seen_tok if seen_tok else None,
                    "chunks_per_round": chunks / seen_n if seen_n else None})
    return {"rule": PASS_TIMELINE_RULE, "window": [start, end], "verify_rows": verify_rows, "summary": window,
            "per_rank": per_rank, "dispatch_spread_ms": spread, "imbalance": imb, "reconciliation": rec}


def render_pass_timeline(res, name=""):
    f = lambda v, d=1: "-" if v is None else (f"{v:,.{d}f}" if isinstance(v, float) else f"{v:,}")  # noqa: E731
    st = lambda s, d=1: "/".join(f(s[q], d) for q in ("mean", "p50", "p90", "p99"))  # noqa: E731
    w = res["summary"]
    out = [f"## {name} pass timeline: {w['rounds']} passes over {w['window_s']:.1f} s, outside passes "
           f"{w['outside_rounds_s']:.2f} s; host gaps (decode-only >= {w['host_gaps']['factor']:g} x "
           f"{w['decode_only_median_ms']:.1f} ms): {w['host_gaps']['n']} ({w['host_gaps']['s']:.2f} s, excess "
           f"{w['host_gaps']['excess_s']:.2f} s, max {f(w['host_gaps']['max_ms'])} ms)", "",
           "| kind | passes | per s | ms mean/p50/p90/p99 | max ms | s | share | prompt tokens all ranks mean/p50/p90/p99 | "
           "prompt tokens largest rank mean/p50/p90/p99 | decode rows all ranks mean | decode rows largest rank mean | "
           f"stalls >= {w['stalls']['mix']['stall_ms']:g} ms |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in w["kinds"].items():
        c = w["carried"][k]
        out.append(f"| {k} | {v['n']:,} | {v['per_s']:.3f} | {st(v)} | {f(v['max'])} | {v['s']:.1f} | {v['share']:.4f} | "
                   f"{st(c['prompt_tokens_sum'], 0)} | {st(c['prompt_tokens_max_rank'], 0)} | "
                   f"{f(c['decode_rows_sum']['mean'])} | {f(c['decode_rows_max_rank']['mean'])} | "
                   f"{w['stalls'][k]['n']} ({w['stalls'][k]['s']:.1f} s) |")
    c = w["cadence"]
    out += ["", f"cadence: {c['extend_rounds']} extend passes; decode-only passes between two mean/p50/p90/p99 "
            f"{st(c['decode_only_between'], 2)}, most common {c['decode_only_between_hist']}; seconds between "
            f"{st(c['seconds_between'], 3)}", "",
            "| round-level fit | n | a ms | b (ms per unit) | R2 | residual rms ms | residual p10/p50/p90 ms | x mean |",
            "|---|---|---|---|---|---|---|---|"]
    for k, v in w["fits"].items():
        out.append(f"| {k} | {v['n']} | {f(v['a'], 2)} | {f(v['b'], 6)} | {f(v['r2'], 3)} | {f(v['rms'], 1)} | "
                   f"{f(v['res_p10'])}/{f(v['res_p50'])}/{f(v['res_p90'])} | {f(v['x_mean'], 1)} |")
    f2 = w.get("extend_fit_sum_and_max")
    if f2 and f2["a"] is not None:
        out += ["", f"extend passes on both prompt-token terms: {f2['a']:.2f} + {f2['b1']:.6f} x summed + "
                f"{f2['b2']:.6f} x busiest rank's tokens ms (n {f2['n']}, R2 {f(f2['r2'], 3)}, rms {f(f2['rms'], 1)} ms)"]
    f3 = w.get("extend_fit_sum_max_rows")
    if f3 and f3["a"] is not None:
        out += ["", f"extend passes on both prompt-token terms and the decode rows: {f3['a']:.2f} + {f3['b1']:.6f} x "
                f"summed + {f3['b2']:.6f} x busiest rank's tokens + {f3['b3']:.5f} x decode rows ms (n {f3['n']}, R2 "
                f"{f(f3['r2'], 3)}, rms {f(f3['rms'], 1)} ms)"]
    out += ["", "| rank | own-extend n / ms mean/p50/p90/p99 / share | peer-held n / mean ms / share | decode-only n / "
            "ms mean/p50/p90/p99 / share | absent n | own prompt tokens mean/p50/p90/p99 | own new-seq mean | own-extend "
            "decode rows mean | decode-only rows mean/p50/p90/p99 | context mean/p50/p90 | acceptance | passes between "
            "own extends mean/p50/p90 | s between own extends mean/p50/p90/p99 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["per_rank"].items():
        g, c, cd = v["kinds"], v["carried"], v["cadence"]
        ctx = c["decode_only_context"]
        out.append(f"| {k} | {g['own-extend']['n']} / {st(g['own-extend'])} / {g['own-extend']['share']:.4f} | "
                   f"{g['peer-held']['n']} / {f(g['peer-held']['mean'])} / {g['peer-held']['share']:.4f} | "
                   f"{g['decode-only']['n']} / {st(g['decode-only'])} / {g['decode-only']['share']:.4f} | "
                   f"{g['absent']['n']} | {st(c['own_extend_prompt_tokens'], 0)} | {f(c['own_extend_new_seq']['mean'], 2)} | "
                   f"{f(c['own_extend_decode_rows']['mean'])} | {st(c['decode_only_rows'])} | "
                   f"{f(ctx['mean'], 0)}/{f(ctx['p50'], 0)}/{f(ctx['p90'], 0)} | {f(c['decode_line_acceptance'], 3)} | "
                   f"{f(cd['rounds_between_own_extends']['mean'], 2)}/{f(cd['rounds_between_own_extends']['p50'], 0)}/"
                   f"{f(cd['rounds_between_own_extends']['p90'], 0)} | {st(cd['seconds_between_own_extends'], 3)} |")
    out += ["", "| rank | own-extend fit: n, a ms + b us/token, R2, residual rms, p10/p50/p90 | decode-only fit: n, a ms + b "
            "ms/row, R2, residual rms, p10/p50/p90 | extend: dispatch offset ms mean/p50/p90/p99, last (share) | "
            "decode-only: offset ms mean/p50/p90/p99, last (share) | extend passes with its most prompt tokens | "
            "decode-only passes with its most rows |", "|---|---|---|---|---|---|---|"]
    for k, v in res["per_rank"].items():
        fe, fd = v["fits"]["own_extend_by_own_tokens"], v["fits"]["decode_only_by_own_rows"]
        se, sd = v["skew"]["extend"], v["skew"]["decode-only"]
        out.append(f"| {k} | {fe['n']}, {f(fe['a'], 1)} + {f(None if fe['b'] is None else fe['b'] * 1e3, 3)}, "
                   f"{f(fe['r2'], 3)}, {f(fe['rms'])}, {f(fe['res_p10'])}/{f(fe['res_p50'])}/{f(fe['res_p90'])} | "
                   f"{fd['n']}, {f(fd['a'], 2)} + {f(fd['b'], 4)}, {f(fd['r2'], 3)}, {f(fd['rms'])}, "
                   f"{f(fd['res_p10'])}/{f(fd['res_p50'])}/{f(fd['res_p90'])} | {st(se['offset_ms'], 3)}, {se['last']} "
                   f"({f(se['last_share'], 3)}) | {st(sd['offset_ms'], 3)}, {sd['last']} ({f(sd['last_share'], 3)}) | "
                   f"{v['most_work']['extend_rounds_with_most_prompt_tokens']} | "
                   f"{v['most_work']['decode_only_rounds_with_most_rows']} |")
    sp = res["dispatch_spread_ms"]
    out += ["", f"dispatch spread in a pass (last line - first line) ms mean/p50/p90/p99: extend {st(sp['extend'], 3)}, "
            f"decode-only {st(sp['decode-only'], 3)}"]
    for n, v in res["imbalance"].items():
        out.append(f"imbalance cost estimate, {n} passes (slope {f(v['slope'], 6)} ms per unit x (max - mean)): "
                   f"{v['s']:.1f} s, {v['share']:.4f} of the window, per pass mean/p50/p90/p99 {st(v['ms_per_round'])} ms")
    r = res["reconciliation"]
    if r.get("predicted_pooled_ms_per_token") is not None:
        p = r["parts_ms_per_token"]
        out += ["", f"reconciliation (acceptance {f(r['acceptance'], 4)}, {r['acceptance_source']}): predicted pooled "
                f"{r['predicted_pooled_ms_per_token']:.2f} ms per output token = mix {p['mix']:.2f} + prefill-only "
                f"{p['prefill-only']:.2f} + decode-only {p['decode-only']:.2f} (of which host-gap excess "
                f"{r['host_gap_excess_ms_per_token']:.2f}); imbalance estimate extend "
                f"{r['imbalance_ms_per_token']['extend']:.2f}, decode-only {r['imbalance_ms_per_token']['decode-only']:.2f}; "
                f"unweighted mean pass / acceptance {r['unweighted_mean_round_over_acceptance']:.2f}; decode rows a pass "
                + ", ".join(f"{k} {v:.1f}" for k, v in r["rows_per_round"].items())]
    if r.get("measured_pooled_ms_per_token") is not None:
        out.append(f"measured (AIPerf, {r['requests_osl2']} records with OSL >= 2): pooled {r['measured_pooled_ms_per_token']:.2f} "
                   f"ms per output token; the passes in their decode windows: {r['rounds_seen']:,}, mean "
                   f"{f(r['mean_round_seen_ms'], 2)} ms, realized tokens a pass {f(r['realized_tokens_per_round'], 4)}, "
                   f"their ms per token {f(r['rounds_seen_ms_per_token'], 2)}, chunks a pass {f(r['chunks_per_round'], 4)}")
    return "\n".join(out)


def render_chunk_detail(cd, name=""):
    f = lambda v, d=1: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    t = cd["tokens_per_chunk"]
    out = [f"## {name} chunk detail: {cd['requests']} requests, {cd['tokens_after_first']:,} tokens over "
           f"{cd['chunks_after_first']:,} chunks after the first: {f(cd['tokens_per_chunk_pooled'], 4)} tokens a chunk "
           f"(per request mean/p50/p90/p99 {f(t['mean'], 3)}/{f(t['p50'], 3)}/{f(t['p90'], 3)}/{f(t['p99'], 3)}); "
           f"{f(cd['chunks_per_decode_s'], 3)} chunks a second of decode", "",
           "| gap ms | n | share of gaps | share of gap time |", "|---|---|---|---|"]
    for h in cd["gap_hist"]:
        out.append(f"| [{h['lo']:g}, {'inf' if h['hi'] is None else format(h['hi'], 'g')}) | {h['n']:,} | "
                   f"{h['share_n']:.4f} | {h['share_time']:.4f} |")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# memory: TokenSpeed's --memory-log records (execution/memory_delta.py)

MEMORY_RECORD_RE = re.compile(r"(MemoryStep:|MemoryStatic:|MemoryWatchdog: dump|MemoryWatchdog: status)((?: \S+=\S*)+)")
MEMORY_GIB = float(1 << 30)


def memory_value(text):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_memory_line(raw):
    """One memory record of a server log line as {"record": "step"|"static"|"dump"|"status", fields...}, else None."""
    line = ANSI.sub("", raw.rstrip("\n"))
    m = MEMORY_RECORD_RE.search(line)
    if not m:
        return None
    kind = {"MemoryStep:": "step", "MemoryStatic:": "static", "MemoryWatchdog: dump": "dump",
            "MemoryWatchdog: status": "status"}[m.group(1)]
    rec = {"record": kind}
    for pair in m.group(2).split():
        k, _, v = pair.partition("=")
        rec[k] = v if k in ("kind", "files", "error") else memory_value(v)
    return rec


def load_memory_records(paths):
    recs = []
    for path in paths:
        with open(path, errors="replace") as fh:
            recs += [r for r in (parse_memory_line(l) for l in fh) if r is not None]
    return recs


def memory_used(r):
    """A step record's device-used bytes: the larger of its own reading and the watchdog's lowest free since the
    previous record (device_total - wd_min_free)."""
    used = r.get("device_used", 0)
    if r.get("wd_min_free") is not None and r.get("device_total"):
        used = max(used, r["device_total"] - r["wd_min_free"])
    return used


# Keys of a decomposition that are not terms of its sum (memory_decompose).
MEMORY_DECOMPOSE_NOTES = ("device_used", "check_sum", "used_from", "outside_other_at_record", "between_records")


def memory_decompose(r, static, peak=False):
    """Device used at record r as the sum of its terms (bytes). peak=True takes the step's allocator peaks (alloc_peak,
    reserved_peak) in place of the current values. The static terms come from the rank's MemoryStatic record.

    used_from names where device used came from: "record" (the record's own reading), "watchdog" (the watchdog's
    lowest free since the previous record, device_total - wd_min_free, which is larger) or "reserved_peak" (peak=True,
    the step's reserved peak, larger still). Under "watchdog" the sum pairs device used at the watchdog's moment with
    the allocator's terms at the record's, so outside_other holds whatever the device gained between the two; the
    decomposition is then approximate, and outside_other_at_record (the record's device used less reserved and the
    Petit heaps) and between_records (what the watchdog read beyond the record) split it. None of these notes, nor
    device_used, is a term of check_sum. fixed_workspace is the startup budget's hold-back at its full size, not bytes
    allocated: the part not allocated comes back as a negative share of startup_rest."""
    alloc = r["alloc_peak"] if peak else r["alloc"]
    reserved = r["reserved_peak"] if peak else r["reserved"]
    used = max(memory_used(r), reserved) if peak else memory_used(r)
    record_used = r.get("device_used", 0)
    used_from = ("reserved_peak" if peak and reserved > memory_used(r) else
                 "watchdog" if memory_used(r) > record_used else "record")
    if "weights_allocated" in static:  # the allocator bytes each model's weight load added (TokenSpeed weight_loader)
        weights = static["weights_allocated"] + static.get("draft_weights_allocated", 0)
    elif "weights_loaded" in static:  # the driver's free bytes across each load (also what loading put outside torch)
        weights = static["weights_loaded"] + static.get("draft_weights_loaded", 0)
    else:  # the memory summary's parameters and buffers (undercounts weights held outside them, e.g. packed MoE)
        weights = static.get("weights", 0) + static.get("draft_weights", 0) - static.get("vmm_weights", 0)
    kv = static.get("kv_arena", 0)
    fixed = static.get("fixed_workspace", 0)
    graphs = static.get("graph_pool_allocated", 0)
    petit = static.get("petit_heap_physical", 0)
    start = static.get("alloc")  # allocated bytes when serving began (MemoryStatic)
    terms = {
        "weights": weights,
        "kv_arena": kv,
        "fixed_workspace": fixed,
        "graph_pools_allocated": graphs,
    }
    if start is None:
        terms["torch_working"] = alloc - weights - kv - fixed - graphs
    else:
        # the rest of what was allocated at serving start (negative when the static terms overlap), and what
        # serving allocated since: the latter is exact whatever the static split
        terms["startup_rest"] = start - weights - kv - fixed - graphs
        terms["working_since_start"] = alloc - start
    terms.update({
        "fragmentation": reserved - alloc,
        "petit_heap_physical": petit,
        "outside_other": used - reserved - petit,
    })
    terms["device_used"] = used
    terms["check_sum"] = sum(v for k, v in terms.items() if k not in MEMORY_DECOMPOSE_NOTES)
    terms["used_from"] = used_from
    if used_from == "watchdog":
        terms["outside_other_at_record"] = record_used - reserved - petit
        terms["between_records"] = used - record_used
    return terms


def memory_summary(recs, start=None, end=None, bin_s=60.0, before=10, ranks=None):
    out = {}
    by_rank = collections.defaultdict(lambda: {"steps": [], "static": None, "dumps": [], "status": []})
    for r in recs:
        if ranks and r.get("rank") not in ranks:
            continue
        t = r.get("t")
        if r["record"] != "static" and t is not None and (start is not None and t < start or end is not None and t > end):
            continue
        slot = by_rank[r.get("rank")]
        if r["record"] == "step":
            slot["steps"].append(r)
        elif r["record"] == "static":
            slot["static"] = r
        elif r["record"] == "dump":
            slot["dumps"].append(r)
        else:
            slot["status"].append(r)
    for rank in sorted(k for k in by_rank if k is not None):
        d = by_rank[rank]
        steps = sorted(d["steps"], key=lambda r: (r["t"], r["step"]))
        static = d["static"] or {}
        res = {"rank": rank, "dp_rank": (steps[0] if steps else static).get("dp_rank"), "records": len(steps),
               "static": {k: v for k, v in static.items() if k not in ("record",)}, "dumps": d["dumps"],
               "status": d["status"]}
        if not steps:
            out[rank] = res
            continue
        t0 = steps[0]["t"]
        bins = collections.OrderedDict()
        for r in steps:
            b = int((r["t"] - t0) // bin_s)
            x = bins.setdefault(b, {"start": t0 + b * bin_s, "steps": 0, "kinds": collections.Counter()})
            x["steps"] += 1
            x["kinds"][r["kind"]] += 1
            vals = {"alloc": r["alloc"], "reserved": r["reserved"], "reserved_peak": r["reserved_peak"],
                    "device_used": memory_used(r), "fragmentation": r["reserved"] - r["alloc"],
                    "outside": r["device_used"] - r["reserved"]}
            if r.get("wd_min_free") is not None:
                vals["wd_min_free"] = r["wd_min_free"]
            for k, v in vals.items():
                lo, hi = x.get(k, (v, v))
                x[k] = (min(lo, v), max(hi, v))
        res["timeline"] = [{**x, "kinds": dict(x["kinds"])} for x in bins.values()]
        i_used = max(range(len(steps)), key=lambda i: (memory_used(steps[i]), -i))
        i_res = max(range(len(steps)), key=lambda i: (steps[i]["reserved_peak"], -i))

        def makeup(r):
            # extend_context_max / _sum: the extend rows' context before the step (TokenSpeed records that have them)
            return {k: r.get(k) for k in ("t", "step", "kind", "extend_tokens", "decode_rows", "decode_tokens", "reqs",
                                          "startup", "extend_context_max", "extend_context_sum")}

        res["peak_device_used"] = {**makeup(steps[i_used]), "device_used": memory_used(steps[i_used]),
                                   "device_used_record": steps[i_used]["device_used"],
                                   "wd_min_free": steps[i_used].get("wd_min_free"),
                                   "device_total": steps[i_used]["device_total"],
                                   "decomposition": memory_decompose(steps[i_used], static)}
        res["peak_reserved"] = {**makeup(steps[i_res]), "reserved_peak": steps[i_res]["reserved_peak"],
                                "alloc_peak": steps[i_res]["alloc_peak"],
                                "decomposition": memory_decompose(steps[i_res], static, peak=True)}
        res["before_peak"] = [{**makeup(r), "alloc": r["alloc"], "alloc_peak": r["alloc_peak"],
                               "reserved": r["reserved"], "reserved_peak": r["reserved_peak"],
                               "device_used": memory_used(r)} for r in steps[max(0, i_used - before):i_used + 1]]
        first = {}
        for k in ("retries", "ooms"):
            rose = next((r for p, r in zip(steps, steps[1:]) if r[k] > p[k]), None)
            if rose is None and steps[0][k] > 0:
                rose = steps[0]
            first[k] = {"last": steps[-1][k], "first_rose_step": rose["step"] if rose else None,
                        "first_rose_t": rose["t"] if rose else None}
        res["allocator"] = first
        costs = [r["cost_us"] for r in steps if "cost_us" in r and not r.get("cost_includes_snapshot")]
        snaps = [r["cost_us"] for r in steps if r.get("cost_includes_snapshot")]
        logs = [r["prev_log_us"] for r in steps if "prev_log_us" in r]
        span = steps[-1]["t"] - steps[0]["t"]
        res["cost"] = {"cost_us_median": _q(costs, 0.5), "cost_us_p99": _q(costs, 0.99),
                       "log_us_median": _q(logs, 0.5), "log_us_p99": _q(logs, 0.99),
                       "snapshot_records": len(snaps), "snapshot_cost_us_median": _q(snaps, 0.5),
                       "steps_per_s": (len(steps) - 1) / span if span > 0 else None}
        out[rank] = res
    return out


def _gib(v):
    return "-" if v is None else f"{v / MEMORY_GIB:.2f}"


def _memory_context(p):
    """The extend rows' context before a step, when its record has it (else nothing)."""
    if p.get("extend_context_max") is None:
        return ""
    return f"extend_context_max={p['extend_context_max']} extend_context_sum={p.get('extend_context_sum')} "


def render_memory(summary):
    lines = []
    for rank, res in summary.items():
        lines.append(f"== rank {rank} (dp_rank {res['dp_rank']}): {res['records']} step records")
        st = res["static"]
        if st:
            keys = [k for k in st if k not in ("t", "rank", "dp_rank", "gpu", "segments")]
            lines.append("static (GiB): " + " ".join(f"{k}={_gib(st[k])}" for k in keys))
        if not res["records"]:
            continue
        lines.append("timeline (GiB, min-max per bin): start_utc steps kinds | alloc | reserved | reserved_peak | "
                     "device_used | fragmentation | outside | wd_min_free")
        for b in res["timeline"]:
            def mm(k):
                return f"{_gib(b[k][0])}-{_gib(b[k][1])}" if k in b else "-"
            kinds = ",".join(f"{k}:{v}" for k, v in sorted(b["kinds"].items()))
            lines.append(f"  {_utc(b['start'])} {b['steps']} {kinds} | {mm('alloc')} | {mm('reserved')} | "
                         f"{mm('reserved_peak')} | {mm('device_used')} | {mm('fragmentation')} | {mm('outside')} | "
                         f"{mm('wd_min_free')}")
        for name, key in (("device-used peak", "peak_device_used"), ("reserved peak", "peak_reserved")):
            p = res[key]
            head = (f"{name}: {_utc(p['t'])} step {p['step']} kind={p['kind']} extend_tokens={p['extend_tokens']} "
                    + _memory_context(p) +
                    f"decode_rows={p['decode_rows']} reqs={p['reqs']}" + (" (startup)" if p.get("startup") else ""))
            if key == "peak_device_used":
                head += (f" device_used={_gib(p['device_used'])} (record {_gib(p['device_used_record'])}, "
                         f"watchdog min free {_gib(p['wd_min_free'])}) of {_gib(p['device_total'])}")
            else:
                head += f" reserved_peak={_gib(p['reserved_peak'])} alloc_peak={_gib(p['alloc_peak'])}"
            lines.append(head)
            dec = p["decomposition"]
            lines.append("  = " + " + ".join(f"{k} {_gib(v)}" for k, v in dec.items()
                                               if k not in MEMORY_DECOMPOSE_NOTES)
                         + f" = {_gib(dec['check_sum'])} (device used {_gib(dec['device_used'])})")
            if dec.get("used_from") == "watchdog":
                lines.append(f"  approximate: device used is the watchdog's lowest free between records, the other terms "
                             f"the record's; outside_other = {_gib(dec['outside_other_at_record'])} at the record + "
                             f"{_gib(dec['between_records'])} the device gained before the watchdog's reading "
                             "(the reserved peak below is one record's)")
            if dec.get("fixed_workspace"):
                lines.append(f"  fixed_workspace {_gib(dec['fixed_workspace'])} is the startup budget's hold-back, not "
                             "allocated bytes: what of it was not allocated is a negative part of startup_rest")
        a = res["allocator"]
        lines.append(f"allocator: retries={a['retries']['last']} (first rose at step {a['retries']['first_rose_step']}) "
                     f"ooms={a['ooms']['last']} (first rose at step {a['ooms']['first_rose_step']})")
        lines.append("before the device-used peak: utc step kind extend decode_rows reqs | alloc alloc_peak reserved "
                     "reserved_peak device_used (GiB)")
        for r in res["before_peak"]:
            lines.append(f"  {_utc(r['t'])} {r['step']} {r['kind']} {r['extend_tokens']} {r['decode_rows']} {r['reqs']} | "
                         f"{_gib(r['alloc'])} {_gib(r['alloc_peak'])} {_gib(r['reserved'])} {_gib(r['reserved_peak'])} "
                         f"{_gib(r['device_used'])}"
                         + (f" | context max {r['extend_context_max']} sum {r['extend_context_sum']}"
                            if r.get("extend_context_max") is not None else ""))
        c = res["cost"]
        lines.append(f"logger cost: record {c['cost_us_median']} us median, {c['cost_us_p99']} us p99; log line "
                     f"{c['log_us_median']} us median, {c['log_us_p99']} us p99; {c['snapshot_records']} largest-free "
                     f"reads, {c['snapshot_cost_us_median']} us median; {c['steps_per_s'] and round(c['steps_per_s'], 2)} "
                     "records/s")
        for dmp in res["dumps"]:
            lines.append(f"watchdog dump {dmp.get('n')}: {_utc(dmp['t'])} free={_gib(dmp.get('free'))} "
                         f"threshold={_gib(dmp.get('threshold'))} seconds={dmp.get('seconds')} "
                         f"pickle_bytes={dmp.get('pickle_bytes')} json_bytes={dmp.get('json_bytes')} files={dmp.get('files')}")
    return "\n".join(lines)


MEMORY_TABLE_RULE = ("one row a rank over the records read (the window's): static reserved (the startup record); "
                     "reserved peak (the largest reserved_peak) and G = reserved peak - static reserved; device-used "
                     "peak (memory_used: the record's device used, or the watchdog's lowest free between records when "
                     "lower) with its step and kind; minimum free = device_total - device-used peak; allocator "
                     "retries and OOMs (the last record's counters); watchdog dumps logged in the records read; "
                     "an 'all' row gives each column's minimum-maximum over the ranks")


def memory_table(summary):
    """The per-rank memory table of a memory_summary(): MEMORY_TABLE_RULE. Values in bytes (None when absent)."""
    rows = {}
    for rank, res in summary.items():
        st = res.get("static") or {}
        if not res.get("records"):
            rows[rank] = {"records": 0, "static_reserved": st.get("reserved")}
            continue
        pu, pr = res["peak_device_used"], res["peak_reserved"]
        a = res["allocator"]
        rows[rank] = {"records": res["records"], "static_reserved": st.get("reserved"),
                      "reserved_peak": pr["reserved_peak"],
                      "growth": None if st.get("reserved") is None else pr["reserved_peak"] - st["reserved"],
                      "device_used_peak": pu["device_used"], "device_used_peak_t": pu["t"],
                      "device_used_peak_step": pu["step"], "device_used_peak_kind": pu["kind"],
                      "device_total": pu["device_total"], "min_free": pu["device_total"] - pu["device_used"],
                      "retries": a["retries"]["last"], "ooms": a["ooms"]["last"], "dumps": len(res.get("dumps") or [])}
    span = {}
    for k in ("static_reserved", "reserved_peak", "growth", "device_used_peak", "min_free", "retries", "ooms", "dumps"):
        vals = [r[k] for r in rows.values() if r.get(k) is not None]
        span[k] = (min(vals), max(vals)) if vals else None
    return {"rule": MEMORY_TABLE_RULE, "ranks": rows, "all": span}


def render_memory_table(table):
    lines = ["| rank | records | static reserved | reserved peak | G (peak - static) | device-used peak (utc, step, kind) "
             "| minimum free | retries / OOMs | dumps |", "|---|---|---|---|---|---|---|---|---|"]
    for rank, r in table["ranks"].items():
        if not r["records"]:
            lines.append(f"| {rank} | 0 | {_gib(r['static_reserved'])} | - | - | - | - | - | - |")
            continue
        lines.append(f"| {rank} | {r['records']} | {_gib(r['static_reserved'])} | {_gib(r['reserved_peak'])} | "
                     f"{_gib(r['growth'])} | {_gib(r['device_used_peak'])} ({_utc(r['device_used_peak_t'])}, "
                     f"{r['device_used_peak_step']}, {r['device_used_peak_kind']}) | {_gib(r['min_free'])} | "
                     f"{r['retries']} / {r['ooms']} | {r['dumps']} |")
    a = table["all"]

    def mm(k, gib=True):
        if a.get(k) is None:
            return "-"
        lo, hi = a[k]
        return f"{_gib(lo)}-{_gib(hi)}" if gib else f"{lo}-{hi}"
    lines.append(f"| all | | {mm('static_reserved')} | {mm('reserved_peak')} | {mm('growth')} | {mm('device_used_peak')} | "
                 f"{mm('min_free')} | {mm('retries', False)} / {mm('ooms', False)} | {mm('dumps', False)} |")
    lines.append(f"GiB = 2^30 B; {table['rule']}")
    return "\n".join(lines)


START_PREDICT_RULE = (
    "TokenSpeed sizes the KV pool from the free memory F at its cache profile less (1 - u) x T0, T0 the lowest free "
    "memory over the ranks after communication init (layers/attention/utils.py: free - (1 - u) x T0), less the "
    "CUDA-graph reserve and the fixed attention workspace, in parents of parent_bytes. From one start at u: F = "
    "(budget_bytes + graph reserve) / 2^30 + (1 - u) x T0 GiB; at u': parents = floor(((F - (1 - u') x T0) x 2^30 - "
    "graph' - workspace') / parent_bytes) (graph' and workspace' the start's unless given; parents counts the null "
    "parent, so usable = parents - 1, which the `Cache resident` line logs), KV GiB = parents x parent_bytes / 2^30; "
    "free after start(u') = free after start(u) - (u' - u) x T0 per rank (min and max over the ranks: the graph "
    "reserve, workspace and weights move the KV pool, not free memory), device used = device total - free; hour "
    "minimum free = free after start - the serving draw (a measured hour's free after start minus its minimum free). "
    "Exact at the logged start; the free memory is the summary's, rounded to 0.01 GB (GiB). Weight bytes the predicted "
    "start adds before its cache profile (--weight-bytes W, e.g. redundant experts' replicas and their larger Petit "
    "heap) leave F: parents = floor(((F - (1 - u') x T0) x 2^30 - graph' - workspace' - W) / parent_bytes), free "
    "after start unchanged.")
INIT_COMM_RE = re.compile(r"Init comm buff end\. Avail mem=([0-9.]+) GB")
GRAPH_RESERVE_RE = re.compile(r"CUDA-graph memory reserve: (\d+) bytes")
CACHE_RESIDENT_RE = re.compile(r"Cache resident: .*?parent_bytes=(\d+), parents=(\d+),.*?arena_bytes=(\d+), "
                               r"fixed_workspace_bytes=(\d+), budget_bytes=(\d+)")
UTILIZATION_RE = re.compile(r"ServerArgs\(.*?\bgpu_memory_utilization=([0-9.]+)")
SUMMARY_HEAD_RE = re.compile(r"Device memory summary \(rank (\d+)")
SUMMARY_ROW_RE = re.compile(r"\|\s*(Device free|Device total)\s*\|\s*([0-9.]+)\s*\|")


def start_memory_terms(paths):
    """The memory terms a TokenSpeed start logs (START_PREDICT_RULE), from its server log(s): t0_gib (the lowest Init
    comm buff end free memory) and t0_values, utilization (the first ServerArgs dump's gpu_memory_utilization, None
    without one), graph_reserve_bytes, parent_bytes, parents_logged (usable), arena_bytes, fixed_workspace_bytes and
    budget_bytes (each the distinct values the lines hold: the first is used, and `agree` says whether every line held
    the same), free_gib {rank: Device free of its first summary}, device_total_gib. A term the log lacks is None."""
    t0, graph, cache, util, free, total = [], [], [], None, {}, None
    rank = None
    for path in paths:
        with open(path, errors="replace") as fh:
            for raw in fh:
                line = ANSI.sub("", raw)
                m = INIT_COMM_RE.search(line)
                if m:
                    t0.append(float(m.group(1)))
                m = GRAPH_RESERVE_RE.search(line)
                if m:
                    graph.append(int(m.group(1)))
                m = CACHE_RESIDENT_RE.search(line)
                if m:
                    cache.append(tuple(int(x) for x in m.groups()))
                if util is None:
                    m = UTILIZATION_RE.search(line)
                    if m:
                        util = float(m.group(1))
                m = SUMMARY_HEAD_RE.search(line)
                if m:
                    rank = int(m.group(1))
                    continue
                m = SUMMARY_ROW_RE.search(line)
                if m and rank is not None:
                    if m.group(1) == "Device free":
                        free.setdefault(rank, float(m.group(2)))
                    else:
                        total = total if total is not None else float(m.group(2))
                        rank = None
    first = cache[0] if cache else (None,) * 5
    return {"t0_gib": min(t0) if t0 else None, "t0_values": sorted(set(t0)), "utilization": util,
            "graph_reserve_bytes": graph[0] if graph else None, "parent_bytes": first[0], "parents_logged": first[1],
            "arena_bytes": first[2], "fixed_workspace_bytes": first[3], "budget_bytes": first[4],
            "agree": {"graph_reserve": len(set(graph)) <= 1, "cache_resident": len(set(cache)) <= 1},
            "lines": {"init_comm": len(t0), "graph_reserve": len(graph), "cache_resident": len(cache),
                      "summaries": len(free)},
            "free_gib": dict(sorted(free.items())), "device_total_gib": total}


def predict_utilization(terms, utilizations, graph_bytes=None, workspace_bytes=None, free_terms=None, draw=None,
                        weight_bytes=0):
    """START_PREDICT_RULE over `terms` (start_memory_terms of the reference start): per utilization u' its parents
    (counting the null parent), usable parents, KV GiB, free after start (min, max over the ranks), device used after
    start (min, max) and, with draw (min, max GiB), the hour's minimum free (min, max). graph_bytes / workspace_bytes
    replace the reference start's terms for the predicted start; free_terms (another start's start_memory_terms)
    gives free after start and its utilization; weight_bytes the device bytes the predicted start adds before its cache
    profile (its KV pool loses them). The arithmetic is the r1-args-audit kv_ladder.py's, term for term."""
    G = 1 << 30
    need = ("t0_gib", "utilization", "graph_reserve_bytes", "parent_bytes", "fixed_workspace_bytes", "budget_bytes")
    missing = [k for k in need if terms.get(k) is None]
    ft = free_terms or terms
    if not ft.get("free_gib") or ft.get("utilization") is None:
        missing.append("free_gib/utilization of the free-after-start start")
    if missing:
        raise ValueError(f"the start log lacks {', '.join(missing)}")
    t0, u = terms["t0_gib"], terms["utilization"]
    graph = terms["graph_reserve_bytes"] if graph_bytes is None else graph_bytes
    work = terms["fixed_workspace_bytes"] if workspace_bytes is None else workspace_bytes
    pb = terms["parent_bytes"]
    F = (terms["budget_bytes"] + terms["graph_reserve_bytes"]) / G + (1 - u) * t0
    fr = (min(ft["free_gib"].values()), max(ft["free_gib"].values()))
    total = ft.get("device_total_gib") or terms.get("device_total_gib")
    rows = []
    for up in utilizations:
        n = (int((F - (1 - up) * t0) * G) - graph - work - weight_bytes) // pb
        fa = [f - (up - ft["utilization"]) * t0 for f in fr]
        row = {"utilization": up, "parents": n, "usable_parents": n - 1, "kv_gib": n * pb / G, "free_after_start_gib": fa,
               "device_used_after_start_gib": None if total is None else [total - fa[1], total - fa[0]],
               "hour_minimum_free_gib": None if draw is None else [fa[0] - draw[1], fa[1] - draw[0]]}
        rows.append(row)
    return {"rule": START_PREDICT_RULE, "F_gib": F, "t0_gib": t0, "reference_utilization": u,
            "free_reference_utilization": ft["utilization"], "graph_reserve_bytes": graph, "fixed_workspace_bytes": work,
            "weight_bytes": weight_bytes,
            "parent_bytes": pb, "free_after_start_reference_gib": list(fr), "device_total_gib": total,
            "draw_gib": list(draw) if draw else None, "rows": rows}


def render_predict_utilization(res, terms):
    def rng(v, nd=2):
        return "-" if v is None else f"{v[0]:.{nd}f}-{v[1]:.{nd}f}"
    out = [f"reference start: u {res['reference_utilization']}, T0 {res['t0_gib']} GiB, budget {terms['budget_bytes']} B, "
           f"graph reserve {terms['graph_reserve_bytes']} B, workspace {terms['fixed_workspace_bytes']} B, parents "
           f"{terms['parents_logged']} usable (arena {terms['arena_bytes']} B), free after start "
           f"{rng(res['free_after_start_reference_gib'])} GiB at u {res['free_reference_utilization']}",
           f"F {res['F_gib']:.3f} GiB; predicted start: graph {res['graph_reserve_bytes']} B, workspace "
           f"{res['fixed_workspace_bytes']} B"
           + (f", weights +{res['weight_bytes']} B" if res.get("weight_bytes") else "")
           + f"; draw {rng(res['draw_gib'], 1)} GiB",
           "| u | parents (usable) | KV GiB | free after start GiB | device used after start GiB | hour minimum free GiB |",
           "|---|---|---|---|---|---|"]
    for r in res["rows"]:
        out.append(f"| {r['utilization']:.2f} | {r['parents']} ({r['usable_parents']}) | {r['kv_gib']:.2f} | "
                   f"{rng(r['free_after_start_gib'])} | {rng(r['device_used_after_start_gib'])} | "
                   f"{rng(r['hour_minimum_free_gib'])} |")
    return "\n".join(out)


def predict_utilization_main(a, ap):
    import json
    def fractions(text, name):
        try:
            vals = [float(x) for x in text.split(",") if x.strip()]
        except ValueError:
            vals = []
        if not vals or any(not 0 < v < 1 for v in vals):
            ap.error(f"{name} {text}: expected comma-separated fractions in (0, 1)")
        return vals
    us = fractions(a.predict_utilization, "--predict-utilization")
    draw = None
    if a.draw:
        try:
            draw = tuple(float(x) for x in a.draw.split(","))
        except ValueError:
            draw = ()
        if len(draw) != 2 or draw[0] > draw[1] or draw[0] < 0:
            ap.error(f"--draw {a.draw}: expected MIN,MAX GiB with 0 <= MIN <= MAX")
    terms = start_memory_terms(a.log)
    if a.utilization is not None:
        terms["utilization"] = fractions(str(a.utilization), "--utilization")[0]
    free_terms = start_memory_terms([a.free_from]) if a.free_from else None
    try:
        res = predict_utilization(terms, us, a.graph_bytes, a.workspace_bytes, free_terms, draw, a.weight_bytes or 0)
    except ValueError as exc:
        print(f"batch_log.py memory --predict-utilization: {' '.join(a.log)}: {exc}", file=sys.stderr)
        return 1
    res["terms"] = terms
    if free_terms is not None:
        res["free_terms"] = free_terms
    print(json.dumps(res, indent=1) if a.json else render_predict_utilization(res, terms))
    return 0


def memory_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py memory", description="TokenSpeed --memory-log records, per rank")
    ap.add_argument("log", nargs="+")
    ap.add_argument("--window", help="START,END (ISO 8601; UTC without an offset)")
    ap.add_argument("--bin-s", type=float, default=60.0)
    ap.add_argument("--before", type=int, default=10)
    ap.add_argument("--rank", type=int, action="append", help="global rank (repeatable); default every rank")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--table", action="store_true",
                    help="one row a rank (static reserved, reserved peak, its growth, device-used peak, minimum free, "
                         "retries/OOMs, dumps) and their range over the ranks, instead of the timelines "
                         "(MEMORY_TABLE_RULE); with --json the table as JSON")
    ap.add_argument("--predict-utilization", metavar="U1,U2,...",
                    help="instead of the records: the KV pool, free after start and hour minimum free at these "
                         "--gpu-memory-utilization values, from LOG's start lines (START_PREDICT_RULE)")
    ap.add_argument("--utilization", type=float, help="--predict-utilization: LOG's own utilization (default its "
                    "ServerArgs gpu_memory_utilization)")
    ap.add_argument("--free-from", metavar="LOG", help="--predict-utilization: free after start (and its utilization) "
                    "from this start's log instead of LOG's")
    ap.add_argument("--graph-bytes", type=int, help="--predict-utilization: the predicted start's CUDA-graph reserve "
                    "(default LOG's)")
    ap.add_argument("--workspace-bytes", type=int, help="--predict-utilization: the predicted start's fixed workspace "
                    "(default LOG's)")
    ap.add_argument("--draw", metavar="MIN,MAX", help="--predict-utilization: the serving draw, an hour's free after "
                    "start minus its minimum free (GiB), for the hour-minimum column")
    ap.add_argument("--weight-bytes", type=int, help="--predict-utilization: device bytes the predicted start adds "
                    "before its cache profile over LOG's (e.g. redundant experts' replicas), which its KV pool loses")
    a = ap.parse_args(argv)
    if a.predict_utilization is not None:
        if a.table or a.window or a.rank:
            ap.error("--predict-utilization reads the start lines only: no --table, --window or --rank")
        return predict_utilization_main(a, ap)
    if any(v is not None for v in (a.utilization, a.free_from, a.graph_bytes, a.workspace_bytes, a.draw,
                                   a.weight_bytes)):
        ap.error("--utilization, --free-from, --graph-bytes, --workspace-bytes, --draw and --weight-bytes go with "
                 "--predict-utilization")
    if a.bin_s <= 0:
        ap.error("--bin-s must be positive")
    start = end = None
    if a.window:
        _, start, end = closed_window(ap, "memory=" + a.window)
    recs = load_memory_records(a.log)
    if not any(r["record"] == "step" for r in recs):
        print(f"batch_log.py memory: no MemoryStep record in {' '.join(a.log)} (was the server run with --memory-log?)",
              file=sys.stderr)
        return 1
    res = memory_summary(recs, start, end, a.bin_s, a.before, a.rank)
    if a.table:
        table = memory_table(res)
        print(json.dumps(table, indent=1, default=str) if a.json else render_memory_table(table))
        return 0
    print(json.dumps(res, indent=1, default=str) if a.json else render_memory(res))
    return 0


DUMP_FREE_BUCKETS = ((2 << 20, "<2MiB"), (64 << 20, "2-64MiB"), (512 << 20, "64-512MiB"), (1 << 30, "512MiB-1GiB"),
                     (None, ">=1GiB"))


def dump_site(frames, n=4):
    """An allocation site: the first n frames outside torch and contextlib, 'name@file:line < ...'."""
    keep = [f for f in frames or () if "/torch/" not in f.get("filename", "") and "contextlib" not in f.get("filename", "")]
    return " < ".join(f"{f.get('name')}@{str(f.get('filename', '')).rsplit('/', 1)[-1]}:{f.get('line')}" for f in keep[:n])


def memory_dump_summary(snapshot, meta=None, top=10, frames=4):
    """Summary of one torch.cuda.memory._dump_snapshot dict (segments, device_traces) and the watchdog JSON."""
    out = {"states": {}, "groups": [], "free_blocks": {}, "largest_live": [], "pending_sites": [], "trace": None}
    if meta:
        ms = meta.get("memory_stats") or {}
        keys = ("allocated_bytes.all.current", "reserved_bytes.all.current", "active_bytes.all.current",
                "inactive_split_bytes.all.current", "allocated_bytes.all.peak", "reserved_bytes.all.peak",
                "segment.all.current", "num_device_alloc", "num_device_free", "num_alloc_retries", "num_ooms",
                "num_sync_all_streams")
        out["trigger"] = meta.get("trigger")
        out["memory_stats"] = {k: ms.get(k) for k in keys if k in ms}
    groups, live, pend, free = {}, {}, {}, []
    for seg in snapshot.get("segments", ()):
        key = (seg.get("stream"), str(tuple(seg.get("segment_pool_id") or ())), seg.get("segment_type"))
        g = groups.setdefault(key, {"stream": key[0], "pool": key[1], "type": key[2], "segments": 0, "reserved": 0,
                                    "live": 0, "pending_free": 0, "cached_free": 0, "largest_cached_free": 0})
        g["segments"] += 1
        g["reserved"] += seg.get("total_size", 0)
        for b in seg.get("blocks", ()):
            st, size = b.get("state"), b.get("size", 0)
            s = out["states"].setdefault(st, {"blocks": 0, "bytes": 0})
            s["blocks"] += 1
            s["bytes"] += size
            if st == "active_allocated":
                g["live"] += size
                k = (size, dump_site(b.get("frames"), frames))
                live[k] = live.get(k, 0) + 1
            elif st == "active_pending_free":
                g["pending_free"] += size
                k = (size, dump_site(b.get("frames"), frames))
                pend[k] = pend.get(k, 0) + 1
            elif st == "inactive":
                g["cached_free"] += size
                g["largest_cached_free"] = max(g["largest_cached_free"], size)
                free.append(size)
    out["groups"] = sorted(groups.values(), key=lambda g: -g["reserved"])
    buckets = {}
    for size in free:
        name = next(n for lim, n in DUMP_FREE_BUCKETS if lim is None or size < lim)
        b = buckets.setdefault(name, {"blocks": 0, "bytes": 0})
        b["blocks"] += 1
        b["bytes"] += size
    out["free_blocks"] = {"blocks": len(free), "bytes": sum(free), "largest": max(free, default=0),
                          "buckets": {n: buckets[n] for _, n in DUMP_FREE_BUCKETS if n in buckets}}
    out["largest_live"] = [{"size": k[0], "count": n, "bytes": k[0] * n, "site": k[1]}
                           for k, n in sorted(live.items(), key=lambda kv: (-kv[0][0] * kv[1], -kv[0][0]))[:top]]
    out["pending_sites"] = [{"size": k[0], "count": n, "bytes": k[0] * n, "site": k[1]}
                            for k, n in sorted(pend.items(), key=lambda kv: -kv[0][0] * kv[1])[:top]]
    traces = [t for t in snapshot.get("device_traces") or () if any(e.get("action") != "snapshot" for e in t)]
    if traces:
        tr = max(traces, key=len)
        t0 = tr[0].get("time_us", 0)
        actions, seg_sites, alloc, pending, held, best = {}, {}, 0, 0, {}, (0, None, 0)
        for e in tr:
            a = e.get("action")
            actions[a] = actions.get(a, 0) + 1
            if a == "alloc":
                alloc += e.get("size", 0)
            elif a == "free_requested":
                alloc -= e.get("size", 0)
                pending += e.get("size", 0)
                held[e.get("addr")] = e.get("size", 0)
            elif a == "free_completed" and e.get("addr") in held:
                pending -= held.pop(e.get("addr"))
            elif a == "segment_alloc":
                k = dump_site(e.get("frames"), frames)
                r = seg_sites.setdefault(k, {"site": k, "segments": 0, "bytes": 0})
                r["segments"] += 1
                r["bytes"] += e.get("size", 0)
            if pending > best[0]:
                best = (pending, round((e.get("time_us", t0) - t0) / 1e6, 3), alloc)
        out["trace"] = {"entries": len(tr), "span_s": round((tr[-1].get("time_us", t0) - t0) / 1e6, 3),
                        "actions": actions, "max_pending_free": best[0], "max_pending_free_at_s": best[1],
                        "live_change_then": best[2],
                        "segment_alloc_sites": sorted(seg_sites.values(), key=lambda r: -r["bytes"])[:top]}
    return out


def render_memory_dump(name, res):
    G = float(1 << 30)
    out = [f"== {name}"]
    t = res.get("trigger") or {}
    if t:
        out.append(f"trigger: utc {_utc(t['time']) if t.get('time') else None} dump {t.get('dump_index')} slot {t.get('slot')} "
                   f"free {t.get('free_bytes', 0) / G:.2f} GiB of {t.get('total_bytes', 0) / G:.2f} "
                   f"(threshold {t.get('threshold_bytes', 0) / G:.2f}) snapshot_s {t.get('snapshot_seconds')}")
    ms = res.get("memory_stats") or {}
    if ms:
        out.append("memory_stats: " + " ".join(
            f"{k}={v / G:.2f}GiB" if k.endswith(("_bytes.all.current", "_bytes.all.peak")) else f"{k}={v}"
            for k, v in ms.items()))
    out.append("block states (GiB): " + " ".join(f"{k}={v['bytes'] / G:.2f} ({v['blocks']} blocks)"
                                                 for k, v in sorted(res["states"].items())))
    out.append("segments by stream / pool / type (GiB): segments reserved live pending_free cached_free largest_cached_free")
    for g in res["groups"]:
        if g["reserved"] >= (64 << 20):
            out.append(f"  stream {g['stream']} pool {g['pool']} {g['type']}: {g['segments']} {g['reserved'] / G:.2f} "
                       f"{g['live'] / G:.2f} {g['pending_free'] / G:.2f} {g['cached_free'] / G:.2f} "
                       f"{g['largest_cached_free'] / G:.3f}")
    fb = res["free_blocks"]
    out.append(f"cached-free blocks: {fb['blocks']} blocks {fb['bytes'] / G:.2f} GiB, largest {fb['largest'] / G:.3f} GiB; " +
               " ".join(f"{n}: {b['blocks']}/{b['bytes'] / G:.2f}GiB" for n, b in fb["buckets"].items()))
    out.append("largest live allocations (count x GiB = GiB | site):")
    out += [f"  {r['count']} x {r['size'] / G:.3f} = {r['bytes'] / G:.2f} | {r['site']}" for r in res["largest_live"]]
    out.append("pending-free blocks (count x GiB = GiB | site):")
    out += [f"  {r['count']} x {r['size'] / G:.3f} = {r['bytes'] / G:.2f} | {r['site']}" for r in res["pending_sites"]]
    tr = res.get("trace")
    if tr:
        out.append(f"history: {tr['entries']} entries over {tr['span_s']} s, actions {tr['actions']}; most pending free at once "
                   f"{tr['max_pending_free'] / G:.2f} GiB at +{tr['max_pending_free_at_s']} s (live then "
                   f"{tr['live_change_then'] / G:+.2f} GiB against the history's start)")
        out.append("  new segments by site (segments, GiB | site):")
        out += [f"    {r['segments']} {r['bytes'] / G:.2f} | {r['site']}" for r in tr["segment_alloc_sites"]]
    return "\n".join(out)


def memory_dump_main(argv):
    import argparse, json, pickle
    ap = argparse.ArgumentParser(prog="batch_log.py memory-dump",
                                 description="TokenSpeed memory watchdog dumps (memwatch-*.pickle and their .json)")
    ap.add_argument("pickle", nargs="+")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = {}
    for p in a.pickle:
        with open(p, "rb") as fh:
            snap = pickle.load(fh)
        meta = None
        side = p[:-len(".pickle")] + ".json" if p.endswith(".pickle") else None
        if side and os.path.exists(side):
            with open(side) as fh:
                meta = json.load(fh)
        res[p] = memory_dump_summary(snap, meta, a.top, a.frames)
    print(json.dumps(res, indent=1, default=str) if a.json else "\n".join(render_memory_dump(p, r) for p, r in res.items()))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# step-makeup: what a prefill-carrying step holds, per rank and over all ranks (the per-request prefill cap's measures)

STEP_MAKEUP_RULE = (
    "a prefill-carrying step is one Prefill or Mix batch line of a rank in [START, END) (TokenSpeed writes one per "
    "dispatched round that holds extend rows); its prompt tokens are #new-token less --verify-rows tokens per decode "
    "row (#running-req - #new-seq), its requests with prompt tokens #new-seq: the extend rows, every request with "
    "prompt tokens in the step, a running request's next chunk and a new admission alike (ts-control batch_log.rs "
    "log_extend: #new-seq = ForwardBatchView.num_extends = the scheduler's ForwardBatch::NumExtends(), one row per "
    "PrefillOperation, first chunk or later); 'all' pools every rank's steps, its per-second rates are per rank (the "
    "pooled count / ranks / window). With --memory-log's MemoryStep records in the window (kind prefill or mixed) the "
    "same steps' extend_tokens and extend rows (reqs - decode_rows) are compared per rank as multisets (memory_check).")
STEP_CAP_RULE = (
    "cap at T on an uncapped log (--threshold T; the cap applies while more than one request is running or waiting, "
    "here #running-req + #queue-req > 1 on the line, to every row): a step is capped (exact) when it is eligible and its "
    "P prompt tokens exceed S x T over its S rows (some row holds more than T); not capped (exact) when P <= T or it is "
    "not eligible; otherwise (T < P <= S x T, eligible) undecided by the line. capped_steps_bounds = [exact, exact + "
    "undecided]; capped_requests_bounds = [exact steps, sum over eligible steps of min(S, P // (T + 1))] (each capped "
    "row holds more than T). A counterfactual on this log's schedule: the cap would change the steps after it. On a "
    "capped log the lines' #capped-req K gives capped steps (K >= 1) and capped requests (sum of K) directly.")


def _dist(xs, hist=False):
    """n, mean, p10, median, p90, max (numerics/range_compare.py percentile, linear) and, with hist, {value: count}."""
    out = {"n": len(xs), "mean": (sum(xs) / len(xs)) if xs else None, "p10": percentile(xs, 0.1),
           "median": percentile(xs, 0.5), "p90": percentile(xs, 0.9), "max": max(xs) if xs else None}
    if hist:
        out["hist"] = {str(k): v for k, v in sorted(collections.Counter(xs).items())}
    return out


def step_cap_class(e, prompt, threshold):
    """STEP_CAP_RULE for one Prefill/Mix line with `prompt` prompt tokens: ("capped" | "not" | "undecided", the most
    rows that can exceed threshold)."""
    rows = e.get("new_seq") or 0
    eligible = (e.get("running") or 0) + (e.get("queue") or 0) > 1
    if not eligible or prompt <= threshold or rows <= 0:
        return "not", 0
    most = min(rows, prompt // (threshold + 1))
    return ("capped" if prompt > rows * threshold else "undecided"), most


def step_makeup(events, start, end, verify_rows=0, threshold=None, memory=None):
    """STEP_MAKEUP_RULE (and STEP_CAP_RULE with threshold) over the Prefill/Mix lines of events in [start, end), per
    rank and "all"; memory: batch_log.parse_memory_line records of the same log (MemoryStep ones are compared)."""
    seconds = end - start
    lines = [e for e in events if e["kind"] in ("Prefill", "Mix") and e.get("ts") is not None and start <= e["ts"] < end]
    ranks = sorted({e["dp_rank"] for e in events if e["kind"] in ROUND_LINE_KINDS and e.get("ts") is not None
                    and start <= e["ts"] < end})
    by = collections.defaultdict(list)
    for e in lines:
        by[e["dp_rank"]].append(e)
    mem = collections.defaultdict(list)
    for r in memory or []:
        if r.get("record") == "step" and r.get("kind") in ("prefill", "mixed") and start <= (r.get("t") or 0) < end:
            mem[r.get("dp_rank", 0)].append(r)

    def block(ls, n_ranks):
        prompt = [line_prompt_tokens(e, verify_rows) for e in ls]
        rows = [e.get("new_seq") or 0 for e in ls]
        out = {"steps": len(ls), "steps_per_s": len(ls) / seconds / max(n_ranks, 1) if seconds else None,
               "steps_by_kind": {k: sum(1 for e in ls if e["kind"] == k) for k in ("Prefill", "Mix")},
               "prompt_tokens": sum(prompt), "prompt_tokens_per_s": sum(prompt) / seconds / max(n_ranks, 1)
               if seconds else None,
               "prompt_tokens_a_step": _dist(prompt), "requests_a_step": _dist(rows, hist=True),
               "prompt_tokens_a_request_a_step": _dist([p / n for p, n in zip(prompt, rows) if n])}
        capped = [e.get("capped") for e in ls]
        if any(k is not None for k in capped):
            ks = [k or 0 for k in capped]
            out["capped_log"] = {"lines_with_field": sum(1 for k in capped if k is not None),
                                 "capped_steps": sum(1 for k in ks if k >= 1), "capped_requests": sum(ks),
                                 "capped_requests_a_capped_step": _dist([k for k in ks if k >= 1])}
        if threshold is not None:
            cls = [step_cap_class(e, p, threshold) for e, p in zip(ls, prompt)]
            exact = sum(1 for c, _ in cls if c == "capped")
            und = sum(1 for c, _ in cls if c == "undecided")
            out["threshold"] = {"T": threshold, "eligible_steps": sum(
                1 for e in ls if (e.get("running") or 0) + (e.get("queue") or 0) > 1),
                "steps_above_T": sum(1 for p in prompt if p > threshold),
                "capped_exact": exact, "undecided": und, "not_capped_exact": len(ls) - exact - und,
                "capped_steps_bounds": [exact, exact + und],
                "capped_requests_bounds": [exact, sum(m for _, m in cls)]}
        return out

    res = {"rule": STEP_MAKEUP_RULE, "cap_rule": STEP_CAP_RULE if threshold is not None else None,
           "window": [start, end], "seconds": seconds, "verify_rows": verify_rows, "ranks": [str(k) for k in ranks],
           "per_rank": {str(k): block(by.get(k, []), 1) for k in ranks}, "all": block(lines, len(ranks))}
    if mem:
        check = {}
        for k in ranks:
            got = mem.get(k, [])
            a = sorted((line_prompt_tokens(e, verify_rows), e.get("new_seq") or 0) for e in by.get(k, []))
            b = sorted((r.get("extend_tokens") or 0, (r.get("reqs") or 0) - (r.get("decode_rows") or 0)) for r in got)
            check[str(k)] = {"memory_steps": len(got), "line_steps": len(a),
                             "memory_extend_tokens": sum(x for x, _ in b), "line_prompt_tokens": sum(x for x, _ in a),
                             "equal": a == b}
        res["memory_check"] = {"source": "MemoryStep records (--memory-log), kind prefill|mixed", "per_rank": check,
                               "all_equal": all(v["equal"] for v in check.values())}
    return res


CHUNK_POSITIONS_RULE = (
    "every request finished in [START, END) (ts-control's event=ts_request_finished line: prompt_tokens P, "
    "cached_tokens K) computed positions [K, P) in chunks of at most CAP tokens (the per-request prefill cap, "
    "--long-prefill-token-threshold) starting at K: chunk i covers [K + i CAP, min(K + (i + 1) CAP, P)); a chunk's "
    "start S is its position in its request, C its tokens. Token-weighted: each chunk counts C times (the share of "
    "computed prefill tokens). mean_mid = sum C (S + C/2) / sum C, the mean position of a computed token, which a "
    "per-row cost linear in the row's visible history multiplies; requests whose prompt was fully cached (K >= P) "
    "compute nothing. first_chunk_after_prefix: the first chunk (min(CAP, P - K) tokens) of every request with a "
    "prefix-cache hit (K > 0) that computed tokens: count, mean, median and the K-weighted mean of its size, the rows "
    "a step adds at the position the log's #cached-token names. size_by_kib: chunks by size in 1 KiB-token bins "
    "('<Nk': N - 1 to N x 1024 tokens, the last bin holding the cap).")


def chunk_positions(requests, start, end, cap):
    """CHUNK_POSITIONS_RULE over request_lines output: the computed prefill chunks' starts S and sizes C."""
    chunks = []
    firsts = []
    n = 0
    for e in requests:
        if e.get("kind") != "finished" or e.get("ts") is None or not start <= e["ts"] < end:
            continue
        p, k = e.get("prompt_tokens") or 0, e.get("cached_tokens") or 0
        n += 1
        if 0 < k < p:
            firsts.append((min(cap, p - k), k))
        s = k
        while s < p:
            c = min(cap, p - s)
            chunks.append((s, c))
            s += c
    chunks.sort()
    total = sum(c for _, c in chunks)

    def wq(q):
        acc = 0
        for s, c in chunks:
            acc += c
            if acc >= q * total:
                return s
        return None

    sizes = collections.Counter(c for _, c in chunks)
    return {"rule": CHUNK_POSITIONS_RULE, "cap": cap, "requests_finished": n, "chunks": len(chunks),
            "computed_tokens": total,
            "start_token_weighted": {f"p{int(q * 100)}": wq(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
            "start_max": chunks[-1][0] if chunks else None,
            "mean_mid": sum(c * (s + c / 2) for s, c in chunks) / total if total else None,
            "full_cap_chunks": sizes.get(cap, 0),
            "full_cap_token_share": sizes.get(cap, 0) * cap / total if total else None,
            "size_by_kib": {f"<{(b + 1)}k": sum(n_ for c, n_ in sizes.items() if b * 1024 <= c < (b + 1) * 1024)
                            for b in range(-(-cap // 1024))},
            "first_chunk_after_prefix": {
                "requests": len(firsts),
                "mean_tokens": sum(c for c, _ in firsts) / len(firsts) if firsts else None,
                "median_tokens": statistics.median(c for c, _ in firsts) if firsts else None,
                "prefix_weighted_mean_tokens": (sum(c * k for c, k in firsts) / sum(k for _, k in firsts)
                                                if firsts else None)}}


def render_chunk_positions(res):
    f = lambda x: "-" if x is None else f"{x:,.0f}"  # noqa: E731
    q = res["start_token_weighted"]
    return "\n".join([
        f"## prefill chunk positions (cap {res['cap']}): {res['requests_finished']} requests finished, "
        f"{res['chunks']} chunks, {f(res['computed_tokens'])} computed tokens",
        "| token-weighted chunk start p10 / p25 / p50 / p75 / p90 / p99 / max | mean position of a computed token "
        "(mean_mid) | full-cap chunks (token share) |", "|---|---|---|",
        f"| {' / '.join(f(q[k]) for k in ('p10', 'p25', 'p50', 'p75', 'p90', 'p99'))} / {f(res['start_max'])} | "
        f"{f(res['mean_mid'])} | {res['full_cap_chunks']} ("
        f"{'-' if res['full_cap_token_share'] is None else format(res['full_cap_token_share'], '.3f')}) |",
        f"chunks by size: {res['size_by_kib']}",
        "first chunk after a prefix-cache hit: {requests} requests, mean {m} / median {d} tokens, prefix-weighted "
        "mean {w}".format(requests=res["first_chunk_after_prefix"]["requests"],
                          m=f(res["first_chunk_after_prefix"]["mean_tokens"]),
                          d=f(res["first_chunk_after_prefix"]["median_tokens"]),
                          w=f(res["first_chunk_after_prefix"]["prefix_weighted_mean_tokens"]))])


def render_step_makeup(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    out = [f"## {name} step makeup over {res['seconds']:.1f} s, verify rows {res['verify_rows']}",
           "| rank | prefill-carrying steps | a second | prompt tokens a step mean / p10 / median / p90 / max | "
           "requests a step mean / p10 / median / p90 / max | capped (log) steps / requests | "
           "cap at T: exact / undecided -> steps bounds; requests bounds |", "|" + "---|" * 7]
    for k, b in list(res["per_rank"].items()) + [("all", res["all"])]:
        p, q = b["prompt_tokens_a_step"], b["requests_a_step"]
        cl = b.get("capped_log")
        th = b.get("threshold")
        out.append(f"| {k} | {b['steps']} | {f(b['steps_per_s'], 3)} | {f(p['mean'])} / {f(p['p10'], 0)} / "
                   f"{f(p['median'], 0)} / {f(p['p90'], 0)} / {f(p['max'], 0)} | {f(q['mean'], 2)} / {f(q['p10'], 0)} / "
                   f"{f(q['median'], 0)} / {f(q['p90'], 0)} / {f(q['max'], 0)} | "
                   + (f"{cl['capped_steps']} / {cl['capped_requests']}" if cl else "-") + " | "
                   + (f"T={th['T']}: {th['capped_exact']} / {th['undecided']} -> {th['capped_steps_bounds']}; "
                      f"{th['capped_requests_bounds']}" if th else "-") + " |")
    out.append(f"requests a step, all ranks (#new-seq: count): {res['all']['requests_a_step']['hist']}")
    mc = res.get("memory_check")
    if mc:
        out.append("MemoryStep check (extend tokens and rows per step, per rank, as multisets): " + (
            "equal on every rank" if mc["all_equal"] else "DIFFERS: " + ", ".join(
                f"rank {k} {v['memory_steps']}/{v['line_steps']} steps" for k, v in mc["per_rank"].items()
                if not v["equal"])))
    return "\n".join(out)


def render_vllm_step_makeup(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    b2 = lambda v, d=1: "-" if not v else f"[{f(v[0], d)}, {f(v[1], d)}]"  # noqa: E731
    wa = res.get("window_from_aiperf")
    out = [f"## {name} vLLM step makeup over {f(res['seconds'])} s"
           + (" (the AIPerf profiling window)" if wa else "") + f", records above M = {res['min_tokens']:g} tokens "
           "(prefill-completing steps: engine_logs.VLLM_STEP_MAKEUP_RULE)",
           "| engine | steps (a second) | records above M (a second) | steps per such record | prompt tokens computed "
           "| per record above M | record tokens mean bounds | p10 / median / p90 bounds | sum = computed + generated | "
           "requests computed > T bounds | queue s p50 / p90 / p99 bounds | TTFT s p50 / p90 / p99 bounds |",
           "|" + "---|" * 12]
    for k, x in res["ranks"].items():
        t = x.get("step_tokens_above_min_tokens_bucket_bounds") or {}
        qs, ts = x.get("queue_s") or {}, x.get("ttft_s") or {}
        out.append(f"| {k} | {x.get('steps')} ({f(x.get('steps_per_s'), 2)}) | {f(x.get('steps_above_min_tokens'), 0)} "
                   f"({f(x.get('steps_above_min_tokens_per_s'), 3)}) | {f(x.get('steps_per_step_above_min_tokens'), 2)} | "
                   f"{f(x.get('prompt_tokens_computed'), 0)} | {f(x.get('prompt_tokens_per_step_above_min_tokens'), 0)} | "
                   f"{b2(x.get('step_tokens_above_min_tokens_mean_bounds'), 0)} | "
                   + " / ".join(b2(t.get(q), 0) for q in ("p10", "p50", "p90")) + " | "
                   f"{x.get('records_sum_is_computed_plus_generated', '-')} | "
                   f"{b2(x.get('requests_computed_above_threshold_bounds'), 0)} | "
                   + " / ".join(b2(qs.get(f"p{q}_bounds"), 2) for q in (50, 90, 99)) + " | "
                   + " / ".join(b2(ts.get(f"p{q}_bounds"), 2) for q in (50, 90, 99)) + " |")
    out += [f"not in vLLM's records: {k}: {v}" for k, v in res["missing"].items()]
    return "\n".join(out)


def render_atom_steps(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    out = [f"## {name} ATOM engine-status lines per DP engine (engine_logs.ATOM_STEPS_RULE)",
           "| engine | lines | mode | forwards (a second) | forwards a line | loop ms mean [bounds] | prompt / decode-only / "
           "empty forwards (share) | loop ms mean / p90 by kind | prompt tokens a prompt forward (est) | running med/max | "
           "waiting med/max | KV used % med/max |", "|" + "---|" * 12]
    for k, x in res["ranks"].items():
        pf = x.get("per_forward") or {}
        kinds = " / ".join(f"{pf[c]['forwards']} ({f(pf[c]['share'], 3)})" for c in ("prompt", "decode_only", "empty")) if pf else "-"
        ms = "; ".join(f"{c} {f((pf[c]['loop_ms'] or {}).get('mean'))}/{f((pf[c]['loop_ms'] or {}).get('p90'))}"
                       for c in ("prompt", "decode_only", "empty")) if pf else "-"
        b = x.get("loop_ms_mean_bounds")
        out.append(f"| {k} | {x['lines']} | {x['mode']} | {x.get('forwards', '-')} ({f(x.get('forwards_per_s'), 2)}) | "
                   f"{x.get('steps_per_line', '-')} | {f(x.get('loop_ms_mean'), 2)} "
                   f"{'[' + f(b[0], 2) + ', ' + f(b[1], 2) + ']' if b else ''} | {kinds} | {ms} | "
                   f"{f((pf.get('prompt') or {}).get('prompt_tokens_per_forward_est'), 0)} | "
                   f"{x['running']['median']}/{x['running']['max']} | {x['waiting']['median']}/{x['waiting']['max']} | "
                   f"{x['kv_used_pct']['median']}/{x['kv_used_pct']['max']} |")
    sm = res.get("step_makeup")
    if sm:
        out += ["", render_atom_step_makeup(sm, name)]
    return "\n".join(out)


def render_atom_step_makeup(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    b2 = lambda v, d=0: "-" if not v else f"[{f(v[0], d)}, {f(v[1], d)}]"  # noqa: E731
    out = [f"## {name} ATOM step makeup over {f(res['seconds'])} s (engine_logs.ATOM_STEP_MAKEUP_RULE)",
           "| rank | real forwards (a second) | prompt-carrying (a second) | decode-carrying | decode-only | mixed | "
           "prompt-only | prompt tokens a prompt forward | decode rows a decode forward | decode context a row | "
           "device ms a forward mean (p50 est) | device busy share |", "|" + "---|" * 12]
    for k, x in res["ranks"].items():
        fd = x.get("forward_device") or {}
        real = (f"{x['real_forwards']} ({f(x.get('real_forwards_per_s'), 2)})" if x.get("device_timer")
                else b2(x.get("real_forwards_bounds")))
        dec = x["decode_only_forwards"] if x.get("device_timer") else b2(x.get("decode_only_forwards_bounds"))
        out.append(f"| {k} | {real} | {x['prompt_forwards']} ({f(x.get('prompt_forwards_per_s'), 2)}) | "
                   f"{x['decode_forwards']} | {dec} | {x.get('mixed_forwards', '-')} | {x.get('prompt_only_forwards', '-')} | "
                   f"{f(x['prompt_tokens_per_prompt_forward'], 0)} | {f(x['decode_rows_per_decode_forward'], 2)} | "
                   f"{f(x['decode_context_per_row'], 0)} | {f(fd.get('mean_ms'), 2)} ({f(fd.get('p50_ms_estimate'), 2)}) | "
                   f"{f(x.get('device_busy_share'), 3)} |")
    sp = res["spec"]
    out.append(f"speculative: decode steps {f(sp['decode_steps'], 0)}, accepted tokens {f(sp['accepted_tokens'], 0)}, "
               f"acceptance length {f(sp['acceptance_length'], 4)}, decode steps a decode row "
               f"{f(sp.get('decode_steps_per_decode_row'), 4)}")
    g = res.get("global") or {}
    if g:
        gv = lambda k, d=0: f(g.get(k), d) if not isinstance(g.get(k), dict) else (  # noqa: E731
            f"mean {f(g[k].get('avg'), 1)}, max {f(g[k].get('max'), 0)}")
        out.append(f"prefix cache: hit {gv('prefix_hit', 4)} (HBM {gv('prefix_hit_hbm', 4)}, offload store "
                   f"{gv('prefix_hit_offload', 4)}); cached tokens {gv('prefix_cached_tokens')} of {gv('prefix_full_tokens')}, "
                   f"from the store {gv('prefix_offload_tokens')}; preemptions {gv('preemptions')}")
        if any(k.startswith("offload_") for k in g):
            out.append(f"offload store: loads {gv('offload_load_requests')} ({gv('offload_loaded_tokens')} tokens, failures "
                       f"{gv('offload_load_failures')}), saves {gv('offload_save_requests')} ({gv('offload_saved_tokens')} "
                       f"tokens); in flight: loads {gv('offload_loads_pending')}, saves {gv('offload_saves_pending')}; "
                       f"requests parked on a KV load {gv('requests_parked_kv_load')}")
    out += [f"not in ATOM's records: {k}: {v}" for k, v in res["missing"].items()]
    return "\n".join(out)


def atom_steps_main(argv):
    import argparse, json
    import engine_logs
    ap = argparse.ArgumentParser(prog="batch_log.py atom-steps", description="ATOM's engine-status lines per DP "
                                 "engine over a window (engine_logs.ATOM_STEPS_RULE): forwards, loop time, and at one "
                                 "line a forward (the toolkit recipe's RECIPE_THROUGHPUT_LOG_STEPS=1) the forwards by "
                                 "kind, with their loop times and tokens when the stamps have milliseconds "
                                 "(RECIPE_LOG_MORE=on); --server-metrics adds the atom: histograms' step makeup "
                                 "(engine_logs.atom_step_makeup)")
    ap.add_argument("log", nargs="+", help="the ATOM server log(s) (server.stderr.log)")
    ap.add_argument("--window", help="START,END (ISO 8601, UTC without an offset, or epoch seconds)")
    ap.add_argument("--window-from-aiperf", metavar="PROFILE_EXPORT",
                    help="in place of --window: AIPerf profile_export.jsonl's profiling phase (aiperf_window)")
    ap.add_argument("--log-date", metavar="YYYY-MM-DD",
                    help="the server's local date of the log's first default-format line ('[atom HH:MM:SS]' has no "
                         "date; default the window start's local date)")
    ap.add_argument("--log-utc-offset", metavar="+HH:MM",
                    help="UTC offset of the log's local times (default the run record's time zone, else this process's)")
    ap.add_argument("--run-record", metavar="RUN_JSON", help="run.json / server.json with server_time_zone")
    ap.add_argument("--server-metrics", metavar="EXPORT",
                    help="AIPerf's server_metrics_export.json: also the step makeup of ATOM's atom: histograms")
    ap.add_argument("--metrics-endpoint", help="the scraped endpoint to keep (a substring)")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if bool(a.window) == bool(a.window_from_aiperf):
        ap.error("give --window or --window-from-aiperf")
    apply_record_time_zone(a, a.log)
    if a.window_from_aiperf:
        start, end = aiperf_window(a.window_from_aiperf)
    else:
        _, start, end = closed_window(ap, "atom-steps=" + a.window)
    off = engine_logs.utc_offset_s(a.log_utc_offset)
    if a.log_date:
        date = dt.date.fromisoformat(a.log_date)
    else:
        tz = dt.timezone(dt.timedelta(seconds=off)) if off is not None else None
        date = dt.datetime.fromtimestamp(start, tz).date()
    events = []
    for log in a.log:
        with open(log, errors="replace") as fh:
            events += engine_logs.parse_atom_lines(fh, date, off)
    if not events:
        raise SystemExit(f"{', '.join(a.log)}: no ATOM engine-status line ('Engine NNN: ... Avg prompt throughput')")
    res = engine_logs.atom_steps(events, (start, end))
    res["logs"], res["log_date"] = a.log, date.isoformat()
    if a.server_metrics:  # rates over the AIPerf window when given, else the export's own phase span
        res["step_makeup"] = engine_logs.atom_step_makeup(
            engine_logs.read_aiperf_server_metrics(a.server_metrics, a.metrics_endpoint),
            end - start if a.window_from_aiperf else None)
    print(json.dumps(res, indent=1) if a.json else render_atom_steps(res, a.name))
    return 0


def step_makeup_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py step-makeup", description="what a prefill-carrying step holds, "
                                 "per rank and all ranks: prompt tokens, requests with prompt tokens, capped steps "
                                 "(#capped-req, or bounds at --threshold on an uncapped log); --engine vllm reads "
                                 "vLLM's Prometheus histograms instead (engine_logs.vllm_step_makeup)")
    ap.add_argument("log", nargs="?", help="TokenSpeed server log (not with --engine vllm)")
    ap.add_argument("--window", help="START,END (ISO 8601; UTC without an offset); --engine vllm: the seconds only "
                    "(default the export's phase span)")
    ap.add_argument("--window-from-aiperf", metavar="PROFILE_EXPORT",
                    help="in place of --window: AIPerf profile_export.jsonl's profiling phase, first request start to "
                         "last request end (aiperf_window, as e2e_decompose.py --window-from-aiperf); with --engine "
                         "vllm the per-second rates then use the window e2e_decompose divides by rather than the "
                         "server-metrics export's phase span, which holds AIPerf's cancel wait")
    ap.add_argument("--verify-rows", type=int, default=0,
                    help="tokens a decode row feeds a step (1 + speculative tokens; DSpark 5 drafts: 6); default 0")
    ap.add_argument("--threshold", type=int, metavar="T", help="the per-request cap's T (STEP_CAP_RULE)")
    ap.add_argument("--no-memory", action="store_true", help="skip the MemoryStep comparison")
    ap.add_argument("--chunk-positions", type=int, metavar="CAP",
                    help="also the computed prefill chunks' positions in their requests from the finished-request "
                         "lines, split at the per-request cap CAP (CHUNK_POSITIONS_RULE)")
    ap.add_argument("--server-metrics", metavar="EXPORT", help="--engine vllm: AIPerf's server_metrics_export.json")
    ap.add_argument("--metrics-endpoint", help="--engine vllm: the scraped endpoint to keep (a substring)")
    ap.add_argument("--prefill-step-min-tokens", type=float, default=2048.0, metavar="M",
                    help="--engine vllm: iteration_tokens_total records above M tokens (a bucket edge) count as "
                         "prefill-completing steps, a lower bound of the prefill-carrying ones when M >= max_num_seqs x "
                         "(1 + speculative tokens) (default 2048, round 12's rule; DEP8's 160 x 6 = 960 needs M >= 1024)")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--engine", choices=("tokenspeed", "vllm", "atom"), default="tokenspeed",
                    help="atom: ATOM's atom: Prometheus histograms per DP rank instead (engine_logs.atom_step_makeup: "
                         "forwards carrying prompt tokens and decode rows, prompt tokens, rows and, served with the "
                         "toolkit recipe's RECIPE_DEVICE_TIMER=on, every real forward and its device time)")
    ap.add_argument("--log-utc-offset", metavar="+HH:MM")
    ap.add_argument("--run-record", metavar="RUN_JSON")
    a = ap.parse_args(argv)
    if a.threshold is not None and a.threshold < 1:
        ap.error(f"--threshold {a.threshold}: expected a positive number of tokens")
    if a.window and a.window_from_aiperf:
        ap.error("give --window or --window-from-aiperf, not both")
    aiperf_win = aiperf_window(a.window_from_aiperf) if a.window_from_aiperf else None
    if a.chunk_positions is not None and a.chunk_positions < 1:
        ap.error(f"--chunk-positions {a.chunk_positions}: expected the per-request cap, a positive number of tokens")
    if a.engine == "atom":
        import engine_logs
        if not a.server_metrics or a.log:
            ap.error("--engine atom reads --server-metrics EXPORT and no LOG (its lines: batch_log.py atom-steps)")
        if a.chunk_positions or a.threshold is not None:
            ap.error("--engine atom: no --chunk-positions or --threshold (ATOM's records hold no per-request cap)")
        seconds = None
        if a.window:
            _, start, end = closed_window(ap, "w=" + a.window)
            seconds = end - start
        elif aiperf_win:
            seconds = aiperf_win[1] - aiperf_win[0]
        res = engine_logs.atom_step_makeup(engine_logs.read_aiperf_server_metrics(a.server_metrics,
                                                                                  a.metrics_endpoint), seconds)
        if aiperf_win:
            res["window_from_aiperf"] = {"path": a.window_from_aiperf, "start": aiperf_win[0], "end": aiperf_win[1]}
        print(json.dumps(res, indent=1) if a.json else render_atom_step_makeup(res, a.name))
        return 0
    if a.engine == "vllm":
        import engine_logs
        if not a.server_metrics or a.log:
            ap.error("--engine vllm reads --server-metrics EXPORT and no LOG")
        if a.chunk_positions:
            ap.error("--chunk-positions reads a TokenSpeed log's finished-request lines, not --engine vllm")
        seconds = None
        if a.window:
            _, start, end = closed_window(ap, "w=" + a.window)
            seconds = end - start
        elif aiperf_win:
            seconds = aiperf_win[1] - aiperf_win[0]
        res = engine_logs.vllm_step_makeup(engine_logs.read_aiperf_server_metrics(a.server_metrics, a.metrics_endpoint),
                                           a.threshold, a.prefill_step_min_tokens, seconds)
        if aiperf_win:  # only then, so that a command without it prints what it printed before
            res["window_from_aiperf"] = {"path": a.window_from_aiperf, "start": aiperf_win[0], "end": aiperf_win[1]}
        print(json.dumps(res, indent=1) if a.json else render_vllm_step_makeup(res, a.name))
        return 0
    if not a.log or not (a.window or aiperf_win) or a.server_metrics:
        ap.error("--engine tokenspeed needs LOG and --window or --window-from-aiperf (and no --server-metrics)")
    a.decode_log_interval = 40
    apply_record_time_zone(a, [a.log])
    if aiperf_win:
        start, end = aiperf_win
    else:
        _, start, end = closed_window(ap, "step-makeup=" + a.window)
    events = engine_events(a, [a.log])
    memory = None if a.no_memory else load_memory_records([a.log])
    res = step_makeup(events, start, end, a.verify_rows, a.threshold, memory)
    if a.chunk_positions:
        with open(a.log, errors="replace") as fh:
            res["chunk_positions"] = chunk_positions(request_lines(fh), start, end, a.chunk_positions)
    text = render_step_makeup(res, a.name)
    if a.chunk_positions:
        text += "\n" + render_chunk_positions(res["chunk_positions"])
    print(json.dumps(res, indent=1) if a.json else text)
    return 0


# ------------------------------------------------------------------------------------------- vLLM per-step records
# The lines of serving/recipes/vllm-step-record/sitecustomize.py (RECIPE_STEP_RECORD=on): STEP_LINE, ANCHOR_LINE,
# DELAYER_LINE there.
VLLM_STEP_RE = re.compile(
    r"vllm-step dp=(?P<dp>-?\d+) i=(?P<i>\d+) start=(?P<start>[\d.]+) end=(?P<end>[\d.]+) gpu_ms=(?P<gpu_ms>[\d.]+) "
    r"ctx_reqs=(?P<ctx_reqs>\d+) ctx_tokens=(?P<ctx_tokens>\d+) gen_reqs=(?P<gen_reqs>\d+) "
    r"gen_tokens=(?P<gen_tokens>\d+) dummy=(?P<dummy>[01]) read=(?P<read>[\d.]+)")
VLLM_ANCHOR_RE = re.compile(r"vllm-step-anchor dp=(?P<dp>-?\d+) wall=(?P<wall>[\d.]+) sync_us=(?P<sync_us>\d+) "
                            r"pid=(?P<pid>\d+)")
VLLM_DELAYER_RE = re.compile(
    r"vllm-delayer dp=(?P<dp>-?\d+) t=(?P<t>[\d.]+) step=(?P<step>\d+) reason=(?P<reason>\w+) fire=(?P<fire>[01]) "
    r"prev=(?P<prev>\w+) run=(?P<run>\d+) prefillable=(?P<prefillable>\d+) pending=(?P<pending>\d+) "
    r"decodes=(?P<decodes>\d+) queue_hot=(?P<queue_hot>\d+) partial=(?P<partial>\d+)")
VLLM_HOLD_RE = re.compile(
    r"vllm-hold dp=(?P<dp>-?\d+) t=(?P<t>[\d.]+) step=(?P<step>\d+) reason=(?P<reason>\w+) hold=(?P<hold>[01]) "
    r"prev=(?P<prev>\w+) run=(?P<run>\d+) held_s=(?P<held_s>-?[\d.]+) work=(?P<work>\d+) x=(?P<x>\d+) "
    r"x_max=(?P<x_max>\d+) queued=(?P<queued>\d+) decodes=(?P<decodes>\d+)")
VLLM_HOLD_RULE = (
    "the cross-DP prefill hold's decisions (vllm-hold lines, printed by DP rank 0 when the reason changes; "
    "--enable-prefill-hold): a line with hold=1 (reason wait or idle) starts holding every rank's prefill, the next "
    "line with hold=0 releases it under its reason; in the window: the decisions by reason, the releases that end a "
    "hold (hold=0 after hold=1) by reason with how long the hold had lasted (held_s), and the held time (hold=1 "
    "line to the next line, clipped to the window) and its share")
VLLM_STEPS_RULE = (
    "a step is one vllm-step line (one timed iteration of a DP engine's output worker: GPU events before execute_model "
    "and after sample_tokens, vllm/v1/worker/iteration_timing.py); kinds: prompt (ctx_tokens > 0: the step schedules "
    "prompt tokens; vLLM's Mix), decode-only (no prompt tokens, generation rows > 0), dummy (the DP filler batch of an "
    "engine with no work while its peers step); a step is in the window when its start is; its length is vLLM's "
    "gpu_ms; time not in a step is the window less the steps' lengths clipped to it; spacing between prompt steps "
    "counts every step of the engine (dummies included) and the seconds start to start; decode rows are generation "
    "requests, decode tokens their scheduled tokens (rows x (1 + speculative tokens))")
VLLM_RELEASE_RULE = (
    "inferred, not recorded per step: a prompt step's release is the latest vllm-delayer line of its engine with "
    "fire=1 at or before the step's GPU start, within --release-window seconds (else 'none in window'); the line "
    "names the delayer rule that let prefill run (max_wait: the oldest admittable request past prefill_max_wait_ms; "
    "fill: pending prompt tokens filled 90 % of the prefillable ranks' budgets; stall, no_decode, kv_high, max_hold, "
    "partial; no_prefill: nothing was held, the prompt arrived after the all-clear); the decision is host time on the "
    "engine core, the start GPU time on the worker anchored to the same host clock, so the lag is reported")
VLLM_ALIGN_RULE = (
    "each step of the lowest engine in the window is matched, on every other engine, to the step whose start is "
    "nearest; the spread is the largest minus the smallest matched start (and end); DP lockstep keeps it small")


def parse_vllm_steps(lines, holds=None):
    """(steps, anchors, delayer) from server log lines: dicts of the hook's fields, numbers parsed; with a list
    `holds`, the vllm-hold lines are appended to it as well (VLLM_HOLD_RULE)."""
    steps, anchors, delayer = [], [], []
    for raw in lines:
        if "vllm-" not in raw:
            continue
        if holds is not None and "vllm-hold " in raw:
            m = VLLM_HOLD_RE.search(raw)
            if m:
                d = m.groupdict()
                holds.append({k: (float(v) if k in ("t", "held_s") else v if k in ("reason", "prev") else int(v))
                              for k, v in d.items()})
                continue
        m = VLLM_STEP_RE.search(raw)
        if m:
            d = m.groupdict()
            steps.append({k: (float(v) if k in ("start", "end", "gpu_ms", "read") else int(v)) for k, v in d.items()})
            continue
        m = VLLM_ANCHOR_RE.search(raw)
        if m:
            d = m.groupdict()
            anchors.append({"dp": int(d["dp"]), "wall": float(d["wall"]), "sync_us": int(d["sync_us"]),
                            "pid": int(d["pid"])})
            continue
        m = VLLM_DELAYER_RE.search(raw)
        if m:
            d = m.groupdict()
            delayer.append({k: (float(v) if k == "t" else v if k in ("reason", "prev") else int(v))
                            for k, v in d.items()})
    return steps, anchors, delayer


def vllm_iteration_coverage(stdout, stderr):
    """Compare the Rust iteration log to the worker steps checked by request-work, by exact rank and index."""
    import engine_logs
    import itertools
    steps = {}
    counts = collections.defaultdict(collections.Counter)
    while lines := list(itertools.islice(stdout, 2048)):
        for s in parse_vllm_steps(lines)[0]:
            dp, i = s["dp"], s["i"]
            if (dp, i) in steps:
                raise ValueError("duplicate worker step")
            steps[dp, i] = tuple(s[k] for k in ("ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens", "dummy", "gpu_ms"))
            counts[dp]["worker"] += 1
    for dp, i, p, tokens, d, rows, ms, dummy in engine_logs.vllm_iterations(stderr):
        c = counts[dp]
        c["frontend"] += 1
        expected = steps.pop((dp, i), None)
        if expected is None:
            c["extra_or_duplicate"] += 1
        elif expected[:5] != (p, tokens, d, rows, dummy):
            c["work_mismatch"] += 1
        elif abs(expected[5] - ms) > .005501:
            c["duration_mismatch"] += 1
        else:
            c["matched"] += 1
    for dp, i in steps:
        counts[dp]["absent"] += 1
    return counts


def vllm_hold_summary(holds, start, end):
    """The prefill hold's decisions in [start, end) (VLLM_HOLD_RULE)."""
    hs = sorted(holds, key=lambda d: d["t"])
    win = [d for d in hs if start <= d["t"] < end]
    by_reason = collections.Counter((d["reason"], d["hold"]) for d in win)
    rel = [d for d in win if d["hold"] == 0 and d["prev"] in ("wait", "idle")]
    held = 0.0
    for a, b in zip(hs, hs[1:] + [None]):
        if a["hold"] == 1:
            t1 = b["t"] if b is not None else end
            held += max(0.0, min(t1, end) - max(a["t"], start))
    seconds = end - start
    return {"decisions": len(win),
            "by_reason": [{"reason": r, "hold": h, "n": n} for (r, h), n in sorted(by_reason.items())],
            "releases_after_hold": len(rel),
            "releases_after_hold_per_s": len(rel) / seconds if seconds > 0 else None,
            "release_reasons": dict(collections.Counter(d["reason"] for d in rel)),
            "held_s_before_release": _dist4([d["held_s"] for d in rel if d["held_s"] >= 0]),
            "held_s": held, "held_share": held / seconds if seconds > 0 else None, "rule": VLLM_HOLD_RULE}


def render_vllm_holds(h):
    q = lambda d: "-" if d["mean"] is None else f"{d['mean']:.3f} / {d['p50']:.3f} / {d['p90']:.3f}"  # noqa: E731
    out = [f"prefill hold (vllm-hold lines, VLLM_HOLD_RULE): {h['decisions']} decisions in the window; "
           f"{h['releases_after_hold']} releases after a hold ({h['releases_after_hold_per_s'] or 0:.3f} /s), by reason "
           + (", ".join(f"{k} {v}" for k, v in sorted(h["release_reasons"].items())) or "none")
           + f"; held s before a release mean / p50 / p90 {q(h['held_s_before_release'])}; held {h['held_s']:.1f} s "
           f"({(h['held_share'] or 0):.4f} of the window)",
           "| reason | hold | decisions |", "|---|---|---|"]
    out += [f"| {x['reason']} | {x['hold']} | {x['n']} |" for x in h["by_reason"]]
    return "\n".join(out)


def _dist4(xs):
    """mean, p50, p90, p99 (nearest rank), n; None values for an empty list."""
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None}
    s = sorted(xs)
    pick = lambda q: s[min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))]  # noqa: E731
    return {"n": len(s), "mean": sum(s) / len(s), "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99)}


def vllm_step_kind(st):
    if st["dummy"]:
        return "dummy"
    if st["ctx_tokens"] > 0:
        return "prompt"
    return "decode_only" if st["gen_reqs"] > 0 else "empty"


def vllm_steps(steps, delayer, start, end, release_window=1.0):
    """Per DP engine over [start, end): step kinds with their lengths and work, prompt-step spacing, releases, time
    not in a step; and the cross-engine alignment (VLLM_STEPS_RULE, VLLM_RELEASE_RULE, VLLM_ALIGN_RULE)."""
    seconds = end - start
    by_dp = collections.defaultdict(list)
    for st in steps:
        by_dp[st["dp"]].append(st)
    fires = collections.defaultdict(list)
    for d in delayer:
        if d["fire"]:
            fires[d["dp"]].append(d)
    for v in fires.values():
        v.sort(key=lambda d: d["t"])
    ranks, starts_in = {}, {}
    for dp in sorted(by_dp):
        allst = sorted(by_dp[dp], key=lambda s: s["i"])
        win = [s for s in allst if start <= s["start"] < end]
        starts_in[dp] = sorted((s["start"], s["end"]) for s in win)
        busy = sum(max(0.0, min(s["end"], end) - max(s["start"], start)) for s in win)
        kinds = {}
        for kind in ("prompt", "decode_only", "dummy", "empty"):
            ks = [s for s in win if vllm_step_kind(s) == kind]
            sec = sum(s["gpu_ms"] for s in ks) / 1000.0
            kinds[kind] = {"steps": len(ks), "per_s": len(ks) / seconds if seconds > 0 else None, "s": sec,
                           "share_of_window": sec / seconds if seconds > 0 else None,
                           "ms": _dist4([s["gpu_ms"] for s in ks])}
        prompt = [s for s in win if vllm_step_kind(s) == "prompt"]
        decode = [s for s in win if vllm_step_kind(s) == "decode_only"]
        spacing_steps = [b["i"] - a["i"] for a, b in zip(prompt, prompt[1:])]
        spacing_s = [b["start"] - a["start"] for a, b in zip(prompt, prompt[1:])]
        gaps = [b["start"] - a["end"] for a, b in zip(win, win[1:])]
        missing = sum(b["i"] - a["i"] - 1 for a, b in zip(win, win[1:]) if b["i"] - a["i"] > 1)
        rel = collections.Counter()
        lags = []
        times = [d["t"] for d in fires.get(dp, [])]
        for s in prompt:
            k = bisect.bisect_right(times, s["start"]) - 1
            if k >= 0 and s["start"] - times[k] <= release_window:
                rel[fires[dp][k]["reason"]] += 1
                lags.append((s["start"] - times[k]) * 1000.0)
            else:
                rel["none in window"] += 1
        busy_dec = kinds["decode_only"]["s"]
        ranks[dp] = {
            "steps": len(win), "steps_per_s": len(win) / seconds if seconds > 0 else None, "kinds": kinds,
            "decode_only_time_share": busy_dec / seconds if seconds > 0 else None,
            "prompt_tokens_per_prompt_step": _dist4([s["ctx_tokens"] for s in prompt]),
            "prompt_requests_per_prompt_step": _dist4([s["ctx_reqs"] for s in prompt]),
            "decode_rows_per_prompt_step": _dist4([s["gen_reqs"] for s in prompt]),
            "decode_rows_per_decode_step": _dist4([s["gen_reqs"] for s in decode]),
            "decode_tokens_per_decode_step": _dist4([s["gen_tokens"] for s in decode]),
            "prompt_tokens": sum(s["ctx_tokens"] for s in prompt),
            "prompt_spacing_steps": _dist4(spacing_steps), "prompt_spacing_s": _dist4(spacing_s),
            "not_in_a_step_s": seconds - busy, "not_in_a_step_share": (seconds - busy) / seconds if seconds > 0 else None,
            "gap_between_steps_ms": _dist4([g * 1000.0 for g in gaps]), "missing_indices": missing,
            "releases": dict(rel), "release_lag_ms": _dist4(lags),
            "report_lag_ms": _dist4([(s["read"] - s["end"]) * 1000.0 for s in win]),
        }
    align = {"steps": 0, "start_spread_ms": _dist4([]), "end_spread_ms": _dist4([])}
    if len(starts_in) > 1:
        dps = sorted(starts_in)
        ref, others = starts_in[dps[0]], [starts_in[d] for d in dps[1:]]
        okeys = [[x[0] for x in o] for o in others]
        sspread, espread = [], []
        for s0, e0 in ref:
            ss, es = [s0], [e0]
            for o, keys in zip(others, okeys):
                if not o:
                    continue
                k = bisect.bisect_left(keys, s0)
                cand = [j for j in (k - 1, k) if 0 <= j < len(o)]
                j = min(cand, key=lambda j: abs(keys[j] - s0))
                ss.append(o[j][0])
                es.append(o[j][1])
            sspread.append((max(ss) - min(ss)) * 1000.0)
            espread.append((max(es) - min(es)) * 1000.0)
        align = {"steps": len(ref), "reference_dp": dps[0], "start_spread_ms": _dist4(sspread),
                 "end_spread_ms": _dist4(espread)}
    pooled = {}
    for kind in ("prompt", "decode_only", "dummy"):
        xs = [s["gpu_ms"] for dp in by_dp for s in by_dp[dp] if start <= s["start"] < end and vllm_step_kind(s) == kind]
        pooled[kind] = _dist4(xs)
    return {"start": start, "end": end, "seconds": seconds, "release_window_s": release_window, "ranks": ranks,
            "pooled_ms": pooled, "alignment": align,
            "rules": {"steps": VLLM_STEPS_RULE, "release": VLLM_RELEASE_RULE, "alignment": VLLM_ALIGN_RULE}}


VLLM_DP_ROW_WEIGHTED_RULE = (
    "row_weighted_dp_steps: the DP steps weighted by their summed decode rows, each by the DP step's kind (prompt when "
    "any engine schedules prompt tokens) and length (the engines' mean gpu_ms): per kind sum(rows x ms) / sum(rows) "
    "and the kind's share of rows, and with --acceptance A the decode ms per output token they predict, as TokenSpeed's "
    "--timeline reconciliation books its rounds. row_weighted_pooled instead weighs each engine's own step by its own "
    "kind, so the rows of an engine without prompt tokens in a prompt DP step (which wait the prompt step out, a long "
    "gap on the client) count there as decode-only.")


VLLM_DP_MATCH = (
    "--dp-steps (vllm_dp_steps): the engines' in-window steps are grouped into DP steps by VLLM_ALIGN_RULE's matching "
    "(each step of the lowest engine with the nearest-starting step of every other engine); ")
VLLM_DP_SUMMARY = (
    "a DP step's kind is prompt "
    "when some engine schedules prompt tokens, decode-only when none does and some engine has decode rows, else idle; "
    "its length is the engines' mean gpu_ms (max beside it) and its wall span the latest end less the earliest start; "
    "work is summed and largest over engines; the gap after a DP step is the next one's earliest start less this one's "
    "latest end; per engine it counts the DP steps it starts last in (the others wait for it in the step's "
    "collectives), ends last in and is the longest in; fits are least squares (_fit_resid: residual = measured - "
    "fitted) of the DP step's mean gpu_ms on summed and on largest prompt tokens (prompt DP steps) and on summed and on "
    "largest decode rows (decode-only DP steps), and per engine of its own gpu_ms on its own prompt tokens (its prompt "
    "steps) and on its own decode rows (its decode-only steps); steps of --fit-max-ms or longer are left out of every "
    "fit; records without a decode row (gen_reqs == 0) and small records (ctx_tokens + gen_tokens <= --small-tokens) "
    "are counted per engine by kind; and per engine the steps as a decoding request sees them: each step weighted by "
    "its decode rows (row-weighted mean ms per kind, the kind's share of rows, and the row-weighted step rate "
    "sum(rows) / sum(rows x seconds), the request-steps a second of a request's decode that vLLM's counters give; "
    "and the share of rows in steps shorter than --short-ms, the share of a client's chunk gaps that short); the same "
    "pooled over the engines, and with --acceptance A the decode ms per output token the steps predict, "
    "sum(rows x ms) / (A x sum(rows)), split into the prompt steps' and the decode-only steps' parts")


VLLM_DP_STEPS_RULE = VLLM_DP_MATCH + VLLM_DP_SUMMARY


def _row_weighted(steps, short_ms=20.0, rows=lambda s: s["gen_reqs"], ms=lambda s: s["gpu_ms"], kind_of=vllm_step_kind,
                  acceptance=None):
    """The steps as a decoding request sees them (each step weighted by its decode rows, gen_reqs): per kind and
    over all, the row-weighted mean gpu_ms, sum(rows x ms) / sum(rows), the share of rows, and the step rate a
    decoding request sees, sum(rows) / sum(rows x s) (VLLM_DP_STEPS_RULE); rows, ms and kind_of read another record
    (vllm_dp_steps' DP steps: summed rows, the engines' mean ms, the DP step's kind). With acceptance A, per_token:
    the decode ms per output token they predict, all ms / A, and its prompt and decode-only parts."""
    out = {}
    tot = sum(rows(s) for s in steps)
    for kind in ("prompt", "decode_only", "all"):
        ks = [s for s in steps if kind == "all" or kind_of(s) == kind]
        r = sum(rows(s) for s in ks)
        rd = sum(rows(s) * ms(s) for s in ks)
        out[kind] = {"rows": r, "row_share": r / tot if tot else None, "ms": rd / r if r else None,
                     "steps_per_s": 1000.0 * r / rd if rd else None}
    short = sum(rows(s) for s in steps if ms(s) < short_ms)
    out["short"] = {"below_ms": short_ms, "row_share": short / tot if tot else None,
                    "steps": sum(1 for s in steps if ms(s) < short_ms)}
    if acceptance:
        out["per_token"] = {
            "acceptance": acceptance, "ms_per_token": out["all"]["ms"] / acceptance if out["all"]["ms"] else None,
            **{f"{k}_part": (out[k]["row_share"] * out[k]["ms"] / acceptance if out[k]["ms"] else 0.0)
               for k in ("prompt", "decode_only")}}
    return out


def _index_groups(by_dp, groups, ranks):
    """Replace nearest matches in groups with aligned timer records and return the differences."""
    if ranks < 1 or len(by_dp) != ranks or sorted(by_dp) != list(range(ranks)):
        raise ValueError("expected one timer stream for every DP rank")
    first = by_dp[0][0]["i"]
    for d, stream in by_dp.items():
        if len(stream) != len(groups) or any(s["i"] != first + j for j, s in enumerate(stream)):
            raise ValueError(f"rank {d}: timer indices must be consecutive and aligned")
    wrong = rounds = 0
    example = None
    for j, g in enumerate(groups):
        changed = False
        for d, s in g.items():
            expected = by_dp[d][j]
            if s is not expected:
                if example is None:
                    example = {"reference": g[0], "nearest": s, "indexed": expected}
                wrong += 1
                changed = True
                g[d] = expected
        rounds += changed
    return {"first": first, "last": by_dp[0][-1]["i"], "nearest_wrong_pairs": wrong,
            "nearest_changed_rounds": rounds, "example": example}


def _vllm_dp_rows(steps, start, end, index_ranks=None, *, prefix_after=None):
    by_dp = collections.defaultdict(list)
    for st in steps:
        if start <= st["start"] < end:
            by_dp[st["dp"]].append(st)
    for v in by_dp.values():
        v.sort(key=lambda s: s["start"])
    dps = sorted(by_dp)
    if prefix_after is not None:
        if index_ranks is None or not dps or dps != list(range(index_ranks)):
            raise ValueError("expected one timer stream for every DP rank")
        common = min(map(len, by_dp.values()))
        excluded = []
        for d in dps:
            stream = by_dp[d]
            tail = stream[common:]
            if tail and (len(tail) != 1 or tail[0]["start"] < prefix_after
                         or tail[0]["i"] != stream[common - 1]["i"] + 1):
                raise ValueError(f"rank {d}: expected only a terminal index after sending")
            excluded.extend(tail)
            del stream[common:]
    groups = []
    if dps:
        keys = {d: [s["start"] for s in by_dp[d]] for d in dps}
        for s0 in by_dp[dps[0]]:
            g = {dps[0]: s0}
            for d in dps[1:]:
                o = by_dp[d]
                if not o:
                    continue
                k = bisect.bisect_left(keys[d], s0["start"])
                cand = [j for j in (k - 1, k) if 0 <= j < len(o)]
                g[d] = o[min(cand, key=lambda j: abs(keys[d][j] - s0["start"]))]
            groups.append(g)
    if index_ranks is not None:
        audit = _index_groups(by_dp, groups, index_ranks)
        if prefix_after is not None:
            audit["excluded"] = excluded
    rows = []
    for g in groups:
        kinds = {d: vllm_step_kind(s) for d, s in g.items()}
        kind = ("prompt" if "prompt" in kinds.values() else
                "decode_only" if "decode_only" in kinds.values() else "idle")
        ms = [s["gpu_ms"] for s in g.values()]
        rows.append({
            "kind": kind, "n_engines": len(g), "mean_ms": sum(ms) / len(ms), "max_ms": max(ms),
            "span_ms": (max(s["end"] for s in g.values()) - min(s["start"] for s in g.values())) * 1000.0,
            "first_start": min(s["start"] for s in g.values()), "last_end": max(s["end"] for s in g.values()),
            "sum_ctx": sum(s["ctx_tokens"] for s in g.values()), "max_ctx": max(s["ctx_tokens"] for s in g.values()),
            "sum_rows": sum(s["gen_reqs"] for s in g.values()), "max_rows": max(s["gen_reqs"] for s in g.values()),
            "prompt_engines": sum(1 for k in kinds.values() if k == "prompt"),
            "dummy_engines": sum(1 for k in kinds.values() if k == "dummy"),
            "last_start": max(g, key=lambda d: g[d]["start"]), "last_end_dp": max(g, key=lambda d: g[d]["end"]),
            "longest": max(g, key=lambda d: g[d]["gpu_ms"])})
    for a, b in zip(rows, rows[1:]):
        a["gap_after_ms"] = (b["first_start"] - a["last_end"]) * 1000.0
    if index_ranks is not None:
        for field in ("start", "end"):
            audit[field + "_spread_ms"] = _dist4([
                (max(s[field] for s in g.values()) - min(s[field] for s in g.values())) * 1000 for g in groups])
        return by_dp, dps, rows, audit
    return by_dp, dps, rows


def vllm_dp_steps(steps, start, end, fit_max_ms=1000.0, small_tokens=64, short_ms=20.0, acceptance=None, carried=False,
                  decode_fit_max_ms=None, index_ranks=None):
    """VLLM_DP_STEPS_RULE: DP steps (the engines' matched steps) by kind with length, work, gaps, the engine each waits
    for, the fits with residuals, and per engine the records without a decode row and the small records;
    decode_fit_max_ms: the DP decode-only fits' own bound (default fit_max_ms). For workers known to start together
    and time every round including dummies, index_ranks=N requires aligned timer indices on all N ranks, groups
    by index and adds a nearest-start audit and work by rank within each global kind."""
    dfit_max = fit_max_ms if decode_fit_max_ms is None else decode_fit_max_ms
    seconds = end - start
    by_dp, dps, rows, *audit = _vllm_dp_rows(steps, start, end, index_ranks)
    kinds_out = {}
    for kind in ("prompt", "decode_only", "idle"):
        ks = [r for r in rows if r["kind"] == kind]
        cnt = lambda field: {str(d): sum(1 for r in ks if r[field] == d) for d in dps}  # noqa: E731
        kinds_out[kind] = {
            "steps": len(ks), "per_s": len(ks) / seconds if seconds > 0 else None,
            "s": sum(r["mean_ms"] for r in ks) / 1000.0,
            "mean_ms": _dist4([r["mean_ms"] for r in ks]), "max_ms": _dist4([r["max_ms"] for r in ks]),
            "span_ms": _dist4([r["span_ms"] for r in ks]),
            "gap_after_ms": _dist4([r["gap_after_ms"] for r in ks if "gap_after_ms" in r]),
            "sum_prompt_tokens": _dist4([r["sum_ctx"] for r in ks]),
            "max_prompt_tokens": _dist4([r["max_ctx"] for r in ks]),
            "sum_decode_rows": _dist4([r["sum_rows"] for r in ks]),
            "max_decode_rows": _dist4([r["max_rows"] for r in ks]),
            "engines_with_prompt": dict(sorted(collections.Counter(r["prompt_engines"] for r in ks).items())),
            "engines_dummy": dict(sorted(collections.Counter(r["dummy_engines"] for r in ks).items())),
            "last_to_start": cnt("last_start"), "last_to_end": cnt("last_end_dp"), "longest": cnt("longest"),
            **{k.replace("prompt_tokens_sum", "sum_prompt_tokens").replace("decode_rows_sum", "sum_decode_rows"): v
               for k, v in _row_weighted_work([(float(r["sum_ctx"]), float(r["sum_rows"])) for r in ks]).items()},
            **{k.replace("prompt_tokens_max", "max_prompt_tokens").replace("decode_rows_max", "max_decode_rows"): v
               for k, v in _row_weighted_max([(float(r["max_ctx"]), float(r["max_rows"]), float(r["sum_rows"]))
                                              for r in ks]).items()}}
    fit = lambda rs, xf, yf, mx=fit_max_ms: _fit_resid([r[xf] for r in rs if r[yf] < mx],  # noqa: E731
                                                       [r[yf] for r in rs if r[yf] < mx])
    pr = [r for r in rows if r["kind"] == "prompt"]
    de = [r for r in rows if r["kind"] == "decode_only"]
    fits = {"prompt_by_sum_tokens": fit(pr, "sum_ctx", "mean_ms"), "prompt_by_max_tokens": fit(pr, "max_ctx", "mean_ms"),
            "decode_by_sum_rows": fit(de, "sum_rows", "mean_ms", dfit_max),
            "decode_by_max_rows": fit(de, "max_rows", "mean_ms", dfit_max)}
    engines = {}
    for d in dps:
        own = by_dp[d]
        ps = [s for s in own if vllm_step_kind(s) == "prompt" and s["gpu_ms"] < fit_max_ms]
        ds = [s for s in own if vllm_step_kind(s) == "decode_only" and s["gpu_ms"] < fit_max_ms]
        nodec = collections.Counter(vllm_step_kind(s) for s in own if s["gen_reqs"] == 0)
        small = [s for s in own if s["ctx_tokens"] + s["gen_tokens"] <= small_tokens]
        engines[str(d)] = {
            "prompt_fit": _fit_resid([s["ctx_tokens"] for s in ps], [s["gpu_ms"] for s in ps]),
            "decode_fit": _fit_resid([s["gen_reqs"] for s in ds], [s["gpu_ms"] for s in ds]),
            "no_decode_row": {k: {"steps": v, "per_s": v / seconds if seconds > 0 else None}
                              for k, v in sorted(nodec.items())},
            "no_decode_row_ms": _dist4([s["gpu_ms"] for s in own if s["gen_reqs"] == 0]),
            "small": {k: {"steps": v, "per_s": v / seconds if seconds > 0 else None}
                      for k, v in sorted(collections.Counter(vllm_step_kind(s) for s in small).items())},
            "small_ms": _dist4([s["gpu_ms"] for s in small]),
            "with_decode_rows_per_s": sum(1 for s in own if s["gen_reqs"] > 0) / seconds if seconds > 0 else None,
            "row_weighted": _row_weighted(own, short_ms)}
    pooled = _row_weighted([s for d in dps for s in by_dp[d]], short_ms, acceptance=acceptance)
    # the DP steps as a decoding request sees them: each DP step by its own kind (prompt when any engine schedules
    # prompt tokens: an engine without prompt tokens in it still waits the step out), its engines' mean ms and its
    # summed rows (VLLM_DP_ROW_WEIGHTED_RULE; the kinds TokenSpeed's --timeline passes use)
    dpw = _row_weighted([r for r in rows if r["kind"] in ("prompt", "decode_only")], short_ms,
                        rows=lambda r: r["sum_rows"], ms=lambda r: r["mean_ms"], kind_of=lambda r: r["kind"],
                        acceptance=acceptance)
    dpw["rule"] = VLLM_DP_ROW_WEIGHTED_RULE
    out = {"dp_steps": len(rows), "reference_dp": dps[0] if dps else None, "fit_max_ms": fit_max_ms,
           "decode_fit_max_ms": dfit_max, "small_tokens": small_tokens, "kinds": kinds_out, "fits": fits, "engines": engines,
           "row_weighted_pooled": pooled, "row_weighted_dp_steps": dpw, "rule": VLLM_DP_STEPS_RULE}
    if audit:
        out["index_audit"] = audit[0]
        out["rule"] = "Steps are matched by consecutive timer index, including dummies, and " + VLLM_DP_SUMMARY
        work_fields = ("ctx_tokens", "ctx_reqs", "gen_reqs", "gen_tokens")
        for kind, summary in kinds_out.items():
            indices = [j for j, r in enumerate(rows) if r["kind"] == kind]
            summary["no_decode"] = sum(rows[j]["sum_rows"] == 0 for j in indices)
            summary["work_by_rank"] = {
                str(d): {k: sum(by_dp[d][j][k] for j in indices) for k in work_fields} for d in dps}
            summary["work"] = {k: sum(w[k] for w in summary["work_by_rank"].values()) for k in work_fields}
    if carried:
        out["carried_view"] = carried_view(
            [{"kind": "extend" if r["kind"] == "prompt" else "decode-only", "ms": r["mean_ms"], "t0": r["first_start"],
              "T": r["sum_ctx"], "Tmax": r["max_ctx"], "R": r["sum_rows"], "Rmax": r["max_rows"], "n": r["n_engines"]}
             for r in rows if r["kind"] in ("prompt", "decode_only")], seconds, fit_max_ms=fit_max_ms,
            decode_fit_max_ms=decode_fit_max_ms)
    return out


def dispatch_exposure(window, ranks, episodes, moves, *, rounds=None, steps=None, stall_s=1.0, decode_s=0.1):
    """Cross complete dispatch intervals with eviction and rebalance windows, in epoch seconds.

    Pass dp_rounds including the next dispatch or raw vLLM steps. The latter must align by index.
    A TokenSpeed gap is classified by the preceding plan (overlap lag one), never by the plan
    dispatched at its end. Uncertain boundaries and incomplete plans stay out of the controls. Compare stalls with the
    same spans five seconds earlier and later where all three fall inside the window.
    """
    start, end = window
    if (rounds is None) == (steps is None) or ranks < 1 or end <= start:
        raise ValueError("need one stream, positive rank count and nonempty window")
    times = []
    skew = []
    coverage = collections.Counter()
    if rounds is not None:
        expected = set(range(ranks))
        for i, r in enumerate(rounds):
            t = r["ts"]
            if not start <= t < end:
                continue
            complete = set(r["lines"]) == expected
            coverage.update(lines=len(r["lines"]), clusters=1, complete=int(complete))
            if complete:
                skew.append(1000 * (max(e["ts"] for e in r["lines"].values()) - t))
            u = rounds[i + 1]["ts"] if i + 1 < len(rounds) else end
            if not i or i + 1 == len(rounds) or u > end or any(
                    set(x["lines"]) != expected for x in rounds[i - 1:i + 2]):
                coverage.update(excluded=1, excluded_s=min(end, u) - t)
                continue
            kind = "decode_only" if all(e["kind"] == "Decode" for e in rounds[i - 1]["lines"].values()) else "prompt"
            times.append((t, u, kind))
    else:
        _, _, rows, audit = _vllm_dp_rows(steps, start, end, ranks)
        coverage.update(complete=len(rows), first=audit["first"], last=audit["last"])
        for r in rows:
            t, u = r["first_start"], r["last_end"]
            if u <= end:
                times.append((t, u, r["kind"]))
            else:
                coverage.update(excluded=1, excluded_s=end - t)
    cells = collections.defaultdict(collections.Counter)
    stalls = []
    for t, u, kind in times:
        ev, move = (any(a < u and b > t for a, b in spans) for spans in (episodes, moves))
        long = u - t >= stall_s
        slow = kind == "decode_only" and u - t >= decode_s
        cells[kind, ev, move].update(n=1, seconds=u - t, long=int(long), slow=int(slow))
        if long or slow:
            stalls.append(dict(t0=t, t1=u, ranks=set(range(ranks)), kind=kind, eviction=ev, move=move))
    controls = collections.defaultdict(collections.Counter)
    for s in stalls:
        t, u = s["t0"], s["t1"]
        if t - 5 >= start and u + 5 <= end:
            for offset in (-5, 0, 5):
                counts = controls[s["kind"], offset]
                counts.update(n=1, eviction=int(any(a < u + offset and b > t + offset for a, b in episodes)),
                              move=int(any(a < u + offset and b > t + offset for a, b in moves)))
    return dict(coverage=coverage, skew_ms=_dist4(skew), cells=dict(cells), stalls=stalls, controls=dict(controls))


def expert_windows(lines, window, year=None, offset_s=None):
    """TokenSpeed target host applies or vLLM async target envelopes including one second of stamp uncertainty."""
    spans = []
    for line in lines:
        if year is None:
            if "Expert rebalance" not in line or "target chunk" not in line:
                continue
            e = parse_rebalance_cost_line(line)
            if not e or e["event"] != "chunk_cost":
                continue
            a = e["ts"]
            b = a + e["host_ms"] / 1000
        else:
            if "Async EPLB rearranged" not in line or "(draft)" in line:
                continue
            m = re.search(r"(\d\d-\d\d \d\d:\d\d:\d\d).*Async EPLB rearranged .* in ([\d.]+) s", line)
            if not m:
                raise ValueError("unrecognized EPLB line")
            stamp = dt.datetime.strptime(f"{year}-{m[1]}", "%Y-%m-%d %H:%M:%S")
            t = stamp.replace(tzinfo=dt.timezone.utc).timestamp() - offset_s
            a, b = t - float(m[2]) - 0.005, t + 1
        if a < window[1] and b > window[0]:
            spans.append((a, b))
    return spans


def render_vllm_dp_steps(dp):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    q = lambda v, d=1: " / ".join(f(v[k], d) for k in ("mean", "p50", "p90", "p99"))  # noqa: E731
    heading = (f"DP steps: {dp['dp_steps']} matched by timer index" if "index_audit" in dp else
               f"DP steps (VLLM_DP_STEPS_RULE): {dp['dp_steps']} matched on engine {dp['reference_dp']}")
    out = [heading,
           "| DP-step kind | steps (/s) | s | mean-over-engines ms mean / p50 / p90 / p99 | max-engine ms mean / p50 / "
           "p90 / p99 | wall span ms mean / p50 / p90 / p99 | gap after ms mean / p50 / p90 / p99 | summed prompt tokens "
           "mean / p50 / p90 / p99 | largest prompt tokens mean / p50 / p90 / p99 | summed decode rows mean / p50 / p90 "
           "/ p99 | largest decode rows mean / p50 / p90 / p99 | engines with prompt (count: steps) | dummy engines "
           "(count: steps) |", "|" + "---|" * 13]
    for kind, k in dp["kinds"].items():
        out.append(f"| {kind} | {k['steps']} ({f(k['per_s'], 3)}) | {f(k['s'])} | {q(k['mean_ms'], 2)} | "
                   f"{q(k['max_ms'], 2)} | {q(k['span_ms'], 2)} | {q(k['gap_after_ms'], 3)} | "
                   f"{q(k['sum_prompt_tokens'], 0)} | {q(k['max_prompt_tokens'], 0)} | {q(k['sum_decode_rows'], 1)} | "
                   f"{q(k['max_decode_rows'], 1)} | {k['engines_with_prompt']} | {k['engines_dummy']} |")
    out += ["| DP-step kind | engine: last to start / last to end / longest (DP steps) |", "|---|---|"]
    for kind, k in dp["kinds"].items():
        out.append(f"| {kind} | " + "; ".join(f"{d}: {k['last_to_start'][d]} / {k['last_to_end'][d]} / "
                                              f"{k['longest'][d]}" for d in k["last_to_start"]) + " |")
    out += [f"fits (steps below {dp['fit_max_ms']:g} ms; residual = measured - fitted):",
            "| fit | n | a ms | b (ms per unit) | R2 | residual rms ms | residual p10 / p50 / p90 ms | x mean | y mean |",
            "|" + "---|" * 9]
    rowf = lambda name, v: (f"| {name} | {v['n']} | {f(v['a'], 2)} | {f(v['b'], 6)} | {f(v['r2'], 3)} | "  # noqa: E731
                            f"{f(v['rms'], 2)} | {f(v['res_p10'], 2)} / {f(v['res_p50'], 2)} / {f(v['res_p90'], 2)} | "
                            f"{f(v['x_mean'], 1)} | {f(v['y_mean'], 2)} |")
    for name, v in dp["fits"].items():
        out.append(rowf(name, v))
    for d, e in dp["engines"].items():
        out.append(rowf(f"engine {d} prompt by own tokens", e["prompt_fit"]))
        out.append(rowf(f"engine {d} decode-only by own rows", e["decode_fit"]))
    out += ["| engine | row-weighted ms: prompt / decode-only / all | prompt steps' share of rows | row-weighted steps "
            "a second | steps shorter than the short bound (their share of rows) |", "|---|---|---|---|---|"]
    for d, e in dp["engines"].items():
        rw = e["row_weighted"]
        out.append(f"| {d} | {f(rw['prompt']['ms'], 2)} / {f(rw['decode_only']['ms'], 2)} / {f(rw['all']['ms'], 2)} | "
                   f"{f(rw['prompt']['row_share'], 4)} | {f(rw['all']['steps_per_s'], 3)} | < {rw['short']['below_ms']:g} "
                   f"ms: {rw['short']['steps']} ({f(rw['short']['row_share'], 4)}) |")
    pw = dp["row_weighted_pooled"]
    out.append(f"| all engines | {f(pw['prompt']['ms'], 2)} / {f(pw['decode_only']['ms'], 2)} / {f(pw['all']['ms'], 2)} | "
               f"{f(pw['prompt']['row_share'], 4)} | {f(pw['all']['steps_per_s'], 3)} | < {pw['short']['below_ms']:g} "
               f"ms: {pw['short']['steps']} ({f(pw['short']['row_share'], 4)}) |")
    if pw.get("per_token"):
        t = pw["per_token"]
        out.append(f"predicted decode ms per output token at acceptance {t['acceptance']:g}: {f(t['ms_per_token'], 3)} "
                   f"= prompt steps {f(t['prompt_part'], 3)} + decode-only steps {f(t['decode_only_part'], 3)}")
    out += [f"| engine | records without a decode row by kind (steps, /s) | their ms mean / p50 / p90 / p99 | records "
            f"<= {dp['small_tokens']} tokens by kind (steps, /s) | their ms mean / p50 / p90 / p99 | records with "
            f"decode rows /s |", "|" + "---|" * 6]
    for d, e in dp["engines"].items():
        nd = "; ".join(f"{k} {v['steps']} ({f(v['per_s'], 3)})" for k, v in e["no_decode_row"].items()) or "-"
        sm = "; ".join(f"{k} {v['steps']} ({f(v['per_s'], 3)})" for k, v in e["small"].items()) or "-"
        out.append(f"| {d} | {nd} | {q(e['no_decode_row_ms'], 2)} | {sm} | {q(e['small_ms'], 2)} | "
                   f"{f(e['with_decode_rows_per_s'], 3)} |")
    return "\n".join(out)


def render_vllm_steps(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    q = lambda v, d=1: " / ".join(f(v[k], d) for k in ("mean", "p50", "p90", "p99"))  # noqa: E731
    q2 = lambda v, d=1: " / ".join(f(v[k], d) for k in ("mean", "p50", "p90"))  # noqa: E731
    out = [f"## {name} vLLM steps over {f(res['seconds'])} s (vllm-step records, RECIPE_STEP_RECORD=on)",
           "| engine | steps (/s) | prompt (Mix) steps (/s, s) | decode-only steps (/s, s) | dummy steps (s) | "
           "decode-only time share | prompt ms mean / p50 / p90 / p99 | decode-only ms mean / p50 / p90 / p99 | "
           "not in a step s (share) |",
           "|" + "---|" * 9]
    for dp, r in res["ranks"].items():
        k = r["kinds"]
        out.append(f"| {dp} | {r['steps']} ({f(r['steps_per_s'], 2)}) | {k['prompt']['steps']} "
                   f"({f(k['prompt']['per_s'], 3)}, {f(k['prompt']['s'])}) | {k['decode_only']['steps']} "
                   f"({f(k['decode_only']['per_s'], 2)}, {f(k['decode_only']['s'])}) | {k['dummy']['steps']} "
                   f"({f(k['dummy']['s'])}) | {f(r['decode_only_time_share'], 4)} | {q(k['prompt']['ms'])} | "
                   f"{q(k['decode_only']['ms'], 2)} | {f(r['not_in_a_step_s'])} ({f(r['not_in_a_step_share'], 4)}) |")
    p = res["pooled_ms"]
    out.append(f"all engines: prompt ms {q(p['prompt'])} (n {p['prompt']['n']}); decode-only ms "
               f"{q(p['decode_only'], 2)} (n {p['decode_only']['n']}); dummy ms {q(p['dummy'], 2)} (n {p['dummy']['n']})")
    out += ["| engine | prompt tokens a prompt step mean / p50 / p90 | prompt requests a prompt step | decode rows a "
            "prompt step | decode rows a decode-only step | decode tokens a decode-only step | prompt spacing steps "
            "mean / p50 / p90 / p99 | prompt spacing s mean / p50 / p90 / p99 | gap between steps ms p50 / p90 / p99 "
            "| missing indices |", "|" + "---|" * 10]
    for dp, r in res["ranks"].items():
        g = r["gap_between_steps_ms"]
        out.append(f"| {dp} | {q2(r['prompt_tokens_per_prompt_step'], 0)} | {q2(r['prompt_requests_per_prompt_step'])} "
                   f"| {q2(r['decode_rows_per_prompt_step'])} | {q2(r['decode_rows_per_decode_step'])} | "
                   f"{q2(r['decode_tokens_per_decode_step'])} | {q(r['prompt_spacing_steps'])} | "
                   f"{q(r['prompt_spacing_s'], 3)} | {f(g['p50'], 3)} / {f(g['p90'], 3)} / {f(g['p99'], 3)} | "
                   f"{r['missing_indices']} |")
    reasons = sorted({k for r in res["ranks"].values() for k in r["releases"]})
    out += [f"prompt-step releases (inferred, {res['release_window_s']:g} s window: VLLM_RELEASE_RULE):",
            "| engine | " + " | ".join(reasons) + " | release lag ms p50 / p90 |",
            "|" + "---|" * (len(reasons) + 2)]
    for dp, r in res["ranks"].items():
        lg = r["release_lag_ms"]
        out.append(f"| {dp} | " + " | ".join(str(r["releases"].get(k, 0)) for k in reasons)
                   + f" | {f(lg['p50'])} / {f(lg['p90'])} |")
    a = res["alignment"]
    out.append(f"DP alignment over {a['steps']} steps of engine {a.get('reference_dp', '-')}: start spread ms "
               f"{q(a['start_spread_ms'], 3)}; end spread ms {q(a['end_spread_ms'], 3)}")
    return "\n".join(out)


VLLM_PHASE_MARKS_RULE = (
    "phase marks: the decode-only steps (not dummy, no prompt tokens) of every engine in the window, each by its start's "
    "phase, the seconds since the latest mark at or before it (marks: an external periodic activity, e.g. the "
    "admission sampler's reads, a status poll), binned by --phase-bin-s up to the marks' median period: per bin the "
    "steps, their mean GPU-timed ms and mean decode rows (gen_reqs). A periodic activity that slows the engine shows "
    "as longer steps in the bins it covers. When the marks carry their own length (gpu_admission.py samples: t and "
    "cost_ms), the steps starting inside a read [t, t + cost] against those starting outside it, with each side's "
    "mean ms, mean rows and the difference (in - out); the bins' spread (max - min of the bin means) and the "
    "standard error of one bin's mean (the steps' sd / sqrt of the bin's steps, the median over bins) bound what the "
    "records can resolve.")


def read_phase_marks(path):
    """Marks for --phase-marks: [(t, length_s or None)] sorted, from a gpu_admission.py samples.jsonl(.gz) (t, cost_ms),
    a lease status log (lines '=== <ISO 8601 UTC>'), or a file of epoch seconds (one a line)."""
    import gzip, json
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                d = json.loads(line)
                if "t" in d:
                    out.append((float(d["t"]), d["cost_ms"] / 1e3 if d.get("cost_ms") is not None else None))
            elif line.startswith("=== "):
                out.append((dt.datetime.fromisoformat(line[4:].strip().replace("Z", "+00:00")).timestamp(), None))
            else:
                try:
                    out.append((float(line), None))
                except ValueError:
                    continue
    return sorted(out)


def vllm_phase_marks(steps, marks, start, end, bin_s=0.025):
    """VLLM_PHASE_MARKS_RULE over parse_vllm_steps steps and read_phase_marks marks."""
    ts = [t for t, _ in marks]
    periods = sorted(b - a for a, b in zip(ts, ts[1:]))
    if not periods:
        raise ValueError("phase marks: fewer than two marks")
    period = periods[len(periods) // 2]
    bins, inside, outside = collections.defaultdict(list), [], []
    for st in steps:
        if not (start <= st["start"] < end) or vllm_step_kind(st) != "decode_only":
            continue
        k = bisect.bisect_right(ts, st["start"]) - 1
        if k < 0:
            continue
        ph = st["start"] - ts[k]
        if ph >= period:
            continue
        x = (st["gpu_ms"], st["gen_reqs"])
        bins[int(ph / bin_s)].append(x)
        if marks[k][1] is not None:
            (inside if ph <= marks[k][1] else outside).append(x)
    mean = lambda xs, i: sum(x[i] for x in xs) / len(xs) if xs else None  # noqa: E731
    rows = [{"phase_s": b * bin_s, "steps": len(v), "ms_mean": mean(v, 0), "rows_mean": mean(v, 1)}
            for b, v in sorted(bins.items())]
    allms = [x[0] for v in bins.values() for x in v]
    sd = statistics.pstdev(allms) if len(allms) > 1 else None
    ses = sorted(sd / math.sqrt(r["steps"]) for r in rows if r["steps"]) if sd is not None else []
    bm = [r["ms_mean"] for r in rows if r["ms_mean"] is not None]
    res = {"rule": VLLM_PHASE_MARKS_RULE, "marks": len(marks), "period_s": period, "bin_s": bin_s, "bins": rows,
           "steps": len(allms), "ms_mean": sum(allms) / len(allms) if allms else None, "ms_sd": sd,
           "bin_spread_ms": (max(bm) - min(bm)) if bm else None, "bin_se_ms": ses[len(ses) // 2] if ses else None}
    if inside or outside:
        lens = sorted(m[1] for m in marks if m[1] is not None)
        res["read"] = {"read_s_median": lens[len(lens) // 2], "inside": {"steps": len(inside), "ms_mean": mean(inside, 0),
                       "rows_mean": mean(inside, 1)}, "outside": {"steps": len(outside), "ms_mean": mean(outside, 0),
                       "rows_mean": mean(outside, 1)},
                       "diff_ms": (mean(inside, 0) - mean(outside, 0)) if inside and outside else None}
    return res


def render_vllm_phase_marks(name, r):
    out = [f"## phase marks {name}: {r['marks']} marks, median period {r['period_s']:.3f} s; {r['steps']} decode-only "
           f"steps, mean {r['ms_mean']:.3f} ms (sd {r['ms_sd']:.3f}); bin means spread {r['bin_spread_ms']:.3f} ms, "
           f"one bin's SE {r['bin_se_ms']:.3f} ms"]
    if "read" in r:
        x = r["read"]
        out.append(f"steps starting inside a read (median {x['read_s_median'] * 1e3:.1f} ms): {x['inside']['steps']}, "
                   f"{x['inside']['ms_mean']:.3f} ms, rows {x['inside']['rows_mean']:.2f}; outside: "
                   f"{x['outside']['steps']}, {x['outside']['ms_mean']:.3f} ms, rows {x['outside']['rows_mean']:.2f}; "
                   f"inside - outside {x['diff_ms']:+.3f} ms")
    out.append("| phase s | steps | decode-only ms mean | rows mean |")
    out.append("|---|---|---|---|")
    for b in r["bins"]:
        out.append(f"| {b['phase_s']:.3f} | {b['steps']} | {b['ms_mean']:.3f} | {b['rows_mean']:.2f} |")
    return "\n".join(out)


def _work_round(t, ms, g, p, chunks, active, skew, verify, alt, **extra):
    kind = ("M" if sum(g) else "P") if sum(p) else ("D" if sum(g) else "I")
    return dict(t=t, ms=ms, alt=alt, g=g, p=p, G=sum(g), P=sum(p), gm=max(g), pm=max(p), chunks=chunks,
                active=active, skew=skew, kind=kind, verify=verify, **extra)


def _dispatch_work(events, ranks, width, tol):
    rounds = dp_rounds(events, tol, ROUND_LAG)
    out = []
    for i, r in enumerate(rounds):
        lines = r["lines"]
        if any(d not in range(ranks) for d in lines):
            raise ValueError("unexpected dispatch rank")
        g = tuple(line_decode_rows(lines[d]) if d in lines else 0 for d in range(ranks))
        p = tuple(line_prompt_tokens(lines[d], width) if d in lines else 0 for d in range(ranks))
        if any(e["kind"] != "Decode" and (not p[d] or e["running"] < e["new_seq"]) for d, e in lines.items()):
            raise ValueError("check verify width and dispatch fields")
        skew = 1000 * (max(e["ts"] for e in lines.values()) - r["ts"])
        alt = (rounds[i + 1]["ts"] - r["ts"]) * 1000 if i + 1 < len(rounds) else None
        ctx = sum(g[d] * e.get("avg_seq_len", 0) for d, e in lines.items())
        out.append(_work_round(r["ts"], r["ms"], g, p, sum(e.get("new_seq", 0) for e in lines.values()),
                               len(lines), skew, sum(g) * width, alt, ctx=ctx,
                               queued=sum(e.get("queue", 0) for e in lines.values())))
    return out


def _timer_round(group, width):
    ranks = len(group)
    g = tuple(s["gen_reqs"] for s in group)
    p = tuple(s["ctx_tokens"] for s in group)
    if any(s["dummy"] and (s["gen_reqs"] or s["ctx_tokens"] or s["gen_tokens"] or s["ctx_reqs"])
           for s in group):
        raise ValueError("dummy with scheduled work")
    t = min(s["start"] for s in group)
    ms = sum(s["gpu_ms"] for s in group) / ranks
    alt = (max(s["end"] for s in group) - t) * 1000
    return _work_round(t, ms, g, p, sum(s["ctx_reqs"] for s in group),
                       ranks - sum(s["dummy"] for s in group), 1000 * (max(s["start"] for s in group) - t),
                       sum(s["gen_tokens"] for s in group), alt, index=group[0]["i"],
                       end_skew=1000 * (max(s["end"] for s in group) - min(s["end"] for s in group)),
                       read_ms=min((s["read"] - s["end"]) * 1000 for s in group),
                       short=sum(s["gen_tokens"] != width * s["gen_reqs"] for s in group),
                       longest=max(s["gpu_ms"] for s in group))


def indexed_vllm_groups(steps, start, end, ranks, *, prefix_after=None):
    """Return complete timer groups in index order (one step per rank) and the nearest-start audit."""
    by_dp, dps, _, audit = _vllm_dp_rows(steps, start, end, index_ranks=ranks, prefix_after=prefix_after)
    return zip(*(by_dp[d] for d in dps)), audit


def _timer_work(steps, start, end, ranks, width, *, prefix_after=None):
    # A sending boundary can split an index. Validate the full streams before slicing.
    groups, audit = indexed_vllm_groups(steps, start, end, ranks, prefix_after=prefix_after)
    return [_timer_round(group, width) for group in groups], audit


def _work_demand(rounds, records):
    """Attach successful client requests in flight and mean input length after first token (a proxy for context)."""
    changes = []
    for r in records:
        if r["phase"] != "profiling" or r["error"] or r["start"] is None or r["end"] is None:
            continue
        changes.extend([(r["start"], 1, 0, 0), (r["end"], -1, 0, 0)])
        if r["ttft_s"] is not None and r["isl"] is not None and r["start"] + r["ttft_s"] < r["end"]:
            changes.extend([(r["start"] + r["ttft_s"], 0, 1, r["isl"]), (r["end"], 0, -1, -r["isl"])])
    changes.sort(reverse=True)
    live = decoding = tokens = 0
    for r in rounds:
        while changes and changes[-1][0] <= r["t"]:
            _, n, d, p = changes.pop()
            live += n
            decoding += d
            tokens += p
        r.update(live=live, isl=tokens / decoding if decoding else None)


def _work_dist(xs):
    d = _dist4(xs)
    return "/".join(f"{d[k]:.3f}" for k in ("mean", "p50", "p90", "p99")) if xs else "-"


def _work_account(name, rows, start, end, ranks, width, hold_ms, holds):
    timed = [r for r in rows if r["ms"] is not None]
    span = end - start
    seconds = sum(r["ms"] for r in timed) / 1000
    g = sum(r["G"] for r in timed)
    exposure = sum(r["G"] * r["ms"] for r in timed)
    prompts = [i for i, r in enumerate(rows) if r["P"]]
    pairs = list(zip(prompts, prompts[1:]))
    spacing = [1000 * (rows[j]["t"] - rows[i]["t"]) for i, j in pairs]
    print("wall", name, f"{span:.6f}", len(rows), f"{seconds:.6f}", f"{span-seconds:.6f}",
          f"{rows[0]['t']-start:.6f}", f"{end-rows[-1]['t']:.6f}", f"{exposure/g:.4f}" if g else "-",
          _work_dist([r["skew"] for r in rows]), f"{max(r['skew'] for r in rows):.3f}",
          sum(r["t"] + r["skew"] / 1000 >= end for r in rows))
    print("cadence", name, len(prompts), _work_dist(spacing), sum(x < hold_ms for x in spacing),
          _work_dist([j - i - 1 for i, j in pairs]), sum(r["P"] for r in rows),
          f"{sum(r['P'] for r in rows)/span:.1f}", _work_dist([rows[i]["P"] for i in prompts]))
    if holds is not None:
        h = vllm_hold_summary(holds, start, end)
        print("hold", name, h["decisions"], f"{h['held_s']:.3f}", h["releases_after_hold"],
              h["release_reasons"], h["held_s_before_release"]["mean"])
        print("timer", name, rows[0]["index"], rows[-1]["index"], _work_dist([r["end_skew"] for r in rows]),
              f"{min(r['read_ms'] for r in rows):.3f}", f"{sum(r['longest'] for r in rows)/1000:.4f}",
              f"{sum(r['alt'] for r in rows)/1000:.4f}")
    else:
        print("queue", name, _work_dist([rows[i]["queued"] for i in prompts]),
              sum(r["queued"] > 0 and r["kind"] == "D" for r in rows))
    for kind in "DMPI":
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        ts = [r for r in rs if r["ms"] is not None]
        partial = [r for r in rs if r["active"] != ranks]
        if kind in ("D", "M"):
            print("participation", name, kind, "active", dict(sorted(collections.Counter(
                r["active"] for r in rs).items())), "extend", dict(sorted(collections.Counter(
                    sum(x > 0 for x in r["p"]) for r in rs).items())))
        total = lambda key: sum(r[key] for r in rs)  # noqa: E731
        work = lambda seq: "/".join(str(sum(r[k] for r in seq)) for k in ("G", "P"))  # noqa: E731
        exp = sum(r["G"] * r["ms"] for r in ts)
        gen = sum(r["G"] for r in ts)
        print("kind", name, kind, len(rs), f"{len(rs)/span:.4f}", len(ts), f"{sum(r['ms'] for r in ts)/1000:.5f}",
              _work_dist([r["ms"] for r in ts]), work(rs), total("chunks"), total("verify"),
              f"{exp:.2f}", f"{exp/gen:.4f}" if gen else "-", f"{exp/g:.4f}" if g else "-",
              len(partial), work(partial), f"{sum(r['ms'] or 0 for r in partial)/1000:.5f}",
              work([r for r in rs if r["ms"] is None]))
        def rank_sums(key):
            return ",".join(str(sum(v)) for v in zip(*(r[key] for r in rs)))
        print("ranks", name, kind, rank_sums("g"), rank_sums("p"))
        def peak(key, field):
            return f"{total(key)/len(rs):.2f}/{ranks*total(key)/total(field):.3f}" if total(field) else "-"
        print("shape", name, kind, peak("gm", "G"), peak("pm", "P"),
              sum(r["active"] for r in rs), sum(sum(x > 0 for x in r["g"]) for r in rs),
              sum(sum(x > 0 for x in r["p"]) for r in rs),
              max(max(r["g"]) for r in rs), max(max(r["p"]) for r in rs),
              max(max(a * width + b for a, b in zip(r["g"], r["p"])) for r in rs),
              sum(r.get("short", 0) for r in rs),
              _work_dist([r["live"] for r in rs]), _work_dist([r["isl"] for r in rs if r["isl"] is not None]),
              f"{total('ctx')/total('G'):.1f}" if kind == "D" and "ctx" in rs[0] else "-")
    isolated = [r for a, r, b in zip(rows, rows[1:], rows[2:])
                if a["kind"] == b["kind"] == "D" and r["kind"] == "M" and r["ms"] is not None]
    print("isolated", name, len(isolated), _work_dist([r["ms"] for r in isolated]),
          _work_dist([r["alt"] for r in isolated]))


def _work_buckets(point, engine):
    log, key = (("server.stderr.log", "decode_graph_batches") if engine == "T" else
                ("server.stdout.log", "decode_cudagraph_capture_request_sizes"))
    import itertools
    with (point / log).open(errors="replace") as fh:
        findings = startup_findings(itertools.takewhile(lambda l: "vllm-step dp=" not in l, fh),
                                    "tokenspeed" if engine == "T" else "vllm")
    sizes = next((f["value"] for f in findings if f["key"] == key), None)
    if not sizes:
        raise ValueError(f"{point}: missing decode capture sizes")
    return sorted(map(int, sizes.split(",")))


def _work_budget(name, rows, buckets, budget, width):
    # Conditional graph shape only: neither log tells whether this dispatch replayed a graph.
    decode = [r for r in rows if r["kind"] == "D" and not r.get("short")]
    for r in decode:
        j = bisect.bisect_left(buckets, r["gm"])
        r["bucket"] = buckets[j] if j < len(buckets) else 0
    hit = [r for r in decode if r["bucket"]]
    mixed = [r for r in rows if r["kind"] == "M" and not r.get("short")]
    loads = [width * x + y for r in mixed for x, y in zip(r["g"], r["p"])]
    print("capacity", name, len(hit), sum(r["G"] for r in hit), sum(r["gm"] for r in hit),
          sum(r["bucket"] for r in hit), len(loads), sum(loads), sum(x == budget for x in loads),
          sum(x > budget for x in loads), sum(r["G"] for r in mixed), sum(r["P"] for r in mixed))


def _support_detail(common, tables, weights, mass, ref_start, results):
    if not common:
        return
    shared = list(map(min, zip(*mass)))
    per_point = []
    for t, counts, row in zip(tables, mass, results):
        means = [sum(r["ms"] * r["G"] for r in t[k]) / n for k, n in zip(common, counts)]
        per_point.append(means)
        row["overlap"] = sum(x * w for x, w in zip(means, shared)) / sum(shared)
        row["weight"] = sum(shared)
    gaps = [statistics.mean(x[:ref_start]) - statistics.mean(x[ref_start:]) for x in zip(*per_point)]
    # The cell contributing most to the signed comparison in absolute value.
    j = max(range(len(common)), key=lambda i: abs(gaps[i]) * weights[i])
    k = common[j]
    for t, row, counts, means in zip(tables, results, mass, per_point):
        row["negative"] = (sum(x < 0 for x in gaps), sum(w for w, x in zip(weights, gaps) if x < 0), sum(weights))
        row["cell"] = (k, len(t[k]), counts[j], means[j], max(r["ms"] for r in t[k]),
                       sum(r["live"] * r["G"] for r in t[k]) / counts[j],
                       min(r["t"] for r in t[k]))


def _joint_key(r, mode, scale):
    g, p, m, n = r["G"], r["P"], r["gm"], r["pm"]
    if mode == "exact":
        return g, m, p, n
    if mode == "vector":
        return tuple(sorted(zip(r["g"], r["p"])))
    if mode == "bucket":
        return g // 16, r["bucket"]
    if mode == "request":
        return g // 32, m // 8, p // 8192, n // 2048, r["chunks"] // 8, sum(x > 0 for x in r["p"])
    if mode == "sum":
        return p if p else g
    if mode == "peak":
        return n if p else m
    if mode == "prompt":
        return p // 16384, n // 4096
    base = (g // (64 // scale), m // (16 // scale), p // (16384 // scale), n // (4096 // scale))
    if mode == "split":
        return base, min(r["g"]) // 16, sorted(r["g"])[len(r["g"]) // 2] // 16
    if mode == "ranks":
        return base, tuple(sorted((x // 32, y // 8192) for x, y in zip(r["g"], r["p"])))
    if mode == "demand":
        return base, r["live"] // 64, None if r["isl"] is None else int(r["isl"] // 32768)
    if mode == "chunks":
        return base, r["chunks"] // 8, sum(x > 0 for x in r["p"])
    return base


def work_cells(samples, key, minimum=1):
    """Index each sample by work and return the keys with at least minimum rounds in every sample."""
    tables = []
    for sample in samples:
        table = collections.defaultdict(list)
        for row in sample:
            table[key(row)].append(row)
        tables.append(table)
    common = set.intersection(*({k for k, v in t.items() if len(v) >= minimum} for t in tables))
    return tables, common


def joint_support(samples, ref_start, mode, scale=1, minimum=1, detail=False):
    """Compare row-weighted durations on cells present in every sample. Reference samples start at ref_start."""
    tables, common = work_cells(samples, lambda r: _joint_key(r, mode, scale), minimum)
    common = sorted(common, key=str)
    mass = [[sum(r["G"] for r in t[k]) for k in common] for t in tables]
    weights = [list(map(sum, zip(*side))) for side in (mass[ref_start:], mass[:ref_start])]
    out = []
    for t, counts in zip(tables, mass):
        vs = [r for k in common for r in t[k]]
        row = dict(rounds=len(vs), rows=sum(counts), prompt=sum(r["P"] for r in vs),
                   seconds=sum(r["ms"] for r in vs) / 1000)
        if common:
            for field in ("ms", "alt", "G", "gm", "P", "pm", "live"):
                means = [sum(r[field] * r["G"] for r in t[k]) / n for k, n in zip(common, counts)]
                row[field] = sum(x * w for x, w in zip(means, weights[0])) / sum(weights[0])
                if field == "ms":
                    row["reverse"] = sum(x * w for x, w in zip(means, weights[1])) / sum(weights[1])
        out.append(row)
    if detail:
        _support_detail(common, tables, weights[0], mass, ref_start, out)
    return len(common), out


def _shared_intervals(hours, kind, ranks, mode, minimum, *, detail=False):
    """Return row-ms at each hour's own mix and at the other hours' cell means on the same support."""
    samples = [[r for r in rows if r["kind"] == kind and r["ms"] is not None
                and r["active"] == ranks and not r.get("short")] for rows in hours.values()]
    tables, common = work_cells(samples, lambda r: _joint_key(r, mode, 1), minimum)
    keys = sorted(common)
    mass = [{k: sum(r["G"] for r in t[k]) for k in keys} for t in tables]
    means = {label: {k: sum(r["ms"] * r["G"] for r in t[k]) / weights[k] for k in keys}
             for label, weights, t in zip(hours, mass, tables)}
    result = {label: dict(cells=len(keys), covered=sum(weights.values()),
                          row_ms={other: math.fsum(weights[k] * m[k] for k in keys) for other, m in means.items()})
              for label, weights in zip(hours, mass)}
    if detail:
        for label, table in zip(hours, tables):
            keep = [r for k in keys for r in table[k]]
            result[label].update(rounds=len(keep), elapsed_ms=math.fsum(r["ms"] for r in keep),
                                 rank_g=[sum(r["g"][d] for r in keep) for d in range(ranks)],
                                 rank_p=[sum(r["p"][d] for r in keep) for d in range(ranks)],
                                 sum_peak_g=sum(r["gm"] for r in keep), sum_peak_p=sum(r["pm"] for r in keep))
    return result


def service_prices(hours, reference, rt, ranks, forced, *, mixed_minimum=10, rank_vectors=False, detail=False):
    """Conditional sensitivities on common elapsed intervals. Keep observed workload and charge no uncovered row."""
    client = _load_request_times_module()
    records = {r["label"]: r for r in rt["inputs"]}
    if not set(reference) < hours.keys() or not reference or forced <= 0 or mixed_minimum < 1:
        raise ValueError("need two sides, positive acceptance and positive coverage threshold")
    modes = {"D": "vector", "M": "vector"} if rank_vectors else {"D": "exact", "M": "joint"}
    support = {k: _shared_intervals(hours, k, ranks, modes[k], 1 if k == "D" else mixed_minimum, detail=detail) for k in "DM"}
    totals, pairs = {}, []
    for label, rows in hours.items():
        timed = [r for r in rows if r["G"] and r["ms"] is not None]
        mass = sum(r["G"] for r in timed)
        cost = math.fsum(r["G"] * r["ms"] for r in timed)
        mixed = math.fsum(r["G"] * r["ms"] for r in timed if r["kind"] == "M")
        terms = client.steer_terms(records[label])
        if mass <= 0 or cost <= mixed or terms["gpus"] != ranks:
            raise ValueError("need timed decode rows and matching GPU counts")
        proxy = cost / (mass * forced)
        totals[label] = dict(rows=mass, row_ms=cost, mixed_ms=mixed, proxy=proxy, terms=terms,
                             proxy_total=client.steer_predict(proxy, terms["ttft_s"], w=terms, gpus=ranks)["total"])
        if label in reference:
            continue
        for ref in reference:
            def reduction(k):
                times = support[k][label]["row_ms"]
                return (times[label] - times[ref]) / (mass * forced)

            d, m = reduction("D"), reduction("M")
            p = terms["p_ms"]
            total, tail = records[label]["total_tput_per_gpu"], records[label]["intvty_p90"]
            gap = records[ref]["total_tput_per_gpu"] - total, records[ref]["intvty_p90"] - tail
            pair = dict(label=label, reference=ref, gap=gap, decode_ms=d, mixed_ms=m)
            modes_delta = [("fixed", d), ("responsive", d / (1 - mixed / cost)), ("both", d + m)]
            if detail:
                # Restrict the load response to measured shared mixed cells.
                shared = support["M"][label]["row_ms"][label]
                modes_delta.append(("shared_response", d / (1 - shared / cost)))
            for mode, delta in modes_delta:
                if delta >= p:
                    raise ValueError("substitution exceeds measured pooled time")
                # Normalize at the measured point. Assume tail and pool have identical fractional response.
                gain = total * (terms["cycle_s"] / (terms["cycle_s"] - terms["decode_tokens"] * delta / 1000) - 1)
                user = tail * (p / (p - delta) - 1)
                pair[mode] = dict(gain=[gain, user], residual=[gap[0] - gain, gap[1] - user])
            pairs.append(pair)
    return dict(support=support, totals=totals, pairs=pairs)


def _work_matches(hours, ref_start, ranks, width, detail):
    for kind in "DM":
        samples = [[r for r in rs if r["kind"] == kind and r["ms"] is not None and r["active"] == ranks
                    and not r.get("short")] for rs in hours]
        modes = [("sum", 1, 1), ("peak", 1, 1), ("exact", 1, 1), ("vector", 1, 1),
                 ("joint", 1, 1), ("joint", 2, 1), ("joint", 1, 10), ("ranks", 1, 1), ("split", 1, 1), ("demand", 1, 1)]
        if kind == "M":
            modes.extend([("prompt", 1, 1), ("chunks", 1, 1)])
        if detail:
            modes.append(("bucket" if kind == "D" else "request", 1, 1))
        for mode, scale, minimum in modes:
            data = [[r for r in sample if r["bucket"]] for sample in samples] if mode == "bucket" else samples
            cells, results = joint_support(data, ref_start, mode, scale, minimum, detail)
            label = f"{mode}/{scale}/{minimum}"
            print("match", kind, label, cells, *(f"{r['rounds']}:{r['rows']}:{r['prompt']}:{r['seconds']:.2f}"
                                               for r in results))
            if cells:
                if detail:
                    print("overlap", kind, label, results[0]["weight"], *(f"{r['overlap']:.4f}" for r in results))
                    print("negative", kind, label, *results[0]["negative"])
                    print("outside", kind, label, *(sum(r["G"] for r in rs if r["kind"] == kind) - result["rows"]
                                                    for rs, result in zip(hours, results)))
                    print("cell", kind, label, results[0]["cell"][0],
                          *("%d:%d:%.4f:%.4f:%.1f:%.6f" % r["cell"][1:] for r in results))
                for k in ("ms", "reverse", "alt"):
                    x = [r[k] for r in results]
                    diff = statistics.mean(x[:ref_start]) - statistics.mean(x[ref_start:])
                    print(k, kind, label, *(f"{v:.4f}" for v in x), f"{diff:+.4f}")
                for k in ("G", "gm", "P", "pm", "live"):
                    if kind == "M" or k not in ("P", "pm"):
                        print(k, kind, label, *(f"{r[k]:.2f}" for r in results))


def _profile_bounds(point):
    pattern = _load_request_times_module().PROFILE_BOUNDS
    with (point / "aiperf/aiperf.log").open() as f:
        marks = [m.groups() for line in f if (m := pattern.search(line))]
    if len(marks) != 1:
        raise ValueError(f"{point}: need one profiling phase with sending and drain boundaries")
    return tuple(map(int, marks[0]))


def joint_point(point, engine, ranks, width, tol, audit=False, *, common_prefix=False):
    """Read the sending and drain boundaries and the complete dispatch or indexed event stream of one point."""
    marks = _profile_bounds(point)
    start, stop, end = (ns / 1e9 for ns in marks)
    holds = None
    if engine == "T":
        with (point / "server.stderr.log").open(errors="replace") as fh:
            events = [e for e in parse_lines(l for l in fh if " batch." in l)
                      if e["kind"] in ROUND_LINE_KINDS and start <= e["ts"] < end]
        rows = _dispatch_work(events, ranks, width, tol)
        summary = ("dispatch", len(events), len(rows), len(dp_rounds(events, tol / 10)) if audit else None)
    elif engine == "V":
        holds = []
        with (point / "server.stdout.log").open(errors="replace") as fh:
            steps, anchors, _ = parse_vllm_steps(fh, holds)
        rows, indices = _timer_work(steps, start, end, ranks, width, prefix_after=stop if common_prefix else None)
        summary = ("index", indices["first"], indices["last"], indices["nearest_wrong_pairs"],
                   indices["nearest_changed_rounds"], len(anchors), max(x["sync_us"] for x in anchors))
        if common_prefix:
            summary += ({"excluded": indices["excluded"]},)
    else:
        raise ValueError(engine)
    return tuple(map(str, marks)), rows, holds, summary


def joint_work_main(argv):
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="batch_log.py joint-work",
                                 description="Compare synchronized TokenSpeed dispatches and indexed vLLM timers "
                                             "on joint work cells, sending and through AIPerf drain.")
    for name in ("tokenspeed", "vllm"):
        ap.add_argument("--" + name, type=Path, action="append", required=True, help="kept point, repeat per hour")
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--verify-rows", type=int, required=True)
    ap.add_argument("--peer-tol-ms", type=float, default=20)
    ap.add_argument("--hold-ms", type=float, required=True, help="threshold for prompt-spacing counts")
    ap.add_argument("--common-prefix", action="store_true",
                    help="audit and omit one unmatched terminal vLLM index after sending")
    ap.add_argument("--audit-budget", type=int, metavar="TOKENS",
                    help="audit per-rank input cap, conditional graph padding and shared-cell weights "
                         "(needs both engines' logged decode graph sizes)")
    a = ap.parse_args(argv)
    if min(a.ranks, a.verify_rows, a.peer_tol_ms, a.hold_ms) <= 0 or (a.audit_budget is not None and a.audit_budget <= 0):
        ap.error("all numeric options must be positive")
    print("wall: span_s rounds covered_s residual_s first_offset_s last_to_end_s ms/row start_skew_ms max split")
    print("cadence: prompts spacing_ms under_threshold intervening tokens tokens/s size")
    print("kind: rounds Hz timed seconds ms rows/tokens chunks verify row_ms ms/row contribution partial "
          "partial_rows/tokens partial_s untimed_rows/tokens")
    print("shape: mean_peak/ratio G P active generating extending max_G max_P max_inputs atypical_width "
          "live mean_ISL decode_context")
    print("distributions: mean/p50/p90/p99")
    hours = {"send": [], "full": []}
    for engine, points in (("T", a.tokenspeed), ("V", a.vllm)):
        for i, point in enumerate(points, 1):
            label = engine + str(i)
            marks, rows, holds, summary = joint_point(point, engine, a.ranks, a.verify_rows, a.peer_tol_ms / 1000,
                                                       audit=True, common_prefix=a.common_prefix)
            start, stop, end = (int(x) / 1e9 for x in marks)
            print("phase", label, *marks)
            print(summary[0], label, *summary[1:])
            if a.audit_budget:
                buckets = _work_buckets(point, engine)
                print("ladder", label, buckets)
            _work_demand(rows, aiperf_request_records(point / "aiperf/profile_export.jsonl"))
            for window, cutoff in (("send", stop), ("full", end)):
                selected = [r for r in rows if r["t"] < cutoff]
                if not selected:
                    ap.error(f"{point}: empty {window} round stream")
                _work_account(label + "-" + window, selected, start, cutoff, a.ranks, a.verify_rows, a.hold_ms, holds)
                if a.audit_budget:
                    _work_budget(label + "-" + window, selected, buckets, a.audit_budget, a.verify_rows)
                hours[window].append(selected)
    print("match fields: kind, mode/scale/minimum, cells, rounds:rows:prompt:seconds per point in T then V order")
    print("ms, reverse, alt: per point then T mean minus V mean. G/gm/P/pm/live: per point.")
    if a.audit_budget:
        print("capacity: D in ladder, sum G, sum peaks/buckets then M ranks, inputs, at/over cap, G, P")
        print("overlap: sum of minimum G per cell then ms at those weights. outside: excluded G per point")
        print("negative: cells with T faster, reference rows there, all shared reference rows")
        print("cell: largest absolute contribution, rounds:rows:ms:max_ms:live:first_epoch per point")
    for window, samples in hours.items():
        print("support", window)
        _work_matches(samples, len(a.tokenspeed), a.ranks, a.verify_rows, a.audit_budget is not None)
    return 0


def vllm_steps_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py vllm-steps", description="vLLM's per-step records "
                                 "(serving/recipes/vllm-step-record, RECIPE_STEP_RECORD=on) per DP engine over a "
                                 "window: steps by kind with their lengths, prompt and decode work, prompt-step "
                                 "spacing, the delayer's releases, time not in a step, and the engines' alignment")
    ap.add_argument("log", nargs="+", help="the vLLM server log(s) holding the vllm-step lines (server.stdout.log)")
    ap.add_argument("--window", help="START,END (ISO 8601, UTC without an offset, or epoch seconds)")
    ap.add_argument("--window-from-aiperf", metavar="PROFILE_EXPORT",
                    help="in place of --window: AIPerf profile_export.jsonl's profiling phase (aiperf_window)")
    ap.add_argument("--release-window", type=float, default=1.0, metavar="S",
                    help="seconds before a prompt step's start within which a delayer FIRE line releases it "
                         "(VLLM_RELEASE_RULE; default 1.0)")
    ap.add_argument("--dp-steps", action="store_true",
                    help="also the DP steps (the engines' matched steps): kinds, lengths, gaps, the engine each waits "
                         "for, the prompt-step and decode-only fits with residuals, records without a decode row and "
                         "small records (VLLM_DP_STEPS_RULE)")
    ap.add_argument("--index-ranks", type=int, metavar="N",
                    help="--dp-steps: group N synchronized timer streams by index, including dummy steps")
    ap.add_argument("--fit-max-ms", type=float, default=1000.0, metavar="MS",
                    help="--dp-steps: steps this long or longer are left out of every fit (default 1000)")
    ap.add_argument("--decode-fit-max-ms", type=float, metavar="MS",
                    help="--dp-steps: the decode-only fits' own bound in place of --fit-max-ms (e.g. 60, as "
                         "itl-budget --decode-fit-max-ms leaves TokenSpeed's host-gap passes out)")
    ap.add_argument("--small-tokens", type=int, default=64, metavar="N",
                    help="--dp-steps: a small record schedules at most N tokens (default 64)")
    ap.add_argument("--short-ms", type=float, default=20.0, metavar="MS",
                    help="--dp-steps: the share of decode rows in steps shorter than MS (default 20)")
    ap.add_argument("--acceptance", type=float, metavar="A",
                    help="--dp-steps: tokens a decode row commits (e.g. the point's agentic-c*.acceptance.json): "
                         "predict the decode ms per output token from the row-weighted steps")
    ap.add_argument("--carried-view", action="store_true",
                    help="--dp-steps: also the DP steps as a decoding request carries them (carried_view, "
                         "CARRIED_VIEW_RULE)")
    ap.add_argument("--phase-marks", action="append", default=[], metavar="NAME=PATH",
                    help="the decode-only steps by their phase after the marks in PATH (a gpu_admission.py "
                         "samples.jsonl(.gz), a lease status log's '=== <UTC>' lines, or epoch seconds a line): does a "
                         "periodic activity slow the steps (VLLM_PHASE_MARKS_RULE); repeatable")
    ap.add_argument("--phase-bin-s", type=float, default=0.025, metavar="S",
                    help="--phase-marks: phase bin width in seconds (default 0.025)")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.phase_bin_s <= 0:
        ap.error("--phase-bin-s: expected seconds above 0")
    if any("=" not in x for x in a.phase_marks):
        ap.error("--phase-marks NAME=PATH")
    if a.index_ranks is not None and not a.dp_steps:
        ap.error("--index-ranks needs --dp-steps")
    if a.carried_view and not a.dp_steps:
        ap.error("--carried-view needs --dp-steps")
    if bool(a.window) == bool(a.window_from_aiperf):
        ap.error("give --window or --window-from-aiperf")
    if a.release_window <= 0:
        ap.error(f"--release-window {a.release_window}: expected seconds above 0")
    if a.window_from_aiperf:
        start, end = aiperf_window(a.window_from_aiperf)
    else:
        _, start, end = closed_window(ap, "vllm-steps=" + a.window)
    steps, anchors, delayer, holds = [], [], [], []
    for path in a.log:
        with open(path, errors="replace") as fh:
            s, an, d = parse_vllm_steps(fh, holds)
        steps += s
        anchors += an
        delayer += d
    if not steps:
        raise SystemExit(f"{', '.join(a.log)}: no vllm-step line (serve with RECIPE_STEP_RECORD=on)")
    res = vllm_steps(steps, delayer, start, end, a.release_window)
    res["anchors"] = anchors
    if a.window_from_aiperf:
        res["window_from_aiperf"] = a.window_from_aiperf
    text = None
    if a.dp_steps:
        res["dp_steps"] = vllm_dp_steps(steps, start, end, a.fit_max_ms, a.small_tokens, a.short_ms, a.acceptance,
                                        carried=a.carried_view, decode_fit_max_ms=a.decode_fit_max_ms,
                                        index_ranks=a.index_ranks)
        text = render_vllm_steps(res, a.name) + "\n" + render_vllm_dp_steps(res["dp_steps"])
        if a.carried_view:
            text += "\n\n" + render_carried_view(res["dp_steps"]["carried_view"], a.name)
    text = text or render_vllm_steps(res, a.name)
    if holds:  # the cross-DP prefill hold's decisions (VLLM_HOLD_RULE)
        res["prefill_hold"] = vllm_hold_summary(holds, start, end)
        text += "\n" + render_vllm_holds(res["prefill_hold"])
    for item in a.phase_marks:
        nm, path = item.split("=", 1)
        try:
            pm = vllm_phase_marks(steps, read_phase_marks(path), start, end, a.phase_bin_s)
        except ValueError as e:
            ap.error(f"--phase-marks {item}: {e}")
        pm["path"] = path
        res.setdefault("phase_marks", {})[nm] = pm
        text += "\n\n" + render_vllm_phase_marks(nm, pm)
    print(json.dumps(res, indent=1) if a.json else text)
    return 0


THEORETICAL_RE = re.compile(r"theoretical_prefix_cache_hit=([-+]?\d+(?:\.\d+)?)%")


def aiperf_files(aiperf_dir):
    """(profile_export.jsonl, aiperf.log) inside an AIPerf artifact directory of either layout a
    serving/manage_server.py run leaves: RUN/<measure>/result/aiperf_artifacts/ (profile_export.jsonl beside logs/aiperf.log)
    or a kept point's aiperf/ (profile_export.jsonl beside aiperf.log, serving/keep_point.sh). SystemExit when
    either is missing."""
    export = os.path.join(aiperf_dir, "profile_export.jsonl")
    logs = [os.path.join(aiperf_dir, n) for n in ("aiperf.log", os.path.join("logs", "aiperf.log"))]
    found = [x for x in logs if os.path.isfile(x)]
    if not os.path.isfile(export) or not found:
        raise SystemExit(f"--aiperf-dir {aiperf_dir}: need profile_export.jsonl and aiperf.log (or logs/aiperf.log); "
                         f"found {[x for x in [export] + logs if os.path.isfile(x)]}")
    return export, found[0]


def aiperf_theoretical(path):
    """The theoretical prefix-cache hit AIPerf's realtime stats block printed last in aiperf.log: the last
    `theoretical_prefix_cache_hit=X%` (aiperf/records/records_manager.py _render_realtime_block, `{:.1f}%`: a PERCENT with one
    decimal, so the share is known to 0.05 points) as {"percent", "fraction", "lines"}; None when the log has none."""
    last, n = None, 0
    with open(path, errors="replace") as fh:
        for raw in fh:
            for m in THEORETICAL_RE.finditer(ANSI.sub("", raw)):
                last, n = float(m.group(1)), n + 1
    return None if last is None else {"percent": last, "fraction": last / 100.0, "lines": n}


def _share(cached, new):
    return cached / (new + cached) if new + cached else None


def _rate(tokens, seconds, gpus):
    return tokens / seconds / gpus if seconds > 0 and gpus else None


def _headline_theoretical(h, theoretical):
    """prefix-share's headline beside the theoretical share (None without one): the share, its percent and the
    reached share over it."""
    h["theoretical_share"] = theoretical["fraction"] if theoretical else None
    h["theoretical_percent"] = theoretical["percent"] if theoretical else None
    h["ratio"] = h["share"] / theoretical["fraction"] if theoretical and h["share"] is not None and theoretical["fraction"] else None


def prefix_share(events, window, gpus, verify_rows=None, slices=0, requests=(), theoretical=None):
    """The prefix-cache share a window reached, from the Prefill and Mix lines of `events` (parse_lines output)
    timestamped in window = (start, end) epoch seconds as in_windows does, [start, end) (aiperf_window
    gives the AIPerf profiling window); Decode lines are not read.

    headline: new = sum of #new-token (the tokens the rounds computed), cached =
    sum of #cached-token (ahead of a request's first chunk only, batch_log.rs), share = cached / (new + cached),
    computed_tok_s_gpu = new / window seconds / gpus; with `theoretical` (aiperf_theoretical) also theoretical_share
    and ratio = share / theoretical_share. A Mix line's #new-token also holds its decode rows' tokens, so new
    over-counts the prompt tokens by those; that is the definition, not an error.
    prompt_only (with verify_rows, not the headline): the same with each line's new replaced by
    line_prompt_tokens(e, verify_rows) = max(#new-token - verify_rows x (#running-req - #new-seq), 0).
    ranks: the headline sums per attention-DP rank (dp_tokens). slices: the headline in `slices` equal parts of the
    window ([start + i w/K, start + (i+1) w/K), the last one to the window's end). requests (request_lines output):
    the request-level prompt / cached / new tokens of the `ts_request_finished` lines timestamped in the window (new =
    prompt - cached), absent when the log has none."""
    start, end = window
    secs = end - start
    win = [("w", start, end)]
    tokens = dp_tokens(events, win)["w"]
    tot = dp_token_totals(tokens)
    new, cached = tot["new_token"], tot["cached_token"]
    out = {"window": {"start": start, "end": end, "seconds": secs, "start_utc": _utc(start), "end_utc": _utc(end)},
           "gpus": gpus,
           "lines": {"Prefill": tot["prefill_lines"], "Mix": tot["mix_lines"], "per_rank": {
               str(r): {"Prefill": v["prefill_lines"], "Mix": v["mix_lines"]} for r, v in sorted(tokens.items())}},
           "headline": {"new_tokens": new, "cached_tokens": cached, "share": _share(cached, new),
                        "computed_tok_s_gpu": _rate(new, secs, gpus)}}
    _headline_theoretical(out["headline"], theoretical)
    out["ranks"] = {str(r): {"new_tokens": v["new_token"], "cached_tokens": v["cached_token"],
                             "share": _share(v["cached_token"], v["new_token"])} for r, v in sorted(tokens.items())}
    if verify_rows is None:
        out["prompt_only"] = None
    else:
        pt = sum(line_prompt_tokens(e, verify_rows) for _, e in in_windows(events, win, ("Prefill", "Mix")))
        out["prompt_only"] = {"verify_rows": verify_rows, "prompt_tokens": pt, "cached_tokens": cached,
                              "share": _share(cached, pt), "computed_tok_s_gpu": _rate(pt, secs, gpus),
                              "rule": "per Prefill/Mix line #new-token - verify_rows x (#running-req - #new-seq), floored at 0"}
    fin = finished_token_sums([r for r in requests if r.get("prompt_tokens") is not None], win, "finished")["w"]
    out["requests"] = None if not fin["requests_finished"] else {
        "finished": fin["requests_finished"], "prompt_tokens": fin["prompt_tokens"], "cached_tokens": fin["cached_tokens"],
        "new_tokens": fin["new_tokens"], "share": fin["cached_share"]}
    out["slices"] = []
    if slices:
        sw = [(i, start + secs * i / slices, end if i == slices - 1 else start + secs * (i + 1) / slices)
              for i in range(slices)]
        st = dp_tokens(events, [(str(i), a, b) for i, a, b in sw])
        for i, a, b in sw:
            t = dp_token_totals(st[str(i)])
            out["slices"].append({"index": i, "start_utc": _utc(a), "end_utc": _utc(b), "new_tokens": t["new_token"],
                                  "cached_tokens": t["cached_token"], "share": _share(t["cached_token"], t["new_token"]),
                                  "computed_tok_s_gpu": _rate(t["new_token"], b - a, gpus),
                                  "lines": t["prefill_lines"] + t["mix_lines"]})
    return out


VLLM_PREFIX_RULE = (
    "vLLM logs no per-step cached tokens (its stats lines give a rolling hit %), so the share comes from its Prometheus "
    "counters over AIPerf's profiling phase (server_metrics_export.json, engine_logs.read_aiperf_server_metrics and "
    "metric_parts, the reader of e2e_decompose.py --engine vllm): per engine (attention-DP rank) "
    "vllm:prompt_tokens_by_source local_compute is the computed (new) prompt tokens and local_cache_hit + "
    "external_kv_transfer the cached ones; the headline sums them over the engines, share = cached / (new + cached), "
    "computed_tok_s_gpu = new / the export's profiling-phase seconds / gpus. A vLLM step's computed tokens hold no "
    "decode rows, so the headline is prompt tokens only (TokenSpeed's Mix-line new also holds decode rows). Secondary: "
    "vLLM's own vllm:prefix_cache_hits / vllm:prefix_cache_queries (the server's Prometheus hit rate).")


def prefix_share_vllm(parts, gpus, theoretical=None, phase_ns=None):
    """The prefix-cache share a vLLM run reached over AIPerf's profiling phase, from engine_logs.metric_parts(norm,
    "vllm") of its server_metrics_export.json (VLLM_PREFIX_RULE). Same headline fields as prefix_share (new_tokens,
    cached_tokens, share, computed_tok_s_gpu, theoretical_share, theoretical_percent, ratio) and ranks; window is the
    export's phase (phase_ns {"start_ns", "end_ns"}; seconds None without it); lines, prompt_only, requests and
    slices are None or empty (no per-step lines); prometheus_hit: sum of prefix_cache_hits / sum of
    prefix_cache_queries over the engines (None when the export has neither)."""
    ranks = {r: x for r, x in parts["ranks"].items() if r != "all" and x.get("prompt_tokens_by_source") is not None}
    new = cached = hits = queries = 0.0
    have_hits = False
    out_ranks = {}
    for r in sorted(ranks, key=lambda k: (len(k), k)):
        src = ranks[r]["prompt_tokens_by_source"]
        n = src.get("local_compute") or 0.0
        c = (src.get("local_cache_hit") or 0.0) + (src.get("external_kv_transfer") or 0.0)
        new += n
        cached += c
        out_ranks[r] = {"new_tokens": n, "cached_tokens": c, "share": _share(c, n),
                        "prefix_cache_hits": ranks[r].get("prefix_cache_hits"),
                        "prefix_cache_queries": ranks[r].get("prefix_cache_queries")}
        if ranks[r].get("prefix_cache_queries") is not None:
            have_hits = True
            hits += ranks[r].get("prefix_cache_hits") or 0.0
            queries += ranks[r]["prefix_cache_queries"]
    start = end = secs = None
    if phase_ns and phase_ns.get("start_ns") is not None and phase_ns.get("end_ns") is not None:
        start, end = phase_ns["start_ns"] / 1e9, phase_ns["end_ns"] / 1e9
        secs = end - start
    out = {"engine": "vllm", "rule": VLLM_PREFIX_RULE,
           "window": {"start": start, "end": end, "seconds": secs,
                      "start_utc": _utc(start) if start is not None else None,
                      "end_utc": _utc(end) if end is not None else None,
                      "source": "server_metrics_export.json summary.phase_time_ranges (the counters' span)"},
           "gpus": gpus, "engines": len(out_ranks), "lines": None,
           "headline": {"new_tokens": new, "cached_tokens": cached, "share": _share(cached, new),
                        "computed_tok_s_gpu": _rate(new, secs, gpus) if secs else None}}
    _headline_theoretical(out["headline"], theoretical)
    out["ranks"] = out_ranks
    out["prometheus_hit"] = None if not have_hits else {
        "prefix_cache_hits": hits, "prefix_cache_queries": queries, "share": hits / queries if queries else None}
    out["prompt_only"], out["requests"], out["slices"] = None, None, []
    return out


def render_prefix_share_vllm(res):
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.3f} %"
    w, h = res["window"], res["headline"]
    span = ("unknown (the export has no profiling phase range)" if w["seconds"] is None else
            f"{w['start_utc']} .. {w['end_utc']} = {w['seconds']:.3f} s (epoch {w['start']:.6f} .. {w['end']:.6f})")
    rows = [f"window (vLLM Prometheus counters, AIPerf profiling phase) {span}, {res['gpus']} GPUs, "
            f"{res['engines']} engines",
            "HEADLINE (vllm:prompt_tokens_by_source summed over the engines)",
            f"  computed tokens (new) {h['new_tokens']:.0f}, cached tokens {h['cached_tokens']:.0f}",
            f"  share reached cached/(new+cached) {pct(h['share'])}",
            f"  theoretical share {pct(h['theoretical_share'])}  ratio share/theoretical "
            + ("n/a" if h["ratio"] is None else f"{h['ratio']:.4f}"),
            "  computed prompt tok/s/GPU " + ("n/a" if h["computed_tok_s_gpu"] is None else f"{h['computed_tok_s_gpu']:.1f}"),
            "per engine (headline sums): " + "; ".join(
                f"engine{r} new {v['new_tokens']:.0f} cached {v['cached_tokens']:.0f} share {pct(v['share'])}"
                for r, v in res["ranks"].items())]
    ph = res["prometheus_hit"]
    rows.append("SECONDARY, not the headline: vLLM's own vllm:prefix_cache_hits / vllm:prefix_cache_queries: " + (
        f"hits {ph['prefix_cache_hits']:.0f}, queries {ph['prefix_cache_queries']:.0f}, share {pct(ph['share'])}"
        if ph else "absent from the export"))
    return "\n".join(rows)


def render_prefix_share(res):
    def pct(x):
        return "n/a" if x is None else f"{100 * x:.3f} %"
    w, h, ln = res["window"], res["headline"], res["lines"]
    rows = [f"window {w['start_utc']} .. {w['end_utc']} = {w['seconds']:.3f} s (epoch {w['start']:.6f} .. {w['end']:.6f}), "
            f"{res['gpus']} GPUs",
            f"lines in window: Prefill {ln['Prefill']}, Mix {ln['Mix']}; per rank " + ", ".join(
                f"rank{r} Prefill {v['Prefill']} Mix {v['Mix']}" for r, v in ln["per_rank"].items()),
            "HEADLINE (Prefill + Mix lines, #new-token and #cached-token as logged)",
            f"  computed tokens (new) {h['new_tokens']}, cached tokens {h['cached_tokens']}",
            f"  share reached cached/(new+cached) {pct(h['share'])}",
            f"  theoretical share {pct(h['theoretical_share'])}  ratio share/theoretical "
            + ("n/a" if h["ratio"] is None else f"{h['ratio']:.4f}"),
            "  computed prompt tok/s/GPU " + ("n/a" if h["computed_tok_s_gpu"] is None else f"{h['computed_tok_s_gpu']:.1f}"),
            "per rank (headline sums): " + "; ".join(
                f"rank{r} new {v['new_tokens']} cached {v['cached_tokens']} share {pct(v['share'])}"
                for r, v in res["ranks"].items())]
    po = res["prompt_only"]
    rows.append("SECONDARY (a), not the headline: prompt-only share, " + (
        f"verify_rows {po['verify_rows']}: prompt tokens {po['prompt_tokens']}, share {pct(po['share'])}, "
        f"tok/s/GPU {po['computed_tok_s_gpu']:.1f} ({po['rule']})" if po else "not computed (give --verify-rows)"))
    rq = res["requests"]
    rows.append("SECONDARY (b), not the headline: request-level, ts_request_finished lines finishing in the window: " + (
        f"{rq['finished']} requests, prompt {rq['prompt_tokens']}, cached {rq['cached_tokens']}, new {rq['new_tokens']}, "
        f"share {pct(rq['share'])}" if rq else "absent (the log has no event=ts_request_finished line with prompt_tokens there)"))
    for s in res["slices"]:
        rows.append(f"slice {s['index']} {s['start_utc']} .. {s['end_utc']}: lines {s['lines']} new {s['new_tokens']} "
                    f"cached {s['cached_tokens']} share {pct(s['share'])}")
    return "\n".join(rows)


def prefix_share_vllm_main(a):
    import json
    import engine_logs
    logs = [os.path.join(a.aiperf_dir, n) for n in ("aiperf.log", os.path.join("logs", "aiperf.log"))]
    found = [x for x in logs if os.path.isfile(x)]
    if not found:
        raise SystemExit(f"--aiperf-dir {a.aiperf_dir}: need aiperf.log (or logs/aiperf.log) for the theoretical share")
    aiperf_log = found[0]
    export = a.server_metrics or os.path.join(a.aiperf_dir, "server_metrics_export.json")
    if not os.path.isfile(export):
        raise SystemExit(f"--engine vllm: no AIPerf server metrics export {export} (give --server-metrics)")
    theoretical = aiperf_theoretical(aiperf_log)
    norm = engine_logs.read_aiperf_server_metrics(export, a.metrics_endpoint)
    res = prefix_share_vllm(engine_logs.metric_parts(norm, "vllm"), a.gpus, theoretical, norm.get("phase_ns"))
    res["aiperf"] = {"server_metrics": export, "endpoint": norm.get("endpoint"), "aiperf_log": aiperf_log,
                     "theoretical_lines": theoretical["lines"] if theoretical else 0}
    notes = []
    if not res["engines"]:
        notes.append(f"{export}: no vllm:prompt_tokens_by_source series at endpoint {norm.get('endpoint')}")
    if res["window"]["seconds"] is None:
        notes.append(f"{export}: no profiling phase range: no computed tok/s/GPU")
    if theoretical is None:
        notes.append(f"{aiperf_log} has no theoretical_prefix_cache_hit= line: no theoretical share or ratio")
    res["notes"] = notes
    for n in notes:
        print("WARNING: " + n, file=sys.stderr)
    print(json.dumps(res, indent=1) if a.json else render_prefix_share_vllm(res))
    return 0


# A server logs its last batch line of a window a little before AIPerf's last request ends (r2-latest-a: 0.2 s, r2-fix2-a:
# 1.7 s): within this slack the logs still span the window; a wrong log, slice or time zone misses it by far more.
SPAN_SLACK_S = 30.0


def logs_span_window(ts_all, window, slack=SPAN_SLACK_S):
    """Whether batch lines at epoch times ``ts_all`` span ``window`` (start, end) to within ``slack`` seconds at each end."""
    return bool(ts_all) and min(ts_all) <= window[0] + slack and max(ts_all) >= window[1] - slack


def prefix_share_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py prefix-share", description=prefix_share.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="*", help="TokenSpeed (or SGLang) server log(s) of the run, in order; none with "
                    "--engine vllm")
    ap.add_argument("--aiperf-dir", required=True, metavar="DIR",
                    help="AIPerf artifacts: profile_export.jsonl (the window, e2e_decompose.aiperf_window) and aiperf.log "
                         "or logs/aiperf.log (the theoretical share)")
    ap.add_argument("--gpus", type=int, required=True, help="GPUs the server used (tok/s/GPU divisor)")
    ap.add_argument("--verify-rows", type=int, help="tokens a decode row feeds a round (6 for DSpark with 5 drafts): "
                    "adds the prompt-only share (secondary)")
    ap.add_argument("--slices", type=int, default=0, metavar="K", help="also the headline share in K equal parts of the window")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of the text")
    ap.add_argument("--server-metrics", metavar="EXPORT",
                    help="--engine vllm: AIPerf's server_metrics_export.json (default DIR/server_metrics_export.json)")
    ap.add_argument("--metrics-endpoint", help="--engine vllm: the scraped endpoint to keep (a substring; default the "
                    "one with the most series, engine_logs.read_aiperf_server_metrics)")
    add_engine_args(ap, vllm=True)
    a = ap.parse_args(argv)
    if a.gpus < 1 or a.slices < 0 or (a.verify_rows is not None and a.verify_rows < 0):
        ap.error("--gpus needs a positive count, --slices and --verify-rows non-negative numbers")
    if a.engine == "vllm":
        if a.log or a.verify_rows is not None or a.slices or a.log_year is not None:
            ap.error("--engine vllm reads the Prometheus counters of --server-metrics (default "
                     "DIR/server_metrics_export.json): no LOG, --verify-rows, --slices or --log-year (no per-step lines)")
        return prefix_share_vllm_main(a)
    if a.server_metrics or a.metrics_endpoint or a.log_year is not None:
        ap.error("--server-metrics, --metrics-endpoint and --log-year are read with --engine vllm only")
    if not a.log:
        ap.error("the following arguments are required: log")
    apply_record_time_zone(a, a.log)
    export, aiperf_log = aiperf_files(a.aiperf_dir)
    from e2e_decompose import aiperf_window  # not at the top: e2e_decompose imports this module
    window = aiperf_window(export)
    theoretical = aiperf_theoretical(aiperf_log)
    events, requests = [], []
    for log in a.log:
        with open(log, errors="replace") as fh:
            lines = fh.readlines()
        events += parse_lines(lines, a.engine, a.log_utc_offset, a.decode_log_interval)
        requests += request_lines(lines) if a.engine == "tokenspeed" else []
    res = prefix_share(events, window, a.gpus, a.verify_rows, a.slices, requests, theoretical)
    res["aiperf"] = {"profile_export": os.path.basename(export), "aiperf_log": aiperf_log,
                     "theoretical_lines": theoretical["lines"] if theoretical else 0}
    ts_all = [e["ts"] for e in events if e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"] is not None]
    res["logs"] = {"files": a.log, "first_batch_line_utc": _utc(min(ts_all)) if ts_all else None,
                   "last_batch_line_utc": _utc(max(ts_all)) if ts_all else None}
    notes = []
    if not logs_span_window(ts_all, window):
        notes.append("the logs' batch lines do not span the whole window (wrong log, slice or time zone: --run-record / TZ)")
    if not res["lines"]["Prefill"] + res["lines"]["Mix"]:
        notes.append("no Prefill or Mix line in the window")
    if theoretical is None:
        notes.append(f"{aiperf_log} has no theoretical_prefix_cache_hit= line: no theoretical share or ratio")
    res["notes"] = notes
    for n in notes:
        print("WARNING: " + n, file=sys.stderr)
    print(json.dumps(res, indent=1) if a.json else render_prefix_share(res))
    return 0


# prefix-misses: where an AIPerf profiling window's recomputed prompt tokens are, request by request.
# The server's ts_request_finished line holds the request's prompt and cached tokens (rid = x_request_id + "-" + suffix,
# the join key serving/otlp_sink.py uses); AIPerf's profile_export.jsonl holds its session (x_correlation_id, a subagent
# carries its own), turn_index, agent_depth and times. A request's first Prefill/Mix line carries `#cached-token` =
# cached_tokens - LINE_CACHED_BLOCK and no request id.
MISS_LOW_HIT = 0.05      # a later turn with a hit below this fraction of its prompt is "near_zero"
MISS_FULL = 0.99         # KV pool "full": resident (active + cached) pages / pool at or above this
# A TokenSpeed DeepSeek V4.1 build's constant: no log line states it, so it is not read from the log (miss_ranks's `block`).
LINE_CACHED_BLOCK = 128
MISS_CLASSES = ("first", "near_zero", "partial_tail_lost", "partial_complete")
MISS_TURN_BUCKETS = ((0, 0, "0"), (1, 4, "1-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 39, "20-39"), (40, None, "40+"))
CACHE_PROFILE_RE = re.compile(r"Cache profile: parent_bytes=(\d+), P=(\d+), parents=(\d+), token_capacity=(\d+)")  # also serving/gpu_admission.py
POOL_GAUGES = ("kv_cache_resident_usage_perc", "num_resident_kv_tokens", "num_used_tokens", "num_requests_resident")
POOL_COUNTERS = ("cache_releases", "cache_hit_tokens", "prefix_prompt_tokens")


def aiperf_request_records(export, chunks=False, work=False, gap_summary=False):
    """The one reader of an AIPerf profile_export.jsonl's records (aiperf_window takes its window from it), all
    phases, as {"x_request_id", "cid" (x_correlation_id, a session; subagents carry their own), "conversation_id",
    "turn_index", "agent_depth", "phase" (benchmark_phase, profiling when absent), "error" (the record has one),
    "start" / "end" (epoch seconds, None when absent), "ttft_s" (time_to_first_token, None when absent), "isl"
    (input_sequence_length), "cache_read" (usage_prompt_cache_read_tokens)}, in file order; with `chunks` also "osl"
    (output_sequence_length, 0 when absent), "itl_ms" (inter_token_latency, None when absent: OSL < 2) and "icl_ms"
    (inter_chunk_latency, [] when absent), for aiperf_chunk_records. With work, read osl and cancelled.
    gap_summary retains the content gap count, summed ms and inter-token latency."""
    return list(_iter_aiperf_request_records(export, chunks, work, gap_summary=gap_summary))


def _iter_aiperf_request_records(export, chunks=False, work=False, timestamps=False, gap_summary=False, attempts=False):
    import json
    with open(export) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            md, mt = rec.get("metadata") or {}, rec.get("metrics") or {}
            val = lambda k: (mt.get(k) or {}).get("value")  # noqa: E731
            ttft = val("time_to_first_token")
            row = {"x_request_id": md.get("x_request_id"), "cid": md.get("x_correlation_id"),
                   "conversation_id": md.get("conversation_id"), "turn_index": md.get("turn_index"),
                   "agent_depth": md.get("agent_depth", 0) or 0, "phase": md.get("benchmark_phase", "profiling"),
                   "error": bool(rec.get("error")),
                   "start": md["request_start_ns"] / 1e9 if md.get("request_start_ns") else None,
                   "end": md["request_end_ns"] / 1e9 if md.get("request_end_ns") else None,
                   "ttft_s": None if ttft is None else ttft / 1e3, "isl": val("input_sequence_length"),
                   "cache_read": val("usage_prompt_cache_read_tokens")}
            if work:
                row.update(osl=val("output_sequence_length"), cancelled=bool(md.get("was_cancelled")))
            if gap_summary:
                gaps = val("inter_chunk_latency") or []
                row.update(gaps=len(gaps), gap_sum=sum(gaps), itl_ms=val("inter_token_latency"))
            if chunks:
                row.update({"osl": val("output_sequence_length") or 0, "itl_ms": val("inter_token_latency"),
                            "icl_ms": val("inter_chunk_latency") or []})
            if attempts:
                row.update(phase_index=md.get("phase_index"), credit=md.get("session_num"))
            if timestamps:
                row.update(start_ns=md.get("request_start_ns"), end_ns=md.get("request_end_ns"))
            yield row


def aiperf_window(path, phase="profiling"):
    """(t0, t1) epoch seconds of an AIPerf profile_export.jsonl phase: first request_start_ns to last request_end_ns
    (e2e_decompose.py --window-from-aiperf, step-makeup --window-from-aiperf).

    Records are counted as InferenceX's agentic aggregate counts them (infx/results/agentic/artifacts.py
    load_records_with_accounting, request_metrics.py compute_throughput_stats): a record without
    metadata.benchmark_phase is profiling, a record with an error is dropped, so the window is the one its
    throughput is divided by."""
    kept = [r for r in aiperf_request_records(path) if r["phase"] == phase and not r["error"] and r["start"] and r["end"]]
    if not kept:
        raise SystemExit(f"{path}: no {phase} records with request_start_ns/request_end_ns")
    return min(r["start"] for r in kept), max(r["end"] for r in kept)


def miss_requests(records, requests, page, low_hit=MISS_LOW_HIT):
    """Join AIPerf `records` (aiperf_request_records) to the server's request_lines `requests` on x_request_id = rid[:36] and
    classify each. Returns (rows, notes): one row per joined record that has prompt and cached tokens, in session order
    (per x_correlation_id by start time, all phases: a session's warm-up turns precede its profiling turns, whose cache they
    filled), each {record fields, "rid", "accepted" / "finished" (server epoch s), "prompt", "cached", "new" (prompt - cached,
    the recomputed tokens), "hit" (cached / prompt), "first" (no earlier row of the session), "prev_prompt",
    "reprefill" (a later turn's max(0, min(prev_prompt, prompt) - cached): tokens the session's previous turn already
    computed that this turn recomputed; an upper bound when the context was rewritten), "delta" (new - reprefill),
    "class", "counted" (profiling phase, no error: the requests the tables sum)}. Classes: first (the session's first
    request: what AIPerf's theoretical share counts as misses), near_zero (a later turn with hit < low_hit),
    partial_tail_lost (a later turn, hit >= low_hit, reprefill > page), partial_complete (a later turn, hit >= low_hit,
    reprefill <= page: what it recomputes is new content). `page` is the prefix-cache page in tokens, the `P=` of the log's
    `Cache profile:` lines (prefix-misses reads it from them, or --page)."""
    acc, fin, notes = {}, {}, []
    for r in requests:
        key = r["rid"][:36]
        if r["kind"] == "accepted":
            acc[key] = r["ts"]
        elif r.get("prompt_tokens") is not None and r.get("cached_tokens") is not None:
            if key in fin:
                notes.append(f"x_request_id {key} has more than one finished line (the last is used)")
            fin[key] = r
    rows, unjoined = [], 0
    for rec in records:
        f = fin.get(str(rec["x_request_id"])[:36])
        if f is None or not f["prompt_tokens"] or rec["start"] is None:
            unjoined += 1
            continue
        row = dict(rec, rid=f["rid"], accepted=acc.get(f["rid"][:36]), finished=f["ts"], prompt=f["prompt_tokens"],
                   cached=f["cached_tokens"], finish_reason=f.get("finish_reason"))
        row["new"], row["hit"] = row["prompt"] - row["cached"], row["cached"] / row["prompt"]
        row["counted"] = rec["phase"] == "profiling" and not rec["error"]
        rows.append(row)
    if unjoined:
        notes.append(f"{unjoined} AIPerf records have no server ts_request_finished line with prompt and cached tokens "
                     "(not classified)")
    order = collections.defaultdict(list)
    for i, row in enumerate(rows):
        order[row["cid"] if row["cid"] is not None else ("record", i)].append(row)
    for sess in order.values():
        sess.sort(key=lambda r: r["start"])
        prev = None
        for row in sess:
            row["first"], row["prev_prompt"], row["prev"] = prev is None, None if prev is None else prev["prompt"], prev
            if prev is None:
                row["reprefill"], row["class"] = 0, "first"
            else:
                row["reprefill"] = max(0, min(prev["prompt"], row["prompt"]) - row["cached"])
                row["class"] = ("near_zero" if row["hit"] < low_hit else
                                "partial_tail_lost" if row["reprefill"] > page else "partial_complete")
            row["delta"] = row["new"] - row["reprefill"]
            prev = row
    rows.sort(key=lambda r: r["start"])
    return rows, notes


def _miss_row():
    return dict.fromkeys(("requests", "prompt_tokens", "cached_tokens", "recomputed_tokens", "reprefill_tokens",
                          "delta_tokens"), 0)


def _miss_add(a, row):
    a["requests"] += 1
    a["prompt_tokens"] += row["prompt"]
    a["cached_tokens"] += row["cached"]
    a["recomputed_tokens"] += row["new"]
    a["reprefill_tokens"] += row["reprefill"]
    a["delta_tokens"] += row["delta"]


def _miss_finish(a, total_new):
    a["hit"] = a["cached_tokens"] / a["prompt_tokens"] if a["prompt_tokens"] else None
    a["hit_if_no_reprefill"] = (a["cached_tokens"] + a["reprefill_tokens"]) / a["prompt_tokens"] if a["prompt_tokens"] else None
    a["share_of_recomputed"] = a["recomputed_tokens"] / total_new if total_new else None
    return a


def miss_hit_edges(low_hit=MISS_LOW_HIT):
    """Ascending hit-fraction edges of the later-turn hit buckets: low_hit (the near_zero threshold), then .5 and .95 where
    they lie above it."""
    return [low_hit] + [e for e in (.5, .95) if e > low_hit]


def miss_hit_bucket_names(low_hit=MISS_LOW_HIT):
    """Names of the hit buckets of miss_hit_edges, e.g. "<5%", "5-50%", "50-95%", ">=95%" for the default low_hit."""
    pc = [f"{100 * e:g}%" for e in miss_hit_edges(low_hit)]
    return [f"<{pc[0]}"] + [f"{a[:-1]}-{b}" for a, b in zip(pc, pc[1:])] + [f">={pc[-1]}"]


def miss_tables(rows, low_hit=MISS_LOW_HIT):
    """The counted rows' tokens: "total", "classes" (MISS_CLASSES, plus "later_turns" = every class but first), "by_agent_depth"
    and "by_turn_bucket" (turn_index in MISS_TURN_BUCKETS; None when AIPerf gave none) each {key: {class: row}} with
    row = requests, prompt / cached / recomputed tokens, hit, reprefill_tokens (later turns: recomputed tokens the session's
    previous turn had already computed), delta_tokens (the rest) and share_of_recomputed (of the window's recomputed
    tokens), and "hit_buckets" (later turns by hit, miss_hit_bucket_names: <5%, 5-50%, 50-95%, >=95% for the default low_hit, whose
    value is the first edge, so the "<" bucket holds the near_zero turns)."""
    counted = [r for r in rows if r["counted"]]
    total = _miss_row()
    for r in counted:
        _miss_add(total, r)
    tn = total["recomputed_tokens"]
    _miss_finish(total, tn)

    def table(keyfn):
        t = collections.defaultdict(lambda: {c: _miss_row() for c in MISS_CLASSES + ("later_turns", "all")})
        for r in counted:
            k = keyfn(r)
            _miss_add(t[k][r["class"]], r)
            if not r["first"]:
                _miss_add(t[k]["later_turns"], r)
            _miss_add(t[k]["all"], r)
        return {str(k): {c: _miss_finish(v, tn) for c, v in cl.items()} for k, cl in sorted(t.items(), key=lambda kv: str(kv[0]))}

    def bucket(r):
        ti = r["turn_index"]
        if ti is None:
            return "none"
        for lo, hi, name in MISS_TURN_BUCKETS:
            if ti >= lo and (hi is None or ti <= hi):
                return name
        return "none"

    classes = table(lambda r: "all")["all"]
    by_depth = table(lambda r: r["agent_depth"])
    by_turn = table(bucket)
    order = [name for _, _, name in MISS_TURN_BUCKETS] + ["none"]
    by_turn = {k: by_turn[k] for k in order if k in by_turn}
    names, edges = miss_hit_bucket_names(low_hit), miss_hit_edges(low_hit)
    hb = {n: _miss_row() for n in names}
    for r in counted:
        if not r["first"]:
            _miss_add(hb[names[sum(1 for e in edges if r["hit"] >= e)]], r)
    return {"total": total, "classes": classes, "by_agent_depth": by_depth, "by_turn_bucket": by_turn,
            "hit_buckets": {k: _miss_finish(v, tn) for k, v in hb.items()}}


def miss_ranks(rows, events, block=LINE_CACHED_BLOCK, slack_s=0.05):
    """The attention-DP rank of a request, joined from the batch lines: no log line names a request's rank, but a request's
    FIRST Prefill/Mix line carries #cached-token = cached_tokens - block (block = LINE_CACHED_BLOCK = 128, a TokenSpeed
    DeepSeek V4.1 build's constant that no log line states) and its #dp-rank. A request with cached_tokens > 0 has that line,
    when it is the only cached request of its round, among the lines with that #cached-token between its server accepted time
    and its first token (AIPerf request start + time_to_first_token, else its finished time); when all such lines are on one
    rank the request's rank is that rank. A request with no cached tokens has no such key (cold). status per request: "cold",
    "none" (no line with the key: it was batched with other cached requests, whose #cached-token adds up), "ambiguous"
    (candidate lines on both ranks),
    "resolved_exclusive" (one rank, and no other request's window holds a line with that key) or "resolved_shared" (one rank,
    but another request with the same key is in flight at the same time, so the line could be its own: it can be wrong when
    this request's own line was a multi-request one). Sets row["rank"] (None unless resolved), row["rank_status"].
    Returns the summary: statuses, and per class of the later turn the consecutive-turn rank changes over the pairs whose two
    turns are both resolved_exclusive (and over both resolved kinds): pairs, changed. "validation": the same pairs for later
    turns that hit >= 95 % of the previous prompt, whose prefix can only be on the previous turn's rank (shared system prompts
    aside): changes there are the join's false changes."""
    by_c = collections.defaultdict(list)
    for e in events:
        if e["kind"] in ("Prefill", "Mix") and e["ts"] is not None and e.get("cached_token"):
            by_c[e["cached_token"]].append(e)
    cands = {}
    for i, r in enumerate(rows):
        r["rank"], r["rank_status"] = None, "cold"
        if r["cached"] <= 0:
            continue
        lo = (r["accepted"] if r["accepted"] is not None else r["start"]) - slack_s
        hi = (r["start"] + r["ttft_s"] if r["ttft_s"] is not None else r["finished"]) + slack_s
        c = [e for e in by_c.get(r["cached"] - block, ()) if lo <= e["ts"] <= hi]
        cands[i] = c
        ranks = {e["dp_rank"] for e in c}
        r["rank_status"] = "none" if not c else "ambiguous" if len(ranks) > 1 else "resolved"
        if len(ranks) == 1:
            r["rank"] = next(iter(ranks))
    # competitors: other requests whose window holds a line this request's candidates include
    users = collections.Counter()
    for i, c in cands.items():
        for e in c:
            users[id(e)] += 1
    for i, c in cands.items():
        r = rows[i]
        if r["rank_status"] == "resolved":
            r["rank_status"] = "resolved_exclusive" if all(users[id(e)] == 1 for e in c) else "resolved_shared"
    status = collections.Counter(r["rank_status"] for r in rows if r["counted"])
    out = {"rule": f"first Prefill/Mix line with #cached-token = cached_tokens - {block} in [accepted - {slack_s} s, "
                   f"first token + {slack_s} s]", "requests": sum(status.values()), "status": dict(status)}

    def pairs(ok, sel=lambda cur, prev: True):
        n = ch = 0
        sessions = set()
        for r in rows:
            p = r.get("prev")
            if not r["counted"] or p is None or not ok(r) or not ok(p) or not sel(r, p):
                continue
            n += 1
            if r["rank"] != p["rank"]:
                ch += 1
                sessions.add(r["cid"])
        return {"pairs": n, "changed": ch, "changed_fraction": ch / n if n else None, "sessions_with_change": len(sessions)}

    excl = lambda r: r["rank_status"] == "resolved_exclusive"  # noqa: E731
    both = lambda r: r["rank_status"] in ("resolved_exclusive", "resolved_shared")  # noqa: E731
    out["later_turns"] = sum(1 for r in rows if r["counted"] and not r["first"])
    out["pairs_exclusive"] = {"all": pairs(excl)}
    out["pairs_resolved"] = {"all": pairs(both)}
    for cl in MISS_CLASSES[1:]:
        out["pairs_exclusive"][cl] = pairs(excl, lambda cur, p, cl=cl: cur["class"] == cl)
        out["pairs_resolved"][cl] = pairs(both, lambda cur, p, cl=cl: cur["class"] == cl)
    out["validation"] = {
        "rule": "later turns that hit everything the previous turn held (partial_complete: cached within one page of "
                "min(previous prompt, prompt)): their prefix is on the previous turn's rank, so a change there is a wrong join",
        "exclusive": out["pairs_exclusive"]["partial_complete"], "resolved": out["pairs_resolved"]["partial_complete"]}
    out["pairs_exclusive_by_agent_depth"] = {
        str(d): pairs(excl, lambda cur, p, d=d: cur["agent_depth"] == d) for d in sorted({r["agent_depth"] for r in rows})}
    later = collections.Counter(r["class"] for r in rows if r["counted"] and not r["first"])
    moved = later["near_zero"] + later["partial_tail_lost"]
    out["inferred_rank_change"] = {
        "later_turns": out["later_turns"], "near_zero": later["near_zero"], "partial_tail_lost": later["partial_tail_lost"],
        "partial_complete": later["partial_complete"],
        "moved_fraction": moved / out["later_turns"] if out["later_turns"] else None,
        "rule": "inference from the classes, calibrated by the joined pairs above: a later turn that lost its previous turn's "
                "tail or all of its prefix is one whose rank changed (near_zero + partial_tail_lost) over the later turns"}
    return out


def aiperf_server_metrics(path):
    """The pool gauges and counters of AIPerf's server_metrics_export.json (the server's /metrics, one fetch per ~0.33 s,
    1 s time slices). Not engine_logs.read_aiperf_server_metrics, which keeps one endpoint's profiling-phase totals and drops the
    time slices and the warm-up phase this reads (and engine_logs imports this module):
    {"phases": {"warmup" | "profiling": {gauge: {rank: [(start_ns, avg, max), ...]}}},
    "totals": {counter: {rank: {"tier/group/unit": total}}} (profiling phase), "ranges": {phase: (start_ns, end_ns)},
    "releases": {rank: {"tier/group": [(start_ns, parents released in that second), ...]}} (cache_releases, unit parents, warm-up
    then profiling)}."""
    import json
    with open(path) as fh:
        d = json.load(fh)
    prefix = "tokenspeed:"
    out = {"phases": {}, "totals": {}, "ranges": {}, "releases": {}}
    for phase, key in (("profiling", "metrics"), ("warmup", "warmup_metrics")):
        m = d.get(key) or {}
        for s in (m.get(prefix + "cache_releases") or {}).get("series", []):
            lab = s["labels"]
            if lab.get("unit") == "parents":
                out["releases"].setdefault(int(lab.get("dp_rank", 0)), {}).setdefault(
                    "/".join(f"{k}={lab[k]}" for k in ("tier", "group") if k in lab), []).extend(
                    (x["start_ns"], x.get("total") or 0) for x in s.get("timeslices", []))
        out["phases"][phase] = {}
        for g in POOL_GAUGES:
            ser = (m.get(prefix + g) or {}).get("series", [])
            out["phases"][phase][g] = {}
            for s in ser:
                rank = int(s["labels"].get("dp_rank", 0))
                out["phases"][phase][g][rank] = [(t["start_ns"], t.get("avg"), t.get("max")) for t in s.get("timeslices", [])]
    for c in POOL_COUNTERS:
        out["totals"][c] = {}
        for s in (d.get("metrics", {}).get(prefix + c) or {}).get("series", []):
            lab = s["labels"]
            sub = "/".join(f"{k}={lab[k]}" for k in ("tier", "group", "unit") if k in lab)
            out["totals"][c].setdefault(int(lab.get("dp_rank", 0)), {})[sub] = s["stats"].get("total")
    out["ranges"] = {k: (v["start_ns"], v["end_ns"]) for k, v in (d.get("summary", {}).get("phase_time_ranges") or {}).items()}
    return out


def cache_profiles(lines):
    """The server's `Cache profile:` lines (one per rank) as {"parent_bytes", "page_tokens" (P: the prefix-cache page, in tokens),
    "pool_pages" (parents), "token_capacity"}."""
    return [{"parent_bytes": int(m.group(1)), "page_tokens": int(m.group(2)), "pool_pages": int(m.group(3)),
             "token_capacity": int(m.group(4))} for m in map(CACHE_PROFILE_RE.search, lines) if m]


def decode_pool_samples(events):
    """Per rank the Decode lines' (ts, active, cached, total) pages, from `#pages(active/cached/total)` (a Decode line
    is logged per decode-log-interval rounds of a decode-only stretch, so a log with mixed rounds holds few)."""
    out = collections.defaultdict(list)
    for e in events:
        if e["kind"] == "Decode" and e["ts"] is not None and e.get("dp_rank") is not None:
            pages = decode_pages(e)
            if pages:
                out[e["dp_rank"]].append((e["ts"], *pages))
    return out


def miss_pool(rows, events, logs_lines, window, metrics, slices, full=MISS_FULL):
    """The KV pool against the misses. cache_profile: the server's `Cache profile:` lines (one per rank: pool parents,
    P = the prefix-cache granularity in tokens, token_capacity in tokens). decode_pages: per rank the Decode lines' pages. metrics (the AIPerf
    server_metrics_export.json, when present): per rank the resident (active + reclaimable cached) fraction of the pool
    over warm-up + profiling (mean, p50, max of the 1 s slices' averages, the seconds whose slice max reached `full`, the
    first such second as UTC and as an offset from the window start, which is negative in the warm-up), the active
    tokens' mean and max, the counters' totals (cache_releases by tier/group/unit: pages and slots the pool released,
    request teardown included; there is no eviction counter) and per group the parents released (parent_releases:
    in the window, and the first second one was, as an offset from the window start; a group whose parents are only
    released when the prefix cache gives them up shows when eviction began). slices: the window in `slices` equal parts: per part the
    counted requests' class tokens, hit, the ranks' resident mean/max and the fraction of seconds a rank was full.
    by_pool_state: the counted requests split by whether any rank's 1 s slice holding the request's start second was full."""
    start, end = window
    out = {"full_threshold": full, "cache_profile": [], "decode_pages": {}, "metrics": None, "slices": [], "by_pool_state": None}
    out["cache_profile"] = cache_profiles(logs_lines)
    samples = decode_pool_samples(events)
    for rank, smp in sorted(samples.items()):
        w = [s for s in smp if start <= s[0] < end]
        ratio = lambda s: (s[1] + s[2]) / s[3]  # noqa: E731
        first = next((s[0] for s in smp if ratio(s) >= full), None)
        out["decode_pages"][str(rank)] = {
            "lines_total": len(smp), "lines_in_window": len(w), "pool_pages": smp[-1][3],
            "resident_max": max((ratio(s) for s in smp), default=None),
            "resident_max_in_window": max((ratio(s) for s in w), default=None),
            "active_max": max((s[1] / s[3] for s in smp), default=None),
            "first_full_utc": None if first is None else _utc(first),
            "first_full_offset_s": None if first is None else first - start}
    secs = end - start
    per_rank_bins = {}
    if metrics:
        res = {}
        for ph in ("warmup", "profiling"):
            for rank, series in metrics["phases"][ph].get("kv_cache_resident_usage_perc", {}).items():
                res.setdefault(rank, []).extend(series)
        act, rtok = {}, {}
        for ph in ("warmup", "profiling"):
            for rank, series in metrics["phases"][ph].get("num_used_tokens", {}).items():
                act.setdefault(rank, []).extend(series)
            for rank, series in metrics["phases"][ph].get("num_resident_kv_tokens", {}).items():
                rtok.setdefault(rank, []).extend(series)
        per_rank_bins = {rank: sorted(s) for rank, s in res.items()}
        mm = {}
        for rank, s in sorted(per_rank_bins.items()):
            prof = [x for x in s if start * 1e9 <= x[0] < end * 1e9]
            full_bins = [x for x in s if x[2] is not None and x[2] >= full]
            first = full_bins[0][0] / 1e9 if full_bins else None
            avgs = [x[1] for x in prof if x[1] is not None]
            mm[str(rank)] = {
                "resident_mean": statistics.fmean(avgs) if avgs else None, "resident_p50": statistics.median(avgs) if avgs else None,
                "resident_max": max((x[2] for x in prof if x[2] is not None), default=None),
                "seconds_full": sum(1 for x in prof if x[2] is not None and x[2] >= full), "seconds_profiled": len(prof),
                "first_full_utc": None if first is None else _utc(first),
                "first_full_offset_s": None if first is None else first - start,
                "active_tokens_mean": statistics.fmean([x[1] for x in act.get(rank, []) if x[1] is not None and start * 1e9 <= x[0] < end * 1e9] or [0]),
                "active_tokens_max": max((x[2] for x in act.get(rank, []) if x[2] is not None), default=None)}
            rt = [x[1] for x in rtok.get(rank, []) if x[1] is not None and start * 1e9 <= x[0] < end * 1e9]
            mm[str(rank)]["resident_tokens_mean"] = statistics.fmean(rt) if rt else None
            mm[str(rank)]["cached_only_tokens_mean"] = (mm[str(rank)]["resident_tokens_mean"] - mm[str(rank)]["active_tokens_mean"]
                                                        if rt else None)
        for rank, groups in sorted(metrics.get("releases", {}).items()):
            rel = {}
            for g, series in sorted(groups.items()):
                series = sorted(series)
                first = next((x[0] for x in series if x[1] > 0), None)
                rel[g] = {"parents_in_window": sum(x[1] for x in series if start * 1e9 <= x[0] < end * 1e9),
                          "first_release_offset_s": None if first is None else first / 1e9 - start}
            mm.setdefault(str(rank), {})["parent_releases"] = rel
        out["metrics"] = {"ranks": mm, "totals": metrics["totals"]}
    import bisect
    starts = {rank: [x[0] for x in s] for rank, s in per_rank_bins.items()}

    def full_at(t):
        """True / False when a 1 s slice holds t on at least one rank (full if any is), None without."""
        seen, hit = False, False
        for rank, s in per_rank_bins.items():
            i = bisect.bisect_right(starts[rank], t * 1e9) - 1
            if i >= 0 and t * 1e9 < s[i][0] + 1.5e9:
                seen = True
                hit = hit or (s[i][2] is not None and s[i][2] >= full)
        return hit if seen else None

    counted = [r for r in rows if r["counted"]]
    for r in counted:
        r["pool_full"] = full_at(r["start"]) if per_rank_bins else None
    if per_rank_bins:
        st = {}
        for r in counted:
            key = "unknown" if r["pool_full"] is None else "full" if r["pool_full"] else "not_full"
            t = st.setdefault(key, {c: _miss_row() for c in MISS_CLASSES + ("later_turns",)})
            _miss_add(t[r["class"]], r)
            if not r["first"]:
                _miss_add(t["later_turns"], r)
        tn = sum(r["new"] for r in counted)
        out["by_pool_state"] = {k: {c: _miss_finish(v, tn) for c, v in t.items()} for k, t in st.items()}
    for i in range(slices):
        a, b = start + secs * i / slices, end if i == slices - 1 else start + secs * (i + 1) / slices
        part = [r for r in counted if a <= r["start"] < b]
        row = {"index": i, "start_utc": _utc(a), "end_utc": _utc(b), "requests": len(part),
               "prompt_tokens": sum(r["prompt"] for r in part), "cached_tokens": sum(r["cached"] for r in part)}
        row["recomputed_tokens"] = row["prompt_tokens"] - row["cached_tokens"]
        row["hit"] = row["cached_tokens"] / row["prompt_tokens"] if row["prompt_tokens"] else None
        for c in MISS_CLASSES:
            row[c + "_tokens"] = sum(r["new"] for r in part if r["class"] == c)
        row["reprefill_tokens"] = sum(r["reprefill"] for r in part)
        row["ranks"] = {}
        for rank, s in sorted(per_rank_bins.items()):
            w = [x for x in s if a * 1e9 <= x[0] < b * 1e9]
            avgs = [x[1] for x in w if x[1] is not None]
            row["ranks"][str(rank)] = {"resident_mean": statistics.fmean(avgs) if avgs else None,
                                       "resident_max": max((x[2] for x in w if x[2] is not None), default=None),
                                       "full_fraction": sum(1 for x in w if x[2] is not None and x[2] >= full) / len(w) if w else None}
        if metrics:
            row["parent_releases"] = {str(rank): {g: sum(x[1] for x in series if a * 1e9 <= x[0] < b * 1e9)
                                                  for g, series in sorted(groups.items())}
                                      for rank, groups in sorted(metrics.get("releases", {}).items())}
        for rank, smp in sorted(samples.items()):
            w = [(s[1] + s[2]) / s[3] for s in smp if a <= s[0] < b]
            row.setdefault("decode_pages", {})[str(rank)] = {"lines": len(w), "resident_max": max(w, default=None)}
        out["slices"].append(row)
    return out


def prefix_misses(rows, events, window, metrics=None, logs_lines=(), slices=6, low_hit=MISS_LOW_HIT):
    """Where the recomputed prompt tokens of an AIPerf profiling window are (the miss_requests rows, counted = profiling
    phase, no error): the tables of miss_tables, the rank join and consecutive-turn rank changes of miss_ranks, and the KV
    pool against the misses (miss_pool); "agreement" counts the requests whose AIPerf usage_prompt_cache_read_tokens or
    input_sequence_length differ from the server's cached and prompt tokens."""
    res = {"window": {"start": window[0], "end": window[1], "seconds": window[1] - window[0], "start_utc": _utc(window[0]),
                      "end_utc": _utc(window[1])}, "low_hit": low_hit}
    res["tables"] = miss_tables(rows, low_hit)
    cr = [r for r in rows if r["counted"] and r["cache_read"] is not None]
    res["agreement"] = {"counted": sum(1 for r in rows if r["counted"]),
                        "aiperf_cache_read_differs": sum(1 for r in cr if r["cache_read"] != r["cached"]),
                        "aiperf_isl_differs": sum(1 for r in rows if r["counted"] and r["isl"] is not None and r["isl"] != r["prompt"])}
    res["ranks"] = miss_ranks(rows, events)
    res["pool"] = miss_pool(rows, events, logs_lines, window, metrics, slices)
    return res


def miss_group_label(key):
    """Short name of a parent-release series key as the server's metric labels spell it ("tier=device/group=1" -> "g1";
    another tier is named: "tier=host/group=1" -> "host:g1"; a key of another shape is shown as it is)."""
    kv = dict(x.partition("=")[::2] for x in key.split("/"))
    if "group" not in kv:
        return key
    return ("" if kv.get("tier", "device") == "device" else kv["tier"] + ":") + "g" + kv["group"]


def render_prefix_misses(res):
    def pct(x):
        return "  n/a" if x is None else f"{100 * x:5.1f}"
    t = res["tables"]
    tot = t["total"]
    w = res["window"]
    rows = [f"window {w['start_utc']} .. {w['end_utc']} = {w['seconds']:.1f} s; counted requests {tot['requests']} "
            f"(prompt {tot['prompt_tokens']}, cached {tot['cached_tokens']}, recomputed {tot['recomputed_tokens']}, "
            f"hit {pct(tot['hit'])} %, {pct(tot['hit_if_no_reprefill'])} % if the reprefill tokens had hit); near_zero = a later turn with hit < "
            f"{100 * res['low_hit']:g} %",
            f"agreement with AIPerf: cache_read differs on {res['agreement']['aiperf_cache_read_differs']}, "
            f"input_sequence_length differs on {res['agreement']['aiperf_isl_differs']} of {res['agreement']['counted']}"]
    head = f"{'':20s} {'requests':>8s} {'recomputed':>12s} {'% of recomp':>11s} {'hit %':>6s} {'reprefill':>11s} {'delta':>11s}"

    def block(title, tab):
        rows.append(title)
        rows.append("  " + head)
        for c in MISS_CLASSES + ("later_turns", "all"):
            v = tab[c]
            rows.append(f"  {c:20s} {v['requests']:8d} {v['recomputed_tokens']:12d} {pct(v['share_of_recomputed']):>11s} "
                        f"{pct(v['hit']):>6s} {v['reprefill_tokens']:11d} {v['delta_tokens']:11d}")
    block("CLASSES (reprefill = recomputed tokens the session's previous turn had already computed; delta = the rest)", t["classes"])
    for title, key in (("BY AGENT DEPTH", "by_agent_depth"), ("BY TURN_INDEX BUCKET", "by_turn_bucket")):
        for k, tab in t[key].items():
            block(f"{title} {k}", tab)
    rows.append("LATER TURNS BY HIT")
    for k, v in t["hit_buckets"].items():
        rows.append(f"  {k:8s} requests {v['requests']:6d} recomputed {v['recomputed_tokens']:12d} ({pct(v['share_of_recomputed'])} % of all)")
    rk = res["ranks"]
    rows.append(f"RANK JOIN ({rk['rule']}): " + ", ".join(f"{k} {v}" for k, v in sorted(rk["status"].items())))
    for key in ("pairs_exclusive", "pairs_resolved"):
        rows.append(f"  consecutive turns, both {key.split('_')[1]}: " + "; ".join(
            f"{c} {v['changed']}/{v['pairs']}" for c, v in rk[key].items()))
    rows.append("  by agent depth, both exclusive: " + "; ".join(
        f"depth {d} {v['changed']}/{v['pairs']}" for d, v in rk["pairs_exclusive_by_agent_depth"].items()))
    v = rk["validation"]
    rows.append(f"  validation (partial_complete turns, whose rank cannot change): exclusive "
                f"{v['exclusive']['changed']}/{v['exclusive']['pairs']}, resolved {v['resolved']['changed']}/{v['resolved']['pairs']}")
    ir = rk["inferred_rank_change"]
    rows.append(f"  inferred rank change (near_zero + partial_tail_lost) / later turns: {ir['near_zero']} + {ir['partial_tail_lost']} "
                f"of {ir['later_turns']} = {pct(ir['moved_fraction'])} %")
    p = res["pool"]
    rows.append("POOL cache_profile: " + "; ".join(f"parents {c['pool_pages']} (token_capacity {c['token_capacity']}, P={c['page_tokens']})"
                                                   for c in p["cache_profile"]))
    for r, v in p["decode_pages"].items():
        rows.append(f"  rank {r} Decode lines {v['lines_total']} ({v['lines_in_window']} in window): resident max {pct(v['resident_max'])} %, "
                    f"first >= {100 * p['full_threshold']:g} % {v['first_full_utc']} (offset {v['first_full_offset_s']})")
    if p["metrics"]:
        for r, v in p["metrics"]["ranks"].items():
            rows.append(f"  rank {r} resident mean {pct(v['resident_mean'])} p50 {pct(v['resident_p50'])} max {pct(v['resident_max'])} %, "
                        f"seconds >= {100 * p['full_threshold']:g} %: {v['seconds_full']}/{v['seconds_profiled']}, first {v['first_full_utc']} "
                        f"(offset {None if v['first_full_offset_s'] is None else round(v['first_full_offset_s'])} s), "
                        f"active tokens mean {v['active_tokens_mean']:.0f} max {v['active_tokens_max']}, resident tokens mean "
                        f"{'n/a' if v['resident_tokens_mean'] is None else format(v['resident_tokens_mean'], '.0f')} (cached only "
                        f"{'n/a' if v['cached_only_tokens_mean'] is None else format(v['cached_only_tokens_mean'], '.0f')})")
        for r, v in p["metrics"]["ranks"].items():
            rel = v.get("parent_releases") or {}
            if rel:
                rows.append(f"  rank {r} parents released in the window (first second, offset from the window start): " + ", ".join(
                    f"{g.split('/')[-1]} {x['parents_in_window']:.0f} ({'never' if x['first_release_offset_s'] is None else round(x['first_release_offset_s'])})"
                    for g, x in rel.items()))
        for r, d in sorted(p["metrics"]["totals"].get("cache_releases", {}).items()):
            rows.append(f"  rank {r} cache_releases " + ", ".join(f"{k}={v:.0f}" for k, v in sorted(d.items())))
    else:
        rows.append("  no server_metrics_export.json: pool fill from the Decode lines only")
    if p["by_pool_state"]:
        rows.append("REQUESTS BY POOL STATE AT THEIR START (any rank full in the 1 s slice)")
        for k, tab in p["by_pool_state"].items():
            later, nz = tab["later_turns"], tab["near_zero"]
            rows.append(f"  {k:9s} later turns {later['requests']:6d} hit {pct(later['hit'])} % near_zero {nz['requests']:5d} "
                        f"({pct(nz['requests'] / later['requests'] if later['requests'] else None)} % of later turns), recomputed: "
                        + ", ".join(f"{c} {tab[c]['requests']} req {tab[c]['recomputed_tokens']}" for c in MISS_CLASSES)
                        + f", reprefill {later['reprefill_tokens']}")
    groups = sorted({k for s in p["slices"] for g in (s.get("parent_releases") or {}).values() for k in g},
                    key=lambda k: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", k)])  # the data's, group 2 before 10
    for s in p["slices"]:
        rk = " ".join(f"r{r}: mean {pct(v['resident_mean'])} max {pct(v['resident_max'])} full {pct(v['full_fraction'])}"
                      for r, v in s["ranks"].items())
        pr = s.get("parent_releases") or {}
        rel = " ".join(f"r{r} releases {'/'.join(map(miss_group_label, groups))} "
                       f"{'/'.join(format(g.get(k, 0), '.0f') for k in groups)}" for r, g in pr.items()) if groups else ""
        rows.append(f"slice {s['index']} {s['start_utc']} .. {s['end_utc']}: requests {s['requests']} hit {pct(s['hit'])} % recomputed "
                    f"{s['recomputed_tokens']} (first {s['first_tokens']}, near_zero {s['near_zero_tokens']}, partial_tail_lost "
                    f"{s['partial_tail_lost_tokens']}, partial_complete {s['partial_complete_tokens']}; reprefill {s['reprefill_tokens']}) {rk} {rel}")
    return "\n".join(rows)


def _aiperf_request_logs(a):
    """prefix-misses' and ttft-parts' inputs: the AIPerf export of --aiperf-dir and its window, and of the TokenSpeed
    logs (--log, after apply_record_time_zone) the batch events, the request lines and the Cache profile lines, with
    the page in tokens (--page, else the one page those lines give). Returns (export, window, events, requests,
    cache profile lines, page)."""
    apply_record_time_zone(a, a.log)
    export = os.path.join(a.aiperf_dir, "profile_export.jsonl")
    if not os.path.isfile(export):
        raise SystemExit(f"--aiperf-dir {a.aiperf_dir}: no profile_export.jsonl")
    from e2e_decompose import aiperf_window  # not at the top: e2e_decompose imports this module
    window = aiperf_window(export)
    events, requests, lines = [], [], []
    for log in a.log:
        with open(log, errors="replace") as fh:
            ls = fh.readlines()
        events += parse_lines(ls, a.engine, a.log_utc_offset, a.decode_log_interval)
        requests += request_lines(ls)
        lines += [ANSI.sub("", x) for x in ls if "Cache profile:" in x]
        del ls
    pages = {p["page_tokens"] for p in cache_profiles(lines)}
    if a.page is None and len(pages) != 1:
        raise SystemExit("the logs' Cache profile lines " + (f"give pages {sorted(pages)}" if pages else "are absent") + ": give --page N")
    return export, window, events, requests, lines, (a.page if a.page is not None else pages.pop())


def prefix_misses_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py prefix-misses", description=prefix_misses.__doc__ + "\n\n" + miss_requests.__doc__
                                 + "\n\n" + miss_ranks.__doc__ + "\n\n" + miss_pool.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+", help="TokenSpeed server log(s) of the run, in order")
    ap.add_argument("--aiperf-dir", required=True, metavar="DIR",
                    help="AIPerf artifacts: profile_export.jsonl (records, window), server_metrics_export.json (pool gauges, optional)")
    ap.add_argument("--slices", type=int, default=6, metavar="K", help="time slices of the window for the class and pool timeline (default 6)")
    ap.add_argument("--low-hit", type=float, default=MISS_LOW_HIT, help="a later turn below this hit fraction is near_zero, and the lowest edge of the later-turn hit buckets (default 0.05)")
    ap.add_argument("--page", type=int, metavar="N", help="prefix-cache page in tokens, the boundary of partial_tail_lost (default: the P "
                    "of the logs' Cache profile lines, which must agree)")
    ap.add_argument("--json", action="store_true", help="print one JSON object instead of the text")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if a.slices < 0 or not 0 < a.low_hit < 1 or (a.page is not None and a.page < 1):
        ap.error("--slices needs a non-negative count, --low-hit a fraction between 0 and 1 and --page a positive count")
    if a.engine != "tokenspeed":
        ap.error("prefix-misses reads TokenSpeed's request lines (--engine tokenspeed)")
    export, window, events, requests, lines, page = _aiperf_request_logs(a)
    rows, notes = miss_requests(aiperf_request_records(export), requests, page, a.low_hit)
    mpath = os.path.join(a.aiperf_dir, "server_metrics_export.json")
    metrics = aiperf_server_metrics(mpath) if os.path.isfile(mpath) else None
    res = prefix_misses(rows, events, window, metrics, lines, a.slices, a.low_hit)
    res["notes"] = notes
    for n in notes:
        print("WARNING: " + n, file=sys.stderr)
    res["logs"] = {"files": a.log}
    print(json.dumps(res, indent=1) if a.json else render_prefix_misses(res))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# ttft-parts: where each request's time to first token goes, per request, from the server log and AIPerf's records
# (and, when the run exported them, the per-request OTLP spans: serving/otlp_sink.py's span file).

TTFT_PARTS_RULE = (
    "per AIPerf profiling record without an error, joined to the log's request lines on x_request_id = rid[:36]: pre = "
    "server accepted - AIPerf request start (HTTP, gateway, tokenization); the request's first chunk = the span's "
    "scheduled event (the round's Prefill/Mix line time, within 0.1 ms) or, without spans, FIRST_CHUNK_ESTIMATE_RULE's "
    "round where the rank join confirms it; to_open = the first attention-DP prefill round (a Prefill/Mix line of any rank, "
    "prefill_round_clusters) dispatched at or after accepted, minus accepted (waiting for the gate's next opening); "
    "behind = first chunk - that round (the openings that passed it over: waiting behind other requests' chunks); "
    "prefill = first token - first chunk (span first_token, else AIPerf start + TTFT); post = AIPerf start + TTFT - "
    "the span's first_token (stream to the client; 0 without spans); pre + to_open + behind + prefill + post = TTFT. "
    "passed = prefill rounds in [accepted, first chunk) on which the request's rank extended other rows; chunks = "
    "the rank's Prefill/Mix lines in [first chunk, prefill_done) (the rounds its prompt took), prefill = chunk_span (first "
    "to last of those lines) + last_to_token (the last chunk's dispatch to the first token). Tail: TTFT at or above "
    "the --tail-q quantile (linear, numerics/range_compare.py percentile)")
RANK_JOIN_RULE = (
    "each request's attention-DP rank: a span's scheduled time names its first-chunk round; in that round each "
    "rank's #cached-token is the sum over the requests whose first chunk it holds of (cached_tokens - 128) (0 for a "
    "request without cached tokens), so the round's cached requests partition exactly over its ranks' lines; a "
    "partition that is the round's only one (depth-first search, at most --join-budget nodes a round) gives each "
    "cached request its rank, and a session (x_correlation_id: the gateway's consistent-hashing key) whose ranked "
    "requests agree (at least 4 to 1) fixes the rank of its other requests, which pins them in the next pass "
    "(--join-passes). Without spans the same join over FIRST_CHUNK_ESTIMATE_RULE's rounds")
FIRST_CHUNK_ESTIMATE_RULE = (
    "without spans a request's first-chunk round is estimated: the last attention-DP prefill round dispatched before "
    "AIPerf start + TTFT is its last chunk, and its first is ceil(new tokens / --request-cap) - 1 prefill rounds earlier "
    "(not before its accept); the estimate is kept only where that round's exact #cached-token partition is unique "
    "(round_rank_join): on dsv41-mi355-c64-384 round 17's hour it names the span's round for 90 % of requests")
TTFT_NEW_TOKEN_EDGES = (0, 1024, 8192, 32768, 131072)
TTFT_CHUNK_EDGES = (1, 2, 3, 5, 9)
TTFT_QUEUE_EDGES = (0, 10, 25, 50, 100)
TTFT_PART_KEYS = ("ttft", "queue", "pre", "to_open", "behind", "prefill", "chunk_span", "last_to_token", "post", "passed",
                  "chunks")


def span_events(path):
    """{rid: {"scheduled", "prefill_done", "first_token"} (epoch s)} of an OTLP span file, read by serving/otlp_sink.py
    span_records (the toolkit's one span reader)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.join(root, "serving") not in sys.path:
        sys.path.insert(0, os.path.join(root, "serving"))
    import otlp_sink
    spans, _ = otlp_sink.span_records(__import__("pathlib").Path(path))
    return {s["rid"]: {k: v / 1e9 for k, v in s["events"].items()} for s in spans if s["rid"]}


def _partition(items, bins, budget, limit=2):
    """The exact partitions of items' "need" over bins ({rank: target}), a rank fixed where an item has "fixed": up to
    `limit` solutions, each a rank per item (items in the order returned), and whether the search ran out of budget."""
    items = sorted(items, key=lambda r: -r["need"])
    ranks = sorted(bins)
    rem = [bins[k] for k in ranks]
    suffix = [0] * (len(items) + 1)
    for j in range(len(items) - 1, -1, -1):
        suffix[j] = suffix[j + 1] + items[j]["need"]
    if sum(rem) != suffix[0]:
        return items, [], "total"
    sols, assign, nodes, smallest = [], [None] * len(items), [0], (items[-1]["need"] if items else 0)

    def dfs(j):
        nodes[0] += 1
        if nodes[0] > budget or len(sols) >= limit:
            return
        if j == len(items):
            sols.append(list(assign))
            return
        need, fixed = items[j]["need"], items[j].get("fixed")
        for b, rank in enumerate(ranks):
            if (fixed is not None and rank != fixed) or rem[b] < need:
                continue
            rem[b] -= need
            assign[j] = rank
            if max(rem) <= suffix[j + 1] and all(x == 0 or x >= smallest for x in rem):
                dfs(j + 1)
            rem[b] += need
    dfs(0)
    return items, sols, ("budget" if nodes[0] > budget else "ok")


def round_rank_join(reqs, clusters, passes=6, budget=20000, block=LINE_CACHED_BLOCK):
    """RANK_JOIN_RULE over reqs [{"rid", "cid", "round" (index into clusters, prefill_round_clusters' rounds, or None),
    "cached"}]. Sets each req's "rank" and "rank_source" ("round": its round's only partition; "session": its session's
    agreeing rank; None) and returns the join's summary: per pass the rounds by outcome (unique, multi, none, budget,
    total: the round's sums disagree before any choice) and requests ranked by their own round."""
    by_round = collections.defaultdict(list)
    for r in reqs:
        r["need"] = r["cached"] - block if r["cached"] > 0 else 0
        if r["round"] is not None and r["need"] > 0:
            by_round[r["round"]].append(r)
    fixed, history, own = {}, [], {}
    for p in range(passes):
        outcome, own = collections.Counter(), {}
        for i, items in by_round.items():
            for r in items:
                r["fixed"] = fixed.get(r["cid"])
            bins = {k: (e.get("cached_token") or 0) for k, e in clusters[i][1].items()}
            ordered, sols, status = _partition(items, bins, budget)
            outcome["unique" if status == "ok" and len(sols) == 1 else "multi" if status == "ok" and sols else
                    "none" if status == "ok" else status] += 1
            if status == "ok" and len(sols) == 1:
                for j, r in enumerate(ordered):
                    own[r["rid"]] = sols[0][j]
        votes = collections.defaultdict(collections.Counter)
        for r in reqs:
            if r["rid"] in own:
                votes[r["cid"]][own[r["rid"]]] += 1
        new_fixed = {}
        for cid, v in votes.items():
            top = v.most_common(2)
            if len(top) == 1 or top[1][1] * 4 <= top[0][1]:
                new_fixed[cid] = top[0][0]
        history.append({"pass": p + 1, "rounds": dict(outcome), "ranked_by_round": len(own),
                        "sessions_fixed": len(new_fixed),
                        "sessions_disagreeing": sum(1 for v in votes.values() if len(v) > 1)})
        if new_fixed == fixed:
            break
        fixed = new_fixed
    for r in reqs:
        if r["rid"] in own:
            r["rank"], r["rank_source"] = own[r["rid"]], "round"
        elif r["cid"] in fixed:
            r["rank"], r["rank_source"] = fixed[r["cid"]], "session"
        else:
            r["rank"], r["rank_source"] = None, None
        r.pop("fixed", None)
    agree = sum(1 for r in reqs if r["rank_source"] == "round" and r["cid"] in fixed and fixed[r["cid"]] == r["rank"])
    return {"rule": RANK_JOIN_RULE, "passes": history, "requests": len(reqs),
            "ranked": collections.Counter(str(r["rank_source"]) for r in reqs),
            "round_ranked_agreeing_with_session": agree}


def _q_stats(xs):
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "mean": sum(xs) / len(xs) if xs else None,
            **{k: (percentile(xs, q) if xs else None) for k, q in (("p50", .5), ("p90", .9), ("p99", .99))}}


def _edge_label(edges, v):
    i = sum(1 for e in edges if v >= e) - 1
    return f">={edges[-1]}" if i == len(edges) - 1 else f"{edges[i]}-{edges[i + 1] - 1}" if i >= 0 else f"<{edges[0]}"


def _composition(rows, tail, key):
    """Per category of key(row): all n, tail n, the category's tail rate (tail / all) and its share of the tail."""
    a = collections.Counter(key(r) for r in rows)
    t = collections.Counter(key(r) for r in tail)
    return {str(k): {"all": a[k], "tail": t[k], "tail_rate": t[k] / a[k] if a[k] else None,
                     "share_of_all": a[k] / len(rows) if rows else None, "share_of_tail": t[k] / len(tail) if tail else None}
            for k in sorted(a, key=lambda x: (str(type(x)), x))}


def ttft_openings(rows, starts, window, request_cap=None, bin_s=300.0):
    """Bracket successful profiling requests by global prompt dispatches, without assigning ranks or first chunks.

    Pass miss_requests rows with server acceptance, or raw aiperf_request_records for a client-only bracket.
    Supply sorted opening times including drain. The span includes both passed openings and repeated chunks.
    The cap span is the earliest possible completion dispatch offset under an always-active per-request cap.
    """
    if bin_s <= 0 or (request_cap is not None and request_cap <= 0) or any(a >= b for a, b in zip(starts, starts[1:])):
        raise ValueError("need positive bin and cap and strictly increasing openings")
    total = collections.Counter()
    bins = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["phase"] != "profiling" or r["error"]:
            continue
        t = r["start"]
        acc = r.get("accepted", t)
        if acc is None or t is None or r["ttft_s"] is None:
            raise ValueError("missing start, acceptance or first token")
        end = t + r["ttft_s"]
        i, j = bisect.bisect_left(starts, acc), bisect.bisect_right(starts, end) - 1
        b = bins[math.floor((t - window[0]) / bin_s)]
        terms = dict(n=1, outside=int(not window[0] <= t < window[1]), ttft_s=r["ttft_s"], pre_s=acc - t)
        if i > j:
            terms.update(unbracketed=1, unbracketed_s=end - acc)
        else:
            terms.update(to_open_s=starts[i] - acc, intervals=j - i, span_s=starts[j] - starts[i],
                         terminal_s=end - starts[j], same=int(i == j))
            if request_cap:
                extra = max(0, (r["new"] - 1) // request_cap)
                terms.update(long=int(extra > 0), cap_steps=extra, inconsistent=int(i + extra > j),
                             cap_span_s=starts[min(i + extra, j)] - starts[i])
                if not extra:
                    terms.update(short=1, short_passed=int(j > i), short_span_s=starts[j] - starts[i])
        total.update(terms)
        b.update(terms)
    return {"total": total, "bins": dict(sorted(bins.items()))}


def opening_capacity(rounds, window, budget, verify_rows, max_batch, bin_s=300.0):
    """Sum post-plan queue × time to next opening, and test local room for one whole prompt per rank.

    Use dp_rounds with every round logged, including drain. Count only observed lines. Room must fit below
    both the rank budget and the widest recorded line, with a batch slot. The one-opening gain assumes a
    queued request fits and would otherwise finish its prompt at the next opening, with no other changes.
    """
    if min(budget, max_batch, bin_s) <= 0 or verify_rows < 0:
        raise ValueError("invalid budget, batch limit, bin or verify rows")
    opens = [r for r in rounds if any(e["kind"] in ("Mix", "Prefill") for e in r["lines"].values())]
    total = collections.Counter()
    bins = collections.defaultdict(collections.Counter)
    ranks = collections.defaultdict(collections.Counter)
    for index, r in enumerate(opens):
        t = r["ts"]
        if not window[0] <= t < window[1]:
            continue
        if index + 1 == len(opens):
            raise ValueError("need the next prompt dispatch after the window")
        gap = opens[index + 1]["ts"] - t
        lines = r["lines"]
        width = min(budget, max(line_moe_rows(e, verify_rows) for e in lines.values()))
        b = bins[math.floor((t - window[0]) / bin_s)]
        for c in (total, b):
            c.update(openings=1, gap_s=gap)
        for rank, e in lines.items():
            q = e["queue"]
            used = line_moe_rows(e, verify_rows)
            spare = max(0, budget - used)
            room = max(0, width - used) if e["running"] < max_batch else 0
            terms = dict(lines=1, tokens=line_prompt_tokens(e, verify_rows), chunks=e.get("new_seq") or 0,
                         queued=int(q > 0), queue_s=q * gap, full=int(not spare), spare=spare,
                         spare_queued=spare if q else 0, full_queue_s=q * gap if not spare else 0,
                         local=int(bool(q and room)), local_s=gap if q and room else 0,
                         queued_s=gap if q else 0)
            for c in (total, b, ranks[rank]):
                c.update(terms)
    return {"total": total, "bins": dict(sorted(bins.items())), "ranks": dict(sorted(ranks.items()))}


def prompt_population(requests, rows, window):
    """Compare all accepted IDs in the server window to the counted miss_requests join.

    The sum of excluded requests' full lifetimes bounds their contribution to either server timer if
    both histograms covered these acceptances. An absent finish or duplicate ID invalidates that bound.
    """
    acc, fin = {}, {}
    for r in requests:
        target = acc if r["kind"] == "accepted" else fin
        if r["rid"] in target:
            raise ValueError("duplicate request event")
        target[r["rid"]] = r["ts"]
    ids = {key for key, t in acc.items() if window[0] <= t < window[1]}
    scored = [r["rid"] for r in rows if r["counted"]]
    if len(set(scored)) != len(scored) or not set(scored) <= ids:
        raise ValueError("counted requests must be unique and accepted in the window")
    extra = ids.difference(scored)
    if any(key not in fin or fin[key] < acc[key] for key in ids):
        raise ValueError("missing or out-of-order finish")
    return {"accepted": len(ids), "joined": len(scored), "extra": len(extra),
            "extra_lifetime_s": math.fsum(fin[k] - acc[k] for k in extra)}


def ttft_parts(rows, events, spans=None, bin_s=300.0, tail_q=0.9, verify_rows=0, budget_tokens=None, passes=6,
               join_budget=20000, window=None, request_cap=None):
    """TTFT_PARTS_RULE over miss_requests rows (all phases; the counted ones are summarized), the log's batch events and
    the spans (span_events, or None). Returns {"rule", "rank_join", "window", "gate", "parts", "tail", "ranks", "bins"}
    and sets each counted row's parts (seconds) and rank."""
    lines = sorted((e for e in events if e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"] is not None),
                   key=lambda e: e["ts"])
    pm = [e for e in lines if e["kind"] in ("Prefill", "Mix")]
    clusters = prefill_round_clusters(pm, 0.02)
    cts = [c[0] for c in clusters]
    import bisect
    # ranks
    if spans is not None:
        reqs = []
        for r in rows:
            sp = spans.get(r["rid"])
            t = sp.get("scheduled") if sp else None
            i = bisect.bisect_right(cts, t + 0.002) - 1 if t is not None else -1
            reqs.append({"rid": r["rid"], "cid": r["cid"] or r["rid"], "cached": r["cached"],
                         "round": i if i >= 0 and t - cts[i] <= 0.02 else None})
        join = round_rank_join(reqs, clusters, passes, join_budget)
        for r, q in zip(rows, reqs):
            r["rank"], r["rank_source"] = q["rank"], q["rank_source"]
            sp = spans.get(r["rid"]) or {}
            r["first_chunk"], r["prefill_done"], r["first_token_server"] = (sp.get("scheduled"), sp.get("prefill_done"),
                                                                           sp.get("first_token"))
    else:
        # FIRST_CHUNK_ESTIMATE_RULE: the last prefill round dispatched before the first token is the prompt's last chunk;
        # its first chunk is ceil(new / cap) - 1 openings earlier (a capped prompt takes cap tokens a round)
        cap = request_cap or budget_tokens or (max((e.get("new_token") or 0) for e in pm) if pm else 1)
        reqs = []
        for r in rows:
            i = None
            if r.get("ttft_s") is not None and r["start"] is not None:
                j = bisect.bisect_right(cts, r["start"] + r["ttft_s"]) - 1
                i = j - (max(1, -(-r["new"] // cap)) - 1)
                acc = r["accepted"] if r["accepted"] is not None else r["start"]
                i = i if i >= 0 and cts[i] >= acc - 0.02 else None
            reqs.append({"rid": r["rid"], "cid": r["cid"] or r["rid"], "cached": r["cached"], "round": i})
        join = round_rank_join(reqs, clusters, passes, join_budget)
        join["first_chunk_rule"] = FIRST_CHUNK_ESTIMATE_RULE
        for r, q in zip(rows, reqs):
            r["rank"], r["rank_source"] = q["rank"], q["rank_source"]
            # a first chunk only where the round's unique partition placed the request (the estimate held)
            r["first_chunk"] = cts[q["round"]] if q["rank_source"] == "round" else None
            r["prefill_done"] = r["first_token_server"] = None
    rank_pm = collections.defaultdict(list)
    rank_lines = collections.defaultdict(list)
    for e in lines:
        rank_lines[e["dp_rank"]].append(e)
        if e["kind"] in ("Prefill", "Mix"):
            rank_pm[e["dp_rank"]].append(e["ts"])
    rank_line_ts = {k: [e["ts"] for e in v] for k, v in rank_lines.items()}
    counted = [r for r in rows if r["counted"] and r.get("ttft_s") is not None]
    t0 = window[0] if window else min(r["start"] for r in counted)
    t1 = window[1] if window else max(r["end"] or r["start"] for r in counted)
    for r in counted:
        acc = r["accepted"] if r["accepted"] is not None else r["start"]
        ttft_end = r["start"] + r["ttft_s"]
        r["ttft"], r["pre"] = r["ttft_s"], acc - r["start"]
        r["bin"] = int((r["start"] - t0) // bin_s)
        k = r["rank"]
        if k is not None and rank_line_ts.get(k):
            i = bisect.bisect_right(rank_line_ts[k], acc) - 1
            e = rank_lines[k][i] if i >= 0 else None
            r["rank_queue"], r["rank_running"] = (e.get("queue"), e.get("running")) if e else (None, None)
        else:
            r["rank_queue"] = r["rank_running"] = None
        fc = r["first_chunk"]
        ft = r["first_token_server"] if r["first_token_server"] is not None else ttft_end
        r["post"] = ttft_end - r["first_token_server"] if r["first_token_server"] is not None else 0.0
        i = bisect.bisect_left(cts, acc)
        first_open = cts[i] if i < len(cts) else None
        if fc is None:
            r["queue"] = r["to_open"] = r["behind"] = r["prefill"] = r["passed"] = r["chunks"] = None
            r["chunk_span"] = r["last_to_token"] = None
            continue
        r["queue"] = fc - r["start"]
        if first_open is None or fc < first_open:
            r["to_open"], r["behind"] = fc - acc, 0.0
        else:
            r["to_open"], r["behind"] = first_open - acc, fc - first_open
        r["prefill"] = ft - fc
        if k is not None and rank_pm.get(k):
            ts_k = rank_pm[k]
            r["passed"] = bisect.bisect_left(ts_k, fc - 0.002) - bisect.bisect_left(ts_k, acc)
            end = r["prefill_done"] if r["prefill_done"] is not None else ft
            hi = bisect.bisect_left(ts_k, end)
            r["chunks"] = hi - bisect.bisect_left(ts_k, fc - 0.002)
            last = ts_k[hi - 1] if r["chunks"] > 0 else None
            r["chunk_span"] = None if last is None else max(0.0, last - fc)
            r["last_to_token"] = None if last is None else ft - last
        else:
            r["passed"] = r["chunks"] = r["chunk_span"] = r["last_to_token"] = None
    thr = percentile([r["ttft"] for r in counted], tail_q)
    tail = [r for r in counted if r["ttft"] >= thr]
    parts = {key: {"all": _q_stats([r.get(key) for r in counted]), "tail": _q_stats([r.get(key) for r in tail])}
             for key in TTFT_PART_KEYS}
    mean_ttft = {"all": parts["ttft"]["all"]["mean"], "tail": parts["ttft"]["tail"]["mean"]}
    for key in ("pre", "to_open", "behind", "prefill", "post"):
        for side in ("all", "tail"):
            grp = counted if side == "all" else tail
            sub = [r for r in grp if r.get(key) is not None]
            parts[key][side]["share_of_ttft_sum"] = (sum(r[key] for r in sub) / sum(r["ttft"] for r in sub)) if sub else None
    nt = lambda r: _edge_label(TTFT_NEW_TOKEN_EDGES, r["new"])  # noqa: E731
    comp = {
        "class": _composition(counted, tail, lambda r: r["class"]),
        "new_tokens": _composition(counted, tail, nt),
        "chunks": _composition(counted, tail, lambda r: "-" if r.get("chunks") is None else _edge_label(TTFT_CHUNK_EDGES, r["chunks"])),
        "rank": _composition(counted, tail, lambda r: "-" if r["rank"] is None else r["rank"]),
        "rank_queue_at_accept": _composition(counted, tail, lambda r: "-" if r.get("rank_queue") is None
                                             else _edge_label(TTFT_QUEUE_EDGES, r["rank_queue"])),
        "bin": _composition(counted, tail, lambda r: r["bin"]),
    }
    tail_doc = {"q": tail_q, "threshold_s": thr, "n": len(tail), "composition": comp,
                "new_tokens": {"all": _q_stats([r["new"] for r in counted]), "tail": _q_stats([r["new"] for r in tail])},
                "rank_queue_at_accept": {"all": _q_stats([r.get("rank_queue") for r in counted]),
                                         "tail": _q_stats([r.get("rank_queue") for r in tail])}}
    span = t1 - t0
    win = [c for c in clusters if t0 <= c[0] < t1]
    budget = budget_tokens if budget_tokens else (max((e.get("new_token") or 0) for e in pm) if pm else None)
    gaps = [b[0] - a[0] for a, b in zip(win, win[1:])]
    gate = {"window_s": span, "openings": len(win), "openings_per_s": len(win) / span if span > 0 else None,
            "opening_interval_s": _q_stats(gaps), "budget_tokens": budget,
            "admissible_tokens_per_s_per_rank": (len(win) / span * budget) if span > 0 and budget else None}
    ranks = {}
    for k in sorted({e["dp_rank"] for e in pm}):
        mine = [r for r in counted if r["rank"] == k]
        kl = [e for e in rank_lines[k] if t0 <= e["ts"] < t1]
        kpm = [e for e in kl if e["kind"] in ("Prefill", "Mix")]
        computed = sum(line_prompt_tokens(e, verify_rows) for e in kpm)
        offered = sum(r["new"] for r in mine)
        ranks[str(k)] = {"requests": len(mine), "new_tokens": offered,
                         "offered_new_tokens_per_s": offered / span if span > 0 else None,
                         "computed_prompt_tokens_per_s": computed / span if span > 0 else None,
                         "prefill_lines": len(kpm), "full_budget_lines": sum(1 for e in kpm if budget and (e.get("new_token") or 0) >= budget),
                         "utilization": computed / (len(win) * budget) if win and budget else None,
                         "queue_req": _q_stats([e.get("queue") for e in kl if e.get("queue") is not None]),
                         "ttft": _q_stats([r["ttft"] for r in mine]), "queue": _q_stats([r.get("queue") for r in mine]),
                         "tail": sum(1 for r in mine if r["ttft"] >= thr)}
    unranked = [r for r in counted if r["rank"] is None]
    ranks["-"] = {"requests": len(unranked), "new_tokens": sum(r["new"] for r in unranked),
                  "ttft": _q_stats([r["ttft"] for r in unranked]), "tail": sum(1 for r in unranked if r["ttft"] >= thr)}
    bins = {}
    for b in sorted({r["bin"] for r in counted}):
        lo, hi = t0 + b * bin_s, t0 + (b + 1) * bin_s
        mine = [r for r in counted if r["bin"] == b]
        bl = [e for e in lines if lo <= e["ts"] < hi]
        per_rank_q = {}
        for k in sorted(rank_lines):
            qs = [e.get("queue") for e in bl if e["dp_rank"] == k and e.get("queue") is not None]
            per_rank_q[str(k)] = percentile(qs, .5) if qs else None
        dur = min(hi, t1) - lo
        n_open = sum(1 for c in clusters if lo <= c[0] < hi)
        by_rank = {}
        for k in sorted(rank_lines):
            kpm = [e for e in bl if e["dp_rank"] == k and e["kind"] in ("Prefill", "Mix")]
            comp_k = sum(line_prompt_tokens(e, verify_rows) for e in kpm)
            by_rank[str(k)] = {"computed_prompt_tokens": comp_k,
                               "computed_prompt_tokens_per_s": comp_k / dur if dur > 0 else None,
                               "prefill_lines": len(kpm),
                               "full_budget_lines": sum(1 for e in kpm if budget and (e.get("new_token") or 0) >= budget),
                               "utilization": comp_k / (n_open * budget) if n_open and budget else None}
        bins[str(b)] = {"start_s": b * bin_s, "requests": len(mine), "ttft": _q_stats([r["ttft"] for r in mine]),
                        "to_open": _q_stats([r.get("to_open") for r in mine]), "behind": _q_stats([r.get("behind") for r in mine]),
                        "tail": sum(1 for r in mine if r["ttft"] >= thr),
                        "offered_new_tokens_per_s": sum(r["new"] for r in mine) / dur if dur > 0 else None,
                        "computed_prompt_tokens_per_s": (sum(line_prompt_tokens(e, verify_rows) for e in bl if e["kind"] in ("Prefill", "Mix"))
                                                         / dur if dur > 0 else None),
                        "openings": n_open,
                        "queue_req_median_by_rank": per_rank_q, "by_rank": by_rank}
    return {"rule": TTFT_PARTS_RULE, "rank_join": join, "window": {"start": _utc(t0), "end": _utc(t1), "seconds": span},
            "requests": len(counted), "spans": spans is not None, "gate": gate, "parts": parts, "mean_ttft_s": mean_ttft,
            "tail": tail_doc, "ranks": ranks, "bins": bins}


def _f(v, spec=".2f"):
    return "-" if v is None else format(v, spec)


def render_ttft_parts(res):
    out = [f"ttft-parts: {res['requests']} profiling requests, window {res['window']['start']} - {res['window']['end']} "
           f"({res['window']['seconds']:.1f} s), spans {'yes' if res['spans'] else 'no'}"]
    j = res["rank_join"]
    out.append("rank join: " + ", ".join(f"{k} {v}" for k, v in sorted(j["ranked"].items()))
               + "".join(f"; pass {p['pass']}: rounds {p['rounds']}, by round {p['ranked_by_round']}, sessions fixed "
                         f"{p['sessions_fixed']} ({p['sessions_disagreeing']} disagreeing)" for p in j.get("passes", [])))
    g = res["gate"]
    out.append(f"prefill openings (attention-DP rounds with a Prefill/Mix line): {g['openings']} = {_f(g['openings_per_s'], '.3f')}/s, "
               f"interval median {_f(g['opening_interval_s']['p50'], '.3f')} s p90 {_f(g['opening_interval_s']['p90'], '.3f')} s; "
               f"budget {g['budget_tokens']} -> admissible {_f(g['admissible_tokens_per_s_per_rank'], ',.0f')} prompt tok/s a rank")
    t = res["tail"]
    out += ["", f"parts (s; chunks and passed in rounds); tail = TTFT >= p{round(t['q'] * 100)} = {t['threshold_s']:.2f} s, n {t['n']}",
            "| part | all n | all p50 | all p90 | all p99 | all mean | share of TTFT | tail n | tail p50 | tail p90 | tail p99 | tail mean "
            "| tail share |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["parts"].items():
        a, b = v["all"], v["tail"]
        out.append(f"| {k} | {a['n']} | {_f(a['p50'])} | {_f(a['p90'])} | {_f(a['p99'])} | {_f(a['mean'])} | "
                   f"{_f(a.get('share_of_ttft_sum'), '.3f')} | {b['n']} | {_f(b['p50'])} | {_f(b['p90'])} | {_f(b['p99'])} | "
                   f"{_f(b['mean'])} | {_f(b.get('share_of_ttft_sum'), '.3f')} |")
    known, n = res["parts"]["queue"]["all"]["n"], res["requests"]
    if known < n:
        out.append(f"first chunk known for {known} of {n} requests: the parts other than ttft and pre are over those only"
                   + ("" if res["spans"] else " (without spans: the requests whose estimated round the join confirmed, "
                      "rounds whose every request it placed, a sample that need not stand for the rest)"))
    for name, comp in t["composition"].items():
        out += ["", f"tail by {name}", "| category | all | tail | tail rate | share of all | share of tail |", "|---|---|---|---|---|---|"]
        for k, v in comp.items():
            out.append(f"| {k} | {v['all']} | {v['tail']} | {_f(v['tail_rate'], '.3f')} | {_f(v['share_of_all'], '.3f')} | {_f(v['share_of_tail'], '.3f')} |")
    out += ["", "per rank (offered: the new prompt tokens of the requests routed to it; computed: its Prefill/Mix lines' prompt tokens; "
            "utilization: computed / (openings x budget))",
            "| rank | requests | new tokens | offered tok/s | computed tok/s | utilization | prefill lines (full budget) | #queue-req p50/p90/p99 | TTFT p50/p90 s | queue p50/p90 s | tail |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["ranks"].items():
        qr = v.get("queue_req") or {}
        out.append(f"| {k} | {v['requests']} | {v['new_tokens']:,} | {_f(v.get('offered_new_tokens_per_s'), ',.0f')} | "
                   f"{_f(v.get('computed_prompt_tokens_per_s'), ',.0f')} | {_f(v.get('utilization'), '.3f')} | "
                   f"{v.get('prefill_lines', '-')} ({v.get('full_budget_lines', '-')}) | "
                   f"{_f(qr.get('p50'), '.0f')}/{_f(qr.get('p90'), '.0f')}/{_f(qr.get('p99'), '.0f')} | {_f(v['ttft']['p50'])}/{_f(v['ttft']['p90'])} | "
                   f"{_f((v.get('queue') or {}).get('p50'))}/{_f((v.get('queue') or {}).get('p90'))} | {v['tail']} |")
    out += ["", "per bin of the window (requests by AIPerf start; offered = their new tokens / bin; computed = all ranks' Prefill/Mix prompt tokens / bin)",
            "| bin start s | requests | TTFT p50/p90 s | to_open p50 s | behind p50/p90 s | tail | offered tok/s | computed tok/s | openings | #queue-req median by rank 0..N |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in res["bins"].items():
        out.append(f"| {v['start_s']:.0f} | {v['requests']} | {_f(v['ttft']['p50'])}/{_f(v['ttft']['p90'])} | {_f(v['to_open']['p50'])} | "
                   f"{_f(v['behind']['p50'])}/{_f(v['behind']['p90'])} | {v['tail']} | {_f(v['offered_new_tokens_per_s'], ',.0f')} | "
                   f"{_f(v['computed_prompt_tokens_per_s'], ',.0f')} | {v['openings']} | "
                   + " ".join(_f(x, '.0f') for x in v["queue_req_median_by_rank"].values()) + " |")
    rk = sorted({k for v in res["bins"].values() for k in v.get("by_rank", {})}, key=lambda s: int(s))
    if rk:
        out += ["", "per bin and rank: utilization = the rank's computed prompt tokens / (the bin's openings x budget), "
                "full = its Prefill/Mix lines with #new-token >= budget / its Prefill/Mix lines, computed prompt tok/s",
                "| bin start s | openings | " + " | ".join(f"rank {k} util (full/lines) tok/s" for k in rk) + " |",
                "|---|---|" + "---|" * len(rk)]
        for v in res["bins"].values():
            cells = []
            for k in rk:
                c = v.get("by_rank", {}).get(k)
                cells.append("-" if c is None else f"{_f(c['utilization'], '.3f')} ({c['full_budget_lines']}/{c['prefill_lines']}) "
                             f"{_f(c['computed_prompt_tokens_per_s'], ',.0f')}")
            out.append(f"| {v['start_s']:.0f} | {v['openings']} | " + " | ".join(cells) + " |")
    return "\n".join(out)


TTFT_ROW_FIELDS = ("rid", "cid", "conversation_id", "turn_index", "agent_depth", "class", "start", "accepted", "first_chunk",
                   "prefill_done", "first_token_server", "ttft", "queue", "pre", "to_open", "behind", "prefill", "chunk_span",
                   "last_to_token", "post",
                   "passed", "chunks", "prompt", "cached", "new", "rank", "rank_source", "rank_queue", "rank_running", "bin")


def render_atom_ttft_parts(res, name=""):
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    g = lambda x: "-" if not x else f"{f(x.get('avg'), 1)} / {f(x.get('p50'), 1)} / {f(x.get('p90'), 1)} / {f(x.get('max'), 1)}"  # noqa: E731
    p, t = res["parts"], res["ttft"] or {}
    out = [f"## {name} ATOM time to first token over {f(res['seconds'])} s of the {res.get('phase') or 'profiling'} phase "
           "(engine_logs.ATOM_TTFT_PARTS_RULE)",
           "| TTFT mean (p50 / p90 est) s | queue mean (p50 / p90 est) s | waiting for a Store load (Little) s | "
           "waiting for prefill (Little) s | first forward to first token s |", "|---|---|---|---|---|",
           f"| {f(t.get('mean_s'), 3)} ({f(t.get('p50_s_estimate'), 2)} / {f(t.get('p90_s_estimate'), 2)}) | "
           f"{f(p['queue_s_mean'], 3)} ({f(res['ranks']['all'].get('queue_s_p50_estimate'), 2)} / "
           f"{f(res['ranks']['all'].get('queue_s_p90_estimate'), 2)}) | {f(p['waiting_kv_s'], 3)} | {f(p['waiting_s'], 3)} | "
           f"{f(p['first_forward_to_first_token_s'], 3)} |"]
    lc = res.get("little_check")
    if lc:
        out.append(f"little_check: atom:requests_waiting / arrivals {f(lc['queue_s_little'], 3)} s against the queue "
                   f"histogram's mean {f(lc['queue_s_histogram'], 3)} s (ratio {f(lc['ratio'], 3)})")
    out += ["", "| rank | arrivals (a second) | routed | queue mean s | waiting_kv avg (s) | waiting avg (s) | running avg (s) | "
            "in flight avg | queued prefill tokens avg | prompt forwards a second | computed prompt tokens a second | "
            "computed prompt tokens a request |", "|" + "---|" * 12]
    for k, x in res["ranks"].items():
        out.append(f"| {k} | {x['arrivals']} ({f(x['arrivals_per_s'], 3)}) | {f(x.get('routed'), 0)} | {f(x['queue_s_mean'], 3)} | "
                   f"{f(x.get('waiting_kv_avg'), 2)} ({f(x.get('waiting_kv_s_little'), 2)}) | "
                   f"{f(x.get('waiting_avg'), 2)} ({f(x.get('waiting_s_little'), 2)}) | "
                   f"{f(x.get('running_avg'), 2)} ({f(x.get('running_s_little'), 2)}) | {f(x.get('inflight_avg'), 2)} | "
                   f"{f(x.get('queued_prefill_tokens_avg'), 0)} | {f(x['prompt_forwards_per_s'], 3)} | "
                   f"{f(x['computed_prompt_tokens_per_s'], 0)} | {f(x.get('computed_prompt_tokens_per_request'), 0)} |")
    e = res["engine_gauges"]
    out += ["", "| engine-wide gauge | avg / p50 / p90 / max | avg / arrivals (s) |", "|---|---|---|"]
    for k in ("requests_waiting", "requests_parked_kv_load", "requests_running", "loads_pending", "saves_pending",
              "kv_cache_usage_ratio"):
        if k in e:
            out.append(f"| {k} | {g(e[k]) if k != 'kv_cache_usage_ratio' else f(e[k].get('avg'), 4)} | {f(e.get(k + '_s_little'), 2)} |")
    s = res["store"]
    out += ["", f"Store: loads {f(s['loads'], 0)} ({f(s['loads_per_s'], 2)} a second), failures {f(s['load_failures'], 0)} "
            f"(share {f(s.get('load_failure_share'), 4)}), loaded tokens {f(s['loaded_tokens'], 0)} ({f(s['loaded_tokens_per_s'], 0)} "
            f"a second, {f(s.get('tokens_per_load'), 0)} a load); saves {f(s['saves'], 0)} ({f(s['saves_per_s'], 2)} a second), "
            f"saved tokens {f(s['saved_tokens'], 0)} ({f(s['saved_tokens_per_s'], 0)} a second); saves pending avg / cap "
            f"{f((s.get('saves_pending') or {}).get('avg'), 1)} / {s['save_cap']} (= ranks x OFFLOAD_MAX_PENDING_SAVES "
            f"{s['max_pending_saves']}; share {f(s.get('saves_pending_avg_over_cap'), 3)})"]
    src = res.get("prompt_sources")
    if src:
        out.append(f"prompt tokens {f(src['prompt_tokens'], 0)} over {f(src['requests'], 0)} requests "
                   f"({f(src['prompt_tokens_per_request'], 0)} a request): GPU prefix {f(src['gpu_share'], 4)}, Store "
                   f"{f(src['store_share'], 4)}, computed {f(src['computed_share'], 4)} ({f(src['computed_tokens'], 0)}; "
                   f"{f(src['computed_tokens_per_request'], 0)} a request; summed prefill_batch_tokens "
                   f"{f(src['prefill_batch_tokens_sum'], 0)})")
    pl = res.get("share_cache") or {}
    if pl.get("placed") is not None:
        out.append(f"share_cache placement: {f(pl['placed'], 0)} placed (hit {f(pl['hit'], 0)}, cold {f(pl['cold'], 0)}, "
                   f"on the source rank {f(pl['source_rank'], 0)}), stale hints corrected {f(pl['stale'], 0)} "
                   f"(share {f(pl.get('stale_share'), 4)})")
    lc = res.get("log_counts")
    if lc:
        out.append("server log (whole log): " + ", ".join(f"{k} {v:,}" for k, v in lc.items()))
    return "\n".join(out)


def atom_ttft_parts_main(argv):
    import argparse, json
    import engine_logs
    ap = argparse.ArgumentParser(prog="batch_log.py ttft-parts --engine atom", description=engine_logs.ATOM_TTFT_PARTS_RULE)
    ap.add_argument("log", nargs="*", help="the ATOM server log(s) (server.stderr.log): the Store's failure lines")
    ap.add_argument("--engine", choices=("atom",), required=True)
    ap.add_argument("--server-metrics", metavar="EXPORT", required=True, help="AIPerf's server_metrics_export.json")
    ap.add_argument("--metrics-endpoint", help="the scraped endpoint to keep (a substring)")
    ap.add_argument("--max-pending-saves", type=int, default=8,
                    help="the engine's OFFLOAD_MAX_PENDING_SAVES (InferenceX's ATOM DEP8 recipe: 8): the save cap a rank")
    ap.add_argument("--phase", choices=("profiling", "warmup"), default="profiling",
                    help="the export's phase (warmup: AIPerf's warmup_metrics over the warm-up's span)")
    ap.add_argument("--name", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    counts = None
    if a.log:
        counts = collections.Counter()
        for log in a.log:
            with open(log, errors="replace") as fh:
                counts.update(engine_logs.atom_store_log_counts(fh))
        counts = dict(counts)
    res = engine_logs.atom_ttft_parts(engine_logs.read_aiperf_server_metrics(a.server_metrics, a.metrics_endpoint, a.phase),
                                      None, a.max_pending_saves, counts)
    res["logs"], res["phase"] = a.log, a.phase
    print(json.dumps(res, indent=1) if a.json else render_atom_ttft_parts(res, a.name))
    return 0


def ttft_parts_main(argv):
    import argparse, csv, json
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--engine")
    if pre.parse_known_args(argv)[0].engine == "atom":  # ATOM logs no per-request event: its metrics
        return atom_ttft_parts_main(argv)
    ap = argparse.ArgumentParser(prog="batch_log.py ttft-parts", description=TTFT_PARTS_RULE + "\n\n" + RANK_JOIN_RULE,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="+", help="TokenSpeed server log(s) of the run (--decode-log-interval 1: every round's line)")
    ap.add_argument("--aiperf-dir", required=True, metavar="DIR", help="AIPerf artifacts: profile_export.jsonl")
    ap.add_argument("--spans", metavar="OTLP_JSONL", help="the run's OTLP span file (serving/otlp_sink.py run): exact first chunks")
    ap.add_argument("--bin-s", type=float, default=300.0, help="time bins from the profiling window's start (default 300)")
    ap.add_argument("--tail-q", type=float, default=0.9, help="the tail: TTFT at or above this quantile (default 0.9)")
    ap.add_argument("--verify-rows", type=int, default=0, help="verify tokens a decode row adds to a Mix line's #new-token (dspark 5: 6)")
    ap.add_argument("--budget", type=int, help="prefill tokens a round (default: the largest #new-token in the log)")
    ap.add_argument("--page", type=int, metavar="N", help="prefix-cache page in tokens (default: the logs' Cache profile lines)")
    ap.add_argument("--request-cap", type=int, metavar="N", help="without --spans: prompt tokens a request takes a round, the "
                    "server's --long-prefill-token-threshold (default: the budget)")
    ap.add_argument("--join-passes", type=int, default=6, help="rank-join passes (default 6; stops when the sessions settle)")
    ap.add_argument("--join-budget", type=int, default=20000, help="search nodes a round in the rank join (default 20000)")
    ap.add_argument("--rows-out", metavar="CSV", help="also write one row per profiling request (TTFT_ROW_FIELDS)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    add_engine_args(ap)
    a = ap.parse_args(argv)
    if not 0 < a.tail_q < 1 or a.bin_s <= 0:
        ap.error("--tail-q needs a fraction between 0 and 1 and --bin-s a positive number")
    export, window, events, requests, _lines, page = _aiperf_request_logs(a)
    rows, notes = miss_requests(aiperf_request_records(export), requests, page)
    for n in notes:
        print("WARNING: " + n, file=sys.stderr)
    spans = span_events(a.spans) if a.spans else None
    res = ttft_parts(rows, events, spans, a.bin_s, a.tail_q, a.verify_rows, a.budget, a.join_passes, a.join_budget, window,
                     a.request_cap)
    res["notes"] = notes
    if a.rows_out:
        with open(a.rows_out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(TTFT_ROW_FIELDS)
            for r in rows:
                if r["counted"] and "ttft" in r:
                    w.writerow(["" if r.get(k) is None else r.get(k) for k in TTFT_ROW_FIELDS])
    print(json.dumps(res, indent=1, default=str) if a.json else render_ttft_parts(res))
    return 0


GATEWAY_SERIES = ("smg_worker_requests_total", "smg_worker_requests_active", "smg_worker_selection_total", "smg_workers_overloaded",
                  "smg_worker_state", "smg_worker_overload_fallback_total", "smg_worker_overload_shed_total",
                  "smg_worker_liveness_fallback_total")
GATEWAY_WORKER_RANK = re.compile(r'[^"]*@(\d+)')


def gateway_snapshot_time(path):
    """Epoch seconds of the UTC stamp in a snapshot file name (``metrics-20260101T003000Z.txt``)."""
    m = re.search(r"-(\d{8}T\d{6}Z)\.", os.path.basename(path))
    return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def gateway_snapshots(gdir):
    """The gateway's ``metrics-*.txt`` snapshots in ``gdir`` (sorted by name), one row each (serving/README.md, ``gateway-workers``);
    the lines are read one at a time by engine_logs.parse_prom_text."""
    import glob
    import engine_logs
    rows = []
    for f in sorted(glob.glob(os.path.join(gdir, "metrics-*.txt"))):
        row = {"t": gateway_snapshot_time(f), "file": os.path.basename(f), "requests_total": {}, "requests_active": {},
               "excluded": {}, "overloaded": None, "selection": {}, "fallback": 0, "shed": 0}
        for line in open(f, errors="replace"):
            if line.startswith("#") or not line.startswith(GATEWAY_SERIES):
                continue
            for (name, labels), val in engine_logs.parse_prom_text(line)[0].items():
                labels = dict(labels)
                w = GATEWAY_WORKER_RANK.fullmatch(labels.get("worker", ""))
                if name == "smg_worker_requests_total" and w:
                    row["requests_total"][w.group(1)] = val
                elif name == "smg_worker_requests_active" and w:
                    row["requests_active"][w.group(1)] = val
                elif name == "smg_worker_state" and w and val == 1 and labels.get("state") == "excluded":
                    row["excluded"][w.group(1)] = labels.get("reason", "")
                elif name == "smg_workers_overloaded":
                    row["overloaded"] = val
                elif name == "smg_worker_selection_total" and "policy" in labels:
                    row["selection"][labels["policy"]] = val
                elif name in ("smg_worker_overload_fallback_total", "smg_worker_liveness_fallback_total"):
                    row["fallback"] += val
                elif name == "smg_worker_overload_shed_total":
                    row["shed"] += val
        rows.append(row)
    return rows


def gateway_counter_at(rows, t, rank):
    """A rank's requests_total at epoch time ``t``: linear between the two snapshots that bracket it, None outside them."""
    pts = [(row["t"], row["requests_total"].get(rank)) for row in rows if row["requests_total"].get(rank) is not None]
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1
    return None


def gateway_workers(gdir, ws="", we=""):
    """gateway_snapshots of ``gdir`` and the window ``ws``..``we`` (times parse_time reads, kept as given) -> (result dict, text lines)."""
    rows = gateway_snapshots(gdir)
    ranks = sorted({r for row in rows for r in row["requests_total"]})
    out = ["snapshot UTC | " + " | ".join(f"rank{r} requests_total (active)" for r in ranks)
           + " | excluded | workers_overloaded | selection_total by policy | overload fallbacks, sheds"]
    for row in rows:
        t = dt.datetime.fromtimestamp(row["t"], dt.timezone.utc).strftime("%H:%M:%S")
        out.append(f"{t} | " + " | ".join(f"{row['requests_total'].get(r, '-')} ({row['requests_active'].get(r, '-')})" for r in ranks)
                   + f" | {row['excluded'] or '-'} | {row['overloaded']} | {row['selection']} | {row['fallback']}, {row['shed']}")
    res = {"ranks": ranks, "snapshots": rows, "window": {"start": ws, "end": we}}
    if rows and ws and we:
        t0, t1 = parse_time(ws), parse_time(we)
        win = {}
        for r in ranks:
            a, b = gateway_counter_at(rows, t0, r), gateway_counter_at(rows, t1, r)
            win[r] = None if a is None or b is None else round(b - a, 1)
        last = rows[-1]
        res["window_requests_interpolated"] = win
        res["last_snapshot_totals"] = last["requests_total"]
        every = int(rows[1]["t"] - rows[0]["t"]) if len(rows) > 1 else "?"
        out.append(f"profile window requests per rank, interpolated between the bracketing snapshots (approximate; snapshots every {every} s): {win}")
        out.append(f"last snapshot ({dt.datetime.fromtimestamp(last['t'], dt.timezone.utc).strftime('%H:%M:%S')} UTC) "
                   f"cumulative requests_total per rank: {last['requests_total']}")
    return res, out


# (engine, key, regex, mode): "first"/"last" keep that match's group 1, "all" every distinct group 1 with its count
# and first line. Lines are matched with ANSI colour codes removed, each carriage-return piece on its own.
STARTUP_RULES = [
    ("tokenspeed", "parallel_attention", r"^\[ts\]\s+Attention: (.*)$", "first"),
    ("tokenspeed", "parallel_moe", r"^\[ts\]\s+MoE\s+: (tp=\S+\s+ep=\S+\s+dp=\d+)", "first"),
    ("tokenspeed", "synthetic_acceptance", r"Synthetic acceptance length ([\d.]+) enabled", "first"),
    ("tokenspeed", "expert_placement", r"Expert placement: (.*)$", "first"),
    ("tokenspeed", "allreduce", r"one-shot all-reduce for group [^:]*: (.*?) \(", "first"),
    ("tokenspeed", "spec_verify_dp", r"Batch-DP spec-verify: (.*)$", "first"),
    ("tokenspeed", "draft_graph_overlap", r"- INFO - (Draft graph overlap .*?) \(", "first"),
    ("tokenspeed", "blas_tuned_solutions", r"Ignoring tuned BLAS solutions .*?(GEMMs use default solutions)", "first"),
    ("tokenspeed", "blas_running_stack",
     r"Ignoring tuned BLAS solutions .*?\{'HIPBLASLT_VERSION': \('[^']*', '([^']*)'\), 'HIP_VERSION': \('[^']*', '([^']*)'\), "
     r"'PT_VERSION': \('[^']*', '([^']*)'\)", "first"),
    ("tokenspeed", "warmup_prefill_tokens", r"Kernel startup warmup with (\d+) prefill tokens", "first"),
    ("tokenspeed", "decode_graph_batches", r"Capturing batches: \[([\d, ]+)\]", "last"),
    ("tokenspeed", "prefill_encoder_buckets", r"prefill breakable graph: captured encoder buckets \[([\d, ]+)\]", "last"),
    ("tokenspeed", "prefill_encoder_note", r"captured encoder buckets \[[\d, ]+\] \((.*?)\) \(", "last"),
    ("tokenspeed", "prefill_decoder_buckets", r"prefill breakable graph: captured decoder buckets \[([\d, ]+)\]", "last"),
    ("tokenspeed", "cuda_graph_memory_reserve_bytes", r"CUDA-graph memory reserve: (\d+) bytes", "last"),
    ("tokenspeed", "kv_cache_profile", r"Cache profile: (.*)$", "first"),
    ("tokenspeed", "single_request_limit", r"Single-request token limit: (.*?) \(", "first"),
    ("tokenspeed", "in_flight_depth", r"_host: serving .*in_flight_depth=(\d+)", "first"),
    ("tokenspeed", "prefill_gate", r"prefill delay gate on delay=(.*)$", "first"),
    ("tokenspeed", "sync_debug", r"(Data-plane sync debug armed \(\w+\))", "first"),
    ("tokenspeed", "warning", r"- WARNING - (.*?)(?: \([\w./]+:\d+\))?$", "all"),
    ("vllm", "version", r"version (\S+)$", "first"),
    ("vllm", "non_default_args", r"non-default args: (\{.*\})$", "first"),
    ("vllm", "compilation_mode", r"compilation_config=\{'mode': <CompilationMode\.(\w+)", "first"),
    ("vllm", "cudagraph_mode", r"'cudagraph_mode': <CUDAGraphMode\.(\w+)", "first"),
    ("vllm", "use_breakable_cudagraph", r"'use_breakable_cudagraph': (\w+)", "first"),
    ("vllm", "cudagraph_capture_sizes", r"'cudagraph_capture_sizes': \[([\d, ]+)\]", "first"),
    ("vllm", "prefill_cudagraph_capture_token_sizes", r"'prefill_cudagraph_capture_token_sizes': \[([\d, ]+)\]", "first"),
    ("vllm", "decode_cudagraph_capture_request_sizes", r"'decode_cudagraph_capture_request_sizes': \[([\d, ]+)\]",
     "first"),
    ("vllm", "cudagraph_decoder_replay", r"'cudagraph_decoder_replay': (\w+)", "first"),
    ("vllm", "decoder_replay_cudagraph_capture_sizes", r"'decoder_replay_cudagraph_capture_sizes': (\[[\d, ]*\])",
     "first"),
    ("vllm", "decoder_replay_trim_threshold", r"'decoder_replay_trim_threshold': (\d+)", "first"),
    ("vllm", "enable_prefix_caching", r"enable_prefix_caching=(\w+)", "first"),
    ("vllm", "chunked_prefill", r"(Chunked prefill is enabled with max_num_batched_tokens=\d+)", "first"),
    ("vllm", "async_scheduling", r"(Disabling NCCL for DP synchronization when using async scheduling)", "first"),
    ("vllm", "all2all", r"MoRI all2all: (\w+)", "first"),
    ("vllm", "allreduce", r"Using (\[[^\]]*\]) all-reduce backends .*for group '(?:dp|ep):0'", "first"),
    ("vllm", "expert_placement", r"amd_kernels expert placement \S*?([^/\s]+\.npz.*)$", "first"),
    ("vllm", "amd_kernels_routes", r"amd_kernels routes: (rope_insert.*)$", "first"),
    ("vllm", "fused_ep8", r"amd_kernels fused_ep8 (on .*|off for model\.layers\.\d+\.ffn\.experts: .*)$", "all"),
    ("vllm", "backend", r"utils\.py:\d+\]\s+((?:attention|linear)\s+\|\s+\d+\s+\|.*)$", "all"),
    ("vllm", "decoder_swa_bounded_replay", r"Decoder SWA bounded replay: (.*)$", "first"),
    ("vllm", "breakable_cudagraph", r"(Breakable CUDA graph enabled)", "first"),
    ("vllm", "dp_padding_sync", r"(Using CPU all reduce to synchronize DP padding between ranks)", "first"),
    ("vllm", "kv_cache_memory", r"Available KV cache memory: (.*)$", "first"),
    ("vllm", "kv_cache_tokens", r"GPU KV cache size: ([\d,]+ tokens)", "first"),
    ("vllm", "prefill_warmup", r"amd_kernels prefill warm-up: (.*)$", "first"),
    ("vllm", "graph_capture", r"(Graph capturing finished in .*)$", "first"),
    ("vllm", "warning", r"\bWARNING \d\d-\d\d [\d:]+ \[[\w./]+:\d+\] (.*)$", "all"),
]
STARTUP_RULE = ("each finding is one STARTUP_RULES row matched on the startup section (TokenSpeed: up to the first "
                "Prefill/Mix/Decode batch line; vLLM: every engine line, vllm-router's skipped), keeping the 1-based "
                "log line of the kept match (first/last) or of its first occurrence, and the match count")


def startup_findings(lines, engine):
    """[{key, value, line, count}] of STARTUP_RULES for one engine's log lines (an iterable of str), in first-seen
    order; a rule with several groups joins them with ' / '."""
    rules = [(k, re.compile(rx), mode) for e, k, rx, mode in STARTUP_RULES if e == engine]
    found, order = {}, []
    for n, raw in enumerate(lines, 1):
        if engine == "vllm" and "vllm_router_rs" in raw:
            continue
        if engine == "tokenspeed" and KIND_RE.search(raw) and parse_line(raw) is not None:
            break
        for piece in ANSI.sub("", raw.rstrip("\n")).split("\r"):
            for key, rx, mode in rules:
                m = rx.search(piece)
                if not m:
                    continue
                value = " / ".join(m.groups())
                if key == "warning" and "JIT compilation during inference" not in value:
                    value = re.sub(r"\b\d+(?:\.\d+)?\b", "N", value)
                slot = (key, value) if mode == "all" else (key, None)
                row = found.get(slot)
                if row is None:
                    found[slot] = {"key": key, "value": value, "line": n, "count": 1}
                    order.append(slot)
                    continue
                row["count"] += 1
                if mode == "last":
                    row.update(value=value, line=n)
    return [found[s] for s in order]


def startup_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py startup", description=STARTUP_RULE)
    ap.add_argument("log")
    ap.add_argument("--engine", choices=("tokenspeed", "vllm"), default="tokenspeed")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    # Split on "\n" only (bytes): a progress bar's carriage returns stay inside its line, so line numbers are grep -n's.
    with open(a.log, "rb") as fh:
        rows = startup_findings((b.decode("utf-8", "replace") for b in fh), a.engine)
    if a.json:
        json.dump({"rule": STARTUP_RULE, "engine": a.engine, "findings": rows}, sys.stdout, indent=1)
        print()
        return 0
    for r in rows:
        count = f" x{r['count']}" if r["count"] > 1 else ""
        print(f"{r['key']}: {r['value']}  [line {r['line']}{count}]")
    return 0


def gateway_workers_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py gateway-workers",
                                 description="the gateway's requests per attention-DP rank worker from its /metrics snapshots, per snapshot and "
                                 "interpolated over a window (definition: serving/README.md)")
    ap.add_argument("gateway_dir", metavar="GATEWAY_DIR", help="the directory of the gateway's metrics-YYYYmmddTHHMMSSZ.txt snapshots "
                    "(none or a missing directory: the header line only)")
    ap.add_argument("--window", default=",", metavar="START,END", help="times: ISO 8601 (UTC when it carries no offset) or epoch seconds "
                    "of the window to interpolate, e.g. prefix-share --json's window.start_utc,window.end_utc; either empty: no window rows")
    ap.add_argument("--json", action="store_true", help="print the result as JSON (json.dump indent 1, no trailing newline) instead of the text")
    ap.add_argument("--json-out", metavar="PATH", help="also write that JSON to PATH, the text still going to stdout")
    a = ap.parse_args(argv)
    if a.window.count(",") != 1:
        ap.error("--window needs START,END (either may be empty)")
    ws, we = a.window.split(",")
    res, lines = gateway_workers(a.gateway_dir, ws, we)
    if a.json_out:
        with open(a.json_out, "w") as fh:
            json.dump(res, fh, indent=1)
    if a.json:
        json.dump(res, sys.stdout, indent=1)
    else:
        print("\n".join(lines))
    return 0


# books: both engines' rounds at C=N set side by side, at equal work, priced and summed against the measured gap
BOOKS_RULE = (
    "books (batch_log.py books; inferred from measured records, an arithmetic split, not a measurement): one "
    "TokenSpeed run (an itl-budget --timeline --carried-view --aiperf --band --chunk-split --step-split --step-split-"
    "model both --out-json against the reference) and the reference vLLM run (vllm-steps --dp-steps --carried-view "
    "--acceptance --json; its itl-budget --aiperf --band --out-json), with request_times.py --json of both. "
    "(1) Per kind of engine round (decode-only; prompt-carrying = TokenSpeed's Mix and prefill-only rounds, vLLM's "
    "prompt DP steps): count, rate, rounds between (TokenSpeed: decode-only passes between extend passes; vLLM: DP "
    "steps a prompt DP step), seconds between, length mean/p50/p90/p99, seconds and share of the window, decode rows "
    "and prompt tokens summed over ranks (mean and row-weighted) and a rank (summed / ranks), the busiest rank's "
    "(mean) and busiest over average; time outside rounds, host gaps, tokens a step (acceptance) and the row-weighted "
    "lengths a decoding request sees. (2) Equal work: each kind's two round-level fits (on summed work and on the "
    "busiest rank's work) of each run, read at the reference's row-weighted x, with each fit's standard error there "
    "(rms sqrt(1/n + (x - mean x)^2 / Sxx), Sxx = R2 / (1 - R2) n rms^2 / b^2) and the difference's (both added in "
    "quadrature); and bin by bin (decode_bins / extend_bins of the carried views, the reference's passes as weights, "
    "bins with --min-passes or more on both sides): sum n_ref (median this - median ref) / sum n_ref and the "
    "reference's passes covered. (3) The pieces, in pooled ms per output token, from step_split's identity P = ((1 - "
    "s) LD + s LM) / k with the busiest-rank fits (STEP_SPLIT_MAX_RULE): per pass, with f this run's fit on the busiest "
    "rank's work x_max, phi = x_max / x_bar (x_bar = summed work / ranks), at equal work f(x_max,ref) - f_ref(x_max,ref); "
    "imbalance f(x_max) - f(phi_ref x_bar) = b (x_max - phi_ref x_bar); load b phi_ref (x_bar - x_bar_ref); each x "
    "(1 - s) / k (decode-only) or s / k (prompt-carrying). (a) decode-only at equal work; (b) prompt-carrying at "
    "equal work; (c) cadence and work a prompt-carrying round: the Mix row-share term and the prompt-carrying load; "
    "(d) the busiest-GPU imbalance, both kinds; (e) host gaps: this run's host-gap excess a token (inside the "
    "decode-only rest) less the reference's time outside steps a token; (f) other: the decode-only load (more rows "
    "in flight), acceptance, the fits' rests (less (e)) and each run's client-measured less server-rebuilt; (a)-(f) "
    "add up to the measured gap exactly, the remainder being (f)'s rests and client-against-server terms. ITL p90: "
    "the same pieces from BAND_SPLIT_RULE's terms, each pass-level value x the band's weight ((1 - s_b) / k_b, s_b / "
    "k_b, this run's band), the long-gap share term in (c), band selection, tokens a chunk and band offset in (f). "
    "Priced: total tok/s/GPU by request_times.py's STEER_RULE at this run (the ratio if the pooled ms per output "
    "token were lower by the piece; open loop at this run's workload, closed loop with the --steer-fit hours' "
    "workload), P90 interactivity as 1000 / (ITL p90 - piece) over 1000 / ITL p90. (4) Models: each run's rounds "
    "(count x length a kind) rebuilt into its window and pooled ms per output token against the measured; the P90 "
    "model ITL p90 = ((1 - s r_s) LD r_S + s r_s LM r_L) / (k r_k) + offset from the server's row-weighted lengths "
    "LD, LM, Mix row share s and acceptance k, with the band selection ratios r (the band's over every gap's, chunk_split's pooled terms: short "
    "and long gap, long-gap share, tokens a chunk) and offset (ITL p90 less the band mean) of the run itself and of the "
    "other engine, and without selection (r = 1, offset 0). (5) The gap in each score against the rungs: P90 "
    "interactivity this / reference, total tok/s/GPU this / reference with a side's total moved to an hour by each "
    "--side-hour estimate (hours' mean total over sides' mean, one build) and by the steering model's closed loop.")


def _fit_se(f, x0):
    """Standard error of a _fit_resid line's mean at x0 (BOOKS_RULE)."""
    n, b, r2, rms, xm = f.get("n"), f.get("b"), f.get("r2"), f.get("rms"), f.get("x_mean")
    if not n or b in (None, 0) or r2 is None or rms is None or r2 >= 1 or r2 <= 0:
        return None
    sxx = r2 / (1 - r2) * n * rms ** 2 / b ** 2
    return rms * math.sqrt(1 / n + (x0 - xm) ** 2 / sxx)


def _at(f, x):
    return f["a"] + f["b"] * x


def _audit_fit(rows, fit, cutoff):
    """Split row-weighted error of an unweighted line into retained covariance and excluded passes."""
    if fit["b"] is None:
        raise ValueError("pool-audit needs a nondegenerate fit for each kind")
    inside = [(r, ms - _at(fit, x)) for r, x, ms in rows if ms < cutoff]
    outside = [(r, ms - _at(fit, x)) for r, x, ms in rows if ms >= cutoff]
    n = len(inside)
    total = sum(r for r, _, _ in rows)
    if not total or not n or n != fit["n"]:
        raise ValueError("pool-audit: empty or mismatched fit sample")
    mean = sum(r for r, _ in inside) / n
    return {"rows": total, "retained": n, "excluded": len(outside),
            "retained_mean_ms": mean * sum(e for _, e in inside) / total,
            "covariance_ms": sum((r - mean) * e for r, e in inside) / total,
            "excluded_ms": sum(r * e for r, e in outside) / total}


def _audit_replay(records, passes, forced, chunks=False, band=None, *, validate=False):
    """Start at the server boundary nearest first token. No observed decode times enter the estimate.
    With validate, compare measured and predicted ITL on covered requests, count assignments beyond
    scheduled rows and bound P90 with missed requests restored (None for an unbounded upper end).
    """
    ts = [p[0] for p in passes]
    sums = [0.]
    prompt_ms = [0.]
    counts = [0]
    for _, prompt, _, _, ms in passes:
        sums.append(sums[-1] + ms)
        prompt_ms.append(prompt_ms[-1] + (ms if prompt else 0))
        counts.append(counts[-1] + int(prompt))
    tok = ms_total = skipped = steps = interrupts = mixed_ms = 0
    itls, parts = [], []
    if validate:
        actual, missed = [], []
        occupancy = [0] * (len(ts) + 1)
    for r in records:
        count = r["osl"] - 1
        n = len(r["icl_ms"]) if chunks else math.ceil(count / forced)
        t = r["start"] + r["ttft_s"]
        i = bisect.bisect_left(ts, t)
        if i and (i == len(ts) or t - ts[i - 1] <= ts[i] - t):
            i -= 1
        if not n or i + n > len(ts):
            skipped += 1
            if validate:
                missed.append((count, n, len(ts) - i, t, r.get("itl_ms")))
            continue
        if validate:
            actual.append(r.get("itl_ms"))
            occupancy[i] += 1
            occupancy[i + n] -= 1
        ms = sums[i + n] - sums[i]
        ms_total += ms
        steps += n
        m, mix = counts[i + n] - counts[i], prompt_ms[i + n] - prompt_ms[i]
        interrupts += m
        mixed_ms += mix
        tok += count
        itls.append(ms / count)
        if band:
            parts.append(((n - m) / count, (ms - mix) / count, m / count, mix / count))
    out = {"skipped": skipped, "requests": len(itls), "tokens": tok, "ms": ms_total,
           "passes": steps, "interruptions": interrupts, "prompt_ms": mixed_ms,
           "pooled_ms": ms_total / tok if tok else None, "p90_ms": percentile(itls, .9)}
    if band:
        if not itls or not 0 <= band[0] < .9 < band[1] <= 1:
            raise ValueError("replay band must bracket p90 on a nonempty sample")
        lo, hi = (percentile(itls, q) for q in band)
        selected = [p for p, itl in zip(parts, itls) if lo <= itl <= hi]
        if not selected:
            raise ValueError("empty replay band")
        d, ld, m, lm = (statistics.mean(col) for col in zip(*selected))
        out["band"] = band
        out["tail"] = {"requests": len(selected), "decode": {"steps_per_token": d, "ms_per_token": ld},
                       "prompt": {"steps_per_token": m, "ms_per_token": lm}, "offset_ms": out["p90_ms"] - ld - lm}
        out["pooled"] = {"decode": {"steps_per_token": (steps - interrupts) / tok,
                                    "ms_per_token": (ms_total - mixed_ms) / tok},
                         "prompt": {"steps_per_token": interrupts / tok, "ms_per_token": mixed_ms / tok},
                         "offset_ms": 0.}
    if validate:
        if not actual or not all(x is not None and x > 0 and math.isfinite(x) for x in actual):
            raise ValueError("replay validation needs positive measured ITLs on covered requests")
        from itertools import accumulate
        excess = [n - p[2] for n, p in zip(accumulate(occupancy), passes)]
        errors = [abs(a - b) for a, b in zip(actual, itls)]
        qs = (.1, .5, .89, .9, .91, .95, .99)
        out["validation"] = check = {
            "quantiles": list(qs), "actual_ms": [percentile(actual, q) for q in qs],
            "predicted_ms": [percentile(itls, q) for q in qs],
            "absolute_sum": sum(errors), "absolute_p99": percentile(errors, .99),
            "excess_rounds": sum(x > 0 for x in excess), "excess_rows": sum(max(x, 0) for x in excess),
            "missed_tokens": sum(x[0] for x in missed), "first_miss": next(iter(missed), None),
            "p90_bounds": [percentile(itls + skipped * [0.], .9),
                           None if math.ceil(.9 * (len(itls) + skipped - 1)) >= len(itls)
                           else percentile(itls + skipped * [max(itls)], .9)]}
        if band:
            left, right = (percentile(actual, q) for q in band)
            measured = [i for i, x in enumerate(actual) if left <= x <= right]
            if not measured:
                raise ValueError("empty measured band")
            check.update(actual_band=len(measured), overlap=sum(lo <= itls[i] <= hi for i in measured),
                         observed_mean_ms=statistics.mean(actual[i] for i in measured),
                         parts_on_actual=[statistics.mean(col) for col in zip(*(parts[i] for i in measured))])
    return out


def pool_audit(records, passes, window, client, fits, limits, acceptance, forced, counter, vllm=False, band=None,
               *, validate=False):
    """Audit a step book. Passes are (start, prompt, rows, busiest work, ms), sorted by start.
    window is the scheduled interval, client the successful requests' span. vLLM fits the client span,
    TokenSpeed the scheduled span."""
    if not all(math.isfinite(k) and k > 0 for k in (acceptance, forced, counter)):
        raise ValueError("pool-audit needs positive token rates")
    dec = [r for r in records if r["osl"] > 1]
    tokens = sum(r["osl"] - 1 for r in dec)
    gaps = sum(len(r["icl_ms"]) for r in dec)
    if not tokens or not gaps:
        raise ValueError("pool-audit needs decode tokens and chunk records")
    end = window[1]
    secs = [r["end"] - (r["start"] + r["ttft_s"]) for r in dec]
    drain = sum(max(0, min(d, r["end"] - end)) for r, d in zip(dec, secs))
    out = {"requests": len(records), "decode_requests": len(dec), "tokens": tokens, "gaps": gaps,
           "output": sum(r["osl"] for r in records), "client_s": client[1] - client[0],
           "decode_s": sum(secs), "decode_in_drain_s": drain, "ended_in_drain": sum(r["end"] > end for r in dec),
           "ms_per_decode_token": 1000 * sum(secs) / tokens,
           "ms_including_first": 1000 * sum(secs) / (tokens + len(dec)),
           "rates": {"book": acceptance, "forced": forced, "counter": counter, "chunk": tokens / gaps}}
    core = [p for p in passes if window[0] <= p[0] < end]
    full = [p for p in passes if client[0] <= p[0] < client[1]]
    for key, ps in (("profile", core), ("client", full)):
        rows = sum(p[2] for p in ps)
        if not rows:
            raise ValueError(f"pool-audit: no decode rows in {key} window")
        row_ms = sum(p[2] * p[4] for p in ps)
        out[key] = {"rows": rows, "row_ms": row_ms, "passes": len(ps), "tokens_per_row": tokens / rows,
                    "pooled_ms": {k: row_ms / rows / v for k, v in out["rates"].items()}}
    book = full if vllm else core
    out["fits"] = {kind: _audit_fit([(r, x, ms) for _, pr, r, x, ms in book if pr == prompt],
                                    fits[kind], limits[kind]) for kind, prompt in (("decode", False), ("prompt", True))}
    # TokenSpeed timestamps dispatch. Its timed interval starts at the next dispatch.
    replay = full if vllm else [(b[0], *a[1:]) for a, b in zip(full, full[ROUND_LAG:])]
    out["forced_replay"] = _audit_replay(dec, replay, forced, band=band, validate=validate)
    out["chunk_replay"] = _audit_replay(dec, replay, forced, chunks=True, validate=validate)
    return out


def pool_audit_main(argv):
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py pool-audit", description="Compare step and client clocks, "
                                 "token denominators, fit selection and replay from first token.")
    ap.add_argument("log", help="TokenSpeed batch log or vllm-step log of the --steps run")
    ap.add_argument("--steps", required=True, help="itl-budget --timeline --carried-view or vllm-steps "
                    "--dp-steps --window-from-aiperf --acceptance JSON")
    ap.add_argument("--aiperf", required=True, help="profile_export.jsonl of that run")
    ap.add_argument("--window", required=True, help="scheduled profile START,END before drain")
    ap.add_argument("--forced", required=True, type=float, help="configured synthetic tokens per verification")
    ap.add_argument("--counter", required=True, type=float, help="server counter tokens per verification")
    ap.add_argument("--band", type=float, nargs=2, metavar=("LO", "HI"),
                    help="also the replayed per-kind exposures in a quantile band around p90 for books --pool-audits")
    ap.add_argument("--validate-replay", action="store_true",
                    help="check forced and chunk replay against measured ITL per covered request, scheduled rows "
                         "and p90 bounds for skipped requests. With --band, check forced replay selection too")
    ap.add_argument("--peer-tol-ms", type=float, default=20.)
    a = ap.parse_args(argv)
    _, start, end = closed_window(ap, "profile=" + a.window)
    with open(a.steps) as fh:
        steps = json.load(fh)
    records = aiperf_chunk_records(a.aiperf)
    if not records:
        ap.error("no timed profiling records")
    client = min(r["start"] for r in records), max(r["end"] for r in records)
    vllm = "dp_steps" in steps
    if vllm:
        dp = steps["dp_steps"]
        with open(a.log, errors="replace") as fh:
            raw, _, _ = parse_vllm_steps(fh)
        index_ranks = len(dp["engines"]) if "index_audit" in dp else None
        _, _, rows, *audit = _vllm_dp_rows(raw, steps["start"], steps["end"], index_ranks=index_ranks)
        if audit and audit[0] != dp["index_audit"]:
            ap.error("log and step JSON disagree on timer index audit")
        passes = [(r["first_start"], r["kind"] == "prompt", r["sum_rows"],
                   r["max_ctx"] if r["kind"] == "prompt" else r["max_rows"], r["mean_ms"])
                  for r in rows if r["kind"] != "idle"]
        base = dp["row_weighted_dp_steps"]
        acceptance, expected = base["per_token"]["acceptance"], base["all"]["rows"]
        fits, limits = dp["fits"], dp
    else:
        apply_record_time_zone(a, [a.log])
        tl = steps["timeline"]
        rec = tl["reconciliation"]
        acceptance, expected = rec["acceptance"], rec["decode_rows_summed"]
        fits, limits = tl["summary"]["fits"], tl["summary"]["carried_view"]
        passes = []
        for r in dp_rounds(load_events([a.log]), a.peer_tol_ms / 1000):
            if r["ms"] is None:
                continue
            lines = r["lines"].values()
            prompt = any(e["kind"] != "Decode" for e in lines)
            work = [line_prompt_tokens(e, tl["verify_rows"]) if prompt else line_decode_rows(e) for e in lines]
            passes.append((r["ts"], prompt, sum(map(line_decode_rows, lines)), max(work), r["ms"]))
    result = pool_audit(records, passes, (start, end), client,
                        {"decode": fits["decode_by_max_rows"],
                         "prompt": fits["prompt_by_max_tokens" if vllm else "extend_by_max_tokens"]},
                        {"decode": limits["decode_fit_max_ms"] or limits["fit_max_ms"], "prompt": limits["fit_max_ms"]},
                        acceptance, a.forced, a.counter, vllm, a.band, validate=a.validate_replay)
    if vllm and audit:
        result["index_audit"] = audit[0]
    if result["client" if vllm else "profile"]["rows"] != expected:
        ap.error("log, window and step JSON disagree on rows")
    print(json.dumps(result, indent=2))
    return 0


def _bins_equal_work(this_bins, ref_bins, min_passes):
    tb = {(b["lo"], b["hi"]): b for b in this_bins}
    num = den = cov = tot = 0.0
    used = []
    for b in ref_bins:
        tot += b["passes"]
        t = tb.get((b["lo"], b["hi"]))
        if t is None or t["passes"] < min_passes or b["passes"] < min_passes:
            continue
        d = t["ms_p50"] - b["ms_p50"]
        num += b["passes"] * d
        den += b["passes"]
        used.append({"lo": b["lo"], "hi": b["hi"], "ref_passes": b["passes"], "this_passes": t["passes"],
                     "ref_ms_p50": b["ms_p50"], "this_ms_p50": t["ms_p50"], "diff_ms": d})
    return {"weighted_diff_ms": num / den if den else None, "ref_passes_covered": den / tot if tot else None,
            "bins": used}


def books_rounds_ts(it):
    """BOOKS_RULE (1) for a TokenSpeed itl-budget --timeline --carried-view result."""
    tl = it["timeline"]
    su = tl["summary"]
    rec = tl["reconciliation"]
    n = len(su["ranks"])
    kd, km, kp = su["kinds"]["decode-only"], su["kinds"]["mix"], su["kinds"]["prefill-only"]
    cv = su["carried_view"]
    cr = su["carried"]
    win = su["window_s"]
    ext_n = km["n"] + kp["n"]
    ext_s = km["s"] + kp["s"]
    pt = cr["mix"]
    dec = cr["decode-only"]
    ss = (it.get("step_split") or [{}])[0]
    ld = next((t["this"] for t in ss.get("terms", []) if t["term"] == "decode_only_length"), None)
    lm = next((t["this"] for t in ss.get("terms", []) if t["term"] == "mix_length"), None)
    s_rows = next((t["this"] for t in ss.get("terms", []) if t["term"] == "mix_row_share"), None)
    return {
        "engine": "tokenspeed", "window_s": win, "ranks": n,
        "decode_only": {
            "n": kd["n"], "per_s": kd["per_s"], "ms": {k: kd[k] for k in ("mean", "p50", "p90", "p99")}, "s": kd["s"],
            "share": kd["share"], "rows_sum_mean": dec["decode_rows_sum"]["mean"],
            "rows_sum_row_weighted": cv["rows"]["decode-only"]["row_weighted"],
            "rows_rank_mean": dec["decode_rows_sum"]["mean"] / n, "rows_busiest_mean": cv["balance"]["mean_max_rows"],
            "rows_busiest_over_avg": cv["balance"]["max_over_mean"],
            "rows_busiest_row_weighted": dec.get("decode_rows_max_row_weighted")},
        "prompt_carrying": {
            "n": ext_n, "mix_n": km["n"], "prefill_only_n": kp["n"], "per_s": ext_n / win,
            "decode_only_between_mean": su["cadence"]["decode_only_between"]["mean"],
            "seconds_between_mean": su["cadence"]["seconds_between"]["mean"],
            "ms": {k: km[k] for k in ("mean", "p50", "p90", "p99")}, "ms_mean_all": 1e3 * ext_s / ext_n, "s": ext_s,
            "share": ext_s / win, "prompt_tokens_sum_mean": cv["extend"]["tokens_plain_mean"],
            "prompt_tokens_sum_row_weighted": cv["extend"]["tokens_row_weighted"],
            "prompt_tokens_rank_mean": cv["extend"]["tokens_plain_mean"] / n,
            "prompt_tokens_busiest_mean": cv["extend"]["tokens_max_rank_plain_mean"],
            "prompt_tokens_busiest_over_avg": cv["extend"]["tokens_max_rank_plain_mean"] / (cv["extend"]["tokens_plain_mean"] / n),
            "prompt_tokens_per_s": cv["extend"]["prompt_tokens_per_s"],
            "rows_sum_mean": pt["decode_rows_sum"]["mean"], "rows_busiest_mean": pt["decode_rows_max_rank"]["mean"],
            "rows_busiest_over_avg": pt["decode_rows_max_rank"]["mean"] / (pt["decode_rows_sum"]["mean"] / n)},
        "outside_rounds_s": su["outside_rounds_s"], "outside_share": su["outside_rounds_s"] / win,
        "host_gaps": su["host_gaps"], "tokens_a_step": rec["acceptance"], "tokens_a_step_source": rec["acceptance_source"],
        "seen": {"LD_ms": ld, "LM_ms": lm, "mix_row_share": s_rows},
        "rebuilt_pooled_ms": rec["predicted_pooled_ms_per_token"], "measured_pooled_ms": rec["measured_pooled_ms_per_token"],
        "parts_ms_per_token": rec["parts_ms_per_token"], "imbalance_estimate_ms_per_token": rec["imbalance_ms_per_token"]}


def books_rounds_vllm(st):
    """BOOKS_RULE (1) for a vLLM vllm-steps --dp-steps --carried-view --acceptance result."""
    dp = st["dp_steps"]
    win = st["seconds"]
    n = len(st["ranks"])
    kp, kd = dp["kinds"]["prompt"], dp["kinds"]["decode_only"]
    cv = dp["carried_view"]
    rw = dp["row_weighted_dp_steps"]
    in_steps = sum(dp["kinds"][k]["s"] for k in dp["kinds"])
    return {
        "engine": "vllm", "window_s": win, "ranks": n,
        "decode_only": {
            "n": kd["steps"], "per_s": kd["per_s"], "ms": {k: kd["max_ms"][k] for k in ("mean", "p50", "p90", "p99")},
            "s": kd["s"], "share": kd["s"] / win, "rows_sum_mean": kd["sum_decode_rows"]["mean"],
            "rows_sum_row_weighted": kd["sum_decode_rows_row_weighted"], "rows_rank_mean": kd["sum_decode_rows"]["mean"] / n,
            "rows_busiest_mean": kd["max_decode_rows"]["mean"], "rows_busiest_over_avg": cv["balance"]["max_over_mean"],
            "rows_busiest_row_weighted": kd["max_decode_rows_row_weighted"]},
        "prompt_carrying": {
            "n": kp["steps"], "per_s": kp["per_s"],
            "decode_only_between_mean": kd["steps"] / kp["steps"], "seconds_between_mean": cv["extend"]["seconds_between"]["mean"],
            "ms": {k: kp["max_ms"][k] for k in ("mean", "p50", "p90", "p99")}, "ms_mean_all": kp["max_ms"]["mean"],
            "s": kp["s"], "share": kp["s"] / win, "prompt_tokens_sum_mean": kp["sum_prompt_tokens"]["mean"],
            "prompt_tokens_sum_row_weighted": kp["sum_prompt_tokens_row_weighted"],
            "prompt_tokens_rank_mean": kp["sum_prompt_tokens"]["mean"] / n,
            "prompt_tokens_busiest_mean": kp["max_prompt_tokens"]["mean"],
            "prompt_tokens_busiest_over_avg": kp["max_prompt_tokens"]["mean"] / (kp["sum_prompt_tokens"]["mean"] / n),
            "prompt_tokens_per_s": cv["extend"]["prompt_tokens_per_s"],
            "rows_sum_mean": kp["sum_decode_rows"]["mean"], "rows_busiest_mean": kp["max_decode_rows"]["mean"],
            "rows_busiest_over_avg": kp["max_decode_rows"]["mean"] / (kp["sum_decode_rows"]["mean"] / n)},
        "outside_rounds_s": win - in_steps, "outside_share": (win - in_steps) / win,
        "host_gaps": None, "tokens_a_step": rw["per_token"]["acceptance"], "tokens_a_step_source": "--acceptance",
        "seen": {"LD_ms": rw["decode_only"]["ms"], "LM_ms": rw["prompt"]["ms"], "mix_row_share": rw["prompt"]["row_share"]},
        "rebuilt_pooled_ms": rw["per_token"]["ms_per_token"], "measured_pooled_ms": None,
        "parts_ms_per_token": {"prompt": rw["per_token"]["prompt_part"], "decode-only": rw["per_token"]["decode_only_part"]},
        "imbalance_estimate_ms_per_token": None,
        "counts_x_lengths_s": {"prompt": kp["steps"] * kp["mean_ms"]["mean"] / 1e3,
                               "decode_only": kd["steps"] * kd["mean_ms"]["mean"] / 1e3,
                               **({"dummy": dp["kinds"]["idle"]["s"]} if dp["kinds"].get("idle", {}).get("s") else {})}}


def books_equal_work(it, st, min_passes=30):
    """BOOKS_RULE (2): each kind at the reference's row-weighted work, by fits (sum and busiest) and by bins."""
    tf = it["timeline"]["summary"]["fits"]
    rf = st["dp_steps"]["fits"]
    tcv = it["timeline"]["summary"]["carried_view"]
    rcv = st["dp_steps"]["carried_view"]
    rk = st["dp_steps"]["kinds"]
    xs = {("decode", "sum"): (rk["decode_only"]["sum_decode_rows_row_weighted"], "decode_by_sum_rows", "decode_by_sum_rows"),
          ("decode", "max"): (rk["decode_only"]["max_decode_rows_row_weighted"], "decode_by_max_rows", "decode_by_max_rows"),
          ("prompt", "sum"): (rk["prompt"]["sum_prompt_tokens_row_weighted"], "extend_by_sum_tokens", "prompt_by_sum_tokens"),
          ("prompt", "max"): (rk["prompt"]["max_prompt_tokens_row_weighted"], "extend_by_max_tokens", "prompt_by_max_tokens")}
    out = []
    for (kind, model), (x, tk, rkey) in xs.items():
        ft, fr = tf[tk], rf[rkey]
        yt, yr = _at(ft, x), _at(fr, x)
        set_, ser = _fit_se(ft, x), _fit_se(fr, x)
        out.append({"kind": kind, "model": model, "x_ref": x, "this_fit": ft, "ref_fit": fr, "this_at_x_ms": yt,
                    "ref_at_x_ms": yr, "diff_ms": yt - yr, "this_se_ms": set_, "ref_se_ms": ser,
                    "diff_se_ms": math.sqrt(set_ ** 2 + ser ** 2) if set_ is not None and ser is not None else None})
    bins = {"decode_sum_rows": _bins_equal_work(tcv.get("decode_bins", {}).get("sum_rows", []),
                                                rcv.get("decode_bins", {}).get("sum_rows", []), min_passes),
            "decode_max_rows": _bins_equal_work(tcv.get("decode_bins", {}).get("max_rows", []),
                                                rcv.get("decode_bins", {}).get("max_rows", []), min_passes),
            "prompt_sum_tokens": _bins_equal_work(tcv["extend_bins"]["sum_tokens"], rcv["extend_bins"]["sum_tokens"],
                                                  min_passes),
            "prompt_max_tokens": _bins_equal_work(tcv["extend_bins"]["max_tokens"], rcv["extend_bins"]["max_tokens"],
                                                  min_passes)}
    return {"fits": out, "bins": bins, "min_passes": min_passes}


def books_pieces(it, st, this_rt, ref_rt):
    """BOOKS_RULE (3): the pieces (a)-(f) in pooled ms per output token and in ms of ITL p90."""
    ssx = next(x for x in it["step_split_max"])
    ss = next(x for x in it["step_split"])
    terms = {t["term"]: t for t in ssx["terms"]}
    n = len(it["timeline"]["summary"]["ranks"])
    nr = len(st["ranks"])
    rk = st["dp_steps"]["kinds"]
    tcr = it["timeline"]["summary"]["carried"]
    rec = it["timeline"]["reconciliation"]
    s, k = terms["mix_row_share"]["this"], rec["acceptance"]
    w = {"decode": (1 - s) / k, "prompt": s / k}
    per_pass = {}
    for kind, tname, xbar_this, xbar_ref in (
            ("decode", "decode_only_length", terms["decode_only_length"]["x_this"], None),
            ("prompt", "mix_length", terms["mix_length"]["x_this"], None)):
        t = terms[tname]
        b = t["fit_this"][1]
        xmax_this, xmax_ref = t["x_this"], t["x_ref"]
        if kind == "decode":
            xb_this = it["timeline"]["summary"]["carried_view"]["rows"]["decode-only"]["row_weighted"] / n
            xb_ref = rk["decode_only"]["sum_decode_rows_row_weighted"] / nr
        else:
            xb_this = tcr["mix"]["prompt_tokens_sum_row_weighted"] / n
            xb_ref = rk["prompt"]["sum_prompt_tokens_row_weighted"] / nr
        phi_this, phi_ref = xmax_this / xb_this, xmax_ref / xb_ref
        eq = t["equal_work_ms_a_pass"]
        imb = b * (xmax_this - phi_ref * xb_this)
        load = b * phi_ref * (xb_this - xb_ref)
        rest = t["ms_per_token"] / w[kind] - eq - imb - load
        per_pass[kind] = {"term_ms_per_token": t["ms_per_token"], "equal_work": eq, "imbalance": imb, "load": load,
                          "rest": rest, "phi_this": phi_this, "phi_ref": phi_ref, "x_bar_this": xb_this,
                          "x_bar_ref": xb_ref, "x_max_this": xmax_this, "x_max_ref": xmax_ref, "b_this": b}
    hg = rec["host_gap_excess_ms_per_token"]
    ref_out = ss.get("ref_outside_steps_share_mean") or 0.0
    ref_meas = ref_rt["throughput_terms"]["pooled_ms_per_token"]
    this_meas = this_rt["throughput_terms"]["pooled_ms_per_token"]
    ref_rebuilt = ssx["ref_rebuilt_ms"]
    this_rebuilt = ssx["this_rebuilt_ms"]
    # the reference's time outside steps a token: its outside share x its pooled ms per token
    e_ref = ref_out * ref_rebuilt
    pd, pp = per_pass["decode"], per_pass["prompt"]
    P = {"a_decode_only_equal_work": w["decode"] * pd["equal_work"],
         "b_prompt_carrying_equal_work": w["prompt"] * pp["equal_work"],
         "c_cadence_mix_row_share": terms["mix_row_share"]["ms_per_token"],
         "c_prompt_work_a_round": w["prompt"] * pp["load"],
         "d_imbalance_decode_only": w["decode"] * pd["imbalance"],
         "d_imbalance_prompt_carrying": w["prompt"] * pp["imbalance"],
         "e_host_gaps_and_outside": hg - e_ref,
         "f_decode_rows_carried": w["decode"] * pd["load"],
         "f_acceptance": terms["acceptance"]["ms_per_token"],
         "f_rests": w["decode"] * pd["rest"] + w["prompt"] * pp["rest"] - hg + e_ref,
         "f_client_against_server": (this_meas - this_rebuilt) - (ref_meas - ref_rebuilt)}
    total = sum(P.values())
    gap = this_meas - ref_meas
    named = sum(v for kk, v in P.items() if kk not in ("f_rests", "f_client_against_server"))
    # ITL p90 pieces from the band split
    bs = it["chunk_split"]["band_split"]
    bterms = {t["term"]: t for t in bs["terms"]}
    sb, kb = bs["this_s"], bs["this_k"]
    wb = {"decode": (1 - sb) / kb, "prompt": sb / kb}
    lpm = next(x for x in bs["length_parts"] if x["model"] == "max")
    sel = {"decode": lpm["short_gap_length"]["band_selection"], "prompt": lpm["long_gap_length"]["band_selection"]}
    Q = {"a_decode_only_equal_work": wb["decode"] * pd["equal_work"],
         "b_prompt_carrying_equal_work": wb["prompt"] * pp["equal_work"],
         "c_cadence_long_gap_share": bterms["long_gap_share"]["ms"],
         "c_prompt_work_a_round": wb["prompt"] * pp["load"],
         "d_imbalance_decode_only": wb["decode"] * pd["imbalance"],
         "d_imbalance_prompt_carrying": wb["prompt"] * pp["imbalance"],
         "e_host_gaps_and_outside": 0.0,
         "f_decode_rows_carried": wb["decode"] * pd["load"],
         "f_band_selection": sel["decode"] + sel["prompt"],
         "f_tokens_a_chunk_and_offset": bterms["tokens_per_chunk"]["ms"] + bterms["band_offset"]["ms"] + bterms["tail"]["ms"]}
    Q["f_rests"] = bs["difference_ms"] - sum(Q.values())
    p90_this, p90_ref = bs["this_p90_ms"], bs["ref_p90_ms"]
    return {"pooled": {"pieces": P, "sum": total, "measured_gap": gap, "named_sum": named,
                       "remainder": gap - named, "this_measured": this_meas, "ref_measured": ref_meas,
                       "this_rebuilt": this_rebuilt, "ref_rebuilt": ref_rebuilt},
            "p90": {"pieces": Q, "sum": sum(Q.values()), "measured_gap": bs["difference_ms"],
                    "named_sum": sum(v for kk, v in Q.items() if kk not in ("f_rests", "f_band_selection",
                                                                              "f_tokens_a_chunk_and_offset")),
                    "this_p90_ms": p90_this, "ref_p90_ms": p90_ref},
            "per_pass": per_pass, "weights": {"pooled": w, "p90_band": wb}}


def books_p90_model(rounds, band, pooled_terms, other=None):
    """BOOKS_RULE (4): the P90 model of one run from its server pieces and a band's selection. pooled_terms: the
    client's gap terms over every gap (chunk_split's: short_gap_length, long_gap_length, long_gap_share,
    tokens_per_chunk), the token-weighted counterparts of the server's row-weighted lengths; other: (band,
    pooled_terms) of the other engine."""
    sn = rounds["seen"]
    ld, lm, s, k = sn["LD_ms"], sn["LM_ms"], sn["mix_row_share"], rounds["tokens_a_step"]
    pooled = ((1 - s) * ld + s * lm) / k

    def sel(b, pt):
        bb = b["band"]["terms"]
        band_mean = b["band"]["gap_itl_mean_ms"] if "gap_itl_mean_ms" in b["band"] else b["band"]["itl_mean_ms"]
        return {"r_S": bb["short_gap_ms"] / pt["short_gap_length"], "r_L": bb["long_gap_ms"] / pt["long_gap_length"],
                "r_s": bb["s"] / pt["long_gap_share"], "r_k": bb["tokens_per_chunk"] / pt["tokens_per_chunk"],
                "offset_ms": b["itl_p90_ms"] - band_mean}

    def pred(r):
        ss = s * r["r_s"]
        return ((1 - ss) * ld * r["r_S"] + ss * lm * r["r_L"]) / (k * r["r_k"]) + r["offset_ms"]
    own = sel(band, pooled_terms)
    out = {"LD_ms": ld, "LM_ms": lm, "s": s, "k": k, "pooled_model_ms": pooled, "measured_p90_ms": band["itl_p90_ms"],
           "measured_itl_mean_ms": band["all"]["itl_mean_ms"], "own_selection": own,
           "p90_own_selection_ms": pred(own),
           "p90_no_selection_ms": pred({"r_S": 1, "r_L": 1, "r_s": 1, "r_k": 1, "offset_ms": 0.0})}
    if other is not None:
        oth = sel(*other)
        out["other_selection"] = oth
        out["p90_other_selection_ms"] = pred(oth)
    for kk in ("p90_own_selection_ms", "p90_no_selection_ms", "p90_other_selection_ms"):
        if kk in out:
            out[kk.replace("_ms", "_error")] = out[kk] / band["itl_p90_ms"] - 1
    return out


def _load_request_times_module():
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "serving", "request_times.py")
    spec = importlib.util.spec_from_file_location("request_times_for_books", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def books(it, st, ref_itl, rt, this_label, ref_label, steer_fit_labels=(), side_hours=(), this_is_side=True,
          rungs=None, spreads=(), min_passes=30, reads=(), even_spread=None, even_ref=None):
    """BOOKS_RULE over one TokenSpeed run against the reference; even_spread {engine: --spread group name} and
    even_ref (a request_times label) as BOOKS_EVEN_RULE takes them."""
    if rungs is None:
        raise ValueError("books needs rungs")
    recs = {r["label"]: r for r in rt["inputs"]}
    read_rows = []
    for lab in reads or (this_label, ref_label):
        r = recs[lab]
        read_rows.append({"label": lab, "total_tput_per_gpu": r.get("total_tput_per_gpu"),
                          "output_tput_per_gpu": r.get("output_tput_per_gpu"), "intvty_p90": r.get("intvty_p90"),
                          "pooled_ms_per_token": r["throughput_terms"]["pooled_ms_per_token"],
                          "request_time_mean_s": r["request_time_mean_s"], "ttft_mean_s": r["ttft_mean_s"],
                          "ttft_p50_s": r.get("ttft_p50_s"), "ttft_p90_s": r.get("ttft_p90_s"),
                          "requests": r["requests"], "span_s": r["span_s"], "requests_per_s": r["requests_per_s"]})
    tr, rr = recs[this_label], recs[ref_label]
    rounds = {this_label: books_rounds_ts(it), ref_label: books_rounds_vllm(st)}
    rounds[ref_label]["measured_pooled_ms"] = rr["throughput_terms"]["pooled_ms_per_token"]
    eqw = books_equal_work(it, st, min_passes)
    pieces = books_pieces(it, st, tr, rr)
    ref_band = ref_itl["itl_band"]
    ts_band = it["itl_band"]
    cs = {t["term"]: t for t in it["chunk_split"]["terms"]}
    pt_this = {k: v["this"] for k, v in cs.items()}
    pt_ref = {k: v["ref"] for k, v in cs.items()}
    p90m = {this_label: books_p90_model(rounds[this_label], ts_band, pt_this, (ref_band, pt_ref)),
            ref_label: books_p90_model(rounds[ref_label], ref_band, pt_ref, (ts_band, pt_this))}
    # reference model: counts x lengths rebuild its window and pooled ms per token
    rv = rounds[ref_label]
    ref_model = {"window_s": rv["window_s"], "counts_x_lengths_s": rv["counts_x_lengths_s"],
                 "outside_s": rv["outside_rounds_s"],
                 "rebuilt_window_s": sum(rv["counts_x_lengths_s"].values()) + rv["outside_rounds_s"],
                 "pooled_model_ms": rv["rebuilt_pooled_ms"], "pooled_parts_ms": rv["parts_ms_per_token"],
                 "pooled_measured_ms": rv["measured_pooled_ms"],
                 "error": rv["rebuilt_pooled_ms"] / rv["measured_pooled_ms"] - 1}
    tv = rounds[this_label]
    this_model = {"pooled_model_ms": tv["rebuilt_pooled_ms"], "pooled_measured_ms": tr["throughput_terms"]["pooled_ms_per_token"],
                  "error": tv["rebuilt_pooled_ms"] / tr["throughput_terms"]["pooled_ms_per_token"] - 1,
                  "parts_ms_per_token": tv["parts_ms_per_token"]}
    # pricing
    rtm = _load_request_times_module()
    fit = rtm.steer_fit([recs[x] for x in steer_fit_labels]) if len(steer_fit_labels) >= 2 else None
    t = rtm.steer_terms(tr)
    base_o = rtm.steer_predict(t["p_ms"], t["ttft_s"], w=t, gpus=t["gpus"])
    base_c = rtm.steer_predict(t["p_ms"], t["ttft_s"], fit=fit, gpus=t["gpus"]) if fit else None
    p90 = pieces["p90"]["this_p90_ms"]
    priced = []
    for name, ms in pieces["pooled"]["pieces"].items():
        o = rtm.steer_predict(t["p_ms"] - ms, t["ttft_s"], w=t, gpus=t["gpus"])
        c = rtm.steer_predict(t["p_ms"] - ms, t["ttft_s"], fit=fit, gpus=t["gpus"]) if fit else None
        q = pieces["p90"]["pieces"].get(name.replace("c_cadence_mix_row_share", "c_cadence_long_gap_share"))
        priced.append({"piece": name, "pooled_ms": ms, "share_of_gap": ms / pieces["pooled"]["measured_gap"],
                       "total_ratio_open": o["total"] / base_o["total"],
                       "total_ratio_closed": (c["total"] / base_c["total"]) if fit else None,
                       "p90_ms": q, "p90_share_of_gap": (q / pieces["p90"]["measured_gap"]) if q is not None else None,
                       "p90_interactivity_ratio": (p90 / (p90 - q)) if q is not None else None})
    for name in ("f_band_selection", "f_tokens_a_chunk_and_offset"):
        q = pieces["p90"]["pieces"][name]
        priced.append({"piece": name, "pooled_ms": None, "p90_ms": q, "p90_share_of_gap": q / pieces["p90"]["measured_gap"],
                       "p90_interactivity_ratio": p90 / (p90 - q)})
    # the gap in each score
    side_est = []
    for name, sides, hours in side_hours:
        ms_ = sum(recs[x]["total_tput_per_gpu"] for x in sides) / len(sides)
        mh = sum(recs[x]["total_tput_per_gpu"] for x in hours) / len(hours)
        side_est.append({"name": name, "sides": list(sides), "hours": list(hours), "sides_mean": ms_, "hours_mean": mh,
                         "hour_over_side": mh / ms_})
    this_total, ref_total = tr["total_tput_per_gpu"], rr["total_tput_per_gpu"]
    totals = []
    if this_is_side:
        for e in side_est:
            totals.append({"basis": f"side x {e['name']} hour/side {e['hour_over_side']:.4f} (estimate)",
                           "this_total": this_total * e["hour_over_side"]})
        if fit:
            totals.append({"basis": "steering model, closed loop over the --steer-fit hours (estimate)",
                           "this_total": base_c["total"]})
        totals.append({"basis": "side against hour as measured (lengths differ: not a verdict)", "this_total": this_total})
    else:
        totals.append({"basis": "hour against hour", "this_total": this_total})
    for x in totals:
        x["ratio"] = x["this_total"] / ref_total
        x["rungs_met"] = [r for r in rungs if x["ratio"] >= r]
    p90r = tr["intvty_p90"] / rr["intvty_p90"]
    scores = {"total": totals, "ref_total": ref_total,
              "p90": {"this": tr["intvty_p90"], "ref": rr["intvty_p90"], "ratio": p90r,
                      "rungs_met": [r for r in rungs if p90r >= r]},
              "pooled": {"this": tr["throughput_terms"]["pooled_ms_per_token"], "ref": rr["throughput_terms"]["pooled_ms_per_token"],
                         "ref_over_this": rr["throughput_terms"]["pooled_ms_per_token"] / tr["throughput_terms"]["pooled_ms_per_token"]},
              "rungs": list(rungs), "side_to_hour": side_est}
    # spreads: relative sd per score from request_times groups
    groups = {tuple(g["labels"]): g for g in rt.get("groups", [])}
    spr = []
    for name, eng, labels in spreads:
        g = groups.get(tuple(labels))
        if g is None:
            continue
        row = {"name": name, "engine": eng, "labels": list(labels)}
        for m in g["rows"]:
            row[m["metric"]] = m["sd_rel"]
        spr.append(row)
    sp_by = books_spread_by_engine(spr, even_spread)
    gap_pooled = pieces["pooled"]["measured_gap"]
    sp_ms = {}
    for m, val in (("ts", tr["throughput_terms"]["pooled_ms_per_token"]), ("vllm", rr["throughput_terms"]["pooled_ms_per_token"])):
        v = sp_by.get(m, {}).get("pooled decode ms/token")
        sp_ms[m] = v[0] * val if v else None
    gap_sd = math.sqrt(sum(x ** 2 for x in sp_ms.values() if x is not None)) if any(sp_ms.values()) else None
    closure = {"remainder_ms": pieces["pooled"]["remainder"], "remainder_share_of_gap": pieces["pooled"]["remainder"] / gap_pooled,
               "gap_sd_ms": gap_sd, "within_2sd": (abs(pieces["pooled"]["remainder"]) <= 2 * gap_sd) if gap_sd else None,
               "pooled_sd_ms": sp_ms}
    if even_ref is not None and even_ref not in recs:
        raise ValueError(f"even_ref {even_ref!r}: not a request_times label ({', '.join(sorted(recs))})")
    er = recs[even_ref] if even_ref is not None else rr
    scores["even"] = books_even(scores, sp_by, spr, {"label": even_ref if even_ref is not None else ref_label,
                                                      "total": er["total_tput_per_gpu"], "p90": er["intvty_p90"]})
    return {"rule": BOOKS_RULE, "this": this_label, "ref": ref_label, "reads": read_rows, "rounds": rounds, "equal_work": eqw,
            "pieces": pieces, "priced": priced, "closure": closure, "ref_model": ref_model, "this_model": this_model,
            "p90_model": p90m, "scores": scores, "spreads": spr, "spread_by_engine": sp_by,
            "steer_fit": fit, "steer_base": {"open": base_o, "closed": base_c}}


BOOKS_EVEN_RULE = (
    "even (standing orders, The end state): a score is even when TokenSpeed's is at least the reference's less twice "
    "the larger of the two engines' measured spreads for that score; the bar = the reference's score x (1 - 2 x "
    "max(ts, vllm)), each engine's spread the --spread group --even-spread ENGINE=NAME names (any tag), else the "
    "largest relative sd of the --spread groups tagged with that engine (the verdict's bar), and the reference's "
    "score the --even-ref hour's (a request_times label; default the --ref run's); "
    "each group tagged context gives a labelled alternative bar, the reference's score x (1 - 2 x max(ts, that "
    "group)), never the verdict; for each score the bar's fraction of the reference (the even rung as a ratio), this "
    "run's score over the bar and whether it is met")


SPREAD_METRICS = ("total tok/s/GPU", "P90 interactivity tok/s/user", "pooled decode ms/token")


def books_spread_by_engine(spreads, even_spread=None):
    """BOOKS_EVEN_RULE: each engine's spread per metric, (relative sd, group name): the group even_spread {engine:
    name} names (any tag), else the largest of the groups tagged with that engine."""
    sp_by = {}
    for row in spreads:
        for m in SPREAD_METRICS:
            if m in row:
                cur = sp_by.setdefault(row["engine"], {}).get(m)
                if cur is None or row[m] > cur[0]:
                    sp_by[row["engine"]][m] = (row[m], row["name"])
    by_name = {row["name"]: row for row in spreads}
    for eng, name in (even_spread or {}).items():
        if name not in by_name:
            raise ValueError(f"even spread {eng}={name}: no --spread group {name!r} with request_times rows "
                             f"({', '.join(sorted(by_name)) or 'none'})")
        sp_by[eng] = {m: (by_name[name][m], name) for m in SPREAD_METRICS if m in by_name[name]}
    return sp_by


def books_even(scores, sp_by, spreads, ref=None):
    """BOOKS_EVEN_RULE: the even bars of total throughput and P90 interactivity from the books' scores and spreads;
    ref {label, total, p90}: the hour the bars scale (default the books' reference)."""
    out = []
    for key, metric in (("total", "total tok/s/GPU"), ("p90", "P90 interactivity tok/s/user")):
        ref_v = scores["ref_total"] if key == "total" else scores["p90"]["ref"]
        ref_v = ref[key] if ref else ref_v
        this = ([(x["basis"], x["this_total"]) for x in scores["total"]] if key == "total"
                else [("measured", scores["p90"]["this"])])
        ts = sp_by.get("ts", {}).get(metric)
        bases = []
        cands = [(eng, sp_by[eng][metric]) for eng in ("ts", "vllm") if metric in sp_by.get(eng, {})]
        if cands:
            eng, (sd, grp) = max(cands, key=lambda c: c[1][0])
            bases.append({"basis": "verdict", "engine": eng, "group": grp, "sd_rel": sd})
        for row in spreads:
            if row["engine"] == "context" and metric in row:
                sd, eng, grp = row[metric], "context", row["name"]
                if ts and ts[0] > sd:
                    sd, eng, grp = ts[0], "ts", ts[1]
                bases.append({"basis": "context: " + row["name"], "engine": eng, "group": grp, "sd_rel": sd})
        for bs in bases:
            bar = ref_v * (1 - 2 * bs["sd_rel"])
            out.append({**bs, "score": key, "ref": ref_v, "ref_label": ref["label"] if ref else None, "bar": bar,
                        "bar_over_ref": bar / ref_v,
                        "this": [{"basis": nm, "value": v, "over_bar": v / bar, "met": v >= bar} for nm, v in this]})
    return {"rule": BOOKS_EVEN_RULE, "bars": out, "ref": ref}


BOOKS_AGAINST_RULE = (
    "books --against (what changed since an earlier run's books): the same rows of the per-round table, the pieces a "
    "pass and the gap's pieces of this run's books and of the earlier books, side by side with their difference; "
    "each piece is booked to the kind of engine round it acts on (a and d decode-only: a part at equal work and the "
    "busiest GPU's wait; b, c_prompt_work_a_round and d prompt-carrying: a part, its load and the busiest GPU's wait; "
    "c_cadence the cadence; e host gaps and time outside rounds; f load and identity terms of the closed loop); "
    "against the same reference the pieces' differences add up to the measured difference of pooled ms per output "
    "token and of ITL p90 exactly; each pooled difference is priced in total tok/s/GPU as the STEER_RULE closed loop "
    "of this run's books at this run's pooled ms less it (the ratio this run would read without that change), and "
    "each ITL p90 difference in P90 interactivity as p90 / (p90 - difference)")
BOOKS_PIECE_KIND = {
    "a_decode_only_equal_work": "decode-only: part at equal work",
    "b_prompt_carrying_equal_work": "prompt-carrying: part at equal work",
    "c_cadence_mix_row_share": "cadence: prompt-carrying share of decode rows",
    "c_cadence_long_gap_share": "cadence: prompt-carrying share of decode rows",
    "c_prompt_work_a_round": "prompt-carrying: load (prompt work a round)",
    "d_imbalance_decode_only": "decode-only: wait (busiest GPU's rows)",
    "d_imbalance_prompt_carrying": "prompt-carrying: wait (busiest GPU's prompt tokens)",
    "e_host_gaps_and_outside": "host gaps and time outside rounds (wait)",
    "f_decode_rows_carried": "load: decode rows carried",
    "f_acceptance": "identity: tokens a step",
    "f_rests": "remainder: fit rests",
    "f_client_against_server": "remainder: client against server",
    "f_band_selection": "load: band selection",
    "f_tokens_a_chunk_and_offset": "identity: tokens a chunk, offset",
}


def books_against(b, e):
    """BOOKS_AGAINST_RULE: this books b against an earlier run's books e."""
    T, E = b["this"], e["this"]
    rt, re_ = b["rounds"][T], e["rounds"][E]

    def g(r, path):
        for k in path:
            if r is None:
                return None
            r = r.get(k) if isinstance(r, dict) else None
        return r
    paths = [("decode-only: rounds per s", ("decode_only", "per_s")),
             ("decode-only: ms mean", ("decode_only", "ms", "mean")),
             ("decode-only: share of window", ("decode_only", "share")),
             ("decode-only: decode rows a rank", ("decode_only", "rows_rank_mean")),
             ("decode-only: busiest rank's rows", ("decode_only", "rows_busiest_mean")),
             ("decode-only: busiest over average", ("decode_only", "rows_busiest_over_avg")),
             ("prompt-carrying: rounds per s", ("prompt_carrying", "per_s")),
             ("prompt-carrying: decode-only rounds between", ("prompt_carrying", "decode_only_between_mean")),
             ("prompt-carrying: s between", ("prompt_carrying", "seconds_between_mean")),
             ("prompt-carrying: ms mean", ("prompt_carrying", "ms", "mean")),
             ("prompt-carrying: share of window", ("prompt_carrying", "share")),
             ("prompt-carrying: prompt tokens summed mean", ("prompt_carrying", "prompt_tokens_sum_mean")),
             ("prompt-carrying: prompt tokens busiest over average", ("prompt_carrying", "prompt_tokens_busiest_over_avg")),
             ("prompt-carrying: decode rows busiest over average", ("prompt_carrying", "rows_busiest_over_avg")),
             ("prompt tokens a second", ("prompt_carrying", "prompt_tokens_per_s")),
             ("host gaps: excess s", ("host_gaps", "excess_s")),
             ("time outside rounds s", ("outside_rounds_s",)),
             ("tokens a step", ("tokens_a_step",)),
             ("seen: decode-only ms", ("seen", "LD_ms")),
             ("seen: prompt-carrying ms", ("seen", "LM_ms")),
             ("seen: prompt-carrying share of rows", ("seen", "mix_row_share")),
             ("pooled ms rebuilt from rounds", ("rebuilt_pooled_ms",))]
    rows = []
    for name, p in paths:
        a, c = g(rt, p), g(re_, p)
        rows.append({"row": name, "this": a, "earlier": c, "difference": (a - c) if a is not None and c is not None else None})
    hg = {}
    for lab, r in ((T, rt), (E, re_)):
        hg[lab] = (r["host_gaps"]["excess_s"] / r["window_s"]) if r.get("host_gaps") else None
    rows.append({"row": "host gaps: excess share of window", "this": hg[T], "earlier": hg[E],
                 "difference": (hg[T] - hg[E]) if None not in hg.values() else None})
    per_pass = {}
    for kind in ("decode", "prompt"):
        x, y = b["pieces"]["per_pass"][kind], e["pieces"]["per_pass"][kind]
        per_pass[kind] = {k: {"this": x[k], "earlier": y[k], "difference": x[k] - y[k]}
                          for k in ("equal_work", "imbalance", "load", "rest", "phi_this", "x_bar_this", "x_max_this")}
    rtm = _load_request_times_module()
    sb = b["steer_base"]
    terms, fit = sb["open"]["terms"], b.get("steer_fit")
    base_c = sb["closed"]["total"] if sb.get("closed") else None
    p90 = b["pieces"]["p90"]["this_p90_ms"]
    pieces = []
    mapped = {k.replace("c_cadence_mix_row_share", "c_cadence_long_gap_share") for k in b["pieces"]["pooled"]["pieces"]}
    names = list(b["pieces"]["pooled"]["pieces"]) + [k for k in b["pieces"]["p90"]["pieces"] if k not in mapped]
    for name in names:
        pa, pe = b["pieces"]["pooled"]["pieces"].get(name), e["pieces"]["pooled"]["pieces"].get(name)
        qn = name.replace("c_cadence_mix_row_share", "c_cadence_long_gap_share")
        qa, qe = b["pieces"]["p90"]["pieces"].get(qn), e["pieces"]["p90"]["pieces"].get(qn)
        dp = (pa - pe) if pa is not None and pe is not None else None
        dq = (qa - qe) if qa is not None and qe is not None else None
        tot = None
        if dp is not None and fit and base_c:
            c = rtm.steer_predict(terms["p_ms"] - dp, terms["ttft_s"], fit=fit, gpus=terms["gpus"])
            tot = c["total"] / base_c
        pieces.append({"piece": name, "kind": BOOKS_PIECE_KIND.get(name, "-"),
                       "pooled_this": pa, "pooled_earlier": pe, "pooled_difference": dp, "total_ratio_closed": tot,
                       "p90_this": qa, "p90_earlier": qe, "p90_difference": dq,
                       "p90_interactivity_ratio": p90 / (p90 - dq) if dq is not None else None})
    same_ref = b["ref"] == e["ref"] and abs(b["pieces"]["pooled"]["ref_measured"] - e["pieces"]["pooled"]["ref_measured"]) < 1e-9
    meas = {"pooled_ms": b["pieces"]["pooled"]["this_measured"] - e["pieces"]["pooled"]["this_measured"],
            "itl_p90_ms": b["pieces"]["p90"]["this_p90_ms"] - e["pieces"]["p90"]["this_p90_ms"],
            "pooled_pieces_sum": sum(x["pooled_difference"] for x in pieces if x["pooled_difference"] is not None),
            "p90_pieces_sum": sum(x["p90_difference"] for x in pieces if x["p90_difference"] is not None)}
    by_kind = {}
    for x in pieces:
        k = x["kind"].split(":")[0]
        d = by_kind.setdefault(k, {"pooled_difference": 0.0, "p90_difference": 0.0})
        d["pooled_difference"] += x["pooled_difference"] or 0.0
        d["p90_difference"] += x["p90_difference"] or 0.0
    return {"rule": BOOKS_AGAINST_RULE, "this": T, "earlier": E, "ref": b["ref"], "earlier_ref": e["ref"],
            "same_reference": same_ref, "rows": rows, "per_pass": per_pass, "pieces": pieces, "by_kind": by_kind,
            "measured": meas}


def render_books_against(a):
    f = lambda v, d=4: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    T, E = a["this"], a["earlier"]
    m = a["measured"]
    out = ["", f"## Against {E} (BOOKS_AGAINST_RULE): what changed", "",
           f"reference {a['ref']} (earlier books: {a['earlier_ref']}; same reference: {a['same_reference']}); "
           f"pooled ms per output token {m['pooled_ms']:+.4f} measured, pieces' differences {m['pooled_pieces_sum']:+.4f}; "
           f"ITL p90 ms {m['itl_p90_ms']:+.4f} measured, pieces' differences {m['p90_pieces_sum']:+.4f}", "",
           f"| row | {T} | {E} | difference |", "|---|---|---|---|"]
    for r in a["rows"]:
        d = "-" if r["difference"] is None else f"{r['difference']:+,.4f}"
        out.append(f"| {r['row']} | {f(r['this'])} | {f(r['earlier'])} | {d} |")
    out += ["", f"| kind (busiest-rank pieces a pass, ms) | {T} equal work / imbalance / load / rest | {E} | difference |",
            "|---|---|---|---|"]
    for kind, v in a["per_pass"].items():
        q = lambda w: " / ".join(f"{v[k][w]:+.3f}" for k in ("equal_work", "imbalance", "load", "rest"))  # noqa: E731
        out.append(f"| {kind} | {q('this')} | {q('earlier')} | {q('difference')} |")
    out += ["", f"| piece | kind of round | pooled ms {T} / {E} / difference | total x without the difference (closed loop) | "
            f"ITL p90 ms {T} / {E} / difference | P90 interactivity x without the difference |", "|---|---|---|---|---|---|"]
    for x in a["pieces"]:
        out.append(f"| {x['piece']} | {x['kind']} | {f(x['pooled_this'])} / {f(x['pooled_earlier'])} / "
                   + ("-" if x["pooled_difference"] is None else f"{x['pooled_difference']:+.4f}")
                   + f" | {f(x['total_ratio_closed'])} | {f(x['p90_this'])} / {f(x['p90_earlier'])} / "
                   + ("-" if x["p90_difference"] is None else f"{x['p90_difference']:+.4f}")
                   + f" | {f(x['p90_interactivity_ratio'])} |")
    out += ["", "| kind | pooled ms difference | ITL p90 ms difference |", "|---|---|---|"]
    for k, v in a["by_kind"].items():
        out.append(f"| {k} | {v['pooled_difference']:+.4f} | {v['p90_difference']:+.4f} |")
    return "\n".join(out)


def render_books(b):
    f = lambda v, d=3: "-" if v is None else (f"{v:,.{d}f}" if isinstance(v, (int, float)) else str(v))  # noqa: E731
    T, R = b["this"], b["ref"]
    out = [f"# books: {T} against {R} (BOOKS_RULE)", "", "## Reads (request_times.py)", "",
           "| run | total tok/s/GPU | output tok/s/GPU | P90 interactivity | pooled ms per output token | mean request s | "
           "mean TTFT s | TTFT p50 / p90 s | requests | profile span s | requests/s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in b["reads"]:
        out.append(f"| {r['label']} | {f(r['total_tput_per_gpu'], 2)} | {f(r['output_tput_per_gpu'], 2)} | {f(r['intvty_p90'], 3)} | "
                   f"{r['pooled_ms_per_token']:.4f} | {r['request_time_mean_s']:.4f} | {r['ttft_mean_s']:.4f} | "
                   f"{f(r['ttft_p50_s'], 4)} / {f(r['ttft_p90_s'], 4)} | {r['requests']:,} | {r['span_s']:,.1f} | {r['requests_per_s']:.4f} |")
    out.append("")
    rt, rv = b["rounds"][T], b["rounds"][R]
    out += ["## Per-round table", "", f"| | {T} | {R} |", "|---|---|---|"]

    def row(lbl, fn, d=3):
        out.append(f"| {lbl} | {f(fn(rt), d)} | {f(fn(rv), d)} |")
    row("window s", lambda r: r["window_s"], 1)
    for kind, lab in (("decode_only", "decode-only"), ("prompt_carrying", "prompt-carrying")):
        row(f"{lab}: rounds", lambda r: r[kind]["n"], 0)
        row(f"{lab}: per s", lambda r: r[kind]["per_s"], 3)
        if kind == "prompt_carrying":
            row(f"{lab}: decode-only rounds between", lambda r: r[kind]["decode_only_between_mean"], 2)
            row(f"{lab}: s between", lambda r: r[kind]["seconds_between_mean"], 3)
        row(f"{lab}: ms mean / p50 / p90 / p99", lambda r: " / ".join(f"{r[kind]['ms'][q]:.2f}" for q in ("mean", "p50", "p90", "p99")))
        row(f"{lab}: s (share of window)", lambda r: f"{r[kind]['s']:,.1f} ({r[kind]['share']:.4f})")
        row(f"{lab}: decode rows summed mean (row-weighted)", lambda r: f"{r[kind]['rows_sum_mean']:.1f}" + (
            f" ({r[kind]['rows_sum_row_weighted']:.1f})" if r[kind].get("rows_sum_row_weighted") else ""))
        row(f"{lab}: decode rows a rank / busiest rank / busiest over average",
            lambda r: f"{r[kind]['rows_sum_mean'] / r['ranks']:.2f} / {r[kind]['rows_busiest_mean']:.2f} / {r[kind]['rows_busiest_over_avg']:.4f}")
        if kind == "prompt_carrying":
            row(f"{lab}: prompt tokens summed mean (row-weighted)",
                lambda r: f"{r[kind]['prompt_tokens_sum_mean']:,.0f} ({r[kind]['prompt_tokens_sum_row_weighted']:,.0f})")
            row(f"{lab}: prompt tokens a rank / busiest rank / busiest over average",
                lambda r: f"{r[kind]['prompt_tokens_rank_mean']:,.0f} / {r[kind]['prompt_tokens_busiest_mean']:,.0f} / {r[kind]['prompt_tokens_busiest_over_avg']:.4f}")
            row(f"{lab}: prompt tokens a second", lambda r: r[kind]["prompt_tokens_per_s"], 0)
    row("time outside rounds s (share)", lambda r: f"{r['outside_rounds_s']:.3f} ({r['outside_share']:.5f})")
    row("host gaps (decode-only >= 2 x median): n, s, excess s",
        lambda r: "-" if not r["host_gaps"] else f"{r['host_gaps']['n']}, {r['host_gaps']['s']:.2f}, {r['host_gaps']['excess_s']:.2f}")
    row("tokens a step (acceptance)", lambda r: r["tokens_a_step"], 4)
    row("as a decoding request sees them: decode-only ms / prompt-carrying ms / prompt-carrying share of rows",
        lambda r: f"{r['seen']['LD_ms']:.3f} / {r['seen']['LM_ms']:.2f} / {r['seen']['mix_row_share']:.5f}")
    row("pooled ms per output token rebuilt from rounds / measured", lambda r: f"{r['rebuilt_pooled_ms']:.4f} / {f(r['measured_pooled_ms'], 4)}")
    out += ["", "## Equal work (fits at the reference's row-weighted work)", "",
            f"| kind | fit on | x (ref, row-weighted) | {T} fit a + b x (R2, rms, n) | {R} fit | {T} at x ms (SE) | {R} at x ms (SE) | difference ms (SE) |",
            "|---|---|---|---|---|---|---|---|"]
    for e in b["equal_work"]["fits"]:
        ft, fr = e["this_fit"], e["ref_fit"]
        out.append(f"| {e['kind']} | {e['model']} | {e['x_ref']:,.1f} | {ft['a']:.3f} + {ft['b']:.6f} x ({ft['r2']:.3f}, {ft['rms']:.2f}, {ft['n']}) | "
                   f"{fr['a']:.3f} + {fr['b']:.6f} x ({fr['r2']:.3f}, {fr['rms']:.2f}, {fr['n']}) | {e['this_at_x_ms']:.3f} ({f(e['this_se_ms'])}) | "
                   f"{e['ref_at_x_ms']:.3f} ({f(e['ref_se_ms'])}) | {e['diff_ms']:+.3f} ({f(e['diff_se_ms'])}) |")
    out += ["", f"Bin by bin (medians, {R}'s passes as weights, bins with >= {b['equal_work']['min_passes']} passes on both sides):", "",
            "| binned by | bins used | ref passes covered | weighted difference ms a pass |", "|---|---|---|---|"]
    for kk, v in b["equal_work"]["bins"].items():
        out.append(f"| {kk} | {len(v['bins'])} | {f(v['ref_passes_covered'], 4)} | {f(v['weighted_diff_ms'])} |")
    pp = b["pieces"]["per_pass"]
    out += ["", "## Pieces a pass (busiest-rank fits)", "", "| kind | equal work ms | imbalance ms | load ms | rest ms | phi this / ref | x_bar this / ref | x_max this / ref |",
            "|---|---|---|---|---|---|---|---|"]
    for kk, v in pp.items():
        out.append(f"| {kk} | {v['equal_work']:+.3f} | {v['imbalance']:+.3f} | {v['load']:+.3f} | {v['rest']:+.3f} | {v['phi_this']:.4f} / {v['phi_ref']:.4f} | "
                   f"{v['x_bar_this']:,.1f} / {v['x_bar_ref']:,.1f} | {v['x_max_this']:,.1f} / {v['x_max_ref']:,.1f} |")
    po, p9 = b["pieces"]["pooled"], b["pieces"]["p90"]
    out += ["", f"## The books: pieces of the gap ({T} - {R})", "",
            f"pooled ms per output token: measured gap {po['measured_gap']:.4f} = {po['this_measured']:.4f} - {po['ref_measured']:.4f}; pieces sum {po['sum']:.4f}; "
            f"named (a)-(e) and (f)'s load and acceptance {po['named_sum']:.4f}; remainder (rests and client against server) {po['remainder']:+.4f} "
            f"({100 * b['closure']['remainder_share_of_gap']:+.2f} % of the gap); the gap's sd from the spreads {f(b['closure']['gap_sd_ms'], 4)} ms; "
            f"remainder within 2 sd: {b['closure']['within_2sd']}",
            f"ITL p90 ms: measured gap {p9['measured_gap']:.4f} = {p9['this_p90_ms']:.4f} - {p9['ref_p90_ms']:.4f}; pieces sum {p9['sum']:.4f}", "",
            "| piece | pooled ms per output token (share of gap) | total tok/s/GPU x if removed: open loop / closed loop | ITL p90 ms (share) | P90 interactivity x if removed |",
            "|---|---|---|---|---|"]
    for x in b["priced"]:
        out.append(f"| {x['piece']} | {f(x['pooled_ms'], 4)}" + (f" ({100 * x['share_of_gap']:+.1f} %)" if x.get("share_of_gap") is not None else "") +
                   f" | {f(x.get('total_ratio_open'), 4)} / {f(x.get('total_ratio_closed'), 4)} | {f(x['p90_ms'], 4)}" +
                   (f" ({100 * x['p90_share_of_gap']:+.1f} %)" if x.get("p90_share_of_gap") is not None else "") +
                   f" | {f(x['p90_interactivity_ratio'], 4)} |")
    rm, tm = b["ref_model"], b["this_model"]
    out += ["", "## Models", "",
            f"{R} from its rounds: counts x lengths {', '.join(f'{k} {v:,.1f} s' for k, v in rm['counts_x_lengths_s'].items())} + outside {rm['outside_s']:.2f} s = "
            f"{rm['rebuilt_window_s']:,.1f} s of the {rm['window_s']:,.1f} s window; pooled ms per output token {rm['pooled_model_ms']:.4f} "
            f"({', '.join(f'{k} {v:.4f}' for k, v in rm['pooled_parts_ms'].items())}) against {rm['pooled_measured_ms']:.4f} measured ({100 * rm['error']:+.3f} %)",
            f"{T} from its rounds: pooled ms per output token {tm['pooled_model_ms']:.4f} ({', '.join(f'{k} {v:.4f}' for k, v in tm['parts_ms_per_token'].items())}) "
            f"against {tm['pooled_measured_ms']:.4f} measured ({100 * tm['error']:+.3f} %)", "",
            "| run | LD ms | LM ms | s | k | pooled model ms (measured ITL mean) | ITL p90 measured | own selection: model (error) | other engine's selection | no selection |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, m in b["p90_model"].items():
        out.append(f"| {lab} | {m['LD_ms']:.3f} | {m['LM_ms']:.2f} | {m['s']:.5f} | {m['k']:.4f} | {m['pooled_model_ms']:.3f} ({m['measured_itl_mean_ms']:.3f}) | "
                   f"{m['measured_p90_ms']:.3f} | {m['p90_own_selection_ms']:.3f} ({100 * m['p90_own_selection_error']:+.2f} %) | "
                   f"{f(m.get('p90_other_selection_ms'))} ({100 * m.get('p90_other_selection_error', float('nan')):+.2f} %) | "
                   f"{m['p90_no_selection_ms']:.3f} ({100 * m['p90_no_selection_error']:+.2f} %) |")
    out += ["", "| run | selection r_S / r_L / r_s / r_k / offset ms |", "|---|---|"]
    for lab, m in b["p90_model"].items():
        o = m["own_selection"]
        out.append(f"| {lab} | {o['r_S']:.4f} / {o['r_L']:.4f} / {o['r_s']:.4f} / {o['r_k']:.4f} / {o['offset_ms']:+.4f} |")
    sc = b["scores"]
    out += ["", "## Spreads (relative sd)", "", "| group | engine | total | P90 interactivity | pooled ms |", "|---|---|---|---|---|"]
    for r in b["spreads"]:
        out.append(f"| {r['name']} ({', '.join(r['labels'])}) | {r['engine']} | {100 * r.get('total tok/s/GPU', float('nan')):.3f} % | "
                   f"{100 * r.get('P90 interactivity tok/s/user', float('nan')):.3f} % | {100 * r.get('pooled decode ms/token', float('nan')):.3f} % |")
    for eng, v in b["spread_by_engine"].items():
        out.append(f"\n{eng} spread used: " + "; ".join(f"{m} {100 * x[0]:.3f} % ({x[1]})" for m, x in v.items()))
    out += ["", "## The gap in each score against the rungs", "",
            f"side to hour (hours' mean total over sides' mean, one build): " + "; ".join(
                f"{e['name']} {e['hour_over_side']:.4f} ({e['hours_mean']:,.1f} / {e['sides_mean']:,.1f})" for e in sc["side_to_hour"]), "",
            "| score | basis | this | reference | ratio | rungs met |", "|---|---|---|---|---|---|"]
    for x in sc["total"]:
        out.append(f"| total tok/s/GPU | {x['basis']} | {x['this_total']:,.1f} | {sc['ref_total']:,.1f} | {x['ratio']:.4f} | {', '.join(str(r) for r in x['rungs_met']) or 'none'} |")
    out.append(f"| P90 interactivity | {T} against {R} | {sc['p90']['this']:.3f} | {sc['p90']['ref']:.3f} | {sc['p90']['ratio']:.4f} | {', '.join(str(r) for r in sc['p90']['rungs_met']) or 'none'} |")
    out.append(f"| pooled ms per output token | reference over this | {sc['pooled']['this']:.4f} | {sc['pooled']['ref']:.4f} | {sc['pooled']['ref_over_this']:.4f} | - |")
    ev = (sc.get("even") or {}).get("bars")
    if ev:
        er = (sc.get("even") or {}).get("ref") or {}
        out += ["", "Even (BOOKS_EVEN_RULE): the reference" + (f" hour {er['label']}" if er.get("label") else "")
                + " less twice the larger spread", "",
                "| score | bar basis | spread (engine, group) | reference | bar (fraction of the reference) | this over the bar: met |",
                "|---|---|---|---|---|---|"]
        for x in ev:
            out.append(f"| {x['score']} | {x['basis']} | {100 * x['sd_rel']:.3f} % ({x['engine']}, {x['group']}) | {x['ref']:,.3f} | "
                       f"{x['bar']:,.3f} ({x['bar_over_ref']:.4f}) | "
                       + "; ".join(f"{t['basis']} {t['value']:,.3f}: {t['over_bar']:.4f} {'met' if t['met'] else 'not met'}"
                                   for t in x["this"]) + " |")
    if b.get("against"):
        out.append(render_books_against(b["against"]))
    return "\n".join(out)


def replay_prices(book, audits, rt, *, allocations=None, reverse_weights=False):
    """Price a pair of forced replays or request-work membership allocations.

    With allocations={label: test}, pass membership objects as audits and just this/ref labels in book.
    Use timed generation-row means without a work fit. Reverse weights changes only pass substitution order.
    """
    ts, ref = book["this"], book["ref"]
    if allocations is None:
        if reverse_weights:
            raise ValueError("reverse weights requires membership allocations")
        replays = {k: a["forced_replay"] for k, a in audits.items()}
        rounds = book["rounds"]
    else:
        if set(allocations) != set(audits) or set(audits) != {ts, ref}:
            raise ValueError("expected one allocation per side")
        replays = {k: a["tests"][allocations[k]]["pricing"] for k, a in audits.items()}
        rounds = audits
    if replays[ts]["band"] != replays[ref]["band"]:
        raise ValueError("different replay bands")
    rtm = _load_request_times_module()
    terms = {x["label"]: rtm.steer_terms(x) for x in rt["inputs"] if x["label"] in audits}
    scores = {}
    for label, audit in audits.items():
        t, r = terms[label], replays[label]
        if allocations is None and not math.isclose(
                audit["profile" if label == ts else "client"]["pooled_ms"]["book"], rounds[label]["rebuilt_pooled_ms"]):
            raise ValueError(f"step book does not match audit for {label}")
        pred = rtm.steer_predict(r["pooled_ms"], t["ttft_s"], w=t, gpus=t["gpus"])
        scores[label] = {"total": pred["total"], "cycle_s": pred["cycle_s"], "pooled_ms": r["pooled_ms"],
                         "p90_ms": r["p90_ms"], "interactivity": 1000 / r["p90_ms"]}
        if book.get("steer_fit"):
            scores[label]["closed_total"] = rtm.steer_predict(
                r["pooled_ms"], t["ttft_s"], fit=book["steer_fit"], gpus=t["gpus"])["total"]

    def split(key):
        left, right = (ref, ts) if reverse_weights else (ts, ref)
        x, y = replays[left][key], replays[right][key]
        out = {}
        for kind, field in (("decode", "LD_ms"), ("prompt", "LM_ms")):
            u, v = x[kind], y[kind]
            w = u["steps_per_token"]
            ld, lr = (rounds[lab]["seen"][field] for lab in (left, right))
            if allocations is None:
                for part in ("equal_work", "imbalance", "load"):
                    out[kind + "_" + part] = w * book["pieces"]["per_pass"][kind][part]
                for part in ("covariance_ms", "excluded_ms", "retained_mean_ms"):
                    out[kind + "_" + part] = w * (audits[ts]["fits"][kind][part] - audits[ref]["fits"][kind][part])
            else:
                out[kind + "_duration"] = w * (ld - lr)
            out[kind + "_exposure"] = (u["ms_per_token"] - w * ld) - (v["ms_per_token"] - v["steps_per_token"] * lr)
        base = rounds[right]["seen"]
        f, g = (sum(z[k]["steps_per_token"] for k in ("prompt", "decode")) for z in (x, y))
        sx, sy = x["prompt"]["steps_per_token"] / f, y["prompt"]["steps_per_token"] / g
        out["cadence"] = f * (sx - sy) * (base["LM_ms"] - base["LD_ms"])
        out["steps_per_token"] = (f - g) * ((1 - sy) * base["LD_ms"] + sy * base["LM_ms"])
        out["quantile_offset"] = x["offset_ms"] - y["offset_ms"]
        return {k: -v for k, v in out.items()} if reverse_weights else out

    # T = busy * tokens / (gpus * cycle). Change cycle first, then tokens, then busy sessions.
    p, q = split("pooled"), split("tail")
    t, r = terms[ts], terms[ref]
    if t["gpus"] != r["gpus"]:
        raise ValueError("replay pricing needs equal GPU counts")
    scale = scores[ts]["total"] / scores[ref]["cycle_s"]
    price = {k: scale * v * t["decode_tokens"] / 1000 for k, v in p.items()}
    price["answer_length"] = scale * scores[ref]["pooled_ms"] * (t["decode_tokens"] - r["decode_tokens"]) / 1000
    for k in ("ttft_s", "pause_s"):
        price[k] = scale * (t[k] - r[k])
    for k in ("prompt_tokens", "output_tokens"):
        price[k] = t["busy_sessions"] * (r[k] - t[k]) / (t["gpus"] * scores[ref]["cycle_s"])
    price["busy_sessions"] = (r["busy_sessions"] - t["busy_sessions"]) * scores[ref]["total"] / r["busy_sessions"]
    factor = 1000 / (scores[ts]["p90_ms"] * scores[ref]["p90_ms"])
    return {"scores": scores, "pooled_ms": p, "p90_ms": q, "total": price,
            "interactivity": {k: v * factor for k, v in q.items()}}


def books_main(argv):
    """batch_log.py books --ts LABEL=ITL_JSON --ref LABEL=STEPS_JSON --ref-itl ITL_JSON --request-times RT_JSON ..."""
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py books", description="both engines' rounds side by side, at equal "
                                 "work, the gap's pieces priced in each score and summed against the measured gap, the "
                                 "reference's model and the P90 model (BOOKS_RULE)")
    ap.add_argument("--ts", required=True, metavar="LABEL=JSON", help="TokenSpeed itl-budget --timeline --carried-view "
                    "--aiperf --band --chunk-split --step-split --step-split-model both --out-json against the reference")
    ap.add_argument("--ref", required=True, metavar="LABEL=JSON", help="the reference's vllm-steps --dp-steps "
                    "--carried-view --acceptance --json")
    ap.add_argument("--ref-itl", required=True, metavar="JSON", help="the reference's itl-budget --aiperf --band --out-json")
    ap.add_argument("--request-times", required=True, metavar="JSON", help="request_times.py --json holding both labels "
                    "(and the --spread groups)")
    ap.add_argument("--steer-fit", default="", metavar="A,B,...", help="hours whose workload is the closed loop's "
                    "(STEER_RULE)")
    ap.add_argument("--side-hour", action="append", default=[], metavar="NAME=SIDE[,SIDE]:HOUR[,HOUR]",
                    help="one build's sides and hours (request_times labels): hours' mean total over sides' mean")
    ap.add_argument("--hour", action="store_true", help="the TokenSpeed run is an hour (default: a side)")
    ap.add_argument("--spread", action="append", default=[], metavar="NAME=ENGINE:A,B[,...]",
                    help="a request_times --group (its labels) as ENGINE's (ts or vllm) spread")
    ap.add_argument("--even-spread", action="append", default=[], metavar="ENGINE=NAME",
                    help="the --spread group NAME (any tag) is ENGINE's (ts or vllm) spread for the even bars "
                    "(BOOKS_EVEN_RULE; default: the largest of the groups tagged ENGINE); repeatable")
    ap.add_argument("--even-ref", metavar="LABEL", help="the request_times label whose total and P90 the even bars "
                    "scale (BOOKS_EVEN_RULE; default: the --ref run)")
    ap.add_argument("--rungs", required=True, metavar="R,...", help="score ratios to compare against the reference")
    ap.add_argument("--min-passes", type=int, default=30)
    ap.add_argument("--read", action="append", default=[], metavar="LABEL",
                    help="a request_times label to tabulate in the reads table (default: both runs; repeatable)")
    ap.add_argument("--against", metavar="BOOKS_JSON", help="an earlier run's books --out-json (same reference): what "
                    "changed, row by row and piece by piece, each piece booked to its kind of round (BOOKS_AGAINST_RULE)")
    ap.add_argument("--pool-audits", nargs=2, metavar=("TS", "REF"),
                    help="add replay_prices to --out-json from both pool-audit --band results")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    tl, tp = a.ts.split("=", 1)
    rl, rp = a.ref.split("=", 1)
    sh = []
    for x in a.side_hour:
        name, _, rest = x.partition("=")
        s_, _, h_ = rest.partition(":")
        sh.append((name, s_.split(","), h_.split(",")))
    spr = []
    for x in a.spread:
        name, _, rest = x.partition("=")
        eng, _, labs = rest.partition(":")
        spr.append((name, eng, labs.split(",")))
    es = _even_spread_arg(ap, a.even_spread)
    try:
        res = books(json.load(open(tp)), json.load(open(rp)), json.load(open(a.ref_itl)), json.load(open(a.request_times)),
                    tl, rl, [x for x in a.steer_fit.split(",") if x], sh, not a.hour,
                    tuple(float(x) for x in a.rungs.split(",")), spr, a.min_passes, a.read, es, a.even_ref)
    except ValueError as e:
        if str(e).startswith(("even spread", "even_ref")):
            ap.error(str(e))
        raise
    if a.pool_audits:
        audits = {}
        for label, path in zip((tl, rl), a.pool_audits):
            with open(path) as fh:
                audits[label] = json.load(fh)
            if "band" not in audits[label]["forced_replay"]:
                ap.error("--pool-audits needs pool-audit --band on each run")
        with open(a.request_times) as fh:
            res["replay_prices"] = replay_prices(res, audits, json.load(fh))
    if a.against:
        with open(a.against) as fh:
            res["against"] = books_against(res, json.load(fh))
    print(render_books(res))
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=1, sort_keys=True, default=str)
    return 0


def _even_spread_arg(ap, values):
    """--even-spread ENGINE=NAME (repeatable) as {engine: name}."""
    out = {}
    for x in values:
        eng, sep, name = x.partition("=")
        if not sep or eng not in ("ts", "vllm") or not name or eng in out:
            ap.error(f"--even-spread {x!r}: ENGINE=NAME, ENGINE ts or vllm, once each")
        out[eng] = name
    return out


RANK_RULE = (
    "rank (batch_log.py rank; a model over measured records, not a measurement): each candidate change is a "
    "closed_loop_predict spec (CLOSED_LOOP_PREDICT_RULE; d ms on a decode-only round, a ms on the prompt-carrying fit's "
    "intercept, b its slope, phi the prompt balance, n_between, interval_s) over one TokenSpeed run's itl-budget "
    "--timeline --carried-view --band result, predicted three ways: (A) the prompt-carrying round held fixed; (B) it "
    "follows its load at the measured prompt arrival; (Bc) B with the closed loop's prompt arrival: rho x the ratio of "
    "prompt tokens a second that request_times.py's STEER_RULE closed loop (the books' --steer-fit) gives at B's pooled "
    "ms, iterated to a fixed point (what the closed loop takes back); (Ar) and (Bcr): A and Bc with the decode rows "
    "the closed loop frees: rows in flight = requests a second x pooled ms x decode tokens a request / 1000 (Little's "
    "law on the STEER_RULE closed loop), and the decode-only round moved by the run's decode_by_sum_rows slope x the "
    "rows' change, iterated to a fixed point; beside A, the standing orders' bound A / (1 - the run's share of time in "
    "prompt-carrying rounds) for a decode-only change. Total "
    "tok/s/GPU = the run's hour estimate (the books' first side-to-hour basis, or the run itself with --hour) x the "
    "STEER_RULE closed-loop ratio at the predicted pooled ms (TTFT held, or moved by a spec's ttft_s seconds); P90 "
    "interactivity from the band identity's tail band (CLOSED_LOOP_PREDICT_RULE: the long gaps x the extend pass p90's "
    "ratio under the spec), the mean band's (long gaps x the mean extend pass's ratio) reported beside it. A "
    "candidate marked discount scales its change by each --served ratio (served gain over the single-GPU or step "
    "prediction: d, a x r; b, phi, n_between, interval_s moved r of the way from the run's value). Gain = the lower of "
    "the two score ratios (TokenSpeed over the reference) after less before, at the middle --served ratio, on (Ar), or "
    "on (Bcr) for a candidate that sets n_between, interval_s or spacing (a cadence change cannot hold its prompt "
    "tokens); "
    "ranked by gain / (node_h + eng_d), each cost as the candidate file gives it (a candidate marked reference is "
    "predicted, not ranked). A --sum combines its candidates' "
    "specs (d, a, ttft_s add; rho_x multiplies; any other key set by one candidate only) and is judged against even: "
    "each score at "
    "least the reference's less twice the larger of the two engines' spreads (the books' spread_by_engine, or the "
    "books' --spread groups rank --even-spread ENGINE=NAME names; the reference's score the books' even reference "
    "hour, books --even-ref, or the books' reads row rank --even-ref LABEL names); its "
    "shortfall per score and the extra d (decode-only ms a round) or a (prompt-carrying ms a round) beyond the sum "
    "that would reach even in each score, by bisection on the same model (Ar and Bcr; None when no value in range "
    "reaches it). " + "A cadence candidate may carry spacing (RANK_SPACING_RULE): a hold_replay's hold row against its "
    "count row, the change of the extend passes' spacing at a mean interval the cycle I = N d + M cannot see.")

RANK_SPACING_RULE = (
    "rank's spacing (a spec key; rank --spacing builds it from an itl-budget --hold-replay result): {count, hold}, "
    "two cadence rows of one hold_replay (HOLD_REPLAY_RULE: the count gate's and a hold's, each decode_only_between "
    "N, decode_only_ms_mean, extend_ms_mean, extend_ms_p90, ms_per_token; r, default 1, moves every factor r of the "
    "way, as a discount does). It carries the replay's first-order change of a spacing spread (a time hold at a "
    "mean interval the cycle model already has), the balance included, so its candidate sets no phi or n_between: "
    "every closed_loop_predict prediction's pooled ms (and ITL ratio) x hold / count ms_per_token, and its ITL p90 "
    "by the band identity with the long-gap share x (N + 1) / (N' + 1) x (count N + 1) / (hold N + 1), the short gaps "
    "x d' / d x hold / count decode_only_ms_mean, and the long gaps x M90' / M90 (CLOSED_LOOP_PREDICT_RULE's tail "
    "ratio) x hold / count extend_ms_p90 (the tail band: the rounds the p90 requests see, hold_replay_band's "
    "itl_p90_ms_tail); P90 interactivity is the tail band's, the mean band's (long gaps x M' / M x hold / count "
    "extend_ms_mean) is reported beside it. With nothing else in "
    "the spec, (A) is the replay's own pooled ms and tail-band ITL p90 on this run's band; (B), (Bc), (Ar) and (Bcr) "
    "add the load, the closed loop's arrivals and its decode rows on top. rank --spacing ID=REPLAY_JSON:LABEL:NODE_H:"
    "ENG_D adds the candidate {interval_s: this run's extend spacing x hold / count seconds_between mean (the hold "
    "sets the interval, so B follows the load at it), ttft_s: hold - count prompt_wait_total_s (prompt_wait_s "
    "without the per-rank queue) + (hold - count extend_ms_mean) / 1000, spacing}.")

RANK_ADDITIVE = ("d", "a", "ttft_s")
RANK_SPACING_KEYS = ("decode_only_between", "decode_only_ms_mean", "extend_ms_mean", "extend_ms_p90", "ms_per_token")


def _spacing_factors(sp):
    """RANK_SPACING_RULE: a spacing's hold row over its count row, each factor moved r of the way."""
    c, h, r = sp["count"], sp["hold"], sp.get("r", 1.0)
    for row, name in ((c, "count"), (h, "hold")):
        miss = [k for k in RANK_SPACING_KEYS if not row.get(k)]
        if miss:
            raise ValueError(f"spacing {name}: missing or zero {', '.join(miss)} (RANK_SPACING_RULE)")
    mv = lambda x: 1.0 + r * (x - 1.0)  # noqa: E731
    return {"pooled_x": mv(h["ms_per_token"] / c["ms_per_token"]),
            "share_x": mv((c["decode_only_between"] + 1) / (h["decode_only_between"] + 1)),
            "d_x": mv(h["decode_only_ms_mean"] / c["decode_only_ms_mean"]),
            "tail_x": mv(h["extend_ms_p90"] / c["extend_ms_p90"]),
            "mean_x": mv(h["extend_ms_mean"] / c["extend_ms_mean"]), "r": r}


def _apply_spacing(cp, fx, band):
    """RANK_SPACING_RULE over one closed_loop_predict result (in place): pooled ms x pooled_x, the band's ITL p90 by
    the tail band (and the mean band beside it)."""
    nb, d = cp["baseline"]["N"], cp["baseline"]["d_ms"]
    for x in cp["predictions"].values():
        x["itl_ratio"] *= fx["pooled_x"]
        if x.get("pooled_itl_ms") is not None:
            x["pooled_itl_ms"] *= fx["pooled_x"]
        x["spacing"] = fx
        if band:
            n1 = (x["N"] + 1) / fx["share_x"] - 1
            dr, mr = x["d_ms"] / d * fx["d_x"], x["M_ms"] / x["M_base_ms"]
            x["itl_p90_ms_mean_band"] = band_itl_p90(band, nb, n1, dr, mr * fx["mean_x"])
            x["p90_interactivity_mean_band"] = 1e3 / x["itl_p90_ms_mean_band"]
            x["itl_p90_ms"] = band_itl_p90(band, nb, n1, dr, x["tail_ratio"] * fx["tail_x"])
            x["p90_interactivity"] = 1e3 / x["itl_p90_ms"]
            x["p90_interactivity_ratio"] = band["itl_p90_ms"] / x["itl_p90_ms"]
    return cp


def spacing_candidate(itl, replay, label, cid, node_h, eng_d, source=""):
    """RANK_SPACING_RULE: the candidate rank --spacing adds, from an itl-budget --hold-replay result's cadence LABEL
    against its count row, over the run itl (its extend spacing)."""
    hrs = ((replay.get("timeline") or {}).get("summary") or {}).get("carried_view", {}).get("hold_replay") or []
    found = [(hr["count"], h) for hr in hrs for h in hr.get("holds", []) if h.get("label") == label]
    if len(found) != 1:
        raise ValueError(f"--spacing {cid}: {len(found)} hold_replay cadences labelled {label!r} in {source or 'the replay'}")
    c, h = found[0]
    wait = "prompt_wait_total_s" if "prompt_wait_total_s" in c and "prompt_wait_total_s" in h else "prompt_wait_s"
    base = _rank_base(itl["timeline"])
    spec = {"interval_s": base["interval_s"] * h["seconds_between"]["mean"] / c["seconds_between"]["mean"],
            "ttft_s": h[wait] - c[wait] + (h["extend_ms_mean"] - c["extend_ms_mean"]) / 1e3,
            "spacing": {"count": {k: c[k] for k in RANK_SPACING_KEYS}, "hold": {k: h[k] for k in RANK_SPACING_KEYS}}}
    hold = h.get("hold_ms")
    what = "count" if hold is None else "cost" if hold == "cost" else f"{hold:.2f} ms"
    return {"id": cid, "name": f"time hold {label} ({what} @ {h.get('floor')})"
            " replayed (spacing)", "layer": "scheduler", "round_kind": "prompt-carrying cadence", "spec": spec,
            "discount": False, "node_h": node_h, "eng_d": eng_d,
            "basis": f"hold_replay {label} of {source}: cadence {h['decode_only_between']:.2f} against "
                     f"{c['decode_only_between']:.2f}, S' {h['seconds_between']['mean']:.4f} against "
                     f"{c['seconds_between']['mean']:.4f} s, extend ms mean / p90 {h['extend_ms_mean']:.1f} / "
                     f"{h['extend_ms_p90']:.1f} against {c['extend_ms_mean']:.1f} / {c['extend_ms_p90']:.1f}, "
                     f"ms a token {h['ms_per_token']:.4f} against {c['ms_per_token']:.4f}, {wait} {h[wait]:.3f} "
                     f"against {c[wait]:.3f}"}


def _rank_scale(spec, base, r):
    """RANK_RULE: a candidate's spec moved r of the way (d, a scaled; b, phi, n_between, interval_s from base)."""
    out = {}
    for k, v in spec.items():
        if k in ("d", "a", "ttft_s"):
            out[k] = v * r
        elif k == "rho_x":
            out[k] = 1.0 + r * (v - 1.0)
        elif k == "spacing":
            out[k] = dict(v, r=r * v.get("r", 1.0))
        elif k in base and base[k] is not None:
            out[k] = base[k] + r * (v - base[k])
        else:
            out[k] = v
    return out


def _rank_base(tl):
    summ = tl["summary"]
    fit = summ["fits"]["extend_by_max_tokens"]
    cv = summ["carried_view"]["extend"]
    nr = len(summ["ranks"])
    km, kp = summ["kinds"]["mix"], summ["kinds"]["prefill-only"]
    return {"b": fit["b"], "phi": cv["tokens_max_rank_plain_mean"] / (cv["tokens_plain_mean"] / nr),
            "n_between": summ["cadence"]["decode_only_between"]["mean"],
            "interval_s": summ["window_s"] / (km["n"] + kp["n"]) if (km["n"] + kp["n"]) else None}


def rank_predict(itl, books, spec, rtm=None, budget=None, hour=False):
    """RANK_RULE: one spec's A, B and Bc predictions in pooled ms, P90 interactivity and total tok/s/GPU."""
    if budget is None:
        raise ValueError("rank needs a per-rank prompt-token budget")
    rtm = rtm or _load_request_times_module()
    tl, band = itl["timeline"], itl.get("itl_band")
    fit = books["steer_fit"]
    sb = books["steer_base"]["open"]["terms"]
    p0, ttft0 = sb["p_ms"], sb["ttft_s"]
    c0 = rtm.steer_predict(p0, ttft0, fit=fit)
    spec = dict(spec)
    ttft = ttft0 + spec.pop("ttft_s", 0.0)
    spacing = spec.pop("spacing", None)
    fx = _spacing_factors(spacing) if spacing else None

    def clp(s):  # closed_loop_predict, with the spacing's factors (RANK_SPACING_RULE) when the spec carries one
        res = closed_loop_predict(tl, dict(s), band, None, budget, "rank")
        return _apply_spacing(res, fx, band) if fx else res
    pt0 = c0["requests_per_s"] * c0["terms"]["prompt_tokens"]
    tot_this = books["scores"]["total"][0]["this_total"] if not hour else sb["measured_total"]
    ref_total, ref_p90 = books["scores"]["ref_total"], books["scores"]["p90"]["ref"]
    out = {}
    cp = clp(spec)
    preds = {"A": cp["predictions"]["A"], "B": cp["predictions"]["B"]}
    rx = spec.get("rho_x", 1.0)
    bc = cp["predictions"]["B"]
    for _ in range(50):
        c = rtm.steer_predict(bc["pooled_itl_ms"], ttft, fit=fit)
        rx2 = spec.get("rho_x", 1.0) * c["requests_per_s"] * c["terms"]["prompt_tokens"] / pt0
        if abs(rx2 - rx) < 1e-9:
            break
        rx = rx2
        bc = clp(dict(spec) | {"rho_x": rx})["predictions"]["B"]
    preds["Bc"] = dict(bc) | {"rho_x": rx}
    # rows feedback (RANK_RULE): decode rows in flight follow the closed loop (Little's law), the decode-only round
    # follows them by the run's decode_by_sum_rows slope
    dfit = tl["summary"]["fits"]["decode_by_sum_rows"]
    r_meas = dfit["x_mean"]
    rows0 = c0["requests_per_s"] * p0 * c0["terms"]["decode_tokens"] / 1e3

    def rows_fb(which):
        dr, rxx, x = 0.0, spec.get("rho_x", 1.0), preds[which]
        for _ in range(100):
            c = rtm.steer_predict(x["pooled_itl_ms"], ttft, fit=fit)
            rows = c["requests_per_s"] * x["pooled_itl_ms"] * c["terms"]["decode_tokens"] / 1e3
            dr2 = dfit["b"] * r_meas * (rows / rows0 - 1)
            if which == "Bc":
                rxx = spec.get("rho_x", 1.0) * c["requests_per_s"] * c["terms"]["prompt_tokens"] / pt0
            if abs(dr2 - dr) < 1e-9:
                break
            dr = dr2
            s2 = dict(spec) | {"d": spec.get("d", 0.0) + dr} | ({"rho_x": rxx} if which == "Bc" else {})
            x = clp(s2)["predictions"]["A" if which == "A" else "B"]
        return dict(x) | {"rows_d_ms": dr, "rho_x": rxx}
    preds["Ar"] = rows_fb("A")
    preds["Bcr"] = rows_fb("Bc")
    summ = tl["summary"]
    share = (summ["kinds"]["mix"]["s"] + summ["kinds"]["prefill-only"]["s"]) / summ["window_s"]
    for key, x in preds.items():
        c = rtm.steer_predict(x["pooled_itl_ms"], ttft, fit=fit)
        tr = c["total"] / c0["total"]
        p90 = x.get("p90_interactivity")
        out[key] = {"pooled_ms": x["pooled_itl_ms"], "pooled_change_ms": x["pooled_itl_ms"] - p0,
                    "itl_p90_ms": x.get("itl_p90_ms"), "p90_interactivity": p90, "total_closed_ratio": tr,
                    "total": tot_this * tr, "p90_ratio": p90 / ref_p90 if p90 else None,
                    "total_ratio": tot_this * tr / ref_total, "over_budget": x["over_budget"], "N": x["N"],
                    "M_ms": x["M_ms"], "d_ms": x["d_ms"], "rho_x": x.get("rho_x", 1.0),
                    "rows_d_ms": x.get("rows_d_ms", 0.0)}
        out[key].update(itl_p90_ms_mean_band=x.get("itl_p90_ms_mean_band"),
                        p90_interactivity_mean_band=x.get("p90_interactivity_mean_band"),
                        tail_ratio=x.get("tail_ratio"), tail_basis=x.get("tail_basis"), M90_ms=x.get("M90_ms"))
        if fx:
            out[key]["spacing"] = fx
        out[key]["lower_ratio"] = min(out[key]["p90_ratio"], out[key]["total_ratio"])
    out["A"]["bound_change_ms"] = out["A"]["pooled_change_ms"] / (1 - share)
    out["A"]["prompt_share"] = share
    return out


def prompt_response(itl, books, d_ms, mix_ms, exposure_s, budget, following=False, backlog_s=0.0):
    """Price pass deltas at unchanged cadence. Scale pre-terminal exposure by spacing and the last pass by cost.

    exposure_s is mean acceptance to last prompt opening. backlog_s is an optional sensitivity in seconds per
    unit fractional change in prompt tokens per opening, only for following load. Neither is a measured saving.
    """
    if exposure_s < 0 or backlog_s < 0 or (backlog_s and not following):
        raise ValueError("nonnegative exposure and backlog required, backlog only with load feedback")
    key = "Bcr" if following else "Ar"
    rtm = _load_request_times_module()

    def predict(change):
        return rank_predict(itl, books, {"d": d_ms, "a": mix_ms, "ttft_s": change}, rtm, budget, hour=True)[key]

    base = rank_predict(itl, books, {}, rtm, budget, hour=True)[key]
    interval = base["N"] * base["d_ms"] + base["M_ms"]
    delta = 0.0
    for _ in range(100):
        x = predict(delta)
        ratio = (x["N"] * x["d_ms"] + x["M_ms"]) / interval
        work = ratio * x["rho_x"] if following else 1.0
        terminal = (x["M_ms"] - base["M_ms"]) / 1000
        target = terminal + exposure_s * (ratio - 1) + backlog_s * (work - 1)
        if abs(target - delta) < 1e-7:
            return dict(x, ttft_change_s=delta, terminal_change_s=terminal, spacing_ratio=ratio, work_ratio=work)
        delta = (delta + target) / 2
    raise ValueError("prompt response did not converge")


def rank_even(books, even_spread=None, even_ref=None):
    """RANK_RULE: the even bar per score, the reference less twice the larger of the two engines' spreads: each
    engine's spread the books' (spread_by_engine, as books --even-spread chose it) or the books' --spread group
    even_spread {engine: name} names; the reference's score the books' even reference hour (books --even-ref, else
    the books' reference) or even_ref's, a label of the books' reads."""
    se = dict(books["spread_by_engine"])
    if even_spread:
        se.update(books_spread_by_engine(books.get("spreads") or [], even_spread))
        se = {k: v for k, v in se.items() if k in ("ts", "vllm")}
    if even_ref is not None:
        rd = {r["label"]: r for r in books.get("reads") or []}
        if even_ref not in rd:
            raise ValueError(f"even_ref {even_ref!r}: not among the books' reads ({', '.join(sorted(rd)) or 'none'}; "
                             f"books --read {even_ref})")
        ref = {"label": even_ref, "total": rd[even_ref]["total_tput_per_gpu"], "p90": rd[even_ref]["intvty_p90"]}
    else:
        ref = (books["scores"].get("even") or {}).get("ref") or {
            "label": books.get("ref"), "total": books["scores"]["ref_total"], "p90": books["scores"]["p90"]["ref"]}
    out = {}
    for score, key in (("p90", "P90 interactivity tok/s/user"), ("total", "total tok/s/GPU")):
        missing = [e for e in ("ts", "vllm") if key not in se.get(e, {})]
        if missing:
            raise ValueError(f"even: no {key} spread for {', '.join(missing)} (RANK_RULE)")
        eng = max(("ts", "vllm"), key=lambda e: se[e][key][0])
        s, grp = se[eng][key]
        r = ref["total"] if score == "total" else ref["p90"]
        out[score] = {"ref": r, "ref_label": ref.get("label"), "spread": s, "engine": eng, "group": grp,
                      "bar": r * (1 - 2 * s), "bar_ratio": 1 - 2 * s}
    return out


def _rank_solve(itl, books, spec, key, score, bar, rtm, budget, hour, pred="A", lo=-400.0, hi=0.0):
    """RANK_RULE: the extra key (d or a, ms; negative = shorter) that brings score to bar under pred, or None."""
    def val(x):
        s = dict(spec)
        s[key] = s.get(key, 0.0) + x
        r = rank_predict(itl, books, s, rtm, budget, hour)[pred]
        return r["p90_interactivity"] if score == "p90" else r["total"]
    if key == "d":
        lo = max(lo, -0.95 * (itl["timeline"]["summary"]["kinds"]["decode-only"]["mean"] + spec.get("d", 0.0)))
    if val(hi) >= bar:
        return 0.0
    prev, found = hi, None
    for i in range(1, 81):  # the first grid point from 0 that reaches the bar, then bisection back toward 0
        x = hi + (lo - hi) * i / 80
        if val(x) >= bar:
            found = x
            break
        prev = x
    if found is None:
        return None
    lo, hi = found, prev
    for _ in range(40):
        mid = (lo + hi) / 2
        if val(mid) >= bar:
            lo = mid
        else:
            hi = mid
    return lo


def rank(itl, books, cands, served, sums=(), budget=None, hour=False, solve=True, even_spread=None, even_ref=None):
    """RANK_RULE over a candidate list [{id, name, spec, discount, node_h, eng_d, ...}]; even_spread and even_ref as
    rank_even takes them."""
    rtm = _load_request_times_module()
    base = _rank_base(itl["timeline"])
    lo_r, hi_r = served
    mid_r = (lo_r + hi_r) / 2
    now = rank_predict(itl, books, {}, rtm, budget, hour)["A"]
    now_lower = min(books["scores"]["p90"]["ratio"], now["total_ratio"])
    rows = []
    for c in cands:
        rs = {"mid": mid_r, "lo": lo_r, "hi": hi_r} if c.get("discount") else {"full": 1.0}
        pr = {lab: rank_predict(itl, books, _rank_scale(c["spec"], base, r), rtm, budget, hour) for lab, r in rs.items()}
        key = "mid" if "mid" in pr else "full"
        on = "Bcr" if set(c["spec"]) & {"n_between", "interval_s", "spacing"} else "Ar"
        gain = pr[key][on]["lower_ratio"] - now_lower
        cost = (c.get("node_h") or 0.0) + (c.get("eng_d") or 0.0)
        allp = [x[k] for x in pr.values() for k in ("A", "Ar", "B", "Bc", "Bcr")]
        rows.append({"candidate": c, "served_ratios": rs, "predictions": pr, "gain_lower_ratio": gain, "ranked_on": on,
                     "cost": cost, "gain_per_cost": gain / cost if cost > 0 else None,
                     "range": {f: (min(x[f] for x in allp), max(x[f] for x in allp))
                               for f in ("pooled_change_ms", "p90_interactivity", "total", "p90_ratio", "total_ratio")}})
    def order(r):
        if r["candidate"].get("reference"):
            return (1, 0.0)
        g = r["gain_per_cost"]
        if g is None:
            g = float("inf") if r["gain_lower_ratio"] > 0 else r["gain_lower_ratio"]
        return (0, -g)
    rows.sort(key=order)
    for i, r in enumerate(rows, 1):
        r["rank"] = None if r["candidate"].get("reference") else i
    ev = rank_even(books, even_spread, even_ref)
    by_id = {c["id"]: c for c in cands}
    sums_out = []
    for lab, ids in sums:
        res = {"label": lab, "ids": ids, "by_served": {}}
        disc = any(by_id[i].get("discount") for i in ids)
        for rl, r in ((("lo", lo_r), ("hi", hi_r), ("full", 1.0)) if disc else (("full", 1.0),)):
            spec = {}
            for i in ids:
                c = by_id[i]
                s = _rank_scale(c["spec"], base, r) if c.get("discount") else dict(c["spec"])
                for k, v in s.items():
                    if k in RANK_ADDITIVE:
                        spec[k] = spec.get(k, 0.0) + v
                    elif k == "rho_x":
                        spec[k] = spec.get(k, 1.0) * v
                    elif k in spec:
                        raise ValueError(f"--sum {lab}: {k} set by two candidates")
                    else:
                        spec[k] = v
            pr = rank_predict(itl, books, spec, rtm, budget, hour)
            one = {"spec": spec, "predictions": pr}
            for pk, x in pr.items():
                x["even_p90"] = x["p90_interactivity"] >= ev["p90"]["bar"]
                x["even_total"] = x["total"] >= ev["total"]["bar"]
                x["shortfall_p90"] = max(0.0, ev["p90"]["bar"] - x["p90_interactivity"])
                x["shortfall_total"] = max(0.0, ev["total"]["bar"] - x["total"])
                if solve and pk in ("Ar", "Bcr"):
                    for key in ("d", "a"):
                        for score in ("p90", "total"):
                            x[f"extra_{key}_for_{score}"] = _rank_solve(
                                itl, books, spec, key, score, ev[score]["bar"], rtm, budget, hour, pk)
            res["by_served"][rl] = one
        sums_out.append(res)
    return {"rule": RANK_RULE, "served": list(served), "baseline": now, "baseline_lower_ratio": now_lower,
            "baseline_p90_ratio": books["scores"]["p90"]["ratio"], "even": ev, "spec_base": base, "rows": rows,
            "sums": sums_out}


def render_rank(res):
    f = lambda v, dd=3: "-" if v is None else f"{v:.{dd}f}"  # noqa: E731
    ev = res["even"]
    out = ["== rank (RANK_RULE)", "",
           f"baseline: P90 ratio {res['baseline_p90_ratio']:.4f}, total ratio {res['baseline']['total_ratio']:.4f}, lower "
           f"{res['baseline_lower_ratio']:.4f}; even: P90 >= {ev['p90']['bar']:.3f} ({ev['p90']['bar_ratio']:.4f} of "
           f"{ev['p90']['ref']:.3f}), total >= {ev['total']['bar']:,.1f} ({ev['total']['bar_ratio']:.4f} of "
           f"{ev['total']['ref']:,.1f}); served ratios {res['served']}",
           "even's reference hour " + str(ev["p90"].get("ref_label")) + "; spreads: P90 " + (
               f"{100 * ev['p90']['spread']:.3f} % ({ev['p90'].get('engine')}, {ev['p90'].get('group')}), total "
               f"{100 * ev['total']['spread']:.3f} % ({ev['total'].get('engine')}, {ev['total'].get('group')})"), "",
           "| rank | id | candidate | layer | round | served r | A: pooled ms change / P90 / total | A / (1 - prompt "
           "share) | Ar: same | B: same | "
           "Bcr: same "
           "| gain on lower ratio (mid r; Ar or Bcr) | node h + eng d | gain / cost |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        c = r["candidate"]
        for lab, pr in r["predictions"].items():
            cells = [f"{f(pr[k]['pooled_change_ms'])} / {f(pr[k]['p90_interactivity'], 2)} / "
                     f"{pr[k]['total']:,.0f}{' (over budget)' if pr[k]['over_budget'] else ''}" for k in ("A", "Ar", "B", "Bcr")]
            head = (f"| {r['rank'] or 'ref'} | {c['id']} | {c['name']} | {c.get('layer', '')} | {c.get('round_kind', '')} | "
                    if lab in ("mid", "full") else "| | | | | | ")
            tail = (f" | {r['gain_lower_ratio']:+.4f} ({r['ranked_on']}) | {r['cost']:g} | {f(r['gain_per_cost'], 5)} |"
                    if lab in ("mid", "full") else " | | | |")
            cells.insert(1, f"{pr['A']['bound_change_ms']:.3f}")
            out.append(head + f"{lab} {r['served_ratios'][lab]:g} | " + " | ".join(cells) + tail)
    out += ["", "P90 interactivity by the tail band (ranked above: the long gaps x the extend pass p90's ratio under "
            "the spec, CLOSED_LOOP_PREDICT_RULE) and by the mean band (the long gaps x the mean extend pass's ratio); "
            "the tail ratio (p90: from the timeline's mix p90; mean: no p90, the tail band is the mean band)", "",
            "| id | served r | P90 tail / mean band: A | Ar | B | Bcr | tail ratio A / B |", "|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        for lab, pr in r["predictions"].items():
            out.append(f"| {r['candidate']['id']} | {lab} {r['served_ratios'][lab]:g} | "
                       + " | ".join(f"{f(pr[k]['p90_interactivity'], 2)} / {f(pr[k].get('p90_interactivity_mean_band'), 2)}"
                                    for k in ("A", "Ar", "B", "Bcr"))
                       + f" | {f(pr['A'].get('tail_ratio'), 4)} / {f(pr['B'].get('tail_ratio'), 4)} "
                       f"({pr['A'].get('tail_basis') or '-'}) |")
    sp = [r for r in res["rows"] if "spacing" in r["candidate"]["spec"]]
    if sp:
        out += ["", "spacing candidates (RANK_SPACING_RULE): P90 by the tail band (above) and by the mean band; the "
                "replay's factors", "",
                "| id | served r | P90 tail / mean band: A | Ar | B | Bcr | pooled x | share x | d x | extend p90 x | "
                "extend mean x |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sp:
            for lab, pr in r["predictions"].items():
                fx = pr["A"]["spacing"]
                out.append(f"| {r['candidate']['id']} | {lab} {r['served_ratios'][lab]:g} | "
                           + " | ".join(f"{f(pr[k]['p90_interactivity'], 2)} / {f(pr[k]['p90_interactivity_mean_band'], 2)}"
                                        for k in ("A", "Ar", "B", "Bcr"))
                           + f" | {fx['pooled_x']:.5f} | {fx['share_x']:.5f} | {fx['d_x']:.5f} | {fx['tail_x']:.5f} | "
                           f"{fx['mean_x']:.5f} |")
    for s in res["sums"]:
        out += ["", f"sum {s['label']} ({', '.join(s['ids'])}):", "",
                "| served | pred | pooled ms | P90 | total | P90 ratio | total ratio | even P90 / total | shortfall P90 / "
                "total | extra d for P90 / total | extra a for P90 / total |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rl, one in s["by_served"].items():
            for pk, x in one["predictions"].items():
                out.append(f"| {rl} | {pk} | {f(x['pooled_ms'])} | {f(x['p90_interactivity'], 2)} | {x['total']:,.0f} | "
                           f"{f(x['p90_ratio'], 4)} | {f(x['total_ratio'], 4)} | {x['even_p90']} / {x['even_total']} | "
                           f"{f(x['shortfall_p90'], 2)} / {x['shortfall_total']:,.0f} | {f(x.get('extra_d_for_p90'))} / "
                           f"{f(x.get('extra_d_for_total'))} | {f(x.get('extra_a_for_p90'), 1)} / "
                           f"{f(x.get('extra_a_for_total'), 1)} |")
    return "\n".join(out)


def rank_main(argv):
    """batch_log.py rank --itl ITL_JSON --books BOOKS_JSON --candidates JSON --served LO,HI --budget N [--sum LABEL=ID,...]..."""
    import argparse, json
    ap = argparse.ArgumentParser(prog="batch_log.py rank", description="candidate changes predicted in both scores, "
                                 "ranked by gain on the lower score ratio per cost, and sums judged against even (RANK_RULE)")
    ap.add_argument("--itl", required=True, help="the TokenSpeed run's itl-budget --timeline --carried-view --band "
                    "--out-json (the run the books priced)")
    ap.add_argument("--books", required=True, help="batch_log.py books --out-json of that run against the reference "
                    "(with --steer-fit)")
    ap.add_argument("--candidates", required=True, help="JSON list of {id, name, spec {d,a,b,phi,n_between,interval_s,"
                    "rho_x,ttft_s,spacing}, discount (bool), node_h, eng_d, and any descriptive keys (layer, round_kind, "
                    "...)}")
    ap.add_argument("--spacing", action="append", default=[], metavar="ID=REPLAY_JSON:LABEL:NODE_H:ENG_D",
                    help="add a candidate ID priced from an itl-budget --hold-replay --out-json's cadence LABEL against "
                    "its count row (RANK_SPACING_RULE), at cost NODE_H + ENG_D; repeatable")
    ap.add_argument("--served", required=True, metavar="LO,HI",
                    help="served-to-benchmark ratio range for discounted candidates")
    ap.add_argument("--sum", action="append", default=[], metavar="LABEL=ID,ID,...")
    ap.add_argument("--budget", type=int, required=True, help="prompt-token budget per rank per pass")
    ap.add_argument("--hour", action="store_true", help="the run is an hour (default: a side, moved to an hour by the "
                    "books' first side-to-hour basis)")
    ap.add_argument("--no-solve", action="store_true", help="skip the extra-d / extra-a bisection of each --sum")
    ap.add_argument("--even-spread", action="append", default=[], metavar="ENGINE=NAME",
                    help="the books' --spread group NAME is ENGINE's (ts or vllm) spread for the even bars (default: "
                    "the books' spread_by_engine); repeatable")
    ap.add_argument("--even-ref", metavar="LABEL", help="the books' reads row whose total and P90 the even bars scale "
                    "(default: the books' even reference hour, else its reference)")
    ap.add_argument("--out-json")
    a = ap.parse_args(argv)
    sums = []
    for x in a.sum:
        lab, sep, ids = x.partition("=")
        if not sep or not lab or not ids:
            ap.error(f"--sum {x!r}: LABEL=ID,ID,...")
        sums.append((lab, ids.split(",")))
    with open(a.books) as fh:
        books_in = json.load(fh)
    if not books_in.get("steer_fit"):
        ap.error("--books: made without --steer-fit (RANK_RULE prices every prediction on the STEER_RULE closed loop)")
    es = _even_spread_arg(ap, a.even_spread)
    missing = [e for e in ("ts", "vllm") if not (books_in.get("spread_by_engine") or {}).get(e) and e not in es]
    if missing:
        ap.error(f"--books: no --spread for {', '.join(missing)} (RANK_RULE's even bar needs both engines' spreads)")
    with open(a.candidates) as fh:
        cands = json.load(fh)
    with open(a.itl) as fh:
        itl_in = json.load(fh)
    for x in a.spacing:
        cid, sep, rest = x.partition("=")
        parts = rest.rsplit(":", 3)
        if not sep or not cid or len(parts) != 4 or not all(parts):
            ap.error(f"--spacing {x!r}: ID=REPLAY_JSON:LABEL:NODE_H:ENG_D")
        path, label, nh, ed = parts
        try:
            nh, ed = float(nh), float(ed)
        except ValueError:
            ap.error(f"--spacing {x!r}: NODE_H and ENG_D are numbers")
        if cid in {c["id"] for c in cands}:
            ap.error(f"--spacing {x!r}: candidate id {cid} already in --candidates")
        with open(path) as fh:
            replay = json.load(fh)
        try:
            cands.append(spacing_candidate(itl_in, replay, label, cid, nh, ed, os.path.basename(path)))
        except ValueError as e:
            ap.error(str(e))
    for c in cands:
        if "spacing" in c["spec"]:
            try:
                _spacing_factors(c["spec"]["spacing"])
            except (ValueError, KeyError, TypeError) as e:
                ap.error(f"candidate {c['id']}: spacing needs count and hold rows with {', '.join(RANK_SPACING_KEYS)} ({e})")
    known = {c["id"] for c in cands}
    for lab, ids in sums:
        if set(ids) - known:
            ap.error(f"--sum {lab}: unknown ids {sorted(set(ids) - known)}")
    try:
        rank_even(books_in, es, a.even_ref)
    except ValueError as e:
        ap.error(str(e))
    res = rank(itl_in, books_in, cands,
               tuple(float(x) for x in a.served.split(",")), sums, a.budget, a.hour, not a.no_solve, es, a.even_ref)
    print(render_rank(res))
    if a.out_json:
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=1, sort_keys=True, default=str)
    return 0


def request_work(records, requests, acceptance, start, stop, end, replay_window=0, forced=None, drain_rounds=None):
    """Reconcile a drained profile by request ID, refusing collisions and incomplete server pairs."""
    def unique(rows, key):
        out = {}
        for row in rows:
            k = row[key][:36]
            if k in out:
                raise ValueError(f"ambiguous request ID {k}")
            out[k] = row
        return out

    client = unique(records, "x_request_id")
    accepted, finished = [unique((e for e in requests if e["kind"] == kind), "rid")
                          for kind in ("accepted", "finished")]
    if accepted.keys() != finished.keys() or client.keys() - finished.keys():
        raise ValueError("missing acceptance, finish or exported request's server record")
    groups = collections.defaultdict(collections.Counter)
    examples = []
    expected = [0.]
    if forced is not None:
        lo, hi = math.floor(forced), math.ceil(forced)
        frac = forced - lo
    for key, f in finished.items():
        a, r = accepted[key], client.get(key)
        rid, prompt, cached, generated = (f[k] for k in ("rid", "prompt_tokens", "cached_tokens", "completion_tokens"))
        if a["rid"] != rid or a["input_tokens"] != prompt or not a["ts"] <= f["ts"]:
            raise ValueError(f"mismatched request {rid}")
        profile = start <= a["ts"] < end
        if profile != (start <= f["ts"] < end) or (r and profile != (r["phase"] == "profiling")):
            raise ValueError(f"request straddles profile boundary {rid}")
        if not profile:
            groups["warmup" if r else "outside"]["requests"] += 1
            continue
        avg = acceptance[rid]
        steps = round((generated - 1) / avg) if avg else 0
        if (generated < 1 or not 0 <= steps <= generated - 1 or (not steps and (generated != 1 or avg))
                or (steps and (generated - 1) / steps != avg)):
            raise ValueError(f"cannot recover integer verify count for {rid}")
        group = ("unexported" if r is None else "failed" if r["error"] or r["cancelled"] else
                 "sending" if r["end"] <= stop else "drain")
        g = groups[group + "/" + f["finish_reason"]]
        g.update(requests=1, prompt=prompt, cached=cached, new=prompt-cached, output=generated,
                 requested=a["max_new_tokens"], verifies=steps, one_token=int(generated == 1),
                 late_accept=int(a["ts"] >= stop), late_finish=int(f["ts"] >= stop),
                 capped=int(generated == a["max_new_tokens"]))
        g.update(hits=int(cached > 0), replay=min(cached, replay_window), retained_drafts=generated-1-steps)
        if drain_rounds is not None:
            g["min_verifies_dispatched_before_stop"] += max(0, steps-drain_rounds)
        if forced is not None and generated == a["max_new_tokens"]:
            # Independent-width expectation, including the last, possibly shortened step.
            while len(expected) < generated:
                n = len(expected)
                expected.append(1 + (1-frac)*expected[max(0, n-lo)] + frac*expected[max(0, n-hi)])
            g["expected_verifies"] += expected[generated-1]
            g["max_cut"] += (hi-1) if steps else 0
        for name, choose in (("first", min), ("last", max)):
            g[name] = choose(g.get(name, f["ts"]), f["ts"])
        if r:
            for field, value in (("isl", prompt), ("osl", generated), ("cache_read", cached)):
                g[field + "_mismatches"] += int(r[field] != value)
        elif f["finish_reason"] != "abort" or generated == 1:
            examples.append(dict(accepted=a, finished=f, average=avg, verifies=steps))
    totals = collections.defaultdict(collections.Counter)
    for key, g in groups.items():
        if "/" in key:
            bucket = "unscored" if key.startswith(("unexported/", "failed/")) else "scored"
            totals[bucket].update({k: v for k, v in g.items() if k not in ("first", "last")})
    for t in totals.values():
        t["prompt_work"] = t["new"] + t["replay"]
        t["unfilled"] = t["requested"] - t["output"]
    return dict(exports=len(client), pairs=len(finished), groups=groups, totals=totals, examples=examples)


def _check_observer_outputs(requests_out, batches_out):
    if requests_out.exists() or (batches_out and (batches_out.exists() or batches_out == requests_out)):
        raise ValueError("use distinct new output paths")


def _observer_clock_ok(e, last):
    return (type(e["mono_ns"]) is int and type(e["wall_ns"]) is int
            and e["mono_ns"] >= last and e["wall_ns"] > 0)


def _observer_window(windows, stamp):
    return next((name for name, lo, hi in windows if lo <= stamp < hi), "outside")


def _add_window_exposure(bucket, windows, lo, hi):
    for name, start, end in windows:
        if start < hi and lo < end:
            bucket[name + "_ns"] += min(hi, end) - max(lo, start)


def _observer_events(path, dp, role, counts, *, prefix_end=None):
    """Read one v1 stream. A truncated stream cannot certify even a zero drop count."""
    import json
    pid = int(path.stem.split("-")[-1])
    last, closed, unindexed = 0, False, 0
    with path.open() as f:
        for seq, line in enumerate(f, 1):
            if not line.endswith("\n"):
                raise ValueError(f"{path.name}:{seq}: partial line")
            e = json.loads(line)
            phase = e["phase"]
            if (phase not in ("open", "close", "receive", "add", "schedule", "finish", "terminal", "result", "send",
                              "dispatch", "timer", "device", "output", "consensus", "experts")
                    or (role == "worker" and phase not in ("open", "close", "dispatch", "timer", "device",
                                                           "output", "experts"))
                    or closed or (seq == 1) != (phase == "open") or e["v"] != 1 or e["seq"] != seq
                    or (e["role"], e["dp"], e["pid"]) != (role, dp, pid)
                    or not _observer_clock_ok(e, last) or e["dropped"]):
                raise ValueError(f"{path.name}:{seq}: identity, clock, sequence or drops ({e['dropped']})")
            last = e["mono_ns"]
            counts[phase] += 1
            if phase == "timer" and e["i"] is None:
                unindexed += 1
            if phase == "close":
                closed = True
                if type(e["missing_timers"]) is not int or e["missing_timers"] != unindexed:
                    raise ValueError(f"{path.name}: missing_timers={e['missing_timers']}, unindexed={unindexed}")
                for field in ("live", "batches", "ready", "intake", "active", "windows"):
                    if e[field]:
                        raise ValueError(f"{path.name}: partial close: {field}={e[field]}")
            yield e
    if not closed:
        # The shutdown marker bounds the observed prefix, never the suffix.
        if (prefix_end is None or role != "core" or not last or phase != "finish" or e["rows"]
                or e["reason"] != "FINISHED_ABORTED" or e["wall_ns"] <= prefix_end):
            raise ValueError(f"{path.name}: missing close")
        counts["uncertified_cores"] += 1


def _observer_host(stats, e):
    """Accumulate overlapping host intervals by operation, without attributing them to kernels."""
    phase = e["phase"]
    stats[phase] += 1
    for field in ("graph_ns", "execute_ns", "get_ns"):
        if e.get(field):
            stats[field] += e[field][1] - e[field][0]
    if phase == "timer":
        graph = e.get("graph")
        if graph:
            mode, _, tokens, _, padded = graph
            prefix = ("dummy/" if e["dummy"] else "real/") + mode
            stats[prefix] += 1
            stats[prefix + "/input"] += tokens
            if padded is not None:
                stats[prefix + "/padded"] += padded
            else:
                stats[prefix + "/unknown"] += 1
        stats["reduction_ns"] += sum(b - a for a, b in e.get("reductions", ()))
        stats["reductions"] += len(e.get("reductions", ()))
    if phase == "experts":
        for key in ("b", "total", "prefill", "old", "proposed"):
            stats["experts_with_" + key] += int(e.get(key) is not None)
    if "end_ns" in e and phase != "device":
        stats[phase + "_ns"] += e["end_ns"] - e["start_ns"]
    if phase == "result" and "updated_ns" in e:
        stats["update_ns"] += e["updated_ns"] - e["update_ns"]
    if phase == "schedule" and "start_ns" in e:
        stats["schedule_to_log_ns"] += e["mono_ns"] - e["start_ns"]


def _observer_timers(db, path, dp, role, counts, first_send=None, *, host=None):
    """Index a worker by the wire call ID (local executor: core batch key). Replies may arrive later."""
    import json
    active, index, last_start, last_rpc = None, 0, -1, -1
    mp = role == "worker"
    startup = True
    startup_timers = startup_empty = 0
    last_startup = None
    for e in _observer_events(path, dp, role, counts):
        phase = e["phase"]
        if host:
            _observer_host(host(e["wall_ns"]), e)
        if not mp and phase in ("receive", "add", "schedule"):
            startup = False
        if phase == "dispatch":
            if active is not None or mp != (e["rpc"] is not None):
                raise ValueError(f"rank {dp}: overlapping dispatch or wrong executor")
            # compile_or_warm_up_model calls the worker directly, including empty cleanup.
            # Only the enclosing RPC is visible. Service may begin with a dummy on this rank.
            if mp:
                startup = startup and first_send is not None and e["rpc"] < first_send["rpc"]
                if (type(e["rpc"]) is not int or e["rpc"] < 0 or e["rpc"] < last_rpc
                        or (not startup and e["rpc"] == last_rpc) or e["b"] is not None):
                    raise ValueError(f"rank {dp}: invalid worker dispatch RPC {e['rpc']}")
            else:
                startup = startup and not e["dummy"] and e["b"] is None
            if startup and (e["dummy"] or (mp and not e["mono_ns"] < first_send["start_ns"] <= first_send["mono_ns"])):
                raise ValueError(f"rank {dp}: invalid startup dispatch")
            if (bool(e["requests"]) != bool(e["tokens"]) or min(e["requests"], e["tokens"]) < 0
                    or (e["b"] is not None and not e["tokens"])):
                raise ValueError(f"rank {dp}: invalid dispatch work")
            if e["dummy"] or e["tokens"]:
                active = e
            elif startup:
                if not startup_timers or (mp and e["rpc"] != last_rpc):
                    raise ValueError(f"rank {dp}: unexplained startup cleanup")
                startup_empty += 1
            elif mp:
                db.execute("insert into empty values (?,?)", (dp, e["rpc"]))
            if mp:
                last_rpc = e["rpc"]
        elif phase == "timer":
            if (not active or e["rpc"] != active["rpc"] or e["dummy"] != active["dummy"]
                    or e["b"] != (active["seq"] if mp or e["dummy"] else active["b"])):
                raise ValueError(f"rank {dp}: dispatch/timer mismatch at index {index}")
            graph = e.get("graph")
            work = [active["requests"], active["tokens"]]
            if graph is not None and (len(graph) != 5 or (not e["dummy"] and graph[1:3] != work)):
                raise ValueError(f"rank {dp} index {index}: graph input differs from dispatch")
            sample = e.get("sample_rpc")
            if startup:
                if (e["i"] is not None or e["sample_rpc"] != e["rpc"]
                        or (mp and e["mono_ns"] >= first_send["start_ns"])):
                    raise ValueError(f"rank {dp}: invalid startup timer")
                startup_timers += 1
                last_startup = e["wall_ns"]
                active = None
                continue
            if type(e["i"]) is not int or e["i"] != index:
                raise ValueError(f"rank {dp}: dispatch/timer mismatch at index {index}")
            if mp and not e["dummy"]:
                if sample is None or sample <= last_rpc:
                    raise ValueError(f"rank {dp} index {index}: invalid sample RPC")
                last_rpc = sample
            elif sample is not None:
                raise ValueError(f"rank {dp} index {index}: unexpected sample RPC")
            db.execute("insert into timer(dp,i,wire,sample,dummy,work,graph) values(?,?,?,?,?,?,?)",
                       (dp, index, e["rpc"] if mp else e["b"], sample, e["dummy"], json.dumps(work), json.dumps(graph)))
            index += 1
            active = None
        elif phase == "device":
            lo, hi = e["start_ns"], e["end_ns"]
            if (hi <= lo or lo <= last_start or db.execute(
                    "update timer set lo=?, hi=? where dp=? and i=? and lo is null",
                    (lo, hi, dp, e["i"])).rowcount != 1):
                raise ValueError(f"rank {dp} index {e['i']}: invalid or unmatched device interval")
            last_start = lo
        elif phase == "output":
            if db.execute("update timer set reply=1 where dp=? and sample=? and reply=0", (dp, e["rpc"])).rowcount != 1:
                raise ValueError(f"rank {dp}: unmatched output RPC {e['rpc']}")
        elif phase == "close":
            pending = [i for i, in db.execute("select i from timer where dp=? and lo is null order by i", (dp,))]
            if active or pending != e["pending"] or pending != list(range(index - len(pending), index)):
                raise ValueError(f"rank {dp}: active dispatch or unexplained missing device indices")
    result = dict(timers=index, pending=pending, startup_timers=startup_timers, startup_empty=startup_empty)
    if host:
        result.update(last_startup_ns=last_startup, worker_end_ns=e["wall_ns"])
    return result


def _observer_rounds(db, log, ranks, width, anchors, windows, summary):
    import itertools, json
    with log.open(errors="replace") as f:
        while chunk := list(itertools.islice(f, 2048)):
            steps, clocks, _ = parse_vllm_steps(chunk)
            for a in clocks:
                if "anchors" in summary:
                    summary["anchors"][a["dp"]] = a
                if anchors.pop(a["dp"], None) != a["pid"]:
                    raise ValueError(f"wrong or repeated timer anchor {a}")
            db.executemany("insert into step values(?,?,?)", ((s["i"], s["dp"], json.dumps(s)) for s in steps))
    if anchors or db.execute("select 1 from step left join timer using(i,dp) where lo is null limit 1").fetchone():
        raise ValueError("missing timer anchor or step without device observation")
    cursor = db.execute("select i,dp,lo,hi,dummy,record from timer left join step using(i,dp) order by i,dp")
    rounds = collections.defaultdict(collections.Counter)
    for i, rows in itertools.groupby(cursor, key=lambda r: r[0]):
        group, starts, ends = [], [], []
        for _, dp, lo, hi, dummy, record in rows:
            if lo is None:
                continue
            if not record:
                raise ValueError(f"rank {dp} index {i}: device without stdout step")
            s = json.loads(record)
            # stdout rounds to microseconds and device ns come from the same floating point timestamps.
            if (s["dummy"] != dummy or abs(round(s["start"] * 1e9) - lo) > 1000
                    or abs(round(s["end"] * 1e9) - hi) > 1000 or abs(s["gpu_ms"] * 1e6 - (hi - lo)) > 1000):
                raise ValueError(f"rank {dp} index {i}: timer disagrees with stdout")
            group.append(s)
            starts.append(lo)
            ends.append(hi)
        if len(group) != ranks:
            summary["incomplete_indices"] += 1
            continue
        if max(starts) >= min(ends):
            raise ValueError(f"index {i}: disjoint rank timers")
        rd = _timer_round(group, width)
        name = _observer_window(windows, min(starts))
        kind, ms = rd["kind"], rd["ms"]
        if "coverage" in summary:
            block = summary["coverage"].setdefault(name, dict(first=i, start_ns=min(starts), dummies=0, crossed=0))
            block.update(last=i, end_ns=max(ends))
            block["dummies"] += sum(s["dummy"] for s in group)
            block["crossed"] += sum(_observer_window(windows, t) != name for t in starts)
        rounds[name + "/" + kind].update(rounds=1, rows=rd["G"], chunks=rd["chunks"], prompt=rd["P"],
                                          gen_tokens=rd["verify"], ms=ms, row_ms=rd["G"] * ms,
                                          short_ranks=rd["short"], partial=int(rd["active"] != ranks))
        db.execute("insert into rounds values(?,?,?,?)", (i, kind, ms, name))
    summary["rounds"] = rounds
    if not rounds:
        raise ValueError("no complete synchronized device rounds")


def _observer_candidates(receive):
    """Consider exact IDs and the Rust frontend's delimited chat completion ID, never a session or prefix."""
    candidates = {}
    for field in ("external", "rid"):
        value = receive[field]
        if not value:
            continue
        candidates.setdefault(value, field)
        m = re.fullmatch(r"chatcmpl-([\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})(?:-[\w.-]+)?", value)
        if m:
            candidates.setdefault(m[1], "chatcmpl/" + field)
    return candidates


def _observer_client(db, receive):
    import json
    candidates = _observer_candidates(receive)
    matches = [(key, row[0]) for key in candidates
               if (row := db.execute("select record from client where id=?", (key,)).fetchone())]
    if not matches:
        return None, None
    key, record = matches[0]
    if len(matches) != 1 or not db.execute("update client set used=1 where id=? and used=0", (key,)).rowcount:
        raise ValueError(f"ambiguous client route for {receive['rid']}")
    return json.loads(record), candidates[key]


def _observer_batch(db, dp, wire, dummy, rows, counts):
    import json
    row = db.execute("""select i,sample,dummy,work,graph,lo,hi,reply,record,kind,ms,phase from timer
                        left join step using(i,dp) left join rounds using(i) where dp=? and wire=? and used=0""",
                     (dp, wire)).fetchone()
    if not row or row[2] != dummy:
        raise ValueError(f"rank {dp}: unmatched dispatch {wire}")
    i, sample, _, work, graph, lo, hi, reply, record, kind, ms, phase = row
    db.execute("update timer set used=1 where dp=? and i=?", (dp, i))
    prefill = [r[2] for r in rows if r[3]]
    decode = [r[2] for r in rows if not r[3]]
    observed = [len(prefill), sum(prefill), len(decode), sum(decode)]
    if json.loads(work) != [len(rows), sum(prefill) + sum(decode)]:
        raise ValueError(f"rank {dp} index {i}: schedule differs from dispatch")
    if record:
        s = json.loads(record)
        if observed != [s[k] for k in ("ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens")]:
            raise ValueError(f"rank {dp} index {i}: schedule differs from step")
    counts["joined_timers"] += 1
    counts["missing_output_rpc"] += int(sample is not None and not reply)
    counts["missing_graph"] += int(not dummy and graph == "null")
    return dict(i=i, wire=wire, sample=sample, output_seen=bool(reply) if sample is not None else None,
                graph=json.loads(graph), lo=lo, hi=hi, kind=kind, ms=ms, phase=phase)


def _observer_row(req, step, row, result, windows):
    key, ctx, n, prefill, spec, placeholders = row
    _, drafted, verified, raw, after, emitted, reason, cache = result
    totals = req["totals"]
    if (not isinstance(prefill, bool) or min(ctx, spec, placeholders) < 0 or n <= 0 or spec > n
            or any(x is not None and x < 0 for x in (drafted, verified, raw, after, emitted))
            or (raw is None) != (after is None) or (raw is not None and after > raw)
            or (req["reason"] and (reason or emitted is not None))):
        raise ValueError(f"invalid schedule or output for key {key}")
    kind = step["kind"] or "untimed"
    bucket = req["exposure"][kind]
    bucket["chunks" if prefill else "rows"] += 1
    bucket["prompt" if prefill else "gen_tokens"] += n
    if step["kind"]:
        ms = step["ms"]
        bucket["chunk_ms" if prefill else "row_ms"] += ms
        lo, hi = step["lo"], step["hi"]
        bucket["device_ns"] += hi - lo
        _add_window_exposure(bucket, windows, lo, hi)
        client = req["client"]
        if client and client["start_ns"] and client["end_ns"]:
            a, b = max(lo, client["start_ns"]), min(hi, client["end_ns"])
            if a < b:
                bucket["client_ns"] += b - a
                if client["ttft_s"] is not None:
                    first = client["start_ns"] + round(client["ttft_s"] * 1e9)
                    bucket["after_first_ns"] += max(0, b - max(a, first))
    totals["scheduled"] += n
    totals["prompt" if prefill else "gen_tokens"] += n
    totals["chunks" if prefill else "rows"] += 1
    totals["context_sum"] += ctx
    totals["spec_slots"] += spec
    totals["placeholders"] += placeholders
    if prefill and req["cache"] is not None:
        totals["scheduled_cached_prefix"] += min(n, max(0, sum(req["cache"][:2]) - ctx))
    if step["graph"]:
        req["graphs"][step["graph"][0]] += 1
    for field, value in zip(("drafted", "verified", "raw", "after", "emitted"), result[1:6]):
        if value is None:
            totals["missing_" + field] += 1
        else:
            totals[field] += value
    if raw is not None:
        totals["clipped"] += raw - after
    if cache is not None:
        if req["cache"] is not None and req["cache"] != cache:
            raise ValueError(f"conflicting cache counts for key {key}")
        req["cache"] = cache


def _indexed_result(req, step, row, result, e):
    """Keep prompt chunks and per-index generation evidence in result order."""
    _, ctx, n, prefill, spec, placeholders = row
    _, drafted, verified, raw, after, emitted, reason, _ = result
    i, totals = step["i"], req["totals"]
    if i <= req.get("last_index", -1):
        raise ValueError("non-increasing result index within request")
    req["last_index"] = i
    if emitted:
        req.setdefault("first_result_ns", e["wall_ns"])
        req["last_result_ns"] = e["wall_ns"]
        req["last_emitted_index"] = i
    if prefill:
        req.setdefault("chunks", []).append([i, ctx, n, raw, after, emitted, e["wall_ns"]])
        totals["prompt_emitted"] += emitted or 0
        totals["prompt_missing_emitted"] += int(emitted is None)
        return
    spans = req.setdefault("spans", [])
    if not spans or spans[-1][1] != i:
        spans.append([i, i])
    spans[-1][1] += 1
    req.setdefault("draws", []).append(raw)
    req.setdefault("handed", []).append(emitted)
    req.setdefault("kept", []).append(after)
    req.setdefault("first_decode_ns", step["lo"])
    req["last_decode_ns"] = step["hi"]
    totals["decode_context"] += ctx
    totals["decode_missing_drafted"] += int(drafted is None)
    totals["decode_missing_verified"] += int(verified is None)
    totals["decode_verified"] += verified or 0
    totals["decode_drafted"] += drafted or 0
    totals["decode_missing_emitted"] += int(emitted is None)
    totals["decode_no_handoff_after"] += 0 if emitted is not None else (after or 0)
    totals["decode_handoff_diff"] += int(emitted is not None and emitted != after)
    totals["decode_spec_mismatch"] += int(spec + 1 != n)
    totals["decode_rows_" + (step["phase"] or "untimed")] += 1
    if req["reason"]:
        totals["late_rows"] += 1


def _observer_core(db, path, dp, mp, counts, summary, windows, stop, detail, indexed=False):
    import json
    intake, requests, live, batches = {}, {}, {}, {}
    last_rpc = -1
    empty_scheduled = empty_pending = 0
    local_cleanup = summary["ranks"][dp]["startup_empty"] if not mp else 0

    def complete(key):
        req = requests[key]
        if not req["reason"] or req["pending"]:
            return
        del requests[key], req["pending"]
        totals = req["totals"]
        if req["cache"] is not None:
            local, external, computed = req["cache"]
            if min(req["cache"]) < 0 or local + external + computed != req["prompt"]:
                raise ValueError(f"rank {dp} key {key}: cache breakdown differs from prompt")
            totals.update(local=local, external=external, computed=computed)
        else:
            totals["missing_cache"] += 1
        r = req["client"]
        if r:
            for field, value in (("isl", req["prompt"]), ("osl", totals.get("emitted")),
                                 ("cache_read", sum(req["cache"][:2]) if req["cache"] else None)):
                if r[field] is not None and value is not None and r[field] != value:
                    totals[field + "_mismatch"] += 1
        group = summary["groups"][req["group"]]
        group.update(totals)
        group.update(requests=1, input_tokens=req["prompt"])
        for kind, bucket in req["exposure"].items():
            summary["exposure"][req["group"] + "/" + kind].update(bucket)
        summary["reasons"][req["reason"]] += 1
        db.execute("insert into finished values(?,?,?)", (dp, key, json.dumps(req, separators=(",", ":"))))

    def finish(key, rid, reason):
        if live.pop(rid, None) != key or key not in requests:
            raise ValueError(f"rank {dp}: unknown finish {key}, {rid}")
        requests[key]["reason"] = reason
        if prefix or indexed:
            requests[key]["finish_ns"] = e["wall_ns"]
        complete(key)

    prefix = "coverage" in summary
    end = windows[-1][2] if prefix else None
    for e in _observer_events(path, dp, "core", counts, prefix_end=end):
        if prefix:
            _observer_host(summary["host"][_observer_window(windows, e["wall_ns"])], e)
        phase, seq = e["phase"], e["seq"]
        if mp and (phase in ("dispatch", "device", "timer", "output") or (phase == "close" and e["pending"])):
            raise ValueError(f"rank {dp}: worker state on a multiprocessing core")
        if phase == "receive":
            intake[seq] = e
        elif phase == "add":
            rid = e["rid"]
            received = intake.pop(e["receive"], None)
            if (not received or (rid, e["client"]) != (received["rid"], received["client"])
                    or rid in live or e["previous"] is not None):
                raise ValueError(f"rank {dp}: ambiguous receive/add {seq}, {rid}")
            client, bridge = _observer_client(db, received)
            summary["bridges"][bridge or "unmatched"] += 1
            group = _export_group(client, stop) if client else "unmatched"
            live[rid] = seq
            requests[seq] = dict(dp=dp, key=seq, rid=rid, receive=e["receive"], external=received["external"],
                                 client_index=e["client"],
                                 receive_ns=received["wall_ns"], add_ns=e["wall_ns"], prompt=e["prompt"],
                                 client=client, group=group, bridge=bridge, pending=0, reason=None, cache=None,
                                 totals=collections.Counter(), graphs=collections.Counter(),
                                 exposure=collections.defaultdict(collections.Counter))
        elif phase == "finish":
            for key, rid in e["rows"]:
                finish(key, rid, e["reason"])
        elif phase == "terminal":
            # No add key: a terminal notification can follow reuse, or precede any add.
            counts["terminal_rids"] += len(e["rids"])
        elif phase == "schedule":
            for key in e["preempted"]:
                requests[key]["totals"]["preemptions"] += 1
            if not e["rows"]:
                counts["empty_schedules"] += 1
                empty_scheduled += 1
                continue
            members = {r[0]: r for r in e["rows"]}
            if len(members) != len(e["rows"]):
                raise ValueError(f"rank {dp}: repeated key in batch {seq}")
            for key in members:
                if key not in requests or requests[key]["reason"]:
                    raise ValueError(f"rank {dp}: unknown or retired key {key}")
                requests[key]["pending"] += 1
            for key, preemptions, replay_start, cache in e["admitted"]:
                if not members[key][3]:
                    raise ValueError(f"rank {dp}: admission is not prefill")
                req = requests[key]
                req["totals"]["admissions"] += 1
                if not preemptions and cache is not None:
                    if req["cache"] is not None or members[key][1] > sum(cache[:2]):
                        raise ValueError(f"rank {dp}: inconsistent cache admission for key {key}")
                    req["cache"] = cache
                    req["replay_start"] = replay_start
                    req["totals"]["replay_budget"] += sum(cache[:2]) - members[key][1]
            batches[seq] = dict(schedule=e, members=members)
        elif phase == "dispatch" and not mp:
            if e["dummy"]:
                _observer_batch(db, dp, seq, True, [], counts)
            elif not e["tokens"]:
                if local_cleanup:
                    local_cleanup -= 1
                elif empty_scheduled:
                    empty_scheduled -= 1
                    empty_pending += 1
                else:
                    raise ValueError(f"rank {dp}: unscheduled empty dispatch")
            elif e["b"] is not None:
                batch = batches[e["b"]]
                batch["step"] = _observer_batch(db, dp, e["b"], False, batch["schedule"]["rows"], counts)
        elif phase == "send":
            rpc, method, b = e["rpc"], e["method"], e["b"]
            if not mp or rpc is None or rpc <= last_rpc:
                raise ValueError(f"rank {dp}: unexpected send RPC {rpc}")
            last_rpc = rpc
            if method == "execute_dummy_batch" and b is None:
                _observer_batch(db, dp, rpc, True, [], counts)
            elif method == "execute_model" and b is None:
                if not empty_scheduled or not db.execute("delete from empty where dp=? and wire=?", (dp, rpc)).rowcount:
                    raise ValueError(f"rank {dp}: unmatched empty dispatch {rpc}")
                empty_scheduled -= 1
                empty_pending += 1
            elif method == "execute_model" and b in batches and "step" not in batches[b]:
                batch = batches[b]
                batch["step"] = _observer_batch(db, dp, rpc, False, batch["schedule"]["rows"], counts)
            elif (method == "sample_tokens" and b in batches and "sample" not in batches[b]
                  and batches[b].get("step", {}).get("sample") == rpc):
                batches[b]["sample"] = rpc
            else:
                raise ValueError(f"rank {dp}: unmatched {method} RPC {rpc} for batch {b}")
        elif phase == "result":
            b = e["b"]
            if b is not None:
                batch = batches.pop(b, {})
                if "step" not in batch or (mp and "sample" not in batch):
                    raise ValueError(f"rank {dp}: missing execution or sample for batch {b}")
                members, step = batch["members"], batch["step"]
                outputs = {r[0]: r for r in e["rows"]}
                if len(outputs) != len(e["rows"]) or outputs.keys() != members.keys():
                    raise ValueError(f"rank {dp}: result membership differs for batch {b}")
                counts["missing_get"] += int(e["get_ns"] is None)
                if detail:
                    print(json.dumps(dict(dp=dp, schedule=batch["schedule"], timer=step, result=e),
                                     separators=(",", ":")), file=detail)
                for key, row in members.items():
                    req, result = requests[key], outputs[key]
                    if prefix or indexed:
                        _indexed_result(req, step, row, result, e)
                    _observer_row(req, step, row, result, windows)
                    req["pending"] -= 1
                    if result[6] is not None:
                        finish(key, req["rid"], result[6])
                    else:
                        complete(key)
            elif e["rows"] or not empty_pending:
                raise ValueError(f"rank {dp}: result without a batch")
            else:
                empty_pending -= 1
            for key, rid, emitted, reason in e["extra"]:
                if key is None or live.get(rid) != key:
                    counts["unattributed_extra"] += 1
                    counts["unattributed_tokens"] += emitted
                else:
                    requests[key]["totals"]["extra_emitted"] += emitted
                    if reason:
                        finish(key, rid, reason)
    if prefix:
        summary["ranks"][dp].update(core_end_ns=e["wall_ns"], last_seq=e["seq"], core_close=phase == "close")
    if empty_scheduled or empty_pending:
        raise ValueError(f"rank {dp}: incomplete empty dispatch or result")
    if intake or requests or batches:
        raise ValueError(f"rank {dp}: outstanding receives={len(intake)}, requests={len(requests)}, batches={len(batches)}")


def vllm_observer_join(point, events, ranks, width, windows, requests_out, batches_out=None, *, qualified_prefix=False, device=None):
    """Join a closed TP1/PP1 capture by rank, add key, batch, RPC and index. Return coverage and grouped work."""
    import contextlib, json, sqlite3, tempfile
    from pathlib import Path
    _check_observer_outputs(requests_out, batches_out)
    streams, anchors = {}, {}
    for path in events.glob("events-*.jsonl"):
        with path.open() as f:
            first = json.loads(f.readline())
        dp, role, pid = first["dp"], first["role"], first["pid"]
        if (role not in ("core", "worker") or not 0 <= dp < ranks or (dp, role) in streams
                or path.name != f"events-{dp}-{pid}.jsonl"):
            raise ValueError(f"unexpected or ambiguous observer stream {path.name}")
        streams[dp, role] = path
    if any((dp, "core") not in streams for dp in range(ranks)) or len(streams) not in (ranks, ranks * 2):
        raise ValueError("need exactly one core per rank and either one worker each or local execution")
    mp = len(streams) == ranks * 2
    if qualified_prefix and not mp:
        raise ValueError("prefix qualification requires independently closed workers")
    stop = next(hi for name, lo, hi in windows if name == "sending")
    counts = collections.Counter()
    summary = dict(windows_ns=windows, counts=counts, ranks={}, bridges=collections.Counter(), reasons=collections.Counter(),
                   groups=collections.defaultdict(collections.Counter), exposure=collections.defaultdict(collections.Counter),
                   incomplete_indices=0, unmatched_exports=collections.Counter())
    host = None
    if qualified_prefix:
        summary.update(coverage={}, host=collections.defaultdict(collections.Counter), scope="observed prefix only")

        def host(t):
            return summary["host"][_observer_window(windows, t)]
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(sqlite3.connect(Path(tmp) / "join.db")))
        db.executescript("""
            pragma journal_mode=off;
            pragma cache_size=-32768;
            create table client(id text primary key, record text, used integer default 0);
            create table step(i integer, dp integer, record text, primary key(i,dp)) without rowid;
            create table timer(i integer, dp integer, wire integer not null, sample integer, dummy integer,
                               work text, graph text, lo integer, hi integer, reply integer default 0,
                               used integer default 0, primary key(i,dp), unique(dp,wire), unique(dp,sample)) without rowid;
            create table empty(dp integer, wire integer, primary key(dp,wire));
            create table rounds(i integer primary key, kind text, ms real, phase text);
            create table finished(dp integer, key integer, record text, primary key(dp,key)) without rowid;
        """)
        for r in _iter_aiperf_request_records(point / "aiperf/profile_export.jsonl", work=True, timestamps=True):
            if not r["x_request_id"]:
                counts["missing_export_id"] += 1
                summary["unmatched_exports"][_export_group(r, stop)] += 1
            elif not db.execute("insert or ignore into client(id,record) values(?,?)",
                                (r["x_request_id"], json.dumps(r))).rowcount:
                raise ValueError(f"ambiguous exported ID {r['x_request_id']}")
            counts["exports"] += 1
        role = "worker" if mp else "core"
        for dp in range(ranks):
            path = streams[dp, role]
            anchors[dp] = int(path.stem.split("-")[-1])
            first_send = None
            if mp:
                core = _observer_events(streams[dp, "core"], dp, "core", collections.Counter())
                with contextlib.closing(core):
                    first_send = next((e for e in core if e["phase"] == "send"), None)
            summary["ranks"][dp] = _observer_timers(db, path, dp, role, counts if mp else collections.Counter(),
                                                    first_send, host=host)
        if device:
            if not mp:
                raise ValueError("device events require separate workers")
            summary["anchors"] = {}
        counts["pending"] = sum(len(r["pending"]) for r in summary["ranks"].values())
        if len({r["timers"] for r in summary["ranks"].values()}) != 1:
            raise ValueError("unequal rank timer counts at shutdown")
        _observer_rounds(db, point / "server.stdout.log", ranks, width, anchors, windows, summary)
        detail = None
        if batches_out:
            directory = stack.enter_context(tempfile.TemporaryDirectory(dir=batches_out.parent))
            detail = stack.enter_context((Path(directory) / "batches").open("x"))
        for dp in range(ranks):
            _observer_core(db, streams[dp, "core"], dp, mp, counts, summary, windows, stop, detail, device is not None)
            if device:
                device.v_rank(dp, streams, summary["ranks"][dp], summary["anchors"][dp])
        if db.execute("select 1 from timer where used=0 limit 1").fetchone() or db.execute("select 1 from empty").fetchone():
            raise ValueError("dispatch without matching core operation")
        for record, in db.execute("select record from client where used=0"):
            summary["unmatched_exports"][_export_group(json.loads(record), stop)] += 1
        if qualified_prefix or device:
            if (counts["receive"] != counts["add"] or counts["add"] != sum(g["requests"] for g in summary["groups"].values())
                    or counts["result"] != counts["schedule"] or counts["unattributed_extra"]
                    or counts["terminal_rids"] or counts["missing_output_rpc"] or summary["unmatched_exports"]):
                raise ValueError("prefix has unresolved requests, output or terminals")
            summary["pending_work"] = [list(r) for r in db.execute(
                "select dp,i,dummy,work from timer where lo is null order by dp,i")]
        if detail:
            detail.close()
            os.link(detail.name, batches_out)
        with requests_out.open("x") as f:
            for record, in db.execute("select record from finished order by dp,key"):
                print(record, file=f)
        counts["matched_exports"] = counts["exports"] - sum(summary["unmatched_exports"].values())
        counts["unmatched_adds"] = counts["add"] - counts["matched_exports"]
        return summary


def _ts_events(path, rank, pid, control):
    import json
    closed, last = False, 0
    with path.open("rb") as stream:
        for seq, line in enumerate(stream, 1):
            e = json.loads(line)
            if (not line.endswith(b"\n") or closed or e["dropped"] != 0
                    or (e["v"], e["rank"], e["pid"], e["seq"]) != (1, rank, pid, seq)
                    or not _observer_clock_ok(e, last)
                    or (control and (e["dp"] != rank or (seq == 1) != (e["event"] == "open")))):
                raise ValueError(f"{path.name}:{seq}: identity, clock, partial line, sequence or drops")
            closed, last = e["event"] == "close", e["mono_ns"]
            yield e
    if not closed:
        raise ValueError(f"{path.name}: missing close")


def _ts_index(db, dp, pid, control, forward, ranks, width, summary):
    """Index launches first. Active forwards can be written after a later idle forward."""
    import json
    stats = summary["ranks"][dp] = collections.Counter()
    launched = dispatched = 0
    for e in _ts_events(forward, dp, pid, False):
        f = e["forward"]
        if e["event"] == "close":
            if f is not None or e["dispatched"] != launched or dispatched > launched:
                raise ValueError(f"rank {dp}: forward trailer count")
            continue
        if (e["event"] != "forward" or not 1 <= f["index"] <= e["dispatched"] or e["dispatched"] < dispatched
                or not 0 < f["mono_ns"] <= f["submitted_ns"] <= e["mono_ns"] or f["wall_ns"] <= 0):
            raise ValueError(f"rank {dp}: invalid launch")
        a, b = f["sync_begin_ns"], f["sync_end_ns"]
        if f["rows"]:
            if not f["submitted_ns"] <= a <= b <= e["mono_ns"]:
                raise ValueError(f"rank {dp}: copy clock")
            stats["copy_wait_ns"] += b - a
        elif a is not None or b is not None:
            raise ValueError(f"rank {dp}: idle copy")
        stats["submit_ns"] += f["submitted_ns"] - f["mono_ns"]
        for key in ("decode", "prefill"):
            stamp = f[key + "_ns"]
            if (stamp is None) != (f[key] is None) or (stamp is not None and not f["mono_ns"] <= stamp <= f["submitted_ns"]):
                raise ValueError(f"rank {dp}: {key} graph clock")
        db.execute("insert into launch values(?,?,?)", (dp, f["index"], json.dumps(f)))
        launched += 1
        dispatched = e["dispatched"]

    i, previous, agreement, phase = 0, 0, None, "serve"
    for e in _ts_events(control, dp, pid, True):
        event = e["event"]
        stats[event] += 1
        if event == "phase":
            phase = e["phase"]
        if (event not in ("agreement", "dispatch", "verify", "commit")
                and not (event == "finish" and e["from_verify"]) and e["index"] != i):
            raise ValueError(f"rank {dp}: stale {event} marker")
        if (phase not in ("startup", "serve") or e["phase"] != phase
                or (event == "open" and e["verify_width"] != width)):
            raise ValueError(f"rank {dp}: unexpected phase or verify width")
        if event == "agreement":
            if agreement or e["index"] != i + 1 or not 0 < e["begin_ns"] <= e["returned_ns"] <= e["mono_ns"]:
                raise ValueError(f"rank {dp}: agreement order or clock")
            agreement = [e[k] for k in ("tokens", "sizes", "extends")]
            if any(len(v) != ranks for v in agreement) or not any(agreement[0]):
                raise ValueError(f"rank {dp}: invalid agreement")
            stats["agreement_ns"] += e["returned_ns"] - e["begin_ns"]
        elif event == "dispatch":
            i += 1
            rows, inputs, n = e["rows"], e["input"], len(e["prompt"])
            if (not agreement or e["index"] != i or len(rows) != len(inputs) or n > len(rows)
                    or e["idle"] != (not rows) or len(e["prefix"]) != n or len(e["replay"]) != n
                    or any(x <= 0 for x in inputs) or any(x != width for x in inputs[n:])
                    or [v[dp] for v in agreement] != [sum(inputs), len(rows), n]
                    or [j for j, rid in e["unresolved"]] != [j for j, r in enumerate(rows) if r is None]):
                raise ValueError(f"rank {dp} index {i}: dispatch differs from agreement or row layout")
            rec = db.execute("select data from launch where dp=? and i=?", (dp, i)).fetchone()
            f = json.loads(rec[0]) if rec else None
            if (not f or (phase, len(rows)) != (f["phase"], f["rows"]) or f["mono_ns"] <= previous
                    or (not rows and f["first_id"] is not None)
                    or (rows and rows[0] and rows[0][0] != f["first_id"])):
                raise ValueError(f"rank {dp} index {i}: missing or mismatched forward")
            previous = f["mono_ns"]
            stats["idle"] += int(e["idle"])
            stats["unresolved"] += len(e["unresolved"])
            stats["inputs"] += sum(inputs)
            stats["decode_rows"] += len(rows) - n
            stats["chunks"] += n
            stats["prompt_tokens"] += sum(inputs[:n])
            stats["decode_graph"] += int(f["decode"] is not None)
            stats["prefill_graph"] += int(f["prefill"] is not None)
            if f["decode"] is not None:
                size = f["decode"][1]
                if size < len(rows):
                    raise ValueError(f"rank {dp} index {i}: undersized decode graph")
                stats["decode_padding_rows"] += size - len(rows)
            if rows:
                db.execute("insert into active_batch values(?,?,?,?,?,?)",
                           (dp, i, e["wall_ns"], len(rows), n, sum(inputs)))
            vectors = json.dumps(agreement)
            if dp == 0:
                mixed = sum(agreement[2])
                kind = ("M" if sum(agreement[1]) > mixed else "P") if mixed else "D"
                db.execute("insert into rounds(i,phase,vectors,t,kind) values(?,?,?,?,?)",
                           (i, phase, vectors, e["wall_ns"], kind))
            elif not db.execute("update rounds set t=min(t,?) where i=? and phase=? and vectors=?",
                                (e["wall_ns"], i, phase, vectors)).rowcount:
                raise ValueError(f"rank {dp} index {i}: peer disagreement")
            agreement = None
        elif event == "admit":
            if e["id"] <= 0 or not e["rid"]:
                raise ValueError("invalid admission")
            db.execute("insert into admissions values(?,?,?,?)", (dp, e["id"], e["rid"], _ts_wire(e["rid"])))
        elif event == "close":
            if agreement or i != launched or e["index"] != i or not i or i != summary.setdefault("rounds", i):
                raise ValueError(f"rank {dp}: incomplete dispatch or unequal rank counts")
        elif event == "apply":
            hi = e["wall_ns"]
            db.execute("insert into updates values(?,?,?)", (dp, hi-e["mono_ns"]+e["begin_ns"], hi))
        elif event not in ("open", "phase", "verify", "commit", "abort", "finish", "send",
                           "load", "reduce_load", "plan"):
            raise ValueError(f"rank {dp}: unknown event {event}")


def _ts_wire(rid):
    # The gateway appends a UUID. Do not truncate arbitrary identifiers to 36 characters.
    uuid = r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
    match = re.fullmatch(f"({uuid})-{uuid}", rid)
    return match[1] if match else rid


def _ts_log_clock(db, path, ranks, width, windows, summary):
    """Pair the profile log in local dispatch order. Idle ranks emit no batch line."""
    start, end = windows[1][1], windows[-1][2]
    sql = "select i,t,rows,chunks,inputs from active_batch where dp=? and t>=? and t<? order by i"
    batches = [iter(db.execute(sql, (dp, start, end))) for dp in range(ranks)]
    with path.open(errors="replace") as stream:
        for line in stream:
            if " batch." not in line:
                continue
            e = parse_line(line)
            if not e or e["kind"] not in ROUND_LINE_KINDS:
                continue
            t = round(e["ts"] * 1e9)
            if not start <= t < end:
                continue
            dp = e["dp_rank"]
            item = next(batches[dp], None)
            if not item or item[2:] != (e["running"], e.get("new_seq", 0), line_moe_rows(e, width)):
                raise ValueError(f"rank {dp}: profile log and indexed batch differ at {t}")
            i, stamp = item[:2]
            stats = summary["ranks"][dp]
            stats["log_lines"] += 1
            stats["max_stamp_delta_ns"] = max(stats["max_stamp_delta_ns"], abs(t-stamp))
            db.execute("update rounds set logged=min(coalesce(logged,?),?) where i=?", (t, t, i))
    if any(next(it, None) for it in batches):
        raise ValueError("missing profile batch log lines")
    db.execute("update rounds set t=logged where logged is not null")


def _ts_clock(db, windows, summary):
    """The same lag as dp_rounds, keyed by consensus index instead of nearest timestamps."""
    import json
    start, end = windows[1][1], windows[-1][2]
    prev, sums = 0, collections.Counter()
    query = """select r.i,r.t,r.kind,r.vectors,a.t,b.t,r.phase,a.phase,b.phase
               from rounds r left join rounds a on a.i=r.i+? left join rounds b on b.i=r.i+? order by r.i"""
    for i, t, kind, vectors, lo, hi, phase, first, last in db.execute(query, (ROUND_LAG, ROUND_LAG + 1)):
        if t <= prev:
            raise ValueError(f"non-increasing dispatch clock at index {i}")
        prev = t
        window = _observer_window(windows, t)
        key = phase + "/" + window + "/" + kind
        stats = summary["dispatch"][key]
        tokens, sizes, extends = json.loads(vectors)
        stats.update(rounds=1, rows=sum(sizes)-sum(extends), chunks=sum(extends), inputs=sum(tokens))
        if hi is None or phase != first or phase != last or (start <= t < end <= hi):
            lo = hi = None
            stats["untimed"] += 1
            stats["untimed_rows"] += sum(sizes) - sum(extends)
        else:
            stats["lag_ns"] += hi - lo
        db.execute("update rounds set lo=?,hi=?,window=?,elapsed=?,mixed=?,untimed=? where i=?",
                   (lo, hi, window, sums["elapsed"], sums["mixed"], sums["untimed"], i))
        if hi is None:
            sums["untimed"] += 1
        else:
            sums["elapsed"] += hi - lo
            sums["mixed"] += (hi - lo) * (kind != "D")
        if kind != "D" and phase == "serve" and start <= t < end and hi is not None:
            db.execute("insert into openings values(?,?)", (hi, i + 1))


def _credit_export_key(db, r, native_phase):
    """Map a result ID to the HTTP origin, keeping the raw phase on the export."""
    key = r["x_request_id"]
    phase = native_phase(r["phase"], r["phase_index"]) if native_phase else r["phase_index"]
    row = db.execute("""select x.phase_index,x.credit,a.request,a.result_request from credit.exports x
                        join credit.attempts a using(phase_index,credit) where x.request=?""", (key,)).fetchone()
    if (not row or type(r["credit"]) is not int or type(phase) is not int or row[:2] != (phase, r["credit"])
            or (row[3] or row[2]) != key):
        raise ValueError(f"wrong credit database for {key}")
    return row[2]


def _observer_clients(db, point, credits, stop, summary):
    import json
    if credits:
        db.execute("attach database ? as credit", (credits.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",))
        native = db.execute("select 1 from credit.sqlite_master where type='table' and name='worker_prefixes'").fetchone()
        native_phase = _load_request_times_module()._credit_phase if native else None
        for row in db.execute("""select phase_index,credit,request,result_request,disposition,cancelled,error,
                                        included,content_count,partial,response_id,response_header from credit.lifecycle"""):
            summary["counts"]["attempts"] += 1
            if row[2] is None:
                summary["counts"]["attempts_without_request"] += 1
                continue
            attempt = dict(zip(("phase_index", "credit", "request", "result_request", "disposition", "cancelled",
                                "error", "included", "content_count", "partial", "response_id", "response_header"), row))
            db.execute("insert into client(id,attempt) values(?,?)", (row[2], json.dumps(attempt)))
    records = _iter_aiperf_request_records(point / "aiperf/profile_export.jsonl", work=True, timestamps=True,
                                           gap_summary=True, attempts=True)
    for r in records:
        key = r["x_request_id"]
        summary["counts"]["exports"] += 1
        summary["counts"]["scored_exports"] += int(_export_group(r, stop) in ("sending", "drain"))
        if not key:
            if credits:
                raise ValueError("missing export identity with credit database")
            summary["unmatched_exports"][_export_group(r, stop)] += 1
            continue
        if credits:
            key = _credit_export_key(db, r, native_phase)
            if key is None:
                summary["unmatched_exports"][_export_group(r, stop)] += 1
                continue
        db.execute("insert or ignore into client(id) values(?)", (key,))
        if not db.execute("update client set record=? where id=? and record is null", (json.dumps(r), key)).rowcount:
            raise ValueError(f"ambiguous exported ID {key}")
    if credits and db.execute("select count(*) from credit.exports").fetchone()[0] != summary["counts"]["exports"]:
        raise ValueError("credit/export counts differ")


def _ts_admit(db, dp, e, stop):
    import json
    rid, key = e["rid"], _ts_wire(e["rid"])
    matches = db.execute("select id,record,attempt from client where id in (?,?)", (rid, key)).fetchall()
    r = attempt = None
    bridge = "absent"
    if matches:
        x, record, credit = matches[0]
        if len(matches) > 1 or db.execute(
                "select count(*) from admissions where rid=? or wire=?", (x, x)).fetchone()[0] != 1:
            bridge = "ambiguous"
        else:
            bridge = "exact" if x == rid else "gateway_uuid"
            r = json.loads(record) if record else None
            attempt = json.loads(credit) if credit else None
            db.execute("update client set used=1 where id=?", (x,))
    group = _export_group(r, stop) if r else "unexported" if attempt else "unmatched"
    return dict(dp=dp, id=e["id"], rid=rid, phase=e["phase"], admit_ns=e["wall_ns"], prompt=e["prompt"],
                limit=e["limit"], pending_abort=e["pending_abort"], client=r, attempt=attempt, bridge=bridge,
                group=group, totals=collections.Counter(), exposure=collections.defaultdict(collections.Counter),
                committed=0, verifies=0, cached=0, finish=None, inflight=0)


def _ts_row(req, dispatch, j, result, raw, flags, step, windows, width, graph, apply_ns):
    """Use commit deltas, never the stale context at dispatch, to classify each returned row."""
    i, kind, lo, hi, phase = step
    _, context, computed, cache = dispatch["rows"][j]
    n = dispatch["input"][j]
    prompt = j < len(dispatch["prompt"])
    totals = req["totals"]
    if result is None:
        end = req["finish"]
        if not end:
            raise ValueError(f"index {i}: vanished admission {req['id']}")
        retired = not end["from_verify"] or end["index"] != i
        result = [end[k] for k in ("committed", "verifies", "cached")]
    else:
        if req["finish"]:
            raise ValueError(f"index {i}: commit after finish")
        retired = False
    out, verifies, cached = result
    delta, verified = out - req["committed"], verifies - req["verifies"]
    if (min(context, computed, cache, delta, raw, flags) < 0 or delta > raw or cached < req["cached"]
            or verified not in (0, 1) or (verified and (prompt or retired or flags & 2))
            or (retired and delta) or (not prompt and raw > width)):
        raise ValueError(f"index {i}: invalid output or verification counters")
    req.update(committed=out, verifies=verifies, cached=cached)
    totals.update(raw=raw, flagged=int(bool(flags)), context_sum=context, computed_sum=computed, prior_cache_sum=cache)
    if prompt:
        prefix, again, full = (dispatch[k][j] for k in ("prefix", "replay", "prompt"))
        if min(prefix, again) < 0 or again > n or full != req["prompt"]:
            raise ValueError(f"index {i}: invalid prompt chunk")
        totals.update(chunks=1, prompt=n, replay=again, new=n-again)
        req.setdefault("prefix", prefix)
        req["last_chunk"] = i
        category = "prompt"
    else:
        totals.update(rows=1, gen_tokens=n, verified=verified, padding=int(bool(flags & 2)), decode_context=context)
        totals["decode_rows_" + phase] += 1
        if verified:
            category = "verified"
            req.setdefault("first_verify", i)
            if i != req["first_verify"] + verifies - 1:
                totals["noncontiguous"] += 1
            req["last_verify"] = i
            totals.update(returned_verified=raw, clipped=raw-delta, retained=delta, clipped_rows=int(raw > delta))
            totals[f"returned_{raw}"] += 1
            if req["finish"] and req["finish"]["from_verify"] and req["finish"]["index"] == i:
                req["terminal_return"] = raw
        else:
            category = "discarded"
            totals["discarded"] += 1
            req["last_discard"] = i
    if not verified:
        totals["unused_samples"] += raw - delta
    bucket = req["exposure"][category + "/" + kind]
    bucket["rows"] += 1
    bucket[phase + "_dispatch"] += 1
    bucket[graph] += 1
    if apply_ns:
        bucket["apply_overlap_ns"] += apply_ns
    if hi is None:
        bucket["untimed"] += 1
        return category, delta
    bucket["lag_ns"] += hi - lo
    _add_window_exposure(bucket, windows, lo, hi)
    client = req["client"]
    if client and client["start_ns"] and client["end_ns"] and client["ttft_s"] is not None:
        first = client["start_ns"] + round(client["ttft_s"] * 1e9)
        bucket["after_first_ns"] += max(0, min(hi, client["end_ns"]) - max(lo, first))
    return category, delta


def _ts_compare(db, req, replay, summary):
    """Test the terminal and nearest-first openings against actual, individually verified indices."""
    r, end, totals = req["client"], req["finish"], req["totals"]
    if not end:
        return
    stats = summary["model"]
    count = req["verifies"]
    actual = req.get("first_verify")
    scored = req["group"] in ("sending", "drain")
    stats["finished"] += 1
    stats["scored"] += int(scored)
    stats["incomplete_delivery"] += int(req["incomplete"])
    if r:
        for key, value in (("isl", req["prompt"]), ("osl", req["committed"]), ("cache_read", req["cached"])):
            if r[key] is not None:
                stats[key + "_mismatches"] += int(r[key] != value)
    observed = collections.Counter()
    for key, exposure in req["exposure"].items():
        if key.startswith("verified/"):
            observed.update(exposure)
            if key != "verified/D":
                observed["mixed_ns"] += exposure["lag_ns"]
    check = req["model"] = dict(verified_ns=observed["lag_ns"], mixed_ns=observed["mixed_ns"],
                                untimed=observed["untimed"], contiguous=not totals["noncontiguous"],
                                prompt_delta=totals["prompt"] - (req["prompt"] - max(0, req["cached"] - replay)),
                                replay_delta=totals["replay"] - min(req["cached"], replay))
    if req["phase"] != "serve" or req["group"] == "warmup":
        return
    if scored and r["cid"]:
        db.execute("insert or ignore into sessions values(?,?)", (r["cid"], req["dp"]))
    finish = db.execute("select i from rounds where t>=? order by t limit 1", (end["wall_ns"],)).fetchone()
    opening = None
    if scored and r["start_ns"] and r["ttft_s"] is not None:
        first = r["start_ns"] + round(r["ttft_s"] * 1e9)
        candidates = [db.execute(f"select t,i from openings where t{op}? order by t {order} limit 1",
                                 (first,)).fetchone() for op, order in (("<=", "desc"), (">", "asc"))]
        nearest = min((v for v in candidates if v), key=lambda v: abs(v[0] - first), default=None)
        opening = nearest[1] if nearest else None
    check["trailing"] = totals["discarded"] == 1 and req.get("last_discard") == req.get("last_chunk", -1) + count + 1
    check["prompt_adjacent"] = not count or actual == req.get("last_chunk", -1) + 1
    cohort = "scored" if scored else "other"
    for key in ("trailing", "prompt_adjacent", "contiguous"):
        stats[cohort + "_" + key + "_miss"] += int(not check[key])
    for key in ("prompt_delta", "replay_delta"):
        stats[cohort + "_" + key + "_miss"] += int(check[key] != 0)
    if summary["forced"] is not None:
        low, high = math.floor(summary["forced"]), math.ceil(summary["forced"])
        short = sum(totals[f"returned_{n}"] for n in range(low))
        check["short_terminal"] = int(req.get("terminal_return", low) < low)
        check["short_interior"] = short - check["short_terminal"]
        check["long_return"] = count - sum(totals[f"returned_{n}"] for n in range(high + 1))
        for field in ("short_terminal", "short_interior", "long_return"):
            stats[cohort + "_" + field] += check[field]
    for name, start in (("terminal", finish[0] - 1 - count if finish else None), ("first", opening)):
        if start is None:
            stats[cohort + "_" + name + "_missing"] += 1
            continue
        test = check[name] = dict(start=start, actual=actual, count=count)
        if count:
            test["matches"] = actual == start and check["contiguous"]
            stats[cohort + "_" + name + "_miss"] += int(not test["matches"])
        pair = db.execute("""select b.elapsed-a.elapsed,b.mixed-a.mixed,b.untimed-a.untimed
                             from rounds a join rounds b on b.i=a.i+? where a.i=?""", (count, start)).fetchone()
        if pair and not pair[2]:
            test.update(lag_ns=pair[0], mixed_ns=pair[1])
            if not observed["untimed"]:
                test.update(error_ns=pair[0]-observed["lag_ns"], mixed_error_ns=pair[1]-observed["mixed_ns"])
                stats[cohort + "_" + name + "_absolute_ns"] += abs(test["error_ns"])
        else:
            stats[cohort + "_" + name + "_untimed"] += 1
    if (scored and r["osl"] and r["osl"] > 1 and r["itl_ms"] is not None and not req["incomplete"]
            and not observed["untimed"] and req["committed"] == r["osl"] and count and "lag_ns" in check.get("first", {})):
        y = r["osl"] - 1
        db.execute("insert into tail values(?,?,?,?,?)", (req["dp"], req["id"], r["itl_ms"],
                   observed["lag_ns"] / 1e6 / y, check["first"]["lag_ns"] / 1e6 / y))


def _ts_control(db, dp, pid, path, windows, width, replay, summary, detail, device=None):
    import json
    active, pending, released = {}, {}, collections.defaultdict(collections.deque)
    stop = windows[1][2]
    counts, committing = summary["counts"], None

    def save(req, closing=False):
        end, totals = req["finish"], req["totals"]
        if not closing and (not end or req["inflight"] or totals["delivered"] < end["streamed"]
                            or (end["terminal"] and not req.get("terminal_send"))):
            return
        if end and (req["committed"], req["verifies"], req["cached"]) != (
                end["committed"], end["verifies"], end["cached"]):
            raise ValueError(f"rank {dp}: finish counters differ for {req['id']}")
        req["incomplete"] = (not end or totals["delivered"] != end["streamed"]
                             or (end["terminal"] and not req.get("terminal_send")))
        counts["incomplete"] += int(req["incomplete"])
        counts["unfinished"] += int(not end)
        counts["matched_exports"] += int(req["client"] is not None)
        counts["ambiguous"] += int(req["bridge"] == "ambiguous")
        _ts_compare(db, req, replay, summary)
        group = req["group"]
        summary["groups"][group].update(totals)
        summary["groups"][group].update(requests=1, output=req["committed"], cached=req["cached"])
        for kind, bucket in req["exposure"].items():
            summary["exposure"][group + "/" + kind].update(bucket)
        db.execute("insert into finished values(?,?,?)", (dp, req["id"], json.dumps(req)))
        del active[req["id"]]

    for e in _ts_events(path, dp, pid, True):
        event, i = e["event"], e["index"]
        if device:
            device.t_event(e, active)
        if detail and event in ("agreement", "send", "abort", "finish"):
            print(json.dumps(e), file=detail)
        if event == "admit":
            active[e["id"]] = _ts_admit(db, dp, e, stop)
            counts["admissions"] += 1
            counts["pending_abort"] += int(e["pending_abort"])
        elif event == "abort":
            if e["id"] is None:
                counts["abort_without_id"] += 1
            else:
                req = active[e["id"]]
                if e["rid"] != req["rid"]:
                    raise ValueError("wrong abort identity")
                req["abort"] = e
                req["totals"]["aborts"] += 1
        elif event == "dispatch":
            if e["idle"]:
                if detail:
                    launch, = db.execute("select data from launch where dp=? and i=?", (dp, i)).fetchone()
                    print(json.dumps(dict(dispatch=e, forward=json.loads(launch))), file=detail)
                continue
            ids = set()
            for row in e["rows"]:
                if row is not None:
                    req = active[row[0]]
                    if row[0] in ids or req["finish"]:
                        raise ValueError(f"rank {dp}: repeated or retired admission in dispatch {i}")
                    if row[1] != req["prompt"] + req["committed"] or row[3] != req["cached"]:
                        raise ValueError(f"rank {dp} index {i}: stale context or cache for {row[0]}")
                    ids.add(row[0])
                    req["inflight"] += 1
            pending[i] = e
        elif event == "verify":
            if (committing is not None or i not in pending or i != next(iter(pending))
                    or not 0 < e["begin_ns"] <= e["returned_ns"] <= e["mono_ns"]):
                raise ValueError(f"rank {dp}: out-of-order verification {i}")
            committing = e
        elif event == "finish":
            if e["from_verify"] and (not committing or committing["index"] != i):
                raise ValueError(f"rank {dp}: wrong finish index {i}")
            if e["id"] == 0:
                counts["rejected"] += 1
            else:
                req = active[e["id"]]
                if req["finish"] or req["rid"] != e["rid"] or not 0 <= e["streamed"] <= e["committed"]:
                    raise ValueError(f"rank {dp}: wrong terminal identity or counts")
                req["finish"] = e
                summary["reasons"][str(e["reason"])] += 1
                if e["from_verify"] and not any(r and r[0] == e["id"] for r in pending[i]["rows"]):
                    raise ValueError("terminal row outside committed batch")
                save(req)
            if e["terminal"] or (e["id"] and req["totals"]["delivered"] < e["streamed"]):
                released[e["rid"]].append(e["id"])
        elif event == "commit":
            if not committing or committing["index"] != i:
                raise ValueError(f"rank {dp}: missing verification {i}")
            dispatch = pending.pop(i)
            rows = dispatch["rows"]
            flags = committing["flags"] if committing["flags"] is not None else [0] * len(rows)
            if not len(rows) == len(e["rows"]) == len(committing["lengths"]) == len(flags):
                raise ValueError(f"rank {dp}: result shape at {i}")
            step = db.execute("select i,kind,lo,hi,window from rounds where i=?", (i,)).fetchone()
            launch, = db.execute("select data from launch where dp=? and i=?", (dp, i)).fetchone()
            launch = json.loads(launch)
            graph = "decode_graph" if launch["decode"] else "prefill_graph" if launch["prefill"] else "no_graph"
            lo, hi = step[2:4]
            apply_ns = 0
            if lo is not None:
                for a, b in db.execute("select lo,hi from updates where dp=? and hi>? order by hi", (dp, lo)):
                    if a >= hi:
                        break
                    apply_ns += min(hi, b) - max(lo, a)
            if device:
                device.t_verify(dispatch, committing)
            for j, row in enumerate(rows):
                raw = committing["lengths"][j]
                if row is None:
                    if e["rows"][j] is not None:
                        raise ValueError("unresolved admission acquired a result")
                    counts["unresolved_inputs"] += dispatch["input"][j]
                    counts["unresolved_samples"] += raw
                    continue
                req = active[row[0]]
                outcome = _ts_row(req, dispatch, j, e["rows"][j], raw, flags[j], step, windows, width, graph, apply_ns)
                if device:
                    device.t_row(req, j, raw, flags[j], *outcome)
                req["inflight"] -= 1
                save(req)
            if device:
                device.t_commit(e)
            if detail:
                print(json.dumps(dict(dispatch=dispatch, forward=launch, verify=committing, commit=e,
                                      clock=step, apply_overlap_ns=apply_ns)), file=detail)
            committing = None
        elif event == "send":
            for key, rid, n, total, reason in e["rows"]:
                if (key is None) == (rid is None):
                    raise ValueError("ambiguous send")
                if key is None:
                    if not released.get(rid):
                        raise ValueError(f"unmatched released send {rid}")
                    # A single send can drain earlier chunks as well as the terminal output.
                    key = released[rid][0]
                    if key == 0 or reason is not None or (
                            not active[key]["finish"]["terminal"] and total == active[key]["finish"]["streamed"]):
                        released[rid].popleft()
                        if not released[rid]:
                            del released[rid]
                    if key == 0:
                        counts["rejected_send"] += 1
                        continue
                req = active[key]
                if (min(n, total) < 0 or total > req["committed"] or total < req.get("sent_total", 0)
                        or req["totals"]["delivered"] + n > total
                        or (reason is not None and (not rid or reason != req["finish"]["reason"]
                                                  or total != req["finish"]["committed"]))):
                    raise ValueError(f"rank {dp}: inconsistent send for {key}")
                req["totals"].update(delivered=n, sends=1)
                req.update(sent_total=total, last_send_ns=e["wall_ns"], terminal_send=reason is not None)
                req.setdefault("first_send_ns", e["wall_ns"])
                save(req)
        elif event in ("load", "reduce_load", "plan", "apply"):
            if detail:
                print(json.dumps(e), file=detail)
            phase = _observer_window(windows, e["wall_ns"])
            group = summary["updates"][phase + "/" + event]
            group["events"] += 1
            if event != "plan":
                if e["begin_ns"] > e["mono_ns"]:
                    raise ValueError("update clock")
                group["host_ns"] += e["mono_ns"] - e["begin_ns"]
            if event == "apply":
                group["layers"] += len(e["layers"])
    if pending or committing:
        raise ValueError(f"rank {dp}: missing result at close")
    while active:
        save(next(iter(active.values())), closing=True)


def _ts_tail(db, summary, output):
    """Intersect three independently selected inclusive bands on the same complete client cohort."""
    import json
    n, = db.execute("select count(*) from tail").fetchone()
    tail = summary["tail"] = dict(eligible=n, excluded=summary["counts"]["scored_exports"] - n,
                                  band=[.89, .91], thresholds={}, counts=collections.Counter(),
                                  exposure=collections.defaultdict(collections.Counter))
    if n:
        for field in ("client", "observed", "predicted"):
            db.execute(f"create index by_{field} on tail({field})")
            values = []
            for q in (.89, .9, .91):
                pos = (n - 1) * q
                pair = db.execute(f"select {field} from tail order by {field} limit 2 offset ?", (int(pos),))
                values.append(percentile([x for x, in pair], pos - int(pos)))
            tail["thresholds"][field] = values
    query = """select record,client,observed,predicted from finished left join tail using(dp,id)
               order by finished.dp,finished.id"""
    for record, *values in db.execute(query):
        if values[0] is not None:
            req = json.loads(record)
            bands = []
            for x, (field, (lo, _, hi)) in zip(values, tail["thresholds"].items()):
                if lo <= x <= hi:
                    bands.append(field)
                    tail["counts"][field] += 1
                    for kind, exposure in req["exposure"].items():
                        tail["exposure"][field + "/" + kind].update(exposure)
            tail["counts"]["all_three"] += int(len(bands) == 3)
            req["tail"] = bands
            record = json.dumps(req)
        print(record, file=output)


def tokenspeed_observer_join(point, events, ranks, width, windows, requests_out, batches_out=None,
                             credits=None, replay=0, forced=None, device=None):
    """Join a complete, single-host attention-DP launch. Keep only live requests and in-flight rows in memory."""
    import contextlib, json, sqlite3, tempfile
    from pathlib import Path
    _check_observer_outputs(requests_out, batches_out)
    streams = {}
    for path in events.glob("*.jsonl"):
        match = re.fullmatch(r"(control|forward)-(\d+)-(\d+)\.jsonl", path.name)
        if not match:
            raise ValueError(f"unexpected stream {path.name}")
        role, dp, pid = match[1], int(match[2]), int(match[3])
        if dp >= ranks or (dp, role) in streams or pid <= 0:
            raise ValueError(f"ambiguous stream {path.name}")
        streams[dp, role] = pid, path
    if len(streams) != 2 * ranks:
        raise ValueError("need one control and forward file per rank")
    groups = ("dispatch", "exposure", "groups", "updates")
    summary = dict(windows_ns=windows, ranks={}, counts=collections.Counter(), model=collections.Counter(), forced=forced,
                   reasons=collections.Counter(), unmatched_exports=collections.Counter(),
                   **{k: collections.defaultdict(collections.Counter) for k in groups})
    with contextlib.ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        db = stack.enter_context(contextlib.closing(sqlite3.connect(Path(tmp) / "join.db", uri=True)))
        db.executescript("""
            pragma journal_mode=off;
            pragma cache_size=-32768;
            pragma temp_store=file;
            create table launch(dp,i,data,primary key(dp,i)) without rowid;
            create table rounds(i integer primary key,phase,vectors,t,kind,lo,hi,window,elapsed,mixed,untimed,logged);
            create table active_batch(dp,i,t,rows,chunks,inputs,primary key(dp,i)) without rowid;
            create table updates(dp,lo,hi);
            create table sessions(cid,dp,primary key(cid,dp)) without rowid;
            create index apply_clock on updates(dp,hi);
            create index dispatch_time on rounds(t);
            create table openings(t integer primary key,i);
            create table admissions(dp,id,rid,wire,primary key(dp,id)) without rowid;
            create index by_rid on admissions(rid);
            create index by_wire on admissions(wire);
            create table client(id text primary key,record,attempt,used default 0);
            create table finished(dp,id,record,primary key(dp,id)) without rowid;
            create table tail(dp,id,client,observed,predicted,primary key(dp,id)) without rowid;
        """)
        _observer_clients(db, point, credits, windows[1][2], summary)
        for dp in range(ranks):
            pid, control = streams[dp, "control"]
            other, forward = streams[dp, "forward"]
            if pid != other:
                raise ValueError(f"rank {dp}: control/forward PID mismatch")
            _ts_index(db, dp, pid, control, forward, ranks, width, summary)
        _ts_log_clock(db, point / "server.stderr.log", ranks, width, windows, summary)
        _ts_clock(db, windows, summary)
        outputs = []
        for path in (requests_out, batches_out):
            if path:
                directory = stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent))
                outputs.append(stack.enter_context((Path(directory) / "joined").open("x")))
        for dp in range(ranks):
            if device:
                device.t_rank(dp, streams[dp, "control"][0], db, summary["rounds"])
            _ts_control(db, dp, *streams[dp, "control"], windows, width, replay, summary,
                        outputs[1] if batches_out else None, device)
        for record, attempt in db.execute("select record,attempt from client where used=0"):
            if record:
                summary["unmatched_exports"][_export_group(json.loads(record), windows[1][2])] += 1
            if attempt:
                summary["counts"]["unmatched_attempts"] += 1
        summary["model"]["scored_multi_rank_sessions"] = db.execute(
            "select count(*) from (select cid from sessions group by cid having count(*)>1)").fetchone()[0]
        _ts_tail(db, summary, outputs[0])
        for f, path in zip(outputs, (requests_out, batches_out)):
            f.close()
            os.link(f.name, path)
    return summary


def _export_group(r, stop):
    if r["cancelled"] or r["error"]:
        return "cancelled" if r["cancelled"] else r["phase"] + "_error"
    if r["phase"] != "profiling":
        return r["phase"]
    if r["end"] is None:
        return "missing_end"
    return "sending" if r.get("end_ns", r["end"]) <= stop else "drain"


def _membership_load(point, start, end, records, ranks, width, requests=None, averages=None, rounds=None, steps=None):
    import numpy as np

    index = {}
    for r in records:
        if r["phase"] != "profiling" or r["error"] or r["cancelled"]:
            continue
        key = r["x_request_id"]
        if key in index:
            raise ValueError("duplicate client request")
        index[key] = r
    t = []
    ms = []
    g = []
    p = []
    c = []
    cache = []
    context = []
    missing = []
    routes = collections.defaultdict(collections.Counter)
    if steps is None:
        for rd in rounds:
            if start <= rd["ts"] < end:
                t.append(rd["ts"])
                ms.append(rd["ms"])
                lines = [rd["lines"].get(d) for d in range(ranks)]
                g.append([line_decode_rows(l) if l else 0 for l in lines])
                p.append([line_prompt_tokens(l, width) if l else 0 for l in lines])
                c.append([l.get("new_seq", 0) if l else 0 for l in lines])
                context.append([l.get("avg_seq_len", 0) if l else 0 for l in lines])
                cache.append([l.get("cached_token", 0) if l else 0 for l in lines])
        for e in requests:
            if not start <= e["ts"] < end:
                continue
            key = e["rid"][:36]
            r = index.setdefault(key, dict(x_request_id=key))
            if e["kind"] == "finished":
                avg = averages[e["rid"]]
                y = e["completion_tokens"]
                r.update(
                    finish=e["ts"],
                    verify=round((y - 1) / avg) if avg else 0,
                    tokens=y,
                    cached=e["cached_tokens"],
                    prompt=e["prompt_tokens"],
                    reason=e["finish_reason"],
                )
            else:
                r.update(accepted=e["ts"], limit=e["max_new_tokens"])
    else:
        arrivals = collections.defaultdict(list)
        with (point / "server.stdout.log").open() as fh:
            for line in fh:
                if "Consistent hash routing:" in line and (
                    m := re.search(r"key='header:x-correlation-id:([^']+)' -> worker='[^']+@(\d+)'", line)
                ):
                    routes[m[1]][int(m[2])] += 1
                    stamp = dt.datetime.fromisoformat(ANSI.sub("", line)[:19]).replace(tzinfo=dt.timezone.utc)
                    arrivals[m[1]].append((stamp.timestamp(), int(m[2])))
        exported = collections.defaultdict(list)
        for r in sorted(records, key=lambda r: r["start"]):
            exported[r["cid"]].append(r)
        if set(exported) - set(arrivals):
            raise ValueError("missing session routes")
        for cid, events in arrivals.items():
            clients = exported[cid]
            if len(clients) > len(events):
                raise ValueError("missing session turns")
            for j, event in enumerate(events):
                if j >= len(clients):
                    missing.append((*event, end))
                elif clients[j]["phase"] == "profiling" and clients[j]["x_request_id"] not in index:
                    missing.append((*event, clients[j]["end"]))
        ordered = sorted((s for s in steps if start <= s["start"] < end), key=lambda s: (s["i"], s["dp"]))
        for i in range(0, len(ordered), ranks):
            group = ordered[i : i + ranks]
            t.append(min(s["start"] for s in group))
            ms.append(sum(s["gpu_ms"] for s in group) / ranks)
            g.append([s["gen_reqs"] for s in group])
            p.append([s["ctx_tokens"] for s in group])
            c.append([s["ctx_reqs"] for s in group])
            if any(s["gen_reqs"] * width != s["gen_tokens"] for s in group):
                raise ValueError("unexpected timer width")
    return (
        list(index.values()),
        np.array(t),
        np.array(ms, float),
        np.array(g),
        np.array(p),
        np.array(c),
        np.array(cache),
        dict(routes),
        np.array(context),
        np.array(missing).reshape(-1, 3),
    )


def _terminal_domains(records, start, end, g, chunks, context, width):
    """Necessary rank choices for contiguous rows plus a single discarded forward."""
    import numpy as np
    from itertools import combinations

    size, ranks = g.shape
    delta = np.diff(g, axis=0, prepend=np.zeros((1, ranks), int), append=np.zeros((1, ranks), int))
    cap = np.vstack((np.zeros((1, ranks), int), chunks))
    options = (cap[start] > 0) & (cap[end] > delta[end])
    exits = collections.defaultdict(list)
    for j, i in enumerate(end):
        exits[i].append(j)
    totals = [r["prompt"] + r["tokens"] for r in records]
    checked = 0
    for i, ids in exits.items():
        if i == size or len(ids) > 12:
            continue
        for d in np.flatnonzero((delta[i] < 0) & (chunks[i - 1] == 0) & (chunks[i] == 0)):
            # Context is rounded to 0.1. Survivors and leavers can each grow by at most one width.
            diff = context[i - 1, d] * g[i - 1, d] - context[i, d] * g[i, d]
            tol = 0.05 * (g[i - 1, d] + g[i, d]) + 1e-5
            choices = [
                s
                for s in combinations(ids, -delta[i, d])
                if diff - tol <= sum(totals[k] for k in s) <= diff + tol + width * g[i - 1, d]
            ]
            if not choices:
                raise ValueError(f"impossible context drop at {i}, rank {d}")
            checked += 1
            options[ids, d] &= np.isin(ids, list(set().union(*choices)))
    keys = {}
    group = np.array([keys.setdefault(r.get("cid") or r["x_request_id"], len(keys)) for r in records])
    history = []
    while True:
        shared = np.ones((len(keys), ranks), bool)
        np.logical_and.at(shared, group, options)
        options = shared[group]
        n = options.sum(1)
        if np.any(n == 0):
            raise ValueError(f"empty rank domain for {np.sum(n == 0)} requests")
        history.append(int(np.sum(n == 1)))
        fixed = options & (n[:, None] == 1)

        def counts(idx, mask):
            result = np.zeros_like(delta)
            np.add.at(result, idx, mask)
            return result

        low_in, low_out = counts(start, fixed), counts(end, fixed)
        high_in, high_out = counts(start, options), counts(end, options)
        upper = np.minimum(np.minimum(high_in, cap), delta + high_out)
        lower = np.maximum(low_in, delta + low_out)
        if (upper < lower).any():
            raise ValueError("inconsistent rank constraints")
        new = options & (fixed | ((upper[start] > low_in[start]) & ((upper - delta)[end] > low_out[end])))
        must = options & ((lower[start] == high_in[start]) | ((lower - delta)[end] == high_out[end]))
        if (must.sum(1) > 1).any():
            raise ValueError("conflicting mandatory ranks")
        new &= must | ~must.any(1)[:, None]
        if np.array_equal(options, new):
            break
        options = new
    return options, dict(context_checks=checked, sessions=len(keys), singles=history)


def _rank_solution(records, start, end, options, g, p, cache, replay, output):
    """Resolve remaining session ranks from the dispatch differences and prompt totals, check uniqueness."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    import warnings

    ids = np.flatnonzero(options.sum(1) > 1)
    rank = options.argmax(1)
    if not len(ids):
        return rank, dict(pre_output_alternatives=0, ambiguous=[]), rank
    known = options & (options.sum(1) == 1)[:, None]
    u, d = np.nonzero(options[ids])
    j = ids[u]
    keys = [r.get("cid") or r["x_request_id"] for r in records]
    matrix, rhs = [], []

    def constrain(row, total):
        matrix.append(row)
        rhs.append(total)

    for k in sorted(set(keys[z] for z in ids)):
        group = [z for z in ids if keys[z] == k]
        constrain(j == group[0], 1)
        for z in group[1:]:
            for r in np.flatnonzero(options[z]):
                constrain(((j == group[0]).astype(int) - (j == z)) * (d == r), 0)
    diff = np.diff(g, axis=0, prepend=np.zeros((1, g.shape[1]), int), append=np.zeros((1, g.shape[1]), int))
    np.subtract.at(diff, start, known)
    np.add.at(diff, end, known)
    for edge in np.union1d(start[ids], end[ids]):
        for r in np.unique(d[(start[j] == edge) | (end[j] == edge)]):
            constrain(((start[j] == edge).astype(int) - (end[j] == edge)) * (d == r), diff[edge, r])
    cached = np.array([max(0, x["cached"] - replay) for x in records])
    for work, budget in ((cached, cache), (np.array([x["prompt"] for x in records]) - cached, p)):
        for r, count in enumerate(budget.sum(0) - work @ known):
            constrain((d == r) * work[j], count)

    def solve(cost):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options.*threads", category=RuntimeWarning)
            res = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(A, rhs, rhs),
                options=dict(threads=1, mip_rel_gap=0.0),
            )
        if not res.success or not np.array_equal(A @ np.rint(res.x), rhs):
            raise ValueError("no checked integral assignment")
        return np.rint(res.x).astype(bool)

    A = np.array(matrix, dtype=int)
    first = solve(np.zeros(len(j)))
    rank[j[first]] = d[first]
    prior = rank.copy()
    info = dict(pre_output_alternatives=int(sum(first & ~solve(first.astype(float)))))
    generated = np.array([x["tokens"] for x in records])
    for r, count in enumerate(output - generated @ known):
        constrain((d == r) * generated[j], count)
    A = np.array(matrix, dtype=int)
    first = solve(np.zeros(len(j)))
    rank[j[first]] = d[first]
    pinned = first.copy()
    while True:
        alt = solve(pinned.astype(float))
        if not np.any(pinned & ~alt):
            break
        pinned &= alt
    info["ambiguous"] = [records[k]["x_request_id"] for k in j[first & ~pinned]]
    return rank, info, prior


def _occupancy(start, count, rank, g):
    import numpy as np

    diff = np.zeros((len(g) + 1, g.shape[1]), int)
    np.add.at(diff, (start, rank), 1)
    np.add.at(diff, (start + count, rank), -1)
    return diff[:-1].cumsum(0)


def _trim_intervals(start, count, rank, g, minimum):
    """Shorten the earliest ending optional tail at each overflow, preserving mandatory prefixes."""
    import numpy as np

    stop = start + count
    excess = _occupancy(start, count, rank, g) - g
    for d in range(g.shape[1]):
        ids = np.flatnonzero((rank == d) & (count > minimum))
        for i in np.flatnonzero(excess[:, d] > 0):
            while excess[i, d] > 0:
                choices = ids[(start[ids] + minimum[ids] <= i) & (stop[ids] > i)]
                if not len(choices):
                    raise ValueError(f"mandatory prefix exceeds rank {d} at {i}")
                j = choices[stop[choices].argmin()]
                excess[i : stop[j], d] -= 1
                stop[j] = i
    return stop - start


def _nearest_opening(t, chunks, first, rank, lag):
    """Nearest boundary after the last prompt chunk, permitting lag from the overlap pipeline."""
    import numpy as np

    result = np.zeros(len(first), int)
    for d in np.unique(rank):
        mask = rank == d
        cand = np.flatnonzero(chunks[:, d]) + 1
        cand = cand[cand + lag < len(t)]
        if not len(cand):
            raise ValueError("no prompt opening")
        times = t[cand + lag]
        r = times.searchsorted(first[mask]).clip(0, len(times) - 1)
        l = np.maximum(r - 1, 0)
        result[mask] = cand[np.where(np.abs(first[mask] - times[l]) <= np.abs(first[mask] - times[r]), l, r)]
    return result


def _membership_scores(t, ms, prompt, first, start, n, y, actual, numerator, origin, g, rank, extra=0):
    """Predict on a fixed set of requests. Use measured ITL only for validation."""
    import numpy as np

    def sums(x):
        prefix = np.r_[0.0, x.cumsum()]
        return prefix[start + n] - prefix[start]

    if np.any(start < 0) or np.any(start + n + extra > len(t)):
        raise ValueError("interval outside profile")
    elapsed = sums(ms)
    mixed = sums(ms * prompt)
    span = max(first - origin + elapsed / 1000)
    use = y > 0
    itl = elapsed[use] / y[use]
    observed = actual[use]

    def band(values):
        lo, hi = (percentile(values.tolist(), q) for q in (0.89, 0.91))
        return (values >= lo) & (values <= hi)

    left, right = band(observed), band(itl)
    residual = _occupancy(start, n + extra, rank, g) - g
    excess = np.maximum(residual, 0)
    p90 = percentile(itl.tolist(), 0.9)
    mixed_steps = sums(prompt)

    def parts(tail):
        def weight(values):
            return (values[use][right] / y[use][right]).mean() if tail else values.sum() / y.sum()

        return dict(
            decode=dict(steps_per_token=weight(n - mixed_steps), ms_per_token=weight(elapsed - mixed)),
            prompt=dict(steps_per_token=weight(mixed_steps), ms_per_token=weight(mixed)),
            offset_ms=p90 - weight(elapsed) if tail else 0.,
        )

    return dict(
        pricing=dict(band=[0.89, 0.91], pooled_ms=elapsed.sum() / y.sum(), p90_ms=p90,
                     pooled=parts(False), tail=parts(True)),
        span=span,
        throughput=numerator / span / g.shape[1],
        p90=p90,
        interactivity=1000 / p90,
        pooled=elapsed.sum() / y.sum(),
        passes=n.sum(),
        mixed=mixed_steps.sum(),
        elapsed=elapsed.sum(),
        mixed_ms=mixed.sum(),
        excess=excess.sum(0),
        excess_cells=(excess > 0).sum(),
        unused=np.maximum(0, -residual).sum(),
        band=[left.sum(), right.sum(), (left & right).sum()],
        tail_ms=[(x[use][left] / y[use][left]).mean() for x in (elapsed, mixed)],
        p99_error=percentile(np.abs(itl - observed).tolist(), 0.99),
        late_10ms=np.sum(elapsed > actual * y + 10),
    )



def _observed_vllm(path, success, first_index, rank, t, g, p, c, dropped):
    """Check every profile row against stdout before using a qualified observer export as a holdout."""
    import json
    import numpy as np

    clients = {r["x_request_id"]: j for j, r in enumerate(success)}
    seen, keys, unscored = set(), set(), set()
    opens, passes, scheduled, result, final = np.zeros((5, len(success)), dtype=np.int64)
    chunks, prompt = np.zeros_like(c), np.zeros_like(p)
    occupancy = np.zeros((len(t) + 1, g.shape[1]), dtype=int)
    groups = collections.defaultdict(collections.Counter)
    by_rank = [collections.Counter() for _ in range(g.shape[1])]
    examples = {}
    with path.open() as f:
        for line in f:
            req = json.loads(line)
            dp, key = req["dp"], req["key"]
            if (dp, key) in keys or not 0 <= dp < len(by_rank):
                raise ValueError("duplicate or invalid observer key")
            keys.add((dp, key))
            seq = req.get("chunks", [])
            spans = req.get("spans", [])
            if not seq:
                raise ValueError(f"unscheduled observer request {dp}/{key}")
            if seq[0][0] < first_index:
                if req["last_index"] >= first_index or req["group"] not in ("unmatched", "warmup", "warmup_error"):
                    raise ValueError("observer request crosses profile start")
                continue
            client = req["client"]
            end = first_index + len(t)
            pending = max(0, req["last_index"] + 1 - end)
            # The worker can close with a final sample whose device event has not been read yet.
            if (pending != req["totals"].get("decode_rows_untimed", 0) or seq[-1][0] >= end
                    or (pending and (client or req["last_decode_ns"] is not None or req["reason"] != "FINISHED_ABORTED"
                                     or req["handed"][-pending:] != [None] * pending))):
                raise ValueError("observer outside timed profile without an uncredited pending tail")
            name = "success" if client else "unscored"
            x = groups[name]
            a = by_rank[dp]
            a[name] += 1
            x[req["reason"]] += 1
            start = seq[-1][0] + 1
            raw, kept, sent = (req.get(k, []) for k in ("draws", "kept", "handed"))
            rows = len(raw)
            if spans != ([[start, start + rows]] if rows else []) or rows != len(sent) or rows != len(kept):
                raise ValueError(f"noncontiguous or incomplete decode for {dp}/{key}")
            if req["last_index"] != start + rows - 1 or any(b[0] <= a[0] for a, b in zip(seq, seq[1:])):
                raise ValueError("invalid prompt or final index")
            for i, ctx, n, *_ in seq:
                chunks[i - first_index, dp] += 1
                prompt[i - first_index, dp] += n
            for lo, hi in spans:
                occupancy[lo - first_index, dp] += 1
                occupancy[min(hi, end) - first_index, dp] -= 1
            count = rows - sent.count(None)
            if any(v is None for v in sent[:count]) or any(v is not None for v in sent[count:]):
                raise ValueError("nonterminal output hole")
            stats = req["totals"]
            x.update(stats)
            x["prompt_input"] += req["prompt"]
            x["committed"] += count
            x["one_chunk"] += int(len(seq) == 1)
            x["multi_chunk"] += int(len(seq) > 1)
            x["chunk_gaps"] += seq[-1][0] - seq[0][0] + 1 - len(seq)
            x["trailing_" + str(rows - count)] += 1
            x["decode_three"] += raw.count(3)
            x["decode_four"] += raw.count(4)
            x["commit_three"] += raw[:count].count(3)
            x["commit_four"] += raw[:count].count(4)
            if None in raw or None in kept:
                raise ValueError(f"missing decode draw or stop result for {dp}/{key}")
            x["commit_raw"] += sum(raw[:count])
            x["commit_after"] += sum(kept[:count])
            x["commit_output"] += sum(sent[:count])
            x["commit_handoff_mismatch"] += int(kept[:count] != sent[:count])
            x["clip_mismatch"] += int(sum(raw) - sum(kept) != stats["clipped"])
            x["out_mismatch"] += int(sum(sent[:count]) + stats["prompt_emitted"] != stats["emitted"])
            x["trailing_raw"] += sum(raw[count:])
            x["prompt_discontinuities"] += sum(l[1] + l[2] != r[1] for l, r in zip(seq, seq[1:]))
            x["prompt_ends_short_or_over"] += int(seq[-1][1] + seq[-1][2] != req["prompt"])
            x["replay_error"] += int(stats["prompt"] != stats["computed"] + stats.get("scheduled_cached_prefix", 0))
            if count:
                x["last_cut_" + str(raw[count - 1] - kept[count - 1])] += 1
                x["nonterminal_clip"] += sum(raw[:count - 1]) - sum(kept[:count - 1])
            a.update(rows=rows, pending=pending, chunks=len(seq), committed=count, prompt=stats["prompt"], local=stats["local"],
                     computed=stats["computed"], output=stats["emitted"], clipped=stats["clipped"],
                     accepted=sum(raw[:count]) - count, context=stats.get("decode_context", 0))
            if not client:
                match = re.fullmatch(r"chatcmpl-([a-f0-9-]{36})", req["external"] or "")
                if not match or match[1] in unscored:
                    raise ValueError("unrecognized or reused unscored ID")
                unscored.add(match[1])
                a.update(unscored_passes=count, unscored_output=stats["emitted"], unscored_rows=rows)
                examples.setdefault(req["reason"], [match[1], dp, key, start, rows, count, stats["emitted"]])
                continue
            xid = client["x_request_id"]
            if xid not in clients or xid in seen:
                raise ValueError(f"ambiguous observer ID {xid}")
            seen.add(xid)
            j = clients[xid]
            if (dp != rank[j] or success[j]["start"] != client["start"] or success[j]["end"] != client["end"]
                    or success[j]["osl"] != stats["emitted"] or stats["prompt_emitted"] != 1):
                raise ValueError(f"observer/request mismatch {xid}")
            opens[j], passes[j], scheduled[j] = start - first_index, count, rows
            result[j], final[j] = req["first_result_ns"], req["last_result_ns"]
            if count and rows > count and "trailing" not in examples:
                examples["trailing"] = [xid, dp, key, seq[-1], start, rows, raw[-3:], kept[-3:], sent[-3:]]
    if len(seen) != len(success) or len(set(dropped)) != len(dropped) or unscored != set(dropped):
        raise ValueError("observer ID sets disagree with exports or dropped streams")
    for label, x, y in (("chunks", chunks, c), ("prompt", prompt, p), ("decode", occupancy[:-1].cumsum(0), g)):
        if not np.array_equal(x, y):
            raise ValueError(f"observer differs from {label} at {np.argwhere(x != y)[0]}")
    return dict(groups=groups, ranks=by_rank, examples=examples), opens, passes, scheduled, result, final


def _allocation_check(assigned, n, opens, passes, rank, y, ms, actual, near, success, first_index):
    """Compare intervals by identity, including the measured percentile neighborhood."""
    import numpy as np

    use = y > 0
    lo, hi = (percentile(actual[use].tolist(), q) for q in (.89, .91))
    band = use & (lo <= actual) & (actual <= hi)
    mismatch = (assigned != opens) | (n != passes)
    overlap = np.maximum(0, np.minimum(assigned + n, opens + passes) - np.maximum(assigned, opens))
    prefix = np.r_[0., ms.cumsum()]
    elapsed = prefix[assigned + n] - prefix[assigned]
    example_ids = list(near) + list(np.flatnonzero(mismatch & band)[:1])
    return dict(wrong_by_rank=np.bincount(rank[mismatch], minlength=int(rank.max()) + 1),
                short=(n < passes).sum(), long=(n > passes).sum(), wrong=mismatch.sum(),
                missing=(passes - overlap).sum(), extra=(n - overlap).sum(),
                band_wrong=(mismatch & band).sum(), band=band.sum(),
                examples=[[success[j]["x_request_id"], rank[j], assigned[j] + first_index, opens[j] + first_index,
                           n[j], passes[j], elapsed[j] / y[j], actual[j]] for j in example_ids])


def _membership(data, counters, forced, stop, replay, width, first_index=0, observed=None, dropped=()):
    import numpy as np

    rows, t, ms, g, p, c, cache, routes, context, missing = data
    ts = bool(len(context))

    def arr(key):
        return np.array([r[key] for r in rows])

    success = [r for r in rows if "osl" in r]
    size = len(success)
    first = np.array([r["start"] + r["ttft_s"] for r in success])
    origin = min(r["start"] for r in success)
    total = sum(r["isl"] + r["osl"] for r in success)
    y = np.array([r["osl"] - 1 for r in success])
    gap = np.array([r["gaps"] for r in success])
    actual = np.array([r["itl_ms"] or 0 for r in success])
    positive = np.flatnonzero(y > 0)
    ordered = positive[np.argsort(actual[positive])]
    pos = 0.9 * (len(positive) - 1)
    near = ordered[[int(pos), math.ceil(pos)]]
    prompt = p.sum(1) > 0
    ranks = g.shape[1]

    def group(rank, work=None):
        return np.bincount(rank, weights=work, minlength=ranks).astype(int)

    def counter(key, reason=None):
        v = np.zeros(ranks, int)
        for labels, n in counters[key]:
            if reason is None or labels.get("finished_reason") == reason:
                v[int(labels["dp_rank" if ts else "engine"])] += int(n)
        return v

    if ts:
        ms = ms.copy()
        ms[-2:] = 0
    client_end = max(r["end"] for r in success)
    passes = [row for row in zip(t, prompt, g.sum(1), p.max(1), ms) if origin <= row[0] < client_end]
    if ts:
        passes = [(b[0], *a[1:]) for a, b in zip(passes, passes[ROUND_LAG:])]
    old = _audit_replay([success[j] for j in positive], passes, forced, band=(0.89, 0.91), validate=True)
    out = dict(
        previous=old,
        rows=g.sum(0),
        prompt=p.sum(0),
        chunks=c.sum(0),
        total=total,
        gap_count=gap.sum(),
        gap_clock_max_ms=max(abs(r["gap_sum"] - (r["itl_ms"] or 0) * (r["osl"] - 1)) for r in success),
        outside_width=[sum(y > 4 * gap), sum(y < 3 * gap - 2)],
        measured=[max(r["end"] for r in success) - origin, percentile(actual[positive].tolist(), 0.9)],
        rounds=len(t),
        untimed_rows=g[-2:].sum() if ts else 0,
    )
    weights = g.sum(1)
    if ts:
        weights[-2:] = 0
    out["seen"] = {}
    for field, mask in (("LD_ms", ~prompt), ("LM_ms", prompt)):
        count = weights[mask].sum()
        out["seen"][field] = np.average(ms[mask], weights=weights[mask]) if count else None
        out["seen"][field + "_rows"] = count
    tests = out["tests"] = {}

    def check(name, i, n, clock=ms, extra=0):
        tests[name] = _membership_scores(t, clock, prompt, first, i, n, y, actual, total, origin, g, rank, extra)

    if ts:
        finish = t.searchsorted(arr("finish"))
        counts = arr("verify")
        starts = finish - counts - 1
        if min(starts) < 1:
            raise ValueError("missing prompt before inferred interval")
        options, info = _terminal_domains(rows, starts, finish, g, c, context, width)
        all_rank, solution, prior = _rank_solution(
            rows, starts, finish, options, g, p, cache, replay, counter("tokenspeed:completion_tokens")
        )
        rank = all_rank[:size]
        n = counts[:size]
        inferred = starts[:size]
        shape = _occupancy(starts, counts + 1, all_rank, g)
        residual = shape - g
        if residual.any():
            raise ValueError("unexplained dispatch capacity")

        def final(work):
            v = np.zeros_like(g)
            np.add.at(v, (starts - 1, all_rank), work)
            return v

        w = arr("prompt") - np.maximum(0, arr("cached") - replay)
        h = arr("prompt") - w
        unused = c - final(1)
        if (unused < 0).any() or (t[starts - 1] < arr("accepted")).any():
            raise ValueError("prompt deadline infeasible")
        un = _occupancy(starts[size:], counts[size:], all_rank[size:], g).sum(1)
        release = np.array([r["accepted"] for r in rows])

        def prefix(work, budget):
            possible = np.zeros_like(g)
            np.add.at(possible, (t.searchsorted(release), all_rank), work)
            return [
                np.min((budget - final(work)).cumsum(0)),
                np.min((possible - budget).cumsum(0)),
                np.abs((budget - final(work)).sum(0)).sum(),
            ]

        out.update(
            domains=info,
            solution=solution,
            rank_requests=group(all_rank),
            rank_verify=group(all_rank, counts),
            rank_output=group(all_rank, arr("tokens")),
            prior_error=group(prior, arr("tokens")) - counter("tokenspeed:completion_tokens"),
            unscored=group(all_rank[size:]),
            unscored_verify=[un[t < stop].sum(), un[(t >= stop) & (t < stop + 30)].sum(), un[t >= stop + 30].sum()],
            unscored_mixed=un[prompt].sum(),
            unscored_ms=un @ ms,
            prompt_checks=[prefix(w, p), prefix(h, cache)],
            spare_chunks=unused.sum(),
            declared_mismatch=sum(y + 1 != arr("limit")[:size]),
            gaps_vs_passes=[sum(gap < n), sum(gap == n), sum(gap > n)],
            output_raw=size + forced * n.sum(),
            outside_terminal=[sum(y > 4 * n), sum(y < 3 * n - 2)],
            shifted_l1=[np.abs(shape.sum(1) - np.roll(shape.sum(1), k)).sum() for k in (-1, 1)],
        )
        if not np.array_equal(group(all_rank, arr("tokens")), counter("tokenspeed:completion_tokens")):
            raise ValueError("assigned terminal totals disagree with rank counters")
        out["ambiguity_examples"] = [
            [r["x_request_id"], starts[j], finish[j], r["prompt"], r["tokens"], all_rank[j]]
            for j, r in enumerate(rows)
            if r["x_request_id"] in solution.get("ambiguous", [])
        ]
        if np.any(inferred + n > len(t) - 2):
            raise ValueError("untimed scored interval")
        check("terminal", inferred, n)
        check("own_gap", inferred, n, clock=np.r_[np.diff(t) * 1000, 0.0])
        independent = _nearest_opening(t, c.sum(1)[:, None], first, np.zeros(size, int), 1)
        out["first_misses"] = sum(independent != inferred)
        out["first_error"] = _q_stats(((first - t[inferred + 1]) * 1000).tolist())
        check("first", independent, n)
        out["terminal_clock"] = _q_stats(((arr("finish")[:size] - t[inferred + n + 1]) * 1000).tolist())
        out["rank_verify_gap"] = group(all_rank, counts) - counter("tokenspeed:spec_decode_num_drafts")
        out["first_all_excess"] = np.maximum(
            0, _occupancy(np.r_[independent, starts[size:]], counts + 1, all_rank, g) - g
        ).sum(0)
        out["gap_overrun"] = sum(independent + gap > len(t) - 2)
        if not out["gap_overrun"]:
            check("content", independent, gap)
        assigned = inferred
    else:
        if any(len(v) != 1 for v in routes.values()):
            raise ValueError("non-sticky route")
        rank = np.array([next(iter(routes[r["cid"]])) for r in success])
        nreq = counter("vllm:request_success", "length") + counter("vllm:request_success", "abort")
        u = nreq - group(rank)
        gen = counter("vllm:generation_tokens")
        un = gen - group(rank, y + 1)
        drafts = counter("vllm:spec_decode_num_drafts")
        cuts = drafts + counter("vllm:spec_decode_num_accepted_tokens") + nreq - gen
        assigned = _nearest_opening(t, c, first, rank, 0)
        if observed:
            evidence, opens, committed, scheduled, result_ns, final_ns = _observed_vllm(
                observed, success, first_index, rank, t, g, p, c, dropped)
            out["observed"] = evidence
            predicted = np.zeros_like(c)
            np.add.at(predicted, (assigned - 1, rank), 1)
            excess = np.maximum(0, predicted - c)
            first_bad = np.argwhere(excess > 0)[:1]
            wrong = np.flatnonzero(assigned != opens)
            residual = (first - t[opens]) * 1000
            evidence.update(
                prompt_overflow=excess.sum(0), overflow_cells=(excess > 0).sum(),
                overflow_example=[[i + first_index, d, predicted[i, d], c[i, d]] for i, d in first_bad],
                opening_errors=group(rank, assigned != opens),
                opening_examples=[[success[j]["x_request_id"], rank[j], first[j], assigned[j] + first_index,
                                   opens[j] + first_index, t[assigned[j]], t[opens[j]], result_ns[j]] for j in wrong[:3]],
                first_offset_ms=_q_stats(residual.tolist()), first_range_ms=[residual.min(), residual.max()],
                content_after_core_ms=_q_stats(((first - result_ns / 1e9) * 1000).tolist()),
                end_after_core_ms=_q_stats(((arr("end") - final_ns / 1e9) * 1000).tolist()),
                committed=group(rank, committed), scheduled=group(rank, scheduled),
                counter_verify_delta=[r["committed"] for r in evidence["ranks"]] - drafts,
                counter_output_delta=[r["output"] for r in evidence["ranks"]] - gen,
                counter_accepted_delta=[r["accepted"] for r in evidence["ranks"]] -
                                       counter("vllm:spec_decode_num_accepted_tokens"),
                counter_clip_delta=[r["clipped"] for r in evidence["ranks"]] - cuts,
                counter_prompt_delta=[r["computed"] + r["local"] for r in evidence["ranks"]] -
                                     counter("vllm:prompt_tokens"),
            )
            # Hold the true prompt opening fixed in both removal tests. Never certify an infeasible clock.
            evidence["conditional_on_observed_openings"] = True
            evidence["clock_allocation"] = _allocation_check(
                assigned, committed, opens, committed, rank, y, ms, actual, near, success, first_index
            ) if (assigned + committed <= len(t)).all() else None
            evidence["counter_accepted"] = counter("vllm:spec_decode_num_accepted_tokens")
            evidence["counter_prompt"] = counter("vllm:prompt_tokens")
            evidence["unscored_timed_rows"] = g.sum(0) - group(rank, scheduled)
            evidence["unscored_verify"] = [r["unscored_passes"] for r in evidence["ranks"]]
            evidence["unscored_generation"] = [r["unscored_output"] for r in evidence["ranks"]]
            scheduled_success = _occupancy(opens, scheduled, rank, g)
            for label, starts, counts in (("clock", assigned, committed), ("clock_content", assigned, gap),
                                          ("committed", opens, committed), ("scheduled", opens, scheduled)):
                if (starts + counts > len(t)).any():
                    evidence[label + "_overrun"] = (starts + counts > len(t)).sum()
                else:
                    check(label, starts, counts)
            assigned = opens
        tail = np.zeros_like(c)
        np.add.at(tail, (assigned - 1, rank), 1)
        if (tail > c).any():
            raise ValueError("insufficient prompt chunks")
        out.update(
            rank_requests=group(rank),
            missing_routes=group(missing[:, 1].astype(int)),
            unscored=u,
            rank_output=gen,
            unscored_output=un,
            rank_verify=drafts,
            cuts=cuts,
            gap_verify=group(rank, gap),
            routes=sum(sum(v.values()) for v in routes.values()),
            sessions=len(routes),
            missing_prompt=counter("vllm:prompt_tokens") - group(rank, arr("isl")),
            spare_chunks=(c - tail).sum(),
            first_error=_q_stats(((first - t[assigned]) * 1000).tolist()),
            output_raw=size + forced * gap.sum(),
        )
        if not np.array_equal(u, out["missing_routes"]):
            raise ValueError("unscored route count differs from rank counters")
        out["aborts"] = counter("vllm:request_success", "abort")
        out["rank_errors"] = counter("vllm:request_success", "length") - group(rank)
        out["early_prompt"] = sum(t[assigned - 1] < arr("start"))
        check("content", assigned, gap)
        check("one_extra", assigned, gap, extra=1)
        low, high = (y + 3) // 4, (y + 2) // 3
        fitted = _trim_intervals(assigned, np.clip(gap, low, high), rank, g, low)
        check("trim", assigned, fitted)
        out["trimmed"] = group(rank, gap - fitted)
        times = [np.sort(missing[missing[:, 1] == d, 0]) for d in range(ranks)]
        deadlines = [np.sort(missing[missing[:, 1] == d, 2]) for d in range(ranks)]
        ready = np.stack(
            [s.searchsorted(t, side="right") - e.searchsorted(t, side="right") for s, e in zip(times, deadlines)],
            axis=1,
        )
        slack = g - _occupancy(assigned, fitted, rank, g)
        available = np.minimum(slack, ready)
        reserve = drafts - group(rank, fitted)
        lo, hi = (un - u + 3) // 4, (un + u) // 3
        # Preserve the unscored rank budget while moving the cuts among scored requests.
        target = np.minimum(available.sum(0), np.maximum(reserve, np.rint((un - u) / forced).astype(int)))
        if np.any((target < lo) | (target > hi) | (target < reserve)):
            raise ValueError("unscored rank envelope inconsistent")
        out.update(
            remaining=reserve,
            available=available.sum(0),
            lower=lo,
            upper=hi,
            target=target,
            route_seconds=[missing[:, 0].min(), missing[:, 0].max()],
        )
        for label, sign in (("short", 1), ("long", -1)):
            n = fitted.copy()
            for d, need in enumerate(target - reserve):
                ids = np.flatnonzero((rank == d) & (n > low))
                order = np.argsort(sign * ms[assigned[ids] + n[ids] - 1], kind="stable")
                n[ids[order[:need]]] -= 1
            if not np.array_equal(drafts - group(rank, n), target):
                raise ValueError("unfilled rank budget")
            check(label, assigned, n)
            tests[label]["near"] = [[int(n[k]), float(ms[assigned[k] : assigned[k] + n[k]].sum() / y[k])] for k in near]
            tests[label]["different"] = int(np.sum(fitted != n))
            tests[label]["clip_min"] = group(rank, np.maximum(0, 3 * n - y))
            tests[label]["clip_max"] = group(rank, np.minimum(3, 4 * n - y))
            if observed:
                tests[label]["allocation"] = _allocation_check(
                    assigned, n, opens, committed, rank, y, ms, actual, near, success, first_index)
                tests[label]["correct_removals"] = group(rank, (n < fitted) & (n == committed))
                tests[label]["removed"] = group(rank, n < fitted)
                conflict = _occupancy(assigned, n, rank, g) - scheduled_success
                tests[label]["overflow_with_unscored"] = np.maximum(conflict, 0).sum(0)
                if label == "short":
                    short = n
                else:
                    evidence["short_long_disagree"] = group(rank, short != n)
                    evidence["neither_right"] = group(rank, (short != committed) & (n != committed))
                    evidence["different_examples"] = [
                        [success[j]["x_request_id"], rank[j], opens[j] + first_index, gap[j], fitted[j],
                         ms[opens[j] + fitted[j] - 1], short[j], n[j], committed[j], scheduled[j]]
                        for j in np.flatnonzero(short != n)[:3]
                    ]
        if observed:
            for label, counts in (("content", gap), ("trim", fitted), ("scheduled", scheduled)):
                tests[label]["allocation"] = _allocation_check(
                    assigned, counts, opens, committed, rank, y, ms, actual, near, success, first_index)
            evidence["needed_removals"] = group(rank, fitted > committed)
            evidence["needed_additions"] = group(rank, fitted < committed)
            evidence["target_delta"] = target - [r["unscored_passes"] for r in evidence["ranks"]]
        mandatory = _occupancy(assigned, low, rank, g)
        bound = np.minimum(high, len(g) - assigned)
        for d in range(ranks):
            full = np.r_[np.flatnonzero(mandatory[:, d] == g[:, d]), len(t)]
            k = rank == d
            bound[k] = np.minimum(bound[k], full[full.searchsorted(assigned[k] + low[k])] - assigned[k])
        check("lower", assigned, low)
        check("upper", assigned, bound)
        out["fails"] = [int(i) for i in np.flatnonzero(reserve < lo)]
        out["bad_gap"] = [[success[k]["x_request_id"], y[k], gap[k]] for k in np.flatnonzero(y > gap * 4)[:2]]
        occ = _occupancy(assigned, gap, rank, g)
        i, d = np.argwhere(occ > g)[0] if (occ > g).any() else (0, 0)
        out["overflow"] = [i + first_index, d, occ[i, d], g[i, d]]
        out["room_in_drain"] = np.minimum(g[t >= stop], ready[t >= stop]).sum(0)
        out["unscored_send_bounds"] = [np.maximum(0, lo - out["room_in_drain"]).sum(), hi.sum()]
        n = fitted
    duration = np.r_[0.0, ms.cumsum()]
    out["near_content"] = [[int(gap[k]), float(ms[assigned[k] : assigned[k] + gap[k]].sum() / y[k])] for k in near]
    out["neighbors"] = [
        [
            success[k]["x_request_id"],
            rank[k],
            assigned[k] + first_index,
            n[k],
            gap[k],
            y[k],
            actual[k],
            (duration[assigned[k] + n[k]] - duration[assigned[k]]) / y[k],
        ]
        for k in near
    ]
    fixed = np.ceil(y / forced).astype(int)
    model_start = independent if ts else assigned
    out["forced_overrun"] = np.maximum(0, model_start + fixed - len(t) + 2 * int(ts)).sum()
    if not out["forced_overrun"]:
        check("forced", model_start, fixed)
    for test in tests.values():
        test["error_total"] = test["throughput"] - total / out["measured"][0] / ranks
        test["error_user"] = test["interactivity"] - 1000 / out["measured"][1]
    return out


def _link_work(req, engine, width):
    """Normalize work units. Only vLLM exposes samples before stopping."""
    t = collections.Counter(req["totals"])
    rows = t["rows"]
    if t["gen_tokens"] != rows * width:
        raise ValueError("wrong decode width")
    if engine == "vllm":
        if (t["decode_missing_verified"] or t["decode_verified"] != rows * (width - 1)
                or t["decode_handoff_diff"] or t["missing_cache"] or len(req.get("handed", [])) != rows
                or t["raw"] != t["after"] + t["clipped"]
                or t["after"] != t["emitted"] + t["decode_no_handoff_after"]):
            raise ValueError("incomplete vLLM verification or output accounting")
        work = dict(verified=rows, advancing=rows-t["decode_missing_emitted"], pre_stop=t["raw"],
                    post_stop=t["after"], lost=t["decode_no_handoff_after"], committed=t["emitted"],
                    handed=t["emitted"], cached=t["local"]+t["external"], replay=t["scheduled_cached_prefix"])
        times = dict(admit=req["add_ns"], intake=req["receive_ns"], first=req.get("first_result_ns"),
                     last=req.get("last_result_ns"), finish=req["finish_ns"])
        reason = req["reason"]
    else:
        if (req["incomplete"] or rows != t["verified"] + t["discarded"] or t["verified"] != req["verifies"]
                or t["returned_verified"] != t["retained"] + t["clipped"]
                or req["committed"] != t["raw"] - t["unused_samples"] - t["clipped"]):
            raise ValueError("incomplete TokenSpeed verification or output accounting")
        work = dict(verified=t["verified"], advancing=t["verified"], discarded=t["discarded"],
                    post_stop=t["raw"], returned=t["returned_verified"], unused=t["unused_samples"],
                    committed=req["committed"], handed=t["delivered"], cached=req["cached"], replay=t["replay"])
        for field in ("short_terminal", "short_interior", "long_return"):
            if req["verifies"]:
                work[field] = req["model"][field]
        times = dict(admit=req["admit_ns"], first=req.get("first_send_ns"), last=req.get("last_send_ns"),
                     finish=req["finish"]["wall_ns"], abort=req.get("abort", {}).get("wall_ns"))
        reason = req["finish"]["reason"]
    if req["prompt"] - work["cached"] + work["replay"] != t["prompt"]:
        raise ValueError("prompt conservation")
    work.update(requests=1, prompt=req["prompt"], scheduled=t["prompt"], chunks=t["chunks"], rows=rows,
                decode_context=t["decode_context"], clipped=t["clipped"], aborts=int(reason in ("abort", "FINISHED_ABORTED")))
    work.update({k: v for k, v in t.items() if k.startswith("decode_rows_")})
    return work, times, reason


def _link_delivery(req, work, times, attempt, client, clocks, windows):
    """Check identity across an export, an attempt and a server row and intersect their observed clocks."""
    embedded = req["client"]
    if bool(embedded) != bool(client) or (embedded and any(client[k] != v for k, v in embedded.items())):
        raise ValueError("different server export")
    if attempt is None:
        if client or _observer_window(windows, times["admit"]) != "outside":
            raise ValueError("unidentified in-window service request")
        return "outside"
    if req.get("attempt") and req["attempt"] != attempt:
        raise ValueError("different server credit")
    if attempt["response_id"] and attempt["response_id"] not in (req["rid"], req.get("external")):
        raise ValueError("response ID differs from service ID")
    c = clocks["clocks"]
    offset = clocks["start_ns"] - c["start"]
    delays = clocks["delays_ns"]
    delays["send_to_admit"] = times["admit"] - clocks["start_ns"]
    if times["first"] is not None:
        delays["admit_to_first"] = times["first"] - times["admit"]
    for name in ("first", "last"):
        if c[name] is not None and times[name] is not None:
            delays["service_to_" + name] = c[name] + offset - times[name]
    if times.get("abort") and "cancel_receive" in c:
        delays["cancel_to_abort"] = times["abort"] - offset - c["cancel_receive"]
    delays["finish_to_receive"] = c["receive"] + offset - times["finish"]
    if "cancel_receive" in c:
        delays["cancel_to_finish"] = times["finish"] - offset - c["cancel_receive"]
        work["receive_before_finish"] = int(delays["finish_to_receive"] < 0)
        work["finish_before_cancel"] = int(delays["cancel_to_finish"] < 0)
    usage = clocks["usage"]
    work.update(attempts=1, received=1, exported=int(bool(client)), cancelled=attempt["cancelled"],
                partial=attempt["partial"], content=attempt["content_count"], empty=int(c["first"] is None),
                chunks_http=clocks["chunks"], messages=clocks["messages"], first_chunk=int(c["first_chunk"] is not None),
                counted=int(attempt["disposition"] == "counted"), first_callback=int("first_release" in c),
                response_ids=int(bool(attempt["response_id"])), known_usage=int(usage is not None),
                usage=usage or 0, synthetic=int(bool(client and attempt["request"] != attempt["result_request"])),
                pushed_after_receive=int(c.get("result_pushed", 0) > c["receive"]))
    if "join_release" in clocks["gates"]:
        cause = max((k for k in ("deadline", "satisfied", "rollback", "deadline_expired") if k in clocks["gates"]),
                    key=clocks["gates"].get, default="unknown")
        work["join_" + cause] = 1
    if clocks["received_during"] is None:  # a link-only fixture without lifecycle timing (r8-kit)
        raise ValueError("credit record lacks received_during: its lifecycle timing is missing")
    work["receive_" + clocks["received_during"]] = 1
    work["admit_" + _observer_window(windows, times["admit"])] = 1
    work["finish_" + _observer_window(windows, times["finish"])] = 1
    if usage is not None and usage != work["handed"]:
        raise ValueError("usage differs from service handoff")
    if not client:
        if attempt["included"] is not None:
            raise ValueError("missing export")
        return "unexported"
    if (client["phase"], client["phase_index"], client["credit"], client["x_request_id"]) != (
            clocks["phase"], clocks["raw_phase_index"], clocks["credit"], attempt["result_request"]):
        raise ValueError("wrong raw phase, credit or export result")
    if not work["synthetic"] and client["start_ns"] != clocks["start_ns"]:
        raise ValueError("wrong start clock")
    if client["ttft_s"] is not None and c["first"] is not None:
        delays["first_to_export_first"] = client["start_ns"] + round(client["ttft_s"]*1e9) - offset - c["first"]
    if c["last"] is not None:
        delays["last_to_export_end"] = client["end_ns"] - offset - c["last"]
    delays["end_to_receive"] = c["receive"] + offset - client["end_ns"]
    work.update(known_output=int(client["osl"] is not None), output=client["osl"] or 0)
    if client["osl"] is not None and client["osl"] != usage:
        raise ValueError("export differs from usage")
    group = _export_group(client, windows[1][2])
    if group in ("sending", "drain"):
        if not attempt["included"] or client["isl"] != work["prompt"] or client["osl"] is None:
            raise ValueError("scored input mismatch")
        diff = attempt["content_count"] - 1 - work["advancing"]
        work["fewer" if diff < 0 else "more" if diff > 0 else "equal"] = 1
        work["gap_count_mismatch"] = int(attempt["content_count"] - 1 != client["gaps"])
    return group


def _check_prior(req, prior):
    """Compare the same admission before and after adding native credits and labeling post-stop counts."""
    if not prior:
        raise ValueError("missing prior admission")
    for k in ("dp", "id", "rid", "client", "prompt", "limit", "finish", "committed", "verifies", "cached",
              "exposure", "first_send_ns", "last_send_ns", "first_verify", "last_verify", "last_discard"):
        if req.get(k) != prior.get(k):
            raise ValueError("prior admission differs: " + k)
    for key, value in prior["totals"].items():
        field = key.replace("draw_", "returned_").replace("raw_verified", "returned_verified")
        if req["totals"].get(field) != value:
            raise ValueError("prior work differs: " + key)


def _native_match(db, rt, engine, req):
    import json
    candidates = _observer_candidates(req) if engine == "vllm" else {req["rid"], _ts_wire(req["rid"])}
    hits = [row for x in candidates if (row := db.execute(
        "select id,record,attempt from client where id=?", (x,)).fetchone())]
    attempt = client = clocks = None
    if hits:
        x, record, data = hits[0]
        if len(hits) != 1 or not db.execute("update client set used=1 where id=? and used=0", (x,)).rowcount:
            raise ValueError("ambiguous or reused HTTP origin")
        attempt = json.loads(data)
        client = json.loads(record) if record else None
        clocks = rt.credit_clocks(db, attempt)
    return attempt, client, clocks


def link_requests(point, engine, ranks, width, windows, credits, requests, output, prior=None):
    """Join native HTTP credits to keyed observer rows from this point and summarize their observed intervals."""
    import contextlib, json, sqlite3, tempfile
    from pathlib import Path

    _check_observer_outputs(output, None)
    rt = _load_request_times_module()
    summary = dict(windows_ns=windows, counts=collections.Counter(), unmatched_exports=collections.Counter())
    groups = summary["groups"] = collections.defaultdict(collections.Counter)
    samples = collections.defaultdict(list)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, contextlib.ExitStack() as stack:
        db = stack.enter_context(contextlib.closing(sqlite3.connect(Path(tmp)/"index", uri=True)))
        db.executescript("""
            pragma journal_mode=off;
            create table client(id text primary key,record,attempt,used default 0);
            create table seen(dp,id,rid unique,primary key(dp,id)) without rowid;
        """)
        _observer_clients(db, point, credits, windows[1][2], summary)
        summary["prefixes"] = db.execute("select * from credit.worker_prefixes").fetchall()
        summary["frontier"] = rt.credit_frontier(db)
        summary["reused_numbers"] = db.execute("""select count(*) from credit.attempts a join credit.attempts b
              on a.phase_index=0 and b.phase_index=1 and a.credit=b.credit and a.issued_ns<>b.issued_ns""").fetchone()[0]
        if summary["counts"]["attempts_without_request"] or summary["unmatched_exports"]:
            raise ValueError("need an HTTP origin for every credit and export")
        values = [v for v, in db.execute("""select json_extract(record,'$.itl_ms') from client
                  where json_extract(record,'$.phase')='profiling' and not json_extract(record,'$.error')
                  and not json_extract(record,'$.cancelled')""") if v and v > 0]
        band = [percentile(values, q) for q in (.89, .9, .91)]
        values.sort()
        lo = int(.9 * (len(values)-1))
        summary.update(itl_count=len(values), itl_ms=band, p90_pair=values[lo:lo+2])
        linked = Path(tmp)/"linked"
        stream = stack.enter_context(linked.open("x"))
        old = stack.enter_context(prior.open()) if prior else None
        with requests.open() as source:
            for line in source:
                req = json.loads(line)
                if old:
                    _check_prior(req, json.loads(next(old, "null")))
                dp, key = req["dp"], req["key" if engine == "vllm" else "id"]
                if not 0 <= dp < ranks:
                    raise ValueError("wrong rank")
                db.execute("insert into seen values(?,?,?)", (dp, key, req["rid"]))
                attempt, client, clocks = _native_match(db, rt, engine, req)
                work, times, reason = _link_work(req, engine, width)
                group = _link_delivery(req, work, times, attempt, client, clocks, windows)
                labels = [group]
                if work["aborts"]:
                    labels.append("abort")
                if clocks and clocks["phase"] == "profiling":
                    labels.append("profile")
                    if client and group in ("sending", "drain"):
                        labels.append("scored")
                        if client["itl_ms"] and band[0] <= client["itl_ms"] <= band[2]:
                            labels.append("band")
                    bucket = "scored" if "scored" in labels else group
                    for name, delta in clocks["delays_ns"].items():
                        samples[bucket + "/" + name].append(delta)
                        if name in ("service_to_first", "end_to_receive"):
                            samples[f"{bucket}/{dp}/{name}"].append(delta)
                    for timer in clocks["timers"]:
                        if timer["late_ns"] is not None:
                            samples[bucket + "/timer_late"].append(timer["late_ns"])
                            if timer["late_ns"] > 0:
                                samples[bucket + "/timer_positive"].append(timer["late_ns"])
                        else:
                            work["no_when"] = work.get("no_when", 0) + 1
                    if client and client["itl_ms"]:
                        samples[f"{bucket}/{dp}/itl_ms"].append(client["itl_ms"])
                for label in labels:
                    groups[label].update(work)
                    groups[f"{label}/{dp}"].update(work)
                row = dict(dp=dp, key=key, rid=req["rid"], labels=labels, reason=reason, work=work,
                           service_ns=times, attempt=attempt, client=client, observation=clocks)
                print(json.dumps(row, separators=(",", ":")), file=stream)
        if summary["counts"]["attempts"] != sum(groups[k]["attempts"] for k in ("warmup", "warmup_error", "profile")):
            raise ValueError("attempts do not partition across phases")
        if old and old.readline():
            raise ValueError("extra prior admission")
        if db.execute("select count(*) from client where used=0").fetchone()[0]:
            raise ValueError("unmatched HTTP origin")
        summary["samples"] = {k: [len(v), min(v), percentile(v, .5), percentile(v, .9), max(v), sum(v)]
                              for k, v in samples.items()}
        stream.close()
        os.link(linked, output)
    return summary


def request_work_main(argv):
    import argparse, json, engine_logs
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="batch_log.py request-work", description=request_work.__doc__)
    ap.add_argument("point", type=Path)
    ap.add_argument("--engine", choices=("tokenspeed", "vllm"), default="tokenspeed")
    ap.add_argument("--ranks", type=int, required=True)
    ap.add_argument("--verify-rows", type=int, required=True, help="draft proposals plus one target position")
    ap.add_argument("--sent-end-ns", type=int, help="required unless --events-dir reads it from aiperf.log")
    ap.add_argument("--grace-s", type=float, default=30.)
    ap.add_argument("--replay-window", type=int, default=0, help="tokens replayed per hit up to its size")
    ap.add_argument("--forced", type=float, help="model independent floor/ceil draws at this mean on capped outputs")
    ap.add_argument("--endpoint")
    ap.add_argument("--events-dir", type=Path, help="join closed TOKENSPEED_REQUEST_EVENTS_DIR or STEP_RECORD_EVENTS_DIR streams")
    ap.add_argument("--credit-db", type=Path, help="request_times.py lifecycle SQLite file")
    ap.add_argument("--device-db", type=Path,
                    help="index paired admission and stream events into a new SQLite file, requires "
                         "--device-local-tokens N [N ...] for exact local token counts to tally across indexed launches")
    # Document the companion above to keep the usage printed on existing refusals stable.
    ap.add_argument("--device-local-tokens", type=int, nargs="+", metavar="N", help=argparse.SUPPRESS)
    ap.add_argument("--served-revision", help="full served toolkit (vLLM) or engine (TokenSpeed) commit")
    ap.add_argument("--qualified-device-segments", action="store_true",
                    help="isolate exactly reconciled vLLM admission and paired-RPC writer gaps")
    ap.add_argument("--qualified-device-tail", action="store_true",
                    help="retain declared pending timers, pending markers and native worker shutdown prefixes")
    ap.add_argument("--link-requests", type=Path, help="join keyed observer JSONL to native credits")
    ap.add_argument("--prior-requests", type=Path, help="check previous TokenSpeed observer output row by row")
    ap.add_argument("--requests-out", type=Path, help="with --events-dir: new JSONL per admission or add key")
    ap.add_argument("--batches-out", type=Path, help="also stream each joined schedule, timer and result to new JSONL")
    ap.add_argument("--observed-requests", type=Path,
                    help="vLLM --membership: audit the first-content clock and condition allocations on observed openings")
    ap.add_argument("--qualified-prefix", action="store_true",
                    help="vLLM only: accept a drained core prefix ending in post-profile empty abort, export indices")
    ap.add_argument("--membership", action="store_true", help="check rank allocations and fixed-cohort scores")
    a = ap.parse_args(argv)
    if a.observed_requests and (not a.membership or a.engine != "vllm"):
        ap.error("--observed-requests requires vLLM --membership")
    if a.qualified_prefix and (not a.events_dir or a.engine != "vllm"):
        ap.error("--qualified-prefix requires vLLM --events-dir")
    if a.prior_requests and not (a.link_requests and a.engine == "tokenspeed"):
        ap.error("--prior-requests requires TokenSpeed --link-requests")
    if a.link_requests and (not a.credit_db or not a.requests_out or a.events_dir or a.membership or a.batches_out):
        ap.error("--link-requests needs --credit-db and --requests-out alone")
    if a.qualified_device_segments and (not a.device_db or a.engine != "vllm"):
        ap.error("--qualified-device-segments requires vLLM --device-db")
    if a.device_db:
        if (not a.events_dir or not a.credit_db or not a.requests_out or a.batches_out or a.qualified_prefix
                or a.link_requests or a.membership or a.ranks != 8 or a.verify_rows != 6
                or not re.fullmatch("[0-9a-f]{40}", a.served_revision or "")):
            ap.error("--device-db needs --events-dir, --credit-db, --requests-out, --served-revision, DP8 and width 6 alone")
        if not a.device_local_tokens or min(a.device_local_tokens) < 1:
            ap.error("--device-db requires positive --device-local-tokens")
    elif a.served_revision or a.qualified_device_tail or a.device_local_tokens:
        ap.error("device options require --device-db")
    elif a.credit_db and not a.link_requests and (not a.events_dir or a.engine != "tokenspeed"):
        ap.error("--credit-db requires TokenSpeed --events-dir")
    if a.membership and (a.events_dir or a.requests_out or a.batches_out):
        ap.error("--membership cannot be combined with observer input or output")
    if a.membership and not (a.forced and 3 < a.forced < 4 and a.verify_rows == 6 and a.grace_s == 30):
        ap.error("--membership requires a synthetic length between 3 and 4, width 6 and grace 30")
    root = a.point / "aiperf"
    metrics = engine_logs.read_aiperf_server_metrics(root / "server_metrics_export.json", a.endpoint)
    start, end = (metrics["phase_ns"][k] / 1e9 for k in ("start_ns", "end_ns"))
    bounds = None
    if a.sent_end_ns is None:
        if not a.events_dir and not a.link_requests:
            ap.error("--sent-end-ns is required without --events-dir")
        bounds = _profile_bounds(a.point)
        a.sent_end_ns = bounds[1]
    stop = a.sent_end_ns / 1e9
    if not start < stop <= end or min(a.ranks, a.verify_rows) < 1 or a.grace_s < 0:
        ap.error("need a sending boundary within the profile, positive ranks and width, nonnegative grace")
    if a.replay_window < 0 or (a.forced is not None and not 1 <= a.forced <= a.verify_rows):
        ap.error("need a nonnegative replay window and a forced length within the verify width")
    if a.events_dir or a.requests_out or a.batches_out:
        import sqlite3
        if not ((a.events_dir or a.link_requests) and a.requests_out):
            ap.error("observer input needs --events-dir DIR --requests-out FILE")
        warm = engine_logs.read_aiperf_server_metrics(root / "server_metrics_export.json", a.endpoint, phase="warmup")
        lo, hi = (metrics["phase_ns"][k] for k in ("start_ns", "end_ns"))
        grace = min(hi, a.sent_end_ns + round(a.grace_s * 1e9))
        windows = [("warmup", warm["phase_ns"]["start_ns"], warm["phase_ns"]["end_ns"]),
                   ("sending", lo, a.sent_end_ns), ("grace", a.sent_end_ns, grace), ("cancel_wait", grace, hi)]
        if not windows[0][1] < windows[0][2] <= lo:
            ap.error("invalid warmup and profiling boundaries")
        try:
            args = (a.point, a.events_dir, a.ranks, a.verify_rows, windows, a.requests_out, a.batches_out)
            if a.device_db or a.link_requests:
                import _request_device
                windows = _request_device.credit_windows(a.point, a.credit_db, windows, warm)
            if a.device_db:
                import _request_device
                if (bounds or _profile_bounds(a.point)) != (lo, a.sent_end_ns, hi):
                    raise ValueError("profile clocks disagree")
                joined = _request_device.join(sys.modules[__name__], a, windows)
            elif a.link_requests:
                if (bounds or _profile_bounds(a.point)) != (lo, a.sent_end_ns, hi):
                    raise ValueError("profile clocks disagree")
                joined = link_requests(a.point, a.engine, a.ranks, a.verify_rows, windows, a.credit_db,
                                       a.link_requests, a.requests_out, a.prior_requests)
            elif a.engine == "tokenspeed":
                if (bounds or _profile_bounds(a.point)) != (lo, a.sent_end_ns, hi):
                    raise ValueError("profile clocks disagree")
                joined = tokenspeed_observer_join(*args, credits=a.credit_db, replay=a.replay_window, forced=a.forced)
            else:
                if a.qualified_prefix and (bounds or _profile_bounds(a.point)) != (lo, a.sent_end_ns, hi):
                    raise ValueError("profile clocks disagree")
                joined = vllm_observer_join(*args, qualified_prefix=a.qualified_prefix)
        except (ValueError, KeyError, IndexError, TypeError, OSError, sqlite3.Error) as exc:
            ap.error(str(exc))
        if a.device_db or a.link_requests:
            joined["native_warmup_end_ns"] = windows[0][2]
            joined["metrics_warmup_end_ns"] = warm["phase_ns"]["end_ns"]
        print(json.dumps(joined, indent=2))
        return 0
    counters = collections.Counter()
    by_rank = {}
    for name, m in metrics["metrics"].items():
        if m["type"] != "counter" or "_per_pos" in name:
            continue
        for s in m["series"]:
            labels = s["labels"]
            key = "/".join([name] + [labels[k] for k in ("source", "finished_reason", "mode", "phase") if k in labels])
            counters[key] += s["stats"]["total"]
            if name in ("tokenspeed:target_forward_dispatches", "tokenspeed:spec_decode_num_drafts"):
                by_rank.setdefault(name, {})[labels["dp_rank"]] = s["stats"]["total"]
    records = aiperf_request_records(root / "profile_export.jsonl", work=True, gap_summary=a.membership)
    clients = collections.defaultdict(collections.Counter)
    for r in records:
        group = _export_group(r, stop)
        clients[group].update(n=1, prompt=r["isl"] or 0, output=r["osl"] or 0, cached=r["cache_read"] or 0,
                              missing_cache=int(r["cache_read"] is None))
    dispatch = collections.defaultdict(collections.Counter)
    result = dict(phase=metrics["phase_ns"], endpoint=metrics["endpoint"], endpoints=metrics["endpoints"],
                  counters=counters, clients=clients, dispatch=dispatch, by_rank=by_rank)

    def phase(t):
        return "sending" if t < stop else "grace" if t < stop + a.grace_s else "cancel_wait"

    if a.engine == "tokenspeed":
        log = a.point / "server.stderr.log"
        with log.open() as fh:
            requests = request_lines(fh)
        with log.open() as fh:
            events = parse_lines(line for line in fh if "batch." in line)
        averages = acceptance_by_rid([log])
        warm = engine_logs.read_aiperf_server_metrics(root / "server_metrics_export.json", a.endpoint, phase="warmup")
        result["warm_ranks"] = {name: [s["labels"]["dp_rank"] for s in warm["metrics"].get(name, {}).get("series", [])]
                                for name in ("tokenspeed:spec_decode_num_drafts", "tokenspeed:generation_tokens")}
        drain_rounds = 0
        rounds = dp_rounds(events)
        for rd in rounds:
            if start <= rd["ts"] < end:
                lines = rd["lines"]
                d = dispatch[phase(rd["ts"])]
                partial = set(lines) != set(range(a.ranks))
                d["partial" if partial else "complete"] += 1
                drain_rounds += max(e["ts"] for e in lines.values()) >= stop
                for rank, e in lines.items():
                    d.update(lines=1, rows=line_decode_rows(e), prompt=line_prompt_tokens(e, a.verify_rows),
                             cached=e.get("cached_token", 0), crossed=int(phase(e["ts"]) != phase(rd["ts"])))
                    d[f"rank_{rank}"] += 1
                    if partial:
                        d.update(partial_rows=line_decode_rows(e), partial_prompt=line_prompt_tokens(e, a.verify_rows))
        result["join"] = request_work(records, requests, averages, start, stop, end, a.replay_window, a.forced,
                                      drain_rounds)
    else:
        with (a.point / "server.stderr.log").open() as fh:
            dropped = [m[1] for line in fh if "auto-aborting request due to dropped stream" in line
                       if (m := re.search(r'request_id="chatcmpl-([0-9a-f-]{36})-', line))]
        result["dropped_streams"] = dict(lines=len(dropped), distinct=len(set(dropped)),
                                         exported=len(set(dropped).intersection(r["x_request_id"] for r in records)))
        with (a.point / "server.stdout.log").open() as fh:
            steps, _, _ = parse_vllm_steps(fh)
        _, _, rows, audit = _vllm_dp_rows(steps, start, end, index_ranks=a.ranks)
        result["indices"] = [audit["first"], audit["last"]]
        # Preserve phase order from the log even when timers arrive out of index order.
        phases = {}
        for s in steps:
            if start <= s["start"] < end and s["i"] not in phases:
                row = rows[s["i"] - audit["first"]]
                phases[s["i"]] = phase(row["first_start"])
        for name in phases.values():
            dispatch[name]["complete"] += 1
        for s in steps:
            if start <= s["start"] < end:
                group = phases[s["i"]]
                dispatch[group].update(lines=1, rows=s["gen_reqs"], prompt=s["ctx_tokens"],
                                       gen_tokens=s["gen_tokens"], crossed=int(phase(s["start"]) != group))
    result["all_dispatch"] = sum(dispatch.values(), collections.Counter())
    if a.membership:
        series = {name: [(s["labels"], s["stats"]["total"]) for s in metric["series"]]
                  for name, metric in metrics["metrics"].items() if metric["type"] == "counter"}
        inputs = (dict(requests=requests, averages=averages, rounds=rounds) if a.engine == "tokenspeed"
                  else dict(steps=steps))
        data = _membership_load(a.point, start, end, records, a.ranks, a.verify_rows, **inputs)
        result["membership"] = _membership(data, series, a.forced, stop, a.replay_window, a.verify_rows,
                                           result.get("indices", [0])[0], a.observed_requests,
                                           dropped if a.engine == "vllm" else ())
    print(json.dumps(result, indent=2, default=lambda x: x.tolist()))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["request-work"]:
        sys.exit(request_work_main(sys.argv[2:]))
    sys.argv[1:] = join_utc_offset(sys.argv[1:])  # a negative --log-utc-offset given apart, in every mode
    if sys.argv[1:2] == ["joint-work"]:
        sys.exit(joint_work_main(sys.argv[2:]))
    if sys.argv[1:2] == ["vllm-steps"]:
        sys.exit(vllm_steps_main(sys.argv[2:]))
    if sys.argv[1:2] == ["atom-steps"]:
        sys.exit(atom_steps_main(sys.argv[2:]))
    if sys.argv[1:2] == ["step-makeup"]:
        sys.exit(step_makeup_main(sys.argv[2:]))
    if sys.argv[1:2] == ["memory-dump"]:
        sys.exit(memory_dump_main(sys.argv[2:]))
    if sys.argv[1:2] == ["memory"]:
        sys.exit(memory_main(sys.argv[2:]))
    if sys.argv[1:2] == ["gate"]:
        sys.exit(gate_main(sys.argv[2:]))
    if sys.argv[1:2] == ["itl-budget"]:
        sys.exit(itl_budget_main(sys.argv[2:]))
    if sys.argv[1:2] == ["pool-audit"]:
        sys.exit(pool_audit_main(sys.argv[2:]))
    if sys.argv[1:2] == ["books"]:
        sys.exit(books_main(sys.argv[2:]))
    if sys.argv[1:2] == ["rank"]:
        sys.exit(rank_main(sys.argv[2:]))
    if sys.argv[1:2] == ["carried-compare"]:
        sys.exit(carried_compare_main(sys.argv[2:]))
    if sys.argv[1:2] == ["split-mean"]:
        sys.exit(split_mean_main(sys.argv[2:]))
    if sys.argv[1:2] == ["prefix-share"]:
        sys.exit(prefix_share_main(sys.argv[2:]))
    if sys.argv[1:2] == ["prefix-misses"]:
        sys.exit(prefix_misses_main(sys.argv[2:]))
    if sys.argv[1:2] == ["ttft-parts"]:
        sys.exit(ttft_parts_main(sys.argv[2:]))
    if sys.argv[1:2] == ["startup"]:
        sys.exit(startup_main(sys.argv[2:]))
    if sys.argv[1:2] == ["gateway-workers"]:
        sys.exit(gateway_workers_main(sys.argv[2:]))
    if sys.argv[1:2] == ["trace-steps"]:
        sys.exit(trace_steps_main(sys.argv[2:]))
    if sys.argv[1:2] == ["rounds"]:
        sys.exit(rounds_main(sys.argv[2:]))
    if sys.argv[1:2] == ["rebalance"]:
        sys.exit(rebalance_main(sys.argv[2:]))
    if sys.argv[1:2] == ["interval-fit"]:
        sys.exit(interval_fit_main(sys.argv[2:]))
    if sys.argv[1:2] == ["round-sizes"]:
        sys.exit(round_sizes_main(sys.argv[2:]))
    if sys.argv[1:2] == ["pressure"]:
        sys.exit(pressure_main(sys.argv[2:]))
    if sys.argv[1:2] == ["dp-spread"]:
        sys.exit(dp_spread_main(sys.argv[2:]))
    if sys.argv[1:2] == ["prefill"]:
        sys.exit(prefill_main(sys.argv[2:]))
    if sys.argv[1:2] == ["dp-transitions"]:
        sys.exit(dp_transitions_main(sys.argv[2:]))
    if sys.argv[1:2] == ["dp-rows"]:
        sys.exit(dp_rows_main(sys.argv[2:]))
    if sys.argv[1:2] == ["line-gaps"]:
        sys.exit(line_gaps_main(sys.argv[2:]))
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) == 2 else 2)
    with open(sys.argv[1], errors="replace") as fh:
        print(dict(collections.Counter(e["kind"] for e in parse_lines(fh))))
