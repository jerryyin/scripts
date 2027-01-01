# tokenspeed/serving/ — measuring a running TokenSpeed server

Tools that drive a `ts serve` server over HTTP and read its log (`ts_control::batch_log` lines).
Server flags, server start/stop, fixed-batch decode, serving load, prefill and the real-token prompt
bank are owned by [lightseekorg/amd-tracking](https://github.com/lightseekorg/amd-tracking): the
recipes in `apps/inference_engine_benchmark/recipes/`, `skills/inference_engine/benchmark/scripts/manage_server.py`,
`apps/inference_engine_benchmark/scripts/run_nightly_tiered.py` (retained-KV harness),
`skills/inference_engine/benchmark/scripts/run_evalscope_matrix.py` (with `--output-tokens 1
--prefill-summary` for prefill) and `skills/inference_engine/retained-kv/scripts/prepare_token_corpus.py`
(`--format git-docs` builds the natural-prose text from a Git tree's documentation).

| Path | Measures |
| --- | --- |
| `batch_log.py` | The one parser of the server log and a log follower; every tool below imports it, and `acceptance_by_rid` is the one reader of per-request acceptance. `request_lines` reads ts-control's `event=ts_request_accepted` / `event=ts_request_finished` lines (rid, token fields, finish reason, and the DP rank where a line names one; none does at `7a4ac505` / `8ff75853`), for `serving/otlp_sink.py join`. Modes: `dp-spread` (prefill rows and, with `--tokens`, prefilled and prefix-cached tokens per attention-DP rank and time window), `line-gaps` (gaps between batch lines above a threshold), `prefill` (prefill points: chunks, chunk times, validity, batching), `interval-fit` (prefill round cost and each rank's own prefill / peer-wait / decode split from the exact round count between Decode lines), `round-sizes` (prefill round sizes and the gap envelope by size), `dp-transitions` (attention-DP round kinds per rank and what follows an all-Prefill round), `dp-rows` (decode rows across the attention-DP ranks per round of the batch lines, per time bin, under per-rank caps, per slice of an AIPerf running-requests gauge of vLLM or TokenSpeed, or replayed under a session-affine placement (`--route-sim`); `kernel_components.py --skew-rows` is its traced steps' form), `trace-steps` (the batch lines behind each step of a kernel trace), `pressure` (round kinds, request slots, queue, decode rows per Mix line, KV-page peaks and full-budget round times per rank; retractions and request-level prefix-cache tokens per window), `rounds` (one row per batch line with its attention-DP round, round time, decode rows and prompt tokens; `--petit-sub-batch N` the Gluon Petit calls per round), `rebalance` (TokenSpeed's live expert rebalances, main's `--enable-eplb`: the Rust controller's window, snapshot, commit and applied lines and the Python updater's per-layer and staging lines grouped into rebalances and chunks; per rebalance the window's forwards, observed and expected balancedness and their inverses, moved slots and bytes (per model, with required `--slot-bytes` as fallback), and the Snapshot, Commit and each ApplyChunk round's excess over the same rank's rounds of the same kind and size around it, per rank and max; fixture lines from main's format strings in `log_fixtures.py`; where TokenSpeed logs each rebalance's cost itself, the updater's cost lines of dsv41-mi355-dep8-rebuild-on-main r2-eplb-dev2's series (`Expert rebalance K MODEL snapshot` / `chunk C layers ...` / `chunk C balance`), per chunk the ranks' slots and bytes, the busiest rank's received slots and the slowest rank's host and device milliseconds, and per series (observed / expected, total / decode / prefill) each layer's busiest/mean with its mean and max: `summarize_rebalance_cost`, fixture `fixtures/eplb-cost/`; per rebalance its cost net of the overlap shift (`rebalance_block_cost`: the snapshot's round and the commit's through the last chunk's as blocks timed at `ROUND_LAG` with a round on each side, against each round's kind and size, so a blocking op that waits for the prompt-carrying forward dispatched before it is not charged that forward; `net cost ms`, `ops after a prompt round`) and the window's host gaps as `itl-budget` counts them (`--host-factor`, default 2) with how many lie in the rebalances' blocks and their excess over the median in and outside the blocks; the kept rebalances' totals with the medians of the live plan's observed balance at the snapshot, the committed plan's expected balance and the layers the gain gate kept; a rebalance with no `applied` line whose cost lines all name one `K` takes that `K`, `k_from: logged`; with `--eplb-min-balance-gain G` (r2c-eplb-churn's TokenSpeed `55dde97d`) EP rank 0's `Expert rebalance <model>: K of L layers keep their live rows` line is each rebalance's `hold` (kept, layers, min_gain) and a line after the first table; a negative `--log-utc-offset` is given as `-05:00` or `--log-utc-offset=-05:00`, in every mode, `join_utc_offset`; `--by-age K` what a rebalance buys and costs from its own lines, `rebalance_by_age`, `REBALANCE_AGE_RULE`: each layer's observed busiest/mean by the age of its live row, the observed and expected series over the rebalances of k >= K, and the fits of the net cost on the transfer's device milliseconds and of a chunk's device milliseconds on its busiest rank's received slots), `memory --predict-utilization U1,U2,...` (no `--memory-log` needed: a DeepSeek V4.1 start's KV parents, KV GiB, free and device used after start and, with `--draw MIN,MAX`, the hour's minimum free at other `--gpu-memory-utilization` values, from the start's logged terms: T0 of `Init comm buff end`, the ServerArgs utilization, the `CUDA-graph memory reserve`, the `Cache resident` terms and each rank's summary `Device free`, by `START_PREDICT_RULE`, dsv41-mi355-c64-384 round 16's method; `--free-from LOG` another start's free after start, `--graph-bytes` / `--workspace-bytes` the predicted start's terms, `--weight-bytes B` device bytes it adds before its cache profile (redundant experts' replicas), which its KV pool loses; fixtures `fixtures/start-memory/`, where it reproduces the kept 0.75 and 0.83 starts' parents exactly), `memory` (TokenSpeed's `--memory-log` records per rank: the static terms, a binned timeline of allocated, reserved, device used, fragmentation and memory outside the allocator, the device-used and reserved peaks with their step's makeup and their decomposition into weights, KV arena, fixed workspaces, CUDA-graph pools, PyTorch working memory, fragmentation, Gluon Petit's heap and the rest, allocator retries and OOMs, the steps before the peak, the watchdog's dumps and the logger's cost; a device-used peak read from the watchdog between records is marked approximate (`used_from`), its `outside_other` split into the record's remainder and what the device gained before the watchdog's reading; the fixed workspace is the startup budget's hold-back, not allocated bytes; a record's `extend_context_max` / `_sum` (the extend rows' context before the step) beside each peak and row; `--table` one row a rank instead: static reserved, reserved peak and its growth, device-used peak, minimum free, allocator retries/OOMs and dumps, with their range over the ranks (`MEMORY_TABLE_RULE`); fixture `fixtures/memory-log/`), `memory-dump` (TokenSpeed's memory-watchdog dumps, `--memory-watchdog-gib`'s `memwatch-*.pickle`, read with `pickle` alone, no torch, with the `.json` beside each: the trigger and `memory_stats`, bytes per block state (live, pending free after `record_stream`, cached free), per stream / pool / segment type, the cached-free size distribution, the largest live and pending-free blocks by allocation site, and from the allocator history the new segments by site and the most bytes pending free at once; synthetic fixtures in `test_batch_log.py`), `gate` (the attention-DP prefill-delay gate replayed over a log written with `--decode-log-interval 1`: every decode-only round by cause, decode-only runs, blocking ranks and the prompt-entry rate; `--compare` two starts' round medians bin by bin) and `step-makeup` (what a prefill-carrying step holds, per rank and over all ranks: prompt tokens a step, requests with prompt tokens a step, capped steps from a capped log's `#capped-req` or bounds at `--threshold T` on an uncapped one, checked against the `MemoryStep` records; `--engine vllm --server-metrics` the same from vLLM's Prometheus histograms, `engine_logs.vllm_step_makeup`; fixtures `fixtures/step-makeup/`, `fixtures/engine-logs/aiperf-server-metrics-vllm-dep8-steps.json`; `--chunk-positions CAP` adds the computed prefill chunks' positions in their requests from the finished-request lines split at the per-request cap, `CHUNK_POSITIONS_RULE`: token-weighted start percentiles, the mean position of a computed token, chunk sizes) and `prefix-share` (the prefix-cache share an AIPerf profiling window reached, cached / (new + cached) over its Prefill and Mix lines, beside the client's theoretical share, their ratio and computed prompt tokens per second per GPU) and `gateway-workers` (the gateway's own requests per attention-DP rank worker from its `/metrics` snapshots, interpolated over a window) and `prefix-misses` (where that window's recomputed prompt tokens are, per request: first / near-zero / partial hits by agent depth and turn, the attention-DP rank join and consecutive-turn rank changes, and the KV pool's fill against the misses) and `ttft-parts` (where each profiling request's time to first token goes: client to accept, to the next attention-DP prefill opening, the openings that passed it over, its chunk rounds; over all requests and the TTFT tail, what the tail holds, per attention-DP rank and per time bin, with each request's rank joined from its first-chunk round's `#cached-token` partition when OTLP spans give the round). [Details](#batch_logpy) |
| `sustained/` | A multi-turn agentic load replayed with EvalScope for a fixed duration, and the decode batch sizes the server actually ran (`build_workload.py`, `run_sustained.sh`, `analyze_sustained.py`, whose `--steady A:B` also gives client metrics over a steady window and `--instances` conversation counts); `prefix_reuse.py` measures how often later turns reuse their previous turn's cached prefix under data-parallel placement; both read the EvalScope database through `evalscope_db.py`, which also defines the steady window (each output names its anchor) and, as `evalscope_db.py full-batch-itl DB`, gives the ITL of a fixed batch over the window where all its requests decode at once (test `test_full_batch_itl`); `DATASET.md` characterises `lightseekorg/agentic-dataset` |
| `engine_logs.py` | The reference engines' records for `e2e_decompose.py --engine sglang\|vllm\|atom` and `batch_log.py MODE --engine sglang` (`atom-steps`, `step-makeup --engine atom` for ATOM): SGLang's scheduler batch lines (same event fields, times refined below a second from their throughput fields), vLLM's periodic stats lines and its cross-DP prefill hold's 30 s summaries (`VLLM_HOLD_RULE`: the policy's own pure-decode step period `t_dec` and mixed-step fit, printed by `e2e_decompose.py --engine vllm` as `log[all] prefill hold`; and `vllm_pooled`, `VLLM_POOLED_RULE`: the engines' computed prompt and decode tokens summed, engine 0's step counter and steps a second over the metrics phase, the server's request-weighted TPOT and ITL means, printed as `engines pooled`), ATOM's engine-status lines (`parse_atom_lines`, `atom_steps`) and `atom:` histograms (`atom_step_makeup`), and the engines' Prometheus metrics per DP rank from AIPerf's `server_metrics_export.json` or a pair of `/metrics` snapshots; `PARTS` says per breakdown part what each engine gives exactly, approximately (how) or not at all (and the server setting that would); `e2e_decompose.py --parts-table` prints it (below) |
| `e2e_decompose.py` | Split one serving run's server log into per-rank prefill, decode and idle time, with `--engine vllm --vllm-step-log SERVER_STDOUT_LOG` (a vLLM served with the toolkit recipe's `RECIPE_STEP_RECORD=on`) each DP engine's prompt-step, decode-only and dummy seconds and the time not in a step from vLLM's per-step records (`batch_log.vllm_steps`), per phase of an amd-tracking matrix run or over an AIPerf profiling window; the decode round time by batch and context (`--step-table`) and the interactivity it predicts (`--predict-intvty`); the window as a few kinds of round with their share of rank time and a step proxy's spec (`--step-kinds`); a closed-loop prediction from prefill and decode measurements (`--predict`), chunk-time what-ifs (`--chunk-model`) and the split of a latency gap into TTFT, decode-step and acceptance parts (`--accept-split`); the decode request-steps' context distribution of an AIPerf export (`--decode-contexts`). [Details](#e2e_decomposepy) |
| `claim_run.py` | Runs several serving configurations on ONE GPU claim. `run` has amd-tracking `manage_server.py run --config FILE [--client ...] --emit-job` write one job per `--config NAME=FILE` (run dir `OUT/NAME`), records every input in `OUT/plan.json` and queues one `board/gpu-queue add --count N --idle-by --confirm [--hold-busy-free-cap --hold-gate-ranks]` job, `claim_run.py job OUT/plan.json`, which on the claimed GPUs, with core files off, per configuration in order: skips it when `OUT/STOP` exists or fewer than its `--min-seconds` remain before `--deadline-utc`, refuses a `--forbid-env` match in the job environment, waits until the GPUs have had no other user's KFD process for `--quiet-seconds` (amd-tracking `gpu_admission.py quiet`, giving up `--min-seconds` before the deadline, own = the job's group and `GPU_ADMISSION_OWN_PGIDS`, verdict in `OUT/quiet-NAME.json`), runs the emitted job in its own session (killed at the deadline), whose `manage_server.py run` refuses to start unless the TokenSpeed worktree is at `--tokenspeed-commit` without changes (emitted with `--require-tokenspeed-commit` and `--require-clean-tokenspeed`), and stops what it left: the session and, if `manage_server.py status` says it is up or fails, the server (`manage_server.py stop`); SIGTERM, SIGINT or SIGHUP (gpu-queue's process group stopped) stops both the same way, records the configuration as stopped and exits 128+signal. `OUT/STOP` is written on a foreign process during the wait of a `--stop-on-foreign NAME` configuration (guard needed; `quiet --stop-on-foreign` ends the wait at that sighting), a tree manage_server refused (run.json status `tokenspeed-source-refused`), a forbidden variable or an out-of-memory line in the server log; per configuration results in `OUT/claim-run.json`. `--start-method guarded` needs the hold options, puts `board/memgate` first on `PYTHONPATH` and names TokenSpeed's gate table `tokenspeed/memgate-gates.json` in `GPU_HOLD_GATE_TABLE`. After the queue job (or `claim_run.py post OUT/plan.json`), into `OUT/post/`: `--decompose CLIENT` (`e2e_decompose.py --benchmark-json`, with `--prompt-tokens`, `--decode-log-interval`), `--summarize CLIENT` (`range_compare.py summarize --summary-key --summary-metric --summary-where`) and `--post-command CMD` (with `CLAIM_RUN_DIR_<NAME>` set, for comparisons across runs: `range_compare.py compare`, `decide.py`). Every campaign value is a required input; `--dry-run` prints every command, the in-claim steps included, and writes nothing |
| `correctness/` | Greedy-output consistency: `greedy_prompts.py` builds a seeded prompt set from a text corpus, `greedy_client.py` records outputs for it, `compare_outputs.py` compares runs token by token (`--pair` for several, `--cache-free` for prompts without prefix-cache hits, `--key prompt_sha256 --where concurrency=1` to pair amd-tracking `evalscope_degeneracy.py --requests` records of two serving runs by prompt, with each side's acceptance and loop period, `--rows` for every row, `--accept-test` for acceptance distributions, paired tests and looping per prompt with a Wilson interval, `--accept-server-log LABEL=LOG` for the server's per-request acceptance), `probe.py` asks the server for its own top-1 token where two outputs first diverge (`--mode decode-path`, `--mode teacher-forced`, `--summarize`); `eval_agreement.py` asks whether configurations agree on an EvalScope accuracy benchmark (per-repetition scores from a `manage_server.py` run, then a binomial agreement verdict per pair; `compare --counts-from-summary` from the summaries' counts alone, `--admissible-only` without repetitions whose window was not admissible) |
| `step_proxy.py` | The step-kind proxy: a running TokenSpeed server (`manage_server.py run --measure`, every round logged) driven through the step kinds of a `step-proxy-spec/1` file with synthetic requests, no serving warm-up (`drive`: X-Correlation-ID routing to each attention-DP rank, prefix-cache fill of distinct decode contexts, per kind its decode requests held and, for mixed and prefill kinds, a stream of prompts on a cached prefix; `--profile-activities` a server profile such as the per-expert load around the ramps and kinds), the time per step kind from the log's rounds that match the kind (`measure`, over `batch_log.round_rows`), and a fix's estimated full-run throughput change 1 / (1 - sum share x (1 - 1/s)) from two proxy runs or per-kind speedups (`estimate`); `scale` puts a spec on another layout, `plan` prints the run plan (`--prefill-gate --gate-interval N`: a gated kind's hold). A screen, never a serving point. [Details](#step_proxypy) |
| `decide.py` | Whether configuration X beat a reference REF at each point: from per-repetition benchmark tables, the ratio of medians with a percentile bootstrap interval (`../../numerics/range_compare.py`; at least `--min-repetitions` 5 per side, else `incomplete`), `won` / `lost` / `no verdict`, and three flags read from the owners' outputs: the acceptance share of `e2e_decompose.py --accept-split`, disjoint looping intervals of `correctness/compare_outputs.py --accept-test`, and a canonical-table range verdict opposite to the decision; a flagged point takes a re-run's word (`--rerun-*`) |
| `server_args_diff.py` | Which TokenSpeed server options and defaults differ between two `python/tokenspeed/runtime/utils/server_args.py` files (paths, or `--repo DIR REV:PATH REV:PATH` read by `git show`), by `ast`, importing nothing: every `add_argument` call's first `--flag` with its default, action and type as source text, and every `ServerArgs` field default, printed as NEW / GONE / CHANGED lines with the newer file's line numbers (`--json` one object). Defaults set inside the resolve and validate functions are not seen: read their diff. Not `tools/py_ast_equal.py` (whether two Python files are the same but for comments), `serving/emit_record_diff.py` (an emitted job's argv against a reference) or `serving/capture-equivalence.sh` (a toolkit tree's records): those compare a recipe's or a file's whole text, this one TokenSpeed's option table. Tests: `test_server_args_diff.py` |
| `dep8-hour-analyze.sh` | The analysis of one DEP8 AgentX hour of a TokenSpeed server, partial, crashed or completed, over explicit UTC windows (`DEP8_LOAD`, `DEP8_WARM`, `DEP8_PROF`, `DEP8_HANG` or `DEP8_DRAIN`, `DEP8_MEAS`, `DEP8_CRASH`; `DEP8_WINDOWS=point` derives a completed hour's windows and their seconds from its kept point's records) against a TokenSpeed reference point (`DEP8_REF`) and a vLLM point (`DEP8_VLLM`): `[--dry-run] TK POINT OUT`, sections (`DEP8_SECTIONS`) 1 memory (`batch_log.py memory`, `memory-dump`), 2 device (`profiling/gpu_activity.py`, `DEP8_ACTIVITY_ARGS`), 3 admission (`serving/gpu_admission.py rejudge`), 4 serving (`serving/agentx_probe.py` cut, pair, settle; `manage_server.py infx-acceptance`), 5 step structure (`batch_log.py gate`, `e2e_decompose.py --step-kinds`, line gaps, decompositions, pressure, the gap table; `DEP8_STEP_WINDOWS`, `DEP8_PREFILL_ROUNDS=lines`, `DEP8_ACCEPTANCE`); every number is a toolkit tool's, one file a command under OUT; usage and defaults in its header. Tests: `test_dep8_hour_analyze.py` |
| `post.sh` | One `manage_server.py run`'s admission verdicts (each admission window's `serving/gpu_admission.py` verdict) and its device-memory and KFD-eviction timeline (`profiling/gpu_activity.py` over those windows and the whole job, `--vram-timeline 5 --eviction-timeline 60`, each `HOST_MEM` file as `--host-mem`, `POST_ACTIVITY_ARGS`): `TOOLKIT JOB_RUN_DIR OUT_JSON [HOST_MEM ...]`, then per window the VRAM peak, minimum free and KFD evicted seconds per GPU (`POST_VRAM_FULL_GIB`, `POST_DEVICE_GIB`: MI355X's by default). Tests: `test_post.py` |
| `hours-analyze.sh` | One configuration's kept DEP8 AgentX hours beside a reference hour and vLLM's: `[--dry-run] TK IX TABLE REF VLLM OUT POINT[=RESULT_DIR]...`, per hour `dep8-hour-analyze.sh` (`DEP8_WINDOWS=point`, sections `HA_SECTIONS`, default 2,3,4,5), `batch_log.py prefix-share` and `step-makeup`, `post.sh` (`HA_ACTIVITY_ARGS`, default `--own-kfd all`) and `serving/agentx_probe.py requests`; all hours `serving/reference_table.py --position` and `numerics/range_compare.py` medians [min, max] against REF (pooled with `HA_REF_EXTRA`, labelled `HA_REF_LABEL`) and VLLM, each later hour against the first, and `serving/emit_record_diff.py` of their emit records. Tests: `test_hours_analyze.py` |

### `batch_log.py`

`batch_log.py rebalance LOG --slot-bytes B --layers-per-chunk N` uses the server's chunk width N (default 8). Each model's moved bytes equal its recorded commit slots times its own slot size for that update. The totals still select target, or the first model if target is absent. Pass a positive byte count B to the CLI and to `rebalance_table(..., slot_bytes=B)`, even for logs with costs. For example, Gluon Petit on DeepSeek V4.1 Flash uses `--slot-bytes 20889600`. The JSON `slot_bytes` setting applies only to updates with no updater chunk cost lines. `rebalance_totals` needs this input only for commits without a `moved_bytes` field. An explicit `null` stays unknown. With cost lines, a missing model size, duplicate rank in a chunk, wrong update, conflicting or nonpositive sizes, or inconsistent sent or written bytes leave the affected estimate unknown (`null` in JSON, `-` in Markdown).

Layer lines omit the model. With different sizes the reader combines model records only when the layer range and counts reconcile. Received and sent count the two ends of peer transfers. Same-GPU copies and free riders add local writes. The updater's `logged` section counts only recorded ranks, including writes absent from the layer lines when there was no peer transfer. Check rank and commit copy counts for completeness. Host and device times stay separate from byte counts. Run `python3 -m pytest -q -p no:cacheprovider test_batch_log.py -k rebalance` here.

`batch_log.py joint-work --tokenspeed POINT --vllm POINT --ranks N --verify-rows N --hold-ms MS` compares sending and full profiles on work shared by every input. Repeat each engine option for additional points. Strict by default. With `--common-prefix` (`joint_point(..., common_prefix=True)`), only one unpaired final vLLM index after sending can be omitted. The index summary lists every excluded timer and preserves the original phase boundaries. Log every dispatch at overlap depth one and every synchronized timer, including dummy rounds. `--peer-tol-ms` defaults to 20. `--audit-budget TOKENS` adds a per-rank budget and graph padding check using both engines' logged graph sizes. Durations include waits. Keep them separate from kernel costs.

`batch_log.py request-work POINT --sent-end-ns NS --ranks N --verify-rows N [--grace-s 30] [--replay-window W] [--forced A]` joins a drained AgentX profile to TokenSpeed's terminal events, including requests absent from the export. Supply the verification width from the run configuration (draft proposals plus one target position, so 6 for DSpark with five proposals). Give the profiling sent_end_ns in aiperf.log and log every dispatch and full precision finish average. Requires one token at prompt completion. W is the replayed tail on a prefix hit (default 0). A models independent floor/ceiling draws on requests reaching their cap. The bound before sending stopped allows one verify per request per later round. Partial rounds need a separate completeness check against dispatch counters. `--engine vllm` checks synchronized timer streams by index and dropped streams against exported IDs, without a per-request token join by default. Counter totals use the engine_logs endpoint selection or `--endpoint`.

For the optional TokenSpeed observer, set `TOKENSPEED_REQUEST_EVENTS_DIR` to a fresh private directory shared by all ranks before launch. Use the same Python and compiled engine revision, attention DP with one rank per replica on a single host, overlap depth one and `--decode-log-interval 1`. After shutdown run the following with a new output directory and writable `TMPDIR`. The client database comes from `serving/request_times.py --credit-events`. Omit `--credit-db` when only exports are available and omit `--batches-out` to skip row detail.

```bash
python3 batch_log.py request-work "$POINT" --engine tokenspeed --ranks 8 --verify-rows 6 --grace-s 30 \
  --forced 3.51 --replay-window 128 --events-dir "$TOKENSPEED_REQUEST_EVENTS_DIR" --credit-db "$OUT/attempts.db" \
  --requests-out "$OUT/requests.jsonl" --batches-out "$OUT/batches.jsonl"
```

Use one closed v1 control and forward file per rank. The reader validates sequence, loss, launch identity, agreement vectors, local shapes and results. It indexes the files on disk and retains live requests and outstanding results in memory. Request rows are keyed by rank and admission ID. The client bridge accepts an exact ID or a UUID with a single gateway UUID suffix. Reused or ambiguous keys remain unmatched. The export's phase index and session number identify the client attempt as `(phase_index, credit)`. The optional database also supplies attempts without an export. Keep error, cancellation, unmatched, incomplete and unresolved counts alongside the matched work. Delivery counts the handoff to the frontend. Only the client can establish receipt.

With a native credit database, the export retains its wire phase (warmup null, profile 0) and the attempt uses execution order (0, 1). The result ID identifies the export. Its originating HTTP request identifies the admission. For TokenSpeed the observer sees post-stop output lengths, including on verified rows (`returned_N`, sum `returned_verified`). The pre-stop draws are unavailable. With `--forced`, the reader counts returns below the floor on the finishing verification (`short_terminal`) separately from other short returns (`short_interior`) and returns above the ceiling (`long_return`). Clipping here measures a further loss between returned length and commit. `decode_context` sums dispatch contexts across verified and discarded rows, and `decode_rows_WINDOW` counts dispatches.

The batch file includes indexed launches, dispatch rows, raw results and commits, with separate agreement, finish, send, abort and expert records. The active batch clock is [index, global kind, start ns, end ns, dispatch window]. During the profile, each rank's active events must match the shapes in `server.stderr.log` in order. Check `max_stamp_delta_ns` for clock discrepancies. The clock uses the earliest logged active rank at each index, and control dispatches outside the profile. Row i spans the starts of i+1 to i+2. Missing neighbors at shutdown, a startup transition or the profile end leave untimed work. Exposures split this interval across warmup, sending, grace and cancellation wait, with separate local host apply overlap. A graph bucket counts replay capacity. Host submission, agreement, copy waits and overlapping expert updates cannot isolate device compute.

The per-request model compares contiguous terminal and nearest-first intervals to the indices whose cumulative verification count actually advanced. Both predictions use that count. Check the trailing discard, prompt adjacency, replay and cache deltas, returned lengths, session rank changes and interval errors before interpreting the aggregate. The tail uses a common subset of scored, completely delivered multi-token requests with timed verifies, matching output counts, a predicted interval and client latency. Its three inclusive 89th–91st percentile bands use client latency, observed verified elapsed time and first-token prediction independently. All times per token use output length minus one. This diagnostic conditions on completed requests and provides no independent score.

For the optional vLLM step observer, use `RECIPE_STEP_RECORD=on` and export `STEP_RECORD_EVENTS_DIR` to a fresh absolute directory in the engine environment before launch. Capture warmup through shutdown. After the processes close their files, run the following with the kept point and its separate event directory. Set `TMPDIR` to writable scratch for the SQLite indexes. The request and optional batch outputs must be new files. Omit `--batches-out` to skip the large row-level output.

```bash
python3 batch_log.py request-work "$POINT" --engine vllm --ranks 8 --verify-rows 6 --grace-s 30 \
  --events-dir "$STEP_RECORD_EVENTS_DIR" --requests-out "$OUT/requests.jsonl" --batches-out "$OUT/batches.jsonl"
```

This mode reads the point's `server.stdout.log`, `aiperf/profile_export.jsonl`, `aiperf/server_metrics_export.json` and, unless given `--sent-end-ns`, the profiling sending cutoff in `aiperf/aiperf.log`. It prints join coverage, work and exposure in place of the usual counter summary. Warmup and profile bounds come from the server metrics export. The profile splits at the cutoff and again after the grace period. An indexed round belongs to the phase of its first start. Each scheduled generation row carries the mean rank duration in `row_ms` and each prompt chunk in `chunk_ms`, by global D (decode), M (mixed) or P (prompt). An idle round is I. Separately, the request's own device spans in ns are intersected with each phase and with the client lifetime (`client_ns`, and `after_first_ns` within that lifetime). These anchored intervals can include waits. No duration is assigned to a missing peer observation.

Request rows use rank and add sequence as the key. AIPerf joins once by exact external or internal ID, or the UUID in a complete `chatcmpl-UUID[-suffix]` ID. Check `bridges` and `unmatched_exports` before interpreting coverage. Unmatched adds can include requests absent from the export or an unrecognized ID format. Terminal notices have no generation key and are counted separately. Batch rows preserve the schedule and result keyed by add sequence, plus the timer index, execute and sample RPCs, graph descriptor and device interval. In a local executor the timer's wire key is the schedule sequence for real work. Missing sampled or emitted counts accrue as missing fields. Clipping counts sampled tokens removed by the stop check. Cache counts describe first admission, while scheduled prompt work includes replay and repeat prefills. Emission does not establish receipt.

Use only streams from one TP1/PP1 start on one host with synchronized timer origins, including dummy rounds. At initialization, vLLM may run several execute/sample pairs directly inside a compile RPC before this rank's first core send. The reader checks that the enclosing RPC precedes that send, that execution and sampling share it, and that both records precede the send on the host monotonic clock. Local initialization has no schedule key and precedes intake and scheduling. Per rank, `startup_timers` counts these null-index finishes and must explain the entire `missing_timers` close count. `startup_empty` counts their empty cleanup calls. Neither consumes an index. The raw event counts include initialization. Client warmup, readiness requests and peer dummies still join from index zero. Empty service schedules require a dispatch and result but no timer.

The reader refuses missing closes, drops, duplicate routes, mismatched indices, ambiguous or incomplete batch links, and conflicts with stdout. An explicitly pending device tail retains the work as untimed. Inspect `ranks`, `incomplete_indices`, `missing_output_rpc`, `missing_graph`, `missing_get` and the per-group missing counts even after a successful read. Tests are in `test_vllm_steps.py`.

For a multiprocessing capture whose core logs were left open at shutdown, add `--qualified-prefix` to the vLLM observer command. This accepts a missing core close only after a post-profile empty FINISHED_ABORTED finish. It requires closed workers, no unresolved requests, missing replies, ambiguous routes, unmatched exports or unkeyed terminals, and agreement with the logged profile clocks. Check `uncertified_cores`, each final sequence and timestamp, and `pending_work`. The suffix remains unknown. Host intervals grouped by event log time overlap each other and device work. They include waiting. Coverage groups use first device start. Per request, `chunks` lists [index, context, tokens, raw, after stop, emitted, result wall ns]. Half-open decode `spans` index parallel `draws`, `kept` and `handed` counts in order, preserving nulls. The first and last result clocks are core log times with positive output. They do not measure frontend receipt.

To follow native HTTP attempts through either observer, generate the keyed JSONL as above (TokenSpeed with `--forced`, vLLM with `--qualified-prefix`). Then run a separate join. Use a single launch with every credit sent over HTTP, no in-window probes and unique service IDs. For TokenSpeed only, add `--prior-requests OLD_JSONL` to check the previous observer's keyed work and clocks before the field rename.

```bash
python3 batch_log.py request-work "$POINT" --engine "$ENGINE" --ranks 8 --verify-rows 6 --grace-s 30 \
  --credit-db "$DB" --link-requests "$OUT/requests.jsonl" --requests-out "$OUT/links.jsonl"
```

Each link carries rank `dp`, server `key` (add sequence or admission), full `rid`, `reason`, overlapping `labels`, `work`, service wall stamps in ns, the HTTP `attempt`, optional exported `client` and client `observation`. Join the latter back to the native database by execution phase and credit. Scope the raw phase and credit pair to one launch. `clocks` and `gates` are monotonic or perf ns on one host. The last named observation before issue is kept per gate and fires carry the original arm sequence. The send anchor maps client times to wall ns. `service_to_first` starts at the first positive core output (vLLM) or frontend send (TokenSpeed). Samples are [count, minimum, median, P90, maximum, sum] in ns except for ITL in ms. The band spans inclusive client P89–P91. Gate intervals overlap and apply only to observed issued turns. Neither service endpoint proves receipt. Missing usage or exported output stays null on its source record and contributes nothing to totals. See `known_usage` and `known_output` for denominators.

`frontier` counts unnumbered events in execution order, including work without any issue. Its deferred balance subtracts releases and abandonments. `timer_late` compares fire and due times on the event loop, omitting handles without a due time. `timer_positive` selects strictly late fires. `fire_to_submit_without_join` excludes turns waiting at a branch join. Compare `cancel_to_finish` and `finish_to_receive` to check the order of worker cancellation, service finish and manager receipt.

Group totals include decode rows scheduled (`rows`), with verification evidence (`verified`), and with core output or an incremented verify counter (`advancing`). vLLM includes late sampled rows without handoff in `verified`. TokenSpeed excludes discarded rows. `content` counts parsed messages. `outside` is unlinked work outside the client windows. Missing in-window attempts, ambiguous origins, changed exports and unfinished work fail the join.

### Admission and device sidecars

Use `request-work --device-db` after shutdown for one complete AgentX launch on one host, TP1/PP1, eight attention-DP ranks, five proposals plus target, every dispatch logged and no adaptive verification. See [vLLM recording](../../serving/recipes/vllm-step-record/README.md) and TokenSpeed's `docs/design/tracing.md`. Capture client credit events independently, with warmup and shutdown. Set the vLLM recipe flag and both `STEP_RECORD_EVENTS_DIR` and `STEP_RECORD_DEVICE`, or set `TOKENSPEED_REQUEST_EVENTS_DIR`, `TOKENSPEED_DEVICE_EVENTS` and `TOKENSPEED_CAPACITY_EVENTS=1` before import. Check the build and job environment separately. The recorder's full SHA is a declaration, never proof of the loaded code.

For a pair, set `TK` to this reader checkout, `V_POINT` and `T_POINT` to kept points, `V_EVENTS` and `T_EVENTS` to their primary directories (each containing `device/`), `V_CREDITS` and `T_CREDITS` to the corresponding client credit-event directories and `V_REV` and `T_REV` to the full **served** toolkit and TokenSpeed commits respectively. Use Python 3.12 with SQLite 3.38 or newer. Allow scratch disk for the largest rank's queued records and the primary indexes. The reader streams one file at a time with SQLite staging, live request state and up to eight pending marker sets per worker. Keep the original files unchanged for random access.

```bash
set -euo pipefail
OUT=$(mktemp -d)
export TMPDIR="$OUT"
read_device() {
    local name=$1 engine=$2 point=$3 events=$4 credits=$5 revision=$6 replay=$7
    python3 "$TK/serving/request_times.py" --credit-native --credit-events "$credits" --credit-db "$OUT/$name.credits" "$point"
    python3 "$TK/tokenspeed/serving/batch_log.py" request-work "$point" --engine "$engine" --ranks 8 --verify-rows 6 \
        --grace-s 30 --forced 3.51 --replay-window "$replay" --events-dir "$events" --served-revision "$revision" \
        --device-local-tokens 29822 29824 32768 \
        --credit-db "$OUT/$name.credits" --requests-out "$OUT/$name.jsonl" --device-db "$OUT/$name.sqlite"
}
read_device V vllm "$V_POINT" "$V_EVENTS" "$V_CREDITS" "$V_REV" 0
read_device T tokenspeed "$T_POINT" "$T_EVENTS" "$T_CREDITS" "$T_REV" 128
```

The primary checks still apply. Neither `--qualified-prefix` nor `--link-requests` is used in this mode. A missing peer, wrong role, PID, phase, generation or revision, gap, torn line, unexplained drop, failed marker or RPC, unresolved service key, missing result, wrong order, open server file or inconsistent close refuses the join. Use a fresh output pair. To retain an explicitly unread contiguous vLLM primary timer tail, a marker still pending at the final poll or a native client shutdown prefix verified by the credit reader, add `--qualified-device-tail` to the second command. This allows exactly the drops counted by pending marker errors. It cannot waive an absent footer on a server. Read `device.scope`, `qualified`, `client_prefixes`, `streams`, `counts`, `rows` and `coverage` alongside `primary`. Each coverage row is [host window, execution phase, launches, live rows, prompt chunks, pending marker sets, unread primary timers]. Unknown suffixes, pre-stop widths and upper bounds stay unknown. A marker completion cannot replace the primary timer.

For both engines’ device and link joins, the native credit end bounds request warmup. AIPerf 1.0.14 (schema 1.1) can extend metrics through its final warmup scrape. The reader requires a single logged final collection for this difference, rejects reversed or overlapping boundaries and reports both `native_warmup_end_ns` and `metrics_warmup_end_ns`.

For closed vLLM streams only, after a strict refusal, add `--qualified-device-segments` to isolate a bounded sequence hole. This is independent of tail qualification. It requires the exact cumulative loss increment and one primary-backed assignment per missing event. Supported core gaps lose admission edges or plans. A partial queue retains the surviving arrival, enqueue, dequeue, handler and add records in that order with null omissions. Worker gaps must run from an execute response to a later paired submit, with two outstanding marker sets at the break, uninterrupted paired service in the primaries and symmetric missing indices. Other patterns fail. Inspect `gap(dp,role,left_seq,right_seq,lo,hi)` (adjacent sequences and monotonic bounds), `missing(dp,role,left_seq,event,k)` (required edge, no timing or order within a hole) and `unsupported(dp,i,dispatch,submit,timer)` (primary wall timer pair and nullable observed submit). Missing RPC fields stay null. Only the primary request accounting covers all work. Missing results have no launch or member rows. A first prompt can have a known index with an unknown runner position. Groups missing a plan or straddling the break cannot qualify as complete. Use only interior neighborhoods and never charge gaps across a boundary.

* The new request JSONL retains primary requests with `attempt`, `client`, `observation`, `native_group`, `queue` and `first_prompt`. Join SQLite `admission(dp,k)` to the vLLM add sequence (`key`) or TokenSpeed admission (`id`). Native identity is phase ordinal plus credit. Export phases warmup/null and profiling/0 correspond to ordinals 0 and 1. An unexported cancellation still has work. An unmatched out-of-window probe has no invented credit. Keep `pending_abort`, aborts without an ID, handoff and receipt separate.
* `first_prompt` is [index, zero-based actual row, intervening local schedules or dispatches, upper bound in ns]. All four are null for a never-selected request. vLLM uses primary add to the first containing schedule record. Enqueue and dequeue bounds can overlap. TokenSpeed uses registration to agreement entry, including host work before selection. Forward admit and release tuples are [prior index, sidecar sequence, position, monotonic ns, phase]. A forward task can race registration. No gateway decision time is inferred.
* `launch` uses (dp, dispatch) and the true nullable index `i`. Multiple compile calls per RPC and empty cleanup retain separate dispatches. `rpc` keeps each worker call, its core send where present and reply edges. `host` is JSON with host anchors and primary links. `members` expands the stored rows in runner order, with the original schedule position. Join on (dp, i) and then (dp, k). For vLLM, retained is the emitted count, null for missing handoff. For TokenSpeed it is the commit increment, including matching terminal finishes. Compare device cuts only on live verifies. Keep `discarded` and prompt outputs separate. No sum of a discarded draw and its stop loss is meaningful.
* `groups` uses all eight indices. `dispatch_wall_ns` is the earliest control dispatch on TokenSpeed or earliest worker submission entry on vLLM. `first_ns` and `last_ns` bracket host submission in monotonic ns. Mixed windows become `crossing`. `complete` requires consistent host window and both timing sources where applicable. `neighbors.interior` additionally requires both adjacent complete groups in that window. Shapes count groups, including incomplete ones. The required `--device-local-tokens` list selects independent `local_N` tallies of exact rank inputs. It does not change the recorder’s shape labels. Decode 96 and 120 require full replay with 576 and 720 positions on all peers. Mixed full means a prompt and generation group containing a 32768-input rank. These filters alone cannot establish equal operation inputs.
* Use `source(dp,role,seq)` byte offsets for the original submit, result, plan and graph descriptions. `graph` keys are process-local. With this directory on `PYTHONPATH`, `_request_device.ranges(db, events, start, stop)` takes a SQLite connection and the primary directory as a Path and streams (index, rank, dispatch, result) in the half-open index range. Inspect `error` before using `ranges`. Offsets are relative to the first marker on that stream in that launch. Templates describe capture. Elapsed time includes waits, spin and gaps. Never add nested stages or infer GPU busy time from these ranges.

For example, select matched surroundings before reading any operation details.

```sql
select i, previous, following, kind, shape from neighbors
where interior and window='sending' and shape in ('decode_96','decode_120','mixed_full') order by i;
select dp, i, tokens, padded, lo_ns, hi_ns, timer_pending from launch
where tokens in (29822,29824,32768) order by i,dp;
```

`lo_ns` is the latest start of an end-marker submission or a later negative poll. `hi_ns` is the successful poll, for the whole set. The first vLLM timer origin has a separate host bracket in `primary.ranks`. Its midpoint wall estimates carry that uncertainty plus unmeasured drift. Each anchor brackets a Unix sample with two monotonic reads. `offset_bounds_ns` gives the maximum lower and minimum upper offset. Reversed endpoints indicate disagreement, tolerated up to the native reader's 1 ms sanity limit. Preserve those bounds and the observed bracket widths when comparing clocks. Host phase labels do not determine on-device phase membership.

After the primary timer checks, pass open stdout and stderr text streams to `batch_log.vllm_iteration_coverage(stdout, stderr)` for a per-rank comparison of the Rust frontend iterations with worker steps. It compares exact indices, work, dummy status and duration within both decimal roundings. Missing and repeated records are reported separately from mismatches.

### Synthetic membership

Add `--membership` to `request-work` for synthetic length between 3 and 4, width 6, 30 s grace, one profile, every round logged, one rank per session and no preemptions. Run separately from the observer join. Requires NumPy and, for ambiguous TokenSpeed ranks, SciPy with milp. Use `--replay-window` for the prompt tokens recomputed on a hit. TokenSpeed assumes one uncredited trailing dispatch per request, contiguous verifies and depth one. The rank solution uses rounded context drops, prompt totals and rank completion counters. Its ambiguity covers only those constraints. vLLM needs indexed steps and UTC router lines with correlation IDs, in session order with missing turns last. Counts from the client stream are tested against capacities, then shortened under alternative allocations leaving room for aggregate unscored work. The lower and upper duration tests are individual bounds, not joint schedules. All tests use the successful cohort and observed first tokens. The previous replay uses its original client window. See `test_batch_log.py -k membership`.

For vLLM, add `--observed-requests FILE` to the separate `--membership` command, using the uncompressed request output of `--qualified-prefix` for this same point. Use with one prompt token emitted, contiguous decode after the final prompt chunk and unexported profile requests identified by frontend dropped-stream IDs. The reader verifies rank, client lifetime, output and full indexed prompt and decode occupancy. It counts decode rows with a core output separately from all scheduled rows. Only uncredited aborted tails explicitly marked untimed with no final device interval may extend beyond stdout. These remain in rank work as `pending` and have no duration. It tests the nearest first-content clock against actual openings, then **conditions** the trim and short/long allocation tests on observed openings, even if that clock is infeasible. The original command still refuses overfilled prompt chunks. `wrong` counts IDs with the wrong interval. `missing` and `extra` count request-index pairs. The observed band is the inclusive 89th through 91st percentiles. See `test_batch_log.py -k membership`.

`batch_log.py pool-audit LOG --steps JSON --aiperf PROFILE_EXPORT --window START,END --forced K --counter A [--peer-tol-ms 20]` writes a JSON check of a step book. Give the scheduled profile before drain, configured synthetic length and measured counter length. Use the same log and export as `itl-budget --timeline --carried-view` (TokenSpeed, scheduled window) or `vllm-steps --dp-steps --window-from-aiperf --acceptance` (vLLM, client span). Both kinds need a busiest-rank fit. It compares both windows at fixed rates, separates the fit cut from covariance with rows, and replays consecutive passes from the boundary nearest first token, for ceil((output − 1) / K) passes or the received chunk count after first. The replay assumes one stream chunk per step and skips incomplete spans. It does not read decode duration to choose the number of passes.

`pool-audit --validate-replay` adds a `validation` object to each replay on either engine. It pairs each covered request with its measured inter-token latency (ITL), which must be finite and positive. It reports quantiles in ms, the sum and p99 of absolute errors in ms, and the number of rounds and excess rows where assignments exceed the scheduled decode rows. Capacity is checked across ranks in aggregate. `first_miss` lists decode tokens, required and available passes, first-token time in epoch seconds and measured ITL in ms. `p90_bounds` includes skipped requests at zero and arbitrarily large ITL, with `null` for an unbounded upper end. With `--band`, forced replay also reports overlap with the independently selected measured band and `parts_on_actual` for its requests (decode steps and ms, then prompt steps and ms, all per token).

Use the Python function `dispatch_exposure(window, ranks, episodes, moves, rounds=rounds)` with the full list from `dp_rounds`, including neighbors across the window boundaries. It labels the gap between dispatches by the preceding plan and excludes gaps with incomplete neighbors. Pass `steps=steps` instead for synchronized vLLM timers matched by index. The window, eviction episodes and expert moves are half-open intervals in epoch seconds. `expert_windows(lines, window)` reads target host applies. For vLLM pass the log year and signed UTC offset in seconds to include timestamp uncertainty. The result counts overlaps for all intervals, flags stalls of at least 1 s and decode-only spans of at least 0.1 s, and compares flagged spans with the same intervals shifted by ±5 s where both controls fit. Overlap alone cannot establish cause.

For synchronized vLLM records, generate the summary with `vllm-steps --dp-steps --index-ranks N` under the conditions below. When `dp_steps.index_audit` is present, `pool-audit` uses the summary's engine count to group the raw log by timer index, checks the audit against the summary and includes it in the output. Other vLLM summaries retain nearest-start grouping.

With `pool-audit --band LO HI` on both engines, `books --pool-audits TS_JSON REF_JSON --out-json FILE` adds `replay_prices`. Its pooled and tail weights are steps per token over the replay and the mean of request weights inside the replayed quantile band. Exposure compares the lengths those requests encounter with the server row means. The offset takes the band mean to replay p90. Time prices are tested minus reference, score prices reference minus tested. They add to the difference of replay predictions, conditional on each workload and TTFT. The separate closed total uses the steering fit.

Parses `Prefill`/`Mix`/`Decode batch.` lines and `Finish!` lines: `Finish! RequestStats(...)`, or, in
builds that log only the request's mean accepted tokens per verify step (TokenSpeed
`1be88db0a7b020d1cc45241eb02935c03d692335`), `Finish! Accept_num_tokens_avg: X`, read as a Finish
event with stats `{"acc_len": X}` and no prompt/output token counts. `batch_log.py LOG` prints the count
of each kind. `acceptance_by_rid` is the one reader of per-request acceptance (the `acc_len` of either
Finish form, by request id), for `e2e_decompose.py --accept-server-log` and
`correctness/compare_outputs.py --accept-server-log`.

What the batch-line fields count (TokenSpeed `ts-control/src/batch_log.rs`): `#new-seq` is the round's
extend rows, so a prompt chunked over k rounds counts k times and a request prefilled only in Mix rounds
(beside decode rows) not at all; the lines carry no request id to count requests exactly.

- `atom-steps LOG... (--window START,END | --window-from-aiperf PROFILE_EXPORT) [--log-date YYYY-MM-DD]
  [--log-utc-offset +HH:MM] [--server-metrics EXPORT] [--json]` (`engine_logs.atom_steps`, `ATOM_STEPS_RULE`): ATOM's
  engine-status lines per DP engine (`Engine RRR: [step S: ]Avg prompt throughput: ...`, one every 10 s as InferenceX
  serves, every N forwards with the toolkit recipe's `RECIPE_THROUGHPUT_LOG_STEPS=N`): forwards and mean loop time
  from the step counts (bounds at whole-second stamps), and at N=1 every forward's kind (prompt-carrying, decode-only,
  empty) with, at millisecond stamps (`RECIPE_LOG_MORE=on`, `ATOM_LOG_MORE=1`), its loop time and estimated prompt
  and committed tokens (the line's rates x the gap to the previous line); running, waiting, KV use and prefix hit.
  Default stamps carry no date: `--log-date`, else the window start's local date, with a roll-over at midnight.
  `--server-metrics` adds `step-makeup --engine atom`. `step-makeup --engine atom --server-metrics EXPORT`
  (`engine_logs.atom_step_makeup`, `ATOM_STEP_MAKEUP_RULE`): per DP rank from the `atom:` histograms, forwards carrying
  prompt tokens (`atom:prefill_batch_tokens`) and decode rows (`atom:decode_batch_size`), prompt tokens a prompt
  forward, rows and context a decode forward, and with `ATOM_ENABLE_METRICS_DEVICE_TIMER=1` (`RECIPE_DEVICE_TIMER=on`)
  every real forward and its device time (`atom:gpu_forward_seconds`), so decode-only, mixed and prompt-only forwards
  exactly (bounds without); speculative steps against rows and the acceptance. Not in ATOM's records: device time by
  forward kind (pooled in one histogram) and dummy forwards (the lines count them, the histograms do not). With a KV
  offload store (the rule's ATOM_OFFLOAD_RULE part, in `global`): the store's loads, saves, tokens and load failures
  (`atom:lmcache_*` counters), loads and saves in flight and requests parked on a KV load (gauges), and the
  prefix-cache hit split into HBM and store (`atom:prefix_cache_offload_tokens` of `atom:prefix_cache_cached_tokens`).
  Tests
  `test_engine_logs.py` `test_atom_*` on `fixtures/engine-logs/atom-dp2-status-*.log` and
  `aiperf-server-metrics-atom-dp2.json`, written from ATOM 55f811b4's formats (README there).

- `vllm-steps LOG... (--window START,END | --window-from-aiperf PROFILE_EXPORT) [--release-window 1.0] [--json]`
  (`vllm_steps`, `VLLM_STEPS_RULE`, `VLLM_RELEASE_RULE`, `VLLM_ALIGN_RULE`): vLLM's per-step records, the
  `vllm-step` / `vllm-step-anchor` / `vllm-delayer` lines that `serving/recipes/vllm-step-record/sitecustomize.py`
  prints in a vLLM served with the toolkit recipe's `RECIPE_STEP_RECORD=on`, per DP engine over the window: steps
  by kind (prompt, vLLM's Mix; decode-only; dummy) with count, rate, seconds and length (mean, p50, p90, p99 of
  vLLM's GPU-timed elapsed ms), the decode-only time share and time not in a step (as `gate` prints them for
  TokenSpeed), prompt tokens and requests a prompt step, decode rows and tokens a step, prompt-step spacing in
  steps and seconds, gaps between steps, missing timer indices, each prompt step's release (inferred from the
  latest delayer FIRE line before it, with the lag) and the engines' start and end spread. `--dp-steps
  [--fit-max-ms 1000] [--small-tokens 64] [--short-ms 20] [--acceptance A]` (`vllm_dp_steps`, `VLLM_DP_STEPS_RULE`) adds the DP steps, the engines'
  steps matched as the alignment matches them: per kind (prompt when any engine has prompt tokens, decode-only,
  idle) the mean and max engine length, wall span, gap after, summed and largest prompt tokens and decode rows, the
  engine each DP step waits for (last to start, last to end, longest); the prompt-step fits on summed, largest and
  each engine's own prompt tokens and the decode-only fits on summed, largest and own rows, with residuals; and per
  engine the records without a decode row and the records of at most 64 tokens (vLLM's `iteration_tokens_total`
  bucket counts accepted tokens, so its <= 64 records are decode-only steps of up to about 18 rows: compare
  `--small-tokens 108`), by kind; and per engine the steps as a decoding request sees them, weighted by decode rows
  (row-weighted mean ms per kind, the prompt steps' share of rows, the row-weighted step rate, which is vLLM's
  request-steps a second of a request's decode, and the share of rows in steps shorter than `--short-ms`), pooled
  over the engines too; `--acceptance A` predicts the decode ms per output token from them, sum(rows x ms) / (A x
  sum(rows)), split into the prompt steps' and the decode-only steps' parts (`itl-budget --timeline`'s
  reconciliation for TokenSpeed). That pooled weighting books each engine's step by the engine's own kind, so the
  rows of an engine without prompt tokens in a prompt DP step (they wait the prompt step out: a long client gap)
  count as decode-only; `row_weighted_dp_steps` weighs the DP steps by their own kind, length and summed rows instead,
  as TokenSpeed's rounds are booked (`VLLM_DP_ROW_WEIGHTED_RULE`; with `--acceptance` its own per-token parts), and
  each kind gains its decode-row-weighted work (`sum_prompt_tokens_row_weighted`, `sum_decode_rows_row_weighted`).
  In Python, use `batch_log.vllm_dp_steps(steps, start, end, index_ranks=N)` only when all N workers began counting
  together and timed every round, including dummies. Pass the steps from `parse_vllm_steps`. For starts in
  `[start, end)`, ranks 0 through N−1 must each have the same nonempty sequence of consecutive timer indices in
  start order. A missing rank, duplicate, gap or partial round at either boundary raises `ValueError`.
  Each index forms one round. The result adds `index_audit` with the index range, start and end spreads in ms,
  and the count and first example of matches that differ from the default nearest-start grouping. Each round
  kind gains `work_by_rank` and total `work` (prompt and generation requests and tokens), plus `no_decode`, the
  number of rounds without decode rows. Omitting `index_ranks` keeps nearest-start matching.
  `--phase-marks NAME=PATH [--phase-bin-s 0.025]` (repeatable; `vllm_phase_marks`, `VLLM_PHASE_MARKS_RULE`) adds the
  decode-only steps by their start's phase after a periodic activity's marks (a `gpu_admission.py` samples.jsonl(.gz),
  whose reads carry their own length; a lease status log's `=== <UTC>` lines; or epoch seconds): per phase bin the
  steps' mean ms and rows, the bins' spread against one bin's standard error, and the steps starting inside a read
  against the rest (that split follows the read lengths, which grow with load: read the bins).
  Test `test_vllm_steps.py` on `fixtures/vllm-steps/server.stdout.log`, built from the hook's own
  format strings.
- `step-makeup LOG (--window START,END | --window-from-aiperf PROFILE_EXPORT) [--verify-rows 6] [--threshold T]`
  (`step_makeup`, `STEP_MAKEUP_RULE`,
  `STEP_CAP_RULE`): per rank and over all ranks, the prefill-carrying steps (Prefill and Mix lines; a second per
  rank), their prompt tokens (`#new-token` less the verify rows of each decode row: mean, p10, median, p90, max),
  their requests with prompt tokens (`#new-seq`, every extend row: a running request's next chunk and a new admission
  alike, `ForwardBatch::NumExtends()`; distribution and histogram), on a capped log (`, #capped-req: K` at the
  line's end, written with `--long-prefill-token-threshold`) the capped steps and requests, and with `--threshold T`
  how many steps a per-request cap at T would have capped: exact where the line decides it (eligible, i.e.
  `#running-req + #queue-req > 1`, and `#new-seq x T` below the prompt tokens; or prompt tokens at most T), bounds
  otherwise. With `--memory-log`'s `MemoryStep` records in the window it checks per rank that their
  `extend_tokens` and extend rows equal the lines' (`memory_check`). `--engine vllm --server-metrics EXPORT
  [--prefill-step-min-tokens M]` reads vLLM's histograms instead (`engine_logs.vllm_step_makeup`,
  `VLLM_STEP_MAKEUP_RULE`): `iteration_tokens_total` records the prefill-completing requests' whole computed prompt
  plus the generated tokens a step (its sum is `local_compute` plus `generation_tokens`), so records above M are a
  lower bound of the prefill-carrying steps and the prompt tokens per such record an upper bound of the mean;
  requests with prompt tokens a step and capped steps are not in vLLM's records. Its per-second rates divide by the
  export's phase span unless `--window` gives the seconds or `--window-from-aiperf PROFILE_EXPORT` the AIPerf
  profiling window (`aiperf_window`, first request start to last request end, the window `e2e_decompose.py
  --window-from-aiperf` divides by; the phase span also holds AIPerf's cancel wait: 3,640.0 s against 3,629.85 s on
  r9-c-vllm-c1024); the JSON then names it (`window_from_aiperf`). `aiperf_window` moved here from `e2e_decompose.py`,
  which imports it.

- `dp-spread LOG --window NAME=START[,END] ...` sums `#new-seq` of the Prefill lines per attention-DP
  rank in each time window: how evenly data-parallel placement spread a run's prefill work, in prefill
  rows, not requests.
  - `--tokens` adds per window and rank (and `all`), over the Prefill and Mix lines: the prompt tokens
    prefilled (`#new-token`, which on a Mix line also holds its decode rows' tokens) and served from the
    prefix cache (`#cached-token`, counted on a request's first chunk), `cached_share` = cached /
    (cached + prefilled) (a lower bound of the prompt tokens' cache share), `mix_new_seq`, and the
    Prefill, Mix and cache-hit line counts (whether later turns of a session reach the rank holding
    their prefix).
  - `--requests NAME=N` (with `--tokens`; the window's request count from the client, e.g. AIPerf's
    profiled requests) adds prefilled and cached tokens per request.
- `prefix-share LOG [LOG ...] --aiperf-dir DIR --gpus N [--verify-rows N] [--slices K] [--json]` is the one
  reader of the prefix-cache share an hour reached (`prefix_share`). The window is `e2e_decompose.aiperf_window` of
  DIR's `profile_export.jsonl` (first profiling request start to last end; warm-up and errored records do not count);
  DIR is a run's `RUN/<measure>/result/aiperf_artifacts/` (`logs/aiperf.log`) or a kept point's `aiperf/`
  (`aiperf.log`). The log's naive local times are read as the other modes do (`--run-record`, the run.json beside the
  log, `apply_record_time_zone`). Over the Prefill and Mix lines in [start, end) (Decode lines are not read):
  **headline** new = sum of `#new-token`, cached = sum of `#cached-token`, **share = cached / (new + cached)**,
  computed prompt tok/s/GPU = new / window seconds / N, and the theoretical share = the last
  `theoretical_prefix_cache_hit=X%` line of `aiperf.log` (a percent, one decimal, from AIPerf's realtime block) with
  the ratio share / theoretical. A Mix line's `#new-token` also holds its decode rows' tokens, so new includes them.
  Also, not the headline: (a) with `--verify-rows V` the prompt-only share, each line's new replaced by
  `line_prompt_tokens` = max(`#new-token` - V x (`#running-req` - `#new-seq`), 0) (V = 6 for DSpark with 5 drafts);
  (b) the request-level prompt, cached and new tokens and share of the `event=ts_request_finished` lines (`request_lines`)
  finishing in the window, or "absent"; the per-rank headline sums and line counts; and `--slices K` the headline in K equal
  parts of the window. `--json` prints one JSON object; the command warns when the logs' batch lines do not span the window to within `SPAN_SLACK_S` (30 s) at either end (a server's last batch line comes a little before the last request ends).
  `prefix-share --engine vllm --aiperf-dir DIR --gpus N [--server-metrics EXPORT] [--metrics-endpoint S] [--json]` gives the
  same headline fields for a vLLM run (`prefix_share_vllm`, `VLLM_PREFIX_RULE`), whose log has no per-step cached tokens:
  from its Prometheus counters over AIPerf's profiling phase (DIR's `server_metrics_export.json` unless `--server-metrics`,
  read by `engine_logs.read_aiperf_server_metrics` and `metric_parts` as `e2e_decompose.py --engine vllm` reads them), new =
  `vllm:prompt_tokens_by_source` `local_compute` and cached = `local_cache_hit` + `external_kv_transfer`, summed over the
  engines (attention-DP ranks), share = cached / (new + cached), computed prompt tok/s/GPU over the export's phase seconds,
  beside the same theoretical share of `aiperf.log`; per engine the same sums, and, not the headline, vLLM's own
  `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`. vLLM's new holds no decode rows. No LOG, `--verify-rows`,
  `--slices` or `--log-year` (refused). On `r9-c-vllm-c1024`: 603,831,013 computed, 14,199,731,968 cached, 95.921 %
  against a theoretical 96.8 % (ratio 0.9909), equal to the server's hits / queries.
- For untraced logs the importable `ttft_openings` brackets each client request between the next and last global prompt dispatch. It reports the whole interval separately from the per-request cap floor. `prompt_population` checks which server acceptances the join excluded. `opening_capacity` takes `dp_rounds` including drain and tests a one-opening advance in unused rank capacity. `prompt_response` prices a fixed cadence with the observed exposure and an optional backlog sensitivity through `rank_predict`. These are aggregate diagnostics and scenarios. They do not identify individual chunk starts.
- `ttft-parts LOG [LOG ...] --aiperf-dir DIR [--spans OTLP_JSONL] [--bin-s 300] [--tail-q 0.9] [--verify-rows N] [--budget N]
  [--rows-out CSV] [--json]` is the one per-request decomposition of time to first token (`ttft_parts`, `TTFT_PARTS_RULE`): pre
  (AIPerf start to the server's accept), to_open (to the next attention-DP prefill round: the gate's opening), behind (the
  openings that passed the request over, with their count), prefill (first chunk to first token, with its chunk rounds) and
  post; p50/p90/p99 and the mean share of TTFT over all requests and over the tail (TTFT at or above `--tail-q`); the tail's
  makeup by class, new tokens, chunks, rank, the rank's `#queue-req` at accept and time bin; per rank the requests and new
  prompt tokens routed to it against the prompt tokens it computed and its queue; per `--bin-s` bin TTFT, the parts, offered
  against computed prompt tokens and each rank's median `#queue-req`; each rank's utilization (its computed prompt tokens /
  (openings x budget)) over the window and per bin, with its full-budget lines per bin (`by_rank`). With `--spans` (`serving/otlp_sink.py`'s span file) the
  first chunk is the span's `scheduled` event and each request's rank comes from that round (`round_rank_join`,
  `RANK_JOIN_RULE`: the round's only exact partition of its ranks' `#cached-token` over its new cached requests, sessions
  pinning the rest); without it the first chunk is estimated from the first token (`FIRST_CHUNK_ESTIMATE_RULE`: the last prefill round before it, less ceil(new / `--request-cap`) - 1 rounds) and kept only where the same join confirms that round. `otlp_sink.py join --parts / --wait`
  stays the check of the spans against the log and AIPerf.
  `ttft-parts --engine atom --server-metrics EXPORT [LOG ...] [--phase profiling|warmup] [--max-pending-saves 8] [--json]`
  is the same job for ATOM, whose log has no per-request event (`engine_logs.atom_ttft_parts`, `ATOM_TTFT_PARTS_RULE`):
  from the `atom:` metrics of AIPerf's `server_metrics_export.json` (its warm-up phase's `warmup_metrics` with
  `--phase warmup`), per DP rank the arrivals, the mean queue (engine receipt to first forward) and its Little's-law
  parts (mean occupancy of `atom:scheduler_requests{state=waiting_kv|waiting|running}` over the arrival rate: waiting
  for an offload Store load, waiting for prefill, running), in-flight requests, queued prefill tokens and computed
  prompt tokens; TTFT less the queue (first forward to first token), with `little_check` (the `atom:requests_waiting`
  queue against the histogram's mean); the Store's loads, failures, loaded tokens and pending loads, its saves and
  pending saves against the cap (DP ranks x `OFFLOAD_MAX_PENDING_SAVES`); prompt tokens by source (GPU prefix, Store,
  computed); `share_cache` placement with its stale hints; and with the server log the Store's failure lines (Mooncake's
  `lease_expired_before_data_transfer_completed`, loads fallen back to prefill, abandoned saves, `TRANSFER_FAIL`, quarantined
  transfer slots and the Store taint marker after which no client loads from the Store) and the Engram mlock refusals
  (`atom_store_log_counts`). Fixtures `fixtures/engine-logs/aiperf-server-metrics-atom-store-dp2.json`,
  `atom-dp2-store-lines.log`; tests `test_atom_ttft_parts_little_and_store`, `test_batch_log_ttft_parts_engine_atom`.
- `prefix-misses LOG [LOG ...] --aiperf-dir DIR [--slices K] [--low-hit F] [--page N] [--json]` is the one reader of where an
  AIPerf profiling window's recomputed prompt tokens (prompt - cached) are, request by request (`prefix_misses`). DIR holds
  `profile_export.jsonl` (the records and the window, as in `prefix-share`) and, when present, `server_metrics_export.json`
  (the pool gauges). Each AIPerf record joins the server's `event=ts_request_finished` line on `x_request_id = rid[:36]`
  and falls in a class by its session: **first**, **near_zero** (hit below `--low-hit`, default 5 %), **partial_tail_lost**
  (recomputed more than one prefix-cache page, `--page`, default the `P=` of the log's `Cache profile` lines, of what the
  previous turn had already held) or **partial_complete**; per class, by `agent_depth` and by `turn_index` bucket it gives
  requests, prompt / cached / recomputed tokens, hit, `reprefill` and `delta`. It also joins each request's attention-DP rank
  from the batch lines (the consecutive-turn rank changes, with a validation count) and lays the KV pool (the `Cache profile`
  pages, the Decode lines' `#pages(active/cached/total)`, the per-rank resident fraction, `cache_releases` and parents released
  from `server_metrics_export.json`) against the misses, overall, by pool state at each request's start and in `--slices K`
  (default 6) equal parts of the window. The definitions of the classes, the rank join and the pool columns are the
  `prefix_misses`, `miss_requests`, `miss_ranks` and `miss_pool` docstrings, which `--help` prints.
- `startup LOG [--engine tokenspeed|vllm] [--json]` reads what a server's startup log says shapes a step, one row per finding
  with the log line it came from (`STARTUP_RULES`, `STARTUP_RULE`): for TokenSpeed (up to its first batch line) the decode-graph
  batch sizes and prefill-graph encoder and decoder buckets captured for serving, the prefill delay gate, the in-flight depth,
  expert placement, all-reduce and BLAS fallbacks and every WARNING; for vLLM (vllm-router's lines skipped) the compilation and
  CUDA-graph modes, the prefill, decode and decoder-replay capture sizes, chunked prefill, async scheduling, the backends table,
  expert placement, KV cache size and every WARNING, counted over ranks (the JIT-during-inference ones by kernel). It puts two
  engines' startup choices side by side before any measurement.
- `gateway-workers GATEWAY_DIR [--window START,END] [--json | --json-out PATH]` is the one reader of the TokenSpeed gateway's
  (tokenspeed-smg) own counters (`gateway_workers`). GATEWAY_DIR holds the gateway's `/metrics` text snapshots,
  `metrics-YYYYmmddTHHMMSSZ.txt` (the UTC stamp of the file name is the snapshot time; `workers-*.json` files beside them are not read),
  read in file-name order, each line by `engine_logs.parse_prom_text`. A worker is a series' `worker="...@RANK"` label (an
  attention-DP rank); a missing or empty directory is no snapshot. Per snapshot: `requests_total` and `requests_active` per rank
  (`smg_worker_requests_total`, `smg_worker_requests_active`), `excluded` (rank -> `reason` of an `smg_worker_state` series with
  `state="excluded"` and value 1), `overloaded` (`smg_workers_overloaded`, None when absent), `selection` (policy ->
  `smg_worker_selection_total`), `fallback` (the sum of `smg_worker_overload_fallback_total` and `smg_worker_liveness_fallback_total`)
  and `shed` (the sum of `smg_worker_overload_shed_total`); a later sample of the same series replaces an earlier one. The text is a header
  line and one row per snapshot (`-` for a rank without a value). With `--window START,END` (ISO 8601, UTC when it carries no offset, or epoch seconds, as every mode's window; both given, and a snapshot) the
  window's requests per rank (`window_requests_interpolated`) are the rank's `requests_total` at END less at START, each read linearly
  between the two snapshots that bracket the time (None for a rank when a time lies outside the snapshots), rounded to 0.1, and the text
  adds that line (with the snapshot spacing taken from the first two snapshots, `?` with one) and the last snapshot's
  per-rank totals (`last_snapshot_totals`): approximate, as the counters are sampled, not logged per request. `--json` prints the
  result (`ranks`, `snapshots`, `window` as given, and the two window keys) as one `json.dump(indent=1)` object without a trailing
  newline instead of the text; `--json-out PATH` writes the same bytes to PATH and still prints the text, so
  `batch_log.py gateway-workers DIR --window START,END --json-out gateway.json | tee gateway.txt` keeps both. A sample line with a trailing
  timestamp reads its value, and a series without labels (`smg_workers_overloaded 3`) counts.
- `line-gaps THRESHOLD_S LOG... [--window START,END] [--summary S[,S...]]` lists per log and rank every gap
  above THRESHOLD_S s between consecutive batch lines, with both lines' kinds and log timestamps (the times of
  prefill-chunk stalls); `--window` keeps the gaps whose two lines lie in it (e.g. the AIPerf profiling
  window) and `--summary` adds per log and rank the count and summed seconds of the gaps of at least each S
  (a rank with batch lines in the window and no gap is a row with n=0, after the ranks with gaps).
- `prefill LOG --benchmark-json BJ [--chunk-cost] [--tail]` reads prefill points (one wave, one output
  token, e.g. amd-tracking's matrix with `--output-tokens 1 --prefill-summary`) from the log: per-rank
  chunks, chunk times and request split; validity (prefill tokens = B x L and no prefix-cache hit:
  RequestStats `cache_tokens == 0` when the log has RequestStats, else every Prefill/Mix line's
  `#cached-token == 0`; the source used is printed); and batching (steps, most requests present at once,
  per-step `new_seq/new_token`).
- `interval-fit LOG --window NAME=START,END --decode-log-interval N [--no-lockstep] [--trim-mad 4]
  [--peer-tol-ms 50]` is the one fit of prefill round cost over a serving log. The engine counts every
  round, logs every Prefill/Mix round and a decode round only when its count is a multiple of N
  (TokenSpeed `tokenspeed-engine/crates/ts-control/src/batch_log.rs` `log_dispatch`), so two consecutive
  Decode lines of a rank enclose exactly N x k rounds, p of them its Prefill/Mix lines, with
  ceil((p + q) / N) <= k <= p + 1; under attention DP (more than one rank) q more are rounds in which
  only a peer prefilled (ranks dispatch a round within `--peer-tol-ms` of each other and step together).
  It fits interval time = prefill rounds x (fixed + per request + per new token + per cached token) +
  decode rounds x (d0 + d1 x running), drops intervals beyond `--trim-mad` x max(MAD, 1 ms), and splits
  each rank's kept intervals into own prefill (per term), peer-wait (its decode rounds lasting a peer's
  prefill) and decode. The fit is `valid` when the log has at least 2 ranks (one replica's idle time
  between turns falls inside Decode-line intervals and would be fitted as prefill), at least 20 intervals
  are kept and at most 20% dropped, R^2 >= 0.95, every rank's kept intervals cover at least 80% of the
  window, and the fit is physical (a one-request prefill round, the cost per new token and the decode
  round between 0 and the largest batch all positive; no negative split term); `invalid_reasons` says
  which failed. `e2e_decompose.py --decode-log-interval N` (N > 1) uses a valid fit (below). At N = 1 the
  count is exact (k = p + 1) but the line-to-line gap is not the interval's time: TokenSpeed writes a round's line
  when it dispatches it, one round ahead under the overlap scheduler, so at N = 1 (`--engine tokenspeed`) each
  interval is its rounds as `dp_rounds` times them at `ROUND_LAG`, and its own and peer prefill rounds are those
  rounds' extending lines (the JSON then holds `round_lag`, and only then, so the output above 1 is unchanged;
  toolkit `75933f8d` and earlier fitted the line-to-line gaps,
  which on a DEP8 hour fail the fit). Above 1 the gaps are still line-to-line (one round's shift at each end of an
  interval of N x k rounds). On a DEP8 hour under the 14/14 gate (r1-hours-h1) the lagged fit reaches R2 0.996 yet
  stays invalid (kept intervals cover 0.63-0.68 of the window, a negative fixed term): its prefill term is linear in
  the widest line's tokens, which a gated round's time is not (`itl-budget`'s Mix-round fit on the same hour: by the
  largest rank's prompt tokens R2 0.479 with a -198.6 ms intercept, by their sum over ranks R2 0.677); read such a
  window's Mix rounds with `itl-budget`.
- `round-sizes LOG --window NAME=START,END` gives per rank how big prefill rounds are (share at the
  largest `#new-token`, under 1024 and 4096 tokens, `#new-seq` and tokens per request, queue after the
  round) and the Prefill -> Prefill gap envelope (p10, median, p90) by `#new-token` bin, whose p10 bounds
  a round's own time from above. Prefix-cache shares are `dp-spread --tokens`'.
- `dp-transitions LOG --window NAME=START,END [--tol-s 0.02] [--ranks N]` pairs the attention-DP ranks'
  Prefill/Mix lines into rounds (a rank's line dispatched within `--tol-s` of the round's first line, the
  pairing `interval-fit` uses), labels each round with one letter per rank (`P` every row extends, `M` decode
  rows ride along, `-` no line: the rank decoded or idled) and prints as JSON the count of each round kind and
  of the kinds of the round after an all-`P` round (the only kind in which every rank runs an extend-only
  batch). Ranks default to those with a batch line in the window. Decode-only rounds are not counted: a
  Decode line is written only every decode log interval.
- `dp-rows LOG --window NAME=START,END [--tol-s 0.02] [--ranks N] [--bin-s S] [--caps N,...] [--json]` gives the
  decode rows across the attention-DP ranks per round: the ranks' Prefill/Mix/Decode lines paired into rounds as
  `dp-transitions` pairs them, a round decode-only when every rank's line is a Decode line (else mix), a rank's rows
  its `#running-req` less `#new-seq` on a Prefill/Mix line (`line_decode_rows`). Per kind (`dp_rows_summary`): the
  rows a rank, the DP maximum, max / mean, the padding to the maximum a rank (the filler a padded graph replay feeds
  each rank), the most loaded rank's extra rows (max - mean; percentiles and bins), max - min, which rank holds the
  most rows and how long it keeps it, per rank its rows and share as the maximum, the Decode lines' `#running-req`
  and `#queue-req`, and in decode-only rounds the ranks' contexts (`#running-req x avg_seq_len`). Every round is seen
  only at `--decode-log-interval 1`. `--bin-s S` the same over each rank's rows averaged in S-second bins (the slow
  part of the spread, as a 1 s gauge sees it); `--caps` the decode-only rounds' rows clipped at each per-rank running
  cap and the share of rows above it (a static what-if on the logged timeline, not the queueing it adds).
  `dp-rows --server-metrics EXPORT [--engine vllm|tokenspeed]` gives the same per time slice of AIPerf's
  `num_requests_running` gauge per rank (vLLM's `engine` label, TokenSpeed's `dp_rank`; `dp_rows_metrics`), the
  like-for-like view of an engine that logs no per-round line. `dp-rows --route-sim PROFILE_EXPORT --ranks N
  [--policy hash|min_load|min_group|min_tokens|p2c_tokens] [--seeds K]` replays an AIPerf point's sessions
  (`x_correlation_id`, every phase) under a session-affine placement (`dp_rows_route_sim`: a session placed at its
  first request, by a seeded hash or by the ranks' requests in flight, sessions placed, or in-flight input tokens, and
  kept), each request a decode row of its rank from its first token to its end, sampled every `--step-s`: what a
  gateway policy would have done to the spread with the request timeline held fixed (it does not follow the queueing
  a placement changes). Tests: `test_dp_rows_*` in `test_batch_log.py`.
- `pressure LOG --window NAME=START[,END] ... [--budget N] [--json]` is the one reader of what bounds the
  scheduler in a window, per attention-DP rank: line counts by kind (Prefill, Mix, Decode); request slots
  (`#running-req` of the Decode lines, median and max, and the most rows any round held: a Prefill/Mix
  line's `#running-req` is its round's rows, extend rows included) and the queue (`#queue-req` median, max
  and share of lines with a queue); decode rows per Mix line (`#running-req - #new-seq`); the KV pool from
  the Decode lines' `#pages(active/cached/total)`: peak pages held by running requests (active) and with
  the prefix cache's own pages (active + cached), as pages, shares of the pool and the log time of each
  peak, and the median active share; and the full-budget round time of Prefill and Mix rounds (the gap
  from an extend line with `#new-token` >= the budget to the rank's next batch line when that is also one,
  i.e. back-to-back full rounds; n, p10, median, p90 ms; the budget is `--budget`, by default the rank's
  largest `#new-token` in the window). Per window, from lines that carry no DP rank: the scheduler's
  retractions (`[Scheduler] retract: suspended request` and `forced retraction ... refused`, spdlog lines in
  local time) and the finished requests' prompt, prefix-cached and new tokens from
  `event=ts_request_finished` lines, whose `cached_share` is exact (dp-spread's is a lower bound). With a
  decode log interval above 1 the Decode-line figures are samples (peaks are lower bounds). In a prefill-bound
  window (a rank's Decode lines x `--decode-log-interval` fewer than its Prefill + Mix lines) the Decode lines
  come from the ramp and drain, so
  `running` and the KV active peak are not the steady state: stderr then notes, per rank, the Prefill/Mix lines'
  `#running-req` median and max (`pressure_running_notes`; stdout and `--json` unchanged). It leaves to
  their owners the batch-line prefilled and cached tokens per rank (`dp-spread --tokens`), the decode-only
  round time (`e2e_decompose.py --step-table` clean gaps), prefill round sizes and the gap by size
  (`round-sizes`) and the prefill / peer-wait / decode split (`interval-fit`).
- `rounds LOG --window START,END [--verify-rows N] [--peer-tol-ms 20] [--lag 1] [--petit-sub-batch N
  [--calls-summary]]` gives one row per batch line in the
  window (`round_rows`): its attention-DP round and the round's time from `dp_rounds`, the one pairing and timing of
  rounds (every rank's line within `--peer-tol-ms` of the round's first line; the gap between the dispatches of rounds
  i+LAG and i+LAG+1, `ROUND_LAG` = 1: TokenSpeed logs a round at dispatch and its overlap scheduler dispatches round
  i+1 once round i-1's results are in, so the gap after a round's own line is the previous round's time; exact at
  `--decode-log-interval 1`), decode rows (`#running-req - #new-seq` on a Prefill/Mix line), prompt tokens
  (`#new-token` less N verify rows per decode row) and, per kind, how many other ranks' lines of that kind the round
  holds (lockstep). `step_proxy.py measure` and `e2e_decompose.py --step-kinds` read their rounds from it.
  `--petit-sub-batch N` (TokenSpeed `--gluon-petit-sub-batch-tokens N`, `RECIPE_PETIT_SUB_BATCH=N`; needs
  `--verify-rows`) adds per row `moe_rows` (`line_moe_rows`: N verify rows per decode row plus the prompt tokens, the
  same `line_decode_rows` / `line_prompt_tokens` arithmetic as above, i.e. `#new-token` on a Prefill/Mix line and
  verify rows x `#running-req` on a Decode line), `round_moe_rows` (their maximum over the round's ranks, the count
  every rank agrees on) and `petit_calls` (max(1, ceil(round_moe_rows / N)), the Petit calls each MoE layer of the
  round made); `--calls-summary` prints instead, per `petit_calls` value, the rounds, their Mix and Prefill lines,
  the lines (and Mix lines) above N prompt tokens, and the largest prompt tokens (any line, Mix lines) and
  `#new-token` of a line (`petit_calls_summary`).
- `gate LOG --window START,END [--attempt 10] [--any 16] [--single-round] [--verify-rows N] [--budget N] [--max-batch N]
  [--watermark 0.9] [--parts 3] [--peer-tol-ms 20] [--name NAME] [--json]` replays TokenSpeed's attention-DP
  prefill-delay gate (`--prefill-attempt-interval` / `--prefill-any-attempt-interval` / `--prefill-single-round`,
  `docs/design/prefill-delay.md`) over the `dp_rounds` of a log written with `--decode-log-interval 1`
  (`gate_rounds`). The counter is the rounds since the last round in which any rank extended; round c is an ANY point
  when c != 0 and c % any == 0 (it opens when any rank wants prefill) and an ALL point when c % attempt == 0 (it opens
  when every decoding rank does), except with `--single-round` (give it when the server ran with
  `--prefill-single-round`) the round after an extend (c == 0) while a rank decodes; a round that is both reads the
  ANY rule (ts-control `PrefillDelay::attempt_points`, `EventLoop::prefill_allowed`). The vote
  of round t is read from each rank's line of round t-1: a rank wants prefill with `#queue-req` > 0 while its last
  `page ratio` is at most the watermark, or with a resident chunk (a Prefill/Mix line at the full `#new-token`
  budget). Every decode-only round (no rank extends) gets one cause (`GATE_CAUSES`): `no-prefill-work`,
  `interval-wait` (some rank has work, the round is no attempt point), and at an attempt point
  `all-blocked-empty-queue` (an ALL point only: a decoding rank without work fails the ALL vote), `kv-watermark`,
  `batch-full` (a rank at `--max-batch`) or `opened-no-extend` (toolkit `75933f8d` and earlier labelled a round
  between points that a decoding rank without work would have blocked `all-blocked-empty-queue`, and counted such a
  rank as a blocker in every decode-only round). Per window and per `--parts` slice: rounds and seconds of mixed,
  decode-only and stall
  (`--stall-ms`, default 1000; at a large prefill chunk a full-budget round itself takes over 1 s, so set it above that)
  rounds, the mixed and decode-only round medians (a part's own, stalls left out as in the window's: e.g. per
  600-s bin, `--parts 6` over an hour; test `test_gate_parts_carry_their_own_round_medians`), decode-only time per
  cause, decode-only runs (length histogram, ended at an ALL or ANY point), per rank the
  share of rounds it decoded without prefill work, the decode-only rounds it (alone) blocked at an ALL point, medians of
  `#queue-req`, present requests (`#running-req + #queue-req`) and `#running-req`, first chunks with a prefix hit
  and prompt tokens; and the prompt-entry rate (Mix rounds/s x prompt tokens a rank per Mix round, `#new-token` less
  `--verify-rows` per decode row, the `rounds` mode's decode rows and prompt tokens). Markdown, or JSON with `--json`.
- `itl-budget [LOG --window START,END] [--aiperf PROFILE_EXPORT] [--acceptance A] [--verify-rows 6] [--stall-ms 1000]
  [--host-factor 2] [--long-gap-ms 250] [--fit-max-ms 3000] [--fit-bin 4096] [--predict-tokens 8192,16384,32768]
  [--scale-gaps LABEL=DECODE:MIXED] [--scale-from LABEL=JSON[:decode|:mixed]] [--json] [--out-json PATH]`
  (`itl_budget`, `ITL_BUDGET_RULE`; a log written with `--decode-log-interval 1`) is the inter-token latency a decoding
  request sees as a budget of attention-DP rounds (`dp_rounds`, each timed at `ROUND_LAG`): decode-only and mixed
  (any rank extends) rounds per second, p10/p50/p90/mean ms, seconds and window share; stalls of `--stall-ms` or more
  and host gaps (decode-only rounds of `--host-factor` x their median or more, with the excess); per rank its
  decode-only, peer-held (it decodes while a peer extends) and own-extend rounds, its own line-to-line gap in each (the
  lockstep evidence, beside the dispatch spread within a round and the light and heavy ranks' own gaps in unbalanced
  mixed rounds), its decode batch and the Decode lines' acceptance; the mixed-round time fitted on the largest rank's
  prompt tokens and on the round's prompt tokens summed over ranks, binned, with predicted times at a step budget a
  rank. The rebuilt mean ITL is the mean round over the acceptance (decode-only and mixed parts). With `--aiperf`, per
  profiling request: its rounds in [start + TTFT, end), rebuilt ITL (their mean / acceptance) against AIPerf's
  `inter_token_latency` (p50, p90, P90 interactivity = 1000 / p90 ms, InferenceX's definition), realized tokens and
  chunks a round, Mix rounds a request; each `inter_chunk_latency` gap classed mixed when mixed rounds' run time covers
  half of it, with its share of gaps and of decode time and ms a token; the no-Mix prediction (mixed gaps at the
  decode median) and the what-ifs of `--scale-gaps` / `--scale-from` (another run's chunk-gap medians over this one's,
  e.g. another build's or engine's); and `chunk_gaps` (gaps by length, `--long-gap-ms`). Without LOG, `--aiperf` alone
  gives `chunk_gaps` for any engine (vLLM: no round lines). Test `test_itl_budget_rebuilds_the_itl_of_a_round_budget`.
  `--timeline` adds the pass timeline (`pass_timeline`, `PASS_TIMELINE_RULE`): the window's passes by kind (mix, prefill-only,
  decode-only: count, rate, mean/p50/p90/p99/max, share, prompt tokens and decode rows summed and at the largest rank,
  stalls), host gaps, the cadence (decode-only passes between extend passes, seconds between), round-level fits with
  residuals (extend time on the largest and the summed prompt tokens, decode-only time on the largest and the summed
  rows), per rank its own kinds (own-extend, peer-held, decode-only, absent) with p99, carried work (own prompt tokens,
  new rows, decode rows, context, acceptance), cadence between its own extends, its own-extend fit on its prompt tokens
  and decode-only fit on its rows with residuals, dispatch skew (offset after the round's first line, times last) and
  the passes in which it holds the most work, the imbalance cost estimate (by-max slope x (max - mean)), and the
  reconciliation: predicted pooled decode ms per output token sum(ms x rows) / (acceptance x sum(rows)) by kind,
  against `--aiperf`'s measured pooled sum(end - start - TTFT) / sum(OSL - 1), the passes in each request's decode
  window, realized tokens and chunks a pass; with `--aiperf` also `chunk_detail` (tokens a chunk, chunks a second of
  decode, gaps by length), which `--aiperf --timeline` alone gives for any engine. `--chunk-split LABEL=JSON` splits
  this run's pooled ITL minus another run's (its `--out-json` `chunk_gaps`, same `--long-gap-ms`) into short-gap length,
  long-gap length, long-gap share and tokens a chunk by substitution in that order (`chunk_split`, `CHUNK_SPLIT_RULE`).
  `--step-split LABEL=JSON` (LOG and `--timeline`; JSON a `vllm-steps --dp-steps --acceptance A --json`, or another
  TokenSpeed run's `itl-budget --timeline --out-json`, two builds or settings of one engine) splits the
  pooled ms per output token both engines' own pass records rebuild (this run's passes, vLLM's DP steps) into
  decode-only length, Mix length, the Mix passes' share of decode rows and acceptance, each length term split by the
  two engines' round-level fits at the row-weighted work into at equal work, work carried and rest, with the cadence,
  measured-minus-rebuilt edges and gaps beside it (`step_split`, `STEP_SPLIT_RULE`; `--timeline`'s carried work and
  `--dp-steps`' kinds gain the decode-row-weighted work, `prompt_tokens_sum_row_weighted` /
  `decode_rows_sum_row_weighted` and `sum_prompt_tokens_row_weighted` / `sum_decode_rows_row_weighted`). Against
  another TokenSpeed run (`ref_engine` `tokenspeed`) the reference's s, LM, LD, acceptance, fits and work are read as
  this run's (`_ts_split_side`), and both runs' cadence, measured pooled ms and host-gap excess print beside the split;
  a fit with no slope (all its passes at one work value, `a` null) leaves its term whole (`split: "no fit"`). Take
  long decode-only passes out of the decode fit with `--fit-max-ms` (e.g. 2 x the decode-only median, the timeline's
  host-gap rule; they then land in rest) and read the Mix term from a run at the default: below a Mix pass's length
  the Mix fit holds a few short passes, not the Mix pass. `--step-split` and `gate --equal-work` (below) answer
  different questions: `--step-split` says how much of a pooled ms per output token difference each term carries
  (decode-only and Mix length at equal work from linear fits at the reference's row-weighted work, the Mix share of
  rows, acceptance), so its length terms are means that tails move; `gate --equal-work` says whether one run's pass of
  a kind is longer than another's bin by bin (medians per work bin, weighted by a reference run's rounds, robust to
  tails, with the repeats' RMS), and converts nothing to ms per output token. Test
  `test_step_split_reproduces_r5_splits_figures_on_its_kept_points` on `fixtures/step-split` (request r5-split's kept
  points). Both split options repeat (one split per reference and their term-by-term mean, `split_mean`, `SPLIT_MEAN_RULE`; `--split-json
  FILE` writes them), and `batch_log.py split-mean FILE... [--kind chunk_split|step_split] [--per-file-mean]` averages
  several runs' files (e.g. two hours against the same references).
  `--step-split-pool NAME=[LABEL=]JSON,[LABEL=]JSON[,...]` (LOG and `--timeline`; repeatable; each JSON another
  TokenSpeed run's `itl-budget --timeline --out-json`, e.g. a configuration's repeats) reads every reference's
  decode-only and Mix fits at one common work point, this run's row-weighted x, and prints this run's fit there, each
  reference's, their mean, this - mean (also in ms per output token as `step_split`'s at equal work), the references'
  sd and SE = sd sqrt(1 + 1/n) (`step_split_pool`, `STEP_SPLIT_POOL_RULE`; test
  `test_step_split_pool_reads_every_reference_at_this_runs_work`). Read its decode-only row from runs at
  `--fit-max-ms 68` and its Mix row from runs at `--fit-max-ms 3000`.
  `--decode-fit-max-ms MS` (and `vllm-steps --dp-steps --decode-fit-max-ms MS`) bounds the decode-only fits alone, so
  one run's decode-only fits leave the host-gap passes out while its Mix fits keep every Mix pass; with
  `--carried-view` it bounds the carried view's decode-only balance too (test
  `test_carried_view_decode_fit_bound_leaves_host_gaps_out_of_the_balance`).
  `--step-split-model sum|max|both` splits each length term by the fits on summed work (`sum`, default) or on the
  largest rank's (`max`: decode-only ms on the largest rank's decode rows, Mix ms on its prompt tokens, at the
  largest rank's work weighted by the pass's summed rows, `prompt_tokens_max_row_weighted` /
  `decode_rows_max_row_weighted` and `max_prompt_tokens_row_weighted` / `max_decode_rows_row_weighted`;
  `STEP_SPLIT_MAX_RULE`; kept as `step_split_max`), each with the fits' R2.
  `--band LO,HI` (with `--aiperf`) splits each request's ITL into its short- and long-gap time per token and its tail,
  over every request and over the requests whose ITL lies between the LO and HI quantiles (e.g. `0.85,0.95` around
  the p90 the dashboard's P90 interactivity reads), with the band's gap terms (`(1 - s) mS + s mL) / k`, exact) and
  what those requests are: OSL, ISL, TTFT, long gaps a request and per 1,000 tokens, answer-length bins (`itl_band`,
  `ITL_BAND_RULE`). With `--chunk-split` against a reference that has one too (an `--aiperf --band` `--out-json` of
  the same `--long-gap-ms` and band), the ITL p90 difference is split into the band's short-gap length, long-gap
  length, long-gap share and tokens a chunk, its tail and the band offset (`band_split`, `BAND_SPLIT_RULE`, exact);
  with `--step-split` as well, each gap-length term of the pooled and the p90 split is split as the step split splits
  its pass lengths, at equal work, load and rest, per fit model (`length_parts`); in the p90 split the band selection
  (the band's gap length over the hour's, this run's less the reference's, `BAND_SELECTION_RULE`: the p90 requests
  met longer prompt-carrying passes than the average request) is taken out of the rest.
  `--predict LABEL=K:V[,K:V...]` (LOG, `--timeline`, `--carried-view`; repeatable) predicts a change's pooled ITL,
  ITL p90 (with `--band`) and total tok/s/GPU ratio (with `--predict-cycle TTFT_S,DECODE_S,PAUSE_S`, the request
  cycle `request_times.py --throughput-split` prints) twice, the extend pass held fixed (A) and following its load
  (B: prompt tokens at the measured rate, the extend pass on the `extend_by_max_tokens` fit at the balance phi)
  (`closed_loop_predict`, `CLOSED_LOOP_PREDICT_RULE`; K: `d` ms a decode-only pass, `a` ms on the extend fit's
  intercept, `b` its slope, `phi` the largest rank's prompt tokens over the mean, `n_between`, `interval_s`; a
  Tmax over `--predict-budget` is flagged). `d:ref`, `mix:ref`, `phi:ref` and `interval_s:ref` read the value from
  the first `--step-split` vLLM reference (`PREDICT_REF_RULE`: its decode-only time at equal work at this run's
  rows, its prompt-step fit, balance and spacing). Tests
  `test_itl_band_splits_each_request_and_its_terms_rebuild_the_mean_itl`,
  `test_band_split_sums_to_the_p90_difference_and_splits_its_lengths_by_the_step_split`,
  `test_step_split_max_model_reads_the_largest_ranks_fits_and_work`, `test_itl_budget_band_and_decode_fit_bound_on_the_cli`,
  `test_closed_loop_predict_holds_or_follows_the_extend_pass`.
  `--timeline --carried-view` (and `vllm-steps --dp-steps --carried-view` for vLLM's DP steps) adds `carried_view`
  (`CARRIED_VIEW_RULE`): the decode rows pass-, time- and row-weighted per kind (time-weighted = Little's requests in
  decode, against `agentx_probe.py requests --loop`'s rate x decode time), the ranks' balance (largest rank against the
  mean, the fit on the largest rank and the imbalance cost), the extend passes' prompt tokens plain and row-weighted
  with their covariance with the rows and with the seconds since the previous extend pass, and the extend passes
  binned by the largest rank's and the summed prompt tokens and by rows; `batch_log.py carried-compare --a JSON...
  --b JSON... [--fit-from LO] [--show]` sets two engines' hours side by side per bin with the run-to-run sd, the
  excess at either side's distribution and a line of the difference (`CARRIED_COMPARE_RULE`). The view also bins the
  decode-only passes by summed and by the busiest rank's rows (`decode_bins`). `batch_log.py books --ts LABEL=ITL_JSON
  --ref LABEL=STEPS_JSON --ref-itl ITL_JSON --request-times RT_JSON --rungs R,... [--steer-fit ...] [--side-hour NAME=SIDES:HOURS]
  [--spread NAME=ENGINE:A,B] [--read LABEL] [--hour] [--out-json F]` (`BOOKS_RULE`) sets a TokenSpeed run (`itl-budget
  --timeline --carried-view --aiperf --band --chunk-split --step-split --step-split-model both`) beside vLLM's
  (`vllm-steps --dp-steps --carried-view --acceptance`): the per-round table of both engines, each kind of round at
  equal work by fits (with their standard errors) and by bins, the gap's pieces (decode-only and prompt-carrying at
  equal work, cadence and prompt work a round, busiest-GPU imbalance, host gaps, load, acceptance, rests and client
  against server) in pooled ms per output token and ITL p90 ms adding up to the measured gaps, priced in total
  tok/s/GPU by `request_times.py`'s `STEER_RULE` and in P90 interactivity, the reference's model from its rounds,
  the P90 model from the rounds and the band's selection, the spreads and the gap in each score against the rungs,
  with the even bars (`BOOKS_EVEN_RULE`: the reference less twice the larger of the two engines' spreads, a `context`
  group's bar beside it; `--even-spread ENGINE=NAME` makes the `--spread` group NAME, whatever its tag, that engine's
  spread instead of the largest of its tagged groups, and `--even-ref LABEL` scales the bars from that hour's scores
  instead of the `--ref` run's). See `test_even_bars_take_the_named_spread_group_and_reference_hour`.
  `--against EARLIER_BOOKS_JSON` adds what changed since an earlier run's books on the same
  reference, row by row and piece by piece, each piece booked to its kind of round and priced in both scores
  (`BOOKS_AGAINST_RULE`); tests in `test_batch_log.py`. `batch_log.py rank --itl ITL_JSON --books BOOKS_JSON --candidates JSON --served
  LO,HI --budget N [--sum LABEL=ID,...] [--hour] [--out-json F]` (`RANK_RULE`) predicts each candidate change (a
  `closed_loop_predict` spec, plus `ttft_s`) on the run the books priced, with the prompt-carrying round held (A),
  following its load (B), following the closed loop's prompt arrival (Bc) and with the decode rows the closed loop
  frees (Ar, Bcr), in pooled ms, P90 interactivity and total tok/s/GPU (`STEER_RULE` closed loop over the books'
  `--steer-fit`; P90 interactivity by `closed_loop_predict`'s tail band, the long gaps x the extend pass p90's ratio
  under the spec, its busiest rank at min(budget, phi x T90 / ranks), with the mean band beside it, so a balance
  change that leaves the tail rounds at the budget leaves P90 where it was; test
  `test_closed_loop_tail_band_prices_s1_on_h2_near_h3`), discounted by the served-to-benchmark range, ranks the candidates by gain on the lower score ratio
  per cost, and judges each `--sum` against even (the reference less twice the larger spread: the books' choice, or
  `--even-spread ENGINE=NAME` / `--even-ref LABEL` over the books' spread groups and reads) with its shortfall and
  the extra decode-only or prompt-carrying ms a round that would close it; tests in `test_batch_log.py`. A cadence
  candidate's `spacing` (`RANK_SPACING_RULE`; `--spacing ID=REPLAY_JSON:LABEL:NODE_H:ENG_D` builds it from an
  `itl-budget --hold-replay` result's cadence against its count row, with `interval_s` and `ttft_s`) prices a change of
  the spacing's spread at a mean interval: every prediction's pooled ms x the replay's ms a token ratio, its ITL p90 by
  the tail band (long gaps x the extend passes' p90 ratio) with the mean band beside it; ranked on Bcr; tests
  `test_rank_spacing_reproduces_the_replay_and_adds_the_closed_loop`, `test_rank_main_spacing_from_a_replay`. With `--carried-view`,
  `--hold-replay LABEL=MS[@FLOOR]` (repeatable; `--hold-mix-slope US[,US...] --acceptance K [--hold-floor 14] [--hold-cap
  262144]`) replays the recorded Mix intervals under TokenSpeed's prefill-delay gate held in time
  (`--prefill-hold-ms`) against the count gate (`hold_replay`, `HOLD_REPLAY_RULE`, first order: each interval's
  passes and arrival rate held): decode-only passes an interval, the seconds between Mix passes and their covariance
  with the rows, the Mix prompt tokens plain and row-weighted, the Mix share of rows, the row-weighted pass lengths,
  the prompt's mean wait and the pooled ms per output token with its change, split exactly into the Mix share of
  rows, the decode-only and the Mix pass, and against the count gate at the same mean interval (the counts F to F + 6
  interpolated); `MS` `match` replays the hold whose mean interval is the count gate's. The per-rank queue
  (`QUEUE_REPLAY_RULE`; `--hold-replay LABEL=MS[@FLOOR][/ALPHA[:KEEP][<TOKENS]]` with `MS` also `count` or `cost`,
  `--hold-max-slope US`) keeps each rank's prompt tokens across the intervals.
  `/ALPHA` caps each rank's chunk at ALPHA x the round's mean chunk and
  carries the rest (`:KEEP` never holds a token back more than KEEP extend passes; `<TOKENS` caps only a pass whose
  summed tokens the ranks would run are below TOKENS, a cap in light rounds only). A `cost` replay requires
  `--hold-cost-weight W` and `--hold-cost-max-wait SECONDS`. It uses the window fit unless given
  `--hold-cost-model F,A,B` and releases by vLLM's
  cost-based prefill hold (`PrefillHoldPolicy`: TTFT rent against the stall cost of an unfilled or unbalanced round,
  the max wait, every rank together); per cadence the busiest over mean prompt tokens, the carried tokens and their
  wait, the releases by reason, the extend passes' p90 ms and, with `--band`, the ITL p90 by the band identity
  (`hold_replay_band`: long gaps x the mean extend pass ratio, and again x its p90 ratio, the tail rounds the p90
  requests see). `--timeline` also fits the extend passes on summed and busiest prompt tokens and decode rows
  (`extend_fit_sum_max_rows`, `fit3`). Tests
  `test_dp_steps_carried_view`, `CarriedViewTest`, `HoldReplayTest` (`test_vllm_steps.py`),
  `test_itl_budget_hold_replay_on_the_cli`, `test_hold_replay_balanced_chunk_carries_the_excess_and_keep_bounds_it`,
  `test_hold_replay_cost_rule_releases_by_cost_or_deadline`, `test_itl_budget_hold_replay_per_rank_on_the_cli`,
  `test_hold_replay_balanced_chunk_only_in_light_rounds`, `test_fit3_recovers_a_planted_plane`
  (`test_batch_log.py`).
  Tests `test_itl_budget_timeline_tables_passes_per_rank_and_reconciles_the_pooled_token_time`,
  `test_chunk_split_splits_a_pooled_itl_difference_exactly`, `test_chunk_split_repeatable_with_its_mean_and_split_mean`,
  `test_step_split_rebuilds_both_engines_and_splits_the_lengths_at_equal_work`, `test_step_split_against_another_tokenspeed_run`.
  A window that holds no round exits 3 with one line naming the window and the span of the log's round lines
  (e.g. a local clock read as UTC; test `test_gate_window_without_rounds_is_an_error_naming_it`).
  `gate --compare [LABEL=]A.json [LABEL=]B.json [--repeat X.json Y.json] [--ramp-parts 1] [--json]` (repeatable,
  instead of LOG) compares two starts bin by bin from their `gate --json` results (the same `--parts` over windows of
  one length, e.g. two profiles in 600-s bins, and the same `--stall-ms`; other bins, or a result without per-part
  medians, exit 2): per part A minus B of the decode-only and mixed round medians, and over the parts after the first
  `--ramp-parts` (default 1: the ramp after the warm-up) per class the parts where A is longer, the mean and sd of
  A - B, and each side's own mean and sd (the workload's bin-to-bin pattern, which the paired difference removes);
  `--repeat X Y` pools the RMS of X - Y over those parts, the same set's run-to-run spread to read a difference
  against (`gate_compare`, `gate_repeat_rms`; test `test_gate_compare_two_starts_bin_by_bin`).
  `gate --equal-work decode|mix --weights [LABEL=]R.json --compare [LABEL=]X.json [LABEL=]Y.json [--repeat ...]
  [--group NAME=BIN,...] [--min-rounds 100] [--median-decimals D] [--json]` makes the same comparison at equal work
  instead of in time bins (`gate_equal_work`, `GATE_EQUAL_WORK_RULE`): each run's pass medians per bin of work
  (`decode`: the decode-only kinds of an `e2e_decompose.py --step-kinds --out-json`, LABEL its run's `--label`;
  `mix`: the by_sum Mix bins of an `itl-budget --out-json`, by summed prompt tokens, a group naming bins by their
  lower edge), weighted by the `--weights` run's rounds per bin. A bin counts when the weights run and both runs of
  the first pair hold `--min-rounds` rounds in it. Per `--compare` pair and `--group` it prints
  sum n_ref x (med_X - med_Y) / sum n_ref with every term, and per group the `--repeat` pairs' weighted differences
  and their RMS; `--median-decimals 1` differences the medians as the tables print them (0.1 ms) and takes the RMS
  of the differences as printed (tests `test_gate_equal_work_weighs_bin_medians_by_the_reference_runs_rounds`,
  `test_gate_equal_work_reproduces_r5_pairs_figures_on_its_kept_points` on `fixtures/equal-work`, from request
  r5-pair's kept points). `--pool NAME=[LABEL=]R1.json,[LABEL=]R2.json[,...]` (repeatable) adds a pseudo-run of repeats,
  usable as a `--compare` side: per bin that every member holds at `--min-rounds`, the mean of the members' medians
  (the bins some member holds in fewer are left out and listed), so `--compare X NAME` weighs X against the repeats'
  mean; beside it per group the members' pair RMS and the standard error of that difference, RMS / sqrt(2) x
  sqrt(1 + 1/n) (tests `test_gate_equal_work_pool_of_repeats`, `test_gate_equal_work_pool_on_the_command_line`).
- `trace-steps STEPS_CSV LOG --dp-rank N [--rank LABEL] [--lead-ms 5] [--grid-index INDEX_CSV]
  [--grid-tol-s 3] [--out CSV]` puts the batch lines behind each step of a kernel trace: STEPS_CSV is
  `profiling/analyze_trace.py` `steps.csv` written with `--clock-offset` (its `start_utc`); a line of DP
  rank N timestamped in [step start - lead, next step start - lead) belongs to that step (TokenSpeed writes
  a round's line as it dispatches it). Per step: kinds and count of its lines, `#running-req`, new
  sequences, new and cached tokens of its Prefill/Mix lines, average sequence length, the first line's
  time and lag, and every line as `KIND@ms` after the step's start. `--grid-index` (`analyze_trace.py
  --detail-steps ... --detail-grid REGEX` `detail/index.csv`, a kernel launched one workgroup per new
  token) matches each step with a `grid_match` G to the rank's Prefill/Mix line with `#new-token` == G
  nearest in time within `--grid-tol-s` (`grid_*` columns): how SGLang's extend steps, whose log times
  are too coarse for the window rule, get their lines.

### `e2e_decompose.py`

Splits one serving run's server log into per-rank prefill, decode and idle time, with residency, the
round time at full batch and per rank `prefill_to_decode_gap_s` (count, median and largest gap between a
Prefill/Mix line and the next Decode line, with both line timestamps, and the stalls above
max(2 x (chunk + Decode-line interval), 1 s): a request stalled between its last chunk and its first
decode). The busiest rank of a run is the one with the largest prefill + decode time in every table,
model and fit.

- `--decode-log-interval N` (the server's `--decode-log-interval`, rounds per Decode line; TokenSpeed's
  default is 40): the engine logs every Prefill/Mix round but a decode round only every N rounds, so
  decode rounds between two Prefill/Mix lines are invisible. With N > 1 a Prefill/Mix -> Prefill/Mix
  gap's excess over the rank's median chunk time for that chunk size is not prefill: it is hidden decode
  (added to `decode_time_s`) where a Finish line inside the gap proves a decode round ran (single-rank
  log with `--window-from-aiperf`), else `unattributed_s` (neither prefill, decode nor idle; also in
  `fractions.unattributed`); per rank `prefill_gap_excess` gives the gaps, the unattributed and the
  hidden-decode seconds, and a warning is printed. Prefill is then a lower bound and prefill +
  `unattributed_s` its upper bound. With N = 1 every round is logged and the whole gap is prefill, as
  without the flag (which warns that the prefill time is an upper bound). For an exact split, serve with
  every round logged (the server's `--decode-log-interval 1`) and decompose with `--decode-log-interval 1`.
  With N > 1 the run also gets `batch_log.py interval-fit` over the same window (`interval_fit`); where it
  is valid (its rule is under `batch_log.py interval-fit` above), each rank's gaps inside the fit's kept
  intervals take the fit's split: `prefill_time_s` and `decode_time_s` are the line rule's outside them
  plus the fit's own prefill and decode, the new `peer_wait_s` is the fit's (decode rounds lasting a
  peer's prefill chunk), `unattributed_s` is left only outside them, `idle_s` keeps its value and
  `interval_fit_residual_s` is the covered time the fit leaves unexplained (so prefill + decode +
  peer-wait + unattributed + idle + residual = span); per rank `interval_fit` keeps the line rule's
  figures beside the fit's. An invalid fit (a single replica, among others) changes nothing and is
  named in a warning. At N = 1 or without the flag no fit runs and every field is as before.

- `--samples SAMPLES_JSONL` (amd-tracking `gpu_admission.py` admission samples, repeatable) adds to each
  stall the GPU activity of `../../profiling/gpu_activity.py` before, during and after it.
- `--benchmark-json` slices a whole log per phase of an amd-tracking EvalScope matrix run (a phase
  repeated across concurrencies, a matrix ladder, per point as `PHASE-cC`, slice `PHASE-cC.log`).
- `--markdown` prints one row per run.
- `--window-from-aiperf PROFILE_EXPORT` (one per `--log`) decomposes only an AIPerf
  `profile_export.jsonl` profiling phase (first request start to last request end, over the records
  InferenceX's agentic aggregate counts: no `benchmark_phase` is profiling, errored records dropped)
  instead of the start/end rules, which assume fixed-length requests (agentic runs such as InferenceX
  AgentX), and reports the window's Finish lines (`window_finish_lines`: count, mean nonzero `acc_len`,
  requests with `acc_len` 0). On a single-rank log (Finish lines carry no DP rank) a gap holding Finish
  lines for every request running at its start ends decode at the last of them and counts the rest as
  idle between waves (`finish_split_gaps` per rank: how many gaps, how many start at a Prefill/Mix line
  such as a turn shorter than one Decode-line interval, and the prefill, decode and idle seconds they
  were given).
- `--window START,END` (one per `--log`, in place of `--window-from-aiperf`) decomposes only that window, ISO 8601
  times, UTC without an offset (e.g. a probe's cut window from `agentx_probe.py pair`), under the same window
  rules; the run records it as `window_given` (start, end, span). Over an AIPerf profile's own window it gives
  `--window-from-aiperf`'s output.
- `--step-table` (with `--decode-log-interval N`, rounds per Decode line) gives the decode round time
  from consecutive Decode lines of each rank (gap / N), for every batch size of variable-batch (agentic)
  runs, where the full-batch round time does not apply:
  - binned by running batch and context (`avg_seq_len` bucket) over clean gaps only (no Prefill/Mix line
    of any rank between or just before them, same batch at both ends), with accepted tokens per round
    and ms per token per request;
  - per rank all clean gaps pooled (`clean_all`: n, median, p10, p90, min, max; the table's `all` row
    when there is more than one bin);
  - clean gaps above 1.5x their bin's median (pauses with no logged prefill), prefill-held gaps and
    their excess over the clean step, and Prefill/Mix rounds run while decode requests were resident;
  - for mixed rounds, where every decode round rides in a Mix line and there may be no clean gap, the
    Mix -> Mix round time by decode rows and context, and over the full-budget rounds (`mix_rounds`, a
    second table; an upper bound above `--decode-log-interval 1`), and `no_clean_reason` on a rank with
    no clean gap (rerun at decode log interval 1, amd-tracking `RECIPE_DECODE_LOG_INTERVAL=1`).
- `--step-compare A=JSON --step-compare B=JSON` (instead of a decomposition) compares two one-run decompositions
  with `--step-table` bin by bin (traced against control, or one TokenSpeed build against another at the same load):
  per round kind (`decode`: clean decode-only rounds by `bsN/CONTEXT`; `mix`: Mix -> Mix rounds by `dN/CONTEXT`;
  `mix-full-budget`: the full-budget Mix rounds) and DP rank, A's and B's median round ms with counts and B / A for
  the bins with at least `--step-compare-min-n` rounds (default 20) on both sides, and per kind the matched bins,
  their rounds, the median ratio [p10, p90] and the bins left out; `--step-compare-pool-ranks` pools each bin over
  ranks (n-weighted median of the ranks' medians); `--out-json` writes it.
- `--step-kinds` (with `--decode-log-interval 1`, every round logged, and per `--log` `--window-from-aiperf` or
  `--window`) describes the window as a few kinds of attention-DP round with their share of rank time, the weights of a
  step proxy's estimate of a change's full-run effect (`1 / (1 - sum share_k x (1 - 1/s_k))`):
  - rounds pair every rank's Prefill/Mix/Decode lines and are timed by `batch_log.dp_rounds` (`--step-kinds-tol-s`),
    the one pairing `batch_log.py rounds` and `step_proxy.py measure` also read; a round's time is the gap between two
    round dispatches, with `--step-kinds-lag 1` (default, `batch_log.ROUND_LAG`) the gap after the next round's dispatch: TokenSpeed logs a round at dispatch and its overlap scheduler dispatches round i+1 once round
    i-1's results are in (`lag_check`: the gap after the first mixed round's own line is decode-sized); `--step-kinds-lag 0`
    is `--step-table`'s gap after the round's own line. A round above `--step-kinds-stall-ms` (default 1000) is a stall;
  - a round's class over its ranks (mixed: any Mix line, or prefill-only and decode-only lines together; prefill:
    every row extends; decode), per rank by its own line, and the lockstep (ranks per round, dispatch spread, rounds
    whose lines are all one class); decode-only kinds `dec-gE-cCTX` by the padded graph batch of the rank with the most
    requests (`--step-kinds-decode-edges`, the server's `--cudagraph-capture-sizes`) and its context bucket; mixed kinds
    `mix-dLO-HI-cCTX` by the ranks' median decode requests (`--step-kinds-mix-edges`) and the largest context (a Mix
    line's context is the rank's Decode lines' `avg_seq_len` interpolated in time, from Decode lines within
    `--step-kinds-context-age-s`, default 300 s); with `--step-kinds-split-extend` a mixed kind's name also ends in
    `-xall` (every rank extends) or `-xpart` (some rank only decodes: a prefill policy that lets each rank extend when
    it has a prompt, such as the prefill-delay gate off, leaves the light ranks decoding beside the others' chunks), and
    each mixed kind gives the count of extending ranks, per busiest-first position the share of its rounds in which that
    position extends, and in the spec `extend_ranks` (the median count) and `extend_by_rank` (the positions that extend
    most often, 1, beside the decode-only ones, 0), which `step_proxy.py` drives;
  - per class and kind: rounds, share of rank time, step ms p10/median/p90/mean, decode requests per rank (and on the
    busiest rank), their context, verify rows (`--verify-rows`, 6 for DSpark 5), prompt tokens computed per rank-step
    (`#new-token` less the verify rows) and prefill requests (`#new-seq`), running and queue; with
    `--step-kinds-spans otlp-traces.jsonl` the prompt length and prefix-cache share of the requests each kind prefilled
    (a span's `scheduled` follows the dispatch of the round that takes its first chunk); the window's finished requests;
  - the smallest set of kinds covering `--step-kinds-coverage` (default 0.95) of rank time, largest first, and each
    third of the window's class and kind shares (stability); the other `--log`s give their shares of the first's kinds;
  - a mixed kind's decode-row share of its step: the log model (prompt tokens at the window's prompt-only full-budget
    round cost per token); with `--step-kinds-trace` (`kernel_components.py --trace` JSON of a traced run of the same
    build and load, or a `step-proxy-spec/1` file whose recorded `trace_mix_split` is reused as is, for a spec
    regenerated after the kernel traces are gone) the trace's part model (`trace_decode_share`: per-request parts at the decode-only step's ms scaled
    by decode requests, the other parts by the decode rows' share of the round's rows), the decode-row-only kernels'
    share and kernel_components' attribution (a decode-only step's parts, the upper end);
  - `--step-kinds-shapes` adds, per class (decode, mixed), the shapes each attention-DP rank's kernels see weighted by
    time (`STEP_SHAPES_RULE`: each rank-round weighs its round's ms): the rank's rows (decode requests, `--verify-rows`
    query tokens each), the graph rows (the round's DP maximum, which every rank replays with DP-local graphs off), the
    context (Decode line `avg_seq_len`), the rank's KV tokens, and for mixed rounds the rank's prompt tokens, the
    round's largest rank's prompt tokens and `#cached-token`; each as weighted p10 / p25 / p50 / p75 / p90 / p99, mean
    and max, a histogram of time shares, and the rows x context cells largest first (the representative shapes of a
    kernel suite); in the JSON as `shapes` per run; `--step-kinds-shapes-row-edges E1,E2,...` (requests a rank,
    strictly ascending) replaces the rows and graph rows histograms' edges, so a band around each row count a kernel
    bench times (graph rows x verify rows = its GEMM M) reads that shape's share of the class's time directly
    (r2-kprep: bands around the decode GEMM rows of DEP8 C=1024's single-GPU kernel window); `graph_rows_rounds_hist`
    beside it counts each round once (the share of the class's rounds a bin holds: the weight of a cost in ms a round);
  - `--step-kinds-spec OUT` writes the first `--log`'s `step-proxy-spec/1` JSON (`--spec-commit`, `--spec-configuration`
    FILE, `--spec-chunk-tokens`, `--spec-acceptance`, `--spec-layout`, `--spec-point NAME=SHA256SUMS` per `--log`;
    `--spec-recipe-env RECIPE_X=V`, repeatable, records as `recipe_env` the recipe variables the run set beyond its
    configuration's, e.g. a gate turned off, which a proxy run of the spec must set too);
    `--step-kinds-request-sample N` lists in each kind with request spans up to N of its prefilled requests' [prompt,
    cached] pairs in scheduling order (`prefill_request_sample`), which `step_proxy.py`'s stream draws;
    `--step-kinds-finished-fallback` gives a kind without request spans the window's finished requests' prompt length
    and prefix hit share, and one without a decode context (no Decode line) their median prompt, each with its source
    named (a run without spans or Decode lines, such as the collapsed DEP8 baseline, whose kinds a proxy can then drive);
    a spec whose mixed or prefill kind still has no prompt length or prefix hit share (no spans, and no fallback or no
    finished request in the window) is refused, exit 2, nothing written (`step_proxy.py`'s `PROMPT_RULE`; its `plan`
    and `drive` refuse such a kind of an older spec too, while `measure`, `estimate` and `scale` read it as before).
  Above interval 1 a logged round's gap can hold unlogged decode-only rounds (rounds x median step per class is printed).
  Tests `test_step_kinds_*` on `fixtures/step-kinds/` (a cut of two ranks' lines and one span) and synthetic lines.
- `--predict-intvty` (with `--step-table`) predicts an AgentX run's median and P90 interactivity
  (InferenceX's: 1 / the percentile of per-request ITL) from the step table and the achieved acceptance A
  (`clean_all` accepted tokens per round), over the requests of `--intvty-export` (default the run's
  `--window-from-aiperf` export; give the full run's export when the window is a shortened one). A request
  of OSL tokens decodes OSL - 1 tokens in ceil((OSL - 1) / A) rounds of the batch-1 step of its context
  bucket (ISL + OSL/2; a bin with at least 3 clean gaps, else `clean_all`); the `+overlap` prediction
  weights in the batch-2 step by the fraction of the request's decode interval another request was in
  flight (AgentX subagents at C=1). It prints the predictions beside the export's own ITL percentiles,
  per agent depth the median ITL and mean overlap, and the decode-token share by context;
  `intvty_prediction` in `--out-json`. A window without batch-2 rounds gives no batch-2 bins (the `+overlap`
  term then takes `clean_all`'s step for batch 2); it does not see transient slowdowns.
- `--decode-contexts PROFILE_EXPORT_JSONL [--decode-context-quantiles N]` (alone, no server log) prints the
  context-length distribution of an AIPerf export's decode request-steps (`decode_context_quantiles`): each
  profiling-phase request without error and with OSL >= 2 decodes at contexts ISL .. ISL + OSL, weighted by OSL
  (request-steps at a constant acceptance) and spread evenly over that range (at most 64 points a request); JSON
  with the requests, decode tokens, weighted mean, p10 / p50 / p90 / p99 / max and N representative contexts (the
  weighted quantiles at (k + 0.5) / N), also to `--out-json`. Test `test_decode_context_quantiles_weights_requests_by_osl`.
- `--predict` models a closed-loop benchmark (R requests of L/O tokens at concurrency C) from prefill and
  decode measurements (`--prefill NAME=` an amd-tracking matrix `--prefill-summary` `benchmark.json`,
  `--tpot NAME=CFG:` a number or `CSV@POINT` of a `report_retained_kv.py --repetitions-only` table) and
  swaps measured terms between configurations.
- `--chunk-model` fits a chunk-time line t(x) = a + b x (`--chunk-fit NAME=JSON[,JSON]`, with its fixed
  share a/t(x) and its [min, max] over repetitions, or a stated `--chunk-line NAME=A_MS:B_US`) and
  what-ifs chunk size and placement (`--chunk-scenario NAME=LINE:CHUNK:GROUPS[:DECODE]` per
  `--concurrency-list` C).
- `--point-table JSON...` with `--decode-log-interval N` tabulates this tool's JSON per run: the busiest
  rank's chunks x median chunk ms, the full-batch decode round (Decode-line gap / N, upper median over
  ranks) and the largest `prefill_to_decode_gap_s`.
- `--gap-table REF=JSON[,PRESSURE_JSON] --gap-table X=JSON[,PRESSURE_JSON] ...` is the gap table at one load:
  one-run decompositions of this tool (any `--engine`, e.g. SGLang as REF and TokenSpeed as X), with
  `batch_log.py pressure --json` of the same log and window, side by side per part (time and window share
  per DP rank, prefill and decode rounds, tokens and round ms, the mean round over all rounds
  (`mean_round_ms`, window / (Prefill/Mix + decode-only rounds)); for TokenSpeed at `--decode-log-interval`
  above 1, `decode_round_ms` is a lower bound (the unlogged decode-only rounds' time is in `unattributed_s`) and
  `decode_round_ms_upper` the upper, decode and unattributed time over the decode-only rounds; running batch, queue, KV use, prefix-cache
  share, acceptance), X / REF, the decode step ms at a running batch both have clean Decode-line steps for,
  each interval fit's decode round at REF's median running batch, and the time part whose window share
  exceeds REF's most (`largest_excess`, in seconds per rank of X's window). Each side's `parts_source` says
  how its engine gives each part (`--parts-table`). One label tabulates one engine alone (vLLM: Prometheus
  parts only, step records as approximate rounds). Every pair also gets the rate parts all three engines give
  (all rounds per rank per second, mean round, tokens per round, round ms per running request, computed prefill
  and generation tokens per second per rank) with each one's excess over REF in seconds per serving hour per rank
  (`3600 x (1 - X / REF)`, for a time `3600 x (1 - REF / X)`), ranked (`rate_excess`); a TokenSpeed side at
  `--decode-log-interval` > 1 takes its generation tokens from `--gap-generation LABEL=AGGREGATE_JSON` (the
  InferenceX aggregate's `server_metrics.tokens.generation_total`), since its Decode lines carry only the
  decode-only rounds' tokens. A side's acceptance is its lines' mean unless `--gap-acceptance LABEL=A` gives
  another record's, e.g. the server counters through `manage_server.py infx-acceptance` (`acceptance_source`;
  the lines' mean stays as `acceptance_lines`). A TokenSpeed window under an attention-DP gate (14/14 at a 32k
  step: a Mix round about every 15) has few Mix -> Mix gaps, so the default chunk median bounds each Mix round's
  prefill at a few ms and counts the rest as decode; decompose it with `--decode-log-interval 1
  --prefill-rounds-from-lines` (`PREFILL_ROUNDS_FROM_LINES_RULE`: a Prefill/Mix round's time is the rank's gap
  after the next line, the overlap scheduler's one-round lag `batch_log.ROUND_LAG`, booked whole as prefill with
  its resident decode rows, as `batch_log.py gate` counts rounds; `--step-table`'s prefill rounds with decode
  resident follow it; the record's `prefill_round_rule`).
- `--accept-split REF=BENCHMARK_JSON --accept-split X=BENCHMARK_JSON ...` splits each run's mean latency
  gap to REF, per point paired by phase and concurrency, into a TTFT part and a decode part (median
  [min, max] of the per-repetition differences); with `--accept-decompose LABEL=JSON`,
  `--decode-log-interval N` and per-request acceptance (`--accept-requests LABEL=JSONL` from amd-tracking
  `evalscope_degeneracy.py --requests`, optionally `--accept-server-log LABEL=LOG`) the decode part splits
  further into decode-step, DSpark-acceptance and other parts, with the acceptance taken as the harmonic
  mean of per-request values from one source for both sides of a pair (see the module docstring for the
  formulas).

### Reference engines (`--engine sglang|vllm|atom`, `engine_logs.py`)

The breakdown above reads TokenSpeed's batch lines. `--engine` (default `tokenspeed`) reads a vLLM or
SGLang server's records instead, over the same `--window-from-aiperf` window and per DP rank; `--server-metrics
server_metrics_export.json` (AIPerf's scrapes of the engine's `/metrics`, beside `profile_export.jsonl`; with a router
and the engine both scraped, the engine's endpoint is read, `--metrics-endpoint SUBSTR` picks another) or
`--metrics-snapshot FIRST,LAST` (two `/metrics` text snapshots) adds the Prometheus parts (`server_metrics`), and every
run carries `parts`: per part how the engine's records give it. Naive local log times take `--log-utc-offset=+HH:MM`
(write a negative one as `--log-utc-offset=-05:00`). Without it, `e2e_decompose.py` and every `batch_log.py` mode read
the server's time zone from its run record (`--run-record RUN_JSON`, else the `run.json` or `server.json` beside the
(first) log: `serving/manage_server.py` records `server_time_zone`, the server's `TZ` name and UTC offset) and read
TokenSpeed's, SGLang's and vLLM's naive log times in it (stderr names the record); a record without it (runs
before that field) leaves this process's TZ.

- `--engine sglang --decode-log-interval N` (SGLang's `--decode-log-interval`, default 40): SGLang's `Prefill batch, ` /
  `Decode batch, ` lines become the same events (DP rank from the `DPn` prefix; `accept len` is `avg_accept_len`,
  `#full token / #running-req` the context) and run through `decompose`, `--step-table` and the `batch_log.py` modes
  (`--engine sglang`: `dp-spread`, `line-gaps`, `round-sizes`, `interval-fit`, `dp-transitions`, `pressure`, which adds
  `kv_token_usage` from `full token usage`). `batch_log.py pressure --engine vllm [--log-year Y]` reads vLLM's periodic
  stats lines instead (`vllm_pressure`: per window and engine, running and waiting requests, GPU KV cache use, mean
  prefix-cache hit rate and throughputs, `engine_logs.vllm_log_summary`), the reference engines' server state over the
  bins of `serving/agentx_probe.py settle --windows-out`. SGLang stamps whole seconds: a Prefill line's `input throughput` is its
  `#new-token` over the time since the rank's previous Prefill line, so Prefill-line times are chained and anchored to
  the stamps to about a millisecond (`time_refinement`: chains and the widest offset interval per rank); a Decode
  line's time is the previous one's plus `N x mean #running-req of the two lines x accept len / gen throughput`
  (exact only when the batch held still), clamped to its own second and between the Prefill lines around it. SGLang counts decode rounds only,
  so `interval-fit` takes `count_rule` `sglang` (an interval holds N decode rounds plus the rank's own prefill rounds;
  N - q are pure decode when q peer prefill rounds fall in it). `metrics_check` sets the log's prefill lines, decode
  rounds and prefill + decode time beside the scheduler's counters (`cuda_graph_passes`, `scheduler_stage_seconds`).
  Exact: serve with `--decode-log-interval 1` (toolkit recipe `RECIPE_DECODE_LOG_INTERVAL=1`) and decompose at 1.
- `--engine vllm`: vLLM writes no per-round line. Per DP rank (`engine` label) the Prometheus parts give prefill
  (computed), prefix-cached and external (KV-offload) prompt tokens, decode tokens, step records and tokens per record
  (`iteration_tokens_total`), running / waiting / KV gauges, queue time and the per-request prefill and decode time
  sums; the stats lines (`Avg prompt throughput` per engine, or the Rust frontend's sum over engines) are summarized
  in `log_stats`. `prefill_time_s`, `decode_time_s` and `idle_s` are `None`; `setting_for_missing` names what would
  give them.
- `--engine atom [--log-date YYYY-MM-DD]`: ATOM writes no per-round line. `log_steps` is `batch_log.py atom-steps`'s per
  DP engine over the window, and with `--server-metrics` `step_makeup` its `step-makeup --engine atom` per DP rank
  (`dp_rank` label); per rank `ranks` joins them (forwards by kind, prompt tokens, rows, device time with the timer, the
  lines' forwards and loop time, and dummy forwards a second as the lines' rate less the histograms'). `prefill_time_s`,
  `decode_time_s` and `idle_s` are `None`; `setting_for_missing` names the toolkit recipe's opt-ins
  (`RECIPE_THROUGHPUT_LOG_STEPS=1`, `RECIPE_LOG_MORE=on`, `RECIPE_DEVICE_TIMER=on`). `--parts-table` has an ATOM column.

```bash
python3 e2e_decompose.py --engine sglang --log RUN/server.stderr.log --log-utc-offset=-05:00 --decode-log-interval 40 \
  --window-from-aiperf RUN/CLIENT/result/aiperf_artifacts/profile_export.jsonl \
  --server-metrics RUN/CLIENT/result/aiperf_artifacts/server_metrics_export.json --step-table --out-json sglang.json
python3 e2e_decompose.py --engine vllm --log RUN/server.stderr.log --log-utc-offset=-05:00 \
  --window-from-aiperf RUN/CLIENT/result/aiperf_artifacts/profile_export.jsonl \
  --server-metrics RUN/CLIENT/result/aiperf_artifacts/server_metrics_export.json --out-json vllm.json
python3 e2e_decompose.py --parts-table
```

Tests: `test_engine_logs.py`, on fixtures cut from two reference smoke runs (`fixtures/engine-logs/README.md`).

Comparing configurations (ratios with a range-overlap verdict) is `../../numerics/range_compare.py`
over the summary tables these tools write (`decide.py` for a per-point verdict with flags); output degeneracy of any of their outputs is amd-tracking's
`skills/inference_engine/benchmark/scripts/evalscope_degeneracy.py --input LABEL=PATH`.
Tests (CPU, synthetic logs from `log_fixtures.py`): `test_batch_log.py`, `test_e2e_decompose.py`, `test_engine_logs.py`, `test_decide.py`, `test_claim_run.py` (a fake host: no GPU, queue or server), `sustained/test_sustained.py`,
`correctness/test_correctness.py`, `correctness/test_eval_agreement.py`.

Requirements: the model directory in `MODEL` (or `--tokenizer`), a client Python with `aiohttp`,
`numpy` and `transformers` (an EvalScope virtual environment has them), for
`sustained/` the `evalscope` executable in `EVALSCOPE`, and a checkout of
[lightseekorg/amd-tracking](https://github.com/lightseekorg/amd-tracking) in `AT`: servers are
started, guarded and stopped with its `manage_server.py`, which waits for the GPU set to be idle.

Prefill points from the server log of an amd-tracking matrix run (one wave per point):

```bash
python3 batch_log.py prefill server.stderr.log --benchmark-json RUN/tokenspeed/benchmark.json \
  --chunk-cost --tail --out-json prefill-log.json
```

### `step_proxy.py`

The step-kind proxy of a full serving run. A `step-proxy-spec/1` file (the characterization of a full run; schema in
the file's `SPEC_KEYS`/`KIND_KEYS`) lists the run's step kinds: per kind its type (`mixed`: decode rows beside a
prompt chunk, `decode`, `prefill`), share of rank time, decode requests per attention-DP rank and their context,
prompt tokens per round, prompt length and prefix-hit share of the prompts it prefills, and its measured step time.
The ranks step in lockstep, so a round lasts as long as its busiest rank: a kind's optional `decode_requests_by_rank`
(written by `e2e_decompose.py --step-kinds`: per position the median over the kind's rounds of the i-th busiest rank's
decode requests) puts entry i on rank i (`kind_decode_by_rank`), and a mixed rank's prompt target is the round's
token budget less its own verify rows; without it every rank gets `decode_requests_per_rank`. `scale` resamples the
profile to another rank count (busiest and least busy kept). A mixed kind's optional `extend_by_rank` (written by
`e2e_decompose.py --step-kinds-split-extend`, in the same busiest-first order) marks the ranks that carry a prompt chunk
(1) and those that only decode (0) (`kind_extend_by_rank`): drive starts the kind's stream on the extending ranks only,
and a round matches when its rank writes its own line (Mix or Decode) and exactly `extend_ranks` ranks extend.
`fixtures/step-proxy/provisional-dep8-spec.json` is a provisional DEP8 spec (TokenSpeed `8ff75853`, C=1024; its
`provisional` field says where its numbers come from), the tests' input.

- `drive --spec SPEC --out DIR --tokenizer CKPT (--corpus PATH | --bank agentx)` runs as a measured client of `manage_server.py run`
  (`SERVER_BASE_URL`, `MANAGE_SERVER_STATE_FILE`'s `stderr_log`), against a server started with the full run's
  configuration and `RECIPE_DECODE_LOG_INTERVAL=1`, phases in `DIR/phases.json`, result in `DIR/proxy.json`
  (`--kinds NAME,NAME` drives only those kinds, e.g. one held long under a kernel trace; `--profile-activities A,B
  --profile-dir DIR` posts `/start_profile` with those activities and `output_dir` DIR once the fill is done and
  `/stop_profile` after the last kind, on every exit, setup phases `profile:start`/`profile:stop`, so a profile covers
  the ramps and held kinds and not the fill, e.g. `EXPERT_LOAD` on a server with
  `--expert-distribution-recorder-mode stat`, one `*.expert-load.pt` a rank; the calls are `serving/server_profile.py`'s,
  which `manage_server.py run --server-profile` posts around a measured client):
  - route: TokenSpeed's recipes with `RECIPE_SESSION_AFFINITY=correlation-id` start SMG with `--grouped-dp-sticky
    hash --routing-key-headers x-correlation-id` (one ID, one rank); probe requests find one ID per rank by the rank
    whose batch line each probe made;
  - fill: every distinct prompt once with `max_tokens` 1, so the prefix cache holds it: each group's decode requests
    (one distinct prompt each: the sparse attention and the CSA2 indexer read every request's own KV pages, and shared
    pages could be cache-resident and faster than the full run) and each mixed/prefill kind's per-rank prefix of
    hit x prompt tokens. Kinds whose decode context is within `--context-tol` (0.10) share a group, sized per rank by
    its largest kind there (`plan`; `plan SPEC` also prints `time_estimate`: per kind establish and hold at the spec's
    median step, `--min-rounds` 200, `--min-hold-seconds` 20, `--max-hold-seconds` 90, and the busiest rank's fill at
    `--fill-tokens-per-s`, default the spec's prompt-only full-budget round; `plan --prefill-gate --gate-interval N`,
    as drive's `--prefill-gate` on a server with `--prefill-attempt-interval N`, counts one round in N + 1 for a mixed or
    prefill kind, `GATE_ESTIMATE_RULE`: its establish and hold take, per matched round, its own median step plus N held
    decode-only rounds at `--gate-held-step-ms`, default `gate_held_step`, the spec's decode kind nearest in decode
    requests and context, before the `--max-hold-seconds` cap, each such kind's entry with its `gate` cycle and
    `matched_rounds_at_max_hold`; without the options the plan is byte-identical);
  - per group, ramp: its decode requests streamed (`ignore_eos`, temperature 0) on the filled prompts (prefix hits);
    per kind, largest decode count first: on each rank the extra requests cancelled (stream closed) or missing ones
    added from the group's filled prompts, the kind's prompt stream
    started (`--stream-inflight` 4 a rank, `max_tokens` 1; `--stream-inflight auto`: per kind and rank as many as
    queue the kind's prompt target, `stream_inflight_by_rank`: ceil(P / u) + 1 when the target P fills the round, P / u
    rounded otherwise, u a request's computed tokens; `plan SPEC --stream-inflight N|auto` prints what each queues,
    `stream_admission`; with the kind's `prefill_request_sample`, unless
    `--stream-median`, each request draws a [prompt, cached] entry: the first `cached` tokens of its rank's stream base,
    filled once, and a distinct rest, so prompt chunks run at the full run's spread of positions, cold prompts from 0;
    else each is the rank's cached prefix of hit x the median prompt plus a distinct suffix),
    establish (the last `--establish-rounds` rounds of every rank match; `--round-budget N` when the served chunk
    differs from the spec's: a mixed rank's prompt target is N less its verify rows, recorded for `measure`) and hold (`--min-rounds` 200 matched rounds a
    rank and `--min-hold-seconds` 20, or `--max-hold-seconds` 90): the kind's window. `--prefill-gate`, for a server
    running the prefill-delay gate (`--prefill-attempt-interval N`, e.g. DEP8 C=1024's gate 16 with
    `--prefill-single-round`, prompts admitted on one round in N + 1): a mixed or prefill kind's establish, hold and
    `measure` leave out the rounds in which no rank extends (`gate_held`, counted as `gate_held_rounds`), so the kind
    is its prompt-carrying rounds, as `e2e_decompose.py --step-kinds` counts a gated hour's; without it such a kind
    never establishes (TokenSpeed `main` 2e9b2d76 at DEP8 C=1024, 16 rounds in 17 `line-Decode`).
  - Prompts: a bracketed key line (unique: every prompt's first page differs) and tokens of the token bank decoded to
    text. `--bank source` (default): one slice of the `--corpus` files' text encoded once with the checkpoint's
    `tokenizer.json`. `--bank agentx`: what an AgentX load sends, since expert routing depends on content: the tool
    pool of AIPerf's coding corpus (agentx-harness, InferenceX's AgentX client, whose cc-traces-weka loaders register
    `default_prompt_corpus: coding`), built with the checkpoint's tokenizer (`--bank-seed` 0), composed as AIPerf
    composes a trace prompt from its hash blocks: `--bank-block-tokens` 64 a block, each the block-separation token
    (BOS) and pool tokens from a key-picked offset (`agentx_pool`, `compose_blocks`; needs agentx-harness importable).
- `measure --spec SPEC --log LOG (--phases PHASES | --window KIND=START,END ... [--round-budget N] [--prefill-gate]
  [--establish-rounds N]) [--run-json RUN_JSON] [--lease-record DIR] [--lag 1]` (`--establish-rounds N`: also
  `established_utc`, when drive's establish rule first held over the window, a replay of an establish phase): per kind
  window, every rank's rounds (`batch_log.round_rows`, timed by `batch_log.dp_rounds` at `ROUND_LAG` 1 as
  `e2e_decompose.py --step-kinds` times the spec's kinds, so the first round of a kind is not given the previous
  kind's time) checked against the kind (`round_matches`, `TOLERANCES`: line kind; decode
  rows within max(2, 10 %); prompt tokens within 25 % on mixed/prefill rounds; the Decode lines' context within 15 %;
  every other rank in a Mix (Prefill) round with it, or no other rank prefilling beside a decode round; a kind with
  `extend_by_rank`: the rank's own line and exactly its extending ranks in the round), the step time
  p10/median/p90/mean over the matched rounds of all ranks, the matched fraction per rank, the composition achieved and
  each phase's wall time (with the lease wait and the server load from the job's records).
- `estimate --spec SPEC (--before P.json ... --after P.json ... | --speedup KIND=S ...) [--touches KIND ...]`:
  1 / (1 - sum over touched kinds of share x (1 - 1/s)), s = before / after step time (median over a side's runs);
  with repetitions a range from the slowest-before/fastest-after combinations. Test `test_estimate_worked_example`.

Every TokenSpeed DEP round runs the Petit token exchange across all EP ranks in lockstep, so a kind's step time is the
full layout's only on the full layout; `scale` gives a screen of per-rank work on fewer GPUs. Tests:
`test_step_proxy.py` (the driver end to end against a fake attention-DP server, with and without a profile around
the ramps and kinds; the agentx bank's block composition with a stand-in pool) and `test_batch_log.py` (`rounds`).

For offline AgentX forecasts, e2e_decompose.ServiceClock.from_point(point, engine, ranks, width, tol_s, horizon_s) uses batch_log.joint_point and retains starts before the horizon from profile start. Engine T uses dispatch time at the overlap lag plus the next gap. Engine V uses earliest start plus mean indexed elapsed time. The nearest prompt result after the simulated start is a candidate first output, followed by consecutive rounds. A missing final interval stays unknown. audit() compares attempted advances with all logged rows and predicted prompt completions with chunk counts per round, ignoring rank. These are checks of necessary capacity only. See serving/README.md for service_replay.

For a sensitivity on the same joint-work cells, call batch_log.service_prices(hours, reference, rt, ranks, forced, mixed_minimum=10). Map each label to joint_point(...)[1], list the reference labels, and pass the request_times --json document for the same points. It applies each reference's row-weighted mean interval to each other run's covered rows only. Decode cells match total and peak rows. Mixed cells use the joint-work default bins. Fixed changes decode alone, responsive allows the prompt share of row-time to scale proportionally, and both also substitutes the coarse mixed match with prompt load fixed. All three condition on measured client terms and hold the ratio of P90 latency to pooled latency fixed. These elapsed intervals include waits. No request allocation or equal-device-work conclusion follows.

Pass reserve=True to ServiceClock.from_point for a second placement test. In simulated issue order it moves to the first prompt round at or after the original choice whose dispatch does not predate the client start and with room for one terminal chunk and every subsequent advance through the observed prefix. A later simulated issue cannot displace an earlier reservation. The displaced count includes requests for which no slot remains. This is an optimistic aggregate constraint. It makes no allowance for other chunks, discarded rows, rank assignment or the delay to reach the engine.

For vLLM, call `_request_device.vllm_population(batch_log, events_path, new_sqlite_connection, windows_ns)` with the same primary directory and request-work windows. Use only with the matching validated join. Order `transition` by rank, primary sequence and position. Each row reports the population after the indicated logical operation. A selection moves a key from pending to active, preemption moves it back, and a terminal result or abort releases it. Positions break ties in stored list order and have no separate clock. For add, select and prompt chunks, `n` is prompt length, replay start and scheduled tokens respectively. For selection, chunk and release, `detail` holds the cache tuple, context and reason. Join `plan(dp,b)` to the primary schedule sequence for the observed populations before scheduling, including overlapping queues, and `policy(dp,seq)` to the core sidecar for hold decisions. Absent plans have no row. `abort_queue` expands each observed abort enqueue or dequeue by list position. Keep null and repeated keys. Only pair a unique event of each kind on (dp,k) with a confirmed terminal release. The operation is inside [lo,hi] in monotonic ns and the intervals may overlap. Neither logical population nor a slot allocation call measures physical KV residency.

### Replaying local admissions

Use the same `limits` for extraction, validation and simulation. For example, `limits = e2e_decompose.RankLimits(ranks=8, width=6, slots=160, budget=32768, chunk=8192, window=128)` supplies the rank count, verification width, simultaneous requests, token budget, per-request chunk cap and TokenSpeed final window. These readers require eight ranks and six verification positions. vLLM ignores the TokenSpeed window.

After the device and link checks, call `e2e_decompose.rank_observations(engine, database, links, credits, path, limits=limits)` with T or V, immutable SQLite and JSONL inputs and a new output path. Requires orjson. Keep the verified input hashes. Each local calendar row gives the observed index, agreement entry (T) or schedule record (V), commit or update end, decode rows, prompt tokens and chunks. Times are monotonic ns. Requests use profile credits, registration or add, and the manager receipt. A missing launch stays missing. The request's first use and chunks are checks against retained launches.

`rank_check(orjson.loads(path.read_bytes()), limits=limits)` holds admissions, prompt costs, advance counts and trailing work fixed and predicts placement. Only ranks with observed prompt work can open there. Continue partial prompts before new arrivals, tie-break equal times by local key and budget six inputs per decoding row. A decode occupies consecutive indices including trailing dispatches. Count limits are configured maxima, independent of the recorded occupancy. Inspect both extra and vacant rows. An exact reconstruction would require zero of each. Agreement and schedule times bound selection and cannot identify the actual choice. The test does not recover routing, cache replacement, delivery or missing worker records.

On TokenSpeed the first hit must fund replay and at least one new token. A split leaves the final 128 new tokens together, following the scheduler’s PrefillChunkTokens. When no new token fits, defer that request and try the next. An allocated partial stops fused serial selection unless the budget before allocation strictly exceeded the active per-request cap (8192). A lone request has no cap. Revisit residents in original submission order (registration time, local key), even when a later cold prompt started first. To disable only window and replay protection use `rank_check(data, limits=dataclasses.replace(limits, window=0))`.

TokenSpeed observations require contiguous complete groups across sending, grace and cancellation wait. Keep every peer including idle launches before the first local prompt. The audit compares the entire sequence of (index, key, input count) in runner order, rotating complete prompts ahead of incomplete ones. `same_order` counts matches by position and `order_exact` requires equal sequences and lengths. An inversion is a first index strictly below the largest earlier submission’s first index on that rank. `same_inverted_first` requires the same inverted key and first index. Regenerate observations for these checks, as older files lack the runner order. The vLLM reader retains sparse support.

For uninstrumented hours use `rank_rounds(point, engine, limits, horizon=3640)`. Only the profile origin from the phase log and local dispatch lines or indexed timers enter these arrays. Each local line is a T opportunity, with the dispatch two lines later as the completion proxy. A vLLM timer supplies start and end. Neither start is a scheduler decision. Use only with every dispatch logged, strict timer alignment and the documented overlap. The arrays carry no client results.

For a stricter support test, `service_prices(..., rank_vectors=True)` matches the complete sorted list of local (decode rows, prompt inputs) pairs in both classes. Use `mixed_minimum=1` for any shared shape. This still leaves context, cache state and operation choice uncontrolled. Zero support means no price on the missing work.

The paired trace reader accepts finalized request-work databases with either the original untyped launch index or the integer declaration. Group and launch indices must be stored as integers. Only unindexed startup and empty dispatches can have a null launch index. They cannot match a group. The reader checks both before using the index on (i, dp) to look up peers. No migration or temporary replacement view is needed.

For the frequency and rank balance of shared cells pass `detail=True` to `service_prices`. Each side reports rounds, summed elapsed ms, local row and prompt totals, and sums of per-round maxima. The extra `shared_response` sensitivity lets only the shared mixed row-ms fraction respond to the decode change. With no shared mixed cells it equals fixed. The existing `responsive` mode extrapolates to all mixed intervals. Neither response is an observed change in the client or in device cost.

### Checking prompt permissions on a fixed diagnostic

Start from the validated `rank_observations` data above. For vLLM use `modes, audit = _request_device.vllm_permissions(batch_log, events, database, data, source, limits=limits, max_wait=3.0, ttft_weight=0.16, draft_slots=0)`. Supply the primary event directory with its device subdirectory, original request-work SQLite and served `vllm/v1/core/sched/dp_prefill_hold.py` as Paths. The reader only runs the pinned pure policy definitions. Set VLLM_HOLD_SOURCE to this file for the corresponding CPU test. Verify input checksums first. Keep all eight synchronized streams from startup, including updates after dummy steps. This checks the reason, shared hold and plan bit. It requires the same ordered rows and resets across peers. The primary consensus running bit is joined to each update by call ID, order and time. False resets after the update. Require matching entries to idle as a cross-check. Use only on unpaused single-prompt generation where computed positions below prompt length distinguish running partials. Local modes are allow, defer (skip residents and stop at the first waiting head with more than one input including prefix replay), and dummy (no plan).

For TokenSpeed use `modes, audit = e2e_decompose.tokenspeed_groups(data, limits=limits)`. Any extension proves the group passed, including on empty peers. Zero extensions across the group leave the vote unknown. This sensitivity tests the same serial queue at proven openings only. It cannot reconstruct the previous gathered clocks, vote, local probe or pressure. Check empty_with_demand before interpreting the result. It counts empty locals with registered unfinished prompts at agreement entry, an upper bound on the selection time.

Pass `permissions=modes` to `rank_check` or to the fixed diagnostic `RankSubstitution.frozen` call in serving. Use fresh inputs for each run. Omit it for the legacy work-based comparison. No extra rounds or timestamps are created. Neither input supplies policy decisions under changed arrivals or placements.

### Ordered TokenSpeed cache replay

Build the request-device reader with `g++ -std=c++17 -O3 _request_cache.cpp -o "$OUT/reader"`. After checking the launch manifests, run it once per control PID. The arguments are PID, slots (both batch and resident limits), scheduled token budget, decode input width, long-prompt threshold and the two replayable windows in group order. For `RankLimits(ranks=8, width=6, slots=160, budget=32768, chunk=8192, window=128)` with group windows 128 and 2, use `"$OUT/reader" "$pid" 160 32768 6 8192 128 2 < "$events/cache-$pid.log" > "$OUT/$pid.rows"`. All arguments are required positive integers and must match the journal. Use the larger window as `limits.window` throughout the joins. A nonzero exit invalidates the entire output. Keep intermediate rows private and discard after joining.

This reader supports fused v1 journals with 256-token pages and four groups of block widths 64, 128, 64 and 2. Groups 0 and 3 replay. Groups 1 and 2 supply the two full-history masks. The opening must have zero extra prefix replay, KV page cap, snapshot capacity and retraction limit. Matching partial boundaries, retractions, clears and unknown events are refused.

The reader predicts at estimate and lookup entry using only submitted pages and earlier index mutations. It checks compressed availability masks, then observed hits and admissions. A page requires both offsets of group 1 and all four offsets of group 2. A strong count above one pins an indexed generation without hiding it. A reference decrement alone never deletes a key. The output has submission (s), admission (a), plan (p), batch (b), row (r), event counts (c) and final sequence (z). Admission fields after the local ID are first equal submission, estimate, predicted hit, prior submitted, prior proposed, ever published, live ignoring cap, group 1, group 2 and pinned hit positions in whole pages. Prior and proposed lengths are consecutive matching prefixes. Ever published ignores subsequent removals. None establishes availability under different admissions.

For an offline EXPERIMENT append `--retention` to the reader command above, with an immutable seekable log on stdin at offset zero. This replaces the private submission, admission and dispatch rows with aggregate counts. Do not pass this output to the join. The first pass finds the last actual matched acquisition per allocation generation. The second checks each admitted prefix's acquisitions in group order against its submitted pages and offsets, validates physical packing, and measures simultaneous demand after each change. This mode requires consecutive generations starting at one, a complete set of admissions, no moves and no pinned removals. As with the default reader, discard all output on failure.

The EXPERIMENT header gives four slots-per-parent values, four published generation counts with a reuse and four without, each in group order. The `future` row counts published generations through the instant before their last acquisition. The `indexed` row adds other indexed pins. The `held` row also includes live unpublished allocations, including replayable groups and temporary reservations. Each row gives the first peak sequence under perfect packing, packed parents, occupied parents for that same subset there, first peak sequence at recorded placement and its parent count. Then come seven four-group vectors at the packed peak. They give the demand itself, unpublished, future pinned, future idle, other pinned, idle after last reuse and idle never reused. Sum the separate ceilings of group demand divided by packing. This fixes generation identity and event order, permits free repacking, and predicts neither a new schedule nor a changed hit rate. Only `future` needs no assumption about retaining other owners or reservations. Regular event counts and final sequence follow.

After a successful reader run, use `cache = _request_device.tokenspeed_cache(batch_log, events, directory, limits=limits)` with the original events and the private reduction directory as Paths. This supports only full launches where every submission ran. It checks every row against its control dispatch and requires equal plan counts with aligned nonempty peers and consecutive active indices. Keep non-dispatch plans separate. For an unpaused fused launch with one gather per plan, `modes, audit = e2e_decompose.journal_permissions(cache, data, limits=limits)` checks final local permissions against the rank calendar. Pass these modes to rank_check or frozen. A false final bit on an otherwise proven opening means the local probe failed. In the supported fused geometry without storage transitions or retractions, pending demand with a proven below-watermark bound witnesses a closed group when all bits are false. Without such evidence all false stays unresolved. The replay offers only the witnessed final permissions. Pass hold_us for a diagnostic comparison of rank-zero agreement entries after a reset. Those timestamps follow the actual samples. Demand counts submitted prompts until their final chunk, abort or finish. It does not measure the gathered vote or its clock.

With the validated link file open in binary mode, `_request_device.cache_work(cache, links, limits=limits)` checks terminal hits and work, including cancellations and warmup. Each alternative replaces just the prefix in length minus hit plus replay. Respect the same window for every alternative. The full variant ignores the probe bound and counts invalid whole-prompt hits. These accounting differences do not simulate a changed schedule.

At each plan the cache reader bounds active Device parents by counting distinct parents with at least one non-index strong reference. Any live table entry must have such a reference. Other owners can raise this bound. It checks against occupied parents, records the peak per scheduler and counts possible pressure above 90%. Zero rules out a watermark veto in this layout. A positive count does not establish one. This cannot supply the leader clock or the gathered votes.
