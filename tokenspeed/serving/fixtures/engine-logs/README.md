# Reference-engine fixtures for test_engine_logs.py

Cut from two GPU smoke runs of the reference recipes (toolkit `serving/manage_server.py run --config
serving/config/deepseek-v4.1-flash/{agentic-sglang-dp2tp2-c64,agentic-vllm-dp2-umbp-c256}.json`, InferenceX AgentX
client, 600 s profile). Smoke data: they test parsing and arithmetic, never a reported number. Only the lines,
metrics and statistics the tests and the code paths they run read are kept.

| file | source (SHA-256 of the source file) | cut |
| --- | --- | --- |
| `sglang-dp2tp2-batch-lines.log` | `sglang-dp2tp2-c64/server.stderr.log` (`059c3c8318839b5e5eb5fd83e2a34208339c1a0478fa8727cd3269796d0c7790`) | `sed -n '2671,2744p'`: 01:03:00-01:03:16 local (UTC-05:00), both DP ranks' Prefill and Decode lines and two interleaved non-batch lines |
| `vllm-dp2-stats-lines.log` | `vllm-dp2-umbp-c256/server.stderr.log` (`390f90d95e1c69381acf00de94223d5ae7c047dbb7fd66593f8117c71a514c31`) | `sed -n '1056,1059p;1076,1077p;1631p'`: three Rust-frontend stats lines with their SpecDecoding lines and one other frontend line |
| `aiperf-server-metrics-sglang-dp2tp2.json` | `sglang-dp2tp2-c64/smoke-agentic-c64/result/aiperf_artifacts/server_metrics_export.json` (`860881e0037a71f5363d564752ca6d5a996c3871a4eb70f9da123ce0ac570aa9`) | `python3 cut_aiperf_export.py SOURCE sglang aiperf-server-metrics-sglang-dp2tp2.json` |
| `aiperf-server-metrics-vllm-dp2.json` | `vllm-dp2-umbp-c256/smoke-agentic-c256/result/aiperf_artifacts/server_metrics_export.json` (`a72bbdd65a482040e70c91c71792b94ea9ef256c6ad84f7eb7140b77ea62f093`) | `python3 cut_aiperf_export.py SOURCE vllm aiperf-server-metrics-vllm-dp2.json` |
| `aiperf-server-metrics-vllm-dep8-steps.json` | the kept point `r9-c-vllm-c1024` (vLLM DEP8 C=1024 AgentX hour, dsv41-mi355-c64-384 round 9) `aiperf/server_metrics_export.json` (`6ce0c8827bc894a273ca98eff3a4ad34a1128e0845caa68dcda3ee6edc7dd45b`) | `python3 cut_aiperf_export.py SOURCE vllm-steps aiperf-server-metrics-vllm-dep8-steps.json`: engines 0 and 1 of the metrics `engine_logs.vllm_step_makeup` reads, with the buckets of iteration tokens, computed prompt tokens, queue time and TTFT; `--check` gives every field of the two engines' rows equal to the full export's (95 of 95) |

| `aiperf-server-metrics-vllm-dep8-prefix.json` | the same `r9-c-vllm-c1024` export (`6ce0c8827bc894a273ca98eff3a4ad34a1128e0845caa68dcda3ee6edc7dd45b`) | `python3 cut_aiperf_export.py SOURCE vllm-prefix aiperf-server-metrics-vllm-dep8-prefix.json`: every engine's and endpoint's `vllm:prompt_tokens_by_source`, `vllm:prefix_cache_hits` and `vllm:prefix_cache_queries` (`batch_log.py prefix-share --engine vllm`); `--check` gives 51 of 51 fields equal to the full export's |
| `aiperf-vllm-dep8-theoretical.log` | that point's `aiperf/aiperf.log` (`135ea2dab3a92aeb7037fc7eca7113d8432ec2cfff5ec75671c5ec9dcbb472af`) | `sed -n '1212p;2597p'`: the first and the last of its 122 `theoretical_prefix_cache_hit=` lines (96.2 %, 96.8 %), the last being the one `batch_log.aiperf_theoretical` reads |

`cut_aiperf_export.py` keeps of an AIPerf export the profiling phase's time range, the client's target URL and, of each
metric the tests read (one per reader path: counters, a histogram with and one without buckets, a gauge, a global
histogram), every scraped endpoint's series with only the statistics `engine_logs.metric_parts` reads (counter
`total`; histogram `count`, `sum`; gauge `avg`, `p50`, `p90`, `max`) and the buckets of `vllm:iteration_tokens_total`
(its `share_le_*`). Both vLLM endpoints (router 32300, engine 32301) stay, for the endpoint rule.
`cut_aiperf_export.py --check CUT FULL ENGINE` sets `engine_logs.metric_parts` and the endpoint choice on a cut beside
the full export: on these cuts every field they give (those the tests assert among them) equals the full export's.

`cut_aiperf_export.py --records SOURCE OUT N` cuts an AIPerf `profile_export.jsonl` instead: every Nth record and every
record with an error or without an input length, with only the fields InferenceX's request metrics read; its
fixtures are `serving/fixtures/agentx-probe/` (README there). `cut_aiperf_export.py --sessions SOURCE OUT ID[,ID...]` keeps every record of the sessions
(`x_correlation_id`) listed, every phase, with those fields and `x_correlation_id`; its fixture is
`serving/fixtures/request-times/` (README there).

ATOM fixtures for `test_engine_logs.py` `test_atom_*`, written by hand from ATOM 55f811b4's formats (the runtime of
`rocm/atom-dev:nightly_202612050750@sha256:926389878ea2f309ad10158597e9ae7d3a394a426f80724247a4e4b1d687d8b0`, `/app/ATOM`)
and AIPerf 1.0.14's export model; no ATOM run had been kept when they were written. Synthetic values: they test parsing
and arithmetic, never a reported number.

| file | format source | content |
| --- | --- | --- |
| `atom-dp2-status-logmore.log` | `atom/model_engine/engine_stats.py` `maybe_log_throughput` (the line, `step S:` with `--throughput-log-interval-steps`) and `atom/utils/__init__.py` `getLogger` with `ATOM_LOG_MORE=1` (header `[atom INFO] YYYY-MM-DD HH:MM:SS.<ms> - <process>:<pid> - <file>:<line> - <function>`, unpadded integer milliseconds, the message on the next line) | two DP engines, forwards 100-105 at one line a forward (engine 0: two prompt-carrying, two decode-only, one empty; engine 1 decode-only), an `[MTP Stats Interval]` record and a uvicorn access line between them |
| `atom-dp2-status-default.log` | the same line in the default format `[atom HH:MM:SS] message` | two engines' 10 s lines across midnight, then engine 0's lines every 40 forwards in whole seconds |
| `aiperf-server-metrics-atom-dp2.json` | AIPerf 1.0.14 `common/models/server_metrics_models.py` `ServerMetricsExportData` (histogram `count`/`sum`/`avg` and cumulative `buckets`, counter `total`); names, labels and buckets of `atom/metrics/scheduler.py`, `metrics/gpu.py`, `metrics/exporter.py`, `metrics/histogram.py` | two DP ranks over a 400 s profiling phase: `atom:prefill_batch_tokens`, `atom:decode_batch_size`, the context histograms, `atom:prefill_request_tokens`, `atom:request_queue_time_seconds`, `atom:gpu_forward_seconds` (tp_rank 0), `atom:mtp_decode_steps` by `accepted_tokens`, `atom:mtp_accepted_tokens` and the engine counters |
| `aiperf-server-metrics-atom-store-dp2.json` | the same export model, with its `warmup_metrics` and both phases' spans; ATOM 55f811b4's `atom:scheduler_requests{state}`, `atom:requests_waiting` / `_parked_kv_load` / `_running`, `atom:time_to_first_token_seconds{streaming}`, `atom:dp_inflight_requests` / `dp_queued_prefill_tokens` / `dp_requests_routed` (label `rank`), the `atom:lmcache_*` Store counters and gauges, `atom:prefix_cache_{full,cached,offload}_tokens` and `atom:dp_share_cache_*` | two DP ranks over a 400 s profiling phase (100 s warm-up), values chosen so that each Little's-law part, the Store shares and the placement shares are round numbers (`test_atom_ttft_parts_little_and_store`) |
| `atom-dp2-store-lines.log` | lines of the r1-atom-hours ATOM C=512 hours' `server.stderr.log` (campaign dsv41-mi355-c256-1024-vs-vllm-atom): Mooncake 0.3.14's `client_service.cpp` lease expiry and `real_client.cpp` BatchGet failure, ATOM's Store load failure and prefill fallback, abandoned saves and the Engram mlock lines | two lease expiries and BatchGet failures, one Store load failure with two prefill fallbacks, two abandoned-save lines (1 + 5 saves), and from the r1-atom-hours `atom-c512-h2` hour one `TRANSFER_FAIL` line, one quarantined-slots line and two taint-marker lines; one mlock refusal, one page-locked line and one unrelated line |
