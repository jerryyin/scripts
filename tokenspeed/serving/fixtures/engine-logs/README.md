# Reference-engine fixtures for test_engine_logs.py

Cut from the two GPU smoke runs of request r1-ref-serve (campaign dsv41-mi355-c64-384, round 0001; toolkit recipes
`serving/recipes/deepseek-v4.1-flash/{vllm-dspark5-dp2,sglang-dspark5-dp2tp2}.sh`, InferenceX AgentX client, 600 s
profile). Smoke data: they test parsing and arithmetic, never a reported number. Only the lines and metrics the tests
read are kept.

| file | source (SHA-256 of the source file) | cut |
| --- | --- | --- |
| `sglang-dp2tp2-batch-lines.log` | `sglang-dp2tp2-c64/server.stderr.log` (`059c3c8318839b5e5eb5fd83e2a34208339c1a0478fa8727cd3269796d0c7790`) | `sed -n '2671,2744p'`: 01:03:00-01:03:16 local (UTC-05:00), both DP ranks' Prefill and Decode lines and two interleaved non-batch lines |
| `vllm-dp2-stats-lines.log` | `vllm-dp2-umbp-c256/server.stderr.log` (`390f90d95e1c69381acf00de94223d5ae7c047dbb7fd66593f8117c71a514c31`) | `sed -n '1056,1059p;1076,1077p;1631p'`: three Rust-frontend stats lines with their SpecDecoding lines and one other frontend line |
| `aiperf-server-metrics-sglang-dp2tp2.json` | `sglang-dp2tp2-c64/smoke-agentic-c64/result/aiperf_artifacts/server_metrics_export.json` (`860881e0037a71f5363d564752ca6d5a996c3871a4eb70f9da123ce0ac570aa9`) | the trim below with the `sglang` names |
| `aiperf-server-metrics-vllm-dp2.json` | `vllm-dp2-umbp-c256/smoke-agentic-c256/result/aiperf_artifacts/server_metrics_export.json` (`a72bbdd65a482040e70c91c71792b94ea9ef256c6ad84f7eb7140b77ea62f093`) | the trim below with the `vllm` names (both scraped endpoints kept) |

The trim keeps `schema_version`, `aiperf_version`, `metrics_phase`, `summary.endpoints_successful`,
`summary.phase_time_ranges`, `input_config.endpoint.urls` and, of the named metrics, every series without its
`timeslices` and without the labels `model_name`, `engine_type`, `moe_ep_rank`, `pp_rank`
(`json.dump(..., indent=0, sort_keys=True)`):

- sglang: `cuda_graph_passes scheduler_iterations scheduler_stage_seconds scheduler_idle_seconds realtime_tokens
  prefill_effective_tokens queue_time_seconds per_stage_req_latency_seconds num_running_reqs num_queue_reqs token_usage
  cache_hit_rate spec_accept_length kv_used_tokens prompt_tokens_histogram inter_token_latency_seconds
  spec_verify_calls` (each `sglang:`-prefixed)
- vllm: `iteration_tokens_total request_queue_time_seconds request_prefill_time_seconds request_decode_time_seconds
  prompt_tokens_by_source prompt_tokens generation_tokens spec_decode_num_drafts spec_decode_num_accepted_tokens
  spec_decode_num_draft_tokens num_requests_running num_requests_waiting kv_cache_usage_perc umbp_transfer_bytes` (each
  `vllm:`-prefixed)
