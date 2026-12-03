# AgentX record fixtures for test_agentx_probe.py

Cut from two full InferenceX AgentX points (3600 s profile) of the dsv41-mi355-c64-384 campaign with
`tokenspeed/serving/fixtures/engine-logs/cut_aiperf_export.py --records SOURCE OUT 400`: every 400th record of the
AIPerf `profile_export.jsonl` and every record with an error or without an `input_sequence_length`, each with only
the metadata and metrics InferenceX's request metrics read. They test the cut rule, InferenceX's arithmetic and the
probe's calibration, prediction and validation bookkeeping, never a reported number.

| file | source (SHA-256 of the source file) | records |
| --- | --- | --- |
| `tokenspeed-dp2tp2-c384-records.jsonl` | TokenSpeed `b85468084261697acbf23ceea705675b82c67283` DP2TP2 C=384 (amd-tracking `agentic-dp2tp2-fp8-c384-slots256-mixed-gate10-16.json`), run r2-base-c384-r1, `agentic-c384/result/aiperf_artifacts/profile_export.jsonl` (`aa079a9c8be228573e81bab61543a3d5945a90c2d80888b42de171d87e43feaf`) | 66: 11 warmup, 11 without an input length |
| `vllm-dp2-umbp-c256-records.jsonl` | vLLM DP2 + UMBP C=256 (`serving/config/deepseek-v4.1-flash/agentic-vllm-dp2-umbp-c256.json`), point r2-ref-vllm-c256, `aiperf/profile_export.jsonl` (`76206aa5d39b6105fa41a84a7bb8b08d3176fef52d2c8ada0874d975181cff07`) | 64: 9 warmup, 2 errored (one warmup, one profiling) |
