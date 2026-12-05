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

`evidence-three-points.json` is an `agentx_probe.py evidence` JSON (schema `agentx_probe.evidence/1`), the
`--evidence FILE` of the `estimate` and `ab` tests: three of the 17 full points of the same campaign's evidence
(jerryyin/triton-investigations `a5ad25793721f55e8685625bdb2fcad8760daf65`,
`investigations/dsv41-mi355-c64-384/tools/agentx-recipe-evidence.json`, SHA-256
`9761c08e761e7a1f0160a119160d94dfa25f5d33d4882f52344735e9c1c5a187`): `a8-c256-k8` and `r2-base-c256-r1` (regime
`2gpu-queueing`, two configurations at C=256: a calibration partner each and one A/B pair) and `ep4-c512`
(`ep-healthy`), windows `0:1200` and `0:2400` only, provenance replaced; written with the tool's
`json.dumps(indent=1, sort_keys=True)`:

```bash
python3 -c 'import json, sys; ev = json.load(open(sys.argv[1])); keep, keys = ("a8-c256-k8", "r2-base-c256-r1", "ep4-c512"), ("0:1200", "0:2400"); ev["provenance"] = "fixture of test_agentx_probe.py: points " + ", ".join(keep) + " of an evidence mode JSON of 17 full points, windows " + " ".join(keys) + " only"; ev["points"] = [dict(p, windows={k: p["windows"][k] for k in keys}) for p in ev["points"] if p["name"] in keep]; print(json.dumps(ev, indent=1, sort_keys=True, default=str))' agentx-recipe-evidence.json > evidence-three-points.json
```

The tests read its bands and limits through `recipe_bands()` and `recipe_ab_limits()`, never a stated number; real
points keep the A/B limits realistic (the `ab` test's 100 % output difference resolved, its near-zero P90 difference
not).
