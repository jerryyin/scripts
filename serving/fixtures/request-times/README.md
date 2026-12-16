# request-times fixtures (serving/test_request_times.py)

- `ts-r9-hour-h1-sessions.jsonl`: every record (18: one warmup, 17 profiling) of six AgentX sessions of TokenSpeed's
  `r9-hour` hour 1 (campaign dsv41-mi355-dep8-top3, round 9; `agentic-c1024/result/aiperf_artifacts/profile_export.jsonl`),
  chosen so that every answer-length bin of `request_times.py`, a one-token answer, a warmup record and sessions of
  several turns occur; cut with
  `tokenspeed/serving/fixtures/engine-logs/cut_aiperf_export.py --sessions SOURCE OUT 09e60e00-762a-4ee4-90e4-6ce5c82efb08,655ff159-3b30-4c32-8bfd-fc8c4f5f8fb7,26a14ead-82d0-4bfb-a9f0-6bd736113f4e,ff1b8c6b-1379-4093-a5d2-6e451ce3383c,29124316-7ae8-4fe4-8a0d-cb38699c0cb0,4374a4de-400e-4224-800f-c4a17b1b2737`.
- `draft-output.txt`: the explainer's `requests.py` (campaign dsv41-mi355-dep8-next, SHA-256
  2f4eb221578994f57cb37301745a7ad515994e01c3bf4d0ef770544cbda3ed69) run as `python3 requests.py F F` on that file:
  `request_times.py vLLM=F TS=F` must print these bytes.
