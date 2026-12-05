# step-kinds fixtures

Cut from a TokenSpeed DP8/EP8 AgentX C=1024 serving run with every round logged (`--decode-log-interval 1`) and OTLP
request spans (TokenSpeed `8ff7585305fe7639c60b1eda2fa4ac7ad7623c43`): only the lines `test_e2e_decompose.py`'s
step-kinds tests need.

- `dp8-c1024-cut.log`: the batch lines of DP ranks 0 and 1 logged from 2026-12-05T13:14:58.121558Z to 13:14:59.216172Z
  (14 rounds: 3 decode-only, 5 mixed, 6 decode-only; the ranks dispatch each round within 0.2 ms) and the first two
  `event=ts_request_finished` lines in that interval, unchanged (ANSI colour codes kept). The gap after the first Mix
  line is decode-sized (58 ms) and the gap after the next one Mix-sized (135 ms): the overlap scheduler's one-round lag.
- `dp8-c1024-cut-spans.jsonl`: the first OTLP request span (`otlp-traces.jsonl` line) whose `scheduled` event lies in
  that interval (13:14:58.301782Z, 0.1 ms after the first mixed round's dispatch): 62,553 prompt tokens, 59,648 cached.

Cut with `batch_log.parse_line` / `batch_log.request_lines` (a line is kept when its parsed time lies in the interval
and its `#dp-rank` is 0 or 1, or it is one of the first two finished-request lines in the interval).
