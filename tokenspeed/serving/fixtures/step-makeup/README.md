# step-makeup fixtures

`r16-hour-steps.log`: 34 lines of the kept point `r16-confirm-hour-c1024` (dsv41-mi355-c64-384 round 16's confirming
DEP8 C=1024 AgentX hour: TokenSpeed `de181e2245bc572953753ac27104868da93bee86`, the campaign tools'
`agentic-dp8ep8-petit-fp8-chunk2560-sharedaux-c1024-mixed-gate10-16.json` with a 32,768-token step, gate 14/14
single-round, `--decode-log-interval 1` and `--memory-log`), its `server.stderr.log`
(`9a658b8d67f614fe866cbbb81db9d564245d738d99f67d761dcbcffa8922c5b6`), unchanged (colour codes kept):

    sed -n '68423p;68443p;68539,68546p;68556,68559p;68561,68562p;68567p;68569p;69038,69045p;69055p;69057,69059p;69061p;69064p;69067p;69069p' server.stderr.log

the first batch line of the profile (03:30:05.422509Z, rank 2: a Prefill step of one 427-token request alone, no queue:
not eligible for a per-request cap) with its `MemoryStep:` record, the Prefill round of 03:30:05.61 (every rank 32,768
tokens over 1 to 5 requests) and the Mix round of 03:30:07.68 (32,762 prompt tokens and one decode row of 6 verify
tokens a rank) with their `MemoryStep:` records (`kind=prefill` / `kind=mixed`, logged about 0.1 s after the step's
batch line and out of line order). Window `2026-12-09T03:30:05.405Z,2026-12-09T03:30:08.000Z`. Read by
`test_batch_log.py`'s step-makeup tests, which also append `, #capped-req: K` to each batch line for a capped log.
