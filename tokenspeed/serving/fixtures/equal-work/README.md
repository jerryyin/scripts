# equal-work fixtures

The per-run bin medians `batch_log.py gate --equal-work` reads, cut from the owners' JSON results over six kept DEP8
AgentX C=1,024 points of campaign dsv41-mi355-dep8-token-time (every round logged, `RECIPE_DECODE_LOG_INTERVAL=1`),
each over its 2,400-s profile window. Only the fields the mode reads are kept; `test_batch_log.py`'s
`test_gate_equal_work_reproduces_r5_pairs_figures_on_its_kept_points` reads them.

| label | point (SHA-256 of its SHA256SUMS) | server.stderr.log SHA-256 | profile window (UTC) |
|---|---|---|---|
| a | r5-pair-a (`fc038ef9a35973e98437600ae6c5aa13369615eb8867506732bda38551245042`) | `dd3af7056a77ee83d3700763d299ed5d529e273afeb15bdc4fcd0359f725dc7e` | 2026-12-19T15:56:03.031Z, 16:36:03.031Z |
| b | r5-pair-b (`1531f2ba1e1c749fe52748157299674d69cb19684ea7c28440a7f174a5166834`) | `35d9aaf923d9f48605b0c6f5dc43fd5a48ae4af471463c3593ca35d2eff2aca3` | 2026-12-19T16:59:07.770Z, 17:39:07.770Z |
| r5g-c / gc | r5-gate-c (`d1ee8a4eec9d629a7ee471785c05f7ed1840b7d899d713cc95dc16d84ed3e2b2`) | `a4fbf66b94afcf9856b02b6885838e3a9b9c06ba2d0d5ec5ee141a03ae782dfe` | 2026-12-19T13:57:20.804Z, 14:37:20.804Z |
| r3n-b / nb | r3-night-b (`4b237e8b761fe4788b3fe7ce8bdcfe1e46fdc8d572ab4da8773f937b9e9caa65`) | `084c7ec4e27cdfb859f0864c9253c87e7c3c56b41cd0bb90689d4a9d9c948c44` | 2026-12-18T16:36:17.441Z, 17:16:17.441Z |
| r3n-h1-2400 / nh1 | r3-night-h1 (`eeef694f71f415baefa46407156005f782698aca8b8a82ba794a097d4e466a5b`) | `5469a60365f8a79dc467d84668a58932aea297816182827598eaf843a0b4c5ca` | 2026-12-18T17:40:20.208Z, 18:20:20.208Z |
| r3n-h2-2400 / nh2 | r3-night-h2 (`d8e9efe7b4a8ef96b510169c254da8da4365bf2cb71bf9021a7b571ed4d489f1`) | `943734aefb842c65eb2560067235e52fe4533035ae1474312943d1597df8e4d7` | 2026-12-18T19:04:31.301Z, 19:44:31.301Z |

- `step-kinds-fine-pair.json`: `e2e_decompose.py --step-kinds --decode-log-interval 1 --step-kinds-lag 1
  --step-kinds-tol-s 0.02 --verify-rows 6 --step-kinds-mix-edges 20,40,70,100 --step-kinds-stall-ms 3000
  --step-kinds-coverage 0.99 --step-kinds-context-age-s 300 --step-kinds-decode-edges
  16,32,48,64,72,76,80,84,88,92,96,128,160` over the six logs in the table's order (`--log`, `--window`, `--label`)
  with `--out-json` (toolkit `de1f973d57c6199de68973ea7c0c85245c066986`), cut to `labels` and, per run, its
  decode-only kinds (`class` `decode`) with `class`, `rounds` and `step_ms.median`.
- `itl-<label>.json`: `batch_log.py itl-budget LOG --window START,END --run-record run.json --verify-rows 6 --stall-ms
  3000 --fit-max-ms 3000 --predict-tokens 25000 --timeline --name <label> --out-json` of each point (the same
  toolkit), cut to `mix_fit.by_sum.bins` with `lo`, `hi`, `n` and `p50`.

The markdown both commands print is byte-identical to the tables request r5-pair computed its equal-work figures from.
