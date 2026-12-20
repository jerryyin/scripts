# step-split fixtures

`batch_log.py itl-budget --timeline --out-json` of three kept DEP8 AgentX C=1,024 points of campaign
dsv41-mi355-dep8-token-time (request r5-split: one TokenSpeed build, `f1061d251511db24f0069eaf6fe9d235020cbea2`, three
switch sets, every round logged, `RECIPE_DECODE_LOG_INTERVAL=1`), each over its 2,400-s profile window, cut to the fields
`batch_log.step_split` reads (its `timeline`: the reconciliation's acceptance, parts, Mix rows a round, decode rows,
rebuilt pooled ms and host-gap excess; the summary's Mix count and rate, the two fits' `n`, `a`, `b`, the carried work's
mean and row-weighted mean, the cadence means). `test_batch_log.py`'s
`test_step_split_reproduces_r5_splits_figures_on_its_kept_points` reads them.

| label | point (SHA-256 of its SHA256SUMS) | server.stderr.log SHA-256 | run.json SHA-256 | profile window (UTC) |
|---|---|---|---|---|
| s1 (defaults) | r5-split-s1 (`e60cc68aa86f72bbb54abc51df085a865ebddf50bb0dfbef39d9d6618b951e0f`) | `09e334628acbacf847b0d955321b241ac0ff502a9c5d7f1ffb92eb9f692cd2c5` | `a0505782171131db08bd4d021e95e49e0278c578a3821c7bbd5d78d01332cc9b` | 2026-12-19T22:08:12.048Z, 22:48:12.048Z |
| s2 (`TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1`) | r5-split-s2 (`c71490b5a78a39f53e02fe0d64e4d18e909e01122ff87a8eeda8adfa27beee16`) | `cf89de0a2f7091deb2892cfc9d14518f24b1a1c82c545c7e53d9596c999528ee` | `6aaec4cf327c56e8bd0712dbf4be6869bc6f1e67c6c1666d0a07a0075e48d24f` | 2026-12-19T23:13:40.665Z, 23:53:40.665Z |
| s3 (s2 + `TOKENSPEED_DSV41_ROUTER_SPLITK=1 TOKENSPEED_SQRT_SOFTPLUS_TOPK_PRIORITY=3`) | r5-split-s3 (`ca6f4921657b644bc8fb0b7f1dc32960f28d6bcb7f829f96512494c1d933d4c2`) | `a1a39e33f24b9d5fc1a896c1a317cd444cc2991dc76a5c43402b170425bb506c` | `20416f5a276a3dbb65a0536f361a1fd760aa6a9a5dcaca76c75cf8cdb84fbe58` | 2026-12-20T00:16:35.743Z, 00:56:35.743Z |

- `tl<FM>-<label>.json`: `batch_log.py itl-budget server.stderr.log --window START,END --run-record run.json
  --verify-rows 6 --stall-ms 3000 --fit-max-ms FM --timeline --name <label> --out-json` (FM 3000, the Mix fit; FM 68,
  2 x the decode-only median, decode-only passes of host gaps out of the decode fit), the window the profile window of
  `DEP8_WINDOWS=point DEP8_PROFILE_S=2400 DEP8_SECTIONS=2 dep8-hour-analyze.sh --dry-run`, cut to the fields above
  (`json.dump(..., indent=1, sort_keys=True)`).

The splits they give (`--step-split`, this run minus the reference) are request r5-split's: s2 - s1 decode-only
+0.056 ms a pass at equal rows (FM 68), Mix +0.77 at equal summed prompt tokens (FM 3000); s3 - s2 -0.195 and +2.46.
