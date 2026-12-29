# tokenspeed/petit-layer/ — the Gluon Petit MoE layer alone on 4 GPUs

`petit_layer.py` runs TokenSpeed's Gluon Petit MoE layer for DeepSeek V4.1 Flash with EP4 (one rank
per GPU, Petit's token exchange included) at given tokens per GPU, checks every token count against
the reference of TokenSpeed's distributed test, and times each call in eager mode and as CUDA-graph
replay. TokenSpeed's kernel benchmark harness runs one GPU with `a2a_backend="none"` (no exchange),
and the distributed test checks correctness only; this tool is the timing of the layer with its
exchange.

| File | Role |
| --- | --- |
| `petit_layer.py` | The tool (run under `torchrun --nproc-per-node=4`); writes one JSON per run from rank 0 |
| `petit_hops.py` | `--hops` / `--hop-table`: decodes TokenSpeed's `TOKENSPEED_PETIT_TRACE=1` trace region (8-call ring of `s_memrealtime` stamps per kernel, CTA and site, plus `MegaMoETracePing` stamps), aligns ranks' clocks (X = ping RTT/2, offsets interpolated between the pings) and derives the hop chain (`CHAIN`: hop1..hop5, owner and producer local work, tile, epilogue, node gaps, and a stage-two ticket's K loop `w2_tile` and its route returns' write-back `w2_writeback`) per rank and max over ranks (`--hop-table` / `--hop-summary` print a kept record decoded before an interval existed without that interval's row) ; `combine_ctas` / `combine_table` (printed by `--hop-table`): per rank, the fused combine's CTAs that left after adding their stage-two tickets (combine site 2 without site 5, `TOKENSPEED_PETIT_COMBINE_REDUCERS`) and the reducers (site 4 peers seen, site 5 reduce done), counts per call and times from the call's start |
| `petit_capacity_table.py` | No GPU (`board/no-gpu/no-gpu-run`, the `cpu-tests` stand-in): from a TokenSpeed tree's own workspace layout code (upstream `_megamoe_config`, #4071 on), per Petit profile and EP size the largest per-rank capacity (`_largest_max_tokens_per_rank`), what refuses one 32-token block above it (the workspace area, or the solution id's 11-bit block count at 65504), and the exchange's physical bytes per GPU (what `VmmSymmetricHeap.Allocate` backs: own control record and receive slot, padding, private area); `--capacity PROFILE:EP:TOKENS` adds a row with the parts, or `refused [...]` where the tree does not fit it. Test: `test_petit_capacity_table.py` |
| `test_petit_layer.py` | Non-GPU tests: arguments, default token lists, Petit's 1024-token limit, test-source extraction, `--rows` read by `range_compare.py summarize`, `--fit` line and split-chunk arithmetic, `--stages` arithmetic (stage split, marker cost, closure, CSV columns), the launch wrapper, the step-timing writer taken from its diff, `--stages graph` harvesting every sampled replay with its own timing points (fake device events), `distinct_local_experts`, `--stage-table`, `--stage-split`, `--project` and its required model counts, `--post` geometry and ops, `--stage2-tile` forcing and labels, `--post fused-*`, `--shared-expert` arguments, labels and the fork's orders (fake stream fork; `fork-join-main` under a faked capture, `fork-before-router`), the `--router-standin` stand-in and `--traced-exit` (fake libc) |

The layer is the test's, never a copy: `petit_layer.py` imports
`tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py` from `--ts-src` by path
and uses its `_PROFILES` (`dsv41_flash`: 384 experts top-6; `dsv41_flash_dspark`: the DSpark draft
MoE, 128 experts top-3), `_TestMoeLayer`, `_weights`, `_make_plan`, `_routing` and `_reference`;
the test's `refresh()` and `run()` closures are cut out of the test function (from
`def refresh(step):` to `refresh(0)`) and executed, and the reference tolerance is read from the
test's `assert_close`. The JSON records the test file's and the closures' SHA-256.

Per token count: the test's check (eager call, graph capture, replay with refresh steps 0, 1, 2:
reference with the test tolerance and graph == eager bit for bit), the same check on the timed
inputs (`--routing test`: the test's `_routing` with rank offset `+--seed`, balanced over
destination ranks; `--routing uniform`: seeded random distinct experts), then per mode `--warmup`
untimed calls and `--reps` blocks of `--iters` calls timed by `profiling/dist_timing.py` (events
around each call, barrier before each block; per-rank median and per-call max over ranks; median,
min and max over repetitions). The first call's host time and the files it added to
`TRITON_CACHE_DIR` show whether it compiled. The JSON also has the routing (routes from each source
rank to each destination rank, expert load), the tool and TokenSpeed revisions, torch/HIP versions,
the profile geometry and plan, and the GPUs (`HIP_VISIBLE_DEVICES`, amd-smi indices) with their
processes before and after.

`--profile` names a profile of the test's `_PROFILES`; `--tokens` lists the tokens per GPU to time.
To time what serving runs, take the counts serving gives that MoE. For example, DeepSeek V4.1 Flash
with 5 DSpark draft tokens under attention DP4 at TokenSpeed e8fd096e: decode graphs pad every DP
rank to the same per-rank batch b, so the target (`dsv41_flash`, 40 MoE layers per step) sees 6 b
tokens per GPU (one token plus 5 drafts verified per request) and prefill chunks of up to 1024; the
draft (`dsv41_flash_dspark`, 3 stages per step) sees 5 b and never prefill tokens. For b = 1..32:
`--tokens 1,6,12,24,48,96,192,256,512,1024` and `--tokens 1,5,10,20,40,80,160`.
`--active-ranks N` gives the tokens to ranks 0..N-1 and 0 to the others: an idle DP rank's eager
IDLE forward enters Petit with 0 tokens (e.g. a 1024-token prefill chunk on one rank while three
idle: `--tokens 1024 --active-ranks 1`). Petit holds at most 1024 tokens per rank
(`MegaMoeConfig.max_tokens_per_rank`, `tokenspeed_kernel/thirdparty/gluon_petit/petit_kernel/__init__.py`)
by default; larger counts are rejected. From TokenSpeed 46671ec2 the server sizes the capacity from its
chunk (`ServerArgs.gluon_petit_max_tokens_per_rank()`, EP4 up to 7,808) and passes it in the MoE plan as
`gluon_petit_max_tokens_per_rank`; `--capacity N` does the same here (asserting the layer state holds N),
so `--tokens 1024,2048,3072,4096 --capacity 4096` times calls above 1024 rows. From upstream TokenSpeed #4071
(a04b9012) every Petit plan carries `persistent_max_num_tokens_per_gpu`, which sizes the workspace (the test's
`_make_plan` sets it to the largest capacity that fits, or `PETIT_MAX_TOKENS_PER_RANK`); on such a plan
`--capacity N` sets that field instead and asserts the workspace's `MegaMoeConfig.max_tokens_per_rank` is N, and
the default leaves the test's value (recorded with the plan in the JSON).

**Petit's launch choices.** Per call Petit picks a producer geometry (`cta56`, `cta64`, `cta128`,
`cta192`: the dispatch's producer blocks, `_select_mega_moe_producer_geometry`) and a stage-1 tile
(`m32`; `m64w4` and `m64w8`, the 64-row tile with 4 or 8 warps; thresholds `kM64MinTokens` and
`kM64W8MinTokens`). Without `--candidates` the tool times Petit's own choice and records what it
launched as (producer blocks, 64-row, 8-warp). `--candidates all` or a comma list such as
`cta192/m32,cta192/m64w8` forces each candidate in turn by patching those two choices in this process
only, asserts after every capture that the launch path received exactly the forced choice, runs the
test's check for each, and interleaves the candidates within each timed repetition, so candidates are
compared within one process (absolute times differ by up to a few percent between processes). With
128 experts `cta192` equals `cta128` and `all` leaves it out. `--stage2-tile n256|n128` forces stage
2's tile (the `stage2_n128` argument of `Kernels`, in a TokenSpeed with
`TOKENSPEED_PETIT_STAGE2_N128`; an error otherwise), asserts it in every capture (`launched` gains
`s2n128`), and labels the run `stage2_tile=n128` in `--rows`, so `--project --baseline off` and
`range_compare.py` measure the forced tile against the same switch set at Petit's own tile.
`--layers N` times N calls per graph
replay on N layers, as a decode step replays consecutive layers (reported time = replay / N);
`--weights same` calls the test's layer itself on every one of the N calls (one set of weights, built once: a graph of N
calls, e.g. N forks of `--shared-expert`, without N layers' setup; the timed inputs keep the test's reference);
`--weights random` gives those layers distinct random MXFP4 weights (the test's check still runs on the
test's weights, and the timed inputs then have no reference). `--routing skew --skew S` draws expert i
of a fixed permutation with weight (i+1)^-S, the same hot experts on every rank. `--routing counts
--counts RECORDS --count-layer L` draws each token's experts with weight their recorded routes in layer L
of TokenSpeed expert load records (`*.expert-load.pt` of an `EXPERT_LOAD` profile under
`--expert-distribution-recorder-mode stat`, every rank's summed), and `--placement PLAN.pt` (a permutation
`physical_to_logical_map`, `tokenspeed expert-placement --out`) routes each drawn expert to the slot
holding it, as the served router does: the same recorded load timed under the trivial and the planned
placement (rows `routing` `counts-L<L>` and `counts-L<L>-placed`; the output's `routing_inputs` holds the
SHA-256 of every record and of the plan). `--count-kind decode|prefill` draws one step kind of records split
by it (`logical_count_by_step_kind`, written by TokenSpeed's recorder without `--enable-eplb`: decode-only
steps, or steps carrying prefill; rows `counts-L<L>-decode`, `counts-L<L>-prefill-placed`); `all` (default)
draws the total. A plan with redundant experts (`tokenspeed expert-placement --redundant-experts R`: more
slots than the records' experts) needs a `--profile` with its slot count (the TokenSpeed test's
`dsv41_flash_r32`, 416 slots at EP8, where the tree registers it) and routes each drawn route to one replica
by TokenSpeed's own choice in `--ts-src`: `--replica-dispatch hash` (default; `dispatch_topk_ids_hashed`,
vLLM's per-route hash salted by the layer and the source rank, what Gluon Petit serves with redundant experts)
or `static` (`compute_logical_to_rank_dispatch_physical_map`: a rank sends an expert's routes to its own
replica, else the node's first) or `row` (TokenSpeed main's live per-row hash under `--enable-eplb`,
`((row + rank) x 2654435769) mod 2^32 mod copies`, one column a token row, `mega_moe_stage.py` at `2e9b2d76`;
`row_hash_columns`, no TokenSpeed function); `routing_inputs` records the choice, slots and experts.
`--replica-balance --replica-dispatch row [--row-tokens T]` weighs the row hash (the shares of the columns T rows
hash to; without T the even limit, as `hash`), and `--stage-balance --replica-dispatch row` draws it per token row.
`--replica-balance` refuses a record that counted 0 routes of its `--count-kind`, naming each (`EMPTY_RECORD_RULE`: a profile that framed nothing, never an idle source rank).
`--switch-to PLAN2` (with `--routing counts --placement PLAN --replica-dispatch row --mode graph`) times main's
live rebalancing move on the layer: a layer built at PLAN behind the row dispatch over the placement's device
tables is captured in one graph, its slots move to PLAN2 and back `--reps` times by main's `ExpertLocationUpdater`
over the EP group (per rank: the apply's time, its P2P batch's, the rest, host time, slots and bytes), and each
replay is checked bit for bit against a layer built at the target plan; it needs a TokenSpeed with the updater
and the Petit slot accessor `--slot-accessor MODULE:FUNCTION` (default
`tokenspeed_kernel.ops.moe.gluon:gluon_petit_slot_tensors`, Part 1's code) and refuses one without at argument
parsing. `--switch-plan PLAN1 PLAN2 --ranks R [--ts-src TS]` is its CPU side: the slots that change per layer
and rank and, with `--ts-src`, TokenSpeed's `plan_slot_moves` (loaded by path) as P2P and local slots and bytes. Without a GPU, `--replica-balance --counts REC...
--placement PLAN [--count-kind K]` weighs a plan's expected destination-rank balance per layer under both
choices, the records read one source rank each (TokenSpeed's functions from `--ts-src`'s roots on `PYTHONPATH`,
under `board/no-gpu/no-gpu-run` and the cpu-tests stand-in). The records and the
plan come from a TokenSpeed with expert-load
recording and `tokenspeed expert-placement` (not every build has them); the timed layer itself is the
`--ts-src` tree's. A stage-1 tile sweep (Gluon Petit EP4 thresholds, triton-investigations
`investigations/tokenspeed-dsv41-four-gpu-layouts/review-3317/`) uses:

```bash
torchrun --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29651 petit_layer.py \
    --ts-src "$TS_SRC" --profile dsv41_flash --tokens 256,448,480,512 --candidates all \
    --mode graph --layers 8 --weights random --routing uniform --reps 3 --warmup 5 --out sweep.json
```

`--rows ROWS.csv OUT.json [OUT.json ...]` writes one CSV row per profile x routing x mode x tokens x
candidate x repetition (the repetition's max-over-ranks median, min and max over its calls, per-rank medians
and their slowest/fastest ratio `per_rank_spread`; for `--routing counts` also `count_layer`, `count_kind` and
`placement_sha256`, `none` without `--placement`, which key one layer's load across plans; for `--shared-expert`
`shared_out_sha256`, below),
from output JSONs of any version, so `numerics/range_compare.py summarize` gives the median and range
over repetitions (add `candidate` to `--key` for a candidate sweep, and `--where candidate=NAME` to
pull one candidate's summary for `compare`); `--summary` prints a markdown table of one JSON.

`--fit ROWS.csv [ROWS.csv ...]` fits Petit's per-call time against the rows per call (tokens per
GPU) from `--rows` CSVs, without a GPU. Rows are grouped by profile, routing, mode, active ranks and
candidate; per group it prints, for each `tokens_per_gpu`, the median [min, max] over repetitions of
`max_over_ranks_median_ms` and their count; the least-squares line t = a + b x rows over those
medians (a in ms, b in us per row), each count's residual against the line and its fixed share a /
median; and `--fit-layers` (required: the model's MoE layers per step, 40 for `dsv41_flash`) x the
median, the Petit ms of one step whose MoE layers each see that many rows. `--fit-chunks C,C,...`
adds, per chunk of C prefill tokens on a rank, the Petit ms of splitting it into ceil(C /
`--fit-cap`) calls (default cap 1024, Petit's `max_tokens_per_rank`): the full calls at the measured
median of `--fit-cap` rows (the line where that count was not measured), the remainder at the line,
times `--fit-layers`; with the ratio to one `--fit-cap`-row chunk and the ms per 1,000 tokens. That
is the Petit cost of a large prefill chunk, which Petit must take as several calls of at most 1024
rows. `--where NAME=VALUE` (repeatable, any CSV column) selects rows first; runs that differ in
`--layers` or `--seed` share a group, so select one (`--where layers=8`), and fit runs with
different `--weights` (not a CSV column) from separate CSVs. A group with one row count gets b = 0.

```bash
# prefill rows on one active rank, eager mode, then the fit and the split-chunk Petit cost
python3 petit_layer.py --rows petit-prefill-rows.csv petit-prefill.json
python3 petit_layer.py --fit petit-prefill-rows.csv --where mode=eager --where active_ranks=1 \
    --fit-layers 40 --fit-chunks 1024,2048,4096,8192 --fit-cap 1024
```

**Stages of one call (`--stages`).** Each call is split at six timing points, in stream order:
`petit.begin` (entry of the test's `run()`, i.e. `kernel_moe_apply`, whose only device work before
Stage1 is Petit's apply prep: activation quantize and the top-k id and weight copies into the heap;
none at 0 rows), `petit.s1`, `petit.s2`, `petit.comb` (immediately before each launch),
`petit.comb_end` (after the Combine launch) and `petit.end` (the call returned). The stages are the
intervals between consecutive points: `prep`, `s1`, `s2` (holds the S1 to S2 gap), `comb` and `post`
(after Combine until return; without `--post` this path has no post add, so post net is ~0 and checks
the marker cost; `--post add` appends DP4's `torch.add(routed, shared, out=out)` and `--post copy-add`
tp4ep4-petit's `out.copy_(shared)` then `out[start:end].add_(routed)` over the replicated rows, with
`shared` = zeros so the reference check stays exact; `--rows` writes the mode as the `post` column;
`--post fused-add|fused-copy-add` runs the same post op folded into Combine through TokenSpeed's
`gluon.petit_combine_post`, the path of `TOKENSPEED_PETIT_FUSE_POST=1` (its `MegaMoECombineResidual`
launch carries the `comb` marks), with rows labelled `post=fused` and `post` = `add`/`copy-add`, so
`--project --baseline off` and `range_compare.py` compare it against the separate post op;
`--shared-expert fork` runs DeepSeek V4.1 Flash's real shared expert beside every timed call: TokenSpeed's
`GatedMLP` with the model's MXFP8 config (`v41_mxfp8_config`; hidden 5120, intermediate 2304, SwiGLU limit 10;
quantize, gate/up GEMM with its split-K reduce, SwiGLU, down GEMM), random FP8 weights with 2^-5 block scales,
one per timed layer, on an auxiliary stream forked through TokenSpeed's `StreamFork` (`scope(enable=True,
fork_in_hip_graph=True)`, the branch before Petit's call, joined at the scope's end) as
`DeepseekV4MoE.forward_normal`'s early fork, then `torch.add(routed, shared, out=out)`; so `post` is the wait for
the shared expert's tail after the call plus the add, and the timed call is the MoE section of a layer. It runs beside the
`dsv41_flash` layer and beside `dsv41_flash_r32` (the same 384 experts on 416 slots), so a served placement
(`--routing counts --placement plan-2d-r32.pt --replica-dispatch hash`) is timed with its shared expert too.
`--shared-expert fork-join-main` is `fork` with the call issued before the branch while the graph is captured (the branch still forks from the scope's entry): the HIP runtime then replays the call and the add on one queue and the branch on another, but Petit's launch takes the GPU before the shared expert's first kernel (eager runs as `fork`). `--shared-expert fork-after-topk` is `fork-before-router` with the shared expert's input quantized in a first branch at the fork (its gate/up linear's `quantize_input_rows`, where the tree has it) and the shared expert on those rows in a second branch issued after the call and waiting for an event recorded after the router stand-in, as `forward_normal` with `TOKENSPEED_DSV41_SHARED_AFTER_TOPK=1`. `--shared-expert fork-before-router` opens the fork's scope before a router stand-in, issues the router on the calling stream, then the branch, then the call, eager and captured, as `forward_normal` with `TOKENSPEED_DSV41_SHARED_JOIN_MAIN=1`; `--router-standin` (implied there) is that stand-in, DeepSeek V4.1 Flash's router shape (a BF16 gate GEMM 5120 -> 384 and a top-6, output unused), and in the other modes runs before the fork as the model's top-k does (label `shared=<mode>+router`). `--traced-exit` ends every rank with the C library's `exit()` instead of `os._exit`, so rocprofv3 (`profiling/prof.sh trace`) writes its kernel trace; the ranks may then abort in the C++ teardown (`std::out_of_range`, exit -6) after the JSON and the trace are written. `../step-timing/parts-petit-layer.json` books such a trace for `kernel_components.py --launch-timeline '^MegaMoEStage1' --launch-timeline-mark '^MegaMoECombine' --launch-timeline-lanes` (the add's lane and graph segment against the combine's). `--shared-expert serial` runs the chain after the call on the same stream (vLLM's placement). Every replay's
routed + shared rows must equal one stream's bit for bit (`shared_expert_check` per rank, in `pass`); each rank's
`shared_expert_check.out_sha256` is the SHA-256 of the replay's routed + shared rows of every layer, equal between two
trees' runs of the same seed, routing and weights exactly when their outputs are bit for bit equal, and `--rows` gives
each row `shared_out_sha256`, the SHA-256 of the ranks' digests in rank order (`''` without them); the rows
carry `shared_expert` and the label `shared=fork|fork-join-main|fork-before-router|fork-after-topk|serial`; `dsv41_flash` and `dsv41_flash_r32` only, not with `--post`). The
points before the launches come from thin wrappers around the three launch objects
`MegaMoEStage1/MegaMoEStage2/MegaMoECombine`, which `MegaMoESolutionAdapter.Invoke` looks up per call
(`kernel[grid](...)`; `warmup`, the compile-only path, passes through). In a TokenSpeed that has the fused
launches, `MegaMoEStage12` (stage two inside the stage-1 launch) is marked as `s1` with the `s2` point after it,
and `MegaMoEStage12Combine` (the combine inside too) as `s1` with the `s2`, `comb` and `comb_end` points after
it, so every interval still holds one point and the fused launch's time is all in `s1`. `MegaMoEStage1Early` (the
prompt rows' early stage two, `TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2`: stage-two tickets inside the stage-1 launch) is
marked as `MegaMoEStage1` is, so `s1` holds the stage-two tickets it runs and `s2` the separate launch's rest. `lib.moe.rocm.mega_moe` is a
package whose `__getattr__` forwards to the sibling `mega_moe.py`, loaded as its own module, so the
wrappers are set in the globals of that module (`MegaMoESolutionAdapter.__module__`), the ones `Invoke`
reads; they are installed in this process only, like `--candidates`, and TokenSpeed's files are unchanged.
- **Eager:** a `torch.cuda.Event` at each point, `--iters` calls per repetition, no sync between calls.
- **Graph:** a second graph of the same `--layers` calls is captured with the points recorded by the
  step-timing owner's marker writer, `runtime/utils/step_timing.py` taken from
  `../step-timing/instrumentation.diff` (the file the diff adds, loaded with `TS_STEP_TIMING=1`,
  every replay harvested, records kept in memory): `capture_begin` / `mark` / `capture_end` around the
  capture, `before_replay` / `after_replay` / `_harvest` around a sampled replay. External timing
  events recorded during capture become event-record nodes. Reading one replay's points needs a host
  sync (each replay re-records them), so each sampled replay follows one unsampled replay that lets
  the collective realign the ranks behind a busy queue. The unmarked graph, the one the whole-call
  time comes from, has no marker nodes.
- **Per repetition** (same block order as the whole-call timing, after it): the marked whole call
  (`dist_timing.time_calls` on the marked graph or marked eager call), then `--iters` stage samples.
  Per stage: per-rank median over calls and the per-call max over ranks' median (`reduce_repetition`),
  then median, min, max over repetitions. With `--layers N` a sample is the mean over the N layers.
- **Marker cost and closure:** every stage interval holds exactly one timing point, so
  `net = raw - c`, with c = `--marker-us` (the per-node cost `profiling/graph_event_smoke.py`
  measures) or, by default, this run's `(marked whole call - unmarked whole call) / 6`. The closure
  compares `stage_sum_net_ms` with the unmarked whole call of the same repetition
  (`closure_gap_ms`, `closure_ratio`), per rank and on the max-over-ranks medians (the max over ranks of
  each stage separately, so its sum may exceed any one rank's).
- **Output:** `results[].stages_ms[mode]` holds `stages` (per stage, aggregate and `per_repetition`),
  `marked_call`, `closure_per_repetition` (`per_rank`, `max_over_ranks`: `stage_raw_ms`,
  `stage_net_ms`, `unmarked_call_ms`, `marked_call_ms`, `marker_cost_run_ms`, `marker_cost_ms`,
  `stage_sum_net_ms`, `closure_gap_ms`, `closure_ratio`), `closure_max_over_ranks` and
  `stage_net_max_over_ranks` (median, min, max over repetitions); `tool.step_timing.py` is the SHA-256
  of the marker writer used. `--rows` adds the max-over-ranks columns `prep_ms` .. `post_ms`,
  `marked_call_ms`, `marker_cost_ms`, `prep_net_ms` .. `post_net_ms`, `stage_sum_net_ms` and
  `closure_ratio` (empty without `--stages`).
- **Table:** `petit_layer.py --stage-table OUT.json [OUT.json ...]` (no GPU) prints, per JSON, a markdown
  table with one row per mode, tokens per GPU, active ranks and candidate, for each rank and for the max
  over ranks: each stage's net time (us) as median [min, max] over repetitions of
  `closure_per_repetition`, the net stage sum, the unmarked whole call and the median `closure_ratio`,
  with the result's `distinct_local_experts`.
- **Split:** `petit_layer.py --stage-split BASE.json CAND.json [BASE.json CAND.json ...]` (no GPU) prints, per
  pair, per token count and rank (then the max over ranks of each per-rank value), the routed path (prep + s1 + s2
  + comb, raw: Combine's end, or a fused launch's that holds the combine, with the marks after it) and the tail
  (post, raw: the join with a forked shared expert and the add) on the marked graph's clock, the marked and
  unmarked whole calls and their gap (unmarked - marked: what the six timing points cost the call, or saved it
  when negative), each base / candidate / candidate - base as the median over repetitions. Raw, not net: the net
  times subtract one marker cost from every stage, wrong where the timing points change the call itself.
  Test `test_stage_split_routed_path_tail_and_the_marks_cost`.
- **Balance:** `petit_layer.py --stage-balance OUT.json [...]` (no GPU) gives, per run of `--stages` JSONs, each rank's routes received and net s1, s2, comb (median over
  repetitions), its own compute s1 + s2, the slowest rank's against the mean rank's (the imbalance) and the
  balanced call (the call minus the imbalance), with sums per placement; `--counts REC... --count-kind K`
  (`--placement-dir DIR` to find each run's plan) adds a per-rank least-squares fit of s1 and s2 on routes
  received and the rank's busiest expert's expected rows (each result's from its own token count); `--predict
  NAME=none|PLAN.pt|replicas:N` (repeatable; `replicas:N` plans with TokenSpeed's `vector_lpt` loaded by path
  from `--ts-src`) sums that fit over the records' layers for another placement at `--predict-tokens` rows a
  rank (required with `--predict`), from expected loads and, with `--predict-steps N` (`--seed`), drawn steps whose replicated routes pick
  a replica per route or by source rank (`--replica-choice route|source`); `--per-layer`, `--json-out`. Test
  `test_stage_balance_runs_fit_and_prediction`.
- **Dispatch push:** `petit_layer.py --push-chain --counts REC... --count-layer L... --case T:P:W [...] --ranks R
  --experts E --top-k K` (no GPU; the model's routed experts and top-k and the expert-parallel size are required,
  e.g. `--ranks 8 --experts 384 --top-k 6` for DeepSeek V4.1 Flash at EP8; `--count-kind`, `--placement PLAN.pt`,
  `--steps`, `--seed`) draws `--steps` steps of T rows on every rank from the records' load and, for P producer
  blocks (the call's cta geometry) of W
  waves, assigns each source rank's (destination, expert) row lists to producers as Petit's `PushPayload` does
  (`push_tasks`) and counts the busiest producer's serial row steps (`push_steps`): the default copy takes a
  list of fewer than 2 W rows one row at a time, else one row a wave; the pipelined copy
  (`TOKENSPEED_PETIT_PIPELINED_DISPATCH`) always one a wave, with an expert of 64 rows or more split over its
  destination's producers at every P. Median over the steps of each step's maximum, per layer and case; row
  steps, not time. Tests `test_push_tasks_follow_petit_producer_assignment`,
  `test_push_steps_default_against_pipelined`, `test_push_chain_cli`.

**0 rows.** `--tokens 0` is accepted: every rank calls with 0 rows (the ranks outside `--active-ranks`
always do), Petit's skeleton (its apply skips the prep kernels; Stage1, Stage2 and Combine still launch and
exchange; `_launch` accepts `0 <= num_tokens`, and 0 is one of Petit's compile variants). The
distributed test exercises 0-row ranks next to non-empty ones (`uneven`), not every rank at 0 at once;
the tool's check (eager, graph, replay steps 0-2 against the reference, graph == eager) runs for it as
for every count.

**Experts touched.** Every result's `routing.distinct_local_experts` lists, per destination rank, the
distinct experts of its local range (`experts // world size`) that the timed routing of all ranks
touches; `--rows` adds `distinct_local_experts` (space separated) and `distinct_local_experts_max`.

`--project ROWS.csv [ROWS.csv ...]` (no GPU) gives, per switch set (the `petit_switches` label of
`--rows`) and case (profile, mode, active ranks, tokens per GPU, candidate, post), the change of the
call's median over repetitions against the `--baseline` switch set (default `off`, none set), and
for rows of `--target-profile` the change per decode step: `--target-layers` x the call's change +
`--draft-layers` x the change of the `--draft-profile` row at `--draft-tokens` on
`--draft-active-ranks` (same switch set; a `post=fused` run uses the draft rows of its own post op,
other runs the draft rows without a post op). The three counts come from the model (DeepSeek V4.1
Flash with 5 DSpark drafts under DP4 at batch 1: `--target-profile dsv41_flash --target-layers 40
--draft-profile dsv41_flash_dspark --draft-layers 3 --draft-active-ranks 4 --draft-tokens 5`, see
the token counts above); `--draft-layers 0` projects the target alone. `--where NAME=VALUE` selects
rows first, as for `--fit`.

`torchrun --standalone` needs a resolvable hostname; in a container without one, pass
`--master-addr=127.0.0.1` and a fixed `--master-port` instead.

```bash
# on 4 idle gfx950 GPUs (for example as a board/gpu-queue job), TokenSpeed importable by python3
python3 -m torch.distributed.run --standalone --nproc-per-node=4 petit_layer.py --ts-src "$TS_SRC" \
    --profile dsv41_flash --tokens 1,6,12,24,48,96,192,256,512,1024 \
    --mode both --reps 3 --warmup 10 --iters 50 --routing test --seed 0 \
    --out petit-layer-dsv41_flash.json
python3 petit_layer.py --rows petit-rows.csv petit-layer-dsv41_flash.json petit-layer-dsv41_flash_dspark.json
python3 ../../numerics/range_compare.py summarize petit-rows.csv --key profile,mode,tokens_per_gpu \
    --metric max_over_ranks_median_ms
TS_SRC=<checkout> python3 -m pytest test_petit_layer.py -q    # no GPU required
```

**Per-hop trace (`--hops`, TokenSpeed with `TOKENSPEED_PETIT_TRACE`).** `--hops` (with `--mode graph`,
no `--candidates`) sets `TOKENSPEED_PETIT_TRACE=1` before TokenSpeed is imported and
refuses another value already set (the switch is read at import) or a TokenSpeed without the trace. The
timed replays run as usual (so `--hops` runs time the instrumented kernels; compare a run without `--hops`
and without the switch for the overhead). Then per token count it zeroes the trace region
(`MegaMoEWorkspaceInfo.trace_offset`/`trace_bytes`), runs `MegaMoETracePingRun` (phase 0), one replay of
the timed graph, the ping again (phase 1), gathers every rank's region (each rank's producer blocks from
`call_producers`: `MegaMoeConfig.launch_choice`, or `variant_key` on trees without it such as TokenSpeed
`14895901`; test `test_call_producers_from_launch_choice_or_variant_key`) and writes a `hops` section into
each result: X from the ping, clock drift, every stamp site per rank relative to the call's first stage-1
entry, and the chain of `petit_hops.CHAIN` per rank and max over ranks, median [min, max] over the
last 8 of the `--layers` calls (the ring's 8 slots; stamps an older call left in CTAs the last call did not
reach are dropped). `--hop-table OUT.json ...` prints the chain as Markdown. It ends with
`site7_to_9` (stage 1 site 9 − site 7 medians per rank: recv sums → payload seen; at counts where a
CTA takes several tiles site 9 is its last tile, so the gap is not the first payload's) and
`push_chain_last` (stage 1 site 5 max − site 3 max per rank: the last producer's "last arrival bits sent"
after the last "PlanReady seen", a lower bound of the busiest producer's push chain, where the chain's
`push_chain` is the median producer's; with several traced calls both maxima are over every call's stamps, so
it is still a lower bound of the busiest producer's chain in any of them).
`--hop-summary OUT.json ...` puts every run's and token count's max over ranks side by side, one
column each. `--hop-clock-mhz` overrides the nominal 100 MHz `s_memrealtime` rate (the JSON keeps a
host-timed check, `clock_check_mhz`).

```bash
torchrun --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29651 petit_layer.py \
    --ts-src "$TS_SRC" --profile dsv41_flash --tokens 6 --active-ranks 1 --mode graph --layers 40 \
    --reps 5 --hops --out hops-dp4-b1.json
python3 petit_layer.py --hop-table hops-dp4-b1.json
```

`--shared-expert` under `TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1` (a TokenSpeed with the switch): the shared expert's
MXFP8 weights are preshuffled in place after loading by the model's own call, the one its `post_load_weights` makes
last (`preshuffle_shared_expert`: the tree's `_preshuffle_mxfp8_weights(mlp, every_projection=mode == "all")`,
`SHARED_PRESHUFFLE_RULE`), so its GEMMs run the kernels that read the preshuffled weight; unset or `0` they stay
row-major (the switch's default preshuffles only the FP8 wo_a, which the shared expert has not), as on a tree
without the switch or the hook. The check records the mode (`shared_expert_check.preshuffle_mode`: `all`, `wo_a`,
`none`); the shared expert's output digest under `all` equals the row-major weight's (bitwise, r5-decgemm).

## EP8 input sharing controls

Use `--profile dsv41_flash_r32` with all eight sources active. Each token chooses six different physical slots out of 416. The offsets from its starting rank are `0 0 0 0 0 0` for `--routing dest1`, `0 0 1 2 2 4` for `dest4` and `0 1 2 3 4 5` for `dest6`. Six destinations leave no duplicate input to remove. The starting rank rotates with source, row and seed. After 104 rows, shift one extra rank for the next 104 to reach the other four ranks for each local slot and column. Each source hits every slot three times in 208 rows. Even for a partial rotation the eight sources together hit the same six local slots on each destination at every row in every control. Route weights use the same seeded draw across controls. The campaign runner supplies `--counts` and `--count-layer` together for all runs. Controls record their provenance only. Only `--routing counts` draws the recorded load and takes `--placement`.

`--route-summary` runs the same draw on CPU. For example, run `python3 "$PL" --route-summary --profile dsv41_flash_r32 --capacity 32768 --tokens 468,26934,32768 --routing dest4 --seed 0`. For recorded draws substitute the counts arguments below and put the same TokenSpeed tree on PYTHONPATH under the toolkit's no-GPU guard and CPU platform stand-in. In the benchmark JSON see `results[].routing.destinations` or use `--summary`. Histogram bucket i counts tokens that reached i ranks after physical placement, across all sources. `distinct_remote_hist` excludes the source. Compare `routes` with `distinct` and `remote_routes` with `distinct_remote` for logical input copies per layer. Neither copy counts nor the sampled placement establish elapsed time or live traffic.

Run this Bash fragment **inside the campaign's admitted eight-GPU job** after the distributed correctness and hang checks, with a clean tree implementing the switch on all ranks. Follow the campaign's locked-job and admission procedure with `GPU_LEASE_COUNT=8 GPU_JOB_ROCR_VISIBLE=1`. Use the toolkit root TK, campaign tools directory CT, TokenSpeed tree T, fresh output directory REC, recorded control directory RECS, 416-slot plan PLAN, allocated rendezvous port PORT_P and UTC deadline DL. Keep other switches at tree defaults. The recorded case uses the layer-9 input files of the campaign's `inputs/r2-pmoe/screen.sh` and the hash dispatch of its placed case. This is a benchmark fixture only. The router stand-in issues work before the fork and leaves the IDs unchanged.

```bash
set -euo pipefail
: "${TK:?}" "${CT:?}" "${T:?}" "${REC:?}" "${RECS:?}" "${PLAN:?}" "${PORT_P:?}" "${DL:?}"
counts=("$RECS"/1798199021.961562-DP{0,1,2,3,4,5,6,7}-TP0.expert-load.pt)
common="--profile dsv41_flash_r32 --active-ranks 8 --capacity 32768 --layers 4 --weights random --seed 0"
common+=" --shared-expert fork --router-standin --exact-io --warmup 10 --iters 50 --reps 3"
for route in dest6 dest1 dest4 counts; do
    for mode in graph eager; do
        tokens=468 kind=decode
        if [[ $mode == eager ]]; then tokens=26934,32768 kind=all; fi
        placement=()
        args="$common --mode $mode --routing $route"
        if [[ $route == counts ]]; then
            placement=(--petit-placement "$PLAN")
            args+=" --count-kind $kind --replica-dispatch hash"
        fi
        python3 "$CT/bench-lease.py" --toolkit "$TK" --deadline-utc "$DL" --heartbeat 30 \
            --out "$REC/$route-$mode" --petit off "$T" TOKENSPEED_PETIT_SHARE_INPUT=0 \
            --petit on "$T" TOKENSPEED_PETIT_SHARE_INPUT=1 --petit-layers 9 --petit-counts "${counts[@]}" \
            "${placement[@]}" --petit-tokens "$tokens" --petit-port "$PORT_P" --petit-nproc 8 \
            --petit-reps 1 --petit-timeout 900 --petit-args "$args"
    done
done
```

Inspect each window's command and admission status. The runner adds `--stages`. Use only the unmarked whole-call repetitions in `timing_ms`, exposed by `--rows` as `max_over_ranks_median_ms` (maximum across ranks per call, then median over calls, normalized per layer). This includes router, fork, routed and concurrent shared work, join and add. Marked calls run separately. Compare only approved pairs. After the lease, read the files on CPU with the same TK and REC.

```bash
set -euo pipefail
PL=$TK/tokenspeed/petit-layer/petit_layer.py
for route in dest6 dest1 dest4 counts; do
    for mode in graph eager; do
        d=$REC/$route-$mode
        pair=("$d"/petit-rep1/L9-{off,on}.json)
        python3 "$PL" --summary "${pair[@]}"
        python3 "$PL" --compare-exact "${pair[@]}"
        for side in off on; do
            python3 "$PL" --rows "$d/$side.csv" "$d/petit-rep1/L9-$side.json"
        done
        python3 "$TK/numerics/range_compare.py" compare --table "on=$d/on.csv" --table "off=$d/off.csv" \
            --key profile,routing,mode,tokens_per_gpu --metric max_over_ranks_median_ms --ratio on/off \
            --pool --bounds --digits 5
    done
done
```

`--exact-io` hashes each rank's BF16 input, physical int32 IDs and FP32 route weights together in that order. It checks eager against graph for all layers' routed outputs and their sums with the shared expert, outside timing. `--compare-exact` requires matching inputs, both outputs, replay checks and recorded settings except for the switch and output path. It cannot prove that the kernel used the switch. Confirm that with the target tree's own tests. The distributed test's original reference, tolerances, pass flags and failure exit remain in force. A prompt path using 8-bit returns can fail the generic BF16 reference on both sides. Equal bytes across those runs establish parity only. Keep the failures visible and require the separate 8-bit reference and protocol checks before interpreting a timing difference.

### Declaring 8-bit prompt returns

The default `--reference bf16` keeps the distributed test's BF16 check and tolerance. For a new EP8 prompt check, add `--reference route-i8` to the layer command or its `--petit-args` string on **both** sides. For example, the argument string for the six-destination prompt pair above is

```bash
set -euo pipefail
args="--profile dsv41_flash_r32 --active-ranks 8 --capacity 32768 --layers 4 --weights random --seed 0"
args+=" --shared-expert fork --router-standin --exact-io --warmup 10 --iters 50 --reps 3"
args+=" --mode eager --routing dest6 --reference route-i8"
```

Use the runner's `--petit-tokens 26934,32768` for that example. Keep the 468-row control separate on the default reference. The choice never changes dispatch. It requires eight active ranks, `dsv41_flash` or `dsv41_flash_r32`, Petit's own tiles, and a layer run without `--post` or a plan switch. Before timing, every requested count must pass both the workspace's round capability check and the launch module's local 8-bit selection, including any environment overrides.

The sparse check calls TokenSpeed's `_route_reference` before reduction, multiplies by the actual FP32 route weights, rounds each route to BF16, then calls Petit's `RouteI8CombineReference`. This checks the returned BF16 output with zero absolute and relative tolerance. The JSON records `args.reference`, the codec source and tolerance under `tokenspeed.test.route_i8`, and the original BF16 errors under `bf16_diagnostic` in each sparse check. The selected reference, finiteness, replay and fork checks still decide success. Exact I/O remains an independent comparison.

All three refreshes use sparse weights, including runs with `--weights random`. Only `--weights test` and `--weights same` also have a numerical reference for the timed inputs. With random weights, `timed_inputs_check` stays null. Keep the separate protocol tests and exact I/O checks. Historical JSON retains its original verdict.

For a CPU check, use a compatible TokenSpeed tree with the distributed test and 8-bit helpers, the toolkit checkout and a private writable cache. No rendezvous or layer launch is needed.

```bash
set -euo pipefail
: "${TK:?}" "${T:?}" "${XDG_CACHE_HOME:?}"
export TS_SRC="$T" TS_KERNEL_TEST="$T/tokenspeed-kernel/test" CPU_TESTS_PLATFORM_STANDIN=1
export PYTHONPATH="$TK/tokenspeed/cpu-tests:$T/tokenspeed-kernel/python:$T/tokenspeed-kernel-amd/python:$T/python"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$TK/board/no-gpu/no-gpu-run" -- python3 -m pytest -q -s -p no:cacheprovider \
    "$TK/tokenspeed/petit-layer/test_petit_layer.py" -k 'route_i8_reference or compare_exact or test_ready or fused_prompt'
```

## Check ready tiles before timing

The two-file `--compare-exact OFF.json ON.json` still compares input sharing, including matching failures of the independent reference. Add `--switch TOKENSPEED_PETIT_READY_TILES` for the stricter scheduling comparison. Force `TOKENSPEED_PETIT_READY_TILES=0` on the first side and `=1` on the second, with `TOKENSPEED_PETIT_SHARE_INPUT=0` explicitly set on both. Confirm the switch actually runs with the target tree's distributed prompt, decode and movement tests first. A digest match cannot show that a scheduler ran.

Use the same placed EP8 runner and eight input records as above. Run the following cases in order, each with its own check and timing directories. Use the same settings for each pair and both phases.

| Rows per rank | Mode | Count kind | Reference |
|---|---|---|---|
| 32768 | eager | all | route-i8 |
| 26934 | eager | all | route-i8 |
| 426,468,486,510,522,558,594,636 | graph | decode | bf16 |

For example, for the first case use `--petit-tokens 32768`, `--petit-layers 9`, `--petit-placement "$PLAN"` and the following `--petit-args` value. Keep the runner's other settings and admission checks. Pass both switch assignments together as each config's ENV argument.

```bash
set -euo pipefail
args="--profile dsv41_flash_r32 --active-ranks 8 --capacity 32768 --layers 4 --weights same --seed 0"
args+=" --shared-expert fork --router-standin --exact-io --warmup 10 --iters 50 --reps 3"
args+=" --routing counts --replica-dispatch hash --unmarked-only --mode eager --count-kind all --reference route-i8"
off="TOKENSPEED_PETIT_READY_TILES=0 TOKENSPEED_PETIT_SHARE_INPUT=0"
on="TOKENSPEED_PETIT_READY_TILES=1 TOKENSPEED_PETIT_SHARE_INPUT=0"
```

1. Run the pair with `--petit off "$T" "$off" --petit on "$T" "$on"` and `--petit-args "$args --check-only"`. This runs the usual eager, capture, replay, one-stream and numerical checks. It skips repetition warmups, timings and stage marks even if the runner adds `--stages`. The first-call compilation diagnostic remains. Each result has empty `timing_ms` and contributes no CSV rows.
2. Require both commands and windows to pass. With `D` set to that pair's output directory, run `python3 "$PL" --compare-exact "$D"/petit-rep1/L9-{off,on}.json --switch TOKENSPEED_PETIT_READY_TILES`. Stop on failure. This checks the clean source, tool, runtime, placement and routing records, every requested size, every rank's three refreshes and timed-input reference, replay, input, routed output and sum through the fork's final add. A failing BF16 diagnostic is allowed only under the exact weighted 8-bit reference.
3. Run the pair in a fresh directory with `--petit-args "$args"`. Each side checks the actual return selectors and gathers all ranks' verdicts before timing. `--unmarked-only` suppresses the runner's extra marked passes. Repeat the window and exact comparisons on this pair before reading `--rows`. The comparator compares the two files of one phase. The caller controls the sequence and must keep the two phases' settings identical except for `--check-only` and output paths.

## Fused prompt experiment

Use the placed eager prompt settings above with `--petit-tokens 32768,26934`, the all-step counts for layer 9, hash dispatch and `--petit-unmarked`. Leave `TOKENSPEED_PETIT_READY_TILES` unset, including on the control. Use the following ENV strings with the existing runner.

```bash
set -euo pipefail
off="TOKENSPEED_PETIT_FUSED_PROMPT=0 TOKENSPEED_PETIT_SHARE_INPUT=0"
on="TOKENSPEED_PETIT_FUSED_PROMPT=1 TOKENSPEED_PETIT_SHARE_INPUT=0"
```

First require the target tree's distributed `fused_prompt_ep8` selection test on all eight ranks. The layer queries `MegaMoEFusedPrompt(solution_id, num_tokens)` in the distributed test's Petit launch module at each size. This must return the actual Boolean dispatch decision. A missing selector, a fallback, active ready tiles or active input sharing stops the run. The existing launch wrapper also checks the actual `Kernels` request for `fused_prompt`, `route_i8`, `ready_tiles` and `share_input`. This catches a selector bypass due to input layout. Use the distributed test to verify execution.

The caller runs the off/on pair with `--check-only` first and requires both admitted windows and a successful comparison before launching the timed pair in a new directory. Compare again after timing. For each pair set `D` to its directory and run

```bash
set -euo pipefail
python3 "$TK/tokenspeed/petit-layer/petit_layer.py" --compare-exact "$D"/petit-rep1/L9-{off,on}.json --switch TOKENSPEED_PETIT_FUSED_PROMPT
```

The JSON adds `"experiment": "fused_prompt"` and `results[].per_rank[].fused_prompt` (false off, true on). Both phases retain launch geometry, input, routed and final output digests and the three refreshes plus the timed-input reference. The weighted route-i8 check must pass exactly. BF16 remains diagnostic. Each precheck result has `timing_ms={}`, while a timed result has only `timing_ms.eager`. The CSV switch label includes `experiment=fused_prompt`. The campaign reader can keep calling `check_ready_record(record)` to validate each placed record and normalize its plan before comparing a timed side to its own precheck.

## Common prompt experiment

Use `--common-prompt` to compare three choices in **one EP8 process group per phase** on a prequalification build. The experiment holds each placement fixed, uses synthetic sparse expert weights and a router stand-in, and changes no production defaults. It cannot establish a served gain. Require the integrated distributed `-k common_prompt_ep8` test first, including live movement, mixed and empty peers, exact weighted returns and graph transitions. Require one pass and no skips on each rank.

Only set `TOKENSPEED_PETIT_SHARE_INPUT=0` among Petit switches. Leave fusion and ready tiles absent. The driver uses the actual launch module returned by the distributed test. Between synchronized arms it sets `(kFusedPromptForced, kCommonPrompt)` to `(False, False)` for off, `(None, False)` for local and `(None, True)` for common. The integrated tree must default to local and accept `min_num_tokens_per_gpu` at `kernel_moe_apply`. The experiment adds this argument beside the maximum in its copy of the test closure if missing. Both come from the caller's counts. No collective is added to the layer. The harness synchronizes and gathers checks and samples outside the intervals.

### Work and checks

`common_vectors()` owns the cases. `COMMON_MIX` holds five complete Mix dispatches in a short slice of the admitted pipe-hour-H profile, 2026-12-28 at 19:02:41–53 UTC. Rank-zero timestamps identify each dispatch. The fields are logged input tokens including verification, new sequences, and running requests minus new sequences, in DP order. Four through eight ranks qualify at 26934–32768. These examples cover each eligibility count without weighting by frequency or selecting by duration. The two shortened cases retain the full caller counts and use upper bounds of 128 rows per new sequence plus six per decode request, clipped to the local extent. Completion flags are unavailable. The local extent still controls legal fusion and INT8 requests. A peer whose input shrinks below 4096 must still build an INT8-capable writer when the original maximum is large.

The boundary pair replaces only the smallest mix7 input with 26933 or 26934, then rotates all eight roles. The idle stress case covers both return formats and excludes the union of experts on rank 0 in the two maps, giving a fused-eligible source no inbound work and an empty source inbound work. There is no uniform sweep. Each of the 24 vectors runs on both snapshots. The first is the placed screen's 416-slot two-objective map. The second runs TokenSpeed's vector LPT planner on the all-step layer 9 counts as a single objective. These are fixed models of placement, not recovered live maps. Both use layer 9 of the same eight all-step records from the placed screen, in DP0–7 order. The owner checks the int64 row digests, draws six distinct logical experts per token with seed equal to source rank, maps each route by TokenSpeed's per-route hash and installs the logical sparse weights at the corresponding slots.

Before measurements each rank checks eager and captured launches and replays on the same heap. It checks the requested precision, capable writer, producer count, compute width, observed kernel sequence, dispatch and fused progress, and actual slot sends. The off result must pass the distributed test's exact weighted reference. Match the useful wire bytes (5280 for flagged rows, 10240 for BF16), BF16 routed output, shared sum against one stream, and the dependent V4.1 residual update byte for byte. The graph replay overwrites poisoned destinations. Check all four shared MLPs in eager mode and the first in capture. Each measured block checks progress and the final outputs again. The reader compares all per-rank digests and checks across phases, and logical inputs and outputs across plans. Any failure invalidates the comparison.

### Wrapper interface

Use the campaign's `SCREEN=common` wrapper in a single eight-GPU lease with separate admission windows for distributed qualification, precheck, timed and diagnostic runs. The following is the interface inside that wrapper once qualification passes. Set TK to this toolkit, CT to the campaign tools, T to the clean integrated tree, RECS to the input directory, PLAN to the 416-slot plan, REC to a fresh absolute run directory, PORT_P to the reserved rendezvous port and DL to the UTC deadline. The wrapper supplies the lease, process checks, grace renewals, admission and telemetry. A single `--petit` entry runs all three arms. Use the same arguments and paths in every phase. The runner requires `--petit-tokens` as a transport argument. Use 32768 (also accepts the older 32768,26934) without adding any uniform case.

```bash
set -euo pipefail
: "${TK:?}" "${CT:?}" "${T:?}" "${RECS:?}" "${PLAN:?}" "${REC:?}" "${PORT_P:?}" "${DL:?}" "${GPU_LEASE_GRACE_FILE:?}"
PL="$TK/tokenspeed/petit-layer/petit_layer.py"
counts=("$RECS"/1798199021.961562-DP{0,1,2,3,4,5,6,7}-TP0.expert-load.pt)
args="--common-prompt --profile dsv41_flash_r32 --active-ranks 8 --capacity 32768 --layers 4 --weights same --seed 0"
args+=" --shared-expert fork --router-standin --exact-io --warmup 10 --iters 50 --reps 3"
args+=" --routing counts --replica-dispatch hash --mode eager --count-kind all --reference route-i8"
files=()
for phase in check timed diagnostic; do
    touch "$GPU_LEASE_GRACE_FILE"
    dir="$REC/$phase"
    extra=--check-only
    if [[ $phase != check ]]; then
        printf -v extra '%s %q' --common-check "${files[0]}"
        if [[ $phase == diagnostic ]]; then extra+=" --diagnostic"; fi
    fi
    python3 "$CT/bench-lease.py" --toolkit "$TK" --deadline-utc "$DL" --heartbeat 30 --out "$dir" \
        --petit common "$T" TOKENSPEED_PETIT_SHARE_INPUT=0 --petit-layers 9 --petit-counts "${counts[@]}" \
        --petit-placement "$PLAN" --petit-tokens 32768 --petit-port "$PORT_P" --petit-nproc 8 \
        --petit-reps 1 --petit-timeout 14400 --petit-unmarked --petit-args "$args $extra"
    python3 "$TK/serving/gpu_admission.py" rejudge --window "$dir/win/petit-rep1-L9-common"
    files+=("$dir/petit-rep1/L9-common.json")
    nice -n 19 taskset -c 224-255 python3 "$PL" --read-common "${files[@]}"
done
```

`--common-check CHECK.json` additionally binds each timed or diagnostic case to the prior precheck before sampling. Each invocation independently checks its own three arms. Use `--read-common CHECK.json [TIMED.json [DIAGNOSTIC.json]]` in that order, also after the lease. The reader refuses incomplete cases, settings or input drift, bad checks, fallback, order changes and invalid samples. It prints loads, repetition rows, diagnostic events if provided, and the median ratios and opposite-extreme ranges from `numerics/range_compare.py`. Only the timed phase contributes timing samples. Do not feed these multi-arm records to the uniform `--rows` or `--compare-exact` modes.

For CPU inspection, use the guarded Python environment in “Declaring 8-bit prompt returns” with the same T and TK. Set the shell variables above for the input records and plan. No lease is needed for these checks.

```bash
set -euo pipefail
: "${TK:?}" "${T:?}" "${RECS:?}" "${PLAN:?}" "${XDG_CACHE_HOME:?}"
export TS_SRC="$T" TS_KERNEL_TEST="$T/tokenspeed-kernel/test" CPU_TESTS_PLATFORM_STANDIN=1
export PYTHONPATH="$TK/tokenspeed/cpu-tests:$T/tokenspeed-kernel/python:$T/tokenspeed-kernel-amd/python:$T/python"
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cpu=(nice -n 19 taskset -c 224-255 "$TK/board/no-gpu/no-gpu-run" --)
"${cpu[@]}" python3 -m pytest -q -p no:cacheprovider "$TK/tokenspeed/petit-layer/test_petit_layer.py" -k 'common_prompt or route_i8_reference or compare_exact or test_ready or fused_prompt or extract_closures or shared_expert_fork or router_standin'
TOKENSPEED_PETIT_SHARE_INPUT=0 "${cpu[@]}" python3 "$TK/tokenspeed/petit-layer/petit_layer.py" \
    --common-prompt --route-summary --tokens 32768 --profile dsv41_flash_r32 --active-ranks 8 --capacity 32768 \
    --mode eager --layers 4 --weights same --seed 0 --shared-expert fork --router-standin --exact-io \
    --reference route-i8 --count-kind all --replica-dispatch hash --routing counts --count-layer 9 \
    --placement "$PLAN" --counts "$RECS"/1798199021.961562-DP{0,1,2,3,4,5,6,7}-TP0.expert-load.pt --warmup 10 --iters 50 --reps 3
```

### Clocks and interpretation

Each timing repetition rotates the first arm, starting at (case index + repetition) modulo three in off, local, common order. The endpoint order alternates. Two independent unmarked intervals end at the shared addition and at `v41_hc_post` respectively. Every call in the second interval consumes the sum with four copies of the input as residual, unit post coefficients and identity mixing. It measures one real dependent operation, not the next complete layer. The idle rank still runs Petit and skips empty arithmetic. After ten warmup blocks, each of 50 samples spans four calls using the same routed weights and four seeded shared MLPs. Divide by four and take the maximum of eight local elapsed times per sample before taking the repetition median. This is not the difference of absolute timestamps on different devices. There are no timing marks inside either interval.

`--diagnostic` records a separate single call per arm and repetition after warmup. `device_ms` gives local event offsets from a synchronized anchor, including router completion, projection and combine launches, routed completion, shared gate/up and down ends, join, addition and consumption. The fused launch exposes only its outside edges. Separate combine start is a proxy for arrival, not a publication timestamp. Use `anchor_before_ns` and `anchor_after_ns` on the shared host monotonic clock to bracket the origin of each rank's offsets. Alignment is approximate and includes calibration uncertainty, event overhead and clock drift. Use a correlated kernel trace for fine cross-device order. The reader preserves source-to-slot counts and reports destination routes, hottest slot, 32-row blocks and 128-row tiles, with rounding per slot. Only the fused path uses the 128-row scheduling unit here.

Record command and admission verdicts, foreign processes, sampler gaps and per-GPU KFD evictions for every window. Enable `GPU_JOB_GPU_METRICS_EVERY_S=1 GPU_JOB_LEASE_STATUS_EVERY_S=5 GPU_JOB_HOST_CPU_EVERY_S=5` on the lease owner. Use `profiling/gpu_activity.py gpu-window` for sclk, mclk, power, temperature and busy samples by PCI bus, plus its eviction timeline and host memory records. Block `start_utc_ns` and `end_utc_ns` are rank-zero host brackets for correlation, not device durations. Missing samples cannot establish equal clocks. Compare unchanged dispatches first. Trace waits to the work or arrival that caused them and give them no separate credit.

## Joint decode and prompt EXPERIMENT

Use `--joint decode` or `--joint prompt` on an integrated TokenSpeed tree with the distributed joint tests and the two model contexts. The control keeps the served local policy. Decode compares off, routed schedule only, shared projections only and joint. Prompt compares unchanged local fusion, prologue only, shared projections with rounded down and fused add, and both. There is no comparison against common selection. The sole Petit environment variable must be `TOKENSPEED_PETIT_SHARE_INPUT=0`. Leave dense selectors, layout and timing variables unset. Only the selected context may pack the exclusive shared weights. Its layout is restored between synchronized arms. This experiment fixes the routing inputs and map within each comparison. It does not run attention, a router prediction, a complete decoder or a server.

### Inputs and qualification

Use the Flash-1017 snapshot and two-objective 416-slot plan identified in `petit_joint.INPUTS`. The eight DP0–7 expert-load records are the first set of the rebuild campaign's placed drift run. `python3 "$PL" --joint-export "${records[@]}" > "$COUNTS"` converts them once to a portable JSON with per-source decode and prefill histograms for all 40 layers. Use either this one JSON or the eight ordered files as `--petit-counts`. The reader of the inputs checks the int64 payload digest as well as the map, model index and configuration file hashes. Supply a clean checkpoint from the named revision. The driver does not hash hundreds of GB of shard contents at startup.

For layer i and source r, seed 1009i + r draws six distinct logical experts per row from that source's histogram with the owner's 1e-6 floor. Random positive scores from the same generator are normalized to 1.5. TokenSpeed hashes the logical IDs onto physical replicas and counts live slots. The predetermined IDs and scores replace top-k selection only. Input rows come from checkpoint embeddings at (32768r + row) modulo vocabulary size, repeated over four residual copies. Each step runs the checkpoint's FFN mixing, the actual placed routed and shared branches, rounded addition, post-mix and, when consumed, the next input mix and norm. Decode feeds that output to the next expert step. The attention between expert layers is outside this experiment.

* Decode uses all 40 target layers (2 + 18 + 20), the 12 six-row buckets 432 through 498 and bypasses 426 and 504. Each vector in `DECODE` gives the eight source request counts before multiplying by six. All ranks launch at the largest extent. Only the live prefix dispatches and counts. Repeat 468 after exchanging all 52 slots between neighboring ranks in place.
* Prompt uses the 24 `common_vectors()` cases and equal 26933, 26934, 26935, 32767 and 32768, on each map. Full calls use layer 9. The two narrowed upper bounds use layer 29, original total and maximum, and no trusted minimum. The short and long roles rotate together. In the idle case exclude the union of destination 0's experts across both maps. Rank 7 has no input but receives work. The adjacent exchange keeps that possible. The distributed owner additionally exercises delayed peers, concentrated and refreshed traffic, a cyclic one-rank move and replays without recapture.

Before timing, require all eight distributed passes and a separate complete check file. Every phase rechecks each case. Inspect actual eager and capture submissions including schedule, grid, return precision and stream. Compare canonical source/route keys, dispatched and intermediate bytes, weighted returns, ordered FP32 sum rounded to BF16, filler zeros, shared input and activated codes and scales, gate/up, down, sum, post and next input. Only the diagnostic eager comparison exposes the prompt kernel's extra down store. Eager outputs without the diagnostic store and poisoned graph replays must also match. Verify progress counters and actual live slot loads. Require the same checks across phases and the same logical data and results across movement. An error, timeout, skip or mismatch stops the screen. Start diagnosis with identical inputs on the unchanged arm.

For padded decode the EXPERIMENT also needs a padded eager reference. Ordinary Petit assumes an eager call is fully live. Its separate Combine writes only the live prefix. During eager qualification only, the driver enables TokenSpeed's startup zeroing path just inside the pre-launch filler clear. This does not change capture, replay, full ranks or the joint reducer. All drawn IDs are valid, so both slot and inverse logical checks cover every row. Only live rows count and return wire bytes. The reference requires all routed filler bytes to be zero. Decode retains every routed output alongside the sums for poisoning and byte comparison on replay, including both endpoints. A failure reports the requested arm and selected path separately, since all arms select off at the two bypass widths.

## Residual reader EXPERIMENT

Set `EXPERIMENT_MODE=residual` in the wrapper below. Only this mode compares `off` with `reader`. Both use normal local routing and the same auxiliary shared stream. Only the latter enters `petit_residual_experiment()` during eager execution or recording. It splits the local FFN return at eligible rows. The next prepared attention join reads both terms and rounds their sum to BF16 before post-mapping. No new weight layout or runtime switch is required. This is prequalification on sampled routes with fixed movement snapshots, extra matched buffers and controlled peer delays.

Use the joint counts export, placement, checkpoint, widths, seeds and rotations above. Run **every** decode width on both maps (28 cases) and all 58 prompt cases. A decoder prompt with only upper bounds, idle rows, both neighboring decode widths and subthreshold prompts keep the original addition. Layers 0 and 13 precede Engram, 19 and 20 end stages and 39 has no successor. They finish the post on the control path. The 35 other decode joins use MegaMHC at these widths. Full eligible prompts use the shifted projection and finish. Assert the submitted post kernel and actual input identities. Compare an extra rounded tile store only in diagnostic qualification, never in timing. Check residual, next mixes, normalized rows, codes, scales, and the following checkpoint QKV projection byte for byte. Poison returned storage and the final live wire before replay, delaying rank 3 by 50 ms. The distributed tests also refresh routes and inputs and move slots without recapture.

`boundary` ends after post and normalized input including quantization where applicable. `next` adds the attention projection reading those codes and scales at each nonfinal layer. As in joint, normalized rows feed the next FFN. This omits the attention core, Engram lookup, routing predictor and the final vocabulary head. Separate marks use `terms` for producer return, `post` for the complete input boundary and `next` for projection completion. The split sum has no separate event. A faster boundary alone is insufficient. Check the limiting rank through consumption and use only unmarked samples. Keep the raw files and bind them to the campaign windows.

### Campaign wrapper interface

The campaign screen owns lease, admission, test receipts and telemetry. The block below prints its complete command plan by default. For execution extend the campaign's `inputs/r2-pmoe/screen.sh` in the granted campaign checkout first. Put these calls inside its single eight-GPU `locked-job.sh` lease. Set `GPU_LEASE_COUNT=8`, `GPU_JOB_ROCR_VISIBLE=1`, the request's sole-lease file and the telemetry settings above. Use the wrapper's port checks and absolute paths. TK is this clean toolkit, T the clean integrated TokenSpeed clone, CT the campaign tools directory, REC a fresh absolute output directory, CHECKPOINT the snapshot directory, PLAN the plan file, COUNTS the portable JSON, DL the UTC deadline and PORT_T and PORT_P two reserved ports. KIND is decode or prompt. EXPERIMENT_MODE defaults to joint. Use a fresh REC per KIND.

In live mode the screen must supply its `test_passed` and `experiment_window` functions adapted to the selected node names and the single switch, with the same controls as common. Require one attempt and one matching PASSED line for each rank, no skips, the correct imported tree, selection and port, one clean toolkit and TokenSpeed revision, the same lease group, all eight devices, successful command and admissible window before continuing. Use the screen's window reader, rejudge and telemetry for each step. Neither the toolkit reader nor a dry plan grants admission. The joint distributed prompt test also internally checks common eligibility as a correctness stress. It does not time it.

```bash
set -euo pipefail
: "${TK:?}" "${CT:?}" "${T:?}" "${REC:?}" "${DL:?}" "${PORT_T:?}" "${PORT_P:?}" "${COUNTS:?}" "${CHECKPOINT:?}" "${PLAN:?}"
case "${KIND:?}" in decode|prompt) ;; *) exit 2 ;; esac
EXPERIMENT_MODE=${EXPERIMENT_MODE:-joint}
case "$EXPERIMENT_MODE" in joint|residual) ;; *) exit 2 ;; esac
PL="$TK/tokenspeed/petit-layer/petit_layer.py"
F=test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py
control=TOKENSPEED_PETIT_SHARE_INPUT=0
case_name="${EXPERIMENT_MODE}_${KIND}_ep8"
node="test_distributed_petit_$case_name"
driver=(python3 "$CT/bench-lease.py" --toolkit "$TK" --deadline-utc "$DL" --heartbeat 30)
if [[ ${DRY:-1} == 1 ]]; then
    driver+=(--dry-run)
else
    [[ $DRY == 0 ]]
    declare -F test_passed experiment_window
    touch "${GPU_LEASE_GRACE_FILE:?}"
fi
d="$REC/$case_name"
extra=()
if [[ $EXPERIMENT_MODE == joint && $KIND == prompt ]]; then
    vectors=$(PYTHONPATH="$TK/tokenspeed/petit-layer" python3 -c 'import json,petit_layer; print(json.dumps(list(petit_layer.common_vectors())))')
    printf '%s\n' "$vectors" | sha256sum
    extra+=(--tests-step-env "$case_name=EXPERIMENT_PROMPT_VECTORS=$vectors")
fi
"${driver[@]}" --out "$d" --tests "$case_name" "$T" "$F" --tests-select "$case_name=$node" \
    --tests-torchrun "$case_name=8" --tests-cap "$case_name=14700" --tests-step-env "$case_name=$control" \
    --tests-step-env "$case_name=TESTS_JOB_MASTER_PORT=$PORT_T" --tests-step-env "$case_name=TESTS_JOB_TIMEOUT=14400" \
    --tests-step-env "$case_name=PYTEST_ADDOPTS=--color=no" --tests-step-env "$case_name=PET_TEE=3" \
    --tests-step-env "$case_name=PET_LOG_DIR=$d/ranks" "${extra[@]}"
if [[ ${DRY:-1} == 0 ]]; then
    python3 "$TK/serving/gpu_admission.py" rejudge --window "$d/win/tests-$case_name"
    experiment_window "tests-$case_name"
    test_passed
fi
files=()
name="${EXPERIMENT_MODE}_$KIND"
for phase in check timed diagnostic; do
    case_name="$name-$phase"
    d="$REC/$case_name"
    printf -v args '%s %s %s %q %s %s' "--$EXPERIMENT_MODE" "$KIND" --checkpoint "$CHECKPOINT" --phase "$phase"
    if [[ $phase != check ]]; then
        printf -v args '%s --%s-check %q' "$args" "$EXPERIMENT_MODE" "${files[0]}"
    fi
    if [[ ${DRY:-1} == 0 ]]; then touch "$GPU_LEASE_GRACE_FILE"; fi
    "${driver[@]}" --out "$d" --petit "$name" "$T" "$control" --petit-layers 9 --petit-counts "$COUNTS" \
        --petit-placement "$PLAN" --petit-tokens 32768 --petit-port "$PORT_P" --petit-nproc 8 \
        --petit-reps 1 --petit-timeout 21600 --petit-unmarked --petit-args "$args"
    files+=("$d/petit-rep1/L9-$name.json")
    if [[ ${DRY:-1} == 0 ]]; then
        python3 "$TK/serving/gpu_admission.py" rejudge --window "$d/win/petit-rep1-L9-$name"
        experiment_window "petit-rep1-L9-$name"
        python3 "$PL" "--read-$EXPERIMENT_MODE" "${files[@]}"
    fi
done
```

Layer 9 and 32768 in the runner arguments identify one invocation per phase. The toolkit expands the complete matrix described above. Each phase produces one EXPERIMENT JSON. The reader accepts cumulative prefixes of check, timed, diagnostic in that order. It requires all cases, rank checks, arm order and endpoints, matched input and output digests, exact repetition counts and complete separate marks. It prints the repetition rows and conservative arm/control ratios. It flags resolution only for disjoint ranges and a relative change exceeding twice the larger sample relative SD.

Each timed block warms ten times then takes 50 unmarked device-event samples. Decode replays one 40-layer graph per sample for four repetitions. Prompt uses four eager calls to the same fixed layer per sample for three repetitions. The first arm rotates with case and repetition. The order of the two intervals alternates. For joint, post stops at the last residual update and next includes its consumption. For residual use the endpoints above. Divide each sample by its call count, then take the maximum across ranks before the repetition median. Exact comparisons, progress reads, packing and synchronization checks sit outside the timer. Separate diagnostic runs use a new marked graph for decode and eager events for prompt. Each rank brackets a synchronized origin with monotonic before_ns and after_ns. Interpret device_ms within that uncertainty. The shared mark includes any split reduction. An inseparable launch exposes only its boundaries. Check whether the benefit survives consumption across the mixed cases and original placements, including negative results and unchanged dispatches. Give waits no independent credit. No layer result is a score.
