# tokenspeed/step-timing/ — time each component of a decode step (test-only)

Splits one TokenSpeed decode step into components (attention parts, router, Gluon Petit MoE
stages, shared expert, norms, output head) by recording GPU timing events at component
boundaries inside the captured decode graph. Used when kernel profilers do not work; see
`profiling/README.md`. It patches a **copy** of TokenSpeed, never the checkout you serve from,
and the timing events slow the graph, so numbers from it are labelled instrumented.

| File | Role |
| --- | --- |
| `instrumentation.diff` | The patch, against TokenSpeed `1be88db0a7b020d1cc45241eb02935c03d692335` (DeepSeek V4.1 model, MoE and DSpark draft files, forward step, Gluon Petit `mega_moe.py`, new `runtime/utils/step_timing.py`); the version against `e8fd096ed80112d6108725bad1fbdc3accb0a559` is this file at toolkit `98f245c1b56f1e3fb0b5bcbd0e0c3e0704a83b57` (`git show 98f245c1b56f1e3fb0b5bcbd0e0c3e0704a83b57:tokenspeed/step-timing/instrumentation.diff`) |
| `timed.sh` | Run `ts serve` (or any command) with the patched copy first on `PYTHONPATH` and the `TS_STEP_TIMING_*` variables set |
| `analyze_step_timing.py` | Turn the per-rank dumps into a per-component breakdown and the graph-replay span against the serving step (below); `--stage-json` (with `--stage-selected`) restricts it to one retained-KV stage, `--benchmark-json BJ --window PHASE-cC` to one phase x concurrency of an amd-tracking matrix run (windows of `../serving/e2e_decompose.py` `phase_windows`, e.g. `measured-1-c1`); `--self-test` runs without a GPU |
| `test_step_timing_module.py` | CPU test of the runtime module the patch adds (`step_timing.py`, read from `instrumentation.diff`) with a fake `torch`: sampled spans, the GPU step to the next forward and its kind, harvesting (`SYNC=1`: a sampled replay or eager step is read before the next one re-records its markers; `SYNC=0`: only completed records, markers not completed written as `null`), and the analyzer on such dumps |
| `categories.json` | Kernel-name to category map for DeepSeek V4.1, the project-specific input to `profiling/analyze_trace.py` |
| `kernel_components.py` | The decode plan's components of one kernel-traced DeepSeek V4.1 decode step (`profiling/analyze_trace.py --detail` `step_kernels.csv` of a rocprofv3 trace): kernels are assigned by their position in the layer (the FP8 GEMM, the Iris all-reduce and the mHC kernels serve several components), then ms per step, idle gaps and us per layer per component, kernels per layer type (plain; indexer layers 2/8/14, 20, 24-36), the K1/K2 monokernel fold (launches and idle gaps removed; `K2 served` = sparse MLA through the pre-FFN seam), TokenSpeed dev's `--decode-monokernel` launches as their own components and parts `K1` (`k1_kernel`, `front_kernel`) and `K2` (`attn_wo_kernel`), Petit EP's MegaMoE launches (`MegaMoEStage1` the expert dispatch, with the `MegaMoEQuantizeMxFp4Kernel` and `__amd_rocclr_copyBuffer` launches before it that prepare it, `MegaMoEStage2` the routed experts, `MegaMoECombine(Residual)` the expert combine; with no post-MoE all-reduce the layer closes after the combine) and `--list-layers` / `--list-outside` kernel listings; `--parts parts.json` maps every kernel to the decode gap table's fixed parts (attention, indexer+topk, routed experts, expert dispatch, expert combine, router, shared expert, dense projections, all-reduce/communication, norms+elementwise, sampling+verification, DSpark draft, glue, idle gaps, other) and gives ms per part traced and net of `--tax-us`, the idle gaps against `--wall-us`, and with the geometry columns of `analyze_trace.py --detail` a per-symbol, per-launch-shape `--parts-csv` (workgroups against `--cus`, VGPRs, LDS, scratch, waves per CU; LDS by `analyze_trace.py`'s `LDS_RULE`: `lds_static_bytes` traced, `lds_bytes` from `--kernel-lds`, the table's cell the total or the static size marked `s`), the launches with fewer workgroups than CUs and `--parts-json` part totals; `--region-part REGION=PART` makes a step region of a symbol or hybrid parts file one part (e.g. `parts-ts-dp2tp2.json` with `decode=decode rows (graph step)`: a TokenSpeed Mix round's extend forward by part beside its decode rows); `--mean-parts OUT PARTS_JSON...` averages one-step `--parts-json` files part by part (min/max per part, n_steps, sources; `--trim-wall F` drops steps above F x the median wall), e.g. the decode steps of one logged running batch (`../serving/batch_log.py trace-steps`), as one `--ts-parts` / `--ref-parts` input of `decode_floor.py`; tests in `test_kernel_components.py`; `--trace CSV...` reads rocprofv3 kernel traces of a busy server in `--collection-period` windows (per window, DP rank and step type: wall, GPU busy, idle, parts, kernels; collectives split into transfer and peer wait; `--clock-offset`, `--aiperf`, `--vllm-log`, `--rounds-log` place each window on the AgentX and server-log timeline; `--copies` (rocprofv3 `--memory-copy-trace` CSVs) adds each window's memory copies per direction and GPU (UMBP's KV offload to host DRAM runs on copy engines, invisible to a kernel trace); `--aggregate-phase` sums the profiling windows (with `--aggregate-until-utc TIME` only those whose steps end by TIME, the timed phase's end: a window in AIPerf's cancel grace is left out and the result equals `--aggregate-windows` of the windows kept; `phase_windows_until`, tests `test_phase_windows_until_leaves_out_a_window_past_the_timed_end`, `test_aggregate_until_utc_equals_aggregate_windows_of_the_kept`) with the decode / prefill shares per 1k generated and per 1k computed prefill tokens and a per-window table reconciling the trace's steps, rows and tokens with the log; `--work-source client-log` divides those by the AgentX output tokens and the server log's computed prefill tokens instead of the trace's own counts, the same work for two engines side by side; `--compare-traces LABEL=TRACE_JSON ...` (the first the reference) sets two engines' `--trace-json` aggregates side by side per part (decode GPU ms per 1k output tokens, prefill GPU ms per 1k computed prefill tokens, share of the traced rank-time) ranked by the last engine's excess over the reference at its own work, with a negative concurrent-overlap row (kernel time minus GPU busy time; test `test_compare_traces_concurrent_overlap_row`), with `--group ROW=PART,...` (e.g. vLLM's fused EP MoE and the parts it holds) and `--floor-decode` / `--floor-prefill FLOOR_JSON:TOKENS` (`decode_floor.py --out-json` floors per 1k tokens), and `--compare-steps TYPE=SHARE,...` the same sides per rank-step of each step type (decode-only, prefill-carrying: a TokenSpeed Mix round; a concurrent-overlap row so the parts add up to the wall) with each later side's excess over the reference's cost at its own work per step (decode requests from the trace or the logged Mix lines, computed prefill tokens), weighted by the step types' shares of its rank time (e.g. `../serving/e2e_decompose.py --step-kinds`), `--step-floor TYPE=FLOOR_JSON` floors per step and the last side's change against the one before (test `test_compare_steps_per_step_excess_at_own_work`); every later side's excess split into decode and prefill shares (`excess_by_side`), `--compare-windows` the last side's excess share per part in each of its windows alone (SD, range; a window without a decode-only step skipped) and `--compare-verdict PREV` each part holds or changed against side PREV (within max(the window spread, `--verdict-min-pp`, default 2), same top-3 rank; `--verdict-spread sd` the window SD (default), `range` max − min, `se` the standard error of the window mean, SD / √(windows kept), with the SD and the window count in its rows and table; `--compare-verdict` naming the reference itself judges each part of the last side by its own excess share against that tolerance, no rank condition, as naming the reference's trace twice and judging against the copy did) (tests `test_compare_windows_and_verdict`, `test_compare_verdict_spread_se`, `test_compare_verdict_against_the_reference`); `--compare-kernels PART[,PART]` adds, per side, those parts' kernels per step type (dispatches, dispatches per rank-step, total ms, us per dispatch) and each part's decode ms per 1k output tokens decomposed into decode-only dispatches per rank-step x us per dispatch / output tokens per rank-step, each later side's factors as ratios to the reference's, and the part's decode-only ms below the trace's per-window kernel list, which those figures leave out (test `test_compare_kernels_decode_decomposition`); `--part-roles PART` with `--role ROLE=KERNEL_REGEX` (repeatable, in order; the first regex that matches a kernel name gives its role, else `other`) lists PART's kernels per side (dispatches per rank-step of their step type, us per dispatch) and, per role, its decode and prefill shares by the attribution's convention (decode-only ms plus the prefill-carrying steps at the decode-only mean; the rest of the prefill-carrying ms) as ms per rank-step and per 1k output or computed prefill tokens, the part's time below the trace's per-window kernel list (`--trace` keeps each window's largest kernels per step type) as the role `(below the per-window kernel list)` so the roles add up to the part's row, prefill-only steps' kernels listed but in no share (tests `test_part_roles_per_kernel_and_role_shares`, `test_part_roles_and_compare_kernels_name_the_unlisted_time`); `--excess-units` (with `--compare-windows`) states each part's excess in units that other parts do not move: the whole trace's and each window's (last side - reference) decode ms per 1k output tokens and prefill ms per 1k computed prefill tokens with their window mean, SD and SE, the fixed-mix share (that excess at a fixed basis's output and prefill tokens over the basis's rank time; `--units-basis OUT,PRE,WALL_MS`, default the last side's own) with its window SD and SE, each part above `--verdict-min-pp` scaled down to it (its decode / prefill split kept) with the last side's per-1k figures that would put it there, and that tolerance in ms per 1k of each kind when the rank time per unit of work is F x the basis's (`--tolerance-scale F[,F]`, default 1); without it `--compare-windows` is unchanged (test `test_excess_units_fixed_basis`); `--excess-both-windows` adds the reference's own window SE (its windows against the last side's whole trace) and per part and unit the combined SE √(SE_last² + SE_reference²) with z = the whole excess / combined SE, whether two traces of one engine (a drift test) or two builds differ beyond both traces' window spread (tests `test_excess_units_both_windows_combines_the_two_sides_window_se`, `test_both_windows_and_work_prefill_options_on_the_command_line`); `--pool-windows` (`--compare-traces ANCHOR REF [REF ...]`) gives each reference's own window spread against the anchor's whole trace, alone and with every reference's windows pooled into one sample: per part the windows, the decode / prefill excess SE and the fixed-mix SD and SE at `--units-basis`, and the E_P below which a part can be called met when an E_P within the reference's SE of `--verdict-min-pp` is not resolved (`pool_windows`, test `test_pool_windows_each_reference_alone_and_pooled`); `--symbol-booking` with `--parts` (`--compare-traces REF [REF ...] BUILD`) lists BUILD's symbols that no earlier side has, per step type and part with dispatches per rank-step and ms, and whether the parts file books each by name (a rule naming the symbol, or a component the layer state machine gives by that symbol) or by position (the layer's phase, the step's region or the default part): gate (a)'s check that no new kernel lands in a part by position (`new_symbols`, `symbol_booking`, test `test_symbol_booking_by_name_or_position`); `--compare-work rows` divides every side's decode share by its own traced decode request-steps (vLLM `_rejection_kernel` workgroups, TokenSpeed `fused_decode_input_prep_kernel` workgroups, a TokenSpeed Mix round's decode rows from its logged Mix lines) x `--acceptance LABEL=AL` instead of the AgentX tokens the client log credits the windows (`decode-only-rows`: the decode-only steps' mean x both step types' steps, the attribution's own assumption), in the whole and per window, `--compare-prefill trace` the prefill share by the trace's derived prefill tokens where the parts file gives them, and `--work-table` (`--work-log LABEL=TS_SERVER_LOG`, `--work-table-part PART`) each side's work per window counted every way (AgentX tokens, request-steps, x acceptance, the server log's generated tokens, a part's decode ms per 1k both ways) (test `test_compare_work_rows_counts_decode_request_steps`); `--work-prefill` (with `--work-table`) adds each side's computed prefill tokens per window counted both ways, the server log's (vLLM's stats lines count a request's prompt less its cached tokens when its prefill completes) and the trace's (`step_shape_derived`), their paired difference (mean, SD, SE) and window rates, and `--work-metrics LABEL=SERVER_METRICS_EXPORT` (implies it; `--work-metrics-endpoint URL`, default the export's configured server-metrics URL) a vLLM side's AIPerf `server_metrics_export.json` beside them: the Prometheus iteration records (`vllm:iteration_tokens_total`: steps, tokens) and the prompt, cached and generation token counters per window (1 s timeslices prorated by their overlap) and over the whole profiling phase, whose computed prompt rate the trace's window mean rate is set against (`prefill_work`, `server_metrics_window`; test `test_prefill_work_counts_both_ways_and_the_iteration_records`); `rounds_in_window` gives the Decode lines' committed tokens and leaves their 0.00 acceptance lines out and `--compare-steps` counts a prefill-carrying type's untraced steps (Mix rounds) at the logged Mix lines' mean beside its few traced ones (tests `test_rounds_in_window_decode_line_tokens_and_accept`, `test_step_work_mix_rounds_beside_a_few_traced_steps`); `--trace ... --part-overlap PART=KERNEL_REGEX` instead gives, per step type, how much of PART's kernel time runs at the same time as kernels matching the regex on the same GPU, with both kernels' streams (e.g. `'shared expert=^MegaMoE'`: does the shared expert forked onto an aux stream run beside Gluon Petit; test `test_part_overlap_shared_expert_beside_moe`); `--trace ... --host-gaps CSV...` (rocprofv3 `--hip-runtime-trace` and `--marker-trace` CSVs of the same processes, e.g. `profiling/prof.sh trace` with `PROF_TRACE_EXTRA='--hip-runtime-trace --marker-trace'`) instead gives, per step type, every GPU-idle gap of at least `--host-gap-min-us` (default 10) by what the rank's host did meanwhile: host-late (the next kernel's launch call returned after the GPU went idle) or queued on the device, the host-late ms by HIP function and blocking call on the launching thread and outside any HIP call, by ROCTx range path (TokenSpeed's `nvtx_range` under `TOKENSPEED_NVTX=1`), by position (round boundary or inside the step) and by the kernel that ends the gap, per rank, and the forward thread's HIP calls per step (calls, us a call; e.g. a stream fork's `hipEventRecord` / `hipStreamWaitEvent` per layer) with `--host-gaps-json` (test `test_host_gaps_split_idle_by_host_activity`); `--trace ... --collective-skew` (`--skew-collective NAME=REGEX`, default Gluon Petit's `MegaMoEStage1` and `MegaMoECombine`) pairs each collective launch across the ranks' traces by time overlap and gives, per step type, collective and layer group (the step's first launch, the target layer types, the DSpark draft), the arrival skew, each rank's wait for the last arriver, the time after the last arrival, the last arriver's own duration (the collective with aligned arrivals), the min-duration split's peer wait, and the last arriver's pre-segment since its previous collective minus the ranks' mean by part, by kernel, idle (GPU gaps, named by the kernel launched after them) and overlap, which add up to the mean arrival wait; a cause table (peer wait as ms per rank-step and share of rank time), the first-to-last collective chain per layer, the rank most often late per layer launch, and with `--rounds-log` (`--log-lag`, `--agent-ranks`, `--chunk`) each rank's lateness against its logged decode requests, prompt tokens, extend-chunk position and new requests' cached tokens (test `test_collective_skew_arrival_wait_and_causes`); `--skew-shares TYPE=SHARE,...` (or `--skew-in SKEW_JSON` for a saved `--skew-json`) splits Gluon Petit's peer wait into causes A expert-load imbalance, B the prefill indexer at the chunk's position (ratio-2 full-scan layers), C uneven decode rows and D host gaps before Stage1, per step type and as an hour share weighted by the step types' shares (test `test_skew_cause_split_a_to_d`); `--pad-ladder N,N,...` (with `--collective-skew`: the decode graphs' capture sizes, the server log's `Capturing batches` list) adds, per decode-only step, the DP maximum of the ranks' traced decode requests rounded up the ladder (the batch a padded graph replay feeds every rank's MoE), the filler requests that adds and their share of the padded rows, and per collective and layer group the arrival wait, duration and time after the last arrival against filler and live requests (least-squares fits a + b x filler + c x live, Pearson r, filler quartiles, the padded batches' histogram; `dp_padding`), and `--skew-in SKEW_JSON --pad-attribution` prints those tables of a saved result and the filler-attributable ms a rank-step (each layer group's b x the mean filler x its instances a step, target layers and draft apart; `dp_padding_attribution`) (test `test_collective_skew_pad_ladder_filler_against_wait`); `--skew-rows` (with `--collective-skew`) adds per decode-only step the ranks' traced decode requests and, with `--rounds-log`, their contexts (the joined Decode line's `#running-req` x `avg_seq_len`) against the first collective's arrival wait and cause C (the late rank's extra pre-segment in C's parts): DP maximum, max / mean, the most-rows rank's extra rows, least-squares fits of C on the extra rows and the extra context (alone and both), C by extra-row bins, which rank is late and whether it holds the most rows, persistence of the late and most-rows rank and per rank (`rows_spread`; without it the result is unchanged key for key; the log's per-round form is `../serving/batch_log.py dp-rows`) (test `test_collective_skew_rows_spread_cause_c_per_extra_row`); `--trace ... --prefill-index-calls` (no `--parts`) instead gives TokenSpeed's gfx950 prefill indexer calls (`PINDEX_CALL_RULE`: a call from one `_pack_index_queries_padded` to the next on an agent, rows from the pack's grid, the ratio from a `block_max` launch, the width from the qtile grid, so the chunk's start and the keys its rows see; the per-row scorer's calls left out) per compress ratio: calls, tiles, rows, the rows' mean position, key-rows, traced qtile and select ms, and a bench's per-key model applied to them (`--ps-per-keyrow RATIO=PS`, `--index-model NAME=RATIO:PS:US_ROW`, `--index-fit-model NAME=RATIO:C:A_US:B_US_PER_1K` from a `numerics/range_compare.py fit`, `PINDEX_FIT_MODEL_RULE`), per 1k computed tokens with `--index-layers RATIO=N` (default `2=3`), within a `--trace-json` result's windows with `--index-windows` (`--aggregate-windows` picks), `--prefill-index-json` (tests `test_prefill_index_calls_ratio_start_and_model`, `test_prefill_index_calls_cli_windows_agents_and_refusals`)) |
| `rec_vs_trace.py` | TokenSpeed's expert-load records (`*.expert-load.pt` of `RECIPE_EXPERT_LOAD_RECORD`, summed over the files; rank loads under the trivial placement, rank = physical slot // (slots / ep_size)) against a trace's per-layer late ranks at `MegaMoECombine` (`kernel_components.py --collective-skew --skew-json`, agents mapped to DP ranks by the JSON's own `agents`): with `--hour-json` / `--proxy-json` (`tokenspeed expert-placement --json` of the hour's and a proxy's records) and `--proxy-records`, per layer the hour's busiest/mean and busiest rank, the plan's after and bound, the proxy's, the Pearson r of the rank loads, the trace's late rank per step type and the match counts, then the plan's removed excess weighted by the trace's per-layer Combine peer wait; `--eval-plan LABEL=PLAN.pt` (repeatable) each plan's busiest/mean on the hour's logical counts; `--late-only` (only `--hour-records` and `--skew-json`, e.g. another build's trace) per layer the records' busiest/mean and busiest rank against the late ranks, the match counts per step type and the share of each step type's Combine peer wait in the layers whose late rank is the records' busiest rank. Torch on the CPU. Tests: `test_rec_vs_trace.py` on `fixtures/rec_vs_trace/r11-layers-0-1.json` (layers 0 and 1 of that hour, its proxy, plan and trace; the rows must read as r11-rec printed them) |
| `decode_floor.py` | First-principles floor per part of one DeepSeek V4.1 decode step (verify round + DSpark draft) per GPU, CPU only, from the checkpoint's `config.json` and safetensors headers: weight bytes as TokenSpeed shards them at `--tp` (scales included; routed experts at the expected distinct experts of uniform top-k routing, an upper bound a skewed router stays under and so labelled in the formula and `phase.distinct_experts_source`, or a measured `--distinct-experts`), sparse-MLA KV and indexer reads at `--context` (TokenSpeed `v41` cache rows), FLOPs by dtype against MI355X peaks, all-reduce bandwidth and latency floors (`--link-gbps`, `--hop-us`), and a launch floor from `--ts-parts` (`kernel_components.py --parts-json`) launches x `--min-kernel-us`; `--out-json` per part (bytes, flops, comm_bytes, floor_bw/compute/comm/launch_ms, floor_ms, formula), `--markdown` ranked by TokenSpeed minus floor; `--ref-parts NAME=PARTS_JSON` (repeatable, a reference engine's `kernel_components.py --parts-json`, e.g. with `parts-vllm.json`) adds a table of the floor, TokenSpeed and each reference per part, the reference's monokernel rows with the floor of the parts they hold (the parts file's `holds`, carried into `--parts-json`), idle gaps, the parts net sum over the same parts on every side (the floor's parts and the reference's launches holding them; any other part with kernels, e.g. an extend step's `decode rows (graph step)` or a reference's `other`, on its own row, not summed), the mean step walls, launches per step and idle fraction; `--ep M --tp 1` is the expert-parallel layout with data-parallel attention (Petit EP): `--batch` per rank, attention/indexer/dense/shared/head replicated, routed experts split E/M (a rank's distinct experts under all M ranks' rows), no all-reduce, and the rows `expert dispatch` and `expert combine` (off-rank bytes over M-1 links plus `--ar-hops` x `--hop-us`; `--dispatch-dtype-bytes`, `--combine-dtype-bytes`); `--attn-dp M --tp 1` is attention DP with tensor-parallel MoE over the same M ranks (TokenSpeed DP2TP2, vLLM `--data-parallel-size M` without expert parallelism): experts split M ways serving all ranks' rows, the MoE's all-gather and reduce-scatter over the link; `--extend-tokens N --extend-seqs S --prefix P` is an extend (prefill or mixed) round instead of a decode step: N new tokens after P cached ones each, `--batch` decode requests riding, weights read once, each sequence's distinct sparse-MLA and index K rows read once, attention and indexer FLOPs at the new tokens' mean position, the CED decoder layers (`candidate_source_layer_id` on) on `--extend-decoder-rows` rows per sequence plus the decode rows; hardware defaults are MI355X specification values, every one an option; tests in `test_decode_floor.py` |
| `parts.json` | The decode gap table's parts for TokenSpeed, the input of `kernel_components.py --parts`. The format every parts file shares: `parts`, ordered rules on `kernel_components.py`'s component (`component` regex) and the kernel symbol (`kernel` regex; an omitted key matches anything; first match wins), optionally on neighbours (`at` `{"offset": regex}`: the kernels at those offsets in the step; `between` `{"after": regex, "before": regex}`: of the step's kernels matching either, the nearest before the kernel matches `after` and the nearest after it `before`, however many launches of another stream interleave; tests `test_parts_at_neighbour_rule`, `test_parts_between_rule`), `default` for the rest, `rows` the table order; `"classifier": "symbol"` (another engine's trace) replaces TokenSpeed's layer state machine by ordered step `regions` (each opened by a `start` symbol regex; the region is the kernel's component); monokernel launches are their own rows, with `holds` the parts each contains (carried into `--parts-json`, read by `decode_floor.py --ref-parts`) and `_holds_doc` what it does; `_doc` names the traced build and the analyze_trace.py `--step-mode anchor` anchor. Tests in `test_kernel_components.py` |
| `parts-vllm.json` | The same parts for a rocprofv3 trace of vLLM (InferenceX image `vllm/vllm-openai-rocm:nightly-9c1d45c2`, `--monokernel`, DSpark, TP4): regions prep, target, head, verify, draft; FlyDSL monokernel rows `mono:k1`, `mono:k2`, `mono:k2k1`, `mono:ffn`, `mono:draft k1`, `mono:draft k2`; steps anchored at `_expand_idx_mapping_kernel`; test `test_vllm_parts_by_region_and_symbol` |
| `parts-vllm-dp2.json` | The same parts for whole serving windows of vLLM's DP2 recipe (InferenceX 448790/448793/448422: `--data-parallel-size 2`, no `--monokernel`, per-op path, UMBP), read by `kernel_components.py --trace`: steps anchored at the step's input preparation, typed decode-only / prefill-carrying jointly over the two DP ranks (`step_type_scope` dp), with decode requests (`_rejection_kernel`), query tokens (`_hash_ids_kernel`) and computed prefill tokens per step; extra rows `KV cache writes` and `peer wait (in collectives)`; the router GEMM and the shared expert's GEMMs told apart by position (`at`); tests `test_vllm_dp2_parts_layer`, `test_trace_*`, `test_parts_at_neighbour_rule`, `test_trace_attribution` |
| `parts-ts-dp2tp2.json` | TokenSpeed's parts for whole serving windows of the attention-DP layout with MoE TP over the DP ranks (amd-tracking `agentic-dp2tp2-*`, TokenSpeed `b8546808`), read by `kernel_components.py --trace`: rounds anchored at `fused_decode_input_prep_kernel` (its workgroups = decode requests), `"classifier": "hybrid"` (the round's decode graph step by the layer state machine with `parts.json`'s rules, a Mix round's eager extend forward by symbol, its tail as DSpark draft), typed decode-only / prefill-carrying jointly over the ranks; prefill tokens from `--rounds-log` (`RECIPE_DECODE_LOG_INTERVAL=1`); one Mix round's extend forward alone (an `analyze_trace.py --detail-steps` step) with `--region-part 'decode=decode rows (graph step)'`; tests `test_hybrid_classifier_ts_mix_round`, `test_region_part_ts_mix_round_extend_forward` |
| `parts-vllm-dep8.json` | vLLM's parts for whole serving windows of InferenceX's DEP8 recipe (448799: `--data-parallel-size 8 --enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe`, amd_kernels on; image `deepseek-v41-flash-8a13616`), read by `kernel_components.py --trace`: parts-vllm-dp2.json's steps, regions, step types and shapes; the decode MoE is one amd_kernels launch per layer (`moe_fused_ep8x49_*`: MoRI dispatch, MXFP4 experts and combine) and its own row `MoE fused (dispatch+experts+combine)` holding routed experts, expert dispatch and expert combine (`holds`, read by `decode_floor.py --ref-parts`); a prefill step's (and the draft's) MegaMoE splits into expert dispatch (`megamoe_prepare_*`), routed experts (`megamoe_stage1/2_*`) and expert combine (`ep_combine_intranode_*`); row `KV cache writes`; the cross-rank MoE launches are `collective_kernel` (peer wait split); test `test_vllm_dep8_parts_decode_and_prefill_layers` |
| `parts-ts-dp8ep8.json` | TokenSpeed's parts for whole serving windows of the DP8EP8 Gluon Petit layout (`--data-parallel-size 8 --ep-size 8 --moe-backend gluon_petit --all2all-backend gluon_petit`, shared expert on the auxiliary stream, chunk 2560, mixed batches; TokenSpeed `8ff75853`), read by `kernel_components.py --trace`: at AgentX C=1024 almost every round is a Mix round, one eager forward of prompt and decode rows, so a round opens at `compute_position_kernel` / `fused_decode_input_prep_kernel` / `_prep_tape_kernel` (`anchor_merge_us` 1000 keeps one per round), `"classifier": "hybrid"` with region `prep` (glue) and region `target` from `_mhc_init_kernel` read by the layer state machine in both round kinds (Petit's MegaMoE launches: Stage1 with its quantize and copies = expert dispatch, Stage2 = routed experts, Combine = expert combine; `gluon_dsv4_prefill*`, and after upstream #4211 `gluon_dsv41_dense_prefill*` and `_dsv41_dense_prefill_kernel`, is the state machine's sparse MLA), symbol rules for the extend's router GEMM, Engram and window kernels; row `KV cache writes` (the SWA insert); every `gluon_dsv41_index_*` launch (query tile, top-k, top-k select, block max, block select) is the state machine's indexer chain, so indexer+topk (until the toolkit commit that added this, the query tile and block select fell in the q-projection phase and were counted as norms+elementwise); MegaMoEStage1 / Combine are `collective_kernel`; upstream `main` `0eb81a54`'s and its picks' kernels take their predecessors' parts (main's indexer kernels `_gather_index_k_workspace_kernel`, `_index_k_layernorm_rope_fp8_scatter_kernel`, `_rotate_index_query_heads` and TokenSpeed #4375's `gluon_dsv41_rope_inplace_gfx950` the indexer chain as `_rope_inplace_kernel`; #4375's `gluon_rmsnorm_fp8_group32_ue8m0_gfx950` the q norm as `_rmsnorm_fp8_group32_ue8m0`; its `gluon_silu_and_mul_fp8_group32_ue8m0_gfx950` the shared expert; its Iris Engram gather `_iris_mxfp8_row_gather_kernel` dense projections, as `_host_mxfp8_row_gather`; the 64-bit KV gather `_gather_kv_rows` of 2300ab4b is inlined into `gluon_dsv41_dense_prefill_gfx950`); main's DSpark order (the target's final norm fused into its last mHC collapse, so the LM head, argmax, `_verify_chain_target_sampled_kernel` and `_apply_stop_conditions_kernel` run before the draft's own `_reference_rmsnorm_kernel`): the stop conditions end the target and the head (sampling+verification), every kernel after them is the DSpark draft, the older order unchanged; a static expert placement's map from the router's ids to the rank's dispatch ids (`--init-expert-location`, TokenSpeed `f7dfbf6b`: the PyTorch clamp, int-to-long copy and `index_kernel_impl<OpaqueType<4>>` gather) is router by a `between` rule, only between the router's top-k (`sqrt_softplus_topk`) and Petit's `MegaMoEQuantizeMxFp4Kernel` / `MegaMoEStage1` (the same generic kernels in the prep and the draft keep their parts; before the rule the state machine booked them by position, mostly to indexer+topk); the FP8 dense prefill's cast of the batch's SWA keys into its E4M3 workspace (`TOKENSPEED_DSV41_PREFILL_FP8=1`, TokenSpeed `3cbe45aa`: the BF16 `launch_clamp_scalar` and `ConvertToFloat8E4M3fnOp<c10::BFloat16>`, right before `gluon_dsv41_dense_prefill_fp8_kernel`) is attention by symbol (no other launch has either symbol; the state machine booked it by position to indexer+topk); the same FP8 prefill's gather of each batch's histories into that workspace (`_gather_kernel`, and `_gather_unit_rows_kernel` over E4M3 cache rows with `TOKENSPEED_DSV41_KV_E4M3=1`, TokenSpeed `fbe1cb54`) is attention by a `between` rule, only between the layer's `_swa_rope_insert` (or an earlier batch's `gluon_dsv41_dense_prefill_fp8*`) and the next `gluon_dsv41_dense_prefill_fp8*` (neither name is unique to it: the SWA prefix gathers before the SWA insert keep their part, and the BF16 prefill's history gather, the baseline's included, stays with the indexer chain); tests `test_ts_dp8ep8_parts_mix_round`, `test_ts_dp8ep8_parts_indexer_kernels`, `test_ts_dp8ep8_parts_main_names`, `test_ts_dp8ep8_main_head_before_draft_norm`, `test_ts_dp8ep8_placement_map_gather_is_router` (fixture `fixtures/placement-map-gather/`: one decode-only round of r2-trace2's traced start cut to its samples), `test_ts_dp8ep8_fp8_prefill_key_cast_is_attention` (fixture `fixtures/fp8-prefill-key-cast/`: one prefill-carrying round's prep and layer 0 of r2-trace5's traced start, cut to its samples), `test_ts_dp8ep8_fp8_prefill_history_gather_is_attention` (fixture `fixtures/fp8-prefill-history-gather/`: one prefill-carrying round's anchor and layer 2's SWA gathers through its FP8 dense prefill, of r2-trace5's traced start, cut to its samples), `test_ts_dp8ep8_unit_rows_history_gather_is_attention` |
| `parts-sglang.json` | The same parts for a rocprofv3 trace of SGLang (InferenceX image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, sgl-amd-mono monokernel, DSpark): regions draft (the round opens with the DSpark draft) and target (from `_verify_meta_kernel`, the Engram hash or the first target K1), so the draft head and the target head, one hipBLASLt symbol and launch shape, go to DSpark draft and sampling+verification; monokernel rows `mono:K1`, `mono:K1-index`, `mono:K2`, `mono:K2-index`, `mono:FFN`; above 48 rows SGLang's aiter path by symbol (with this image's `gemm2_a4w4` MoE down projection, `bmm_a8w8_mxscale` wo_a, `inverse_rope_group_quant`, aiter `reduce_scatter_split_first_dim` and the sampler kernels; test `test_sglang_parts_gemm2_path`); steps anchored at `assign_extend_cache_locs_uniform`; tests `test_sglang_parts_by_region_and_symbol`, `test_sglang_parts_aiter_path` and `test_sglang_parts_reproduce_recorded` (with `SGLANG_PARTS_CSV` / `SGLANG_PARTS_JSON`: a recorded `--parts-csv` / `--parts-json`) |
| `parts-sglang-extend.json` | The extend-round parts for a rocprofv3 trace of SGLang (448180 recipe, sglang-rocm v0.5.23, aiter path, eager prefill): a step cut at `assign_extend_cache_locs_uniform` that holds a prefill forward is its DSpark decode round (regions draft and target, one row `decode rows (graph step)`), the eager prefill forward (region extend, from `compute_position_kernel`) by symbol (RCCL MoE all-gather / reduce-scatter, aiter MoE with the fused shared expert, `opus_mla_v4_prefill`, `pa_mqa_logits` indexer, FlyDSL/opus/Triton FP8 GEMMs, mHC/RMSNorm) and its tail (region extend tail, from the head GEMM: sampler, the draft's KV projections, bookkeeping); the column beside TokenSpeed's Mix round (`parts-ts-dp2tp2.json` with `--region-part 'decode=decode rows (graph step)'`); test `test_sglang_extend_parts_by_region_and_symbol` |
| `parts-atom.json` | The same parts for a rocprofv3 trace of ATOM (InferenceX image `rocm/atom-dev:nightly_202611101510`, ATOM `e5b74bc86f94ef6f2504cb8641b699790baa1d62`, FlyDSL monokernel up to 48 rows, DSpark, TP4): regions prep, target, head, draftctx, verify and draft (steps anchored at `_fill_deferred_decode_ids_kernel`), so the target and draft heads and the step-begin fence go to their parts by region; monokernel rows `mono:step_begin`, `mono:K1`, `mono:K1-index`, `mono:K2`, `mono:draft K1`, `mono:draft K2`; above 48 rows (ATOM's per-op path) aiter's MoE, router, shared expert, sparse MLA and indexer kernels by symbol; tests `test_atom_parts_by_region_and_symbol` and `test_atom_parts_reproduce_recorded` (with `ATOM_PARTS_CSV` / `ATOM_PARTS_JSON`, comma-separated recorded `--parts-csv` / `--parts-json`) |
| `step_breakdown.py`, `components.json` | Component tables from the analyzer output: per-rank time of each requested component (`components.json` maps them to analyzer categories and timing markers), a per-marker overhead correction against the uninstrumented step (`--clean-ms`, e.g. the stride-40 graph span), two points side by side (`diff`), the instrumentation overhead per point (`overhead`), the Gluon Petit MoE's share of the step projected to all MoE layers (`share`, with `--marker-us` also net of a fixed per-marker cost; rows for `numerics/range_compare.py`), and the whole step's components projected the same way with a `remainder` row (`project`, `--groups` for coarse groups); tests in `test_step_breakdown.py` |

Make the patched copy in a clone (never a worktree or an edit of the checkout you serve from;
the clone commits the patch so harnesses that refuse dirty trees record the instrumented commit):

```bash
set -euo pipefail
TS_SRC=https://github.com/lightseekorg/tokenspeed.git   # or a local TokenSpeed checkout holding the commit
INSTR=$PWD/tokenspeed-step-timing                       # a new clone, outside the checkout you serve from
git clone --quiet "$TS_SRC" "$INSTR"
# 1be88db0 is on branch users/jerryyin/ep8-vs-tp8-mi355-dev, not the default branch: fetch it by hash
git -C "$INSTR" fetch --quiet origin 1be88db0a7b020d1cc45241eb02935c03d692335
git -C "$INSTR" checkout --quiet --detach 1be88db0a7b020d1cc45241eb02935c03d692335
git -C "$INSTR" apply --check "$PWD/instrumentation.diff" && git -C "$INSTR" apply "$PWD/instrumentation.diff"
git -C "$INSTR" add -A && git -C "$INSTR" -c user.name=step-timing -c user.email=step-timing@localhost \
  commit --quiet -m "step-timing instrumentation"
(cd "$INSTR" && git diff --name-only HEAD~1 | PYTHONPYCACHEPREFIX="$(mktemp -d)" xargs -n1 python3 -m py_compile)
```

Run it from this directory (`$PWD/instrumentation.diff`). The `tokenspeed-kernel/python` tree of the clone
holds no build products; the compiled scheduler, engine and kernel extensions still come from the
installed TokenSpeed, which must be the same commit (`1be88db0`), so the patched Python matches them.

### Settings (`timed.sh` environment)

| `timed.sh` | patched module reads | default | what it does |
| --- | --- | --- | --- |
| `STRIDE` | `TS_STEP_TIMING_LAYER_STRIDE` | 1 | **Which layers carry markers**, not which replays are sampled: `mark()` records the per-layer markers only in layers whose id % `STRIDE` == 0 (target layers and DSpark draft stages, each by its own id, a draft stage recorded as id + 1000), plus the five step-level markers (`model.begin`, `final`, `model.end`, `draft.begin`, `draft.end`). The choice is made when the decode graph is captured, so every replay of the graph, sampled or not, runs those markers and pays their cost |
| `EVERY` | `TS_STEP_TIMING_EVERY` | 4 | **Which replays are sampled**: the hook counts every graph replay that passes through it (`before_replay`, instrumented or not) and every timed eager decode of the process, and samples the call whose count is a multiple of `EVERY` when it replays an instrumented decode graph: it records begin/end events around it, the next forward's begin, and writes one record. `EVERY=4` samples 1 replay in 4 |
| `MAX_RECORDS` | `TS_STEP_TIMING_MAX_RECORDS` | 4000 | records per process (each TP rank); no replay is sampled after it |
| `SYNC` | `TS_STEP_TIMING_SYNC` | 1 | 1: the forward after a sampled replay waits for it, so its marker times are its own (below); 0: never waits, only the graph-replay split is exact |
| `EAGER` | `TS_STEP_TIMING_EAGER` | 0 | 1: also time eager decode forwards (each one sampled; pass `--enforce-eager` to `ts serve` yourself) |

So `STRIDE=40 EVERY=4` times target layer 0 and draft stage 0 in every replay and writes every fourth
replay; it is not "1 replay in 40".

### Graph-replay span against the serving step (host gap)

Each sampled decode-graph replay records, besides its markers:

| field | what |
| --- | --- |
| `graph_ms` | GPU time of the replay: event before `graph.replay()` (DSpark: `drafter.replay_decode_graph`) to event after it, so it holds the target verify and, with DSpark, the draft round in the same graph |
| `next_begin_ms`, `next_kind` | GPU time from this replay's start to the start of the next forward, and that forward's kind: `replay` (the next decode-graph replay), `eager` (a timed eager decode) or `other` (a prefill/mixed forward or another graph) |
| `outside_graph_ms` | `next_begin_ms - graph_ms`: GPU time between the end of this replay and the start of the next forward, i.e. kernels launched outside the graph (input preparation, adaptive DSpark verify-budget graphs, sampling or output copies outside the graph) plus GPU idle while the host prepares the next step |
| `host_step_ms`, `launch_ms` | host wall time between this replay call and the next forward's, and the host time of the replay call itself |

The marker events are nodes of the captured graph, so **every** replay of that graph re-records them,
not only the sampled ones (an eager step likewise records the same pool events again): a sampled
replay's markers must be read before the next replay of its graph (or the next timed eager decode) is
launched. `SYNC=1` (`TS_STEP_TIMING_SYNC`, the default) does that: the forward after a sampled one
first waits for it (the host loses its run-ahead once every `EVERY` replays, which moves the serving
step only where the host runs ahead of the GPU; the analyzer's `harvest cost` is that wait). `SYNC=0`
never waits: records are written once `next_begin` completed (`event.query()`), so `graph_ms`, `next_begin_ms`, `outside_graph_ms`,
`host_step_ms` and `launch_ms` (fresh events per sample) stay exact, but the marker times are those of
a later replay, and the markers it has not reached yet are written as `null` and listed in the
record's `incomplete` (reading them with `elapsed_time` would raise "Both events must be completed
before calculating elapsed time"). Each `seq` record carries `sync` (1 or 0). The analyzer fills an
incomplete marker with the previous marker's time and, per rank, counts the analysed records with incomplete markers and warns
about records dumped with `SYNC=0`, whose bucket and category tables do not describe the sampled step;
use `SYNC=0` only for the graph-replay split below. The analyzer's report gives, per rank, the median
[p10, p90] of the GPU step, graph span, outside-graph time,
host step and replay call over the steps whose next forward was a decode replay (`next_kind` `replay`),
and `summary.csv` their medians (`gpu_step_ms`, `outside_graph_ms`, `host_step_ms`, `launch_ms`,
`split_n`); `step_breakdown.py table` prints them as rows. Reading: `graph_ms` close to the serving step
(Decode-line gap / rounds per line, `../serving/e2e_decompose.py --step-table`) with a small
`outside_graph_ms` means the step is GPU time inside the graph (the component table says where);
a large `outside_graph_ms` with `host_step_ms` close to `next_begin_ms` means the GPU waits for the host
between replays. The markers' own cost inflates `graph_ms` (compare with an uninstrumented step,
`overhead`), not `outside_graph_ms`. The older estimate stays in the report: `period_ms` (host wall time
between sampled replays / replays between them, which also counts prefill forwards in between) and
`host_gap_ms` = period - graph.

### An amd-tracking serving job, analysed per matrix window

Emit the job of an amd-tracking serving configuration (`$AT/apps/inference_engine_benchmark/config/serving/<model>/`,
no GPU), then run it under `timed.sh` inside the host's GPU lease (`../../board/leased-job.sh` or the
campaign's wrapper of it, which set `HIP_VISIBLE_DEVICES`); the job's server and clients inherit the
environment. `TS` is the installed TokenSpeed checkout, clean at the patch's commit (the job records it):

```bash
set -euo pipefail
OUT=$PWD/step-timing-run; mkdir -p "$OUT"
python3 "$AT/skills/inference_engine/benchmark/scripts/manage_server.py" run \
  --config "$AT/apps/inference_engine_benchmark/config/serving/$MODEL/$CONFIG.json" \
  --client "$CLIENT" --emit-job "$OUT/job.sh" --run-dir "$OUT/run" \
  --model-path "$MODEL_PATH" --tokenspeed-source "$TS" --client-venv "$OUT/evalscope-venv"
# inside the GPU lease:
TS_BIN=$(command -v ts) INSTR=$INSTR STRIDE=40 EVERY=4 MAX_RECORDS=$MAX_RECORDS SYNC=1 \
  ./timed.sh "$OUT/step-timing" -- bash "$OUT/job.sh"
```

`MAX_RECORDS` is per process (each TP rank) and must cover every sampled replay up to the end of the
last window you analyse, warmup phases included: about the decode steps run until then / `EVERY`, where
a request's decode steps are its output tokens / accepted tokens per step. The default 4000 can stop
recording before a late window. Then per phase x concurrency window of the matrix's `benchmark.json`
(`PHASE-cC`, e.g. `measured-1-c1`):

```bash
BJ=$OUT/run/$CLIENT/tokenspeed/benchmark.json
python3 analyze_step_timing.py --dir "$OUT/step-timing" --out "$OUT/breakdown/$WINDOW" --skip 0 \
  --benchmark-json "$BJ" --window "$WINDOW"
python3 step_breakdown.py table "$OUT/breakdown/$WINDOW" "$OUT/step-timing" --label "$WINDOW" \
  --json "$OUT/breakdown/$WINDOW/table.json" > "$OUT/breakdown/$WINDOW/table.md"
python3 ../serving/e2e_decompose.py --server-log "$OUT/run/server.stderr.log" --benchmark-json "$BJ" \
  --slices-dir "$OUT/slices" --decode-log-interval "$DECODE_LOG_INTERVAL" --out-json "$OUT/e2e.json"
```

The last command gives the serving step of each window from the same server log (round time =
Decode-line gap / rounds per Decode line) to set beside `graph_ms` and `next_begin_ms`. An uninstrumented
run of the same job (without `timed.sh`) gives the clean step for `--clean-ms` and `overhead`. Every TP
rank replays the same graph; every rank's row is reported.

Serve a layout recipe instrumented. The server flags come from amd-tracking's recipe
(`$AT/apps/inference_engine_benchmark/recipes/<model>/`, e.g.
`deepseek-v4.1-flash/tokenspeed-dspark5-dp4ep4-petit.sh`); `timed.sh` wraps amd-tracking's
`manage_server.py`, whose server inherits the environment, so the recipe's `exec "$TS_BIN"` imports
the patched copy first. `run` starts, runs the clients, and always stops the server:

```bash
export MODEL_PATH SERVER_HOST=127.0.0.1 SERVER_PORT=8131 TS_BIN=$(command -v ts)
INSTR=$INSTR STRIDE=40 ./timed.sh "$OUT/step-timing" -- \
  python3 $AT/skills/inference_engine/benchmark/scripts/manage_server.py run \
  --command-file $AT/apps/inference_engine_benchmark/recipes/deepseek-v4.1-flash/tokenspeed-dspark5-dp4ep4-petit.sh \
  --run-dir "$OUT/run" --state-file "$OUT/run/server.json" \
  --stdout-log "$OUT/run/server.stdout.log" --stderr-log "$OUT/run/server.stderr.log" \
  --health-url http://127.0.0.1:8131/readiness --timeout-seconds 7200 --poll-seconds 10 \
  --gpu-topology-root /sys/class/kfd/kfd/topology/nodes --gpu-process-root /sys/class/kfd/kfd/proc \
  --proc-root /proc --gpu-count 8 --gpu-ids 0 1 2 3 --gpu-poll-seconds 30 --gpu-timeout-seconds 7200 \
  --client-command "python3 $AT/skills/inference_engine/benchmark/scripts/run_evalscope_matrix.py ..." \
  --execute
```

The client is any load owner (the EvalScope matrix above; `skills/inference_engine/benchmark/SKILL.md` lists its options). For
fixed-batch decode at a context, amd-tracking's retained-KV harness starts its own engine from the
same recipe (the `--config` file's `recipe` and `recipe_env`); give it the clone as `--source` and
run it under `timed.sh` (it passes the environment to the engine and sets
`PYTHONPATH=$INSTR/python`):

```bash
INSTR=$INSTR STRIDE=40 ./timed.sh "$OUT/step-timing" -- \
  python3 $AT/apps/inference_engine_benchmark/scripts/run_nightly_tiered.py \
  --config $AT/apps/inference_engine_benchmark/config/tiered/deepseek-v4.1-flash/ep4-petit-fp8-deploy-50k.json \
  --source "$INSTR" --runtime-python "$(command -v python3)" --plot-python "$(command -v python3)" \
  --run-root "$OUT/tiered" --gpu-ids 0 1 2 3 --model-path "$MODEL_PATH" \
  --token-corpus-metadata "$BANK/input.json" --execute
```

The harness's job sets the engine's `PYTHONPATH` itself (`tiered_benchmark.py`, `source_pythonpath`) to
`$INSTR/python:$INSTR/tokenspeed-kernel/python`, so the Gluon Petit `mega_moe.py` stage markers in
`tokenspeed-kernel/` are timed there too (amd-tracking `a7c0557` or later; an older harness puts only
`$INSTR/python` on the path, the kernel package then comes from the editable install and only the
python-level markers fire). `timed.sh`'s own `PYTHONPATH` reaches `ts serve` on the `manage_server.py` route; under
the harness only the `TS_STEP_TIMING_*` variables pass through (the engine inherits the environment).

Markers (main stream unless noted):
`model.begin` (before the encoder), `engram` / `layer` (per decoder layer, before Engram / mHC
pre-attention), `attn` (attention call), `attn.fork`, `attn.kvidx.b` .. `attn.kvidx.e` (compressor /
KV write / indexer branch, aux stream when overlapped), `attn.q` (q projection after the branch),
`attn.core` (sparse-MLA kernel), `attn.wo` (output projection), `hc_ffn` (mHC pre-FFN), `ffn`
(`_forward_ffn`), `moe.router` (gate + top-k), `moe.experts` (the routed-expert call: for Gluon
Petit the whole `kernel_moe_apply`: activation MXFP4 quantize, route copies, then `petit.s1`
(stage 1: dispatch wait + gate/up), `petit.s2` (down), `petit.comb` (combine), `petit.post` (return)),
`shared.b` .. `shared.e` (shared expert; on the main stream under Petit, which runs it serially after
the routed call), `moe.join`, `ffn.end`, `final` (final norm), `model.end` (head, sampling, outputs,
and with DSpark the draft round inside the same graph). The replay is also timed when a DSpark
drafter replays the decode graph, and the DSpark draft model marks `draft.begin` /
`draft.end` around its block forward with its stages recorded as layer id + 1000
(`step_timing.DRAFT_LAYER_OFFSET`); the analyzer reports them as `draft:<category>`. The Petit MoE of
one layer is `moe.experts` + `petit.s1` + `petit.s2` + `petit.comb` + `petit.post` (router/top-k,
shared expert and the add excluded); without the kernel markers `moe.experts` alone spans the call.

Not yet in this patch: the EP4 campaign's version (TokenSpeed `100621d17`; tag
`archive/ep4-beats-tp4-campaign` of this repository, `tokenspeed/step-timing/instrumentation.diff`)
also marks `moe.split` (attention TP with Petit's MoE: this rank's slice of the replicated rows),
`moe.comm` (before the MoE output all-reduce, where one runs after the call) and, with
`TOKENSPEED_PETIT_FUSE_POST=1`, `petit.cwait` / `petit.combr` in place of `petit.comb`.
`components.json` and `step_breakdown.py` already know those categories; porting the markers to
this patch is open.

The markers cover every DeepSeek V4.1 decode path of the layouts the recipes serve:
attention (TP, attention DP) in `DeepseekV41Attention`, where `attn.fork` .. `attn.kvidx.e` bracket the
compressor / KV write / indexer branch and `attn.wo` includes the output projection and, without the
deferred mHC all-reduce fusion, the attention all-reduce (with it, the all-reduce falls in `hc_ffn`); the
MoE `forward_normal` path used by MoE TP (`tokenspeed-dspark5-tp4ep1.sh`, `canonical-tp4-fp8.json`) and
EP/Petit: `ffn` (pre-MoE communication, none under TP) -> `moe.router` -> `moe.experts` (the routed-expert
call, whatever the backend) with `shared.b` .. `shared.e` around the shared expert (aux stream when
captured) -> `moe.join` (routed + shared add and the post-MoE all-reduce under TP) -> `ffn.end`; the
MegaMoE path (`forward_mega_moe`) and the Gluon Petit TP-attention path (`_forward_petit_tp_attention`) with the same five markers; the Petit fused-post path (`TOKENSPEED_PETIT_FUSE_POST`) has
`shared.b`/`shared.e` but no `moe.join` (the add is in Petit's combine, which ends at `petit.post`). The
idle-rank (no local rows) branch of attention DP marks `model.begin` / `model.end` only. DSpark: `draft.begin`
/ `draft.end` around `DeepseekV41DSparkModel.forward_backbone` with its stages' attention and MoE markers
recorded as layer id + 1000. Not marked: the decode index-geometry builds the model
issues on the auxiliary stream at `model.begin` (joined before `model.end`) and the adaptive-verify-budget
graphs a DSpark drafter captures beside the decode graph (`capture_round_graphs`) and replays outside it.

`STRIDE` times layers whose id % STRIDE == 0: DeepSeek V4.1 Flash has 40 target MoE layers (ids
0..39, none dense or hash-routed) and 3 DSpark stages (ids 0..2), so `STRIDE=40` times target layer 0
and draft stage 0 (2 of 43 MoE layers; up to 44 markers per step: 20 per target layer, up to 19 per
draft stage, 5 step-level; under MoE TP the four `petit.*` markers of each timed layer and stage do not
fire, and `attn.kvidx.b` .. `attn.kvidx.e` and `shared.b` .. `shared.e` are on the aux stream when
overlapped; `step_breakdown.py table` prints a dump's markers per step and main-stream markers),
`STRIDE=20` times 2 + 1, `STRIDE=1` all 43. `share` projects the instrumented layers' Petit time to 40 + 3 layers. Then:

```bash
python3 analyze_step_timing.py --dir "$OUT/step-timing" --out "$OUT/breakdown"
python3 step_breakdown.py table "$OUT/breakdown" "$OUT/step-timing" --label "$LABEL" --clean-ms "$CLEAN_GPU_MS" --json table.json
```

Per retained-KV stage (one batch x repetition), `--stage-json` restricts the analysis to the stage's
decode window, and `share` appends the Petit share rows; `range_compare.py summarize` gives the share's
median and range over repetitions. Add `--stage-selected`: without it the window is the stage's whole
request window (end of its prefill request to its finish), which also holds the stage's tail, where
the last requests finish at a smaller batch; those steps can outnumber the full-batch ones on a rank,
and the medians then describe another point. `--stage-selected` keeps the
harness's selected decode forwards only (stage.json `selected_decode_indices_by_rank`, their
`wall_unix` in the attempt's `forwards-rank<r>.jsonl`, plus one step period), the same steps the
harness's `decode_gpu_mean_ms` is taken over:

```bash
python3 analyze_step_timing.py --dir "$OUT/step-timing" --out "$OUT/breakdown/$STAGE" --skip 2 \
    --stage-json "$ATTEMPT/stages/$STAGE/stage.json" --stage-selected
python3 step_breakdown.py table "$OUT/breakdown/$STAGE" "$OUT/step-timing" --label "$STAGE" \
    --clean-ms "$CLEAN_GPU_MS" --json "$OUT/breakdown/$STAGE/table.json" > "$OUT/breakdown/$STAGE/table.md"
python3 step_breakdown.py share "$OUT/breakdown/$STAGE" --clean-ms "$CLEAN_GPU_MS" --target-layers 40 \
    --draft-layers 3 --marker-us "$EVENT_NODE_US" --field batch_size=128 --field repetition=0 \
    --append-csv "$OUT/petit-share.csv"
python3 step_breakdown.py project "$OUT/breakdown/$STAGE/table.json" --groups --target-layers 40 \
    --draft-layers 3 --field batch_size=128 --append-csv "$OUT/step-groups.csv"
python3 ../../numerics/range_compare.py summarize "$OUT/petit-share.csv" --where role=busy \
    --key batch_size --metric petit_share_of_clean --metric petit_share_corr --metric petit_share_marker
```

Share readings (all divide by the clean step `--clean-ms`): `petit_share_of_clean` projects the
timed layers' Petit time as measured; `petit_share_corr` first removes the analyzer's per-marker
overhead estimate, (instrumented graph - clean) / main-stream markers; `petit_share_marker`
(`--marker-us US`) removes a fixed US per Petit marker instead, e.g. `profiling/graph_event_smoke.py`'s
`per_event_node_overhead_us`. `project` multiplies each timed-layer component by 40 / timed layers,
each draft-stage component by 3 / timed stages and step-level ones by 1, leaves out the timed layers'
`layer tail` (it holds the untimed layers) and overlapped aux-stream draft rows, and reports
`remainder` = instrumented graph span - sum of projected components. A negative `remainder` means the
timed layers, as instrumented, are slower than the average layer, so projected shares lean high.
`project --marker-us US` adds `projected_ms_marker` (each component net of US per marker before
projecting) and, on the `remainder` row, the projection's closure: `overshoot_ms` (sum - graph),
`overshoot_marker_vs_clean_ms` (marker-free sum - clean step) and the per-marker cost that would close
it (`closing_marker_us_clean`, `closing_marker_us_graph`). When that closing cost is near the
per-node cost `profiling/graph_event_smoke.py` measures, the overshoot is marker cost multiplied by
the projection, and `petit_share_marker` is the closest reading.

To port the patch to a newer TokenSpeed, apply it in a clone at that commit (`git apply --reject`),
fix the rejected hunks so each marker sits at the same boundary, `python3 -m py_compile` every
patched file, then regenerate it with `git -C "$INSTR" add -N python/tokenspeed/runtime/utils/step_timing.py`
and `git -C "$INSTR" diff > instrumentation.diff`.

Check first that timing events survive graph capture on your stack (`profiling/graph_event_smoke.py`),
then measure with as few timed layers as possible (`STRIDE`): every timed layer adds its markers'
cost to the step, so compare the instrumented step with the clean one (`overhead`) before using it.
