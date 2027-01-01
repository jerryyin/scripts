#!/usr/bin/env python3
"""Assign the kernels of one traced TokenSpeed DeepSeek V4.1 decode step to the decode plan's components.

Input: the step_kernels.csv that profiling/analyze_trace.py --detail writes (one step of one rank, kernels in
GPU start order with duration and idle gap before). Most kernel names are shared by several components (the FP8
GEMM gluon_mm_mxfp8_decode_gfx950 runs qkv_a, wq_b, wo_b, the shared expert, Engram and the indexer projection;
iris_pull_oneshot runs both per-layer all-reduces; the mHC kernels run both seams), so a component is decided by
the kernel's position in the layer: a small state machine walks the step in order. Kernel names are those of
TokenSpeed c4dde9666b4b4492e1e3ab5c8a5e30f5cfdc9478 on gfx950 (TP4, DSpark draft, rocprofv3 kernel trace).

Layers: a target layer starts at _mhc_init_kernel (layer 0) or at the gluon_mhc_post that follows the previous
layer's post-MoE all-reduce; the target layers end at the final norm (_reference_rmsnorm_kernel), the head and
sampling glue end at _apply_stop_conditions_kernel, and everything after it is the DSpark draft. TokenSpeed main
(0eb81a54 and later) fuses the final norm into the last mHC collapse and runs the LM head, verify and stop conditions
before any _reference_rmsnorm_kernel (then the draft's own norm): a _apply_stop_conditions_kernel inside the target
ends it there and the rest of the step is the draft. Kernels before the first layer are step glue (input prep,
metadata, embedding).

usage: kernel_components.py STEP_KERNELS.csv [--rank R] [--out DIR] [--json FILE] [--tax-us US]
                            [--list-layers I,J,...] [--list-outside]
                            [--parts parts.json [--region-part REGION=PART] [--wall-us US] [--cus N]
                             [--parts-csv FILE] [--parts-json FILE]]
       kernel_components.py PARTS_JSON... --mean-parts OUT [--trim-wall F]
       kernel_components.py --trace CSV... --parts FILE ... (below)
Writes layers.csv / kernels.csv into DIR (--out), the component and fold totals to FILE (--json), and prints
markdown tables: components (ms per step, kernels, summed idle gaps before them, us per target layer), kernels per
layer type (plain; indexer layers by the checkpoint's compress ratios), and the K1/K2 monokernel fold (launches and
idle gaps a fold removes per step).

Another engine's trace: a parts file with "classifier": "symbol" (parts-vllm.json, parts-sglang.json, parts-atom.json) replaces the layer state machine by
its ordered step "regions" (each opened by a start-symbol regex; the region is the kernel's component) and its rules
match region and symbol; the component and layer tables then show the regions and no layers.

--parts FILE (parts.json beside this tool) maps every kernel, by its component and symbol, to the decode gap table's
fixed parts and prints ms per step per part (traced and net of --tax-us per kernel), the step's idle gaps (--wall-us,
the step's wall time, minus the kernel-busy union; without it the gaps inside the kernels' span) and the overlap of
kernels on concurrent queues, so parts - overlap + idle = wall. With the launch geometry columns of analyze_trace.py
--detail it also writes --parts-csv: one row per part, symbol and launch shape (calls per step, traced and net ms,
workgroups, workgroup size, workgroups / --cus, VGPRs, LDS, scratch, waves per CU), and lists the launches with fewer
workgroups than CUs and their share of the step. LDS follows analyze_trace.py's LDS_RULE: the trace's value is the kernel
descriptor's static size (lds_static_bytes; a Triton or Gluon kernel's LDS is dynamic and reads 0 there), the total per
workgroup (lds_bytes) comes from analyze_trace.py --kernel-lds or this tool's --kernel-lds PATH (a JSON object
{symbol: bytes} or a Triton cache directory), and the table's LDS cell is the total, else the static size marked
"s (static only)"; a step_kernels.csv of an older analyze_trace.py (lds_bytes, no lds_static_bytes) is read as static. --parts-json gets the part totals. --prefill-geometry FILE (an
analyze_trace.py --symbol-geometry symbol_geometry.csv, e.g. of a phase whose prefill precedes its first step) adds
each symbol's workgroups before the first step (prefill launches; min/median/max) to the table and the CSV.
--region-part REGION=PART (a parts file with step regions) makes every kernel of that region one part, ahead of the
file's rules and outside a hybrid file's position classification: parts-ts-dp2tp2.json with
--region-part 'decode=decode rows (graph step)' parts a TokenSpeed Mix round's eager extend forward by symbol beside
its decode rows' graph step as one row (the extend-round floor table of decode_floor.py --extend-tokens).
--mean-parts OUT PARTS_JSON... (instead of STEP_KERNELS.csv) averages one-step --parts-json files part by part (a
part missing from a step counts 0; each part's min/max, n_steps and the sources kept; --trim-wall F drops the steps
whose wall is above F x the median wall), e.g. the decode steps of one running batch picked by batch_log.py
trace-steps, into one --parts-json for decode_floor.py --ts-parts / --ref-parts. (--trace below sums whole trace
windows by step type; --mean-parts averages steps chosen outside, by their logged batch or extend shape.)

--compare-traces LABEL=TRACE_JSON ... (instead of a trace; the first the reference) sets two engines' --trace aggregates
side by side per part: decode GPU ms per 1k output tokens, prefill GPU ms per 1k computed prefill tokens, GPU ms and share
of the traced rank-time, and the last engine's excess over the reference at its own work (GPU ms and share), ranked,
with a negative "concurrent kernels' overlap (minus)" row (kernel time minus GPU busy time: kernels on concurrent streams,
added to a --trace-json saved without it) so the rows add up to the wall; --group ROW=PART,... merges parts on every side (a fused launch with the parts it holds), --floor-decode / --floor-prefill
FLOOR_JSON:TOKENS put decode_floor.py's floors per 1k tokens beside them (--compare-json the result).
--compare-kernels PART[,PART] adds, per side, the parts' kernels per step type (dispatches, dispatches per rank-step,
total ms, us per dispatch) and the decode decomposition of each part's ms per 1k output tokens into decode-only
dispatches per rank-step x us per dispatch / output tokens per rank-step (decode-only + prefill-carrying steps), with
each later side's ratio to the reference factor by factor (compare_kernels).
--decompose-gap ROW (with --acceptance LABEL=AL for every side) splits the last side's decode ms per 1k output tokens
of ROW (a part or a --group) minus each earlier side's into terms that add up to it exactly (logarithmic-mean index):
kernel terms by symbol in ms per decode-only rank-step (and per part the booked ms minus its listed kernels', the
paired-end split to peer wait) and normalization terms of the rank-steps per 1k output tokens (rows a decode-only
rank-step, prefill-carrying steps' rows, acceptance, client-log closure) (decompose_gap).
Every later side's excess is also split into decode and prefill shares (excess_by_side). --compare-windows re-aggregates
the last side's full --trace-json one window at a time against the reference (compare_windows: per part the per-window
excess shares, their SD and range; a window without a decode-only step is skipped), and --compare-verdict PREV marks each
part of the last side holds or changed against side PREV (compare_verdict: |change| within max(window SD, range or, with
--verdict-spread se, the standard error of the window mean = SD / sqrt(windows), --verdict-min-pp) and the same rank
among the top three; PREV the reference itself: |excess share| within that tolerance, no rank condition). --excess-units (with --compare-windows) states each part's excess in units that do not move
when other parts change (excess_units): the whole trace's and each window's (side - reference) decode ms per 1k output
and prefill ms per 1k prefill tokens with their window mean, SD and SE, the "fixed-mix share" (that per-1k excess x a
fixed basis's output and prefill tokens / the basis's rank time; --units-basis OUT,PRE,WALL_MS, default the last side's
own), the --verdict-min-pp tolerance in ms per 1k of each kind at the basis, and that tolerance when the rank time per
unit of work is --tolerance-scale F[,F] times the basis's (a share criterion's threshold in ms tightens with it).
--excess-both-windows (with --excess-units) adds the reference's own window SE (its windows against the last side's
whole trace) and per part the combined SE sqrt(SE_last^2 + SE_reference^2) with z = the whole excess / combined SE
(excess_units both_windows): two traces of one engine (a drift test) or two builds against both traces' window spread.
--compare-work rows (with --acceptance LABEL=AL for every side) divides every side's decode share by its traced
decode request-steps x its acceptance instead of its saved attribution's output tokens (work_attribution;
decode-only-rows: the decode-only steps' mean x both step types' steps), in the whole, per window and so in the
verdict; --compare-prefill trace divides the prefill share by the trace's derived prefill tokens where the parts file
gives them; --work-table (--work-log, --work-table-part) adds every side's work per window counted every way
(work_table). The defaults (client-log, log) leave every output unchanged. --work-prefill (with --work-table) adds
each side's computed prefill tokens per window counted both ways, the server log's (vLLM: its stats lines, counted when
a request's prefill completes) and the trace's (step_shape_derived), with their paired difference and window rates
(prefill_work); --work-metrics LABEL=EXPORT adds that side's AIPerf server_metrics_export.json per window (vLLM's
Prometheus iteration records, vllm:iteration_tokens_total, and prompt, cached and generation token counters, from
AIPerf's 1 s timeslices of the engine endpoint) and over the whole profiling phase (server_metrics_window).
--compare-steps TYPE=SHARE,... adds the same sides per rank-step (compare_steps): each side's GPU ms per part per
decode-only and prefill-carrying step (a TokenSpeed Mix round), each later side's excess over the reference's cost at its
own work per step (the reference's decode-only ms per decode request x the step's decode requests + its prefill share
per computed prefill token x the step's prefill tokens; a Mix round's decode rows from its logged Mix lines), weighted
by the step types' shares of the side's rank time into one excess share per part, --step-floor TYPE=FLOOR_JSON
(decode_floor.py --out-json) floors per step, and the last side's change against the one before it.

--trace CSV [CSV ...] (instead of STEP_KERNELS.csv) reads rocprofv3 kernel traces (prof.sh trace PROF_TRACE_OUT files,
<pid>_kernel_trace.csv) of a busy server traced in --collection-period windows: per GPU agent (one DP rank each) it cuts
the kernels into trace windows (stretches separated by more than --window-gap s without a kernel start; a rank window
left without a joint index, such as the smaller part of a capture a dispatch longer than --window-gap split, is listed
in the output's "dropped_windows" and on stderr, and a larger --window-gap keeps such a capture whole), each window into
steps (a step opens at every kernel matching --anchor, else the parts file's "anchor", except within the file's
"anchor_merge_us" of the previous step's opening), classifies and parts every
step's kernels as above, and types each step by the parts file's "step_types" (ordered {"type", "kernel" regex}
rules, optionally with an "absent" regex no kernel of the step may match: the first rule that holds;
"step_type_default" for the rest, e.g. decode-only versus
prefill-carrying). Per window, rank and step type it gives steps, wall (anchor to next anchor), GPU busy (kernel
union), idle (host gaps), kernel time per part, step-time median, and per (step type, part, symbol) the dispatches,
total and per-dispatch time (--trace-json, --trace-md). Launches of the parts file's "collective_kernel" symbols (e.g.
RCCL's, the MoE all-gather / reduce-scatter of attention-DP ranks) are split into transfer and "peer wait (in
collectives)": a collective ends
together on every rank, so the shortest of the ranks' paired launches is the transfer and the rest is waiting for the
slowest rank (split_collective_wait); a launch of the parts file's "collective_per_rank_end" symbols ends per rank
(Gluon Petit's fused MegaMoEStage12 ends after the rank's own stage two), so its peer wait is its arrival wait (the
last paired start minus its own) and the rest stays in its own part (PER_RANK_END_RULE; --collective-skew books it the
same way). A trace lacking some DP ranks' kernel traces (the rounds log names more DP ranks than the trace has
agents) credits only the traced ranks' work: each window's AgentX tokens times the traced ranks' share of the Decode
lines' committed tokens, and their computed prefill tokens (TRACED_RANKS_RULE; agents map to DP ranks by --agent-ranks,
else in sorted order). --clock-offset S (CLOCK_REALTIME minus the trace clock,
rocprofv3's boot-time ns) places each window in UTC; --aiperf PROFILE_EXPORT_JSONL adds the AgentX output tokens of
each window (every record's output tokens spread evenly over its first-token-to-end span; its phase named) and
--rounds-log TS_SERVER_LOG the TokenSpeed rounds logged inside it (batch_log.py: Prefill/Mix/Decode lines per rank,
extend tokens, running requests); --vllm-log VLLM_SERVER_LOG (with --log-utc-offset H) vLLM's 1 s stats lines inside it
(engine_logs.py: computed prompt and generation tokens, running, waiting, KV use, prefix-cache hits).
--copies CSV [CSV ...] (rocprofv3 --memory-copy-trace) adds each window's copies of its GPU per direction (count,
bytes, summed and union ms). Parts files may also give step_types a "shape_min" (a step whose raw derived shape
reaches it carries prefill even without the marker kernel), "step_type_scope": "dp" (types joint over the DP ranks
that step together), "step_shape_derived" (e.g. computed prefill tokens) and rules with "at" (neighbour symbols) or
"between" (the nearest marker launches before and after, optionally "with" another launch in that stretch: load_parts).
--step-records FILE (with --trace; --step-records-types TYPE,..., default prefill-carrying,prefill-only) also writes
one record per rank-step of those joint step types with its own parts as the aggregate books them, its parts by GPU-busy
fair share (parts_share, BUSY_SHARE_RULE: concurrent kernels count once) and its symbols (STEP_RECORDS_RULE); the
aggregates are unchanged. --step-bins LABEL=RECORDS_JSON ... (instead of a trace; two or more, the first A) groups
each side's records into data-parallel passes, takes their prompt tokens from the records' shapes or the server log
(--bins-log LABEL=SERVER_LOG), bins them by summed and largest-rank prompt tokens with the setter, mean and
largest-token rank's parts (--group, --rebook, --symbol-sum, --bins-basis kernel|share), and gives A - B per bin,
fits per part and the excess at a served distribution (--bins-weights, --bins-at; STEP_BINS_RULE, step_passes,
step_bins). For DEP8 vLLM use --clock-offset and --step-records-pids at reduction, then --bins-vllm-log
LABEL=SERVER_STDOUT for indexed generation requests and scheduled context tokens (VLLM_BINS_RULE). Without timers
the rejection grid includes context requests, and subtracting six times that grid from padded slots is an estimate.
--collective-skew (with --trace) replaces the parts tables by the collectives' arrival skew across the ranks (collective_skew,
skew_markdown; --skew-collective NAME=REGEX, --skew-tol-us, --skew-json; --rounds-log with --log-lag, --agent-ranks and
--chunk joins each rank's step to its batch line): which rank enters each collective last and by how much, every rank's
wait for it, and what the last arriver did longer since its previous collective (by part, kernel and GPU idle).
--launch-overlap SYMBOL_REGEX=OTHER_REGEX (with --trace; repeatable) gives instead, per step type and symbol, the
launches matching SYMBOL_REGEX against what ran beside them on the GPU's other lanes (stream and hardware queue):
duration percentiles, alone and overlapped us, the beside kernels, whether each launch started behind a running
OTHER launch, and the race lead to the nearest OTHER launch (launch_overlap, LAUNCH_OVERLAP_RULE; e.g. an mHC reduce on
the HC stream that cannot get a CU while a persistent MegaMoEStage1 holds them); --launch-overlap-part PART keeps the
launches booked to PART, --launch-overlap-split REGEX splits them by whether their step holds a matching kernel,
--launch-overlap-split-wg REGEX by the largest workgroup count of the step's kernels matching REGEX (its row range),
--launch-overlap-by-grid also by each launch's own workgroup count (one GEMM symbol's projections apart);
--launch-overlap-grid-bins NAME=LO-HI,... instead by named ranges of it (a one-workgroup-a-row kernel's row ranges).
--launch-timeline ANCHOR_REGEX (with --trace) gives instead, per launch of a persistent kernel (e.g. Petit's fused MoE
launch), the kernels of --launch-timeline-part (default the shared expert on the auxiliary stream) on the launch's own
clock by position, their alone time before, during and after the launch, the tail they leave past its end and the
resume gap, overall, by each rank's arrival wait at the launch and per rank (launch_timeline, LAUNCH_TIMELINE_RULE;
--launch-timeline-mark REGEX places other kernels, e.g. a separate combine, on the same clock;
--launch-timeline-part-window US books a part kernel issued up to US before a step's first anchor launch, e.g. in
the previous step, to that launch; --launch-timeline-straddle REGEX adds the anchor's work after the last rank's
arrival, and the layer's section after it, against how far the part kernels matching REGEX issued before the anchor
run into it, per rows bin of --launch-timeline-rows-mark, with least-squares slopes: whether a kernel holding CUs at
a persistent launch's start delays it, LAUNCH_TIMELINE_STRADDLE_RULE).
--part-overlap PART=KERNEL_REGEX (with --trace) gives instead how much of PART's kernel time runs at the same time as
kernels matching KERNEL_REGEX on its GPU, per step type, and the streams of both (part_overlap: e.g. whether the shared
expert forked onto an aux stream runs beside Gluon Petit's MegaMoE launches).
--host-gaps CSV [CSV ...] (with --trace; rocprofv3 --hip-runtime-trace and --marker-trace CSVs of the traced processes,
e.g. prof.sh trace with PROF_TRACE_EXTRA='--hip-runtime-trace --marker-trace') gives instead every step's GPU-idle gaps
(at least --host-gap-min-us) by what the host did meanwhile (host_gaps): host-late (the next kernel's launch returned
after the GPU went idle) or queued on the device, the host-late time by HIP function and blocking call on the
launching thread and by ROCTx range (TokenSpeed's nvtx_range under TOKENSPEED_NVTX=1), the gap's position (round
boundary or inside the step), the kernel that ends it, per rank, and the forward thread's HIP calls per step.
--skew-shares TYPE=SHARE,... (with --collective-skew, or --skew-in SKEW_JSON for a saved result) splits Gluon Petit's
peer wait into causes A-D (skew_cause_split): A expert-load imbalance (Combine waiting on the late rank's Stage2 and
Stage1 end, Stage1's after-arrival excess), B the prefill indexer's position cost (ratio-2 full-scan layers of
prefill-carrying steps), C uneven decode rows (the late rank's other pre-Stage1 work), D host gaps, per step type and
as an hour share weighted by the step types' shares.
--skew-rows (with --collective-skew) adds rows_spread (_rows_spread_summary, rows_spread_markdown): per decode-only step
with every rank's own step found, the ranks' traced decode requests (and, with --rounds-log, their contexts, the joined
Decode line's #running-req x avg_seq_len) against the first collective's arrival wait and cause C (the late rank's
extra pre-segment in C's parts): the DP maximum, max / mean, the most-rows rank's extra rows, fits of C on the extra
rows and the extra context (alone and both, numerics/range_compare.py fit_plane), C by extra-row bins, which rank is
late and whether it holds the most rows, persistence and per rank. Without it the result is unchanged key for key.
--skew-static (with --collective-skew) adds static_dynamic (_static_dynamic_summary, STATIC_DYNAMIC_RULE): per launch
(step type, collective, launch in the step) each rank's start and end lateness split into the static part (its mean
lateness at that launch, which a static placement can remove) and the dynamic part (what is left once it is removed),
the static late rank and how often it is the late one, the start and end spread and the last arriver's duration, per
layer group, per rank and as ms per rank-step; --skew-static-loads JSON (tokenspeed expert-placement --json with per-rank
loads, --skew-static-load-kind) fits the end lateness on the placement's rank loads and hottest experts (LOAD_FIT_RULE),
--skew-static-predict LABEL=JSON applies that fit to another placement (STATIC_PREDICT_RULE, a prediction;
--skew-static-hot-scale F scales its hottest-expert term; with --skew-in SKEW_JSON from a saved result;
--skew-static-draft-loads JSON with --skew-static-predict-draft LABEL=JSON predicts the DSpark draft's launches too, from
the draft's rank loads under the measured and the predicted draft placement), and
--skew-static-launch-layers maps a launch to its layer by its index (vLLM). Without it the result is unchanged.
--skew-late-split (with --collective-skew) adds late_split (LATE_SPLIT_RULE, late_split_markdown, printed last): the last
arriver's pre-segment against the ranks' mean, the median-arrival rank and the earliest rank, by part, idle, overlap and
kernel, per layer group and per launch of the step (cause C against each), and the cross-rank slope of each kernel's
pre-segment time on the ranks' rows and contexts. Without it the result and its markdown are unchanged.
--skew-late-rank-work (with --skew-late-split) adds to every part total of kernel_slopes its per_rank rows
(LATE_RANK_WORK_RULE, late_rank_work_markdown): each rank's time in the part, rows, context, time per row and per 1k
context, and its excess over the step's ranks' mean against what the other ranks' fit predicts at its own rows and
context (leave one rank out), so a late rank that carries more work is told from one that is slower at equal work.
--prefill-index-calls (with --trace; no --parts) gives instead TokenSpeed's gfx950 prefill indexer calls in the traces
(PINDEX_CALL_RULE: one call from a _pack_index_queries_padded to the next on a GPU agent, its rows from the pack's grid,
its compress ratio from a block_max launch, its width from the qtile grid, so its chunk start and the keys its rows
see), per ratio: calls, tiles, rows, the rows' token-weighted mean position, key-rows, traced qtile and select ms; a
bench's per-key model applied to them: --ps-per-keyrow RATIO=PS (the qtile ms it predicts and traced / model),
--index-model NAME=RATIO:PS:US_ROW, --index-fit-model NAME=RATIO:C:A_US:B_US_PER_1K (a range_compare.py fit of a C-row
call's time against its start, PINDEX_FIT_MODEL_RULE); --index-layers RATIO=N (default 2=3) also every ms per 1k
computed tokens; --index-windows TRACE_JSON (a --trace-json result; --aggregate-windows picks) keeps the kernels inside
its windows; --prefill-index-json the result.
--aggregate-until-utc TIME (with --aggregate-phase) keeps only the phase's windows whose steps end by TIME, the timed
phase's end, so a window in AIPerf's cancel grace (its requests cancelled, the client log crediting them nothing) is
left out; the result then equals --aggregate-windows of the windows kept (phase_windows_until).
With --aggregate-phase the output adds the decode / prefill shares (trace_attribution; --work-source client-log divides by
the AgentX output tokens and the server log's computed prefill tokens, the same work for every engine), per window the reconciliation
of the trace's steps, rows and tokens with the server log and AgentX (window_table), and every part per window, rank
and step type.
"""
import argparse, bisect, csv, functools, gzip, json, math, os, re, statistics, sys
from collections import defaultdict

# DeepSeek V4.1 Flash's layer types, the one block of model values: the target layers with an indexer, by
# type (the checkpoint's config.json compress_ratios, decode plan section 1); every other target layer is
# plain. They are fixed here, not an input, because the whole tool is that model's decode-plan analysis (its
# components, their kernel order and the kernel names below are DeepSeek V4.1's on TokenSpeed).
PLAIN = "plain"
INDEXER_LAYER_TYPES = (
    ("index full scan, ratio 2 (2/8/14)", frozenset({2, 8, 14})),
    ("index full scan, ratio 1 (20)", frozenset({20})),
    ("index candidates (24-36)", frozenset({24, 28, 32, 36})),
)

# Petit expert parallelism (--moe-backend gluon_petit --all2all-backend gluon_petit, attention data-parallel): the
# routed experts run Gluon Petit's three-launch MegaMoE (tokenspeed_kernel/thirdparty/gluon_petit/lib/moe/rocm/
# mega_moe/mega_moe_two_stage_kernel.py): MegaMoEStage1 sends each rank's routed rows to the experts' ranks over xGMI
# and runs the gate/up GEMM as they arrive (a rank waits there for its peers' tokens), MegaMoEStage2 the down GEMM,
# MegaMoECombine(Residual) returns the weighted expert outputs to the rows' ranks. MegaMoEQuantizeMxFp4Kernel and the
# __amd_rocclr_copyBuffer launches between it and MegaMoEStage1 count as the dispatch by position (a shared-expert
# kernel among them stays the shared expert): Petit's id and weight copies sat there with TOKENSPEED_PETIT_DIRECT_ROUTES
# off; at the EP8 default (direct routes) Petit issues none, and a Mix pass's copies are the MIXED attention's
# prompt-row copies after the dense prefill kernel (--copy-sites lists them). There is no post-MoE all-reduce:
# after the combine the layer closes at the next mHC post (the shared expert, on its auxiliary stream, may still run).
# Petit's fused launches are booked as the dispatch launch they grow from: MegaMoEStage12
# (TOKENSPEED_PETIT_FUSED_STAGE2, stage 2 inside the stage-1 launch) is the dispatch, the combine stays MegaMoECombine;
# MegaMoEStage12Combine (TOKENSPEED_PETIT_FUSED_COMBINE, the combine inside too: the whole MoE in one launch) is the
# dispatch and closes the layer as the combine does.
PETIT_DISPATCH, PETIT_COMBINE = "expert dispatch (Petit stage 1)", "expert combine (Petit)"

COMPONENTS = [
    "step glue (prep, metadata, embed)",
    "mHC seam pre-attention",
    "qkv_a (+q/kv norm)",
    "q proj + rope",
    "KV write (SWA insert)",
    "aux: compressor + indexer chain",
    "sparse MLA",
    "wo_a/wo_b + attn all-reduce",
    "mHC seam pre-FFN",
    "router / top-k",
    "routed MoE",
    "shared expert",
    "post-MoE add + all-reduce",
    "Engram",
    "head + sampling/accept glue",
    "DSpark draft (+tail)",
    "K1 monokernel",
    "K2 monokernel",
    PETIT_DISPATCH,
    PETIT_COMBINE,
]
# the decode monokernels of TokenSpeed dev (--decode-monokernel, python/tokenspeed/runtime/models/
# deepseek_v41_monokernel.py at fe59cd8cb735e5d33d7d7ba78d30b72a85e8169f): K1 (k1_kernel; front_kernel on layer 0 and
# Engram layers, after the regular seam kernels) holds the pre-attention mHC seam, qkv_a + q norm, q proj + rope and
# the SWA insert; the served K2 (attn_wo_kernel) holds the sparse MLA, wo_a/wo_b, the attention all-reduce and the
# pre-FFN mHC seam; the MoE after it (router, shared, routed, post-MoE all-reduce) runs the regular kernels
K1_MONO, K2_MONO = "K1 monokernel", "K2 monokernel"
K1 = ["mHC seam pre-attention", "qkv_a (+q/kv norm)", "q proj + rope", "KV write (SWA insert)"]
K2 = ["sparse MLA", "wo_a/wo_b + attn all-reduce", "mHC seam pre-FFN", "router / top-k", "routed MoE",
      "shared expert", "post-MoE add + all-reduce"]
# what the served K2 (attn_wo_kernel) replaces of the regular layer
K2_SERVED = ["sparse MLA", "wo_a/wo_b + attn all-reduce", "mHC seam pre-FFN"]

RX = {k: re.compile(v) for k, v in {
    "k1": r"^(k1_kernel|front_kernel)\b",
    "k2": r"^attn_wo_kernel\b",
    # gluon_dsv4_prefill*: the prefill sparse attention of an eager Mix round's forward (TokenSpeed DP8EP8, where a Mix
    # round's layers attend only through it on some layers; without it those layers held no attention and were taken
    # for the head). Its names after upstream #4211 (072033cc, on main 0eb81a54): gluon_dsv41_dense_prefill_gfx950 and
    # gluon_dsv41_dense_prefill_sparse_k32/_k64_gfx950 (gfx950) and _dsv41_dense_prefill_kernel (Triton); _gather_kv_rows,
    # the 64-bit KV row gather of the dense prefill (TokenSpeed 2300ab4b), is a @gluon.jit helper inlined into
    # gluon_dsv41_dense_prefill_gfx950 there, named in case a build launches it
    "mla": r"selected_attention|_dsv4_sparse_attention_kernel|gluon_dsv4_prefill|gluon_dsv41_dense_prefill"
           r"|_dsv41_dense_prefill_kernel|_gather_kv_rows",
    # gluon_dsv41_index_*: every TokenSpeed DeepSeek V4.1 indexer kernel (query tile, top-k, top-k select, block max,
    # block select); the query tile and block select ran in the q-projection phase and were counted as its norms.
    # Upstream main 0eb81a54's indexer kernels _gather_index_k_workspace_kernel (ops/attention/dsa/_triton/topk.py),
    # _index_k_layernorm_rope_fp8_scatter_kernel and _rotate_index_query_heads (ops/kvcache/triton.py) are the chain too;
    # the in-place RoPE (_rope_inplace_kernel, and TokenSpeed #4375's gluon_dsv41_rope_inplace_gfx950 in its place) is
    # booked by its site (ROPE_SITE_RULE), not here
    "index": r"_compressor_|_pack_index_queries|gluon_dsv41_index_|index_topk|index_block_max|_global_slots"
             r"|_group_slots|^_pack_kernel|gemv_a16w16|_gather_index_k_workspace_kernel"
             r"|_index_k_layernorm_rope_fp8_scatter_kernel|_rotate_index_query_heads",
    # ROPE_SITE_RULE: the in-place RoPE, the launches it reads its site from (a GEMM or a prompt-row attention), the
    # prompt-row attention, and the attention's q projection (wq_b, a Gluon MXFP8 GEMM)
    "rope": r"^_rope_inplace_kernel|^gluon_dsv41_rope_inplace",
    "rope_site": r"gemm|gemv|_mm_|mm_a16w16|mm_mxfp8|Cijk_|matmul|hipblaslt"
                 r"|gluon_dsv4_prefill|gluon_dsv41_dense_prefill|_dsv41_dense_prefill_kernel",
    "mla_prompt": r"gluon_dsv4_prefill|gluon_dsv41_dense_prefill|_dsv41_dense_prefill_kernel",
    "wq_b": r"^gluon_mm_mxfp8",
    "router": r"router|sqrt_softplus_topk|_precomputed_topk_route",
    "moe": r"_mxfp4_quantize|_stage1_mxfp4|_stage2_mxfp4|_pipelined_moe|moe",
    # the sorted MoE path TokenSpeed 8245acc9 runs at batch 16 (moe_sorting stages, then these two between the
    # quantize and gluon_mxfp4_moe_stage1): scale gather and a buffer fill, named only by position
    "moe_aux": r"_gather_package_cdna4_scale|^__amd_rocclr_fillBuffer",
    "shared": r"gluon_quantize_fp8|_silu_and_mul|gluon_mm_mxfp8",
    "ar": r"iris_pull|ncclDevKernel|all_?reduce",
    "add": r"CUDAFunctor_add<c10::BFloat16>",
    "mhc": r"mhc_|MeanOps",
    "engram_open": r"_mxfp8_embedding_kernel",
    "engram_close": r"_normalized_dot_gate_kernel",
    "engram": r"ngram",
    "petit_pre": r"^MegaMoEQuantize",
    "petit_dispatch": r"^MegaMoEStage1(?:2)?\b",  # MegaMoEStage1 or MegaMoEStage12
    "petit_fused_moe": r"^MegaMoEStage12Combine\b",
    "petit_stage2": r"^MegaMoEStage2\b",
    "petit_combine": r"^MegaMoECombine",
}.items()}


def layer_type(i):
    return next((t for t, layers in INDEXER_LAYER_TYPES if i in layers), PLAIN)


ROPE_SITE_RULE = (
    "RoPE site: the in-place RoPE (_rope_inplace_kernel; TokenSpeed #4375's gluon_dsv41_rope_inplace_gfx950) serves "
    "three callers in a DeepSeek V4.1 layer and is booked by the nearest earlier launch of the target region that is a "
    "GEMM or a prompt-row attention (RX rope_site): after the prompt-row attention (gluon_dsv41_dense_prefill*, "
    "_dsv41_dense_prefill_kernel, gluon_dsv4_prefill*) it is the attention output's inverse RoPE, component sparse MLA; "
    "after a Gluon MXFP8 GEMM in the q-projection phase (wq_b) the attention query's RoPE, component q proj + rope "
    "(a mixed round's query RoPE outside the attention kernel; the parts maps book it to attention); after any other "
    "GEMM the indexer's RoPE, component aux: compressor + indexer chain: on the traced builds its key RoPE follows its "
    "hipBLASLt key projection and its query RoPE the hipBLASLt weights GEMM launched after its MXFP8 query GEMM (a "
    "build that launched that MXFP8 GEMM right before the index query RoPE would book the RoPE as the attention "
    "query's; a mixed round has one attention query and one output RoPE a layer, so their counts agree). Until this rule the symbol was the indexer chain by name: on r2-trace's TokenSpeed trace 11.45 of the "
    "11.98 ms of _rope_inplace_kernel a prompt-carrying rank-step was the attention's (r2-n4)")


def rope_site(prev, phase):
    """ROPE_SITE_RULE: the component of an in-place RoPE launch whose nearest earlier GEMM or prompt-row attention
    launch of the target region is prev (None: none yet) in the layer state machine's phase."""
    if prev and RX["mla_prompt"].search(prev):
        return "sparse MLA"
    if prev and phase == "qproj" and RX["wq_b"].search(prev):
        return "q proj + rope"
    return "aux: compressor + indexer chain"


# A family prefix opts the whole step into fused classification, even for an
# unknown layout. Only a model match in the right region earns an exchange.
FUSED_PREFIX = "moe_fused_ep8x"
MHC_SEAMS = {"gluon_mega_mhc_gfx950", "gluon_mhc_shifted_post_pre_norm_gfx950"}
FUSED_POST = MHC_SEAMS | {"mhc_seam_h5120_rt1_ks5_w8_post_mx"}


def _is_fused(kernel):
    return kernel.startswith(FUSED_PREFIX)


@functools.cache
def _dp8ep8_parts():
    return read_parts(os.path.join(os.path.dirname(__file__), "parts-ts-dp8ep8.json"))


def _model_pair(spec, key):
    # Older maps omit the whole pair. Never fill a partial override from another layout.
    pair = spec[key] if key in spec else _dp8ep8_parts().get(key)
    if not isinstance(pair, dict) or pair.keys() != {"target", "draft"}:
        raise ValueError(f"{key} requires target and draft")
    return pair


def _fused_patterns(target, draft):
    if not all(isinstance(x, str) and x.strip() for x in (target, draft)) or target == draft:
        raise ValueError("fused EP8 requires distinct target and draft layouts")
    return {name: re.compile(rf"^{FUSED_PREFIX}{re.escape(layout)}_a8w4_h5120_i2304_bm(?:64|128)_")
            for name, layout in (("target", target), ("draft", draft))}


def _fused_exchanges(spec, rows):
    if spec.get("fused_ep8") and any(_is_fused(r["kernel"]) for r in rows):
        return _fused_patterns(**_model_pair(spec, "fused_ep8_layouts"))
    return {}


FUSED_INSERT = "rope_fp8_kv_insert_h64_d512_rot64_p64"
FUSED_MLA = "sparse_mla_decode_hg64_p2_mxfp8"
# ragged_slots in amd_reference_decode.py: form the validity mask, scan counts, scan live slots,
# assign offsets and scatter. The same copies, fills and adds occur outside this sequence.
SLOT_OPS = (
    "arange_cuda_out(", "CompareFunctor<long>", "compare_scalar_kernel<int>", "BitwiseAndFunctor<bool>",
    "direct_copy_kernel_cuda(", "sum_functor<int, int, int>", "scan_config_selector<int>", "FillFunctor<int>",
    "__amd_rocclr_copyBuffer", "converting_copy_kernel_cuda<bool, long>", "init_lookback_scan_state_kernel<",
    "scan_config_selector<long>", "CUDAFunctorOnSelf_add<long>", "arange_cuda_out(",
    "elementwise_kernel_manual_unroll<128, 4, at::native::gpu_kernel_impl<at::native::CUDAFunctor_add<long>",
    "vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<long>", "where_kernel_impl(",
    "_cuda_scatter_gather_internal_kernel<true, at::native::OpaqueType<4>, long>::operator()<at::native::TensorAssign>",
)


def _slot_lists(rows, insert, consumer):
    """Label only a complete insert-to-attention sequence. The optional extra list is packed first."""
    names = ["attention window list"]
    if rows[consumer]["kernel"] == FUSED_MLA + "_x":
        names.insert(0, "attention extra list")
    span = rows[insert + 1:consumer]
    queue = rows[consumer].get("queue")
    if queue != rows[insert].get("queue") or any(bool(r.get("queue")) != bool(queue) for r in span):
        return
    # An auxiliary selection-table copy can interleave with the first window conversion.
    if queue:
        span = [r for r in span if r["queue"] == queue]
    ops = SLOT_OPS * len(names)
    if len(span) != len(ops) or not all(op in r["kernel"] for op, r in zip(ops, span)):
        return
    if len(names) == 2 and any(a["kernel"] != b["kernel"] for a, b in zip(span, span[len(SLOT_OPS):])):
        return
    for j, r in enumerate(span):
        r["component"] = names[j // len(SLOT_OPS)]


def classify(rows, fused_ep8=False):
    """Add component and layer (-1 outside target layers) to rows in GPU start order.
    fused_ep8 selects the DP8EP8 fused decode boundaries and list sequences."""
    patterns = _fused_patterns(**_model_pair({}, "fused_ep8_layouts")) if fused_ep8 else None
    return _classify(rows, patterns)


def _classify(rows, fused_ep8):
    region, phase, layer, engram = "glue", None, -1, False
    site = None  # the last GEMM or prompt-row attention of the target region (ROPE_SITE_RULE)
    insert = None
    for i, r in enumerate(rows):
        n = r["kernel"]
        if region == "glue" and n.startswith("_mhc_init_kernel"):
            region, phase, layer = "target", "pre_attn", 0
        elif region == "target" and (n.startswith("_reference_rmsnorm_kernel") or
                                     (fused_ep8 and n == "mhc_post_collapse_rmsnorm_h5120_post")):
            region = "head"
        elif region == "target" and n.startswith("_apply_stop_conditions_kernel"):
            # TokenSpeed main 0eb81a54 and later: the target's final norm is fused into its last mHC collapse and its
            # LM head, argmax, chain verify and stop conditions run before any _reference_rmsnorm_kernel (which is
            # then the DSpark draft's norm), so the head opens no region of its own: the trailing seam (mHC post, LM
            # head, verify) is a layer without sparse MLA and folds into the head below, and the stop conditions end
            # the target as they end the head in the older order; everything after them is the draft (r1-trace)
            r["component"], r["layer"] = "head + sampling/accept glue", -1
            region = "draft"
            continue
        # a layer opens at the mHC post after the previous layer's MoE all-reduce, or at K1 (it folds that post in)
        if region == "target" and phase in ("moe_ar", "ep_combined") and (
                n.startswith("gluon_mhc_post") or RX["k1"].search(n) or (fused_ep8 and n in FUSED_POST)):
            layer, phase = layer + 1, "pre_attn"
        comp = None
        if fused_ep8 and _is_fused(n):
            if region == "target" and fused_ep8["target"].match(n):
                comp, phase = "routed MoE", "ep_combined"
            elif region == "draft" and fused_ep8["draft"].match(n):
                comp = "DSpark draft (+tail)"
            else:
                comp = "unresolved"
        elif region == "glue":
            comp = "step glue (prep, metadata, embed)"
        elif region == "head":
            comp = "head + sampling/accept glue"
            if n.startswith("_apply_stop_conditions_kernel"):
                region = "draft"
        elif region == "draft":
            comp = "DSpark draft (+tail)"
        else:
            if RX["engram_open"].search(n):
                engram = True
            if fused_ep8 and n == FUSED_INSERT:
                comp, phase, insert = "KV write (SWA insert)", "kv", i
            elif fused_ep8 and n in (FUSED_MLA, FUSED_MLA + "_x"):
                if insert is not None:
                    _slot_lists(rows, insert, i)
                comp, phase, insert = "sparse MLA", "mla", None
            elif fused_ep8 and n in ("_record_expert_load_kernel", "_dispatch_topk_ids_hashed_kernel") and phase == "moe":
                comp = "router / top-k"
            elif fused_ep8 and n in ("_iris_mxfp8_row_gather_kernel", "_normalized_dot_gate_kernel"):
                comp = "Engram"
            elif engram or RX["engram"].search(n):
                comp = "Engram"
                if RX["engram_close"].search(n):
                    engram = False
            elif RX["k1"].search(n):
                comp, phase = K1_MONO, "kv"
            elif RX["k2"].search(n):
                comp, phase = K2_MONO, "pre_ffn"
            elif RX["mla"].search(n):
                comp, phase = "sparse MLA", "mla"
            elif RX["rope"].search(n):
                comp = rope_site(site, phase)
            elif RX["index"].search(n):
                comp = "aux: compressor + indexer chain"
            elif n.startswith("_swa_rope_insert"):
                comp, phase = "KV write (SWA insert)", "kv"
            elif RX["router"].search(n):
                comp, phase = "router / top-k", "moe"
            elif RX["petit_pre"].search(n):
                comp, phase = PETIT_DISPATCH, "petit_pre"
            elif phase == "petit_pre" and n.startswith("__amd_rocclr_copyBuffer"):
                comp = PETIT_DISPATCH
            elif RX["petit_fused_moe"].search(n):
                comp, phase = PETIT_DISPATCH, "ep_combined"
            elif RX["petit_dispatch"].search(n):
                comp, phase = PETIT_DISPATCH, "moe"
            elif RX["petit_stage2"].search(n):
                comp, phase = "routed MoE", "moe"
            elif RX["petit_combine"].search(n):
                comp, phase = PETIT_COMBINE, "ep_combined"
            elif phase == "ep_combined" and RX["add"].search(n):
                comp, phase = "post-MoE add + all-reduce", "moe_ar"
            elif RX["moe"].search(n) or (phase == "moe" and RX["moe_aux"].search(n)):
                comp, phase = "routed MoE", "moe"
            elif phase == "moe" and RX["add"].search(n):
                comp, phase = "post-MoE add + all-reduce", "moe_ar"
            elif phase == "moe_ar" and RX["ar"].search(n):
                comp = "post-MoE add + all-reduce"
            elif phase in ("moe", "petit_pre", "ep_combined") and RX["shared"].search(n):
                comp = "shared expert"
            elif fused_ep8 and n == "rmsnorm_dual_mxfp8_q1280_kv512":
                comp, phase = "qkv_a (+q/kv norm)", "qproj"
            elif fused_ep8 and n == "_index_key_norm_rope_scatter":
                comp = "aux: compressor + indexer chain"
            elif fused_ep8 and RX["ar"].search(n):
                comp = "communication"
            elif fused_ep8 and not (RX["mhc"].search(n) or n.startswith((
                    "gluon_mm_", "Cijk_", "flydsl_mxfp8_", "grouped_mxfp8_g8_n1024_k4096_", "_rmsnorm_fp8",
                    "gluon_rmsnorm_fp8"))):
                comp = "unresolved"
            elif phase in ("mla", "wo") and not RX["mhc"].search(n):
                comp, phase = "wo_a/wo_b + attn all-reduce", "wo"
            elif RX["mhc"].search(n):
                comp = "mHC seam pre-FFN" if phase in ("wo", "pre_ffn") else "mHC seam pre-attention"
                phase = "pre_ffn" if phase in ("wo", "pre_ffn") else "pre_attn"
            elif n.startswith(("_rmsnorm_fp8", "gluon_rmsnorm_fp8")):  # Q's latent norm + quantize; Gluon from #4375
                comp, phase = "qkv_a (+q/kv norm)", "qproj"
            elif phase == "pre_attn":
                comp = "qkv_a (+q/kv norm)"
            elif phase == "qproj":
                comp = "q proj + rope"
            else:
                # e.g. between the SWA insert and the selected attention: the index path the attention waits on
                comp = "aux: compressor + indexer chain"
        r["component"] = comp
        if region == "target" and RX["rope_site"].search(n):
            site = n
        r["layer"] = layer if region == "target" else -1
    # the seam after the last layer's all-reduce (mHC post + collapse before the final norm) opens no layer
    with_mla = {r["layer"] for r in rows if r["component"] in ("sparse MLA", K2_MONO)}
    for r in rows:
        if r["layer"] >= 0 and r["layer"] not in with_mla:
            r["component"], r["layer"] = ("unresolved" if fused_ep8 else "head + sampling/accept glue"), -1
    return rows


def listing(rows, select):
    """Markdown list of the kernels of the selected rows: index in step, layer, component, gap, duration, name."""
    out = ["| # | layer | component | idle gap before (us) | duration (us) | kernel |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows):
        if select(r):
            name = r["kernel"]
            name = ("hipBLASLt " + name[:30]) if name.startswith("Cijk_") else re.sub(r"\(.*", "", name)[:80]
            out.append(f"| {i} | {r['layer']} | {r['component']} | {r['gap_us']:.1f} | {r['dur_us']:.1f} | `{name}` |")
    return out


def load(path, rank=None):
    rows = [r for r in csv.DictReader(open(path)) if rank is None or r["rank"] == rank]
    for r in rows:
        r["dur_us"], r["gap_us"], r["offset_us"] = float(r["dur_us"]), float(r["gap_before_us"]), float(r["offset_us"])
    return rows


def summarize(rows):
    comp = {c: dict(n=0, dur=0.0, gap=0.0) for c in COMPONENTS}
    layers = defaultdict(lambda: dict(n=0, dur=0.0, gap=0.0, comp=defaultdict(lambda: [0, 0.0, 0.0])))
    for r in rows:
        d = comp[r["component"]]
        d["n"] += 1; d["dur"] += r["dur_us"]; d["gap"] += r["gap_us"]
        if r["layer"] >= 0:
            L = layers[r["layer"]]
            L["n"] += 1; L["dur"] += r["dur_us"]; L["gap"] += r["gap_us"]
            c = L["comp"][r["component"]]; c[0] += 1; c[1] += r["dur_us"]; c[2] += r["gap_us"]
    return comp, layers


def fold(layers, members):
    """Per step: kernels of the fold, launches removed (kernels - 1 per layer) and the idle gaps before its
    kernels (all of them, including the gap before each layer's first kernel of the fold)."""
    n = dur = gap = 0.0
    nl = 0
    for L in layers.values():
        k = sum(L["comp"][c][0] for c in members)
        if not k:
            continue
        nl += 1
        n += k; dur += sum(L["comp"][c][1] for c in members); gap += sum(L["comp"][c][2] for c in members)
    return dict(layers=nl, kernels=int(n), launches_removed=int(n - nl), kernel_us=dur, idle_us=gap)


def read_parts(parts):
    """A parts file (path) as its dict, read once; a dict is returned as is."""
    return parts if isinstance(parts, dict) else json.load(open(parts))


def parts_classifier(parts):
    """A parts file's "classifier": "position" (default, TokenSpeed's layer state machine, classify) or "symbol"
    (another engine's trace, e.g. parts-vllm.json: its rules match the step region and kernel symbol,
    classify_symbols). parts: a path or read_parts' dict."""
    return read_parts(parts).get("classifier", "position")


PETIT_POST = "gluon_mhc_post_gfx950"
PETIT_SEAMS = MHC_SEAMS | {PETIT_POST}
PETIT_BLOCK = "_dspark_block_kernel"
PETIT_TARGET = ("_rmsnorm_fp8_group32_swa_insert", "gluon_dsv41_selected_attention_waves_gfx950")
PETIT_DRAFT = ("_rmsnorm_fp8_group32_ue8m0", "gluon_dsv41_dense_prefill_sparse_k32_gfx950")


def _petit_anchor(n):
    return n.startswith(("MegaMoE", "_silu_and_mul", "_rmsnorm_fp8")) or bool(RX["mla"].search(n))


def _petit_decode_layers(names, target, draft):
    """Return target and draft spans for a complete DP8EP8 Stage12 decode graph, else None."""
    if any(type(n) is not int or n < 1 for n in (target, draft)):
        raise ValueError("petit_layers requires positive integer counts")
    boundary = ("_verify_chain_target_sampled_kernel", "_apply_stop_conditions_kernel", PETIT_BLOCK)
    markers = [(i, n) for i, n in enumerate(names) if n in boundary]
    if names.count("_mhc_init_kernel") != 1 or tuple(n for _, n in markers) != boundary:
        return
    verify, _, block = (i for i, _ in markers)
    if "_reference_rmsnorm_kernel" in names[:verify] or any(map(_petit_anchor, names[verify:block])):
        return

    # A seam runs twice per layer. The shared activation can appear anywhere
    # around Stage12 and Combine, but must occur exactly once before the post.
    spans = []
    shared = "_silu_and_mul_fp8_group32_ue8m0"
    for lo, hi, count, attention in ((0, verify, target, PETIT_TARGET), (block, len(names), draft, PETIT_DRAFT)):
        layers = []
        start, ffn = lo, False
        anchors = []
        for i in range(lo + 1, hi):
            n = names[i]
            if n in PETIT_SEAMS:
                if ffn:
                    if shared not in anchors:
                        return
                    anchors.remove(shared)
                    if anchors != ["MegaMoEStage12", "MegaMoECombine"]:
                        return
                    layers.append((start, i))
                    start = i
                elif tuple(anchors) != attention:
                    return
                ffn, anchors = not ffn, []
            elif _petit_anchor(n):
                anchors.append(n)
        if ffn or anchors or len(layers) != count or names[start] != PETIT_POST:
            return
        spans.append(layers)
    return spans


def _label_petit_decode(rows, counts):
    names = [r["kernel"] for r in rows]
    if "MegaMoEStage12" not in names or (PETIT_TARGET[0] not in names and MHC_SEAMS.isdisjoint(names)):
        return
    # A cut before verification can still have distinct positions from plain posts.
    # Leave that prefix alone unless a target label already covers multiple consumers.
    if PETIT_BLOCK not in names:
        selected = [r["layer"] for r in rows if r["kernel"] == PETIT_TARGET[1]]
        if len(set(selected)) == len(selected):
            return
    spans = _petit_decode_layers(names, **counts)
    if not spans:
        for r in rows:
            r["layer"], r["layer_ambiguous"] = -1, True
        return
    for key, layers in zip(("layer", "draft_layer"), spans):
        for layer, (lo, hi) in enumerate(layers):
            for r in rows[lo:hi]:
                r[key] = layer


def classify_by_parts(rows, parts):
    """Classifies rows with the classifier the parts file names (its "regions" for "symbol"; "hybrid": the regions,
    then TokenSpeed's layer state machine (classify) on the rows of each region named in "position_regions", e.g. the
    decode graph step of a TokenSpeed Mix round, whose extend forward and tail stay their regions)."""
    d = read_parts(parts)
    kind = parts_classifier(d)
    if kind == "symbol":
        return classify_symbols(rows, d.get("regions", ()))
    if kind == "hybrid":
        classify_symbols(rows, d.get("regions", ()))
        fused = _fused_exchanges(d, rows)
        for region in d.get("position_regions", ()):
            sub = [r for r in rows if r["component"] == region]
            if sub:
                _classify(sub, fused)
                if not fused and d.get("petit_decode") and rows[0]["kernel"] == "fused_decode_input_prep_kernel":
                    _label_petit_decode(sub, _model_pair(d, "petit_layers"))
            if fused:
                for r in rows:
                    if r["component"] == "prep":
                        if _is_fused(r["kernel"]):
                            r["component"] = "unresolved"
                        elif sub and r["kernel"] == "_decode_window_kernel":
                            r["component"] = "target window"
        return rows
    return classify(rows)


def classify_symbols(rows, regions=()):
    """Another engine's step, without TokenSpeed's layer state machine: every kernel's component is the step region
    it falls in and its layer is -1. regions: ordered (name, start regex) pairs (a parts file's "regions"); the step
    opens in the first region, and region i + 1 begins at the first kernel after region i's start that matches its
    regex (each region's start is looked for only once the previous one has begun). Without regions every component
    is 'symbol only'."""
    regions = [(r["region"], re.compile(r["start"])) for r in regions]
    cur = 0
    for r in rows:
        if regions and cur + 1 < len(regions) and regions[cur + 1][1].search(r["kernel"]):
            cur += 1
        r["component"], r["layer"] = (regions[cur][0] if regions else "symbol only"), -1
    return rows


def load_parts(parts):
    """(rules, default part, row order) of a parts file (a path or read_parts' dict). A rule is (part, component regex,
    kernel regex, at, between): at = ((offset, regex), ...) from the rule's optional "at" {"offset": regex}, the kernels
    at those offsets in the step (e.g. "1": the next one, "-1": the one before) must match too (a GEMM symbol that
    serves several parts, told apart by its neighbours); between = (after regex, before regex) from the optional
    "between" {"after": regex, "before": regex}: of the step's kernels matching either, the nearest one before the
    kernel must match "after" and the nearest one after it "before" (a generic kernel that serves a part only inside
    one stretch of the layer, however many launches of another stream interleave there, e.g. the PyTorch gather of a
    static expert placement's dispatch map between the router's top-k and Gluon Petit's dispatch); a "between" may also
    give "with": regex, and then another kernel of that stretch (strictly between those two markers) must match it (a
    launch order told apart by what else runs in the stretch, e.g. the shared expert forked before the router's top-k)."""
    d = read_parts(parts)
    rules = []
    for r in d["parts"]:
        between = None
        if r.get("between"):
            b = r["between"]
            between = (re.compile(b["after"]), re.compile(b["before"])) + ((re.compile(b["with"]),) if "with" in b else ())
        rules.append((r["part"], re.compile(r["component"]) if "component" in r else None,
                      re.compile(r["kernel"]) if "kernel" in r else None,
                      tuple((int(o), re.compile(x)) for o, x in r.get("at", {}).items()), between))
    return rules, d.get("default", "other"), d.get("rows", [])


def _between(rows, i, after, before, with_=None):
    """Whether rows[i] lies between an "after" launch and a "before" launch of its step: the nearest kernel before it
    matching either regex matches after (checked first), the nearest one after it matching either matches before; with
    with_ (a regex), another kernel strictly between those two launches must also match it."""
    for a in range(i - 1, -1, -1):
        n = rows[a]["kernel"]
        if after.search(n):
            break
        if before.search(n):
            return False
    else:
        return False
    for b in range(i + 1, len(rows)):
        n = rows[b]["kernel"]
        if before.search(n):
            return with_ is None or any(with_.search(rows[j]["kernel"]) for j in range(a + 1, b) if j != i)
        if after.search(n):
            return False
    return False


def _rule_holds(rule, rows, i):
    p, c, k, at, between = rule
    r = rows[i]
    if not ((c is None or c.search(r["component"])) and (k is None or k.search(r["kernel"]))):
        return False
    for o, rx in at:
        j = i + o
        if not (0 <= j < len(rows) and rx.search(rows[j]["kernel"])):
            return False
    return between is None or _between(rows, i, *between)


def assign_parts(rows, rules, default):
    """Adds 'part' to each classified row: the first rule matching its component, its kernel symbol and (rules with
    "at" or "between") its neighbours' symbols."""
    for i, r in enumerate(rows):
        r["part"] = next((rule[0] for rule in rules if _rule_holds(rule, rows, i)), default)
    return rows


def _geo(r, key):
    v = r.get(key)
    return int(v) if v not in (None, "") else None


def _lds(r, lds=None):
    """(static, total) LDS bytes of a row (LDS_RULE): the trace's static size and the joined total; a row of an older
    analyze_trace.py, whose lds_bytes was the static size, has no total unless --kernel-lds names its kernel."""
    if "lds_static_bytes" in r:
        static, total = _geo(r, "lds_static_bytes"), _geo(r, "lds_bytes")
    else:
        static, total = _geo(r, "lds_bytes"), None
    if lds:
        joined = ANALYZE_TRACE.lds_of(r["kernel"], lds)
        total = joined if joined != "" else total
    return static, total


def _load_owner(subject, name):
    """The toolkit's SUBJECT/NAME.py, loaded by path."""
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir, subject, name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANALYZE_TRACE = _load_owner("profiling", "analyze_trace")  # the owner of rocprofv3 rows and of LDS_RULE
RANGE_COMPARE = _load_owner("numerics", "range_compare")  # the owner of fits (fit_plane)


def part_tables(rows, order, tax, cus, wall_us=None, lds=None):
    """Part totals and per-(part, symbol, launch shape) rows of one step. Busy = union of [offset, offset + dur]; lds:
    the --kernel-lds map (LDS_RULE)."""
    span = max(r["offset_us"] + r["dur_us"] for r in rows)
    gaps = sum(r["gap_us"] for r in rows)
    busy = span - gaps
    total = sum(r["dur_us"] for r in rows)
    wall = wall_us if wall_us else span
    parts = {p: dict(n=0, dur=0.0) for p in order}
    shapes = {}
    for r in rows:
        d = parts.setdefault(r["part"], dict(n=0, dur=0.0))
        d["n"] += 1
        d["dur"] += r["dur_us"]
        key = (r["part"], r["kernel"], _geo(r, "grid_wg"), _geo(r, "wg_size"), _geo(r, "vgpr"), _lds(r, lds),
               _geo(r, "scratch_bytes"), _geo(r, "accum_vgpr"))
        e = shapes.setdefault(key, dict(n=0, dur=0.0))
        e["n"] += 1
        e["dur"] += r["dur_us"]
    totals = {p: dict(kernels=d["n"], traced_ms=d["dur"] / 1e3, net_ms=max(0.0, d["dur"] - tax * d["n"]) / 1e3)
              for p, d in parts.items() if p != "idle gaps"}
    idle = max(0.0, wall - busy)
    totals["idle gaps"] = dict(kernels=0, traced_ms=idle / 1e3, net_ms=None)
    summary = dict(wall_ms=wall / 1e3, span_ms=span / 1e3, busy_ms=busy / 1e3, kernel_sum_ms=total / 1e3,
                   overlap_ms=(total - busy) / 1e3, idle_ms=idle / 1e3, idle_fraction=idle / wall if wall else 0.0,
                   kernels=len(rows), tax_us=tax, cus=cus)
    table = []
    for (part, name, wg, wgs, vgpr, lds, scr, acc), e in shapes.items():
        waves = None if wg is None or wgs is None else wg * -(-wgs // 64) / cus
        table.append(dict(part=part, kernel=name, calls_per_step=e["n"], traced_ms=e["dur"] / 1e3,
                          net_ms=max(0.0, e["dur"] - tax * e["n"]) / 1e3, grid_wg=wg, wg_size=wgs,
                          wg_over_cus=None if wg is None else wg / cus, vgpr=vgpr, lds_static_bytes=lds[0],
                          lds_bytes=lds[1],
                          scratch_bytes=scr, accum_vgpr=acc, waves_per_cu=waves))
    table.sort(key=lambda t: -t["traced_ms"])
    return totals, summary, table


PART_CSV_FIELDS = ["part", "kernel", "calls_per_step", "traced_ms", "net_ms", "grid_wg", "wg_size", "wg_over_cus", "vgpr",
                   "lds_static_bytes", "lds_bytes", "scratch_bytes", "accum_vgpr", "waves_per_cu", "prefill_launches", "prefill_wg_min",
                   "prefill_wg_median", "prefill_wg_max"]
PREFILL_FIELDS = PART_CSV_FIELDS[-4:]


def add_prefill_geometry(table, path, rank=None):
    """Adds the symbol's launches and workgroups outside the steps (symbol_geometry.csv 'out_*') to each table row."""
    geo = {}
    for r in csv.DictReader(open(path)):
        if rank is None or r["rank"] == rank:
            geo.setdefault(r["kernel"], r)
    for t in table:
        g = geo.get(t["kernel"])
        vals = [g["out_launches"], g["out_wg_min"], g["out_wg_median"], g["out_wg_max"]] if g else [0, "", "", ""]
        for k, v in zip(PREFILL_FIELDS, vals):
            t[k] = int(v) if v not in ("", None) else None
    return table


def _dash(v, nd=2):
    """A markdown cell: "-" for None, else the number with nd decimals."""
    return "-" if v is None else f"{v:.{nd}f}"


def _num(v, nd=3):
    """A markdown cell: "-" for None, else the number with thousands separators and nd decimals."""
    return "-" if v is None else f"{v:,.{nd}f}"


def _fmt(v, nd=4):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else v)


def parts_markdown(totals, summary, table, order, top=30):
    out = ["", f"Parts (wall {summary['wall_ms']:.3f} ms, kernels {summary['kernels']}, kernel sum {summary['kernel_sum_ms']:.3f}"
           f" ms, busy union {summary['busy_ms']:.3f} ms, overlap {summary['overlap_ms']:.3f} ms, idle fraction "
           f"{summary['idle_fraction']:.3f}; net = traced - {summary['tax_us']:g} us per kernel)", "",
           "| part | kernels/step | traced ms/step | net ms/step |", "|---|---|---|---|"]
    for p in order + sorted(set(totals) - set(order)):
        t = totals.get(p)
        if t is None:
            continue
        net = "-" if t["net_ms"] is None else f"{t['net_ms']:.3f}"
        out.append(f"| {p} | {t['kernels']} | {t['traced_ms']:.3f} | {net} |")
    cus = summary["cus"]
    under = [t for t in table if t["grid_wg"] is not None and t["grid_wg"] < cus]
    ut, un = sum(t["traced_ms"] for t in under), sum(t["net_ms"] for t in under)
    out += ["", f"Launch shapes with fewer workgroups than the {cus} CUs: {len(under)} shapes, "
            f"{sum(t['calls_per_step'] for t in under)} launches/step, {ut:.3f} ms traced ({ut / summary['wall_ms']:.1%} of "
            f"the wall), {un:.3f} ms net", "", "| part | under-filled launches/step | traced ms | net ms | share of the part (traced) |",
            "|---|---|---|---|---|"]
    for p in order:
        sel = [t for t in under if t["part"] == p]
        if sel and p in totals and totals[p]["traced_ms"]:
            st = sum(t["traced_ms"] for t in sel)
            out.append(f"| {p} | {sum(t['calls_per_step'] for t in sel)} | {st:.3f} | {sum(t['net_ms'] for t in sel):.3f} | "
                       f"{st / totals[p]['traced_ms']:.0%} |")
    out += ["",
            f"| # | part | kernel | calls | traced ms | net ms | workgroups | WG size | WG/CUs | waves/CU | VGPR (acc) | LDS B | scratch B |"
            " prefill launches | prefill WG min/median/max |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(table[:top]):
        name = ("hipBLASLt " + t["kernel"][:40]) if t["kernel"].startswith("Cijk_") else re.sub(r"\(.*", "", t["kernel"])[:70]
        out.append(f"| {i + 1} | {t['part']} | `{name}` | {t['calls_per_step']} | {t['traced_ms']:.3f} | {t['net_ms']:.3f} | "
                   f"{_fmt(t['grid_wg'])} | {_fmt(t['wg_size'])} | {_fmt(t['wg_over_cus'], 2)} | {_fmt(t['waves_per_cu'], 2)} | "
                   f"{_fmt(t['vgpr'])} ({_fmt(t['accum_vgpr'])}) | {_lds_cell(t)} | {_fmt(t['scratch_bytes'])} | "
                   f"{_fmt(t.get('prefill_launches'))} | {_fmt(t.get('prefill_wg_min'))}/{_fmt(t.get('prefill_wg_median'))}/"
                   f"{_fmt(t.get('prefill_wg_max'))} |")
    if any(t.get("lds_bytes") is None and t.get("lds_static_bytes") is not None for t in table[:top]):
        out += ["", "LDS B: Ns is the trace's static LDS only (dynamic not traced; " + ANALYZE_TRACE.LDS_RULE + ")."]
    return out


def _lds_cell(t):
    """The table's LDS: the total per workgroup when known, else the trace's static size marked 's' (LDS_RULE)."""
    if t.get("lds_bytes") is not None:
        return _fmt(t["lds_bytes"])
    return "" if t.get("lds_static_bytes") is None else f"{t['lds_static_bytes']}s"


def mean_parts(paths, out, trim_wall=None):
    """The part-by-part mean of several --parts-json files (one step each): kernels, traced_ms and net_ms per part
    (net_ms None when any input has none), the mean of the numeric step summary fields, n_steps, the sources and each
    part's traced_ms min/max. Parts missing from a step count 0 there. trim_wall F drops the steps whose wall is above
    F x the median wall first (a step stretched by a peer's prefill or a host stall), listed in 'dropped'. Returns
    the markdown table's lines."""
    docs = [json.load(open(p)) for p in paths]
    dropped = []
    if trim_wall:
        walls = sorted(d["step"]["wall_ms"] for d in docs)
        cut = trim_wall * walls[len(walls) // 2]
        keep = [(p, d) for p, d in zip(paths, docs) if d["step"]["wall_ms"] <= cut]
        dropped = [os.path.basename(p) for p, d in zip(paths, docs) if d["step"]["wall_ms"] > cut]
        paths, docs = [p for p, _ in keep], [d for _, d in keep]
    n = len(docs)
    order = list(docs[0].get("rows", []))
    for d in docs:
        order += [p for p in d["parts"] if p not in order]
    parts = {}
    for p in order:
        vals = [d["parts"].get(p, dict(kernels=0, traced_ms=0.0, net_ms=0.0)) for d in docs]
        nets = [v.get("net_ms") for v in vals]
        tr = [v["traced_ms"] for v in vals]
        parts[p] = dict(kernels=sum(v["kernels"] for v in vals) / n, traced_ms=sum(tr) / n,
                        net_ms=None if any(x is None for x in nets) else sum(nets) / n,
                        traced_ms_min=min(tr), traced_ms_max=max(tr))
    keys = [k for k, v in docs[0]["step"].items() if isinstance(v, (int, float))]
    step = {k: sum(d["step"].get(k, 0) for d in docs) / n for k in keys}
    json.dump(dict(parts=parts, step=step, rows=docs[0].get("rows", order), holds=docs[0].get("holds", {}), n_steps=n,
                   sources=[os.path.basename(p) for p in paths], dropped=dropped, trim_wall=trim_wall),
              open(out, "w"), indent=1)
    L = [f"mean of {n} step(s){f' ({len(dropped)} dropped above {trim_wall:g} x the median wall)' if trim_wall else ''}: wall {step.get('wall_ms', 0):.3f} ms, busy {step.get('busy_ms', 0):.3f} ms, "
         f"kernels {step.get('kernels', 0):.1f}", "", "| part | kernels/step | traced ms (mean) | min | max |",
         "|---|---|---|---|---|"]
    for p in order:
        v = parts[p]
        if v["kernels"] or v["traced_ms"]:
            L.append(f"| {p} | {v['kernels']:.1f} | {v['traced_ms']:.3f} | {v['traced_ms_min']:.3f} | "
                     f"{v['traced_ms_max']:.3f} |")
    return L

def region_parts_spec(spec, region_parts):
    """A copy of parts file spec (read_parts' dict) in which each step region of region_parts ({region: part}, e.g.
    {"decode": "decode rows (graph step)"}) is one part: a rule ahead of the file's rules, the region left out of a
    "hybrid" file's position classification (TokenSpeed's layer state machine) and the part first in the rows. A
    TokenSpeed Mix round with parts-ts-dp2tp2.json and decode = "decode rows (graph step)" is its extend forward by
    part beside the decode rows' graph step as one row (the extend-round floor table of decode_floor.py)."""
    if not region_parts:
        return spec
    if parts_classifier(spec) not in ("symbol", "hybrid"):
        raise ValueError("--region-part needs a parts file with step regions (classifier symbol or hybrid)")
    names = [r["region"] for r in spec.get("regions", ())]
    unknown = sorted(set(region_parts) - set(names))
    if unknown:
        raise ValueError(f"--region-part: no step region {unknown} in the parts file (regions {names})")
    d = dict(spec)
    d["parts"] = [{"part": p, "component": f"^{re.escape(r)}$"} for r, p in region_parts.items()] + list(spec["parts"])
    d["position_regions"] = [r for r in spec.get("position_regions", ()) if r not in region_parts]
    rows = list(spec.get("rows", []))
    d["rows"] = [p for p in dict.fromkeys(region_parts.values()) if p not in rows] + rows
    return d


# --trace: whole collection-period windows of a busy server (large-batch decode and prefill-carrying steps)
def _trace_pid(path, row=None):
    """The process of a rocprofv3 CSV row: its Process_Id column, else the file name's leading number (prof.sh trace
    writes <pid>_kernel_trace.csv, <pid>_hip_api_trace.csv, <pid>_marker_api_trace.csv), else the path."""
    if row is not None and row.get("Process_Id"):
        return str(row["Process_Id"])
    m = re.match(r"(\d+)_", os.path.basename(path))
    return m.group(1) if m else path


def load_rocprof(paths):
    """Kernels of rocprofv3 kernel-trace CSVs (a .gz one read as such) grouped by GPU agent: {agent: [dict(start, end,
    kernel, grid_x, grid_wg, wg_x, wg_y, wg_size, vgpr, accum_vgpr, lds_static_bytes, scratch_bytes, stream, queue,
    corr, pid)]} sorted by start (ns, the trace clock); grid_wg is the workgroups of the launch, wg_x / wg_y its
    workgroups along x and y; the LDS is the trace's static size (analyze_trace.py LDS_RULE); queue is the Queue_Id
    ("" when absent; --launch-overlap's lane); corr (Correlation_Id, 0 when absent) and pid (_trace_pid) join a kernel
    to the HIP API call that launched it (--host-gaps)."""
    by = defaultdict(list)
    for path in paths:
        fpid = _trace_pid(path)
        with (gzip.open(path, "rt", newline="") if str(path).endswith(".gz") else open(path, newline="")) as f:
            for r in csv.DictReader(f):
                if r.get("Kind", "KERNEL_DISPATCH") != "KERNEL_DISPATCH":
                    continue
                gx, gy, gz = (int(r.get(k) or 1) for k in ("Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"))
                wx, wy, wz = (max(1, int(r.get(k) or 1)) for k in ("Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"))
                by[r["Agent_Id"]].append(dict(
                    start=int(r["Start_Timestamp"]), end=int(r["End_Timestamp"]), kernel=r["Kernel_Name"], grid_x=gx,
                    grid_wg=-(-gx // wx) * -(-gy // wy) * -(-gz // wz), wg_x=-(-gx // wx), wg_y=-(-gy // wy),
                    wg_size=wx * wy * wz,
                    vgpr=int(r.get("VGPR_Count") or 0), accum_vgpr=int(r.get("Accum_VGPR_Count") or 0),
                    lds_static_bytes=int(r.get("LDS_Block_Size") or 0), scratch_bytes=int(r.get("Scratch_Size") or 0),
                    stream=r.get("Stream_Id", ""), queue=r.get("Queue_Id", ""), corr=int(r.get("Correlation_Id") or 0),
                    pid=str(r["Process_Id"]) if r.get("Process_Id") else fpid))
    for k in by.values():
        k.sort(key=lambda x: x["start"])
    return dict(by)


def load_copies(paths):
    """Memory copies of rocprofv3 --memory-copy-trace CSVs (<pid>_memory_copy_trace.csv): [dict(start, end, direction,
    src, dst, bytes)] sorted by start (ns, the kernel trace's clock). Bytes come from the first of the columns Bytes,
    Size, Copy_Bytes the CSV has (None when it has none)."""
    out = []
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("Kind", "MEMORY_COPY") != "MEMORY_COPY":
                    continue
                b = next((r[k] for k in ("Bytes", "Size", "Copy_Bytes") if r.get(k) not in (None, "")), None)
                out.append(dict(start=int(r["Start_Timestamp"]), end=int(r["End_Timestamp"]),
                                direction=r.get("Direction", "?"), src=r.get("Source_Agent_Id"),
                                dst=r.get("Destination_Agent_Id"), bytes=int(b) if b is not None else None))
    out.sort(key=lambda c: c["start"])
    return out


# --copy-sites: where a trace's device copies sit. PyTorch's same-dtype contiguous copy_ (a slice assignment, clone,
# .contiguous() of a contiguous view) is one hipMemcpyAsync (hipMemcpyWithStream when synchronous) that ROCclr runs as
# the __amd_rocclr_copyBuffer blit kernel on the GPU, which rocprofv3 --memory-copy-trace does not record (it records
# SDMA copies). COPY_BYTES_RULE: that kernel takes 16 bytes a work-item, its grid rounded up to its 512-item workgroup
# and capped at 131,072 items, so a launch of grid G < 131,072 copies more than G - 512 and at most G bytes x 16
# (r3-copy, gfx950, ROCm 7.17: 196,608 B -> 12,288, 65,536 B -> 4,096, 6,144 B -> 512; every copy of 2 MiB or more
# -> 131,072).
COPY_KERNEL_RX = re.compile(r"^__amd_rocclr_copyBuffer")
COPY_GRID_CAP, COPY_BYTES_PER_ITEM = 131072, 16


def copy_bytes_bound(grid_x):
    """COPY_BYTES_RULE: the most bytes a copyBuffer launch of grid_x items copies, or None at the cap (>= 2 MiB)."""
    return None if grid_x >= COPY_GRID_CAP else grid_x * COPY_BYTES_PER_ITEM


def copy_sites(kernels, api=None, anchor=None, skip=None, gap_ms=50.0, edges=(), top=20):
    """--copy-sites over load_rocprof's {agent: kernels}: per agent the copyBuffer launches by site, the kernel launched
    before each on the agent (any stream), the HIP call that issued it (load_host_api's by_corr, with --copy-api) and
    its bytes bound (COPY_BYTES_RULE); with an anchor regex, the copies that follow an anchor launch directly (kernels
    matching skip may sit between), per step (anchor launches more than gap_ms apart start a new one) and by the
    anchor's position in its step (0 the first; _bin_of over edges, as --step-bins bins its tokens; "all" without edges).
    Kernel names are _short's. A step here groups the anchor's launches (one a layer), unlike split_steps, which opens a
    step at every anchor launch."""
    out = {}
    anchor_rx = re.compile(anchor) if anchor else None
    skip_rx = re.compile(skip) if skip else None
    for agent, ks in sorted(kernels.items()):
        sites = defaultdict(lambda: [0, 0.0])
        steps, cur, last_anchor, ordinal, after = [], None, None, -1, False
        for i, k in enumerate(ks):
            is_anchor = bool(anchor_rx and anchor_rx.search(k["kernel"]))
            if is_anchor:
                if last_anchor is None or k["start"] - last_anchor > gap_ms * 1e6:
                    cur = dict(copies=0, ms=0.0, by_bin=defaultdict(lambda: [0, 0.0]))
                    steps.append(cur)
                    ordinal = -1
                ordinal += 1
                last_anchor = k["start"]
                after = True
                continue
            if not COPY_KERNEL_RX.search(k["kernel"]):
                if not (skip_rx and skip_rx.search(k["kernel"])):
                    after = False
                continue
            ms = (k["end"] - k["start"]) / 1e6
            prev = _short(ks[i - 1]["kernel"], 60) if i else "(none)"
            call = (api or {}).get(k.get("pid"), {}).get("by_corr", {}).get(k.get("corr"))
            key = (prev, call["fn"] if call else "-", copy_bytes_bound(k["grid_x"]))
            sites[key][0] += 1
            sites[key][1] += ms
            if after and cur is not None:
                cur["copies"] += 1
                cur["ms"] += ms
                label = _bin_of(ordinal, edges) if edges else "all"
                cur["by_bin"][label][0] += 1
                cur["by_bin"][label][1] += ms
        rows = sorted(({"after": p, "hip_call": f, "bytes_at_most": b, "launches": n, "ms": t, "us_mean": t * 1e3 / n}
                       for (p, f, b), (n, t) in sites.items()), key=lambda r: -r["ms"])
        res = {"copies": sum(r["launches"] for r in rows), "ms": sum(r["ms"] for r in rows), "sites": rows[:top],
               "sites_listed": min(top, len(rows)), "sites_total": len(rows)}
        if anchor_rx:
            per = sorted(st["ms"] for st in steps)
            pick = (lambda q: per[min(len(per) - 1, int(q * len(per)))]) if per else (lambda q: None)
            binned = defaultdict(lambda: [0, 0.0])
            for st in steps:
                for label, (n, t) in st["by_bin"].items():
                    binned[label][0] += n
                    binned[label][1] += t
            res["after_anchor"] = {
                "anchor": anchor, "skip": skip, "steps": len(steps),
                "copies": sum(st["copies"] for st in steps), "ms": sum(per),
                "ms_per_step": {"median": pick(0.5) if per else None, "p90": pick(0.9) if per else None,
                                "max": per[-1] if per else None},
                "by_bin": {label: {"copies": n, "ms": t, "us_mean": t * 1e3 / n if n else None}
                           for label, (n, t) in sorted(binned.items())}}
        out[agent] = res
    return out


def copy_sites_markdown(res):
    lines = []
    for agent, r in res.items():
        lines += ["", f"### {agent}: {r['copies']} copyBuffer launches, {r['ms']:.3f} ms "
                  f"({r['sites_listed']} of {r['sites_total']} sites listed)", "",
                  "| after kernel | HIP call | bytes at most (COPY_BYTES_RULE) | launches | ms | us/launch |",
                  "|---|---|---:|---:|---:|---:|"]
        for s in r["sites"]:
            b = ">= 2 MiB" if s["bytes_at_most"] is None else f"{s['bytes_at_most']:,}"
            lines.append(f"| `{s['after']}` | {s['hip_call']} | {b} | {s['launches']} | {s['ms']:.3f} | "
                         f"{s['us_mean']:.1f} |")
        aa = r.get("after_anchor")
        if aa:
            m = aa["ms_per_step"]
            fmt = lambda v: "-" if v is None else f"{v:.2f}"
            lines += ["", f"copies directly after `{aa['anchor']}`" + (f" (skipping `{aa['skip']}`)" if aa["skip"] else "")
                      + f": {aa['steps']} steps, {aa['copies']} copies, {aa['ms']:.1f} ms; per step median "
                      f"{fmt(m['median'])} ms, p90 {fmt(m['p90'])}, max {fmt(m['max'])}", "",
                      "| anchor position in step | copies | ms | us/copy |", "|---|---:|---:|---:|"]
            for label, b in aa["by_bin"].items():
                lines.append(f"| {label} | {b['copies']} | {b['ms']:.1f} | {fmt(b['us_mean'])} |")
    return lines


def copies_in_window(copies, agent, lo, hi):
    """Copies of one GPU agent (source or destination) that start in [lo, hi] ns, per direction: count, bytes, the
    summed and the union time (ms) and, with bytes, the GB/s over the union."""
    sel = [c for c in copies[bisect.bisect_left([x["start"] for x in copies], lo):] if c["start"] <= hi
           and agent in (c["src"], c["dst"])]
    out = {}
    for d in sorted({c["direction"] for c in sel}):
        cs = [c for c in sel if c["direction"] == d]
        nb = [c["bytes"] for c in cs if c["bytes"] is not None]
        union = busy_union_ns(cs) / 1e6
        out[d] = dict(copies=len(cs), bytes=sum(nb) if nb else None, sum_ms=sum(c["end"] - c["start"] for c in cs) / 1e6,
                      union_ms=union, gbps=(sum(nb) / union / 1e6) if nb and union else None)
    return out


def split_windows(kernels, gap_s=1.0):
    """Stretches of kernels separated by more than gap_s s without a kernel start (rocprofv3 collection windows)."""
    out, cur = [], []
    for k in kernels:
        if cur and k["start"] - cur[-1]["start"] > gap_s * 1e9:
            out.append(cur)
            cur = []
        cur.append(k)
    if cur:
        out.append(cur)
    return out


def aligned_window_indices(per_agent, gap_s=1.0):
    """The ranks' windows (split_windows of each agent's kernels: {agent: [window kernels]}) numbered jointly over the
    ranks by time: windows whose spans (first start to last end) lie within gap_s s of each other form one collection
    window; collection windows on at least half of the ranks are numbered from 0 in time order; a stretch on fewer
    ranks (a stray record outside the collection windows, e.g. one late kernel record of one rank between two of
    them) gets no number, and of a rank's several windows in one collection window only its largest keeps the number.
    With every rank's windows in step (the same count, one each per collection window) this is each rank's own
    order. Returns ({agent: [index or None per window]}, [(agent, window, kernels, why) dropped])."""
    items = sorted((w[0]["start"], max(k["end"] for k in w), a, i)
                   for a, ws in per_agent.items() for i, w in enumerate(ws))
    clusters, cur, end = [], [], None
    for s0, e0, a, i in items:
        if cur and s0 > end + gap_s * 1e9:
            clusters.append(cur)
            cur, end = [], None
        cur.append((a, i))
        end = e0 if end is None else max(end, e0)
    if cur:
        clusters.append(cur)
    out = {a: [None] * len(ws) for a, ws in per_agent.items()}
    dropped, n, k = [], len(per_agent), 0
    for c in clusters:
        if 2 * len({a for a, _ in c}) < n:
            dropped += [(a, i, len(per_agent[a][i]), "on %d of %d ranks" % (len({x for x, _ in c}), n)) for a, i in c]
            continue
        best = {}
        for a, i in c:
            if a not in best or len(per_agent[a][i]) > len(per_agent[a][best[a]]):
                best[a] = i
        for a, i in c:
            if best[a] == i:
                out[a][i] = k
            else:
                dropped.append((a, i, len(per_agent[a][i]), "a smaller second window of the rank in window %d" % k))
        k += 1
    return out, dropped


def split_steps(kernels, anchor, merge_us=0.0):
    """Steps of one window: each opens at a kernel matching the anchor regex and runs to the next one (kernels before
    the first anchor and the last, unclosed step are dropped); an anchor less than merge_us after the last accepted one
    opens no step (one step's preparation matching the regex twice). Returns [(kernels, wall_ns)]."""
    rx = re.compile(anchor)
    idx = []
    for i, k in enumerate(kernels):
        if rx.search(k["kernel"]) and (not idx or k["start"] - kernels[idx[-1]]["start"] >= merge_us * 1e3):
            idx.append(i)
    return [(kernels[a:b], kernels[b]["start"] - kernels[a]["start"]) for a, b in zip(idx, idx[1:])]


def step_rows(kernels):
    """A step's kernels as kernel_components rows (offset from the step's first start, idle gap before each)."""
    t0, last_end, rows = kernels[0]["start"], kernels[0]["start"], []
    for k in kernels:
        rows.append(dict(kernel=k["kernel"], queue=k.get("queue"), dur_us=(k["end"] - k["start"]) / 1e3,
                         offset_us=(k["start"] - t0) / 1e3, gap_us=max(0.0, (k["start"] - last_end) / 1e3),
                         grid_wg=k["grid_wg"], wg_size=k["wg_size"], vgpr=k["vgpr"], accum_vgpr=k["accum_vgpr"],
                         lds_static_bytes=k["lds_static_bytes"], scratch_bytes=k["scratch_bytes"]))
        last_end = max(last_end, k["end"])
    return rows


def union_intervals(iv):
    """The union of [start, end] intervals as sorted disjoint [(start, end)] (empty intervals dropped)."""
    out = []
    for s, e in sorted(iv):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def busy_union_ns(kernels, lo=None, hi=None):
    """GPU busy time (ns) of kernels: the union of their [start, end], clipped to [lo, hi] when given."""
    return sum(e - s for s, e in union_intervals(
        (max(k["start"], lo) if lo is not None else k["start"], min(k["end"], hi) if hi is not None else k["end"])
        for k in kernels))


def busy_shares_ns(kernels, lo=None, hi=None):
    """Each kernel's fair share of the GPU-busy time (ns; BUSY_SHARE_RULE): over every stretch of time where k kernels
    run (clipped to [lo, hi] when given), each of them gets the stretch / k; the shares add up to busy_union_ns."""
    ev = []
    for i, k in enumerate(kernels):
        s = max(k["start"], lo) if lo is not None else k["start"]
        e = min(k["end"], hi) if hi is not None else k["end"]
        if e > s:
            ev.append((s, 1, i))
            ev.append((e, -1, i))
    ev.sort()
    out = [0.0] * len(kernels)
    active, last = set(), None
    for t, d, i in ev:
        if active and t > last:
            share = (t - last) / len(active)
            for j in active:
                out[j] += share
        last = t
        if d > 0:
            active.add(i)
        else:
            active.discard(i)
    return out


BUSY_SHARE_RULE = (
    "busy share (--step-records' parts_share): a step's GPU-busy time split among its kernels by fair share, each "
    "stretch where k kernels run giving each 1/k of it, summed per part; a collective's share is split into its part and "
    "PEER_WAIT in the proportion split_collective_wait splits its duration; so parts_share + idle = wall, a decomposition "
    "of the step's length in which concurrent kernels (an auxiliary stream's shared expert beside the MoE) count once")


def step_type(rows, types, default, shape=None):
    """The first of the parts file's step_types whose "kernel" regex one of the step's kernels matches (or, with
    "shape_min" {name: value}, whose step shape reaches the value: a step's raw derived shape, e.g. its query tokens
    beyond its decode rows) and whose optional "absent" regex none of them matches, else default."""
    for rule in types:
        t, rx, absent = rule[:3]
        smin = rule[3] if len(rule) > 3 else None
        hit = any(rx.search(r["kernel"]) for r in rows) or bool(
            smin and shape and any((shape.get(n) or 0.0) >= v for n, v in smin.items()))
        if hit and not (absent and any(absent.search(r["kernel"]) for r in rows)):
            return t
    return default


def _file_key(path):
    """A parsed file's cache key: its path, size and modification time (a rewritten file is parsed again)."""
    st = os.stat(path)
    return (os.path.abspath(path), st.st_size, st.st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _aiperf_records(key):
    """The records of an AIPerf profile_export.jsonl (key: _file_key), parsed once for every window of a --trace:
    [(request start s, end s, first-token s, output tokens, phase)]."""
    out = []
    with open(key[0]) as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            md, m = d.get("metadata", {}), d.get("metrics", {})
            st, en = md.get("request_start_ns"), md.get("request_end_ns")
            if st is None or en is None:
                continue
            st, en = st / 1e9, en / 1e9
            ttft = (m.get("time_to_first_token") or {}).get("value")
            osl = (m.get("output_sequence_length") or {}).get("value") or 0
            out.append((st, en, st + ttft / 1e3 if ttft is not None else st, osl, md.get("benchmark_phase", "?")))
    return out


def aiperf_window_tokens(path, lo_s, hi_s):
    """AgentX output tokens inside [lo_s, hi_s] (epoch s): each record's output tokens (minus the first) spread
    evenly over its first-token-to-end span, the first token at its first-token time; also the records active and
    the phases seen. Records are AIPerf profile_export.jsonl lines (read once per file: _aiperf_records)."""
    out = 0.0
    active = 0
    phases = defaultdict(float)
    for st, en, ft, osl, phase in _aiperf_records(_file_key(path)):
        if en < lo_s or st > hi_s:
            continue
        active += 1
        tok = 0.0
        if lo_s <= ft <= hi_s and osl:
            tok += 1
        if osl > 1 and en > ft:
            ov = max(0.0, min(en, hi_s) - max(ft, lo_s))
            tok += (osl - 1) * ov / (en - ft)
        out += tok
        phases[phase] += tok
    return dict(output_tokens=out, requests_active=active, output_tokens_by_phase=dict(phases))


ROUND_FIELDS = ("kind", "ts", "dp_rank", "new_token", "cached_token", "running", "new_seq", "avg_accept_len", "gen_tput")


@functools.lru_cache(maxsize=1)
def _batch_log():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import batch_log
    return batch_log


@functools.lru_cache(maxsize=4)
def _round_lines(key):
    """A TokenSpeed server log's Prefill / Mix / Decode lines with a time stamp (key: _file_key; batch_log.py's
    parser, the fields rounds_in_window reads), parsed once for every window of a --trace: (stamps, lines) sorted by
    stamp, the log's order kept among equal stamps."""
    bl = _batch_log()
    out = []
    with open(key[0], errors="replace") as f:
        for line in f:
            e = bl.parse_line(line)
            if not e or e["kind"] not in ("Prefill", "Mix", "Decode") or e.get("ts") is None:
                continue
            out.append({k: e[k] for k in ROUND_FIELDS if k in e})
    out.sort(key=lambda e: e["ts"])
    # a Decode line's gen throughput is the tokens its rank's decode rounds committed since the rank's previous Decode
    # line over the time between them (TokenSpeed ts-control batch_log.rs log_decode): gen_tokens = throughput x gap
    prev = {}
    for e in out:
        if e["kind"] != "Decode":
            continue
        q = e.get("dp_rank", 0)
        if q in prev and e.get("gen_tput") is not None:
            e["gen_tokens"] = e["gen_tput"] * (e["ts"] - prev[q])
        prev[q] = e["ts"]
    return [e["ts"] for e in out], out


def rounds_in_window(log, lo_s, hi_s, verify_tokens_per_row=6):
    """TokenSpeed rounds logged in [lo_s, hi_s] (epoch s) per DP rank, from batch_log.py's parser: lines per kind,
    extend tokens (#new-token of Prefill and Mix lines), cached tokens, the median #running-req of the Decode lines
    and of the Mix lines, the mean avg_accept_len of the Decode lines that report one (a line after only Mix rounds
    reports 0.00: no decode round committed since the rank's previous line), and the tokens the Decode lines report
    committed (decode_generated_tokens: gen throughput x the gap to the rank's previous Decode line; decode-only rounds
    only, a Mix round's decode rows are not counted by the server's batch log). The log is read once per file
    (_round_lines)."""
    ranks = defaultdict(lambda: dict(Prefill=0, Mix=0, Decode=0, new_token=0, cached_token=0, mix_running=[],
                                     decode_running=[], accept=[], prefill_new_token=0, mix_new_token=0,
                                     mix_decode_tokens=0.0, mix_lines=[], gen_tokens=0.0))
    stamps, lines = _round_lines(_file_key(log))
    for e in lines[bisect.bisect_left(stamps, lo_s):bisect.bisect_right(stamps, hi_s)]:
        r = ranks[e.get("dp_rank", 0)]
        r[e["kind"]] += 1
        if e["kind"] in ("Prefill", "Mix"):
            r["new_token"] += e.get("new_token") or 0
            r["cached_token"] += e.get("cached_token") or 0
            r["prefill_new_token" if e["kind"] == "Prefill" else "mix_new_token"] += e.get("new_token") or 0
            if e["kind"] == "Mix":
                r["mix_lines"].append(e)
            if e["kind"] == "Mix" and e.get("running") is not None:
                r["mix_running"].append(e["running"])
        else:
            if e.get("running") is not None:
                r["decode_running"].append(e["running"])
            if e.get("avg_accept_len"):
                r["accept"].append(e["avg_accept_len"])
            r["gen_tokens"] += e.get("gen_tokens") or 0.0
    out = {}
    for q, r in sorted(ranks.items()):
        med = lambda v: statistics.median(v) if v else None
        # a Mix line's #new-token holds its decode rows' verify tokens too (1 + drafts each); its #running-req counts
        # the round's requests, extend rows (#new-seq) included
        for e in r["mix_lines"]:
            dec = (e.get("running") if e.get("running") is not None else (med(r["decode_running"]) or 0)) - (e.get("new_seq") or 0)
            r["mix_decode_tokens"] += max(0, dec) * verify_tokens_per_row
        out[str(q)] = dict(prefill_lines=r["Prefill"], mix_lines=r["Mix"], decode_lines=r["Decode"],
                           prefill_tokens_est=r["prefill_new_token"] + max(0.0, r["mix_new_token"] - r["mix_decode_tokens"]),
                           extend_tokens=r["new_token"], cached_tokens=r["cached_token"],
                           mix_running_median=med(r["mix_running"]), decode_running_median=med(r["decode_running"]),
                           decode_accept_mean=(sum(r["accept"]) / len(r["accept"])) if r["accept"] else None,
                           decode_generated_tokens=r["gen_tokens"])
    return out


@functools.lru_cache(maxsize=4)
def _vllm_events(key, year, offset_s):
    """A vLLM server log's stats and SpecDecoding lines (key: _file_key; engine_logs.py parse_vllm_lines), parsed once
    for every window of a --trace."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import engine_logs as el
    with open(key[0], errors="replace") as f:
        return el.parse_vllm_lines(f, year, offset_s)


def vllm_stats_in_window(log, lo_s, hi_s, offset_s=None, year=None):
    """vLLM's periodic stats lines (engine_logs.py parse_vllm_lines / vllm_log_summary; the Rust frontend's lines sum
    both engines) whose stamp lies in (lo_s, hi_s + 1] (a line covers the interval before its whole-second stamp):
    computed prompt and generation tokens (mean throughput x the window span), running / waiting / KV use and the
    prefix-cache hit rate."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import datetime as _dt
    import engine_logs as el
    year = year or _dt.datetime.fromtimestamp(lo_s, _dt.timezone.utc).year
    summ = el.vllm_log_summary(_vllm_events(_file_key(log), year, offset_s), (lo_s, hi_s + 1.0))
    span = hi_s - lo_s
    out = {}
    for key, o in summ.items():
        o = dict(o)
        o["prompt_tokens_computed"] = o["prompt_tput_mean"] * span if o.get("prompt_tput_mean") is not None else None
        o["generation_tokens"] = o["gen_tput_mean"] * span if o.get("gen_tput_mean") is not None else None
        out[key] = o
    return out


def _step_shape(ks, shapes):
    """A step's shape values: for each step_shape {name: (regex, field, div)} the first matching kernel's field / div."""
    out = {}
    for name, (rx, field, div) in shapes.items():
        k0 = next((k for k in ks if rx.search(k["kernel"])), None)
        if k0 is not None:
            out[name] = k0[field] / div
    return out


def _derived_shapes(vals, derived, own_type=None):
    """step_shape_derived {name: {"a": shape, "minus": shape, "times": n[, "own_types": [types]]}}: a - n x minus (at
    least 0) when a exists, e.g. a step's computed prefill tokens = its query tokens - (1 + drafts) x its decode
    requests; with "own_types" 0 for a step whose own type is not listed (a decode-only step's query tokens are its
    CUDA-graph padding, not prefill); own_type None: the raw value (what step_type's shape_min reads)."""
    for name, d in derived.items():
        if d["a"] in vals:
            v = max(0.0, vals[d["a"]] - float(d.get("times", 1)) * vals.get(d.get("minus", ""), 0.0))
            vals[name] = v if own_type is None or not d.get("own_types") or own_type in d["own_types"] else 0.0
    return vals


def joint_step_types(steps_by_agent, default, tol_us=5000.0, peer_type=None):
    """Data-parallel ranks that run every step together (MoE collectives across the ranks): a rank's step whose own
    type is the default (e.g. decode-only) takes a peer rank's non-default type (peer_type when given, e.g.
    prefill-carrying for a peer's prefill-only step) when the peer's step opens within tol_us of it, since the rank
    waits for the peer's prefill in the shared collectives and runs the MoE for the peer's tokens. steps_by_agent:
    {agent: [dict(start, type)]} of one window; sets each step's "joint_type"."""
    opens = {a: sorted((s["start"], s["type"]) for s in ss if s["type"] != default) for a, ss in steps_by_agent.items()}
    for a, ss in steps_by_agent.items():
        for s in ss:
            s["joint_type"] = s["type"]
            if s["type"] != default:
                continue
            for b, lst in opens.items():
                if b == a or not lst:
                    continue
                j = bisect.bisect_left(lst, (s["start"] - tol_us * 1e3, ""))
                if j < len(lst) and lst[j][0] <= s["start"] + tol_us * 1e3:
                    s["joint_type"] = peer_type or lst[j][1]
                    break
    return steps_by_agent


def typed_steps(agents, spec, anchor=None, window_gap_s=1.0, min_steps=3, mode="--trace", windows=None,
                dropped_out=None):
    """Pass 1 of a --trace reduction: every rank's windows (split_windows; only window indices in `windows` when given)
    and steps (split_steps, windows with fewer than min_steps dropped), each step's kernels parted (classify_by_parts,
    assign_parts) and typed by the rank's own kernels and shape ("type"), then per window jointly over the ranks with
    the parts file's "step_type_scope": "dp" (joint_step_types), else its own type ("joint_type"). Returns
    ([(agent, window_index, window kernels, steps, [dict(ks, wall, rows, start, type, shape, joint_type)])], the
    anchor, the step-type rules). A list `dropped_out` receives each rank window left without a joint window index
    (aligned_window_indices) as {agent, window, kernels, why}, beside the stderr line each one gets."""
    rules, pdefault, _ = load_parts(spec)
    anchor = anchor or spec.get("anchor")
    if not anchor:
        raise SystemExit(f"{mode} needs --anchor or a parts file 'anchor'")
    types = [(t["type"], re.compile(t["kernel"]), re.compile(t["absent"]) if t.get("absent") else None,
              t.get("shape_min")) for t in spec.get("step_types", ())]
    # step_shape: {name: {"kernel": regex, "from": "grid_x" | "grid_wg", "div": n}}: a step's shape (e.g. its tokens
    # and requests) read off the launch geometry of the first matching kernel of the step
    shapes = {n: (re.compile(v["kernel"]), v.get("from", "grid_x"), float(v.get("div", 1)))
              for n, v in spec.get("step_shape", {}).items()}
    derived = spec.get("step_shape_derived", {})
    tdefault = spec.get("step_type_default", "decode-only")
    per = []
    wins = {agent: split_windows(kernels, window_gap_s) for agent, kernels in sorted(agents.items())}
    num, dropped = aligned_window_indices(wins, window_gap_s)
    for a, i, nk, why in dropped:
        print(f"{mode}: {a}'s window {i} ({nk} kernels) has no joint window index: {why}", file=sys.stderr)
        if dropped_out is not None:
            dropped_out.append(dict(agent=a, window=i, kernels=nk, why=why))
    for agent in sorted(wins):
        for wi, win in zip(num[agent], wins[agent]):
            if wi is None or (windows is not None and wi not in windows):
                continue
            steps = split_steps(win, anchor, float(spec.get("anchor_merge_us", 0.0)))
            if len(steps) < min_steps:
                continue
            ss = []
            for ks, wall in steps:
                rows = assign_parts(classify_by_parts(step_rows(ks), spec), rules, pdefault)
                vals = _step_shape(ks, shapes)
                own = step_type(rows, types, tdefault, _derived_shapes(dict(vals), derived))
                ss.append(dict(ks=ks, wall=wall, rows=rows, start=ks[0]["start"], type=own,
                               shape=_derived_shapes(vals, derived, own)))
            per.append((agent, wi, win, steps, ss))
    by_win = defaultdict(dict)
    for agent, wi, win, steps, ss in per:
        by_win[wi][agent] = ss
    for wi, d in by_win.items():
        if spec.get("step_type_scope", "rank") == "dp":
            joint_step_types(d, tdefault, float(spec.get("dp_step_tol_us", 5000.0)), spec.get("dp_peer_type"))
        else:
            for ss in d.values():
                for st in ss:
                    st["joint_type"] = st["type"]
    return per, anchor, types


def trace_windows(paths, spec, anchor=None, window_gap_s=1.0, min_steps=3, clock_offset=None, aiperf=None,
                  rounds_log=None, top=12, vllm_log=None, log_offset_s=None, peer_tol_us=1000.0, copies=None,
                  step_records=None, record_pids=False):
    """The --trace analysis (see the module doc): {"windows": [...]} with one entry per window and rank. With the parts
    file's "step_type_scope": "dp" a step is typed jointly over the ranks (joint_step_types; "dp_step_tol_us",
    "dp_peer_type"), each type's "own_type_steps" counting its steps by the rank's own type.
    step_records (a set of joint step types; --step-records): also {"step_records": [...]}, one record per rank-step of
    those types with its own parts (STEP_RECORDS_RULE), the peer wait split as the aggregates split it."""
    _, _, order = load_parts(spec)
    dropped = []
    per, anchor, types = typed_steps(load_rocprof(paths), spec, anchor, window_gap_s, min_steps, "--trace",
                                     dropped_out=dropped)
    coll_rx = re.compile(spec["collective_kernel"]) if spec.get("collective_kernel") else None
    own_end_rx = re.compile(spec["collective_per_rank_end"]) if spec.get("collective_per_rank_end") else None
    tdefault = spec.get("step_type_default", "decode-only")
    joint = spec.get("step_type_scope", "rank") == "dp"
    # pass 2: per window and rank, per (joint) step type
    result = []
    records = []
    for agent, wi, win, steps, ss in per:
        lo, hi = win[0]["start"], max(k["end"] for k in win)
        s0, s1 = steps[0][0][0]["start"], steps[-1][0][0]["start"] + steps[-1][1]
        entry = dict(agent=agent, window_index=wi, trace_start_ns=lo, trace_end_ns=hi, span_s=(hi - lo) / 1e9,
                     steps_start_ns=s0, steps_end_ns=s1, steps_span_s=(s1 - s0) / 1e9, kernels=len(win),
                     step_type_scope="dp" if joint else "rank", by_type={}, symbols={})
        if clock_offset is not None:
            entry["steps_start_utc_epoch"], entry["steps_end_utc_epoch"] = s0 / 1e9 + clock_offset, s1 / 1e9 + clock_offset
        agg = {}
        colls = []
        sym = defaultdict(lambda: [0, 0.0])
        for si, s in enumerate(ss):
            ks, wall, rows, t = s["ks"], s["wall"], s["rows"], s["joint_type"]
            a = agg.setdefault(t, dict(steps=0, wall_ms=0.0, busy_ms=0.0, kernel_ms=0.0, kernels=0, step_ms=[],
                                       parts=defaultdict(float), part_kernels=defaultdict(int), shape=defaultdict(list),
                                       own_type_steps=defaultdict(int)))
            a["own_type_steps"][s["type"]] += 1
            for name, v in s["shape"].items():
                a["shape"][name].append(v)
            busy = busy_union_ns(ks, ks[0]["start"], ks[0]["start"] + wall) / 1e6
            a["steps"] += 1
            a["wall_ms"] += wall / 1e6
            a["busy_ms"] += busy
            a["step_ms"].append(wall / 1e6)
            a["kernels"] += len(rows)
            rec = None
            if step_records is not None and t in step_records:
                rec = dict(agent=agent, window_index=wi, step=si, start_ns=ks[0]["start"], wall_ms=wall / 1e6,
                           busy_ms=busy, kernel_ms=0.0, type=s["type"], joint_type=t, shape=dict(s["shape"]),
                           parts=defaultdict(float), parts_share=defaultdict(float), symbols={})
                if record_pids:
                    pids = {k["pid"] for k in ks}
                    if len(pids) != 1:
                        raise ValueError(f"{agent} window {wi} step {si}: ambiguous process IDs {pids}")
                    rec["pid"] = int(pids.pop())
                shares = busy_shares_ns(ks, ks[0]["start"], ks[0]["start"] + wall)
                if clock_offset is not None:
                    rec["start_utc_epoch"] = ks[0]["start"] / 1e9 + clock_offset
                records.append(rec)
            for ki, (r, k) in enumerate(zip(rows, ks)):
                if coll_rx is not None and r["component"] != "unresolved" and coll_rx.search(r["kernel"]):
                    colls.append(dict(start=k["start"], end=k["end"], part=r["part"], type=t, kernel=r["kernel"],
                                      fused=spec.get("fused_ep8") and _is_fused(r["kernel"]),
                                      rec=rec, share=shares[ki] if rec is not None else None))
                a["parts"][r["part"]] += r["dur_us"] / 1e3
                a["part_kernels"][r["part"]] += 1
                a["kernel_ms"] += r["dur_us"] / 1e3
                if rec is not None:
                    rec["parts"][r["part"]] += r["dur_us"] / 1e3
                    rec["kernel_ms"] += r["dur_us"] / 1e3
                    rec["parts_share"][r["part"]] += shares[ki] / 1e6
                    sk = rec["symbols"].setdefault(r["part"] + "\t" + r["kernel"], [0, 0.0, 0.0])
                    sk[0] += 1
                    sk[1] += r["dur_us"] / 1e3
                    sk[2] += shares[ki] / 1e6
                e = sym[(t, r["part"], r["kernel"])]
                e[0] += 1
                e[1] += r["dur_us"] / 1e3
        for t, a in agg.items():
            sh = a.pop("shape")
            a["shape"] = {n: dict(steps=len(v), sum=sum(v), median=statistics.median(v)) for n, v in sh.items() if v}
            sm = sorted(a.pop("step_ms"))
            a["step_ms_median"] = sm[len(sm) // 2]
            a["step_ms_p10"], a["step_ms_p90"] = sm[int(0.1 * (len(sm) - 1))], sm[int(0.9 * (len(sm) - 1))]
            a["idle_ms"] = a["wall_ms"] - a["busy_ms"]
            a["overlap_ms"] = a["kernel_ms"] - a["busy_ms"]
            a["parts"] = {p: a["parts"].get(p, 0.0) for p in order + sorted(set(a["parts"]) - set(order))
                          if p != "idle gaps" and a["parts"].get(p)}
            a["part_kernels"] = dict(a["part_kernels"])
            a["own_type_steps"] = dict(a["own_type_steps"])
            entry["by_type"][t] = a
        tops = defaultdict(list)
        for (t, p, k), (n, ms) in sym.items():
            tops[t].append(dict(part=p, kernel=k, dispatches=n, total_ms=ms, us_per_dispatch=1e3 * ms / n))
        entry["symbols"] = {t: sorted(v, key=lambda x: -x["total_ms"])[:max(top, 1) * 4] for t, v in tops.items()}
        # what the cut left out, by part (kernels, ms): --rebook names what it could not see (REBOOK_RULE)
        cut = {}
        for t, v in tops.items():
            for x in sorted(v, key=lambda x: -x["total_ms"])[max(top, 1) * 4:]:
                c = cut.setdefault(t, {}).setdefault(x["part"], [0, 0.0])
                c[0] += 1
                c[1] += x["total_ms"]
        if cut:
            entry["symbols_cut"] = cut
        if clock_offset is not None and aiperf:
            entry["aiperf"] = aiperf_window_tokens(aiperf, entry["steps_start_utc_epoch"], entry["steps_end_utc_epoch"])
        if clock_offset is not None and rounds_log:
            entry["rounds"] = rounds_in_window(rounds_log, entry["steps_start_utc_epoch"], entry["steps_end_utc_epoch"])
        if clock_offset is not None and vllm_log:
            entry["vllm_stats"] = vllm_stats_in_window(vllm_log, entry["steps_start_utc_epoch"],
                                                       entry["steps_end_utc_epoch"], log_offset_s)
        if copies:
            entry["copies"] = copies_in_window(copies, agent, lo, hi)
        entry["_colls"] = colls
        result.append(entry)
    split_collective_wait(result, peer_tol_us, own_end_rx)
    if spec.get("fused_ep8"):
        order = order + sorted({p for w in result for a in w["by_type"].values() for p in a["parts"]} - set(order))
    out = dict(windows=result, parts_rows=order, anchor=anchor, step_types=[t[0] for t in types] + [tdefault])
    # Kept with the reduction: a kernel longer than --window-gap splits a continuous capture, and the smaller part of
    # a rank's window is then left out of every window (r13-trace of run 20261230T144710Z-f9355b889c: 71197 kernels
    # of one rank, recovered with --window-gap 20). Empty when every rank window has its index.
    out["dropped_windows"] = dropped
    if step_records is not None:
        for rec in records:
            rec["idle_ms"] = rec["wall_ms"] - rec["busy_ms"]
            rec["overlap_ms"] = rec["kernel_ms"] - rec["busy_ms"]
            rec["parts"] = {p: v for p, v in rec["parts"].items() if p != "idle gaps"}
            rec["parts_share"] = {p: v for p, v in rec["parts_share"].items() if p != "idle gaps"}
        out["step_records"] = records
    return out


PEER_WAIT = "peer wait (in collectives)"
# The parts file's "collective_per_rank_end" (split_collective_wait, collective_skew): the min-duration split (a rank's
# duration minus the shortest rank's) assumes a collective ends together on every rank. A launch that runs the rank's
# own compute after the exchange and then ends, without waiting for the peers again, ends per rank: Gluon Petit's fused
# MegaMoEStage12 (TOKENSPEED_PETIT_FUSED_STAGE2) ends after the rank's own stage two, so the min-duration split would book
# the busiest expert rank's extra stage-two compute as its peer wait. Such a launch's peer wait is its arrival wait (the
# last start of the paired launches minus its own start, at most its duration) and the rest, its after-arrival excess
# included, stays in the launch's own part. Where the ends are together the two rules give the same wait.
PER_RANK_END_RULE = ("collective_per_rank_end: a collective symbol that ends per rank books arrival wait as peer wait "
                     "and its after-arrival excess to its own part")
# kernel time minus GPU busy time (kernels on concurrent streams), as a negative row: parts + idle + this row = wall
OVERLAP_ROW = "concurrent kernels' overlap (minus)"


def split_collective_wait(entries, tol_us=1000.0, per_rank_end=None):
    """Splits the collective launches (the parts file's "collective_kernel" symbols) of windows traced on several ranks into the
    transfer and the wait for the slowest peer: a collective ends together on every rank, so each rank's launch is
    paired with the other ranks' launch of the same part whose end lies within tol_us of its own; the shortest
    duration of the pair is the transfer and the rest of each rank's duration moves to the part PEER_WAIT (per step
    type). A launch without a partner keeps its whole duration. Removes the entries' "_colls" lists.
    per_rank_end (a compiled regex, the parts file's "collective_per_rank_end"; PER_RANK_END_RULE): a launch whose
    symbol matches it ends per rank (it runs the rank's own compute after the exchange, e.g. Gluon Petit's fused
    MegaMoEStage12), so its peer wait is its arrival wait, the latest start of the paired launches (those of its own
    symbol) minus its own start (at most its duration), and the rest of its duration (the after-arrival excess
    included) stays in its own part.
    For a collective that does end together the two rules agree: duration - shortest duration = last start - own
    start."""
    by_win = defaultdict(list)
    for e in entries:
        by_win[e["window_index"]].append(e)
    for es in by_win.values():
        if len(es) < 2:
            for e in es:
                e.pop("_colls", None)
            continue
        ends = {id(e): sorted((c["end"], i) for i, c in enumerate(e["_colls"])) for e in es}
        for e in es:
            waits = defaultdict(float)
            for c in e["_colls"]:
                durs = [c["end"] - c["start"]]
                last_start = c["start"]
                # a per-rank-ending launch pairs only with the peers' launches of its own symbol: its ends are spread, so
                # the nearest end of its part may be another collective's (the DSpark draft books MegaMoEStage12 and
                # MegaMoECombine to one part, and a late rank's Stage12 ends nearer an early rank's Combine)
                own = per_rank_end is not None and bool(per_rank_end.search(c.get("kernel", "")))
                for f in es:
                    if f is e:
                        continue
                    lst = ends[id(f)]
                    j = bisect.bisect_left(lst, (c["end"] - tol_us * 1e3, -1))
                    best = None
                    while j < len(lst) and lst[j][0] <= c["end"] + tol_us * 1e3:
                        g = f["_colls"][lst[j][1]]
                        same_symbol = own or c.get("fused") or g.get("fused")
                        if g["part"] == c["part"] and (not same_symbol or g["kernel"] == c["kernel"]) and \
                                (best is None or abs(g["end"] - c["end"]) < abs(best["end"] - c["end"])):
                            best = g
                        j += 1
                    if best is not None:
                        durs.append(best["end"] - best["start"])
                        last_start = max(last_start, best["start"])
                if len(durs) > 1:
                    w = (min(last_start - c["start"], durs[0]) if own else durs[0] - min(durs)) / 1e6
                    waits[(c["type"], c["part"])] += w
                    rec = c.get("rec")
                    if rec is not None:  # --step-records: the same split in the rank-step's own record
                        rec["parts"][c["part"]] -= w
                        rec["parts"][PEER_WAIT] += w
                        dur = (c["end"] - c["start"]) / 1e6
                        ws = c["share"] / 1e6 * w / dur if dur > 0 else 0.0   # BUSY_SHARE_RULE
                        rec["parts_share"][c["part"]] -= ws
                        rec["parts_share"][PEER_WAIT] += ws
            for (t, part), w in waits.items():
                a = e["by_type"].get(t)
                if a is None:
                    continue
                a["parts"][part] = a["parts"].get(part, 0.0) - w
                a["parts"][PEER_WAIT] = a["parts"].get(PEER_WAIT, 0.0) + w
        for e in es:
            e.pop("_colls", None)


# Petit's first collective of a layer: MegaMoEStage1, or the fused launch that holds it (MegaMoEStage12,
# MegaMoEStage12Combine; with the latter there is no MegaMoECombine launch)
SKEW_DEFAULT = ("MegaMoEStage1=^MegaMoEStage1(?:2|2Combine)?\\b", "MegaMoECombine=^MegaMoECombine")
SKEW_FIRST = "first of the step (after the step boundary)"


def _skew_layer_group(layer, occ, positional):
    """The table row of a collective launch: its step's first launch (whose pre-segment crosses the step boundary:
    head, sampling, draft, host prep) apart, else the target layer's type (positional classifier) or 'other'."""
    if occ == 0:
        return SKEW_FIRST
    if not positional:
        return "other"
    return layer_type(layer) if layer is not None and layer >= 0 else "outside the target layers (DSpark draft)"


def _skew_log_lines(log, chunk=None):
    """TokenSpeed's Prefill/Mix/Decode lines per DP rank (batch_log.py's parser), sorted by time: {rank: [event]}."""
    bl = _batch_log()
    out = defaultdict(list)
    with open(log, errors="replace") as f:
        for line in f:
            e = bl.parse_line(line)
            if e and e["kind"] in ("Prefill", "Mix", "Decode") and e.get("ts") is not None:
                out[int(e.get("dp_rank", 0))].append(e)
    for v in out.values():
        v.sort(key=lambda e: e["ts"])
        # the extend chunk's start position in its request (a line carries no request id): a line with cached tokens
        # opens a request at them, a line that did not fill the chunk ends it; Decode lines leave it
        cur = 0
        for e in v:
            if e["kind"] == "Decode":
                continue
            if (e.get("cached_token") or 0) > 0:
                cur = e["cached_token"]
            e["prefill_pos"] = cur
            w = _skew_line_work(e)
            cur += w["prompt"]
            if chunk and (e.get("new_token") or 0) < chunk:
                cur = 0
    return dict(out)


def _skew_line_work(e, verify_rows=6):
    """A batch line's work on its rank: decode requests and prompt tokens computed (#new-token minus the decode
    rows' verify tokens on a Mix line); a Decode line also its avg_seq_len (seq, for --skew-rows' context)."""
    if e is None:
        return None
    if e["kind"] == "Decode":
        return dict(kind="Decode", decode=e.get("running") or 0, prompt=0, seq=e.get("avg_seq_len"))
    dec = max(0, (e.get("running") or 0) - (e.get("new_seq") or 0)) if e["kind"] == "Mix" else 0
    return dict(kind=e["kind"], decode=dec, prompt=max(0, (e.get("new_token") or 0) - verify_rows * dec),
                prefill_pos=e.get("prefill_pos"), cached=e.get("cached_token") or 0)


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None, None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if not sxx or not syy:
        return None, None
    return sxy / (sxx * syy) ** 0.5, sxy / sxx


def _dp_padding_summary(rows):
    """rows: per decode-only step (padded batch or None above the ladder, [each rank's decode requests], mean arrival
    wait us per instance[, mean duration us, mean time after the last arrival us]). The steps, mean live requests a
    rank, mean DP maximum, mean padded batch, filler requests a rank (padded - live) and their share of the padded
    rows, the padded batches' histogram with the mean arrival wait at each, the Pearson r of a step's filler (summed
    over the ranks) against its arrival wait, and the least squares wait = a + b x filler + c x live (both summed over
    the ranks; us per instance, us per request); the same fits of the duration and of the time after the last arrival
    (the collective's own work once every rank is in) when the rows carry them."""
    rows = [tuple(r) + (None,) * (5 - len(r)) for r in rows]
    ok = [(p, live, aw) for p, live, aw, _, _ in rows if p is not None]
    extra = [(p, live, d, tl) for p, live, _, d, tl in rows if p is not None and d is not None]
    out = dict(steps=len(rows), above_ladder=len(rows) - len(ok))
    if not ok:
        return out
    n = len(ok[0][1])
    filler = [sum(p - x for x in live) for p, live, _ in ok]
    tot = [sum(live) for _, live, _ in ok]
    aws = [aw for _, _, aw in ok]
    hist = defaultdict(list)
    for (p, _, aw) in ok:
        hist[p].append(aw)
    r, slope = _pearson(filler, aws)
    fit = RANGE_COMPARE.fit_plane([(f, l, aw) for f, l, aw in zip(filler, tot, aws)])
    out.update(ranks=n, live_per_rank=sum(tot) / len(ok) / n, dp_max=sum(max(live) for _, live, _ in ok) / len(ok),
               padded=sum(p for p, _, _ in ok) / len(ok), filler_per_rank=sum(filler) / len(ok) / n,
               filler_share=sum(filler) / sum(n * p for p, _, _ in ok), arrival_wait_us=sum(aws) / len(aws),
               padded_hist={str(p): dict(steps=len(v), arrival_wait_us=sum(v) / len(v)) for p, v in sorted(hist.items())},
               pearson_filler_wait=r, us_wait_per_filler_request=slope,
               fit=None if fit is None else dict(a_us=fit[0], us_per_filler_request=fit[1], us_per_live_request=fit[2]))
    # the steps in four equal groups by their filler: each group's filler and live requests a rank and its means
    full = sorted([(sum(p - x for x in live), sum(live), aw, d, tl) for p, live, aw, d, tl in rows if p is not None],
                  key=lambda r: r[0])
    q = []
    for i in range(4):
        part = full[i * len(full) // 4:(i + 1) * len(full) // 4]
        if not part:
            continue
        m = lambda j: (sum(r[j] for r in part) / len(part)) if all(r[j] is not None for r in part) else None
        q.append(dict(steps=len(part), filler_per_rank=m(0) / n, live_per_rank=m(1) / n, arrival_wait_us=m(2),
                      duration_us=m(3), after_last_arrival_us=m(4)))
    out["filler_quartiles"] = q
    for key, k in (("duration", 2), ("after_last_arrival", 3)):
        if not extra:
            break
        pts = [(sum(p - x for x in live), sum(live), e[k]) for e in extra for p, live in [(e[0], e[1])]]
        ft = RANGE_COMPARE.fit_plane(pts)
        out[key + "_us"] = sum(y for _, _, y in pts) / len(pts)
        out[key + "_fit"] = None if ft is None else dict(a_us=ft[0], us_per_filler_request=ft[1], us_per_live_request=ft[2])
    return out


def dp_padding_attribution(res, outside="outside the target layers"):
    """Per collective of the decode-only steps: the filler's share of each instance's arrival wait, duration and time
    after the last arrival by dp_padding's fits (b us per filler request x the steps' mean filler summed over the
    ranks), times the layer group's instances a step (collective_skew's groups), summed over the target layers' groups
    and apart over the groups outside them (a draft): ms a rank-step the step's filler accounts for, if the fit holds."""
    inst = {(g["step_type"], g["collective"], g["layer_group"]): g["per_step_instances"] or 0.0 for g in res["groups"]}
    out = {}
    for d in res.get("dp_padding") or []:
        if "padded" not in d:
            continue
        filler = d["filler_per_rank"] * d["ranks"]
        n = inst.get((d["step_type"], d["collective"], d["layer_group"]), 0.0)
        side = "outside" if d["layer_group"].startswith(outside) else "target"
        o = out.setdefault((d["step_type"], d["collective"], side), dict(instances=0.0, wait_ms=0.0, duration_ms=0.0,
                                                                         after_last_arrival_ms=0.0, filler=filler))
        o["instances"] += n
        for key, fit in (("wait_ms", d.get("fit")), ("duration_ms", d.get("duration_fit")),
                         ("after_last_arrival_ms", d.get("after_last_arrival_fit"))):
            if fit is not None:
                o[key] += n * fit["us_per_filler_request"] * filler / 1e3
    return [dict(step_type=t, collective=c, layers=side, **v) for (t, c, side), v in sorted(out.items())]


def dp_padding_attribution_markdown(rows):
    out = ["Filler-attributable time a rank-step (ms; each layer group's fitted us per filler request x the mean filler "
           "summed over the ranks x its instances a step), over the target layers and outside them:", "",
           "| step type | collective | layers | instances a step | filler requests (all ranks) | arrival wait | duration | "
           "after the last arrival |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['step_type']} | {r['collective']} | {r['layers']} | {r['instances']:.1f} | {r['filler']:.1f} | "
                   f"{r['wait_ms']:.3f} | {r['duration_ms']:.3f} | {r['after_last_arrival_ms']:.3f} |")
    return out


def dp_padding_markdown(res):
    """The dp_padding table of collective_skew's result (pad_ladder)."""
    f = lambda v, nd=2: "-" if v is None else f"{v:,.{nd}f}"
    out = [f"Decode-only steps padded to the decode graphs' capture sizes {res['pad_ladder']} (the DP maximum of the "
           "traced decode requests rounded up): live and filler requests a rank, the filler's share of the padded rows, "
           "and the mean arrival wait per instance against the step's filler (summed over the ranks):", "",
           "| step type | collective | layer group | steps (above ladder) | live a rank | DP max | padded | filler a rank "
           "| filler share | arrival wait us | wait by padded batch (steps: us) | r(filler, wait) | fit: a us + b us per filler "
           "+ c us per live request | duration us (fit) | after last arrival us (fit) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in res.get("dp_padding") or []:
        if "padded" not in d:
            continue
        h = "; ".join(f"{p} ({v['steps']}: {f(v['arrival_wait_us'], 1)})" for p, v in d["padded_hist"].items())
        ft = d["fit"]
        fit = "-" if ft is None else f"{f(ft['a_us'], 1)} + {f(ft['us_per_filler_request'], 3)} + {f(ft['us_per_live_request'], 3)}"
        ex = []
        for key in ("duration", "after_last_arrival"):
            e = d.get(key + "_fit")
            ex.append("-" if key + "_us" not in d else f"{f(d[key + '_us'], 1)} (" + ("-" if e is None else
                      f"{f(e['a_us'], 1)} + {f(e['us_per_filler_request'], 3)} + {f(e['us_per_live_request'], 3)}") + ")")
        out.append(f"| {d['step_type']} | {d['collective']} | {d['layer_group']} | {d['steps']} ({d['above_ladder']}) | "
                   f"{f(d['live_per_rank'], 1)} | {f(d['dp_max'], 1)} | {f(d['padded'], 1)} | {f(d['filler_per_rank'], 1)} | "
                   f"{f(d['filler_share'], 3)} | {f(d['arrival_wait_us'], 1)} | {h} | {f(d['pearson_filler_wait'], 3)} | {fit} | "
                   f"{ex[0]} | {ex[1]} |")
    q = [(d, x) for d in res.get("dp_padding") or [] for x in d.get("filler_quartiles") or []]
    if q:
        out += ["", "The same steps in four equal groups by their filler (lowest first): filler and live requests a rank, "
                "mean arrival wait, duration and time after the last arrival per instance (us):", "",
                "| step type | collective | layer group | quartile | steps | filler a rank | live a rank | arrival wait | "
                "duration | after last arrival |", "|---|---|---|---|---|---|---|---|---|---|"]
        last = None
        for d, x in q:
            key = (d["step_type"], d["collective"], d["layer_group"])
            i = 1 if key != last else i + 1
            last = key
            out.append(f"| {key[0]} | {key[1]} | {key[2]} | {i} | {x['steps']} | {f(x['filler_per_rank'], 1)} | "
                       f"{f(x['live_per_rank'], 1)} | {f(x['arrival_wait_us'], 1)} | {f(x['duration_us'], 1)} | "
                       f"{f(x['after_last_arrival_us'], 1)} |")
    return out


ROWS_SPREAD_BINS = (0, 5, 10, 15, 20, 30)


def _rank_steps_at(d, ags, si, tol_ns=5e6):
    """Each rank's own step that opens with the first rank's (ags[0]) step si of one window d ({agent: {"steps"}}):
    the step whose start is nearest that one's, kept when within tol_ns; {agent: step}, a rank without one left out."""
    ref_start = d[ags[0]]["steps"][si]["start"]
    out = {}
    for a in ags:
        cand = min(d[a]["steps"], key=lambda s: abs(s["start"] - ref_start))
        if abs(cand["start"] - ref_start) <= tol_ns:
            out[a] = cand
    return out


def _rank_live_rows(d, ags, si):
    """Per rank of _rank_steps_at(d, ags, si) its step's live rows (the trace's decode requests) and the decode
    context in k tokens (decode requests x mean sequence of its log line, when that line is a Decode line of the
    same requests; else None): ({agent: rows}, {agent: k tokens or None}), or (None, None) when a rank has no step
    there or no rows."""
    st = _rank_steps_at(d, ags, si)
    if len(st) < len(ags):
        return None, None
    live, ctx = {}, {}
    for a in ags:
        live[a] = st[a]["shape"].get("decode_requests")
        ln = st[a].get("line") or {}
        ctx[a] = (ln["decode"] * ln["seq"] / 1e3 if ln.get("kind") == "Decode" and ln.get("seq") is not None
                  and ln["decode"] == live[a] else None)
    if None in live.values():
        return None, None
    return live, ctx


def _rows_spread_summary(rowstep, per, tdefault, coll):
    """--skew-rows: the default-type (decode-only) steps of collective_skew with every rank's own step found (within 5 ms
    of the reference's), per step: each rank's traced decode requests (live rows), the DP maximum, the most-rows rank's
    extra rows (max - mean), the filler a rank (max - own, mean over the ranks), each rank's context (joined Decode line's
    #running-req x avg_seq_len, when the log is joined), and at the first collective `coll` the step's arrival wait
    (sum over its instances of the ranks' mean wait for the last arriver, ms per rank-step) and its cause-C time (sum
    over the decomposed instances of the late rank's extra pre-segment in SKEW_CAUSE_C's parts, scaled to all
    instances: skew_cause_split's C per step). Returns the means, the extra rows' percentiles, the fits of C and of the
    arrival wait against the extra rows (and the extra context), C by extra-row bins (ROWS_SPREAD_BINS), which rank is
    late at `coll` most often in a step and whether it holds the most rows, how often the next step (same window)
    keeps the same late rank and the same most-loaded rank, and per rank its mean rows and those shares."""
    pts = []
    nall = len({a for d in per.values() for a in d})   # a step counts only with every rank of the trace found
    for (wi, si), rs in sorted(rowstep.items()):
        if rs["type"] != tdefault or not rs["n"]:
            continue
        d = per[wi]
        ags = sorted(d)
        if len(ags) < nall:
            continue
        live, ctx = _rank_live_rows(d, ags, si)
        if live is None:
            continue
        n = len(ags)
        mx, mn = max(live.values()), sum(live.values()) / n
        top = max(ags, key=lambda a: (live[a], a))
        late = max(rs["late"].items(), key=lambda kv: (kv[1], kv[0]))[0]
        c = rs["c"] * rs["n"] / rs["cn"] / 1e6 if rs["cn"] else None
        cx = None if None in ctx.values() else ctx
        pts.append(dict(window=wi, step=si, live=live, max=mx, mean=mn, extra=mx - mn, filler=mx - mn,
                        ratio=mx / mn if mn else None, top=top, top_n=sum(1 for a in ags if live[a] == mx), late=late,
                        late_has_most=live[late] == mx, aw_ms=rs["aw"] / 1e6, c_ms=c,
                        ctx_extra=None if cx is None else max(cx.values()) - sum(cx.values()) / n,
                        ctx_top_is_rows_top=None if cx is None else live[max(ags, key=lambda a: cx[a])] == mx))
    out = dict(collective=coll, step_type=tdefault, steps=len(pts))
    if not pts:
        return out
    ags = sorted(pts[0]["live"])
    q = lambda v, x: sorted(v)[min(len(v) - 1, int(x * (len(v) - 1)))]
    ex = [p["extra"] for p in pts]
    cs = [p for p in pts if p["c_ms"] is not None]
    fit = lambda key, sel: (lambda r: dict(points=len(sel), pearson=r[0], slope=r[1],
                                           intercept=(sum(p[key] for p in sel) / len(sel) - (r[1] or 0) *
                                                      sum(p["extra"] for p in sel) / len(sel)) if r[1] is not None else None)
                            )(_pearson([p["extra"] for p in sel], [p[key] for p in sel]))
    out.update(ranks=len(ags), live_per_rank=sum(p["mean"] for p in pts) / len(pts),
               dp_max=sum(p["max"] for p in pts) / len(pts),
               max_over_mean=sum(p["max"] for p in pts) / sum(p["mean"] for p in pts),
               max_over_mean_step_mean=sum(p["ratio"] for p in pts if p["ratio"]) / len(pts),
               filler_per_rank=sum(p["filler"] for p in pts) / len(pts),
               extra_rows=dict(mean=sum(ex) / len(ex), p10=q(ex, 0.1), p50=q(ex, 0.5), p90=q(ex, 0.9), max=max(ex)),
               arrival_wait_ms=sum(p["aw_ms"] for p in pts) / len(pts),
               c_ms=sum(p["c_ms"] for p in cs) / len(cs) if cs else None,
               c_ms_sd=statistics.pstdev([p["c_ms"] for p in cs]) if len(cs) > 1 else None,
               arrival_wait_ms_sd=statistics.pstdev([p["aw_ms"] for p in pts]) if len(pts) > 1 else None,
               c_vs_extra_rows=fit("c_ms", cs) if len(cs) > 2 else None,
               arrival_wait_vs_extra_rows=fit("aw_ms", pts) if len(pts) > 2 else None,
               late_has_most_share=sum(p["late_has_most"] for p in pts) / len(pts),
               top_tied_share=sum(p["top_n"] > 1 for p in pts) / len(pts))
    cx = [p for p in pts if p["ctx_extra"] is not None and p["c_ms"] is not None]
    if len(cx) > 2:
        r, b = _pearson([p["ctx_extra"] for p in cx], [p["c_ms"] for p in cx])
        mcx = sum(p["ctx_extra"] for p in cx) / len(cx)
        out["c_vs_extra_context"] = dict(points=len(cx), pearson=r, ms_per_k_tokens=b,
                                         intercept=None if b is None else sum(p["c_ms"] for p in cx) / len(cx) - b * mcx,
                                         extra_context_k_mean=mcx,
                                         context_top_is_rows_top_share=sum(p["ctx_top_is_rows_top"] for p in cx) / len(cx))
        pl = RANGE_COMPARE.fit_plane([(p["extra"], p["ctx_extra"], p["c_ms"]) for p in cx])
        out["c_fit_rows_context"] = None if pl is None else dict(intercept=pl[0], ms_per_extra_row=pl[1],
                                                                 ms_per_k_tokens=pl[2])
    edges = list(ROWS_SPREAD_BINS) + [float("inf")]
    out["by_extra_rows"] = []
    for lo, hi in zip(edges, edges[1:]):
        sel = [p for p in pts if lo <= p["extra"] < hi]
        sc = [p["c_ms"] for p in sel if p["c_ms"] is not None]
        out["by_extra_rows"].append(dict(lo=lo, hi=None if hi == float("inf") else hi, steps=len(sel),
                                         extra_rows=sum(p["extra"] for p in sel) / len(sel) if sel else None,
                                         c_ms=sum(sc) / len(sc) if sc else None,
                                         arrival_wait_ms=sum(p["aw_ms"] for p in sel) / len(sel) if sel else None))
    nxt = {(p["window"], p["step"]): p for p in pts}
    same_late = same_top = pairs = 0
    runs, run = [], 1
    for p in pts:
        b = nxt.get((p["window"], p["step"] + 1))
        if b is None:
            runs.append(run)
            run = 1
            continue
        pairs += 1
        same_late += b["late"] == p["late"]
        same_top += b["top"] == p["top"]
        if b["top"] == p["top"]:
            run += 1
        else:
            runs.append(run)
            run = 1
    out.update(consecutive_pairs=pairs, same_late_rank_next_step=same_late / pairs if pairs else None,
               same_top_rank_next_step=same_top / pairs if pairs else None,
               top_rank_run_steps_mean=sum(runs) / len(runs) if runs else None,
               per_rank={a: dict(live_mean=sum(p["live"][a] for p in pts) / len(pts),
                                 top_share=sum(p["top"] == a for p in pts) / len(pts),
                                 late_share=sum(p["late"] == a for p in pts) / len(pts)) for a in ags})
    return out


def rows_spread_markdown(rs):
    """Markdown of collective_skew's rows_spread (--skew-rows)."""
    if not rs.get("steps"):
        return [f"Rows spread: no {rs.get('step_type')} step with every rank's traced decode requests."]
    e = rs["extra_rows"]
    out = [f"Decode rows across the DP ranks per {rs['step_type']} step ({rs['steps']} steps, {rs['ranks']} ranks; "
           f"traced decode requests), against `{rs['collective']}`'s arrival wait and cause C (the late rank's extra "
           "pre-segment time in attention, indexer+topk, dense projections, norms+elementwise, shared expert, router, "
           "expert dispatch and KV cache writes), ms per rank-step:", "",
           "| live a rank | DP max | max / mean (of means; mean of steps) | filler a rank | most-rows rank's extra rows mean / "
           "p10 / p50 / p90 / max | arrival wait ms | cause C ms | late rank holds the most rows | steps with a tied max |",
           "|---|---|---|---|---|---|---|---|---|",
           f"| {_num(rs['live_per_rank'], 1)} | {_num(rs['dp_max'], 1)} | {_num(rs['max_over_mean'])}; "
           f"{_num(rs['max_over_mean_step_mean'])} | {_num(rs['filler_per_rank'], 1)} | {_num(e['mean'], 1)} / {_num(e['p10'], 1)} / "
           f"{_num(e['p50'], 1)} / {_num(e['p90'], 1)} / {_num(e['max'], 1)} | {_num(rs['arrival_wait_ms'])} | {_num(rs['c_ms'])} | "
           f"{_num(rs['late_has_most_share'])} | {_num(rs['top_tied_share'])} |", "",
           f"Per-step standard deviation: cause C {_num(rs.get('c_ms_sd'))} ms, arrival wait {_num(rs.get('arrival_wait_ms_sd'))} ms.", "",
           "| fit against the most-rows rank's extra rows | points | Pearson r | ms per extra row | intercept ms |",
           "|---|---|---|---|---|"]
    for k, lab in (("c_vs_extra_rows", "cause C"), ("arrival_wait_vs_extra_rows", "arrival wait")):
        v = rs.get(k)
        if v:
            out.append(f"| {lab} | {v['points']} | {_num(v['pearson'])} | {_num(v['slope'], 4)} | {_num(v['intercept'])} |")
    v = rs.get("c_vs_extra_context")
    if v:
        out += ["", f"Against the most-context rank's extra context (#running-req x avg_seq_len of the joined Decode lines, max - "
                f"mean, k tokens; {v['points']} steps): mean {_num(v['extra_context_k_mean'], 1)} k, Pearson r with cause C "
                f"{_num(v['pearson'])}, {_num(v['ms_per_k_tokens'], 6)} ms per 1k tokens (intercept {_num(v.get('intercept'))} ms); "
                f"the most-context rank is a most-rows rank in {_num(v['context_top_is_rows_top_share'])} of the steps."]
        pl = rs.get("c_fit_rows_context")
        if pl:
            out += ["", f"Both at once (least squares): cause C = {_num(pl['intercept'])} ms + {_num(pl['ms_per_extra_row'], 4)} ms "
                    f"per extra row + {_num(pl['ms_per_k_tokens'], 6)} ms per 1k extra context tokens."]
    out += ["", "| most-rows rank's extra rows | steps | mean extra rows | cause C ms | arrival wait ms |", "|---|---|---|---|---|"]
    for b in rs["by_extra_rows"]:
        out.append(f"| [{b['lo']}, {'inf' if b['hi'] is None else b['hi']}) | {b['steps']} | {_num(b['extra_rows'], 1)} | "
                   f"{_num(b['c_ms'])} | {_num(b['arrival_wait_ms'])} |")
    out += ["", f"Persistence over {rs['consecutive_pairs']} consecutive step pairs: the same late rank in "
            f"{_num(rs['same_late_rank_next_step'])}, the same most-rows rank in {_num(rs['same_top_rank_next_step'])}; "
            f"a most-rows rank keeps it for {_num(rs['top_rank_run_steps_mean'], 2)} steps on average.", "",
            "| rank | live rows mean | most rows (share of steps) | late at the collective (share of steps) |",
            "|---|---|---|---|"]
    for a, v in rs["per_rank"].items():
        out.append(f"| {a} | {_num(v['live_mean'], 1)} | {_num(v['top_share'])} | {_num(v['late_share'])} |")
    return out


# --skew-static (collective_skew's static_dynamic): each launch's rank lateness split into the part a static plan can
# remove and the part it cannot. STATIC_DYNAMIC_RULE spells the split; _static_dynamic_summary computes it.
STATIC_DYNAMIC_RULE = ("static_dynamic: per (step type, collective, launch) and instance i, each rank a's lateness "
                       "x[i,a] = v[i,a] - mean_a v[i,a] (v: its start, or its end); the wait is mean_i max_a x[i,a] (at "
                       "the start: the arrival wait); the static lateness mu[a] = mean_i x[i,a]; the dynamic part "
                       "mean_i max_a (x[i,a] - mu[a]) is the wait left once every rank's mean lateness at that launch is "
                       "removed (what no static plan removes); the static part is the wait minus the dynamic part")


def _sd_split(rows, agents):
    """One launch's rows (per instance {agent: value} for every agent) -> the STATIC_DYNAMIC_RULE split in us, the
    static late rank, how often it is the late one, the static share of the lateness variance, per-rank mu."""
    n = len(rows)
    xs = []
    for v in rows:
        m = sum(v[a] for a in agents) / len(agents)
        xs.append([v[a] - m for a in agents])
    mu = [sum(x[k] for x in xs) / n for k in range(len(agents))]
    wait = sum(max(x) for x in xs) / n
    dyn = sum(max(x[k] - mu[k] for k in range(len(agents))) for x in xs) / n
    top = max(range(len(agents)), key=lambda k: mu[k])
    late_is_top = sum(1 for x in xs if max(range(len(agents)), key=lambda k: x[k]) == top) / n
    tot_var = sum(xk * xk for x in xs for xk in x) / (n * len(agents))
    st_var = sum(m * m for m in mu) / len(agents)
    return dict(wait_us=wait / 1e3, static_us=(wait - dyn) / 1e3, dynamic_us=dyn / 1e3, static_alone_us=mu[top] / 1e3,
                static_late_rank=agents[top], static_late_rank_is_late_share=late_is_top,
                static_variance_share=st_var / tot_var if tot_var else None,
                rank_mean_lateness_us={a: mu[k] / 1e3 for k, a in enumerate(agents)})


ARRIVAL_RANKS_RULE = ("arrival by rank: over every instance of the collective with all ranks present (all launches of "
                      "the step type), per rank: the share of instances it starts last (the last arriver), its start "
                      "lateness against the ranks' mean start (mean, p10, p50, p90) and behind the first arriver (p50, "
                      "p90), and its own wait for the last arriver (last start minus its start) summed over the step's "
                      "launches, ms per rank-step; per-instance quantiles are nearest rank")


def _arrival_by_rank(rows_by_launch, agents, nsteps):
    """--skew-arrival-ranks: ARRIVAL_RANKS_RULE over the full instances [(S, E, late)] of every launch."""
    lat, behind, wait = ({a: [] for a in agents} for _ in range(3))
    last = {a: 0 for a in agents}
    n = 0
    for full in rows_by_launch:
        for S, _E, late in full:
            m = sum(S[a] for a in agents) / len(agents)
            lo, hi = min(S[a] for a in agents), max(S[a] for a in agents)
            n += 1
            last[late] = last.get(late, 0) + 1
            for a in agents:
                lat[a].append((S[a] - m) / 1e3)
                behind[a].append((S[a] - lo) / 1e3)
                wait[a].append((hi - S[a]) / 1e6)
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * (len(v) - 1)))] if v else None
    return {a: dict(instances=n, last_share=last.get(a, 0) / n if n else None,
                    lateness_us_mean=sum(lat[a]) / len(lat[a]) if lat[a] else None,
                    lateness_us_p10=q(lat[a], 0.1), lateness_us_p50=q(lat[a], 0.5), lateness_us_p90=q(lat[a], 0.9),
                    behind_first_us_p50=q(behind[a], 0.5), behind_first_us_p90=q(behind[a], 0.9),
                    wait_ms_per_step=sum(wait[a]) / (nsteps or 1)) for a in agents}


def _static_dynamic_summary(sdi, steps_seen, loads=None, agent_ranks=None, launch_layers=False, arrival=False):
    """--skew-static: sdi {(step type, collective): {launch: dict(layer, group, rows=[(S, E, late agent)])}} with S, E
    {agent: ns} per instance of collective_skew. Per (step type, collective) and launch: the STATIC_DYNAMIC_RULE split
    of the start (arrival) and the end lateness, the start and end spread (last minus first), the last arriver's
    duration, each rank's mean time from the last arrival to its own end; summed over launches as ms per rank-step
    (also per layer group), and per rank the launches where it is the static late rank and their static part.
    loads ({layer: dict(loads=[routes of DP rank 0..R-1], hottest=[routes of each rank's hottest expert] or None)},
    load_rank_loads; agent_ranks maps agents to those ranks) adds per launch the layer's busiest rank load over the
    mean (and the hottest expert's routes over the mean rank load) and, per (step type, collective), LOAD_FIT_RULE's
    fits: each (launch, rank)'s mean end lateness on its load excess (load / mean - 1), on its hottest expert over
    the mean rank load, and on both (numerics/range_compare.py fit_plane); each launch's end wait and last arriver's
    duration on its layer's busiest excess and on its hottest expert over the mean rank load. launch_layers: a launch's
    layer for the loads is its index in the step (a parts file without a positional classifier, e.g. vLLM's, whose
    step runs one launch a MoE layer in layer order) instead of the classifier's layer."""
    out = []
    for (t, name), launches in sorted(sdi.items()):
        nsteps = len(steps_seen[(t, name)]) or 1
        agents = sorted({a for L in launches.values() for S, _, _ in L["rows"] for a in S})
        rows_out, groups = [], defaultdict(lambda: defaultdict(float))
        tot = defaultdict(float)
        per_rank = {a: dict(start_static_late_launches=0, start_static_ms_per_step=0.0, end_static_late_launches=0,
                            end_static_ms_per_step=0.0, start_mean_lateness_us=0.0, end_mean_lateness_us=0.0)
                    for a in agents}
        fit_rank, fit_hot, fit_plane, fit_wait, fit_last, fit_whot, fit_lhot = [], [], [], [], [], [], []
        fulls = []
        for occ, L in sorted(launches.items()):
            full = [(S, E, late) for S, E, late in L["rows"] if all(a in S for a in agents)]
            if not full:
                continue
            fulls.append(full)
            n = len(full)
            st = _sd_split([S for S, _, _ in full], agents)
            en = _sd_split([E for _, E, _ in full], agents)
            sspread = [max(S.values()) - min(S.values()) for S, _, _ in full]
            espread = sorted(max(E.values()) - min(E.values()) for _, E, _ in full)
            lastdur = [E[late] - S[late] for S, E, late in full]
            after = {a: sum(E[a] - max(S.values()) for S, E, _ in full) / n / 1e3 for a in agents}
            pct = lambda v, q: v[min(len(v) - 1, int(q * (len(v) - 1)))] / 1e3
            row = dict(launch=occ, layer=L["layer"], layer_group=L["group"], instances=n, start=st, end=en,
                       start_spread_us=sum(sspread) / n / 1e3, end_spread_us=sum(espread) / n / 1e3,
                       end_spread_p50_us=pct(espread, 0.5), end_spread_p90_us=pct(espread, 0.9),
                       last_arriver_duration_us=sum(lastdur) / n / 1e3, after_last_arrival_us=after)
            lay = occ if launch_layers else L["layer"]
            lx = loads.get(lay) if loads and lay is not None and lay >= 0 else None
            ld, hot = (lx["loads"], lx.get("hottest")) if lx else (None, None)
            lm = sum(ld) / len(ld) if ld else 0
            if lm:
                row["load_busiest_over_mean"] = max(ld) / lm
                fit_wait.append((row["load_busiest_over_mean"] - 1, en["wait_us"]))
                fit_last.append((row["load_busiest_over_mean"] - 1, row["last_arriver_duration_us"]))
                if hot:
                    row["hottest_over_mean_rank_load"] = max(hot) / lm
                    fit_whot.append((max(hot) / lm, en["wait_us"]))
                    fit_lhot.append((max(hot) / lm, row["last_arriver_duration_us"]))
                if hot:
                    row["load_x"] = [(x / lm - 1, h / lm) for x, h in zip(ld, hot)]
                for a in agents:
                    q = (agent_ranks or {}).get(a, agents.index(a))
                    if q < len(ld):
                        y = en["rank_mean_lateness_us"][a]
                        fit_rank.append((ld[q] / lm - 1, y))
                        if hot:
                            fit_hot.append((hot[q] / lm, y))
                            fit_plane.append((ld[q] / lm - 1, hot[q] / lm, y))
            rows_out.append(row)
            w = n / nsteps / 1e3   # us per instance -> ms per rank-step
            for side, sp in (("start", st), ("end", en)):
                for k in ("wait_us", "static_us", "dynamic_us", "static_alone_us"):
                    tot[f"{side}_{k[:-3]}_ms"] += sp[k] * w
                    groups[L["group"]][f"{side}_{k[:-3]}_ms"] += sp[k] * w
                top = sp["static_late_rank"]
                per_rank[top][f"{side}_static_late_launches"] += 1
                per_rank[top][f"{side}_static_ms_per_step"] += sp["static_us"] * w
                for a in agents:
                    per_rank[a][f"{side}_mean_lateness_us"] += sp["rank_mean_lateness_us"][a]
            groups[L["group"]]["launches"] += n / nsteps
            tot["launches"] += n / nsteps
        for v in per_rank.values():
            for side in ("start", "end"):
                v[f"{side}_mean_lateness_us"] /= len(rows_out) or 1
        res = dict(step_type=t, collective=name, steps=nsteps, ranks=len(agents), ms_per_rank_step=dict(tot),
                   by_layer_group={g: dict(v) for g, v in sorted(groups.items())}, per_rank=per_rank,
                   launches=rows_out)
        if arrival:   # only then: a result without --skew-arrival-ranks stays the one it was, key for key
            res["arrival_by_rank"] = _arrival_by_rank(fulls, agents, nsteps)
        if loads:
            fits = {}
            for key, pts in (("end_lateness_us_vs_rank_load_excess", fit_rank),
                             ("end_lateness_us_vs_rank_hottest_over_mean", fit_hot),
                             ("end_wait_us_vs_busiest_excess", fit_wait),
                             ("end_wait_us_vs_hottest_over_mean", fit_whot),
                             ("last_arriver_duration_us_vs_busiest_excess", fit_last),
                             ("last_arriver_duration_us_vs_hottest_over_mean", fit_lhot)):
                if pts:
                    r, slope = _pearson([x for x, _ in pts], [y for _, y in pts])
                    my, mx = sum(y for _, y in pts) / len(pts), sum(x for x, _ in pts) / len(pts)
                    fits[key] = dict(points=len(pts), pearson=r, us_per_unit=slope,
                                     intercept_us=None if slope is None else my - slope * mx)
            pl = RANGE_COMPARE.fit_plane(fit_plane) if fit_plane else None
            if pl:
                ys = [y for _, _, y in fit_plane]
                my = sum(ys) / len(ys)
                sst = sum((y - my) ** 2 for y in ys)
                sse = sum((y - (pl[0] + pl[1] * x1 + pl[2] * x2)) ** 2 for x1, x2, y in fit_plane)
                fits["end_lateness_us_vs_load_excess_and_hottest"] = dict(
                    points=len(fit_plane), intercept_us=pl[0], us_per_load_excess=pl[1], us_per_hottest_over_mean=pl[2],
                    r2=1 - sse / sst if sst else None)
            if fits:   # only when a launch's layer has loads
                res["load_fits"] = fits
        out.append(res)
    return dict(rule=STATIC_DYNAMIC_RULE, collectives=out)


def arrival_by_rank_markdown(sd):
    """Markdown of --skew-arrival-ranks (ARRIVAL_RANKS_RULE), one table per (step type, collective)."""
    out = []
    for c in sd["collectives"]:
        ab = c.get("arrival_by_rank")
        if not ab:
            continue
        n = next(iter(ab.values()))["instances"]
        out += ["", f"{c['step_type']} / {c['collective']}, arrival by rank ({n} instances over {c['steps']} steps; "
                + ARRIVAL_RANKS_RULE + "):", "",
                "| rank | last arriver share | lateness vs mean us: mean / p10 / p50 / p90 | behind the first us: p50 / p90 "
                "| own wait for the last ms per rank-step |", "|---|---|---|---|---|"]
        for a, v in ab.items():
            out.append(f"| {a} | {_num(v['last_share'])} | {_num(v['lateness_us_mean'], 1)} / {_num(v['lateness_us_p10'], 1)}"
                       f" / {_num(v['lateness_us_p50'], 1)} / {_num(v['lateness_us_p90'], 1)} | "
                       f"{_num(v['behind_first_us_p50'], 1)} / {_num(v['behind_first_us_p90'], 1)} | "
                       f"{_num(v['wait_ms_per_step'])} |")
    return out


def static_dynamic_markdown(sd):
    """Markdown of collective_skew's static_dynamic (--skew-static)."""
    out = ["Static and dynamic lateness per collective launch (" + sd["rule"] + "):", "",
           "| step type | collective | launches a step | start: wait / static / dynamic / static alone ms | end: wait / "
           "static / dynamic / static alone ms |", "|---|---|---|---|---|"]
    for c in sd["collectives"]:
        m = c["ms_per_rank_step"]
        out.append(f"| {c['step_type']} | {c['collective']} | {_num(m.get('launches'), 1)} | "
                   + " / ".join(_num(m.get(f"start_{k}_ms")) for k in ("wait", "static", "dynamic", "static_alone")) + " | "
                   + " / ".join(_num(m.get(f"end_{k}_ms")) for k in ("wait", "static", "dynamic", "static_alone")) + " |")
    for c in sd["collectives"]:
        out += ["", f"{c['step_type']} / {c['collective']}, by layer group (ms per rank-step):", "",
                "| layer group | launches a step | start wait / static / dynamic | end wait / static / dynamic |",
                "|---|---|---|---|"]
        for g, m in c["by_layer_group"].items():
            out.append(f"| {g} | {_num(m.get('launches'), 1)} | "
                       + " / ".join(_num(m.get(f"start_{k}_ms")) for k in ("wait", "static", "dynamic")) + " | "
                       + " / ".join(_num(m.get(f"end_{k}_ms")) for k in ("wait", "static", "dynamic")) + " |")
        out += ["", f"{c['step_type']} / {c['collective']}, per rank: launches where it is the static late rank and their "
                "static part (ms per rank-step), and its mean lateness over the launches (us):", "",
                "| rank | start: late launches / static ms / mean lateness us | end: late launches / static ms / mean "
                "lateness us |", "|---|---|---|"]
        for a, v in c["per_rank"].items():
            out.append(f"| {a} | {v['start_static_late_launches']} / {_num(v['start_static_ms_per_step'])} / "
                       f"{_num(v['start_mean_lateness_us'], 1)} | {v['end_static_late_launches']} / "
                       f"{_num(v['end_static_ms_per_step'])} / {_num(v['end_mean_lateness_us'], 1)} |")
        has_load = any("load_busiest_over_mean" in L for L in c["launches"])
        out += ["", f"{c['step_type']} / {c['collective']}, per launch (us per instance; late rank: the static late "
                "rank and the share of instances it is the late one; static var: the static share of the lateness "
                "variance):", "",
                "| launch | layer | start wait / static / dynamic | start late rank (share) | end wait / static / dynamic "
                "| end late rank (share) | end static var | start spread | end spread mean / p90 | last arriver's "
                "duration |" + (" busiest / mean load |" if has_load else ""),
                "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if has_load else "")]
        for L in c["launches"]:
            s, e = L["start"], L["end"]
            out.append(f"| {L['launch']} | {L['layer']} | {_num(s['wait_us'], 1)} / {_num(s['static_us'], 1)} / "
                       f"{_num(s['dynamic_us'], 1)} | {s['static_late_rank']} ({_num(s['static_late_rank_is_late_share'], 2)}) | "
                       f"{_num(e['wait_us'], 1)} / {_num(e['static_us'], 1)} / {_num(e['dynamic_us'], 1)} | "
                       f"{e['static_late_rank']} ({_num(e['static_late_rank_is_late_share'], 2)}) | "
                       f"{_num(e['static_variance_share'], 2)} | {_num(L['start_spread_us'], 1)} | {_num(L['end_spread_us'], 1)} / "
                       f"{_num(L['end_spread_p90_us'], 1)} | {_num(L['last_arriver_duration_us'], 1)} |"
                       + (f" {_num(L.get('load_busiest_over_mean'), 4)} |" if has_load else ""))
        if c.get("load_fits"):
            out += ["", "Fits on the placement's rank loads (" + LOAD_FIT_RULE + "):", "",
                    "| fit | points | Pearson r (plane: R2) | us per unit | intercept us |", "|---|---|---|---|---|"]
            for k, v in c["load_fits"].items():
                if "us_per_unit" in v:
                    out.append(f"| {k} | {v['points']} | {_num(v['pearson'])} | {_num(v['us_per_unit'], 1)} | "
                               f"{_num(v['intercept_us'], 1)} |")
                else:
                    out.append(f"| {k} | {v['points']} | {_num(v['r2'])} | {_num(v['us_per_load_excess'], 1)} per load excess, "
                               f"{_num(v['us_per_hottest_over_mean'], 1)} per hottest over mean | {_num(v['intercept_us'], 1)} |")
    return out


LOAD_FIT_RULE = ("load fits: x is a rank's routes over the layer's mean rank routes minus 1 (load excess) or its hottest "
                 "expert's routes over the mean rank routes, under the placement the loads were weighed on; y the "
                 "rank's mean end lateness at the layer's launch, or the launch's end wait or last arriver's duration "
                 "against the layer's busiest excess or hottest expert; least squares")


STATIC_PREDICT_RULE = ("static prediction (a prediction, not a measurement): the plane fit of the measured placement's "
                       "(launch, rank) end lateness on load excess and hottest expert (only where its R2 reaches "
                       "STATIC_PREDICT_MIN_R2), applied to another placement's rank loads of the same layers; per launch "
                       "the predicted static wait is the predicted lateness's max over the ranks minus its mean; the "
                       "launches with loads keep their measured end static part times the predicted static wait summed "
                       "over them over the same sum under the measured placement, the other launches (no loads: the "
                       "step's draft layers) their measured static part, or, given the draft's rank loads under the "
                       "measured and the predicted draft placement, the same rule over the draft's launches alone (the "
                       "k-th launch outside the target layers is draft layer k; the target layers' fit applied to the "
                       "draft's loads); the end wait is predicted as that plus the measured dynamic part (unchanged)")
STATIC_PREDICT_MIN_R2 = 0.3


def static_predict(sd, label, loads, launch_layers=False, hot_scale=1.0, agent_ranks=None, draft_loads=None,
                   draft_measured=None):
    """--skew-static-predict: STATIC_PREDICT_RULE for every (step type, collective) of static_dynamic with a plane fit:
    per launch the predicted static wait under the measured placement's loads (sd's own, kept per launch as
    load_x) and under loads ({layer: dict(loads, hottest)}); the totals as ms per rank-step. hot_scale multiplies the
    fit's hottest-expert coefficient under the predicted placement only (a kernel that streams a hot expert's weights
    once per larger block). agent_ranks (the skew result's agents: agent -> rank of the loads) adds per launch whether
    the measured end static late rank holds the layer's hottest expert under the measured placement, and per collective
    how many launches do and their share of the launches' measured end static part. draft_loads and draft_measured
    ({draft layer: dict(loads, hottest)} under the predicted and the measured draft placement) predict the draft's
    launches (layer < 0, the k-th of them draft layer k) by the same rule apart from the target's: the draft_* keys."""
    out = []
    with_draft = draft_loads is not None and draft_measured is not None
    for c in sd["collectives"]:
        pl = (c.get("load_fits") or {}).get("end_lateness_us_vs_load_excess_and_hottest")
        if not pl or pl.get("r2") is None or pl["r2"] < STATIC_PREDICT_MIN_R2:
            continue
        a, b, k = pl["intercept_us"], pl["us_per_load_excess"], pl["us_per_hottest_over_mean"]
        nsteps = c["steps"]
        base = new = covered = hot_late_static = 0.0
        base_d = new_d = covered_d = 0.0
        hot_late = drafts = 0
        rows = []
        plane = lambda lx, hs: [a + b * (x / (sum(lx["loads"]) / len(lx["loads"])) - 1)
                                + hs * k * h / (sum(lx["loads"]) / len(lx["loads"]))
                                for x, h in zip(lx["loads"], lx["hottest"])]
        sw = lambda v: max(v) - sum(v) / len(v)
        for L in c["launches"]:
            if with_draft and not launch_layers and L["layer"] is not None and L["layer"] < 0:
                dk, drafts = drafts, drafts + 1
                lm, lx = draft_measured.get(dk), draft_loads.get(dk)
                if not (lm and lx and lm.get("hottest") and lx.get("hottest")):
                    continue
                fit, pred = plane(lm, 1.0), plane(lx, hot_scale)
                w = L["instances"] / nsteps / 1e3
                base_d += sw(fit) * w
                new_d += sw(pred) * w
                covered_d += L["end"]["static_us"] * w
                rows.append(dict(launch=L["launch"], layer=L["layer"], draft_layer=dk, fit_static_wait_us=sw(fit),
                                 predicted_static_wait_us=sw(pred), measured_end_static_us=L["end"]["static_us"]))
                continue
            if "load_x" not in L:
                continue
            lay = L["launch"] if launch_layers else L["layer"]
            lx = loads.get(lay)
            if not lx or not lx.get("hottest"):
                continue
            pred = plane(lx, hot_scale)
            fit = [a + b * x1 + k * x2 for x1, x2 in L["load_x"]]
            w = L["instances"] / nsteps / 1e3
            base += sw(fit) * w
            new += sw(pred) * w
            covered += L["end"]["static_us"] * w
            row = dict(launch=L["launch"], layer=L["layer"], fit_static_wait_us=sw(fit),
                       predicted_static_wait_us=sw(pred), measured_end_static_us=L["end"]["static_us"])
            if agent_ranks:
                q = agent_ranks.get(L["end"]["static_late_rank"])
                hottest = max(range(len(L["load_x"])), key=lambda r: L["load_x"][r][1])
                row["late_rank_holds_hottest"] = q is not None and L["load_x"][q][1] == L["load_x"][hottest][1]
                hot_late += row["late_rank_holds_hottest"]
                hot_late_static += L["end"]["static_us"] * w if row["late_rank_holds_hottest"] else 0.0
            rows.append(row)
        m = c["ms_per_rank_step"]
        ratio = new / base if base else None
        ratio_d = new_d / base_d if base_d else None
        static = None if ratio is None else m.get("end_static_ms", 0.0) - covered + covered * ratio
        if ratio_d is not None:
            static = (m.get("end_static_ms", 0.0) - covered_d + covered_d * ratio_d if static is None
                      else static - covered_d + covered_d * ratio_d)
        out.append(dict(label=label, step_type=c["step_type"], collective=c["collective"],
                        launches=sum("draft_layer" not in r for r in rows),
                        hot_scale=hot_scale, fit_r2=pl["r2"], fit_static_wait_ms=base, predicted_static_wait_ms=new,
                        measured_end_static_ms=m.get("end_static_ms"), measured_end_static_covered_ms=covered,
                        measured_end_dynamic_ms=m.get("end_dynamic_ms"), measured_end_wait_ms=m.get("end_wait_ms"),
                        predicted_end_static_ms=static,
                        predicted_end_wait_ms=None if static is None else static + m.get("end_dynamic_ms", 0.0),
                        per_launch=rows))
        if with_draft:
            out[-1].update(draft_launches=sum("draft_layer" in r for r in rows), draft_fit_static_wait_ms=base_d,
                           draft_predicted_static_wait_ms=new_d, draft_measured_end_static_ms=covered_d,
                           draft_predicted_end_static_ms=None if ratio_d is None else covered_d * ratio_d)
        if agent_ranks:
            out[-1].update(launches_late_rank_holds_hottest=hot_late,
                           static_share_late_rank_holds_hottest=hot_late_static / covered if covered else None)
    return out


def static_predict_markdown(preds):
    """Markdown of static_predict's results."""
    hl = []
    out = ["Predicted end lateness under other placements (" + STATIC_PREDICT_RULE + "), ms per rank-step:", "",
           "| placement | step type | collective | launches (fit R2) | fit static wait, measured placement | predicted "
           "static wait | measured end static (of it, the launches with loads) / dynamic / wait | predicted end static | "
           "predicted end wait |", "|---|---|---|---|---|---|---|---|---|"]
    for p in preds:
        if "launches_late_rank_holds_hottest" in p and p["label"] == preds[0]["label"]:
            hl.append(f"- {p['step_type']} / {p['collective']}: the end static late rank holds the layer's hottest expert "
                      f"(measured placement) in {p['launches_late_rank_holds_hottest']} of {p['launches']} launches, "
                      f"{_num(p['static_share_late_rank_holds_hottest'])} of their measured end static part")
        out.append(f"| {p['label']} | {p['step_type']} | {p['collective']} | {p['launches']} ({_num(p['fit_r2'])}) | "
                   f"{_num(p['fit_static_wait_ms'])} | {_num(p['predicted_static_wait_ms'])} | {_num(p['measured_end_static_ms'])} "
                   f"({_num(p['measured_end_static_covered_ms'])}) / {_num(p['measured_end_dynamic_ms'])} / "
                   f"{_num(p['measured_end_wait_ms'])} | {_num(p['predicted_end_static_ms'])} | {_num(p['predicted_end_wait_ms'])} |")
    dl = [f"- {p['label']} / {p['step_type']} / {p['collective']}: the draft's {p['draft_launches']} launches, fit static "
          f"wait {_num(p['draft_fit_static_wait_ms'])} (measured draft placement) -> {_num(p['draft_predicted_static_wait_ms'])}; "
          f"measured end static {_num(p['draft_measured_end_static_ms'])} -> predicted {_num(p['draft_predicted_end_static_ms'])}"
          for p in preds if "draft_launches" in p]
    return out + ([""] + hl if hl else []) + (["", "The DSpark draft's launches (ms per rank-step):"] + dl if dl else [])


def _draft_predict_args(ap, a):
    """--skew-static-predict-draft LABEL=JSON with --skew-static-draft-loads: per --skew-static-predict label, the
    draft keywords of static_predict (none for a label without a draft placement)."""
    drafts = dict(lp.split("=", 1) for lp in a.skew_static_predict_draft)
    if drafts and not a.skew_static_draft_loads:
        ap.error("--skew-static-predict-draft needs --skew-static-draft-loads (the measured draft placement's)")
    if a.skew_static_draft_loads and not drafts:
        ap.error("--skew-static-draft-loads: no --skew-static-predict-draft to predict")
    unknown = set(drafts) - {lp.split("=", 1)[0] for lp in a.skew_static_predict}
    if unknown:
        ap.error(f"--skew-static-predict-draft {sorted(unknown)}: no --skew-static-predict of that label")
    measured = load_rank_loads(a.skew_static_draft_loads, a.skew_static_load_kind, side="before") if drafts else None
    return lambda lab: (dict(draft_loads=load_rank_loads(drafts[lab], a.skew_static_load_kind),
                             draft_measured=measured) if lab in drafts else {})


def _static_predictions(ap, a, sd, agents):
    """--skew-static-predict LABEL=JSON, each label's static_predict on static_dynamic sd (with
    --skew-static-predict-draft's draft keywords); agents: the skew result's agent -> rank map."""
    preds = []
    draft_kw = _draft_predict_args(ap, a)
    for lp in a.skew_static_predict:
        lab, path = lp.split("=", 1)
        preds += static_predict(sd, lab, load_rank_loads(path, a.skew_static_load_kind), a.skew_static_launch_layers,
                                a.skew_static_hot_scale, agents, **draft_kw(lab))
    return preds


def load_rank_loads(path, key="decode", side="after"):
    """--skew-static-loads: {layer: dict(loads=[routes of rank 0..R-1], hottest=[routes of each rank's hottest expert]
    or None)} from tokenspeed expert-placement --json (its rows, or step_kinds[key].rows; key "total" takes the rows:
    rank_loads_after and rank_hottest_after, the placement weighed; side "before": rank_loads_before and
    rank_hottest_before, the placement the records were counted under) or from a JSON {layer: [loads]}."""
    doc = json.load(open(path))
    if "rows" not in doc and "step_kinds" not in doc:
        return {int(k): dict(loads=v, hottest=None) for k, v in doc.items()}
    rows = doc["rows"] if key == "total" else doc["step_kinds"][key]["rows"]
    if not rows or f"rank_loads_{side}" not in rows[0]:
        raise ValueError(f"{path}: its rows carry no rank_loads_{side} (an expert-placement --json with per-rank loads)")
    return {int(r["layer"]): dict(loads=r[f"rank_loads_{side}"], hottest=r.get(f"rank_hottest_{side}")) for r in rows}


def _pair_launches(spans, tol):
    """One collective's launches paired across the ranks (collective_skew, launch_timeline): spans {agent: [(start,
    end) ns in time order]}, the first agent in sorted order the reference. Each reference launch takes, on every
    other rank, the unused launch whose interval (widened by tol ns either side) overlaps its own the most; yields
    {agent: index into spans[agent]} for each launch every rank holds (a launch some rank lacks is skipped), the
    yielded launches marked used."""
    ags = sorted(spans)
    st = {a: [s for s, _ in spans[a]] for a in ags}
    used = {a: set() for a in ags}
    ref = ags[0]
    for i, (c0, c1) in enumerate(spans[ref]):
        mem = {ref: i}
        for b in ags[1:]:
            j = bisect.bisect_right(st[b], c1 + tol) - 1
            best, bov = None, 0
            while j >= 0:
                g0, g1 = spans[b][j]
                if g1 < c0 - tol:
                    break
                ov = min(g1, c1) + tol - max(g0, c0)
                if ov > bov and j not in used[b]:
                    best, bov = j, ov
                j -= 1
            if best is None:
                break
            mem[b] = best
        if len(mem) < len(ags):
            continue
        for b, x in mem.items():
            used[b].add(x)
        yield mem


LATE_SPLIT_RULE = (
    "late_split: per instance of a collective (its launches paired across the ranks) the last arriver's pre-segment "
    "(the time since its previous collective ended) minus a reference's, by part, idle (no kernel), overlap of "
    "concurrent kernels (minus), the previous collective's later end and kernel, against three references: the ranks' "
    "mean (collective_skew's own decomposition), the median-arrival rank (the rank at index n // 2 of the ranks sorted "
    "by their start, ties by name) and the earliest rank; each reference's rows add up to the last start minus the "
    "reference's start (for the mean: the arrival wait). 'cause C' sums the rows of SKEW_CAUSE_C's parts. Summed per "
    "(step type, collective, layer group) and per launch of the step (its i-th launch of the collective), as us per "
    "decomposed instance and as ms per rank-step (scaled to every instance). kernel_slopes: for the first collective "
    "in default-type steps with every rank's own step found (within 5 ms of the reference's), each rank's pre-segment "
    "time in a kernel (per instance of a layer group, or summed over the step for the whole-step group), minus the "
    "step's ranks' mean, against the rank's traced decode requests minus their mean (rows) and its joined Decode line's "
    "#running-req x avg_seq_len minus the mean (context, k tokens): the least-squares slope and Pearson r on each alone "
    "and the plane on both (numerics/range_compare.py fit_plane): the cross-rank cost of one more row (one more 1k "
    "context tokens) in that kernel, the work a late rank does longer before it arrives.")
LATE_RANK_WORK_RULE = (
    "late_rank_work (--skew-late-rank-work): for every part total of kernel_slopes (each layer group and the whole "
    "step) and every kernel of the whole step, per rank over the same steps: its mean pre-segment time in the part (us per instance, a rank-step for the "
    "whole step), its mean traced decode requests (rows) and joined context (k tokens), the time per row and per 1k "
    "context tokens, its mean excess over the step's other ranks' mean (dev; rows_dev and context_k_dev the same for "
    "its work), the excess a fit over the other ranks alone predicts at its extra rows and context (each other rank's "
    "deviation from their own mean: the plane on both when every point has a context, else the line on rows; leave "
    "one rank out), and the residual dev minus predicted: the rank's extra time at equal work (positive: slower than "
    "the others at the same rows and context), as us per instance and ms a rank-step")
LATE_REFS = ("mean", "median", "earliest")
LATE_SUM = "(sum = last start minus the reference's start)"
LATE_STEP_GROUP = "(the whole step)"


def _late_split_add(lsplit, kslope, seg, S, sL, late, ags, t, name, grp, c, wi, slopes):
    """collective_skew's --skew-late-split accumulation for one decomposed instance (LATE_SPLIT_RULE): seg is every
    rank's pre-segment (P, parts, syms, idle, overlap), S the ranks' starts, sL the last one's."""
    n = len(ags)
    order = sorted(ags, key=lambda a: (S[a], a))
    parts = set().union(*(seg[a]["parts"] for a in ags))
    syms = set().union(*(seg[a]["syms"] for a in ags))
    diffs = {}
    for r, ra in (("mean", None), ("median", order[n // 2]), ("earliest", order[0])):
        ref = (lambda f: sum(f(a) for a in ags) / n) if ra is None else (lambda f, ra=ra: f(ra))
        rows = {LATE_SUM: sL - ref(lambda a: S[a]),
                "previous collective ends later": seg[late]["P"] - ref(lambda a: seg[a]["P"]),
                "idle (no kernel: host launch gaps)": seg[late]["idle"] - ref(lambda a: seg[a]["idle"]),
                "overlap of concurrent kernels (minus)": -(seg[late]["overlap"] - ref(lambda a: seg[a]["overlap"]))}
        for p in parts:
            rows[p] = seg[late]["parts"].get(p, 0.0) - ref(lambda a: seg[a]["parts"].get(p, 0.0))
        sy = {k: seg[late]["syms"].get(k, 0.0) - ref(lambda a: seg[a]["syms"].get(k, 0.0)) for k in syms}
        diffs[r] = (rows, sy)
    for key in ((t, name, "group", grp), (t, name, "launch", c["occ"])):
        ls = lsplit.get(key)
        if ls is None:
            ls = lsplit[key] = dict(n=0, layer=c["layer"], group=grp, late=defaultdict(int),
                                    rows={r: defaultdict(float) for r in LATE_REFS},
                                    syms={r: defaultdict(float) for r in LATE_REFS})
        ls["n"] += 1
        ls["late"][late] += 1
        for r, (rows, sy) in diffs.items():
            for k, v in rows.items():
                ls["rows"][r][k] += v
            for k, v in sy.items():
                ls["syms"][r][k] += v
    if slopes:
        for g_ in (grp, LATE_STEP_GROUP):
            ks = kslope.get((wi, c["step"], g_))
            if ks is None:
                ks = kslope[(wi, c["step"], g_)] = dict(n=0, by={a: defaultdict(float) for a in ags})
            ks["n"] += 1
            for a in ags:
                b = ks["by"].setdefault(a, defaultdict(float))
                for k, v in seg[a]["syms"].items():
                    b[k] += v
                for p, v in seg[a]["parts"].items():
                    b[("part total", p)] += v
                b[("part total", "(cause C parts)")] += sum(seg[a]["parts"].get(p, 0.0) for p in SKEW_CAUSE_C)
                b[("part total", "(pre-segment)")] += S[a] - seg[a]["P"]


def _late_rank_work(raw, per_step):
    """LATE_RANK_WORK_RULE for one part total: raw is [(step key, agent, rows, context k or None, us)] over the steps;
    per_step the part's instances a step (us per instance -> ms a rank-step). Each rank is set against the other ranks
    of its steps alone (their mean, and a fit on their deviations from it), so its own time never enters its
    reference."""
    out = {}
    with_ctx = all(r[3] is not None for r in raw)
    steps = defaultdict(dict)
    for k, a, rows, ctx, us in raw:
        steps[k][a] = (rows, ctx, us)
    for a in sorted({r[1] for r in raw}):
        own, rest = [], []
        for k, d in steps.items():
            if a not in d or len(d) < 2:
                continue
            oth = [v for b, v in d.items() if b != a]
            m = len(oth)
            mr, my = sum(v[0] for v in oth) / m, sum(v[2] for v in oth) / m
            mc = sum(v[1] for v in oth) / m if with_ctx else None
            dx = lambda v: (v[0] - mr, v[1] - mc if with_ctx else None, v[2] - my)
            own.append((d[a], dx(d[a])))
            rest.extend(dx(v) for v in oth)
        n = len(own)
        if not n:
            continue
        rows_m = sum(v[0] for v, _ in own) / n
        ctx_m = sum(v[1] for v, _ in own) / n if with_ctx else None
        us_m = sum(v[2] for v, _ in own) / n
        dev = sum(d[2] for _, d in own) / n
        if with_ctx:
            pl = RANGE_COMPARE.fit_plane(rest)
            pred = None if pl is None else sum(pl[0] + pl[1] * d[0] + pl[2] * d[1] for _, d in own) / n
            fit = None if pl is None else dict(kind="plane", us_per_row=pl[1], us_per_1k_tokens=pl[2])
        else:
            ln = None
            if len(rest) >= 3:   # the line on rows alone (numerics/range_compare.py fit_line), 3 points at least
                try:
                    ln = RANGE_COMPARE.fit_line([x for x, _, _ in rest], [y for _, _, y in rest])
                except ValueError:   # no spread in rows
                    ln = None
            pred = None if ln is None else sum(ln["intercept"] + ln["slope"] * d[0] for _, d in own) / n
            fit = None if ln is None else dict(kind="rows", us_per_row=ln["slope"])
        res = None if pred is None else dev - pred
        out[a] = dict(points=n, mean_us=us_m, rows=rows_m, context_k=ctx_m,
                      us_per_row=us_m / rows_m if rows_m else None,
                      us_per_1k_tokens=us_m / ctx_m if ctx_m else None,
                      rows_dev=sum(d[0] for _, d in own) / n,
                      context_k_dev=sum(d[1] for _, d in own) / n if with_ctx else None,
                      dev_us=dev, predicted_dev_us=pred, residual_us=res,
                      residual_ms_per_rank_step=None if res is None else res * per_step / 1e3, others_fit=fit)
    return out


def _late_split_summary(lsplit, kslope, per, groups, by_launch, steps_seen, tdefault, coll, min_us=0.05,
                        launch_kernels=15, slope_min_us=0.5, rank_work=False):
    """--skew-late-split's result from _late_split_add's sums (LATE_SPLIT_RULE)."""
    out = dict(rule=LATE_SPLIT_RULE, references=list(LATE_REFS), collective_for_slopes=coll, step_type_for_slopes=tdefault,
               groups=[], launches=[], kernel_slopes=[])
    for kind in ("group", "launch"):
        for (t, name, kd, key), ls in sorted(((k, v) for k, v in lsplit.items() if k[2] == kind), key=lambda kv: kv[0]):
            total = (groups[(t, name, key)] if kind == "group" else by_launch[(t, name, key)])["instances"]
            nsteps = len(steps_seen[(t, name)])
            dn = ls["n"]
            scale = total / nsteps / 1e3 if nsteps else 0.0   # us per instance -> ms per rank-step
            refs = {}
            for r in LATE_REFS:
                rows = {k: v / dn / 1e3 for k, v in sorted(ls["rows"][r].items(), key=lambda kv: (-abs(kv[1]), kv[0]))}
                cc = sum(rows.get(p, 0.0) for p in SKEW_CAUSE_C)
                kern = [dict(part=k[0], kernel=k[1], us=v / dn / 1e3) for k, v in
                        sorted(ls["syms"][r].items(), key=lambda kv: (-abs(kv[1]), kv[0])) if abs(v / dn / 1e3) >= min_us]
                refs[r] = dict(rows_us_per_instance=rows,
                               rows_ms_per_rank_step={k: v * scale for k, v in rows.items()},
                               cause_c_us_per_instance=cc, cause_c_ms_per_rank_step=cc * scale,
                               kernels_us_per_instance=kern if kind == "group" else kern[:launch_kernels])
            e = dict(step_type=t, collective=name, instances=total, decomposed_instances=dn,
                     per_step_instances=total / nsteps if nsteps else None, late_rank=dict(sorted(ls["late"].items())),
                     refs=refs)
            if kind == "group":
                e = dict(layer_group=key, **e)
                out["groups"].append(e)
            else:
                e = dict(launch=key, layer=ls["layer"], layer_group=ls["group"], **e)
                out["launches"].append(e)
    # the cross-rank slopes of each kernel's pre-segment time on rows and context
    nall = len({a for d in per.values() for a in d})
    pts, tot, nst, inst = defaultdict(list), defaultdict(float), defaultdict(int), defaultdict(int)
    raw = defaultdict(list)
    for (wi, si, g_), ks in sorted(kslope.items(), key=lambda kv: kv[0]):
        d = per[wi]
        ags = sorted(d)
        if len(ags) < nall or set(ks["by"]) != set(ags):
            continue
        live, ctx = _rank_live_rows(d, ags, si)
        if live is None:
            continue
        n = len(ags)
        cx = None if None in ctx.values() else ctx
        ml = sum(live.values()) / n
        mc = sum(cx.values()) / n if cx else None
        div = 1 if g_ == LATE_STEP_GROUP else ks["n"]
        nst[g_] += 1
        inst[g_] += ks["n"]
        for k in set().union(*(ks["by"][a] for a in ags)):
            ys = {a: ks["by"][a].get(k, 0.0) / div / 1e3 for a in ags}
            my = sum(ys.values()) / n
            tot[(g_, k)] += my
            pts[(g_, k)].extend((live[a] - ml, None if cx is None else cx[a] - mc, ys[a] - my) for a in ags)
            if rank_work and (k[0] == "part total" or g_ == LATE_STEP_GROUP):
                raw[(g_, k)].extend(((wi, si), a, live[a], None if cx is None else cx[a], ys[a]) for a in ags)
    rows = []
    for (g_, k), v in pts.items():
        mean_us = tot[(g_, k)] / nst[g_]
        if k[0] != "part total" and abs(mean_us) < slope_min_us:
            continue
        per_step = 1.0 if g_ == LATE_STEP_GROUP else inst[g_] / nst[g_]
        r_rows, s_rows = _pearson([x for x, _, _ in v], [y for _, _, y in v])
        cz = [(z, y) for _, z, y in v if z is not None]
        r_ctx, s_ctx = _pearson([z for z, _ in cz], [y for _, y in cz]) if len(cz) == len(v) else (None, None)
        pl = RANGE_COMPARE.fit_plane(v) if len(cz) == len(v) else None
        rows.append(dict(layer_group=g_, part=k[1] if k[0] == "part total" else k[0],
                         kernel=None if k[0] == "part total" else k[1], steps=nst[g_], points=len(v),
                         per_step_instances=per_step, mean_us=mean_us,
                         rows=dict(pearson=r_rows, us_per_row=s_rows,
                                   ms_per_rank_step_per_row=None if s_rows is None else s_rows * per_step / 1e3),
                         context=dict(pearson=r_ctx, us_per_1k_tokens=s_ctx),
                         plane=None if pl is None else dict(us_per_row=pl[1], us_per_1k_tokens=pl[2],
                                                            ms_per_rank_step_per_row=pl[1] * per_step / 1e3,
                                                            ms_per_rank_step_per_1k_tokens=pl[2] * per_step / 1e3)))
        if rank_work and (k[0] == "part total" or g_ == LATE_STEP_GROUP):
            rows[-1]["per_rank"] = _late_rank_work(raw[(g_, k)], per_step)
    rows.sort(key=lambda r: (r["layer_group"] != LATE_STEP_GROUP, r["layer_group"], r["kernel"] is not None,
                             -abs((r["rows"]["ms_per_rank_step_per_row"] or 0.0)), r["part"], r["kernel"] or ""))
    out["kernel_slopes"] = rows
    if rank_work:
        out["rank_work_rule"] = LATE_RANK_WORK_RULE
    return out


LATE_RANK_CF_RULE = (
    "counterfactual (--skew-late-rank-work with --skew-static): per launch of the first collective in default-type "
    "steps, each rank's start lateness x[i,a] (its start minus the ranks' mean) shifted by s[a], the rank's "
    "late_rank_work figure of the launch's layer group pre-segment ((pre-segment) row, us per instance) times (n-1)/n "
    "(from the other ranks' mean to all ranks' mean) minus the ranks' mean of it; the arrival wait mean_i max_a "
    "(x[i,a] - s[a]) against the measured mean_i max_a x[i,a], ms per rank-step, for three figures: residual_us (every "
    "rank as fast as the others at its own work: 'speed equalized'), predicted_dev_us (every rank at the others' work "
    "at its own speed: 'work equalized') and dev_us (both). An estimate: a rank's pre-segment difference is moved to "
    "its arrival in full at the launch it precedes")


def _late_rank_counterfactual(launches, nsteps, ls):
    """LATE_RANK_CF_RULE: launches {launch: dict(layer, group, rows=[(S, E, late)])} of one (step type, collective),
    nsteps its steps, ls the late_split with per_rank rows."""
    pre = {r["layer_group"]: r["per_rank"] for r in ls["kernel_slopes"]
           if r["kernel"] is None and r["part"] == "(pre-segment)" and "per_rank" in r
           and r["layer_group"] != LATE_STEP_GROUP}
    keys = (("speed equalized", "residual_us"), ("work equalized", "predicted_dev_us"), ("both", "dev_us"))
    out = dict(rule=LATE_RANK_CF_RULE, measured_wait_ms=0.0, launches=0,
               scenarios={k: dict(figure=f, wait_ms=0.0) for k, f in keys})
    for occ, L in sorted(launches.items()):
        pr = pre.get(L["group"])
        if not pr:
            continue
        agents = sorted(pr)
        full = [S for S, _, _ in L["rows"] if all(a in S for a in agents)]
        if not full:
            continue
        n, m = len(full), len(agents)
        w = n / nsteps / 1e3
        xs = []
        for S in full:
            mu = sum(S[a] for a in agents) / m
            xs.append({a: (S[a] - mu) / 1e3 for a in agents})
        out["measured_wait_ms"] += sum(max(x.values()) for x in xs) / n * w
        out["launches"] += n / nsteps
        for k, f in keys:
            v = {a: (pr[a].get(f) or 0.0) * (m - 1) / m for a in agents}
            mv = sum(v.values()) / m
            sh = {a: v[a] - mv for a in agents}
            out["scenarios"][k]["wait_ms"] += sum(max(x[a] - sh[a] for a in agents) for x in xs) / n * w
    for v in out["scenarios"].values():
        v["gain_ms"] = out["measured_wait_ms"] - v["wait_ms"]
    return out


LATE_RANK_GROUPS_RULE = (
    "rank groups (--skew-late-rank-groups NAME=AGENT,...): per part total of the whole step, each group's mean over "
    "its ranks of late_rank_work's mean time, rows and residual, and the last group's mean residual minus the "
    "first's, also as a share of the first group's mean time (e.g. the GPUs of one NUMA node against the other's)")


def late_rank_groups(ls, spec):
    """LATE_RANK_GROUPS_RULE: spec [(group name, [agent names])] over late_split ls's per_rank rows."""
    rows = []
    for r in ls["kernel_slopes"]:
        if r["kernel"] is not None or r["layer_group"] != LATE_STEP_GROUP or "per_rank" not in r:
            continue
        pr = r["per_rank"]
        g = {}
        for name, ags in spec:
            have = [pr[a] for a in ags if a in pr and pr[a].get("residual_us") is not None]
            if not have:
                continue
            n = len(have)
            g[name] = dict(ranks=n, mean_us=sum(v["mean_us"] for v in have) / n, rows=sum(v["rows"] for v in have) / n,
                           residual_us=sum(v["residual_us"] for v in have) / n)
        first, last = spec[0][0], spec[-1][0]
        diff = g[last]["residual_us"] - g[first]["residual_us"] if first in g and last in g else None
        rows.append(dict(part=r["part"], groups=g, last_minus_first_residual_us=diff,
                         last_minus_first_share=(diff / g[first]["mean_us"] if diff is not None and g[first]["mean_us"]
                                                 else None)))
    return dict(rule=LATE_RANK_GROUPS_RULE, groups=[[n, list(a)] for n, a in spec], parts=rows)


def late_rank_work_markdown(ls, groups=(LATE_STEP_GROUP,), kernel_min_us=20.0):
    """Markdown of late_split's per-rank work and residuals (--skew-late-rank-work, LATE_RANK_WORK_RULE)."""
    f = lambda v, nd=1: "-" if v is None else f"{v:.{nd}f}"
    g_ = lambda v, nd=1: "-" if v is None else f"{v:+.{nd}f}"
    L = [f"Per-rank time at equal work ({ls.get('rank_work_rule', LATE_RANK_WORK_RULE)}); "
         f"{ls['step_type_for_slopes']} steps, collective {ls['collective_for_slopes']}:", "",
         "| layer group | part | rank | points | mean us | rows | context k | us per row | us per 1k ctx | dev us | "
         "others' fit predicts us | residual us | residual ms a rank-step |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ls["kernel_slopes"]:
        if r["kernel"] is not None or "per_rank" not in r or (groups and r["layer_group"] not in groups):
            continue   # part totals here; the whole step's kernels in the table below
        for a, v in r["per_rank"].items():
            L.append(f"| {r['layer_group']} | {r['part']} | {a} | {v['points']} | {f(v['mean_us'])} | {f(v['rows'], 2)} | "
                     f"{f(v['context_k'], 1)} | {f(v['us_per_row'], 3)} | {f(v['us_per_1k_tokens'], 4)} | {g_(v['dev_us'])} | "
                     f"{g_(v['predicted_dev_us'])} | {g_(v['residual_us'])} | {g_(v['residual_ms_per_rank_step'], 4)} |")
    kr = [r for r in ls["kernel_slopes"] if r["kernel"] is not None and "per_rank" in r
          and r["layer_group"] == LATE_STEP_GROUP and abs(r["mean_us"]) >= kernel_min_us]
    if kr:
        ags = sorted({a for r in kr for a in r["per_rank"]}, key=lambda a: (len(a), a))
        L += ["", f"Kernels of the whole step (mean at least {kernel_min_us:g} us a rank-step), each rank's residual at "
              "equal work, us a rank-step:", "",
              "| part | kernel | mean us | " + " | ".join(ags) + " |", "|---|---|---|" + "---|" * len(ags)]
        for r in sorted(kr, key=lambda r: (r["part"], -r["mean_us"])):
            L.append(f"| {r['part']} | `{_short(r['kernel'])}` | {r['mean_us']:.1f} | "
                     + " | ".join(g_(r["per_rank"].get(a, {}).get("residual_us")) for a in ags) + " |")
    rg = ls.get("rank_groups")
    if rg:
        names = [n for n, _ in rg["groups"]]
        L += ["", f"Rank groups ({rg['rule']}): " + "; ".join(f"{n} = {', '.join(a)}" for n, a in rg["groups"]), "",
              "| part | " + " | ".join(f"{n} mean us / rows / residual" for n in names)
              + f" | {names[-1]} - {names[0]} residual us (share) |", "|---|" + "---|" * (len(names) + 1)]
        for r in rg["parts"]:
            cells = [("-" if n not in r["groups"] else "%.1f / %.2f / %+.1f" % (
                r["groups"][n]["mean_us"], r["groups"][n]["rows"], r["groups"][n]["residual_us"])) for n in names]
            d, sh = r["last_minus_first_residual_us"], r["last_minus_first_share"]
            L.append(f"| {r['part']} | " + " | ".join(cells) + " | "
                     + ("-" if d is None else f"{d:+.1f} ({sh * 100:+.1f} %)" if sh is not None else f"{d:+.1f}") + " |")
    cf = ls.get("counterfactual")
    if cf:
        L += ["", f"Arrival wait if each rank's pre-segment difference were removed ({cf['rule']}): measured "
              f"{cf['measured_wait_ms']:.3f} ms a rank-step over {cf['launches']:.1f} launches a step", "",
              "| scenario | figure removed | wait ms a rank-step | gain ms a rank-step |", "|---|---|---|---|"]
        for k, v in cf["scenarios"].items():
            L.append(f"| {k} | {v['figure']} | {v['wait_ms']:.3f} | {v['gain_ms']:+.3f} |")
    return L


def late_split_markdown(ls, top=12, slope_top=30):
    """Markdown tables of collective_skew's late_split (--skew-late-split)."""
    f = lambda v, nd=1: "-" if v is None else f"{v:+.{nd}f}"
    L = [f"Late rank's pre-segment against three references ({ls['rule']})", "",
         "Per layer group, us per instance (the rows add up to the sum row; ms a rank-step in the JSON):", "",
         "| step type | collective | layer group | decomposed / per step | row | vs mean | vs median-arrival rank | "
         "vs earliest rank |", "|---|---|---|---|---|---|---|---|"]
    for g in ls["groups"]:
        rr = g["refs"]
        keys = list(rr["mean"]["rows_us_per_instance"])
        for k in [LATE_SUM] + [k for k in keys if k != LATE_SUM]:
            if k != LATE_SUM and max(abs(rr[r]["rows_us_per_instance"].get(k, 0.0)) for r in LATE_REFS) < 0.05:
                continue
            L.append(f"| {g['step_type']} | {g['collective']} | {g['layer_group']} | {g['decomposed_instances']} / "
                     f"{_num(g['per_step_instances'], 1)} | {k} | "
                     + " | ".join(f(rr[r]["rows_us_per_instance"].get(k, 0.0)) for r in LATE_REFS) + " |")
    L += ["", "Cause C (the late rank's extra time in SKEW_CAUSE_C's parts) per layer group, us per instance and ms a "
          "rank-step, against each reference:", "",
          "| step type | collective | layer group | C us vs mean / median / earliest | C ms a rank-step vs mean / median / "
          "earliest | late minus reference start us vs mean / median / earliest |", "|---|---|---|---|---|---|"]
    sums = defaultdict(lambda: defaultdict(float))
    for g in ls["groups"]:
        rr = g["refs"]
        for r in LATE_REFS:
            sums[(g["step_type"], g["collective"])][r] += rr[r]["cause_c_ms_per_rank_step"]
            sums[(g["step_type"], g["collective"])][r + " sum"] += rr[r]["rows_ms_per_rank_step"][LATE_SUM]
        L.append(f"| {g['step_type']} | {g['collective']} | {g['layer_group']} | "
                 + " / ".join(f(rr[r]["cause_c_us_per_instance"]) for r in LATE_REFS) + " | "
                 + " / ".join(f(rr[r]["cause_c_ms_per_rank_step"], 3) for r in LATE_REFS) + " | "
                 + " / ".join(f(rr[r]["rows_us_per_instance"][LATE_SUM]) for r in LATE_REFS) + " |")
    for (t, n), v in sorted(sums.items()):
        L.append(f"| {t} | {n} | **all** | | " + " / ".join(f(v[r], 3) for r in LATE_REFS) + " | "
                 + " / ".join(f(v[r + ' sum'], 3) for r in LATE_REFS) + " (ms a rank-step) |")
    L += ["", "Kernels of the late rank's extra pre-segment per layer group (us per instance; 'idle before' is the GPU "
          "idle before that kernel):", ""]
    for g in ls["groups"]:
        for r in LATE_REFS:
            ks = g["refs"][r]["kernels_us_per_instance"][:top]
            L.append(f"- {g['step_type']} / {g['collective']} / {g['layer_group']}, vs {r}: "
                     + "; ".join(f"`{x['kernel']}` ({x['part']}) {x['us']:+.1f}" for x in ks))
    L += ["", "Per launch of the step, us per instance: the late rank's start minus the reference's, cause C, and the "
          "three largest rows against the median-arrival rank:", "",
          "| step type | collective | launch | layer | group | decomposed | late - ref start vs mean / median / earliest | "
          "C vs mean / median / earliest | top rows vs median | most often late |", "|---|---|---|---|---|---|---|---|---|---|"]
    for b in ls["launches"]:
        rr = b["refs"]
        tops = [(k, v) for k, v in rr["median"]["rows_us_per_instance"].items() if k != LATE_SUM][:3]
        late = max(b["late_rank"].items(), key=lambda kv: kv[1])
        L.append(f"| {b['step_type']} | {b['collective']} | {b['launch']} | {b['layer']} | {b['layer_group']} | "
                 f"{b['decomposed_instances']} | "
                 + " / ".join(f(rr[r]["rows_us_per_instance"][LATE_SUM]) for r in LATE_REFS) + " | "
                 + " / ".join(f(rr[r]["cause_c_us_per_instance"]) for r in LATE_REFS) + " | "
                 + "; ".join(f"{k} {v:+.1f}" for k, v in tops)
                 + f" | {late[0].replace('Agent ', 'A')} ({late[1] / b['decomposed_instances']:.2f}) |")
    L += ["", f"Cross-rank slopes of the pre-segment time on rows and context ({ls['step_type_for_slopes']} steps, "
          f"collective {ls['collective_for_slopes']}): mean us (per instance; a rank-step for the whole step), us per "
          "extra row and per 1k extra context tokens (Pearson r), the plane on both, and ms a rank-step per extra row:", "",
          "| layer group | part | kernel | steps | mean us | us per row (r) | us per 1k ctx (r) | plane us per row / per 1k "
          "| ms a rank-step per row (alone / plane) |", "|---|---|---|---|---|---|---|---|---|"]
    shown = defaultdict(int)
    for r in ls["kernel_slopes"]:
        lim = slope_top if r["layer_group"] == LATE_STEP_GROUP else 8
        if r["kernel"] is not None:
            if shown[r["layer_group"]] >= lim:
                continue
            shown[r["layer_group"]] += 1
        ro, cx, pl = r["rows"], r["context"], r["plane"]
        kern = "(part total)" if r["kernel"] is None else "`" + _short(r["kernel"]) + "`"
        pls = "-" if pl is None else "%.3f / %.5f" % (pl["us_per_row"], pl["us_per_1k_tokens"])
        plm = "-" if pl is None else "%.5f" % pl["ms_per_rank_step_per_row"]
        L.append(f"| {r['layer_group']} | {r['part']} | {kern} | {r['steps']} | {r['mean_us']:.1f} | "
                 f"{_dash(ro['us_per_row'], 3)} ({_dash(ro['pearson'], 2)}) | "
                 f"{_dash(cx['us_per_1k_tokens'], 5)} ({_dash(cx['pearson'], 2)}) | {pls} | "
                 f"{_dash(ro['ms_per_rank_step_per_row'], 5)} / {plm} |")
    return L


def collective_skew(paths, spec, collectives=None, anchor=None, window_gap_s=1.0, min_steps=3,
                    clock_offset=None, rounds_log=None, tol_us=50.0, windows=None, log_lag=0, agent_ranks=None,
                    verify_rows=6, chunk=None, pad_ladder=None, rows_spread=False, static_split=False, loads=None,
                    launch_layers=False, late_split=False, arrival_ranks=False, late_rank_work=False):
    """--collective-skew: the arrival skew of collective launches across the DP ranks' traces (see the module doc).
    collectives: ("NAME=REGEX", ...), replacing the default Petit and map-specific selectors.
    Pairs each rank's launch with the other ranks' launch it overlaps in time (a
    collective that synchronises the ranks holds all of them at once; tol_us widens each interval for the GPUs' clock
    error), then per instance: arrival skew (last start - first start), each rank's wait for the last arriver (last
    start - own start), its time after the last arrival (own end - last start), split_collective_wait's peer wait
    (own duration - shortest duration) = arrival wait + (time after last arrival - shortest duration; for an instance
    whose launches all match the parts file's "collective_per_rank_end", PER_RANK_END_RULE, the arrival wait, at most
    the duration, with the rest per group as per_rank_end's own_part_excess; the keys peer_wait_min_duration hold this
    peer wait), and the last
    arriver's pre-segment (its time since its previous collective ended) against the ranks' mean, by part, idle (no
    kernel: host launch gaps) and overlap, which add up to the mean arrival wait exactly. Sums them per (step type,
    collective, layer group) as ms per rank-step. With rounds_log (TokenSpeed) each rank's step is joined to its
    batch line (log_lag lines before the one written last before the step's GPU start; agent_ranks maps agents to DP
    ranks, default sorted order) and the late rank's lateness is set against its decode requests, prompt tokens and
    the extend chunk's position in its request (_skew_log_lines; chunk: the chunked-prefill size). pad_ladder (the
    decode graphs' capture sizes, ascending) adds dp_padding (_dp_padding_summary): per decode-only step the ranks'
    traced decode requests, their maximum rounded up to the next capture size (the batch a padded graph replay feeds
    every rank's MoE), the filler requests that adds, and the step's mean arrival wait per instance against them.
    rows_spread (--skew-rows) adds rows_spread (_rows_spread_summary): per default-type step the ranks' traced decode requests
    (and, with rounds_log, their contexts: #running-req x avg_seq_len of the joined Decode line) against the first
    collective's arrival wait and the late rank's extra pre-segment time in SKEW_CAUSE_C's parts (cause C's per-step
    form), which rank is late and how often the same rank stays late or holds the most requests.
    static_split (--skew-static) adds static_dynamic (_static_dynamic_summary, STATIC_DYNAMIC_RULE): per launch the
    ranks' start and end lateness split into a static part (each rank's mean lateness at that launch, what a static
    placement can remove) and a dynamic part, the start and end spread and the last arriver's duration; loads (with
    it: {layer: [per-rank load]}) fits them on the placement's rank loads.
    late_split (--skew-late-split) adds late_split (_late_split_summary, LATE_SPLIT_RULE): the last arriver's
    pre-segment against three references (the ranks' mean, the median-arrival rank and the earliest rank) by part,
    idle, overlap and kernel, per layer group and per launch of the step, and per kernel of the first collective's
    default-type steps the cross-rank slope of its pre-segment time on the ranks' rows and contexts."""
    agents = load_rocprof(paths)
    # pass 1, typed_steps: every rank's windows and steps, parted and typed, jointly over the ranks by the parts file
    typed, anchor, _ = typed_steps(agents, spec, anchor, window_gap_s, min_steps, "--collective-skew", windows)
    positional = parts_classifier(spec) in ("position", "hybrid")
    tdefault = spec.get("step_type_default", "decode-only")
    chain_ends = SKEW_DEFAULT if collectives is None else collectives
    if collectives is None:
        fused = _fused_exchanges(spec, (k for ks in agents.values() for k in ks))
        collectives = tuple(f"{name}={rx.pattern}" for name, rx in fused.items()) + SKEW_DEFAULT
    colls = [(c.split("=", 1)[0], re.compile(c.split("=", 1)[1])) for c in collectives]
    own_end_rx = re.compile(spec["collective_per_rank_end"]) if spec.get("collective_per_rank_end") else None
    tol = tol_us * 1e3
    names = sorted(agents)
    ranks = agent_ranks or {a: i for i, a in enumerate(names)}
    lines = _skew_log_lines(rounds_log, chunk) if rounds_log else None
    line_ts = {r: [e["ts"] for e in v] for r, v in lines.items()} if lines else None
    per = defaultdict(dict)
    for agent, wi, _, _, typed_ss in typed:
        ss, flat = [], []
        for si, t in enumerate(typed_ss):
            st = dict(start=t["start"], wall=t["wall"], type=t["type"], shape=t["shape"])
            if lines is not None and clock_offset is not None:
                q = ranks.get(agent)
                ts = line_ts.get(q, [])
                j = bisect.bisect_right(ts, st["start"] / 1e9 + clock_offset) - 1 - log_lag
                st["line"] = _skew_line_work(lines[q][j], verify_rows) if 0 <= j < len(ts) else None
            st["joint_type"] = t["joint_type"]
            ss.append(st)
            occ = defaultdict(int)
            for r, k in zip(t["rows"], t["ks"]):
                c = next((n for n, rx in colls if rx.search(k["kernel"])), None)
                if r["component"] == "unresolved" or r.get("layer_ambiguous"):
                    c = None
                flat.append(dict(start=k["start"], end=k["end"], part=r["part"], layer=r.get("layer", -1), step=si,
                                 kernel=k["kernel"],
                                 coll=c, occ=occ[c] if c else None, stream=k.get("stream", "")))
                if c:
                    occ[c] += 1
        per[wi][agent] = dict(steps=ss, ks=flat)
    groups, by_launch = {}, {}
    stepdur = defaultdict(lambda: [0.0, 0.0, 0])   # (type, collective, group, window, step) -> duration, tail, n
    step_wall = defaultdict(dict)   # step type -> (window, reference step) -> wall ns
    chain = defaultdict(dict)   # (window, step, launch) -> {collective: (first start, last start, last end, ...)}
    steps_seen = defaultdict(set)
    lateness = defaultdict(lambda: defaultdict(list))   # (type, coll) -> (wi, ref step) -> [(agent, S - mean S)]
    log_check, kind_check = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    rowstep = {}   # --skew-rows: (window, reference step) -> the first collective's per-step sums
    sdi = {}   # --skew-static: (type, collective) -> launch -> dict(layer, group, rows=[(S, E, late agent)])
    lsplit = {}   # --skew-late-split: (type, collective, "group"|"launch", key) -> sums against each reference
    kslope = {}   # --skew-late-split: (window, reference step, layer group) -> each rank's pre-segment per kernel
    for wi, d in sorted(per.items()):
        ags = sorted(d)
        if len(ags) < 2:
            continue
        ref = ags[0]
        prev_coll = {}
        for a in ags:
            last, pc = None, []
            for i, k in enumerate(d[a]["ks"]):
                pc.append(last)
                if k["coll"]:
                    last = i
            prev_coll[a] = pc
        if lines is not None:
            for a in ags:
                for s in d[a]["steps"]:
                    ln = s.get("line")
                    kind_check[a][0] += 1
                    kind_check[a][1] += int(bool(ln) and (ln["kind"] == "Decode") == (s["type"] == tdefault))
                    dr = s["shape"].get("decode_requests")
                    if ln and s["type"] == tdefault and dr is not None and ln["kind"] == "Decode":
                        log_check[a][0] += 1
                        log_check[a][1] += int(abs(ln["decode"] - dr) < 0.5)
        for name, _ in colls:
            idx = {a: [i for i, k in enumerate(d[a]["ks"]) if k["coll"] == name] for a in ags}
            spans = {a: [(d[a]["ks"][i]["start"], d[a]["ks"][i]["end"]) for i in idx[a]] for a in ags}
            for pos in _pair_launches(spans, tol):
                mem = {a: idx[a][p] for a, p in pos.items()}
                c = d[ref]["ks"][mem[ref]]
                K = {a: d[a]["ks"][x] for a, x in mem.items()}
                S = {a: k["start"] for a, k in K.items()}
                E = {a: k["end"] for a, k in K.items()}
                late, early = max(ags, key=lambda a: S[a]), min(ags, key=lambda a: S[a])
                sL = S[late]
                dur = {a: E[a] - S[a] for a in ags}
                mind = min(dur.values())
                n = len(ags)
                mean = lambda f: sum(f(a) for a in ags) / n
                step = d[ref]["steps"][c["step"]]
                t = step.get("joint_type", step["type"])
                grp = _skew_layer_group(c["layer"], c["occ"], positional)
                steps_seen[(t, name)].add((wi, c["step"]))
                step_wall[t][(wi, c["step"])] = step["wall"]
                # the pre-segment of every rank since its previous collective ended
                seg = {}
                for a in ags:
                    x = mem[a]
                    p = prev_coll[a][x]
                    P = d[a]["ks"][p]["end"] if p is not None else None
                    if P is None or P > S[a]:
                        seg = None
                        break
                    parts, syms, iv = defaultdict(float), defaultdict(float), []
                    main = K[a]["stream"]
                    last_end = P
                    for y in range(p + 1, x):
                        k = d[a]["ks"][y]
                        lo, hi = max(k["start"], P), min(k["end"], S[a])
                        if hi <= lo:
                            continue
                        if lo > last_end:   # the GPU idle before this kernel (its launch came late)
                            syms[("idle before", k["part"] + ": " + re.sub(r"\(.*", "", k["kernel"])[:60]
                                  + (" (step anchor)" if y and d[a]["ks"][y - 1]["step"] != k["step"] else ""))] += lo - last_end
                        last_end = max(last_end, hi)
                        parts[k["part"] if k["stream"] == main else k["part"] + " (other stream)"] += hi - lo
                        syms[(k["part"], re.sub(r"\(.*", "", k["kernel"])[:60])] += hi - lo
                        iv.append(dict(start=lo, end=hi))
                    if S[a] > last_end:
                        syms[("idle before", name)] += S[a] - last_end
                    busy = busy_union_ns(iv)
                    seg[a] = dict(P=P, parts=parts, syms=syms, idle=(S[a] - P) - busy, overlap=sum(parts.values()) - busy)
                g = groups.setdefault((t, name, grp), dict(
                    instances=0, dur=0.0, peer_wait=0.0, arrival_wait=0.0, tail=0.0, late_dur=0.0, span_aligned=0.0,
                    skew=[], sync_gap=[],
                    late=defaultdict(int), decomp=defaultdict(float), decomp_n=0, decomp_syms=defaultdict(float)))
                g["instances"] += 1
                g["dur"] += mean(lambda a: dur[a])
                # PER_RANK_END_RULE: a launch that ends per rank waits for its peers only until the last one arrives
                own_end = own_end_rx is not None and all(own_end_rx.search(K[a]["kernel"]) for a in ags)
                pw = mean(lambda a: min(sL - S[a], dur[a])) if own_end else mean(lambda a: dur[a] - mind)
                g["peer_wait"] += pw
                if own_end:
                    g["own_end_instances"] = g.get("own_end_instances", 0) + 1
                    g["own_part_excess"] = g.get("own_part_excess", 0.0) + mean(lambda a: dur[a] - mind) - pw
                aw = mean(lambda a: sL - S[a])
                g["arrival_wait"] += aw
                g["tail"] += mean(lambda a: E[a] - sL)
                g["late_dur"] += dur[late]
                g["span_aligned"] += max(E.values()) - sL
                # A fused exchange has no second launch. Never pair target and draft by ordinal.
                if not (spec.get("fused_ep8") and _is_fused(c["kernel"])):
                    chain[(wi, c["step"], c["occ"])][name] = (S[early], sL, max(E.values()), t, grp, n * aw)
                g["skew"].append(sL - S[early])
                g["sync_gap"].append(min(E.values()) - sL)
                g["late"][late] += 1
                b = by_launch.setdefault((t, name, c["occ"]), dict(instances=0, arrival_wait=0.0, peer_wait=0.0,
                                                                     late=defaultdict(int), layer=c["layer"]))
                b["instances"] += 1
                b["arrival_wait"] += mean(lambda a: sL - S[a])
                b["peer_wait"] += pw
                b["late"][late] += 1
                if seg:
                    g["decomp_n"] += 1
                    dd = g["decomp"]
                    dd["previous collective ends later"] += seg[late]["P"] - mean(lambda a: seg[a]["P"])
                    dd["idle (no kernel: host launch gaps)"] += seg[late]["idle"] - mean(lambda a: seg[a]["idle"])
                    dd["overlap of concurrent kernels (minus)"] -= seg[late]["overlap"] - mean(lambda a: seg[a]["overlap"])
                    for part in set().union(*(seg[a]["parts"] for a in ags)):
                        dd[part] += seg[late]["parts"].get(part, 0.0) - mean(lambda a: seg[a]["parts"].get(part, 0.0))
                    dd["(sum = mean arrival wait)"] += aw
                    for key in set().union(*(seg[a]["syms"] for a in ags)):
                        g["decomp_syms"][key] += seg[late]["syms"].get(key, 0.0) - mean(lambda a: seg[a]["syms"].get(key, 0.0))
                if rows_spread and name == colls[0][0]:
                    rs = rowstep.setdefault((wi, c["step"]), dict(type=t, aw=0.0, c=0.0, n=0, cn=0, late=defaultdict(int)))
                    rs["aw"] += aw
                    rs["n"] += 1
                    rs["late"][late] += 1
                    if seg:
                        rs["cn"] += 1
                        rs["c"] += sum(seg[late]["parts"].get(p_, 0.0) - mean(lambda a: seg[a]["parts"].get(p_, 0.0))
                                       for p_ in SKEW_CAUSE_C)
                if late_split and seg:
                    _late_split_add(lsplit, kslope, seg, S, sL, late, ags, t, name, grp, c, wi,
                                    t == tdefault and name == colls[0][0])
                if static_split:
                    sdi.setdefault((t, name), {}).setdefault(c["occ"], dict(layer=c["layer"], group=grp, rows=[]))[
                        "rows"].append((S, E, late))
                ms = mean(lambda a: S[a])
                lateness[(t, name, grp)][(wi, c["step"])].append({a: S[a] - ms for a in ags})
                sd = stepdur[(t, name, grp, wi, c["step"])]
                sd[0] += mean(lambda a: dur[a])
                sd[1] += mean(lambda a: E[a] - sL)
                sd[2] += 1
    # per step: each rank's mean lateness against its work (trace decode requests; log decode requests, prompt tokens)
    work_rel = {}
    pads = defaultdict(list)
    for (t, name, grp), bystep in sorted(lateness.items()):
        xs = defaultdict(list)
        late_is_max = defaultdict(lambda: [0, 0])
        spread = defaultdict(list)
        for (wi, si), insts in bystep.items():
            d = per[wi]
            ags = sorted(d)
            lat = {a: sum(x[a] for x in insts) / len(insts) for a in ags}
            st = _rank_steps_at(d, ags, si)  # each rank's own step that opens with the reference's
            if len(st) < len(ags):
                continue
            for key, get in (("trace decode requests", lambda s: s["shape"].get("decode_requests")),
                             ("log decode requests", lambda s: (s.get("line") or {}).get("decode")),
                             ("log prompt tokens", lambda s: (s.get("line") or {}).get("prompt")),
                             ("log prefill position (k tokens)",
                              lambda s: None if (s.get("line") or {}).get("prefill_pos") is None
                              else s["line"]["prefill_pos"] / 1e3),
                             ("log cached tokens of a new request (k tokens)",
                              lambda s: None if (s.get("line") or {}).get("cached") is None or s["line"]["kind"] == "Decode"
                              else s["line"]["cached"] / 1e3)):
                w = {a: get(st[a]) for a in ags}
                if any(v is None for v in w.values()):
                    continue
                mw = sum(w.values()) / len(ags)
                for a in ags:
                    xs[key].append((w[a] - mw, lat[a] / 1e3))
                spread[key].append(max(w.values()) - min(w.values()))
                top = max(ags, key=lambda a: w[a])
                lt = max(ags, key=lambda a: lat[a])
                late_is_max[key][0] += 1
                late_is_max[key][1] += int(w[lt] == w[top])
            if pad_ladder and t == tdefault:
                live = [st[a]["shape"].get("decode_requests") for a in ags]
                if None not in live:
                    mx = max(live)
                    padded = next((b for b in sorted(pad_ladder) if b >= mx), None)
                    aw = sum(max(x.values()) for x in insts) / len(insts) / 1e3
                    sd = stepdur.get((t, name, grp, wi, si))
                    pads[(t, name, grp)].append((padded, live, aw, sd[0] / sd[2] / 1e3 if sd else None,
                                                 sd[1] / sd[2] / 1e3 if sd else None))
        rel = {}
        for key, v in xs.items():
            r, slope = _pearson([x for x, _ in v], [y for _, y in v])
            sp = sorted(spread[key])
            rel[key] = dict(points=len(v), pearson=r, us_lateness_per_unit=slope, steps=late_is_max[key][0],
                            latest_rank_has_most=late_is_max[key][1],
                            max_minus_min_mean=sum(sp) / len(sp) if sp else None,
                            max_minus_min_p50=sp[len(sp) // 2] if sp else None)
        work_rel[f"{t} | {name} | {grp}"] = rel
    out = []
    for (t, name, grp), g in sorted(groups.items()):
        nsteps = len(steps_seen[(t, name)])
        sk = sorted(g["skew"])
        sg = sorted(g["sync_gap"])
        pct = lambda v, q: v[min(len(v) - 1, int(q * (len(v) - 1)))] / 1e3 if v else None
        per_step = lambda v: v / 1e6 / nsteps if nsteps else None
        dn = g["decomp_n"] or 1
        out.append(dict(step_type=t, collective=name, layer_group=grp, instances=g["instances"], steps=nsteps,
                        per_step_instances=g["instances"] / nsteps if nsteps else None,
                        ms_per_rank_step=dict(duration=per_step(g["dur"]), peer_wait_min_duration=per_step(g["peer_wait"]),
                                              arrival_wait=per_step(g["arrival_wait"]),
                                              after_last_arrival=per_step(g["tail"]),
                                              peer_wait_after_arrival=per_step(g["peer_wait"] - g["arrival_wait"])),
                        us_per_instance=dict(duration=g["dur"] / g["instances"] / 1e3,
                                             arrival_wait=g["arrival_wait"] / g["instances"] / 1e3,
                                             peer_wait_min_duration=g["peer_wait"] / g["instances"] / 1e3,
                                             after_last_arrival=g["tail"] / g["instances"] / 1e3,
                                             last_arriver_duration=g["late_dur"] / g["instances"] / 1e3,
                                             last_arrival_to_last_end=g["span_aligned"] / g["instances"] / 1e3),
                        skew_us=dict(p10=pct(sk, 0.1), p50=pct(sk, 0.5), p90=pct(sk, 0.9), max=pct(sk, 1.0),
                                     mean=sum(sk) / len(sk) / 1e3),
                        sync_gap_us=dict(p1=pct(sg, 0.01), p50=pct(sg, 0.5), negative_share=sum(x < 0 for x in sg) / len(sg)),
                        late_rank=dict(sorted(g["late"].items())),
                        late_decomposition_us_per_instance={k: v / dn / 1e3 for k, v in
                                                            sorted(g["decomp"].items(), key=lambda kv: -abs(kv[1]))},
                        late_symbols_us_per_instance=[dict(part=k[0], kernel=k[1], us=v / dn / 1e3) for k, v in
                                                      sorted(g["decomp_syms"].items(), key=lambda kv: -abs(kv[1]))[:8]],
                        decomposed_instances=g["decomp_n"]))
        if g.get("own_end_instances"):   # only then: a result without per-rank-ending launches stays key for key
            out[-1]["per_rank_end"] = dict(instances=g["own_end_instances"],
                                           own_part_excess_ms_per_rank_step=per_step(g["own_part_excess"]),
                                           own_part_excess_us_per_instance=g["own_part_excess"] / g["own_end_instances"] / 1e3)
    # the chain from the first collective's last arrival to the last collective's last end, per layer launch (e.g.
    # Petit's Stage1 .. Combine: the whole MoE exchange of the layer once every rank has arrived)
    first, last = chain_ends[0].split("=", 1)[0], chain_ends[-1].split("=", 1)[0]
    ch = {}
    for key, v in chain.items():
        if first in v and last in v:
            s0, sl, _, t, grp, _ = v[first]
            e1 = v[last][2]
            c = ch.setdefault((t, grp), dict(instances=0, aligned=0.0, whole=0.0))
            c["instances"] += 1
            c["aligned"] += e1 - sl
            c["whole"] += e1 - s0
    chains = [dict(step_type=t, layer_group=grp, first=first, last=last, instances=c["instances"],
                   last_arrival_to_last_end_us=c["aligned"] / c["instances"] / 1e3,
                   first_arrival_to_last_end_us=c["whole"] / c["instances"] / 1e3) for (t, grp), c in sorted(ch.items())]
    # causes: per step type, the peer wait (min-duration split) of every collective as ms per rank-step, split into the
    # last arriver's pre-segment rows (scaled from the decomposed instances to all) and the after-arrival excess
    causes = {}
    for t, walls in sorted(step_wall.items()):
        nst = len(walls)
        rows = defaultdict(float)
        for (tt, name, grp), g in groups.items():
            if tt != t:
                continue
            k = g["instances"] / g["decomp_n"] if g["decomp_n"] else 0.0
            for row, v in g["decomp"].items():
                if row != "(sum = mean arrival wait)":
                    rows[(name, row)] += v * k / 1e6 / nst
            if not g["decomp_n"]:
                rows[(name, "arrival wait (no pre-segment)")] += g["arrival_wait"] / 1e6 / nst
            rows[(name, "after-arrival excess (peer wait minus arrival wait)")] += (g["peer_wait"] - g["arrival_wait"]) / 1e6 / nst
        per_coll = {}
        for (tt, name, grp), g in groups.items():
            if tt == t:
                x = per_coll.setdefault(name, dict(duration=0.0, peer_wait=0.0, arrival_wait=0.0, last_arriver_duration=0.0,
                                                   last_arrival_to_last_end=0.0, launches=0.0))
                for k, v in (("duration", g["dur"]), ("peer_wait", g["peer_wait"]), ("arrival_wait", g["arrival_wait"]),
                             ("last_arriver_duration", g["late_dur"]), ("last_arrival_to_last_end", g["span_aligned"])):
                    x[k] += v / 1e6 / nst
                x["launches"] += g["instances"] / nst
                if g.get("own_end_instances"):
                    x["own_part_excess"] = x.get("own_part_excess", 0.0) + g["own_part_excess"] / 1e6 / nst
        causes[t] = dict(steps=nst, wall_ms_per_step=sum(walls.values()) / nst / 1e6, collectives_ms_per_step=per_coll,
                         peer_wait_ms_per_step=sum(g["peer_wait"] for (tt, _, _), g in groups.items() if tt == t) / 1e6 / nst,
                         rows=[dict(collective=n, cause=r, ms_per_step=v) for (n, r), v in
                               sorted(rows.items(), key=lambda kv: -abs(kv[1]))])
    launches = []
    for (t, name, occ), b in sorted(by_launch.items()):
        top = max(b["late"].items(), key=lambda kv: kv[1])
        launches.append(dict(step_type=t, collective=name, launch=occ, layer=b["layer"], instances=b["instances"],
                             arrival_wait_us=b["arrival_wait"] / b["instances"] / 1e3,
                             peer_wait_min_duration_us=b["peer_wait"] / b["instances"] / 1e3,
                             most_often_late=top[0], most_often_late_share=top[1] / b["instances"],
                             late_rank=dict(sorted(b["late"].items()))))
    res = dict(groups=out, causes=causes, chains=chains, launches=launches, work_vs_lateness=work_rel)
    if pad_ladder:  # only then: a result without --pad-ladder stays the one it was, key for key
        res.update(dp_padding=[dict(step_type=t, collective=name, layer_group=grp, **_dp_padding_summary(v))
                               for (t, name, grp), v in sorted(pads.items())], pad_ladder=sorted(pad_ladder))
    if rows_spread:   # only then: a result without --skew-rows stays the one it was, key for key
        res["rows_spread"] = _rows_spread_summary(rowstep, per, tdefault, colls[0][0])
    if static_split:   # only then: a result without --skew-static stays the one it was, key for key
        res["static_dynamic"] = _static_dynamic_summary(sdi, steps_seen, loads, ranks, launch_layers, arrival_ranks)
    if late_split:   # only then: a result without --skew-late-split stays the one it was, key for key
        res["late_split"] = _late_split_summary(lsplit, kslope, per, groups, by_launch, steps_seen, tdefault,
                                                colls[0][0], rank_work=late_rank_work)
        if late_rank_work and static_split and (tdefault, colls[0][0]) in sdi:
            res["late_split"]["counterfactual"] = _late_rank_counterfactual(
                sdi[(tdefault, colls[0][0])], len(steps_seen[(tdefault, colls[0][0])]) or 1, res["late_split"])
    res.update(agents={a: ranks.get(a) for a in names},
               log_lag=log_lag if lines is not None else None,
               log_check={a: dict(decode_steps=log_check[a][0], log_running_equals_trace_batch=log_check[a][1],
                                  steps=v[0], line_kind_matches_step_type=v[1]) for a, v in sorted(kind_check.items())},
               collectives=list(collectives), tol_us=tol_us)
    return res


def skew_markdown(res):
    """Markdown tables of collective_skew's result."""
    out = ["| step type | collective | layer group | instances | per step | duration ms/rank-step | peer wait (min-duration "
           "split) ms | arrival wait ms | after-arrival excess ms | skew us p10/p50/p90/max | sync gap us p1/p50 (neg share) "
           "| late rank (count) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        m, s, y = g["ms_per_rank_step"], g["skew_us"], g["sync_gap_us"]
        late = ", ".join(f"{a.replace('Agent ', 'A')}:{n}" for a, n in g["late_rank"].items())
        out.append(f"| {g['step_type']} | {g['collective']} | {g['layer_group']} | {g['instances']} | "
                   f"{_num(g['per_step_instances'], 1)} | {_num(m['duration'])} | {_num(m['peer_wait_min_duration'])} | "
                   f"{_num(m['arrival_wait'])} | {_num(m['peer_wait_after_arrival'])} | {_num(s['p10'], 0)}/{_num(s['p50'], 0)}/"
                   f"{_num(s['p90'], 0)}/{_num(s['max'], 0)} | {_num(y['p1'], 1)}/{_num(y['p50'], 1)} ({_num(y['negative_share'], 3)}) | {late} |")
    own = [g for g in res["groups"] if g.get("per_rank_end")]
    if own:   # only then: the tables of a result without per-rank-ending launches are unchanged line for line
        out += ["", "Per-rank-ending launches (the parts file's collective_per_rank_end): their peer wait is the arrival wait "
                "(at most the launch's duration), and the after-arrival excess the min-duration split would add stays in "
                "the launch's own part, not peer wait:", "",
                "| step type | collective | layer group | per-rank-ending instances | excess to own part ms/rank-step | "
                "us per instance |", "|---|---|---|---|---|---|"]
        for g in own:
            x = g["per_rank_end"]
            out.append(f"| {g['step_type']} | {g['collective']} | {g['layer_group']} | {x['instances']} | "
                       f"{_num(x['own_part_excess_ms_per_rank_step'])} | {x['own_part_excess_us_per_instance']:.1f} |")
    if res.get("causes"):
        tot_wall = sum(c["steps"] * c["wall_ms_per_step"] for c in res["causes"].values())
        out += ["", "Peer wait (min-duration split) by cause, ms per rank-step and share of the traced steps' rank time "
                f"(steps x wall over the step types: {tot_wall:,.1f} ms per rank):", "",
                "| step type (steps, wall ms) | collective | cause | ms per step | share of rank time |", "|---|---|---|---|---|"]
        for t, c in res["causes"].items():
            lab = f"{t} ({c['steps']}, {c['wall_ms_per_step']:.2f})"
            out.append(f"| {lab} | all | **peer wait** | **{c['peer_wait_ms_per_step']:.3f}** | "
                       f"**{c['steps'] * c['peer_wait_ms_per_step'] / tot_wall:.4f}** |")
            for r in c["rows"]:
                if abs(r["ms_per_step"]) >= 0.0005:
                    out.append(f"| {lab} | {r['collective']} | {r['cause']} | {r['ms_per_step']:.3f} | "
                               f"{c['steps'] * r['ms_per_step'] / tot_wall:.4f} |")
    if res.get("causes"):
        out += ["", "Per collective, ms per rank-step (launches per step): duration, peer wait, arrival wait, the last "
                "arriver's duration (the collective with aligned arrivals) and last arrival to last end:", "",
                "| step type | collective | launches | duration | peer wait | arrival wait | last arriver's duration | "
                "last arrival to last end |", "|---|---|---|---|---|---|---|---|"]
        for t, c in res["causes"].items():
            for n, x in sorted(c["collectives_ms_per_step"].items()):
                out.append(f"| {t} | {n} | {x['launches']:.1f} | {x['duration']:.3f} | {x['peer_wait']:.3f} | "
                           f"{x['arrival_wait']:.3f} | {x['last_arriver_duration']:.3f} | {x['last_arrival_to_last_end']:.3f} |")
        moved = [(t, n, x["own_part_excess"]) for t, c in res["causes"].items()
                 for n, x in sorted(c["collectives_ms_per_step"].items()) if "own_part_excess" in x]
        if moved:
            out += ["", "Of those durations, booked to the per-rank-ending launch's own part instead of peer wait (its "
                    "after-arrival excess), ms per rank-step: " + "; ".join(f"{t} {n} {v:.3f}" for t, n, v in moved)]
    out += ["", "Per instance (us, mean over the ranks): duration, arrival wait, peer wait (min-duration split), time after "
            "the last arrival, and the last arriver's own duration (the collective with aligned arrivals):", "",
            "| step type | collective | layer group | duration | arrival wait | peer wait | after last arrival | last arriver's duration "
            "| last arrival to last end |", "|---|---|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        u = g["us_per_instance"]
        out.append(f"| {g['step_type']} | {g['collective']} | {g['layer_group']} | {u['duration']:.1f} | "
                   f"{u['arrival_wait']:.1f} | {u['peer_wait_min_duration']:.1f} | {u['after_last_arrival']:.1f} | "
                   f"{u['last_arriver_duration']:.1f} | {u['last_arrival_to_last_end']:.1f} |")
    if res.get("chains"):
        out += ["", "Per layer launch, from the first collective's arrivals to the last collective's last end (us):", "",
                "| step type | layer group | chain | instances | last arrival to last end | first arrival to last end |",
                "|---|---|---|---|---|---|"]
        for c in res["chains"]:
            out.append(f"| {c['step_type']} | {c['layer_group']} | {c['first']} .. {c['last']} | {c['instances']} | "
                       f"{c['last_arrival_to_last_end_us']:.1f} | {c['first_arrival_to_last_end_us']:.1f} |")
    out += ["", "Late rank's pre-segment minus the ranks' mean (us per instance; the rows add up to the mean arrival wait):", ""]
    for g in res["groups"]:
        top = list(g["late_decomposition_us_per_instance"].items())[:10]
        out.append(f"- {g['step_type']} / {g['collective']} / {g['layer_group']} ({g['decomposed_instances']} instances): "
                   + "; ".join(f"{k} {v:+.1f}" for k, v in top))
        out.append("  - by kernel: " + "; ".join(f"`{x['kernel']}` ({x['part']}) {x['us']:+.1f}"
                                                for x in g.get("late_symbols_us_per_instance", [])[:5]))
    out += ["", "Each rank's mean lateness at the collective (own start minus the ranks' mean start, per step and layer group) "
            "against its work in the step (minus the ranks' mean):", "",
            "| step type, collective, layer group | work | points | Pearson r | us lateness per unit | steps | latest rank has the most "
            "| work max - min over the ranks, mean / p50 |", "|---|---|---|---|---|---|---|---|"]
    for k, rel in res["work_vs_lateness"].items():
        for w, v in rel.items():
            out.append(f"| {k} | {w} | {v['points']} | {_num(v['pearson'])} | {_num(v['us_lateness_per_unit'], 2)} | "
                       f"{v['steps']} | {v['latest_rank_has_most']} | {_num(v.get('max_minus_min_mean'), 1)} / "
                       f"{_num(v.get('max_minus_min_p50'), 1)} |")
    if res.get("launches"):
        out += ["", "Per launch of the step (launch i = the step's i-th launch of the collective; layer = target layer, -1 "
                "outside): mean wait per rank (us) and the rank most often last", "",
                "| step type | collective | launch | layer | instances | arrival wait us | peer wait us | most often late (share) |",
                "|---|---|---|---|---|---|---|---|"]
        for b in res["launches"]:
            out.append(f"| {b['step_type']} | {b['collective']} | {b['launch']} | {b['layer']} | {b['instances']} | "
                       f"{b['arrival_wait_us']:.1f} | {b['peer_wait_min_duration_us']:.1f} | "
                       f"{b['most_often_late'].replace('Agent ', 'A')} ({b['most_often_late_share']:.2f}) |")
    if res.get("log_check"):
        out += ["", "Log join check (decode-only steps whose joined line is a Decode line with #running-req equal to the "
                f"trace's batch, log lag {res['log_lag']}): "
                + ", ".join(f"{a}: {v['log_running_equals_trace_batch']}/{v['decode_steps']}" for a, v in sorted(res["log_check"].items()))
                + "; steps whose line is a Decode line exactly when the step is the default type: "
                + ", ".join(f"{a}: {v['line_kind_matches_step_type']}/{v['steps']}" for a, v in sorted(res["log_check"].items()))]
    return out


TRACED_RANKS_RULE = ("traced ranks: when the rounds log has DP ranks whose kernel traces are missing, each window's AgentX "
                     "output tokens are scaled by the traced DP ranks' share of the Decode lines' committed tokens "
                     "(decode_generated_tokens) and the computed prefill tokens are the traced DP ranks' only; agents "
                     "map to DP ranks by the reduction's agent_ranks (--agent-ranks), else in sorted order")


def _traced_dp_ranks(res, sel):
    """The DP ranks (rounds keys, strings) whose kernel traces the windows sel hold, when the rounds log names DP ranks
    that are not traced (TRACED_RANKS_RULE); None when every logged DP rank is traced or no rounds were read."""
    logged = {str(q) for w in sel for q in (w.get("rounds") or {})}
    if not logged:
        return None
    amap = res.get("agent_ranks") or {a: i for i, a in enumerate(sorted({w["agent"] for w in res.get("windows") or sel}))}
    traced = {str(amap[w["agent"]]) for w in sel if w["agent"] in amap}
    return None if logged <= traced else traced & logged


def _traced_decode_share(rounds, traced):
    """The traced DP ranks' share of a window's Decode-line committed tokens (TRACED_RANKS_RULE); by rank count when
    the window's Decode lines committed none."""
    tot = sum((r.get("decode_generated_tokens") or 0.0) for r in rounds.values())
    if tot > 0:
        return sum((r.get("decode_generated_tokens") or 0.0) for q, r in rounds.items() if str(q) in traced) / tot
    return len(traced & set(map(str, rounds))) / len(rounds) if rounds else 1.0


def trace_aggregate(res, phase=None, windows=None):
    """Sums trace_windows' result over its windows (all ranks), optionally only those whose AgentX tokens all belong
    to `phase` (e.g. "profiling") or whose window_index is in `windows`: per step type and part the GPU time summed
    over the ranks, the steps' wall / busy / idle, and the work of the windows, each counted once per window
    (not per rank): AgentX output tokens (--aiperf) and computed prefill tokens (vLLM stats lines: prompt tokens
    computed; TokenSpeed rounds: #new-token of Prefill lines plus #new-token of Mix lines less verify_tokens_per_row
    for each decode row of the Mix line, approximated by the rank's median running requests on its Decode lines when
    the Mix line gives none). Per part: GPU ms per 1k output tokens, and for prefill-carrying steps per 1k computed
    prefill tokens; kernels: per step type, part and symbol the dispatches and time."""
    sel = []
    for w in res["windows"]:
        if windows is not None and w["window_index"] not in windows:
            continue
        ph = (w.get("aiperf") or {}).get("output_tokens_by_phase") or {}
        if phase and (set(ph) - {phase} or phase not in ph):
            continue
        sel.append(w)
    tok, pre, seen = 0.0, 0.0, set()
    log = dict(generation_tokens=0.0, prompt_tokens_computed=0.0, spec_accepted=0, spec_drafted=0, span_s=0.0)
    # TRACED_RANKS_RULE: a TokenSpeed trace that lacks some DP ranks' kernel traces (a rank whose rocprofv3 output was
    # never written) credits only the traced ranks' work, so its GPU ms (the traced ranks') and its tokens cover the
    # same ranks; with every rank traced nothing changes
    first = sorted({x["agent"] for x in sel})[0] if sel else None
    traced_dp = _traced_dp_ranks(res, sel)
    rank_work = dict(raw_output_tokens=0.0, output_tokens=0.0, raw_prefill_tokens=0.0, prefill_tokens=0.0,
                     traced=sorted(traced_dp, key=int) if traced_dp else None, windows={})
    for w in sel:
        if w["window_index"] in seen:
            continue
        seen.add(w["window_index"])
        wt = (w.get("aiperf") or {}).get("output_tokens") or 0.0
        if traced_dp is not None:
            fw = next((x for x in sel if x["window_index"] == w["window_index"] and x["agent"] == first), w)
            share = _traced_decode_share(fw.get("rounds") or {}, traced_dp)
            rank_work["windows"][str(w["window_index"])] = share
            rank_work["raw_output_tokens"] += wt
            wt *= share
            rank_work["output_tokens"] += wt
        tok += wt
        vs = (w.get("vllm_stats") or {}).get("all") or {}
        if vs.get("prompt_tokens_computed") is not None:
            pre += vs["prompt_tokens_computed"]
            log["prompt_tokens_computed"] += vs["prompt_tokens_computed"]
        if vs.get("generation_tokens") is not None:
            log["generation_tokens"] += vs["generation_tokens"]
        log["spec_accepted"] += (vs.get("spec") or {}).get("accepted") or 0
        log["spec_drafted"] += (vs.get("spec") or {}).get("drafted") or 0
        log["span_s"] += w["steps_span_s"]
    for w in sel:  # TokenSpeed: each rank's rounds are its own (summed over ranks)
        for q, r in (w.get("rounds") or {}).items():
            if w["agent"] == sorted({x["agent"] for x in sel})[0]:
                if traced_dp is not None:
                    rank_work["raw_prefill_tokens"] += r.get("prefill_tokens_est") or 0.0
                    if str(q) not in traced_dp:
                        continue
                    rank_work["prefill_tokens"] += r.get("prefill_tokens_est") or 0.0
                pre += r.get("prefill_tokens_est") or 0.0
    by = {}
    syms = defaultdict(lambda: [0, 0.0])
    agents = sorted({w["agent"] for w in sel})
    for w in sel:
        for t, a in w["by_type"].items():
            b = by.setdefault(t, dict(steps=0, wall_ms=0.0, busy_ms=0.0, idle_ms=0.0, kernel_ms=0.0, parts=defaultdict(float),
                                      shape=defaultdict(lambda: dict(steps=0, sum=0.0, medians=[]))))
            for k in ("steps", "wall_ms", "busy_ms", "idle_ms", "kernel_ms"):
                b[k] += a[k]
            ot = b.setdefault("own_type_steps", {})
            for k, v in (a.get("own_type_steps") or {}).items():
                ot[k] = ot.get(k, 0) + v
            for n, v in (a.get("shape") or {}).items():
                b["shape"][n]["steps"] += v["steps"]
                b["shape"][n]["sum"] += v["sum"]
                b["shape"][n]["medians"].append(v["median"])
            for pp, v in a["parts"].items():
                b["parts"][pp] += v
        for t, ss in w["symbols"].items():
            for x in ss:
                e = syms[(t, x["part"], x["kernel"])]
                e[0] += x["dispatches"]
                e[1] += x["total_ms"]
    for b in by.values():
        b["parts"] = dict(b["parts"])
        b["shape"] = {n: dict(steps=v["steps"], sum=v["sum"], mean=v["sum"] / v["steps"] if v["steps"] else None,
                              window_medians=v["medians"]) for n, v in b["shape"].items()}
    trace_work = {n: sum(b["shape"].get(n, {}).get("sum", 0.0) for b in by.values())
                  for n in dict.fromkeys(n for b in by.values() for n in b["shape"])}
    extra = {}
    if traced_dp is not None:
        rank_work["decode_share"] = (rank_work["output_tokens"] / rank_work["raw_output_tokens"]
                                     if rank_work["raw_output_tokens"] else None)
        rank_work["prefill_share"] = (rank_work["prefill_tokens"] / rank_work["raw_prefill_tokens"]
                                      if rank_work["raw_prefill_tokens"] else None)
        rank_work["rule"] = TRACED_RANKS_RULE
        extra["traced_rank_work"] = rank_work
    return dict(windows=sorted(seen), ranks=agents, output_tokens=tok, prefill_tokens=pre, by_type=by,
                log_work=log, trace_work=trace_work, **extra,
                symbols=[dict(step_type=t, part=pp, kernel=k, dispatches=n, total_ms=ms, us_per_dispatch=1e3 * ms / n)
                         for (t, pp, k), (n, ms) in sorted(syms.items(), key=lambda kv: -kv[1][1])])


def _attribution_row(name, dv, pv, d_steps, p_steps, out_tok, pre_tok):
    """One trace_attribution row: dv / pv the part's ms over the decode-only / prefill-carrying steps."""
    base = dv / d_steps
    dec = dv + p_steps * base
    exc = pv - p_steps * base
    return dict(part=name, decode_only_ms=dv, prefill_carrying_ms=pv, decode_ms_per_step=base, decode_share_ms=dec,
                prefill_share_ms=exc, decode_ms_per_1k_output=1e3 * dec / out_tok if out_tok else None,
                prefill_ms_per_1k_prefill=1e3 * exc / pre_tok if pre_tok else None)


UNLISTED_ROLE = "(below the per-window kernel list)"


def part_roles(sides, part, roles, decode="decode-only", prefill="prefill-carrying"):
    """sides: [(label, --trace-json result with "aggregate")]; part: a part name; roles: [(role, regex)], the first
    regex that searches a kernel name gives its role ("other" when none does). Per side, PART's kernels (the aggregate's
    symbols) with dispatches per rank-step of their step type, and per role the decode and prefill shares by
    trace_attribution's convention applied per kernel (decode share = decode-only ms + prefill-carrying steps x the
    decode-only mean per step; prefill share = the rest of the prefill-carrying ms, not clamped at 0), as ms per
    rank-step and ms per 1k output / computed prefill tokens. Kernels of other step types (prefill-only) are listed but,
    as in trace_attribution, in no share. The aggregate keeps only each window's largest kernels per step type, so the
    part's time outside that list (the step types' part ms minus its listed kernels') is the role UNLISTED_ROLE, given
    when it is not 0: the roles then add up to the part's trace_attribution row."""
    rx = [(r, re.compile(x)) for r, x in roles]
    role_of = lambda k: next((r for r, x in rx if x.search(k)), "other")
    out = []
    for label, res in sides:
        ag = res["aggregate"]
        at = attribution_with_overlap(ag, decode, prefill)
        if not at:
            raise ValueError(f"{label}: the --trace-json has no decode / prefill attribution (--aggregate-phase)")
        steps = {t: b["steps"] for t, b in ag["by_type"].items()}
        ds, ps = at["decode_steps"], at["prefill_steps"]
        kernels, acc = [], {}
        for s in ag["symbols"]:
            if s["part"] != part:
                continue
            role = role_of(s["kernel"])
            kernels.append(dict(step_type=s["step_type"], kernel=s["kernel"], role=role, dispatches=s["dispatches"],
                                per_rank_step=s["dispatches"] / steps[s["step_type"]] if steps.get(s["step_type"]) else None,
                                total_ms=s["total_ms"], us_per_dispatch=s["us_per_dispatch"]))
            if s["step_type"] in (decode, prefill):
                a_ = acc.setdefault(role, dict(dec=0.0, pc=0.0))
                a_["dec" if s["step_type"] == decode else "pc"] += s["total_ms"]
        unlisted = {k: ag["by_type"][t].get("parts", {}).get(part, 0.0) - sum(v[k] for v in acc.values())
                    for k, t in (("dec", decode), ("pc", prefill))}
        if any(abs(v) > 1e-9 for v in unlisted.values()):
            acc[UNLISTED_ROLE] = unlisted
        rows = []
        for role in [r for r, _ in roles] + ["other", UNLISTED_ROLE]:
            if role not in acc:
                continue
            v = acc[role]
            base = v["dec"] / ds
            dec, pre = v["dec"] + ps * base, v["pc"] - ps * base
            rows.append(dict(role=role, decode_ms_per_step=base, decode_share_ms=dec, prefill_share_ms=pre,
                             decode_ms_per_1k_output=1e3 * dec / at["output_tokens"] if at["output_tokens"] else None,
                             prefill_ms_per_1k_prefill=1e3 * pre / at["prefill_tokens"] if at["prefill_tokens"] else None))
        kernels.sort(key=lambda k: (k["step_type"], -k["total_ms"]))
        out.append(dict(label=label, decode_steps=ds, prefill_steps=ps, output_tokens=at["output_tokens"],
                        prefill_tokens=at["prefill_tokens"], kernels=kernels, roles=rows))
    return dict(part=part, sides=out)


def part_roles_markdown(pr, name_width=90):
    f = _dash
    L = []
    for s in pr["sides"]:
        L += [f"### {s['label']}: {pr['part']} kernels ({s['decode_steps']} decode-only and {s['prefill_steps']} "
              f"prefill-carrying rank-steps; {s['output_tokens']:.0f} output, {s['prefill_tokens']:.0f} prefill tokens)",
              "", "| step type | role | kernel | dispatches | per rank-step | total ms | us/dispatch |",
              "|---|---|---|---|---|---|---|"]
        for k in s["kernels"]:
            L.append(f"| {k['step_type']} | {k['role']} | `{k['kernel'][:name_width]}` | {k['dispatches']} | "
                     f"{f(k['per_rank_step'])} | {f(k['total_ms'], 1)} | {f(k['us_per_dispatch'], 1)} |")
        L += ["", "| role | decode ms/rank-step | decode share ms | prefill share ms | decode ms per 1k output | "
              "prefill ms per 1k prefill |", "|---|---|---|---|---|---|"]
        for r in s["roles"]:
            L.append(f"| {r['role']} | {f(r['decode_ms_per_step'], 4)} | {f(r['decode_share_ms'], 1)} | "
                     f"{f(r['prefill_share_ms'], 1)} | {f(r['decode_ms_per_1k_output'], 3)} | "
                     f"{f(r['prefill_ms_per_1k_prefill'], 3)} |")
        L.append("")
    return L


def _overlap_ms(b):
    """A step type's concurrent kernels' overlap row value: -(kernel ms - busy ms), None without both."""
    return -(b["kernel_ms"] - b["busy_ms"]) if "kernel_ms" in b and "busy_ms" in b else None


def trace_attribution(ag, decode="decode-only", prefill="prefill-carrying", prefill_tokens=None, output_tokens=None):
    """Splits trace_aggregate's part times into decode work and prefill work: a prefill-carrying step also verifies
    its decode rows, so its decode share is taken as the mean decode-only step's part time (per rank-step, same
    window set) and the rest of the step's part time (at least 0 per part) is the prefill's. Per part: decode ms
    (decode-only steps + prefill-carrying steps x the decode-only mean), prefill ms (the excess), ms per 1k output
    tokens of the decode share (output_tokens, default the AgentX tokens) and ms per 1k computed prefill tokens of the
    prefill share (prefill_tokens, default the trace's step_shape_derived "prefill_tokens", else the log's). Beside the
    parts, "(idle)" (host gaps) and OVERLAP_ROW (minus the kernel time that ran concurrently with other kernels), so
    the rows add up to the steps' wall."""
    d, p = ag["by_type"].get(decode), ag["by_type"].get(prefill)
    if not d or not p or not d["steps"]:
        return None
    out_tok = output_tokens if output_tokens is not None else ag["output_tokens"]
    pre_tok = prefill_tokens if prefill_tokens is not None else (ag.get("trace_work", {}).get("prefill_tokens")
                                                                 or ag["prefill_tokens"])
    rows = []
    names = list(dict.fromkeys(list(d["parts"]) + list(p["parts"]))) + ["(idle)"]
    for n in names:
        dv = d["idle_ms"] if n == "(idle)" else d["parts"].get(n, 0.0)
        pv = p["idle_ms"] if n == "(idle)" else p["parts"].get(n, 0.0)
        rows.append(_attribution_row(n, dv, pv, d["steps"], p["steps"], out_tok, pre_tok))
    if _overlap_ms(d) is not None and _overlap_ms(p) is not None:
        rows.append(_attribution_row(OVERLAP_ROW, _overlap_ms(d), _overlap_ms(p), d["steps"], p["steps"], out_tok, pre_tok))
    return dict(decode_steps=d["steps"], prefill_steps=p["steps"], output_tokens=out_tok, prefill_tokens=pre_tok,
                rows=rows)


def attribution_with_overlap(ag, decode="decode-only", prefill="prefill-carrying"):
    """ag's saved attribution, with the OVERLAP_ROW row added from its step types' kernel and busy time when it was
    written before trace_attribution gave that row (same work, same arithmetic)."""
    at = ag.get("attribution")
    if not at or any(r["part"] == OVERLAP_ROW for r in at["rows"]):
        return at
    d, p = ag["by_type"].get(decode), ag["by_type"].get(prefill)
    if not d or not p or not d.get("steps") or _overlap_ms(d) is None or _overlap_ms(p) is None:
        return at
    row = _attribution_row(OVERLAP_ROW, _overlap_ms(d), _overlap_ms(p), d["steps"], p["steps"], at.get("output_tokens"),
                           at.get("prefill_tokens"))
    return dict(at, rows=at["rows"] + [row])


def aggregate_markdown(ag, top=20):
    out = [f"windows {ag['windows']}, ranks {ag['ranks']}: AgentX output tokens {ag['output_tokens']:.0f}, computed "
           f"prefill tokens {ag['prefill_tokens']:.0f} (log)", ""]
    lw, tw = ag.get("log_work") or {}, ag.get("trace_work") or {}
    if lw or tw:
        out += ["| work in the windows | value |", "|---|---|"]
        for k, v in list(lw.items()) + [("trace " + k, v) for k, v in tw.items()]:
            out.append(f"| {k} | {v:.1f} |" if isinstance(v, float) else f"| {k} | {v} |")
        out.append("")
    out += ["| step type | steps (all ranks) | own types | wall ms | busy ms | idle ms | idle % |", "|---|---|---|---|---|---|---|"]
    for t, b in ag["by_type"].items():
        out.append(f"| {t} | {b['steps']} | {json.dumps(b.get('own_type_steps', {}))} | {b['wall_ms']:.0f} | {b['busy_ms']:.0f} | "
                   f"{b['idle_ms']:.0f} | {100 * b['idle_ms'] / b['wall_ms']:.1f} |")
    shp = [(t, n, v) for t, b in ag["by_type"].items() for n, v in b.get("shape", {}).items()]
    if shp:
        out += ["", "| step type | step shape | steps read | sum | mean per step |", "|---|---|---|---|---|"]
        for t, n, v in shp:
            mean = "-" if v["mean"] is None else f"{v['mean']:.1f}"
            out.append(f"| {t} | {n} | {v['steps']} | {v['sum']:.0f} | {mean} |")
    parts = list(dict.fromkeys(pp for b in ag["by_type"].values() for pp in b["parts"]))
    ntok = ag.get("generated_tokens_trace") or ag["output_tokens"]
    k = 1e3 / ntok if ntok else None
    out += ["", f"GPU ms summed over the ranks; per 1k output tokens = per 1k of {ntok:.0f} "
            f"{'generated tokens (trace verify rows x log acceptance)' if ag.get('generated_tokens_trace') else 'AgentX output tokens'}", "",
            "| part | " + " | ".join(f"{t} GPU ms" for t in ag["by_type"]) + " | all GPU ms | ms per 1k output tokens |",
            "|---|" + "---|" * (len(ag["by_type"]) + 2)]
    for pp in parts + ["(idle)"]:
        vals = [(b["idle_ms"] if pp == "(idle)" else b["parts"].get(pp, 0.0)) for b in ag["by_type"].values()]
        tot = sum(vals)
        out.append(f"| {pp} | " + " | ".join(f"{v:.0f}" for v in vals) + f" | {tot:.0f} | "
                   f"{'-' if k is None else f'{tot * k:.2f}'} |")
    at = ag.get("attribution")
    if at:
        f = lambda v: "-" if v is None else f"{v:.2f}"
        out += ["", f"Decode and prefill shares ({at['decode_steps']} decode-only and {at['prefill_steps']} prefill-carrying "
                f"rank-steps; decode share = decode-only + prefill-carrying steps x the mean decode-only step's part; "
                f"prefill share = the rest; {at['output_tokens']:.0f} output tokens, {at['prefill_tokens']:.0f} computed "
                f"prefill tokens)", "",
                "| part | decode ms/rank-step | decode share GPU ms | prefill share GPU ms | decode ms per 1k output tokens | "
                "prefill ms per 1k prefill tokens |", "|---|---|---|---|---|---|"]
        for r in at["rows"]:
            out.append(f"| {r['part']} | {r['decode_ms_per_step']:.3f} | {r['decode_share_ms']:.0f} | {r['prefill_share_ms']:.0f} | "
                       f"{f(r['decode_ms_per_1k_output'])} | {f(r['prefill_ms_per_1k_prefill'])} |")
    out += ["", f"| step type | part | kernel | dispatches | total ms | us/dispatch |", "|---|---|---|---|---|---|"]
    for x in ag["symbols"][:top]:
        name = re.sub(r"\(.*", "", x["kernel"])[:90]
        out.append(f"| {x['step_type']} | {x['part']} | `{name}` | {x['dispatches']} | {x['total_ms']:.0f} | "
                   f"{x['us_per_dispatch']:.1f} |")
    return out


def phase_windows_until(rows, phase, until_epoch):
    """--aggregate-until-utc: of a window table (window_table's rows), the windows whose AgentX tokens are all of
    `phase` (trace_aggregate's rule) split by whether their steps end (utc_start + span_s, the first rank's) by
    `until_epoch` (UTC seconds; e.g. the timed profile's end): (kept, dropped) window indices. AIPerf completes a
    timed phase after a grace period in which the requests still running are cancelled and the client log credits
    them no tokens, so a window there divides the work it traced by a few client tokens: a phase window past the
    timed end is left out."""
    kept, dropped = [], []
    for r in rows:
        ph = r.get("phase") or {}
        if set(ph) - {phase} or phase not in ph:
            continue
        if r.get("utc_start") is None or r.get("span_s") is None:
            raise ValueError(f"window {r['window_index']} has no UTC start (--clock-offset is needed)")
        (kept if r["utc_start"] + r["span_s"] <= until_epoch else dropped).append(r["window_index"])
    return kept, dropped


def window_set(text):
    """--aggregate-windows' comma-separated window indices as a set; None when not given."""
    return {int(x) for x in text.split(",")} if text else None


def utc_epoch(text):
    """An ISO 8601 time with a zone (Z or +HH:MM) as UTC epoch seconds."""
    import datetime as _dt
    t = _dt.datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"{text}: no time zone (end it in Z for UTC)")
    return t.timestamp()


def window_table(res, drafts=5):
    """Per window and rank: steps by (joint) type, wall / busy / idle, step ms median per type, decode requests and
    computed prefill tokens per step (step_shape), and per window the work three ways: the trace's verify rows x the
    log's acceptance length (accepted / drafted x drafts + 1) = generated tokens, the vLLM stats lines' generation
    tokens and SpecDecoding drafted / drafts = verify rows, and the AgentX output tokens; the log's mean step
    (running / (verify rows per s), lockstep ranks) against the trace's (steps span / steps per rank)."""
    rows, wins = [], defaultdict(list)
    for w in res["windows"]:
        wins[w["window_index"]].append(w)
    for wi, ws in sorted(wins.items()):
        vs = (ws[0].get("vllm_stats") or {}).get("all") or {}
        sp = vs.get("spec") or {}
        al = sp["accepted"] / sp["drafted"] * drafts + 1 if sp.get("drafted") else None
        if al is None:  # TokenSpeed: the Decode lines' avg_accept_len (tokens per request per round), mean over ranks
            acc = [r["decode_accept_mean"] for r in (ws[0].get("rounds") or {}).values() if r.get("decode_accept_mean")]
            al = sum(acc) / len(acc) if acc else None
        rl = ws[0].get("rounds") or {}
        tot_rows = 0.0
        ranks = []
        for w in ws:
            bt = w["by_type"]
            steps = sum(a["steps"] for a in bt.values())
            vr = sum(a["shape"].get("decode_requests", {}).get("sum", 0.0) for a in bt.values())
            pt = sum(a["shape"].get("prefill_tokens", {}).get("sum", 0.0) for a in bt.values())
            tot_rows += vr
            ranks.append(dict(agent=w["agent"], steps=steps, by_type={t: a["steps"] for t, a in bt.items()},
                              wall_ms=sum(a["wall_ms"] for a in bt.values()), busy_ms=sum(a["busy_ms"] for a in bt.values()),
                              idle_ms=sum(a["idle_ms"] for a in bt.values()),
                              step_ms_median={t: a["step_ms_median"] for t, a in bt.items()},
                              decode_requests_per_step=vr / steps if steps else None, prefill_tokens=pt,
                              mean_step_ms=1e3 * w["steps_span_s"] / steps if steps else None))
        lines = vs.get("stats_lines") or 0
        log_rows_per_s = sp["drafted"] / drafts / lines if lines and sp.get("drafted") else None
        run = (vs.get("running") or {}).get("median")
        rows.append(dict(window_index=wi, utc_start=ws[0].get("steps_start_utc_epoch"), span_s=ws[0]["steps_span_s"],
                         phase=(ws[0].get("aiperf") or {}).get("output_tokens_by_phase"), ranks=ranks,
                         agentx_output_tokens=(ws[0].get("aiperf") or {}).get("output_tokens"),
                         log_generation_tokens=vs.get("generation_tokens"),
                         log_prompt_tokens=vs.get("prompt_tokens_computed") if vs else (
                             sum(r.get("prefill_tokens_est") or 0.0 for r in rl.values()) if rl else None),
                         log_running_median=run, log_waiting_median=(vs.get("waiting") or {}).get("median"),
                         log_acceptance_length=al, trace_verify_rows=tot_rows,
                         trace_generated_tokens=tot_rows * al if al else None,
                         trace_prefill_tokens=sum(r["prefill_tokens"] for r in ranks),
                         log_mean_step_ms=1e3 * run / log_rows_per_s if run and log_rows_per_s else None))
    return rows


def window_table_markdown(rows):
    import datetime as _dt
    out = ["| window | UTC | rank | steps (decode-only / prefill-carrying / prefill-only) | wall ms | busy ms | idle ms | "
           "step ms median decode / prefill-carrying | decode requests per step | computed prefill tokens |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    g1 = lambda v: "-" if v is None else f"{v:.1f}"
    for r in rows:
        utc = _dt.datetime.fromtimestamp(r["utc_start"], _dt.timezone.utc).strftime("%H:%M:%S") if r["utc_start"] else "-"
        for k in r["ranks"]:
            bt, sm = k["by_type"], k["step_ms_median"]
            f = lambda t: f"{sm[t]:.1f}" if t in sm else "-"
            out.append(f"| {r['window_index']} | {utc} | {k['agent']} | {bt.get('decode-only', 0)} / {bt.get('prefill-carrying', 0)}"
                       f" / {bt.get('prefill-only', 0)} | {k['wall_ms']:.0f} | {k['busy_ms']:.0f} | {k['idle_ms']:.0f} | "
                       f"{f('decode-only')} / {f('prefill-carrying')} | "
                       f"{g1(k['decode_requests_per_step'])} | "
                       f"{k['prefill_tokens']:.0f} |")
    g = lambda v, nd=0: "-" if v is None else f"{v:.{nd}f}"
    out += ["", "| window | span s | phase | running (log median) | waiting | AL (log) | verify rows (trace) | generated tokens: "
            "trace rows x AL | log | AgentX | computed prefill tokens: trace | log prompt | mean step ms: trace | log "
            "(running / rows per s) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ph = ",".join(sorted((r["phase"] or {}).keys()))
        out.append(f"| {r['window_index']} | {r['span_s']:.2f} | {ph} | {g(r['log_running_median'])} | {g(r['log_waiting_median'])} | "
                   f"{g(r['log_acceptance_length'], 3)} | {r['trace_verify_rows']:.0f} | {g(r['trace_generated_tokens'])} | "
                   f"{g(r['log_generation_tokens'])} | {g(r['agentx_output_tokens'])} | {r['trace_prefill_tokens']:.0f} | "
                   f"{g(r['log_prompt_tokens'])} | {g(r['ranks'][0]['mean_step_ms'], 1)} | {g(r['log_mean_step_ms'], 1)} |")
    return out


def window_parts_markdown(res, phase=None):
    """One row per window, rank and (joint) step type (windows whose AgentX tokens are all of `phase` when given):
    steps, step ms median, wall / busy / idle ms per step and every part's GPU ms per step."""
    parts = list(dict.fromkeys(p for w in res["windows"] for a in w["by_type"].values() for p in a["parts"]))
    out = ["| window | rank | step type | steps | step ms median | wall | busy | idle | " + " | ".join(parts) + " |",
           "|---|---|---|---|---|---|---|---|" + "---|" * len(parts)]
    for w in sorted(res["windows"], key=lambda x: (x["window_index"], x["agent"])):
        ph = (w.get("aiperf") or {}).get("output_tokens_by_phase") or {}
        if phase and (set(ph) - {phase} or phase not in ph):
            continue
        for t, a in w["by_type"].items():
            n = a["steps"]
            out.append(f"| {w['window_index']} | {w['agent']} | {t} | {n} | {a['step_ms_median']:.1f} | {a['wall_ms'] / n:.1f} | "
                       f"{a['busy_ms'] / n:.1f} | {a['idle_ms'] / n:.2f} | "
                       + " | ".join(f"{a['parts'].get(p, 0.0) / n:.2f}" for p in parts) + " |")
    return out


def trace_markdown(res, top=12):
    """Markdown of trace_windows' result: per window and rank the step types, then per type the parts and kernels."""
    out = []
    for w in res["windows"]:
        utc = ""
        if "steps_start_utc_epoch" in w:
            import datetime as _dt
            f = lambda t: _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            utc = f", UTC {f(w['steps_start_utc_epoch'])}-{f(w['steps_end_utc_epoch'])}"
        out += ["", f"### window {w['window_index']} agent {w['agent']}: steps span {w['steps_span_s']:.3f} s{utc}, "
                f"kernels {w['kernels']}", "",
                "| step type | steps | wall ms | busy ms | idle ms | idle % | kernel ms | overlap ms | step ms median (p10-p90) |",
                "|---|---|---|---|---|---|---|---|---|"]
        for t, a in w["by_type"].items():
            out.append(f"| {t} | {a['steps']} | {a['wall_ms']:.1f} | {a['busy_ms']:.1f} | {a['idle_ms']:.1f} | "
                       f"{100 * a['idle_ms'] / a['wall_ms']:.1f} | {a['kernel_ms']:.1f} | {a['overlap_ms']:.1f} | "
                       f"{a['step_ms_median']:.2f} ({a['step_ms_p10']:.2f}-{a['step_ms_p90']:.2f}) |")
        for t, a in w["by_type"].items():
            sh = ", ".join(f"{n} median {v['median']:.0f} sum {v['sum']:.0f}" for n, v in (a.get("shape") or {}).items())
            out.append(f"\n{t}: own types {json.dumps(a.get('own_type_steps', {}))}; {sh}")
        parts = list(dict.fromkeys(p for a in w["by_type"].values() for p in a["parts"]))
        out += ["", "| part | " + " | ".join(f"{t} ms/step" for t in w["by_type"]) + " |", "|---|" + "---|" * len(w["by_type"])]
        for p in parts:
            out.append(f"| {p} | " + " | ".join(f"{a['parts'].get(p, 0.0) / a['steps']:.3f}" for a in w["by_type"].values()) + " |")
        if w.get("aiperf"):
            out.append(f"\nAgentX output tokens in the window: {w['aiperf']['output_tokens']:.0f} "
                       f"({w['aiperf']['output_tokens_by_phase']}), requests active {w['aiperf']['requests_active']}")
        if w.get("rounds"):
            out.append(f"\nlogged rounds: {json.dumps(w['rounds'])}")
        for key, o in (w.get("vllm_stats") or {}).items():
            pt, gt = o.get("prompt_tokens_computed"), o.get("generation_tokens")
            out.append(f"\nvLLM stats lines ({key}, {o['stats_lines']} lines): computed prompt tokens "
                       f"{'-' if pt is None else round(pt)}, generation tokens {'-' if gt is None else round(gt)}, running "
                       f"{o['running']}, waiting {o['waiting']}, KV used % {o['kv_used_pct']}, prefix hit % "
                       f"{o.get('prefix_hit_pct_mean')}")
        for d, c in (w.get("copies") or {}).items():
            out.append(f"\nmemory copies {d}: {c['copies']} copies, {c['bytes'] if c['bytes'] is not None else '-'} B, "
                       f"{c['sum_ms']:.1f} ms summed, {c['union_ms']:.1f} ms union"
                       + (f", {c['gbps']:.1f} GB/s" if c.get("gbps") else ""))
        for t, syms in w["symbols"].items():
            out += ["", f"top kernels, {t}:", "", "| part | kernel | dispatches | total ms | us/dispatch |", "|---|---|---|---|---|"]
            for s in syms[:top]:
                name = re.sub(r"\(.*", "", s["kernel"])[:90]
                out.append(f"| {s['part']} | `{name}` | {s['dispatches']} | {s['total_ms']:.1f} | {s['us_per_dispatch']:.1f} |")
    return out


# --compare-traces: two engines' --trace aggregates (--trace-json) side by side per part, ranked by X's excess over REF
# --compare-work: the output tokens a side's decode share is divided by, counted the same way for every engine


WORK_MODES = ("client-log", "rows", "decode-only-rows")


def log_mix_rows(res, windows=None, verify_rows=6):
    """TokenSpeed's Mix-round decode rows in a --trace-json result's windows (each window once, every rank's lines;
    only windows in `windows` when given): (rows, Mix lines), rows = (extend tokens - prefill tokens) / verify_rows
    per rank as rounds_in_window estimates them (step_work and decode_request_steps count them so). (0, 0) without
    --rounds-log data."""
    rows = lines = 0.0
    seen = set()
    for w in res.get("windows", []):
        wi = w["window_index"]
        if (windows is not None and wi not in windows) or wi in seen or not w.get("rounds"):
            continue
        seen.add(wi)
        for r in w["rounds"].values():
            lines += r.get("mix_lines") or 0
            rows += max(0.0, (r.get("extend_tokens") or 0) - (r.get("prefill_tokens_est") or 0)) / verify_rows
    return rows, lines


def decode_request_steps(res, ag=None, mode="rows", decode="decode-only", prefill="prefill-carrying", verify_rows=6):
    """The decode request-steps (verify rows, every rank) of the steps trace_attribution splits, from a --trace-json
    result res and its aggregate ag (default res["aggregate"]; another trace_aggregate of res, e.g. one window, may be
    given). mode "rows": the traced decode_requests shape of the decode-only and prefill-carrying steps (vLLM: the
    _rejection_kernel's workgroups; TokenSpeed: fused_decode_input_prep_kernel's), and a prefill-carrying step without
    the shape (a TokenSpeed Mix round, whose decode rows are not in its trace shapes) at the logged Mix lines' mean
    decode rows (log_mix_rows over ag's windows); "decode-only-rows": the decode-only steps' mean rows x the decode-only
    and prefill-carrying steps, the decode work trace_attribution's decode share assumes (a prefill-carrying step's
    decode share is the mean decode-only step's; None without decode-only steps with the traced shape)."""
    ag = ag or res["aggregate"]
    d, p = ag["by_type"].get(decode) or {}, ag["by_type"].get(prefill) or {}
    dsh = (d.get("shape") or {}).get("decode_requests") or {}
    psh = (p.get("shape") or {}).get("decode_requests") or {}
    out = dict(mode=mode, decode_only_steps=d.get("steps", 0), prefill_steps=p.get("steps", 0),
               decode_only_rows=dsh.get("sum", 0.0), prefill_rows_traced=psh.get("sum", 0.0),
               prefill_steps_traced=psh.get("steps", 0), prefill_rows_log=0.0, mix_rows_per_line=None)
    if mode == "decode-only-rows":
        if not dsh.get("steps"):
            return None
        out["rows"] = (out["decode_only_steps"] + out["prefill_steps"]) * dsh["sum"] / dsh["steps"]
        return out
    if mode != "rows":
        raise ValueError(f"decode_request_steps: mode {mode!r} (rows or decode-only-rows)")
    mix, lines = log_mix_rows(res, set(ag["windows"]), verify_rows)
    missing = out["prefill_steps"] - out["prefill_steps_traced"]
    if lines and missing > 0:
        out["mix_rows_per_line"] = mix / lines
        out["prefill_rows_log"] = missing * mix / lines
    out["rows"] = out["decode_only_rows"] + out["prefill_rows_traced"] + out["prefill_rows_log"]
    return out


def work_attribution(res, ag, mode="client-log", acceptance=None, prefill="log"):
    """trace_attribution of ag (a --trace-json aggregate of res) with its work counted as asked. mode "rows" /
    "decode-only-rows": output tokens = decode_request_steps(mode) x acceptance (the run's measured tokens per verify
    row, e.g. its agentic-c1024.acceptance.json acceptance_length; "work" holds the count); "client-log": the saved
    attribution's output tokens (the AgentX tokens under --work-source client-log). prefill "log": the saved
    attribution's computed prefill tokens (else ag's); "trace": the trace's step_shape_derived prefill_tokens where the
    parts file gives them (vLLM: query tokens - 6 x decode requests of a prefill-carrying step), else as "log". mode
    "client-log" with prefill "log" is the saved attribution (attribution_with_overlap)."""
    if mode == "client-log" and prefill == "log":
        return attribution_with_overlap(ag)
    saved = ag.get("attribution") or {}
    pre = saved.get("prefill_tokens")
    pre = pre if pre is not None else ag["prefill_tokens"]
    pre_src = "log"
    if prefill == "trace" and (ag.get("trace_work") or {}).get("prefill_tokens"):
        pre, pre_src = ag["trace_work"]["prefill_tokens"], "trace"
    dr = None
    if mode == "client-log":
        out = saved.get("output_tokens", ag["output_tokens"])
    else:
        dr = decode_request_steps(res, ag, mode)
        if dr is None:
            raise ValueError("--compare-work decode-only-rows: the aggregate has no traced decode_requests shape on its "
                             "decode-only steps")
        out = dr["rows"] * acceptance
    at = trace_attribution(ag, prefill_tokens=pre, output_tokens=out)
    if at:
        at["prefill_source"] = pre_src
        if dr is not None:
            at["work"] = dict(dr, acceptance=acceptance, output_tokens=out, agentx_output_tokens=ag.get("output_tokens"))
    return at


def work_table(res, acceptance=None, rounds_log=None, verify_rows=6, parts=(), groups=None):
    """--work-table: per window of a --trace-json result's aggregate (and in total) the output work counted every way
    the tool can: the AgentX output tokens it credits (--aiperf, client-log), the traced decode request-steps of the
    decode-only and prefill-carrying steps (decode_request_steps "rows": traced, and a TokenSpeed Mix round's from its
    logged Mix lines), rows x acceptance, the server log's generated tokens (vLLM: its stats lines' generation tokens and
    SpecDecoding accepted / drafted; TokenSpeed with rounds_log: its Decode lines' committed tokens of decode-only
    rounds, rounds_in_window) and the AgentX tokens per request-step; for each of `parts` (names after `groups`, as
    compare_traces merges them) the window's decode GPU ms per 1k output tokens with the AgentX tokens (client-log) and
    with request-steps x acceptance (rows)."""
    ag = res["aggregate"]
    member = {q: g for g, ps in (groups or {}).items() for q in ps}

    def per_1k(at):
        dec = defaultdict(float)
        for r in at["rows"]:
            dec[member.get(r["part"], r["part"])] += r["decode_share_ms"]
        return {q: 1e3 * dec.get(q, 0.0) / at["output_tokens"] if at["output_tokens"] else None for q in parts}
    rows = []
    for wi in ag["windows"]:
        w0 = next(w for w in res["windows"] if w["window_index"] == wi)
        a1 = trace_aggregate(res, None, {wi})
        dr = decode_request_steps(res, a1, "rows", verify_rows=verify_rows) or {}
        vs = (w0.get("vllm_stats") or {}).get("all") or {}
        sp = vs.get("spec") or {}
        row = dict(window_index=wi, span_s=w0["steps_span_s"], agentx_output_tokens=(w0.get("aiperf") or {}).get("output_tokens"),
                   decode_only_steps=dr.get("decode_only_steps"), prefill_steps=dr.get("prefill_steps"),
                   decode_only_rows=dr.get("decode_only_rows"), prefill_rows_traced=dr.get("prefill_rows_traced"),
                   prefill_rows_log=dr.get("prefill_rows_log"), rows=dr.get("rows"),
                   log_generation_tokens=vs.get("generation_tokens"), log_spec_accepted=sp.get("accepted"),
                   log_spec_drafted=sp.get("drafted"), log_decode_line_tokens=None, log_decode_accept_mean=None)
        if parts:
            at = trace_attribution(a1, prefill_tokens=a1["prefill_tokens"])
            row["decode_ms_per_1k_client_log"] = per_1k(at) if at else None
            row["decode_ms_per_1k_rows"] = (per_1k(trace_attribution(a1, prefill_tokens=a1["prefill_tokens"],
                                                                     output_tokens=dr["rows"] * acceptance))
                                            if at and acceptance and dr.get("rows") else None)
        if rounds_log and w0.get("steps_start_utc_epoch") is not None:
            rl = rounds_in_window(rounds_log, w0["steps_start_utc_epoch"], w0["steps_end_utc_epoch"], verify_rows)
            row["log_decode_line_tokens"] = sum(r["decode_generated_tokens"] for r in rl.values())
            acc = [r["decode_accept_mean"] for r in rl.values() if r.get("decode_accept_mean")]
            row["log_decode_accept_mean"] = sum(acc) / len(acc) if acc else None
        rows.append(row)
    tot = dict(window_index="all", span_s=sum(r["span_s"] for r in rows))
    for k in ("agentx_output_tokens", "decode_only_steps", "prefill_steps", "decode_only_rows", "prefill_rows_traced",
              "prefill_rows_log", "rows", "log_generation_tokens", "log_spec_accepted", "log_spec_drafted",
              "log_decode_line_tokens"):
        vals = [r[k] for r in rows]
        tot[k] = None if any(v is None for v in vals) else sum(vals)
    tot["log_decode_accept_mean"] = None
    for r in rows + [tot]:
        r["rows_x_acceptance"] = r["rows"] * acceptance if acceptance and r.get("rows") is not None else None
        r["agentx_per_row"] = r["agentx_output_tokens"] / r["rows"] if r.get("rows") and r.get("agentx_output_tokens") is not None else None
    if parts:
        at = attribution_with_overlap(ag)
        tot["decode_ms_per_1k_client_log"] = per_1k(at) if at else None
        dr = decode_request_steps(res, ag, "rows", verify_rows=verify_rows)
        tot["decode_ms_per_1k_rows"] = (per_1k(trace_attribution(ag, prefill_tokens=at["prefill_tokens"],
                                                                 output_tokens=dr["rows"] * acceptance))
                                        if at and acceptance and dr and dr.get("rows") else None)
    return dict(acceptance=acceptance, windows=rows, total=tot, parts=list(parts))


METRICS_COUNTERS = {"prompt": "vllm:prompt_tokens", "cached": "vllm:prompt_tokens_cached",
                    "generation": "vllm:generation_tokens"}
METRICS_ITERATION = "vllm:iteration_tokens_total"


def metrics_endpoint(export, endpoint=None):
    """The endpoint an AIPerf server_metrics_export.json's engine series are read from: `endpoint`, else the configured
    server-metrics URL (input_config.server_metrics.urls, the engine's Prometheus port), else the first series'."""
    if endpoint:
        return endpoint
    urls = ((export.get("input_config") or {}).get("server_metrics") or {}).get("urls") or []
    if urls:
        return urls[0]
    for m in (export.get("metrics") or {}).values():
        for s in m.get("series") or []:
            return s.get("endpoint_url")
    return None


def server_metrics_window(export, t0=None, t1=None, endpoint=None):
    """AIPerf's scraped Prometheus series of vLLM over [t0, t1] (UTC epoch s), summed over the engines of one endpoint
    (metrics_endpoint): the iteration records (vllm:iteration_tokens_total, one observation per non-empty engine step of
    its computed prompt and generated tokens: count = steps, sum = tokens) and the prompt, cached-prompt and generation
    token counters, each 1 s timeslice prorated by its overlap with the window. t0 None: the stats of the whole profiling
    phase (the series' totals) and its duration. Returns {iteration_steps, iteration_tokens, prompt, cached,
    generation, computed_prompt = prompt - cached, iteration_minus_generation, seconds, endpoint}; a missing metric
    gives None."""
    ep = metrics_endpoint(export, endpoint)
    ms = export.get("metrics") or {}

    def total(name, field, stat):
        m = ms.get(name)
        if not m:
            return None
        v = 0.0
        for srs in m.get("series") or []:
            if srs.get("endpoint_url") != ep:
                continue
            if t0 is None:
                v += (srs.get("stats") or {}).get(stat) or 0.0
                continue
            for ts in srs.get("timeslices") or []:
                a, b = ts["start_ns"] / 1e9, ts["end_ns"] / 1e9
                ov = min(b, t1) - max(a, t0)
                if ov > 0 and b > a and ts.get(field) is not None:
                    v += ts[field] * ov / (b - a)
        return v
    out = dict(endpoint=ep, iteration_steps=total(METRICS_ITERATION, "count", "count"),
               iteration_tokens=total(METRICS_ITERATION, "sum", "sum"),
               **{k: total(n, "total", "total") for k, n in METRICS_COUNTERS.items()})
    out["computed_prompt"] = (out["prompt"] - out["cached"] if out["prompt"] is not None and out["cached"] is not None
                              else None)
    out["iteration_minus_generation"] = (out["iteration_tokens"] - out["generation"]
                                         if out["iteration_tokens"] is not None and out["generation"] is not None else None)
    if t0 is None:
        pr = ((export.get("summary") or {}).get("phase_time_ranges") or {}).get("profiling") or {}
        out["seconds"] = (pr["end_ns"] - pr["start_ns"]) / 1e9 if pr.get("end_ns") and pr.get("start_ns") else None
    else:
        out["seconds"] = t1 - t0
    return out


def _mean_sd_se(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return dict(n=0, mean=None, sd=None, se=None)
    mean = sum(xs) / len(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else None
    return dict(n=len(xs), mean=mean, sd=sd, se=sd / len(xs) ** 0.5 if sd is not None else None)


def prefill_work(res, export=None, endpoint=None):
    """--work-prefill / --work-metrics: per window of a --trace-json result's aggregate the computed prefill tokens two
    ways, the server log's (window_table log_prompt_tokens; vLLM's stats lines count a request's prompt less its cached
    tokens when its prefill completes) and the trace's (trace_prefill_tokens: the parts file's step_shape_derived
    prefill_tokens of the window's steps, computed then), with export (an AIPerf server_metrics_export.json) the same
    window's Prometheus iteration records and counters (server_metrics_window). Summary: the sums and their ratio, the
    paired per-window difference trace - log (mean, sample SD, SE = SD / sqrt(windows)), each count's window rate
    (tokens / steps span s: mean, SD, SE) and, with export, the whole profiling phase's computed prompt rate the
    counters give (prompt - cached over the phase's seconds), against which the trace's window mean rate is set
    ((trace - profile) / SE of the trace's window rates)."""
    wt = {r["window_index"]: r for r in res.get("window_table") or []}
    rows = []
    for wi in res["aggregate"]["windows"]:
        r = wt.get(wi) or {}
        span = r.get("span_s")
        row = dict(window_index=wi, utc_start=r.get("utc_start"), span_s=span, log_prefill_tokens=r.get("log_prompt_tokens"),
                   trace_prefill_tokens=r.get("trace_prefill_tokens"))
        if export is not None and r.get("utc_start") is not None and span:
            row["metrics"] = server_metrics_window(export, r["utc_start"], r["utc_start"] + span, endpoint)
        lp, tp = row["log_prefill_tokens"], row["trace_prefill_tokens"]
        row["trace_minus_log"] = tp - lp if lp is not None and tp is not None else None
        row["trace_over_log"] = tp / lp if lp and tp is not None else None
        rows.append(row)
    sm = lambda k: None if any(r.get(k) is None for r in rows) else sum(r[k] for r in rows)
    tot = dict(window_index="all", span_s=sm("span_s"), log_prefill_tokens=sm("log_prefill_tokens"),
               trace_prefill_tokens=sm("trace_prefill_tokens"), trace_minus_log=sm("trace_minus_log"))
    tot["trace_over_log"] = (tot["trace_prefill_tokens"] / tot["log_prefill_tokens"]
                             if tot["log_prefill_tokens"] and tot["trace_prefill_tokens"] is not None else None)
    rate = lambda k: [r[k] / r["span_s"] if r.get(k) is not None and r.get("span_s") else None for r in rows]
    summary = dict(windows=len(rows), trace_minus_log=_mean_sd_se([r["trace_minus_log"] for r in rows]),
                   trace_rate=_mean_sd_se(rate("trace_prefill_tokens")), log_rate=_mean_sd_se(rate("log_prefill_tokens")))
    if export is not None:
        for k in ("iteration_steps", "iteration_tokens", "prompt", "cached", "generation", "computed_prompt",
                  "iteration_minus_generation"):
            vals = [(r.get("metrics") or {}).get(k) for r in rows]
            tot.setdefault("metrics", {})[k] = None if any(v is None for v in vals) else sum(vals)
        summary["metrics_rate"] = _mean_sd_se([(r.get("metrics") or {}).get("computed_prompt") / r["span_s"]
                                               if (r.get("metrics") or {}).get("computed_prompt") is not None
                                               and r.get("span_s") else None for r in rows])
        ph = server_metrics_window(export, endpoint=endpoint)
        summary["profile"] = ph
        pr = ph["computed_prompt"] / ph["seconds"] if ph.get("computed_prompt") is not None and ph.get("seconds") else None
        summary["profile_rate"] = pr
        tr = summary["trace_rate"]
        summary["trace_rate_over_profile"] = tr["mean"] / pr if pr and tr["mean"] is not None else None
        summary["trace_rate_minus_profile_in_se"] = ((tr["mean"] - pr) / tr["se"] if pr is not None and tr["mean"] is not None
                                                     and tr["se"] else None)
    return dict(windows=rows, total=tot, summary=summary)


def prefill_work_markdown(label, pw):
    g = lambda v, nd=0: "-" if v is None else f"{v:,.{nd}f}"
    met = any("metrics" in r for r in pw["windows"])
    head = "| window | span s | log prefill tokens | trace prefill tokens | trace - log | trace / log |"
    sep = "|---|---|---|---|---|---|"
    if met:
        head += (" iteration steps | iteration tokens | generation | prompt | cached | prompt - cached | "
                 "iteration - generation |")
        sep += "---|---|---|---|---|---|---|"
    L = [f"{label}: computed prefill tokens per window (prefill_work; log: the server log's, trace: step_shape_derived"
         + ("; iteration records and counters: AIPerf's server metrics, prorated 1 s timeslices" if met else "") + ")",
         "", head, sep]
    for r in pw["windows"] + [pw["total"]]:
        line = (f"| {r['window_index']} | {g(r['span_s'], 2)} | {g(r['log_prefill_tokens'])} | {g(r['trace_prefill_tokens'])} | "
                f"{g(r['trace_minus_log'])} | {g(r['trace_over_log'], 3)} |")
        if met:
            m = r.get("metrics") or {}
            line += " " + " | ".join(g(m.get(k)) for k in ("iteration_steps", "iteration_tokens", "generation", "prompt",
                                                          "cached", "computed_prompt", "iteration_minus_generation")) + " |"
        L.append(line)
    s = pw["summary"]
    f = lambda d: f"mean {g(d['mean'])}, SD {g(d['sd'])}, SE {g(d['se'])} over {d['n']} windows"
    L += ["", f"- trace - log per window: {f(s['trace_minus_log'])}",
          f"- trace prefill tokens per s: {f(s['trace_rate'])}", f"- log prefill tokens per s: {f(s['log_rate'])}"]
    if "metrics_rate" in s:
        ph = s["profile"]
        L += [f"- counters' prompt - cached per s in the windows: {f(s['metrics_rate'])}",
              f"- whole profiling phase ({g(ph.get('seconds'), 1)} s, endpoint {ph.get('endpoint')}): prompt - cached "
              f"{g(ph.get('computed_prompt'))} = {g(s['profile_rate'])} per s; iteration tokens - generation "
              f"{g(ph.get('iteration_minus_generation'))}; iteration steps {g(ph.get('iteration_steps'))}",
              f"- trace window mean rate / profile rate: {g(s['trace_rate_over_profile'], 3)} "
              f"((trace - profile) / SE = {g(s['trace_rate_minus_profile_in_se'], 2)})"]
    return L


def work_table_markdown(label, wt):
    g = lambda v, nd=0: "-" if v is None else f"{v:.{nd}f}"
    L = [f"{label}: output work per window (acceptance {g(wt['acceptance'], 4)})", "",
         "| window | span s | AgentX tokens | decode-only steps / rows | prefill-carrying steps / traced rows / log Mix rows "
         "| request-steps | x acceptance | log generation tokens | log spec accepted / drafted | log Decode-line tokens "
         "(AL) | AgentX per request-step |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in wt["windows"] + [wt["total"]]:
        L.append(f"| {r['window_index']} | {r['span_s']:.2f} | {g(r['agentx_output_tokens'])} | {g(r['decode_only_steps'])} / "
                 f"{g(r['decode_only_rows'])} | {g(r['prefill_steps'])} / {g(r['prefill_rows_traced'])} / {g(r['prefill_rows_log'])} | "
                 f"{g(r['rows'])} | {g(r['rows_x_acceptance'])} | {g(r['log_generation_tokens'])} | "
                 f"{g(r['log_spec_accepted'])} / {g(r['log_spec_drafted'])} | {g(r['log_decode_line_tokens'])} "
                 f"({g(r['log_decode_accept_mean'], 3)}) | {g(r['agentx_per_row'], 3)} |")
    if wt.get("parts"):
        L += ["", f"{label}: decode GPU ms per 1k output tokens per window, client-log (AgentX tokens) / rows (request-steps "
              f"x acceptance)", "", "| window | " + " | ".join(wt["parts"]) + " |", "|---|" + "---|" * len(wt["parts"])]
        for r in wt["windows"] + [wt["total"]]:
            c, w_ = r.get("decode_ms_per_1k_client_log") or {}, r.get("decode_ms_per_1k_rows") or {}
            L.append(f"| {r['window_index']} | " + " | ".join(f"{g(c.get(q), 2)} / {g(w_.get(q), 2)}" for q in wt["parts"]) + " |")
    return L


def compare_traces(sides, groups=None, floor_decode=None, floor_prefill=None, work=None):
    """sides: [(label, --trace-json result with "aggregate")], the first the reference REF, the last the engine X ranked
    against it. Per part (parts merged by groups {row: [parts]}, e.g. a fused MoE launch with the parts it holds): each
    side's decode GPU ms per 1k output tokens and prefill GPU ms per 1k computed prefill tokens (trace_attribution's
    shares over its own work), its GPU ms summed over both step types and its share of the side's traced rank-time (the
    steps' wall summed over the ranks); X's excess = (X - REF) per-1k figures x X's own work, in GPU ms and as a share of
    X's traced rank-time (the time X would not spend at its own work if the part cost REF's per token); floors
    ({part: floor ms per 1k tokens}, decode and prefill) beside them. Rows sorted by X's excess. work {label: dict(mode,
    acceptance, prefill)} (--compare-work, --acceptance, --compare-prefill): that side's work counted by
    work_attribution instead of its saved attribution's (its work source then reads e.g. "rows x 3.5100")."""
    groups = groups or {}
    member = {p: g for g, ps in groups.items() for p in ps}
    data = []
    for label, res in sides:
        ag = res["aggregate"]
        wk = (work or {}).get(label) or {}
        mode, acc = wk.get("mode", "client-log"), wk.get("acceptance")
        at = work_attribution(res, ag, mode, acc, wk.get("prefill", "log"))
        if not at:
            raise ValueError(f"{label}: the --trace-json has no decode / prefill attribution (--aggregate-phase)")
        wall = sum(b["wall_ms"] for b in ag["by_type"].values())
        rows = defaultdict(lambda: dict(dec=0.0, pre=0.0, gpu=0.0))
        for r in at["rows"]:
            k = member.get(r["part"], r["part"])
            rows[k]["dec"] += r["decode_share_ms"]
            rows[k]["pre"] += r["prefill_share_ms"]
            rows[k]["gpu"] += r["decode_share_ms"] + r["prefill_share_ms"]
        src = ag.get("work_source", "trace") if mode == "client-log" else f"{mode} x {acc:.4f}"
        if at.get("prefill_source"):
            src += f", prefill tokens from the {at['prefill_source']}"
        data.append(dict(label=label, out=at["output_tokens"], pre_tok=at["prefill_tokens"], wall=wall, rows=rows,
                         work_source=src, windows=ag["windows"], **({"work": at["work"]} if "work" in at else {})))
    ref, x = data[0], data[-1]
    fl = lambda f, k: sum(v for p, v in (f or {}).items() if member.get(p, p) == k) if f else None
    out = []
    for k in dict.fromkeys(list(x["rows"]) + list(ref["rows"])):
        row = dict(part=k)
        for d in data:
            v = d["rows"].get(k, dict(dec=0.0, pre=0.0, gpu=0.0))
            row[d["label"]] = dict(decode_ms_per_1k_output=1e3 * v["dec"] / d["out"] if d["out"] else None,
                                   prefill_ms_per_1k_prefill=1e3 * v["pre"] / d["pre_tok"] if d["pre_tok"] else None,
                                   gpu_ms=v["gpu"], share_of_rank_time=v["gpu"] / d["wall"] if d["wall"] else None)
        a, b = row[ref["label"]], row[x["label"]]
        exc = 0.0
        if a["decode_ms_per_1k_output"] is not None and b["decode_ms_per_1k_output"] is not None:
            exc += (b["decode_ms_per_1k_output"] - a["decode_ms_per_1k_output"]) * x["out"] / 1e3
        if a["prefill_ms_per_1k_prefill"] is not None and b["prefill_ms_per_1k_prefill"] is not None:
            exc += (b["prefill_ms_per_1k_prefill"] - a["prefill_ms_per_1k_prefill"]) * x["pre_tok"] / 1e3
        row["excess_gpu_ms"] = exc
        row["excess_share"] = exc / x["wall"] if x["wall"] else None
        # every later side's excess over the reference at its own work, split into decode and prefill (the comment's
        # columns): decode = (S - REF) ms per 1k output x S's output tokens, prefill likewise, each / S's rank-time
        row["excess_by_side"] = {}
        for d in data[1:]:
            s = row[d["label"]]
            dec = ((s["decode_ms_per_1k_output"] - a["decode_ms_per_1k_output"]) * d["out"] / 1e3
                   if a["decode_ms_per_1k_output"] is not None and s["decode_ms_per_1k_output"] is not None else 0.0)
            pre = ((s["prefill_ms_per_1k_prefill"] - a["prefill_ms_per_1k_prefill"]) * d["pre_tok"] / 1e3
                   if a["prefill_ms_per_1k_prefill"] is not None and s["prefill_ms_per_1k_prefill"] is not None else 0.0)
            row["excess_by_side"][d["label"]] = dict(
                decode_share=dec / d["wall"] if d["wall"] else None, prefill_share=pre / d["wall"] if d["wall"] else None,
                share=(dec + pre) / d["wall"] if d["wall"] else None)
        row["floor_decode_ms_per_1k_output"] = fl(floor_decode, k)
        row["floor_prefill_ms_per_1k_prefill"] = fl(floor_prefill, k)
        out.append(row)
    out.sort(key=lambda r: -r["excess_gpu_ms"])
    return dict(reference=ref["label"], engine=x["label"], rows=out,
                sides=[{k: v for k, v in d.items() if k != "rows"} for d in data])


def compare_markdown(cmp):
    labels = [s["label"] for s in cmp["sides"]]
    f = _dash
    L = ["| rank | part | " + " | ".join(f"{l} decode ms/1k out" for l in labels) + " | floor decode ms/1k out | "
         + " | ".join(f"{l} prefill ms/1k prefill" for l in labels) + " | floor prefill ms/1k prefill | "
         + " | ".join(f"{l} share of rank-time" for l in labels) + f" | {cmp['engine']} excess GPU ms | excess share |",
         "|---|---|" + "---|" * (3 * len(labels) + 4)]
    for i, r in enumerate(cmp["rows"]):
        L.append(f"| {i + 1} | {r['part']} | " + " | ".join(f(r[l]['decode_ms_per_1k_output']) for l in labels)
                 + f" | {f(r['floor_decode_ms_per_1k_output'])} | "
                 + " | ".join(f(r[l]['prefill_ms_per_1k_prefill']) for l in labels)
                 + f" | {f(r['floor_prefill_ms_per_1k_prefill'])} | "
                 + " | ".join(f"{100 * r[l]['share_of_rank_time']:.1f} %" if r[l]['share_of_rank_time'] is not None else "-"
                              for l in labels)
                 + f" | {r['excess_gpu_ms']:.0f} | {f(None if r['excess_share'] is None else 100 * r['excess_share'], 1)} % |")
    L.append("")
    for s in cmp["sides"]:
        L.append(f"{s['label']}: windows {s['windows']}, work source {s['work_source']}, {s['out']:.0f} output tokens, "
                 f"{s['pre_tok']:.0f} computed prefill tokens, traced rank-time {s['wall']:.0f} ms")
        if s.get("work"):
            k = s["work"]
            how = (f"{k['decode_only_rows']:.0f} on {k['decode_only_steps']} decode-only steps, "
                   f"{k['prefill_rows_traced'] + k['prefill_rows_log']:.0f} on {k['prefill_steps']} prefill-carrying steps "
                   f"({k['prefill_rows_log']:.0f} from the log's Mix lines)" if k["mode"] == "rows" else
                   f"{k['decode_only_steps'] + k['prefill_steps']} decode-only and prefill-carrying steps x the decode-only "
                   f"steps' mean {k['decode_only_rows'] / k['decode_only_steps']:.2f}")
            L.append(f"  ({k['rows']:.0f} decode request-steps: {how}; x {k['acceptance']:.4f}; AgentX credited "
                     f"{k['agentx_output_tokens']:.0f}, {k['agentx_output_tokens'] / k['rows']:.3f} per request-step)")
    return L


def compare_windows(sides, groups=None, units_basis=None, work=None):
    """--compare-windows: the last side's excess share per part in each of its aggregate's windows alone. The last
    side must be a full --trace-json (its "windows"); each window is re-aggregated (trace_aggregate, the same work
    source; client-log: AgentX output tokens and the log's computed prefill tokens of that window) and compared with the
    reference's whole aggregate (compare_traces). A window without a decode-only step has no decode / prefill split
    and is listed as skipped. Per part (and the total over every part): the per-window excess shares, their mean,
    population SD, min, max and range: the window-to-window spread a whole-trace value is judged with. With
    units_basis (out, pre_tok, wall_ms: excess_units' fixed basis) each window also carries decode_excess_ms_per_1k and
    prefill_excess_ms_per_1k (the window side's per-1k figures minus the reference's whole ones) and fixed_mix_share
    (those x the basis's tokens / 1e3 / the basis's wall), with their statistics; without it the result is unchanged.
    work (see compare_traces): a side's output tokens per window by work_attribution (decode request-steps of that
    window x the side's acceptance)."""
    label, res = sides[-1]
    ag0 = res.get("aggregate") or {}
    if "windows" not in res or not isinstance(res["windows"], list):
        raise ValueError(f"{label}: --compare-windows needs a full --trace-json (with its windows)")
    src = ag0.get("work_source", "trace")
    if src != "client-log":
        raise ValueError(f"{label}: --compare-windows needs a --work-source client-log aggregate (got {src})")
    vals, used, skipped = defaultdict(dict), [], []
    wl = (work or {}).get(label) or {}
    for w in ag0["windows"]:
        ag = trace_aggregate(res, None, {w})
        ag["work_source"] = src
        ag["attribution"] = trace_attribution(ag, prefill_tokens=ag["prefill_tokens"])
        if ag["attribution"] and wl:
            ag["attribution"] = work_attribution(res, ag, wl.get("mode", "client-log"), wl.get("acceptance"),
                                                 wl.get("prefill", "log"))
        if not ag["attribution"]:
            skipped.append(w)
            continue
        used.append(w)
        wk = {k: v for k, v in (work or {}).items() if k == sides[0][0]}
        cmp = compare_traces([sides[0], (f"{label}@{w}", {"aggregate": ag})], groups, work=wk)
        tot = dict(share=0.0, decode_share=0.0, prefill_share=0.0)
        if units_basis:
            tot.update(decode_excess_ms_per_1k=0.0, prefill_excess_ms_per_1k=0.0, fixed_mix_share=0.0)
        for r in cmp["rows"]:
            e = r["excess_by_side"][f"{label}@{w}"]
            if units_basis:
                e = dict(e, **_units_excess(r[sides[0][0]], r[f"{label}@{w}"], units_basis))
            vals[r["part"]][w] = e
            for k in tot:
                tot[k] += e[k] or 0.0
        vals[TOTAL_ROW][w] = tot

    def stats(xs):
        if not xs:
            return dict(n=0, mean=None, sd=None, min=None, max=None, range=None)
        m = sum(xs) / len(xs)
        return dict(n=len(xs), mean=m, sd=(sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5, min=min(xs), max=max(xs),
                    range=max(xs) - min(xs))
    keys = ("share", "decode_share", "prefill_share") + (UNIT_KEYS if units_basis else ())
    parts = {}
    for p, byw in vals.items():
        parts[p] = dict(per_window={str(w): v for w, v in byw.items()},
                        **{k: stats([v[k] for v in byw.values() if v.get(k) is not None]) for k in keys})
    return dict(engine=label, reference=sides[0][0], windows=used, skipped=skipped, parts=parts)


UNIT_KEYS = ("decode_excess_ms_per_1k", "prefill_excess_ms_per_1k", "fixed_mix_share")


def _units_excess(ref, side, basis):
    """ref, side: compare_traces' per-side cells of one part; basis (out, pre_tok, wall_ms): the per-1k excess of each
    kind (side - ref; None where either side has no figure) and the fixed-mix share, that excess at the basis's work
    over the basis's rank time."""
    out, pre, wall = basis
    d = (side["decode_ms_per_1k_output"] - ref["decode_ms_per_1k_output"]
         if side["decode_ms_per_1k_output"] is not None and ref["decode_ms_per_1k_output"] is not None else None)
    q = (side["prefill_ms_per_1k_prefill"] - ref["prefill_ms_per_1k_prefill"]
         if side["prefill_ms_per_1k_prefill"] is not None and ref["prefill_ms_per_1k_prefill"] is not None else None)
    return dict(decode_excess_ms_per_1k=d, prefill_excess_ms_per_1k=q,
                fixed_mix_share=((d or 0.0) * out + (q or 0.0) * pre) / 1e3 / wall if wall else None)


def excess_units(cmp, cw, basis, min_pp=2.0, scales=(1.0,), cw_ref=None):
    """--excess-units: per part (and the total) of the last side against the reference, in units that do not move
    when other parts change: the whole trace's decode excess ms per 1k output tokens and prefill excess ms per 1k
    computed prefill tokens (side - reference, compare_traces), their window mean, SD and SE (cw: compare_windows with
    the same basis), and the fixed-mix share = (decode excess x basis output + prefill excess x basis prefill tokens) /
    1e3 / basis rank time with its window SD and SE (pp of the basis's rank time). basis (out, pre_tok, wall_ms): the
    work and rank time a criterion is fixed at (e.g. a baseline trace's). The tolerance min_pp of the basis's rank
    time is min_pp/100 x wall / out x 1e3 ms per 1k output tokens if all of it is decode excess, or min_pp/100 x wall /
    pre x 1e3 ms per 1k prefill tokens if all of it is prefill; scales: those two when the rank time per unit of work
    is F x the basis's (a share criterion of min_pp at a smaller rank time is a smaller excess in ms). cw_ref
    (--excess-both-windows: compare_windows of the reference's own windows against the last side's whole trace, the
    same basis) adds each part's reference window SE and the two sides' combined SE = sqrt(SE_last^2 + SE_ref^2) with
    z = the whole excess / combined SE, per unit (row "both_windows"): whether two traces of one engine (a drift test)
    or two builds differ beyond both traces' own window spread."""
    ref, last = cmp["reference"], cmp["engine"]
    out, pre, wall = basis
    rows = []
    for r in cmp["rows"] + [None]:
        p = TOTAL_ROW if r is None else r["part"]
        if r is None:
            u = {k: sum((x["units"][k] or 0.0) for x in rows) for k in UNIT_KEYS}
        else:
            u = _units_excess(r[ref], r[last], basis)
        st = (cw["parts"].get(p) or {}) if cw else {}
        se = lambda k: (st[k]["sd"] / st[k]["n"] ** 0.5) if st.get(k) and st[k].get("sd") is not None and st[k]["n"] else None
        # the part's excess scaled down to min_pp of the basis's rank time, its decode / prefill split kept, and the
        # last side's per-1k figures that would put it there (reference + that excess)
        k = (min_pp / 100.0 / u["fixed_mix_share"]) if u["fixed_mix_share"] and u["fixed_mix_share"] > min_pp / 100.0 else None
        rf = None if r is None else r[ref]
        at = dict(decode_excess_ms_per_1k=None if k is None or u["decode_excess_ms_per_1k"] is None else k * u["decode_excess_ms_per_1k"],
                  prefill_excess_ms_per_1k=None if k is None or u["prefill_excess_ms_per_1k"] is None else k * u["prefill_excess_ms_per_1k"])
        at.update(decode_target_ms_per_1k=None if rf is None or at["decode_excess_ms_per_1k"] is None
                  else rf["decode_ms_per_1k_output"] + at["decode_excess_ms_per_1k"],
                  prefill_target_ms_per_1k=None if rf is None or at["prefill_excess_ms_per_1k"] is None
                  else rf["prefill_ms_per_1k_prefill"] + at["prefill_excess_ms_per_1k"])
        rows.append(dict(part=p, units=u, at_tolerance=at, reference_decode_ms_per_1k=None if rf is None else rf["decode_ms_per_1k_output"],
                         reference_prefill_ms_per_1k=None if rf is None else rf["prefill_ms_per_1k_prefill"],
                         window={k_: dict(st.get(k_) or {}, se=se(k_)) for k_ in UNIT_KEYS}))
        if cw_ref is not None:
            sr = cw_ref["parts"].get(p) or {}
            se_r = lambda k: (sr[k]["sd"] / sr[k]["n"] ** 0.5) if sr.get(k) and sr[k].get("sd") is not None and sr[k]["n"] else None
            both = {}
            for k_ in UNIT_KEYS:
                a_, b_ = se(k_), se_r(k_)
                c_ = (a_ ** 2 + b_ ** 2) ** 0.5 if a_ is not None and b_ is not None else None
                both[k_] = dict(se_last=a_, se_reference=b_, se_combined=c_,
                                z=u[k_] / c_ if c_ and u[k_] is not None else None)
            rows[-1]["both_windows"] = both
    tol = {f: dict(decode_ms_per_1k=min_pp / 100.0 * wall * f / out * 1e3 if out else None,
                   prefill_ms_per_1k=min_pp / 100.0 * wall * f / pre * 1e3 if pre else None,
                   basis_gpu_ms=min_pp / 100.0 * wall * f) for f in scales}
    rows[:-1] = sorted(rows[:-1], key=lambda x: -(x["units"]["fixed_mix_share"] or 0.0))
    return dict(reference=ref, engine=last, basis=dict(out=out, pre_tok=pre, wall_ms=wall), min_pp=min_pp,
                tolerance=tol, rows=rows, **({"reference_windows": cw_ref["windows"]} if cw_ref is not None else {}))


def excess_units_markdown(x):
    f = _dash
    b = x["basis"]
    L = [f"{x['engine']} against {x['reference']} at a fixed basis: {b['out']:.0f} output tokens, {b['pre_tok']:.0f} "
         f"computed prefill tokens, rank time {b['wall_ms']:.0f} ms; fixed-mix share = (decode excess x output + "
         f"prefill excess x prefill tokens) / 1e3 / rank time; window SD population, SE = SD / sqrt(windows)", "",
         "| part | decode excess ms/1k out | window mean | SD | SE | prefill excess ms/1k prefill | window mean | SD | SE "
         "| fixed-mix share % | window mean % | SD (pp) | SE (pp) | decode excess / tolerance | prefill excess / tolerance |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    t1 = x["tolerance"].get(1.0) or next(iter(x["tolerance"].values()))
    for r in x["rows"]:
        u, w = r["units"], r["window"]
        g = lambda k, s: w[k].get(s)
        pc = lambda v: None if v is None else 100 * v
        L.append(f"| {r['part']} | {f(u['decode_excess_ms_per_1k'])} | {f(g('decode_excess_ms_per_1k', 'mean'))} | "
                 f"{f(g('decode_excess_ms_per_1k', 'sd'))} | {f(g('decode_excess_ms_per_1k', 'se'))} | "
                 f"{f(u['prefill_excess_ms_per_1k'], 3)} | {f(g('prefill_excess_ms_per_1k', 'mean'), 3)} | "
                 f"{f(g('prefill_excess_ms_per_1k', 'sd'), 3)} | {f(g('prefill_excess_ms_per_1k', 'se'), 3)} | "
                 f"{f(pc(u['fixed_mix_share']))} | {f(pc(g('fixed_mix_share', 'mean')))} | "
                 f"{f(pc(g('fixed_mix_share', 'sd')))} | {f(pc(g('fixed_mix_share', 'se')))} | "
                 f"{f(None if u['decode_excess_ms_per_1k'] is None or not t1['decode_ms_per_1k'] else u['decode_excess_ms_per_1k'] / t1['decode_ms_per_1k'])} | "
                 f"{f(None if u['prefill_excess_ms_per_1k'] is None or not t1['prefill_ms_per_1k'] else u['prefill_excess_ms_per_1k'] / t1['prefill_ms_per_1k'])} |")
    L += ["", f"a part above {x['min_pp']} pp scaled to it, its decode / prefill split kept: the excess and the last side's "
          f"per-1k figures (reference + excess) at the tolerance", "",
          "| part | reference decode ms/1k out | decode excess at tolerance | last side decode target | reference prefill "
          "ms/1k prefill | prefill excess at tolerance | last side prefill target |", "|---|---|---|---|---|---|---|"]
    for r in x["rows"]:
        a = r["at_tolerance"]
        if a["decode_excess_ms_per_1k"] is None and a["prefill_excess_ms_per_1k"] is None or r["part"] == TOTAL_ROW:
            continue
        L.append(f"| {r['part']} | {f(r['reference_decode_ms_per_1k'])} | {f(a['decode_excess_ms_per_1k'])} | "
                 f"{f(a['decode_target_ms_per_1k'])} | {f(r['reference_prefill_ms_per_1k'], 3)} | "
                 f"{f(a['prefill_excess_ms_per_1k'], 3)} | {f(a['prefill_target_ms_per_1k'], 3)} |")
    if "reference_windows" in x:
        L += ["", f"both sides' window spread (excess_units both_windows): {x['engine']} - {x['reference']} whole, each "
              f"side's window SE ({x['reference']}'s windows {x['reference_windows']}), combined SE = sqrt(SE^2 + SE^2), "
              f"z = excess / combined SE", "",
              "| part | decode excess ms/1k out | SE last / reference / combined | z | prefill excess ms/1k prefill | "
              "SE last / reference / combined | z | fixed-mix share % | SE (pp) last / reference / combined | z |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in x["rows"]:
            u, b2 = r["units"], r.get("both_windows") or {}
            def cell(k, nd, sc=1.0):
                d = b2.get(k) or {}
                v = lambda q: None if d.get(q) is None else sc * d[q]
                return (f"{f(None if u[k] is None else sc * u[k], nd)} | {f(v('se_last'), nd)} / {f(v('se_reference'), nd)} / "
                        f"{f(v('se_combined'), nd)} | {f(d.get('z'))}")
            L.append(f"| {r['part']} | {cell('decode_excess_ms_per_1k', 2)} | {cell('prefill_excess_ms_per_1k', 3)} | "
                     f"{cell('fixed_mix_share', 2, 100.0)} |")
    L += ["", f"tolerance {x['min_pp']} pp of the rank time, as excess at the basis's work (all decode or all prefill), "
          f"when the rank time per unit of work is F x the basis's:", "",
          "| F | rank time ms | tolerance GPU ms | decode ms/1k out | prefill ms/1k prefill |", "|---|---|---|---|---|"]
    for sc, t in x["tolerance"].items():
        L.append(f"| {sc:.4f} | {b['wall_ms'] * sc:.0f} | {t['basis_gpu_ms']:.0f} | {f(t['decode_ms_per_1k'], 3)} | "
                 f"{f(t['prefill_ms_per_1k'], 4)} |")
    return L


TOTAL_ROW = "total (every part)"


def compare_windows_markdown(cw):
    f = lambda v: "-" if v is None else f"{100 * v:.1f}"
    L = [f"{cw['engine']} against {cw['reference']}, one window at a time: windows {cw['windows']}"
         + (f"; skipped (no decode-only step) {cw['skipped']}" if cw["skipped"] else ""), "",
         "| part | mean excess share % | SD (pp) | min % | max % | range (pp) | " + " | ".join(f"w{w}" for w in cw["windows"]) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(cw["windows"])]
    order = sorted(cw["parts"], key=lambda p: (p == TOTAL_ROW, -(cw["parts"][p]["share"]["mean"] or 0.0)))
    for p in order:
        s = cw["parts"][p]["share"]
        pw = cw["parts"][p]["per_window"]
        L.append(f"| {p} | {f(s['mean'])} | {f(s['sd'])} | {f(s['min'])} | {f(s['max'])} | {f(s['range'])} | "
                 + " | ".join(f((pw.get(str(w)) or {}).get("share")) for w in cw["windows"]) + " |")
    return L


def pool_windows(sides, groups=None, basis=None, min_pp=2.0):
    """--pool-windows: the references' own window spread, each alone and all pooled. sides[0] is any full trace (a
    build) whose whole aggregate anchors each window (a window's spread does not depend on it: every window's value is
    the window's per-1k figure less the anchor's); each later side is a reference whose windows are re-aggregated one
    at a time (compare_windows with the fixed basis, as --excess-units --excess-both-windows reads the reference's
    windows). Per part (and the total over every part) and per reference, then for every reference's windows as one
    sample ("pooled"; two traces of one engine whose means differ add that difference to the pooled SD): the window
    count, mean, population SD and SE = SD / sqrt(n) of the decode excess ms per 1k output, the prefill excess ms per
    1k prefill and the fixed-mix share at the basis; and met_below = min_pp - the fixed-mix SE (fractions): under a
    resolution rule that calls an E_P within the reference's SE of min_pp not resolved, the E_P below which a part
    judged against that reference can be called met (and above min_pp + SE, not met)."""
    if len(sides) < 2:
        raise ValueError("--pool-windows needs an anchor side and at least one reference side")
    per = {lab: compare_windows([sides[0], (lab, res)], groups, basis) for lab, res in sides[1:]}

    def stats(xs):
        if not xs:
            return dict(n=0, mean=None, sd=None, se=None)
        m = sum(xs) / len(xs)
        sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        return dict(n=len(xs), mean=m, sd=sd, se=sd / len(xs) ** 0.5)
    parts = []
    for cw in per.values():
        parts += [p for p in cw["parts"] if p not in parts]
    parts = [p for p in parts if p != TOTAL_ROW] + [TOTAL_ROW]
    rows = []
    for p in parts:
        cells, pooled = {}, defaultdict(list)
        for lab, cw in per.items():
            pw = (cw["parts"].get(p) or {}).get("per_window") or {}
            cell = {}
            for k in UNIT_KEYS:
                xs = [v[k] for v in pw.values() if v.get(k) is not None]
                cell[k] = stats(xs)
                pooled[k] += xs
            cells[lab] = cell
        cells["pooled"] = {k: stats(pooled[k]) for k in UNIT_KEYS}
        for c in cells.values():
            se = c["fixed_mix_share"]["se"]
            c["met_below"] = None if se is None else min_pp / 100.0 - se
        rows.append(dict(part=p, by_reference=cells))
    return dict(anchor=sides[0][0], references=list(per), windows={lab: cw["windows"] for lab, cw in per.items()},
                min_pp=min_pp, basis=dict(zip(("out", "pre_tok", "wall_ms"), basis)) if basis else None, rows=rows)


def pool_windows_markdown(pw):
    f = _dash
    pc = lambda v: None if v is None else 100 * v
    labs = pw["references"] + ["pooled"]
    L = [f"the references' own window spread (pool_windows): each reference's windows against {pw['anchor']}'s whole "
         f"trace, alone and pooled ({'; '.join(f'{k} windows {v}' for k, v in pw['windows'].items())}); SD population, "
         f"SE = SD / sqrt(windows); met below = {pw['min_pp']} pp - the fixed-mix SE", "",
         "| part | " + " | ".join(f"{lab} n | {lab} decode SE ms/1k | {lab} prefill SE ms/1k | {lab} fixed-mix SD (pp) | "
                                  f"{lab} fixed-mix SE (pp) | {lab} met below E_P %" for lab in labs) + " |",
         "|---|" + "---|---|---|---|---|---|" * len(labs)]
    for r in pw["rows"]:
        cells = []
        for lab in labs:
            c = r["by_reference"][lab]
            cells.append(f"{c['fixed_mix_share']['n']} | {f(c['decode_excess_ms_per_1k']['se'])} | "
                         f"{f(c['prefill_excess_ms_per_1k']['se'], 3)} | {f(pc(c['fixed_mix_share']['sd']))} | "
                         f"{f(pc(c['fixed_mix_share']['se']))} | {f(pc(c['met_below']))}")
        L.append(f"| {r['part']} | " + " | ".join(cells) + " |")
    return L


# the layer state machine's components (classify) that it gives by the kernel's own symbol, with the RX key (or
# regex) it reads; every other component it gives by position (the phase the layer is in, or the region: prep, head,
# draft). A component given by name and phase (shared expert, post-MoE add) counts as by name.
COMPONENT_NAME_RX = {
    "Engram": ("engram_open", "engram"), K1_MONO: ("k1",), K2_MONO: ("k2",), "sparse MLA": ("mla",),
    "aux: compressor + indexer chain": ("index",), "KV write (SWA insert)": (r"^_swa_rope_insert",),
    "router / top-k": ("router",), PETIT_DISPATCH: ("petit_pre", "petit_dispatch", "petit_fused_moe"),
    "routed MoE": ("petit_stage2", "moe", "moe_aux"), PETIT_COMBINE: ("petit_combine",),
    "post-MoE add + all-reduce": ("add", "ar"), "shared expert": ("shared",),
    "mHC seam pre-attention": ("mhc",), "mHC seam pre-FFN": ("mhc",),
    "qkv_a (+q/kv norm)": (r"^(_rmsnorm_fp8|gluon_rmsnorm_fp8)",),
}


def symbol_booking(kernel, part, spec):
    """How a parts file books a symbol to part: ("name", why) when a rule of that part names the symbol (its "kernel"
    regex matches; "+ at" / "+ between" when the rule also reads neighbours), or when no rule of the part names it but
    a component the part's component-only rules take is one the layer state machine gives by this symbol
    (COMPONENT_NAME_RX); else ("position", why): the part's components hold the symbol by the layer's phase or the
    step's region (prep, head, draft), or the part file's default. A symbol may sit in several parts (one rule per
    step context); this reads one (part, symbol) pair as the reduction booked it."""
    rules = spec.get("parts", [])
    for i, r in enumerate(rules):
        if r["part"] != part or "kernel" not in r or not re.search(r["kernel"], kernel):
            continue
        how = f"parts rule {i} ({r['kernel'][:60]})"
        how += " + at" if r.get("at") else ""
        how += " + between" if r.get("between") else ""
        return "name", how
    comps = []
    for r in rules:
        if r["part"] == part and "kernel" not in r and "component" in r:
            rx = re.compile(r["component"])
            comps += [c for c in COMPONENTS if rx.search(c) and c not in comps]
            comps += [g["region"] for g in spec.get("regions", []) if rx.search(g["region"]) and g["region"] not in comps]
    for c in comps:
        for key in COMPONENT_NAME_RX.get(c, ()):
            if (RX[key] if key in RX else re.compile(key)).search(kernel):
                return "name", f"state machine: {c} ({key})"
    if not comps:
        return "position", "default part" if part == spec.get("default", "other") else "no rule"
    return "position", "state machine phase or region: " + ", ".join(comps)


def new_symbols(sides, spec):
    """--symbol-booking: every (step type, part, symbol) of the last side's aggregate whose symbol no earlier side has
    (a build's new kernels against a reference build), with its dispatches per rank-step, ms and how the parts file
    books it (symbol_booking), largest first. The aggregate's symbols sum each window's list of its largest kernels,
    so a symbol below a window's list is missing there: its dispatches and ms are a lower bound (the table says so),
    and a part's change when it is rebooked is read from the parts, not from this row."""
    have = set()
    for _, res in sides[:-1]:
        have |= {x["kernel"] for x in (res.get("aggregate") or {}).get("symbols", [])}
    ag = sides[-1][1]["aggregate"]
    steps = {t: b["steps"] for t, b in ag["by_type"].items()}
    rows = []
    for x in ag.get("symbols", []):
        if x["kernel"] in have:
            continue
        by, why = symbol_booking(x["kernel"], x["part"], spec)
        rows.append(dict(step_type=x["step_type"], part=x["part"], kernel=x["kernel"], dispatches=x["dispatches"],
                         per_step=x["dispatches"] / steps[x["step_type"]] if steps.get(x["step_type"]) else None,
                         total_ms=x["total_ms"], booked_by=by, rule=why))
    rows.sort(key=lambda r: -r["total_ms"])
    return dict(side=sides[-1][0], against=[lab for lab, _ in sides[:-1]], rows=rows)


def new_symbols_markdown(ns, name_width=110):
    f = lambda v, nd=1: "-" if v is None else f"{v:.{nd}f}"
    L = [f"{ns['side']}'s symbols that {', '.join(ns['against'])} have not, and how the parts file books each "
         f"(symbol_booking); ms and dispatches sum only the windows whose symbol list (each window's largest "
         f"kernels) holds the symbol, so a small kernel's are a lower bound, not its total", "",
         "| step type | part | ms | dispatches | per rank-step | booked by | rule | symbol |",
         "|---|---|---|---|---|---|---|---|"]
    for r in ns["rows"]:
        L.append(f"| {r['step_type']} | {r['part']} | {f(r['total_ms'])} | {r['dispatches']} | {f(r['per_step'], 3)} | "
                 f"{r['booked_by']} | {r['rule'].replace('|', '&#124;')} | `{r['kernel'][:name_width]}` |")
    return L


def compare_verdict(cmp, cw, prev, last, min_pp=2.0, spread="sd", top=3):
    """--compare-verdict: each part's excess share in side `last` against side `prev` (both over the same reference,
    compare_traces' excess_by_side): holds when |last - prev| <= max(the part's window-to-window spread in `last`
    (compare_windows' SD, its range with spread="range", or with spread="se" the standard error of the window mean:
    that SD / sqrt(the number of windows it is over, compare_windows' n: the windows kept)), min_pp percentage points)
    and its rank among the top `top` parts (by excess share; None below them) is the same on both sides; changed
    otherwise. The total over every part is judged by the first rule alone. With spread="se" each row also carries
    `sd` and `windows` (the SE is its `spread`).
    `prev` the reference itself (cmp["reference"], whose excess over itself is 0): each part of `last` is judged by its
    own excess share against the reference, holds when |excess share| <= the same tolerance; the rank condition is not
    applied there (every part of the reference ranks alike), so rows carry same_rank None and rank_prev None, and the
    result `against_reference` True. The within flags are those of naming the reference twice (a middle side that is
    the reference's trace again) and judging against that copy."""
    rows = cmp["rows"]
    against_ref = prev == cmp.get("reference")
    keys = ("decode_share", "prefill_share", "share")
    excess = lambda r, lab: dict.fromkeys(keys, 0.0) if against_ref and lab == prev else r["excess_by_side"][lab]
    rank = lambda lab: {r["part"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: -(excess(r, lab)["share"] or 0.0)))
                        if i < top}
    rp, rl = ({} if against_ref else rank(prev)), rank(last)
    out = []
    for r in rows + [None]:
        if r is None:
            p = TOTAL_ROW
            a = {k: sum((excess(x, prev)[k] or 0.0) for x in rows) for k in keys}
            b = {k: sum((excess(x, last)[k] or 0.0) for x in rows) for k in keys}
        else:
            p, a, b = r["part"], excess(r, prev), excess(r, last)
        st = ((cw["parts"].get(p) or {}).get("share") or {}) if cw else {}
        if spread == "se":
            sd, n = st.get("sd"), st.get("n") or 0
            sp = sd / n ** 0.5 if sd is not None and n else None
        else:
            sp = st.get(spread)
        tol = max(sp or 0.0, min_pp / 100.0)
        d = (b["share"] or 0.0) - (a["share"] or 0.0)
        same_rank = None if against_ref else True if r is None else rp.get(p) == rl.get(p)
        row = dict(part=p, prev=a, last=b, delta=d, spread=sp, tolerance=tol,
                   rank_prev=None if r is None else rp.get(p), rank_last=None if r is None else rl.get(p),
                   within=abs(d) <= tol, same_rank=same_rank,
                   verdict="holds" if abs(d) <= tol and same_rank is not False else "changed")
        if spread == "se":
            row.update(sd=st.get("sd"), windows=st.get("n") or 0)
        out.append(row)
    out.sort(key=lambda v: (v["part"] == TOTAL_ROW, -(v["last"]["share"] or 0.0)))
    res = dict(prev=prev, last=last, min_pp=min_pp, spread=spread, top=top, rows=out)
    if against_ref:
        res["against_reference"] = True
    return res


def compare_verdict_markdown(v):
    f = lambda x: "-" if x is None else f"{100 * x:.1f}"
    if v["spread"] == "se":
        rule, cols = "the window mean's SE = window SD / sqrt(windows)", "window SD (pp) | windows | SE (pp)"
        cell = lambda r: f"{f(r['sd'])} | {r['windows']} | {f(r['spread'])}"
    else:
        rule, cols = f"window {v['spread']}", f"window {v['spread']} (pp)"
        cell = lambda r: f(r["spread"])
    if v.get("against_reference"):
        L = [f"{v['last']} against the reference {v['prev']}: holds = |excess share| within max({rule}, "
             f"{v['min_pp']} pp) (no rank condition against the reference itself)", "",
             f"| part | {v['last']} excess decode / prefill / total % | {cols} | tolerance (pp) | rank {v['last']} | "
             f"verdict |", "|---|---|" + "---|" * cols.count("|") + "---|---|---|---|"]
        for r in v["rows"]:
            b = r["last"]
            L.append(f"| {r['part']} | {f(b['decode_share'])} / {f(b['prefill_share'])} / {f(b['share'])} | "
                     f"{cell(r)} | {100 * r['tolerance']:.1f} | {r['rank_last'] or '-'} | **{r['verdict']}** |")
        return L
    L = [f"{v['last']} against {v['prev']}: holds = |change| within max({rule}, {v['min_pp']} pp) and the "
         f"same rank among the top {v['top']}", "",
         f"| part | {v['prev']} decode / prefill / total % | {v['last']} decode / prefill / total % | change (pp) | "
         f"{cols} | tolerance (pp) | rank {v['prev']} / {v['last']} | verdict |",
         "|---|---|---|---|" + "---|" * cols.count("|") + "---|---|---|---|"]
    for r in v["rows"]:
        a, b = r["prev"], r["last"]
        L.append(f"| {r['part']} | {f(a['decode_share'])} / {f(a['prefill_share'])} / {f(a['share'])} | "
                 f"{f(b['decode_share'])} / {f(b['prefill_share'])} / {f(b['share'])} | {100 * r['delta']:+.1f} | "
                 f"{cell(r)} | {100 * r['tolerance']:.1f} | {r['rank_prev'] or '-'} / {r['rank_last'] or '-'} | "
                 f"**{r['verdict']}** |")
    return L


def floor_per_1k(path, tokens):
    """decode_floor.py --out-json parts as {part: floor ms per 1k tokens}, tokens = the tokens one rank's step serves
    (a decode step: batch x acceptance length; an extend round: its new tokens)."""
    d = json.load(open(path))
    return {p["part"]: 1e3 * p["floor_ms"] / tokens for p in d["parts"]}


# --compare-steps: the same sides per rank-step of each step type, the reference's cost at each engine's own work per step


def step_work(res, verify_rows=6):
    """Per step type of a --trace-json result's aggregate: rank-steps, wall ms per rank-step and the work of a rank-step:
    decode requests (the step's traced decode_requests shape; for a TokenSpeed Mix round, whose decode rows are not in
    its trace shapes, the logged Mix lines' decode rows = (extend tokens - prefill tokens) / verify_rows over the Mix
    lines of the aggregated windows, also when a few of the type's steps carry the shape: e.g. a decode-only round
    typed prefill-carrying by its peers') and computed prefill tokens (the attribution's prefill tokens, the server log's
    under --work-source client-log, spread over the prefill-carrying rank-steps); overlap_ms = kernel time - GPU busy
    time per rank-step (kernels on concurrent streams), so parts - overlap + idle = wall."""
    ag = res["aggregate"]
    at = ag.get("attribution") or {}
    mix_rows, mix_lines = log_mix_rows(res, set(ag["windows"]), verify_rows)
    out = {}
    pre_steps = sum(b["steps"] for t, b in ag["by_type"].items() if t != "decode-only")
    for t, b in ag["by_type"].items():
        n = b["steps"]
        if not n:
            continue
        sh = (b.get("shape") or {}).get("decode_requests") or {}
        if t != "decode-only" and mix_lines and sh.get("steps", 0) < n:
            # the steps without the traced shape (Mix rounds) at the logged Mix lines' mean, beside the traced ones
            dec = (sh.get("sum", 0.0) + (n - sh.get("steps", 0)) * mix_rows / mix_lines) / n
            src = "log Mix lines" if not sh.get("steps") else "trace + log Mix lines"
        elif sh.get("steps") and sh.get("sum"):
            dec, src = sh["sum"] / sh["steps"], "trace"
        else:
            dec, src = 0.0, "none"
        pre = 0.0 if t == "decode-only" else (at.get("prefill_tokens") or 0.0) / pre_steps if pre_steps else 0.0
        out[t] = dict(steps=n, wall_ms=b["wall_ms"] / n, idle_ms=b["idle_ms"] / n,
                      overlap_ms=(b["kernel_ms"] - b["busy_ms"]) / n if "kernel_ms" in b and "busy_ms" in b else 0.0,
                      decode_requests=dec,
                      decode_requests_source=src, prefill_tokens=pre,
                      parts={p: v / n for p, v in b["parts"].items()})
    return out


def compare_kernels(sides, parts, decode="decode-only", prefill="prefill-carrying"):
    """sides: [(label, --trace-json result)], the first the reference. Per side and part of `parts`: the part's kernels
    per step type (dispatches, dispatches per rank-step of that type, total ms, us per dispatch, from the aggregate's
    symbols), and the decode decomposition of the attribution's decode ms per 1k output tokens: decode-only dispatches per
    rank-step x their mean us per dispatch = ms per decode-only rank-step; output tokens per rank-step = the
    attribution's output tokens / (decode-only + prefill-carrying rank-steps); ms per 1k = ms per step / tokens per
    step x 1000 (the attribution's decode share: decode-only steps plus prefill-carrying steps at the decode-only mean).
    Each later side's factors are divided by the reference's (ratios multiply to the per-1k ratio). The aggregate
    keeps only each window's largest kernels per step type: decode_unlisted_ms is the part's decode-only ms outside that
    list (the step type's part ms minus its listed kernels'; None without the step type's parts), which these figures
    leave out."""
    out = []
    for part in parts:
        rows = []
        for label, res in sides:
            ag = res["aggregate"]
            at = ag.get("attribution") or {}
            steps = {t: b["steps"] for t, b in ag["by_type"].items()}
            kern = []
            for sym in ag.get("symbols", []):
                if sym["part"] != part:
                    continue
                n = steps.get(sym["step_type"]) or 0
                kern.append(dict(step_type=sym["step_type"], kernel=sym["kernel"], dispatches=sym["dispatches"],
                                 per_rank_step=sym["dispatches"] / n if n else None, total_ms=sym["total_ms"],
                                 us_per_dispatch=sym["us_per_dispatch"]))
            kern.sort(key=lambda k: (k["step_type"], -k["total_ms"]))
            dk = [k for k in kern if k["step_type"] == decode]
            n_dec = steps.get(decode) or 0
            disp = sum(k["dispatches"] for k in dk) / n_dec if n_dec else None
            ms = sum(k["total_ms"] for k in dk)
            us = 1e3 * ms / sum(k["dispatches"] for k in dk) if dk else None
            n_all = (at.get("decode_steps") or 0) + (at.get("prefill_steps") or 0)
            tok = at["output_tokens"] / n_all if at.get("output_tokens") and n_all else None
            step_ms = ms / n_dec if n_dec else None
            per_1k = 1e3 * step_ms / tok if step_ms is not None and tok else None
            bd = ag["by_type"].get(decode) or {}
            unl = bd["parts"].get(part, 0.0) - ms if "parts" in bd else None
            rows.append(dict(label=label, kernels=kern, decode_dispatches_per_step=disp, decode_us_per_dispatch=us,
                             decode_ms_per_step=step_ms, output_tokens_per_rank_step=tok, decode_ms_per_1k_output=per_1k,
                             decode_steps=n_dec, decode_unlisted_ms=unl))
        ref = rows[0]
        for r in rows[1:]:
            q = lambda k: r[k] / ref[k] if r[k] is not None and ref[k] else None
            r["ratio_to_reference"] = dict(
                dispatches_per_step=q("decode_dispatches_per_step"), us_per_dispatch=q("decode_us_per_dispatch"),
                tokens_per_step_inverse=(ref["output_tokens_per_rank_step"] / r["output_tokens_per_rank_step"]
                                         if r["output_tokens_per_rank_step"] and ref["output_tokens_per_rank_step"] else None),
                ms_per_1k=q("decode_ms_per_1k_output"))
        out.append(dict(part=part, sides=rows))
    return out


def compare_kernels_markdown(ck):
    f = _dash
    L = []
    for c in ck:
        L += [f"### {c['part']}", "", "| side | step type | kernel | dispatches | per rank-step | total ms | us/dispatch |",
              "|---|---|---|---|---|---|---|"]
        for r in c["sides"]:
            for k in r["kernels"]:
                name = re.sub(r"\(.*", "", k["kernel"])[:90]
                L.append(f"| {r['label']} | {k['step_type']} | `{name}` | {k['dispatches']} | {f(k['per_rank_step'])} | "
                         f"{k['total_ms']:.1f} | {k['us_per_dispatch']:.1f} |")
        L += ["", "| side | decode-only dispatches per rank-step | us per dispatch | ms per decode-only rank-step | "
              "output tokens per rank-step | decode ms per 1k output |", "|---|---|---|---|---|---|"]
        for r in c["sides"]:
            L.append(f"| {r['label']} | {f(r['decode_dispatches_per_step'])} | {f(r['decode_us_per_dispatch'])} | "
                     f"{f(r['decode_ms_per_step'], 3)} | {f(r['output_tokens_per_rank_step'])} | {f(r['decode_ms_per_1k_output'])} |")
        for r in c["sides"][1:]:
            q = r["ratio_to_reference"]
            L.append(f"\n{r['label']} / {c['sides'][0]['label']}: dispatches per step x{f(q['dispatches_per_step'], 3)}, "
                     f"us per dispatch x{f(q['us_per_dispatch'], 3)}, 1 / tokens per step x{f(q['tokens_per_step_inverse'], 3)}"
                     f" = ms per 1k x{f(q['ms_per_1k'], 3)}")
        for r in c["sides"]:
            u = r.get("decode_unlisted_ms")
            if u is not None and abs(u) > 1e-9:
                tot = u + (r["decode_ms_per_step"] or 0.0) * r["decode_steps"]
                L.append(f"\n{r['label']}: {u:.1f} ms of {c['part']}'s decode-only time ({f(100 * u / tot if tot else None)} %) "
                         f"is in kernels below the trace's per-window kernel list, outside these figures")
        L.append("")
    return L


def _log_mean(x, y):
    """The logarithmic mean L(x, y) = (x - y) / ln(x / y) (x when x == y), of two positive numbers."""
    if x <= 0 or y <= 0:
        raise ValueError(f"the logarithmic mean needs positive values, got {x} and {y}")
    return x if abs(x - y) <= 1e-12 * max(x, y) else (x - y) / math.log(x / y)


DECOMPOSE_FACTORS = (
    ("rows a decode-only rank-step", "r_d",
     "decode request-steps (verify rows) a decode-only rank-step, from the trace's decode_requests shape"),
    ("prefill-carrying steps' rows against decode-only steps'", "m",
     "all decode request-steps / (r_d x every decode-only and prefill-carrying rank-step): above 1 when a "
     "prefill-carrying step carries more decode rows than a decode-only one (decode_request_steps rows)"),
    ("acceptance (tokens a verify row)", "a", "the run's measured acceptance length (--acceptance)"),
    ("output tokens credited a generated token (client-log closure)", "c",
     "the output tokens the attribution divides by / (request-steps x acceptance): 1 when the client log credits the "
     "windows exactly the tokens their traced rows generated"),
)


def _gap_side(label, res, parts, acceptance, verify_rows=6, decode="decode-only", prefill="prefill-carrying"):
    """decompose_gap's figures of one side: the parts' decode ms per 1k output tokens V = b x n, b their booked ms per
    decode-only rank-step (per symbol from the aggregate's list, and per part the booked ms minus its listed kernels':
    the paired-end split to peer wait, split_collective_wait's min-duration split or, for a launch of the parts file's
    collective_per_rank_end, its arrival wait (PER_RANK_END_RULE), and any kernels below the list), n = 1000 x
    (decode-only + prefill-carrying rank-steps) / output tokens = 1000 / (r_d x m x a x c) (DECOMPOSE_FACTORS)."""
    ag = res["aggregate"]
    at = ag.get("attribution") or {}
    d_steps, p_steps, out = at.get("decode_steps") or 0, at.get("prefill_steps") or 0, at.get("output_tokens")
    if not d_steps or not out:
        raise ValueError(f"{label}: no decode-only steps or output tokens in the saved attribution")
    if not acceptance:
        raise ValueError(f"{label}: --decompose-gap needs --acceptance {label}=AL")
    booked = (ag["by_type"].get(decode) or {}).get("parts") or {}
    v = sum(r["decode_share_ms"] for r in at["rows"] if r["part"] in parts) * 1e3 / out
    terms = {}
    listed = defaultdict(float)
    for sym in ag.get("symbols", []):
        if sym["step_type"] != decode or sym["part"] not in parts:
            continue
        terms[("kernel", sym["part"], sym["kernel"])] = dict(
            ms_per_step=sym["total_ms"] / d_steps, per_step=sym["dispatches"] / d_steps, us=sym["us_per_dispatch"])
        listed[sym["part"]] += sym["total_ms"]
    for p in sorted(parts):
        if p in booked or listed.get(p):
            terms[("split", p, "")] = dict(ms_per_step=(booked.get(p, 0.0) - listed.get(p, 0.0)) / d_steps,
                                           per_step=None, us=None)
    b = sum(booked.get(p, 0.0) for p in parts) / d_steps
    dr = decode_request_steps(res, ag, "rows", decode, prefill, verify_rows)
    dsh = ((ag["by_type"].get(decode) or {}).get("shape") or {}).get("decode_requests") or {}
    if not dsh.get("steps") or not dr or not dr.get("rows"):
        raise ValueError(f"{label}: no traced decode_requests shape of its decode-only steps")
    r_d = dsh["sum"] / dsh["steps"]
    rows = dr["rows"]
    m = rows / (r_d * (d_steps + p_steps))
    c = out / (rows * acceptance)
    n = 1e3 * (d_steps + p_steps) / out
    return dict(label=label, decode_ms_per_1k=v, b=b, n=n, decode_steps=d_steps, prefill_steps=p_steps,
                output_tokens=out, request_steps=rows, factors=dict(r_d=r_d, m=m, a=acceptance, c=c),
                terms=[dict(t, kind=k[0], part=k[1], kernel=k[2]) for k, t in terms.items()], closure=v - b * n)


def decompose_gap(sides, row, groups=None, acceptance=None, verify_rows=6, decode="decode-only",
                  prefill="prefill-carrying", rows_fit=None):
    """--decompose-gap ROW: the last side's decode ms per 1k output tokens of ROW (a part, or a --group of parts) minus
    each earlier side's, split into terms that add up to it exactly. A side's figure is V = b x n (trace_attribution's
    decode share: every decode-only and prefill-carrying rank-step at the decode-only step's mean), with b the parts'
    booked ms per decode-only rank-step and n = 1000 / (r_d x m x a x c) rank-steps per 1k output tokens
    (DECOMPOSE_FACTORS). The difference is split by the logarithmic mean (LMDI): with L = L(V_last, V_ref), a factor
    x contributes L x ln(x_last / x_ref) (n's factors with a minus sign), and b's contribution L x ln(b_last / b_ref)
    is shared among its terms in proportion to their change, each term t giving (t_last - t_ref) x L / L(b_last,
    b_ref): the kernels by symbol (ms per decode-only rank-step) and per part its booked ms minus its listed kernels'
    (the paired-end split to "peer wait (in collectives)", and kernels below the per-window list). The terms add up
    to V_last - V_ref; the residual (that difference minus the terms) is rounding.

    rows_fit (LABEL_A, LABEL_B), two sides of one engine at different rows a decode-only rank-step: the line through
    their (r_d, b) gives each reference its b at the last side's r_d, b' = b_ref + slope x (r_d,last - r_d,ref), and the
    same difference is also split as: kernel at equal rows L ln(b_last / b'), the reference's own b change with rows
    L ln(b' / b_ref), and r_d, m, a, c as above (equal_rows)."""
    parts = set((groups or {}).get(row, [row]))
    acc = acceptance or {}
    gs = [_gap_side(label, res, parts, acc.get(label), verify_rows, decode, prefill) for label, res in sides]
    last = gs[-1]
    slope = None
    if rows_fit:
        fa, fb = (next((g for g in gs if g["label"] == x), None) for x in rows_fit)
        if fa is None or fb is None or fa["factors"]["r_d"] == fb["factors"]["r_d"]:
            raise ValueError(f"rows_fit {rows_fit}: two sides of different rows a decode-only rank-step")
        slope = (fa["b"] - fb["b"]) / (fa["factors"]["r_d"] - fb["factors"]["r_d"])
    comps = []
    for ref in gs[:-1]:
        lv = _log_mean(last["decode_ms_per_1k"], ref["decode_ms_per_1k"])
        kb = lv / _log_mean(last["b"], ref["b"])
        terms = []
        key_of = lambda t: (t["kind"], t["part"], t["kernel"])
        rt, lt = ({key_of(t): t for t in g["terms"]} for g in (ref, last))
        for key in list(rt) + [k for k in lt if k not in rt]:
            tr, tl = rt.get(key), lt.get(key)
            vr, vl = (tr or {}).get("ms_per_step", 0.0), (tl or {}).get("ms_per_step", 0.0)
            terms.append(dict(kind=key[0], part=key[1], kernel=key[2], ref=tr, last=tl, ms_per_1k=(vl - vr) * kb))
        norm = []
        for name, key, _doc in DECOMPOSE_FACTORS:
            xr, xl = ref["factors"][key], last["factors"][key]
            norm.append(dict(factor=name, key=key, ref=xr, last=xl, ms_per_1k=-lv * math.log(xl / xr)))
        gap = last["decode_ms_per_1k"] - ref["decode_ms_per_1k"]
        kern = sum(t["ms_per_1k"] for t in terms)
        nsum = sum(t["ms_per_1k"] for t in norm)
        eq = None
        if slope is not None:
            b_eq = ref["b"] + slope * (last["factors"]["r_d"] - ref["factors"]["r_d"])
            eq = dict(slope=slope, b_ref_at_last_rows=b_eq,
                      terms=[dict(term="kernel at equal rows", ms_per_1k=lv * math.log(last["b"] / b_eq)),
                             dict(term="the reference's b from its rows to the last side's (the fit)",
                                  ms_per_1k=lv * math.log(b_eq / ref["b"]))] +
                      [dict(term=t["factor"], ms_per_1k=t["ms_per_1k"]) for t in norm])
            eq["residual"] = gap - sum(t["ms_per_1k"] for t in eq["terms"])
        comps.append(dict(reference=ref["label"], last=last["label"], gap=gap, log_mean=lv, kernel_scale=kb,
                          kernel_terms=terms, kernel_total=kern, normalization_terms=norm, normalization_total=nsum,
                          residual=gap - kern - nsum, equal_rows=eq))
    return dict(row=row, parts=sorted(parts), sides=gs, comparisons=comps, rows_fit=list(rows_fit) if rows_fit else None,
                rows_fit_slope=slope)


def decompose_gap_markdown(dg):
    f = _dash
    L = [f"### {dg['row']}: decode ms per 1k output tokens = b x n (parts: {', '.join(dg['parts'])})", "",
         "| side | decode ms per 1k | b: ms per decode-only rank-step | n: rank-steps per 1k output | decode-only / "
         "prefill-carrying rank-steps | output tokens | request-steps | r_d | m | a | c |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in dg["sides"]:
        q = s["factors"]
        L.append(f"| {s['label']} | {s['decode_ms_per_1k']:.3f} | {s['b']:.4f} | {s['n']:.4f} | {s['decode_steps']} / "
                 f"{s['prefill_steps']} | {s['output_tokens']:.0f} | {s['request_steps']:.0f} | {q['r_d']:.3f} | "
                 f"{q['m']:.4f} | {q['a']:.4f} | {q['c']:.4f} |")
    L.append("")
    for name, key, doc in DECOMPOSE_FACTORS:
        L.append(f"- {key}: {name}: {doc}")
    for c in dg["comparisons"]:
        L += ["", f"#### {c['last']} minus {c['reference']}: {c['gap']:+.3f} ms per 1k (L = {c['log_mean']:.3f}, "
              f"a kernel ms per decode-only rank-step is {c['kernel_scale']:.4f} ms per 1k)", "",
              "| term | part | kernel | " + c["reference"] + ": per rank-step, us each, ms per rank-step | " + c["last"]
              + ": per rank-step, us each, ms per rank-step | ms per 1k |", "|---|---|---|---|---|---|"]

        def cell(t):
            if t is None:
                return "-"
            if t["per_step"] is None:
                return f"{t['ms_per_step']:.4f}"
            return f"{t['per_step']:.3f}, {t['us']:.1f}, {t['ms_per_step']:.4f}"
        for t in c["kernel_terms"]:
            what = "kernel" if t["kind"] == "kernel" else "booked minus listed (to peer wait; below the list)"
            name = re.sub(r"\(.*", "", t["kernel"])[:90]
            L.append(f"| {what} | {t['part']} | {'`' + name + '`' if name else ''} | {cell(t['ref'])} | {cell(t['last'])} | "
                     f"{t['ms_per_1k']:+.3f} |")
        L.append(f"| **kernel time a decode-only rank-step** | | | | | **{c['kernel_total']:+.3f}** |")
        for t in c["normalization_terms"]:
            L.append(f"| normalization: {t['factor']} ({t['key']}) | | | {t['ref']:.4f} | {t['last']:.4f} | "
                     f"{t['ms_per_1k']:+.3f} |")
        L.append(f"| **normalization (rank-steps per 1k output)** | | | | | **{c['normalization_total']:+.3f}** |")
        L.append(f"| **sum of the terms** | | | | | **{c['kernel_total'] + c['normalization_total']:+.3f}** |")
        L.append(f"| gap, residual | | | | | {c['gap']:+.3f}, {c['residual']:+.2e} |")
        eq = c.get("equal_rows")
        if eq:
            L += ["", f"At equal rows (the line through {' and '.join(dg['rows_fit'])}: {eq['slope']:.5f} ms per decode-only "
                  f"rank-step a row; {c['reference']} at {c['last']}'s rows: b' = {eq['b_ref_at_last_rows']:.4f}):", "",
                  "| term | ms per 1k |", "|---|---|"]
            L += [f"| {t['term']} | {t['ms_per_1k']:+.3f} |" for t in eq["terms"]]
            L.append(f"| residual | {eq['residual']:+.2e} |")
    L.append("")
    return L


def compare_steps(sides, shares, groups=None, floors=None, types=("decode-only", "prefill-carrying"), rows_fit=None,
                  prefill="log"):
    """sides: [(label, --trace-json result)], the first the reference REF. Per part (merged by groups; "(idle)" is the
    steps' host gaps; OVERLAP_ROW minus the kernels' overlap on concurrent streams, so the rows add up to the wall) and
    step type of each side: GPU ms per rank-step. For every later side X and its step type t:
    REF-equivalent ms = REF's decode-only ms per decode request x X's decode requests per t step + REF's prefill share
    ms per computed prefill token (trace_attribution) x X's prefill tokens per t step; excess_t = X - REF-equivalent;
    weighted excess share = sum over t of shares[t] x excess_t / X's wall per t step (shares: the step kinds' shares of
    X's rank time, e.g. from e2e_decompose.py --step-kinds of an untraced hour). floors: {type: {part: floor ms per
    rank-step}} (decode_floor.py --out-json). Rows ranked by the last side's weighted excess share; the last side's
    change against the one before it per type.

    rows_fit (LABEL_A, LABEL_B), two sides of one engine at different decode requests per decode-only rank-step
    (--steps-rows-fit; STEPS_ROWS_FIT_RULE): REF's decode cost of a part at r requests is the line through A's and B's
    (requests, decode-only ms) instead of REF's ms per request x r, in both step types' REF-equivalent ms.
    prefill "trace" (--steps-prefill trace; STEPS_PREFILL_RULE): a side's computed prefill tokens per step of a type,
    and so REF's prefill share per token, come from the trace's derived prefill_tokens shape of that type when it covers
    at least 90 % of the type's steps (else the attribution's, as with "log", the default)."""
    groups = groups or {}
    member = {p: g for g, ps in groups.items() for p in ps}

    def grouped(d):
        g = defaultdict(float)
        for p, v in d.items():
            g[member.get(p, p)] += v
        return g
    data = []
    for label, res in sides:
        w = step_work(res)
        at = attribution_with_overlap(res["aggregate"]) or {}
        pre_tok = at.get("prefill_tokens") or 0.0
        if prefill == "trace":
            pre_tok = _steps_trace_prefill(res, w, pre_tok)
        per = {t: grouped(dict(v["parts"], **{"(idle)": v["idle_ms"], OVERLAP_ROW: -v["overlap_ms"]})) for t, v in w.items()}
        pre_cost = grouped({r["part"]: r["prefill_share_ms"] for r in at.get("rows", [])})
        data.append(dict(label=label, work=w, per=per, pre_cost={p: v / pre_tok for p, v in pre_cost.items()} if pre_tok else {}))
    ref = data[0]
    rd = ref["work"].get("decode-only")
    dec_cost = {p: v / rd["decode_requests"] for p, v in ref["per"]["decode-only"].items()} if rd and rd["decode_requests"] else {}
    line = _steps_rows_line(data, rows_fit) if rows_fit else None
    names = list(dict.fromkeys(p for d in data for t in d["per"] for p in d["per"][t]))
    fl = {t: grouped(f) for t, f in (floors or {}).items()}
    rows = []
    for p in names:
        row = dict(part=p, sides={})
        for d in data:
            s = row["sides"][d["label"]] = {t: dict(ms=d["per"][t].get(p, 0.0)) for t in types if t in d["per"]}
            if d is ref:
                continue
            for t, e in s.items():
                wk = d["work"][t]
                dec_ms = (line[p](wk["decode_requests"]) if p in line else 0.0) if line is not None \
                    else dec_cost.get(p, 0.0) * wk["decode_requests"]
                e["ref_equiv_ms"] = dec_ms + ref["pre_cost"].get(p, 0.0) * wk["prefill_tokens"]
                e["excess_ms"] = e["ms"] - e["ref_equiv_ms"]
            s["weighted_excess_share"] = type_weighted_share(shares, {t: (e["excess_ms"], d["work"][t]["wall_ms"])
                                                                      for t, e in s.items()})
        for t in types:
            row.setdefault("floor_ms", {})[t] = fl[t].get(p) if t in fl else None
        if len(data) > 2:
            a, b = row["sides"][data[-2]["label"]], row["sides"][data[-1]["label"]]
            row["change_ms"] = {t: b[t]["ms"] - a[t]["ms"] for t in types if t in a and t in b}
            row["change_weighted_excess_share"] = b["weighted_excess_share"] - a["weighted_excess_share"]
        rows.append(row)
    last = data[-1]["label"]
    rows.sort(key=lambda r: -r["sides"][last]["weighted_excess_share"])
    out = dict(reference=ref["label"], engine=last, shares=shares, types=list(types), rows=rows,
               work={d["label"]: d["work"] for d in data},
               ref_decode_ms_per_request=dec_cost, ref_prefill_ms_per_token=ref["pre_cost"])
    if rows_fit:
        out["rows_fit"] = dict(sides=list(rows_fit), lines={p: dict(a=f.a, slope=f.slope) for p, f in line.items()})
    if prefill != "log":
        out["prefill_source"] = prefill
    return out


STEPS_ROWS_FIT_RULE = (
    "--steps-rows-fit A,B (with --compare-steps): the reference engine's decode cost of a part at r decode requests per "
    "rank-step is the straight line through sides A's and B's (decode requests per decode-only rank-step, the part's "
    "GPU ms per decode-only rank-step), two traces of that engine at different rows; it replaces the reference's ms per "
    "request x r in every later side's reference-equivalent ms of both step types, so a decode-only excess is the side's "
    "part ms minus the reference engine's at the side's own rows (equal rows)")
STEPS_PREFILL_RULE = (
    "--steps-prefill trace (with --compare-steps): a side's computed prefill tokens per rank-step of a step type, and the "
    "tokens its prefill share is divided by, are the trace's derived prefill_tokens shape of that type (the parts file's "
    "step_shape_derived: vLLM's query tokens less 6 a decode request), its mean over the steps that have it, where at "
    "least 90 % of the type's steps have it (the prefill share's divisor: that mean x the type's steps); a side without "
    "the shape (TokenSpeed: the server log's Mix lines) keeps the attribution's tokens (log, the default)")


class _RowsLine:
    """One part's line ms = a + slope x (r - r_a) through two sides' decode-only (rows, ms)."""

    def __init__(self, ra, ma, rb, mb):
        self.ra, self.a = ra, ma
        self.slope = (ma - mb) / (ra - rb)

    def __call__(self, r):
        return self.a + self.slope * (r - self.ra)


def _steps_rows_line(data, rows_fit):
    """--steps-rows-fit: {part: _RowsLine} from the two named sides' decode-only work and part ms."""
    by = {d["label"]: d for d in data}
    if len(rows_fit) != 2 or any(x not in by for x in rows_fit):
        raise ValueError(f"--steps-rows-fit {','.join(rows_fit)}: two --compare-traces labels")
    fa, fb = (by[x] for x in rows_fit)
    wa, wb = fa["work"].get("decode-only"), fb["work"].get("decode-only")
    if not wa or not wb or wa["decode_requests"] == wb["decode_requests"]:
        raise ValueError(f"--steps-rows-fit {','.join(rows_fit)}: two sides of different decode requests per decode-only step")
    parts = set(fa["per"]["decode-only"]) | set(fb["per"]["decode-only"])
    return {p: _RowsLine(wa["decode_requests"], fa["per"]["decode-only"].get(p, 0.0), wb["decode_requests"],
                         fb["per"]["decode-only"].get(p, 0.0)) for p in parts}


def _steps_trace_prefill(res, work, log_tokens):
    """--steps-prefill trace: set each step type's prefill_tokens per rank-step in work (step_work) from the trace's
    prefill_tokens shape where it covers at least 90 % of the type's steps, and return the prefill-carrying steps'
    tokens (the attribution's prefill share's divisor); log_tokens when the trace has no such shape."""
    out = None
    for t, b in res["aggregate"]["by_type"].items():
        sh = (b.get("shape") or {}).get("prefill_tokens") or {}
        if t in work and t != "decode-only" and sh.get("steps") and sh["steps"] >= 0.9 * b["steps"] and sh.get("sum"):
            work[t]["prefill_tokens"] = sh["sum"] / sh["steps"]
            work[t]["prefill_tokens_source"] = "trace"
            if t == "prefill-carrying":
                out = work[t]["prefill_tokens"] * b["steps"]
    return log_tokens if out is None else out


REBOOK_RULE = (
    "--rebook FROM:REGEX=TO (repeatable, with --compare-traces): on every side, before any comparison, the aggregate's "
    "and each window's listed kernels of part FROM whose symbol REGEX searches move to part TO: their GPU ms leave FROM "
    "and join TO per step type (kernels below a window's kernel list stay where the parts file booked them), and the "
    "saved decode/prefill attribution is recomputed from the moved parts on the same work (trace_attribution); wall, "
    "busy, idle and concurrent overlap do not change. It changes no parts file: a booking the baseline-verdict gate "
    "keeps stays as it is, and a comparison states where it moved time. A window's kernel list is its top 4 x --top "
    "symbols a step type: the ms of FROM's kernels below that cut (symbols_cut, which --trace-json records from "
    "2026-12-30) is each move's unlisted_ms, and a warning names it, since a kernel there that REGEX would match "
    "stays in FROM (r3-tk3: _record_expert_load_kernel moved nothing at the default --top)")


def rebook_side(res, rules):
    """--rebook: a copy of one --trace-json result with rules [(from_part, regex, to_part)] applied (REBOOK_RULE), and
    the moves [{rule, step_type, kernels, dispatches, ms, steps}] of its aggregate."""
    import copy
    res = copy.deepcopy(res)
    ag = res["aggregate"]
    moves = []

    def move(by_type, symbols_of, record):
        for i, (src, rx, dst) in enumerate(rules):
            pat = re.compile(rx)
            for t, b in by_type.items():
                moved = disp = 0.0
                names = []
                for sym in symbols_of(t):
                    if sym["part"] != src or not pat.search(sym["kernel"]):
                        continue
                    sym["part"] = dst
                    moved += sym["total_ms"]
                    disp += sym["dispatches"]
                    names.append(sym["kernel"])
                if not names:
                    continue
                b["parts"][src] = b["parts"].get(src, 0.0) - moved
                b["parts"][dst] = b["parts"].get(dst, 0.0) + moved
                if record:
                    moves.append(dict(rule=f"{src}:{rx}={dst}", step_type=t, kernels=len(names), dispatches=disp, ms=moved,
                                      steps=b["steps"]))
    move(ag["by_type"], lambda t: [x for x in ag.get("symbols", []) if x["step_type"] == t], True)
    for w in res.get("windows", []):
        move(w.get("by_type", {}), lambda t, w=w: (w.get("symbols") or {}).get(t, []), False)
    unlisted = defaultdict(float)
    for w in res.get("windows", []):
        for t, parts in (w.get("symbols_cut") or {}).items():
            for p, (_, ms) in parts.items():
                unlisted[(t, p)] += ms
    for i, (src, rx, dst) in enumerate(rules):
        for t in sorted({t for t, p in unlisted if p == src}):
            ms = unlisted[(t, src)]
            for m in moves:
                if m["rule"] == f"{src}:{rx}={dst}" and m["step_type"] == t:
                    m["unlisted_ms"] = ms
            print(f"kernel_components.py --rebook {src}:{rx}={dst}: {ms:.3f} ms of {src} kernels, {t}, are below the "
                  f"windows' kernel lists (4 x --top) and were not searched; raise --top to include them",
                  file=sys.stderr)
    at = ag.get("attribution")
    if at and moves:
        new = trace_attribution(ag, prefill_tokens=at.get("prefill_tokens"), output_tokens=at.get("output_tokens"))
        if new:
            ag["attribution"] = dict(at, rows=new["rows"])
    return res, moves


def rebook_markdown(moves_by_side):
    L = ["| side | rule | step type | kernels | dispatches per rank-step | ms per rank-step moved |", "|---|---|---|---|---|---|"]
    for lab, moves in moves_by_side.items():
        for m in moves:
            n = m["steps"] or 1
            L.append(f"| {lab} | `{m['rule']}` | {m['step_type']} | {m['kernels']} | {m['dispatches'] / n:.2f} | "
                     f"{m['ms'] / n:.4f} |")
    return L


SYMBOL_SUM_RULE = (
    "--symbol-sum NAME=REGEX (repeatable, with --compare-traces): per side and step type, the aggregate's listed "
    "kernels whose symbol REGEX searches (e.g. hipBLASLt's Cijk_), by the part they are booked to (after --rebook): "
    "dispatches and GPU ms per rank-step, and their sum's share of the step type's wall per rank-step; kernels below a "
    "window's kernel list are not counted, so a sum is a lower bound")


def symbol_sums(sides, sums):
    """--symbol-sum: {label: {name: {step_type: {parts: {part: {dispatches, ms}}, ms, dispatches, wall_ms, share}}}}
    (SYMBOL_SUM_RULE); sides [(label, --trace-json result)], sums [(name, regex)]."""
    out = {}
    for lab, res in sides:
        ag = res["aggregate"]
        o = out[lab] = {}
        for name, rx in sums:
            pat = re.compile(rx)
            o[name] = {}
            for t, b in ag["by_type"].items():
                n = b["steps"]
                if not n:
                    continue
                parts = defaultdict(lambda: dict(dispatches=0.0, ms=0.0))
                for sym in ag.get("symbols", []):
                    if sym["step_type"] == t and pat.search(sym["kernel"]):
                        parts[sym["part"]]["dispatches"] += sym["dispatches"] / n
                        parts[sym["part"]]["ms"] += sym["total_ms"] / n
                ms = sum(v["ms"] for v in parts.values())
                o[name][t] = dict(parts=dict(parts), ms=ms, dispatches=sum(v["dispatches"] for v in parts.values()),
                                  wall_ms=b["wall_ms"] / n, share=ms / (b["wall_ms"] / n) if b["wall_ms"] else None)
    return out


def symbol_sums_markdown(ss):
    L = ["| side | kernels | step type | part | dispatches per rank-step | ms per rank-step | share of the step's wall |",
         "|---|---|---|---|---|---|---|"]
    for lab, by in ss.items():
        for name, types in by.items():
            for t, v in types.items():
                for p, x in sorted(v["parts"].items(), key=lambda kv: -kv[1]["ms"]):
                    L.append(f"| {lab} | {name} | {t} | {p} | {x['dispatches']:.2f} | {x['ms']:.4f} | "
                             f"{100 * x['ms'] / v['wall_ms']:.2f} % |")
                L.append(f"| {lab} | {name} | {t} | **all parts** | {v['dispatches']:.2f} | **{v['ms']:.4f}** | "
                         f"**{100 * (v['share'] or 0):.2f} %** (wall {v['wall_ms']:.2f} ms) |")
    return L


RANK_WORK_RULE = (
    "--rank-work (with --compare-traces): each side's computed prefill tokens per DP rank in every trace window, over "
    "the window's prefill-carrying steps: vLLM's from each agent's derived prefill_tokens shape (one agent a rank), "
    "TokenSpeed's from the window's logged rounds per DP rank (prefill_tokens_est, the server log's Prefill/Mix lines); "
    "per window the largest rank's tokens over the ranks' mean, and pooled sum of the windows' largest / sum of their "
    "means. A window sums several steps, so its ratio is at most a step's mean largest-over-mean ratio (the ranks' "
    "excess partly averages out across steps): read two engines' window ratios against each other, not against a "
    "per-step figure")


def rank_work(res, step_type="prefill-carrying"):
    """--rank-work: {windows: [{window, ranks: {rank: tokens}, max, mean, ratio}], pooled_ratio, ...} (RANK_WORK_RULE)."""
    per = {}
    for w in res.get("windows", []):
        wi = w.get("window_index")
        rounds = w.get("rounds")
        if rounds:
            if wi not in per:
                per[wi] = {str(k): float(v.get("prefill_tokens_est") or 0.0) for k, v in rounds.items()}
            continue
        b = (w.get("by_type") or {}).get(step_type) or {}
        sh = (b.get("shape") or {}).get("prefill_tokens") or {}
        if b.get("steps"):
            per.setdefault(wi, {})[w["agent"]] = float(sh.get("sum") or 0.0)
    rows = []
    for wi in sorted(per, key=lambda x: (x is None, x)):
        r = per[wi]
        if len(r) < 2:
            continue
        mean = sum(r.values()) / len(r)
        if mean <= 0:
            continue
        rows.append(dict(window=wi, ranks=r, max=max(r.values()), mean=mean, ratio=max(r.values()) / mean))
    smax, smean = sum(x["max"] for x in rows), sum(x["mean"] for x in rows)
    ratios = [x["ratio"] for x in rows]
    return dict(windows=rows, pooled_ratio=smax / smean if smean else None,
                mean_window_ratio=statistics.mean(ratios) if ratios else None,
                min_window_ratio=min(ratios) if ratios else None, max_window_ratio=max(ratios) if ratios else None,
                source="log rounds" if any(w.get("rounds") for w in res.get("windows", [])) else "trace shape")


def rank_work_markdown(rw_by_side):
    L = ["| side | source | windows | pooled sum of largest / sum of mean | mean window ratio | min | max |",
         "|---|---|---|---|---|---|---|"]
    f = _dash
    for lab, rw in rw_by_side.items():
        L.append(f"| {lab} | {rw['source']} | {len(rw['windows'])} | {f(rw['pooled_ratio'], 3)} | "
                 f"{f(rw['mean_window_ratio'], 3)} | {f(rw['min_window_ratio'], 3)} | {f(rw['max_window_ratio'], 3)} |")
    L += ["", "| side | window | ranks' prefill tokens (largest first) | largest / mean |", "|---|---|---|---|"]
    for lab, rw in rw_by_side.items():
        for x in rw["windows"]:
            toks = ", ".join(f"{v:.0f}" for v in sorted(x["ranks"].values(), reverse=True))
            L.append(f"| {lab} | {x['window']} | {toks} | {x['ratio']:.3f} |")
    return L


def compare_steps_markdown(cs):
    labels = list(cs["work"])
    ref, others, types = labels[0], labels[1:], cs["types"]
    short = {"decode-only": "D", "prefill-carrying": "P"}
    f = _dash
    L = ["| side | step type | rank-steps | wall ms/step | host gaps ms/step | concurrent overlap ms/step | decode requests/step "
         "(source) | computed prefill tokens/step |", "|---|---|---|---|---|---|---|---|"]
    for lab, w in cs["work"].items():
        for t, v in w.items():
            L.append(f"| {lab} | {t} | {v['steps']} | {v['wall_ms']:.2f} | {v['idle_ms']:.2f} | {v['overlap_ms']:.2f} | "
                     f"{v['decode_requests']:.1f} "
                     f"({v['decode_requests_source']}) | {v['prefill_tokens']:.0f} |")
    dec = (f"the line through {' and '.join(cs['rows_fit']['sides'])}'s decode-only ms at the side's decode requests "
           f"(--steps-rows-fit)") if cs.get("rows_fit") else f"{ref}'s decode-only ms per decode request x decode requests"
    L += ["", f"ms per rank-step (D decode-only, P prefill-carrying: a TokenSpeed Mix round); excess = side - {ref}'s cost at "
          f"the side's work per step ({dec} + its prefill share "
          f"per computed prefill token x prefill tokens{' (trace-derived where the trace has them)' if cs.get('prefill_source') == 'trace' else ''}); "
          f"weighted share = sum over types of share x excess / wall per "
          f"step, shares {json.dumps(cs['shares'])}", ""]
    hdr = ["rank", "part"] + [f"{l} {short.get(t, t)} ms" for l in labels for t in types] \
        + [f"floor {short.get(t, t)} ms" for t in types] \
        + [f"{l} excess {short.get(t, t)} ms" for l in others for t in types] + [f"{l} weighted excess share" for l in others]
    if len(labels) > 2:
        hdr += [f"{labels[-1]} - {labels[-2]} {short.get(t, t)} ms" for t in types] + ["change in weighted share"]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for i, r in enumerate(cs["rows"]):
        c = [str(i + 1), r["part"]]
        c += [f(r["sides"][l].get(t, {}).get("ms")) for l in labels for t in types]
        c += [f(r["floor_ms"].get(t)) for t in types]
        c += [f(r["sides"][l].get(t, {}).get("excess_ms")) for l in others for t in types]
        c += [f"{100 * r['sides'][l]['weighted_excess_share']:.1f} %" for l in others]
        if len(labels) > 2:
            c += [f(r["change_ms"].get(t)) for t in types] + [f"{100 * r['change_weighted_excess_share']:+.1f} pt"]
        L.append("| " + " | ".join(c) + " |")
    tot = lambda l: sum(r["sides"][l]["weighted_excess_share"] for r in cs["rows"])
    L += ["", "sum of weighted excess shares: " + ", ".join(f"{l} {100 * tot(l):.1f} %" for l in others)]
    return L


def type_shares(text):
    """TYPE=SHARE,... (--compare-steps, --skew-shares) as {type: share}."""
    return {x.split("=", 1)[0]: float(x.split("=", 1)[1]) for x in text.split(",")}


def type_weighted_share(shares, per_type):
    """per_type {type: (ms per rank-step, wall ms per rank-step)} as one share of rank time: sum over the types of
    shares[type] x ms / wall (types without a share or a wall count 0)."""
    return sum(shares.get(t, 0.0) * ms / wall for t, (ms, wall) in per_type.items() if wall)


def step_floor(path):
    """decode_floor.py --out-json parts as {part: floor ms per rank-step}."""
    return {p["part"]: p["floor_ms"] for p in json.load(open(path))["parts"]}


# --prefill-index-calls: TokenSpeed's gfx950 prefill indexer calls in a kernel trace, and per-key models of them
PINDEX_PACK = "_pack_index_queries_padded"
PINDEX_QTILE = "gluon_dsv41_index_qtile_gfx950"
PINDEX_SELECT = "gluon_dsv41_index_topk_select_gfx950"
PINDEX_BLOCK_MAX = "gluon_dsv41_index_block_max_gfx950"
PINDEX_PER_ROW = "gluon_dsv41_index_topk_gfx950"
PINDEX_CALL_RULE = (
    "a prefill indexer call (tokenspeed_kernel ops/attention/dsv41/_gluon/indexer.py run_dsv41_csa2_index_topk on a "
    "prefill window: one request's rows sharing a page-table row) launches _pack_index_queries_padded (grid x = the "
    "window's rows R), then per logits tile one gluon_dsv41_index_qtile_gfx950 (grid (cdiv(rows, 4), cdiv(width, "
    "256)) workgroups) and one gluon_dsv41_index_topk_select_gfx950 a row; the candidate-source layer (ratio 1) adds "
    "gluon_dsv41_index_block_max_gfx950 and a second select. A call is one GPU agent's dispatches from one pack to "
    "the next; a call with a gluon_dsv41_index_topk_gfx950 (the per-row scorer: decode rows, candidate consumers) is "
    "not a prefill window and is left out. R = the pack's workgroups along x; the ratio is 1 with a block_max "
    "dispatch, else 2; the width W = 256 x the first qtile's workgroups along y less 128 (the midpoint of the "
    "256-column rounding); the start S = max(0, ratio x W - R) (rows at positions S .. S + R - 1, row j seeing "
    "(S + j + 1) // ratio keys); key-rows = R (S + (R + 1) / 2) / ratio; qtile us and select us (select + block_max) "
    "the summed dispatch durations.")
PINDEX_FIT_MODEL_RULE = (
    "a C-row call at start S scores C (S + (C + 1) / 2) / R key-rows, so a bench fit T = A + B S / 1000 us "
    "(numerics/range_compare.py fit, B in us per 1k position tokens) gives PS = 1e6 B R / (1000 C) ps per key-row and "
    "US_ROW = (A - PS 1e-6 C (C + 1) / (2 R)) / C us per row")


def pindex_fit_model(ratio, chunk, a_us, b_us_per_1k):
    """PINDEX_FIT_MODEL_RULE: (ps per key-row, us per row) of a fit T = A + B S / 1000 of a C-row call at ratio R."""
    ps = 1e3 * b_us_per_1k * ratio / chunk
    return ps, (a_us - ps * 1e-6 * chunk * (chunk + 1) / (2 * ratio)) / chunk


def pindex_calls(kernels):
    """PINDEX_CALL_RULE over one GPU agent's kernels (load_rocprof dicts, start order): one dict a prefill call with
    rows, ratio, width, start, tiles, qtile_us, select_us and keyrows."""
    out, cur = [], None

    def close():
        if cur and cur["qtile"] and not cur["per_row"]:
            out.append(cur)
    for k in kernels:
        name, us = k["kernel"], (k["end"] - k["start"]) / 1e3
        if name == PINDEX_PACK:
            close()
            cur = {"rows": k["wg_x"], "qtile": [], "select_us": 0.0, "block_max": False, "per_row": False}
        elif cur is None:
            continue
        elif name == PINDEX_QTILE:
            cur["qtile"].append((k["wg_x"], k["wg_y"], us))
        elif name in (PINDEX_SELECT, PINDEX_BLOCK_MAX):
            cur["select_us"] += us
            cur["block_max"] |= name == PINDEX_BLOCK_MAX
        elif name == PINDEX_PER_ROW:
            cur["per_row"] = True
    close()
    for c in out:
        r = 1 if c["block_max"] else 2
        width = 256 * c["qtile"][0][1] - 128
        rows = c["rows"]
        start = max(0, r * width - rows)
        c.update(ratio=r, width=width, start=start, tiles=len(c["qtile"]), qtile_us=sum(t[2] for t in c["qtile"]),
                 keyrows=rows * (start + (rows + 1) / 2) / r)
        del c["qtile"], c["per_row"], c["block_max"]
    return out


def pindex_summary(calls, ps=None, models=None, layers=None):
    """Per ratio: calls, tiles, rows, the rows' token-weighted mean position (sum R (S + R / 2) / sum R), key-rows,
    traced qtile / select ms; with ps {ratio: ps per key-row} the model's qtile ms and traced / model; with models
    {name: (ratio, ps, us_row)} each model's ms; with layers {ratio: N} the computed tokens (rows / N) and every ms
    per 1k of them."""
    res = {}
    for r in sorted({c["ratio"] for c in calls}):
        g = [c for c in calls if c["ratio"] == r]
        rows = sum(c["rows"] for c in g)
        d = {"calls": len(g), "tiles": sum(c["tiles"] for c in g), "rows": rows,
             "mean_position": sum(c["rows"] * (c["start"] + c["rows"] / 2) for c in g) / rows if rows else None,
             "keyrows": sum(c["keyrows"] for c in g), "qtile_ms": sum(c["qtile_us"] for c in g) / 1e3,
             "select_ms": sum(c["select_us"] for c in g) / 1e3}
        if ps and r in ps:
            d["model_qtile_ms"] = ps[r] * d["keyrows"] / 1e9
            d["traced_over_model"] = d["qtile_ms"] / d["model_qtile_ms"] if d["model_qtile_ms"] else None
        for name, (mr, mps, urow) in (models or {}).items():
            if mr == r:
                d.setdefault("models_ms", {})[name] = (mps * d["keyrows"] / 1e6 + urow * rows) / 1e3
        n = (layers or {}).get(r)
        if n and rows:
            d["tokens"] = rows / n
            per = 1e3 / d["tokens"]
            d["per_1k_tokens_ms"] = {"qtile": d["qtile_ms"] * per, "select": d["select_ms"] * per,
                                     **{k: v * per for k, v in d.get("models_ms", {}).items()}}
            if "model_qtile_ms" in d:
                d["per_1k_tokens_ms"]["model_qtile"] = d["model_qtile_ms"] * per
        res[str(r)] = d
    return res


def pindex_windowed(kernels, windows, agent):
    """The kernels starting inside one of agent's windows ({agent: [(start_ns, end_ns)]}, a --trace-json result's
    windows; None keeps all): --prefill-index-calls' and --prefill-index-layers' --index-windows."""
    if windows is None:
        return kernels
    return [k for k in kernels if any(a <= k["start"] < b for a, b in windows.get(agent, ()))]


def prefill_index_calls(paths, windows=None, ps=None, models=None, layers=None):
    """--prefill-index-calls: the prefill indexer calls of rocprofv3 kernel traces (PINDEX_CALL_RULE), cut per GPU
    agent and pooled; windows {agent: [(start_ns, end_ns)]} (a --trace-json result's windows) keeps only the kernels
    starting inside one of their agent's; per ratio pindex_summary."""
    names = {PINDEX_PACK, PINDEX_QTILE, PINDEX_SELECT, PINDEX_BLOCK_MAX, PINDEX_PER_ROW}
    calls = []
    for agent, ks in sorted(load_rocprof(paths).items()):
        ks = pindex_windowed([k for k in ks if k["kernel"] in names], windows, agent)
        calls += [dict(c, agent=agent) for c in pindex_calls(ks)]
    return {"rule": PINDEX_CALL_RULE, "fit_model_rule": PINDEX_FIT_MODEL_RULE, "traces": len(paths),
            "agents": len({c["agent"] for c in calls}),
            "models": {k: {"ratio": v[0], "ps_per_keyrow": v[1], "us_per_row": v[2]} for k, v in (models or {}).items()},
            "layers": {str(k): v for k, v in (layers or {}).items()},
            "per_ratio": pindex_summary(calls, ps, models, layers)}


def prefill_index_markdown(res):
    out = ["| ratio | calls | tiles | rows | mean position of a row | key-rows (1e9) | traced qtile ms | "
           "traced select ms | model qtile ms | traced / model |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r, d in res["per_ratio"].items():
        m, t, mp = d.get("model_qtile_ms"), d.get("traced_over_model"), d["mean_position"]
        out.append(f"| {r} | {d['calls']} | {d['tiles']} | {d['rows']} | {'-' if mp is None else f'{mp:,.0f}'} | "
                   f"{d['keyrows'] / 1e9:.2f} | {d['qtile_ms']:.1f} | {d['select_ms']:.1f} | "
                   f"{'-' if m is None else f'{m:.1f}'} | {'-' if t is None else f'{t:.3f}'} |")
    for r, d in res["per_ratio"].items():
        if "per_1k_tokens_ms" in d:
            out.append(f"ratio {r}: {d['tokens']:,.0f} tokens (rows / {res['layers'][r]}); ms per 1k tokens: "
                       + ", ".join(f"{k} {v:.4f}" for k, v in d["per_1k_tokens_ms"].items()))
        for k, v in d.get("models_ms", {}).items():
            m = res["models"][k]
            out.append(f"ratio {r}: model {k} ({m['ps_per_keyrow']:.4f} ps a key-row, {m['us_per_row']:.5f} us a row): "
                       f"{v:.1f} ms")
    return out


def prefill_index_args(ap, a):
    """--prefill-index-calls' options as (windows, ps, models, layers); a malformed one is a usage error."""
    ps, models, layers = {}, {}, {2: 3}
    for spec in a.ps_per_keyrow:
        k, sep, v = spec.partition("=")
        try:
            if not sep or k not in ("1", "2"):
                raise ValueError
            ps[int(k)] = float(v)
        except ValueError:
            ap.error(f"--ps-per-keyrow {spec!r}: RATIO=PS with RATIO 1 or 2")
    for flag, specs, n in (("--index-model", a.index_model, 3), ("--index-fit-model", a.index_fit_model, 4)):
        for spec in specs:
            name, sep, rest = spec.partition("=")
            parts = rest.split(":")
            try:
                if not sep or not name or len(parts) != n or parts[0] not in ("1", "2"):
                    raise ValueError
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                ap.error(f"{flag} {spec!r}: NAME=RATIO:" + ("PS:US_ROW" if n == 3 else "C:A_US:B_US_PER_1K")
                         + " with RATIO 1 or 2")
            r = int(parts[0])
            if n == 3:
                models[name] = (r, vals[0], vals[1])
            else:
                if vals[0] < 1:
                    ap.error(f"{flag} {spec!r}: C >= 1 rows")
                models[name] = (r, *pindex_fit_model(r, int(vals[0]), vals[1], vals[2]))
    for spec in a.index_layers:
        k, sep, v = spec.partition("=")
        if not sep or k not in ("1", "2") or not v.isdigit() or int(v) < 1:
            ap.error(f"--index-layers {spec!r}: RATIO=N with RATIO 1 or 2 and N >= 1")
        layers[int(k)] = int(v)
    windows = None
    if a.index_windows:
        keep = window_set(a.aggregate_windows)
        windows = {}
        for w in json.load(open(a.index_windows))["windows"]:
            if keep is None or w.get("window_index") in keep:
                windows.setdefault(w["agent"], []).append((w["steps_start_ns"], w["steps_end_ns"]))
    return windows, ps, models, layers


# --prefill-index-layers: every indexer launch of the prefill-carrying steps by layer slot, both engines
PILAYER_TS = re.compile(r"^(_pack_index_queries_padded|gluon_dsv41_index_[a-z0-9_]+)$")
PILAYER_VLLM = re.compile(r"^(_pa_mqa_logits_mxfp4|radix_topk|indexer_mxfp4|_prepare_candidates|_remap_compact_topk|"
                          r"_prefill_topk_global_slots)|topKPerRow")
PILAYER_WALK32, PILAYER_PREFILL32 = "gluon_dsv41_index_walk32_gfx950", "gluon_dsv41_index_prefill32_gfx950"
PILAYER_SCHED = "_pa_mqa_logits_mxfp4_sched_kernel"   # vLLM's per-step schedule, launched before layer 2's MoE
PILAYER_ANCHOR = r"^MegaMoEStage1|^megamoe_stage1|^moe_fused_ep8"   # one launch a layer: the MoE's (first) stage
PILAYER_SLOTS = (2, 8, 14, 20, 24, 28, 32, 36)   # the checkpoint's index_source_layer_ids: 3 ratio-2, source, 4 consumers
PILAYER_RULE = (
    "--prefill-index-layers (with --trace; --index-engine ts|vllm): per GPU agent, a layer group is a run of indexer "
    "launches (ts: _pack_index_queries_padded and gluon_dsv41_index_*; vllm: _pa_mqa_logits_mxfp4*, radix_topk*, "
    "indexer_mxfp4*, topKPerRow*, _prepare_candidates*, _remap_compact_topk*, _prefill_topk_global_slots*) between "
    "two launches of --index-layer-anchor (default PILAYER_ANCHOR, the MoE's first stage, one launch a layer; a "
    "group of vLLM's per-step schedule launch _pa_mqa_logits_mxfp4_sched_kernel alone joins the next one). A group "
    "is a consumer group when it holds a candidate scorer (ts: gluon_dsv41_index_cand32_gfx950; vllm: a "
    "_pa_mqa_logits_mxfp4 launch with GATHER_1, _prepare_candidates, _remap_compact_topk or indexer_mxfp4_candidate_*, "
    "and no full scan: no indexer_mxfp4_block_scores_* and no _pa_mqa_logits_mxfp4 launch with GATHER_0); "
    "the groups of a step are numbered from 0 after the last consumer group of the step before (slots 0-2 the ratio-2 "
    "full-scan layers 2, 8, 14, slot 3 the candidate source, layer 20, slots 4-7 the consumers, layers 24-36). A step "
    "is prefill-carrying when slot 0 holds a prompt launch (ts: a scorer call whose pack has rows not a multiple of 6, "
    "or a prefill32 or qtile launch; vllm: a _pa_mqa_logits_mxfp4 launch with GATHER_0 and BLOCK_M above 1). Prompt rows of "
    "a step = slot 0's prompt rows (ts: the packs' rows less the last call's when it is the decode call, i.e. its "
    "rows are a multiple of 6 and it runs walk32 or the per-row scorer; vllm: the radix_topk launches' rows after "
    "such launches), its key-rows sum rows x width over slot 0's prompt launches (ts: width = 4,096 x the "
    "walk32 or prefill32 grid y, 256 x qtile y - 128; vllm: 4,096 x the _pa_mqa_logits grid z, the KV split's 64 "
    "tiles of 64 keys), so a ratio-2 key-row is one compressed key a prompt row scores at layer 2. Reported per slot "
    "and kernel: launches and ms per prefill-carrying step and us a launch; per step the prompt rows, key-rows and "
    "the indexer ms of each slot; and fits (numerics/range_compare.py fit_line) of the step's indexer ms on key-rows "
    "and on prompt rows; and the steps binned by key-rows (--index-keyrow-bin, pilayer_bins) with each bin's ms "
    "per layer kind and kernel class (PILAYER_CLASSES).")


def _pilayer_is_index(name, engine):
    return bool((PILAYER_TS if engine == "ts" else PILAYER_VLLM).search(name))


def _pilayer_consumer(group, engine):
    names = [k["kernel"] for k in group]
    if engine == "ts":
        return "gluon_dsv41_index_cand32_gfx950" in names
    if any(n.startswith("indexer_mxfp4_block_scores") or ("_pa_mqa_logits_mxfp4_kernel" in n and "GATHER_0" in n)
           for n in names):
        return False   # a full scan: the ratio-2 layers and the source (decode block scores or a dense walk)
    return any(("_pa_mqa_logits_mxfp4_kernel" in n and "GATHER_1" in n) or n.startswith(
        ("_prepare_candidates", "_remap_compact_topk", "indexer_mxfp4_candidate")) for n in names)


def _pilayer_prompt(group, engine):
    """(is prompt, prompt rows, key-rows) of slot 0's group (PILAYER_RULE)."""
    if engine == "vllm":
        rows = keyrows = 0
        prompt = False
        pending = None
        for k in group:
            n = k["kernel"]
            if n.startswith("_pa_mqa_logits_mxfp4_kernel") and "GATHER_0" in n and not re.search(r"BLOCK_M_1_", n):
                prompt = True
                z = k["grid_wg"] // max(1, k["wg_x"] * k["wg_y"])
                pending = 4096 * z
            elif n.startswith("radix_topk") and pending is not None:
                rows += k["wg_x"]
                keyrows += k["wg_x"] * pending
                pending = None
        return prompt, rows, keyrows
    calls = _pilayer_calls(group)
    if not calls:
        return False, 0, 0

    def width(c):   # the first scorer's: 4,096 x the walk32 or prefill32 grid y, 256 x the qtile grid y - 128
        for k in c["ks"][1:]:
            if k["kernel"] in (PILAYER_WALK32, PILAYER_PREFILL32):
                return 4096 * k["wg_y"]
            if k["kernel"] == PINDEX_QTILE:
                return 256 * k["wg_y"] - 128
        return 0
    pcalls = [c for c in calls if not c["decode"]]
    prompt = any(c["rows"] % 6 for c in pcalls) or any(
        k["kernel"] in (PILAYER_PREFILL32, PINDEX_QTILE) for c in calls for k in c["ks"][1:])
    return prompt, sum(c["rows"] for c in pcalls), sum(c["rows"] * width(c) for c in pcalls)


def _pilayer_calls(group):
    """One TokenSpeed layer group's indexer calls, one _pack_index_queries_padded to the next (as pindex_calls cuts
    them): [{"rows": the pack's grid x, "ks": the pack and the kernels after it, "decode"}], the last call the decode
    call when its rows are a multiple of 6 and it runs walk32 or the per-row scorer (PILAYER_RULE, PILAYER_CALL_RULE)."""
    calls, cur = [], None
    for k in group:
        if k["kernel"] == PINDEX_PACK:
            cur = {"rows": k["wg_x"], "ks": [k], "decode": False}
            calls.append(cur)
        elif cur is not None:
            cur["ks"].append(k)
    if calls:
        last = calls[-1]
        last["decode"] = last["rows"] % 6 == 0 and any(k["kernel"] in (PILAYER_WALK32, PINDEX_PER_ROW)
                                                       for k in last["ks"][1:])
    return calls


PILAYER_CALL_RULE = (
    "ts call_ms: each layer group's calls (one _pack_index_queries_padded to the next), the last one the decode call "
    "when its rows are a multiple of 6 and it runs walk32 or the per-row scorer, every other call a prompt window (a "
    "consumer layer's cand32 decode call counts as a window); "
    "per step the ms of the two-level select (gluon_dsv41_index_two_level_gfx950) in windows and in decode calls, and "
    "of the row select (gluon_dsv41_index_topk_select_gfx950) in windows of at least 288 rows (the pack's rows), in "
    "windows of fewer and in decode calls; and the row selects a TokenSpeed with the one-read radix select routes to "
    "it by default (a call of at least 288 rows, window or decode, whose select follows "
    "gluon_dsv41_index_cand32_gfx950 (candidate rows, 16,384 columns) or gluon_dsv41_index_block_max_gfx950 (the "
    "source's block select, 2,048 picks over the call's scorer width / 8, the width 4,096 x the prefill32 grid y), "
    "at most 36,864 columns: 'radix route >= 288 rows, candidates' and '..., block select')")
PILAYER_RADIX_COLUMNS = 36864


def _pilayer_call_ms(step):
    """PILAYER_CALL_RULE over one TokenSpeed step's layer groups."""
    out = {}
    for g in step:
        for c in _pilayer_calls(g):
            decode = c["decode"]
            width, cand, previous = None, False, None
            for k in c["ks"]:
                ms = (k["end"] - k["start"]) / 1e6
                if k["kernel"] == PILAYER_PREFILL32:
                    width = 4096 * k["wg_y"]
                elif k["kernel"] == "gluon_dsv41_index_cand32_gfx950":
                    width, cand = 16384, True
                if k["kernel"] == "gluon_dsv41_index_two_level_gfx950":
                    key = "two_level decode" if decode else "two_level window"
                elif k["kernel"] == PINDEX_SELECT:
                    key = ("topk_select decode" if decode else
                           "topk_select window >= 288 rows" if c["rows"] >= 288 else "topk_select window < 288 rows")
                    block = previous == PINDEX_BLOCK_MAX
                    columns = width // 8 if width and block else width
                    if c["rows"] >= 288 and (cand or block) and columns and columns <= PILAYER_RADIX_COLUMNS:
                        radix = "radix route >= 288 rows, " + ("block select" if block else "candidates")
                        out[radix] = out.get(radix, 0.0) + ms
                else:
                    previous = k["kernel"]
                    continue
                previous = k["kernel"]
                out[key] = out.get(key, 0.0) + ms
    return out


def prefill_index_layers(paths, engine, windows=None, anchor=None, bin_width=0.25e9):
    """PILAYER_RULE over rocprofv3 kernel traces: {"rule", "engine", "steps", "per_slot": {slot: {kernel: [launches,
    ms] per prefill-carrying step}}, "per_step": [...], "fits": {...}}."""
    anchor = re.compile(anchor or PILAYER_ANCHOR)
    steps = []
    for agent, ks in sorted(load_rocprof(paths).items()):
        ks = pindex_windowed(ks, windows, agent)
        groups, cur = [], []
        for k in ks:
            if _pilayer_is_index(k["kernel"], engine):
                cur.append(k)
            elif anchor.search(k["kernel"]) and cur and not all(x["kernel"] == PILAYER_SCHED for x in cur):
                groups.append(cur)   # a group of vLLM's step schedule launch alone joins the next layer's
                cur = []
        if cur:
            groups.append(cur)
        step, prev_consumer = [], False
        for g in groups:
            cons = _pilayer_consumer(g, engine)
            if prev_consumer and not cons and step:
                steps.append((agent, step))
                step = []
            step.append(g)
            prev_consumer = cons
        if step:
            steps.append((agent, step))
    per_slot, per_step = {}, []
    for agent, step in steps:
        if len(step) != len(PILAYER_SLOTS):
            continue
        prompt, rows, keyrows = _pilayer_prompt(step[0], engine)
        if not prompt:
            continue
        slot_ms, kernel_ms = [], {}
        call_ms = _pilayer_call_ms(step) if engine == "ts" else {}
        for i, g in enumerate(step):
            d = per_slot.setdefault(str(PILAYER_SLOTS[i]), {})
            ms = 0.0
            for k in g:
                us = (k["end"] - k["start"]) / 1e3
                e = d.setdefault(k["kernel"], [0, 0.0])
                e[0] += 1
                e[1] += us / 1e3
                ms += us / 1e3
                kernel_ms[k["kernel"]] = kernel_ms.get(k["kernel"], 0.0) + us / 1e3
            slot_ms.append(ms)
        per_step.append({"agent": agent, "start_ns": step[0][0]["start"], "prompt_rows": rows, "keyrows": keyrows,
                         "slot_ms": slot_ms, "index_ms": sum(slot_ms), "kernel_ms": kernel_ms, "call_ms": call_ms})
    n = len(per_step)
    out = {"rule": PILAYER_RULE, "engine": engine, "traces": len(paths), "steps": n,
           "steps_seen": len(steps), "per_slot": {}, "per_step": per_step, "fits": {}}
    for slot, d in per_slot.items():
        out["per_slot"][slot] = {k: {"launches_per_step": c / n, "ms_per_step": ms / n, "us_per_launch": 1e3 * ms / c}
                                 for k, (c, ms) in sorted(d.items(), key=lambda x: -x[1][1])}
    if n >= 3:
        ys = [s["index_ms"] for s in per_step]
        for name, key, scale in (("index ms on key-rows (1e9)", "keyrows", 1e9), ("index ms on prompt rows (1k)",
                                                                                  "prompt_rows", 1e3)):
            xs = [s[key] / scale for s in per_step]
            try:
                out["fits"][name] = RANGE_COMPARE.fit_line(xs, ys)
            except ValueError:
                out["fits"][name] = None
        out["means"] = {k: sum(s[k] for s in per_step) / n for k in ("prompt_rows", "keyrows", "index_ms")}
        out["means"]["slot_ms"] = [sum(s["slot_ms"][i] for s in per_step) / n for i in range(len(PILAYER_SLOTS))]
        keys = sorted({k for s in per_step for k in s["call_ms"]})
        out["means"]["call_ms"] = {k: sum(s["call_ms"].get(k, 0.0) for s in per_step) / n for k in keys}
    out["bins"] = pilayer_bins(per_step, engine, bin_width)
    return out


PILAYER_CLASSES = {"ts": (("scorer", r"walk32|prefill32|qtile|cand32|index_topk_gfx950$"),
                          ("select", r"topk_select|two_level|block_max"), ("pack", r"^_pack_index")),
                   "vllm": (("scorer", r"^_pa_mqa_logits_mxfp4_kernel|^indexer_mxfp4_(block_scores|candidate_logits)"),
                            ("select", r"^radix_topk|topKPerRow|^indexer_mxfp4_(select|block_seg|block_merge|tokens_select)"),
                            ("other", r"."))}


def pilayer_bins(per_step, engine, width=0.25e9):
    """Prefill-carrying steps binned by key-rows (bins of `width`, 3 steps at least): steps, mean prompt rows,
    indexer ms, ms of the ratio-2 layers (2, 8, 14), the source (20) and the consumers (24-36), and ms per kernel
    class (PILAYER_CLASSES: scorer, select, pack or other, the first class whose regex searches the name)."""
    if not width or width <= 0:
        return []
    bins = {}
    for s in per_step:
        bins.setdefault(int(s["keyrows"] // width), []).append(s)
    out = []
    for b in sorted(bins):
        v = bins[b]
        if len(v) < 3:
            continue
        cls = {}
        for s in v:
            for k, ms in s.get("kernel_ms", {}).items():
                name = next((c for c, rx in PILAYER_CLASSES[engine] if re.search(rx, k)), "other")
                cls[name] = cls.get(name, 0.0) + ms / len(v)
        mean = lambda f: sum(f(s) for s in v) / len(v)  # noqa: E731
        out.append({"lo": b * width / 1e9, "hi": (b + 1) * width / 1e9, "steps": len(v),
                    "prompt_rows": mean(lambda s: s["prompt_rows"]), "index_ms": mean(lambda s: s["index_ms"]),
                    "ratio2_ms": mean(lambda s: sum(s["slot_ms"][:3])), "source_ms": mean(lambda s: s["slot_ms"][3]),
                    "consumer_ms": mean(lambda s: sum(s["slot_ms"][4:])), "class_ms": dict(sorted(cls.items()))})
    return out


def prefill_index_layers_markdown(res):
    out = [f"engine {res['engine']}: {res['steps']} prefill-carrying rank-steps of 8 indexer layer groups "
           f"({res['steps_seen']} steps seen)", "",
           "| layer | kernel | launches a step | ms a step | us a launch |", "|---|---|---|---|---|"]
    for slot, d in res["per_slot"].items():
        for k, v in d.items():
            out.append(f"| {slot} | `{k[:110]}` | {v['launches_per_step']:.2f} | {v['ms_per_step']:.3f} | "
                       f"{v['us_per_launch']:.1f} |")
    if "means" in res:
        m = res["means"]
        out += ["", f"mean a step: prompt rows {m['prompt_rows']:,.0f}, key-rows {m['keyrows'] / 1e9:.3f}e9, indexer ms "
                f"{m['index_ms']:.3f}; per layer " + ", ".join(f"{PILAYER_SLOTS[i]}: {v:.3f}"
                                                                for i, v in enumerate(m["slot_ms"]))]
        if m.get("call_ms"):
            out.append("mean a step by call (PILAYER_CALL_RULE), ms: " + ", ".join(f"{k} {v:.3f}"
                                                                               for k, v in m["call_ms"].items()))
        if res.get("bins"):
            out += ["", "| key-rows bin (1e9) | steps | prompt rows | indexer ms | layers 2-14 ms | layer 20 ms | "
                    "layers 24-36 ms | by kernel class (ms) |", "|---|---|---|---|---|---|---|---|"]
            for b in res["bins"]:
                cls = ", ".join(f"{k} {v:.2f}" for k, v in b["class_ms"].items())
                out.append(f"| {b['lo']:.2f}-{b['hi']:.2f} | {b['steps']} | {b['prompt_rows']:,.0f} | {b['index_ms']:.2f} | "
                           f"{b['ratio2_ms']:.2f} | {b['source_ms']:.2f} | {b['consumer_ms']:.2f} | {cls} |")
        for name, f in res["fits"].items():
            if f:
                out.append(f"fit {name}: intercept {f['intercept']:.3f} ms, slope {f['slope']:.4f}, r2 {f['r2']:.3f}, "
                           f"n {f['n']}")
    return out


# --skew-shares: collective_skew's peer wait of Gluon Petit's MegaMoE split into its causes A-D, weighted by step-type shares
SKEW_CAUSE_A = (("MegaMoECombine", "routed experts"), ("MegaMoECombine", "previous collective ends later"),
                ("MegaMoECombine", "DSpark draft"), ("MegaMoEStage1", "after-arrival excess (peer wait minus arrival wait)"))
SKEW_CAUSE_C = ("attention", "indexer+topk", "dense projections", "norms+elementwise", "shared expert", "router",
                "expert dispatch", "KV cache writes")
SKEW_CAUSE_B_GROUP = "index full scan, ratio 2"
SKEW_CAUSE_B_PARTS = ("indexer+topk", "norms+elementwise")


def skew_cause_split(res, shares, default_type="decode-only"):
    """Splits collective_skew's peer wait (its cause table, ms per rank-step per step type) of Gluon Petit's
    MegaMoEStage1 / MegaMoECombine into four causes:
      A expert-load imbalance: at Combine the late rank's longer routed experts (Stage2), its later Stage1 end and its
        draft Stage2, plus Stage1's after-arrival excess;
      B the prefill indexer's position cost: in prefill-carrying steps, the late rank's extra indexer+topk and
        norms+elementwise before Stage1 of the ratio-2 full-scan layers (late decomposition x instances per step);
      C uneven decode rows: the late rank's other extra pre-Stage1 work (attention, indexer, dense, norms, shared
        expert, router, dispatch, KV writes) less B;
      D host gaps: GPU idle before Stage1 on the late rank (named by the kernel launched after the gap);
      other: the rest (draft, sampling, glue, overlap).
    Each cause per step type in ms per rank-step and as hour share = sum over types of shares[type] x ms / the type's
    traced wall per step."""
    out = dict(shares=shares, types={}, hour_share={})
    for t, c in res["causes"].items():
        rows = defaultdict(float)
        for r in c["rows"]:
            rows[(r["collective"], r["cause"])] += r["ms_per_step"]
        a = sum(rows.get(k, 0.0) for k in SKEW_CAUSE_A)
        b = 0.0
        if t != default_type:
            for g in res["groups"]:
                if g["step_type"] == t and g["collective"] == "MegaMoEStage1" and g["layer_group"].startswith(SKEW_CAUSE_B_GROUP):
                    d = g["late_decomposition_us_per_instance"]
                    b += sum(d.get(p, 0.0) for p in SKEW_CAUSE_B_PARTS) * g["decomposed_instances"] / g["steps"] / 1e3
        cc = sum(rows.get(("MegaMoEStage1", p), 0.0) for p in SKEW_CAUSE_C) - b
        d = rows.get(("MegaMoEStage1", "idle (no kernel: host launch gaps)"), 0.0)
        tot = c["peer_wait_ms_per_step"]
        out["types"][t] = dict(steps=c["steps"], wall_ms_per_step=c["wall_ms_per_step"], peer_wait=tot, A=a, B=b, C=cc, D=d,
                               other=tot - a - b - cc - d)
        own = [x["own_part_excess"] for x in c.get("collectives_ms_per_step", {}).values() if "own_part_excess" in x]
        if own:   # PER_RANK_END_RULE: the after-arrival excess of per-rank-ending launches, booked to their own part
            out["types"][t]["own_part_excess"] = sum(own)
    keys = ["A", "B", "C", "D", "other", "peer_wait"]
    if any("own_part_excess" in v for v in out["types"].values()):   # only then: otherwise the result is unchanged key for key
        for v in out["types"].values():
            v.setdefault("own_part_excess", 0.0)
        keys.append("own_part_excess")
    for k in keys:
        out["hour_share"][k] = type_weighted_share(shares, {t: (v[k], v["wall_ms_per_step"]) for t, v in out["types"].items()})
    return out


def skew_cause_markdown(sp):
    types = list(sp["types"])
    names = dict(A="A expert-load imbalance (Combine: routed experts, Stage1 ends later, draft; Stage1 after-arrival excess)",
                 B="B prefill indexer at the chunk's position (ratio-2 full-scan layers, prefill-carrying steps)",
                 C="C uneven decode rows (the late rank's other pre-Stage1 work, less B)",
                 D="D host gaps before Stage1 (GPU idle on the late rank)", other="other (draft, sampling, glue, overlap)",
                 peer_wait="peer wait (sum)",
                 own_part_excess="not peer wait: per-rank-ending launches' after-arrival excess, booked to their own part")
    L = [f"Peer wait by cause, ms per rank-step; hour share = sum of share x ms / wall per step, shares {json.dumps(sp['shares'])}", "",
         "| cause | " + " | ".join(f"{t} ms/step ({sp['types'][t]['steps']} steps, wall {sp['types'][t]['wall_ms_per_step']:.2f})"
                                    for t in types) + " | hour share |", "|---|" + "---|" * (len(types) + 1)]
    for k in ("A", "B", "C", "D", "other", "peer_wait") + (("own_part_excess",) if "own_part_excess" in sp["hour_share"] else ()):
        L.append(f"| {names[k]} | " + " | ".join(f"{sp['types'][t][k]:.3f}" for t in types) + f" | {sp['hour_share'][k]:.4f} |")
    return L


# --part-overlap: how much of one part's kernel time runs concurrently with other kernels (e.g. the shared expert on the
# aux stream beside Gluon Petit's MegaMoE launches)
def part_overlap(paths, spec, part, other_rx, anchor=None, window_gap_s=1.0, min_steps=3, windows=None):
    """Per step type of a --trace (typed_steps' type, joint over the ranks as trace_windows types them): the kernels of
    `part` (the parts file's classification), their GPU ms per rank-step, the ms of it that runs at the same time as a
    kernel matching other_rx on the same GPU (interval intersection with the union of those kernels), that share, and
    the streams (rocprofv3 Stream_Id) the part's and the other kernels ran on (kernel counts), so a fork onto another
    stream that does or does not run concurrently shows."""
    per, _, _ = typed_steps(load_rocprof(paths), spec, anchor, window_gap_s, min_steps, "--part-overlap", windows)
    orx = re.compile(other_rx)
    by = {}
    for _agent, _wi, _win, _steps, ss in per:
        for st in ss:
            ks = st["ks"]
            b = by.setdefault(st["joint_type"], dict(steps=0, wall_ms=0.0, part_ms=0.0, overlap_ms=0.0, other_ms=0.0,
                                                     part_kernels=0, part_streams=defaultdict(int),
                                                     other_streams=defaultdict(int)))
            b["steps"] += 1
            b["wall_ms"] += st["wall"] / 1e6
            oth = [k for k in ks if orx.search(k["kernel"])]
            iv = union_intervals((k["start"], k["end"]) for k in oth)
            for k in oth:
                b["other_ms"] += (k["end"] - k["start"]) / 1e6
                b["other_streams"][k["stream"]] += 1
            for k, r in zip(ks, st["rows"]):
                if r.get("part") != part:
                    continue
                b["part_kernels"] += 1
                b["part_streams"][k["stream"]] += 1
                b["part_ms"] += (k["end"] - k["start"]) / 1e6
                b["overlap_ms"] += sum(max(0, min(e, k["end"]) - max(s, k["start"])) for s, e in iv) / 1e6
    out = {}
    for t, b in by.items():
        n = b["steps"]
        out[t] = dict(steps=n, wall_ms_per_step=b["wall_ms"] / n, part_ms_per_step=b["part_ms"] / n,
                      overlap_ms_per_step=b["overlap_ms"] / n, other_ms_per_step=b["other_ms"] / n,
                      overlap_share=b["overlap_ms"] / b["part_ms"] if b["part_ms"] else None,
                      part_kernels_per_step=b["part_kernels"] / n, part_streams=dict(b["part_streams"]),
                      other_streams=dict(b["other_streams"]))
    return dict(part=part, other=other_rx, types=out)


def part_overlap_markdown(po):
    L = [f"`{po['part']}` kernels against kernels matching `{po['other']}` on the same GPU (per rank-step, by step type):",
         "", "| step type | rank-steps | wall ms | part ms | part kernels | overlapped ms | overlapped share | "
         "other ms | part streams (kernels) | other streams (kernels) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t, v in po["types"].items():
        sh = "-" if v["overlap_share"] is None else f"{v['overlap_share']:.3f}"
        L.append(f"| {t} | {v['steps']} | {v['wall_ms_per_step']:.2f} | {v['part_ms_per_step']:.3f} | "
                 f"{v['part_kernels_per_step']:.1f} | {v['overlap_ms_per_step']:.3f} | {sh} | {v['other_ms_per_step']:.3f} | "
                 f"{json.dumps(v['part_streams'], sort_keys=True)} | {json.dumps(v['other_streams'], sort_keys=True)} |")
    return L


# --launch-overlap: one symbol's launches against what ran beside them on the GPU's other streams (e.g. a launch forked
# onto a side stream that cannot get a CU while a persistent MoE launch holds them all)
def _short(name, n=70):
    """A kernel name cut to its first n characters (a C++ template's argument list dropped)."""
    name = name.split("(")[0] if name.startswith("void ") else name
    return name if len(name) <= n else name[:n] + "~"


def _pctl(xs, q):
    """The q-quantile (0..1) of xs by linear interpolation (None when empty)."""
    if not xs:
        return None
    xs = sorted(xs)
    f = q * (len(xs) - 1)
    i = int(f)
    return xs[i] if i + 1 >= len(xs) else xs[i] + (xs[i + 1] - xs[i]) * (f - i)


def _lane(k):
    """A kernel's lane: its (Stream_Id, Queue_Id); a captured graph's branches replay on one stream but other queues."""
    return (k["stream"], k.get("queue", ""))


def _other_stream_index(win):
    """{lane: (kernels sorted by start, their starts, the longest duration)} of one window's kernels (_lane)."""
    by = defaultdict(list)
    for k in win:
        by[_lane(k)].append(k)
    out = {}
    for st, ks in by.items():
        ks.sort(key=lambda k: k["start"])
        out[st] = (ks, [k["start"] for k in ks], max(k["end"] - k["start"] for k in ks))
    return out


def _beside(idx, k):
    """The kernels of lanes other than k's that intersect k's [start, end] (LAUNCH_OVERLAP_RULE)."""
    out = []
    for st, (ks, starts, longest) in idx.items():
        if st == _lane(k):
            continue
        j = bisect.bisect_left(starts, k["end"])
        i = bisect.bisect_left(starts, k["start"] - longest)
        out += [o for o in ks[i:j] if o["end"] > k["start"]]
    return out


LAUNCH_OVERLAP_RULE = (
    "A launch's 'beside' kernels are those of its GPU's other lanes (rocprofv3 Stream_Id and Queue_Id: a captured "
    "graph's branches replay on one stream but on other hardware queues) whose [start, end] intersects "
    "its own; 'overlapped us' is the union of those intersections and 'alone us' the rest of its duration. Against the "
    "OTHER regex a launch is 'behind OTHER' when an OTHER launch on another stream had started before it and was still "
    "running at its start, 'OTHER starts during' when one began inside it and none was running at its start, else 'no "
    "OTHER'; 'after OTHER ends' is the launch's end minus the last end of the OTHER launches beside it (a launch that "
    "could not get a CU until OTHER left ends a few us after it). The race lead is the start of the OTHER launch on "
    "another lane whose start is nearest the launch's (within the reach, 2,000 us by default) minus the launch's start: "
    "at or below 0 OTHER started first. --launch-overlap-split REGEX splits the launches by whether their step holds a "
    "kernel matching REGEX.")
# appended to LAUNCH_OVERLAP_RULE in a result that uses either flag, so a result without them keeps its rule text
LAUNCH_OVERLAP_GRID_RULE = (
    "--launch-overlap-split-wg REGEX splits them instead by the largest workgroup count among their step's kernels "
    "matching REGEX ('wg N', 'wg -' when none): a GEMM whose grid follows the step's rows (e.g. DeepSeek V4.1's wq_b, "
    "the step's largest gluon_mm_mxfp8_gfx950 grid) classes each step by its row range. --launch-overlap-by-grid adds "
    "each launch's own workgroup count to its class ('own wg N'), so one symbol's launches of several shapes (one GEMM "
    "kernel serving several projections) are read apart.")
# appended in a result that uses --launch-overlap-grid-bins
LAUNCH_OVERLAP_GRID_BINS_RULE = (
    "--launch-overlap-grid-bins NAME=LO-HI,... classes each launch instead by the first named inclusive range holding "
    "its own workgroup count ('own wg NAME', 'own wg other' outside every range): a kernel launching one workgroup a "
    "row (e.g. a router top-k) is read by row range.")


def parse_grid_bins(text):
    """--launch-overlap-grid-bins: [(name, lo, hi)] from 'NAME=LO-HI,...' (inclusive workgroup bounds, LO <= HI)."""
    out = []
    for item in (x for x in text.split(",") if x.strip()):
        name, _, rng = item.partition("=")
        lo, _, hi = rng.partition("-")
        if not name or not lo.strip().isdigit() or not hi.strip().isdigit() or int(lo) > int(hi):
            raise ValueError(f"--launch-overlap-grid-bins: {item!r} is not NAME=LO-HI with LO <= HI")
        out.append((name.strip(), int(lo), int(hi)))
    if not out:
        raise ValueError("--launch-overlap-grid-bins: no range")
    return out


def _grid_bin(bins, wg):
    """The first of bins (parse_grid_bins) holding the workgroup count wg, else 'other'."""
    return next((name for name, lo, hi in bins if lo <= wg <= hi), "other")


def _nearest_other_lead(idx, k, orx, reach_ns):
    """OTHER's start minus k's start (ns) for the launch matching orx on another lane whose start is nearest k's,
    within reach_ns either way; None when there is none (LAUNCH_OVERLAP_RULE's race lead)."""
    best = None
    for st, (ks, starts, _longest) in idx.items():
        if st == _lane(k):
            continue
        i = bisect.bisect_left(starts, k["start"] - reach_ns)
        j = bisect.bisect_right(starts, k["start"] + reach_ns)
        for o in ks[i:j]:
            if orx.search(o["kernel"]):
                d = o["start"] - k["start"]
                if best is None or abs(d) < abs(best):
                    best = d
    return best


def launch_overlap(paths, spec, items, part=None, split_rx=None, anchor=None, window_gap_s=1.0, min_steps=3,
                   windows=None, top=8, reach_us=2000.0, split_wg_rx=None, by_grid=False, grid_bins=None):
    """--launch-overlap SYMBOL_REGEX=OTHER_REGEX, one or more (with --trace; LAUNCH_OVERLAP_RULE): per item, step type, symbol
    (and --launch-overlap-split class) the launches of the symbols matching SYMBOL_REGEX (only those the parts file
    books to `part` when given): launches per rank-step, duration mean and p10/p50/p90, alone and overlapped us, the
    beside kernels by symbol (us per launch), the classes against OTHER_REGEX (launches, mean duration, mean us after
    OTHER ends), the workgroups and streams, and per rank (launches, mean duration, behind-OTHER share)."""
    per, _, _ = typed_steps(load_rocprof(paths), spec, anchor, window_gap_s, min_steps, "--launch-overlap", windows)
    comp = [(sym, oth, re.compile(sym), re.compile(oth)) for sym, oth in items]
    if split_rx and split_wg_rx:
        raise ValueError("--launch-overlap-split and --launch-overlap-split-wg: one split at a time")
    if by_grid and grid_bins:
        raise ValueError("--launch-overlap-grid-bins and --launch-overlap-by-grid: one own-grid split at a time")
    srx = re.compile(split_rx) if split_rx else None
    wrx = re.compile(split_wg_rx) if split_wg_rx else None
    steps = defaultdict(int)
    acc = {}
    for agent, _wi, win, _st, ss in per:
        idx = _other_stream_index(win)
        for st in ss:
            t = st["joint_type"]
            steps[t] += 1
            cls_split = None
            if srx is not None:
                cls_split = "with split" if any(srx.search(k["kernel"]) for k in st["ks"]) else "without split"
            elif wrx is not None:
                wgs = [k["grid_wg"] for k in st["ks"] if wrx.search(k["kernel"])]
                cls_split = f"wg {max(wgs)}" if wgs else "wg -"
            for k, r in zip(st["ks"], st["rows"]):
                for sym, oth, rx, orx in comp:
                    if not rx.search(k["kernel"]) or (part is not None and r.get("part") != part):
                        continue
                    ks_ = cls_split
                    if by_grid or grid_bins:   # --launch-overlap-by-grid (-grid-bins): the launch's own workgroups
                        own = _grid_bin(grid_bins, k["grid_wg"]) if grid_bins else k["grid_wg"]
                        ks_ = f"{cls_split} / own wg {own}" if cls_split else f"own wg {own}"
                    key = (sym, oth, t, k["kernel"], ks_)
                    a = acc.setdefault(key, dict(durs=[], alone=0.0, beside=defaultdict(float), cls=defaultdict(
                        lambda: [0, 0.0, 0.0]), wg=defaultdict(int), streams=defaultdict(int),
                        rank=defaultdict(lambda: [0, 0.0, 0]), leads=[]))
                    lead = _nearest_other_lead(idx, k, orx, reach_us * 1e3)
                    if lead is not None:
                        a["leads"].append(lead / 1e3)
                    d = (k["end"] - k["start"]) / 1e3
                    bes = _beside(idx, k)
                    iv = union_intervals((max(o["start"], k["start"]), min(o["end"], k["end"])) for o in bes)
                    ov = sum(e - s for s, e in iv) / 1e3
                    for o in bes:
                        a["beside"][o["kernel"]] += (min(o["end"], k["end"]) - max(o["start"], k["start"])) / 1e3
                    om = [o for o in bes if orx.search(o["kernel"])]
                    if any(o["start"] <= k["start"] < o["end"] for o in om):
                        c = "behind OTHER"
                    elif om:
                        c = "OTHER starts during"
                    else:
                        c = "no OTHER"
                    cc = a["cls"][c]
                    cc[0] += 1
                    cc[1] += d
                    if om:
                        cc[2] += (k["end"] - max(o["end"] for o in om)) / 1e3
                    a["durs"].append(d)
                    a["alone"] += d - ov
                    a["wg"][k["grid_wg"]] += 1
                    a["streams"]["/".join(_lane(k))] += 1
                    rk = a["rank"][agent]
                    rk[0] += 1
                    rk[1] += d
                    rk[2] += c == "behind OTHER"
    rows = []
    for (sym, oth, t, kern, cs), a in sorted(acc.items(), key=lambda x: (x[0][0], x[0][2], -sum(x[1]["durs"]))):
        n = len(a["durs"])
        tot = sum(a["durs"])
        rows.append(dict(
            symbol_regex=sym, other_regex=oth, step_type=t, kernel=kern, split=cs, rank_steps=steps[t], launches=n,
            per_rank_step=n / steps[t], total_ms=tot / 1e3, mean_us=tot / n, p10_us=_pctl(a["durs"], 0.1),
            p50_us=_pctl(a["durs"], 0.5), p90_us=_pctl(a["durs"], 0.9), alone_us=a["alone"] / n,
            overlapped_us=(tot - a["alone"]) / n,
            beside_us_per_launch={b: v / n for b, v in sorted(a["beside"].items(), key=lambda x: -x[1])[:top]},
            classes={c: dict(launches=v[0], mean_us=v[1] / v[0], after_other_end_us=v[2] / v[0])
                     for c, v in sorted(a["cls"].items())},
            lead_launches=len(a["leads"]), lead_before_share=(sum(x <= 0 for x in a["leads"]) / len(a["leads"])
                                                              if a["leads"] else None),
            lead_us_p10_p25_p50_p75_p90=[_pctl(a["leads"], q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
            workgroups=dict(sorted(a["wg"].items(), key=lambda x: -x[1])[:4]), streams=dict(a["streams"]),
            per_rank={r: dict(launches=v[0], mean_us=v[1] / v[0], behind_share=v[2] / v[0])
                      for r, v in sorted(a["rank"].items())}))
    out = dict(rule=LAUNCH_OVERLAP_RULE, part=part, split=split_rx, steps=dict(steps), rows=rows, reach_us=reach_us)
    if wrx is not None or by_grid:   # only then: a result without either flag stays the one it was
        out["rule"] = f"{LAUNCH_OVERLAP_RULE} {LAUNCH_OVERLAP_GRID_RULE}"
    if grid_bins:
        out["rule"] = f"{out['rule']} {LAUNCH_OVERLAP_GRID_BINS_RULE}"
    if wrx is not None:
        out["split"] = f"largest workgroups of {split_wg_rx}"
    if by_grid:
        out["split"] = (out["split"] + "; " if out["split"] else "") + "own workgroups"
    if grid_bins:
        out["split"] = (out["split"] + "; " if out["split"] else "") + "own workgroups by range " + ",".join(
            f"{n}={lo}-{hi}" for n, lo, hi in grid_bins)
    return out


def launch_overlap_markdown(res, min_ms=0.0):
    L = [f"Launch overlap ({res['rule']})", "", f"rank-steps by type: {json.dumps(res['steps'], sort_keys=True)}"
         + (f"; launches booked to part `{res['part']}` only" if res["part"] else "")
         + (f"; split by a step kernel matching `{res['split']}`" if res["split"] else ""), "",
         "| symbols / OTHER | step type | kernel | split | launches | per rank-step | total ms | mean us | p10/p50/p90 us "
         "| alone us | overlapped us | workgroups (launches) | stream/queue |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    keep = [r for r in res["rows"] if r["total_ms"] >= min_ms]
    for r in keep:
        L.append(f"| `{r['symbol_regex']}` / `{r['other_regex']}` | {r['step_type']} | `{_short(r['kernel'])}` | "
                 f"{r['split'] or '-'} | {r['launches']} | {r['per_rank_step']:.3f} | {r['total_ms']:.1f} | "
                 f"{r['mean_us']:.1f} | {r['p10_us']:.1f}/{r['p50_us']:.1f}/{r['p90_us']:.1f} | {r['alone_us']:.1f} | "
                 f"{r['overlapped_us']:.1f} | {json.dumps(r['workgroups'])} | {json.dumps(r['streams'], sort_keys=True)} |")
    L += ["", "Classes against OTHER (launches, mean us, mean us after the OTHER launches beside it end) and the beside "
          "kernels (us per launch):", ""]
    for r in keep:
        cl = "; ".join(f"{c}: {v['launches']}, {v['mean_us']:.1f}, {v['after_other_end_us']:.1f}"
                       for c, v in r["classes"].items())
        bs = "; ".join(f"`{_short(b)}` {v:.1f}" for b, v in r["beside_us_per_launch"].items())
        L.append(f"- {r['step_type']} `{_short(r['kernel'])}` {r['split'] or ''}: {cl}. Beside: {bs or '-'}")
    L += ["", f"Race lead: the nearest OTHER launch's start minus the launch's start (us; within {res['reach_us']:.0f} us "
          "either way, any other lane): launches with one, the share where OTHER started first (lead <= 0), and "
          "p10/p25/p50/p75/p90:", ""]
    for r in keep:
        q = r["lead_us_p10_p25_p50_p75_p90"]
        sh = "-" if r["lead_before_share"] is None else f"{r['lead_before_share']:.3f}"
        qs = "-" if q[0] is None else "/".join(f"{x:.1f}" for x in q)
        L.append(f"- {r['step_type']} `{_short(r['kernel'])}` {r['split'] or ''} against `{r['other_regex']}`: "
                 f"{r['lead_launches']}, {sh}, {qs}")
    L += ["", "Per rank (launches, mean us, behind-OTHER share):", ""]
    for r in keep:
        pr = "; ".join(f"{a}: {v['launches']}, {v['mean_us']:.1f}, {v['behind_share']:.3f}"
                       for a, v in r["per_rank"].items())
        L.append(f"- {r['step_type']} `{_short(r['kernel'])}` {r['split'] or ''}: {pr}")
    return L


# --launch-timeline: per launch of a persistent MoE kernel, the side stream's part (e.g. the shared expert forked
# beside Gluon Petit) placed on the launch's own clock, with each rank's arrival at the launch
LAUNCH_TIMELINE_RULE = (
    "Each launch matching ANCHOR_REGEX is a group; a kernel the parts file books to PART (and a kernel matching a "
    "--launch-timeline-mark regex) belongs to the group of the latest anchor launch of its step that starts at most "
    "the reach (--launch-timeline-reach-us, 100 us) after it starts, and is labelled by its symbol and its occurrence "
    "in the group (name#0, name#1, ...). Times are us from the anchor's start (start, end) and from the anchor's end "
    "(end - anchor end). A part kernel's 'alone' time is the part of its [start, end] no kernel of another lane "
    "(stream and hardware queue, as --launch-overlap) runs beside, split into before the anchor's start, during it and "
    "after its end; 'tail' is the group's last part end minus the anchor's end; 'resume gap' is the start of the "
    "step's first kernel at or after the anchor's end that is neither the anchor, a part kernel nor a mark, minus the "
    "later of the anchor's end and its marks' last end. The arrival wait pairs each launch with the other ranks' "
    "launch it overlaps (widened by the tolerance, as --collective-skew) and is the last rank's start minus its own; "
    "a launch is the 'last arriver' when that wait is 0, else 'early' in the bins of --launch-timeline-bins (us); its "
    "end wait is the last rank's end minus its own (the time a rank that ends on its own, e.g. MegaMoEStage12, would "
    "wait for the slowest rank at the next collective; about 0 for a launch whose ranks end together), with a 5-us "
    "histogram in the JSON.")

LAUNCH_TIMELINE_LANES_RULE = (
    "--launch-timeline-lanes: per launch, the resume kernel (the one the resume gap ends at) against the kernel that "
    "ended last among the anchor and its marks (the 'gate': the later of the anchor's and its marks' end) and against "
    "the part's last-ending kernel of the group: whether it runs on the gate's lane and on that part kernel's lane "
    "(a lane is (Stream_Id, Queue_Id), as --launch-overlap), and whether it carries the gate's Correlation_Id (the "
    "same host call: one graph segment) or another (a graph segment start or a host launch; '-' in a trace without "
    "Correlation_Id); per step type the "
    "launches and the mean and p10/p50/p90 resume gap by (gate lane, part lane, segment) class, overall and by the "
    "part's end against the gate's (ends before it: the part had nothing left to wait for), and the resume kernels' "
    "symbols. A resume on another lane than the gate's starts on a hardware queue that learns of the gate's end only "
    "through a cross-queue completion signal (a stream join); one on the gate's lane follows it in queue order.")


LAUNCH_TIMELINE_PART_WINDOW_RULE = (
    "--launch-timeline-part-window W: a part kernel that starts at most W us before a step's first anchor launch "
    "joins that launch's group when it lies in the previous step (taken from the group it was booked to there) or "
    "in the step itself before any anchor's reach: e.g. the shared expert of call k, forked before MegaMoEStage12_k, "
    "lies in the previous step when MegaMoEStage12 is the step anchor. In the window's last step, the part kernels "
    "within W before the next anchor launch (of the unclosed step, which is dropped) leave their group too; the "
    "window's first step takes none from before it (those kernels are in no step). A moved kernel still counts as a "
    "part kernel of the step it lies in for that step's resume gap. W 0 (default) keeps every part kernel in its own "
    "step.")


LAUNCH_TIMELINE_STRADDLE_RULE = (
    "--launch-timeline-straddle REGEX: per launch, the straddle X is how far the part kernels matching REGEX that "
    "start before the anchor's start run into it (the largest min(end, anchor end) - anchor start among them, 0 when "
    "none reaches it), with the largest workgroup count among those that reach it (the CUs a CU-filling kernel "
    "holds while the anchor's blocks wait for them). The launch's own work Y is its end minus the last rank's start "
    "at the launch (its duration less the arrival wait). Over the ranks' paired launches, the layer's critical "
    "section Z is the last rank's end minus the last rank's start, set against the last arriver's straddle. Rows "
    "come from a mark matching --launch-timeline-rows-mark (its workgroup count: a kernel of one workgroup a row, "
    "e.g. _zero_padded_moe_rows_kernel), binned by --launch-timeline-rows-edges (one bin without them). Per step "
    "type and rows bin: launches, means of X, Y and Z, the least-squares slopes dY/dX over every launch and dZ/dX "
    "over the last arrivers with their standard errors, and Y and Z by X bin (--launch-timeline-straddle-bins, us), "
    "over the launches that hold a part kernel (as the timeline's tables). "
    "A slope near 1 says the launch ends a microsecond later for each microsecond the part holds CUs into it (its "
    "blocks cannot start where the part runs, and its work waits for them); near 0, the launch absorbs it.")


def _ols(xs, ys):
    """Least-squares y = a + b x: (a, b, standard error of b, r^2), None where under three points or x is constant."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    sse = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    se = (sse / (n - 2) / sxx) ** 0.5
    return a, b, se, (1.0 - sse / syy) if syy > 0 else None


def _launch_timeline_straddle(recs, steps, straddle_rx, rows_rx=None, rows_edges=(), x_bins=(0.0, 2.0, 5.0, 10.0,
                                                                                            15.0, 20.0, 30.0)):
    """--launch-timeline-straddle (LAUNCH_TIMELINE_STRADDLE_RULE) from launch_timeline's per-launch records (each with
    its part kernels, marks, arrival wait and, when paired across ranks, its chain and last-arriver flag)."""
    srx = re.compile(straddle_rx)
    rrx = re.compile(rows_rx) if rows_rx else None
    edges = sorted(rows_edges)

    def rows_bin(rows):
        if not edges:
            return "all rows"
        if rows is None:
            return "rows unknown"
        lo = None
        for e in edges:
            if rows < e:
                return f"<{e}" if lo is None else f"{lo}-{e - 1}"
            lo = e
        return f">={edges[-1]}"

    def x_bin(x):
        lo = x_bins[0]
        for b in x_bins[1:]:
            if x < b:
                return f"{lo:g}-{b:g}"
            lo = b
        return f">={x_bins[-1]:g}"

    by = defaultdict(lambda: defaultdict(list))
    for g in recs:
        if not g["part"]:   # as the timeline's tables: a launch without a part kernel (e.g. a draft layer's) is left out
            continue
        a0, a1 = g["start"], g["end"]
        reach = [p for p in g["part"] if p["start"] < a0 and srx.search(p["kernel"])]
        x = max([max(0, min(p["end"], a1) - a0) for p in reach] + [0]) / 1e3
        wg = max([p["k"].get("grid_wg", 0) for p in reach if p["end"] > a0] + [0])
        rows = None
        if rrx is not None:
            rows = next((m["k"].get("grid_wg") for m in g["marks"] if rrx.search(m["kernel"])), None)
        y = None if g["wait"] is None else (a1 - a0) / 1e3 - g["wait"]
        row = dict(x=x, wg=wg, y=y, z=g.get("chain") if g.get("is_last") else None, rows=rows)
        by[g["type"]][rows_bin(rows)].append(row)
        if edges:   # every rows bin together too
            by[g["type"]]["all rows"].append(row)

    def summary(rows):
        xs = [r["x"] for r in rows]
        yv = [(r["x"], r["y"]) for r in rows if r["y"] is not None]
        zv = [(r["x"], r["z"]) for r in rows if r["z"] is not None]
        fy = _ols([p[0] for p in yv], [p[1] for p in yv])
        fz = _ols([p[0] for p in zv], [p[1] for p in zv])
        mean = lambda v: sum(v) / len(v) if v else None
        bins = defaultdict(lambda: ([], [], []))
        for r in rows:
            b = bins[x_bin(r["x"])]
            b[0].append(r["x"])
            if r["y"] is not None:
                b[1].append(r["y"])
            if r["z"] is not None:
                b[2].append(r["z"])
        order = [x_bin(x) for x in x_bins]
        return dict(
            launches=len(rows), x_us=mean(xs), x_us_p10_p50_p90=[_pctl(xs, q) for q in (0.1, 0.5, 0.9)],
            reaching_share=mean([float(x > 0) for x in xs]), reaching_wg=mean([r["wg"] for r in rows if r["x"] > 0]),
            rows=mean([r["rows"] for r in rows if r["rows"] is not None]),
            y_us=mean([p[1] for p in yv]), z_us=mean([p[1] for p in zv]), last_arrivers=len(zv),
            y_fit=None if fy is None else dict(a=fy[0], b=fy[1], se=fy[2], r2=fy[3], n=len(yv)),
            z_fit=None if fz is None else dict(a=fz[0], b=fz[1], se=fz[2], r2=fz[3], n=len(zv)),
            x_bins=[dict(bin=k, launches=len(bins[k][0]), x_us=mean(bins[k][0]), y_us=mean(bins[k][1]),
                         z_us=mean(bins[k][2]), last_arrivers=len(bins[k][2])) for k in order if k in bins])

    out = dict(rule=LAUNCH_TIMELINE_STRADDLE_RULE, straddle=straddle_rx, rows_mark=rows_rx, rows_edges=list(edges),
               x_bins_us=list(x_bins), types={})
    for t in sorted(by):
        out["types"][t] = dict(rank_steps=steps.get(t, 0),
                               bins={k: summary(v) for k, v in sorted(by[t].items(), key=lambda kv: kv[0])})
    return out


def launch_timeline_straddle_markdown(res):
    L = ["", f"Straddle ({res['rule']})", "",
         f"straddle `{res['straddle']}`, rows mark `{res['rows_mark']}`, rows edges {res['rows_edges']}"]
    for t, v in res["types"].items():
        L += ["", f"#### {t} ({v['rank_steps']} rank-steps): the anchor's work against the part's straddle", "",
              "| rows | launches | rows mean | X us (p10/p50/p90) | reaching share | reaching workgroups | Y us | "
              "dY/dX (se, r2, n) | last arrivers | Z us | dZ/dX (se, r2, n) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        fit = lambda f: "-" if f is None else f"{f['b']:.3f} ({f['se']:.3f}, {_dash(f['r2'], 3)}, {f['n']})"
        for k, r in v["bins"].items():
            q = "/".join(_dash(x, 1) for x in r["x_us_p10_p50_p90"])
            L.append(f"| {k} | {r['launches']} | {_dash(r['rows'], 1)} | {_dash(r['x_us'], 2)} ({q}) | "
                     f"{_dash(r['reaching_share'], 3)} | {_dash(r['reaching_wg'], 1)} | {_dash(r['y_us'], 2)} | "
                     f"{fit(r['y_fit'])} | {r['last_arrivers']} | {_dash(r['z_us'], 2)} | {fit(r['z_fit'])} |")
        L += ["", "| rows | X bin us | launches | X us | Y us | last arrivers | Z us |", "|---|---|---|---|---|---|---|"]
        for k, r in v["bins"].items():
            for b in r["x_bins"]:
                L.append(f"| {k} | {b['bin']} | {b['launches']} | {_dash(b['x_us'], 2)} | {_dash(b['y_us'], 2)} | "
                         f"{b['last_arrivers']} | {_dash(b['z_us'], 2)} |")
    return L


def _alone_segments(idx, k):
    """The [start, end] segments (ns) of kernel k that no kernel of another lane of its GPU covers (_beside)."""
    iv = union_intervals((max(o["start"], k["start"]), min(o["end"], k["end"])) for o in _beside(idx, k))
    out, t = [], k["start"]
    for s, e in iv:
        if s > t:
            out.append((t, s))
        t = max(t, e)
    if k["end"] > t:
        out.append((t, k["end"]))
    return out


def _clip_sum(segs, lo=None, hi=None):
    """Summed length (ns) of segments clipped to [lo, hi] (None: open)."""
    tot = 0
    for s, e in segs:
        s2 = s if lo is None else max(s, lo)
        e2 = e if hi is None else min(e, hi)
        tot += max(0, e2 - s2)
    return tot


def _arrival_bin(wait_us, bins):
    """'last arriver' at 0, else 'early <b' for the first bin edge b above the wait, else 'early >=last'."""
    if wait_us is None:
        return "unmatched"
    if wait_us <= 0.0:
        return "last arriver"
    lo = 0.0
    for b in bins:
        if wait_us < b:
            return f"early {lo:g}-{b:g} us"
        lo = b
    return f"early >={bins[-1]:g} us"


def launch_timeline(paths, spec, anchor_rx, part="shared expert", marks=(), anchor=None, window_gap_s=1.0,
                    min_steps=3, windows=None, reach_us=100.0, tol_us=50.0, bins=(5.0, 20.0, 50.0), mark_classes=False,
                    lanes=False, part_window_us=0.0, straddle_rx=None, rows_rx=None, rows_edges=(),
                    straddle_bins=(0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0)):
    """--launch-timeline ANCHOR_REGEX (with --trace; LAUNCH_TIMELINE_RULE): per step type, the PART kernels of each
    anchor launch by position (start and end on the anchor's clock, alone time before, during and after it), and per
    launch the anchor's duration, the part's alone time, its tail past the anchor and the resume gap, overall, by the
    rank's arrival at the launch and per rank. mark_classes (--launch-timeline-mark-classes) adds marks_by_class and
    marks_by_rank: the marks' positions on the anchor's clock per arrival class and per rank (e.g. the path from a
    top-k to the launch on the last arriver against the early ranks). lanes (--launch-timeline-lanes,
    LAUNCH_TIMELINE_LANES_RULE) adds resume_lanes: the resume kernel's lane and graph segment against the gate's.
    part_window_us (--launch-timeline-part-window, LAUNCH_TIMELINE_PART_WINDOW_RULE) moves the part kernels issued
    up to that long before a step's first anchor launch, in the previous step or unreached in its own, into its
    group. straddle_rx (--launch-timeline-straddle, LAUNCH_TIMELINE_STRADDLE_RULE) adds straddle: the anchor's work
    against how far the matching part kernels issued before it run into it, by rows (rows_rx, rows_edges)."""
    if part_window_us < 0:
        raise ValueError("--launch-timeline-part-window must be >= 0")
    per, _, _ = typed_steps(load_rocprof(paths), spec, anchor, window_gap_s, min_steps, "--launch-timeline", windows)
    arx = re.compile(anchor_rx)
    mrx = [re.compile(m) for m in marks]
    reach, tol = reach_us * 1e3, tol_us * 1e3
    steps = defaultdict(int)
    recs = []
    by_win = defaultdict(lambda: defaultdict(list))
    window = part_window_us * 1e3
    for agent, wi, win, _st, ss in per:
        idx = _other_stream_index(win)
        # per step of the window, in order (split_steps' steps follow each other): (ks, grp, members, loose)
        grouped = []
        for st in ss:
            t = st["joint_type"]
            steps[t] += 1
            ks, rows = st["ks"], st["rows"]
            anc = [i for i, k in enumerate(ks) if arx.search(k["kernel"])]
            if not anc:
                # no launch: its part kernels may still be issued for the next step's first launch
                grouped.append((ks, [], set(), [[i, None] for i, r in enumerate(rows) if r.get("part") == part]))
                continue
            starts = [ks[i]["start"] for i in anc]
            grp = [dict(agent=agent, wi=wi, type=t, start=ks[i]["start"], end=ks[i]["end"], part=[], marks=[],
                        resume=None, wait=None, end_wait=None, k=ks[i]) for i in anc]
            members = set(anc)
            loose = []   # [index, its group or None]: the step's part kernels, for the part window
            for i, (k, r) in enumerate(zip(ks, rows)):
                if i in members:
                    continue
                is_part = r.get("part") == part
                is_mark = any(m.search(k["kernel"]) for m in mrx)
                if not (is_part or is_mark):
                    continue
                j = bisect.bisect_right(starts, k["start"] + reach) - 1
                if j < 0:
                    if is_part and not is_mark:
                        loose.append([i, None])
                    continue
                g = grp[j]
                if is_mark:
                    g["marks"].append(dict(kernel=k["kernel"], start=k["start"], end=k["end"], k=k))
                else:
                    members.add(i)
                    loose.append([i, g])
                    g["part"].append(dict(kernel=k["kernel"], start=k["start"], end=k["end"],
                                          alone=_alone_segments(idx, k), k=k))
            grouped.append((ks, grp, members, loose))
        if window > 0:   # LAUNCH_TIMELINE_PART_WINDOW_RULE
            for s in range(len(grouped)):
                ks, grp, members, loose = grouped[s]
                if not grp:
                    continue
                g0 = grp[0]
                cands = [(grouped[s - 1], e) for e in grouped[s - 1][3]] if s else []
                cands += [(grouped[s], e) for e in loose if e[1] is None]
                for (pks, _pgrp, pmembers, _pl), e in cands:
                    k = pks[e[0]]
                    if not (g0["start"] - window <= k["start"] < g0["start"]):
                        continue
                    if e[1] is not None:   # out of the group it was booked to (the latest launch takes it)
                        e[1]["part"] = [p for p in e[1]["part"] if p["k"] is not k]
                    e[1] = g0
                    pmembers.add(e[0])   # still a part kernel of its own step (that step's resume skips it)
                    g0["part"].append(dict(kernel=k["kernel"], start=k["start"], end=k["end"],
                                           alone=_alone_segments(idx, k), k=k))
            # the last step: its kernels issued for the next launch, in the unclosed step split_steps drops, leave it
            if grouped:
                first = next(i for i, k in enumerate(win) if k is grouped[0][0][0])
                nxt = next((k for k in win[first + sum(len(x[0]) for x in grouped):] if arx.search(k["kernel"])), None)
                if nxt is not None:
                    for e in grouped[-1][3]:
                        k = grouped[-1][0][e[0]]
                        if e[1] is not None and nxt["start"] - window <= k["start"] < nxt["start"]:
                            e[1]["part"] = [p for p in e[1]["part"] if p["k"] is not k]
                            e[1] = None
        for ks, grp, members, _loose in grouped:
            mark_ids = {i for i, k in enumerate(ks) if any(m.search(k["kernel"]) for m in mrx)}
            kstarts = [k["start"] for k in ks]
            for g in grp:
                after = max([g["end"]] + [m["end"] for m in g["marks"]])
                for i in range(bisect.bisect_left(kstarts, g["end"]), len(ks)):
                    if i not in members and i not in mark_ids:
                        g["resume"] = (ks[i]["start"] - after) / 1e3
                        if lanes:
                            gate = max([g["k"]] + [m["k"] for m in g["marks"]], key=lambda x: x["end"])
                            pk = max((p["k"] for p in g["part"]), key=lambda x: x["end"], default=None)
                            g["lanes"] = dict(
                                gate_lane=_lane(gate) == _lane(ks[i]),
                                part_lane=None if pk is None else _lane(pk) == _lane(ks[i]),
                                segment=("-" if not (ks[i].get("corr") and gate.get("corr")) else
                                         "same" if ks[i]["corr"] == gate["corr"] else "new"),
                                part_before=None if pk is None else pk["end"] <= gate["end"],
                                kernel=ks[i]["kernel"], gate=gate["kernel"])
                        break
                recs.append(g)
                by_win[wi][agent].append(g)
    # the arrival wait: each launch against the other ranks' overlapping launch (as --collective-skew pairs them)
    for wi, d in by_win.items():
        ags = sorted(d)
        if len(ags) < 2:
            continue
        for a in ags:
            d[a].sort(key=lambda g: g["start"])
        for mem in _pair_launches({a: [(g["start"], g["end"]) for g in d[a]] for a in ags}, tol):
            last = max(d[a][x]["start"] for a, x in mem.items())
            last_end = max(d[a][x]["end"] for a, x in mem.items())
            last_agent = max(mem, key=lambda a: d[a][mem[a]]["start"])
            for a, x in mem.items():
                d[a][x]["wait"] = (last - d[a][x]["start"]) / 1e3
                d[a][x]["end_wait"] = (last_end - d[a][x]["end"]) / 1e3
                if straddle_rx:   # LAUNCH_TIMELINE_STRADDLE_RULE's Z: the layer's section after the last arrival
                    d[a][x]["chain"] = (last_end - last) / 1e3
                    d[a][x]["is_last"] = a == last_agent
    out = _launch_timeline_summary(recs, dict(steps), anchor_rx, part, marks, reach_us, tol_us, bins, mark_classes)
    if straddle_rx:   # only then: a result without --launch-timeline-straddle stays the one it was
        out["straddle"] = _launch_timeline_straddle(recs, dict(steps), straddle_rx, rows_rx, rows_edges, straddle_bins)
    if window > 0:   # only then: a result without --launch-timeline-part-window stays the one it was
        out["part_window_us"] = part_window_us
        out["part_window_rule"] = LAUNCH_TIMELINE_PART_WINDOW_RULE
    if lanes:   # only then: a result without --launch-timeline-lanes stays the one it was
        out["lanes_rule"] = LAUNCH_TIMELINE_LANES_RULE
        for t, v in out["types"].items():
            v["resume_lanes"] = _resume_lanes([g for g in recs if g["type"] == t and g.get("lanes")], v["rank_steps"])
    return out


def _resume_lanes(recs, n_steps):
    """--launch-timeline-lanes' table of one step type (LAUNCH_TIMELINE_LANES_RULE) from launch_timeline's records."""
    def row(gs):
        res = [g["resume"] for g in gs]
        return dict(launches=len(gs), per_rank_step=len(gs) / n_steps if n_steps else None,
                    resume_gap_us=sum(res) / len(res) if res else None,
                    resume_gap_us_p10_p50_p90=[_pctl(res, q) for q in (0.1, 0.5, 0.9)],
                    resume_ms_per_rank_step=sum(res) / 1e3 / n_steps if n_steps else None)
    yn = lambda x: "-" if x is None else ("yes" if x else "no")
    cls, ends, kern = defaultdict(list), defaultdict(list), defaultdict(list)
    for g in recs:
        ln = g["lanes"]
        cls[(yn(ln["gate_lane"]), yn(ln["part_lane"]), ln["segment"])].append(g)
        ends[{None: "no part kernel", True: "part ended before the gate", False: "part ended after the gate"}[
            ln["part_before"]]].append(g)
        kern[(ln["gate"], ln["kernel"])].append(g)
    total = len(recs)
    return dict(launches=total, all=row(recs),
                classes=[dict(gate_lane=a, part_lane=b, segment=c, share=len(v) / total, **row(v))
                         for (a, b, c), v in sorted(cls.items(), key=lambda kv: -len(kv[1]))],
                part_end=[dict(label=k, share=len(v) / total, **row(v)) for k, v in sorted(ends.items())],
                kernels=[dict(gate=a, kernel=b, share=len(v) / total, **row(v))
                         for (a, b), v in sorted(kern.items(), key=lambda kv: -len(kv[1]))[:8]])


def _launch_timeline_summary(recs, steps, anchor_rx, part, marks, reach_us, tol_us, bins, mark_classes=False):
    """launch_timeline's tables from its per-launch records (see launch_timeline)."""
    pos = defaultdict(lambda: defaultdict(list))
    mk = defaultdict(lambda: defaultdict(list))
    mkc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # mark_classes: type -> class or rank -> label
    cls = defaultdict(lambda: defaultdict(list))
    rank = defaultdict(lambda: defaultdict(list))
    no_part = defaultdict(int)
    for g in recs:
        t = g["type"]
        if not g["part"]:
            no_part[t] += 1
            continue
        a0, a1 = g["start"], g["end"]
        occ = defaultdict(int)
        alone_b = alone_d = alone_a = 0
        for p in sorted(g["part"], key=lambda p: p["start"]):
            lab = f"{p['kernel']}#{occ[p['kernel']]}"
            occ[p["kernel"]] += 1
            b, dd, aa = (_clip_sum(p["alone"], None, a0), _clip_sum(p["alone"], a0, a1), _clip_sum(p["alone"], a1, None))
            alone_b, alone_d, alone_a = alone_b + b, alone_d + dd, alone_a + aa
            pos[t][lab].append(((p["start"] - a0) / 1e3, (p["end"] - a0) / 1e3, (p["end"] - a1) / 1e3,
                                (p["end"] - p["start"]) / 1e3, (b + dd + aa) / 1e3, aa / 1e3,
                                float(p["start"] >= a1), float(p["end"] > a1)))
        mo = defaultdict(int)
        for m in sorted(g["marks"], key=lambda m: m["start"]):
            lab, xy = f"{m['kernel']}#{mo[m['kernel']]}", ((m["start"] - a0) / 1e3, (m["end"] - a0) / 1e3)
            mk[t][lab].append(xy)
            if mark_classes:
                mkc[t]["all"][lab].append(xy)
                mkc[t][_arrival_bin(g["wait"], bins)][lab].append(xy)
                mkc[t]["rank " + g["agent"]][lab].append(xy)
            mo[m["kernel"]] += 1
        tail = (max(p["end"] for p in g["part"]) - a1) / 1e3
        row = ((a1 - a0) / 1e3, alone_b / 1e3, alone_d / 1e3, alone_a / 1e3, tail, g["resume"], g["wait"],
               len(g["part"]), g["end_wait"])
        cls[t]["all"].append(row)
        cls[t][_arrival_bin(g["wait"], bins)].append(row)
        rank[t][g["agent"]].append(row)

    def _mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    def _launch_row(rows, n_steps):
        n = len(rows)
        col = list(zip(*rows))
        res = [x for x in col[5] if x is not None]
        tails = list(col[4])
        ew = [x for x in col[8] if x is not None]
        hist = defaultdict(int)
        for x in ew:
            hist[int(x // 5) * 5] += 1
        alone = [b + dd + a for b, dd, a in zip(col[1], col[2], col[3])]
        return dict(launches=n, per_rank_step=n / n_steps if n_steps else None, anchor_us=_mean(col[0]),
                    arrival_wait_us=_mean(col[6]), part_kernels=_mean(col[7]), alone_before_us=_mean(col[1]),
                    alone_during_us=_mean(col[2]), alone_after_us=_mean(col[3]), alone_us=_mean(alone),
                    tail_us=_mean(tails), tail_us_p10_p50_p90=[_pctl(tails, q) for q in (0.1, 0.5, 0.9)],
                    resume_gap_us=_mean(res), resume_gap_us_p10_p50_p90=[_pctl(res, q) for q in (0.1, 0.5, 0.9)],
                    end_wait_us=_mean(ew), end_wait_us_p10_p50_p90=[_pctl(ew, q) for q in (0.1, 0.5, 0.9)],
                    end_wait_hist_5us={k: hist[k] for k in sorted(hist)},
                    alone_ms_per_rank_step=sum(alone) / 1e3 / n_steps if n_steps else None,
                    alone_after_ms_per_rank_step=sum(col[3]) / 1e3 / n_steps if n_steps else None)

    out = dict(rule=LAUNCH_TIMELINE_RULE, anchor=anchor_rx, part=part, marks=list(marks), reach_us=reach_us,
               tol_us=tol_us, bins=list(bins), steps=steps, launches_without_part=dict(no_part), types={})
    for t in sorted(cls):
        n_steps = steps.get(t, 0)
        positions = []
        for lab, v in pos[t].items():
            col = list(zip(*v))
            positions.append(dict(label=lab, launches=len(v), per_rank_step=len(v) / n_steps,
                                  start_us=_mean(col[0]), start_us_p10_p50_p90=[_pctl(list(col[0]), q)
                                                                                for q in (0.1, 0.5, 0.9)],
                                  end_us=_mean(col[1]), end_after_anchor_end_us=_mean(col[2]), dur_us=_mean(col[3]),
                                  alone_us=_mean(col[4]), alone_after_us=_mean(col[5]),
                                  starts_after_anchor_end=_mean(col[6]), ends_after_anchor_end=_mean(col[7]),
                                  alone_ms_per_rank_step=sum(col[4]) / 1e3 / n_steps))
        positions.sort(key=lambda r: (r["start_us"], r["label"]))
        markrows = [dict(label=lab, launches=len(v), start_us=_mean([x[0] for x in v]), end_us=_mean([x[1] for x in v]))
                    for lab, v in sorted(mk[t].items())]
        out["types"][t] = dict(
            rank_steps=n_steps, positions=positions, marks=markrows,
            classes={c: _launch_row(v, n_steps) for c, v in sorted(cls[t].items())},
            per_rank={a: _launch_row(v, n_steps) for a, v in sorted(rank[t].items())})
        if mark_classes:   # only then: a result without --launch-timeline-mark-classes stays the one it was
            mrow = lambda v: [dict(label=lab, launches=len(x), start_us=_mean([y[0] for y in x]),
                                   start_us_p10_p50_p90=[_pctl([y[0] for y in x], q) for q in (0.1, 0.5, 0.9)],
                                   end_us=_mean([y[1] for y in x]),
                                   end_us_p10_p50_p90=[_pctl([y[1] for y in x], q) for q in (0.1, 0.5, 0.9)])
                              for lab, x in sorted(v.items())]
            out["types"][t]["marks_by_class"] = {c: mrow(v) for c, v in sorted(mkc[t].items())
                                                 if not c.startswith("rank ")}
            out["types"][t]["marks_by_rank"] = {c[5:]: mrow(v) for c, v in sorted(mkc[t].items()) if c.startswith("rank ")}
    return out


def launch_timeline_markdown(res):
    L = [f"Launch timeline ({res['rule']})", "",
         f"anchor `{res['anchor']}`, part `{res['part']}`, marks {json.dumps(res['marks'])}, reach {res['reach_us']:g} us, "
         f"tolerance {res['tol_us']:g} us; rank-steps by type {json.dumps(res['steps'], sort_keys=True)}; anchor launches "
         f"without a part kernel (not in the tables) {json.dumps(res['launches_without_part'], sort_keys=True)}"]
    if res.get("part_window_us"):
        L += ["", f"Part window {res['part_window_us']:g} us ({res['part_window_rule']})"]
    for t, v in res["types"].items():
        L += ["", f"### {t} ({v['rank_steps']} rank-steps)", "",
              "Part kernels by position (us; start and end from the anchor's start, 'end - A end' from its end):", "",
              "| position | per rank-step | start | start p10/p50/p90 | end | end - A end | dur | alone | alone after A "
              "| starts after A end | ends after A end | alone ms a rank-step |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in v["positions"]:
            q = "/".join(_dash(x, 1) for x in r["start_us_p10_p50_p90"])
            L.append(f"| `{_short(r['label'])}` | {r['per_rank_step']:.3f} | {_dash(r['start_us'], 1)} | {q} | "
                     f"{_dash(r['end_us'], 1)} | "
                     f"{_dash(r['end_after_anchor_end_us'], 1)} | {_dash(r['dur_us'], 1)} | {_dash(r['alone_us'], 1)} | "
                     f"{_dash(r['alone_after_us'], 1)} | {_dash(r['starts_after_anchor_end'], 3)} | "
                     f"{_dash(r['ends_after_anchor_end'], 3)} | {_dash(r['alone_ms_per_rank_step'], 3)} |")
        if v["marks"]:
            L += ["", "Marks (us from the anchor's start): " + "; ".join(
                f"`{_short(m['label'])}` {m['launches']} launches, {_dash(m['start_us'], 1)} to {_dash(m['end_us'], 1)}"
                for m in v["marks"])]
        hdr = ("| {} | launches | per rank-step | anchor us | arrival wait us | end wait us (p10/p50/p90) | part kernels | "
               "alone before / during / after A us | alone us | tail us (p10/p50/p90) | resume gap us (p10/p50/p90) | "
               "alone ms a rank-step | alone after A ms a rank-step |")
        for name, key in (("arrival class", "classes"), ("rank", "per_rank")):
            L += ["", hdr.format(name), "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for c, r in v[key].items():
                tq = "/".join(_dash(x, 1) for x in r["tail_us_p10_p50_p90"])
                rq = "/".join(_dash(x, 1) for x in r["resume_gap_us_p10_p50_p90"])
                eq = "/".join(_dash(x, 1) for x in r["end_wait_us_p10_p50_p90"])
                L.append(f"| {c} | {r['launches']} | {_dash(r['per_rank_step'], 3)} | {_dash(r['anchor_us'], 1)} | "
                         f"{_dash(r['arrival_wait_us'], 1)} | {_dash(r['end_wait_us'], 1)} ({eq}) | "
                         f"{_dash(r['part_kernels'], 2)} | "
                         f"{_dash(r['alone_before_us'], 1)} / "
                         f"{_dash(r['alone_during_us'], 1)} / {_dash(r['alone_after_us'], 1)} | {_dash(r['alone_us'], 1)} | "
                         f"{_dash(r['tail_us'], 1)} ({tq}) | {_dash(r['resume_gap_us'], 1)} ({rq}) | "
                         f"{_dash(r['alone_ms_per_rank_step'], 3)} | {_dash(r['alone_after_ms_per_rank_step'], 3)} |")
        for key, name in (("marks_by_class", "arrival class"), ("marks_by_rank", "rank")):
            if key not in v:
                continue
            L += ["", f"Marks by {name} (us from the anchor's start; mean and p10/p50/p90):", "",
                  f"| {name} | mark | launches | start | start p10/p50/p90 | end | end p10/p50/p90 |",
                  "|---|---|---|---|---|---|---|"]
            for c, rows in v[key].items():
                for m in rows:
                    sq = "/".join(_dash(x, 1) for x in m["start_us_p10_p50_p90"])
                    eq = "/".join(_dash(x, 1) for x in m["end_us_p10_p50_p90"])
                    L.append(f"| {c} | `{_short(m['label'])}` | {m['launches']} | {_dash(m['start_us'], 1)} | {sq} | "
                             f"{_dash(m['end_us'], 1)} | {eq} |")
        rl = v.get("resume_lanes")
        if rl:
            L += ["", f"Resume kernel against the gate (the later of the anchor's and its marks' end) and the part's last "
                  f"kernel ({rl['launches']} launches; --launch-timeline-lanes):", "",
                  "| on the gate's lane | on the part's lane | graph segment | share | per rank-step | resume gap us | "
                  "p10/p50/p90 | ms a rank-step |", "|---|---|---|---|---|---|---|---|"]
            for r in [dict(gate_lane="all", part_lane="", segment="", share=1.0, **rl["all"])] + rl["classes"]:
                q = "/".join(_dash(x, 1) for x in r["resume_gap_us_p10_p50_p90"])
                L.append(f"| {r['gate_lane']} | {r['part_lane']} | {r['segment']} | {r['share']:.3f} | "
                         f"{_dash(r['per_rank_step'], 3)} | {_dash(r['resume_gap_us'], 2)} | {q} | "
                         f"{_dash(r['resume_ms_per_rank_step'], 4)} |")
            L += ["", "| part's end against the gate | share | per rank-step | resume gap us | p10/p50/p90 | ms a rank-step |",
                  "|---|---|---|---|---|---|"]
            for r in rl["part_end"]:
                q = "/".join(_dash(x, 1) for x in r["resume_gap_us_p10_p50_p90"])
                L.append(f"| {r['label']} | {r['share']:.3f} | {_dash(r['per_rank_step'], 3)} | "
                         f"{_dash(r['resume_gap_us'], 2)} | {q} | {_dash(r['resume_ms_per_rank_step'], 4)} |")
            L += ["", "| gate kernel | resume kernel | share | resume gap us | p10/p50/p90 |", "|---|---|---|---|---|"]
            for r in rl["kernels"]:
                q = "/".join(_dash(x, 1) for x in r["resume_gap_us_p10_p50_p90"])
                L.append(f"| `{_short(r['gate'])}` | `{_short(r['kernel'])}` | {r['share']:.3f} | "
                         f"{_dash(r['resume_gap_us'], 2)} | {q} |")
    if res.get("straddle"):
        L += launch_timeline_straddle_markdown(res["straddle"])
    return L


LAUNCH_TIMELINE_COMPARE_RULE = (
    "Two --launch-timeline results (NEW against OLD, one step type): per position, launches a rank-step, alone us a "
    "launch and alone ms a rank-step on each side and the change (the positions' sum closes the part's alone time a "
    "rank-step); per side the anchor's mean duration, its marks' latest mean end, the resume gap and the section from "
    "the anchor's start to the resume (the later of the anchor's and its marks' end plus the resume gap). With a tail "
    "T (--launch-timeline-hide-us), the exposed tail a launch if a T-us tail could run in OLD's end wait plus a reduce "
    "time R: the mean of max(0, T - end wait - R) over OLD's 5-us end-wait histogram at bin midpoints, and the share "
    "of launches it fully hides (a prediction).")


def launch_timeline_compare(new, old, step_type="decode-only", tail_us=None, reduce_us=(0.0, 10.0, 20.0)):
    """--launch-timeline-compare NEW OLD (LAUNCH_TIMELINE_COMPARE_RULE): NEW's and OLD's launch_timeline results."""
    a, b = new["types"][step_type], old["types"][step_type]
    pa, pb = {r["label"]: r for r in a["positions"]}, {r["label"]: r for r in b["positions"]}
    rows = []
    for lab in sorted(set(pa) | set(pb), key=lambda x: ((pa.get(x) or pb.get(x))["start_us"], x)):
        x, y = pa.get(lab), pb.get(lab)
        xn, yn = (x["alone_ms_per_rank_step"] if x else 0.0), (y["alone_ms_per_rank_step"] if y else 0.0)
        rows.append(dict(label=lab, new_per_rank_step=x["per_rank_step"] if x else 0.0,
                         new_alone_us=x["alone_us"] if x else None, new_alone_ms_per_rank_step=xn,
                         old_per_rank_step=y["per_rank_step"] if y else 0.0, old_alone_us=y["alone_us"] if y else None,
                         old_alone_ms_per_rank_step=yn, change_ms_per_rank_step=xn - yn))

    def section(v):
        c = v["classes"]["all"]
        end = max([c["anchor_us"]] + [m["end_us"] for m in v["marks"]])
        return dict(anchor_us=c["anchor_us"], marks_end_us=end, resume_gap_us=c["resume_gap_us"],
                    section_us=end + c["resume_gap_us"], per_rank_step=c["per_rank_step"],
                    alone_after_us=c["alone_after_us"], alone_ms_per_rank_step=c["alone_ms_per_rank_step"])

    out = dict(rule=LAUNCH_TIMELINE_COMPARE_RULE, step_type=step_type, rows=rows,
               new_alone_ms_per_rank_step=sum(r["new_alone_ms_per_rank_step"] for r in rows),
               old_alone_ms_per_rank_step=sum(r["old_alone_ms_per_rank_step"] for r in rows),
               new=section(a), old=section(b), hide=[])
    out["change_alone_ms_per_rank_step"] = out["new_alone_ms_per_rank_step"] - out["old_alone_ms_per_rank_step"]
    out["change_section_us"] = out["new"]["section_us"] - out["old"]["section_us"]
    if tail_us is not None:
        h = {int(k): n for k, n in b["classes"]["all"]["end_wait_hist_5us"].items()}
        n = sum(h.values())
        for r in reduce_us:
            out["hide"].append(dict(
                tail_us=tail_us, reduce_us=r, launches=n,
                exposed_us=sum(max(0.0, tail_us - (k + 2.5) - r) * m for k, m in h.items()) / n if n else None,
                hidden_share=sum(m for k, m in h.items() if k + 2.5 + r >= tail_us) / n if n else None))
    return out


def launch_timeline_compare_markdown(res, min_ms=0.0005):
    L = [f"Launch timeline compare ({res['rule']})", "", f"step type {res['step_type']}", "",
         "| position | NEW per rank-step | NEW alone us | NEW alone ms a rank-step | OLD per rank-step | OLD alone us | "
         "OLD alone ms a rank-step | change ms a rank-step |", "|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        if max(abs(r["new_alone_ms_per_rank_step"]), abs(r["old_alone_ms_per_rank_step"])) < min_ms:
            continue
        L.append(f"| `{_short(r['label'])}` | {r['new_per_rank_step']:.3f} | {_dash(r['new_alone_us'], 1)} | "
                 f"{r['new_alone_ms_per_rank_step']:.3f} | {r['old_per_rank_step']:.3f} | {_dash(r['old_alone_us'], 1)} | "
                 f"{r['old_alone_ms_per_rank_step']:.3f} | {r['change_ms_per_rank_step']:+.3f} |")
    L.append(f"| sum | | | {res['new_alone_ms_per_rank_step']:.3f} | | | {res['old_alone_ms_per_rank_step']:.3f} | "
             f"{res['change_alone_ms_per_rank_step']:+.3f} |")
    L += ["", "| side | anchor us | marks end us | resume gap us | section us | launches a rank-step | alone after us | "
          "alone ms a rank-step |", "|---|---|---|---|---|---|---|---|"]
    for side in ("new", "old"):
        s = res[side]
        L.append(f"| {side.upper()} | {s['anchor_us']:.1f} | {s['marks_end_us']:.1f} | {_dash(s['resume_gap_us'], 1)} | "
                 f"{_dash(s['section_us'], 1)} | {s['per_rank_step']:.3f} | {_dash(s['alone_after_us'], 1)} | "
                 f"{s['alone_ms_per_rank_step']:.3f} |")
    L.append(f"\nsection change {res['change_section_us']:+.1f} us a launch")
    if res["hide"]:
        L += ["", "| tail us | reduce us | OLD launches | exposed tail us a launch (prediction) | fully hidden share |",
              "|---|---|---|---|---|"]
        for h in res["hide"]:
            L.append(f"| {h['tail_us']:g} | {h['reduce_us']:g} | {h['launches']} | {_dash(h['exposed_us'], 1)} | "
                     f"{_dash(h['hidden_share'], 3)} |")
    return L


# --host-gaps: what each rank's host was doing while its GPU sat idle (rocprofv3 --hip-runtime-trace and --marker-trace
# beside the kernel trace). A gap is host-late when the kernel that ends it was enqueued (its launch call returned)
# after the GPU went idle; else the kernel was already queued and the GPU waited on the device side (a stream wait, a
# barrier packet, a peer).
HOST_SYNC_RX = re.compile(r"Synchronize|^hipMemcpy$|^hipMemcpyDtoH$|^hipMemcpyHtoD$|^hipMemcpyWithStream$|"
                          r"^hipMalloc|^hipFree|^hipHostMalloc|^hipHostFree|^hipHostRegister|^hipHostUnregister")


def load_host_api(paths):
    """rocprofv3 HIP API (--hip-runtime-trace: <pid>_hip_api_trace.csv) and marker (--marker-trace:
    <pid>_marker_api_trace.csv) CSVs by process: {pid: dict(calls={thread: [dict(fn, start, end)] by start},
    by_corr={Correlation_Id: dict(fn, thread, start, end)}, markers={thread: [dict(name, start, end)] by start})}.
    A row is a marker when its Domain names MARKER (or the file is a marker trace); its name is the Function (or
    Message) column: a ROCTx range's message, roctxRangePush to roctxRangePop."""
    out = {}
    for path in paths:
        marker_file = "marker" in os.path.basename(path)
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                pid = _trace_pid(path, r)
                d = out.setdefault(pid, dict(calls=defaultdict(list), by_corr={}, markers=defaultdict(list)))
                thread = str(r.get("Thread_Id", ""))
                start, end = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
                name = r.get("Function") or r.get("Message") or r.get("Operation") or "?"
                if marker_file or "MARKER" in (r.get("Domain") or "").upper():
                    d["markers"][thread].append(dict(name=name, start=start, end=end))
                    continue
                call = dict(fn=name, thread=thread, start=start, end=end)
                d["calls"][thread].append(call)
                corr = int(r.get("Correlation_Id") or 0)
                if corr:
                    d["by_corr"][corr] = call
    for d in out.values():
        for lst in list(d["calls"].values()) + list(d["markers"].values()):
            lst.sort(key=lambda x: (x["start"], -x["end"]))
        d["call_starts"] = {t: [c["start"] for c in lst] for t, lst in d["calls"].items()}
    return out


def _range_name(name):
    """A ROCTx range name with its numbers folded (forward_step ext=1 dec=74 -> forward_step ext=N dec=N)."""
    return re.sub(r"\d+", "N", name)


def _range_path(markers, t):
    """outer>inner names of the ranges of one thread that contain time t ('(no range)' when none)."""
    path = [_range_name(m["name"]) for m in markers if m["start"] <= t <= m["end"]]
    return ">".join(path) if path else "(no range)"


def _api_overlap(host, thread, s, e):
    """{HIP function: ns of [s, e] inside its calls on `thread`} and the ns inside none (outside the HIP API)."""
    calls = host["calls"].get(thread, [])
    starts = host["call_starts"].get(thread, [])
    by = defaultdict(float)
    iv = []
    # calls are short; any call overlapping [s, e] starts within the longest call's length before s, so scan back
    i = bisect.bisect_left(starts, s)
    j = i
    while j > 0 and calls[j - 1]["end"] > s:
        j -= 1
    while j < len(calls) and calls[j]["start"] < e:
        c = calls[j]
        o = min(e, c["end"]) - max(s, c["start"])
        if o > 0:
            by[c["fn"]] += o
            iv.append((max(s, c["start"]), min(e, c["end"])))
        j += 1
    inside = sum(b - a for a, b in union_intervals(iv))
    return dict(by), max(0, (e - s) - inside)


def host_gaps(paths, spec, host_paths, anchor=None, window_gap_s=1.0, min_steps=3, windows=None, min_gap_us=10.0,
              top=15):
    """Per step type of a --trace (typed_steps' joint type): every GPU-idle gap of at least min_gap_us inside a step
    or before its first kernel (the round boundary), split by what the rank's host did meanwhile, from rocprofv3's
    HIP API and ROCTx marker traces of the same processes (load_host_api):
      - class: host-late (the next kernel's launch call ended after the GPU went idle: the GPU waited for the host),
        queued (it was enqueued before: a device-side wait) or no launch record;
      - host-late ms by HIP function overlapping the gap on the launching thread (e.g. hipStreamSynchronize, a
        blocking hipMemcpy, hipEventRecord / hipStreamWaitEvent, the launch calls) and outside any HIP call (Python);
      - host-late ms by the ROCTx range path active at the gap's middle (TokenSpeed's nvtx_range with TOKENSPEED_NVTX=1:
        round_execute>execute_forward_op>...), and by the ranges other threads of the process had open then (e.g. the
        control thread's round_complete holding the interpreter lock);
      - by position (round boundary or inside the step) and by the kernel that ends the gap (part: kernel);
      - per rank: idle and host-late ms per step;
      - the forward thread's HIP calls per step (calls, us per call; the thread that launched most of the step's
        kernels, the host span from the step's first launch to the next step's), so a fork's hipEventRecord and
        hipStreamWaitEvent per layer and their host cost show; and the ROCTx ranges opened in that span.
    Ms are per rank-step of the type."""
    per, _, _ = typed_steps(load_rocprof(paths), spec, anchor, window_gap_s, min_steps, "--host-gaps", windows)
    host = load_host_api(host_paths)
    gmin = min_gap_us * 1000.0

    def bucket():
        return dict(steps=0, idle=0.0, gaps=0, cls=defaultdict(float), api=defaultdict(float),
                    ranges=defaultdict(float), others=defaultdict(float), pos=defaultdict(lambda: defaultdict(float)),
                    nxt=defaultdict(lambda: [0.0, 0]), calls=defaultdict(lambda: [0, 0.0]),
                    opened=defaultdict(lambda: [0, 0.0]), sync=defaultdict(float))
    by = defaultdict(bucket)
    ranks = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0]))
    for agent, _wi, _win, _steps, ss in per:
        prev_end = None
        for n, st in enumerate(ss):
            ks, rows = st["ks"], st["rows"]
            t = st["joint_type"]
            b = by[t]
            b["steps"] += 1
            rk = ranks[agent][t]
            rk[0] += 1
            order = sorted(range(len(ks)), key=lambda i: ks[i]["start"])
            busy_end = prev_end
            for pos_i, i in enumerate(order):
                k = ks[i]
                if busy_end is not None and k["start"] - busy_end >= gmin:
                    g0, g1 = busy_end, k["start"]
                    dur = g1 - g0
                    pos = "round boundary (before the step's first kernel)" if pos_i == 0 else "inside the step"
                    hd = host.get(k.get("pid"))
                    call = hd["by_corr"].get(k.get("corr")) if hd and k.get("corr") else None
                    if call is None:
                        cls = "no launch record"
                    elif call["end"] <= g0:
                        cls = "queued (device-side wait)"
                    else:
                        cls = "host-late"
                    b["idle"] += dur
                    b["gaps"] += 1
                    b["cls"][cls] += dur
                    b["pos"][pos][cls] += dur
                    key = (rows[i].get("part", "?"), k["kernel"], cls)
                    b["nxt"][key][0] += dur
                    b["nxt"][key][1] += 1
                    rk[1] += dur
                    if cls == "host-late":
                        rk[2] += dur
                        e = min(g1, call["end"])
                        fns, outside = _api_overlap(hd, call["thread"], g0, e)
                        for fn, v in fns.items():
                            b["api"][fn] += v
                            if HOST_SYNC_RX.search(fn):
                                b["sync"][fn] += v
                        b["api"]["(outside the HIP API: host code)"] += outside
                        # the gap past the launch's return, if any, is the launch-to-start latency
                        if g1 > e:
                            b["api"]["(launch returned, kernel not yet started)"] += g1 - e
                        mid = (g0 + e) // 2
                        b["ranges"][_range_path(hd["markers"].get(call["thread"], []), mid)] += dur
                        for th, ms_ in hd["markers"].items():
                            if th != call["thread"]:
                                path = _range_path(ms_, mid)
                                if path != "(no range)":
                                    b["others"][f"thread {th}: {path}"] += dur
                busy_end = k["end"] if busy_end is None else max(busy_end, k["end"])
            prev_end = busy_end
            # the forward thread's HIP calls and ROCTx ranges over the step's host span
            hd = host.get(ks[0].get("pid")) if ks else None
            if hd:
                launches = [hd["by_corr"].get(k.get("corr")) for k in ks if k.get("corr")]
                launches = [c for c in launches if c is not None]
                if launches:
                    thread = max(set(c["thread"] for c in launches),
                                 key=lambda th: sum(1 for c in launches if c["thread"] == th))
                    h0 = min(c["start"] for c in launches if c["thread"] == thread)
                    nxt = ss[n + 1]["ks"] if n + 1 < len(ss) else None
                    h1 = None
                    if nxt:
                        nl = [hd["by_corr"].get(k.get("corr")) for k in nxt if k.get("corr")]
                        nl = [c["start"] for c in nl if c is not None and c["thread"] == thread]
                        h1 = min(nl) if nl else None
                    if h1 is None:
                        h1 = max(c["end"] for c in launches if c["thread"] == thread)
                    calls = hd["calls"].get(thread, [])
                    starts = hd["call_starts"].get(thread, [])
                    for c in calls[bisect.bisect_left(starts, h0):bisect.bisect_left(starts, h1)]:
                        v = b["calls"][c["fn"]]
                        v[0] += 1
                        v[1] += c["end"] - c["start"]
                    for m in hd["markers"].get(thread, []):
                        if h0 <= m["start"] < h1:
                            v = b["opened"][_range_name(m["name"])]
                            v[0] += 1
                            v[1] += m["end"] - m["start"]
    out = {}
    for t, b in by.items():
        n = b["steps"] or 1
        ms = lambda v: v / 1e6 / n  # noqa: E731 - ns summed over the type's steps -> ms per rank-step
        out[t] = dict(
            steps=b["steps"], gaps_per_step=b["gaps"] / n, idle_ms_per_step=ms(b["idle"]),
            classes={c: ms(v) for c, v in sorted(b["cls"].items(), key=lambda x: -x[1])},
            by_position={p: {c: ms(v) for c, v in d.items()} for p, d in b["pos"].items()},
            host_late_by_api={f: ms(v) for f, v in sorted(b["api"].items(), key=lambda x: -x[1])[:top]},
            host_late_in_blocking_calls={f: ms(v) for f, v in sorted(b["sync"].items(), key=lambda x: -x[1])},
            host_late_by_range={r: ms(v) for r, v in sorted(b["ranges"].items(), key=lambda x: -x[1])[:top]},
            host_late_other_threads={r: ms(v) for r, v in sorted(b["others"].items(), key=lambda x: -x[1])[:top]},
            next_kernels=[dict(part=p, kernel=k, cls=c, ms_per_step=ms(v[0]), gaps_per_step=v[1] / n)
                          for (p, k, c), v in sorted(b["nxt"].items(), key=lambda x: -x[1][0])[:top]],
            forward_thread_calls={f: dict(calls_per_step=v[0] / n, us_per_call=v[1] / v[0] / 1e3 if v[0] else 0.0,
                                          ms_per_step=ms(v[1]))
                                  for f, v in sorted(b["calls"].items(), key=lambda x: -x[1][1])[:top]},
            forward_thread_ranges={r: dict(per_step=v[0] / n, ms_per_step=ms(v[1]))
                                   for r, v in sorted(b["opened"].items(), key=lambda x: -x[1][1])[:top]})
    rank_out = {a: {t: dict(steps=v[0], idle_ms_per_step=v[1] / 1e6 / v[0], host_late_ms_per_step=v[2] / 1e6 / v[0])
                    for t, v in d.items()} for a, d in sorted(ranks.items())}
    return dict(min_gap_us=min_gap_us, types=out, ranks=rank_out)


def host_gaps_markdown(hg):
    L = [f"GPU-idle gaps of at least {hg['min_gap_us']:g} us and what the host did meanwhile (ms per rank-step):", ""]
    for t, v in hg["types"].items():
        L += [f"### {t}: {v['steps']} rank-steps, {v['gaps_per_step']:.1f} gaps and {v['idle_ms_per_step']:.3f} ms idle "
              "a step", "", "| class | ms | " + " | ".join(v["by_position"]) + " |",
              "|---|---|" + "---|" * len(v["by_position"])]
        for c, x in v["classes"].items():
            L.append(f"| {c} | {x:.3f} | " + " | ".join(f"{d.get(c, 0.0):.3f}" for d in v["by_position"].values()) + " |")
        L += ["", "| host-late time by HIP function on the launching thread | ms |", "|---|---|"]
        L += [f"| {f} | {x:.3f} |" for f, x in v["host_late_by_api"].items()]
        if v["host_late_in_blocking_calls"]:
            L += ["", "blocking calls inside host-late gaps: " + ", ".join(
                f"{f} {x:.3f} ms" for f, x in v["host_late_in_blocking_calls"].items())]
        L += ["", "| host-late time by ROCTx range (outer>inner) | ms |", "|---|---|"]
        L += [f"| {r} | {x:.3f} |" for r, x in v["host_late_by_range"].items()]
        if v["host_late_other_threads"]:
            L += ["", "| ranges open on the process's other threads during host-late gaps | ms |", "|---|---|"]
            L += [f"| {r} | {x:.3f} |" for r, x in v["host_late_other_threads"].items()]
        L += ["", "| next kernel (part: kernel) | class | ms | gaps |", "|---|---|---|---|"]
        L += [f"| {x['part']}: {x['kernel'][:90]} | {x['cls']} | {x['ms_per_step']:.3f} | {x['gaps_per_step']:.2f} |"
              for x in v["next_kernels"]]
        L += ["", "| forward thread's HIP call | calls a step | us a call | ms a step |", "|---|---|---|---|"]
        L += [f"| {f} | {x['calls_per_step']:.1f} | {x['us_per_call']:.2f} | {x['ms_per_step']:.3f} |"
              for f, x in v["forward_thread_calls"].items()]
        if v["forward_thread_ranges"]:
            L += ["", "| ROCTx range opened on the forward thread | per step | ms a step |", "|---|---|---|"]
            L += [f"| {r} | {x['per_step']:.2f} | {x['ms_per_step']:.3f} |" for r, x in v["forward_thread_ranges"].items()]
        L.append("")
    types = sorted({t for d in hg["ranks"].values() for t in d})
    L += ["| rank | " + " | ".join(f"{t} idle / host-late ms" for t in types) + " |", "|---|" + "---|" * len(types)]
    for a, d in hg["ranks"].items():
        L.append(f"| {a} | " + " | ".join(
            f"{d[t]['idle_ms_per_step']:.3f} / {d[t]['host_late_ms_per_step']:.3f}" if t in d else "-" for t in types) + " |")
    return L


STEP_RECORDS_RULE = (
    "--step-records FILE (with --trace): one record per rank-step of the --step-records-types joint step types (default "
    "prefill-carrying, prefill-only): agent, window, start (trace ns; UTC epoch with --clock-offset), wall, GPU-busy and "
    "kernel ms, own and joint type, the step's shapes, and its parts as the aggregate books them (the collectives' peer "
    "wait split per launch into PEER_WAIT, split_collective_wait); idle_ms = wall - busy, overlap_ms = kernel - busy, so "
    "parts + idle - overlap = wall; parts_share the same parts by busy share (BUSY_SHARE_RULE: parts_share + idle = "
    "wall); symbols {PART<tab>KERNEL: [dispatches, ms, share ms]} (raw kernel time and busy share, the peer wait not "
    "split), for --rebook and --symbol-sum in --step-bins")
STEP_BINS_RULE = (
    "--step-bins LABEL=RECORDS_JSON (two or more; the first is A, every later one is compared as B): each side's "
    "rank-step records grouped into data-parallel passes (records of one window whose starts lie within --bins-tol-us "
    "of the pass's first; passes with fewer than --bins-ranks ranks, or fewer than --bins-min-tokens summed prompt tokens, "
    "are dropped and counted; with --bins-merge-prep-ms MS a rank-step shorter than MS without prompt tokens is first "
    "merged into the same rank's next record when that starts where it ends, _merge_prep). A rank's prompt tokens "
    "are its record's prefill_tokens shape (vLLM inferred: padded slots less 6 per rejection row, including context "
    "requests; 0 when absent), or with "
    "--bins-log LABEL=SERVER_LOG the server log's round (batch_log.py dp_rounds of every rank's Prefill/Mix/Decode "
    "lines; line_prompt_tokens at --bins-verify-rows) that is the latest with a Prefill or Mix line at most "
    "--bins-slack-ms after the pass's UTC start and at most --bins-max-lag-ms before it, agents mapped to DP ranks in "
    "sorted order (or --agent-ranks); its log ms (the round's dispatch gap, ROUND_LAG) is kept beside the traced wall. "
    "Per pass: T the summed prompt tokens, Tmax the largest rank's, the wall (mean of the ranks' walls), and three "
    "views of the parts (--group rows merged; '(idle)' and OVERLAP_ROW added so each rank's rows sum to its wall): "
    "--rebook FROM:REGEX=TO moves a record's symbols' ms between parts (REBOOK_RULE) and each --symbol-sum NAME=REGEX "
    "adds a row 'sym: NAME' (the matching symbols' raw ms, beside the parts, not in the wall's sum); "
    "--bins-basis share takes the records' parts_share (BUSY_SHARE_RULE) instead of their kernel time; "
    "'setter' the rank with the least peer wait (it arrives last at the collectives, so it sets the pass's length), "
    "'mean' the ranks' mean, 'tmax' the rank with the most prompt tokens. Bins by T (--bins-sum-edges) and by Tmax "
    "(--bins-max-edges): passes, means and the wall's sd; A - B per bin and part. Fits: per side, part and view the "
    "least-squares line ms = a + b T (numerics/range_compare.py fit_line) over passes with T >= --bins-fit-from. "
    "Served distribution (--bins-weights LO-HI=SHARE,... over the sum bins, with --bins-at LO-HI=T the tokens at which "
    "a bin's fitted lines are evaluated, default A's bin mean): binned excess = sum of SHARE x (A - B) over the bins "
    "where both sides have passes, divided by those bins' shares (the covered share given); fitted excess = sum of "
    "SHARE x (fit A - fit B) at the bin tokens over the bins from --bins-fit-from, likewise normalised")
STEP_BINS_SUM_EDGES = (0, 40000, 80000, 120000, 160000, 200000, 240000, 280000)
STEP_BINS_MAX_EDGES = (0, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 32769)


def _bins_log_rounds(log, verify_rows=6, tol_s=0.02):
    """--bins-log: the server log's rounds with a Prefill or Mix line ([(ts, {dp_rank: tokens}, {dp_rank: decode
    rows}, log ms)]; batch_log.py dp_rounds and line_prompt_tokens, the one pairing and token rule of the log)."""
    bl = _batch_log()
    _, lines = _round_lines(_file_key(log))
    out = []
    for r in bl.dp_rounds(lines, tol_s, bl.ROUND_LAG):
        if not any(e["kind"] in ("Prefill", "Mix") for e in r["lines"].values()):
            continue
        out.append((r["ts"], {int(q): bl.line_prompt_tokens(e, verify_rows) for q, e in r["lines"].items()},
                    {int(q): bl.line_decode_rows(e) for q, e in r["lines"].items()}, r["ms"]))
    return out


def parse_edges(text, default):
    """'0,20,40' -> (0, 20, 40): bin edges for _bin_of (--bins-sum-edges, --bins-max-edges, --copy-bins), increasing
    integers; default when text is empty."""
    if not text:
        return default
    edges = tuple(int(e) for e in text.split(","))
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"edges {text!r}: expected increasing integers such as 0,20,40")
    return edges


def _bin_names(edges):
    """The labels of edges' bins in order: 'lo-hi' per [lo, hi) and 'last+' for the bin open above (_bin_of)."""
    return [f"{lo}-{hi}" for lo, hi in zip(edges, edges[1:])] + [f"{edges[-1]}+"]


def _bin_of(x, edges):
    """The [lo, hi) bin of x over edges (the last open above), as 'lo-hi' / 'lo+' (_bin_names)."""
    for (lo, hi), name in zip(zip(edges, edges[1:]), _bin_names(edges)):
        if lo <= x < hi:
            return name
    return _bin_names(edges)[-1]


def _record_rows(x, rebook=(), sums=(), basis="kernel", sum_part=None):
    """A --step-records record's rows: its parts after rebook [(from, compiled regex, to)], '(idle)', OVERLAP_ROW and
    'sym: NAME' for sums [(name, compiled regex)] (STEP_BINS_RULE); basis "share": the parts by busy share
    (parts_share, BUSY_SHARE_RULE; no OVERLAP_ROW, the symbols' share ms). With sum_part (--symbol-sum-part) a sum
    counts only the symbols the record books to that part (as booked, before rebook)."""
    j = 1 if basis == "kernel" else 2
    if basis == "kernel":
        d = dict(x["parts"], **{"(idle)": x["idle_ms"], OVERLAP_ROW: -x["overlap_ms"]})
    else:
        d = dict(x["parts_share"], **{"(idle)": x["idle_ms"]})
    syms = x.get("symbols") or {}
    for src, rx, dst in rebook:
        for key, v in syms.items():
            part, kernel = key.split("\t", 1)
            if part == src and rx.search(kernel):
                d[src] = d.get(src, 0.0) - v[j]
                d[dst] = d.get(dst, 0.0) + v[j]
    for name, rx in sums:
        d["sym: " + name] = sum(v[j] for key, v in syms.items() if rx.search(key.split("\t", 1)[1])
                                and (sum_part is None or key.split("\t", 1)[0] == sum_part))
    return d


VLLM_BINS_RULE = (
    "DEP8 --bins-vllm-log: PID to DP rank by vllm-step-anchor. Only complete, consecutive indexed timer streams. "
    "Contiguous passes must map to consecutive iterations. Both ends on each rank must be within --bins-slack-ms "
    "of its timer, with one rejection workgroup per "
    "scheduled request and enough hash slots for the scheduled inputs. Only unique increasing matches. Rows are "
    "logged generation requests, prompt tokens logged ctx_tokens. Grid rows include context requests, query slots "
    "include padding, and shape prefill_tokens is inferred. Unmatched passes are excluded.")


def _vllm_timers(path, records, windows, slack):
    """Return the trace agent to rank map and complete indexed timers per capture, retaining whole edge indices."""
    bl = _batch_log()
    with open(path, errors="replace") as f:
        steps, anchors, _ = bl.parse_vllm_steps(f)
    ranks = set(range(8))
    pid_rank = {a["pid"]: a["dp"] for a in anchors}
    if len(anchors) != 8 or len(pid_rank) != 8 or set(pid_rank.values()) != ranks:
        raise ValueError("--bins-vllm-log needs one distinct PID anchor per DEP8 rank")
    amap = {}
    spans = {}
    for r in records:
        if r.get("pid") not in pid_rank or r.get("start_utc_epoch") is None:
            raise ValueError("--bins-vllm-log needs --step-records-pids matching the log and --clock-offset")
        dp = pid_rank[r["pid"]]
        if amap.setdefault(r["agent"], dp) != dp:
            raise ValueError("multiple timer ranks for one trace agent")
        if r["window_index"] not in windows:
            continue
        t = r["start_utc_epoch"]
        lo, hi = spans.get(r["window_index"], (t, t))
        spans[r["window_index"]] = min(lo, t), max(hi, t)
    if len(amap) != 8 or set(amap.values()) != ranks:
        raise ValueError("--bins-vllm-log needs one trace agent per DEP8 rank")
    # Select by index before validating. A UTC cut through one iteration can split its ranks.
    timers = {}
    for wi, (lo, hi) in spans.items():
        indices = [s["i"] for s in steps if lo - slack <= s["start"] <= hi + slack]
        if not indices:
            timers[wi] = []
            continue
        first, last = min(indices), max(indices)
        selected = [s for s in steps if first <= s["i"] <= last]
        groups, _ = bl.indexed_vllm_groups(selected, -math.inf, math.inf, 8)
        timers[wi] = list(groups)
    return amap, timers


def _vllm_matches(clusters, amap, timers, slack):
    """Map each uninterrupted run to a unique sequence of consecutive indices, never choosing the nearest timer."""
    def compatible(c, g):
        for x, s in zip(c, g):
            t = x["start_utc_epoch"]
            if (s["dummy"] or abs(t - s["start"]) > slack or abs(t + x["wall_ms"] / 1e3 - s["end"]) > slack
                    or x["shape"]["decode_requests"] != s["gen_reqs"] + s["ctx_reqs"]
                    or x["shape"]["query_tokens"] < s["gen_tokens"] + s["ctx_tokens"]):
                return False
        return True

    def contiguous(prev, cur):
        return all(abs(a["start_ns"] + a["wall_ms"] * 1e6 - b["start_ns"]) < 1000 for a, b in zip(prev, cur))

    # Partial edges and marker-only fragments cannot establish an offset or bridge a gap.
    runs, matches = [], {}
    for i, c in enumerate(clusters):
        if len(c) < 8:
            continue
        if any((x.get("shape") or {}).get(k) is None for x in c for k in ("decode_requests", "query_tokens")):
            matches[i] = None, "missing_body"
            continue
        ordered = sorted(c, key=lambda x: amap[x["agent"]])
        if not runs or runs[-1][-1][0] != i - 1 or not contiguous(runs[-1][-1][1], ordered):
            runs.append([])
        runs[-1].append((i, ordered))
    uses = defaultdict(list)
    for run in runs:
        starts = [j for j in range(len(timers) - len(run) + 1)
                  if all(compatible(c, timers[j + k]) for k, (_, c) in enumerate(run))]
        for k, (i, _) in enumerate(run):
            if len(starts) == 1:
                g = timers[starts[0] + k]
                matches[i] = g, None
                uses[g[0]["i"]].append(i)
            else:
                matches[i] = None, "ambiguous" if starts else "unmatched"
    for indices in uses.values():
        if len(indices) > 1:
            for i in indices:
                matches[i] = None, "reused_or_reversed"
    return matches


def _merge_prep(records, prep_ms, fragments_only=False):
    """--bins-merge-prep-ms: a rank-step shorter than prep_ms with no prompt tokens whose same-rank successor record
    starts where it ends (a step's preparation the anchor split off, e.g. vLLM's _prepare_prefill_inputs_kernel before
    its _expand_idx_mapping_kernel) is merged into that successor: walls, busy, kernel, idle, overlap, parts and symbols
    added, the start and UTC start the fragment's, the type and shapes the successor's. Returns (records, merged)."""
    by = defaultdict(list)
    for r in records:
        by[(r["window_index"], r["agent"])].append(r)
    out, merged = [], 0
    for rs in by.values():
        rs.sort(key=lambda r: r["start_ns"])
        pend = None
        for r in rs:
            if pend is not None and abs(r["start_ns"] - (pend["start_ns"] + pend["wall_ms"] * 1e6)) < 1000:
                m = dict(r, start_ns=pend["start_ns"], symbols=dict(r.get("symbols") or {}))
                if pend.get("start_utc_epoch") is not None:
                    m["start_utc_epoch"] = pend["start_utc_epoch"]
                for k in ("wall_ms", "busy_ms", "kernel_ms", "idle_ms", "overlap_ms"):
                    m[k] = r[k] + pend[k]
                for key in ("parts", "parts_share"):
                    if key in r:
                        m[key] = dict(r[key])
                        for q, v in pend.get(key, {}).items():
                            m[key][q] = m[key].get(q, 0.0) + v
                for q, v in (pend.get("symbols") or {}).items():
                    v0 = m["symbols"].get(q, [0] * len(v))
                    m["symbols"][q] = [a + b for a, b in zip(v0, v)]
                m["merged_prep_ms"] = pend["wall_ms"]
                r, pend = m, None
                merged += 1
            elif pend is not None:
                out.append(pend)
                pend = None
            shape = r.get("shape") or {}
            if (r["wall_ms"] < prep_ms and not shape.get("prefill_tokens") and "merged_prep_ms" not in r
                    and (not fragments_only or ("decode_requests" not in shape and "query_tokens" not in shape))):
                pend = r
            else:
                out.append(r)
        if pend is not None:
            out.append(pend)
    return out, merged


def step_passes(records, tol_us=5000.0, ranks=None, rounds=None, agent_ranks=None, slack_ms=50.0, max_lag_ms=600.0,
                groups=None, windows=None, rebook=(), sums=(), prep_ms=0.0, min_tokens=1.0, basis="kernel",
                sum_part=None, decode_rows=False, vllm_log=None, keep_records=False):
    """--step-bins: one side's data-parallel passes from its --step-records records (STEP_BINS_RULE). Returns
    (passes, info): each pass {window, start_ns, start_utc_epoch, ranks, tokens {rank: T}, rows {rank: decode rows},
    T, Tmax, tmax_rank, setter_rank, wall_ms, wall_spread_ms, log_ms, log_lag_ms, views {setter|mean|tmax: {row:
    ms}}}; info counts the passes dropped (too few ranks, no log round)."""
    if decode_rows and (rounds is not None or prep_ms or any(r["joint_type"] != "decode-only" for r in records)):
        raise ValueError("--bins-decode-rows needs decode-only records without a prompt log or prep merge")
    member = {p: g for g, ps in (groups or {}).items() for p in ps}
    agents = sorted({r["agent"] for r in records})
    amap = agent_ranks or {a: i for i, a in enumerate(agents)}
    nr = ranks or len(agents)
    by_win = defaultdict(list)
    for r in records:
        if windows is None or r["window_index"] in windows:
            by_win[r["window_index"]].append(r)
    stamps = [x[0] for x in rounds] if rounds else None
    passes, info = [], dict(few_ranks=0, few_rank_records=0, no_log_round=0, below_min_tokens=0, merged_prep=0, ranks=nr)
    if vllm_log is not None:
        if rounds is not None or agent_ranks is not None or nr != 8:
            raise ValueError("--bins-vllm-log needs DEP8 without another log or rank mapping")
        if not math.isfinite(slack_ms) or slack_ms < 0:
            raise ValueError("--bins-slack-ms must be finite and nonnegative")
        amap, timers = _vllm_timers(vllm_log, records, by_win, slack_ms / 1e3)
        info.update(work_source=VLLM_BINS_RULE, agent_ranks=amap, slack_ms=slack_ms, dropped={}, matched=0)
        last_index = -1
    elif rounds is None and any("query_tokens" in (r.get("shape") or {}) and
                                any(k.endswith("\t_rejection_kernel") for k in r.get("symbols", {})) for r in records):
        info["shape_warning"] = ("Inferred vLLM work: rejection rows include context requests. "
                                 "Prompt tokens use padded hash slots less six per rejection row.")
    if prep_ms:
        for wi in list(by_win):
            by_win[wi], n = _merge_prep(by_win[wi], prep_ms, fragments_only=vllm_log is not None)
            info["merged_prep"] += n
    for wi in sorted(by_win):
        rs = sorted(by_win[wi], key=lambda r: r["start_ns"])
        clusters, cur = [], None
        for r in rs:
            if cur is not None and r["start_ns"] - cur[0]["start_ns"] <= tol_us * 1e3 and r["agent"] not in {
                    x["agent"] for x in cur}:
                cur.append(r)
                continue
            cur = [r]
            clusters.append(cur)
        if vllm_log is not None:
            matches = _vllm_matches(clusters, amap, timers[wi], slack_ms / 1e3)
        for ci, c in enumerate(clusters):
            if len(c) < nr:
                info["few_ranks"] += 1
                info["few_rank_records"] += len(c)
                continue
            p = dict(window=wi, start_ns=c[0]["start_ns"], start_utc_epoch=c[0].get("start_utc_epoch"),
                     ranks=len(c), log_ms=None, log_lag_ms=None)
            if vllm_log is not None:
                g, reason = matches[ci]
                if g and g[0]["i"] <= last_index:
                    reason = "reused_or_reversed"
                if g and decode_rows and any(s["ctx_reqs"] for s in g):
                    reason = "not_decode"
                if reason:
                    info["no_log_round"] += 1
                    info["dropped"][reason] = info["dropped"].get(reason, 0) + 1
                    continue
                last_index = g[0]["i"]
                info["matched"] += 1
                p.update(iteration=last_index, rows={s["dp"]: s["gen_reqs"] for s in g},
                         tokens={s["dp"]: s["ctx_tokens"] for s in g},
                         context_requests={s["dp"]: s["ctx_reqs"] for s in g},
                         generation_tokens={s["dp"]: s["gen_tokens"] for s in g},
                         rejection_rows={amap[x["agent"]]: x["shape"]["decode_requests"] for x in c},
                         query_slots={amap[x["agent"]]: x["shape"]["query_tokens"] for x in c},
                         inferred_prompt={amap[x["agent"]]: x["shape"].get("prefill_tokens") for x in c},
                         max_edge_ms=max(abs(x["start_utc_epoch"] + delta - g[amap[x["agent"]]][key]) * 1e3
                                         for x in c for key, delta in (("start", 0), ("end", x["wall_ms"] / 1e3))),
                         log_ms=statistics.mean(s["gpu_ms"] for s in g),
                         log_lag_ms=(p["start_utc_epoch"] - min(s["start"] for s in g)) * 1e3)
            elif rounds is not None:
                t = p["start_utc_epoch"]
                j = bisect.bisect_right(stamps, t + slack_ms / 1e3) - 1 if t is not None else -1
                if j < 0 or t - stamps[j] > max_lag_ms / 1e3:
                    info["no_log_round"] += 1
                    continue
                _, toks, rows, lms = rounds[j]
                p["tokens"] = {amap[x["agent"]]: float(toks.get(amap[x["agent"]], 0)) for x in c}
                p["rows"] = {amap[x["agent"]]: float(rows.get(amap[x["agent"]], 0)) for x in c}
                p["log_ms"], p["log_lag_ms"] = lms, (t - stamps[j]) * 1e3
            else:
                p["tokens"] = {amap[x["agent"]]: float((x["shape"] or {}).get("prefill_tokens") or 0.0) for x in c}
                p["rows"] = {amap[x["agent"]]: float((x["shape"] or {}).get("decode_requests") or 0.0) for x in c}
            if decode_rows:
                if any((x["shape"] or {}).get("decode_requests") is None for x in c):
                    info["missing_rows"] = info.get("missing_rows", 0) + 1
                    continue
                p["tokens"] = dict(p["rows"])
            per = {}
            for x in c:
                g = defaultdict(float)
                for q, v in _record_rows(x, rebook, sums, basis, sum_part).items():
                    g[member.get(q, q)] += v
                per[amap[x["agent"]]] = g
            walls = [x["wall_ms"] for x in c]
            p["T"] = sum(p["tokens"].values())
            if p["T"] < min_tokens:
                info["below_min_tokens"] += 1
                continue
            p["merged_prep_ms"] = sum(x.get("merged_prep_ms", 0.0) for x in c) / len(c)
            p["tmax_rank"] = max(p["tokens"], key=lambda q: (p["tokens"][q], -q))
            p["Tmax"] = p["tokens"][p["tmax_rank"]]
            p["setter_rank"] = min(per, key=lambda q: (per[q].get(PEER_WAIT, 0.0), q))
            p["wall_ms"] = sum(walls) / len(walls)
            p["wall_spread_ms"] = max(walls) - min(walls)
            p["busy_ms"] = sum(x["busy_ms"] for x in c) / len(c)
            names = sorted({q for g in per.values() for q in g})
            p["views"] = dict(setter=dict(per[p["setter_rank"]]), tmax=dict(per[p["tmax_rank"]]),
                              mean={q: sum(g.get(q, 0.0) for g in per.values()) / len(per) for q in names})
            if keep_records:
                p["records"] = sorted(c, key=lambda x: amap[x["agent"]])
            passes.append(p)
    if vllm_log is not None:
        info["windows"] = {}
        for wi in sorted(by_win):
            kept = [p for p in passes if p["window"] == wi]
            if kept:
                summary = dict(passes=len(kept), first=kept[0]["iteration"], last=kept[-1]["iteration"],
                               wall_ms=sum(p["wall_ms"] for p in kept), log_ms=sum(p["log_ms"] for p in kept))
                summary["max_edge_ms"] = max(p["max_edge_ms"] for p in kept)
                for k in ("rows", "context_requests", "generation_tokens", "rejection_rows", "query_slots",
                          "inferred_prompt", "tokens"):
                    values = [v for p in kept for v in p[k].values()]
                    summary[k] = sum(values) if None not in values else None
                info["windows"][wi] = summary
    return passes, info


def step_bins(sides, sum_edges=STEP_BINS_SUM_EDGES, max_edges=STEP_BINS_MAX_EDGES, fit_from=0.0, weights=None,
              at=None, views=("setter", "mean")):
    """--step-bins (STEP_BINS_RULE): sides [(label, passes, info)], the first A. Returns {sides, bins {sum_tokens,
    max_tokens}: [{bin, sides {label: {passes, T, Tmax, wall_ms, wall_sd, log_ms, rows, views {view: {row: ms}}}}}],
    fits {label: {view: {row: fit_line}}}, served {B label: {view: {row: {binned, fitted}}}}}."""
    rows = list(dict.fromkeys(q for _, ps, _ in sides for p in ps for v in p["views"].values() for q in v))
    out = dict(rule=STEP_BINS_RULE, sides={}, bins={}, fits={}, served={}, rows=rows, fit_from=fit_from,
               views=list(views))
    if any("work_source" in info for _, _, info in sides):
        out["rule"] += ". " + VLLM_BINS_RULE
    for lab, ps, info in sides:
        lags = sorted(p["log_lag_ms"] for p in ps if p.get("log_lag_ms") is not None)
        out["sides"][lab] = dict(info, passes=len(ps), setter_is_tmax=(
            sum(p["setter_rank"] == p["tmax_rank"] for p in ps) / len(ps) if ps else None), log_lag_ms=dict(
            p10=lags[int(0.1 * (len(lags) - 1))], p50=lags[len(lags) // 2], p90=lags[int(0.9 * (len(lags) - 1))],
            max=lags[-1]) if lags else None)
    for key, edges, field in (("sum_tokens", sum_edges, "T"), ("max_tokens", max_edges, "Tmax")):
        bins = []
        for name in _bin_names(edges):
            b = dict(bin=name, sides={})
            for lab, ps, _ in sides:
                sel = [p for p in ps if _bin_of(p[field], edges) == name]
                if not sel:
                    continue
                ms = _mean_sd_se([p["wall_ms"] for p in sel])
                wm, wsd = ms["mean"], ms["sd"] or 0.0
                lms = [p["log_ms"] for p in sel if p.get("log_ms") is not None]
                b["sides"][lab] = dict(
                    passes=len(sel), T=sum(p["T"] for p in sel) / len(sel), Tmax=sum(p["Tmax"] for p in sel) / len(sel),
                    wall_ms=wm, wall_sd=wsd, log_ms=sum(lms) / len(lms) if lms else None,
                    rows=sum(sum(p["rows"].values()) for p in sel) / len(sel),
                    views={v: {q: sum(p["views"][v].get(q, 0.0) for p in sel) / len(sel) for q in rows} for v in views})
            if b["sides"]:
                bins.append(b)
        out["bins"][key] = bins
    for lab, ps, _ in sides:
        sel = [p for p in ps if p["T"] >= fit_from]
        fv = out["fits"][lab] = {}
        for v in views:
            fv[v] = {}
            for q in ["wall"] + rows:
                ys = [p["wall_ms"] if q == "wall" else p["views"][v].get(q, 0.0) for p in sel]
                try:
                    fv[v][q] = RANGE_COMPARE.fit_line([p["T"] for p in sel], ys)
                except ValueError:
                    fv[v][q] = None
    if weights:
        a_lab = sides[0][0]
        bs = {b["bin"]: b for b in out["bins"]["sum_tokens"]}
        for lab, _, _ in sides[1:]:
            sv = out["served"][lab] = {}
            for v in views:
                sv[v] = {}
                for q in ["wall"] + rows:
                    num = cov = fnum = fcov = 0.0
                    for name, w in weights.items():
                        b = bs.get(name)
                        if b and a_lab in b["sides"] and lab in b["sides"]:
                            sa, sb = b["sides"][a_lab], b["sides"][lab]
                            da = sa["wall_ms"] if q == "wall" else sa["views"][v].get(q, 0.0)
                            db = sb["wall_ms"] if q == "wall" else sb["views"][v].get(q, 0.0)
                            num, cov = num + w * (da - db), cov + w
                        lo = float(name.split("-")[0].rstrip("+"))
                        fa, fb = out["fits"][a_lab][v].get(q), out["fits"][lab][v].get(q)
                        t = (at or {}).get(name) or (b["sides"][a_lab]["T"] if b and a_lab in b["sides"] else None)
                        if lo >= fit_from and fa and fb and t is not None:
                            fnum += w * ((fa["intercept"] + fa["slope"] * t) - (fb["intercept"] + fb["slope"] * t))
                            fcov += w
                    sv[v][q] = dict(binned=num / cov if cov else None, binned_share=cov,
                                    fitted=fnum / fcov if fcov else None, fitted_share=fcov)
    return out


def step_bins_markdown(sb, top=40):
    f = _dash
    labs = list(sb["sides"])
    a = labs[0]
    L = ["## passes per side", "", "| side | ranks | passes | setter is the largest-token rank | merged prep records | "
         "dropped: few ranks (records) | dropped: no log round | dropped: below min tokens | "
         "log lag ms p10 / p50 / p90 / max |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, s in sb["sides"].items():
        lg = s.get("log_lag_ms")
        L.append(f"| {lab} | {s['ranks']} | {s['passes']} | {f(s['setter_is_tmax'], 3)} | {s['merged_prep']} | "
                 f"{s['few_ranks']} ({s['few_rank_records']}) | "
                 f"{s['no_log_round']} | {s['below_min_tokens']} | "
                 + (f"{lg['p10']:.1f} / {lg['p50']:.1f} / {lg['p90']:.1f} / {lg['max']:.1f}" if lg else "-") + " |")
    for lab, s in sb["sides"].items():
        if "shape_warning" in s:
            L += ["", f"{lab}: {s['shape_warning']}"]
        if "work_source" in s:
            L += ["", f"{lab}: {s['work_source']} Matched {s['matched']}, dropped by reason {s['dropped']}."]
    for key in ("sum_tokens", "max_tokens"):
        L += ["", f"## bins by {key}", "", "| bin | side | passes | T | Tmax | decode rows | wall ms (sd) | log ms |",
              "|---|---|---|---|---|---|---|---|"]
        for b in sb["bins"][key]:
            for lab, s in b["sides"].items():
                L.append(f"| {b['bin']} | {lab} | {s['passes']} | {s['T']:.0f} | {s['Tmax']:.0f} | {s['rows']:.1f} | "
                         f"{s['wall_ms']:.2f} ({s['wall_sd']:.2f}) | {f(s['log_ms'])} |")
        for v in sb["views"]:
            for lab in labs[1:]:
                both = [b for b in sb["bins"][key] if a in b["sides"] and lab in b["sides"]]
                if not both:
                    continue
                L += ["", f"### {a} - {lab} by {key}, view {v} (ms a pass; {a} / {lab} in brackets)", "",
                      "| row | " + " | ".join(b["bin"] for b in both) + " |", "|---|" + "---|" * len(both)]
                for q in ["wall"] + sb["rows"]:
                    cells = []
                    for b in both:
                        sa, sbb = b["sides"][a], b["sides"][lab]
                        x = sa["wall_ms"] if q == "wall" else sa["views"][v].get(q, 0.0)
                        y = sbb["wall_ms"] if q == "wall" else sbb["views"][v].get(q, 0.0)
                        cells.append(f"{x - y:+.2f} ({x:.2f} / {y:.2f})")
                    L.append(f"| {q} | " + " | ".join(cells) + " |")
    for v in sb["views"]:
        L += ["", f"## fits ms = a + b T over passes with T >= {sb['fit_from']:.0f}, view {v} (b in us a summed token)",
              "", "| row | " + " | ".join(f"{lab} a | {lab} b | {lab} r2 | {lab} n" for lab in labs) + " |",
              "|---|" + "---|---|---|---|" * len(labs)]
        for q in ["wall"] + sb["rows"]:
            cells = []
            for lab in labs:
                ft = sb["fits"][lab][v].get(q)
                cells += [f"{ft['intercept']:.2f}", f"{1e3 * ft['slope']:.4f}", f"{ft['r2']:.3f}", str(ft["n"])] \
                    if ft else ["-"] * 4
            L.append(f"| {q} | " + " | ".join(cells) + " |")
    for lab, sv in sb["served"].items():
        for v, rows in sv.items():
            L += ["", f"## {a} - {lab} at the served distribution, view {v} (ms a Mix pass)", "",
                  "| row | binned | covered share | fitted | fitted share |", "|---|---|---|---|---|"]
            for q, x in sorted(rows.items(), key=lambda kv: -(kv[1]["binned"] or 0.0)):
                L.append(f"| {q} | {f(x['binned'])} | {f(x['binned_share'], 4)} | {f(x['fitted'])} | "
                         f"{f(x['fitted_share'], 4)} |")
    if sb.get("decode_rows"):
        missing = {lab: s.get("missing_rows", 0) for lab, s in sb["sides"].items()}
        L = [f"Decode-only passes dropped for missing rows: {missing}", ""] + [
            line.replace("token", "row").replace("Mix pass", "decode pass") if line.startswith(("##", "| side |")) else line
            for line in L]
    return L


def parse_agent_ranks(text):
    """--agent-ranks AGENT=RANK,...: {agent: DP rank}, None when not given."""
    return {x.rsplit("=", 1)[0]: int(x.rsplit("=", 1)[1]) for x in text.split(",")} if text else None


def units_basis(ap, text, side):
    """--units-basis OUT,PRE,WALL_MS (output tokens, computed prefill tokens, rank time ms) as floats; without it the
    given compare side's own (its out, pre_tok and wall): --excess-units takes the last side's, --pool-windows the
    anchor's."""
    basis = tuple(float(v) for v in text.split(",")) if text else (side["out"], side["pre_tok"], side["wall"])
    if len(basis) != 3:
        ap.error("--units-basis OUT,PRE,WALL_MS")
    return basis


def _capture_dispatches(passes, rows, slack_ms):
    """Align a contiguous DEP8 capture to a unique run by local kind and decode grid, then audit both clocks."""
    def agrees(p, row):
        if row["active"] != 8 or row["ms"] is None:
            return False
        for d, x in enumerate(p["records"]):
            if row["p"][d]:
                if x["type"] != "prefill-carrying":
                    return False
            elif x["type"] != "decode-only" or x["shape"].get("decode_requests") != row["g"][d]:
                return False
        return True

    for a, b in zip(passes, passes[1:]):
        if any(abs(x["start_ns"] + x["wall_ms"] * 1e6 - y["start_ns"]) > 1000
               for x, y in zip(a["records"], b["records"])):
            raise ValueError("dispatch alignment needs uninterrupted rank streams")
    t = passes[0]["start_utc_epoch"]
    starts = [j for j in range(len(rows) - len(passes) - 1)
              if abs(rows[j + 1]["t"] - t) * 1000 <= slack_ms and
              all(agrees(p, rows[j + i]) for i, p in enumerate(passes))]
    if len(starts) != 1:
        raise ValueError(f"{len(starts)} compatible dispatch sequences for {len(passes)} passes")
    j = starts[0]
    for shift in (-1, 0, 1):
        if j + shift >= 0:
            print("alignment", shift, sum(agrees(p, rows[j + i + shift]) for i, p in enumerate(passes)), len(passes))
    for i, p in enumerate(passes, j):
        edge = max(abs(x["start_utc_epoch"] + delta - rows[i + k]["t"]) * 1000
                   for x in p["records"] for k, delta in ((1, 0), (2, x["wall_ms"] / 1000)))
        if edge > slack_ms:
            raise ValueError(f"dispatch boundary off by {edge:.3f} ms")
        p.update(max_edge_ms=edge, iteration=i)
    return rows[j:j + len(passes)]


def _capture_join(engine, point, records, rows, slack_ms):
    opts = {}
    if engine == "T":
        with (point / "server.stderr.log").open(errors="replace") as f:
            ids = {int(pid): int(dp) for line in f if "rocprofv3_main" in line
                   for pid, dp in re.findall(r"\[PID=(\d+)\].*--process-title tokenspeed::scheduler_\w+_dp(\d+)\b", line)}
        ranks = {x["agent"]: ids[x["pid"]] for x in records}
        if (len(ids) != 8 or len(ranks) != 8 or set(ranks.values()) != set(range(8))
                or any(ranks[x["agent"]] != ids[x["pid"]] for x in records)):
            raise ValueError("inconsistent scheduler IDs")
        opts["agent_ranks"] = ranks
    else:
        opts.update(vllm_log=point / "server.stdout.log", prep_ms=100)
    passes, info = step_passes(records, ranks=8, min_tokens=0, keep_records=True, slack_ms=slack_ms, **opts)
    if engine == "V":
        ranks = info["agent_ranks"]
        indexed = {r["index"]: r for r in rows}
        matched = [indexed[p["iteration"]] for p in passes]
        for p, r in zip(passes, matched):
            if any((p["rows"][d], p["tokens"][d]) != (r["g"][d], r["p"][d]) for d in range(8)):
                raise ValueError("timer join disagrees with indexed stream")
    else:
        matched = []
        for wi in sorted({p["window"] for p in passes}):
            matched.extend(_capture_dispatches([p for p in passes if p["window"] == wi], rows, slack_ms))
    print("join", engine, ranks, len(records), info["merged_prep"], info["few_ranks"], info["few_rank_records"],
          info.get("dropped"), len(passes))
    if len(set(map(id, matched))) != len(passes):
        raise ValueError("duplicate round in capture")
    for p, r in zip(passes, matched):
        r["capture"] = p
    return matched


def _capture_cells(samples, key):
    tables, common = _batch_log().work_cells(samples, key)
    common = sorted(common)
    return [[t[k] for k in common] for t in tables]


def _capture_mass(rows):
    return "%d:%d:%d:%.4f" % (len(rows), sum(r["G"] for r in rows), sum(r["P"] for r in rows),
                              sum(r["ms"] or 0 for r in rows))


def _capture_means(groups, fields):
    # Equal weight per occupied cell and per round within that cell.
    return " ".join(f"{statistics.mean(statistics.mean(r[f] for r in g) for g in groups):.4f}" for f in fields)


def _capture_parts(label, groups, collective, ranks=False):
    rows = [r for g in groups for r in g]
    values = []
    for r in rows:
        p = r["capture"]
        for d, x in enumerate(p["records"]):
            v = dict(wall=x["wall_ms"], busy=x["busy_ms"], kernel=x["kernel_ms"], idle=x["idle_ms"],
                     overlap=x["overlap_ms"], peer=x["parts"].get(PEER_WAIT, 0),
                     collective=sum(s[1] for k, s in x["symbols"].items() if collective.search(k.split("\t", 1)[1])),
                     G=r["g"][d], P=r["p"][d])
            v["balance"] = v["wall"] - sum(x["parts"].values()) - v["idle"] + v["overlap"]
            v["share_balance"] = v["busy"] - sum(x["parts_share"].values())
            values.append(v)
            x["account"] = v
    fields = "G P wall kernel busy idle overlap peer collective".split()
    if ranks:
        for d in range(8):
            print("rank", label, d, _capture_means([values[d::8]], fields))
    cells = [[x for r in g for x in r["capture"]["records"]] for g in groups]
    print("parts", label, len(rows), _capture_means([[x["account"] for x in c] for c in cells], fields),
          "%.6g" % max(abs(v[f]) for v in values for f in ("balance", "share_balance")))
    print("bounds", label, min(r["trace_ms"] for r in rows), max(r["trace_ms"] for r in rows),
          min(r["capture"]["busy_ms"] for r in rows), max(r["capture"]["busy_ms"] for r in rows))
    for name in sorted({k for c in cells for x in c for k in x["parts"]}):
        raw, share = [statistics.mean(statistics.mean(x[k].get(name, 0) for x in c) for c in cells)
                      for k in ("parts", "parts_share")]
        print("piece", label, name, f"{raw:.4f} {share:.4f}")


def _capture_summary(engine, rows, records, windows, coll):
    span = sum(w["span_s"] for w in windows) * 1000
    closed = sum(x["wall_ms"] for x in records)
    kept = sum(r["capture"]["wall_ms"] for r in rows) * 8
    for k in ("wall_ms", "kernel_ms", "busy_ms", "idle_ms", "overlap_ms"):
        total = sum(x[k] for x in records)
        used = sum(x[k] for r in rows for x in r["capture"]["records"])
        print("closure", engine, k, "%.4f %.4f %.4f" % (total, used, total-used))
    print("span", engine, len(windows), "%.4f %.4f %.4f %.4f %.4f" % (span, closed, kept, span-closed, closed-kept))
    for kind in sorted({r["kind"] for r in rows}):
        sample = [r for r in rows if r["kind"] == kind]
        for wi in ["all"] + sorted({r["capture"]["window"] for r in sample}):
            sub = [r for r in sample if wi == "all" or r["capture"]["window"] == wi]
            ps = [r["capture"] for r in sub]
            print("trace", engine + kind, wi, _capture_mass(sub), ps[0]["iteration"], ps[-1]["iteration"],
                  "%.4f %.4f %.4f %.4f %.4f %.4f" % (
                      sum(p["wall_ms"] for p in ps), sum(r["alt"] for r in sub),
                      max(p["max_edge_ms"] for p in ps), max(p["wall_spread_ms"] for p in ps),
                      statistics.mean(abs(r["ms"] - r["capture"]["wall_ms"]) for r in sub),
                      statistics.mean(abs(r["alt"] - r["capture"]["wall_ms"]) for r in sub)),
                  sum(r["chunks"] for r in sub), sum(r["verify"] for r in sub),
                  sum(sum(p.get("rejection_rows", {}).values()) for p in ps),
                  sum(sum(p.get("query_slots", {}).values()) for p in ps))
        print("range", engine + kind, *[(min(r[k] for r in sample), max(r[k] for r in sample))
                                        for k in ("G", "gm", "P", "pm", "chunks")])
        _capture_parts(engine + kind, [sample], coll, True)


def _capture_hour_support(kind, samples, bl):
    """Intersect each capture with the four-hour benchmark cells, preserving the benchmark's row weights."""
    mode, minimum = ("exact", 1) if kind == "D" else ("joint", 10)
    controls = [samples[k] for k in "abcd"]
    count, results = bl.joint_support(controls, 2, mode, minimum=minimum)
    print("hours", kind, mode, minimum, count)
    for k, r in zip("abcd", results):
        print("reference", kind, k, r["rounds"], r["rows"], r["prompt"], round(r["seconds"], 4),
              *[round(r[f], 4) for f in ("G", "gm", "P", "pm", "ms") if f in r])
    cells = _capture_cells(controls, lambda r: bl._joint_key(r, mode, 1))
    keys = {bl._joint_key(gs[0][0], mode, 1) for gs in zip(*cells) if min(map(len, gs)) >= minimum}
    if len(keys) != count:
        raise ValueError("reference cell count mismatch")
    for k in "TV":
        hits = [r for r in samples[k] if bl._joint_key(r, mode, 1) in keys]
        print("covered", kind, k, len({bl._joint_key(r, mode, 1) for r in hits}), _capture_mass(hits),
              round(sum(r["trace_ms"] for r in hits), 4))


def _capture_pairs(kind, mode, cells):
    """Print individual matching rows when support is sparse."""
    for i, groups in enumerate(zip(*cells)):
        for k, group in zip("TV", groups):
            for r in group:
                p = r["capture"]
                print("row", kind, mode, i, k, p["window"], p["iteration"], r["G"], r["gm"], r["P"], r["pm"],
                      r["chunks"], r["live"], round(r["isl"], 1) if r["isl"] is not None else "-",
                      "%.4f %.4f %.4f %.4f %.4f %.4f" % (
                          r["ms"], p["wall_ms"], p["busy_ms"], p["views"]["mean"].get(PEER_WAIT, 0),
                          p["wall_spread_ms"], p["views"]["mean"]["(idle)"]),
                      ",".join(map(str, r["g"])), ",".join(map(str, r["p"])))


def _capture_compare(kind, samples, bl, collectives):
    _capture_hour_support(kind, samples, bl)
    fields = "G gm P pm chunks live ms".split()
    for name, keys in (("pair", "TV"), ("all", "TVabcd"), ("T", "Tabt"), ("V", "Vcdv")):
        selected = [samples[k] for k in keys]
        for mode in ("vector", "exact", "totals", "ranks", "joint", "demand", "coarse", "wide"):
            def key(r):
                if mode == "totals":
                    return r["G"], r["P"]
                if mode == "coarse":
                    return r["G"] // 64, r["P"] // 16384
                if mode == "wide":
                    return r["G"] // 128, r["gm"] // 32, r["P"] // 32768, r["pm"] // 8192
                return bl._joint_key(r, mode, 1)

            cells = _capture_cells(selected, key)
            print("support", kind, name, mode, len(cells[0]),
                  *[_capture_mass([r for g in groups for r in g]) for groups in cells])
            if not cells[0]:
                continue
            if name == "pair" and mode in ("exact", "wide") and sum(len(g) for t in cells for g in t) <= 50:
                _capture_pairs(kind, mode, cells)
            for k, groups in zip(keys, cells):
                print("mean", kind, name, mode, k, _capture_means(groups, fields + (["trace_ms"] if k in "TV" else [])))
                if k in "TV" and (name == "pair" and mode in ("exact", "joint", "coarse", "wide") or
                                  name == "all" and mode in ("joint", "ranks")):
                    _capture_parts(name + kind + mode + k, groups, collectives[k])
    if not samples["T"] or not samples["V"]:
        return
    for peak in (False, True):
        scales = dict(G=64, P=16384)
        if peak:
            scales.update(gm=16, pm=4096)
        def distance(pair):
            a, b = pair
            return sum(abs(a[k] - b[k]) / w for k, w in scales.items())
        pair = min(((a, b) for a in samples["T"] for b in samples["V"]), key=distance)
        for engine, r in zip("TV", pair):
            print("closest", kind, peak, distance(pair), engine, r["capture"]["iteration"], r["g"], r["p"],
                  _capture_means([[r]], fields + ["trace_ms"]))
            _capture_parts(kind + str(peak) + engine, [[r]], collectives[engine])


CAPTURE_VERIFY_ROWS = 6


def capture_work(captures, controls, slack_ms, verify_rows):
    """Compare DEP8 step records to their own point and two untraced controls per engine."""
    from pathlib import Path
    if verify_rows != CAPTURE_VERIFY_ROWS:
        raise ValueError(f"DEP8 capture comparison requires {CAPTURE_VERIFY_ROWS} verification rows")
    bl = _batch_log()
    samples, collectives = {}, {}
    for eng, (point, trace, steps, parts), keys in zip("TV", captures, ("ab", "cd")):
        collectives[eng] = re.compile(read_parts(parts)["collective_kernel"])
        for key, path in zip(eng + keys, (point, *controls["TV".index(eng)])):
            marks, rows, _, audit = bl.joint_point(Path(path), eng, 8, verify_rows, 0.02)
            bl._work_demand(rows, bl.aiperf_request_records(Path(path) / "aiperf/profile_export.jsonl"))
            print("point", key, *marks, *audit)
            start, stop, end = (int(x) / 1e9 for x in marks)
            send = [r for r in rows if r["t"] < stop]
            for phase, group in (("send", send), ("drain", rows[len(send):])):
                print("period", key, phase, _capture_mass(group),
                      "%.3f" % ((stop-start if phase == "send" else end-stop)*1000 - sum(r["ms"] or 0 for r in group)))
                for kind in sorted({r["kind"] for r in group}):
                    sub = [r for r in group if r["kind"] == kind]
                    print("mass", key, phase, kind, _capture_mass(sub),
                          _capture_mass([r for r in sub if r["active"] < 8 or r["ms"] is None or r.get("short")]))
            eligible = [r for r in send if r["active"] == 8 and r["ms"] is not None and not r.get("short")]
            if key != eng:
                samples[key] = eligible
                continue
            with open(steps) as f:
                records = json.load(f)["records"]
            with open(trace) as f:
                windows = json.load(f)["windows"]
            if (sum(a["steps"] for w in windows for a in w["by_type"].values()) != len(records)
                    or any(not start <= w["steps_start_utc_epoch"] < w["steps_end_utc_epoch"] <= stop for w in windows)):
                raise ValueError("need all closed records within sending")
            matched = _capture_join(eng, Path(point), records, rows, slack_ms)
            if any(r["t"] >= stop or r["active"] != 8 or r.get("short") for r in matched):
                raise ValueError("ineligible captured round")
            for r in matched:
                r["trace_ms"] = r["capture"]["wall_ms"]
            _capture_summary(eng, matched, records, windows, collectives[eng])
            samples[eng] = matched
            spans = [(w["steps_start_utc_epoch"] - 1, w["steps_end_utc_epoch"] + 1) for w in windows]
            samples[eng.lower()] = [r for r in eligible if "capture" not in r and
                                    not any(a <= r["t"] <= b for a, b in spans)]
    for kind in ("D", "M"):
        data = {k: [r for r in rs if r["kind"] == kind] for k, rs in samples.items()}
        print("eligible", kind, *[k + "=" + _capture_mass(v) for k, v in data.items()])
        _capture_compare(kind, data, bl, collectives)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step_kernels", nargs="*",
                    help="one step_kernels.csv; with --mean-parts OUT, several --parts-json files to average")
    ap.add_argument("--mean-parts", metavar="OUT",
                    help="average the positional --parts-json files (one step each, e.g. every decode step of one "
                    "batch) part by part into OUT, a --parts-json of the mean step with n_steps, the sources and "
                    "each part's min/max; prints the table")
    ap.add_argument("--trim-wall", type=float, metavar="F",
                    help="--mean-parts: drop steps whose wall is above F x the median wall (listed in the output)")
    ap.add_argument("--region-part", action="append", default=[], metavar="REGION=PART",
                    help="with --parts (classifier symbol or hybrid): the kernels of step region REGION are one "
                    "part PART, ahead of the file's rules and outside its position classification (e.g. "
                    "parts-ts-dp2tp2.json with 'decode=decode rows (graph step)': a Mix round's extend forward "
                    "by part beside its decode rows); repeatable")
    ap.add_argument("--trace", nargs="+", help="rocprofv3 kernel-trace CSVs of a busy server (windows; see the doc)")
    ap.add_argument("--anchor", help="--trace: regex of a step's first kernel (default: the parts file's 'anchor')")
    ap.add_argument("--window-gap", type=float, default=1.0, help="--trace: s without a kernel that separate windows")
    ap.add_argument("--min-steps", type=int, default=3, help="--trace: windows with fewer steps are skipped")
    ap.add_argument("--clock-offset", type=float, help="--trace: CLOCK_REALTIME minus the trace clock (s)")
    ap.add_argument("--aiperf", help="--trace: AIPerf profile_export.jsonl (output tokens per window)")
    ap.add_argument("--rounds-log", help="--trace: TokenSpeed server log (rounds per window, batch_log.py)")
    ap.add_argument("--vllm-log", help="--trace: vLLM server log (stats lines per window, engine_logs.py)")
    ap.add_argument("--copies", nargs="+", help="--trace: rocprofv3 --memory-copy-trace CSVs (<pid>_memory_copy_trace.csv): "
                    "per window and GPU agent the copies by direction (e.g. UMBP's KV offload to host DRAM)")
    ap.add_argument("--log-utc-offset", type=float, help="--trace: hours east of UTC of --vllm-log's naive stamps "
                    "(e.g. -5; default this process's time zone)")
    ap.add_argument("--aggregate-phase", help="--trace: also sum the windows whose AgentX tokens are all of this phase "
                    "(e.g. profiling) into one table (trace_aggregate)")
    ap.add_argument("--aggregate-windows", help="--trace: comma-separated window indices to sum instead")
    ap.add_argument("--aggregate-until-utc", metavar="TIME",
                    help="--trace with --aggregate-phase: only the phase's windows whose steps end by TIME (ISO 8601, "
                    "e.g. 2026-12-12T13:14:13.616Z, the timed profile's end that trace-verdicts.sh window derives); a "
                    "window past it (AIPerf's cancel grace) is left out and named on stderr, and the result is the "
                    "--aggregate-windows one of the windows kept (phase_windows_until)")
    ap.add_argument("--compare-traces", action="append", default=[], metavar="LABEL=TRACE_JSON",
                    help="instead of a trace: two or more --trace-json results (with --aggregate-phase) side by side per "
                    "part, the first the reference, ranked by the last one's excess over it (compare_traces)")
    ap.add_argument("--group", action="append", default=[], metavar="ROW=PART,PART,...",
                    help="--compare-traces: merge parts into one row on every side (e.g. a fused MoE launch and the "
                    "parts it holds)")
    ap.add_argument("--floor-decode", metavar="FLOOR_JSON:TOKENS",
                    help="--compare-traces: decode_floor.py --out-json of a decode step and the tokens it generates "
                    "per rank (batch x acceptance length): floor ms per 1k output tokens per part")
    ap.add_argument("--floor-prefill", metavar="FLOOR_JSON:TOKENS",
                    help="--compare-traces: decode_floor.py --extend-tokens --out-json and its new tokens per rank: "
                    "floor ms per 1k computed prefill tokens per part")
    ap.add_argument("--compare-json", help="--compare-traces: result JSON")
    ap.add_argument("--part-roles", metavar="PART",
                    help="--compare-traces: also list PART's kernels per side (dispatches per rank-step, us/dispatch) "
                    "and its decode / prefill shares per --role (part_roles)")
    ap.add_argument("--role", action="append", default=[], metavar="ROLE=KERNEL_REGEX",
                    help="--part-roles: a role and the kernels it holds, in order; the first match wins, else 'other'")
    ap.add_argument("--compare-windows", action="store_true",
                    help="--compare-traces: also the last side's excess share per part in each of its windows alone "
                    "(compare_windows; the last side a full --trace-json with --work-source client-log): the "
                    "window-to-window spread (SD, range) of every part and of the total")
    ap.add_argument("--compare-verdict", metavar="PREV",
                    help="--compare-traces with --compare-windows: judge each part of the last side against side PREV "
                    "(compare_verdict): holds when the change in its excess share is within max(the last side's window "
                    "spread, --verdict-min-pp) and its rank among the top three is unchanged, else changed; PREV the "
                    "reference (the first side): holds when the last side's excess share itself is within that "
                    "tolerance, no rank condition")
    ap.add_argument("--verdict-min-pp", type=float, default=2.0, help="--compare-verdict: least tolerance (pp)")
    ap.add_argument("--decompose-gap", metavar="ROW",
                    help="--compare-traces REF [REF ...] LAST with --acceptance for every side: LAST's decode ms per "
                    "1k output tokens of ROW (a part or a --group) minus each REF's, split exactly into kernel terms "
                    "by symbol (ms per decode-only rank-step) and normalization terms (rows a decode-only rank-step, "
                    "prefill-carrying steps' rows, acceptance, client-log closure) (decompose_gap)")
    ap.add_argument("--gap-rows-fit", metavar="LABEL_A,LABEL_B",
                    help="--decompose-gap: two sides of one engine at different rows a decode-only rank-step; the line "
                    "through their (rows, ms a step) puts each reference at the last side's rows: kernel at equal "
                    "rows, and the reference's own change with rows, as terms beside the normalization ones")
    ap.add_argument("--compare-kernels", metavar="PART[,PART]",
                    help="--compare-traces: also each side's kernels of these parts per step type and the decode decomposition dispatches x us / tokens per step (compare_kernels)")
    ap.add_argument("--verdict-spread", choices=("sd", "range", "se"), default="sd",
                    help="--compare-verdict: the window spread used (population SD, default; max - min; or se, the "
                    "standard error of the window mean: SD / sqrt(the windows --compare-windows kept))")
    ap.add_argument("--excess-both-windows", action="store_true",
                    help="--excess-units: also the reference's own window SE (its windows against the last side's whole "
                    "trace) and per part the combined SE sqrt(SE_last^2 + SE_reference^2) with z = excess / combined SE "
                    "(two traces of one engine: a drift test; needs two full --trace-json sides of two sides only)")
    ap.add_argument("--symbol-booking", action="store_true",
                    help="--compare-traces REF [REF ...] BUILD with --parts: BUILD's symbols that no earlier side has, "
                    "per step type and part with dispatches per rank-step and ms, and whether the parts file books each "
                    "by name (a rule naming the symbol, or a component the state machine gives by symbol) or by "
                    "position (new_symbols, symbol_booking)")
    ap.add_argument("--pool-windows", action="store_true",
                    help="--compare-traces ANCHOR REF [REF ...]: each reference's own window spread against the "
                    "anchor's whole trace, alone and every reference's windows pooled (pool_windows): per part the "
                    "window n, decode / prefill excess SE ms per 1k, fixed-mix SD and SE at --units-basis (default the "
                    "anchor's) and the E_P below which a part can be called met (--verdict-min-pp - the fixed-mix SE)")
    ap.add_argument("--excess-units", action="store_true",
                    help="--compare-traces with --compare-windows: also each part's excess in units that do not move "
                    "when other parts change (excess_units): decode / prefill excess ms per 1k with window SD and SE, "
                    "the fixed-mix share at --units-basis, and --verdict-min-pp as ms per 1k")
    ap.add_argument("--units-basis", metavar="OUT,PRE,WALL_MS",
                    help="--excess-units: the fixed basis (output tokens, computed prefill tokens, rank time ms), "
                    "e.g. a baseline trace's; default the last side's own")
    ap.add_argument("--tolerance-scale", metavar="F[,F]", default="1",
                    help="--excess-units: rank time per unit of work as fractions of the basis's (default 1)")
    ap.add_argument("--compare-steps", metavar="TYPE=SHARE,...",
                    help="--compare-traces: also per rank-step of each step type (compare_steps): every side's GPU ms "
                    "per part per decode-only and prefill-carrying step, each later side's excess over the first's cost "
                    "at its own work per step, and that excess as a share of its rank time weighted by these step-type "
                    "shares (e.g. decode-only=0.2937,prefill-carrying=0.7028 from e2e_decompose.py --step-kinds)")
    ap.add_argument("--steps-rows-fit", metavar="LABEL_A,LABEL_B",
                    help="--compare-steps: the reference engine's decode cost per part at a side's decode requests from "
                    "the line through these two sides' decode-only steps (STEPS_ROWS_FIT_RULE), not per request")
    ap.add_argument("--steps-prefill", choices=("log", "trace"), default="log",
                    help="--compare-steps: computed prefill tokens per step from the attribution (log, default) or the "
                    "trace's derived prefill_tokens shape where it has one (trace; STEPS_PREFILL_RULE)")
    ap.add_argument("--rebook", action="append", default=[], metavar="FROM:REGEX=TO",
                    help="--compare-traces: move every side's kernels of part FROM whose symbol REGEX searches to part "
                    "TO before comparing (repeatable; REBOOK_RULE); no parts file changes")
    ap.add_argument("--symbol-sum", action="append", default=[], metavar="NAME=REGEX",
                    help="--compare-traces: per side and step type the kernels REGEX searches by part, ms per rank-step "
                    "and share of the wall (repeatable; SYMBOL_SUM_RULE)")
    ap.add_argument("--symbol-sum-part", default=None, metavar="PART",
                    help="--step-bins: each --symbol-sum counts only the symbols a record books to PART (e.g. the "
                    "DSpark draft's own launches of a kernel the target layers also run)")
    ap.add_argument("--rank-work", action="store_true",
                    help="--compare-traces: each side's computed prefill tokens per DP rank per trace window and the "
                    "largest rank over the mean (RANK_WORK_RULE)")
    ap.add_argument("--step-floor", action="append", default=[], metavar="TYPE=FLOOR_JSON",
                    help="--compare-steps: decode_floor.py --out-json of the last side's step of TYPE (floor ms per "
                    "rank-step beside it; repeatable)")
    ap.add_argument("--work-source", choices=("trace", "client-log"), default="trace",
                    help="--trace aggregate: the work the per-1k figures divide by. trace (default): generated tokens = "
                    "the trace's verify rows x the log's acceptance when every window has them (else the AgentX output "
                    "tokens) and computed prefill tokens = the parts file's step_shape_derived prefill_tokens when the "
                    "trace gives them (else the server log's); client-log: the AgentX output tokens and the server log's "
                    "computed prefill tokens, for every engine alike (two engines' tables on one footing: a TokenSpeed "
                    "Mix round's decode rows are not in its trace shapes)")
    ap.add_argument("--compare-work", choices=WORK_MODES, default="client-log",
                    help="--compare-traces: the output tokens every side's decode share is divided by. client-log "
                    "(default): each side's saved attribution (its --work-source); rows: its traced decode request-steps "
                    "(decode-only and prefill-carrying steps; a TokenSpeed Mix round's from its logged Mix lines) x "
                    "--acceptance; decode-only-rows: the decode-only steps' mean request-steps x both step types' steps "
                    "x --acceptance (decode_request_steps). Prefill tokens stay the saved attribution's")
    ap.add_argument("--compare-prefill", choices=("log", "trace"), default="log",
                    help="--compare-traces: the computed prefill tokens every side's prefill share is divided by: log "
                    "(default, the saved attribution's) or trace (the trace's step_shape_derived prefill_tokens where the "
                    "parts file gives them, e.g. vLLM's; else the log's)")
    ap.add_argument("--acceptance", action="append", default=[], metavar="LABEL=AL",
                    help="--compare-work rows / decode-only-rows: a side's tokens per verify row (e.g. its traced run's "
                    "agentic-c1024.acceptance.json acceptance_length); one per side")
    ap.add_argument("--work-table", action="store_true",
                    help="--compare-traces: also every side's output work per window (work_table): AgentX tokens, traced "
                    "request-steps, x acceptance, the server log's generated tokens and the AgentX tokens per request-step")
    ap.add_argument("--work-table-part", action="append", default=[], metavar="PART",
                    help="--work-table: also this part's (or --group row's) decode ms per 1k output tokens per window, "
                    "with the AgentX tokens and with request-steps x acceptance (repeatable)")
    ap.add_argument("--work-log", action="append", default=[], metavar="LABEL=TS_SERVER_LOG",
                    help="--work-table: a TokenSpeed side's server log (its Decode lines' committed tokens per window)")
    ap.add_argument("--work-prefill", action="store_true",
                    help="--work-table: also every side's computed prefill tokens per window, the server log's and the "
                    "trace's, their paired difference and window rates (prefill_work)")
    ap.add_argument("--work-metrics", action="append", default=[], metavar="LABEL=SERVER_METRICS_EXPORT",
                    help="--work-table: a vLLM side's AIPerf server_metrics_export.json: its Prometheus iteration records "
                    "(vllm:iteration_tokens_total) and prompt / cached / generation counters per window and over the "
                    "profiling phase beside the prefill counts (implies --work-prefill)")
    ap.add_argument("--work-metrics-endpoint", default=None, metavar="URL",
                    help="--work-metrics: the endpoint whose engine series are read (default the export's configured "
                    "server-metrics URL)")
    ap.add_argument("--collective-skew", action="store_true",
                    help="--trace: instead of the parts tables, the arrival skew of the collectives across the ranks' "
                    "traces (collective_skew): per step type, collective and layer group the arrival skew, each rank's "
                    "wait for the last arriver and the last arriver's pre-segment by part, idle and overlap; with "
                    "--rounds-log the late rank against its logged work (--aggregate-windows picks windows)")
    ap.add_argument("--skew-collective", action="append", default=[], metavar="NAME=REGEX",
                    help="--collective-skew: replace the defaults (repeatable). Default: Petit's MegaMoEStage1 and "
                    "MegaMoECombine, plus target and draft fused exchanges on DP8EP8 traces with those kernels")
    ap.add_argument("--skew-tol-us", type=float, default=50.0,
                    help="--collective-skew: widens each launch for pairing across ranks (GPU clock error), us")
    ap.add_argument("--log-lag", type=int, default=0,
                    help="--collective-skew --rounds-log: the step's batch line is this many lines before the last line "
                    "its rank wrote before the step's GPU start (0: that line; the output's log join check counts the "
                    "decode-only steps whose line's #running-req equals the trace's batch)")
    ap.add_argument("--chunk", type=int, help="--collective-skew --rounds-log: the server's chunked-prefill size; a "
                    "Prefill/Mix line with fewer #new-token ends its request's prefill (the log prefill position)")
    ap.add_argument("--agent-ranks", help="--collective-skew --rounds-log, and --trace's work when DP ranks lack "
                    "kernel traces (TRACED_RANKS_RULE): AGENT=DP_RANK,... (default: agents in sorted "
                    "order are DP ranks 0, 1, ...)")
    ap.add_argument("--skew-json", help="--collective-skew: result JSON")
    ap.add_argument("--pad-ladder", help="--collective-skew: the decode graphs' capture sizes, comma-separated (the server "
                    "log's 'Capturing batches' list): each decode-only step's DP maximum of the traced decode requests "
                    "rounded up to the next size is the batch a padded replay feeds every rank's MoE; adds the filler "
                    "requests and the arrival wait against them (dp_padding)")
    ap.add_argument("--skew-rows", action="store_true",
                    help="--collective-skew: also the decode rows across the ranks per decode-only step against the "
                         "first collective's arrival wait and cause C (rows_spread: the most-rows rank's extra rows, "
                         "C's cost per row and per 1k context tokens, by bins, persistence of the late and most-loaded "
                         "rank, per rank)")
    ap.add_argument("--skew-late-split", action="store_true",
                    help="--collective-skew: also late_split (LATE_SPLIT_RULE): the last arriver's pre-segment against "
                         "the ranks' mean, the median-arrival rank and the earliest rank by part, idle, overlap and "
                         "kernel, per layer group and per launch of the step, and per kernel the cross-rank slope of its "
                         "pre-segment time on the ranks' rows and contexts (default-type steps, first collective)")
    ap.add_argument("--skew-late-rank-work", action="store_true",
                    help="--skew-late-split: also each rank's time per part at equal work (LATE_RANK_WORK_RULE): per "
                         "part total its mean time, rows, context, time per row and per 1k context, and its excess "
                         "over the step's mean against what the other ranks' fit predicts at its rows and context "
                         "(leave one rank out): slower at equal work, or longer because it carries more")
    ap.add_argument("--skew-late-rank-groups", action="append", default=[], metavar="NAME=AGENT,...",
                    help="--skew-late-rank-work: also each group's mean time, rows and residual per part and the last "
                         "group's residual minus the first's (LATE_RANK_GROUPS_RULE; repeatable, in order; an AGENT is "
                         "a name of the result, or N for 'Agent N')")
    ap.add_argument("--skew-static", action="store_true",
                    help="--collective-skew: also static_dynamic (STATIC_DYNAMIC_RULE): per launch each rank's start "
                         "and end lateness split into the static part (its mean lateness at that launch: what a static "
                         "placement can remove) and the dynamic part, the start and end spread, the last arriver's "
                         "duration; per rank, per layer group and summed as ms per rank-step")
    ap.add_argument("--skew-arrival-ranks", action="store_true",
                    help="--skew-static: also arrival_by_rank per (step type, collective) (ARRIVAL_RANKS_RULE): each "
                         "rank's share of instances it arrives last, its lateness distribution against the ranks' mean "
                         "and behind the first arriver, and its own wait for the last arriver, ms per rank-step")
    ap.add_argument("--skew-static-loads", metavar="JSON",
                    help="--skew-static: per-layer rank loads (tokenspeed expert-placement --json with rank_loads_after, "
                         "or {layer: [loads]}): per launch the busiest rank load over the mean, and fits of the end "
                         "lateness on the rank loads")
    ap.add_argument("--skew-static-predict", action="append", default=[], metavar="LABEL=JSON",
                    help="--skew-static-loads: also predict the end lateness's static wait under another placement's "
                         "rank loads (an expert-placement --json of the same layers; STATIC_PREDICT_RULE; repeatable)")
    ap.add_argument("--skew-static-draft-loads", metavar="JSON",
                    help="--skew-static-predict: the DSpark draft's rank loads under the measured draft placement: the "
                         "before side (the placement its records were counted under) of an expert-placement --json of "
                         "the draft's *.draft-expert-load.pt records; with --skew-static-predict-draft")
    ap.add_argument("--skew-static-predict-draft", action="append", default=[], metavar="LABEL=JSON",
                    help="--skew-static-predict LABEL=...: also predict the draft's launches under this draft placement "
                         "(an expert-placement --json of the draft's records, its after side; STATIC_PREDICT_RULE)")
    ap.add_argument("--skew-static-launch-layers", action="store_true",
                    help="--skew-static-loads: a launch's layer is its index in the step (vLLM's parts file books no "
                         "layer; its step runs one fused launch a MoE layer, in order)")
    ap.add_argument("--skew-static-load-kind", default="decode",
                    help="--skew-static-loads: the expert-placement step kind whose rows to read (decode, prefill, or "
                         "total for the rows of every step)")
    ap.add_argument("--skew-shares", metavar="TYPE=SHARE,...",
                    help="--collective-skew (or --skew-in): also split Petit's peer wait into causes A-D "
                    "(skew_cause_split: expert-load imbalance, the prefill indexer's position, uneven decode rows, host "
                    "gaps) in ms per rank-step and as hour share weighted by these step-type shares")
    ap.add_argument("--pad-attribution", action="store_true",
                    help="with --skew-in: the saved result's dp_padding tables and the filler-attributable ms a "
                         "rank-step (dp_padding_attribution)")
    ap.add_argument("--skew-in", metavar="SKEW_JSON",
                    help="instead of a trace: a --skew-json result to split with --skew-shares, or (one with "
                         "static_dynamic) to predict with --skew-static-predict")
    ap.add_argument("--skew-static-hot-scale", type=float, default=1.0, metavar="F",
                    help="--skew-static-predict: the hottest-expert term of the fit times F under the predicted "
                         "placement (e.g. 0.5: a stage two that streams a hot expert's weights half as often)")
    ap.add_argument("--skew-static-predict-json", metavar="FILE",
                    help="--skew-in --skew-static-predict: the predictions as JSON")
    ap.add_argument("--part-overlap", metavar="PART=KERNEL_REGEX",
                    help="--trace: instead of the parts tables, how much of PART's kernel time runs concurrently with "
                    "kernels matching KERNEL_REGEX on the same GPU, per step type, with both kernels' streams "
                    "(part_overlap; e.g. 'shared expert=^MegaMoE'; --aggregate-windows picks windows)")
    ap.add_argument("--launch-overlap", action="append", metavar="SYMBOL_REGEX=OTHER_REGEX",
                    help="--trace: instead of the parts tables, the launches of the symbols matching SYMBOL_REGEX per "
                    "step type against the kernels on the GPU's other streams beside them, classed against OTHER_REGEX "
                    "(launch_overlap, LAUNCH_OVERLAP_RULE; repeatable; --aggregate-windows picks windows)")
    ap.add_argument("--launch-overlap-part", metavar="PART",
                    help="--launch-overlap: only the launches the parts file books to PART")
    ap.add_argument("--launch-overlap-split", metavar="REGEX",
                    help="--launch-overlap: split the launches by whether their step holds a kernel matching REGEX")
    ap.add_argument("--launch-overlap-split-wg", metavar="REGEX",
                    help="--launch-overlap: split the launches by the largest workgroup count among their step's "
                    "kernels matching REGEX (a GEMM whose grid follows the step's rows; not with --launch-overlap-split)")
    ap.add_argument("--launch-overlap-by-grid", action="store_true",
                    help="--launch-overlap: also split each symbol's launches by their own workgroup count")
    ap.add_argument("--launch-overlap-grid-bins", metavar="NAME=LO-HI[,NAME=LO-HI...]",
                    help="--launch-overlap: split each symbol's launches by named inclusive ranges of their own "
                    "workgroup count instead (LAUNCH_OVERLAP_GRID_BINS_RULE; not with --launch-overlap-by-grid)")
    ap.add_argument("--launch-overlap-json", metavar="FILE", help="--launch-overlap: the result as JSON")
    ap.add_argument("--launch-timeline", metavar="ANCHOR_REGEX",
                    help="--trace: instead of the parts tables, per launch matching ANCHOR_REGEX (e.g. Petit's "
                    "'^MegaMoEStage1') the kernels of --launch-timeline-part placed on the launch's clock by position, "
                    "their alone time before, during and after it, the tail past it and the resume gap, by the rank's "
                    "arrival at the launch and per rank (launch_timeline, LAUNCH_TIMELINE_RULE; --aggregate-windows "
                    "picks windows)")
    ap.add_argument("--launch-timeline-part", metavar="PART", default="shared expert",
                    help="--launch-timeline: the part placed on the anchor's clock (default 'shared expert')")
    ap.add_argument("--launch-timeline-mark", action="append", default=[], metavar="REGEX",
                    help="--launch-timeline: kernels also placed on the anchor's clock (e.g. '^MegaMoECombine$'); "
                    "repeatable")
    ap.add_argument("--launch-timeline-reach-us", type=float, default=100.0,
                    help="--launch-timeline: a kernel joins the latest anchor launch starting at most this long after "
                    "it (us, default 100)")
    ap.add_argument("--launch-timeline-part-window", type=float, default=0.0, metavar="US",
                    help="--launch-timeline: a part kernel issued at most US before a step's first anchor launch, in "
                    "the previous step or unreached by the step's anchors, joins that launch's group (e.g. the shared "
                    "expert forked before MegaMoEStage12 when that is the step anchor; "
                    "LAUNCH_TIMELINE_PART_WINDOW_RULE; default 0: none)")
    ap.add_argument("--launch-timeline-straddle", metavar="REGEX",
                    help="--launch-timeline: also the anchor's work against how far the part kernels matching REGEX "
                    "issued before it run into it, per rows bin, with least-squares slopes (straddle, "
                    "LAUNCH_TIMELINE_STRADDLE_RULE; e.g. the shared expert's gate/up GEMM into MegaMoEStage12)")
    ap.add_argument("--launch-timeline-rows-mark", metavar="REGEX",
                    help="--launch-timeline-straddle: a --launch-timeline-mark kernel of one workgroup a row whose "
                    "workgroup count is the call's rows (e.g. '^_zero_padded_moe_rows_kernel$')")
    ap.add_argument("--launch-timeline-rows-edges", default="",
                    help="--launch-timeline-straddle: rows bin edges, comma-separated (e.g. 512: Petit's producer "
                    "geometry changes there)")
    ap.add_argument("--launch-timeline-straddle-bins", default="0,2,5,10,15,20,30",
                    help="--launch-timeline-straddle: straddle bin edges (us, comma list, default 0,2,5,10,15,20,30)")
    ap.add_argument("--launch-timeline-tol-us", type=float, default=50.0,
                    help="--launch-timeline: the cross-rank pairing tolerance (us, default 50)")
    ap.add_argument("--launch-timeline-bins", default="5,20,50",
                    help="--launch-timeline: the early arrivers' wait bins (us, comma list, default 5,20,50)")
    ap.add_argument("--launch-timeline-json", metavar="FILE", help="--launch-timeline: the result as JSON")
    ap.add_argument("--launch-timeline-mark-classes", action="store_true",
                    help="--launch-timeline: also the marks' positions per arrival class and per rank (marks_by_class, "
                    "marks_by_rank; e.g. a top-k's end to the launch on the last arriver against the early ranks)")
    ap.add_argument("--launch-timeline-lanes", action="store_true",
                    help="--launch-timeline: also the resume kernel's lane and graph segment against the gate's (the "
                    "anchor's or its marks' last end) and the part's last kernel, with the resume gap per class "
                    "(resume_lanes, LAUNCH_TIMELINE_LANES_RULE: a stream join's cross-queue wait against an in-queue "
                    "resume)")
    ap.add_argument("--launch-timeline-compare", nargs=2, metavar=("NEW_JSON", "OLD_JSON"),
                    help="instead of a trace, two --launch-timeline-json results side by side: the part's alone time "
                    "by position and its change, each side's section from the anchor's start to the resume, and with "
                    "--launch-timeline-hide-us OLD's end-wait prediction (launch_timeline_compare, "
                    "LAUNCH_TIMELINE_COMPARE_RULE)")
    ap.add_argument("--launch-timeline-type", default="decode-only",
                    help="--launch-timeline-compare: the step type (default decode-only)")
    ap.add_argument("--launch-timeline-hide-us", type=float,
                    help="--launch-timeline-compare: the tail (us) to place in OLD's end wait (a prediction)")
    ap.add_argument("--launch-timeline-hide-reduce-us", default="0,10,20",
                    help="--launch-timeline-compare: reduce times (us, comma list) added to the end wait")
    ap.add_argument("--host-gaps", nargs="+", metavar="CSV",
                    help="--trace: instead of the parts tables, the GPU-idle gaps of every step and what each rank's host "
                    "did meanwhile, from these rocprofv3 --hip-runtime-trace / --marker-trace CSVs of the same processes "
                    "(<pid>_hip_api_trace.csv, <pid>_marker_api_trace.csv; host_gaps: host-late or device-side, by HIP "
                    "function, ROCTx range, position and next kernel; the forward thread's HIP calls per step); "
                    "--aggregate-windows picks windows")
    ap.add_argument("--host-gap-min-us", type=float, default=10.0, help="--host-gaps: shortest gap counted (us)")
    ap.add_argument("--prefill-index-calls", action="store_true",
                    help="with --trace: the prefill indexer calls (PINDEX_CALL_RULE) per compress ratio, their rows, "
                         "mean position and key-rows, traced qtile and select ms, and per-key models of them")
    ap.add_argument("--index-windows", metavar="TRACE_JSON",
                    help="--prefill-index-calls: only kernels inside this --trace-json result's windows (per agent, "
                         "steps_start_ns..steps_end_ns; --aggregate-windows picks windows)")
    ap.add_argument("--ps-per-keyrow", action="append", default=[], metavar="RATIO=PS",
                    help="--prefill-index-calls: the qtile model's ps per key-row at ratio RATIO (repeatable)")
    ap.add_argument("--index-model", action="append", default=[], metavar="NAME=RATIO:PS:US_ROW",
                    help="--prefill-index-calls: a per-key model, PS ps a key-row + US_ROW us a row (repeatable)")
    ap.add_argument("--index-fit-model", action="append", default=[], metavar="NAME=RATIO:C:A_US:B_US_PER_1K",
                    help="--prefill-index-calls: the model of a bench fit T = A + B S / 1000 of a C-row call "
                         "(PINDEX_FIT_MODEL_RULE; repeatable)")
    ap.add_argument("--index-layers", action="append", default=[], metavar="RATIO=N",
                    help="--prefill-index-calls: ratio-RATIO calls a computed token (default 2=3: the three ratio-2 "
                         "full-scan layers); every ms also per 1k computed tokens")
    ap.add_argument("--prefill-index-json", metavar="FILE", help="--prefill-index-calls: result JSON")
    ap.add_argument("--prefill-index-layers", action="store_true",
                    help="with --trace: every indexer launch of the prefill-carrying steps by layer slot, launches, "
                         "ms a step, us a launch, and fits of the step's indexer ms on key-rows and prompt rows "
                         "(PILAYER_RULE); --index-windows and --aggregate-windows pick windows, --prefill-index-json "
                         "the result")
    ap.add_argument("--index-engine", choices=("ts", "vllm"), default="ts",
                    help="--prefill-index-layers: the engine whose kernels the traces hold")
    ap.add_argument("--index-keyrow-bin", type=float, default=0.25e9,
                    help="--prefill-index-layers: key-rows a bin of the step bins (default 0.25e9; 0: none)")
    ap.add_argument("--index-layer-anchor", metavar="REGEX",
                    help="--prefill-index-layers: the one launch a layer that closes a layer group (default "
                         "PILAYER_ANCHOR, the MoE's first stage)")
    ap.add_argument("--host-gaps-json", help="--host-gaps: result JSON")
    ap.add_argument("--step-records", metavar="FILE", help="--trace: also write one record per rank-step of "
                    "--step-records-types with its own parts (STEP_RECORDS_RULE)")
    ap.add_argument("--step-records-pids", action="store_true",
                    help="--step-records: include the launching process ID for --bins-vllm-log")
    ap.add_argument("--step-records-types", default="prefill-carrying,prefill-only", metavar="TYPE,...",
                    help="--step-records: the joint step types recorded")
    ap.add_argument("--step-bins", action="append", default=[], metavar="LABEL=RECORDS_JSON",
                    help="instead of a trace: two or more --step-records files (the first A) as data-parallel passes "
                         "binned by summed and largest-rank prompt tokens, A - B per part, fits and the served "
                         "distribution's excess (STEP_BINS_RULE)")
    ap.add_argument("--bins-decode-rows", action="store_true",
                    help="bin --step-records-types decode-only by decode_requests instead of prompt tokens, "
                         "dropping passes with missing rank shapes. Give --bins-sum-edges and --bins-max-edges in rows")
    ap.add_argument("--bins-log", action="append", default=[], metavar="LABEL=SERVER_LOG",
                    help="--step-bins: the side's prompt tokens from this TokenSpeed server log's rounds")
    ap.add_argument("--bins-vllm-log", action="append", default=[], metavar="LABEL=SERVER_LOG",
                    help="--step-bins: DEP8 server.stdout.log indexed timers for generation rows and prompt tokens. "
                         "Needs --step-records-pids and --clock-offset at capture reduction. No grid fallback")
    ap.add_argument("--bins-windows", action="append", default=[], metavar="LABEL=I,J,...",
                    help="--step-bins: only these windows of the side")
    ap.add_argument("--bins-tol-us", type=float, default=5000.0, help="--step-bins: a pass's ranks start within this")
    ap.add_argument("--bins-ranks", type=int, help="--step-bins: ranks a pass needs (default: the side's agents)")
    ap.add_argument("--bins-verify-rows", type=int, help="draft proposals plus one target position "
                    f"(--step-bins --bins-log: default 6, --capture-work: must specify {CAPTURE_VERIFY_ROWS})")
    ap.add_argument("--bins-slack-ms", type=float, default=50.0,
                    help="--bins-log: the round's line at most this after the pass's start. --bins-vllm-log: "
                         "maximum absolute difference at either end of each rank interval")
    ap.add_argument("--bins-max-lag-ms", type=float, default=600.0,
                    help="--bins-log: the round's line at most this before the pass's start")
    ap.add_argument("--bins-merge-prep-ms", type=float, default=0.0, metavar="MS",
                    help="--step-bins: merge a rank-step shorter than MS without prompt tokens into the rank's next one")
    ap.add_argument("--bins-basis", choices=("kernel", "share"), default="kernel",
                    help="--step-bins: the parts as kernel time (with the concurrent overlap row) or by busy share "
                         "(BUSY_SHARE_RULE)")
    ap.add_argument("--bins-min-tokens", type=float, default=1.0, help="--step-bins: least summed prompt tokens a pass")
    ap.add_argument("--bins-fit-from", type=float, default=0.0, help="--step-bins: fit passes with T at least this")
    ap.add_argument("--bins-weights", metavar="LO-HI=SHARE,...", help="--step-bins: the served distribution over the "
                    "summed-token bins (e.g. a carried view's row shares)")
    ap.add_argument("--bins-at", metavar="LO-HI=T,...", help="--bins-weights: tokens at which the fits are evaluated")
    ap.add_argument("--bins-sum-edges", metavar="E,...", help="--step-bins: summed-token bin edges")
    ap.add_argument("--bins-max-edges", metavar="E,...", help="--step-bins: largest-rank bin edges")
    ap.add_argument("--bins-json", metavar="FILE", help="--step-bins: the result and every pass as JSON")
    ap.add_argument("--copy-sites", nargs="+", metavar="CSV",
                    help="instead of everything else: rocprofv3 kernel-trace CSVs (.gz too); per GPU agent every "
                         "__amd_rocclr_copyBuffer launch (a device copy: hipMemcpyAsync / hipMemcpyWithStream) by the "
                         "kernel before it, the HIP call that issued it (--copy-api) and its bytes bound (COPY_BYTES_RULE)")
    ap.add_argument("--copy-api", nargs="+", metavar="CSV",
                    help="--copy-sites: the same processes' rocprofv3 --hip-runtime-trace CSVs (<pid>_hip_api_trace.csv)")
    ap.add_argument("--copy-anchor", metavar="REGEX",
                    help="--copy-sites: also the copies directly after a launch matching REGEX, per step and by the "
                         "anchor's position in its step (e.g. the prompt attention gluon_dsv41_dense_prefill)")
    ap.add_argument("--copy-skip", metavar="REGEX",
                    help="--copy-anchor: kernels that may sit between the anchor and its copies")
    ap.add_argument("--copy-step-gap-ms", type=float, default=50.0,
                    help="--copy-anchor: anchor launches further apart than this start a new step")
    ap.add_argument("--copy-bins", default="",
                    help="--copy-anchor: bin edges of the anchor's position in its step (0 the first), e.g. 0,20,40 "
                         "for 0-20, 20-40 and 40+ (half-open, as --bins-sum-edges)")
    ap.add_argument("--copy-json", metavar="FILE", help="--copy-sites: result JSON")
    ap.add_argument("--trace-json", help="--trace: result JSON")
    ap.add_argument("--trace-md", help="--trace: markdown tables (else printed)")
    ap.add_argument("--rank")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--tax-us", type=float, default=0.0,
                    help="per-kernel tracing cost (us) to subtract in an extra column (traced minus untraced step / kernels)")
    ap.add_argument("--list-layers", default="", help="comma-separated target layers whose kernels are listed")
    ap.add_argument("--list-outside", action="store_true", help="also list glue, head and draft kernels")
    ap.add_argument("--parts", help="parts.json: the decode gap table's parts by component and symbol")
    ap.add_argument("--wall-us", type=float, help="the step's wall time (analyze_trace.py steps.csv) for the idle gaps")
    ap.add_argument("--cus", type=int, default=256, help="compute units of the GPU (MI355X: 256)")
    ap.add_argument("--parts-csv", help="per part, symbol and launch shape CSV (with --parts)")
    ap.add_argument("--parts-json", help="part totals JSON (with --parts)")
    ap.add_argument("--prefill-geometry", help="analyze_trace.py --symbol-geometry CSV: symbols' prefill workgroups")
    ap.add_argument("--kernel-lds", action="append", default=[], metavar="PATH",
                    help="LDS bytes per workgroup (static + dynamic) by kernel symbol, a JSON object or a Triton cache "
                         "directory (repeatable; analyze_trace.py LDS_RULE): the parts table's and CSV's lds_bytes")
    ap.add_argument("--top", type=int, default=30, help="launch shapes listed in the --parts table")
    ap.add_argument("--capture-work", nargs=4, action="append", metavar=("POINT", "TRACE_JSON", "STEPS", "PARTS"),
                    help="DEP8: compare captures at joint work and audit lag, closure and untraced support. "
                         "Give TokenSpeed then vLLM, with all --step-records types, PID and clock. Uses --bins-slack-ms")
    ap.add_argument("--controls", nargs=2, action="append", metavar=("H1", "H2"),
                    help="--capture-work untraced points, once per engine in the same order")
    ap.add_argument("--paired-device", nargs=4, metavar=("DEVICE_DB", "EVENTS", "CAPTURE", "OUT"),
                    help="with --parts, join finalized RocPD files to request-work and retain complete sending triples")
    a = ap.parse_args()
    if a.paired_device:
        if not a.parts:
            ap.error("--paired-device requires --parts")
        if len(sys.argv) != (7 if any(arg.startswith("--parts=") for arg in sys.argv) else 8):
            ap.error("--paired-device is a standalone reduction")
        paired = _load_owner("tokenspeed/step-timing", "_paired_trace")
        return paired.run(sys.modules[__name__], a.paired_device, a.parts)
    if a.capture_work or a.controls:
        if len(a.capture_work or []) != 2 or len(a.controls or []) != 2:
            ap.error("need --capture-work and --controls twice each")
        if a.bins_verify_rows != CAPTURE_VERIFY_ROWS:
            ap.error(f"--capture-work requires --bins-verify-rows {CAPTURE_VERIFY_ROWS}")
        return capture_work(a.capture_work, a.controls, a.bins_slack_ms, a.bins_verify_rows)
    if a.step_records_pids and not (a.trace and a.step_records):
        ap.error("--step-records-pids needs --trace and --step-records")
    if a.bins_vllm_log and not a.step_bins:
        ap.error("--bins-vllm-log needs --step-bins")
    if a.copy_sites:
        try:
            edges = parse_edges(a.copy_bins, ())
            if edges and edges[0] != 0:
                raise ValueError("the first edge is 0, the step's first anchor launch")
        except ValueError as error:
            ap.error(f"--copy-bins: {error}")
        res = copy_sites(load_rocprof(a.copy_sites), load_host_api(a.copy_api) if a.copy_api else None,
                         a.copy_anchor, a.copy_skip, a.copy_step_gap_ms, edges, a.top)
        if a.copy_json:
            with open(a.copy_json, "w") as f:
                json.dump(res, f, indent=1)
        print("\n".join(["## device copies by site (copy_sites, COPY_BYTES_RULE)"] + copy_sites_markdown(res)))
        return
    if a.aggregate_until_utc:
        if not (a.trace and a.aggregate_phase) or a.aggregate_windows:
            ap.error("--aggregate-until-utc needs --trace and --aggregate-phase, and not --aggregate-windows")
        try:
            until_epoch = utc_epoch(a.aggregate_until_utc)
        except ValueError as error:
            ap.error(f"--aggregate-until-utc: {error}")
    if a.step_bins:
        if len(a.step_bins) < 2:
            ap.error("--step-bins needs two or more LABEL=RECORDS_JSON")
        groups = {g.split("=", 1)[0]: g.split("=", 1)[1].split(",") for g in a.group}
        logs = dict(x.split("=", 1) for x in a.bins_log)
        vlogs = dict(x.split("=", 1) for x in a.bins_vllm_log)
        labels = [x.split("=", 1)[0] for x in a.step_bins]
        if len(vlogs) != len(a.bins_vllm_log) or any(labels.count(k) != 1 or k in logs for k in vlogs):
            ap.error("--bins-vllm-log needs a unique --step-bins side without --bins-log")
        wins = {x.split("=", 1)[0]: window_set(x.split("=", 1)[1]) for x in a.bins_windows}
        kv = lambda text, conv: {k: conv(v) for k, v in (x.split("=", 1) for x in text.split(","))} if text else None
        sides = []
        verify_rows = 6 if a.bins_verify_rows is None else a.bins_verify_rows
        for x in a.step_bins:
            lab, path = x.split("=", 1)
            recs = json.load(open(path))
            rounds = _bins_log_rounds(logs[lab], verify_rows) if lab in logs else None
            rb = []
            for y in a.rebook:
                m = re.fullmatch(r"(.+?):(.+)=([^=]+)", y)
                if not m:
                    ap.error(f"--rebook {y}: FROM:REGEX=TO")
                rb.append((m.group(1), re.compile(m.group(2)), m.group(3)))
            sums = [(y.split("=", 1)[0], re.compile(y.split("=", 1)[1])) for y in a.symbol_sum]
            ps, info = step_passes(recs["records"], a.bins_tol_us, a.bins_ranks, rounds,
                                   parse_agent_ranks(a.agent_ranks) if lab in logs else None, a.bins_slack_ms,
                                   a.bins_max_lag_ms, groups, wins.get(lab), rb, sums, a.bins_merge_prep_ms,
                                   a.bins_min_tokens, a.bins_basis, a.symbol_sum_part, a.bins_decode_rows,
                                   vllm_log=vlogs.get(lab))
            sides.append((lab, ps, info))
        try:
            sum_edges, max_edges = parse_edges(a.bins_sum_edges, STEP_BINS_SUM_EDGES), parse_edges(a.bins_max_edges,
                                                                                                    STEP_BINS_MAX_EDGES)
        except ValueError as error:
            ap.error(f"--bins-sum-edges / --bins-max-edges: {error}")
        sb = step_bins(sides, sum_edges, max_edges,
                       a.bins_fit_from, kv(a.bins_weights, float), kv(a.bins_at, float))
        if a.bins_decode_rows:
            sb["rule"] += (". Decode-only: T counts generation requests on indexed sides, grid rows elsewhere."
                           if vlogs else ". Decode-only: T and all token fields count decode requests from the trace shape.")
            sb["decode_rows"] = True
        if a.bins_json:
            with open(a.bins_json, "w") as f:
                json.dump(dict(sb, passes={lab: ps for lab, ps, _ in sides}), f, indent=1)
        print("\n".join(step_bins_markdown(sb)))
        return
    if a.compare_traces:
        sides = [(x.split("=", 1)[0], json.load(open(x.split("=", 1)[1]))) for x in a.compare_traces]
        groups = {g.split("=", 1)[0]: g.split("=", 1)[1].split(",") for g in a.group}
        moves = {}
        if a.rebook:
            rules = []
            for x in a.rebook:
                m = re.fullmatch(r"(.+?):(.+)=([^=]+)", x)
                if not m:
                    ap.error(f"--rebook {x}: FROM:REGEX=TO")
                rules.append(m.groups())
            rebooked = []
            for lab, res in sides:
                res, moves[lab] = rebook_side(res, rules)
                rebooked.append((lab, res))
            sides = rebooked
        fd = floor_per_1k(*a.floor_decode.rsplit(":", 1)[:1], float(a.floor_decode.rsplit(":", 1)[1])) if a.floor_decode else None
        fp = floor_per_1k(*a.floor_prefill.rsplit(":", 1)[:1], float(a.floor_prefill.rsplit(":", 1)[1])) if a.floor_prefill else None
        accs = {x.split("=", 1)[0]: float(x.split("=", 1)[1]) for x in a.acceptance}
        work = None
        if a.compare_work != "client-log" or a.compare_prefill != "log":
            miss = [s_[0] for s_ in sides if s_[0] not in accs]
            if a.compare_work != "client-log" and miss:
                ap.error(f"--compare-work {a.compare_work} needs --acceptance for {', '.join(miss)}")
            work = {s_[0]: dict(mode=a.compare_work, acceptance=accs.get(s_[0]), prefill=a.compare_prefill) for s_ in sides}
        cmp = compare_traces(sides, groups, fd, fp, work=work)
        out = compare_markdown(cmp)
        if a.rebook:
            cmp["rebook"] = moves
            out += ["", "## kernels moved between parts before comparing (rebook)", ""] + rebook_markdown(moves)
        if a.symbol_sum:
            cmp["symbol_sums"] = symbol_sums(sides, [tuple(x.split("=", 1)) for x in a.symbol_sum])
            out += ["", "## kernels by symbol pattern, per part and step type (symbol_sums)", ""] \
                + symbol_sums_markdown(cmp["symbol_sums"])
        if a.rank_work:
            cmp["rank_work"] = {lab: rank_work(res) for lab, res in sides}
            out += ["", "## computed prefill tokens per DP rank per trace window (rank_work)", ""] \
                + rank_work_markdown(cmp["rank_work"])
        if a.role and not a.part_roles:
            ap.error("--role needs --part-roles")
        if a.part_roles:
            roles = [(x.split("=", 1)[0], x.split("=", 1)[1]) for x in a.role]
            cmp["part_roles"] = part_roles(sides, a.part_roles, roles)
            out += ["", f"## {a.part_roles} by kernel and role (part_roles)", ""] + part_roles_markdown(cmp["part_roles"])
        if (a.work_prefill or a.work_metrics) and not a.work_table:
            ap.error("--work-prefill / --work-metrics need --work-table")
        if a.work_metrics_endpoint and not a.work_metrics:
            ap.error("--work-metrics-endpoint needs --work-metrics")
        unknown = [x.split("=", 1)[0] for x in a.work_metrics
                   if "=" not in x or x.split("=", 1)[0] not in {lab for lab, _ in sides}]
        if unknown:
            ap.error(f"--work-metrics: {', '.join(unknown)} is not LABEL=EXPORT of a --compare-traces side")
        if a.work_table:
            logs = dict(x.split("=", 1) for x in a.work_log)
            cmp["work_table"] = {}
            for lab, res in sides:
                wt = cmp["work_table"][lab] = work_table(res, accs.get(lab), logs.get(lab), parts=a.work_table_part,
                                                         groups=groups)
                out += [""] + work_table_markdown(lab, wt)
            exports = dict(x.split("=", 1) for x in a.work_metrics)
            if a.work_prefill or exports:
                cmp["prefill_work"] = {}
                for lab, res in sides:
                    ex = None
                    if lab in exports:
                        with open(exports[lab]) as fh:
                            ex = json.load(fh)
                    pw = cmp["prefill_work"][lab] = prefill_work(res, ex, a.work_metrics_endpoint)
                    out += [""] + prefill_work_markdown(lab, pw)
        if a.compare_steps:
            shares = type_shares(a.compare_steps)
            floors = {x.split("=", 1)[0]: step_floor(x.split("=", 1)[1]) for x in a.step_floor}
            fit = tuple(a.steps_rows_fit.split(",")) if a.steps_rows_fit else None
            if fit is not None and len(fit) != 2:
                ap.error("--steps-rows-fit takes two side labels, LABEL_A,LABEL_B")
            cmp["steps"] = compare_steps(sides, shares, groups, floors, rows_fit=fit, prefill=a.steps_prefill)
            out += ["", "## per rank-step by step type (compare_steps)", ""] + compare_steps_markdown(cmp["steps"])
        if a.decompose_gap:
            fit = tuple(a.gap_rows_fit.split(",")) if a.gap_rows_fit else None
            if fit is not None and len(fit) != 2:
                ap.error("--gap-rows-fit takes two side labels, LABEL_A,LABEL_B")
            cmp["decompose_gap"] = decompose_gap(sides, a.decompose_gap, groups, accs, rows_fit=fit)
            out += ["", "## decode ms per 1k decomposed (decompose_gap)", ""] + decompose_gap_markdown(cmp["decompose_gap"])
        if a.compare_kernels:
            cmp["kernels"] = compare_kernels(sides, [x for x in a.compare_kernels.split(",") if x])
            out += ["", "## kernels of the named parts (compare_kernels)", ""] + compare_kernels_markdown(cmp["kernels"])
        if a.compare_verdict and not a.compare_windows:
            ap.error("--compare-verdict needs --compare-windows")
        if a.excess_both_windows and not a.excess_units:
            ap.error("--excess-both-windows needs --excess-units")
        if a.excess_units and not a.compare_windows:
            ap.error("--excess-units needs --compare-windows")
        basis = None
        if a.excess_units:
            basis = units_basis(ap, a.units_basis, cmp["sides"][-1])
        if a.compare_windows:
            cmp["windows_excess"] = compare_windows(sides, groups, basis, work=work)
            out += ["", "## the last side's excess share per window (compare_windows)", ""]
            out += compare_windows_markdown(cmp["windows_excess"])
        if a.compare_verdict:
            if a.compare_verdict not in [s_[0] for s_ in sides[:-1]]:
                ap.error(f"--compare-verdict {a.compare_verdict}: not the reference or a side between it and the last")
            cmp["verdict"] = compare_verdict(cmp, cmp["windows_excess"], a.compare_verdict, sides[-1][0],
                                             a.verdict_min_pp, a.verdict_spread)
            out += ["", "## holds or changed (compare_verdict)", ""] + compare_verdict_markdown(cmp["verdict"])
        if a.excess_units:
            cw_ref = (compare_windows([sides[-1], sides[0]], groups, basis, work=work) if a.excess_both_windows else None)
            cmp["excess_units"] = excess_units(cmp, cmp["windows_excess"], basis, a.verdict_min_pp,
                                               tuple(float(v) for v in a.tolerance_scale.split(",")), cw_ref=cw_ref)
            out += ["", "## excess in fixed units (excess_units)", ""] + excess_units_markdown(cmp["excess_units"])
        if a.symbol_booking:
            if len(sides) < 2 or not a.parts:
                ap.error("--symbol-booking needs --compare-traces REF [REF ...] BUILD and --parts")
            cmp["new_symbols"] = new_symbols(sides, read_parts(a.parts))
            out += ["", "## new symbols and how they are booked (new_symbols)", ""]
            out += new_symbols_markdown(cmp["new_symbols"])
        if a.pool_windows:
            if len(sides) < 2:
                ap.error("--pool-windows needs --compare-traces ANCHOR REF [REF ...]")
            pb = units_basis(ap, a.units_basis, cmp["sides"][0])
            try:
                cmp["pool_windows"] = pool_windows(sides, groups, pb, a.verdict_min_pp)
            except ValueError as e:
                ap.error(str(e))
            out += ["", "## the references' window spread, alone and pooled (pool_windows)", ""]
            out += pool_windows_markdown(cmp["pool_windows"])
        if a.compare_json:
            json.dump(cmp, open(a.compare_json, "w"), indent=1)
        print("\n".join(out))
        return
    if a.mean_parts:
        if not a.step_kernels:
            ap.error("--mean-parts needs one or more --parts-json files")
        print("\n".join(mean_parts(a.step_kernels, a.mean_parts, a.trim_wall)))
        return
    if len(a.step_kernels) > 1:
        ap.error("one step_kernels.csv (several files only with --mean-parts)")
    a.step_kernels = a.step_kernels[0] if a.step_kernels else None
    spec = read_parts(a.parts) if a.parts else {}
    if a.region_part:
        if not a.parts:
            ap.error("--region-part needs --parts")
        try:
            spec = region_parts_spec(spec, dict(x.split("=", 1) for x in a.region_part))
        except ValueError as e:
            ap.error(str(e))
    if a.skew_in and a.pad_attribution:
        res = json.load(open(a.skew_in))
        if not res.get("dp_padding"):
            ap.error("--pad-attribution: the --skew-in result has no dp_padding (--pad-ladder)")
        print("\n".join(dp_padding_markdown(res) + [""] + dp_padding_attribution_markdown(dp_padding_attribution(res))))
        return
    if a.skew_in and a.skew_static_predict:
        skew_doc = json.load(open(a.skew_in))
        sd = skew_doc.get("static_dynamic")
        if not sd:
            ap.error("--skew-static-predict: the --skew-in result has no static_dynamic (--skew-static)")
        preds = _static_predictions(ap, a, sd, skew_doc.get("agents"))
        if a.skew_static_predict_json:
            with open(a.skew_static_predict_json, "w") as f:
                json.dump(preds, f, indent=1)
        print("\n".join(static_predict_markdown(preds)))
        return
    if a.skew_in:
        if not a.skew_shares:
            ap.error("--skew-in needs --skew-shares")
        sp = skew_cause_split(json.load(open(a.skew_in)), type_shares(a.skew_shares))
        print("\n".join(skew_cause_markdown(sp)))
        return
    if a.prefill_index_layers:
        if not a.trace:
            ap.error("--prefill-index-layers needs --trace")
        windows = prefill_index_args(ap, a)[0]
        res = prefill_index_layers(a.trace, a.index_engine, windows, a.index_layer_anchor, a.index_keyrow_bin)
        if a.prefill_index_json:
            json.dump(res, open(a.prefill_index_json, "w"), indent=1)
        print("\n".join(prefill_index_layers_markdown(res)))
        return
    if a.prefill_index_calls:
        if not a.trace:
            ap.error("--prefill-index-calls needs --trace")
        windows, ps, models, layers = prefill_index_args(ap, a)
        res = prefill_index_calls(a.trace, windows, ps, models, layers)
        if a.prefill_index_json:
            json.dump(res, open(a.prefill_index_json, "w"), indent=1)
        print("\n".join(prefill_index_markdown(res)))
        return
    if a.trace and a.part_overlap:
        if not a.parts:
            ap.error("--part-overlap needs --parts")
        wins = window_set(a.aggregate_windows)
        pa, rx = a.part_overlap.split("=", 1)
        print("\n".join(part_overlap_markdown(part_overlap(a.trace, spec, pa, rx, a.anchor, a.window_gap, a.min_steps, wins))))
        return
    if a.trace and a.launch_overlap:
        if not a.parts:
            ap.error("--launch-overlap needs --parts")
        items = [tuple(x.split("=", 1)) for x in a.launch_overlap]
        if any(len(i) != 2 for i in items):
            ap.error("--launch-overlap takes SYMBOL_REGEX=OTHER_REGEX")
        if a.launch_overlap_split and a.launch_overlap_split_wg:
            ap.error("--launch-overlap-split and --launch-overlap-split-wg: one split at a time")
        if a.launch_overlap_grid_bins and a.launch_overlap_by_grid:
            ap.error("--launch-overlap-grid-bins and --launch-overlap-by-grid: one own-grid split at a time")
        try:
            gbins = parse_grid_bins(a.launch_overlap_grid_bins) if a.launch_overlap_grid_bins else None
        except ValueError as e:
            ap.error(str(e))
        res = launch_overlap(a.trace, spec, items, a.launch_overlap_part, a.launch_overlap_split, a.anchor,
                             a.window_gap, a.min_steps, window_set(a.aggregate_windows),
                             split_wg_rx=a.launch_overlap_split_wg, by_grid=a.launch_overlap_by_grid,
                             grid_bins=gbins)
        if a.launch_overlap_json:
            json.dump(res, open(a.launch_overlap_json, "w"), indent=1)
        print("\n".join(launch_overlap_markdown(res)))
        return
    if a.launch_timeline_compare:
        new, old = (json.load(open(x)) for x in a.launch_timeline_compare)
        res = launch_timeline_compare(new, old, a.launch_timeline_type, a.launch_timeline_hide_us,
                                      tuple(float(x) for x in a.launch_timeline_hide_reduce_us.split(",") if x))
        if a.launch_timeline_json:
            with open(a.launch_timeline_json, "w") as f:
                json.dump(res, f, indent=1)
        print("\n".join(launch_timeline_compare_markdown(res)))
        return
    if a.trace and a.launch_timeline:
        if not a.parts:
            ap.error("--launch-timeline needs --parts")
        if a.launch_timeline_part_window < 0:
            ap.error("--launch-timeline-part-window must be >= 0")
        if a.launch_timeline_rows_mark and not a.launch_timeline_straddle:
            ap.error("--launch-timeline-rows-mark needs --launch-timeline-straddle")
        if a.launch_timeline_rows_mark and a.launch_timeline_rows_mark not in a.launch_timeline_mark:
            ap.error("--launch-timeline-rows-mark must be one of the --launch-timeline-mark regexes")
        bins = tuple(float(x) for x in a.launch_timeline_bins.split(",") if x)
        res = launch_timeline(a.trace, spec, a.launch_timeline, a.launch_timeline_part, a.launch_timeline_mark,
                              a.anchor, a.window_gap, a.min_steps, window_set(a.aggregate_windows),
                              a.launch_timeline_reach_us, a.launch_timeline_tol_us, bins,
                              mark_classes=a.launch_timeline_mark_classes, lanes=a.launch_timeline_lanes,
                              part_window_us=a.launch_timeline_part_window,
                              straddle_rx=a.launch_timeline_straddle, rows_rx=a.launch_timeline_rows_mark,
                              rows_edges=tuple(int(x) for x in a.launch_timeline_rows_edges.split(",") if x),
                              straddle_bins=tuple(float(x) for x in a.launch_timeline_straddle_bins.split(",") if x))
        if a.launch_timeline_json:
            with open(a.launch_timeline_json, "w") as f:
                json.dump(res, f, indent=1)
        print("\n".join(launch_timeline_markdown(res)))
        return
    if a.trace and a.host_gaps:
        if not a.parts:
            ap.error("--host-gaps needs --parts")
        wins = window_set(a.aggregate_windows)
        hg = host_gaps(a.trace, spec, a.host_gaps, a.anchor, a.window_gap, a.min_steps, wins, a.host_gap_min_us, a.top)
        if a.host_gaps_json:
            with open(a.host_gaps_json, "w") as f:
                json.dump(hg, f, indent=1)
        print("\n".join(host_gaps_markdown(hg)))
        return
    if a.trace and a.collective_skew:
        if not a.parts:
            ap.error("--collective-skew needs --parts")
        if a.skew_arrival_ranks and not a.skew_static:
            ap.error("--skew-arrival-ranks extends --skew-static: give --skew-static too")
        if a.skew_late_rank_work and not a.skew_late_split:
            ap.error("--skew-late-rank-work extends --skew-late-split: give --skew-late-split too")
        if a.skew_late_rank_groups and not a.skew_late_rank_work:
            ap.error("--skew-late-rank-groups extends --skew-late-rank-work: give --skew-late-rank-work too")
        if any("=" not in g for g in a.skew_late_rank_groups):
            ap.error("--skew-late-rank-groups NAME=AGENT,...")
        wins = window_set(a.aggregate_windows)
        ar = parse_agent_ranks(a.agent_ranks)
        res = collective_skew(a.trace, spec, tuple(a.skew_collective) or None, a.anchor, a.window_gap,
                              a.min_steps, a.clock_offset, a.rounds_log, a.skew_tol_us, wins, a.log_lag, ar,
                              chunk=a.chunk,
                              pad_ladder=[int(x) for x in a.pad_ladder.split(",")] if a.pad_ladder else None,
                              rows_spread=a.skew_rows, static_split=a.skew_static,
                              loads=load_rank_loads(a.skew_static_loads, a.skew_static_load_kind)
                              if a.skew_static_loads else None, launch_layers=a.skew_static_launch_layers,
                              late_split=a.skew_late_split, arrival_ranks=a.skew_arrival_ranks,
                              late_rank_work=a.skew_late_rank_work)
        out = skew_markdown(res)
        if a.skew_rows:
            out += [""] + rows_spread_markdown(res["rows_spread"])
        if a.skew_static:
            out += [""] + static_dynamic_markdown(res["static_dynamic"])
            if a.skew_arrival_ranks:
                out += arrival_by_rank_markdown(res["static_dynamic"])
            if a.skew_static_predict:
                sd = res["static_dynamic"]
                sd["predictions"] = _static_predictions(ap, a, sd, res.get("agents"))
                out += [""] + static_predict_markdown(res["static_dynamic"]["predictions"])
        if a.pad_ladder:
            res["dp_padding_attribution"] = dp_padding_attribution(res)
            out += [""] + dp_padding_markdown(res) + [""] + dp_padding_attribution_markdown(res["dp_padding_attribution"])
        if a.skew_shares:
            res["cause_split"] = skew_cause_split(res, type_shares(a.skew_shares))
            out += [""] + skew_cause_markdown(res["cause_split"])
        if a.skew_late_rank_groups:
            names = set(res.get("agents") or {})
            spec = [(g.split("=", 1)[0], [x if x in names or not x.isdigit() else f"Agent {x}"
                                          for x in g.split("=", 1)[1].split(",") if x]) for g in a.skew_late_rank_groups]
            res["late_split"]["rank_groups"] = late_rank_groups(res["late_split"], spec)
        if a.skew_late_split:
            out += [""] + late_split_markdown(res["late_split"])
            if a.skew_late_rank_work:
                out += [""] + late_rank_work_markdown(res["late_split"])
        if a.skew_json:
            with open(a.skew_json, "w") as f:
                json.dump(res, f, indent=1)
        print("\n".join(out))
        return
    if a.trace:
        if not a.parts:
            ap.error("--trace needs --parts")
        res = trace_windows(a.trace, spec, a.anchor, a.window_gap, a.min_steps, a.clock_offset, a.aiperf,
                            a.rounds_log, a.top, a.vllm_log,
                            None if a.log_utc_offset is None else a.log_utc_offset * 3600,
                            copies=load_copies(a.copies) if a.copies else None,
                            step_records=set(a.step_records_types.split(",")) if a.step_records else None,
                            record_pids=a.step_records_pids)
        if a.step_records:
            recs = res.pop("step_records")
            with open(a.step_records, "w") as f:
                json.dump(dict(rule=STEP_RECORDS_RULE, parts_rows=res["parts_rows"], clock_offset=a.clock_offset,
                               types=a.step_records_types.split(","), records=recs), f)
            print(f"--step-records: {len(recs)} rank-steps to {a.step_records}", file=sys.stderr)
        if a.agent_ranks:  # TRACED_RANKS_RULE: kept with the reduction, so a re-aggregation maps agents alike
            res["agent_ranks"] = parse_agent_ranks(a.agent_ranks)
        md_lines = []
        res["window_table"] = window_table(res)
        if a.aggregate_until_utc:
            try:
                kept, dropped = phase_windows_until(res["window_table"], a.aggregate_phase, until_epoch)
            except ValueError as error:
                sys.exit(f"--aggregate-until-utc: {error}")
            if not kept:
                sys.exit(f"--aggregate-until-utc {a.aggregate_until_utc}: no {a.aggregate_phase} window ends by it")
            print(f"--aggregate-until-utc {a.aggregate_until_utc}: {a.aggregate_phase} windows {kept}"
                  + (f"; left out, ending after it: {dropped}" if dropped else ""), file=sys.stderr)
            a.aggregate_windows, a.aggregate_phase = ",".join(map(str, kept)), None
        if a.aggregate_phase or a.aggregate_windows:
            wins = window_set(a.aggregate_windows)
            ag = res["aggregate"] = trace_aggregate(res, a.aggregate_phase, wins)
            gen = [r["trace_generated_tokens"] for r in res["window_table"] if r["window_index"] in ag["windows"]]
            # the work the server did in the windows: verify rows x acceptance (the AgentX count misses requests still
            # running when the profile ends and spreads each request's tokens evenly over its span)
            ag["generated_tokens_trace"] = sum(gen) if gen and None not in gen else None
            ag["work_source"] = a.work_source
            if a.work_source == "client-log":
                # AgentX output tokens and the log's computed prefill tokens (aggregate_markdown and trace_attribution
                # fall back to them when the trace's figures are absent)
                ag["generated_tokens_trace_not_used"] = ag.pop("generated_tokens_trace")
                ag["attribution"] = trace_attribution(ag, prefill_tokens=ag["prefill_tokens"])
            else:
                ag["attribution"] = trace_attribution(ag, output_tokens=ag["generated_tokens_trace"])
            md_lines = ["## aggregate", ""] + aggregate_markdown(res["aggregate"], 3 * a.top) + ["", "## windows"]
            trw = ag.get("traced_rank_work")
            if trw:
                note = (f"traced ranks: DP {','.join(trw['traced'])} of the rounds log's; credited output tokens "
                        f"{trw['output_tokens']:.0f} of {trw['raw_output_tokens']:.0f} (share {trw['decode_share']:.4f}), "
                        f"computed prefill tokens {trw['prefill_tokens']:.0f} of {trw['raw_prefill_tokens']:.0f} "
                        f"(share {trw['prefill_share']:.4f}) ({TRACED_RANKS_RULE})")
                print(note, file=sys.stderr)
                md_lines[2:2] = [note, ""]
        if a.trace_json:
            json.dump(res, open(a.trace_json, "w"), indent=1)
        md = "\n".join(md_lines + ["", "## window table", ""] + window_table_markdown(res["window_table"]) + [""]
                        + ["", "## parts per window, rank and step type (ms per step)", ""]
                        + window_parts_markdown(res, a.aggregate_phase) + [""]
                        + trace_markdown(res, a.top))
        if a.trace_md:
            open(a.trace_md, "w").write(md + "\n")
        else:
            print(md)
        return
    if not a.step_kernels:
        ap.error("STEP_KERNELS.csv or --trace is required")
    rows = classify_by_parts(load(a.step_kernels, a.rank), spec)
    if parts_classifier(spec) in ("symbol", "hybrid"):
        COMPONENTS.extend(c for c in dict.fromkeys(r["component"] for r in rows) if c not in COMPONENTS)
    if not rows:
        sys.exit("no kernels")
    comp, layers = summarize(rows)
    wall = rows[-1]["offset_us"] + rows[-1]["dur_us"]
    ntl = len(layers)
    out = []
    out.append(f"kernels {len(rows)}, target layers found {ntl}, span {wall / 1e3:.3f} ms, kernel time (sum) "
               f"{sum(r['dur_us'] for r in rows) / 1e3:.3f} ms, idle gaps (sum) {sum(r['gap_us'] for r in rows) / 1e3:.3f} ms")
    tax = a.tax_us
    out += ["", "| component | kernels/step | kernel ms/step | idle-gap ms/step | us/target layer (kernel) |"
            + (f" kernel ms/step net of {tax:g} us/kernel |" if tax else ""),
            "|---|---|---|---|---|" + ("---|" if tax else "")]
    for c in COMPONENTS:
        d = comp[c]
        per = f"{d['dur'] / ntl:.1f}" if ntl and c not in ("step glue (prep, metadata, embed)",
                                                           "head + sampling/accept glue", "DSpark draft (+tail)") else "-"
        net = f" {max(0.0, d['dur'] - tax * d['n']) / 1e3:.3f} |" if tax else ""
        out.append(f"| {c} | {d['n']} | {d['dur'] / 1e3:.3f} | {d['gap'] / 1e3:.3f} | {per} |" + net)
    bytype = defaultdict(list)
    for i, L in sorted(layers.items()):
        bytype[layer_type(i)].append((i, L))
    out += ["", "| layer type | layers | kernels/layer | kernel us/layer | idle-gap us/layer |", "|---|---|---|---|---|"]
    for t in (PLAIN,) + tuple(t for t, _ in INDEXER_LAYER_TYPES):
        Ls = bytype.get(t, [])
        if not Ls:
            continue
        ks = sorted({L["n"] for _, L in Ls})
        out.append(f"| {t} | {len(Ls)} ({', '.join(str(i) for i, _ in Ls[:6])}{', ...' if len(Ls) > 6 else ''}) | "
                   f"{'/'.join(str(k) for k in ks)} | {sum(L['dur'] for _, L in Ls) / len(Ls):.1f} | "
                   f"{sum(L['gap'] for _, L in Ls) / len(Ls):.1f} |")
    f1, f2, f2s = fold(layers, K1), fold(layers, K2), fold(layers, K2_SERVED)
    m1, m2 = fold(layers, [K1_MONO]), fold(layers, [K2_MONO])
    out += ["", "| fold | layers | kernels/step | launches removed/step | kernel ms/step | idle-gap ms/step inside |",
            "|---|---|---|---|---|---|"]
    for name, f in (("K1 (mHC pre-attn seam + attention front)", f1), ("K2 (MLA .. MoE all-reduce)", f2),
                    ("K2 served (MLA .. pre-FFN seam)", f2s), ("K1 monokernel launches", m1),
                    ("K2 monokernel launches", m2)):
        out.append(f"| {name} | {f['layers']} | {f['kernels']} | {f['launches_removed']} | {f['kernel_us'] / 1e3:.3f} | "
                   f"{f['idle_us'] / 1e3:.3f} |")
    sel = {int(x) for x in a.list_layers.split(",") if x}
    for i in sorted(sel):
        out += ["", f"### layer {i} ({layer_type(i)})", ""] + listing(rows, lambda r, i=i: r["layer"] == i)
    if a.list_outside:
        out += ["", "### outside the target layers (step glue, head and sampling, DSpark draft)", ""]
        out += listing(rows, lambda r: r["layer"] < 0)
    if a.parts:
        rules, pdefault, order = load_parts(spec)
        assign_parts(rows, rules, pdefault)
        totals, summary, table = part_tables(rows, order, tax, a.cus, a.wall_us, ANALYZE_TRACE.kernel_lds(a.kernel_lds))
        if a.prefill_geometry:
            add_prefill_geometry(table, a.prefill_geometry)
        out += parts_markdown(totals, summary, table, order, a.top)
        if a.parts_csv:
            with open(a.parts_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(PART_CSV_FIELDS)
                for t in table:
                    w.writerow([_fmt(t.get(k), 5) for k in PART_CSV_FIELDS])
        if a.parts_json:
            holds = spec.get("holds", {})
            json.dump(dict(parts=totals, step=summary, rows=order, holds=holds), open(a.parts_json, "w"), indent=1)
    print("\n".join(out))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "kernels.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["i", "layer", "component", "part", "offset_us", "gap_before_us", "dur_us", "kernel", "grid_wg",
                        "wg_size"])
            for i, r in enumerate(rows):
                w.writerow([i, r["layer"], r["component"], r.get("part", ""), f"{r['offset_us']:.2f}",
                            f"{r['gap_us']:.2f}", f"{r['dur_us']:.2f}", r["kernel"], r.get("grid_wg", ""),
                            r.get("wg_size", "")])
        with open(os.path.join(a.out, "layers.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["layer", "type", "kernels", "kernel_us", "idle_gap_us"] + [f"{c} n/us" for c in COMPONENTS])
            for i, L in sorted(layers.items()):
                w.writerow([i, layer_type(i), L["n"], f"{L['dur']:.1f}", f"{L['gap']:.1f}"]
                           + [f"{L['comp'][c][0]}/{L['comp'][c][1]:.1f}" for c in COMPONENTS])
    if a.json:
        json.dump(dict(components=comp, folds=dict(K1=f1, K2=f2, K2_served=f2s, K1_mono=m1, K2_mono=m2), target_layers=ntl, kernels=len(rows)),
                  open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
