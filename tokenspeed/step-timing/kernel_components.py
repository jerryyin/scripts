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
sampling glue end at _apply_stop_conditions_kernel, and everything after it is the DSpark draft. Kernels before
the first layer are step glue (input prep, metadata, embedding).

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
workgroups than CUs and their share of the step. --parts-json gets the part totals. --prefill-geometry FILE (an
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
of the traced rank-time, and the last engine's excess over the reference at its own work (GPU ms and share), ranked;
--group ROW=PART,... merges parts on every side (a fused launch with the parts it holds), --floor-decode / --floor-prefill
FLOOR_JSON:TOKENS put decode_floor.py's floors per 1k tokens beside them (--compare-json the result).

--trace CSV [CSV ...] (instead of STEP_KERNELS.csv) reads rocprofv3 kernel traces (prof.sh trace PROF_TRACE_OUT files,
<pid>_kernel_trace.csv) of a busy server traced in --collection-period windows: per GPU agent (one DP rank each) it cuts
the kernels into trace windows (stretches separated by more than --window-gap s without a kernel), each window into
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
slowest rank (split_collective_wait). --clock-offset S (CLOCK_REALTIME minus the trace clock,
rocprofv3's boot-time ns) places each window in UTC; --aiperf PROFILE_EXPORT_JSONL adds the AgentX output tokens of
each window (every record's output tokens spread evenly over its first-token-to-end span; its phase named) and
--rounds-log TS_SERVER_LOG the TokenSpeed rounds logged inside it (batch_log.py: Prefill/Mix/Decode lines per rank,
extend tokens, running requests); --vllm-log VLLM_SERVER_LOG (with --log-utc-offset H) vLLM's 1 s stats lines inside it
(engine_logs.py: computed prompt and generation tokens, running, waiting, KV use, prefix-cache hits).
--copies CSV [CSV ...] (rocprofv3 --memory-copy-trace) adds each window's copies of its GPU per direction (count,
bytes, summed and union ms). Parts files may also give step_types a "shape_min" (a step whose raw derived shape
reaches it carries prefill even without the marker kernel), "step_type_scope": "dp" (types joint over the DP ranks
that step together), "step_shape_derived" (e.g. computed prefill tokens) and rules with "at" (neighbour symbols).
With --aggregate-phase the output adds the decode / prefill shares (trace_attribution; --work-source client-log divides by
the AgentX output tokens and the server log's computed prefill tokens, the same work for every engine), per window the reconciliation
of the trace's steps, rows and tokens with the server log and AgentX (window_table), and every part per window, rank
and step type.
"""
import argparse, bisect, csv, json, os, re, statistics, sys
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
# __amd_rocclr_copyBuffer launches between it and MegaMoEStage1 prepare the dispatch and count as the dispatch (a
# shared-expert kernel among them stays the shared expert). There is no post-MoE all-reduce:
# after the combine the layer closes at the next mHC post (the shared expert, on its auxiliary stream, may still run).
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
    # for the head)
    "mla": r"selected_attention|_dsv4_sparse_attention_kernel|gluon_dsv4_prefill",
    "index": r"_compressor_|_pack_index_queries|index_topk|index_block_max|_global_slots|_group_slots|^_pack_kernel"
             r"|gemv_a16w16|_rope_inplace_kernel",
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
    "petit_dispatch": r"^MegaMoEStage1\b",
    "petit_stage2": r"^MegaMoEStage2\b",
    "petit_combine": r"^MegaMoECombine",
}.items()}


def layer_type(i):
    return next((t for t, layers in INDEXER_LAYER_TYPES if i in layers), PLAIN)


def classify(rows):
    """rows: dicts with 'kernel' (in GPU start order). Adds 'component' and 'layer' (-1 outside target layers)."""
    region, phase, layer, engram = "glue", None, -1, False
    for r in rows:
        n = r["kernel"]
        if region == "glue" and n.startswith("_mhc_init_kernel"):
            region, phase, layer = "target", "pre_attn", 0
        elif region == "target" and n.startswith("_reference_rmsnorm_kernel"):
            region = "head"
        # a layer opens at the mHC post after the previous layer's MoE all-reduce, or at K1 (it folds that post in)
        if region == "target" and phase in ("moe_ar", "ep_combined") and (
                n.startswith("gluon_mhc_post") or RX["k1"].search(n)):
            layer, phase = layer + 1, "pre_attn"
        comp = None
        if region == "glue":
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
            if engram or RX["engram"].search(n):
                comp = "Engram"
                if RX["engram_close"].search(n):
                    engram = False
            elif RX["k1"].search(n):
                comp, phase = K1_MONO, "kv"
            elif RX["k2"].search(n):
                comp, phase = K2_MONO, "pre_ffn"
            elif RX["mla"].search(n):
                comp, phase = "sparse MLA", "mla"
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
            elif phase in ("mla", "wo") and not RX["mhc"].search(n):
                comp, phase = "wo_a/wo_b + attn all-reduce", "wo"
            elif RX["mhc"].search(n):
                comp = "mHC seam pre-FFN" if phase in ("wo", "pre_ffn") else "mHC seam pre-attention"
                phase = "pre_ffn" if phase in ("wo", "pre_ffn") else "pre_attn"
            elif n.startswith("_rmsnorm_fp8"):
                comp, phase = "qkv_a (+q/kv norm)", "qproj"
            elif phase == "pre_attn":
                comp = "qkv_a (+q/kv norm)"
            elif phase == "qproj":
                comp = "q proj + rope"
            else:
                # e.g. between the SWA insert and the selected attention: the index path the attention waits on
                comp = "aux: compressor + indexer chain"
        r["component"] = comp
        r["layer"] = layer if comp not in ("step glue (prep, metadata, embed)", "head + sampling/accept glue",
                                           "DSpark draft (+tail)") else -1
    # the seam after the last layer's all-reduce (mHC post + collapse before the final norm) opens no layer
    with_mla = {r["layer"] for r in rows if r["component"] in ("sparse MLA", K2_MONO)}
    for r in rows:
        if r["layer"] >= 0 and r["layer"] not in with_mla:
            r["component"], r["layer"] = "head + sampling/accept glue", -1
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
        for region in d.get("position_regions", ()):
            sub = [r for r in rows if r["component"] == region]
            if sub:
                classify(sub)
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
    kernel regex[, at]): at = ((offset, regex), ...) from the rule's optional "at" {"offset": regex}, the kernels at
    those offsets in the step (e.g. "1": the next one, "-1": the one before) must match too (a GEMM symbol that serves
    several parts, told apart by its neighbours)."""
    d = read_parts(parts)
    rules = []
    for r in d["parts"]:
        rule = (r["part"], re.compile(r["component"]) if "component" in r else None,
                re.compile(r["kernel"]) if "kernel" in r else None)
        if r.get("at"):
            rule += (tuple((int(o), re.compile(x)) for o, x in r["at"].items()),)
        rules.append(rule)
    return rules, d.get("default", "other"), d.get("rows", [])


def _rule_holds(rule, rows, i):
    p, c, k = rule[:3]
    r = rows[i]
    if not ((c is None or c.search(r["component"])) and (k is None or k.search(r["kernel"]))):
        return False
    for o, rx in (rule[3] if len(rule) > 3 else ()):
        j = i + o
        if not (0 <= j < len(rows) and rx.search(rows[j]["kernel"])):
            return False
    return True


def assign_parts(rows, rules, default):
    """Adds 'part' to each classified row: the first rule matching its component, its kernel symbol and (rules with
    "at") its neighbours' symbols."""
    for i, r in enumerate(rows):
        r["part"] = next((rule[0] for rule in rules if _rule_holds(rule, rows, i)), default)
    return rows


def _geo(r, key):
    v = r.get(key)
    return int(v) if v not in (None, "") else None


def part_tables(rows, order, tax, cus, wall_us=None):
    """Part totals and per-(part, symbol, launch shape) rows of one step. Busy = union of [offset, offset + dur]."""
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
        key = (r["part"], r["kernel"], _geo(r, "grid_wg"), _geo(r, "wg_size"), _geo(r, "vgpr"), _geo(r, "lds_bytes"),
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
                          wg_over_cus=None if wg is None else wg / cus, vgpr=vgpr, lds_bytes=lds,
                          scratch_bytes=scr, accum_vgpr=acc, waves_per_cu=waves))
    table.sort(key=lambda t: -t["traced_ms"])
    return totals, summary, table


PART_CSV_FIELDS = ["part", "kernel", "calls_per_step", "traced_ms", "net_ms", "grid_wg", "wg_size", "wg_over_cus", "vgpr",
                   "lds_bytes", "scratch_bytes", "accum_vgpr", "waves_per_cu", "prefill_launches", "prefill_wg_min",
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
                   f"{_fmt(t['vgpr'])} ({_fmt(t['accum_vgpr'])}) | {_fmt(t['lds_bytes'])} | {_fmt(t['scratch_bytes'])} | "
                   f"{_fmt(t.get('prefill_launches'))} | {_fmt(t.get('prefill_wg_min'))}/{_fmt(t.get('prefill_wg_median'))}/"
                   f"{_fmt(t.get('prefill_wg_max'))} |")
    return out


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
def load_rocprof(paths):
    """Kernels of rocprofv3 kernel-trace CSVs grouped by GPU agent: {agent: [dict(start, end, kernel, grid_wg,
    wg_size, vgpr, accum_vgpr, lds_bytes, scratch_bytes)]} sorted by start (ns, the trace clock)."""
    by = defaultdict(list)
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("Kind", "KERNEL_DISPATCH") != "KERNEL_DISPATCH":
                    continue
                gx, gy, gz = (int(r.get(k) or 1) for k in ("Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z"))
                wx, wy, wz = (max(1, int(r.get(k) or 1)) for k in ("Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z"))
                by[r["Agent_Id"]].append(dict(
                    start=int(r["Start_Timestamp"]), end=int(r["End_Timestamp"]), kernel=r["Kernel_Name"], grid_x=gx,
                    grid_wg=-(-gx // wx) * -(-gy // wy) * -(-gz // wz), wg_size=wx * wy * wz,
                    vgpr=int(r.get("VGPR_Count") or 0), accum_vgpr=int(r.get("Accum_VGPR_Count") or 0),
                    lds_bytes=int(r.get("LDS_Block_Size") or 0), scratch_bytes=int(r.get("Scratch_Size") or 0)))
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
        rows.append(dict(kernel=k["kernel"], dur_us=(k["end"] - k["start"]) / 1e3, offset_us=(k["start"] - t0) / 1e3,
                         gap_us=max(0.0, (k["start"] - last_end) / 1e3), grid_wg=k["grid_wg"], wg_size=k["wg_size"],
                         vgpr=k["vgpr"], accum_vgpr=k["accum_vgpr"], lds_bytes=k["lds_bytes"],
                         scratch_bytes=k["scratch_bytes"]))
        last_end = max(last_end, k["end"])
    return rows


def busy_union_ns(kernels, lo=None, hi=None):
    """GPU busy time (ns) of kernels: the union of their [start, end], clipped to [lo, hi] when given."""
    iv = sorted((max(k["start"], lo) if lo is not None else k["start"], min(k["end"], hi) if hi is not None else k["end"])
                for k in kernels)
    tot, cs, ce = 0, None, None
    for s, e in iv:
        if e <= s:
            continue
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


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


def aiperf_window_tokens(path, lo_s, hi_s):
    """AgentX output tokens inside [lo_s, hi_s] (epoch s): each record's output tokens (minus the first) spread
    evenly over its first-token-to-end span, the first token at its first-token time; also the records active and
    the phases seen. Records are AIPerf profile_export.jsonl lines."""
    out = 0.0
    active = 0
    phases = defaultdict(float)
    with open(path) as f:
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
            if en < lo_s or st > hi_s:
                continue
            active += 1
            ttft = (m.get("time_to_first_token") or {}).get("value")
            osl = (m.get("output_sequence_length") or {}).get("value") or 0
            ft = st + ttft / 1e3 if ttft is not None else st
            tok = 0.0
            if lo_s <= ft <= hi_s and osl:
                tok += 1
            if osl > 1 and en > ft:
                ov = max(0.0, min(en, hi_s) - max(ft, lo_s))
                tok += (osl - 1) * ov / (en - ft)
            out += tok
            phases[md.get("benchmark_phase", "?")] += tok
    return dict(output_tokens=out, requests_active=active, output_tokens_by_phase=dict(phases))


def rounds_in_window(log, lo_s, hi_s, verify_tokens_per_row=6):
    """TokenSpeed rounds logged in [lo_s, hi_s] (epoch s) per DP rank, from batch_log.py's parser: lines per kind,
    extend tokens (#new-token of Prefill and Mix lines), cached tokens, the median #running-req of the Decode lines
    and of the Mix lines, and the mean avg_accept_len of the Decode lines."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import batch_log as bl
    ranks = defaultdict(lambda: dict(Prefill=0, Mix=0, Decode=0, new_token=0, cached_token=0, mix_running=[],
                                     decode_running=[], accept=[], prefill_new_token=0, mix_new_token=0,
                                     mix_decode_tokens=0.0, mix_lines=[]))
    with open(log, errors="replace") as f:
        for line in f:
            e = bl.parse_line(line)
            if not e or e["kind"] not in ("Prefill", "Mix", "Decode") or e.get("ts") is None:
                continue
            if not lo_s <= e["ts"] <= hi_s:
                continue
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
                if e.get("avg_accept_len") is not None:
                    r["accept"].append(e["avg_accept_len"])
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
                           decode_accept_mean=(sum(r["accept"]) / len(r["accept"])) if r["accept"] else None)
    return out


def vllm_stats_in_window(log, lo_s, hi_s, offset_s=None, year=None):
    """vLLM's periodic stats lines (engine_logs.py parse_vllm_lines / vllm_log_summary; the Rust frontend's lines sum
    both engines) whose stamp lies in (lo_s, hi_s + 1] (a line covers the interval before its whole-second stamp):
    computed prompt and generation tokens (mean throughput x the window span), running / waiting / KV use and the
    prefix-cache hit rate."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serving"))
    import datetime as _dt
    import engine_logs as el
    year = year or _dt.datetime.fromtimestamp(lo_s, _dt.timezone.utc).year
    with open(log, errors="replace") as f:
        ev = el.parse_vllm_lines(f, year, offset_s)
    summ = el.vllm_log_summary(ev, (lo_s, hi_s + 1.0))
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


def trace_windows(paths, spec, anchor=None, window_gap_s=1.0, min_steps=3, clock_offset=None, aiperf=None,
                  rounds_log=None, top=12, vllm_log=None, log_offset_s=None, peer_tol_us=1000.0, copies=None):
    """The --trace analysis (see the module doc): {"windows": [...]} with one entry per window and rank. With the parts
    file's "step_type_scope": "dp" a step is typed jointly over the ranks (joint_step_types; "dp_step_tol_us",
    "dp_peer_type"), each type's "own_type_steps" counting its steps by the rank's own type."""
    agents = load_rocprof(paths)
    rules, pdefault, order = load_parts(spec)
    anchor = anchor or spec.get("anchor")
    if not anchor:
        raise SystemExit("--trace needs --anchor or a parts file 'anchor'")
    types = [(t["type"], re.compile(t["kernel"]), re.compile(t["absent"]) if t.get("absent") else None,
              t.get("shape_min")) for t in spec.get("step_types", ())]
    coll_rx = re.compile(spec["collective_kernel"]) if spec.get("collective_kernel") else None
    # step_shape: {name: {"kernel": regex, "from": "grid_x" | "grid_wg", "div": n}}: a step's shape (e.g. its tokens
    # and requests) read off the launch geometry of the first matching kernel of the step
    shapes = {n: (re.compile(v["kernel"]), v.get("from", "grid_x"), float(v.get("div", 1)))
              for n, v in spec.get("step_shape", {}).items()}
    derived = spec.get("step_shape_derived", {})
    tdefault = spec.get("step_type_default", "decode-only")
    joint = spec.get("step_type_scope", "rank") == "dp"
    # pass 1: every rank's windows and steps, typed by the rank's own kernels
    per = []
    for agent, kernels in sorted(agents.items()):
        for wi, win in enumerate(split_windows(kernels, window_gap_s)):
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
        if joint:
            joint_step_types(d, tdefault, float(spec.get("dp_step_tol_us", 5000.0)), spec.get("dp_peer_type"))
        else:
            for ss in d.values():
                for s in ss:
                    s["joint_type"] = s["type"]
    # pass 2: per window and rank, per (joint) step type
    result = []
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
        for s in ss:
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
            for r, k in zip(rows, ks):
                if coll_rx is not None and coll_rx.search(r["kernel"]):
                    colls.append(dict(start=k["start"], end=k["end"], part=r["part"], type=t))
                a["parts"][r["part"]] += r["dur_us"] / 1e3
                a["part_kernels"][r["part"]] += 1
                a["kernel_ms"] += r["dur_us"] / 1e3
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
    split_collective_wait(result, peer_tol_us)
    return dict(windows=result, parts_rows=order, anchor=anchor, step_types=[t[0] for t in types] + [tdefault])


PEER_WAIT = "peer wait (in collectives)"


def split_collective_wait(entries, tol_us=1000.0):
    """Splits the collective launches (the parts file's "collective_kernel" symbols) of windows traced on several ranks into the
    transfer and the wait for the slowest peer: a collective ends together on every rank, so each rank's launch is
    paired with the other ranks' launch of the same part whose end lies within tol_us of its own; the shortest
    duration of the pair is the transfer and the rest of each rank's duration moves to the part PEER_WAIT (per step
    type). A launch without a partner keeps its whole duration. Removes the entries' "_colls" lists."""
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
                for f in es:
                    if f is e:
                        continue
                    lst = ends[id(f)]
                    j = bisect.bisect_left(lst, (c["end"] - tol_us * 1e3, -1))
                    best = None
                    while j < len(lst) and lst[j][0] <= c["end"] + tol_us * 1e3:
                        g = f["_colls"][lst[j][1]]
                        if g["part"] == c["part"] and (best is None or abs(g["end"] - c["end"]) < abs(best["end"] - c["end"])):
                            best = g
                        j += 1
                    if best is not None:
                        durs.append(best["end"] - best["start"])
                if len(durs) > 1:
                    waits[(c["type"], c["part"])] += (durs[0] - min(durs)) / 1e6
            for (t, part), w in waits.items():
                a = e["by_type"].get(t)
                if a is None:
                    continue
                a["parts"][part] = a["parts"].get(part, 0.0) - w
                a["parts"][PEER_WAIT] = a["parts"].get(PEER_WAIT, 0.0) + w
        for e in es:
            e.pop("_colls", None)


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
    for w in sel:
        if w["window_index"] in seen:
            continue
        seen.add(w["window_index"])
        tok += (w.get("aiperf") or {}).get("output_tokens") or 0.0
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
    return dict(windows=sorted(seen), ranks=agents, output_tokens=tok, prefill_tokens=pre, by_type=by,
                log_work=log, trace_work=trace_work,
                symbols=[dict(step_type=t, part=pp, kernel=k, dispatches=n, total_ms=ms, us_per_dispatch=1e3 * ms / n)
                         for (t, pp, k), (n, ms) in sorted(syms.items(), key=lambda kv: -kv[1][1])])


def trace_attribution(ag, decode="decode-only", prefill="prefill-carrying", prefill_tokens=None, output_tokens=None):
    """Splits trace_aggregate's part times into decode work and prefill work: a prefill-carrying step also verifies
    its decode rows, so its decode share is taken as the mean decode-only step's part time (per rank-step, same
    window set) and the rest of the step's part time (at least 0 per part) is the prefill's. Per part: decode ms
    (decode-only steps + prefill-carrying steps x the decode-only mean), prefill ms (the excess), ms per 1k output
    tokens of the decode share (output_tokens, default the AgentX tokens) and ms per 1k computed prefill tokens of the
    prefill share (prefill_tokens, default the trace's step_shape_derived "prefill_tokens", else the log's)."""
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
        base = dv / d["steps"]
        dec = dv + p["steps"] * base
        exc = pv - p["steps"] * base
        rows.append(dict(part=n, decode_only_ms=dv, prefill_carrying_ms=pv, decode_ms_per_step=base, decode_share_ms=dec,
                         prefill_share_ms=exc, decode_ms_per_1k_output=1e3 * dec / out_tok if out_tok else None,
                         prefill_ms_per_1k_prefill=1e3 * exc / pre_tok if pre_tok else None))
    return dict(decode_steps=d["steps"], prefill_steps=p["steps"], output_tokens=out_tok, prefill_tokens=pre_tok,
                rows=rows)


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
def compare_traces(sides, groups=None, floor_decode=None, floor_prefill=None):
    """sides: [(label, --trace-json result with "aggregate")], the first the reference REF, the last the engine X ranked
    against it. Per part (parts merged by groups {row: [parts]}, e.g. a fused MoE launch with the parts it holds): each
    side's decode GPU ms per 1k output tokens and prefill GPU ms per 1k computed prefill tokens (trace_attribution's
    shares over its own work), its GPU ms summed over both step types and its share of the side's traced rank-time (the
    steps' wall summed over the ranks); X's excess = (X - REF) per-1k figures x X's own work, in GPU ms and as a share of
    X's traced rank-time (the time X would not spend at its own work if the part cost REF's per token); floors
    ({part: floor ms per 1k tokens}, decode and prefill) beside them. Rows sorted by X's excess."""
    groups = groups or {}
    member = {p: g for g, ps in groups.items() for p in ps}
    data = []
    for label, res in sides:
        ag = res["aggregate"]
        at = ag.get("attribution")
        if not at:
            raise ValueError(f"{label}: the --trace-json has no decode / prefill attribution (--aggregate-phase)")
        wall = sum(b["wall_ms"] for b in ag["by_type"].values())
        rows = defaultdict(lambda: dict(dec=0.0, pre=0.0, gpu=0.0))
        for r in at["rows"]:
            k = member.get(r["part"], r["part"])
            rows[k]["dec"] += r["decode_share_ms"]
            rows[k]["pre"] += r["prefill_share_ms"]
            rows[k]["gpu"] += r["decode_share_ms"] + r["prefill_share_ms"]
        data.append(dict(label=label, out=at["output_tokens"], pre_tok=at["prefill_tokens"], wall=wall, rows=rows,
                         work_source=ag.get("work_source", "trace"), windows=ag["windows"]))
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
        row["floor_decode_ms_per_1k_output"] = fl(floor_decode, k)
        row["floor_prefill_ms_per_1k_prefill"] = fl(floor_prefill, k)
        out.append(row)
    out.sort(key=lambda r: -r["excess_gpu_ms"])
    return dict(reference=ref["label"], engine=x["label"], rows=out,
                sides=[{k: v for k, v in d.items() if k != "rows"} for d in data])


def compare_markdown(cmp):
    labels = [s["label"] for s in cmp["sides"]]
    f = lambda v, nd=2: "-" if v is None else f"{v:.{nd}f}"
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
    return L


def floor_per_1k(path, tokens):
    """decode_floor.py --out-json parts as {part: floor ms per 1k tokens}, tokens = the tokens one rank's step serves
    (a decode step: batch x acceptance length; an extend round: its new tokens)."""
    d = json.load(open(path))
    return {p["part"]: 1e3 * p["floor_ms"] / tokens for p in d["parts"]}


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
    ap.add_argument("--work-source", choices=("trace", "client-log"), default="trace",
                    help="--trace aggregate: the work the per-1k figures divide by. trace (default): generated tokens = "
                    "the trace's verify rows x the log's acceptance when every window has them (else the AgentX output "
                    "tokens) and computed prefill tokens = the parts file's step_shape_derived prefill_tokens when the "
                    "trace gives them (else the server log's); client-log: the AgentX output tokens and the server log's "
                    "computed prefill tokens, for every engine alike (two engines' tables on one footing: a TokenSpeed "
                    "Mix round's decode rows are not in its trace shapes)")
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
    ap.add_argument("--top", type=int, default=30, help="launch shapes listed in the --parts table")
    a = ap.parse_args()
    if a.compare_traces:
        sides = [(x.split("=", 1)[0], json.load(open(x.split("=", 1)[1]))) for x in a.compare_traces]
        groups = {g.split("=", 1)[0]: g.split("=", 1)[1].split(",") for g in a.group}
        fd = floor_per_1k(*a.floor_decode.rsplit(":", 1)[:1], float(a.floor_decode.rsplit(":", 1)[1])) if a.floor_decode else None
        fp = floor_per_1k(*a.floor_prefill.rsplit(":", 1)[:1], float(a.floor_prefill.rsplit(":", 1)[1])) if a.floor_prefill else None
        cmp = compare_traces(sides, groups, fd, fp)
        if a.compare_json:
            json.dump(cmp, open(a.compare_json, "w"), indent=1)
        print("\n".join(compare_markdown(cmp)))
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
    if a.trace:
        if not a.parts:
            ap.error("--trace needs --parts")
        res = trace_windows(a.trace, spec, a.anchor, a.window_gap, a.min_steps, a.clock_offset, a.aiperf,
                            a.rounds_log, a.top, a.vllm_log,
                            None if a.log_utc_offset is None else a.log_utc_offset * 3600,
                            copies=load_copies(a.copies) if a.copies else None)
        md_lines = []
        res["window_table"] = window_table(res)
        if a.aggregate_phase or a.aggregate_windows:
            wins = {int(x) for x in a.aggregate_windows.split(",")} if a.aggregate_windows else None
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
        totals, summary, table = part_tables(rows, order, tax, a.cus, a.wall_us)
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
