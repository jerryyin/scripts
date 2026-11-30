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
                            [--parts parts.json [--wall-us US] [--cus N] [--parts-csv FILE] [--parts-json FILE]]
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
"""
import argparse, csv, json, os, re, sys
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
# MegaMoECombine(Residual) returns the weighted expert outputs to the rows' ranks; MegaMoEQuantizeMxFp4Kernel and the
# __amd_rocclr_copyBuffer launches between it and MegaMoEStage1 prepare the dispatch and count as the dispatch (without
# this they fell through to the compressor + indexer chain). There is no post-MoE all-reduce:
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
    "mla": r"selected_attention|_dsv4_sparse_attention_kernel",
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
    # MegaMoE's activation quantize (MegaMoEQuantizeMxFp4Kernel) and the buffer copies after it prepare the dispatch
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
    """Classifies rows with the classifier the parts file names (its "regions" for "symbol")."""
    d = read_parts(parts)
    if parts_classifier(d) == "symbol":
        return classify_symbols(rows, d.get("regions", ()))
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
    """(rules, default part, row order) of a parts file (a path or read_parts' dict)."""
    d = read_parts(parts)
    rules = [(r["part"], re.compile(r["component"]) if "component" in r else None,
              re.compile(r["kernel"]) if "kernel" in r else None) for r in d["parts"]]
    return rules, d.get("default", "other"), d.get("rows", [])


def assign_parts(rows, rules, default):
    """Adds 'part' to each classified row: the first rule matching both its component and its kernel symbol."""
    for r in rows:
        r["part"] = next((p for p, c, k in rules if (c is None or c.search(r["component"]))
                          and (k is None or k.search(r["kernel"]))), default)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step_kernels")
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
    spec = read_parts(a.parts) if a.parts else {}
    rows = classify_by_parts(load(a.step_kernels, a.rank), spec)
    if parts_classifier(spec) == "symbol":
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
