#!/usr/bin/env python3
"""Time TokenSpeed's Gluon Petit MoE layer alone (EP4 or EP8, token exchange included).

Run one rank per GPU under torchrun; rank 0 writes one JSON per run:

  python3 -m torch.distributed.run --standalone --nproc-per-node=4 petit_layer.py \
      --ts-src $TS_SRC --profile dsv41_flash --tokens 1,6,12,24 --mode both --reps 3 --out petit.json

The layer, its reference and its tolerance come from TokenSpeed's distributed test
(tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py in --ts-src), imported by
path, never copied. Every token count runs the test's check before timing, and records the decode modes its
launches took (decode_modes: the truthy mode arguments Petit's Kernels received) and each rank's SHA-256
of its outputs on the timed inputs (timed_out_sha256, TIMED_OUT_RULE: equal between two trees' runs exactly when
the outputs are bit for bit equal). --candidates,
--stage2-tile, --post, --stages, --hops, --placement (a permutation, or redundant experts with
--replica-dispatch hash|static|row) and --switch-to PLAN2 (main's live rebalancing move between two placements,
timed and checked on the layer) are described in --help and in README.md.
--force-decode-mode MODE=ROWS (repeatable) forces a decode mode through the tree's kDecodeModesForced hook (every
rank, before the warm-up and the first call; DECODE_MODES_FORCED_RULE in ../cpu-tests/compile_check.py, which owns the
parse and the setter); a tree without the hook (TokenSpeed ed1e16ac and earlier) is refused, its modes forced by
TOKENSPEED_PETIT_<MODE>=N instead. The JSON records the forced set as forced_decode_modes ({} none) beside
petit_switches (the TOKENSPEED_PETIT_* environment) and each result's decode_modes (what the launches took).

Analysis modes (no GPU):
  petit_layer.py --route-summary --profile dsv41_flash_r32 --tokens T,... --routing dest1|dest4|dest6|counts
                 EP8 physical route counts on CPU with the timed draw and optional placement (no --out)
  petit_layer.py --read-joint CHECK.json [TIMED.json [DIAGNOSTIC.json]]
                 validate the --joint decode or prompt EXPERIMENT (checkpoint and live movement, see README)
  petit_layer.py --read-common CHECK.json [TIMED.json [DIAGNOSTIC.json]]
                 validate the matched --common-prompt experiment and reduce its unmarked repetitions
  petit_layer.py --compare-exact OFF.json ON.json [--switch NAME]
                 compare --exact-io records (input sharing by default, ready tiles or fused prompt with references)
  petit_layer.py --rows ROWS.csv OUT.json [OUT.json ...]   one CSV row per repetition of each result
  petit_layer.py --summary OUT.json [OUT.json ...]         markdown table of each JSON
  petit_layer.py --fit ROWS.csv [...] --fit-layers N [--fit-chunks C,C,...] [--fit-cap 1024] [--where NAME=VALUE]
  petit_layer.py --project ROWS.csv [...] --target-profile P --target-layers N --draft-layers M
                 [--draft-profile P --draft-active-ranks R --draft-tokens T] [--baseline off] [--where NAME=VALUE]
  petit_layer.py --stage-table OUT.json [OUT.json ...]     --stages net times per rank and max over ranks (us)
  petit_layer.py --stage-split BASE.json CAND.json [...]   per rank, a candidate against a base on the marked graph's
                 clock (the routed path prep..comb and the tail after it, raw) and the marked and unmarked calls (us)
  petit_layer.py --stage-balance OUT.json [...] [--counts REC ... --count-kind K] [--predict NAME=PLAN ...]
                 [--predict-tokens T] [--predict-steps N] [--replica-choice route|source] [--ts-src TS]
                 per run the ranks' own compute (s1 + s2) against the slowest rank's, a fit of each stage per rank
                 on its routes and its busiest expert's rows, and that fit's prediction for other placements
                 (permutations, replicas from TokenSpeed's vector_lpt) at served rows, with per-step draws
  petit_layer.py --push-chain --counts REC ... --count-layer L [L ...] --case T:P:W [...] --ranks R --experts E
                 --top-k K [--count-kind K] [--placement PLAN] [--steps N] [--seed S]
                 Petit's dispatch push at T rows a rank with P producer blocks of W waves, on drawn steps of the
                 records' load: per producer the serial row steps of the default copy (one row at a time when a
                 (source, destination, expert) list has fewer than 2 W rows, else one a wave) and of the pipelined
                 copy (TOKENSPEED_PETIT_PIPELINED_DISPATCH: always one a wave, an expert of 64 rows or more split
                 over its destination's producers at every P), its lists with rows and rows
  petit_layer.py --replica-balance --counts REC ... --placement PLAN [--count-kind K] [--layers L ...]
                 [--choice hash|static|row [--row-tokens T]] [--json-out F] [--mix-permuted A --mix-seed S]
                 a placement's expected destination-rank balance per layer under TokenSpeed's replica choices
                 (the hashed per-route choice and the static all-to-all map), records read one source rank each;
                 --mix-permuted weighs it on the records mixed with a seeded permutation of themselves (a load
                 drifted away from the recorded hot experts). --choice hash alone imports no TokenSpeed.
                 A record that counted 0 routes (of --count-kind) is refused, each named (EMPTY_RECORD_RULE)
  petit_layer.py --switch-plan PLAN1 PLAN2 --ranks R [--layers L ...] [--slot-bytes B] [--ts-src TS] [--json-out F]
                 the move between two placements per layer and rank: slots whose expert changes and, with --ts-src,
                 TokenSpeed's plan_slot_moves (loaded by path, no TokenSpeed import) as P2P and local slots and bytes
  petit_layer.py --hop-table OUT.json [OUT.json ...]       the --hops chain per rank and max over ranks (us)
  petit_layer.py --hop-summary OUT.json [OUT.json ...]     max over ranks of every interval, one column per run

Pure logic (argument parsing, limits, result rows, fit, projection, stage arithmetic) runs without a
GPU: test_petit_layer.py.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import statistics
import sys
import textwrap
import time
import types
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "profiling"))
import dist_timing  # noqa: E402
import petit_hops  # noqa: E402
import petit_joint  # noqa: E402


def _load_compile_check():
    """The toolkit's tokenspeed/cpu-tests/compile_check.py, by path (stdlib only at import, nothing of TokenSpeed):
    the owner of Gluon Petit's decode-mode forcing hook (DECODE_MODES_FORCED_RULE: --force-decode-mode's parse,
    label and setter, shared with compile_check.py compile --kernel petit_launch)."""
    spec = importlib.util.spec_from_file_location("compile_check", HERE.parent / "cpu-tests" / "compile_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


compile_check = _load_compile_check()

TEST_REL = "tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py"
# Default CLI limit. At this value apply_capacity leaves the test's workspace plan unchanged.
PETIT_MAX_TOKENS_PER_RANK = 1024
GEOMETRIES = ("cta56", "cta64", "cta128", "cta192")
# Stage-1 tile -> the (m64, w8) arguments of MegaMoESolutionAdapter.Kernels.
STAGE1_TILES = {"m32": (False, False), "m64w4": (True, False), "m64w8": (True, True)}
# --stage2-tile: Petit's own stage-2 tile, or forced to 256 / 128 columns (the stage2_n128 argument of
# MegaMoESolutionAdapter.Kernels, TokenSpeed with TOKENSPEED_PETIT_STAGE2_N128 support).
STAGE2_TILES = ("petit", "n256", "n128")
PRODUCER_BLOCKS = {"cta56": 56, "cta64": 64, "cta128": 128, "cta192": 192}
SKEW_PERMUTATION_SEED = 12345  # fixed: the same experts are popular on every rank
# --count-kind: the records' total, or one step kind of records split by it (TokenSpeed's
# EXPERT_LOAD record: step_kinds ["decode", "prefill"], logical_count_by_step_kind [2, layers, experts]).
COUNT_KINDS = ("all", "decode", "prefill")
DESTINATIONS = {"dest1": (0, 0, 0, 0, 0, 0), "dest4": (0, 0, 1, 2, 2, 4), "dest6": (0, 1, 2, 3, 4, 5)}
ROTATION = 208  # twice lcm(8 destination ranks, 26 rows to cycle six columns over 52 slots)
ROW_FIELDS = ("profile", "routing", "seed", "mode", "tokens_per_gpu", "active_ranks", "candidate", "launched",
              "layers", "repetition",
              "max_over_ranks_median_ms", "max_over_ranks_min_ms", "max_over_ranks_max_ms",
              "per_rank_median_ms", "pass", "iters", "tokenspeed_commit", "test_sha256", "source",
              "distinct_local_experts", "distinct_local_experts_max",
              "prep_ms", "s1_ms", "s2_ms", "comb_ms", "post_ms", "marked_call_ms", "marker_cost_ms",
              "prep_net_ms", "s1_net_ms", "s2_net_ms", "comb_net_ms", "post_net_ms", "stage_sum_net_ms",
              "closure_ratio", "petit_switches", "post", "stage2_tile", "shared_expert",
              "count_layer", "count_kind", "placement_sha256", "per_rank_spread", "shared_out_sha256",
              "forced_decode_modes", "decode_modes", "timed_out_sha256")
# Environment switches of TokenSpeed's Petit path (TOKENSPEED_PETIT_*), recorded per run so one
# commit's switch-off and switch-on runs stay apart in --rows / range_compare keys.
SWITCH_PREFIX = "TOKENSPEED_PETIT_"
SHARE_INPUT = SWITCH_PREFIX + "SHARE_INPUT"
READY_TILES = SWITCH_PREFIX + "READY_TILES"
FUSED_PROMPT = SWITCH_PREFIX + "FUSED_PROMPT"
EXACT_SWITCHES = (SHARE_INPUT, READY_TILES, FUSED_PROMPT)


def petit_switches(environ=None) -> dict:
    """The TOKENSPEED_PETIT_* variables of ``environ`` (default: this process), sorted."""
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k in sorted(environ) if k.startswith(SWITCH_PREFIX)}


def switches_label(switches: dict) -> str:
    """'off' when none set, else 'NAME=value;...' without the common prefix."""
    return ";".join(f"{k[len(SWITCH_PREFIX):]}={v}" for k, v in sorted(switches.items())) or "off"


def run_label(switches: dict, stage2_tile: str = "petit", post: str = "none", shared: str = "none",
              forced: dict | None = None) -> str:
    """switches_label plus each --force-decode-mode ('force:fused_stage2=512'), a forced --stage2-tile
    ('stage2_tile=n128'), a fused --post ('post=fused') and a --shared-expert chain ('shared=fork'), so such a run
    keeps its own --rows / --project / range_compare key against the same switch set unforced, at Petit's own tile,
    with the model's separate post op and without the chain."""
    extra = [f"force:{m}={r}" for m, r in sorted((forced or {}).items())] + \
        ([f"stage2_tile={stage2_tile}"] if stage2_tile not in (None, "petit") else []) + \
        (["post=fused"] if (post or "").startswith("fused-") else []) + \
        ([f"shared={shared}"] if shared not in (None, "none") else [])
    if FUSED_PROMPT in switches:
        extra.append("experiment=fused_prompt")
    label = switches_label(switches)
    if not extra:
        return label
    return ";".join(([] if label == "off" else [label]) + extra)
# --stages: timing points per call, in stream order, and the stage between each point and the next.
STAGE_MARKS = ("petit.begin", "petit.s1", "petit.s2", "petit.comb", "petit.comb_end", "petit.end")
STAGES = ("prep", "s1", "s2", "comb", "post")
STEP_TIMING_REL = "python/tokenspeed/runtime/utils/step_timing.py"
STEP_TIMING_DIFF = HERE.parent / "step-timing" / "instrumentation.diff"


def shared_label(args: dict) -> str:
    """The rows' --shared-expert chain: its mode, with '+router' when --router-standin adds the router stand-in
    before the fork (fork-before-router always has it inside), so a run with the stand-in keeps its own key."""
    mode = args.get("shared_expert") or "none"
    if mode not in ("none", "fork-before-router", "fork-after-topk") and args.get("router_standin"):
        return f"{mode}+router"
    return mode


def routing_label(args: dict) -> str:
    """The rows' routing: the --routing name, and for counts the recorded layer, the step kind drawn when not
    all and whether a placement routed it (counts-L12, counts-L12-decode, counts-L12-prefill-placed), so a
    trivial and a planned run of one load, and its decode and prefill loads, are separate keys."""
    routing = args.get("routing", "test")
    if routing == "counts":
        kind = args.get("count_kind") or "all"
        return (f"counts-L{args.get('count_layer')}" + ("" if kind == "all" else f"-{kind}")
                + ("-placed" if args.get("placement") else ""))
    return routing


def record_rows(record: dict, source: str = "") -> list[dict]:
    """One row per profile x routing x mode x tokens x repetition of an output JSON (any version),
    for numerics/range_compare.py (summarize --key profile,mode,tokens_per_gpu --metric
    max_over_ranks_median_ms gives median/min/max over repetitions)."""
    args = record["args"]
    rows = []
    for r in record["results"]:
        for mode, t in r["timing_ms"].items():
            for k, rep in enumerate(t["per_repetition"]):
                rows.append({
                    "profile": record["profile"]["name"], "routing": routing_label(args),
                    "seed": args.get("seed", 0), "mode": mode, "tokens_per_gpu": r["tokens_per_gpu"],
                    "active_ranks": r.get("active_ranks", record.get("world_size")),
                    "candidate": r.get("candidate", "petit"), "launched": r.get("launched", ""),
                    "stage2_tile": args.get("stage2_tile", "petit"),
                    "layers": args.get("layers", 1), "repetition": k,
                    "max_over_ranks_median_ms": rep["max_over_ranks_median_ms"],
                    "max_over_ranks_min_ms": rep["max_over_ranks_min_ms"],
                    "max_over_ranks_max_ms": rep["max_over_ranks_max_ms"],
                    "per_rank_median_ms": " ".join(f"{v:.6f}" for v in rep["per_rank_median_ms"]),
                    "pass": r["pass"], "iters": args.get("iters"),
                    "tokenspeed_commit": record["tokenspeed"].get("commit", ""),
                    "test_sha256": record["tokenspeed"]["test"]["sha256"], "source": source,
                    **expert_columns(r), **stage_columns(r.get("stages_ms", {}).get(mode), k),
                    "petit_switches": run_label(record.get("petit_switches", {}), args.get("stage2_tile", "petit"),
                                                args.get("post") or "none", shared_label(args),
                                                record.get("forced_decode_modes")),
                    "shared_expert": args.get("shared_expert") or "none",
                    "post": (args.get("post") or "none").removeprefix("fused-"),
                    **counts_columns(record), "per_rank_spread": rank_spread(rep["per_rank_median_ms"]),
                    "shared_out_sha256": shared_out_digest(r), "decode_modes": r.get("decode_modes", ""),
                    "timed_out_sha256": timed_out_digest(r),
                    "forced_decode_modes": compile_check.forced_decode_modes_label(record.get("forced_decode_modes"))})
    return rows


def ranks_digest(digests: list) -> str:
    """SHA-256 of per-rank SHA-256 digests in rank order (space-joined), equal between two runs exactly when every
    rank's digest is; '' when a rank recorded none."""
    if not digests or not all(digests):
        return ""
    return hashlib.sha256(" ".join(digests).encode()).hexdigest()


def shared_out_digest(result: dict) -> str:
    """--shared-expert runs: SHA-256 of the ranks' out_sha256 in rank order (the replay's routed + shared rows of
    every rank), equal between two runs exactly when every rank's output is bit for bit equal; '' when a rank
    recorded none (no --shared-expert, or a JSON from before out_sha256)."""
    return ranks_digest([(v.get("shared_expert_check") or {}).get("out_sha256") for v in result.get("per_rank", [])])


def timed_out_digest(result: dict) -> str:
    """TIMED_OUT_RULE's --rows column: the result's timed_out_sha256 (the ranks' per-rank timed_out_sha256 in rank
    order, ranks_digest), recomputed from per_rank; '' for a JSON from before the digest."""
    return ranks_digest([v.get("timed_out_sha256") for v in result.get("per_rank", [])])


def check_fused_prompt(args, switches):
    """Require the unmarked, placed prompt experiment and return its requested selection."""
    if switches.get(FUSED_PROMPT) not in ("0", "1") or switches.get(SHARE_INPUT) != "0" or READY_TILES in switches:
        raise ValueError(f"need {FUSED_PROMPT}=0 or 1 with {SHARE_INPUT}=0 and {READY_TILES} unset")
    if (args["exact_io"] is not True or args["count_kind"] != "all" or args["replica_dispatch"] != "hash"
            or args["mode"] != "eager" or args["reference"] != "route-i8" or args["weights"] not in ("same", "test")
            or args["routing"] != "counts" or not args["placement"] or args["shared_expert"] != "fork"
            or not args["router_standin"] or args["stages"] or args["hops"] or args["post"] != "none"
            or args["candidates"] or args["stage2_tile"] != "petit"):
        raise ValueError("fused prompt needs placed sparse eager route-i8 with router, fork and no marks")
    return switches[FUSED_PROMPT] == "1"


def check_fused_selection(verdicts, rows, selected):
    if len(verdicts) != 8:
        raise ValueError(f"rows={rows}: missing rank")
    for rank, verdict in enumerate(verdicts):
        if not verdict["launched"] or verdict.get("fused_prompt") is not selected:
            raise ValueError(f"rows={rows} rank={rank}: wrong fused prompt selection")


def check_fused_result(result, args, selected):
    rows = result["tokens_per_gpu"]
    if (result["candidate"] != "petit" or not result["launched"] or not result["routing"]
            or "stages_ms" in result or "hops" in result):
        raise ValueError(f"rows={rows}: unexpected fused prompt launch, routing or instrumentation")
    check_fused_selection(result["per_rank"], rows, selected)
    timing = result["timing_ms"]
    if args["check_only"] is True:
        if timing != {}:
            raise ValueError("timing in fused prompt precheck")
        return
    # The campaign reader verifies the repetition contents and recomputes the timing summary.
    if (args["check_only"] is not False or set(timing) != {"eager"} or args["reps"] < 3
            or len(timing["eager"]["per_repetition"]) != args["reps"]):
        raise ValueError("missing or incomplete eager timing")


def check_ready_record(record: dict) -> dict:
    """Require a successful placed run and return its plan without process-local function addresses."""
    args, profile, ts = record["args"], record["profile"], record["tokenspeed"]
    switches = record["petit_switches"]
    fused = FUSED_PROMPT in switches
    if fused:
        selected = check_fused_prompt(args, switches)
        if not profile["plan"] or not all(record["routing_inputs"]["counts"].values()):
            raise ValueError("missing fused prompt plan or count digests")
        if record.get("experiment") != "fused_prompt":
            raise ValueError("missing fused prompt experiment label")
    elif switches.get(SHARE_INPUT) != "0":
        raise ValueError(f"need {SHARE_INPUT}=0 for ready tiles")
    if not (record["tool"]["petit_layer.py"] and record["tool"]["dist_timing.py"] and record["runtime"]
            and ts["commit"] and ts["dirty_paths"] == 0 and ts["test"]["sha256"] and ts["test"]["tolerance"]
            and record["petit_capacity"] == args["capacity"]):
        raise ValueError("missing or invalid placed run provenance")
    inputs = record["routing_inputs"]
    if not (profile["name"] == args["profile"] == "dsv41_flash_r32" and profile["experts"] == inputs["slots"] == 416
            and args["routing"] == "counts" and inputs["counts"] and inputs["placement"].get(args["placement"])
            and args["shared_expert"] == "fork" and args["weights"] in ("test", "same")):
        raise ValueError("need placed EP8 sparse weights and shared fork")
    if args["mode"] == "eager":
        codec = ts["test"].get("route_i8") or {}
        if args["reference"] != "route-i8" or not codec.get("sha256") or codec.get("tolerance") != ROUTE_I8_TOLERANCE:
            raise ValueError("need exact route-i8 prompt reference")
    elif args["mode"] != "graph" or args["reference"] != "bf16" or "route_i8" in ts["test"]:
        raise ValueError("need BF16 graph decode reference")
    if record["all_pass"] is not True or [r["tokens_per_gpu"] for r in record["results"]] != args["tokens"]:
        raise ValueError("failed or incomplete placed run")
    for r in record["results"]:
        if (r["pass"] is not True or r["graph_equals_eager"] is not True or r["active_ranks"] != 8
                or r["counts"] != [r["tokens_per_gpu"]] * 8):
            raise ValueError(f"rows={r['tokens_per_gpu']}: failed or incomplete EP8 check")
        if fused:
            check_fused_result(r, args, selected)
    return {k: re.sub(r" at 0x[0-9a-f]+>$", ">", v) if isinstance(v, str) and v.startswith("<function ") else v
            for k, v in profile["plan"].items()}


def check_exact_rank(verdict, args, rows, ready, where):
    check = verdict["shared_expert_check"]
    if not all(check.get(k) is True for k in ("finite", "equals_one_stream", "graph_equals_eager")):
        raise ValueError(f"{where}: fork check failed")
    steps = verdict["check_steps"]
    if len(steps) != 3 or not all(s.get("out_sha256") for s in steps):
        raise ValueError(f"{where}: missing reference replay")
    timed = verdict["timed_inputs_check"]
    if ready and (not timed or [s.get("step") for s in steps] != [0, 1, 2]):
        raise ValueError(f"{where}: missing reference check")
    if timed:
        steps = [*steps, timed]
    if not all(s.get("finite") is True and s.get("graph_equals_eager") is True for s in steps):
        raise ValueError(f"{where}: reference replay failed")
    if ready:
        i8 = args["reference"] == "route-i8"
        if not all(s.get("reference_pass") is True and s["reference_error"] is None
                   and bool(s.get("bf16_diagnostic")) == i8 and (not i8 or s["max_abs_err"] == 0) for s in steps):
            raise ValueError(f"{where}: precision-matched reference failed")
        if check["mode"] != "fork" or check["layers"] != args["layers"] or check["rows"] != rows:
            raise ValueError(f"{where}: different fork geometry")


def compare_exact(off: dict, on: dict, switch: str = SHARE_INPUT) -> None:
    """Check each rank's timed inputs and both outputs. Sharing retains diagnostic reference failures."""
    if switch not in EXACT_SWITCHES:
        raise ValueError(f"unsupported exact switch: {switch}")
    strict = switch != SHARE_INPUT
    for record, value in ((off, "0"), (on, "1")):
        if record.get("petit_switches", {}).get(switch) != value or record["args"].get("exact_io") is not True:
            raise ValueError(f"need --exact-io with {switch}={value}")
        if switch != FUSED_PROMPT and FUSED_PROMPT in record["petit_switches"]:
            raise ValueError(f"need --switch {FUSED_PROMPT} for the fused prompt experiment")
        rows = {r["tokens_per_gpu"] for r in record["results"]}
        if record["world_size"] != 8 or not rows or rows != set(record["args"]["tokens"]):
            raise ValueError("expected EP8 results for every token count")
    if strict and check_ready_record(off) != check_ready_record(on):
        raise ValueError("different profile plan")
    for field, ignore in (("args", "out"), ("petit_switches", switch), ("profile", "plan")):
        left, right = ({k: v for k, v in r[field].items() if k != ignore} for r in (off, on))
        if left != right:
            raise ValueError(f"different {field}")
    fields = ("tool", "tokenspeed", "routing_inputs")
    for field in fields + (("runtime", "petit_capacity") if strict else ()):
        if off.get(field) != on.get(field):
            raise ValueError(f"different {field}")
    for left, right in zip(off["results"], on["results"], strict=True):
        for field in ("tokens_per_gpu", "counts", "candidate", "launched", "routing", "pass"):
            if left[field] != right[field]:
                raise ValueError(f"different {field}")
        if len(left["per_rank"]) != 8 or len(right["per_rank"]) != 8:
            raise ValueError("missing rank")
        for rank, (a, b) in enumerate(zip(left["per_rank"], right["per_rank"])):
            where = f"rows={left['tokens_per_gpu']} rank={rank}"
            if strict and a["launched"] != b["launched"]:
                raise ValueError(f"{where}: different launch")
            for v in (a, b):
                check_exact_rank(v, off["args"], left["tokens_per_gpu"], strict, where)
            for field in ("input_sha256", "routed_sha256", "out_sha256", "preshuffle_mode"):
                x, y = (v["shared_expert_check"].get(field) for v in (a, b))
                if not x or x != y:
                    raise ValueError(f"{where}: missing or different {field}")
            if a["check_steps"] != b["check_steps"] or a["timed_inputs_check"] != b["timed_inputs_check"]:
                raise ValueError(f"{where}: different reference checks")


def counts_columns(record: dict) -> dict:
    """--routing counts runs: the recorded layer, the step kind drawn and the SHA-256 of the --placement plan
    ("none" without one), so range_compare.py can key a layer's load across placements (summarize --key
    count_layer,count_kind,mode,tokens_per_gpu --where placement_sha256=SHA); '' for other routings."""
    args = record["args"]
    if args.get("routing") != "counts":
        return {"count_layer": "", "count_kind": "", "placement_sha256": ""}
    plan = (record.get("routing_inputs") or {}).get("placement") or {}
    return {"count_layer": args.get("count_layer"), "count_kind": args.get("count_kind") or "all",
            "placement_sha256": next(iter(plan.values()), "none") if args.get("placement") else "none"}


def rank_spread(per_rank: list) -> float | str:
    """Slowest over fastest rank's median time of one repetition ('' when a rank has none)."""
    return max(per_rank) / min(per_rank) if per_rank and min(per_rank) > 0 else ""


def expert_columns(result: dict) -> dict:
    d = result.get("routing", {}).get("distinct_local_experts")
    if d is None:
        return {"distinct_local_experts": "", "distinct_local_experts_max": ""}
    return {"distinct_local_experts": " ".join(str(v) for v in d), "distinct_local_experts_max": max(d)}


def stage_columns(stages: dict | None, k: int) -> dict:
    """Repetition k of one mode's --stages result as CSV columns (max over ranks; '' without --stages)."""
    keys = [f"{s}_ms" for s in STAGES] + ["marked_call_ms", "marker_cost_ms"] + \
        [f"{s}_net_ms" for s in STAGES] + ["stage_sum_net_ms", "closure_ratio"]
    if not stages:
        return {key: "" for key in keys}
    c = stages["closure_per_repetition"][k]["max_over_ranks"]
    out = {f"{s}_ms": c["stage_raw_ms"][s] for s in STAGES}
    out.update({f"{s}_net_ms": c["stage_net_ms"][s] for s in STAGES})
    out.update({"marked_call_ms": c["marked_call_ms"], "marker_cost_ms": c["marker_cost_ms"],
                "stage_sum_net_ms": c["stage_sum_net_ms"], "closure_ratio": c["closure_ratio"]})
    return out


def distinct_local_experts(load: list, ws: int) -> list[int]:
    """Per destination rank: distinct experts of its local range (experts // ws each) with any route."""
    local = len(load) // ws
    return [sum(1 for c in load[r * local:(r + 1) * local] if c) for r in range(ws)]


def stage_split(names: list[str], t: list[float], layers: int) -> list[dict]:
    """Per layer, the STAGES (ms) from one call's timing points: names[i] is 'LAYER:MARK' (step_timing.mark)
    or 'MARK', t[i] its time (ms, any common origin). Every layer 0..layers-1 must hold STAGE_MARKS once."""
    at: dict[int, dict[str, float]] = {}
    for name, v in zip(names, t):
        layer, _, mark = name.rpartition(":")
        layer = int(layer) if layer else 0
        if mark in at.setdefault(layer, {}):
            raise ValueError(f"timing point {name} recorded twice")
        at[layer][mark] = v
    out = []
    for layer in range(layers):
        got = at.get(layer, {})
        missing = [m for m in STAGE_MARKS if m not in got]
        if missing:
            raise ValueError(f"layer {layer}: timing points {missing} not recorded")
        ts = [got[m] for m in STAGE_MARKS]
        out.append({s: ts[i + 1] - ts[i] for i, s in enumerate(STAGES)})
    return out


def mean_stages(per_layer: list[dict]) -> dict:
    """Per-call stage times of one replay or eager block of N layers: the mean over layers."""
    return {s: sum(d[s] for d in per_layer) / len(per_layer) for s in STAGES}


def stage_closure(raw: dict, unmarked_ms: float, marked_ms: float, marker_ms: float | None = None) -> dict:
    """Stage arithmetic for one rank (or the max over ranks): each stage interval holds one timing point,
    so net = raw - marker cost; the cost is marker_ms (--marker-us) or this run's (marked - unmarked) /
    len(STAGE_MARKS). Closure: the net stage sum against the unmarked whole call."""
    run_cost = (marked_ms - unmarked_ms) / len(STAGE_MARKS)
    cost = run_cost if marker_ms is None else marker_ms
    net = {s: raw[s] - cost for s in STAGES}
    total = sum(net.values())
    return {"stage_raw_ms": dict(raw), "stage_net_ms": net, "unmarked_call_ms": unmarked_ms,
            "marked_call_ms": marked_ms, "marker_cost_run_ms": run_cost, "marker_cost_ms": cost,
            "marker_cost_source": "run" if marker_ms is None else "--marker-us",
            "stage_sum_raw_ms": sum(raw.values()), "stage_sum_net_ms": total,
            "closure_gap_ms": unmarked_ms - total,
            "closure_ratio": total / unmarked_ms if unmarked_ms else float("nan")}


def repetition_closure(stage_reps: dict, unmarked_rep: dict, marked_rep: dict, marker_ms: float | None) -> dict:
    """stage_closure of one repetition, per rank and on the max-over-ranks medians (from reduce_repetition)."""
    ranks = len(unmarked_rep["per_rank_median_ms"])
    per_rank = [stage_closure({s: stage_reps[s]["per_rank_median_ms"][k] for s in STAGES},
                              unmarked_rep["per_rank_median_ms"][k], marked_rep["per_rank_median_ms"][k],
                              marker_ms) for k in range(ranks)]
    mx = stage_closure({s: stage_reps[s]["max_over_ranks_median_ms"] for s in STAGES},
                       unmarked_rep["max_over_ranks_median_ms"], marked_rep["max_over_ranks_median_ms"], marker_ms)
    return {"per_rank": per_rank, "max_over_ranks": mx}


def step_timing_source(diff_text: str) -> str:
    """The step-timing owner's marker writer (STEP_TIMING_REL), a new file in instrumentation.diff."""
    lines, inside = [], False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            if inside:
                break
            inside = line.endswith(f" b/{STEP_TIMING_REL}")
            continue
        if inside and line.startswith("+") and not line.startswith("+++"):
            lines.append(line[1:])
    if not lines:
        raise RuntimeError(f"{STEP_TIMING_REL} not found in the step-timing diff")
    return "\n".join(lines) + "\n"


def load_step_timing(out_dir: str):
    """Load the marker writer enabled (every replay harvested), its records kept in memory (module.RECORDS)."""
    env = {"TS_STEP_TIMING": "1", "TS_STEP_TIMING_DIR": out_dir, "TS_STEP_TIMING_EVERY": "1",
           "TS_STEP_TIMING_MAX_RECORDS": str(10 ** 9), "TS_STEP_TIMING_LAYER_STRIDE": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        source = step_timing_source(STEP_TIMING_DIFF.read_text())
        module = types.ModuleType("petit_layer_step_timing")
        exec(compile(source, f"{STEP_TIMING_DIFF}:{STEP_TIMING_REL}", "exec"), module.__dict__)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    module.RECORDS = []
    module._write = module.RECORDS.append  # keep the records here instead of a JSONL file
    module.SOURCE_SHA256 = hashlib.sha256(source.encode()).hexdigest()
    return module


def harvest_sampled(step_timing) -> None:
    """Write every pending sampled replay's record of the marker writer (load_step_timing), waiting for its events,
    the last one included. The writer's own _harvest() keeps the last sampled replay (its open step waits for the
    next replay's begin event), so a loop that only calls _harvest() lost its last sample, and harvested each
    earlier one after the next replay had re-recorded its timing points."""
    step_timing._S.open_step = None
    step_timing._harvest(block=True)


def sample_marked_replays(step_timing, graph, iters: int) -> list[dict]:
    """--stages graph: ``iters`` sampled replays of a marked graph; their step records, oldest first.

    Before each, the previous sample is read (a host sync: every replay re-records its timing points), then one
    unsampled replay, so that the collective realigns the ranks and the sampled replay starts behind it on a busy
    queue, as in the unmarked loop; the last sample is read after the loop. Clears step_timing.RECORDS."""
    for _ in range(iters):
        harvest_sampled(step_timing)
        graph.replay()
        token = step_timing.before_replay(graph)
        graph.replay()
        step_timing.after_replay(token)
    harvest_sampled(step_timing)
    steps = [r for r in step_timing.RECORDS if r.get("type") == "step"]
    del step_timing.RECORDS[:]
    return steps


class Stages:
    """--stages: the timing-point hook (None: off) the launch wrappers and marked calls call."""
    mark = None


class _MarkedLaunch:
    """A Petit launch object whose launch kernel[grid](...) first records a timing point (and after it,
    for Combine); warmup (compile only) and every other attribute pass through unchanged."""

    def __init__(self, kernel, before: str, after: str | tuple | None = None):
        # after: one timing point, or a tuple of them recorded in order (a fused launch's stages)
        self._kernel, self._before, self._after = kernel, before, after

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def call(*args, **kwargs):
            if Stages.mark is not None:
                Stages.mark(self._before)
            out = launch(*args, **kwargs)
            if self._after is not None and Stages.mark is not None:
                for name in (self._after,) if isinstance(self._after, str) else self._after:
                    Stages.mark(name)
            return out
        return call

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def install_stage_marks() -> None:
    """Wrap the three launch objects mega_moe.MegaMoESolutionAdapter.Invoke looks up per call."""
    import lib.moe.rocm.mega_moe as package
    # lib.moe.rocm.mega_moe is a package whose __getattr__ forwards to the sibling mega_moe.py, loaded as its
    # own module; Invoke resolves the launch objects in that module's globals, so patch them there.
    mega_moe = sys.modules[package.MegaMoESolutionAdapter.__module__]
    for name, before, after in (("MegaMoEStage1", "petit.s1", None), ("MegaMoEStage2", "petit.s2", None),
                                # stage 1 with the prompt rows' early stage two (TOKENSPEED_PETIT_PROMPT_EARLY_STAGE2),
                                # in a TokenSpeed that has it: s1 holds the stage-two tickets it runs, s2 the rest
                                ("MegaMoEStage1Early", "petit.s1", None),
                                # stage 1 with stage 2 inside (TOKENSPEED_PETIT_FUSED_STAGE2), in a TokenSpeed that
                                # has it: s1 is the fused launch and s2 holds only the marks between it and Combine;
                                # with the combine inside too (TOKENSPEED_PETIT_FUSED_COMBINE) s1 is the whole layer
                                # and s2 and comb hold only marks
                                ("MegaMoEStage12", "petit.s1", "petit.s2"),
                                ("MegaMoEStage12Combine", "petit.s1", ("petit.s2", "petit.comb", "petit.comb_end")),
                                ("MegaMoECombine", "petit.comb", "petit.comb_end"),
                                # the fused-post combine (--post fused-*), in a TokenSpeed that has it
                                ("MegaMoECombineResidual", "petit.comb", "petit.comb_end")):
        kernel = getattr(mega_moe, name, None)
        if kernel is not None and not isinstance(kernel, _MarkedLaunch):
            setattr(mega_moe, name, _MarkedLaunch(kernel, before, after))


class EagerMarks:
    """Eager timing points: a torch.cuda.Event per point, names as step_timing writes them."""

    def __init__(self):
        self.layer, self.names, self.events = 0, [], []

    def mark(self, name: str, layer: int | None = None) -> None:
        import torch
        if layer is not None:
            self.layer = layer
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        self.names.append(f"{self.layer}:{name}")
        self.events.append(ev)

    def times(self) -> list[float]:
        return [self.events[0].elapsed_time(e) for e in self.events]


def write_rows_csv(out: str, inputs: list[str]) -> int:
    rows = [row for path in inputs for row in record_rows(json.loads(Path(path).read_text()), path)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def check_tokens(tokens: list[int], capacity: int = PETIT_MAX_TOKENS_PER_RANK) -> list[int]:
    bad = [t for t in tokens if t < 0 or t > capacity]
    if bad:
        raise ValueError(
            f"tokens per GPU {bad} outside 0..{capacity}: Petit's per-rank capacity is "
            f"MegaMoeConfig.max_tokens_per_rank={capacity} (default 1024, tokenspeed_kernel/thirdparty/gluon_petit/"
            "petit_kernel/__init__.py:251; raise it with --capacity at a TokenSpeed that reads "
            "plan['gluon_petit_max_tokens_per_rank'] or, upstream #4071 on, plan['persistent_max_num_tokens_per_gpu'])")
    return tokens


# The plan field that sizes Petit's workspace from upstream TokenSpeed #4071 (a04b9012) on, where every
# Petit plan carries it (the test's _make_plan sets it to the largest capacity).
PERSISTENT_CAPACITY_FIELD = "persistent_max_num_tokens_per_gpu"


def apply_capacity(plan: dict, capacity: int) -> dict:
    """--capacity: the server's per-rank capacity in the MoE plan, as the runtime sets it: the plan's
    persistent_max_num_tokens_per_gpu when it has one (upstream #4071 on), else gluon_petit_max_tokens_per_rank
    (python/tokenspeed/runtime/layers/moe/expert.py at TokenSpeed 46671ec2); 1024 leaves the plan as is."""
    if capacity != PETIT_MAX_TOKENS_PER_RANK:
        field = PERSISTENT_CAPACITY_FIELD if PERSISTENT_CAPACITY_FIELD in plan else "gluon_petit_max_tokens_per_rank"
        plan[field] = capacity
    return plan


def petit_state_capacity(layer, plan: dict, device) -> int | None:
    """The per-rank capacity the Petit layer was built with: the workspace's MegaMoeConfig.max_tokens_per_rank
    for a plan with persistent_max_num_tokens_per_gpu (upstream #4071 on), else the layer state's field."""
    state = getattr(layer, "_moe_backend_state", None)
    if PERSISTENT_CAPACITY_FIELD in plan:
        from tokenspeed_kernel.ops.moe import gluon
        return gluon._get_workspace(device, state.profile).config.max_tokens_per_rank
    return getattr(state, "max_tokens_per_rank", None)


def candidate_names(text: str | None, experts: int) -> list[str] | None:
    """--candidates: None (Petit's own choice), 'all', or a comma list of GEOMETRY/TILE names.

    kProducerBlocks = min(producer blocks, experts), so with 128 or fewer experts cta192 is cta128
    and is left out of 'all'.
    """
    if text is None:
        return None
    geometries = [g for g in GEOMETRIES if not (experts <= 128 and g == "cta192")]
    valid = [f"{g}/{t}" for g in geometries for t in STAGE1_TILES]
    if text == "all":
        return valid
    names = text.split(",")
    unknown = [n for n in names if n not in valid]
    if unknown:
        raise ValueError(f"unknown candidates {unknown}; valid: {', '.join(valid)}")
    return names


def expected_launch(name: str, experts: int, stage2: str | None = None) -> tuple:
    geometry, tile = name.split("/")
    return (min(PRODUCER_BLOCKS[geometry], experts), *STAGE1_TILES[tile]) + \
        (("s2n128",) if stage2 == "n128" else ())


def stage2_kwargs(kwargs: dict, stage2: str | None, accepts: bool) -> dict:
    """--stage2-tile applied to one Kernels call's keyword arguments: None passes Petit's choice through,
    'n256' drops stage2_n128, 'n128' sets it (an error when this TokenSpeed's Kernels has no stage2_n128)."""
    out = dict(kwargs)
    if stage2 is None:
        return out
    if stage2 == "n256":
        out.pop("stage2_n128", None)
        return out
    if not accepts:
        raise RuntimeError("--stage2-tile n128: this TokenSpeed's MegaMoESolutionAdapter.Kernels has no "
                           "stage2_n128 argument (TOKENSPEED_PETIT_STAGE2_N128, not in this tree)")
    out["stage2_n128"] = True
    return out


# Arguments of MegaMoESolutionAdapter.Kernels that choose a tile or the combine, not a decode mode; every other
# argument a call passes truthy is a decode mode the launch took (DECODE_MODES_RULE): fuse_stage2 (MegaMoEStage12
# instead of MegaMoEStage1 + MegaMoEStage2), split_hot_experts, pipelined_dispatch, compute_inter=<columns>
# (TokenSpeed users/jerryyin/petit-decode-modes ed1e16ac), and on the rebuild branch's 42a01f71 also share_w2,
# weight_policy and input_bf16 (TOKENSPEED_PETIT_FUSED_QUANT). TOKENSPEED_PETIT_DIRECT_ROUTES (42a01f71) is
# decided before Kernels and is not seen here.
KERNEL_BASE_ARGS = ("self", "external", "m64", "w8", "reduce_routes", "n128", "stage2_n128")


def decode_modes(signature: inspect.Signature, args: tuple, kwargs: dict) -> tuple:
    """The decode modes one Kernels call took: its truthy arguments outside KERNEL_BASE_ARGS, bound by Kernels'
    own signature (positional on ed1e16ac, keywords on 42a01f71), in signature order; ``name`` for True, else
    ``name=value``. () for an older Petit whose Kernels has no mode arguments."""
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    items = []
    for name, value in bound.arguments.items():
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        items += list(value.items()) if kind is inspect.Parameter.VAR_KEYWORD else [(name, value)]
    return tuple(n if v is True else f"{n}={v}" for n, v in items if n not in KERNEL_BASE_ARGS and v)


def decode_modes_label(sets) -> str:
    """The distinct mode sets of a token count's launches, ' ' between sets and '+' within one; a set without
    modes is 'none' (the old kernels); '' when nothing was recorded (a JSON from before decode_modes)."""
    return " ".join("+".join(t) or "none" for t in sorted({tuple(t) for t in sets}))


class Forcing:
    """The forced candidate (None: Petit's own choice), the (producer blocks, m64, w8) launched and the decode
    modes the launches took (decode_modes per Kernels call)."""
    candidate: str | None = None
    stage2: str | None = None  # --stage2-tile: None (Petit's choice), 'n256' or 'n128'
    launched: set = set()
    modes: set = set()
    kernel_args: list = []  # the Kernels parameters of this TokenSpeed (recorded in the JSON)


def install_forcing(*, fused_prompt: bool | None = None) -> None:
    """Patch Petit's two per-call choices in this process; with Forcing.candidate None they pass through."""
    from tokenspeed_kernel.thirdparty.gluon_petit import load_petit_kernel
    petit = load_petit_kernel()
    import lib.moe.rocm.mega_moe as mega_moe  # importable once load_petit_kernel() set up Petit's root

    select, kernels = petit._select_mega_moe_producer_geometry, mega_moe.MegaMoESolutionAdapter.Kernels
    signature = inspect.signature(kernels)
    accepts_stage2 = "stage2_n128" in signature.parameters
    Forcing.kernel_args = list(signature.parameters)

    def forced_select(num_experts, activation_function, num_tokens):
        if Forcing.candidate is None:
            return select(num_experts, activation_function, num_tokens)
        return petit._MegaMoeProducerGeometry[Forcing.candidate.split("/")[0]]

    def forced_kernels(self, external, m64, w8, *rest, **kwargs):
        # *rest / **kwargs: later Petit adds arguments (reduce_routes; n128 with TOKENSPEED_PETIT_STAGE1_N128)
        if Forcing.candidate is not None:
            m64, w8 = STAGE1_TILES[Forcing.candidate.split("/")[1]]
            kwargs.pop("n128", None)  # a forced tile is the tile named by the candidate
        kwargs = stage2_kwargs(kwargs, Forcing.stage2, accepts_stage2)
        # Invoke can bypass the selector for a different input layout. Check the actual kernel request.
        if fused_prompt is not None and (kwargs.get("fused_prompt", False) is not fused_prompt
                                         or not kwargs.get("route_i8") or kwargs.get("ready_tiles")
                                         or kwargs.get("share_input")):
            raise ValueError(f"kernel request does not match fused prompt experiment (expected {fused_prompt})")
        Forcing.launched.add((self.Config.kProducerBlocks, m64, w8) + (("n128",) if kwargs.get("n128") else ())
                             + (("s2n128",) if kwargs.get("stage2_n128") else ()))
        Forcing.modes.add(decode_modes(signature, (self, external, m64, w8, *rest), kwargs))
        return kernels(self, external, m64, w8, *rest, **kwargs)

    petit._select_mega_moe_producer_geometry = forced_select
    mega_moe.MegaMoESolutionAdapter.Kernels = forced_kernels


def force_decode_modes(forced: dict, ts_src) -> None:
    """--force-decode-mode in this process (every rank, before the layer's weights, the warm-up and the first call):
    kDecodeModesForced[MODE] = ROWS on the module that defines MegaMoESolutionAdapter (lib.moe.rocm.mega_moe is a
    package forwarding to its sibling mega_moe.py, loaded as its own module); a tree without the hook exits
    (DECODE_MODES_FORCED_RULE). Nothing is imported for an empty ``forced``."""
    if not forced:
        return
    from tokenspeed_kernel.thirdparty.gluon_petit import load_petit_kernel
    load_petit_kernel()
    import lib.moe.rocm.mega_moe as package
    compile_check.force_decode_modes(sys.modules[package.MegaMoESolutionAdapter.__module__], forced, ts_src)


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ts-src", default=os.environ.get("TS_SRC"), help="TokenSpeed checkout (default $TS_SRC)")
    ap.add_argument("--profile", required=True,
                    help="a profile of the test's _PROFILES (e.g. dsv41_flash, dsv41_flash_dspark)")
    ap.add_argument("--tokens", required=True,
                    help="tokens per GPU, comma list (README: the counts serving gives a MoE)")
    ap.add_argument("--active-ranks", type=int, default=None,
                    help="ranks 0..N-1 get the tokens, the others 0 (an idle DP rank's eager IDLE forward "
                         "enters Petit with 0 tokens, e.g. a 1024-token prefill chunk on one rank: "
                         "--active-ranks 1); default: all ranks")
    ap.add_argument("--warmup", type=int, default=10, help="untimed calls per mode and token count")
    ap.add_argument("--iters", type=int, default=50, help="timed calls per repetition")
    ap.add_argument("--reps", type=int, default=3, help="timed repetitions (>= 3)")
    ap.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    ap.add_argument("--routing", choices=("test", "uniform", "skew", "counts", *DESTINATIONS), default="test",
                    help="timed routing: the test's _routing (balanced over destination ranks, rank offset "
                         "+seed), uniform random distinct experts per token (seeded), skew: expert i of a "
                         "fixed global permutation drawn with weight (i+1)^-S (--skew), the same hot experts "
                         "on every rank, or counts: expert e drawn with weight its recorded routes in layer "
                         "--count-layer of --counts. dest1/dest4/dest6: six physical slots on 1/4/6 ranks "
                         "(EP8 dsv41_flash_r32, full rotation 208 rows, optional counts pair for provenance only)")
    ap.add_argument("--route-summary", action="store_true",
                    help="print the EP8 route draw on CPU instead of running the layer (no --out)")
    ap.add_argument("--reference", choices=("bf16", "route-i8"), default="bf16",
                    help="sparse reference: distributed test (bf16), or exact weighted 8-bit returns "
                         "with BF16 diagnostics (route-i8, EP8 Flash prompt rows only). Does not change dispatch "
                         "or provide a reference for random timed weights")
    ap.add_argument("--exact-io", action="store_true",
                    help="check the fork's timed inputs, routed and added output bytes outside timing, "
                         "for --compare-exact (EP8 dsv41_flash_r32, --shared-expert fork)")
    ap.add_argument("--check-only", action="store_true",
                    help="run --exact-io checks including capture and replay without timing repetitions "
                         "or stage marks (even when the runner adds --stages)")
    ap.epilog = "EXPERIMENT: use --joint decode --help for matched checkpoint arms and --read-joint for results."
    ap.add_argument("--common-prompt", action="store_true",
                    help="EXPERIMENT: matched off/local/common EP8 vectors and two placements (README)")
    ap.add_argument("--common-check", metavar="CHECK.json",
                    help="match each --common-prompt case to its prior precheck before measurement")
    ap.add_argument("--diagnostic", "--common-diagnostic", action="store_true",
                    help="separate marked --common-prompt run without timing repetitions")
    ap.add_argument("--unmarked-only", action="store_true",
                    help="time only the original whole call even when the runner adds --stages")
    ap.add_argument("--skew", type=float, default=0.5, help="exponent S of --routing skew")
    ap.add_argument("--counts", nargs="+", default=None,
                    help="with --routing counts: TokenSpeed expert load records (*.expert-load.pt of the "
                         "EXPERT_LOAD profile, or directories of them; every rank's, summed)")
    ap.add_argument("--count-layer", type=int, default=None,
                    help="with --routing counts: the MoE layer whose recorded load is drawn")
    ap.add_argument("--count-kind", choices=COUNT_KINDS, default="all",
                    help="with --routing counts: the step kind whose recorded load is drawn, from records split "
                         "by step kind (logical_count_by_step_kind, TokenSpeed's recorder without "
                         "--enable-eplb): decode (decode-only steps) or prefill (steps carrying prefill); all "
                         "(default) draws the records' total")
    ap.add_argument("--placement", default=None,
                    help="with --routing counts: a .pt holding a physical_to_logical_map [layers, slots] "
                         "(tokenspeed expert-placement --out); each drawn expert is routed to the slot holding "
                         "it in --count-layer, as the served router does. A permutation has the profile's "
                         "experts as slots; a plan with redundant experts (--redundant-experts R) has more "
                         "slots than the records' experts and needs a --profile with that many (e.g. "
                         "dsv41_flash_r32, 416), each drawn route then taking one replica by --replica-dispatch")
    ap.add_argument("--replica-dispatch", choices=REPLICA_DISPATCHES, default="hash",
                    help="with a replicated --placement, how a route picks a replica, by TokenSpeed's own "
                         "function in --ts-src: hash (default) = dispatch_topk_ids_hashed, vLLM's per-route "
                         "hash salted by (--count-layer, rank), which Gluon Petit serves with redundant "
                         "experts; static = the static all-to-all map (compute_logical_to_rank_dispatch_"
                         "physical_map: a rank's routes of an expert all go to its own replica, else the "
                         "node's first); row = main's live per-row hash under --enable-eplb (row_hash_columns: "
                         "((row + rank) x 2654435769) mod 2^32 mod copies, one column a token row)")
    ap.add_argument("--switch-to", default=None, metavar="PLAN2",
                    help="time main's live rebalancing move on the layer (switch_run): capture the graph at "
                         "--placement behind main's per-row dispatch over the placement's device tables, move the "
                         "slots to PLAN2 and back --reps times with ExpertLocationUpdater over the EP group (each "
                         "move's P2P, local copies and bytes, per rank), replaying after each and checking the "
                         "output and the slot bytes against a layer built at the target plan, bit for bit. Needs "
                         "--routing counts, --placement, --replica-dispatch row and --mode graph, and a TokenSpeed "
                         "with the updater and --slot-accessor (refused otherwise, switch_refusals)")
    ap.add_argument("--slot-accessor", default=SLOT_ACCESSOR, metavar="MODULE:FUNCTION",
                    help=f"with --switch-to: TokenSpeed's function returning a Petit layer's slot tensors, the "
                         f"mover's weights (default {SLOT_ACCESSOR})")
    ap.add_argument("--stage2-tile", choices=STAGE2_TILES, default="petit",
                    help="force stage 2's tile: n256 or n128 (needs a TokenSpeed whose "
                         "MegaMoESolutionAdapter.Kernels takes stage2_n128); petit keeps Petit's own")
    ap.add_argument("--candidates", default=None,
                    help="force Petit's launch: 'all' or comma list of GEOMETRY/TILE (cta56..cta192 / m32, "
                         "m64w4, m64w8); default: time Petit's own choice and record it")
    ap.add_argument("--layers", type=int, default=1,
                    help="calls per timed graph replay or eager block, on that many layers (time / N)")
    ap.add_argument("--weights", choices=WEIGHT_MODES, default="test",
                    help="timed layers' weights: the test's sparse exact-oracle weights, distinct random "
                         "MXFP4 codes per layer (no reference for the timed inputs), or same: the test's layer "
                         "itself for every one of the --layers calls (one set of weights, built once; a graph "
                         "of N calls, e.g. N forks of --shared-expert, without N layers' weights and setup)")
    ap.add_argument("--seed", type=int, default=0, help="routing seed (see --routing)")
    ap.add_argument("--capacity", type=int, default=PETIT_MAX_TOKENS_PER_RANK,
                    help="Petit's per-rank token capacity: set as plan['persistent_max_num_tokens_per_gpu'] "
                         "(upstream TokenSpeed #4071 and later; checked against the workspace's "
                         "MegaMoeConfig) or, without that field, plan['gluon_petit_max_tokens_per_rank'] "
                         "(what the server passes from ServerArgs.gluon_petit_max_tokens_per_rank(), "
                         "TokenSpeed 46671ec2 and later; checked against the layer state) when not 1024; "
                         "--tokens may go up to it (default 1024: the plan is unchanged)")
    ap.add_argument("--stages", action="store_true",
                    help="also split each call into prep, s1, s2, comb, post (eager: events; graph: the "
                         "step-timing marker writer on a second, marked graph); per rank, max over ranks, "
                         "net of the marker cost, with closure against the unmarked whole call")
    ap.add_argument("--marker-us", type=float, default=None,
                    help="with --stages: per-timing-point cost in us (profiling/graph_event_smoke.py); "
                         "default: this run's (marked - unmarked) / 6")
    ap.add_argument("--post", choices=POST_MODES, default="none",
                    help="the model's op after Petit's call, timed as the post stage (see post_geometry): "
                         "none; add = DP4's torch.add(routed, shared, out=out); copy-add = tp4ep4-petit's "
                         "out.copy_(shared) then out[start:end].add_(routed) over the replicated rows")
    ap.add_argument("--shared-expert", choices=SHARED_EXPERT_MODES, default="none",
                    help="DeepSeek V4.1 Flash's MXFP8 shared expert beside each timed call (see with_shared_expert): "
                         "none; fork = on an auxiliary stream forked before Petit's call and joined before "
                         "torch.add(routed, shared), as DeepseekV4MoE.forward_normal's early fork (TokenSpeed's "
                         "StreamFork, forked in HIP graphs too); fork-join-main = fork with the call issued "
                         "before the branch under graph capture (the branch still from the fork point), as "
                         "forward_normal with the branch issued after Petit (r2-join's first form, measured "
                         "slower); fork-before-router = the scope opened before --router-standin's router, the "
                         "router, then the branch, then the call, eager and captured, as forward_normal with "
                         "TOKENSPEED_DSV41_SHARED_JOIN_MAIN=1 (implies --router-standin); fork-after-topk = "
                         "fork-before-router with the shared expert's input quantized in a first branch at the fork "
                         "(its gate/up linear's quantize_input_rows, where the tree has it) and the shared expert "
                         "on those rows in a second branch issued after the call, waiting for an event recorded "
                         "after the router, as forward_normal with TOKENSPEED_DSV41_SHARED_AFTER_TOPK=1 (implies "
                         "--router-standin); "
                         "serial = after the call on the same stream "
                         "(vLLM's placement). TokenSpeed's GatedMLP with the model's MXFP8 config, random weights "
                         "per timed layer; dsv41_flash and dsv41_flash_r32 (its placed form) only, not with --post; "
                         "the JSON's shared_expert_check records each rank's out_sha256, the replay's routed + "
                         "shared rows, to compare two trees' outputs bit for bit")
    ap.add_argument("--hops", action="store_true",
                    help="per-hop trace (TokenSpeed TOKENSPEED_PETIT_TRACE=1, set by this flag): after the timed "
                         "replays, one traced replay between two clock pings; writes a hops section per result")
    ap.add_argument("--hop-clock-mhz", type=float, default=petit_hops.NOMINAL_CLOCK_MHZ,
                    help="s_memrealtime rate (default 100 MHz on gfx942/gfx950); the JSON records a host check")
    ap.add_argument("--router-standin", action="store_true",
                    help="--shared-expert: a stand-in for the model's router before each call on the calling stream "
                         "(BF16 gate GEMM hidden -> 384 and a top-6, output unused; router_standin), before the fork "
                         "as the model's top-k (inside it with fork-before-router, which implies it)")
    ap.add_argument("--traced-exit", action="store_true",
                    help="end every rank with the C library's exit() instead of os._exit, so a tracer's atexit "
                         "finalizer runs (rocprofv3 under profiling/prof.sh trace writes no trace after os._exit); "
                         "the interpreter's teardown is still skipped")
    ap.add_argument("--force-decode-mode", action="append", default=None, metavar="MODE=ROWS",
                    help="force Gluon Petit's decode mode MODE (fused_stage2, logical_inter, pipelined_dispatch, "
                         "split_hot_experts) on for calls of 1..ROWS rows a rank, 0 off, through the tree's "
                         "kDecodeModesForced hook, set in every rank before the warm-up and the first call "
                         "(repeatable; DECODE_MODES_FORCED_RULE); a tree without the hook (TokenSpeed ed1e16ac and "
                         "earlier) is refused: force TOKENSPEED_PETIT_<MODE>=N there. Recorded as "
                         "forced_decode_modes in the JSON and --rows")
    ap.add_argument("--out", help="output JSON (written by rank 0)")
    a = ap.parse_args(argv)
    try:
        a.forced_decode_modes = compile_check.parse_forced_decode_modes(a.force_decode_mode)
    except ValueError as error:
        ap.error(str(error))
    if a.common_check and (not a.common_prompt or a.check_only or a.route_summary):
        ap.error("--common-check requires a common timing or diagnostic run")
    if a.diagnostic and not a.common_prompt:
        ap.error("--diagnostic needs --common-prompt")
    if a.check_only and (not a.exact_io or a.hops or a.weights == "random"):
        ap.error("--check-only needs --exact-io with a timed-input reference and no --hops")
    if a.check_only or a.unmarked_only:
        a.stages = False
    if a.hops and (a.mode != "graph" or a.candidates is not None):
        ap.error("--hops needs --mode graph and no --candidates")
    if a.capacity < 1 or a.capacity % 32:
        ap.error("--capacity must be a positive multiple of 32 (Petit rounds capacities to 32-row blocks)")
    if a.route_summary:
        if a.routing not in (*DESTINATIONS, "counts") or a.switch_to or (a.exact_io and not a.common_prompt) or a.out:
            ap.error("--route-summary needs dest1/dest4/dest6 or counts, without --out, --switch-to or --exact-io")
    elif not a.out:
        ap.error("--out is required")
    if (a.routing in DESTINATIONS or a.route_summary or a.exact_io) and (
            a.profile != "dsv41_flash_r32" or a.active_ranks not in (None, 8)):
        ap.error("destination controls, --route-summary and --exact-io need dsv41_flash_r32 with eight active ranks")
    if a.reference == "route-i8":
        if a.profile not in SHARED_EXPERT_PROFILES or a.active_ranks not in (None, 8):
            ap.error("--reference route-i8 needs dsv41_flash or dsv41_flash_r32 with eight active ranks")
        if ((a.route_summary and not a.common_prompt) or a.switch_to or a.candidates
                or a.stage2_tile != "petit" or a.post != "none"):
            ap.error("--reference route-i8 needs the layer check with Petit's own tiles and no --post")
    if a.exact_io and a.shared_expert != "fork":
        ap.error("--exact-io needs --shared-expert fork")
    if (not a.route_summary or a.common_prompt) and not a.ts_src:
        ap.error("--ts-src (or $TS_SRC) is required")
    if a.reps < 3:
        ap.error("--reps must be >= 3")
    if a.iters < 1 or a.warmup < 1:
        ap.error("--iters and --warmup must be >= 1 (warmup excludes the JIT-compiling first call)")
    if a.active_ranks is not None and a.active_ranks < 1:
        ap.error("--active-ranks must be >= 1")
    if a.layers < 1:
        ap.error("--layers must be >= 1")
    if a.routing in DESTINATIONS:
        if (a.counts is None) != (a.count_layer is None):
            ap.error("destination controls take --counts and --count-layer together or neither")
    elif (a.routing == "counts") != (a.counts is not None) or (a.routing == "counts") != (a.count_layer is not None):
        ap.error("--routing counts needs --counts and --count-layer (also accepted together for dest1/dest4/dest6)")
    if a.placement is not None and a.routing != "counts":
        ap.error("--placement needs --routing counts")
    if a.replica_dispatch != "hash" and a.placement is None:
        ap.error("--replica-dispatch needs a --placement (with redundant experts)")
    if a.count_kind != "all" and a.routing != "counts":
        ap.error("--count-kind needs --routing counts")
    if a.switch_to is not None:
        if a.placement is None or a.replica_dispatch != "row" or a.mode != "graph":
            ap.error("--switch-to needs --routing counts, --placement, --replica-dispatch row (main's live dispatch, "
                     "which reads the tables a rebalance rewrites) and --mode graph")
        if a.stages or a.hops or a.shared_expert != "none" or a.post != "none" or a.candidates is not None:
            ap.error("--switch-to times the move alone: not with --stages, --hops, --shared-expert, --post or "
                     "--candidates")
        if a.ts_src:
            missing = switch_refusals(a.ts_src, a.slot_accessor)
            if missing:
                ap.error(f"--switch-to: TokenSpeed {a.ts_src} lacks " + "; ".join(missing))
    if a.marker_us is not None and (not a.stages or a.marker_us < 0):
        ap.error("--marker-us needs --stages and must be >= 0")
    if a.shared_expert != "none" and a.post != "none":
        ap.error("--shared-expert adds the shared expert itself: not with --post")
    if a.router_standin and a.shared_expert == "none":
        ap.error("--router-standin: only with a --shared-expert chain")
    if a.shared_expert != "none" and a.profile not in SHARED_EXPERT_PROFILES:
        ap.error(f"--shared-expert: the shared expert's geometry is {SHARED_EXPERT_PROFILE}'s (profiles "
                 f"{', '.join(SHARED_EXPERT_PROFILES)}), not {a.profile}'s")
    if a.candidates is not None and a.candidates != "all":
        bad = [n for n in a.candidates.split(",") if n.count("/") != 1 or n.split("/")[0] not in GEOMETRIES
               or n.split("/")[1] not in STAGE1_TILES]
        if bad:
            ap.error(f"--candidates {bad}: use GEOMETRY/TILE with {GEOMETRIES} and {tuple(STAGE1_TILES)}")
    try:
        a.tokens = check_tokens(dist_timing.parse_int_list(a.tokens), a.capacity)
        if a.common_prompt:
            common_settings(vars(a), petit_switches())
            petit_joint.experiment_inputs()
        else:
            del a.common_prompt, a.diagnostic, a.common_check
    except ValueError as error:
        ap.error(str(error))
    return a


POST_MODES = ("none", "add", "copy-add", "fused-add", "fused-copy-add")
WEIGHT_MODES = ("test", "random", "same")


def timed_layer_set(mode: str, layers: int, layer, build):
    """The --layers layers a timed replay calls: the test layer itself (same; test at one layer) or build(i) a
    layer each (test: the test's weights again; random: distinct codes)."""
    if mode == "same" or (mode == "test" and layers == 1):
        return [layer] * layers
    return [build(i) for i in range(layers)]
# fused-*: the same post op folded into Petit's combine through TokenSpeed's gluon.petit_combine_post
# (TOKENSPEED_PETIT_FUSE_POST in the model). Rows carry post=add / copy-add and the label 'post=fused',
# so --project and range_compare compare it against the model's separate post op at the same switches.


def post_geometry(mode: str, counts: list[int], rank: int) -> tuple[int, int]:
    """(rows of the post op's output, first row of this rank's routed rows in it) for --post.
    add (DP4, deepseek_v41_moe.forward_normal): out and shared have this rank's rows, start 0.
    copy-add (tp4ep4-petit, _forward_petit_tp_attention): out and shared hold every rank's rows (the
    replicated T = sum(counts) rows), this rank's routed rows land at sum(counts[:rank]); a 0-row rank
    still copies its shared rows and adds nothing."""
    mode = mode.removeprefix("fused-")
    if mode == "add":
        return counts[rank], 0
    if mode == "copy-add":
        return sum(counts), sum(counts[:rank])
    raise ValueError(f"post mode {mode!r}: use add or copy-add")


def with_post(fn, mode: str, shared, out, start: int, count: int, combine_post=None):
    """fn followed by the model's post op on (shared, out); returns this rank's rows of out, so the
    timed check compares them with Petit's reference. The caller's shared is zeros, which makes the
    post op exact (x + 0 == x) while its kernels are the model's (their time does not depend on values)."""
    import torch
    if mode == "none":
        return fn
    if mode.startswith("fused-"):
        if combine_post is None:
            raise RuntimeError(f"--post {mode}: this TokenSpeed has no gluon.petit_combine_post")

        def fused():
            if mode == "fused-add":  # Combine writes out = bf16(shared + routes)
                with combine_post(shared, out=out):
                    fn()
                return out
            out.copy_(shared)  # the shared partial, then Combine adds this rank's rows in place
            rows = out[start:start + count]
            with combine_post(rows, out=rows):
                fn()
            return rows
        return fused

    def call():
        routed = fn()
        if mode == "add":
            torch.add(routed, shared, out=out)
            return out
        out.copy_(shared)
        out[start:start + count].add_(routed)
        return out[start:start + count]
    return call


SHARED_EXPERT_MODES = ("none", "fork", "fork-join-main", "fork-before-router", "fork-after-topk", "serial")
FORK_MODES = ("fork", "fork-join-main", "fork-before-router", "fork-after-topk")
ROUTER_INSIDE_MODES = ("fork-before-router", "fork-after-topk")  # the router stand-in inside the fork's scope
# --router-standin: DeepSeek V4.1 Flash's router shape (hidden 5120 -> 384 experts, top 6), BF16
ROUTER_STANDIN = (384, 6)
# DeepSeek V4.1 Flash's shared expert (config.json: moe_intermediate_size 2304, n_shared_experts 1, hidden_act
# silu, swiglu_limit 10.0), dense TP1 under Petit's EP (DeepseekV4MoE builds it with mapping.dense).
SHARED_EXPERT_PROFILE = "dsv41_flash"
# Profiles whose layer is DeepSeek V4.1 Flash's target MoE, so the model's shared expert sits beside it:
# dsv41_flash_r32 places the same 384 experts on 416 slots (32 redundant, the served --placement plans), hidden
# 5120 and top-6 as dsv41_flash (the distributed test's _LOGICAL_PROFILE maps it to dsv41_flash).
SHARED_EXPERT_PROFILES = (SHARED_EXPERT_PROFILE, "dsv41_flash_r32")
SHARED_EXPERT_INTERMEDIATE = 2304
SHARED_EXPERT_SWIGLU_LIMIT = 10.0
# The checkpoint's FP8 quantization block (config.json quantization_config); v41_mxfp8_config turns it into the
# model's 1x32 E8M0 MXFP8 linear method, as the model loads it.
SHARED_EXPERT_QUANT = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                       "scale_fmt": "ue8m0"}
SHARED_EXPERT_SCALE_BYTE = 122  # E8M0 2**-5, as test_deepseek_v41_petit_shared_stream.py's weights


SHARED_PRESHUFFLE_RULE = (
    "--shared-expert's MXFP8 weights take the layout the model's own loading leaves them in: after the loader's "
    "process_weights_after_loading, preshuffle_shared_expert runs what DeepseekV41ForCausalLM.post_load_weights runs "
    "last (mode = the tree's dsv41_mxfp8_preshuffle_mode(); unless 'none', the tree's "
    "_preshuffle_mxfp8_weights(module, every_projection=mode == 'all')) on the shared expert's GatedMLP, so under "
    "TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 ('all') its projections are preshuffled in place and their GEMMs take the "
    "preshuffled weight's selection, and at the default ('wo_a', the FP8 wo_a only, which the MLP has not) or '0' "
    "they stay row-major. A tree without the switch or the hook: row-major, mode 'none'. The --shared-expert "
    "check records the mode (shared_expert_check.preshuffle_mode).")


def shared_expert_preshuffle_mode() -> str:
    """The model's dense-weight layout switch as the tree reads it (tokenspeed_kernel.ops.gemm
    dsv41_mxfp8_preshuffle_mode: "all" with TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1), "none" on a tree without it
    (SHARED_PRESHUFFLE_RULE)."""
    try:
        from tokenspeed_kernel.ops.gemm import dsv41_mxfp8_preshuffle_mode
    except ImportError:
        return "none"
    return dsv41_mxfp8_preshuffle_mode()


def build_shared_experts(layers: int, hidden: int, device, rank: int, seed: int = 0, *, load=None) -> list:
    """One TokenSpeed GatedMLP a timed layer, as DeepseekV4MoE builds its shared expert under Petit (dense TP1,
    the model's MXFP8 config, no fusion). Pass load(i, mlp) to load and post-process real weights. Otherwise use
    random FP8 weights and 2**-5 block scales (distinct per layer and rank). Both use the model's final layout
    (preshuffle_shared_expert, SHARED_PRESHUFFLE_RULE)."""
    import torch
    from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
    from tokenspeed.runtime.layers.quantization import Fp8Config
    from tokenspeed.runtime.models.deepseek_v41 import v41_mxfp8_config

    quant = v41_mxfp8_config(Fp8Config.from_config(dict(SHARED_EXPERT_QUANT)))
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    mlps = []
    try:
        for i in range(layers):
            with torch.device(device):
                mlp = GatedMLP.tensor_parallel(
                    hidden_size=hidden, intermediate_size=SHARED_EXPERT_INTERMEDIATE,
                    activation=gated_activation("silu", SHARED_EXPERT_SWIGLU_LIMIT), tp_rank=0, tp_size=1,
                    tp_group=None, reduce_results=False, fusions=(), quant_config=quant,
                    prefix=f"model.layers.{i}.ffn.shared_experts")
            if load is not None:
                load(i, mlp)
            else:
                gen = torch.Generator(device=device).manual_seed(1234 + 1009 * seed + 101 * i + rank)
                for linear in (mlp.gate_up_proj, mlp.down_proj):
                    w = linear.weight
                    w.data.copy_((torch.randn(w.shape, device=device, generator=gen) * 0.5).to(w.dtype))
                    scales = linear.weight_scale_inv.data
                    if scales.element_size() != 1:
                        raise RuntimeError(f"--shared-expert: {scales.dtype} scales, expected E8M0 bytes")
                    scales.view(torch.uint8).fill_(SHARED_EXPERT_SCALE_BYTE)
                    linear.quant_method.process_weights_after_loading(linear)
            preshuffle_shared_expert(mlp)
            mlps.append(mlp)
    finally:
        torch.set_default_dtype(default)
    return mlps


def preshuffle_shared_expert(mlp) -> bool:
    """SHARED_PRESHUFFLE_RULE: the shared expert's MXFP8 weights laid out as the model's post_load_weights leaves
    them, by the same call (deepseek_v41.py _preshuffle_mxfp8_weights(mlp, every_projection=mode == "all") unless
    the mode is "none"): under TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 ("all") (16, 16)-preshuffled in place, so mm runs
    the kernels that read it; at the default ("wo_a", the FP8 wo_a only, which the shared expert has not) or "0", and
    on a TokenSpeed without the switch or the hook, row-major. Returns whether the weights were preshuffled."""
    mode = shared_expert_preshuffle_mode()
    if mode == "none":
        return False
    try:
        from tokenspeed.runtime.models.deepseek_v41 import _preshuffle_mxfp8_weights
    except ImportError:
        return False
    _preshuffle_mxfp8_weights(mlp, every_projection=mode == "all")
    return mode == "all"


def router_standin(hidden: int, device, seed: int = 0):
    """--router-standin: a stand-in for the model's router before Petit's call, on the calling stream: a BF16 gate
    GEMM [rows, hidden] x [hidden, 384] and a top-6 of its logits (DeepSeek V4.1 Flash's router shape). Its output
    is not used: Petit routes by the run's own ids; it only puts the router's kernels where the model issues them."""
    import torch
    experts, top_k = ROUTER_STANDIN
    gen = torch.Generator(device="cpu").manual_seed(seed + 7)
    w = (torch.randn((hidden, experts), generator=gen) * hidden ** -0.5).to(device=device, dtype=torch.bfloat16)

    def route(t):
        return torch.topk(torch.matmul(t, w), top_k, dim=-1)
    return route


def with_shared_expert(fn, mode: str, mlp, x, out, fork=None, router=None, mark=None):
    """fn (one Petit call, returning its routed rows) with the shared expert mlp(x) and the model's
    torch.add(routed, shared, out=out); returns the routed rows, so the test's checks still compare Petit's
    output with its reference (with_shared_expert_check compares out with one stream). fork: TokenSpeed's
    StreamFork (an auxiliary stream), entered as DeepseekV4MoE.forward_normal does for a kernel that overlaps
    the shared expert (scope(enable=True, fork_in_hip_graph=True), the shared expert in fork.branch() before the
    routed call, joined at the scope's end); fork-join-main issues fn before the branch while a graph is captured
    (the branch still forks from the scope's entry), r2-join's first form of TokenSpeed's switch (not committed
    there), and runs as fork eagerly; fork-before-router opens the scope before router(x) (needed: --router-standin's
    stand-in), issues it on the calling stream, then the branch, then fn, eager and captured, as forward_normal with
    TOKENSPEED_DSV41_SHARED_JOIN_MAIN=1 (the router's top-k inside the fork's scope); fork-after-topk opens it so
    too, records an event after router(x), quantizes x in a first branch (mlp.gate_up_proj's quantize_input_rows,
    where the tree has it), issues fn, then the shared expert on those rows in a second branch that waits for the
    event, as forward_normal with TOKENSPEED_DSV41_SHARED_AFTER_TOPK=1; serial runs it after fn on the same stream. router (--router-standin) runs before the scope in the other modes, as the model's top-k before
    its fork. A rank with no rows runs fn alone (the model's _forward_shared_experts returns None) after router."""
    import torch
    if mode == "none":
        return fn
    if mode not in FORK_MODES + ("serial",):
        raise ValueError(f"--shared-expert {mode!r}")
    if mode != "serial" and fork is None:
        raise ValueError(f"--shared-expert {mode} needs a StreamFork")
    if mode in ROUTER_INSIDE_MODES and router is None:
        raise ValueError(f"--shared-expert {mode} needs the router stand-in")
    events = []  # fork-after-topk: each call's event after the router, kept while a captured graph replays it

    def call():
        if router is not None and (mode not in ROUTER_INSIDE_MODES or x.shape[0] == 0):
            router(x)
        if mark:
            mark("router")
        if x.shape[0] == 0:
            result = fn()
            if mark:
                mark("routed")
                mark("join")
            return result
        if mode == "fork-before-router":
            with fork.scope(enable=True, fork_in_hip_graph=True) as f:
                router(x)
                with f.branch():
                    shared = mlp(x)
                routed = fn()
            torch.add(routed, shared, out=out)
            return routed
        if mode == "fork-after-topk":
            proj = getattr(mlp, "gate_up_proj", None)
            quantize = getattr(getattr(proj, "quant_method", None), "quantize_input_rows", None)
            with fork.scope(enable=True, fork_in_hip_graph=True) as f:
                router(x)
                done = torch.cuda.Event()
                done.record()
                events.append(done)
                rows = None
                with f.branch():
                    rows = quantize(proj, x) if quantize is not None else None
                routed = fn()
                with f.branch():
                    torch.cuda.current_stream().wait_event(done)
                    shared = mlp(x) if rows is None else mlp(x, x_fp8=rows)
            torch.add(routed, shared, out=out)
            return routed
        if mode == "serial":
            routed = fn()
            torch.add(routed, mlp(x), out=out)
            return routed
        # fork-join-main: under capture, the call first and the branch after it (still from the scope's entry),
        # r2-join's first form of TOKENSPEED_DSV41_SHARED_JOIN_MAIN; eager keeps the branch first (and without a
        # device, as in the CPU tests under no-gpu-run, nothing is capturing: is_current_stream_capturing raises there)
        branch_last = (mode == "fork-join-main" and torch.cuda.is_available()
                       and torch.cuda.is_current_stream_capturing())
        with fork.scope(enable=True, fork_in_hip_graph=True) as f:
            if not branch_last:
                with f.branch():
                    shared = mlp(x)
                    if mark:
                        mark("down")
            routed = fn()
            if mark:
                mark("routed")
            if branch_last:
                with f.branch():
                    shared = mlp(x)
        if mark:
            mark("join")
        torch.add(routed, shared, out=out)
        return routed
    return call


TIMED_OUT_RULE = (
    "Every result records, per rank, timed_out_sha256: output_digest of what the timed graph's first replay returned "
    "on the timed inputs (the --routing draw, the test's refresh(0) rows, the --weights layers), every timed layer in "
    "order (--post: after the post op; --shared-expert: the routed rows, shared_out_sha256 covers routed + shared), "
    "taken before the eager check; the result's timed_out_sha256 and the --rows column timed_out_sha256 are the "
    "SHA-256 of the ranks' digests in rank order. Two runs (two trees, two switch sets) of the same profile, EP, "
    "seed, routing, weights, --layers and rows give equal digests exactly when every rank's outputs are bit for bit "
    "equal.")


def output_digest(outs) -> str:
    """SHA-256 of tensors' bytes in order (a replay's routed + shared rows of every layer, one rank's): two trees'
    runs with the same seed, routing and weights give the same digest exactly when their outputs are bit-equal."""
    import torch
    h = hashlib.sha256()
    for t in outs:
        h.update(t.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def with_shared_expert_check(fn, mlp, x, out) -> dict:
    """After a call of with_shared_expert's chain: out against fn() + mlp(x) on one stream, bit for bit. fn (a
    collective) runs on every rank, a rank with no rows included."""
    import torch
    routed = fn()
    if x.shape[0] == 0:
        return {"rows": 0, "equals_one_stream": True, "finite": True}
    expected = torch.add(routed, mlp(x))
    return {"rows": int(x.shape[0]), "equals_one_stream": bool(torch.equal(out, expected)),
            "finite": bool(torch.isfinite(out).all())}


def extract_closures(test_source: str) -> str:
    """The test's refresh() and run() closures (from 'def refresh(step):' to 'refresh(0)'), dedented."""
    lines = test_source.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.strip() == "def refresh(step):")
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == "refresh(0)")
    return textwrap.dedent("".join(lines[start:end]))


def test_tolerance(test_source: str) -> dict:
    """atol/rtol of the test's reference assert_close."""
    m = re.search(r"assert_close\(actual, expected, atol=([0-9.e+-]+), rtol=([0-9.e+-]+)\)", test_source)
    if m is None:
        raise RuntimeError("reference tolerance not found in the test source")
    return {"atol": float(m.group(1)), "rtol": float(m.group(2))}


def hop_switch(environ) -> None:
    """--hops: set TOKENSPEED_PETIT_TRACE=1 before TokenSpeed is imported; refuse another value (read at import)."""
    value = environ.get("TOKENSPEED_PETIT_TRACE")
    if value not in (None, "1"):
        raise SystemExit(f"--hops needs TOKENSPEED_PETIT_TRACE=1 (read at TokenSpeed's import); it is {value!r}")
    environ["TOKENSPEED_PETIT_TRACE"] = "1"


def hop_module(module) -> None:
    """Refuse --hops when the imported TokenSpeed does not have (or did not turn on) the trace."""
    if not getattr(module, "kPetitTrace", False) or not hasattr(module, "MegaMoETracePingRun"):
        raise SystemExit("--hops: this TokenSpeed has no TOKENSPEED_PETIT_TRACE instrumentation "
                         "(lib.moe.rocm.mega_moe.kPetitTrace / MegaMoETracePingRun)")


def load_test(ts_src: Path, *, common_prompt=False):
    path = ts_src / TEST_REL
    sys.path.insert(0, str(ts_src / "tokenspeed-kernel" / "test"))  # the test's `from utils import ...`
    spec = importlib.util.spec_from_file_location("petit_distributed_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses with postponed annotations look the module up
    spec.loader.exec_module(module)
    source = path.read_text()
    closures = extract_closures(source)
    if common_prompt:
        closures = common_closures(closures)
    factory = ("def _closures(x, ids, weights, profile, rank, ws, device, count, counts, plan, layer):\n"
               + textwrap.indent(closures, "    ") + "    return refresh, run\n")
    exec(compile(factory, f"{path}:refresh/run", "exec"), module.__dict__)
    info = {"path": TEST_REL, "sha256": hashlib.sha256(source.encode()).hexdigest(),
            "closures_sha256": hashlib.sha256(closures.encode()).hexdigest(),
            "tolerance": test_tolerance(source)}
    return module, info


ROUTE_I8_TOLERANCE = {"atol": 0, "rtol": 0}


def route_i8_combine(mod, config, tokens):
    """Require the same 8-bit return decision as Invoke for every full-EP8 call before timing."""
    launch = mod._petit_launch_module()
    for count in tokens:
        solution = config._solution_id_for_tokens(count)
        if not config.round_capable(count) or not launch.MegaMoEPromptRouteI8(solution, count):
            raise ValueError(f"--reference route-i8: Petit does not return 8-bit routes at {count} rows")
    return mod._route_output_module().RouteI8CombineReference


def check_ready_dispatch(mod, config, args, switches):
    """Verify the EP8 screen uses the served return path before either checks or timing."""
    fused = FUSED_PROMPT in switches
    if fused:
        expected = check_fused_prompt(vars(args), switches)
    elif switches[READY_TILES] not in ("0", "1") or switches.get(SHARE_INPUT) != "0":
        raise ValueError(f"need {READY_TILES}=0 or 1 with {SHARE_INPUT}=0")
    elif (args.weights == "random" or not args.placement or args.candidates or args.stage2_tile != "petit"
          or (args.mode, args.reference) not in (("eager", "route-i8"), ("graph", "bf16"))):
        raise ValueError("ready tiles require placed sparse eager route-i8 or graph bf16 with native tiles")
    launch = mod._petit_launch_module()
    selections = {}
    for count in args.tokens:
        solution = config._solution_id_for_tokens(count)
        if launch.MegaMoEShareInput(solution):
            raise ValueError(f"input sharing active at {count} rows")
        if fused:
            selector = getattr(launch, "MegaMoEFusedPrompt", None)
            if selector is None:
                raise ValueError("fused prompt experiment requires MegaMoEFusedPrompt")
            selections[count] = selector(solution, count)
            if selections[count] is not expected or launch.MegaMoEReadyTiles(solution, count):
                raise ValueError(f"wrong fused prompt selection at {count} rows")
        # route_i8_combine checks the prompt selector and round capability.
        if args.mode == "graph" and (launch.MegaMoEStage2Tile(solution, count) != "fused"
                                    or launch.MegaMoEPromptRouteI8(solution, count)):
            raise ValueError(f"need fused BF16 decode at {count} rows")
    return selections


def timing_modes(args):
    if args.check_only:
        return ()
    return ("eager", "graph") if args.mode == "both" else (args.mode,)


def layer_checks(verdicts):
    """Return all sparse checks and the combined verdict across ranks and forked outputs."""
    checks = [s for v in verdicts for s in v["check_steps"] + ([v["timed_inputs_check"]]
                                                              if v["timed_inputs_check"] else [])]
    ok = all(s["reference_pass"] and s["graph_equals_eager"] and s["finite"] for s in checks)
    ok = ok and all(c["equals_one_stream"] and c["finite"] and c.get("graph_equals_eager", True)
                    for v in verdicts if (c := v.get("shared_expert_check")))
    return checks, ok


def reference_errors(actual, expected, tol):
    import torch
    diff = (actual.float() - expected.float()).abs()
    rel = diff / expected.float().abs().clamp_min(1e-30)
    try:
        torch.testing.assert_close(actual, expected, atol=tol["atol"], rtol=tol["rtol"])
        msg = None
    except AssertionError as error:
        msg = str(error)
    return {"max_abs_err": float(diff.max()) if diff.numel() else 0.0,
            "max_rel_err": float(rel[diff > 0].max()) if bool((diff > 0).any()) else 0.0,
            "reference_pass": msg is None, "reference_error": msg,
            "finite": bool(torch.isfinite(actual).all())}


def check_reference(actual, mod, x, ids, weights, profile, tol, combine=None):
    """Check sparse weights only. The optional 8-bit combine consumes weighted BF16 routes."""
    import torch
    bf16 = reference_errors(actual, mod._reference(x, ids, weights, profile), tol)
    if combine is None:
        return bf16
    # _route_reference returns the sparse W2 products in FP32. Weight before the BF16 store.
    routes = mod._route_reference(x, ids, profile)
    chunks = []
    for start in range(0, len(x), 256):  # bound the codec's temporaries on full prompts
        rows = slice(start, start + 256)
        weighted = (routes[rows] * weights[rows, :, None]).to(torch.bfloat16)
        chunks.append(combine(weighted))
    return {**reference_errors(actual, torch.cat(chunks), ROUTE_I8_TOLERANCE), "bf16_diagnostic": bf16}


def count_files(paths: list[str]) -> list[Path]:
    """The record files of --counts: each file, and each directory's *.expert-load.pt, sorted."""
    files = []
    for path in map(Path, paths):
        found = sorted(path.glob("*.expert-load.pt")) if path.is_dir() else [path]
        if not found:
            raise ValueError(f"{path} holds no *.expert-load.pt records")
        files += found
    return files


def load_counts(paths: list[str], kind: str = "all"):
    """[layers, experts] int64 routes, summed over TokenSpeed expert load records (files or directories
    of *.expert-load.pt). Every rank's record counts its own tokens under attention DP. kind (COUNT_KINDS)
    other than all takes that step kind's row of the records' logical_count_by_step_kind, whose kinds the
    record names in step_kinds."""
    import torch
    files = count_files(paths)
    total = None
    for f in files:
        record = torch.load(f, weights_only=True)
        if kind == "all":
            count = record["logical_count"].to(torch.int64)
        else:
            if "logical_count_by_step_kind" not in record:
                raise ValueError(f"{f} is not split by step kind (no logical_count_by_step_kind): "
                                 "--count-kind all draws its total")
            count = record["logical_count_by_step_kind"][list(record["step_kinds"]).index(kind)].to(torch.int64)
        if total is not None and count.shape != total.shape:
            raise ValueError(f"{f}: logical_count {tuple(count.shape)} != {tuple(total.shape)}")
        total = count if total is None else total + count
    return total


def count_weight(counts, layer: int, experts: int):
    """Draw weight of each expert in one layer: its recorded routes (an unrouted expert keeps a weight of
    1e-6 of a route, so a token can still draw top_k distinct experts)."""
    import torch
    if counts.shape[1] != experts:
        raise ValueError(f"the records route {counts.shape[1]} experts, the profile {experts}")
    if not 0 <= layer < counts.shape[0]:
        raise ValueError(f"--count-layer {layer} is outside the records' {counts.shape[0]} layers")
    return counts[layer].to(torch.float64).clamp_min(1e-6)


def placement_slots(path: str, layer: int, experts: int):
    """[experts] int64: the slot holding each logical expert in one layer of a permutation placement."""
    import torch
    p2l = torch.load(path, weights_only=True)["physical_to_logical_map"].to(torch.int64)
    if p2l.shape[1] != experts or not 0 <= layer < p2l.shape[0]:
        raise ValueError(f"{path}: physical_to_logical_map {tuple(p2l.shape)} has no layer {layer} "
                         f"of {experts} experts")
    row = p2l[layer]
    if not torch.equal(row.sort().values, torch.arange(experts)):
        raise ValueError(f"{path}: layer {layer} is not a permutation of {experts} experts (replicas "
                         "need more slots than Petit holds)")
    slots = torch.empty(experts, dtype=torch.int64)
    slots[row] = torch.arange(experts)
    return slots


REPLICA_DISPATCHES = ("hash", "static", "row")
# --replica-dispatch row: TokenSpeed main's live replica choice under --enable-eplb (2e9b2d76,
# tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_deep_gemm/mega_moe_stage.py 194-195: row_hash =
# ((token_row + source_rank) * 2654435769) as uint32, column = row_hash % copies, one column for all of a row's routes;
# its test's reference, test_deep_gemm_mega_moe_stage.py 180, is the same arithmetic). The token row is the row's index
# in the source rank's MoE input.
ROW_HASH_MULTIPLIER = 2654435769


def row_hash_columns(rows, rank: int, copies):
    """main's per-row replica column: ((rows + rank) * 2654435769 mod 2^32) mod copies (int64 tensors, broadcast:
    rows [T] or [T, 1] against copies [T, K] gives each route of a row its column; CPU or device)."""
    hashed = ((rows.long() + rank) * ROW_HASH_MULTIPLIER) & 0xFFFFFFFF
    return hashed % copies.long()


def row_column_shares(tokens: int, rank: int, copies: int):
    """[copies] float64: the share of rows 0..tokens-1 of source ``rank`` that main's per-row hash sends to each column
    of an expert with ``copies`` replicas (rows uniform over the step's rows: each route of a row takes its row's
    column). tokens None gives the limit 1/copies each (the hash is a bijection of 2^32)."""
    import torch
    if tokens is None:
        return torch.full((copies,), 1.0 / copies, dtype=torch.float64)
    cols = row_hash_columns(torch.arange(tokens), rank, torch.tensor(copies))
    return torch.bincount(cols, minlength=copies).to(torch.float64) / tokens


def placement_row(path: str, layer: int, slots: int):
    """(phys2log [slots] int64, logical experts E) of one layer of a placement whose map has ``slots`` slots
    a layer: a permutation (E == slots) or a plan with redundant experts (E < slots), every logical expert
    in at least one slot."""
    import torch
    p2l = torch.load(path, weights_only=True)["physical_to_logical_map"].to(torch.int64)
    if p2l.shape[1] != slots or not 0 <= layer < p2l.shape[0]:
        raise ValueError(f"{path}: physical_to_logical_map {tuple(p2l.shape)} has no layer {layer} of {slots} "
                         "slots (a plan with redundant experts needs a --profile with its slot count)")
    row = p2l[layer]
    experts = int(p2l.max()) + 1
    if int(row.min()) < 0 or torch.unique(row).numel() != experts:
        raise ValueError(f"{path}: layer {layer} does not place each of its {experts} experts in a slot")
    return row, experts


def replica_router(row, experts: int, choice: str, layer: int, rank: int, ranks: int, ts_ops):
    """A function mapping [tokens, top_k] logical ids (int64, CPU) to the slots of a placement row (phys2log,
    placement_row) as TokenSpeed routes them on source ``rank``: ``ts_ops`` gives TokenSpeed's own functions
    (ts_replica_ops). hash: dispatch_topk_ids_hashed (its tensor-op form) with replica_hash_salt(layer, rank),
    one replica per route; static: compute_logical_to_rank_dispatch_physical_map's slot for this rank, one
    replica per (rank, expert); row: main's live per-row hash (row_hash_columns, the row's index in the call), one
    column per row, needing no TokenSpeed function (ts_ops may be None). A permutation's single replicas make every
    choice the slot holding the expert."""
    import torch
    if choice not in REPLICA_DISPATCHES:
        raise ValueError(f"replica dispatch {choice!r}: one of {REPLICA_DISPATCHES}")
    count = torch.bincount(row, minlength=experts)
    replicas = torch.full((experts, int(count.max())), -1, dtype=torch.int32)
    for e in range(experts):
        found = (row == e).nonzero().flatten()
        replicas[e, :found.numel()] = found.to(torch.int32)
    if choice == "row":  # main's live per-row hash over the replica table (row_hash_columns); no TokenSpeed function
        table, copies = replicas.to(torch.int64), count.to(torch.int64)

        def per_row(ids):
            ids = ids.to(torch.int64)
            cols = row_hash_columns(torch.arange(ids.shape[0]).unsqueeze(1), rank, copies[ids])
            return table[ids, cols]
        return per_row
    if choice == "hash":
        tables = ts_ops["ExpertDispatch"](replicas.contiguous(), count.to(torch.int32))
        salt = ts_ops["replica_hash_salt"](layer, rank)
        return lambda ids: ts_ops["dispatch_topk_ids_hashed"](
            ids.to(torch.int32), tables, salt, tensor_ops=True).to(torch.int64)
    static = ts_ops["compute_logical_to_rank_dispatch_physical_map"](
        logical_to_all_physical_map=replicas.unsqueeze(0), num_physical_experts=row.numel(),
        ep_rank_nodes=(0,) * ranks, ep_rank=rank)[0].to(torch.int64)
    return lambda ids: static[ids]


def ts_replica_ops() -> dict:
    """TokenSpeed's replica-choice functions, from the TokenSpeed on sys.path (--ts-src's roots): the hashed
    per-route choice (tokenspeed_kernel.ops.moe, where the tree has it) and the static all-to-all map
    (tokenspeed.runtime.moe.expert_location)."""
    try:
        from tokenspeed_kernel.ops.moe import ExpertDispatch, dispatch_topk_ids_hashed, replica_hash_salt
    except ImportError as error:
        raise SystemExit(f"--placement with redundant experts: this TokenSpeed has no per-route replica choice "
                         f"(tokenspeed_kernel.ops.moe.dispatch_topk_ids_hashed): {error}")
    from tokenspeed.runtime.moe.expert_location import compute_logical_to_rank_dispatch_physical_map
    return {"ExpertDispatch": ExpertDispatch, "dispatch_topk_ids_hashed": dispatch_topk_ids_hashed,
            "replica_hash_salt": replica_hash_salt,
            "compute_logical_to_rank_dispatch_physical_map": compute_logical_to_rank_dispatch_physical_map}


def draw_counts(weight, slots, count: int, top_k: int, gen):
    """[count, top_k] int64: each token's top_k distinct experts drawn with weight (count_weight), then each
    mapped to the slot holding it (placement_slots) when slots is given."""
    import torch
    ids = torch.multinomial(weight.expand(count, -1), top_k, replacement=False, generator=gen)
    return ids if slots is None else slots[ids]


def destination_ids(count: int, rank: int, routing: str, seed: int):
    """Six distinct EP8 physical slots per row, with a fixed number of destinations."""
    import torch
    row = torch.arange(count)[:, None]
    # At each column all eight sources visit every destination once, at the same local slot.
    # After 104 rows that slot and rank repeat. Shift by one rank to cover the other parity.
    base = row + (row // (ROTATION // 2)) % 2 + rank + seed % 8
    dest = (base + torch.tensor(DESTINATIONS[routing])) % 8
    return dest * 52 + (6 * row + torch.arange(6)) % 52


def make_timed_routing(a, profile, ws, rank, device, mod=None, *, placement_override=None):
    """Return the rank's draw function and input file digests for timing or CPU inspection."""
    import torch
    if a.routing in DESTINATIONS and (ws, profile.experts, profile.top_k) != (8, 416, 6):
        raise ValueError("destination controls need EP8 with 416 slots and top-6")
    recorded = slots = to_slots = None
    routing_inputs = {}
    if a.routing in DESTINATIONS and a.counts:
        # bench-lease passes these to every run. No recorded load enters a control.
        routing_inputs["control_records"] = {str(f): dist_timing.file_sha256(f) for f in count_files(a.counts)}
    if a.routing == "counts":
        logical = profile.experts
        if a.placement is not None:
            row, logical = placement_row(a.placement, a.count_layer, profile.experts)
            if placement_override is not None:
                row = placement_override
            routing_inputs["placement"] = {a.placement: dist_timing.file_sha256(a.placement)}
            if logical == profile.experts:
                slots = placement_slots(a.placement, a.count_layer, profile.experts)
            else:  # redundant experts: each drawn route takes a replica as TokenSpeed serves it
                to_slots = replica_router(row, logical, a.replica_dispatch, a.count_layer, rank, ws,
                                          None if a.replica_dispatch == "row" else ts_replica_ops())
                routing_inputs["replica_dispatch"] = a.replica_dispatch
                routing_inputs["slots"] = profile.experts
                routing_inputs["experts"] = logical
        recorded = count_weight(load_counts(a.counts, a.count_kind), a.count_layer, logical)
        routing_inputs["counts"] = {str(f): dist_timing.file_sha256(f) for f in count_files(a.counts)}
        routing_inputs["count_kind"] = a.count_kind

    def timed_routing(count, *, exclude=None):
        if a.routing == "test":
            return mod._routing(count, rank + a.seed, profile, ws, device)
        gen = torch.Generator(device="cpu").manual_seed(a.seed * 1009 + rank)
        if count == 0:
            return torch.empty((0, profile.top_k), dtype=torch.int32, device=device), \
                torch.empty((0, profile.top_k), dtype=torch.float32, device=device)
        if a.routing in DESTINATIONS:
            new_ids = destination_ids(count, rank, a.routing, a.seed)
        elif a.routing == "skew":
            order = torch.randperm(profile.experts, generator=torch.Generator().manual_seed(SKEW_PERMUTATION_SEED))
            weight = torch.empty(profile.experts)
            weight[order] = torch.arange(1, profile.experts + 1, dtype=torch.float32) ** -a.skew
            new_ids = torch.multinomial(weight.expand(count, -1), profile.top_k, replacement=False, generator=gen)
        elif a.routing == "counts":
            weight = recorded if exclude is None else recorded.index_fill(0, exclude, 0)
            new_ids = draw_counts(weight, slots, count, profile.top_k, gen)
            if to_slots is not None:
                new_ids = to_slots(new_ids)
        else:
            new_ids = torch.rand((count, profile.experts), generator=gen).argsort(dim=1)[:, :profile.top_k]
        new_w = torch.softmax(torch.rand((count, profile.top_k), generator=gen), dim=1)
        return new_ids.to(torch.int32).to(device).contiguous(), new_w.to(device)

    return timed_routing, routing_inputs


def routing_summary(ids, profile, ws):
    """Per-rank route counts by destination rank and per-expert load (this rank's routes)."""
    import torch
    local = profile.experts // ws
    dest = torch.bincount((ids.flatten().long() // local), minlength=ws)
    load = torch.bincount(ids.flatten().long(), minlength=profile.experts)
    return dest.cpu().tolist(), load


def destination_histograms(ids, rank: int, slots_per_rank: int):
    """Token counts indexed by distinct destinations and distinct non-local destinations."""
    import torch
    dest = (ids.cpu().long() // slots_per_rank).sort(dim=1).values
    distinct = 1 + (dest[:, 1:] != dest[:, :-1]).sum(dim=1)
    remote = distinct - (dest == rank).any(dim=1).long()
    return [torch.bincount(v, minlength=ids.shape[1] + 1).tolist() for v in (distinct, remote)]


def destination_summary(dests, histograms, routing, tokens):
    """Logical sends across all sources, before and after sharing one input per destination."""
    all_hist, remote_hist = ([sum(bucket) for bucket in zip(*by_rank)] for by_rank in zip(*histograms))
    remote = sum(sum(row) - row[r] for r, row in enumerate(dests))
    result = {"distinct_hist": all_hist, "distinct_remote_hist": remote_hist,
              "routes": sum(map(sum, dests)), "remote_routes": remote,
              "distinct": sum(i * n for i, n in enumerate(all_hist)),
              "distinct_remote": sum(i * n for i, n in enumerate(remote_hist))}
    rows = sum(all_hist)
    if rows:
        result.update(distinct_per_token=result["distinct"] / rows,
                      distinct_remote_per_token=result["distinct_remote"] / rows)
    if routing in DESTINATIONS:
        rotations, tail = divmod(tokens, ROTATION)
        result.update(rotations_per_source=rotations, remainder_per_source=tail)
    return result


def route_summary_main(a):
    """Inspect the same physical draws as the EP8 benchmark, one source at a time on CPU."""
    profile = types.SimpleNamespace(experts=416, top_k=6)
    if getattr(a, "common_prompt", False):
        plans = common_inputs(a)
        for label, row in plans.items():
            draws = [make_timed_routing(a, profile, 8, r, "cpu", placement_override=row)[0] for r in range(8)]
            for name, rows, counts in common_vectors():
                exclude = common_excluded(name, plans)
                sends = [dict(sends=routing_summary(draw(n, exclude=exclude)[0], profile, 8)[1].tolist())
                         for n, draw in zip(rows, draws)]
                print(json.dumps(dict(experiment="common_prompt", plan=label, case=name, rows=rows, counts=counts,
                                      load=common_load(sends, rows))))
        return 0
    draws = [make_timed_routing(a, profile, 8, r, "cpu")[0] for r in range(8)]
    for tokens in a.tokens:
        dests, histograms, loads = [], [], []
        for rank, draw in enumerate(draws):
            ids, _ = draw(tokens)
            dest, load = routing_summary(ids, profile, 8)
            dests.append(dest)
            loads.append(load)
            histograms.append(destination_histograms(ids, rank, 52))
        total = sum(loads)
        print(json.dumps({"routing": routing_label(vars(a)), "tokens_per_gpu": tokens,
                          "slot_min": int(total.min()), "slot_max": int(total.max()),
                          **destination_summary(dests, histograms, a.routing, tokens)}))
    return 0


def stage_table(record: dict) -> str:
    """Markdown table of one --stages JSON: per mode, tokens and candidate, each stage's net time (us) per rank
    and max over ranks as median [min, max] over repetitions, the net stage sum and the closure ratio."""
    def agg(values):
        v = sorted(values)
        return f"{statistics.median(v) * 1e3:.1f} [{v[0] * 1e3:.1f}, {v[-1] * 1e3:.1f}]"

    head = ["mode", "tokens/GPU", "active", "candidate", "experts/rank", "rank"] + [f"{n} net" for n in STAGES]
    head += ["sum net", "unmarked call", "closure"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in record["results"]:
        for mode, st in sorted(r.get("stages_ms", {}).items()):
            reps = st["closure_per_repetition"]
            ranks = len(reps[0]["per_rank"])
            experts = " ".join(map(str, r["routing"].get("distinct_local_experts", [])))
            for who in list(range(ranks)) + ["max"]:
                cell = [x["max_over_ranks"] if who == "max" else x["per_rank"][who] for x in reps]
                row = [mode, str(r["tokens_per_gpu"]), str(r["active_ranks"]), r["candidate"], experts, str(who)]
                row += [agg([c["stage_net_ms"][n] for c in cell]) for n in STAGES]
                row += [agg([c["stage_sum_net_ms"] for c in cell]), agg([c["unmarked_call_ms"] for c in cell]),
                        "%.3f" % statistics.median([c["closure_ratio"] for c in cell])]
                rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)


ROUTED_STAGES = ("prep", "s1", "s2", "comb")  # --stage-split's routed path: the call's start to the routed MoE's end
TAIL_STAGES = tuple(s for s in STAGES if s not in ROUTED_STAGES)  # --stage-split's tail: post


def stage_split_rows(base: dict, cand: dict) -> list[dict]:
    """--stage-split: per (mode, tokens) the two --stages JSONs share and per rank (then "max"), where a candidate's
    call moves against a base's, on the marked graph's own clock and against the unmarked call. ``routed`` is the
    marked call's start to the routed MoE's end, prep + s1 + s2 + comb raw (Combine's end; with the combine inside a
    fused launch, that launch's end and the marks after it), ``tail`` the rest, post raw (the join with a forked
    shared expert and the add); ``marked`` and ``unmarked`` the two whole calls and ``unmarked - marked`` what the
    timing points cost (positive) or saved (negative) the call: each the median over repetitions, us ("max": each
    repetition's max over ranks of the per-rank values). Raw, not net: the net times subtract one marker cost from
    every stage, which is wrong where the timing points change the call itself (a negative cost). ``routes`` are the
    candidate's routes received per destination rank. A (tokens, mode) only one record holds gives no row
    (``stage_split_unmatched`` names it); a pair whose shared rows differ in rank count is refused (ValueError)."""
    def per_rep(record_result, mode):
        return record_result["stages_ms"][mode]["closure_per_repetition"]

    def split(reps, who):
        ranks = range(len(reps[0]["per_rank"]))

        def value(x, k, what):
            c = x["per_rank"][k]
            if what == "routed":
                return sum(c["stage_raw_ms"][s] for s in ROUTED_STAGES)
            if what == "tail":
                return sum(c["stage_raw_ms"][s] for s in TAIL_STAGES)
            return c[what]

        out = {}
        for what in ("routed", "tail", "marked_call_ms", "unmarked_call_ms"):
            if who == "max":
                v = [max(value(x, k, what) for k in ranks) for x in reps]
            else:
                v = [value(x, who, what) for x in reps]
            out[what] = statistics.median(v) * 1e3
        gap = [(x["per_rank"][who]["unmarked_call_ms"] - x["per_rank"][who]["marked_call_ms"]) if who != "max" else
               (max(value(x, k, "unmarked_call_ms") for k in ranks) - max(value(x, k, "marked_call_ms") for k in ranks))
               for x in reps]
        return dict(routed=out["routed"], tail=out["tail"], marked=out["marked_call_ms"],
                    unmarked=out["unmarked_call_ms"], gap=statistics.median(gap) * 1e3)

    by_key = {(r["tokens_per_gpu"], mode): r for r in base["results"] for mode in r.get("stages_ms", {})}
    out = []
    for c in cand["results"]:
        for mode in sorted(c.get("stages_ms", {})):
            b = by_key.get((c["tokens_per_gpu"], mode))
            if b is None:
                continue
            breps, creps = per_rep(b, mode), per_rep(c, mode)
            n = len(breps[0]["per_rank"])
            if any(len(x["per_rank"]) != n for x in breps + creps):
                raise ValueError(f"--stage-split: {mode} at {c['tokens_per_gpu']} tokens/GPU: the base's and the "
                                 f"candidate's repetitions differ in rank count")
            dest = c.get("routing", {}).get("routes_by_source_rank_to_destination_rank")
            routes = [sum(col) for col in zip(*dest)] if dest else [None] * n
            for who in list(range(n)) + ["max"]:
                x, y = split(breps, who), split(creps, who)
                out.append(dict(mode=mode, tokens=c["tokens_per_gpu"], rank=who,
                                routes=routes[who] if who != "max" else (None if None in routes else max(routes)),
                                base=x, cand=y, **{f"d_{k}": y[k] - x[k] for k in x}))
    return out


def stage_split_unmatched(base: dict, cand: dict) -> tuple[list, list]:
    """The (tokens_per_gpu, mode) pairs with --stages times that only the base, and only the candidate, holds:
    stage_split_rows leaves them out, and --stage-split names them."""
    def keys(record):
        return {(r["tokens_per_gpu"], mode) for r in record["results"] for mode in r.get("stages_ms", {})}
    kb, kc = keys(base), keys(cand)
    return sorted(kb - kc), sorted(kc - kb)


def stage_split_markdown(rows: list[dict]) -> str:
    """Markdown of stage_split_rows: base / candidate / candidate - base, us."""
    head = ["mode", "tokens/GPU", "rank", "routes"]
    for k in ("routed", "tail", "marked", "unmarked", "gap"):
        head += [f"{k} base", f"{k} cand", f"d {k}"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [r["mode"], str(r["tokens"]), str(r["rank"]), "-" if r["routes"] is None else str(r["routes"])]
        for k in ("routed", "tail", "marked", "unmarked", "gap"):
            cells += [f"{r['base'][k]:.1f}", f"{r['cand'][k]:.1f}", f"{r['d_' + k]:+.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _median_stage(reps, who, name):
    """Median over repetitions of one rank's (or "max") net stage time, us."""
    cells = [x["max_over_ranks"] if who == "max" else x["per_rank"][who] for x in reps]
    return statistics.median(c["stage_net_ms"][name] for c in cells) * 1e3


def stage_balance_runs(record: dict, hot_rows=None) -> list[dict]:
    """Per (result, mode) of one --stages JSON: each rank's routes received (routing summary), net s1, s2 and comb
    (median over repetitions, us), its own compute w = s1 + s2 and, given hot_rows (per rank, the expected rows of
    its busiest expert; or a dict of such lists by tokens_per_gpu, for a record of several token counts), those
    too. Derived: the call (max-over-ranks unmarked median, us), max and mean of w, the own Combine (the smallest
    comb: the last rank's, which waits for no one), imbalance = max w - mean w, and the balanced call = call -
    imbalance (every rank's compute at the mean)."""
    out = []
    a = record.get("args", {})
    for r in record["results"]:
        dest = r.get("routing", {}).get("routes_by_source_rank_to_destination_rank")
        routes = [sum(col) for col in zip(*dest)] if dest else None
        for mode, st in sorted(r.get("stages_ms", {}).items()):
            reps = st["closure_per_repetition"]
            n = len(reps[0]["per_rank"])
            s1 = [_median_stage(reps, k, "s1") for k in range(n)]
            s2 = [_median_stage(reps, k, "s2") for k in range(n)]
            comb = [_median_stage(reps, k, "comb") for k in range(n)]
            w = [x + y for x, y in zip(s1, s2)]
            call = r["timing_ms"][mode]["max_over_ranks_ms"]["median"] * 1e3
            imb = max(w) - sum(w) / n
            out.append(dict(layer=a.get("count_layer"), kind=a.get("count_kind"),
                            placement=Path(a["placement"]).name if a.get("placement") else "none",
                            mode=mode, tokens=r["tokens_per_gpu"], routes=routes,
                            hot=hot_rows.get(r["tokens_per_gpu"]) if isinstance(hot_rows, dict) else hot_rows,
                            s1=s1, s2=s2, comb=comb,
                            w=w, call_us=call, w_max=max(w), w_mean=sum(w) / n, comb_own=min(comb), imbalance_us=imb,
                            balanced_us=call - imb, slowest=w.index(max(w))))
    return out


def rank_loads(share, phys2log, slots_per_rank: int, routes_total: float):
    """Expected routes of every rank and the expected rows of its busiest slot when a layer's routes_total routes
    follow the logical shares ``share`` and an expert's routes split evenly over its replicas (phys2log: the logical
    expert of every slot, rank-major)."""
    nrep = {}
    for e in phys2log:
        nrep[e] = nrep.get(e, 0) + 1
    routes, hot = [], []
    for r in range(len(phys2log) // slots_per_rank):
        loads = [routes_total * share[e] / nrep[e] for e in phys2log[r * slots_per_rank:(r + 1) * slots_per_rank]]
        routes.append(sum(loads))
        hot.append(max(loads))
    return routes, hot


@cache
def _range_compare():
    """numerics/range_compare.py (the owner of fits), loaded by path."""
    spec = importlib.util.spec_from_file_location("range_compare", HERE.parent.parent / "numerics" / "range_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit_stage(points):
    """Least squares y = a + b x routes + c x hot over points (routes, hot, y) (range_compare.py's fit_plane):
    dict(a, b, c, r2, n), or None."""
    fit = _range_compare().fit_plane(points)
    if fit is None:
        return None
    n = len(points)
    a, b, c = fit
    ys = [y for _, _, y in points]
    my = sum(ys) / n
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (a + b * x1 + c * x2)) ** 2 for x1, x2, y in points)
    return dict(a=a, b=b, c=c, r2=1 - sse / sst if sst else None, n=n)


def predict_balance(fits, routes, hot) -> dict:
    """The fitted s1 + s2 of every rank at (routes, hot): max, mean and imbalance (max - mean), us."""
    w = [sum(f["a"] + f["b"] * x + f["c"] * h for f in fits) for x, h in zip(routes, hot)]
    return dict(w_max=max(w), w_mean=sum(w) / len(w), imbalance_us=max(w) - sum(w) / len(w))


def step_draw_loads(weight, phys2log, slots_per_rank, tokens_per_rank, ranks, top_k, gen, choice="route"):
    """One drawn step: tokens_per_rank x ranks tokens each take top_k distinct logical experts drawn with ``weight``
    (draw_counts); a route to a replicated expert takes a replica uniformly at random (choice "route", vLLM's hash and
    TokenSpeed's per-route alternation alike), its source rank's own replica, else one fixed by the source rank
    (choice "source", TokenSpeed's static all-to-all dispatch), or the column main's live per-row hash gives the token's
    row in its source rank (choice "row", row_hash_columns; every route of a row the same column). Per rank: routes and
    its busiest slot's rows."""
    import torch
    reps = {}
    for slot, e in enumerate(phys2log):
        reps.setdefault(e, []).append(slot)
    ids = draw_counts(weight, None, tokens_per_rank * ranks, top_k, gen)
    src = torch.arange(tokens_per_rank * ranks).div(tokens_per_rank, rounding_mode="floor")
    slot_rows = [0] * len(phys2log)
    flat, srcs = ids.flatten().tolist(), src.repeat_interleave(top_k).tolist()
    rnd = torch.rand(len(flat), generator=gen).tolist()
    for pos, (e, s, u) in enumerate(zip(flat, srcs, rnd)):
        r = reps[e]
        if len(r) == 1:
            slot_rows[r[0]] += 1
        elif choice == "route":
            slot_rows[r[int(u * len(r))]] += 1
        elif choice == "row":  # main's live per-row hash: the token's row in its source rank's input
            t_row = (pos // top_k) % tokens_per_rank
            slot_rows[r[(((t_row + s) * ROW_HASH_MULTIPLIER) & 0xFFFFFFFF) % len(r)]] += 1
        else:
            own = [x for x in r if x // slots_per_rank == s]
            slot_rows[own[0] if own else r[s % len(r)]] += 1
    routes, hot = [], []
    for k in range(ranks):
        rows = slot_rows[k * slots_per_rank:(k + 1) * slots_per_rank]
        routes.append(sum(rows))
        hot.append(max(rows))
    return routes, hot


def stage_balance_markdown(runs, fits, predictions) -> str:
    """Tables of --stage-balance: the runs, their sums per placement, the fits and the predictions."""
    f = lambda v, nd=1: "-" if v is None else f"{v:,.{nd}f}"
    out = ["| layer | kind | placement | mode | tokens/GPU | routes min/max | busiest expert rows max | s1 max/mean us | "
           "s2 max/mean us | own comb us | call us | max w - mean w us | balanced call us | slowest rank |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        rt = "-" if r["routes"] is None else f"{min(r['routes'])}/{max(r['routes'])}"
        out.append(f"| {r['layer']} | {r['kind']} | {r['placement']} | {r['mode']} | {r['tokens']} | {rt} | "
                   f"{f(max(r['hot']) if r['hot'] else None, 0)} | {f(max(r['s1']))}/{f(sum(r['s1']) / len(r['s1']))} | "
                   f"{f(max(r['s2']))}/{f(sum(r['s2']) / len(r['s2']))} | {f(r['comb_own'])} | {f(r['call_us'])} | "
                   f"{f(r['imbalance_us'])} | {f(r['balanced_us'])} | {r['slowest']} |")
    sums = {}
    for r in runs:
        k = (r["placement"], r["mode"], r["tokens"])
        s = sums.setdefault(k, dict(n=0, call=0.0, w_max=0.0, w_mean=0.0, imb=0.0, bal=0.0, own=0.0))
        s["n"] += 1
        for a, b in (("call", "call_us"), ("w_max", "w_max"), ("w_mean", "w_mean"), ("imb", "imbalance_us"),
                     ("bal", "balanced_us"), ("own", "comb_own")):
            s[a] += r[b]
    out += ["", "Sums over the runs (ms; one call a layer):", "",
            "| placement | mode | tokens/GPU | runs | call | max w (slowest rank's s1 + s2) | mean w (s1 + s2 at the mean "
            "rank) | imbalance (max w - mean w) | own comb | balanced call |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (pl, mode, tok), s in sorted(sums.items()):
        out.append(f"| {pl} | {mode} | {tok} | {s['n']} | {s['call'] / 1e3:.3f} | {s['w_max'] / 1e3:.3f} | "
                   f"{s['w_mean'] / 1e3:.3f} | {s['imb'] / 1e3:.3f} | {s['own'] / 1e3:.3f} | {s['bal'] / 1e3:.3f} |")
    if fits:
        out += ["", "Per-rank fit over the runs' ranks: stage us = a + b x routes received + c x the rank's busiest "
                "expert's expected rows:", "", "| stage | points | a us | b us per route | c us per busiest-expert row | R2 |",
                "|---|---|---|---|---|---|"]
        for name, ft in fits.items():
            out.append(f"| {name} | {ft['n']} | {ft['a']:.2f} | {ft['b']:.5f} | {ft['c']:.5f} | {f(ft['r2'], 3)} |")
    if predictions:
        out += ["", "Predicted s1 + s2 (the fits) summed over the layers, ms a step: expected loads (even replica "
                "split) and the mean over drawn steps:", "",
                "| placement | slots | tokens/GPU | layers | expected max w | expected mean w | expected imbalance | "
                "drawn steps | drawn max w | drawn imbalance | drawn busiest/mean routes |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in predictions:
            out.append(f"| {p['name']} | {p['slots']} | {p['tokens']} | {p['layers']} | {p['w_max'] / 1e3:.3f} | "
                       f"{p['w_mean'] / 1e3:.3f} | {p['imbalance_us'] / 1e3:.3f} | {p['steps']} | "
                       f"{f(None if p['drawn'] is None else p['drawn']['w_max'] / 1e3, 3)} | "
                       f"{f(None if p['drawn'] is None else p['drawn']['imbalance_us'] / 1e3, 3)} | "
                       f"{f(None if p['drawn'] is None else p['drawn']['busiest_over_mean'], 4)} |")
    return "\n".join(out)


def vector_lpt_module(ts_src: str):
    """TokenSpeed's vector_lpt planner (python/tokenspeed/runtime/moe/eplb_algorithms/vector_lpt.py in ts_src), loaded
    by path: pure torch, no TokenSpeed import, so no GPU runtime."""
    path = Path(ts_src) / "python/tokenspeed/runtime/moe/eplb_algorithms/vector_lpt.py"
    spec = importlib.util.spec_from_file_location("ts_vector_lpt", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call_producers(config, count: int) -> int:
    """The producer blocks of a Petit call of ``count`` rows a rank, from its MegaMoeConfig: the geometry is the first
    field of ``launch_choice`` in the trees --hops was written on, of ``variant_key`` in later ones (TokenSpeed
    14895901 has no launch_choice)."""
    choice = config.launch_choice(count) if hasattr(config, "launch_choice") else config.variant_key(count)
    return PRODUCER_BLOCKS[choice[0]]


def push_tasks(rows, producers: int, split: bool = False) -> list[list[int]]:
    """The row counts of each producer block's copy calls, in order, as Petit's PushPayload assigns them
    (token_shuffle_direct_push.py): rows[d][e] are one source rank's routes to destination d's local expert e.
    Producer p serves destination p % R. With 56 producers (kDispatchBlocks == 56) the 56 / R producers of a
    destination take its experts in turn (expert e: producer e % (56 / R)), and an expert of 64 rows or more is
    split over all of them (worker w: rows [n w / P, n (w + 1) / P)); otherwise producer p takes the tasks p,
    p + producers, ... below R x E, task t being destination p % R's expert t // R. ``split`` (the pipelined
    copy, TOKENSPEED_PETIT_PIPELINED_DISPATCH) takes the 56-producer assignment for any producer count."""
    ranks, experts = len(rows), len(rows[0])
    out = [[] for _ in range(producers)]
    if (producers == 56 or split) and producers >= ranks:
        per = producers // ranks
        for p in range(producers):
            d, dp = p % ranks, p // ranks
            for e in range(experts):
                n = rows[d][e]
                if n < 64:
                    if dp == e % per:
                        out[p].append(n)
                else:
                    out[p].append(n * (dp + 1) // per - n * dp // per)
    else:
        for p in range(producers):
            d = p % ranks
            for t in range(p, ranks * experts, producers):
                out[p].append(rows[d][t // ranks])
    return out


def push_steps(tasks: list[int], waves: int) -> dict:
    """One producer's serial row steps: the default copy takes a list of n rows one row at a time (n < 2 waves)
    or one row a wave (ceil(n / waves) rounds); the pipelined copy always one a wave."""
    return dict(default=sum(n if n < 2 * waves else -(-n // waves) for n in tasks),
                pipelined=sum(-(-n // waves) for n in tasks), lists=sum(1 for n in tasks if n), rows=sum(tasks))


def push_chain_step(weight, slots, tokens: int, ranks: int, top_k: int, cases_pw, gen) -> dict:
    """One drawn step of ``tokens`` rows on each of ``ranks`` source ranks: per source rank its routes to each
    destination's local experts, and over sources and producers the busiest producer's steps for (P, W)."""
    import torch
    experts = weight.numel()
    local = experts // ranks
    ids = draw_counts(weight, slots, tokens * ranks, top_k, gen).view(ranks, tokens * top_k)
    out = {"max_rows_source_expert": 0, "routes_per_source": tokens * top_k}
    per = []
    for s in range(ranks):
        load = torch.bincount(ids[s].long(), minlength=experts).view(ranks, local).tolist()
        out["max_rows_source_expert"] = max(out["max_rows_source_expert"], max(max(r) for r in load))
        per.append(load)
    for producers, waves in cases_pw:
        base = [push_steps(t, waves) for load in per for t in push_tasks(load, producers)]
        piped = [push_steps(t, waves) for load in per for t in push_tasks(load, producers, split=True)]
        res = out[(producers, waves)] = {
            "default": max(x["default"] for x in base), "pipelined": max(x["pipelined"] for x in piped),
            "lists": max(x["lists"] for x in base), "rows": max(x["rows"] for x in base),
            "pipelined_rows": max(x["rows"] for x in piped)}
        res["mean_default"] = sum(x["default"] for x in base) / len(base)
        res["mean_pipelined"] = sum(x["pipelined"] for x in piped) / len(piped)
    return out


def replica_rank_loads(source_counts, row, experts: int, choice: str, layer: int, ranks: int, ts_ops,
                       row_tokens=None):
    """Expected routes of every destination rank and of its busiest slot for one layer of a placement row
    (phys2log, placement_row) when source rank r sends source_counts[r][e] routes of each logical expert e and
    TokenSpeed picks replicas by ``choice`` (replica_router): hash spreads each route uniformly over the expert's
    replicas, so in expectation each replica takes 1/count of every source's routes; static sends a source's routes
    of an expert to its rank's slot of the static all-to-all map; row (main's live per-row hash) gives a source's
    routes of an expert to its replicas in the shares of the columns its rows hash to (row_column_shares over
    row_tokens rows a step, the replicas in slot order as the replica table lists them; row_tokens None: the limit,
    1/count each, the same as hash). Returns (routes per rank, busiest slot per rank)."""
    import torch
    per_slot = torch.zeros(row.numel(), dtype=torch.float64)
    count = torch.bincount(row, minlength=experts).to(torch.float64)
    column = None
    if choice == "row":  # each slot's column in its expert's replica row (slot order)
        column = torch.zeros(row.numel(), dtype=torch.int64)
        seen = {}
        for j, e in enumerate(row.tolist()):
            column[j] = seen.get(e, 0)
            seen[e] = seen.get(e, 0) + 1
    for r in range(ranks):
        c = source_counts[r].to(torch.float64)
        if choice == "hash":
            per_slot += c[row] / count[row]
        elif choice == "row":
            shares = {n: row_column_shares(row_tokens, r, n) for n in sorted(set(count.long().tolist()))}
            per_slot += c[row] * torch.stack([shares[int(count[e])][int(k)] for e, k in zip(row.tolist(),
                                                                                            column.tolist())])
        else:
            slot = replica_router(row, experts, "static", layer, r, ranks, ts_ops)(torch.arange(experts))
            per_slot.index_add_(0, slot, c)
    by_rank = per_slot.view(ranks, -1)
    return by_rank.sum(1).tolist(), by_rank.max(1).values.tolist()


def mix_permuted(sources, alpha: float, seed: int):
    """Each source's [layers, experts] routes mixed with a seeded permutation of themselves:
    (1 - alpha) * c + alpha * c[:, perm_l] per layer l, one permutation per layer shared by every source (so the
    mix of the summed load is the sum of the mixes). alpha 0 returns the counts; alpha 1 keeps each layer's skew
    and drops its relation to which experts were hot: a stand-in for traffic whose hot experts differ, to size how
    a placement fitted on the records holds when the load drifts away from them."""
    import torch
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"--mix-permuted {alpha}: a share in [0, 1]")
    if alpha == 0.0:
        return sources
    layers, experts = sources[0].shape
    gen = torch.Generator().manual_seed(seed)
    perm = torch.stack([torch.randperm(experts, generator=gen) for _ in range(layers)])
    return [(1.0 - alpha) * c.to(torch.float64) + alpha * torch.gather(c.to(torch.float64), 1, perm)
            for c in sources]


EMPTY_RECORD_RULE = (
    "A record that counted no route is a profile that framed nothing (r3-place: a stale aiperf.log made the server "
    "profile start and stop at once, and every rank wrote 0 routes); weighed as a source rank that sent nothing it "
    "would lower the mean and every busiest/mean, and with every record empty the mean is 0. Give only records that "
    "counted routes, one per source rank of one start.")


def replica_balance_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="petit_layer.py --replica-balance", description=(
        "Per layer, a placement's expected destination-rank balance (busiest rank / mean rank routes, and the busiest "
        "slot / mean rank routes) under each TokenSpeed replica choice, from expert-load records read one source "
        "rank a record (every rank's own routes under attention DP): hash (dispatch_topk_ids_hashed, the per-route "
        "choice Gluon Petit serves with redundant experts) and static (the static all-to-all map). TokenSpeed's "
        "functions come from --ts-src's roots on sys.path (run it with no GPU: board/no-gpu/no-gpu-run and the "
        "cpu-tests stand-in)."))
    ap.add_argument("--counts", nargs="+", required=True,
                    help="TokenSpeed *.expert-load.pt records, one per source rank (files or directories)")
    ap.add_argument("--count-kind", choices=COUNT_KINDS, default="all")
    ap.add_argument("--placement", required=True, help="a plan (physical_to_logical_map [layers, slots])")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="the layers (default: all)")
    ap.add_argument("--choice", "--replica-dispatch", dest="choice", choices=REPLICA_DISPATCHES, action="append",
                    default=None, help="replica choices to weigh (repeatable; default hash and static): hash (the "
                    "per-route hash), static (the static all-to-all map), row (main's live per-row hash, "
                    "row_column_shares)")
    ap.add_argument("--row-tokens", type=int, default=None, metavar="T",
                    help="with row: rows a source rank feeds a step, whose hashed columns split each expert's routes "
                    "(default: the limit of many rows, an even split)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--mix-permuted", type=float, default=0.0, metavar="A",
                    help="weigh the placement on the records' routes mixed with a seeded per-layer permutation of "
                    "themselves, (1 - A) * c + A * c[perm] (mix_permuted): A = 1 keeps each layer's skew with no "
                    "relation to the recorded hot experts (default 0: the records as they are)")
    ap.add_argument("--mix-seed", type=int, default=0, help="seed of --mix-permuted's permutations")
    a = ap.parse_args(argv)
    import torch
    files = count_files(a.counts)
    counted = [load_counts([str(f)], a.count_kind) for f in files]
    empty = [str(f) for f, c in zip(files, counted) if int(c.sum()) == 0]
    if empty:  # EMPTY_RECORD_RULE
        raise SystemExit(f"petit_layer.py --replica-balance: {len(empty)} of {len(files)} records counted 0 routes "
                         f"(--count-kind {a.count_kind}), refused: {', '.join(empty)}. {EMPTY_RECORD_RULE}")
    sources = mix_permuted(counted, a.mix_permuted, a.mix_seed)
    ranks = len(sources)
    p2l = torch.load(a.placement, weights_only=True)["physical_to_logical_map"].to(torch.int64)
    if p2l.shape[1] % ranks:
        raise SystemExit(f"{a.placement}: {p2l.shape[1]} slots do not divide over the records' {ranks} source ranks")
    choices = a.choice or ["hash", "static"]
    if a.row_tokens is not None and (a.row_tokens < 1 or "row" not in choices):
        ap.error("--row-tokens T: a positive row count, with --replica-dispatch row")
    ts_ops = ts_replica_ops() if "static" in choices else None
    layers = a.layers if a.layers is not None else list(range(p2l.shape[0]))
    out = []
    cols = ["layer", "replicated experts", "max replicas"] + [f"{c}: {m}" for c in choices
                                                               for m in ("busiest/mean", "busiest rank", "hot slot/mean")]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for layer in layers:
        row, experts = placement_row(a.placement, layer, p2l.shape[1])
        reps = torch.bincount(row, minlength=experts)
        rec = {"layer": layer, "replicated_experts": int((reps > 1).sum()), "max_replicas": int(reps.max())}
        cells = [str(layer), str(rec["replicated_experts"]), str(rec["max_replicas"])]
        for c in choices:
            routes, hot = replica_rank_loads([src[layer] for src in sources], row, experts, c, layer, ranks, ts_ops,
                                             a.row_tokens)
            mean = sum(routes) / ranks
            busiest = max(range(ranks), key=lambda k: routes[k])
            rec[c] = {"routes": routes, "hot_slot": hot, "busiest_over_mean": routes[busiest] / mean,
                      "busiest_rank": busiest, "hot_slot_over_mean": max(hot) / mean}
            cells += [f"{rec[c]['busiest_over_mean']:.4f}", str(busiest), f"{rec[c]['hot_slot_over_mean']:.4f}"]
        out.append(rec)
        print("| " + " | ".join(cells) + " |")
    summary = {c: {"mean_busiest_over_mean": sum(r[c]["busiest_over_mean"] for r in out) / len(out),
                   "max_busiest_over_mean": max(r[c]["busiest_over_mean"] for r in out),
                   "mean_hot_slot_over_mean": sum(r[c]["hot_slot_over_mean"] for r in out) / len(out)}
               for c in choices}
    for c, v in summary.items():
        print(f"\n{c}: mean busiest/mean {v['mean_busiest_over_mean']:.4f}, max {v['max_busiest_over_mean']:.4f}, "
              f"mean hot slot/mean {v['mean_hot_slot_over_mean']:.4f} over {len(out)} layers")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"placement": a.placement, "count_kind": a.count_kind,
                                                **({"row_tokens": a.row_tokens} if "row" in choices else {}),
                                                "mix_permuted": a.mix_permuted, "mix_seed": a.mix_seed,
                                                "records": [str(f) for f in files], "layers": out,
                                                "summary": summary}, indent=1) + "\n")
    return 0


# --switch-to PLAN2: main's live rebalancing mover (2e9b2d76) on the Petit layer. ExpertLocationUpdater
# (python/tokenspeed/runtime/moe/expert_location_updater.py) moves whole slots of the tensors a model hands it
# (routed_experts_weights_of_layer); under Gluon Petit those are the backend's repacked slot tensors
# (_moe_backend_state.(w13_weight, w13_scale, w2_weight, w2_scale)), which main does not hand over (Petit deletes the
# module parameters main's DeepSeek V4.1 returns; dsv41-mi355-dep8-rebuild-on-main r1-eplb section 5b step 2). The
# accessor that returns them is TokenSpeed's, named by --slot-accessor MODULE:FUNCTION (FUNCTION(layer) -> the slot
# tensors, each [local slots, ...]); a tree without it, or without the updater and plan_slot_moves, is refused.
SLOT_ACCESSOR = "tokenspeed_kernel.ops.moe.gluon:gluon_petit_slot_tensors"
UPDATER_REL = "python/tokenspeed/runtime/moe/expert_location_updater.py"
REBALANCE_REL = "python/tokenspeed/runtime/moe/expert_rebalance.py"
TS_PYTHON_ROOTS = ("python", "tokenspeed-kernel/python", "tokenspeed-kernel-amd/python")
# Gluon Petit's DeepSeek V4.1 Flash slot: w13 13,107,200 + w13 scale 819,200 + w2 6,553,600 + w2 scale 409,600 bytes
# (r1-eplb section 2); --switch-to measures the slot tensors' own bytes instead.
PETIT_DSV41_SLOT_BYTES = 20889600


def switch_refusals(ts_src, accessor: str = SLOT_ACCESSOR) -> list[str]:
    """What a TokenSpeed tree lacks for --switch-to, read from its source (no import): main's updater class, its move
    plan, and the slot accessor MODULE:FUNCTION (a def of FUNCTION in MODULE's file under one of the tree's Python
    roots). Empty when it has everything."""
    ts_src = Path(ts_src)
    missing = []
    for rel, needle in ((UPDATER_REL, "class ExpertLocationUpdater"), (REBALANCE_REL, "def plan_slot_moves(")):
        path = ts_src / rel
        if not path.is_file() or needle not in path.read_text(errors="replace"):
            missing.append(f"{needle.split()[1].rstrip('(')} ({rel}: main's live rebalancing, 9304cff1 and later)")
    module, _, function = accessor.partition(":")
    if not module or not function:
        missing.append(f"--slot-accessor {accessor!r}: expected MODULE:FUNCTION")
        return missing
    rel = module.replace(".", "/")
    files = [ts_src / root / f"{rel}.py" for root in TS_PYTHON_ROOTS] + \
        [ts_src / root / rel / "__init__.py" for root in TS_PYTHON_ROOTS]
    if not any(f.is_file() and re.search(rf"^\s*def {re.escape(function)}\(", f.read_text(errors="replace"), re.M)
               for f in files):
        missing.append(f"the slot accessor {accessor} (FUNCTION(layer) -> Gluon Petit's slot tensors, the mover's "
                       "weights_of_layer under Petit: r1-eplb section 5b step 2, Part 1's TokenSpeed code)")
    return missing


def load_plan_slot_moves(ts_src):
    """TokenSpeed's plan_slot_moves, loaded from REBALANCE_REL by path (the file imports torch alone, so the
    TokenSpeed package and its GPU runtime are not imported)."""
    path = Path(ts_src) / REBALANCE_REL
    spec = importlib.util.spec_from_file_location("ts_expert_rebalance", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look the module up
    spec.loader.exec_module(module)
    return module.plan_slot_moves


def plan_switch_diff(row_a, row_b, ranks: int) -> dict:
    """One layer's plan change: per rank the slots whose logical expert differs between the two rows (each
    [slots], contiguous slots a rank), their sum and the slots a rank."""
    a, b = [int(x) for x in row_a], [int(x) for x in row_b]
    if len(a) != len(b) or len(a) % ranks:
        raise ValueError(f"plans of {len(a)} and {len(b)} slots do not both divide over {ranks} ranks")
    per = len(a) // ranks
    changed = [sum(1 for j in range(r * per, (r + 1) * per) if a[j] != b[j]) for r in range(ranks)]
    return {"slots_per_rank": per, "changed_by_rank": changed, "changed": sum(changed)}


def moves_bytes(moves, slot_bytes: int) -> dict:
    """One rank's SlotMoves (recv, send, local_copy, free_rider) as counts and bytes: P2P received into staging and
    sent, and the bytes its local copies write (a same-GPU move live -> staging -> live: twice; a received slot
    staging -> live; a free-rider live -> live)."""
    recv, send, local, free = (len(moves.recv), len(moves.send), len(moves.local_copy), len(moves.free_rider))
    return {"recv": recv, "send": send, "local_copy": local, "free_rider": free, "changed": recv + local + free,
            "bytes_received": recv * slot_bytes, "bytes_sent": send * slot_bytes,
            "bytes_local_written": (2 * local + recv + free) * slot_bytes}


def switch_plan_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="petit_layer.py --switch-plan", description=(
        "The move between two placements per layer and rank, no GPU: the slots whose expert changes "
        "(plan_switch_diff) and, with --ts-src, TokenSpeed's own move plan (plan_slot_moves, loaded by path) as P2P "
        "and local slots and bytes (moves_bytes): what one live rebalance from PLAN1 to PLAN2 moves."))
    ap.add_argument("plan1")
    ap.add_argument("plan2")
    ap.add_argument("--ranks", type=int, required=True, help="EP ranks the slots are spread over")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="the layers (default: all)")
    ap.add_argument("--slot-bytes", type=int, default=PETIT_DSV41_SLOT_BYTES,
                    help=f"bytes of one slot (default {PETIT_DSV41_SLOT_BYTES}, Gluon Petit's DeepSeek V4.1 Flash)")
    ap.add_argument("--ts-src", default=None, help="TokenSpeed tree whose plan_slot_moves plans the moves")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    import torch
    maps = [torch.load(p, weights_only=True)["physical_to_logical_map"].to(torch.int64) for p in (a.plan1, a.plan2)]
    if maps[0].shape != maps[1].shape:
        raise SystemExit(f"plans of shape {tuple(maps[0].shape)} and {tuple(maps[1].shape)}: one slot count only")
    if a.ranks < 1 or maps[0].shape[1] % a.ranks:
        ap.error(f"--ranks {a.ranks} does not divide {maps[0].shape[1]} slots")
    plan = load_plan_slot_moves(a.ts_src) if a.ts_src else None
    layers = a.layers if a.layers is not None else list(range(maps[0].shape[0]))
    out = []
    cols = ["layer", "changed slots", "busiest rank's changed"] + (
        ["max recv", "max send", "max local", "max free-riders", "max received GB"] if plan else [])
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for layer in layers:
        d = plan_switch_diff(maps[0][layer], maps[1][layer], a.ranks)
        rec = {"layer": layer, **d}
        cells = [str(layer), str(d["changed"]), str(max(d["changed_by_rank"]))]
        if plan:
            per = [moves_bytes(plan(maps[0][layer], maps[1][layer], ep_rank=r, ep_rank_nodes=(0,) * a.ranks,
                                    num_local=d["slots_per_rank"]), a.slot_bytes) for r in range(a.ranks)]
            rec["moves_by_rank"] = per
            cells += [str(max(m[k] for m in per)) for k in ("recv", "send", "local_copy", "free_rider")]
            cells.append("%.3f" % (max(m["bytes_received"] for m in per) / 1e9))
        out.append(rec)
        print("| " + " | ".join(cells) + " |")
    summary = {"changed": sum(r["changed"] for r in out), "layers": len(out)}
    if plan:
        by_rank = [sum(r["moves_by_rank"][k]["bytes_received"] for r in out) for k in range(a.ranks)]
        summary.update(bytes_received_by_rank=by_rank, max_bytes_received=max(by_rank),
                       bytes_local_written_by_rank=[sum(r["moves_by_rank"][k]["bytes_local_written"] for r in out)
                                                    for k in range(a.ranks)])
    print(f"\n{summary['changed']} slots change over {summary['layers']} layers"
          + (f"; the busiest rank receives {summary['max_bytes_received'] / 1e9:.3f} GB" if plan else ""))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"plans": [a.plan1, a.plan2], "ranks": a.ranks,
                                                "slot_bytes": a.slot_bytes, "layers": out, "summary": summary},
                                               indent=1) + "\n")
    return 0


def resolve_accessor(accessor: str):
    """The slot accessor function MODULE:FUNCTION from the TokenSpeed on sys.path."""
    module, _, function = accessor.partition(":")
    return getattr(importlib.import_module(module), function)


def plan_profile(mod, profile, logical: int):
    """The test profile of a plan's logical experts: the timed profile itself for a permutation, else the profile of
    the same geometry with ``logical`` experts (dsv41_flash for a replicated dsv41_flash_r32)."""
    if logical == profile.experts:
        return profile
    for p in mod._PROFILES.values():
        if (p.experts, p.top_k, p.hidden, p.logical_intermediate, p.compute_intermediate) == (
                logical, profile.top_k, profile.hidden, profile.logical_intermediate, profile.compute_intermediate):
            return p
    raise SystemExit(f"--switch-to: no test profile of {logical} experts with {profile.name}'s geometry")


def plan_layer(mod, profile, plan, row, rank: int, ws: int, device):
    """A test layer whose slot j holds the test's weights of logical expert row[j] (the test's _weights of the
    logical profile, computed for the rank that owns that expert under the trivial placement), processed by
    kernel_moe_process_weights: the layer a plan's placement serves."""
    import torch
    logical = int(row.max()) + 1
    lp = plan_profile(mod, profile, logical)
    layer = mod._TestMoeLayer(profile, ws, device)
    local, lepr = profile.experts // ws, logical // ws
    names = [n for n in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "w13_weight_bias",
                         "w2_weight_bias") if getattr(layer, n, None) is not None]
    sources = {}
    with torch.no_grad():
        for j in range(local):
            e = int(row[rank * local + j])
            if e // lepr not in sources:
                tmp = mod._TestMoeLayer(lp, ws, device)
                mod._weights(tmp, lp, e // lepr, ws)
                sources[e // lepr] = tmp
            for n in names:
                getattr(layer, n).data[j].copy_(getattr(sources[e // lepr], n).data[e % lepr])
    del sources
    mod.kernel_moe_process_weights(plan, layer)
    return layer


class P2PTimer:
    """Events around the P2P batch of ExpertLocationUpdater._move_weights: wraps torch.distributed.batch_isend_irecv
    while active, recording an event before the batch and one after its last work's wait() on the current stream."""

    def __init__(self, dist):
        self.dist, self.pairs = dist, []

    def __enter__(self):
        import torch
        self.orig = self.dist.batch_isend_irecv
        timer = self

        def batch(ops):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            works = timer.orig(ops)
            timer.pairs.append((start, end))

            class Timed:
                def __init__(self, work, last):
                    self.work, self.last = work, last

                def wait(self):
                    out = self.work.wait()
                    if self.last:
                        end.record()
                    return out
            return [Timed(w, i == len(works) - 1) for i, w in enumerate(works)]
        self.dist.batch_isend_irecv = batch
        return self

    def __exit__(self, *exc):
        self.dist.batch_isend_irecv = self.orig
        return False

    def ms(self):
        return sum(s.elapsed_time(e) for s, e in self.pairs)


def switch_run(a, mod, profile, plan, rank: int, ws: int, device, ts_src) -> dict:
    """--switch-to: per rank, a layer built at --placement (plan_layer) behind main's live dispatch (the per-row hash
    over the placement's device replica table, row_hash_columns) captured in one graph; then --reps moves between
    the two plans (A->B, B->A, ...) of that layer's slots by ExpertLocationUpdater over the EP group (plan_slot_moves, every rank's slot
    tensors from --slot-accessor), each timed (the apply's events, its P2P batch's events (P2PTimer), the rest local
    copies and the table switch, and host time) and followed by a replay checked bit for bit against a layer built
    at the target plan (eager) and by the slot tensors' bytes against that layer's. Returns this rank's record."""
    import torch
    import torch.distributed as dist
    from tokenspeed.runtime.moe import expert_location_updater as elu
    from tokenspeed.runtime.moe.expert_location import ExpertLocationMetadata
    from tokenspeed.runtime.moe.expert_rebalance import plan_slot_moves
    accessor = resolve_accessor(a.slot_accessor)
    rows = {}
    for name, path in (("A", a.placement), ("B", a.switch_to)):
        rows[name], logical = placement_row(path, a.count_layer, profile.experts)
    if int(rows["B"].max()) + 1 != logical:
        raise SystemExit("--switch-to: the two plans place different expert counts")
    live = plan_layer(mod, profile, plan, rows["A"], rank, ws, device)  # the layer whose slots move
    refs = {k: plan_layer(mod, profile, plan, rows[k], rank, ws, device) for k in rows}  # built at each plan
    tensors = tuple(accessor(live))
    slot_bytes = sum(t[0].numel() * t.element_size() for t in tensors)
    nodes = (0,) * ws
    placement = ExpertLocationMetadata.from_physical_to_logical_map(
        rows["A"].view(1, -1).to(device), logical, ep_size=ws, ep_rank=rank, ep_rank_nodes=nodes)
    updater = elu.ExpertLocationUpdater(placement, {0: tensors}, process_group=dist.group.WORLD,
                                        peer_ranks=list(range(ws)), ep_rank=rank, all_to_all_ep=True,
                                        num_groups=None, num_nodes=1)
    updater.prewarm()
    count = a.tokens[0]
    counts = [count] * ws
    x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
    ids, weights = mod._routing(count, rank, profile, ws, device)
    refresh, run = mod._closures(x, ids, weights, profile, rank, ws, device, count, counts, plan, live)
    refresh(0)
    gen = torch.Generator(device="cpu").manual_seed(a.seed * 1009 + rank)
    recorded = count_weight(load_counts(a.counts, a.count_kind), a.count_layer, logical)
    logical_ids = draw_counts(recorded, None, count, profile.top_k, gen).to(device)
    row_index = torch.arange(count, device=device).unsqueeze(1)
    table = placement.logical_to_all_physical_map[0]  # views the switch rewrites in place
    valid = placement.logical_to_all_physical_map_num_valid[0]

    def dispatch_and_run():
        cols = row_hash_columns(row_index, rank, valid[logical_ids].long())
        ids.copy_(table[logical_ids, cols].to(ids.dtype))
        return run()

    dispatch_and_run()
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = dispatch_and_run()

    def reference(name):
        ref_ids = replica_router(rows[name], logical, "row", a.count_layer, rank, ws, None)(logical_ids.cpu())
        ids_b = ref_ids.to(ids.dtype).to(device)
        return mod._closures(x, ids_b, weights, profile, rank, ws, device, count, counts, plan, refs[name])[1]()

    graph.replay()
    torch.cuda.synchronize()
    before = {"replay_equals_plan": bool(torch.equal(captured, reference("A")))}
    reps, current = [], "A"
    for i in range(a.reps):
        target = "B" if current == "A" else "A"
        moves = plan_slot_moves(rows[current], rows[target], ep_rank=rank, ep_rank_nodes=nodes,
                                num_local=profile.experts // ws)
        torch.cuda.synchronize()
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with P2PTimer(elu.dist) as p2p:
            t0 = time.perf_counter()
            start.record()
            updater.apply([0], rows[target].view(1, -1).clone(), {0: moves})
            end.record()
            torch.cuda.synchronize()
            host_ms = (time.perf_counter() - t0) * 1e3
        apply_ms, p2p_ms = start.elapsed_time(end), p2p.ms()
        graph.replay()
        torch.cuda.synchronize()
        reps.append({"rep": i, "from": current, "to": target, **moves_bytes(moves, slot_bytes), "apply_ms": apply_ms,
                     "p2p_ms": p2p_ms, "local_ms": apply_ms - p2p_ms, "host_ms": host_ms,
                     "replay_equals_target": bool(torch.equal(captured, reference(target))),
                     "slots_equal_target": all(bool(torch.equal(t, u)) for t, u in
                                               zip(accessor(live), accessor(refs[target])))})
        current = target
        dist.barrier()
    return {"rank": rank, "slot_bytes": slot_bytes, "before": before, "reps": reps,
            "plan_diff": plan_switch_diff(rows["A"], rows["B"], ws)}


def push_chain_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="petit_layer.py --push-chain", description=(
        "Petit's dispatch push at served rows: per drawn step, the busiest producer block's serial row steps "
        "under the default copy and the pipelined copy (TOKENSPEED_PETIT_PIPELINED_DISPATCH), from TokenSpeed "
        "expert-load records (see push_tasks, push_steps). Median over --steps of each step's maximum."))
    ap.add_argument("--counts", nargs="+", required=True, help="TokenSpeed *.expert-load.pt records")
    ap.add_argument("--count-kind", choices=COUNT_KINDS, default="all")
    ap.add_argument("--count-layer", type=int, nargs="+", required=True)
    ap.add_argument("--placement", help="a permutation plan (physical_to_logical_map); default: trivial")
    ap.add_argument("--case", action="append", required=True, metavar="T:P:W",
                    help="rows a rank, producer blocks (the call's cta geometry) and waves of the stage-1 block")
    ap.add_argument("--ranks", type=int, required=True, help="source ranks (the expert-parallel size)")
    ap.add_argument("--experts", type=int, required=True, help="routed experts of the model")
    ap.add_argument("--top-k", type=int, required=True, help="experts a token routes to")
    ap.add_argument("--steps", type=int, default=5, help="drawn steps per (layer, rows)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    cases = []
    for c in a.case:
        try:
            t, p, w = (int(x) for x in c.split(":"))
        except ValueError:
            ap.error(f"--case {c}: give T:P:W")
        if t < 0 or p < a.ranks or p % a.ranks or w < 1:
            ap.error(f"--case {c}: P must be a positive multiple of --ranks, W positive")
        cases.append((t, p, w))
    if a.experts % a.ranks or a.steps < 1:
        ap.error("--experts must divide by --ranks; --steps >= 1")
    counts = load_counts(a.counts, a.count_kind)
    cols = ["layer", "rows a rank", "producers", "waves", "routes a source", "max rows (source, expert)",
            "busiest producer: default steps", "pipelined steps", "default lists with rows", "default rows",
            "pipelined rows", "mean producer: default steps", "pipelined steps"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for layer in a.count_layer:
        weight = count_weight(counts, layer, a.experts)
        slots = placement_slots(a.placement, layer, a.experts) if a.placement else None
        for t, p, w in cases:
            gen = torch.Generator().manual_seed(a.seed * 1009 + layer)
            draws = [push_chain_step(weight, slots, t, a.ranks, a.top_k, [(p, w)], gen) for _ in range(a.steps)]
            med = lambda f: statistics.median(f(d) for d in draws)  # noqa: E731
            row = [layer, t, p, w, t * a.top_k, med(lambda d: d["max_rows_source_expert"])]
            row += [med(lambda d, k=k: d[(p, w)][k])
                    for k in ("default", "pipelined", "lists", "rows", "pipelined_rows")]
            row += ["%.1f" % med(lambda d, k=k: d[(p, w)][k]) for k in ("mean_default", "mean_pipelined")]
            print("| " + " | ".join(str(x) for x in row) + " |")
    return 0


def stage_balance_main(argv) -> int:
    ap = argparse.ArgumentParser(prog="petit_layer.py --stage-balance", description=(
        "Per --stages run the slowest rank's s1 + s2 against the mean rank's (stage_balance_runs); with --counts a "
        "per-rank fit of s1 and s2 on routes received and the busiest expert's expected rows (fit_stage, from the "
        "records' shares and the run's placement), and with --predict that fit summed over the records' layers for "
        "other placements at --predict-tokens rows a rank: expected loads and --predict-steps drawn steps."))
    ap.add_argument("json", nargs="+")
    ap.add_argument("--counts", nargs="+", help="TokenSpeed expert load records (files or directories)")
    ap.add_argument("--count-kind", default="decode", choices=("all", "decode", "prefill"))
    ap.add_argument("--placement-dir", help="look up each run's placement file name here (the runs record their path)")
    ap.add_argument("--predict", action="append", default=[], metavar="NAME=PLAN",
                    help="PLAN: none (identity), a .pt with physical_to_logical_map (any slots a layer), or "
                         "replicas:N (TokenSpeed vector_lpt over the records' decode and prefill counts, 384 + N slots)")
    ap.add_argument("--predict-tokens", type=int, help="rows a rank of the predicted steps (required with --predict)")
    ap.add_argument("--predict-steps", type=int, default=0, help="drawn steps a layer (0: expected loads only)")
    ap.add_argument("--replica-choice", "--replica-dispatch", dest="replica_choice", default="route",
                    choices=("route", "source", "row"),
                    help="a drawn route's replica: route (uniform per route: the per-route hash), source (the static "
                         "all-to-all map) or row (main's live per-row hash of the token's row)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ts-src", default=os.environ.get("TS_SRC"), help="TokenSpeed tree for replicas:N")
    ap.add_argument("--json-out", help="the runs, fits and predictions as JSON")
    ap.add_argument("--per-layer", action="store_true", help="also each prediction's per-layer table")
    a = ap.parse_args(argv)
    if a.predict and a.predict_tokens is None:
        ap.error("--predict needs --predict-tokens (the rows a rank of the predicted steps)")
    counts = load_counts(a.counts, a.count_kind) if a.counts else None
    runs, points = [], {"s1": [], "s2": []}
    world, topk = 8, 6
    for path in a.json:
        record = json.loads(Path(path).read_text())
        world, topk = record.get("world_size", world), record.get("profile", {}).get("top_k", topk)
        hot = None
        args = record.get("args", {})
        if counts is not None and args.get("count_layer") is not None:
            import torch
            L = args["count_layer"]
            share = (counts[L].double() / counts[L].sum()).tolist()
            pl = args.get("placement")
            if pl and a.placement_dir:
                pl = str(Path(a.placement_dir) / Path(pl).name)
            e = len(share)
            p2l = (torch.load(pl, weights_only=True)["physical_to_logical_map"][L].tolist() if pl else list(range(e)))
            ws = record.get("world_size", 8)
            hot = {}  # the busiest-expert rows of each result's token count
            for r in record["results"]:
                total = r["tokens_per_gpu"] * ws * record["profile"]["top_k"]
                hot[r["tokens_per_gpu"]] = rank_loads(share, p2l, len(p2l) // ws, total)[1]
        for run in stage_balance_runs(record, hot):
            runs.append(run)
            if run["hot"] and run["routes"]:
                for k in range(len(run["routes"])):
                    points["s1"].append((run["routes"][k], run["hot"][k], run["s1"][k]))
                    points["s2"].append((run["routes"][k], run["hot"][k], run["s2"][k]))
    fits = {k: fit_stage(v) for k, v in points.items() if v} if counts is not None else {}
    fits = {k: v for k, v in fits.items() if v}
    predictions = []
    if a.predict:
        if counts is None or len(fits) != 2:
            ap.error("--predict needs --counts and runs to fit s1 and s2")
        import torch
        ws, top_k = world, topk   # the runs' EP size and top-k
        for item in a.predict:
            name, _, plan = item.partition("=")
            layers = counts.shape[0]
            if plan == "none":
                p2l = [list(range(counts.shape[1]))] * layers
            elif plan.startswith("replicas:"):
                if not a.ts_src:
                    ap.error("replicas:N needs --ts-src")
                both = torch.stack([load_counts(a.counts, "decode"), load_counts(a.counts, "prefill")])
                p2l = vector_lpt_module(a.ts_src).rebalance_experts(
                    both, counts.shape[1] + int(plan.split(":", 1)[1]), ws)[0].tolist()
            else:
                p2l = torch.load(plan, weights_only=True)["physical_to_logical_map"].tolist()
            spr = len(p2l[0]) // ws
            gen = torch.Generator().manual_seed(a.seed)
            tot = dict(w_max=0.0, w_mean=0.0, imbalance_us=0.0)
            drawn = dict(w_max=0.0, imbalance_us=0.0, busiest_over_mean=0.0) if a.predict_steps else None
            per_layer = []
            for L in range(layers):
                share = (counts[L].double() / counts[L].sum()).tolist()
                routes, hot = rank_loads(share, p2l[L], spr, a.predict_tokens * ws * top_k)
                pb = predict_balance(list(fits.values()), routes, hot)
                for k in tot:
                    tot[k] += pb[k]
                row = dict(layer=L, expected_busiest_over_mean=max(routes) / (sum(routes) / ws),
                           expected_imbalance_us=pb["imbalance_us"])
                if a.predict_steps:
                    weight = count_weight(counts, L, counts.shape[1])
                    bm = im = 0.0
                    for _ in range(a.predict_steps):
                        rt, ht = step_draw_loads(weight, p2l[L], spr, a.predict_tokens, ws, top_k, gen, a.replica_choice)
                        q = predict_balance(list(fits.values()), rt, ht)
                        drawn["w_max"] += q["w_max"] / a.predict_steps
                        drawn["imbalance_us"] += q["imbalance_us"] / a.predict_steps
                        drawn["busiest_over_mean"] += max(rt) / (sum(rt) / ws) / a.predict_steps / layers
                        bm += max(rt) / (sum(rt) / ws) / a.predict_steps
                        im += q["imbalance_us"] / a.predict_steps
                    row.update(drawn_busiest_over_mean=bm, drawn_imbalance_us=im)
                per_layer.append(row)
            predictions.append(dict(name=name, plan=plan, slots=len(p2l[0]), tokens=a.predict_tokens, layers=layers,
                                    steps=a.predict_steps, choice=a.replica_choice, drawn=drawn, per_layer=per_layer,
                                    **tot))
    print(stage_balance_markdown(runs, fits, predictions))
    if a.per_layer and predictions:
        print("\nPer layer, busiest/mean routes expected / drawn (mean over steps) and predicted imbalance us expected / "
              "drawn:\n")
        print("| layer | " + " | ".join(p["name"] for p in predictions) + " |")
        print("|---|" + "---|" * len(predictions))
        for L in range(len(predictions[0]["per_layer"])):
            cells = []
            for p in predictions:
                r = p["per_layer"][L]
                d = (f" / {r['drawn_busiest_over_mean']:.4f}" if "drawn_busiest_over_mean" in r else "")
                e = (f" / {r['drawn_imbalance_us']:.1f}" if "drawn_imbalance_us" in r else "")
                cells.append(f"{r['expected_busiest_over_mean']:.4f}{d}; {r['expected_imbalance_us']:.1f}{e} us")
            print(f"| {L} | " + " | ".join(cells) + " |")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(dict(runs=runs, fits=fits, predictions=predictions), indent=1))
    return 0


def summary_table(record: dict) -> str:
    """Markdown table of one output JSON: verdicts and max-over-ranks / per-rank timings (ms)."""
    modes = [m for m in ("eager", "graph") if m in record["results"][0]["timing_ms"]]
    head = ["tokens/GPU", "candidate", "launched", "pass", "max abs err", "max rel err", "graph==eager",
            "1st call compiled (ranks)"]
    for m in modes:
        head += [f"{m} max-over-ranks median [min, max]", f"{m} per-rank medians"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in record["results"]:
        compiled = sum(v["first_call"]["compiled"] for v in r["per_rank"])
        cells = [str(r["tokens_per_gpu"]), r.get("candidate", "petit"), r.get("launched", ""),
                 "PASS" if r["pass"] else "FAIL", f"{r['max_abs_err']:.3g}",
                 f"{r['max_rel_err']:.3g}", str(r["graph_equals_eager"]), f"{compiled}/{len(r['per_rank'])}"]
        for m in modes:
            t = r["timing_ms"][m]
            mx = t["max_over_ranks_ms"]
            cells.append(f"{mx['median']:.4f} [{mx['min']:.4f}, {mx['max']:.4f}]")
            cells.append(" / ".join(f"{p['median']:.4f}" for p in t["per_rank_ms"]))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def fit_table(rows: list[dict], layers: int = 40, chunks: tuple[int, ...] = (), cap: int = 1024) -> str:
    """Per-call time against rows per GPU, from --rows CSV rows: per group (profile, routing, mode,
    active_ranks, candidate) the median [min, max] over repetitions of max_over_ranks_median_ms per
    tokens_per_gpu, the least-squares line t = a + b x rows over those medians, the fixed share a/t,
    `layers` x t (Petit ms per step at that chunk), and for each chunk C in `chunks` the Petit ms of C
    split into ceil(C/cap) calls (calls of `cap` rows at the measured median, the remainder at the
    line) against one `cap`-row chunk."""
    groups: dict[tuple, dict[int, list[float]]] = {}
    for r in rows:
        key = (r["profile"], r["routing"], r["mode"], str(r["active_ranks"]), r.get("candidate", "petit"))
        groups.setdefault(key, {}).setdefault(int(r["tokens_per_gpu"]), []).append(float(r["max_over_ranks_median_ms"]))
    out = []
    for key, by_n in sorted(groups.items()):
        ns = sorted(by_n)
        med = {n: statistics.median(by_n[n]) for n in ns}
        if len(ns) >= 2:
            mx, my = statistics.fmean(ns), statistics.fmean(med[n] for n in ns)
            b = sum((n - mx) * (med[n] - my) for n in ns) / sum((n - mx) ** 2 for n in ns)
            a = my - b * mx
        else:
            a, b = med[ns[0]], 0.0
        out.append(f"### {key[0]} routing={key[1]} mode={key[2]} active_ranks={key[3]} candidate={key[4]}\n")
        out.append(f"fit t = {a:.4f} ms + {b * 1000:.4f} us x rows over rows {ns[0]}..{ns[-1]}\n")
        out.append(f"| rows | median [min, max] ms | n | fit ms | residual ms | fixed share a/t | {layers} layers ms |")
        out.append("|---|---|---|---|---|---|---|")
        for n in ns:
            v = by_n[n]
            f = a + b * n
            out.append(f"| {n} | {med[n]:.4f} [{min(v):.4f}, {max(v):.4f}] | {len(v)} | {f:.4f} | "
                       f"{med[n] - f:+.4f} | {a / med[n]:.0%} | {layers * med[n]:.2f} |")
        if chunks:
            one = med.get(cap, a + b * cap)
            out.append(f"\n| chunk tokens | calls of <= {cap} | Petit ms per chunk ({layers} layers) | "
                       f"vs one {cap}-row chunk | per 1,000 tokens ms |")
            out.append("|---|---|---|---|---|")
            for c in chunks:
                full, rem = divmod(c, cap)
                calls = full + (1 if rem else 0)
                ms = layers * (full * one + (a + b * rem if rem else 0.0))
                out.append(f"| {c} | {calls} | {ms:.2f} | {ms / (layers * one):.2f}x | {ms / c * 1000:.2f} |")
        out.append("")
    return "\n".join(out)


def project_step(rows: list[dict], *, baseline: str, target_profile: str, target_layers: int,
                 draft_profile: str | None = None, draft_layers: int = 0, draft_active_ranks: str | None = None,
                 draft_tokens: str | None = None, metric: str = "max_over_ranks_median_ms") -> list[dict]:
    """Per switch set and case, the change of the call (median over repetitions of ``metric``, ms)
    against the ``baseline`` switch set at the same (profile, mode, active_ranks, tokens_per_gpu,
    candidate, post). Rows of ``target_profile`` also get the projected change per decode step:
    target_layers x their change + draft_layers x the ``draft_profile`` change at ``draft_tokens``
    rows on ``draft_active_ranks`` active ranks (same switch set; None where that draft row is
    missing). Negative = saving."""
    if draft_layers and None in (draft_profile, draft_active_ranks, draft_tokens):
        raise ValueError("draft_layers > 0 needs draft_profile, draft_active_ranks and draft_tokens")
    groups: dict = {}
    for r in rows:
        key = (r["profile"], r["mode"], str(r["active_ranks"]), str(r["tokens_per_gpu"]), r.get("candidate", "petit"),
               r.get("post") or "none", r.get("petit_switches") or "off")
        groups.setdefault(key, []).append(float(r[metric]))
    med = {k: statistics.median(v) for k, v in groups.items()}
    out = []
    for (profile, mode, act, tok, cand, post, sw), value in sorted(med.items()):
        base = med.get((profile, mode, act, tok, cand, post, baseline))
        if sw == baseline or base is None:
            continue
        delta_us = (value - base) * 1000.0
        row = {"profile": profile, "mode": mode, "active_ranks": act, "tokens_per_gpu": tok, "candidate": cand,
               "post": post, "switches": sw, "baseline_us": round(base * 1000.0, 2), "call_us": round(value * 1000.0, 2),
               "delta_us": round(delta_us, 2)}
        if profile == target_profile and not draft_layers:
            row["draft_delta_us"] = None
            row["step_delta_ms"] = round(target_layers * delta_us / 1000.0, 3)
        elif profile == target_profile:
            # a fused post exists only against the post op it replaces, in the draft too; else the draft
            # term is the run without a post op
            draft_post = post if "post=fused" in sw.split(";") else "none"
            draft = (draft_profile, mode, str(draft_active_ranks), str(draft_tokens), cand, draft_post)
            d_draft, b_draft = med.get((*draft, sw)), med.get((*draft, baseline))
            draft_us = (d_draft - b_draft) * 1000.0 if d_draft is not None and b_draft is not None else None
            row["draft_delta_us"] = None if draft_us is None else round(draft_us, 2)
            row["step_delta_ms"] = (None if draft_us is None else
                                    round((target_layers * delta_us + draft_layers * draft_us) / 1000.0, 3))
        out.append(row)
    return out


def read_rows(paths: list[str], where: list[str]) -> list[dict]:
    """The rows of --rows CSVs whose columns match every NAME=VALUE of ``where``."""
    rows = [r for path in paths for r in csv.DictReader(open(path, newline=""))]
    for w in where:
        k, v = w.split("=", 1)
        rows = [r for r in rows if str(r.get(k)) == v]
    return rows


COMMON_ARMS = ("off", "local", "common")
COMMON_ENDPOINTS = ("add", "consumer")


def __getattr__(name):
    if name in ("COMMON_MIX", "COMMON_PLANS", "COMMON_COUNTS"):
        return petit_joint.experiment_inputs()[name]
    raise AttributeError(name)


def common_vectors():
    """Local input extents and the counts available to the caller, in collective order."""
    mix = petit_joint.experiment_inputs()["COMMON_MIX"]
    for name, (_, full, new, decode) in mix.items():
        yield name, full, full
        if name in ("mix4", "mix8"):
            short = [min(n, 128 * p + 6 * d) for n, p, d in zip(full, new, decode)]
            yield name + "-short", short, full
    for shift in range(8):
        for edge in (26933, 26934):
            rows = mix["mix7"][1].copy()
            rows[3] = edge
            rows = rows[shift:] + rows[:shift]
            yield f"edge{edge}-r{rows.index(edge)}", rows, rows
    rows = [32768, 26934, 26933, 4096, 4095, 656, 1, 0]
    yield "idle", rows, rows


def common_settings(args, switches):
    if switches != {SHARE_INPUT: "0"}:
        raise ValueError(f"common prompt requires only {SHARE_INPUT}=0 among Petit switches")
    required = dict(profile="dsv41_flash_r32", mode="eager", capacity=32768, routing="counts",
                    count_kind="all", count_layer=9, replica_dispatch="hash", weights="same", seed=0,
                    layers=4, reference="route-i8", shared_expert="fork", router_standin=True, exact_io=True,
                    post="none", candidates=None, stage2_tile="petit", stages=False, hops=False, common_prompt=True)
    if (any(args[k] != v for k, v in required.items()) or args["active_ranks"] not in (8, None)
            or not args["placement"] or not args["counts"] or args["tokens"] not in ([32768], [32768, 26934])
            or (args["check_only"] and args["diagnostic"]) or args["reps"] < 3
            or args["iters"] < 1 or args["warmup"] < 1):
        raise ValueError("common prompt needs placed layer 9 eager settings, separate check and diagnostic runs")
    return "check" if args["check_only"] else "diagnostic" if args["diagnostic"] else "timed"


def common_schedule(phase, reps, index):
    yield from petit_joint.rotation(phase, reps, index, COMMON_ARMS, COMMON_ENDPOINTS)


def expected_common_launch(arm, rows, counts):
    eligible = petit_joint.eligible_rows("prompt", rows)
    fused = eligible and (arm == "local" or arm == "common" and min(counts) >= 26934)
    decode = 0 < rows <= 1024
    kernels = (["Stage12Combine"] if fused else ["Stage12", "Combine"] if decode
               else ["Stage1", "Stage2", "Combine"])
    return dict(fused=fused, capable=max(counts) >= 4096, i8=rows >= 4096, kernels=kernels,
                producers=192 if rows < 512 else 56, compute_inter=2304 if fused or decode else 0)


def select_common_arm(module, arm):
    if arm not in COMMON_ARMS or not hasattr(module, "kCommonPrompt") or not hasattr(module, "kFusedPromptForced"):
        raise ValueError("common prompt needs the integrated Petit implementation and a known arm")
    module.kFusedPromptForced = False if arm == "off" else None
    module.kCommonPrompt = arm == "common"


@contextmanager
def observe_common_launch(module, expected, mark=None):
    """Observe actual kernel[grid] calls and format requests outside unmarked repetitions."""
    from unittest.mock import patch
    seen = []
    requests = []
    cls = module.MegaMoESolutionAdapter
    original = cls.Kernels

    def request(adapter, external, m64, w8, reduce_routes, **kw):
        if (not reduce_routes or kw.get("ready_tiles") or kw.get("share_input")
                or kw.get("fused_prompt") and (kw.get("input_bf16") or not external)):
            raise ValueError("unexpected common prompt input or reduction mode")
        requests.append(dict(producers=adapter.Config.kProducerBlocks, fused=kw.get("fused_prompt", False),
                             capable=kw.get("route_i8_capable", False),
                             i8=kw.get("route_i8", False), compute_inter=kw.get("compute_inter", 0)))
        return original(adapter, external, m64, w8, reduce_routes, **kw)

    def observe(name):
        if name.endswith(".start"):
            seen.append(name.split(".")[0])
        if mark:
            mark(name)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cls, "Kernels", request))
        stack.enter_context(patch.object(Stages, "mark", observe))
        for kernel in ("Stage1", "Stage2", "Stage12", "Stage12Combine", "Combine"):
            name = "MegaMoE" + kernel
            wrapper = _MarkedLaunch(getattr(module, name), kernel + ".start", kernel + ".end")
            stack.enter_context(patch.object(module, name, wrapper))
        yield requests
    if len(requests) != 1:
        raise ValueError(f"expected one Petit request, got {requests}")
    requests[0]["kernels"] = seen
    if requests[0] != expected:
        raise ValueError(f"wrong launch: got {requests[0]}, expected {expected}")


def common_inputs(a):
    """Verify the logical load by source and both physical-to-logical rows, independent of torch.save metadata."""
    import torch
    inputs = petit_joint.experiment_inputs()
    files = count_files(a.counts)
    sources = torch.stack([load_counts([str(f)])[9] for f in files])
    if output_digest([sources]) != inputs["COMMON_COUNTS"]:
        raise ValueError("wrong all-step layer 9 counts or source order")
    row, logical = placement_row(a.placement, 9, 416)
    fresh = vector_lpt_module(a.ts_src).rebalance_experts(sources.sum(0)[None, None, :], 416, 8)[0][0]
    plans = dict(placed=row, replanned=fresh)
    if logical != 384 or {k: output_digest([v]) for k, v in plans.items()} != inputs["COMMON_PLANS"]:
        raise ValueError("wrong placement snapshot")
    return plans


def common_excluded(name, plans):
    """In the idle stress case, rank zero receives nothing in either placement."""
    import torch
    if name == "idle":
        return torch.cat([row[:52] for row in plans.values()]).unique()
    return None


def common_load(per_rank, rows):
    """Destination work from the checked physical sends, preserving the full 8 by 416 matrix."""
    if len(per_rank) != 8:
        raise ValueError("incomplete EP8 record")
    sends = [v["sends"] for v in per_rank]
    for n, sent in zip(rows, sends):
        if len(sent) != 416 or any(type(x) is not int or x < 0 for x in sent) or sum(sent) != n * 6:
            raise ValueError("invalid per-slot sends")
    slots = list(map(sum, zip(*sends)))
    by_rank = [slots[i:i + 52] for i in range(0, 416, 52)]
    if rows[-1] == 0 and (sum(by_rank[0]) or not sum(by_rank[-1])):
        raise ValueError("need an empty destination and an idle source with inbound work")
    return dict(routes=list(map(sum, by_rank)), hottest_slot=list(map(max, by_rank)),
                blocks32=[sum((x + 31) // 32 for x in group) for group in by_rank],
                tiles128=[sum((x + 127) // 128 for x in group) for group in by_rank])


def exact_digests(hashes, fields):
    return set(hashes) == set(fields) and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())


def valid_times(samples, iters):
    return len(samples) == iters and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples)


def compare_repetitions(a, b):
    """Compare lists of per-repetition medians using the toolkit's range verdict."""
    def summary(values):
        return statistics.median(values), min(values), max(values)

    return _range_compare().compare(summary(a), summary(b))


def common_rank_check(v, rank, rows, counts):
    if v["rank"] != rank or v["reference"] is not True or v["one_stream"] is not True:
        raise ValueError(f"rank {rank}: unsuccessful independent check")
    keys = {"input", "wire", "routed", "add", "consumer", "logical"}
    if not exact_digests(v["sha256"], keys):
        raise ValueError(f"rank {rank}: incomplete exact outputs")
    for arm in COMMON_ARMS:
        check = v["arms"][arm]
        expected = expected_common_launch(arm, rows[rank], counts)
        if (check["eager"] != expected or check["capture"] != expected or check["replay_exact"] is not True
                or check["eager_exact"] is not True or check["progress"] is not True):
            raise ValueError(f"rank {rank}: {arm} wrong launch, progress or output")


def common_diagnostic_check(diag, launch, rows):
    names = [k + suffix for k in launch["kernels"] for suffix in (".start", ".end")]
    main = ["begin", "router", *names, "routed", "join", "add", "consumer"]
    shared = ["router", "gate_up", "down", "join"] if rows else []
    t = diag["device_ms"]
    if (set(t) != set(main + shared) or any(not math.isfinite(x) or x < 0 for x in t.values())
            or any(t[a] > t[b] for path in (main, shared) for a, b in zip(path, path[1:]))
            or not 0 < diag["anchor_before_ns"] <= diag["anchor_after_ns"] <= diag["finished_ns"]
            or diag["launch"] != launch):
        raise ValueError("invalid diagnostic events or launch")


def check_common_header(record, phase, baseline):
    inputs = petit_joint.experiment_inputs()
    args = record["args"]
    if ((phase == "check" and args["common_check"]) or record["test"]["path"] != TEST_REL
            or not record["runtime"]["torch"] or not record["runtime"]["hip"]
            or any(not re.fullmatch("[0-9a-f]{64}", record["test"][k]) for k in ("sha256", "closures_sha256"))
            or args["route_summary"] or not args["ts_src"] or not args["out"]):
        raise ValueError("missing common prompt provenance")
    if (record["experiment"] != "common_prompt" or record["phase"] != phase or record["all_pass"] is not True
            or phase != common_settings(args, record["petit_switches"])
            or record["counts_sha256"] != inputs["COMMON_COUNTS"] or record["plans"] != inputs["COMMON_PLANS"]
            or len(record["runtime"]["devices"]) != 8
            or any(not dev.startswith("gfx950") for dev in record["runtime"]["devices"])):
        raise ValueError("wrong experiment, environment, phase or inputs")
    for owner in ("tokenspeed", "toolkit"):
        source = record[owner]
        if source["dirty_paths"] or not re.fullmatch("[a-f0-9]{40}", source["commit"]):
            raise ValueError(f"unknown or dirty {owner}")
    if baseline is not None:
        ignore = {"args", "phase", "results", "gpus"}
        if (args.keys() != baseline["args"].keys()
                or {k: v for k, v in record.items() if k not in ignore} !=
                {k: v for k, v in baseline.items() if k not in ignore}
                or any(args[k] != baseline["args"][k] for k in args
                       if k not in ("out", "check_only", "diagnostic", "traced_exit", "common_check"))):
            raise ValueError("precheck settings or revision drift")


def check_common_record(record, phase, baseline=None):
    """Validate every rank and repetition before reducing the unmarked samples."""
    check_common_header(record, phase, baseline)
    args = record["args"]
    cases = [(plan, *case) for plan in ("placed", "replanned") for case in common_vectors()]
    if len(record["results"]) != len(cases):
        raise ValueError("incomplete vector or placement coverage")
    summary = []
    for i, (result, (plan, name, rows, counts)) in enumerate(zip(record["results"], cases)):
        checks = result["per_rank"]
        if ([result[k] for k in ("plan", "case", "rows", "counts")] != [plan, name, rows, counts]
                or result["load"] != common_load(checks, rows)):
            raise ValueError(f"{name}: shape or load drift")
        if baseline is not None and checks != baseline["results"][i]["per_rank"]:
            raise ValueError(f"{name}: precheck input, launch or output drift")
        for rank, v in enumerate(checks):
            common_rank_check(v, rank, rows, counts)
            if plan == "replanned":
                other = record["results"][i - len(cases) // 2]["per_rank"][rank]
                for k in ("logical", "routed", "wire", "add", "consumer"):
                    if v["sha256"][k] != other["sha256"][k]:
                        raise ValueError(f"{name}: placement changed logical inputs or results")
        schedule = list(common_schedule(phase, args["reps"], i))
        if len(result["blocks"]) != len(schedule):
            raise ValueError(f"{name}: incomplete repetitions")
        for block, (rep, endpoint, arm) in zip(result["blocks"], schedule):
            samples = block["per_rank"]
            if ([block[k] for k in ("rep", "endpoint", "arm")] != [rep, endpoint, arm]
                    or not 0 < block["start_utc_ns"] < block["end_utc_ns"]
                    or len(samples) != 8 or block["exact"] is not True):
                raise ValueError(f"{name}: wrong arm order, ranks or postcheck")
            if phase == "diagnostic":
                for rank, diag in enumerate(samples):
                    common_diagnostic_check(diag, checks[rank]["arms"][arm]["eager"], rows[rank])
            else:
                if any(not valid_times(s, args["iters"]) for s in samples):
                    raise ValueError(f"{name}: invalid timing")
                reduced = dist_timing.reduce_repetition(samples)
                summary.append(dict(experiment="common_prompt", plan=plan, case=name, endpoint=endpoint,
                                    rep=rep, arm=arm, start_utc_ns=block["start_utc_ns"],
                                    end_utc_ns=block["end_utc_ns"], **reduced))
    return summary


def read_common(paths):
    if not 1 <= len(paths) <= 3:
        raise ValueError("use --read-common CHECK.json [TIMED.json [DIAGNOSTIC.json]]")
    petit_joint.experiment_inputs()
    check = None
    summaries = []
    for path, phase in zip(paths, petit_joint.PHASES):
        record = json.loads(Path(path).read_text())
        summaries.extend(check_common_record(record, phase, check))
        if check is None:
            check = record
    print(f"experiment=common_prompt exact_io=True phases={len(paths)} cases={len(check['results'])}")
    for case in check["results"]:
        print(json.dumps(dict(experiment="common_prompt", case=case["case"], plan=case["plan"], load=case["load"])))
    for row in summaries:
        print(json.dumps(row, allow_nan=False))
    if len(paths) == 3:
        for result in record["results"]:
            for block in result["blocks"]:
                print(json.dumps(dict(experiment="common_prompt", case=result["case"], plan=result["plan"], **block),
                                 allow_nan=False))
    if summaries:
        for result in check["results"]:
            for endpoint in COMMON_ENDPOINTS:
                key = dict(plan=result["plan"], case=result["case"], endpoint=endpoint)
                values = {}
                for arm in COMMON_ARMS:
                    values[arm] = [s["max_over_ranks_median_ms"] for s in summaries
                                   if s["arm"] == arm and all(s[k] == v for k, v in key.items())]
                for a, b in (("common", "local"), ("common", "off"), ("local", "off")):
                    print(json.dumps(dict(experiment="common_prompt", **key, comparison=f"{a}/{b}",
                                          **compare_repetitions(values[a], values[b]))))


def common_closures(source):
    """Add the minimum only to the experiment's copy of the distributed test closure."""
    maximum = "max_num_tokens_per_gpu=max(counts),"
    minimum = "min_num_tokens_per_gpu=min(counts),"
    if source.count(maximum) != 1:
        raise ValueError("distributed test must pass the common maximum at kernel_moe_apply")
    if "min_num_tokens_per_gpu" in source:
        if source.count(minimum) != 1:
            raise ValueError("unrecognized common minimum in test closure")
        return source
    return source.replace(maximum, maximum + " " + minimum)


def common_equal(actual, expected, where):
    import torch
    if (len(actual) != len(expected) or any(a.dtype != b.dtype or a.shape != b.shape
            or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a, b in zip(actual, expected))):
        raise ValueError(f"common prompt byte mismatch: {where}")


def common_gather(value):
    import torch.distributed as dist
    gathered = [None] * 8
    dist.all_gather_object(gathered, value)
    return gathered


def common_diagnostic(module, expected, mlp, call, n):
    """One marked fork. Bracket the completed anchor on the host's shared monotonic clock."""
    import torch
    import torch.distributed as dist
    events = EagerMarks()

    def mark(name):
        if f"0:{name}" in events.names:
            raise ValueError(f"duplicate diagnostic event {name}")
        events.mark(name)

    with observe_common_launch(module, expected, mark) as launches:
        hook = mlp.gate_up_proj.register_forward_hook(lambda *_: mark("gate_up"))
        try:
            anchor = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            dist.barrier()
            before = time.monotonic_ns()
            anchor.record()
            anchor.synchronize()
            after = time.monotonic_ns()
            mark("begin")
            outputs = call(mark)
            torch.cuda.synchronize()
            finish = time.monotonic_ns()
        finally:
            hook.remove()
    diag = dict(anchor_before_ns=before, anchor_after_ns=after, finished_ns=finish,
                device_ms={k.removeprefix("0:"): anchor.elapsed_time(e) for k, e in zip(events.names, events.events)},
                launch=launches[0])
    common_diagnostic_check(diag, expected, n)
    return outputs, diag


def common_case(a, mod, profile, plan, layer, rank, device, module, workspace, mlps, fork, router,
                row, draw, rows, counts, phase, index, exclude, precheck):
    import torch
    import torch.distributed as dist
    from tokenspeed.runtime.models.deepseek_v41 import v41_hc_post

    n = rows[rank]
    x = torch.empty((n, profile.hidden), dtype=torch.bfloat16, device=device)
    ids, weights = mod._routing(n, rank, profile, 8, device)
    refresh, run = mod._closures(x, ids, weights, profile, rank, 8, device, n, counts, plan, layer)
    refresh(0)
    slots, values = draw(n, exclude=exclude)
    ids.copy_(slots)
    weights.copy_(values)
    logical = row.to(device)[ids.long()]
    sent = mod._expert_counts(ids, 416)
    residual = x.unsqueeze(1).repeat(1, 4, 1)
    post = torch.ones((n, 4), device=device, dtype=torch.float32)
    comb = torch.eye(4, device=device).repeat(n, 1, 1)
    added = [torch.empty_like(x) for _ in mlps]
    inputs = (x, ids, weights, residual, post, comb)
    frozen = [t.clone() for t in inputs]
    layout = module._MegaMoESolution(workspace.config._solution_id).Workspace
    raw = workspace.heap.local_tensor().view(torch.uint8)
    offset = layout.kRankSymBufferBase + rank * layout.kSlotStride + layout.kRouteOutputSlotOffset
    wire = raw[offset:offset + layout.kRouteOutputBytes].view(32768, 6, 10240)[:n, :, :5280 if n >= 4096 else 10240]

    def words(start, size):
        return raw[start:start + size * 4].view(torch.int32)

    entries = words(layout.DirectPushEntryCountOffset(rank, 0), 256)
    fused_entry = words(layout.kLocalOffsetBase + module.FusedPrompt.kEntry, 1)
    epoch, entry = entries[0].item(), fused_entry.item()

    def progress(launch, calls):
        nonlocal epoch, entry
        epoch += calls
        entry += 256 * calls * int(launch["fused"])
        if (entries.tolist() != [epoch] * 256 or fused_entry.item() != entry
                or not torch.equal(mod._send_counts(layer, device, n)[:, epoch & 1], sent)):
            raise ValueError(f"rank {rank}: wrong launch count, fused progress or route counts")
        common_equal(inputs, frozen, "input drift")

    def switch(arm):
        torch.cuda.synchronize()
        dist.barrier()
        select_common_arm(module, arm)
        return expected_common_launch(arm, n, counts)

    def consume(out):
        return v41_hc_post(out, residual, post, comb) if n else residual

    calls = [with_shared_expert(run, "fork", mlp, x, out, fork, router) for mlp, out in zip(mlps, added)]

    def invoke(i, consumer, mark=None):
        fn = calls[i] if mark is None else with_shared_expert(run, "fork", mlps[i], x, added[i], fork, router, mark)
        routed = fn()
        if mark:
            mark("add")
        result = consume(added[i]) if consumer else None
        if mark:
            mark("consumer")
        return routed, added[i], result

    def block(consumer):
        return [invoke(i, consumer) for i in range(a.layers)]

    def check_outputs(outputs, consumer=True):
        common_equal([wire], [bytes_off], "weighted returns")
        for i, (routed, out, consumed) in enumerate(outputs):
            common_equal([routed, out], [routed_off, sums[i]], "routed and added BF16")
            if consumer:
                common_equal([consumed], [consumers[i]], "residual update")

    # Reference one logical draw, including the unflagged BF16 senders.
    arms = {}
    for arm in COMMON_ARMS:
        launch = switch(arm)
        if arm != "off":
            torch.bitwise_not(bytes_off, out=wire)
        with observe_common_launch(module, launch) as eager:
            first = invoke(0, True)
        progress(launch, 1)
        if arm == "off":
            bytes_off = wire.clone()
            routed_off = first[0].clone()
            mod._check_weighted_prompt(x, logical, weights, mod._PROFILES["dsv41_flash"], routed_off, n >= 4096)
            sums = [routed_off + mlp(x) if n else routed_off for mlp in mlps]
            consumers = [consume(out) for out in sums]
            if not all(t.dtype == torch.bfloat16 and torch.isfinite(t).all().item()
                       for t in [routed_off, *sums, *consumers]):
                raise ValueError("invalid off reference")
        check_outputs([first])
        # Warm the other shared MLPs before capturing. Reuse this heap across cases.
        check_outputs(block(True))
        progress(launch, a.layers)
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with observe_common_launch(module, launch) as captured:
            with torch.cuda.graph(graph):
                replay = invoke(0, True)
        torch.bitwise_not(bytes_off, out=wire)
        for t in replay:
            t.fill_(float("nan"))
        graph.replay()
        progress(launch, 1)
        check_outputs([replay])
        del graph, replay
        arms[arm] = dict(eager=eager[0], capture=captured[0], eager_exact=True, replay_exact=True, progress=True)

    digests = dict(input=output_digest(inputs), logical=output_digest([x, logical, weights]),
                   wire=output_digest([bytes_off]), routed=output_digest([routed_off]),
                   add=output_digest(sums), consumer=output_digest(consumers))
    checks = common_gather(dict(rank=rank, arms=arms, sends=sent.tolist(), sha256=digests,
                                reference=True, one_stream=True))
    for r, v in enumerate(checks):
        common_rank_check(v, r, rows, counts)
    load = common_load(checks, rows)
    if precheck is not None and checks != precheck["per_rank"]:
        raise ValueError("precheck input, launch or output drift before measurement")
    blocks = []
    for rep, endpoint, arm in common_schedule(phase, a.reps, index):
        launch = switch(arm)
        consumer = endpoint != "add"
        for _ in range(a.warmup):
            outputs = block(consumer)
        progress(launch, a.layers * a.warmup)
        check_outputs(outputs, consumer)
        started = time.time_ns()
        if phase == "diagnostic":
            outputs, sample = common_diagnostic(module, launch, mlps[0], lambda mark: invoke(0, True, mark), n)
            finished = time.time_ns()
            progress(launch, 1)
            check_outputs([outputs])
        else:
            def timed():
                nonlocal outputs
                outputs = block(consumer)

            ms = dist_timing.time_calls(timed, a.iters, barrier=dist.barrier)
            finished = time.time_ns()
            progress(launch, a.layers * a.iters)
            check_outputs(outputs, consumer)
            sample = [v / a.layers for v in ms]
        blocks.append(dict(rep=rep, endpoint=endpoint, arm=arm, exact=True, per_rank=common_gather(sample),
                           start_utc_ns=started, end_utc_ns=finished))
    return dict(rows=rows, counts=counts, per_rank=checks, load=load, blocks=blocks)


def common_run(a, mod, test_info, profile, plan, rank, device, gpus):
    import torch
    import torch.distributed as dist
    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    module = mod._petit_launch_module()
    if not Path(inspect.getfile(module)).resolve().is_relative_to(Path(a.ts_src).resolve()):
        raise ValueError("Petit launch module is outside --ts-src")
    if module.kFusedPromptForced is not None or getattr(module, "kCommonPrompt", None) is not False:
        raise ValueError("need integrated Petit local default without forcing")
    if "min_num_tokens_per_gpu" not in inspect.signature(mod.kernel_moe_apply).parameters:
        raise ValueError("kernel_moe_apply does not accept the common minimum")
    phase = common_settings(vars(a), petit_switches())
    inputs = petit_joint.experiment_inputs()
    record = dict(experiment="common_prompt", phase=phase, args=vars(a), petit_switches=petit_switches(),
                  toolkit=dist_timing.git_head(HERE), tokenspeed=dist_timing.git_head(a.ts_src),
                  test=test_info, runtime=dist_timing.runtime_versions(), plans=inputs["COMMON_PLANS"],
                  counts_sha256=inputs["COMMON_COUNTS"], gpus=gpus, results=[], all_pass=True)
    baseline = json.loads(Path(a.common_check).read_text()) if a.common_check else None
    if baseline is not None:
        check_common_record(baseline, "check")
    check_common_header(record, phase, baseline)
    mlps = build_shared_experts(a.layers, profile.hidden, device, rank, a.seed)
    fork = StreamFork(torch.cuda.Stream(device))
    router = router_standin(profile.hidden, device, a.seed)
    plans = common_inputs(a)
    for label, row in plans.items():
        layer = mod._TestMoeLayer(profile, 8, device)
        mod._weights(layer, profile, rank, 8, slot_experts=row)
        mod.kernel_moe_process_weights(plan, layer)
        workspace = mod.petit._get_workspace(device, layer._moe_backend_state.profile)
        config = workspace.config
        if (config.max_tokens_per_rank, config.logical_inter_dim, config.route_i8_round_rows()) != (32768, 2304, 4096):
            raise ValueError("wrong capacity, width or route format")
        draw, _ = make_timed_routing(a, profile, 8, rank, device, mod, placement_override=row)
        for name, rows, counts in common_vectors():
            if rank == 0:
                print(f"experiment=common_prompt phase={phase} plan={label} case={name} rows={rows}", flush=True)
            i = len(record["results"])
            result = common_case(a, mod, profile, plan, layer, rank, device, module, workspace, mlps, fork, router,
                                 row, draw, rows, counts, phase, i, common_excluded(name, plans),
                                 baseline["results"][i] if baseline else None)
            record["results"].append(dict(plan=label, case=name, **result))
        del layer
    torch.cuda.synchronize()
    dist.barrier()
    select_common_arm(module, "local")
    check_common_record(record, phase, baseline)
    if rank == 0:
        Path(a.out).write_text(json.dumps(record, allow_nan=False))
    dist.barrier()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if (any(a.split("=", 1)[0] in ("--joint", "--residual") for a in argv)
            or (argv and argv[0] in ("--read-joint", "--read-residual", "--joint-export"))):
        return petit_joint.main(sys.modules[__name__], argv)
    if argv and argv[0] == "--read-common":
        try:
            read_common(argv[1:])
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            raise SystemExit(f"--read-common: {error}")
        return 0
    if argv and argv[0] == "--compare-exact":
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("--compare-exact", nargs=2, metavar=("OFF.json", "ON.json"), required=True)
        ap.add_argument("--switch", choices=EXACT_SWITCHES, default=SHARE_INPUT)
        args = ap.parse_args(argv)
        try:
            off, on = (json.loads(Path(path).read_text()) for path in args.compare_exact)
            compare_exact(off, on, args.switch)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise SystemExit(f"--compare-exact: {error}")
        if args.switch == FUSED_PROMPT:
            print("experiment=fused_prompt selection=off,on")
        for r in off["results"]:
            print(f"rows={r['tokens_per_gpu']} exact_io=True off_pass={r['pass']} on_pass={r['pass']} "
                  f"shared_out_sha256={shared_out_digest(r)}")
        return 0
    if argv and argv[0] == "--rows":  # petit_layer.py --rows ROWS.csv OUT.json [OUT.json ...]
        if len(argv) < 3:
            raise SystemExit("usage: petit_layer.py --rows ROWS.csv OUT.json [OUT.json ...]")
        print(f"[petit_layer] wrote {write_rows_csv(argv[1], argv[2:])} rows to {argv[1]}")
        return 0
    if argv and argv[0] == "--fit":  # petit_layer.py --fit ROWS.csv --fit-layers N [--fit-chunks C,C]
        fp = argparse.ArgumentParser(
            prog="petit_layer.py --fit",
            description="Fit per-call Petit time against rows per GPU from --rows CSVs (see fit_table): "
                        "per group median [min, max], line t = a + b x rows, residuals, fixed share, "
                        "per-step ms for --fit-layers layers, and split-chunk cost for --fit-chunks.")
        fp.add_argument("rows_csv", nargs="+", help="CSV(s) written by petit_layer.py --rows")
        fp.add_argument("--fit-layers", type=int, required=True, help="the model's MoE layers per step")
        fp.add_argument("--fit-chunks", default="", help="chunk tokens to split into <= --fit-cap calls")
        fp.add_argument("--fit-cap", type=int, default=1024, help="rows per Petit call (max_tokens_per_rank)")
        fp.add_argument("--where", action="append", default=[], help="NAME=VALUE row filter (repeatable)")
        fa = fp.parse_args(argv[1:])
        chunks = tuple(int(c) for c in fa.fit_chunks.split(",") if c)
        print(fit_table(read_rows(fa.rows_csv, fa.where), fa.fit_layers, chunks, fa.fit_cap))
        return 0
    if argv and argv[0] == "--project":  # petit_layer.py --project ROWS.csv --target-profile P --target-layers N ...
        pp = argparse.ArgumentParser(prog="petit_layer.py --project",
                                     description="per-call change against a baseline switch set and the "
                                                 "projected change per decode step (see project_step)")
        pp.add_argument("rows_csv", nargs="+", help="CSV(s) written by petit_layer.py --rows")
        pp.add_argument("--baseline", default="off", help="switch-set label to compare against ('off': none set)")
        pp.add_argument("--metric", default="max_over_ranks_median_ms")
        pp.add_argument("--target-profile", required=True, help="profile of the target model's MoE")
        pp.add_argument("--target-layers", type=int, required=True, help="target MoE layers per step (the model's)")
        pp.add_argument("--draft-layers", type=int, required=True, help="draft MoE layers per step (0 without a draft)")
        pp.add_argument("--draft-profile", help="profile of the draft model's MoE (with --draft-layers > 0)")
        pp.add_argument("--draft-active-ranks", help="active ranks of the draft rows (with --draft-layers > 0)")
        pp.add_argument("--draft-tokens", help="tokens per GPU of the draft rows (with --draft-layers > 0)")
        pp.add_argument("--where", action="append", default=[], help="NAME=VALUE row filter (repeatable)")
        pa = pp.parse_args(argv[1:])
        if pa.draft_layers and None in (pa.draft_profile, pa.draft_active_ranks, pa.draft_tokens):
            pp.error("--draft-layers > 0 needs --draft-profile, --draft-active-ranks and --draft-tokens")
        res = project_step(read_rows(pa.rows_csv, pa.where), baseline=pa.baseline, metric=pa.metric,
                           target_profile=pa.target_profile, target_layers=pa.target_layers,
                           draft_profile=pa.draft_profile, draft_layers=pa.draft_layers,
                           draft_active_ranks=pa.draft_active_ranks, draft_tokens=pa.draft_tokens)
        cols = ["profile", "active_ranks", "tokens_per_gpu", "post", "switches", "baseline_us", "call_us", "delta_us",
                "draft_delta_us", "step_delta_ms"]
        print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
        for r in res:
            print("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
        return 0
    if argv and argv[0] == "--stage-balance":  # petit_layer.py --stage-balance OUT.json [...] [options]
        return stage_balance_main(argv[1:])
    if argv and argv[0] == "--push-chain":  # petit_layer.py --push-chain --counts REC ... --case T:P:W [...]
        return push_chain_main(argv[1:])
    if argv and argv[0] == "--replica-balance":  # petit_layer.py --replica-balance --counts REC ... --placement P
        return replica_balance_main(argv[1:])
    if argv and argv[0] == "--switch-plan":  # petit_layer.py --switch-plan PLAN1 PLAN2 --ranks R [--ts-src TS]
        return switch_plan_main(argv[1:])
    if argv and argv[0] == "--stage-table":  # petit_layer.py --stage-table OUT.json [OUT.json ...]
        for path in argv[1:]:
            record = json.loads(Path(path).read_text())
            print(f"### {Path(path).name}: {record['profile']['name']} "
                  f"switches={switches_label(record.get('petit_switches', {}))}\n")
            print(stage_table(record) + "\n")
        return 0
    if argv and argv[0] == "--stage-split":  # petit_layer.py --stage-split BASE.json CAND.json [BASE CAND ...]
        if len(argv) < 3 or len(argv) % 2 == 0:
            raise SystemExit("usage: petit_layer.py --stage-split BASE.json CAND.json [BASE.json CAND.json ...]")
        for bpath, cpath in zip(argv[1::2], argv[2::2]):
            base, cand = (json.loads(Path(p).read_text()) for p in (bpath, cpath))
            print(f"### {Path(cpath).parent.name}/{Path(cpath).name} "
                  f"({switches_label(cand.get('petit_switches', {}))}) against "
                  f"{Path(bpath).parent.name}/{Path(bpath).name} "
                  f"({switches_label(base.get('petit_switches', {}))}): {cand['profile']['name']}\n")
            try:
                rows = stage_split_rows(base, cand)
            except ValueError as e:
                raise SystemExit(f"{cpath} against {bpath}: {e}")
            if not rows:
                raise SystemExit(f"--stage-split: {cpath} and {bpath} share no (tokens/GPU, mode) with --stages times")
            print(stage_split_markdown(rows) + "\n")
            only_b, only_c = stage_split_unmatched(base, cand)
            if only_b or only_c:
                print(f"left out, (tokens/GPU, mode) in one record only: base {only_b}, candidate {only_c}\n")
        return 0
    if argv and argv[0] == "--hop-table":  # petit_layer.py --hop-table OUT.json [OUT.json ...]
        for path in argv[1:]:
            record = json.loads(Path(path).read_text())
            for r in record["results"]:
                if not r.get("hops"):
                    continue
                h = r["hops"]
                print(f"### {Path(path).name}: {record['profile']['name']} tokens/GPU={r['tokens_per_gpu']} "
                      f"active={r['active_ranks']} switches={switches_label(record.get('petit_switches', {}))} "
                      f"calls={h['calls']} clock={h['clock_mhz']} MHz (host check {h.get('clock_check_mhz')})\n")
                print(petit_hops.hop_table(h) + "\n")
                if h.get("combine_ctas"):  # the fused combine's CTAs: where each leaves or reduces
                    print(petit_hops.combine_table(h) + "\n")
        return 0
    if argv and argv[0] == "--hop-summary":  # petit_layer.py --hop-summary OUT.json [OUT.json ...]
        cols = []
        for path in argv[1:]:
            record = json.loads(Path(path).read_text())
            for r in record["results"]:
                if r.get("hops"):
                    cols.append((f"{Path(path).stem} {r['tokens_per_gpu']}/{r['active_ranks']}", r["hops"]))
        print(petit_hops.hop_summary(cols))
        return 0
    if argv and argv[0] == "--summary":  # petit_layer.py --summary OUT.json [OUT.json ...]
        for path in argv[1:]:
            record = json.loads(Path(path).read_text())
            p = record["profile"]
            print(f"### {p['name']}: {p['experts']} experts top-{p['top_k']}, hidden {p['hidden']}, "
                  f"{p['experts_per_rank']} experts/rank; all_pass={record['all_pass']}\n")
            if record.get("args", {}).get("reference") == "route-i8":
                print("Exact 8-bit reference for sparse weights. See bf16_diagnostic for BF16 errors.\n")
            print(summary_table(record) + "\n")
            for r in record["results"]:
                route = r.get("routing", {})
                if "destinations" in route:
                    load = route["expert_load"]
                    print(f"{routing_label(record['args'])} rows={r['tokens_per_gpu']} "
                          f"slot range={load['min']:g}..{load['max']:g} {json.dumps(route['destinations'])}")
        return 0
    a = parse_args(argv)
    if a.route_summary:
        return route_summary_main(a)
    if FUSED_PROMPT in os.environ and not a.exact_io:
        raise SystemExit(f"{FUSED_PROMPT} experiment needs --exact-io")
    import torch
    import torch.distributed as dist
    from datetime import timedelta

    ts_src = Path(a.ts_src).resolve()
    if a.hops:
        hop_switch(os.environ)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    rank, ws = dist.get_rank(), dist.get_world_size()
    device = torch.device("cuda", local_rank)
    gpus_before = dist_timing.gpu_context() if rank == 0 else None
    t_start = time.time()
    common = getattr(a, "common_prompt", False)
    mod, test_info = load_test(ts_src, common_prompt=common)
    if a.profile not in mod._PROFILES:
        raise SystemExit(f"--profile {a.profile}: the test's profiles are {', '.join(sorted(mod._PROFILES))}")
    profile = mod._PROFILES[a.profile]
    if ws not in profile.world_sizes:
        raise SystemExit(f"{a.profile} is registered for EP{profile.world_sizes}, not {ws}")
    if (a.reference == "route-i8" or a.exact_io) and ws != 8:
        raise SystemExit("--reference route-i8 and --exact-io need EP8")
    tol = test_info["tolerance"]
    force_decode_modes(a.forced_decode_modes, ts_src)
    if common:
        with torch.no_grad():
            common_run(a, mod, test_info, profile, apply_capacity(mod._make_plan(profile, ws), a.capacity),
                       rank, device, gpus_before)
        if a.traced_exit:
            traced_exit(0)
        os._exit(0)
    layer = mod._TestMoeLayer(profile, ws, device)
    mod._weights(layer, profile, rank, ws)
    plan = apply_capacity(mod._make_plan(profile, ws), a.capacity)
    if a.switch_to is not None:  # main's live rebalancing move on the layer, its own record (switch_run)
        mine = switch_run(a, mod, profile, plan, rank, ws, device, ts_src)
        gathered = [None] * ws
        dist.all_gather_object(gathered, mine)
        all_pass = all(g["before"]["replay_equals_plan"] for g in gathered) and all(
            r["replay_equals_target"] and r["slots_equal_target"] for g in gathered for r in g["reps"])
        if rank == 0:
            reps = [{"rep": i, "from": gathered[0]["reps"][i]["from"], "to": gathered[0]["reps"][i]["to"],
                     **{f"max_{k}": max(g["reps"][i][k] for g in gathered)
                        for k in ("apply_ms", "p2p_ms", "local_ms", "host_ms", "bytes_received", "bytes_sent",
                                  "bytes_local_written")}} for i in range(a.reps)]
            record = {"mode": "switch", "args": vars(a), "profile": {"name": profile.name, "experts": profile.experts},
                      "world_size": ws, "all_pass": all_pass,
                      "plans": {p: dist_timing.file_sha256(p) for p in (a.placement, a.switch_to)},
                      "forced_decode_modes": a.forced_decode_modes,
                      "counts": {str(f): dist_timing.file_sha256(f) for f in count_files(a.counts)},
                      "tokenspeed": {"src": str(ts_src), **dist_timing.git_head(ts_src), "test": test_info},
                      "max_over_ranks": reps, "per_rank": gathered, "gpus": gpus_before,
                      "seconds": time.time() - t_start}
            Path(a.out).write_text(json.dumps(record, indent=1, default=str))
        dist.barrier()
        if a.traced_exit:
            traced_exit(0 if all_pass else 1)
        os._exit(0 if all_pass else 1)
    mod.kernel_moe_process_weights(plan, layer)
    state_capacity = petit_state_capacity(layer, plan, device)
    if a.capacity != PETIT_MAX_TOKENS_PER_RANK and state_capacity != a.capacity:
        raise SystemExit(f"--capacity {a.capacity}: the Petit layer state holds {state_capacity}; this "
                         "TokenSpeed reads neither plan['persistent_max_num_tokens_per_gpu'] nor "
                         "plan['gluon_petit_max_tokens_per_rank']")
    combine = None
    strict = a.exact_io and (READY_TILES in os.environ or FUSED_PROMPT in os.environ)
    fused_selections = {}
    if a.reference == "route-i8" or strict:
        config = mod.petit._get_workspace(device, layer._moe_backend_state.profile).config
        if strict:
            fused_selections = check_ready_dispatch(mod, config, a, petit_switches())
    if a.reference == "route-i8":
        combine = route_i8_combine(mod, config, a.tokens)
        codec = Path(inspect.getfile(combine)).resolve()
        test_info["route_i8"] = {"path": str(codec.relative_to(ts_src)), "sha256": dist_timing.file_sha256(codec),
                                 "tolerance": ROUTE_I8_TOLERANCE}
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    modes = timing_modes(a)
    results = []

    active = ws if a.active_ranks is None else min(a.active_ranks, ws)
    install_forcing(fused_prompt=next(iter(fused_selections.values()), None))
    Forcing.stage2 = None if a.stage2_tile == "petit" else a.stage2_tile
    names = candidate_names(a.candidates, profile.experts) or [None]
    step_timing = None
    if a.stages:
        install_stage_marks()
        step_timing = load_step_timing(str(Path(a.out).parent / "step-timing"))

    def marked(fn, layer_index):
        """One call between the entry and return timing points (Stages.mark set by the caller)."""
        def call():
            Stages.mark("petit.begin", layer_index)
            out = fn()
            Stages.mark("petit.end")
            return out
        return call

    def timed_layers():
        """--layers layers for timing: the test layer itself (same), or a layer each (test, random)."""
        return timed_layer_set(a.weights, a.layers, layer, build_layer)

    def build_layer(i):
        """One timed layer of --weights test (the test's weights) or random (distinct codes, layer i)."""
        timed = mod._TestMoeLayer(profile, ws, device)
        if a.weights == "test":
            mod._weights(timed, profile, rank, ws)
        else:
            gen = torch.Generator(device=device).manual_seed(i * 101 + rank)
            for wname in ("w13_weight", "w2_weight"):
                w = getattr(timed, wname)
                w.data.copy_(torch.randint(0, 256, w.shape, dtype=torch.uint8, device=device, generator=gen))
            timed.w13_weight_scale.data.fill_(120)
            timed.w2_weight_scale.data.fill_(120)
        mod.kernel_moe_process_weights(plan, timed)
        return timed

    layers = timed_layers()
    shared_mlps = shared_fork = router = None
    hop_seq = [0]

    def capture_hops(graph, count):
        """Zero the trace region, ping, one traced replay, ping; every rank's region on rank 0, decoded."""
        from tokenspeed_kernel.ops.moe import gluon as petit_ops
        petit_ops._import_petit_kernel()
        import lib.moe.rocm.mega_moe as forwarding
        mm = sys.modules[forwarding.MegaMoESolutionAdapter.__module__]
        hop_module(mm)
        spaces = list(petit_ops._workspace_cache.values())
        if len(spaces) != 1:
            raise RuntimeError(f"--hops: expected one Petit workspace, found {len(spaces)}")
        w = spaces[0]
        sid = w.config._solution_id_for_tokens(count)
        info = mm.GetMegaMoEWorkspaceInfo(rank, sid)
        if info.trace_bytes != petit_hops.TRACE_BYTES:
            raise RuntimeError(f"--hops: trace_bytes {info.trace_bytes}, petit_hops expects {petit_hops.TRACE_BYTES}")
        base = w.heap.local_tensor().view(torch.uint8)
        region = base[info.trace_offset:info.trace_offset + info.trace_bytes]
        stream = torch.cuda.current_stream(device)

        def ping(phase):
            torch.cuda.synchronize()
            dist.barrier()
            rc = mm.MegaMoETracePingRun(sid, base, rank, phase, hop_seq[0], stream)
            hop_seq[0] += petit_hops.PING_ITERS
            if rc:
                raise RuntimeError(f"MegaMoETracePingRun returned {rc}")
            torch.cuda.synchronize()
            return time.perf_counter()

        torch.cuda.synchronize()
        dist.barrier()
        region.zero_()
        h0 = ping(0)
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()
        h1 = ping(1)
        producers = call_producers(w.config, count)
        gathered, prods = [None] * ws, [None] * ws
        dist.all_gather_object(gathered, region.cpu().numpy().tobytes())
        dist.all_gather_object(prods, producers)
        if rank != 0:
            return None
        hops = petit_hops.analyze(gathered, prods, a.hop_clock_mhz)
        _, ping0 = petit_hops.decode(gathered[0])
        sends = ping0[:, 1:ws, :, 0].astype("float64")
        t_before, t_after = float(sends[0][sends[0] > 0].min()), float(sends[1][sends[1] > 0].min())
        hops["clock_check_mhz"] = round((t_after - t_before) / ((h1 - h0) * 1e6), 3)
        hops["producers_by_rank"] = prods
        return hops

    timed_routing, routing_inputs = make_timed_routing(a, profile, ws, rank, device, mod)

    for tokens in a.tokens:
        counts = [tokens if r < active else 0 for r in range(ws)]
        count = counts[rank]
        x = torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16)
        ids, weights = mod._routing(count, rank, profile, ws, device)
        refresh, run = mod._closures(x, ids, weights, profile, rank, ws, device, count, counts, plan, layer)
        runs = [mod._closures(x, ids, weights, profile, rank, ws, device, count, counts, plan, timed)[1]
                for timed in layers]
        if a.post != "none":  # the model's post op after every timed call (the test's check keeps run())
            post_rows, post_start = post_geometry(a.post, counts, rank)
            post_bufs = [(torch.zeros((post_rows, profile.hidden), device=device, dtype=torch.bfloat16),
                          torch.empty((post_rows, profile.hidden), device=device, dtype=torch.bfloat16))
                         for _ in runs]
            combine_post = None
            if a.post.startswith("fused-"):
                from tokenspeed_kernel.ops.moe import gluon as petit_ops
                combine_post = getattr(petit_ops, "petit_combine_post", None)
            runs = [with_post(fn, a.post, sh, o, post_start, count, combine_post)
                    for fn, (sh, o) in zip(runs, post_bufs)]
        if a.shared_expert != "none":  # the shared expert beside every timed call (the test's check keeps run())
            if shared_mlps is None:
                shared_mlps = build_shared_experts(len(runs), profile.hidden, device, rank, a.seed)
                from tokenspeed.runtime.utils.cuda_stream import StreamFork
                shared_fork = StreamFork(torch.cuda.Stream(device)) if a.shared_expert in FORK_MODES else None
                router = (router_standin(profile.hidden, device, a.seed)
                          if a.router_standin or a.shared_expert in ROUTER_INSIDE_MODES else None)
            shared_outs = [torch.empty((count, profile.hidden), device=device, dtype=torch.bfloat16) for _ in runs]
            routed_runs = runs
            runs = [with_shared_expert(fn, a.shared_expert, mlp, x, o, shared_fork, router)
                    for fn, mlp, o in zip(routed_runs, shared_mlps, shared_outs)]
        per = {}  # candidate -> its graphs, checks and launch
        for name in names:
            Forcing.candidate, Forcing.launched, Forcing.modes = name, set(), set()
            # --- the test's check, unchanged in order: eager, capture, replay steps 0..2 ---
            refresh(0)
            eager_out, first = dist_timing.first_call(run, cache_dir)
            eager = eager_out.clone()
            torch.cuda.synchronize()
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            steps = []
            for step in (0, 1, 2):
                refresh(step)
                graph.replay()
                actual = captured.clone()
                v = check_reference(actual, mod, x, ids, weights, profile, tol, combine)
                v["step"] = step
                if a.exact_io:
                    v["out_sha256"] = output_digest([actual])
                v["graph_equals_eager"] = bool(torch.equal(actual, eager if step == 0 else run()))
                steps.append(v)
                dist.barrier()
            del graph, captured
            # --- timed inputs: one graph over the timed layers ---
            refresh(0)
            new_ids, new_w = timed_routing(count)
            ids.copy_(new_ids)
            weights.copy_(new_w)
            # Eager warmup compiles anything new before capture.
            if a.exact_io:
                input_sha = output_digest([x, ids, weights])
                eager_routed = output_digest([fn() for fn in runs])
                eager_added = output_digest(shared_outs)
            else:
                for fn in runs:
                    fn()
            torch.cuda.synchronize()
            dist.barrier()
            timed_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(timed_graph):
                timed_out = [fn() for fn in runs]
            timed_graph.replay()
            torch.cuda.synchronize()
            timed_digest = output_digest(timed_out)  # TIMED_OUT_RULE: before any eager call
            timed_check = None
            if a.weights in ("test", "same"):  # the test's weights: its reference holds
                timed_check = check_reference(timed_out[0].clone(), mod, x, ids, weights, profile, tol, combine)
                timed_check["graph_equals_eager"] = bool(torch.equal(timed_out[0], runs[0]()))
            shared_check = None
            if a.shared_expert != "none":  # the replay's routed + shared rows of every layer against one stream
                timed_graph.replay()
                torch.cuda.synchronize()
                got = [o.clone() for o in shared_outs]
                if a.exact_io:
                    routed_sha = output_digest(timed_out)
                checks_ = [with_shared_expert_check(fn, mlp, x, o)
                           for fn, mlp, o in zip(routed_runs, shared_mlps, got)]
                shared_check = {"mode": a.shared_expert, "layers": len(checks_), "rows": count,
                                "equals_one_stream": all(c["equals_one_stream"] for c in checks_),
                                "finite": all(c["finite"] for c in checks_),
                                "out_sha256": output_digest(got),
                                "preshuffle_mode": shared_expert_preshuffle_mode()}
                if a.exact_io:
                    shared_check.update(input_sha256=input_sha, routed_sha256=routed_sha,
                                        graph_equals_eager=(routed_sha == eager_routed and
                                                            shared_check["out_sha256"] == eager_added))
                del got
            launched = sorted(Forcing.launched)
            if name is not None and launched != [expected_launch(name, profile.experts, Forcing.stage2)]:
                raise RuntimeError(f"forcing {name} launched {launched}, expected "
                                   f"{[expected_launch(name, profile.experts, Forcing.stage2)]}")
            if Forcing.stage2 is not None and any(("s2n128" in t) != (Forcing.stage2 == "n128") for t in launched):
                raise RuntimeError(f"--stage2-tile {Forcing.stage2} launched {launched}")
            per[name] = {"graph": timed_graph, "steps": steps, "timed_check": timed_check, "first": first,
                         "launched": launched, "decode_modes": sorted(Forcing.modes), "shared_check": shared_check,
                         "timed_digest": timed_digest}
            if a.stages and "graph" in modes:  # a second graph of the same calls with the timing points
                torch.cuda.synchronize()
                dist.barrier()
                Stages.mark = step_timing.mark
                marked_graph = torch.cuda.CUDAGraph()
                step_timing.capture_begin(marked_graph)
                with torch.cuda.graph(marked_graph):
                    for i, fn in enumerate(runs):
                        marked(fn, i)()
                step_timing.capture_end(marked_graph, bs=count)
                Stages.mark = None
                seq = step_timing.RECORDS[-1]
                if seq.get("type") != "seq" or seq["dropped"]:
                    raise RuntimeError(f"marked graph: unexpected marker record {seq}")
                per[name]["marked_graph"], per[name]["marked_names"] = marked_graph, seq["names"]
            dist.barrier()
        dest, load = routing_summary(ids, profile, ws)
        dist.all_reduce(load)
        gathered = [None] * ws
        inspect_routes = a.routing in DESTINATIONS or a.placement or a.exact_io
        hist = destination_histograms(ids, rank, profile.experts // ws) if inspect_routes else None
        dist.all_gather_object(gathered, (dest, hist))
        dests, histograms = zip(*gathered)
        traffic = destination_summary(dests, histograms, a.routing, tokens) if inspect_routes else None
        load_list = load.cpu().tolist()
        timing = {name: {} for name in names}
        stage_timing = {name: {} for name in names}

        def gather_checks(mine):
            verdicts = [None] * ws
            dist.all_gather_object(verdicts, {"check_steps": mine["steps"], "timed_inputs_check": mine["timed_check"],
                                              "first_call": mine["first"], "launched": mine["launched"],
                                              "decode_modes": mine["decode_modes"],
                                              "timed_out_sha256": mine["timed_digest"],
                                              **({"fused_prompt": fused_selections[count]} if fused_selections else {}),
                                              **({"shared_expert_check": mine["shared_check"]}
                                                 if mine["shared_check"] else {})})
            checks, ok = layer_checks(verdicts)
            if fused_selections:
                check_fused_selection(verdicts, count, fused_selections[count])
            return verdicts, checks, ok

        # Every rank must make the same decision before the first timed collective.
        preflight = None
        if strict and modes:
            preflight = gather_checks(per[names[0]])
            if not preflight[2]:
                raise RuntimeError(f"rows={tokens}: placed layer check failed before timing")

        def stage_block(name, mode):
            """iters calls with timing points: per call (mean over layers) this rank's STAGES in ms."""
            out = []
            torch.cuda.synchronize()
            dist.barrier()
            if mode == "graph":
                for r in sample_marked_replays(step_timing, per[name]["marked_graph"], a.iters):
                    out.append(mean_stages(stage_split(per[name]["marked_names"], r["t"], a.layers)))
            else:
                blocks = []
                for _ in range(a.iters):
                    m = EagerMarks()
                    Stages.mark = m.mark
                    for i, fn in enumerate(runs):
                        marked(fn, i)()
                    Stages.mark = None
                    blocks.append(m)
                torch.cuda.synchronize()
                for m in blocks:
                    out.append(mean_stages(stage_split(m.names, m.times(), a.layers)))
            if len(out) != a.iters:
                raise RuntimeError(f"--stages {mode}: {len(out)} of {a.iters} calls harvested")
            return out

        def marked_fn(name, mode):
            if mode == "graph":
                return per[name]["marked_graph"].replay

            def eager_marked():
                m = EagerMarks()
                Stages.mark = m.mark
                try:
                    return [marked(f, i)() for i, f in enumerate(runs)]
                finally:
                    Stages.mark = None
            return eager_marked
        for mode in modes:
            for name in names:  # warmup
                Forcing.candidate = name
                fn = per[name]["graph"].replay if mode == "graph" else (lambda: [f() for f in runs])
                for _ in range(a.warmup):
                    fn()
                if a.stages:
                    mfn = marked_fn(name, mode)
                    for _ in range(a.warmup):
                        mfn()
            reps = {name: [] for name in names}
            for k in range(a.reps):
                order = list(names)
                random.Random(k * 7919 + tokens).shuffle(order)  # the same order on every rank
                for name in order:
                    Forcing.candidate = name
                    fn = per[name]["graph"].replay if mode == "graph" else (lambda: [f() for f in runs])
                    calls = [c / a.layers for c in dist_timing.time_calls(fn, a.iters, barrier=dist.barrier)]
                    gathered = [None] * ws
                    dist.all_gather_object(gathered, calls)
                    reps[name].append(dist_timing.reduce_repetition(gathered))
                    if a.stages:  # the same repetition: marked whole call, then the per-stage block
                        mcalls = [c / a.layers for c in
                                  dist_timing.time_calls(marked_fn(name, mode), a.iters, barrier=dist.barrier)]
                        mg = [None] * ws
                        dist.all_gather_object(mg, mcalls)
                        sg = [None] * ws
                        dist.all_gather_object(sg, stage_block(name, mode))
                        st = {s: dist_timing.reduce_repetition([[c[s] for c in calls_] for calls_ in sg])
                              for s in STAGES}
                        stage_timing[name].setdefault(mode, []).append(
                            {"stages": st, "marked": dist_timing.reduce_repetition(mg)})
            for name in names:
                timing[name][mode] = {**dist_timing.aggregate(reps[name]), "per_repetition": reps[name]}
                if a.stages:
                    sr = stage_timing[name][mode]
                    marker = a.marker_us / 1000 if a.marker_us is not None else None
                    closures = [repetition_closure(r["stages"], u, r["marked"], marker)
                                for r, u in zip(sr, reps[name])]
                    stage_timing[name][mode] = {
                        "mechanism": ("step_timing.mark (tokenspeed/step-timing/instrumentation.diff "
                                      f"{STEP_TIMING_REL}, sha256 {step_timing.SOURCE_SHA256}) in a second "
                                      "captured graph" if mode == "graph" else "torch.cuda.Event per point"),
                        "marks": list(STAGE_MARKS),
                        "stages": {s: {**dist_timing.aggregate([r["stages"][s] for r in sr]),
                                       "per_repetition": [r["stages"][s] for r in sr]} for s in STAGES},
                        "marked_call": {**dist_timing.aggregate([r["marked"] for r in sr]),
                                        "per_repetition": [r["marked"] for r in sr]},
                        "closure_per_repetition": closures,
                        "closure_max_over_ranks": {
                            k: dist_timing.summarize([c["max_over_ranks"][k] for c in closures])
                            for k in ("stage_sum_net_ms", "unmarked_call_ms", "marker_cost_ms", "closure_ratio")},
                        "stage_net_max_over_ranks": {
                            s: dist_timing.summarize([c["max_over_ranks"]["stage_net_ms"][s] for c in closures])
                            for s in STAGES},
                    }
        hops = capture_hops(per[names[0]]["graph"], count) if a.hops else None
        Forcing.candidate = None
        for name in names:
            mine = per[name]
            verdicts, checks, ok = preflight or gather_checks(mine)
            results.append({
                "tokens_per_gpu": tokens, "active_ranks": active, "counts": counts,
                "num_tokens_global": sum(counts), "candidate": name or "petit",
                "launched": " ".join("/".join(str(x) for x in t) for t in mine["launched"]),
                # every rank's Kernels calls of this count (check, capture, timed graph), as one label
                "decode_modes": decode_modes_label(t for v in verdicts for t in v["decode_modes"]),
                "pass": ok,
                "max_abs_err": max(s["max_abs_err"] for s in checks),
                "max_rel_err": max(s["max_rel_err"] for s in checks),
                "graph_equals_eager": all(s["graph_equals_eager"] for s in checks),
                # TIMED_OUT_RULE: the ranks' timed-input output digests in rank order
                "timed_out_sha256": ranks_digest([v["timed_out_sha256"] for v in verdicts]),
                "per_rank": verdicts,
                "routing": {"routes_by_source_rank_to_destination_rank": dests,
                            **({"destinations": traffic} if traffic else {}),
                            "expert_load": dist_timing.summarize([float(c) for c in load_list]),
                            "experts_hit": sum(1 for c in load_list if c),
                            "distinct_local_experts": distinct_local_experts(load_list, ws)},
                "timing_ms": timing[name],
                **({"stages_ms": stage_timing[name]} if a.stages else {}),
                **({"hops": hops} if a.hops else {}),
            })
            if rank == 0:
                t = {m: round(timing[name][m]["max_over_ranks_ms"]["median"], 4) for m in timing[name]}
                print(f"[petit_layer] {a.profile} tokens/gpu={tokens} active_ranks={active} "
                      f"candidate={name or 'petit'} launched={mine['launched']} "
                      f"decode_modes={results[-1]['decode_modes']} pass={ok} "
                      f"max_abs={results[-1]['max_abs_err']:.3g} graph==eager={results[-1]['graph_equals_eager']} "
                      f"first_call_compiled={mine['first']['compiled']} max-over-ranks median ms={t}", flush=True)
        del per
        torch.cuda.synchronize()
        dist.barrier()
    all_pass = all(r["pass"] for r in results)  # every rank holds the gathered verdicts
    if rank == 0:
        gpus_after = dist_timing.gpu_context()
        record = {
            "tool": {"petit_layer.py": dist_timing.file_sha256(__file__),
                     "dist_timing.py": dist_timing.file_sha256(dist_timing.__file__),
                     **({"step_timing.py": step_timing.SOURCE_SHA256} if step_timing is not None else {})},
            "tokenspeed": {"src": str(ts_src), **dist_timing.git_head(ts_src), "test": test_info,
                           "tokenspeed_kernel": str(Path(mod.tokenspeed_kernel.__file__).resolve())},
            "runtime": dist_timing.runtime_versions(),
            "args": {k: v for k, v in vars(a).items()},
            **({"routing_inputs": routing_inputs} if routing_inputs else {}),
            "petit_capacity": state_capacity,
            "petit_switches": petit_switches(),
            **({"experiment": "fused_prompt"} if fused_selections else {}),
            "forced_decode_modes": a.forced_decode_modes,
            "petit_kernels_args": Forcing.kernel_args,
            "world_size": ws,
            "profile": {"name": profile.name, "hidden": profile.hidden, "experts": profile.experts,
                        "top_k": profile.top_k, "experts_per_rank": profile.experts // ws,
                        "logical_intermediate": profile.logical_intermediate,
                        "compute_intermediate": profile.compute_intermediate,
                        "activation": profile.activation, "clamp": profile.clamp,
                        "dtypes": {"input": "bfloat16", "output": "bfloat16",
                                   "weights": "mxfp4 (uint8 E2M1 pairs, E8M0 scale per 32)",
                                   "internal_activation": "mxfp4", "routing_weights": "float32",
                                   "topk_ids": "int32"},
                        "plan": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                                 for k, v in plan.items()} if isinstance(plan, dict) else repr(plan)},
            "gpus_before": gpus_before,
            "gpus_after": gpus_after,
            # host PIDs new since the start (one per GPU expected: this job's rank); more = another tenant
            "pids_appeared": dist_timing.appeared(gpus_before.get("amd_smi_processes", {}),
                                                  gpus_after.get("amd_smi_processes", {})),
            "wall_s": time.time() - t_start,
            "results": results,
            "all_pass": all(r["pass"] for r in results),
        }
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(record, indent=1, default=str))
        print(f"[petit_layer] wrote {a.out} all_pass={record['all_pass']}", flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    # Skip interpreter teardown: at TokenSpeed e8fd096e every rank aborted after the output was
    # written ("terminate called after throwing an instance of 'std::out_of_range'
    # what(): unordered_map::at") in a run with a warm Triton cache. The distributed test never
    # tears down its process group either.
    sys.stdout.flush()
    sys.stderr.flush()
    if a.traced_exit:
        traced_exit(0 if all_pass else 1)
    os._exit(0 if all_pass else 1)


def traced_exit(code: int, libc=None) -> None:
    """--traced-exit: leave through the C library's exit(), which runs the atexit handlers os._exit skips (rocprofv3's
    tool finalizer, which writes the kernel trace of profiling/prof.sh trace) but not the interpreter's teardown."""
    import ctypes
    (libc or ctypes.CDLL(None)).exit(code)


if __name__ == "__main__":
    sys.exit(main())
