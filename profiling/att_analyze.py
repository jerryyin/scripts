#!/usr/bin/env python3
"""
Analyze ATT (Advanced Thread Trace) stats CSV from rocprofv3.

Reads the per-instruction stats CSV produced by rocprofv3 ATT profiling,
categorizes instructions, and reports latency/stall breakdowns for the
hot loop body.

Usage:
  # Analyze a single ATT stats CSV:
  att_analyze.py <stats_csv>

  # Compare two runs (e.g. 2-stage vs 3-stage):
  att_analyze.py <baseline_csv> <experiment_csv> --labels "2-stage" "3-stage"

  # Show per-instruction detail for the loop body:
  att_analyze.py <stats_csv> --detail

  # Filter to a code-object load ID and explicitly select a loop hitcount:
  att_analyze.py <stats_csv> --codeobj 2 --loop-hitcount 200

  # Pin the region by kind rather than by number (LOOP_REGION_RULE), so two trees'
  # captures of one kernel compare the same region; the choice is printed on stderr:
  att_analyze.py <old_csv> <new_csv> --loop-region loop

  # gfx950: the decoder counts each executed s_barrier twice, so a loop's
  # barriers sit at twice its hitcount; count them in the loop body:
  att_analyze.py <stats_csv> --barrier-hit-factor 2

  # Split a whole kernel (for example a persistent kernel's task loop) into
  # stages by the inline call stack in the Source column, with each stage's
  # cycles split into memory waits, synchronization, issue and idle:
  att_analyze.py <stats_csv> --stages stages.json [--top 5] [--mnemonics 8]

  (--mnemonics N adds, per stage, the stage's decoder idle as a percentage of
  its latency and the N mnemonics with the most latency: how many of the
  stage's instructions have it, their hits and latency, and their share of the
  stage's latency; in --json-out as each stage's ``top_mnemonics``. Without it
  the output is unchanged.)

  # Bursts of vector-memory load issues per traced CU (all its waves merged), by composition: how a
  # stage's loads reach the memory pipeline (VMEM_BURST_RULE, VMEM_CLASS_RULE):
  att_analyze.py <stats_csv> --vmem-bursts <ui_output_dir> [--burst-gap 200]

  # The hot loop's s_waitcnt time split by the counters each wait names (vmcnt, lgkmcnt, both):
  att_analyze.py <stats_csv> --waitcnt-counters

  # A kernel's prologue (before its first MFMA), body and epilogue (after its last MFMA) cycles a wave by
  # category, comparable between a looped and a fully unrolled K walk (MFMA_REGION_RULE):
  att_analyze.py <stats_csv> [<stats_csv> ...] --mfma-regions

Stage rules (``--stages``) are JSON: ``{"stages": [{"stage": NAME, "frames":
[REGEX, ...]}, ...], "sync": [{"frames": [REGEX, ...]}, ...]}``. Each frame
of an instruction's Source stack (``a.py:12 -> b.py:30 -> kernel.py``) is
labelled ``<file basename>:<enclosing def>:<line>`` (the def is read from the
source file when it is readable, else ``?``). A rule matches when every REGEX
matches some frame label; the first matching stage rule names the stage
(``unmapped`` if none). An instruction matching a ``sync`` rule (a flag poll
loop, say) counts as synchronization, as does any s_barrier / s_sleep;
otherwise s_waitcnt-family latency is a memory wait and all other latency is
issue. Idle is the decoder's idle column.
"""
import argparse
import ast
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def mnemonic_of(inst: str) -> str:
    """The lower-cased first word of an instruction (``""`` for a blank one)."""
    words = (inst or "").split(maxsplit=1)
    return words[0].lower() if words else ""


def operands_of(inst: str) -> list:
    """The lower-cased operand and modifier words after the mnemonic (a trailing ``;`` comment dropped)."""
    words = (inst or "").split(";", 1)[0].split(maxsplit=1)
    return [w for w in re.split(r"[\s,]+", words[1].lower()) if w] if len(words) > 1 else []


def is_global_to_lds(mnemonic: str, inst: str) -> bool:
    """GLOBAL_TO_LDS_RULE: whether a load copies global memory straight into LDS."""
    if mnemonic.startswith("buffer_load"):
        return "lds" in mnemonic or "lds" in operands_of(inst)
    return mnemonic.startswith(("global_load_lds", "global_load_async_to_lds"))


# gfx950 (CDNA3/4) spells a buffer load into LDS with the plain mnemonic and an ``lds`` modifier
# (``buffer_load_dwordx4 v1, s[4:7], 0 offen lds``) and its global form as ``global_load_lds_dwordx4``;
# gfx1250 has ``global_load_async_to_lds_*``. Each is a DMA copy (global -> LDS), not a load to registers.
GLOBAL_TO_LDS_RULE = ("buffer_load_* with an lds modifier (gfx950: 'buffer_load_dwordx4 ... offen lds') or lds in the "
                      "mnemonic, global_load_lds_* (gfx950) and global_load_async_to_lds_* (gfx1250) are "
                      "buffer_load_lds, DMA (global->LDS)")


def categorize(inst: str) -> str:
    """Classify an instruction into a performance-relevant category."""
    mnemonic = mnemonic_of(inst)
    if mnemonic.startswith(("v_mfma", "v_smfma", "v_wmma")):
        return "mfma"
    if is_global_to_lds(mnemonic, inst):
        return "buffer_load_lds"
    if mnemonic.startswith("buffer_load"):
        return "buffer_load"
    if mnemonic.startswith("global_load"):
        return "global_load"
    if mnemonic.startswith("buffer_store"):
        return "buffer_store"
    if mnemonic.startswith("global_store"):
        return "global_store"
    if mnemonic.startswith(("flat_load", "scratch_load", "image_load")):
        return "flat_load"
    if mnemonic.startswith(("flat_store", "scratch_store", "image_store")):
        return "flat_store"
    if mnemonic.startswith(("s_load", "s_buffer_load")):
        return "scalar_load"
    if mnemonic.startswith(("s_store", "s_buffer_store")):
        return "scalar_store"
    if mnemonic.startswith(("ds_read", "ds_load")):
        return "ds_read"
    if mnemonic.startswith(("ds_write", "ds_store")):
        return "ds_write"
    if mnemonic.startswith("s_barrier"):
        return "s_barrier"
    if mnemonic.startswith("s_clause"):
        return "s_clause"
    # gfx12/gfx1250 split the legacy wait counter. Preserve which engine the
    # wave is waiting on so ATT can distinguish TDM, LDS and memory pressure.
    if mnemonic.startswith("s_wait_tensorcnt"):
        return "s_wait_tensorcnt"
    if mnemonic.startswith("s_wait_dscnt"):
        return "s_wait_dscnt"
    if mnemonic.startswith("s_wait_loadcnt"):
        return "s_wait_loadcnt"
    if mnemonic.startswith("s_wait_storecnt"):
        return "s_wait_storecnt"
    if mnemonic.startswith((
        "s_waitcnt",
        "s_wait_xcnt",
        "s_wait_kmcnt",
    )):
        return "s_waitcnt"
    if mnemonic.startswith((
        "v_perm", "v_bpermute", "v_readlane", "v_writelane",
        "ds_bpermute", "ds_permute", "ds_swizzle",
    )):
        return "v_perm"
    if mnemonic.startswith("s_endpgm"):
        return "s_endpgm"
    if mnemonic.startswith(("s_cbranch", "s_branch", "s_call", "s_return")):
        return "branch"
    # Keep address arithmetic and data conversion together.  gfx12 adds many
    # suffixed forms (for example v_mad_nc_i64_i32, v_dual_*, and v_pk_*) that
    # must not fall into `other` merely because the spelling is new.
    if mnemonic.startswith((
        "v_add", "v_sub", "v_mul", "v_mad", "v_fma", "v_mac",
        "v_dual", "v_pk", "v_cvt", "v_or", "v_and", "v_xor", "v_not",
        "v_lshl", "v_lshr", "v_ashr", "v_bfe", "v_bfi", "v_mov",
        "v_readfirstlane", "v_cmp", "v_cndmask", "v_min", "v_max",
        "v_med", "v_rcp", "v_rsq", "v_sqrt", "v_exp", "v_log",
        "v_floor", "v_ceil", "v_trunc", "v_fract", "v_pack",
        "v_accvgpr_read", "v_accvgpr_write",
        "s_add", "s_sub", "s_mul", "s_mad", "s_and", "s_or", "s_xor",
        "s_not", "s_lshl", "s_lshr", "s_ashr", "s_mov", "s_cmp",
        "s_cselect", "s_brev", "s_bfe", "s_bfm", "s_bit", "s_min",
        "s_max", "s_pack", "s_sext", "s_abs", "s_getreg", "s_setreg",
        "s_getpc", "s_setpc", "s_swappc",
    )):
        return "alu"
    if inst.lstrip().startswith(";") or mnemonic.endswith("nop"):
        return "nop"
    return categorize_gfx1250(mnemonic)


def categorize_gfx1250(mnemonic: str) -> str:
    """Families gfx1250 introduced, for which the rules above have no answer.

    These sit behind the chain rather than inside it on purpose. Reached only
    where the original returned "other", the addition cannot move an
    instruction that was already classified, so reports produced before it --
    including ATT captures whose raw CSVs are no longer available to re-run --
    keep every category they had. Any capture reporting no "other" is
    unaffected by construction.
    """
    if mnemonic.startswith("tensor_load"):
        return "tensor_load_to_lds"
    if mnemonic.startswith("tensor_store"):
        return "global_store"
    if mnemonic.startswith("global_prefetch"):
        return "global_load"
    # gfx12 split s_waitcnt into per-counter waits and gfx1250 kept adding them
    # (s_wait_alu, s_wait_tensorcnt), so match the family rather than list it.
    if mnemonic.startswith("s_wait"):
        return "s_waitcnt"
    # A scheduling hint that occupies an issue slot and does no work.
    if mnemonic.startswith("s_delay_alu"):
        return "nop"
    # s_set_vgpr_msb joins s_setreg, which the chain above already calls alu:
    # scalar state-setting rather than arithmetic, but grouped with it there.
    if mnemonic.startswith((
        "v_div", "v_ldexp", "v_bitop", "v_xad", "v_s_", "s_cvt", "s_set_",
    )):
        return "alu"
    return "other"


CATEGORY_ORDER = [
    "mfma", "tensor_load_to_lds", "buffer_load_lds", "buffer_load",
    "global_load",
    "flat_load", "scalar_load", "buffer_store", "global_store",
    "flat_store", "scalar_store",
    "ds_read", "ds_write", "s_barrier", "s_clause",
    "s_wait_tensorcnt", "s_wait_dscnt", "s_wait_loadcnt",
    "s_wait_storecnt", "s_waitcnt",
    "v_perm", "alu", "branch", "nop", "s_endpgm", "other",
]

CATEGORY_LABELS = {
    "mfma": "Matrix (MFMA/WMMA)",
    "tensor_load_to_lds": "TDM load→LDS",
    "buffer_load_lds": "DMA (global→LDS)",
    "buffer_load": "buffer_load",
    "global_load": "global_load",
    "flat_load": "flat/scratch/image load",
    "scalar_load": "scalar load",
    "buffer_store": "buffer_store",
    "global_store": "global_store",
    "flat_store": "flat/scratch/image store",
    "scalar_store": "scalar store",
    "ds_read": "ds_read (LDS)",
    "ds_write": "ds_write (LDS)",
    "s_barrier": "s_barrier",
    "s_clause": "s_clause",
    "s_wait_tensorcnt": "s_wait_tensorcnt (TDM)",
    "s_wait_dscnt": "s_wait_dscnt (LDS)",
    "s_wait_loadcnt": "s_wait_loadcnt (memory)",
    "s_wait_storecnt": "s_wait_storecnt (memory)",
    "s_waitcnt": "s_waitcnt",
    "v_perm": "v_perm (swizzle)",
    "alu": "ALU / addr",
    "branch": "branch",
    "nop": "nop",
    "s_endpgm": "s_endpgm",
    "other": "other",
}


REQUIRED_COLUMNS = {
    "codeobj",
    "vaddr",
    "instruction",
    "hitcount",
    "latency",
    "stall",
    "idle",
}


def _column_name(value: str) -> str:
    return "".join(character for character in value.lower() if character.isalnum())


def parse_att_csv(path: str):
    """Parse ATT stats CSV, return list of instruction records."""
    records = []
    with open(path, encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing ATT CSV header")
        normalized = {_column_name(name): name for name in reader.fieldnames}
        missing = sorted(REQUIRED_COLUMNS - set(normalized))
        if missing:
            raise ValueError(f"{path}: missing ATT CSV columns: {missing}")
        for line_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            try:
                rec = {
                    "codeobj": int(row[normalized["codeobj"]]),
                    "vaddr": int(row[normalized["vaddr"]]),
                    "inst": row[normalized["instruction"]].strip(),
                    "hitcount": int(row[normalized["hitcount"]]),
                    "latency": int(row[normalized["latency"]]),
                    "stall": int(row[normalized["stall"]]),
                    "idle": int(row[normalized["idle"]]),
                    "source": row.get(normalized.get("source", ""), ""),
                }
                rec["category"] = categorize(rec["inst"])
                records.append(rec)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path}:{line_number}: malformed ATT instruction row"
                ) from error
    return records


def find_loop_hitcount(records):
    """Find the hitcount value corresponding to the main loop body."""
    counts = defaultdict(int)
    for r in records:
        if r["hitcount"] > 0:
            counts[r["hitcount"]] += 1
    if not counts:
        return 0
    return max(counts, key=lambda h: h * counts[h])


LOOP_REGION_RULE = (
    "--loop-region: auto (default) takes the hitcount H with the largest H x instructions at H (find_loop_hitcount); "
    "kernel takes H0, the hitcount of the kernel's first executed instruction (lowest Vaddr), i.e. the instructions "
    "every wave runs once; loop takes the largest H x instructions among hitcounts above H0 (a loop's body). The choice "
    "is printed on stderr with H0 and the runner-up, and auto's choice of H0 while a loop region exists is warned "
    "about: auto compares a whole kernel's instruction count with a loop's, so captures of one kernel on two trees "
    "can select different regions (the whole kernel on one, its loop on another, when the two products are close)"
)


def loop_selection(records, region="auto", requested_hitcount=None):
    """LOOP_REGION_RULE: (hitcount, record of the choice)."""
    counts = defaultdict(int)
    for r in records:
        if r["hitcount"] > 0:
            counts[r["hitcount"]] += 1
    executed = [r for r in records if r["hitcount"] > 0]
    h0 = min(executed, key=lambda r: r["vaddr"])["hitcount"] if executed else 0
    ranked = sorted(counts, key=lambda h: (-h * counts[h], h))
    loops = [h for h in ranked if h > h0]
    if requested_hitcount is not None:
        how, hitcount = "--loop-hitcount", requested_hitcount
    elif region == "kernel":
        how, hitcount = "--loop-region kernel", h0
    elif region == "loop":
        if not loops:
            raise ValueError(f"--loop-region loop: no instruction runs more often than the first one ({h0} hits): "
                             "the kernel has no loop region")
        how, hitcount = "--loop-region loop", loops[0]
    else:
        how, hitcount = "--loop-region auto", find_loop_hitcount(records)
    info = {"rule": LOOP_REGION_RULE, "selected_by": how, "hitcount": hitcount,
            "instructions": counts.get(hitcount, 0), "first_instruction_hitcount": h0,
            "region": ("whole kernel (the first instruction's hitcount)" if hitcount == h0 else
                       f"loop: {hitcount / h0:g} hits per first-instruction hit" if h0 else "loop"),
            "candidates": [{"hitcount": h, "instructions": counts[h], "score": h * counts[h]} for h in ranked[:3]]}
    if hitcount == h0 and loops and requested_hitcount is None and region == "auto":
        info["warning"] = (f"the selected region holds the kernel's first instruction (the whole kernel, "
                           f"{counts[h0]} instructions), not a loop; the largest loop region is hitcount {loops[0]} "
                           f"({counts[loops[0]]} instructions): --loop-region loop selects it")
    return hitcount, info


def print_loop_selection(info, label=""):
    """LOOP_REGION_RULE's choice on stderr (the report on stdout is unchanged)."""
    others = ", ".join(f"{c['hitcount']} x {c['instructions']}" for c in info["candidates"] if c["hitcount"] != info["hitcount"])
    print(f"att_analyze.py: {label}: hitcount {info['hitcount']} ({info['instructions']} instructions) by "
          f"{info['selected_by']}: {info['region']}; first instruction {info['first_instruction_hitcount']} hits"
          + (f"; others (hitcount x instructions) {others}" if others else ""), file=sys.stderr)
    if "warning" in info:
        print(f"att_analyze.py: {label}: warning: {info['warning']}", file=sys.stderr)


def select_code_object(records, requested_code_object_id=None):
    """Select exactly one code-object load ID and return it with its records."""
    if requested_code_object_id is not None:
        records = [
            record
            for record in records
            if record["codeobj"] == requested_code_object_id
        ]
    if not records:
        raise ValueError("no ATT instruction records matched the requested code object")
    code_object_ids = {record["codeobj"] for record in records}
    if len(code_object_ids) != 1:
        raise ValueError(
            "selected records contain multiple Codeobj load IDs "
            f"{sorted(code_object_ids)}; select exactly one with --codeobj"
        )
    return records, code_object_ids.pop()


def in_loop(record, loop_hitcount, barrier_hit_factor=1):
    """Whether an instruction belongs to the loop body: its hitcount is the loop's, or (BARRIER_HIT_RULE) it is an
    s_barrier at barrier_hit_factor x the loop's hitcount."""
    if record["hitcount"] == loop_hitcount:
        return True
    return (barrier_hit_factor != 1 and record["category"] == "s_barrier"
            and record["hitcount"] == barrier_hit_factor * loop_hitcount)


# The gfx950 ATT decoder (rocprofv3 1.4.2) reports each executed s_barrier twice: a loop's barriers carry twice the
# hitcount of every other instruction of the loop (and a once-per-wave barrier twice the wave count), so an exact
# hitcount match leaves them out of the loop body and its latency per iteration.
BARRIER_HIT_RULE = ("--barrier-hit-factor F: an s_barrier whose hitcount is F x the loop's is a loop instruction "
                    "(gfx950: F = 2)")


def analyze(records, loop_hitcount=None, barrier_hit_factor=1):
    """Aggregate stats by category for instructions with given hitcount (and, with barrier_hit_factor, the loop's
    s_barriers at that multiple of it)."""
    if loop_hitcount is None:
        loop_hitcount = find_loop_hitcount(records)

    cats = defaultdict(lambda: {"count": 0, "latency": 0, "stall": 0, "idle": 0})
    for r in records:
        if not in_loop(r, loop_hitcount, barrier_hit_factor):
            continue
        cat = r["category"]
        cats[cat]["count"] += 1
        cats[cat]["latency"] += r["latency"]
        cats[cat]["stall"] += r["stall"]
        cats[cat]["idle"] += r["idle"]

    positive_latency = sum(r["latency"] for r in records if r["hitcount"] > 0)
    selected_latency = sum(c["latency"] for c in cats.values())
    coverage_pct = 100.0 * selected_latency / positive_latency if positive_latency else 0.0
    return dict(cats), loop_hitcount, coverage_pct


def print_report(cats, loop_hitcount, coverage_pct, label=""):
    """Print a formatted analysis report."""
    total_lat = sum(c["latency"] for c in cats.values())
    total_stall = sum(c["stall"] for c in cats.values())
    total_idle = sum(c["idle"] for c in cats.values())
    total_count = sum(c["count"] for c in cats.values())
    latency_denominator = total_lat or 1
    stall_denominator = total_stall or 1

    if label:
        print(f"\n{'=' * 72}")
        print(f"  {label}")
        print(f"{'=' * 72}")
    print(
        f"  Loop hitcount: {loop_hitcount}  |  Instructions per iteration: {total_count}"
        f"  |  Selected-latency coverage: {coverage_pct:.1f}%"
    )
    print()
    print(f"  {'Category':<20} {'#':>4} {'Latency':>12} {'Stall':>12} {'Idle':>10}  {'Lat%':>6} {'Stall%':>7}")
    print(f"  {'-' * 20} {'-' * 4} {'-' * 12} {'-' * 12} {'-' * 10}  {'-' * 6} {'-' * 7}")

    for cat in CATEGORY_ORDER:
        if cat not in cats:
            continue
        c = cats[cat]
        lat_pct = 100.0 * c["latency"] / latency_denominator
        stall_pct = 100.0 * c["stall"] / stall_denominator
        lbl = CATEGORY_LABELS.get(cat, cat)
        print(f"  {lbl:<20} {c['count']:>4} {c['latency']:>12,} {c['stall']:>12,} {c['idle']:>10,}  {lat_pct:>5.1f}% {stall_pct:>6.1f}%")

    print(f"  {'-' * 20} {'-' * 4} {'-' * 12} {'-' * 12} {'-' * 10}")
    print(f"  {'TOTAL':<20} {total_count:>4} {total_lat:>12,} {total_stall:>12,} {total_idle:>10,}")
    print()
    print(f"  Overall stall rate: {100.0 * total_stall / latency_denominator:.1f}%")
    print(f"  Overall idle rate:  {100.0 * total_idle / latency_denominator:.1f}%")
    print()

    print("  Top stall sources:")
    ranked = sorted(cats.items(), key=lambda kv: kv[1]["stall"], reverse=True)
    for cat, c in ranked[:5]:
        if c["stall"] == 0:
            break
        lbl = CATEGORY_LABELS.get(cat, cat)
        print(f"    {lbl:<20} {100.0 * c['stall'] / stall_denominator:>5.1f}%  ({c['stall']:>12,})")
    print()


def print_detail(records, loop_hitcount, barrier_hit_factor=1):
    """Print per-instruction detail for the loop body."""
    print(f"\n{'=' * 90}")
    print(f"  Per-instruction detail (hitcount={loop_hitcount})")
    print(f"{'=' * 90}")
    print(f"  {'Vaddr':>8} {'Category':<18} {'Latency':>10} {'Stall':>10} {'Idle':>8}  Instruction")
    print(f"  {'-' * 8} {'-' * 18} {'-' * 10} {'-' * 10} {'-' * 8}  {'-' * 30}")

    for r in records:
        if not in_loop(r, loop_hitcount, barrier_hit_factor):
            continue
        cat = CATEGORY_LABELS.get(r["category"], r["category"])
        print(f"  {r['vaddr']:>8} {cat:<18} {r['latency']:>10,} {r['stall']:>10,} {r['idle']:>8,}  {r['inst']}")
    print()


def print_comparison(cats1, hc1, label1, cats2, hc2, label2):
    """Print side-by-side comparison of two runs."""
    all_cats = set(list(cats1.keys()) + list(cats2.keys()))
    total1 = sum(c["latency"] for c in cats1.values())
    total2 = sum(c["latency"] for c in cats2.values())
    stall1 = sum(c["stall"] for c in cats1.values())
    stall2 = sum(c["stall"] for c in cats2.values())
    latency_denominator1 = total1 or 1
    latency_denominator2 = total2 or 1
    stall_denominator1 = stall1 or 1
    stall_denominator2 = stall2 or 1

    print(f"\n{'=' * 80}")
    print(f"  Comparison: {label1} vs {label2}")
    print(f"{'=' * 80}")
    print(f"  {'':>20} {'--- ' + label1 + ' ---':>24}  {'--- ' + label2 + ' ---':>24}  {'Delta':>7}")
    print(f"  {'Category':<20} {'Lat%':>7} {'Stall%':>7} {'#':>4}    {'Lat%':>7} {'Stall%':>7} {'#':>4}  {'Lat':>7}")
    print(f"  {'-' * 20} {'-' * 7} {'-' * 7} {'-' * 4}    {'-' * 7} {'-' * 7} {'-' * 4}  {'-' * 7}")

    for cat in CATEGORY_ORDER:
        if cat not in all_cats:
            continue
        c1 = cats1.get(cat, {"count": 0, "latency": 0, "stall": 0, "idle": 0})
        c2 = cats2.get(cat, {"count": 0, "latency": 0, "stall": 0, "idle": 0})
        lp1 = 100.0 * c1["latency"] / latency_denominator1
        lp2 = 100.0 * c2["latency"] / latency_denominator2
        sp1 = 100.0 * c1["stall"] / stall_denominator1
        sp2 = 100.0 * c2["stall"] / stall_denominator2
        delta = lp2 - lp1
        lbl = CATEGORY_LABELS.get(cat, cat)
        print(f"  {lbl:<20} {lp1:>6.1f}% {sp1:>6.1f}% {c1['count']:>4}    {lp2:>6.1f}% {sp2:>6.1f}% {c2['count']:>4}  {delta:>+6.1f}%")

    cnt1 = sum(c["count"] for c in cats1.values())
    cnt2 = sum(c["count"] for c in cats2.values())
    sr1 = 100.0 * stall1 / latency_denominator1
    sr2 = 100.0 * stall2 / latency_denominator2
    print(f"  {'-' * 20}")
    print(f"  Total instructions:  {cnt1:>4}  vs  {cnt2:>4}")
    norm1 = total1 / hc1
    norm2 = total2 / hc2
    print(f"  Raw total latency:   {total1:>12,}  vs  {total2:>12,}")
    delta = 100.0 * norm2 / norm1 - 100 if norm1 else float("nan")
    print(f"  Latency / hitcount:  {norm1:>12,.2f}  vs  {norm2:>12,.2f}  ({delta:>+.1f}%)")
    print(f"  Stall rate:          {sr1:>5.1f}%  vs  {sr2:>5.1f}%")
    print()


def json_summary(path, label, cats, loop_hitcount, coverage_pct, codeobj):
    total_latency = sum(category["latency"] for category in cats.values())
    total_stall = sum(category["stall"] for category in cats.values())
    total_idle = sum(category["idle"] for category in cats.values())
    total_count = sum(category["count"] for category in cats.values())
    return {
        "schema_version": 1,
        "path": str(Path(path).resolve()),
        "label": label,
        "code_object_id": codeobj,
        "loop_hitcount": loop_hitcount,
        "instructions_per_iteration": total_count,
        "selected_latency_coverage_pct": coverage_pct,
        "other_latency_pct": (
            100.0 * cats.get("other", {}).get("latency", 0) / (total_latency or 1)
        ),
        "totals": {
            "latency": total_latency,
            "stall": total_stall,
            "idle": total_idle,
            "latency_per_hitcount": total_latency / loop_hitcount,
            "stall_rate_pct": 100.0 * total_stall / (total_latency or 1),
            "idle_rate_pct": 100.0 * total_idle / (total_latency or 1),
        },
        "categories": cats,
    }


SYNC_MNEMONIC_PREFIXES = ("s_barrier", "s_sleep", "s_sethalt", "s_wakeup")
WAIT_CATEGORIES = {name for name in CATEGORY_ORDER if name.startswith("s_wait")}
CYCLE_CLASSES = ("memory_wait", "sync", "issue")


def parse_frames(source: str):
    """Split a decoder Source stack into (path, line or None) frames, innermost first."""
    frames = []
    for part in (source or "").split("->"):
        part = part.strip()
        if not part:
            continue
        path, sep, line = part.rpartition(":")
        if sep and line.isdigit():
            frames.append((path, int(line)))
        elif sep and line == "?":
            frames.append((path, None))
        else:
            frames.append((part, None))
    return frames


class DefResolver:
    """Name the innermost Python ``def`` enclosing a source line (``?`` when unknown)."""

    def __init__(self, remap=None):
        self.remap = list(remap or [])
        self._cache = {}

    def _spans(self, path: str):
        if path in self._cache:
            return self._cache[path]
        spans = []
        real = path
        for old, new in self.remap:
            if real.startswith(old):
                real = new + real[len(old):]
                break
        try:
            tree = ast.parse(Path(real).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError):
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    spans.append((node.lineno, node.end_lineno or node.lineno, node.name))
        self._cache[path] = spans
        return spans

    def name(self, path: str, line):
        if line is None:
            return "?"
        best = None
        for start, end, name in self._spans(path):
            if start <= line <= end and (best is None or start >= best[0]):
                best = (start, end, name)
        return best[2] if best else "?"


def frame_labels(source: str, resolver: DefResolver):
    """``basename:def:line`` for each frame of a Source stack, innermost first."""
    labels = []
    for path, line in parse_frames(source):
        base = path.rsplit("/", 1)[-1]
        labels.append(f"{base}:{resolver.name(path, line)}:{'?' if line is None else line}")
    return labels


def load_stage_rules(path):
    with open(path, encoding="utf-8") as stream:
        raw = json.load(stream)
    rules = {"stages": [], "sync": []}
    for key in ("stages", "sync"):
        for rule in raw.get(key, []):
            frames = rule.get("frames")
            if not frames:
                raise ValueError(f"{path}: every {key} rule needs a non-empty 'frames' list")
            if key == "stages" and not rule.get("stage"):
                raise ValueError(f"{path}: every stages rule needs a 'stage' name")
            rules[key].append(
                {"stage": rule.get("stage"), "frames": [re.compile(p) for p in frames]}
            )
    return rules


def _rule_matches(labels, rule) -> bool:
    return all(any(p.search(label) for label in labels) for p in rule["frames"])


def stage_of(labels, rules) -> str:
    for rule in rules["stages"]:
        if _rule_matches(labels, rule):
            return rule["stage"]
    return "unmapped"


def cycle_class(record, labels, rules) -> str:
    if mnemonic_of(record["inst"]).startswith(SYNC_MNEMONIC_PREFIXES):
        return "sync"
    if any(_rule_matches(labels, rule) for rule in rules["sync"]):
        return "sync"
    if record["category"] in WAIT_CATEGORIES:
        return "memory_wait"
    return "issue"


def in_rule_order(stages, rules):
    """``stages`` (a dict by stage name) ordered as the stage rules name them, then the others by name."""
    ranked = [name for name in dict.fromkeys(rule["stage"] for rule in rules["stages"]) if name in stages]
    ranked += sorted(name for name in stages if name not in ranked)
    return {name: stages[name] for name in ranked}


def stage_breakdown(records, rules, resolver, top=5, mnemonics=0):
    """Per-stage totals over every executed instruction, with the cycle split;
    with ``mnemonics`` > 0 also each stage's top mnemonics by latency."""
    stages = {}
    for record in records:
        if record["hitcount"] <= 0:
            continue
        labels = frame_labels(record["source"], resolver)
        stage = stage_of(labels, rules)
        entry = stages.setdefault(stage, {
            "instructions": 0, "hits": 0, "latency": 0, "stall": 0, "idle": 0,
            **{name: 0 for name in CYCLE_CLASSES}, "_rows": [],
        })
        kind = cycle_class(record, labels, rules)
        entry["instructions"] += 1
        entry["hits"] += record["hitcount"]
        entry["latency"] += record["latency"]
        entry["stall"] += record["stall"]
        entry["idle"] += record["idle"]
        entry[kind] += record["latency"]
        entry["_rows"].append((record, kind, labels[0] if labels else ""))
    for entry in stages.values():
        if mnemonics > 0:
            by_mnemonic = {}
            for r, _kind, _frame in entry["_rows"]:
                name = mnemonic_of(r["inst"]) or "?"
                m = by_mnemonic.setdefault(name, {"mnemonic": name, "instructions": 0, "hits": 0, "latency": 0})
                m["instructions"] += 1
                m["hits"] += r["hitcount"]
                m["latency"] += r["latency"]
            ranked = sorted(by_mnemonic.values(), key=lambda m: (-m["latency"], m["mnemonic"]))
            for m in ranked:
                m["latency_pct"] = 100.0 * m["latency"] / entry["latency"] if entry["latency"] else 0.0
            entry["top_mnemonics"] = ranked[:mnemonics]
        rows = sorted(entry.pop("_rows"), key=lambda item: item[0]["stall"], reverse=True)
        entry["latency_per_hit"] = entry["latency"] / entry["hits"] if entry["hits"] else 0.0
        entry["top_stalls"] = [
            {
                "vaddr": r["vaddr"], "inst": r["inst"], "hitcount": r["hitcount"],
                "latency": r["latency"], "stall": r["stall"], "class": kind, "frame": frame,
            }
            for r, kind, frame in rows[:top] if r["stall"] > 0
        ]
    return in_rule_order(stages, rules)


def print_stage_report(stages, label=""):
    total = sum(entry["latency"] for entry in stages.values()) or 1
    if label:
        print(f"\n{'=' * 100}\n  {label}\n{'=' * 100}")
    print(f"  {'Stage':<18} {'#':>5} {'Hits':>9} {'Latency':>12} {'Lat%':>6} {'Lat/hit':>8}"
          f" {'MemWait%':>9} {'Sync%':>6} {'Issue%':>7} {'Idle':>11}")
    for name, entry in stages.items():
        latency = entry["latency"] or 1
        print(
            f"  {name:<18} {entry['instructions']:>5} {entry['hits']:>9,} {entry['latency']:>12,}"
            f" {100.0 * entry['latency'] / total:>5.1f}% {entry['latency_per_hit']:>8.1f}"
            f" {100.0 * entry['memory_wait'] / latency:>8.1f}% {100.0 * entry['sync'] / latency:>5.1f}%"
            f" {100.0 * entry['issue'] / latency:>6.1f}% {entry['idle']:>11,}"
        )
    print()
    for name, entry in stages.items():
        if not entry["top_stalls"]:
            continue
        print(f"  {name}: top instructions by stall")
        for row in entry["top_stalls"]:
            print(f"    {row['vaddr']:>8} {row['stall']:>11,} {row['class']:<11} {row['inst'][:48]:<48} {row['frame']}")
    print()
    if not any(entry.get("top_mnemonics") for entry in stages.values()):
        return
    for name, entry in stages.items():
        if not entry.get("top_mnemonics"):
            continue
        idle_pct = 100.0 * entry["idle"] / entry["latency"] if entry["latency"] else 0.0
        print(f"  {name}: idle {idle_pct:.1f}% of latency; top mnemonics by latency"
              f" (instructions, hits, latency, % of stage)")
        for m in entry["top_mnemonics"]:
            print(f"    {m['mnemonic']:<24} {m['instructions']:>6} {m['hits']:>10,} {m['latency']:>12,} {m['latency_pct']:>6.1f}%")
    print()


def ui_code(ui_dir):
    """A decoded ui_output directory's code.json entries (``[inst, _, index, source, ...]``)."""
    return json.loads((Path(ui_dir) / "code.json").read_text(encoding="utf-8"))["code"]


def ui_waves(ui_dir):
    """A decoded ui_output directory's waves in file-name order: ``(path, wave)`` per ``se*_sm*_sl*_wv*.json``,
    each wave's instructions ``[time, type, stall, duration, code_index]``."""
    for path in sorted(Path(ui_dir).glob("se*_sm*_sl*_wv*.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))["wave"]


def wave_stage_cycles(ui_dir, rules, resolver):
    """Per-wave wall cycles of each stage from a decoded ui_output directory.

    Each wave JSON lists its instructions as ``[time, type, stall, duration,
    code_index]``; an instruction owns the cycles from its issue to the next
    one's (the last one's to the wave's end), so a wave's stage cycles add up
    to its lifetime. Returns ``(stages, waves)``: per stage (in rule order) a
    list with, for each wave that ran it, ``(cycles, first issue, end of its
    last instruction)`` in trace time, and per wave its file, begin and end.
    """
    code = ui_code(ui_dir)
    stage_by_index = {}
    for entry in code:
        index, source = entry[2], entry[3]
        stage_by_index[index] = stage_of(frame_labels(source, resolver), rules)
    stages = defaultdict(list)
    waves = []
    for path, wave in ui_waves(ui_dir):
        instructions = wave.get("instructions") or []
        if not instructions:
            continue
        per_stage = {}
        for i, inst in enumerate(instructions):
            following = instructions[i + 1][0] if i + 1 < len(instructions) else wave["end"]
            name = stage_by_index.get(inst[4], "unmapped")
            cycles, first, last = per_stage.get(name, (0, inst[0], following))
            per_stage[name] = (cycles + max(0, following - inst[0]), min(first, inst[0]), max(last, following))
        for name, value in per_stage.items():
            stages[name].append(value)
        waves.append({"file": path.name, "begin": wave["begin"], "end": wave["end"]})
    return in_rule_order(stages, rules), waves


def wave_timeline(ui_dir, wave_name, rules, resolver, merge=(), min_cycles=0):
    """One wave's stages in time order: runs of consecutive instructions of one stage (after ``merge``, a list
    of (name, set of stages) that count as one phase), each ``(phase, start, cycles)`` with start from the
    wave's begin; a run shorter than ``min_cycles`` joins the run before it (so a phase interrupted by a short
    other stage stays one run). Instruction cycles as wave_stage_cycles: issue to the next issue."""
    ui_dir = Path(ui_dir)
    code = ui_code(ui_dir)
    phase_of = {}
    for entry in code:
        stage = stage_of(frame_labels(entry[3], resolver), rules)
        phase_of[entry[2]] = next((name for name, members in merge if stage in members), stage)
    wave = json.loads((ui_dir / f"{wave_name}.json").read_text(encoding="utf-8"))["wave"]
    instructions = wave.get("instructions") or []
    runs = []
    for i, inst in enumerate(instructions):
        following = instructions[i + 1][0] if i + 1 < len(instructions) else wave["end"]
        phase = phase_of.get(inst[4], "unmapped")
        cycles = max(0, following - inst[0])
        if runs and runs[-1][0] == phase:
            runs[-1][2] += cycles
        else:
            runs.append([phase, inst[0] - wave["begin"], cycles])
    merged = []
    for run in runs:
        if merged and (run[2] < min_cycles or merged[-1][0] == run[0]):
            merged[-1][2] += run[2]
        else:
            merged.append(list(run))
    return [tuple(r) for r in merged], wave["end"] - wave["begin"]


def print_wave_timeline(runs, lifetime, clock_mhz, label=""):
    print(f"\n  {label}: stage timeline (start us from the wave's begin, us), lifetime {lifetime / clock_mhz:.2f} us")
    for phase, start, cycles in runs:
        print(f"  {start / clock_mhz:9.2f} {cycles / clock_mhz:8.2f}  {phase}")


def wave_span(waves):
    """Trace cycles from the first wave's begin to the last wave's end (0 without waves)."""
    return max(w["end"] for w in waves) - min(w["begin"] for w in waves) if waves else 0


def wave_stage_summary(stages, waves):
    """Median / min / max per-wave cycles of each stage, and when it ran (from the first wave's begin)."""
    if not waves:
        return {}
    origin = min(w["begin"] for w in waves)
    return {
        name: {
            "waves": len(values),
            "median": statistics.median(v[0] for v in values),
            "min": min(v[0] for v in values),
            "max": max(v[0] for v in values),
            "first_start": min(v[1] for v in values) - origin,
            "median_start": statistics.median(v[1] for v in values) - origin,
            "median_end": statistics.median(v[2] for v in values) - origin,
            "last_end": max(v[2] for v in values) - origin,
        }
        for name, values in stages.items()
    }


def print_wave_report(stages, waves, clock_mhz, label=""):
    if not waves:
        print(f"  {label}: no decoded waves")
        return
    span = wave_span(waves)
    lifetimes = [w["end"] - w["begin"] for w in waves]
    if label:
        print(f"\n  {label}: per-wave stage time (wall cycles from each instruction's issue to the next)")
    print(f"  waves {len(waves)}; traced span {span:,} cycles = {span / clock_mhz:.2f} us;"
          f" wave lifetime median {statistics.median(lifetimes) / clock_mhz:.2f} us"
          f" [{min(lifetimes) / clock_mhz:.2f}, {max(lifetimes) / clock_mhz:.2f}] at {clock_mhz:g} MHz")
    print(f"  {'Stage':<18} {'waves':>6} {'median us':>10} {'min us':>8} {'max us':>8}"
          f" {'first start':>12} {'median start':>13} {'median end':>11} {'last end':>9}")
    for name, row in wave_stage_summary(stages, waves).items():
        print(f"  {name:<18} {row['waves']:>6} {row['median'] / clock_mhz:>10.2f}"
              f" {row['min'] / clock_mhz:>8.2f} {row['max'] / clock_mhz:>8.2f}"
              f" {row['first_start'] / clock_mhz:>12.2f} {row['median_start'] / clock_mhz:>13.2f}"
              f" {row['median_end'] / clock_mhz:>11.2f} {row['last_end'] / clock_mhz:>9.2f}")
    print()


def vmem_class(inst: str) -> str:
    """VMEM_CLASS_RULE: a vector-memory load's class for --vmem-bursts: its mnemonic without the
    ``buffer_load_`` / ``global_load_`` prefix, ``+lds`` when it copies into LDS (is_global_to_lds), e.g.
    ``dwordx4+lds``, ``dword+lds``, ``dwordx4``, ``ubyte``; "" for anything that is not a load."""
    mnemonic = mnemonic_of(inst)
    for prefix in ("buffer_load_", "global_load_lds_", "global_load_async_to_lds_", "global_load_"):
        if mnemonic.startswith(prefix):
            width = mnemonic[len(prefix):]
            return width + ("+lds" if is_global_to_lds(mnemonic, inst) else "")
    return ""


VMEM_CLASS_RULE = ("a load's class is its mnemonic past buffer_load_/global_load_ (the width), with +lds when it "
                   "copies global memory into LDS (GLOBAL_TO_LDS_RULE)")
VMEM_BURST_RULE = ("each traced CU's (a ui_output wave file's se<N> prefix) VMEM load issues from all its waves, "
                   "in time order; a burst is a run of issues each at most GAP cycles after the one before; its "
                   "span is first to last issue, its cycles per issue span / (issues - 1), its blocked cycles the "
                   "sum of the decoder's stall column over its issues (cycles the issuing waves waited to issue)")


def vmem_bursts(ui_dir, gap=200):
    """Bursts of vector-memory load issues per traced CU (VMEM_BURST_RULE) from a decoded ui_output
    directory: a list of dicts with ``cu`` (the wave files' se<N> prefix), ``start`` (trace cycle of its
    first issue), ``issues``, ``span``, ``blocked`` and ``classes`` ({class: count}, VMEM_CLASS_RULE)."""
    klass = {entry[2]: vmem_class(entry[0]) for entry in ui_code(ui_dir)}
    issues = defaultdict(list)
    for path, wave in ui_waves(ui_dir):
        cu = path.name.split("_", 1)[0]
        for inst in wave.get("instructions") or []:
            name = klass.get(inst[4], "")
            if name:
                issues[cu].append((inst[0], inst[2], name))
    bursts = []
    for cu in sorted(issues):
        events = sorted(issues[cu])
        current = None
        for time, stall, name in events:
            if current is None or time - current["last"] > gap:
                current = {"cu": cu, "start": time, "last": time, "issues": 0, "blocked": 0,
                           "classes": defaultdict(int)}
                bursts.append(current)
            current["last"] = time
            current["issues"] += 1
            current["blocked"] += stall
            current["classes"][name] += 1
    for burst in bursts:
        burst["span"] = burst.pop("last") - burst["start"]
        burst["classes"] = dict(sorted(burst["classes"].items()))
    return bursts


def burst_signature(classes) -> str:
    """A burst's composition, e.g. ``32 dwordx4+lds + 8 dword+lds``, largest count first."""
    return " + ".join(f"{count} {name}" for name, count in sorted(classes.items(), key=lambda kv: (-kv[1], kv[0])))


def vmem_burst_summary(bursts):
    """Per burst composition (burst_signature): how many bursts, their issues, median span, median blocked
    cycles and median cycles per issue (span / (issues - 1); 0 for a one-issue burst), largest share first."""
    groups = defaultdict(list)
    for burst in bursts:
        groups[burst_signature(burst["classes"])].append(burst)
    rows = []
    for signature, members in groups.items():
        issues = members[0]["issues"]
        spans = [b["span"] for b in members]
        rows.append({
            "signature": signature, "bursts": len(members), "issues": issues,
            "median_span": statistics.median(spans),
            "median_blocked": statistics.median(b["blocked"] for b in members),
            "cycles_per_issue": statistics.median(spans) / (issues - 1) if issues > 1 else 0.0,
        })
    rows.sort(key=lambda r: (-r["bursts"] * r["issues"], r["signature"]))
    return rows


def print_vmem_bursts(rows, bursts, label="", gap=200):
    total = sum(b["issues"] for b in bursts)
    cus = len({b["cu"] for b in bursts})
    print(f"\n  {label}: VMEM load bursts (gap <= {gap} cycles; {total} issues on {cus} traced CUs)")
    print(f"  {'bursts':>6} {'issues':>6} {'median span':>12} {'cyc/issue':>10} {'median blocked':>15}  composition")
    for row in rows:
        print(f"  {row['bursts']:>6} {row['issues']:>6} {row['median_span']:>12,.0f} {row['cycles_per_issue']:>10.1f}"
              f" {row['median_blocked']:>15,.0f}  {row['signature']}")


WAITCNT_COUNTER_RULE = ("--waitcnt-counters: each loop s_waitcnt (BARRIER_HIT_RULE's loop body) is counted under the "
                        "counters its operand waits on, joined by '+' in vmcnt, expcnt, lgkmcnt order (e.g. "
                        "'vmcnt+lgkmcnt'); an s_waitcnt with no counter operand is 'none'; gfx12's per-counter "
                        "s_wait_* instructions are named by their own counter")


def waitcnt_counters(inst: str) -> str:
    """The counters one wait instruction waits on (WAITCNT_COUNTER_RULE), or "" for any other instruction."""
    mnemonic = mnemonic_of(inst)
    if mnemonic == "s_waitcnt":
        text = (inst or "").split(";", 1)[0].lower()
        names = [name for name in ("vmcnt", "expcnt", "lgkmcnt") if re.search(rf"\b{name}\(", text)]
        return "+".join(names) or "none"
    if mnemonic.startswith("s_wait_") or mnemonic.startswith("s_waitcnt_"):
        return mnemonic.split("_", 2)[-1]
    return ""


def waitcnt_breakdown(records, loop_hitcount, barrier_hit_factor=1):
    """The loop's wait instructions' count, latency, stall and idle per waited counter set (WAITCNT_COUNTER_RULE)."""
    out = defaultdict(lambda: {"count": 0, "latency": 0, "stall": 0, "idle": 0})
    for r in records:
        if not in_loop(r, loop_hitcount, barrier_hit_factor):
            continue
        name = waitcnt_counters(r["inst"])
        if not name:
            continue
        out[name]["count"] += 1
        out[name]["latency"] += r["latency"]
        out[name]["stall"] += r["stall"]
        out[name]["idle"] += r["idle"]
    return dict(sorted(out.items()))


def print_waitcnt_breakdown(rows, loop_hitcount, label=""):
    print(f"\n  {label}: loop waits by counter (per loop hit = latency / {loop_hitcount})")
    print(f"  {'counters':<20} {'#':>4} {'latency':>12} {'stall':>12} {'per hit':>9}")
    for name, row in rows.items():
        print(f"  {name:<20} {row['count']:>4} {row['latency']:>12,} {row['stall']:>12,}"
              f" {row['latency'] / (loop_hitcount or 1):>9.1f}")


MFMA_REGION_RULE = ("--mfma-regions: a kernel's executed instructions (hitcount > 0) in address order fall into the "
                    "prologue (before its first MFMA), the body (first to last MFMA, the K loop and any peeled K "
                    "steps) and the epilogue (after its last MFMA, the output stores); each region's latency is "
                    "divided by the traced waves, the hitcount of the first executed instruction (the kernel entry, "
                    "run once a wave), so two kernels' regions compare per wave whether their K loop is a loop or "
                    "unrolled straight-line code")


def mfma_regions(records):
    """MFMA_REGION_RULE: {"waves", "mfma_per_wave", "regions": {region: {"latency_per_wave", "categories":
    {category: latency_per_wave}}}} of one code object's records; None when no MFMA executed."""
    executed = sorted((r for r in records if r["hitcount"] > 0), key=lambda r: r["vaddr"])
    marks = [i for i, r in enumerate(executed) if r["category"] == "mfma"]
    if not marks:
        return None
    waves = executed[0]["hitcount"]
    spans = {"prologue": executed[:marks[0]], "body": executed[marks[0]:marks[-1] + 1],
             "epilogue": executed[marks[-1] + 1:]}
    regions = {}
    for name, rows in spans.items():
        cats = defaultdict(int)
        for r in rows:
            cats[r["category"]] += r["latency"]
        regions[name] = {"latency_per_wave": sum(cats.values()) / waves,
                         "categories": {c: cats[c] / waves for c in CATEGORY_ORDER if cats.get(c)}}
    return {"waves": waves, "mfma_per_wave": sum(r["hitcount"] for r in executed if r["category"] == "mfma") / waves,
            "latency_per_wave": sum(v["latency_per_wave"] for v in regions.values()), "regions": regions}


def print_mfma_regions(res, label=""):
    print(f"\n  {label}: per wave by region (MFMA_REGION_RULE; {res['waves']} waves, "
          f"{res['mfma_per_wave']:.0f} MFMA issues a wave, {res['latency_per_wave']:,.0f} cycles a wave)")
    for name, reg in res["regions"].items():
        cats = ", ".join(f"{CATEGORY_LABELS[c]} {v:,.0f}" for c, v in
                         sorted(reg["categories"].items(), key=lambda kv: -kv[1]))
        print(f"  {name:<9} {reg['latency_per_wave']:>10,.0f}  {cats}")


def main():
    parser = argparse.ArgumentParser(description="Analyze ATT stats CSV from rocprofv3")
    parser.add_argument("csv_files", nargs="+", help="ATT stats CSV file(s)")
    parser.add_argument("--labels", nargs="*", help="Labels for each CSV (for comparison)")
    parser.add_argument("--detail", action="store_true", help="Show per-instruction detail")
    parser.add_argument(
        "--codeobj",
        type=int,
        help="filter the CSV Codeobj column (a code-object load ID, not a dispatch ID)",
    )
    parser.add_argument("--dispatch", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--loop-hitcount",
        type=int,
        action="append",
        help="explicit hot-loop hitcount; pass once for all CSVs or once per CSV",
    )
    parser.add_argument(
        "--loop-region", choices=("auto", "loop", "kernel"), default="auto",
        help="the region analyzed (LOOP_REGION_RULE): auto, the largest hitcount x instructions (default); loop, the "
             "same among hitcounts above the first instruction's; kernel, the first instruction's hitcount",
    )
    parser.add_argument(
        "--barrier-hit-factor", type=int, default=1, metavar="F",
        help="count an s_barrier at F x the loop hitcount in the loop body (gfx950's decoder counts each "
             "executed s_barrier twice: F = 2; default 1, exact hitcount only)",
    )
    parser.add_argument("--json-out", type=Path, help="write the metric vector as JSON")
    parser.add_argument(
        "--stages", type=Path,
        help="stage rules JSON: report every executed instruction by stage (see the module doc)",
    )
    parser.add_argument("--top", type=int, default=5, help="--stages: top instructions by stall per stage")
    parser.add_argument(
        "--mnemonics", type=int, default=0,
        help="--stages: also each stage's decoder idle %% and its N mnemonics with the most latency (0: none)",
    )
    parser.add_argument(
        "--waves", type=Path, nargs="*", default=None,
        help="--stages: decoded ui_output directories (one per CSV, same order) for per-wave stage time",
    )
    parser.add_argument("--clock-mhz", type=float, default=2400.0, help="--waves: shader clock for us")
    parser.add_argument(
        "--timeline", default=None, metavar="WAVE",
        help="--stages with --waves: also one wave's stage timeline (WAVE: a wave file's stem in each ui_output "
             "directory, e.g. se0_sm0_sl0_wv0)",
    )
    parser.add_argument(
        "--timeline-merge", action="append", default=[], metavar="NAME=STAGE|STAGE...",
        help="--timeline: count these stages as one phase NAME (repeatable)",
    )
    parser.add_argument(
        "--timeline-min-us", type=float, default=0.0,
        help="--timeline: a run shorter than this joins the run before it",
    )
    parser.add_argument(
        "--waitcnt-counters", action="store_true",
        help="also the loop's s_waitcnt latency by the counters each waits on (WAITCNT_COUNTER_RULE)",
    )
    parser.add_argument(
        "--vmem-bursts", type=Path, nargs="+", default=None, metavar="UI_DIR",
        help="also each decoded ui_output directory's (one per CSV, same order) VMEM load bursts per traced CU, "
             "by composition (VMEM_BURST_RULE)",
    )
    parser.add_argument(
        "--burst-gap", type=int, default=200,
        help="--vmem-bursts: the largest gap in cycles between two issues of one burst (default 200)",
    )
    parser.add_argument(
        "--mfma-regions", action="store_true",
        help="also each CSV's prologue, body and epilogue cycles a wave by category (MFMA_REGION_RULE)",
    )
    parser.add_argument(
        "--source-remap", action="append", default=[], metavar="OLD=NEW",
        help="--stages: read Source paths starting with OLD under NEW to name their defs",
    )
    args = parser.parse_args()
    if args.mnemonics < 0:
        parser.error("--mnemonics takes a count of 0 or more")
    if args.mnemonics and args.stages is None:
        parser.error("--mnemonics takes --stages")
    if args.stages is not None:
        return stages_main(parser, args)
    if args.dispatch is not None:
        parser.error(
            "--dispatch was incorrect: the CSV column is Codeobj, not Dispatch_Id; "
            "use --codeobj only when a stats file contains multiple code objects"
        )
    if args.loop_hitcount and len(args.loop_hitcount) not in (1, len(args.csv_files)):
        parser.error("--loop-hitcount must be supplied once or once per CSV")
    if args.loop_hitcount and args.loop_region != "auto":
        parser.error("--loop-region and --loop-hitcount: give one")
    if args.barrier_hit_factor < 1:
        parser.error("--barrier-hit-factor takes 1 or more")
    if args.vmem_bursts is not None and len(args.vmem_bursts) != len(args.csv_files):
        parser.error("--vmem-bursts takes one ui_output directory per CSV")
    if args.burst_gap < 0:
        parser.error("--burst-gap takes 0 or more")

    all_data, selections = [], []
    for i, path in enumerate(args.csv_files):
        try:
            records = parse_att_csv(path)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        try:
            records, selected_code_object_id = select_code_object(
                records, args.codeobj
            )
        except ValueError as error:
            parser.error(f"{path}: {error}")
        requested_hitcount = None
        if args.loop_hitcount:
            requested_hitcount = args.loop_hitcount[0 if len(args.loop_hitcount) == 1 else i]
        label = args.labels[i] if args.labels and i < len(args.labels) else path
        try:
            requested_hitcount, selection = loop_selection(records, args.loop_region, requested_hitcount)
        except ValueError as error:
            parser.error(f"{path}: {error}")
        cats, hc, coverage_pct = analyze(records, requested_hitcount, args.barrier_hit_factor)
        if hc <= 0 or not cats:
            parser.error(f"{path}: no positive-hitcount loop body was found")
        print_loop_selection(selection, label)
        selections.append(selection)
        all_data.append(
            (cats, hc, coverage_pct, label, records, path, selected_code_object_id)
        )

    if len(all_data) == 1:
        cats, hc, coverage_pct, label, records, _, _ = all_data[0]
        print_report(cats, hc, coverage_pct, label)
        if args.detail:
            print_detail(records, hc, args.barrier_hit_factor)
    elif len(all_data) == 2:
        cats1, hc1, coverage1, label1, records1, _, _ = all_data[0]
        cats2, hc2, coverage2, label2, records2, _, _ = all_data[1]
        print_report(cats1, hc1, coverage1, label1)
        print_report(cats2, hc2, coverage2, label2)
        print_comparison(cats1, hc1, label1, cats2, hc2, label2)
        if args.detail:
            print_detail(records1, hc1, args.barrier_hit_factor)
            print_detail(records2, hc2, args.barrier_hit_factor)
    else:
        for cats, hc, coverage_pct, label, records, _, _ in all_data:
            print_report(cats, hc, coverage_pct, label)
            if args.detail:
                print_detail(records, hc, args.barrier_hit_factor)

    wait_rows = []
    if args.waitcnt_counters:
        for _cats, hc, _cov, label, records, _path, _cid in all_data:
            rows = waitcnt_breakdown(records, hc, args.barrier_hit_factor)
            print_waitcnt_breakdown(rows, hc, label)
            wait_rows.append(rows)

    region_rows = []
    if args.mfma_regions:
        for _cats, _hc, _cov, label, records, path, _cid in all_data:
            res = mfma_regions(records)
            if res is None:
                parser.error(f"--mfma-regions: {path} has no executed MFMA")
            print_mfma_regions(res, label)
            region_rows.append(res)

    burst_rows = []
    if args.vmem_bursts is not None:
        for (_cats, _hc, _cov, label, _records, _path, _cid), ui_dir in zip(all_data, args.vmem_bursts):
            if not (Path(ui_dir) / "code.json").is_file():
                parser.error(f"--vmem-bursts: {ui_dir} has no code.json")
            bursts = vmem_bursts(ui_dir, args.burst_gap)
            rows = vmem_burst_summary(bursts)
            print_vmem_bursts(rows, bursts, label, args.burst_gap)
            burst_rows.append(rows)

    if args.json_out:
        summaries = [
            json_summary(path, label, cats, hc, coverage_pct, code_object_id)
            for (
                cats,
                hc,
                coverage_pct,
                label,
                _records,
                path,
                code_object_id,
            ) in all_data
        ]
        for summary, selection in zip(summaries, selections):
            summary["loop_selection"] = selection
        for summary, rows in zip(summaries, wait_rows):
            summary["waitcnt_counters"] = {"rule": WAITCNT_COUNTER_RULE, "rows": rows}
        for summary, res in zip(summaries, region_rows):
            summary["mfma_regions"] = {"rule": MFMA_REGION_RULE, **res}
        for summary, rows in zip(summaries, burst_rows):
            summary["vmem_bursts"] = {"gap": args.burst_gap, "rule": VMEM_BURST_RULE, "rows": rows}
        args.json_out.write_text(
            json.dumps({"captures": summaries}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def stages_main(parser, args):
    try:
        rules = load_stage_rules(args.stages)
    except (OSError, ValueError, re.error) as error:
        parser.error(str(error))
    remap = []
    for item in args.source_remap:
        old, sep, new = item.partition("=")
        if not sep:
            parser.error("--source-remap takes OLD=NEW")
        remap.append((old, new))
    if args.waves is not None and len(args.waves) not in (0, len(args.csv_files)):
        parser.error("--waves takes one ui_output directory per CSV")
    if (args.timeline_merge or args.timeline_min_us) and not args.timeline:
        parser.error("--timeline-merge and --timeline-min-us apply to --timeline")
    if args.timeline and not args.waves:
        parser.error("--timeline WAVE needs --waves (the ui_output directory holding WAVE.json)")
    merge = []
    for item in args.timeline_merge:
        name, sep, members = item.partition("=")
        if not sep or not name or not members:
            parser.error("--timeline-merge takes NAME=STAGE|STAGE...")
        merge.append((name, set(members.split("|"))))
    resolver = DefResolver(remap)
    summaries = []
    for i, path in enumerate(args.csv_files):
        try:
            records, code_object_id = select_code_object(parse_att_csv(path), args.codeobj)
        except (OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        label = args.labels[i] if args.labels and i < len(args.labels) else path
        stages = stage_breakdown(records, rules, resolver, args.top, args.mnemonics)
        print_stage_report(stages, label)
        summary = {
            "schema_version": 1, "path": str(Path(path).resolve()), "label": label,
            "code_object_id": code_object_id, "stages": stages,
        }
        if args.timeline:
            if not (Path(args.waves[i]) / f"{args.timeline}.json").is_file():
                parser.error(f"--timeline: {args.waves[i]} has no {args.timeline}.json")
            runs, lifetime = wave_timeline(
                args.waves[i], args.timeline, rules, resolver, merge, args.timeline_min_us * args.clock_mhz
            )
            print_wave_timeline(runs, lifetime, args.clock_mhz, f"{label} {args.timeline}")
        if args.waves:
            wave_stages, waves = wave_stage_cycles(args.waves[i], rules, resolver)
            print_wave_report(wave_stages, waves, args.clock_mhz, label)
            summary["waves"] = {
                "clock_mhz": args.clock_mhz,
                "count": len(waves),
                "span_cycles": wave_span(waves),
                "stage_cycles": wave_stage_summary(wave_stages, waves),
            }
        summaries.append(summary)
    if args.json_out:
        args.json_out.write_text(
            json.dumps({"captures": summaries}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
