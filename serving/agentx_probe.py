#!/usr/bin/env python3
"""agentx_probe.py: predict a full InferenceX AgentX point (a 3600 s profile) from a probe, an AgentX run of the
same configuration with a short profile, and validate that prediction against full points.

A probe is `manage_server.py run --config C --client agentic-cN --client-duration agentic-cN=T` (T = 1200 s by
default): the same server start, InferenceX client and warmup as the full point, only the profile is shorter. Its
metrics are InferenceX's own (infx.results.agentic.artifacts.load_records_with_accounting,
request_metrics.compute_latency_stats / compute_throughput_stats, published_metrics.interactivity, per GPU = / the
aggregate's num_gpus) over the profiling records that ended by t0 + T, t0 the earliest credit_issued_ns of the
profiling records (CUT_RULE). A record that ends by t0 + T is the same in a T-second profile and in a full one (the
profile's stop changes only what is issued after T and the grace-period drain), so a full point's records give the
probe it would have had; the probe drops its own drain the same way.

The cut is biased low and consistently so (BIAS): over the first minutes all C lanes start at once (an empty server,
then a prefill burst), the requests in flight at t0 + T are not counted while their work is, and the AgentX replay is
nearly deterministic at one concurrency (the same conversations in nearly the same order), so its token mix over the
hour is the same in every run. The prediction divides the cut by the ratio cut / full that full points at the same
concurrency had (`calibrate`): full = cut / ratio(C), per metric (total and output tok/s/GPU, P90 interactivity).

Modes (POINT is AGGREGATE_JSON, InferenceX's agentic-cN.json, its profile_export.jsonl found beside it in
aiperf/ (a kept point) or result/aiperf_artifacts/ (a run directory), or AGGREGATE_JSON,EXPORT; CONFIG=POINT names its
configuration for the leave-one-configuration-out rule and the ranking):

  verify POINT...                  recompute each aggregate's request metrics from its export with InferenceX's
                                   compute_request_metrics and round_floats; exit 1 unless every compared field
                                   (VERIFY_FIELDS) and the request accounting are equal
  cut [--cut-s T...] POINT...      InferenceX's metrics over the records ended by t0 + T, beside the full set's,
                                   and the warmup phase's records and span (warmup_span(), part of the cost)
  calibrate --cut-s T CONFIG=POINT... --out CAL.json
                                   per point cut / full per metric; per concurrency the median ratio (CAL.json)
  bias [--cut-s T] [--ramp-s R] POINT...
                                   where a full point's cut loses (bias()): completed-token rates over the ramp,
                                   the steady window and the rest of the profile, the requests in flight at the cut,
                                   the cut's mean lengths beside the full set's, P90 interactivity by start window
  predict --calibration CAL.json POINT...
                                   the probe's cut at the calibration's T divided by the ratio at its concurrency;
                                   "speed" = the probe's cut output tok/s per server (per GPU x GPUs; at one
                                   concurrency that is the per-lane progress through the replay) over the calibration
                                   points' median at that concurrency, with a warning outside [1 - SPEED_TOLERANCE,
                                   1 + SPEED_TOLERANCE] (the ratio depends on how far into the replay each lane gets;
                                   see the README) and one when the probe's GPU count is not the calibration's
  validate --cut-s T [--resolve F] CONFIG=POINT...
                                   per point the prediction from the ratios of the other configurations at its
                                   concurrency (leave one configuration out), its error per metric, the mean |error|,
                                   bias and worst; the ranking agreement among configurations at each concurrency,
                                   over all pairs of points of different configurations and over the pairs whose full
                                   values differ by more than F (default 0.03, about a full run's own repetition spread)
                                   compared on the plain cut, or the steady estimate for the steady estimators (a
                                   common ratio does not reorder points); the repeatability per configuration and
                                   concurrency with 2+ points (repeatability(): the spread of the cut beside the full
                                   values', the probe's own repetition noise); --band LO:HI
                                   adds the summary and ranking over LO <= C <= HI; --estimator picks the
                                   probe (calibrated-cut) or a candidate it was judged against: cut (no
                                   calibration), steady (steady(): the records after --ramp-s stand for the rest
                                   of the hour, no calibration) and calibrated-steady
  pair [--cut-s T] [--tolerance METRIC=FRACTION...] FULL PROBE
                                   the probe's cut at T beside the full point's own cut at T, per metric probe / full
                                   - 1, with each point's warmup kind, warmup records and span: the check that a probe
                                   of another warmup kind (InferenceX's fast mode) sees what the full point's first T
                                   seconds saw; exit 1 when a --tolerance (|probe / full - 1| <= FRACTION) fails;
                                   each side's cut window in UTC (cut_window: t0_utc, cut_end_utc) for its stalls
  points [--min-profile-s S] [--paths] ROOT...
                                   the validation set: every AgentX aggregate (agentic-cN.json) under the ROOTs
                                   with its export beside it and a profile (duration_seconds) of at least S
                                   (default 3000: full points, not probes), one row per distinct export (SHA-256),
                                   a kept copy (aiperf/) named over a run directory's (find_points()); --paths
                                   prints only the aggregates, to label CONFIG= for calibrate and validate

  settle [--bin-s 300] [--band 0.03] [--horizon-s 3600] [--windows-out FILE] POINT...
                                   when a full point's metrics settle (SETTLE_RULE): bins over the warmup (ending
                                   at t0) and the profile, each with the server's completed-token rate (records of
                                   both phases ended in the bin / bin, input tok/s/GPU beside) and InferenceX's
                                   metrics of the requests issued in it (P90 and median interactivity, TTFT and ITL
                                   p50/p90, mean ISL and OSL, prefix-cached share from usage_prompt_cache_read_tokens,
                                   requests in flight); the cuts at every bin edge; per metric the hour value, the
                                   T after which every cut stays within the band, the bin from which every bin does,
                                   and the bins' spread after the first; the warmup's cold burst (cold_burst(): the
                                   first request of every lane, prompts nobody has cached) and its share of the
                                   warmup; the point's cost (run_cost(): load, warmup, profile, client, lease); a
                                   summary row per point when given several. --windows-out writes each bin as
                                   NAME=START,END (UTC) for batch_log.py pressure / dp-spread --window, the server
                                   state per bin. AgentX warmup requests ask for one output token (prefill only):
                                   they measure no output rate or interactivity
  window [--start-s S] [--t-s T] [--rule issued|completed] POINT...
                                   InferenceX's metrics over one window [t0 + S, t0 + S + T] (WINDOW_RULE: issued,
                                   the profile a run started S s later and T s long would count, S = 0 the cut;
                                   completed, the records of both phases ended in it, throughput = tokens / T)
  windows [--t-s T,...] [--step-s 300] [--horizon-s 3600] [--min-start-s 0] [--rule issued|completed]
          [--calibrate-by concurrency|regime] [--regime LABEL=NAME,...] [--within F,...] [--starts-table S,...]
          CONFIG=POINT...
                                   every window [s, s + T] (T default 300 600 900 1200 1800 2400 s, s on the step
                                   grid, s + T <= horizon) of every point against its hour: error per metric
                                   (METRICS and, uncalibrated, P90 TTFT and median ITL), calibrated leave one
                                   configuration out by the other configurations' window / hour ratio at the same
                                   concurrency (or regime); per regime and T mean |error|, bias and worst over every
                                   start, the best start, the shortest window whose worst |error| over the regime's
                                   points stays within each band (over the three metrics and per metric; an in-sample
                                   choice among many windows); ranking of configurations per T with the misordered
                                   pairs; --starts-table the fixed windows (s chosen beforehand) per regime with the
                                   GPU hours of a run to s + T beside the full point's (run_cost()); --point-rows
                                   S:T,... each point's errors for those windows

  The recipe (RECIPE_RULE, AB_RULE; serving/README.md "The AgentX recipe"): a probe is a run with the standard warmup
  and a D-second profile (--client-duration NAME=D, D 2400 by default); its estimate of the hour states the error its
  regime had in full points. Those full points are the evidence, an evidence mode's JSON that the caller supplies
  (--evidence FILE, required by estimate and ab; the tool holds no evidence of its own).
  estimate --probe [CONFIG=]PROBE [--probe-regime LABEL] [--window S:T] [--calibrate-by concurrency|regime|none]
           [--regime LABEL=NAME,...] --evidence FILE [CONFIG=FULL_POINT...]
                                   the probe's window (WINDOW_RULE completed, [0, D] by default) per metric divided
                                   by the median window / hour ratio of the full points that calibrate it
                                   (calibration_partners(): its concurrency, not across the collapsing line; or its
                                   regime), the band (recipe_bands(): mean |error|, bias, worst of the same estimator
                                   over the evidence's points of the regime, leave one configuration out) and the hour
                                   within the worst, P90 TTFT and median ITL beside, the speed check (predict_one(), and
                                   each calibration point's speed), the collapse indicator (P90 TTFT above
                                   COLLAPSE_TTFT_P90_S), the run.json admission verdict and the GPU time against a full
                                   point; a probe that is a full point also gets estimate / its own hour - 1. A fast or
                                   per-lane-N warmup is refused
  ab [--window S:T] [--regime LABEL] --evidence FILE A B
                                   two configurations at one concurrency and GPU count over one window: B / A - 1 per
                                   metric against the regime's resolution limit (recipe_ab_limits(): the worst |window
                                   ratio / hour ratio - 1| of the evidence's pairs of different configurations, and the
                                   repetitions' window difference); a smaller difference is "not resolved"
  evidence [--keys S:T,...] [--regime LABEL=NAME,...] [--provenance TEXT] CONFIG=FULL_POINT...
                                   full points as evidence (--json FILE, for --evidence), its bands and A/B limits as
                                   tables
  evidence --evidence FILE         an evidence file's bands and A/B limits as tables (--json FILE writes it again)
  requests [--pair-key conversation_id,turn_index] [--loop] POINT [POINT]
                                   what the client sent and got per point (REQUESTS_RULE): the agentx argv's
                                   --extra-inputs words (benchmark_command.txt) and AIPerf's scenario injections
                                   (aiperf.log "Scenario NAME: injecting" lines), and per phase the records, those with
                                   metrics, mean ISL and OSL, mean reasoning tokens and their share of OSL, and the
                                   records whose OSL equals the trace's max_tokens (osl_mismatch_diff_pct 0: OSL fixed
                                   by the trace under ignore_eos); with two points, the profiling records of the same
                                   trace turn (first record per key) side by side: ISL difference B - A (mean, share
                                   within +-5 tokens, most common values), OSL equality and mean reasoning tokens
                                   --loop adds each point's closed-loop accounting (LOOP_RULE, loop_accounting()): request
                                   rate, the client's response interval W (transport included: not the server's time),
                                   TTFT and decode, in flight L = X x mean W, the client's gap Z between a stream's turns,
                                   idle streams, stream occupancy = L + idle (a lane's overlapping streams each count, so
                                   it can exceed the lanes) and mean W / (W + Z)

Warmup kind (WARMUP_RULE, warmup_kind()): every point carries the warmup its AgentX run had, read from the agentx
argv InferenceX ran (benchmark_command.txt in aiperf/ or result/ beside the aggregate): "standard" (no
--warmup-requests-per-lane: the agentx preset's warmup, InferenceX's scenario), "fast" (--warmup-requests-per-lane 1:
InferenceX's fast mode, manage_server.py --client-fast-warmup) or "per-lane-N"; without that file, from the label
manage_server.py wrote in run.json's entry of "points" for the aggregate's measure ("infx-fast" = fast, from
--client-fast-warmup; "per-lane-N" = per-lane-N, from --client-warmup-requests NAME=N, N 1 = fast as in the argv);
without a label, from the aggregate's warmup records per lane (below FAST_PER_LANE_MAX: fast). calibrate and validate refuse points of more
than one kind; calibrate records the kind (a calibration without one is "standard": no AgentX run before this rule
had another warmup); predict refuses a probe of another kind than its calibration's unless --cross-warmup, which
says so in its warning (use it only for a family whose `pair` check passed).

--inferencex DIR (default: $INFERENCEX_E2E, else the inferencex-e2e directory of $INFERENCEX_ROOT) is the InferenceX
checkout's inferencex-e2e directory whose code computes every metric. --json OUT writes the mode's result.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import statistics
import sys
from pathlib import Path

METRICS = ("total", "output", "p90")  # tok/s/GPU total, output; P90 interactivity (tok/s/user)
LABELS = {"total": "total tok/s/GPU", "output": "output tok/s/GPU", "p90": "P90 interactivity"}
DEFAULT_CUT_S = 1200.0
DEFAULT_RESOLVE = 0.03
SPEED_TOLERANCE = 0.25
CUT_RULE = ("InferenceX's metrics over the profiling records (load_records_with_accounting) whose request_end_ns <= "
            "t0 + T, t0 the earliest credit_issued_ns of those records")
VERIFY_FIELDS = ("total_tput_tps", "output_tput_tps", "input_tput_tps", "duration_seconds", "p90_itl", "p50_itl",
                 "p90_full_response_itl", "p90_ttft", "p50_e2el")


def infx_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    if os.environ.get("INFERENCEX_E2E"):
        return Path(os.environ["INFERENCEX_E2E"])
    if os.environ.get("INFERENCEX_ROOT"):
        return Path(os.environ["INFERENCEX_ROOT"]) / "inferencex-e2e"
    raise SystemExit("give --inferencex DIR (InferenceX's inferencex-e2e directory) or set INFERENCEX_E2E")


def import_infx(path: Path):
    """InferenceX's own metric code from the checkout at ``path`` (inferencex-e2e)."""
    sys.path.insert(0, str(path))
    try:
        from infx.results.agentic.artifacts import load_records_with_accounting
        from infx.results.agentic.common import round_floats
        from infx.results.agentic.request_metrics import (compute_latency_stats, compute_request_metrics,
                                                          compute_throughput_stats)
        from infx.results.published_metrics import interactivity
    finally:
        sys.path.pop(0)
    return argparse.Namespace(load=load_records_with_accounting, round_floats=round_floats,
                              latency=compute_latency_stats, throughput=compute_throughput_stats,
                              request=compute_request_metrics, interactivity=interactivity)


def parse_point(text: str, with_config: bool) -> dict:
    """CONFIG=AGG[,EXPORT] (with_config) or AGG[,EXPORT]: the aggregate, its export and a name."""
    config = None
    if with_config:
        config, sep, text = text.partition("=")
        if not sep or not config:
            raise SystemExit(f"{text!r}: give CONFIG=AGGREGATE_JSON[,EXPORT]")
    agg, _, export = text.partition(",")
    agg = Path(agg)
    if not export:
        found = export_beside(agg)
        if found is None:
            raise SystemExit(f"{agg}: no profile_export.jsonl in aiperf/ or result/aiperf_artifacts/ beside it")
        export = str(found)
    return {"config": config, "name": point_name(agg), "aggregate": str(agg), "export": export}


EXPORT_LAYOUTS = (("aiperf",), ("result", "aiperf_artifacts"))  # a kept point, a run directory


BENCHMARK_COMMAND_LAYOUTS = (("aiperf",), ("result",))  # a kept point (keep_point.sh), a run directory
WARMUP_OPTION = "--warmup-requests-per-lane"
FAST_PER_LANE_MAX = 3.0  # warmup records per lane below which a point without its agentx argv reads as fast
# manage_server.py's run.json "points"[]."warmup" of a measure that did not run the scenario's warmup (its
# FAST_WARMUP_LABEL, from --client-fast-warmup, and WARMUP_REQUESTS["label"] per-lane-N, from --client-warmup-requests)
RUN_FAST_WARMUP_LABEL = "infx-fast"
RUN_PER_LANE_LABEL = re.compile(r"per-lane-([1-9][0-9]*)")
RUN_JSON_LEVELS = 3  # run.json beside the aggregate (a kept point) or above it (a run directory <run>/<measure>/...)
WARMUP_RULE = ("the agentx argv InferenceX ran (benchmark_command.txt): no --warmup-requests-per-lane = standard (the "
               "agentx preset's warmup), 1 = fast (InferenceX's fast mode, AIPERF_EXPERIMENTAL_FAST=1), N = per-lane-N; "
               "without it, the run.json point entry's warmup label (manage_server.py: infx-fast = fast, per-lane-N = "
               "per-lane-N, per-lane-1 = fast); without a label, warmup records per lane < "
               f"{FAST_PER_LANE_MAX:g} = fast, else standard")
LEGACY_CALIBRATION_WARMUP = "standard"


def warmup_kind(agg_path: Path, agg: dict) -> dict:
    """WARMUP_RULE: the warmup kind of a point, the source it was read from, the per-lane count its argv declared
    and the warmup records the aggregate counted (request_accounting.records_warmup_dropped) per lane."""
    warm = (agg.get("request_accounting") or {}).get("records_warmup_dropped")
    conc = agg.get("conc")
    per_lane = warm / conc if isinstance(warm, int) and isinstance(conc, int) and conc > 0 else None
    out = {"records": warm, "per_lane": per_lane, "declared_per_lane": None}
    for layout in BENCHMARK_COMMAND_LAYOUTS:
        command = agg_path.parent.joinpath(*layout, "benchmark_command.txt")
        if not command.is_file():
            continue
        words = shlex.split(command.read_text())
        for i, word in enumerate(words):
            if word == WARMUP_OPTION and i + 1 < len(words):
                out["declared_per_lane"] = words[i + 1]
            elif word.startswith(WARMUP_OPTION + "="):
                out["declared_per_lane"] = word.partition("=")[2]
        declared = out["declared_per_lane"]
        kind = "standard" if declared is None else "fast" if declared == "1" else f"per-lane-{declared}"
        return {**out, "kind": kind, "source": str(Path(*layout, "benchmark_command.txt"))}
    labelled = run_json_warmup_label(agg_path)
    if labelled is not None:
        label, source = labelled
        if label == RUN_FAST_WARMUP_LABEL:
            declared = "1"
        else:
            declared = RUN_PER_LANE_LABEL.fullmatch(label).group(1)
        kind = "fast" if declared == "1" else f"per-lane-{declared}"
        return {**out, "declared_per_lane": declared, "kind": kind, "source": source}
    if per_lane is None:
        return {**out, "kind": "unknown", "source": None}
    return {**out, "kind": "fast" if per_lane < FAST_PER_LANE_MAX else "standard", "source": "warmup records"}


def run_json_entry(agg_path: Path) -> tuple[int, dict] | None:
    """The entry of "points" manage_server.py wrote in run.json for the aggregate's measure (its stem: the client's
    RESULT_FILENAME), from the nearest run.json at or up to RUN_JSON_LEVELS directories above the aggregate that has
    one, with how many directories up that run.json is; None when there is none."""
    for up, directory in enumerate([agg_path.parent, *agg_path.parent.parents][:RUN_JSON_LEVELS]):
        try:
            doc = json.loads((directory / "run.json").read_text())
        except (OSError, ValueError):
            continue
        points = doc.get("points") if isinstance(doc, dict) else None
        entry = next((p for p in points or [] if isinstance(p, dict) and p.get("measure") == agg_path.stem), None)
        if entry is not None:
            return up, entry
    return None


def run_json_warmup_label(agg_path: Path) -> tuple[str, str] | None:
    """The warmup label in the aggregate's run.json entry (run_json_entry()), with the run.json it was read from
    relative to the aggregate's directory; None when there is no entry or its label is no warmup label (the
    scenario's warmup, or unlabelled)."""
    found = run_json_entry(agg_path)
    if found is None:
        return None
    up, entry = found
    label = str(entry.get("warmup") or "")
    if label == RUN_FAST_WARMUP_LABEL or RUN_PER_LANE_LABEL.fullmatch(label):
        return label, str(Path(*([".."] * up), "run.json"))
    return None


def one_warmup_kind(points: list[dict], mode: str) -> str:
    """The one warmup kind of ``points``; refused (SystemExit) when they mix kinds."""
    kinds = sorted({p["warmup_kind"]["kind"] for p in points})
    if len(kinds) > 1:
        listed = ", ".join(f"{p['name']} {p['warmup_kind']['kind']}" for p in points)
        raise SystemExit(f"{mode}: the points mix warmup kinds {kinds} ({listed}); a ratio or error over one kind "
                         "does not hold for another (WARMUP_RULE): give points of one kind")
    return kinds[0]


def export_beside(agg: Path) -> Path | None:
    """The aggregate's profile_export.jsonl: aiperf/ beside it (a kept point) or result/aiperf_artifacts/ (a
    manage_server.py run directory), in that order."""
    for layout in EXPORT_LAYOUTS:
        candidate = agg.parent.joinpath(*layout, "profile_export.jsonl")
        if candidate.is_file():
            return candidate
    return None


GENERIC_DIRS = {"run", "result", "aiperf", "points", "kept", "runs", "jobs"}


def point_name(agg: Path) -> str:
    """The point's name: the nearest directory above the aggregate that is not named after it (agentic-cN) or a
    generic run-layout directory (GENERIC_DIRS), so a manage_server.py run directory <job>/run/agentic-cN/ is
    named <job>, not "run"."""
    for d in agg.parents:
        if d.name and d.name != agg.stem and d.name not in GENERIC_DIRS:
            return d.name
    return agg.stem


def unique_names(points: list[dict]) -> None:
    """validate keys predictions by point name: two points of one name are refused, not silently merged."""
    seen: dict[str, str] = {}
    for p in points:
        if p["name"] in seen:
            raise SystemExit(f"two points are named {p['name']!r} ({seen[p['name']]}, {p['aggregate']}): "
                             "give each point its own directory name")
        seen[p["name"]] = p["aggregate"]


AGGREGATE_NAME = re.compile(r"agentic-c[0-9]+\.json")
FULL_PROFILE_S = 3000.0  # the shortest duration_seconds read as a full point (a 3600 s profile), not a probe


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy_rank(row: dict) -> tuple:
    """Which of an export's copies find_points() names: a kept point (aiperf/) before a run directory, then the
    shorter path."""
    return (Path(row["export"]).parent.name != EXPORT_LAYOUTS[0][-1], len(row["aggregate"]), row["aggregate"])


def find_points(roots: list[str], min_profile_s: float = FULL_PROFILE_S) -> list[dict]:
    """points mode: every InferenceX AgentX aggregate (AGGREGATE_NAME) under ``roots`` (symbolic links to
    directories not followed, .git skipped) whose export_beside() exists and whose profile, the aggregate's
    request_metrics.throughput.duration_seconds, is at least ``min_profile_s``; one row per distinct export
    (SHA-256): a kept copy (aiperf/) over a run directory's, then the shorter path, the others listed as
    ``copies``. A file of that name that is not an aggregate is skipped. Sorted by concurrency, framework, name."""
    found: dict[str, dict] = {}
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            for fname in sorted(f for f in filenames if AGGREGATE_NAME.fullmatch(f)):
                agg = Path(dirpath) / fname
                export = export_beside(agg)
                if export is None:
                    continue
                try:
                    a = json.loads(agg.read_text())
                    tput = a["request_metrics"]["throughput"]
                    row = {"aggregate": str(agg), "export": str(export), "name": point_name(agg), "conc": a["conc"],
                           "gpus": a["num_gpus"], "framework": a.get("framework"),
                           **{k: a.get(k) for k in ("tp", "ep", "dp_attention", "kv_offloading")},
                           "duration_s": float(tput["duration_seconds"]),
                           "total": tput["per_gpu"]["total_tput_tps"], "output": tput["per_gpu"]["output_tput_tps"]}
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    continue
                if row["duration_s"] < min_profile_s:
                    continue
                sha = sha256_file(export)
                prev = found.get(sha)
                if prev is None:
                    found[sha] = {**row, "export_sha256": sha, "copies": []}
                elif copy_rank(row) < copy_rank(prev):
                    found[sha] = {**row, "export_sha256": sha, "copies": sorted([*prev["copies"], prev["aggregate"]])}
                else:
                    prev["copies"] = sorted([*prev["copies"], row["aggregate"]])
    return sorted(found.values(), key=lambda r: (r["conc"], r["framework"] or "", r["name"], r["aggregate"]))


def t0_of(records: list[dict]) -> int:
    return min(int(r["metadata"]["credit_issued_ns"]) for r in records
               if (r.get("metadata") or {}).get("credit_issued_ns") is not None)


def cut_records(records: list[dict], seconds: float | None) -> list[dict]:
    """CUT_RULE: the records that ended by t0 + seconds (all records when seconds is None)."""
    if seconds is None:
        return records
    limit = t0_of(records) + seconds * 1e9
    return [r for r in records if (r.get("metadata") or {}).get("request_end_ns") is not None
            and int(r["metadata"]["request_end_ns"]) <= limit]


def metrics(ix, records: list[dict], gpus: int) -> dict:
    """InferenceX's total and output tok/s/GPU, P90 and median interactivity, requests and duration."""
    flat, _ = ix.latency(records)
    tput, _ = ix.throughput(records)
    shaped = {"benchmark_type": "agentic_traces", "metrics": flat}
    return {"total": tput["total_tput_tps"] / gpus, "output": tput["output_tput_tps"] / gpus,
            "p90": ix.interactivity(shaped, "p90"), "median": ix.interactivity(shaped, "p50"),
            "requests": len(records), "duration_s": tput["duration_seconds"]}


def steady(records: list[dict], gpus: int, seconds: float, ramp_s: float, horizon_s: float = 3600.0) -> dict:
    """--estimator steady: the cut's records extended to the full profile without a calibration. Records that
    completed in [t0 + ramp_s, t0 + seconds] (the steady state after the ramp) stand for the hour after the ramp,
    each weighted (horizon_s - ramp_s) / (seconds - ramp_s); the ramp's records weigh 1. Throughput is the weighted
    tokens over horizon_s + (the cut's duration - seconds); P90 interactivity is 1 / the weighted 90th percentile
    of the per-request ITL InferenceX's interactivity reads (full-response where records have it; midpoint
    weighted percentile)."""
    kept = cut_records(records, seconds)
    t0 = t0_of(records)
    value = _value
    weight = (horizon_s - ramp_s) / (seconds - ramp_s)
    start = min(int(r["metadata"]["request_start_ns"]) for r in kept)
    end = max(int(r["metadata"]["request_end_ns"]) for r in kept)
    duration = horizon_s + ((end - start) / 1e9 - seconds)
    itl_key = ("full_response_inter_token_latency"
               if any(value(r, "full_response_inter_token_latency") is not None for r in kept) else "inter_token_latency")
    tokens = out_tokens = 0.0
    itls = []
    for r in kept:
        w = weight if int(r["metadata"]["request_end_ns"]) >= t0 + ramp_s * 1e9 else 1.0
        isl, osl = value(r, "input_sequence_length") or 0, value(r, "output_sequence_length") or 0
        tokens += w * (isl + osl)
        out_tokens += w * osl
        itl = value(r, itl_key)
        if itl is not None and itl > 0:
            itls.append((itl, w))
    itls.sort()
    total_w = sum(w for _, w in itls)
    acc, positions = 0.0, []
    for _, w in itls:
        positions.append((acc + w / 2) / total_w)
        acc += w
    p90 = itls[-1][0]
    for (v0, _), (v1, _), q0, q1 in zip(itls, itls[1:], positions, positions[1:]):
        if q0 <= 0.9 <= q1:
            p90 = v0 + (v1 - v0) * (0.9 - q0) / (q1 - q0)
            break
    else:
        if positions and 0.9 < positions[0]:
            p90 = itls[0][0]
    return {"total": tokens / duration / gpus, "output": out_tokens / duration / gpus, "p90": 1000.0 / p90}


def cut_window(t0_ns: int, seconds: float) -> dict:
    """A cut's window in UTC: t0 (CUT_RULE's, the earliest credit_issued_ns of the profiling records InferenceX
    loads, t0_of) and t0 + seconds, as ISO 8601 strings, for checking server-log stalls and GPU samples over
    exactly the window a cut measures (batch_log.py line-gaps --window, gpu_activity.py --window)."""
    utc = lambda ns: dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # noqa: E731
    return {"t0_utc": utc(t0_ns), "cut_end_utc": utc(t0_ns + round(seconds * 1e9))}


def warmup_span(export: str) -> dict:
    """The AgentX warmup phase of an export (records whose benchmark_phase is set and not profiling): its
    records and its span, first request start to last request end, in seconds (part of a probe's cost)."""
    starts, ends = [], []
    with open(export) as fh:
        for line in fh:
            if not line.strip():
                continue
            md = json.loads(line).get("metadata") or {}
            if md.get("benchmark_phase") not in (None, "profiling"):
                if md.get("request_start_ns") is not None:
                    starts.append(int(md["request_start_ns"]))
                if md.get("request_end_ns") is not None:
                    ends.append(int(md["request_end_ns"]))
    return {"records": len(starts), "span_s": (max(ends) - min(starts)) / 1e9 if starts and ends else None}


def load_point(ix, point: dict, cuts: list[float], ramp_s: float | None = None) -> dict:
    agg = json.loads(Path(point["aggregate"]).read_text())
    records, _ = ix.load(Path(point["export"]))
    gpus, conc = agg["num_gpus"], agg["conc"]
    per_gpu = agg["request_metrics"]["throughput"]["per_gpu"]
    full = metrics(ix, records, gpus)
    stored = {"total": per_gpu["total_tput_tps"], "output": per_gpu["output_tput_tps"],
              "p90": ix.interactivity({"benchmark_type": "agentic_traces", "metrics": {
                  f"{s}_{m}": v for m, st in agg["request_metrics"]["latency"].items() for s, v in st.items()}}, "p90")}
    return {**point, "conc": conc, "gpus": gpus, "framework": agg.get("framework"), "full": full,
            "t0_ns": t0_of(records),
            "aggregate_values": stored, "warmup_kind": warmup_kind(Path(point["aggregate"]), agg),
            "cuts": {f"{c:g}": metrics(ix, cut_records(records, c), gpus) for c in cuts},
            "steady": {f"{c:g}": steady(records, gpus, c, ramp_s) for c in cuts} if ramp_s is not None else {}}


def verify(ix, point: dict) -> dict:
    agg = json.loads(Path(point["aggregate"]).read_text())
    records, accounting = ix.load(Path(point["export"]))
    flat, _ = ix.request(records, {})
    gpus = agg["num_gpus"]
    mine = ix.round_floats({**{k: flat.get(k) for k in VERIFY_FIELDS},
                            **{f"per_gpu_{k}": flat[k] / gpus for k in ("total_tput_tps", "output_tput_tps")}})
    rm = agg["request_metrics"]
    lat = rm["latency"]
    theirs = {"total_tput_tps": rm["throughput"]["total"]["tokens_per_second"],
              "output_tput_tps": rm["throughput"]["output"]["tokens_per_second"],
              "input_tput_tps": rm["throughput"]["input"]["tokens_per_second"],
              "duration_seconds": rm["throughput"]["duration_seconds"],
              "p90_itl": lat["itl"].get("p90"), "p50_itl": lat["itl"].get("p50"),
              "p90_full_response_itl": (lat.get("full_response_itl") or {}).get("p90"),
              "p90_ttft": lat["ttft"].get("p90"), "p50_e2el": lat["e2el"].get("p50"),
              "per_gpu_total_tput_tps": rm["throughput"]["per_gpu"]["total_tput_tps"],
              "per_gpu_output_tput_tps": rm["throughput"]["per_gpu"]["output_tput_tps"]}
    differ = sorted(k for k in theirs if mine.get(k) != theirs[k])
    if accounting != agg.get("request_accounting"):
        differ.append("request_accounting")
    return {**point, "conc": agg["conc"], "gpus": gpus, "requests": len(records), "recomputed": mine,
            "aggregate": theirs, "differ": differ, "equal": not differ}


def bias(records: list[dict], gpus: int, seconds: float, ramp_s: float) -> dict:
    """bias mode: where a full point's cut at ``seconds`` loses against the full value. Completed tokens per second
    per GPU (total and output, by completion time, from t0) over the ramp [0, ramp_s), the steady window
    [ramp_s, seconds] and the rest of the profile (seconds, last end]; the requests in flight at t0 + seconds
    (started before, ended after: the cut drops them, the full point counts them) with their tokens as a share of
    the cut's; the cut's and the full set's mean input and output length; and the P90 interactivity (1 / the
    90th percentile of the ITL InferenceX reads, InferenceX's interpolation) of the requests started in each window."""
    t0 = t0_of(records)
    rel = lambda r, k: (int(r["metadata"][k]) - t0) / 1e9  # noqa: E731

    def value(r, key):
        v = (r.get("metrics") or {}).get(key)
        v = v.get("value") if isinstance(v, dict) else v
        return float(v) if isinstance(v, (int, float)) else 0.0

    itl_key = ("full_response_inter_token_latency"
               if any((r.get("metrics") or {}).get("full_response_inter_token_latency") for r in records)
               else "inter_token_latency")
    last = max(rel(r, "request_end_ns") for r in records)
    windows = {"ramp": (0.0, ramp_s), "steady": (ramp_s, seconds), "rest": (seconds, last + 1e-9)}
    rates, intvty = {}, {}
    for name, (lo, hi) in windows.items():
        done = [r for r in records if lo <= rel(r, "request_end_ns") < hi]
        span = hi - lo
        rates[name] = {"requests": len(done),
                       "total": sum(value(r, "input_sequence_length") + value(r, "output_sequence_length")
                                    for r in done) / span / gpus,
                       "output": sum(value(r, "output_sequence_length") for r in done) / span / gpus}
        itls = sorted(value(r, itl_key) for r in records if lo <= rel(r, "request_start_ns") < hi
                      and value(r, itl_key) > 0)
        if itls:
            k = (len(itls) - 1) * 0.9
            f = int(k)
            q = itls[f] + (k - f) * (itls[min(f + 1, len(itls) - 1)] - itls[f])
            intvty[name] = 1000.0 / q
    kept = cut_records(records, seconds)
    inflight = [r for r in records if rel(r, "request_start_ns") <= seconds < rel(r, "request_end_ns")]
    tok = lambda rs: sum(value(r, "input_sequence_length") + value(r, "output_sequence_length") for r in rs)  # noqa: E731
    mean = lambda rs, k: statistics.mean(value(r, k) for r in rs)  # noqa: E731
    return {"seconds": seconds, "ramp_s": ramp_s, "rates": rates, "p90_intvty_by_start": intvty,
            "inflight_at_cut": {"requests": len(inflight), "tokens_share_of_cut": tok(inflight) / tok(kept),
                                "output_share_of_cut": sum(value(r, "output_sequence_length") for r in inflight)
                                / sum(value(r, "output_sequence_length") for r in kept)},
            "mean_isl": {"cut": mean(kept, "input_sequence_length"), "full": mean(records, "input_sequence_length")},
            "mean_osl": {"cut": mean(kept, "output_sequence_length"), "full": mean(records, "output_sequence_length")}}


def ratio_table(points: list[dict], key: str, source: str = "cuts") -> dict:
    """Per concurrency: the median cut / full ratio per metric over ``points`` and the points' own ratios
    (``source`` "steady": of the steady estimate)."""
    out: dict[str, dict] = {}
    for p in points:
        out.setdefault(str(p["conc"]), {"points": []})["points"].append(
            {"name": p["name"], "config": p["config"], "framework": p["framework"],
             "ratio": {m: p[source][key][m] / p["full"][m] for m in METRICS},
             "cut_output": p["cuts"][key]["output"], "gpus": p["gpus"],
             "cut_output_server": p["cuts"][key]["output"] * p["gpus"]})
    for row in out.values():
        row["ratio"] = {m: statistics.median(q["ratio"][m] for q in row["points"]) for m in METRICS}
        row["cut_output_median"] = statistics.median(q["cut_output"] for q in row["points"])
        row["cut_output_server_median"] = statistics.median(q["cut_output_server"] for q in row["points"])
        row["gpus"] = sorted({q["gpus"] for q in row["points"]})
    return out


def predict_one(cut: dict, row: dict, gpus: int | None = None) -> dict:
    """The prediction and its speed check. Speed is per server (cut output tok/s/GPU x GPUs): at one concurrency
    that is each lane's progress through the replay, which the ratio depends on, whatever the GPU count; a
    calibration written before the per-server median existed (no cut_output_server_median) or a call without
    ``gpus`` compares per GPU, as before."""
    pred = {m: cut[m] / row["ratio"][m] for m in METRICS}
    if gpus is not None and "cut_output_server_median" in row:
        speed, unit = cut["output"] * gpus / row["cut_output_server_median"], "tok/s per server"
    else:
        speed, unit = cut["output"] / row["cut_output_median"], "tok/s/GPU"
    warnings = []
    if abs(speed - 1) > SPEED_TOLERANCE:
        warnings.append(f"the probe's cut output {unit} is {speed:.2f}x the calibration points' median at this "
                        "concurrency: the ratio is extrapolated (a server this much faster or slower gets elsewhere "
                        "in the replay in T seconds)")
    if gpus is not None and row.get("gpus") and gpus not in row["gpus"]:
        warnings.append(f"the probe ran on {gpus} GPUs, the calibration points on {row['gpus']}: no full point of "
                        "this GPU count calibrates it")
    return {"prediction": pred, "speed": speed, "warning": "; ".join(warnings) or None}


def errors(points: list[dict], preds: dict[str, dict], bands: list[tuple[int, int]] | None = None) -> dict:
    rows = []
    for p in points:
        pred = preds.get(p["name"])
        if pred is None:
            rows.append({"name": p["name"], "config": p["config"], "conc": p["conc"], "prediction": None})
            continue
        e = {m: pred[m] / p["full"][m] - 1 for m in METRICS}
        rows.append({"name": p["name"], "config": p["config"], "conc": p["conc"], "gpus": p["gpus"],
                     "full": {m: p["full"][m] for m in METRICS}, "prediction": pred, "error": e})
    def summarize(rs):
        out = {}
        for m in METRICS:
            v = [r["error"][m] for r in rs if r["prediction"] is not None]
            out[m] = {"n": len(v), "mean_abs": statistics.mean(abs(x) for x in v) if v else None,
                      "bias": statistics.mean(v) if v else None, "worst": max(v, key=abs) if v else None}
        return out
    by_conc = {str(c): summarize([r for r in rows if r["conc"] == c]) for c in sorted({r["conc"] for r in rows})}
    by_band = {f"{lo}-{hi}": summarize([r for r in rows if lo <= r["conc"] <= hi]) for lo, hi in bands or []}
    return {"rows": rows, "summary": summarize(rows), "summary_by_concurrency": by_conc,
            "summary_by_band": by_band}


def ranking(points: list[dict], key: str, resolve: float, source: str = "cuts") -> dict:
    """Pairs of points of different configurations at one concurrency ordered the same by the cut as by the full
    values, per metric: over all pairs and over those whose full values differ by more than ``resolve``."""
    out = {"all": [0, 0], "resolved": [0, 0], "misordered": []}
    for a, b in itertools.combinations(points, 2):
        if a["conc"] != b["conc"] or a["config"] == b["config"]:
            continue
        for m in METRICS:
            d = a["full"][m] / b["full"][m] - 1
            same = (d > 0) == (a[source][key][m] > b[source][key][m]) and d != 0
            out["all"][0] += same
            out["all"][1] += 1
            if abs(d) > resolve:
                out["resolved"][0] += same
                out["resolved"][1] += 1
                if not same:
                    out["misordered"].append({"conc": a["conc"], "metric": m, "a": a["name"], "b": b["name"],
                                              "full_a_over_b": 1 + d,
                                              "cut_a_over_b": a[source][key][m] / b[source][key][m]})
    return out


def repeatability(points: list[dict], key: str, source: str = "cuts") -> list[dict]:
    """Per configuration and concurrency with two or more points (repetitions): the spread (max / min - 1) of the
    estimator's own values (the cut, or the steady estimate) and of the full values, per metric. A common ratio does
    not change the spread, so the cut's spread is the calibrated probe's own repetition noise: two configurations
    whose full values differ by less than about it are not ordered reliably by one probe each."""
    groups: dict[tuple, list[dict]] = {}
    for p in points:
        groups.setdefault((p["conc"], p["config"]), []).append(p)
    out = []
    for (conc, config), ps in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
        if len(ps) < 2:
            continue
        spread = lambda vs: max(vs) / min(vs) - 1  # noqa: E731
        out.append({"conc": conc, "config": config, "n": len(ps), "names": [p["name"] for p in ps],
                    "probe": {m: spread([p[source][key][m] for p in ps]) for m in METRICS},
                    "full": {m: spread([p["full"][m] for p in ps]) for m in METRICS}})
    return out


ESTIMATORS = ("calibrated-cut", "cut", "steady", "calibrated-steady")


def validate(points: list[dict], key: str, resolve: float, bands: list[tuple[int, int]] | None = None,
             estimator: str = "calibrated-cut") -> dict:
    """``estimator``: calibrated-cut (the probe: cut / the other configurations' ratio at the point's concurrency),
    cut (the cut itself), steady (steady(), no calibration) or calibrated-steady (steady / their ratio)."""
    source = "steady" if estimator.endswith("steady") else "cuts"
    unique_names(points)
    kind = one_warmup_kind(points, "validate")
    preds = {}
    for p in points:
        if not estimator.startswith("calibrated"):
            preds[p["name"]] = {m: p[source][key][m] for m in METRICS}
            continue
        others = [q for q in points if q["conc"] == p["conc"] and q["config"] != p["config"]]
        if others:
            row = ratio_table(others, key, source)[str(p["conc"])]
            pred = {m: p[source][key][m] / row["ratio"][m] for m in METRICS}
            preds[p["name"]] = pred
    return {"cut_s": float(key), "rule": CUT_RULE, "estimator": estimator, "warmup_kind": kind,
            **errors(points, preds, bands),
            "ranking": ranking(points, key, resolve, source), "ranking_by_band": {
                f"{lo}-{hi}": ranking([p for p in points if lo <= p["conc"] <= hi], key, resolve, source)
                for lo, hi in bands or []},
            "resolve": resolve, "repeatability": repeatability(points, key, source)}


def pair(full: dict, probe: dict, key: str, tolerance: dict[str, float]) -> dict:
    """pair mode: the probe's cut at ``key`` seconds beside the full point's own cut there, per metric probe / full
    - 1, and each tolerance's verdict (|difference| <= the fraction). Each side carries its cut window in UTC
    (``cut_window``: t0_utc, cut_end_utc), the window its stalls and evictions are judged over."""
    for field in ("conc", "gpus"):
        if full[field] != probe[field]:
            raise SystemExit(f"pair: the full point's {field} {full[field]} is not the probe's {probe[field]}")
    diff = {m: probe["cuts"][key][m] / full["cuts"][key][m] - 1 for m in METRICS}
    checks = {m: {"tolerance": t, "difference": diff[m], "within": abs(diff[m]) <= t} for m, t in tolerance.items()}
    side = lambda p: {"name": p["name"], "aggregate": p["aggregate"], "warmup_kind": p["warmup_kind"],  # noqa: E731
                      "warmup": warmup_span(p["export"]), "cut": p["cuts"][key], "full": p["full"],
                      "cut_window": cut_window(p["t0_ns"], float(key))}
    return {"cut_s": float(key), "rule": CUT_RULE, "warmup_rule": WARMUP_RULE, "conc": full["conc"],
            "gpus": full["gpus"], "full_point": side(full), "probe": side(probe), "difference": diff,
            "checks": checks, "within": all(c["within"] for c in checks.values())}


# ---- settle, window and windows: when a full point's metrics settle and how short a window reproduces its hour ----

STATE_FIELDS = ("median", "ttft_p50", "ttft_p90", "itl_p50", "itl_p90", "isl", "osl", "cached", "in_flight")
STATE_LABELS = {"median": "median interactivity", "ttft_p50": "median TTFT s", "ttft_p90": "P90 TTFT s",
                "itl_p50": "median ITL ms", "itl_p90": "P90 ITL ms", "isl": "mean ISL", "osl": "mean OSL",
                "cached": "cached share", "in_flight": "requests in flight"}
SIDE_METRICS = ("ttft_p90", "itl_p50")  # compared beside the three METRICS, never calibrated
DEFAULT_BIN_S = 300.0
DEFAULT_BAND = 0.03
DEFAULT_HORIZON_S = 3600.0
DEFAULT_WINDOW_T = (300.0, 600.0, 900.0, 1200.0, 1800.0, 2400.0)
WINDOW_RULES = ("issued", "completed")
WINDOW_RULE = {
    "issued": ("InferenceX's metrics (as CUT_RULE) over the records issued (credit_issued_ns) at or after t0 + s that "
               "ended (request_end_ns) by t0 + s + T: what a profile that began s seconds later and lasted T seconds "
               "would count; s = 0 is the cut at T. s < 0 reaches into the warmup phase's records (a profile begun "
               "inside the warmup)"),
    "completed": ("the records (both phases) that ended in (t0 + s, t0 + s + T]: throughput is their tokens / T per "
                  "GPU (the rate the server completed work in the window, requests started before it included), "
                  "latency, interactivity and lengths InferenceX's over those records"),
}
SETTLE_RULE = ("per metric the hour value is InferenceX's over the whole profile (the aggregate's); cut: the smallest "
               "T on the bin grid from which every cut t0 + T' (CUT_RULE, T <= T' <= horizon) is within the band; "
               "bins: the start of the first profile bin from which every bin that ends by the horizon is within the "
               "band (throughput by completion: tokens of the records, both phases, ended in the bin / bin; the "
               "other metrics over the records issued in the bin), None when the last such bin is outside; bin CV: "
               "the spread (population standard deviation / mean) of those bins after the first (the ramp at t0)")


def _value(r: dict, key: str) -> float | None:
    v = (r.get("metrics") or {}).get(key)
    v = v.get("value") if isinstance(v, dict) else v
    return float(v) if isinstance(v, (int, float)) else None


def _ns(r: dict, key: str) -> int | None:
    v = (r.get("metadata") or {}).get(key)
    return int(v) if v is not None else None


def warmup_records(export: str) -> list[dict]:
    """The warmup phase's records InferenceX's loader drops for being warmup (benchmark_phase set and not
    profiling), without an error, in file order: the warmup's own measurements (AgentX warmup requests ask for
    one output token: prefill only)."""
    out = []
    with open(export) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("metadata") or {}).get("benchmark_phase") not in (None, "profiling") and not r.get("error"):
                out.append(r)
    return out


def describe(ix, records: list[dict], gpus: int, rate_s: float | None = None,
             span: tuple[int, int] | None = None, everything: list[dict] | None = None) -> dict | None:
    """metrics() (InferenceX's) and beside it TTFT and ITL (InferenceX's p50/p90, ITL in ms), mean input and
    output length, the prefix-cached share of the input tokens (usage_prompt_cache_read_tokens / input tokens,
    None when no record has it) and, given ``span`` (ns) and ``everything`` (the records of both phases), the
    time-averaged requests in flight over the span. ``rate_s``: throughput is the records' tokens / rate_s instead
    of InferenceX's duration (the completed rule). None for no records."""
    if not records:
        return None
    out = metrics(ix, records, gpus) if any(_value(r, "output_sequence_length") for r in records) else {
        "total": None, "output": None, "p90": None, "median": None, "requests": len(records), "duration_s": None}
    flat, _ = ix.latency(records)
    isl = [_value(r, "input_sequence_length") or 0.0 for r in records]
    osl = [_value(r, "output_sequence_length") or 0.0 for r in records]
    cached = [_value(r, "usage_prompt_cache_read_tokens") for r in records]
    if rate_s is not None:
        out["total"] = (sum(isl) + sum(osl)) / rate_s / gpus
        out["output"] = sum(osl) / rate_s / gpus
        out["duration_s"] = rate_s
    elif out["total"] is None:
        tput, _ = ix.throughput(records)
        out["total"] = tput["total_tput_tps"] / gpus if tput else None
        out["output"] = tput["output_tput_tps"] / gpus if tput else None
        out["duration_s"] = tput.get("duration_seconds") if tput else None
    sec = lambda k: flat.get(k)  # noqa: E731
    ms = lambda k: None if flat.get(k) is None else 1000.0 * flat[k]  # noqa: E731
    out.update({"ttft_p50": sec("p50_ttft"), "ttft_p90": sec("p90_ttft"), "itl_p50": ms("p50_itl"),
                "itl_p90": ms("p90_itl"), "isl": statistics.mean(isl), "osl": statistics.mean(osl),
                "input": sum(isl) / (rate_s or out["duration_s"] or 1.0) / gpus,
                "cached": (sum(c for c in cached if c is not None) / sum(isl)
                           if any(c is not None for c in cached) and sum(isl) else None),
                "in_flight": in_flight(everything, *span) if span and everything else None})
    return out


def in_flight(records: list[dict], lo_ns: int, hi_ns: int) -> float:
    """Time-averaged number of requests in flight (request_start_ns to request_end_ns) over [lo_ns, hi_ns)."""
    busy = 0
    for r in records:
        s, e = _ns(r, "request_start_ns"), _ns(r, "request_end_ns")
        if s is None or e is None:
            continue
        busy += max(0, min(e, hi_ns) - max(s, lo_ns))
    return busy / (hi_ns - lo_ns)


def select_window(profile: list[dict], warm: list[dict], t0: int, start_s: float, seconds: float,
                  rule: str) -> list[dict]:
    """WINDOW_RULE[rule]'s records of the window [t0 + start_s, t0 + start_s + seconds]."""
    lo, hi = t0 + round(start_s * 1e9), t0 + round((start_s + seconds) * 1e9)
    pool = profile + warm if (rule == "completed" or start_s < 0) else profile
    if rule == "issued":
        return [r for r in pool if (_ns(r, "credit_issued_ns") or 0) >= lo and _ns(r, "request_end_ns") is not None
                and _ns(r, "request_end_ns") <= hi]
    return [r for r in pool if _ns(r, "request_end_ns") is not None and lo < _ns(r, "request_end_ns") <= hi]


def window_metrics(ix, profile: list[dict], warm: list[dict], gpus: int, t0: int, start_s: float, seconds: float,
                   rule: str) -> dict | None:
    recs = select_window(profile, warm, t0, start_s, seconds, rule)
    return describe(ix, recs, gpus, rate_s=seconds if rule == "completed" else None)


def run_cost(agg_path: Path, t0_ns: int, warm: list[dict], profile: list[dict]) -> dict:
    """What the full point cost, from the files keep_point.sh keeps beside the aggregate: the server load
    (run.json load_window, spawn to ready), the measured client (its run.json entry, start to finish), the
    lease (lease/times.txt, start to end; when board/leased-job.sh kept an earlier lease's records of a re-queued
    record directory in lease/lease-<UTC>/, the times.txt of those and the top one whose start..end holds t0, else
    the top one), and from the records the warmup (first warmup request start to t0), the profile (t0 to the last
    profiling request's end) and records per lane (warmup records / C)."""
    out: dict = {}
    parse = lambda s: dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()  # noqa: E731
    run = agg_path.parent / "run.json"
    if run.is_file():
        r = json.loads(run.read_text())
        lw = r.get("load_window") or {}
        if lw.get("started_at") and lw.get("stopped_at"):
            out["load_s"] = parse(lw["stopped_at"]) - parse(lw["started_at"])
        for c in r.get("clients") or []:
            if c.get("measure") and c.get("started_at") and c.get("finished_at"):
                out["client_s"] = parse(c["finished_at"]) - parse(c["started_at"])
    lease = agg_path.parent / "lease"
    spans = []
    for times in [lease / "times.txt", *sorted(lease.glob("lease-*/times.txt"))]:
        if not times.is_file():
            continue
        kv = dict(line.split(None, 1) for line in times.read_text().splitlines() if " " in line)
        try:
            spans.append((parse(kv["start_utc"].strip()), parse(kv["end_utc"].strip()), times.parent == lease))
        except (KeyError, ValueError):
            continue
    held = [s for s in spans if s[0] <= t0_ns / 1e9 <= s[1]] or [s for s in spans if s[2]]
    if held:
        out["lease_s"] = held[0][1] - held[0][0]
    if warm:
        out["warmup_s"] = (t0_ns - min(_ns(r, "request_start_ns") for r in warm)) / 1e9
        out["warmup_records"] = len(warm)
    out["profile_s"] = (max(_ns(r, "request_end_ns") for r in profile) - t0_ns) / 1e9
    return out


def load_full(ix, point: dict) -> dict:
    """A point's profiling records (InferenceX's loader), its warmup records, t0 and the aggregate's fields."""
    agg_path = Path(point["aggregate"])
    agg = json.loads(agg_path.read_text())
    records, _ = ix.load(Path(point["export"]))
    warm = warmup_records(point["export"])
    t0 = t0_of(records)
    return {**point, "conc": agg["conc"], "gpus": agg["num_gpus"], "framework": agg.get("framework"),
            "records": records, "warm": warm, "t0_ns": t0, "warmup_kind": warmup_kind(agg_path, agg),
            "hour": describe(ix, records, agg["num_gpus"]), "cost": run_cost(agg_path, t0, warm, records)}


COLD_BURST_S = 60.0


def cold_burst(warm: list[dict], t0_ns: int, burst_s: float = COLD_BURST_S) -> dict | None:
    """The warmup's opening burst: every lane issues its first warmup request at once, a prompt whose prefix no
    request has cached yet. Its records (issued within ``burst_s`` of the first warmup issue), their mean input
    length and cached share, and how long until the last of them ended (cold_s, from the first warmup request's
    start) beside the warmup's whole span (to t0): the share of the warmup the cold prefill takes."""
    if not warm:
        return None
    first = min(_ns(r, "credit_issued_ns") for r in warm)
    start = min(_ns(r, "request_start_ns") for r in warm)
    burst = [r for r in warm if _ns(r, "credit_issued_ns") <= first + burst_s * 1e9]
    isl = [_value(r, "input_sequence_length") or 0.0 for r in burst]
    cached = [_value(r, "usage_prompt_cache_read_tokens") for r in burst]
    cold_s = (max(_ns(r, "request_end_ns") for r in burst) - start) / 1e9
    rest = [r for r in warm if _ns(r, "credit_issued_ns") > first + burst_s * 1e9]
    rest_isl = [_value(r, "input_sequence_length") or 0.0 for r in rest]
    rest_cached = [_value(r, "usage_prompt_cache_read_tokens") for r in rest]
    share = lambda c, i: (sum(x for x in c if x is not None) / sum(i)  # noqa: E731
                          if any(x is not None for x in c) and sum(i) else None)
    return {"burst_s": burst_s, "records": len(burst), "isl": statistics.mean(isl), "cached": share(cached, isl),
            "cold_s": cold_s, "warmup_s": (t0_ns - start) / 1e9, "rest_records": len(rest),
            "rest_isl": statistics.mean(rest_isl) if rest_isl else None, "rest_cached": share(rest_cached, rest_isl)}


def _within(x: float | None, ref: float | None, band: float) -> bool | None:
    if x is None or ref is None or ref == 0:
        return None
    return abs(x / ref - 1) <= band


def settle(ix, p: dict, bin_s: float, band: float, horizon_s: float) -> dict:
    """settle mode (SETTLE_RULE): bins of ``bin_s`` seconds over the warmup (aligned to end at t0) and the profile,
    each with the rate the server completed tokens (completed rule, records of both phases ended in the bin) and
    InferenceX's metrics of the records issued in it (requests in flight time-averaged over the bin); the cuts at
    every bin edge; per metric the settle times and the hour value."""
    t0, gpus = p["t0_ns"], p["gpus"]
    everything = p["records"] + p["warm"]
    first = min((_ns(r, "credit_issued_ns") for r in everything if _ns(r, "credit_issued_ns") is not None))
    last = max(_ns(r, "request_end_ns") for r in p["records"])
    k_lo = math.ceil((t0 - first) / 1e9 / bin_s - 1e-9) if first < t0 else 0
    edges = [t0 + round(k * bin_s * 1e9) for k in range(-k_lo, int((last - t0) / 1e9 // bin_s) + 2)]
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        rel = (lo - t0) / 1e9
        done = [r for r in everything if _ns(r, "request_end_ns") is not None and lo < _ns(r, "request_end_ns") <= hi]
        issued = [r for r in everything if _ns(r, "credit_issued_ns") is not None and lo <= _ns(r, "credit_issued_ns") < hi]
        span = (lo, min(hi, last))
        rate = describe(ix, done, gpus, rate_s=(span[1] - lo) / 1e9) if done and span[1] > lo else None
        by_issue = describe(ix, issued, gpus, span=span, everything=everything) if issued else None
        bins.append({"start_s": rel, "end_s": (hi - t0) / 1e9, "phase": "warmup" if rel < 0 else "profile",
                     "full": hi <= t0 + round(horizon_s * 1e9) and rel >= 0 and hi <= last,
                     "in_flight": in_flight(everything, *span) if span[1] > lo else None,
                     "completed": rate, "issued": by_issue,
                     "window": cut_window(lo, (hi - lo) / 1e9)})
    hour = p["hour"]
    cuts = []
    k = 1
    while k * bin_s <= horizon_s + 1e-9:
        cuts.append({"cut_s": k * bin_s, **(describe(ix, cut_records(p["records"], k * bin_s), gpus) or {})})
        k += 1
    settle_s: dict = {}
    for m in (*METRICS, *STATE_FIELDS):
        if m == "in_flight":
            continue
        src = "completed" if m in ("total", "output") else "issued"
        cut_t = None
        for c in reversed(cuts):
            if _within(c.get(m), hour.get(m), band):
                cut_t = c["cut_s"]
            else:
                break
        prof = [b for b in bins if b["full"]]
        bin_t = None
        for b in reversed(prof):
            if b[src] is not None and _within(b[src].get(m), hour.get(m), band):
                bin_t = b["start_s"]
            else:
                break
        inside = [b for b in prof if b[src] is not None and _within(b[src].get(m), hour.get(m), band)]
        vals = [b[src][m] for b in prof[1:] if b[src] is not None and b[src].get(m) is not None]
        settle_s[m] = {"hour": hour.get(m), "cut_s": cut_t, "bin_s": bin_t, "bins_within": len(inside),
                       "bins": len(prof), "bin_cv": (statistics.pstdev(vals) / statistics.mean(vals)
                                                     if len(vals) > 1 and statistics.mean(vals) else None)}
    return {"name": p["name"], "conc": p["conc"], "gpus": gpus, "framework": p["framework"],
            "warmup_kind": p["warmup_kind"]["kind"], "bin_s": bin_s, "band": band, "horizon_s": horizon_s,
            "rule": SETTLE_RULE, "t0_utc": cut_window(t0, 0)["t0_utc"], "hour": hour, "cost": p["cost"],
            "warmup_per_lane": len(p["warm"]) / p["conc"], "cold_burst": cold_burst(p["warm"], t0),
            "bins": bins, "cuts": cuts, "settle": settle_s}


def markdown_settle(s: dict) -> str:
    h, c = s["hour"], s["cost"]
    f = lambda x, d=1: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    lines = [f"### {s['name']} C={s['conc']} GPUs={s['gpus']} {s['framework']} warmup {s['warmup_kind']} "
             f"({s['warmup_per_lane']:.1f} records per lane)", "",
             f"cost: load {f(c.get('load_s'), 0)} s, warmup {f(c.get('warmup_s'), 0)} s, profile "
             f"{f(c.get('profile_s'), 0)} s, client {f(c.get('client_s'), 0)} s, lease {f(c.get('lease_s'), 0)} s; "
             f"t0 {s['t0_utc']}", "",
             *([] if not s.get("cold_burst") else [
                 f"warmup cold burst (issued within {s['cold_burst']['burst_s']:g} s of the first): "
                 f"{s['cold_burst']['records']} requests, mean ISL {f(s['cold_burst']['isl'], 0)}, cached "
                 f"{f(s['cold_burst']['cached'], 3)}, all ended {f(s['cold_burst']['cold_s'], 0)} s after the warmup "
                 f"began ({f(100 * s['cold_burst']['cold_s'] / s['cold_burst']['warmup_s'], 0)}% of its "
                 f"{f(s['cold_burst']['warmup_s'], 0)} s); the other {s['cold_burst']['rest_records']} warmup "
                 f"requests mean ISL {f(s['cold_burst']['rest_isl'], 0)}, cached {f(s['cold_burst']['rest_cached'], 3)}",
                 ""]),
             f"hour: total {f(h['total'])} output {f(h['output'], 2)} P90 {f(h['p90'], 2)} median {f(h['median'], 2)} "
             f"TTFT p50/p90 {f(h['ttft_p50'], 2)}/{f(h['ttft_p90'], 2)} s ITL p50/p90 {f(h['itl_p50'], 2)}/"
             f"{f(h['itl_p90'], 2)} ms ISL {f(h['isl'], 0)} OSL {f(h['osl'], 0)} cached {f(h['cached'], 3)}", "",
             f"bins of {s['bin_s']:g} s from t0 (completed: rate by completion, both phases; issued: InferenceX's "
             "metrics of the requests issued in the bin; deviation from the hour in parentheses)", "",
             "| start s | phase | in flight | done total (dev) | done output (dev) | input tok/s/GPU | issued n | "
             "P90 (dev) | median | TTFT p50/p90 s | ITL p50/p90 ms | ISL | OSL | cached |",
             "|" + "---|" * 14]
    dev = lambda x, ref: "" if x is None or not ref else f" ({100 * (x / ref - 1):+.1f}%)"  # noqa: E731
    for b in s["bins"]:
        d, i = b["completed"] or {}, b["issued"] or {}
        lines.append(f"| {b['start_s']:+.0f} | {b['phase']}{'' if b['full'] or b['phase'] == 'warmup' else ' (tail)'} | "
                     f"{f(b['in_flight'])} | {f(d.get('total'))}{dev(d.get('total'), h['total'])} | "
                     f"{f(d.get('output'), 2)}{dev(d.get('output'), h['output'])} | {f(d.get('input'))} | "
                     f"{i.get('requests', 0)} | {f(i.get('p90'), 2)}{dev(i.get('p90'), h['p90'])} | "
                     f"{f(i.get('median'), 2)} | {f(i.get('ttft_p50'), 2)}/{f(i.get('ttft_p90'), 2)} | "
                     f"{f(i.get('itl_p50'), 2)}/{f(i.get('itl_p90'), 2)} | {f(i.get('isl'), 0)} | {f(i.get('osl'), 0)} | "
                     f"{f(i.get('cached'), 3)} |")
    lines += ["", f"settle within ±{100 * s['band']:g}% of the hour (SETTLE_RULE; cut T, bin start, bins within / "
              "bins, bin CV after the first bin)", "", "| metric | hour | cut settles at T s | bins settle from s | bins within | "
              "bin CV |",
              "|---|---|---|---|---|---|"]
    for m, v in s["settle"].items():
        lines.append(f"| {LABELS.get(m, STATE_LABELS.get(m, m))} | {f(v['hour'], 3)} | {f(v['cut_s'], 0)} | "
                     f"{f(v['bin_s'], 0)} | {v['bins_within']}/{v['bins']} | "
                     f"{'-' if v['bin_cv'] is None else format(100 * v['bin_cv'], '.1f') + '%'} |")
    return "\n".join(lines) + "\n"


def markdown_settle_summary(results: list[dict]) -> str:
    """One row per point: its cost, the warmup's records per lane, the first profile bin's deviation from the hour
    (the ramp at t0), the bins' spread (CV) and the cut settle time per metric of METRICS, and the server's
    completed-token rate over the warmup's last bin beside the hour's (rates by completion)."""
    f = lambda x, d=0: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    dv = lambda x, ref: "-" if x is None or not ref else f"{100 * (x / ref - 1):+.0f}%"  # noqa: E731
    lines = ["| point | C | GPUs | load s | warmup s | per lane | profile s | lease s | first bin total / output / P90 | "
             "bin CV (after the first) total / output / P90 | cut settles (±band) total / output / P90 s | last warmup bin in flight, "
             "input tok/s/GPU / hour's | cold burst: requests, ISL, cached, ended at s (share of the warmup) |",
             "|" + "---|" * 13]
    for s in results:
        c, h = s["cost"], s["hour"]
        prof = [b for b in s["bins"] if b["phase"] == "profile"]
        first = prof[0] if prof else None
        fd, fi = (first or {}).get("completed") or {}, (first or {}).get("issued") or {}
        warm = [b for b in s["bins"] if b["phase"] == "warmup"]
        lw = warm[-1] if warm else None
        st = s["settle"]
        cv = lambda m: "-" if st[m]["bin_cv"] is None else f"{100 * st[m]['bin_cv']:.0f}%"  # noqa: E731
        lines.append(
            f"| {s['name']} | {s['conc']} | {s['gpus']} | {f(c.get('load_s'))} | {f(c.get('warmup_s'))} | "
            f"{s['warmup_per_lane']:.1f} | {f(c.get('profile_s'))} | {f(c.get('lease_s'))} | "
            f"{dv(fd.get('total'), h['total'])} / {dv(fd.get('output'), h['output'])} / {dv(fi.get('p90'), h['p90'])} | "
            f"{cv('total')} / {cv('output')} / {cv('p90')} | "
            + " / ".join(f(st[m]["cut_s"]) for m in METRICS) + " | "
            + ("-" if lw is None else f"{f(lw['in_flight'], 1)}, {f((lw['completed'] or {}).get('input'))} / "
               f"{f(h.get('input'))}") + " | "
            + ("-" if not s.get("cold_burst") else (
                f"{s['cold_burst']['records']}, {f(s['cold_burst']['isl'])}, {f(s['cold_burst']['cached'], 3)}, "
                f"{f(s['cold_burst']['cold_s'])} ({100 * s['cold_burst']['cold_s'] / s['cold_burst']['warmup_s']:.0f}%)"))
            + " |")
    return "\n".join(lines) + "\n"


def window_starts(t_s: float, step_s: float, horizon_s: float, min_start_s: float) -> list[float]:
    """Starts s on the step grid from min_start_s (0, or < 0 into the warmup) with s + T <= horizon_s."""
    out, k = [], 0
    while min_start_s + k * step_s + t_s <= horizon_s + 1e-9:
        out.append(min_start_s + k * step_s)
        k += 1
    return out


def window_grid(ix, p: dict, t_list: list[float], step_s: float, horizon_s: float, min_start_s: float,
                rule: str) -> dict:
    """Every window [s, s + T] of a point (WINDOW_RULE[rule]) keyed "s:T", with its error per metric against the
    hour (window / hour - 1; METRICS and SIDE_METRICS)."""
    out = {}
    for t in t_list:
        for s in window_starts(t, step_s, horizon_s, min_start_s):
            w = window_metrics(ix, p["records"], p["warm"], p["gpus"], p["t0_ns"], s, t, rule)
            if w is None:
                continue
            err = {m: (w[m] / p["hour"][m] - 1 if w.get(m) is not None and p["hour"].get(m) else None)
                   for m in (*METRICS, *SIDE_METRICS)}
            out[f"{s:g}:{t:g}"] = {"start_s": s, "t_s": t, "window": {k: w.get(k) for k in (
                *METRICS, *STATE_FIELDS, "requests")}, "error": err}
    return out


def _summary(values: list[float]) -> dict:
    return {"n": len(values), "mean_abs": statistics.mean(abs(x) for x in values) if values else None,
            "bias": statistics.mean(values) if values else None, "worst": max(values, key=abs) if values else None}


CALIBRATE_BY = ("concurrency", "regime")


def windows_validate(points: list[dict], grids: dict[str, dict], regimes: dict[str, list[str]], bands: list[float],
                     resolve: float, rule: str, calibrate_by: str = "concurrency") -> dict:
    """windows mode: per point and window the uncalibrated error and the calibrated one (the window divided by the
    median window / hour ratio of the other configurations' points at its concurrency, leave one configuration
    out as validate; ``calibrate_by`` "regime": of the other configurations' points of its regime, any
    concurrency); per regime and T the summary over every start and point (n, mean |error|, bias, worst);
    per regime, T and start the worst |error| over the regime's points and METRICS (the adequacy of that window)
    and per metric, the shortest adequate window per band (smallest s + T, the profile a run needs, then smallest T)
    over the three metrics and per metric; the ranking of points of different configurations at one concurrency by
    the window's values per T, with the misordered pairs; and the GPU time a run to s + T costs beside the full
    point's lease (the lease less the full profile plus s + T, x GPUs)."""
    unique_names(points)
    kind = one_warmup_kind(points, "windows")
    names = {p["name"] for p in points}
    for label, members in regimes.items():
        missing = sorted(set(members) - names)
        if missing:
            raise SystemExit(f"--regime {label}: no point named {', '.join(missing)}")
    regime_of = {n: label for label, members in regimes.items() for n in members}
    rows = []
    for p in points:
        cost = p["cost"]
        for key, w in grids[p["name"]].items():
            same = ((lambda q: regime_of.get(q["name"], "unassigned") == regime_of.get(p["name"], "unassigned"))
                    if calibrate_by == "regime" else (lambda q: q["conc"] == p["conc"]))
            others = [q for q in points if same(q) and q["config"] != p["config"] and key in grids[q["name"]]]
            cal = None
            if others:
                ratio = {m: statistics.median(grids[q["name"]][key]["error"][m] + 1 for q in others
                                              if grids[q["name"]][key]["error"][m] is not None) for m in METRICS}
                cal = {m: (w["window"][m] / ratio[m] / p["hour"][m] - 1) for m in METRICS}
            short = (cost["lease_s"] - cost["profile_s"] + w["start_s"] + w["t_s"]
                     if cost.get("lease_s") and cost.get("profile_s") else None)
            rows.append({"name": p["name"], "config": p["config"], "conc": p["conc"], "gpus": p["gpus"],
                         "regime": regime_of.get(p["name"], "unassigned"), "key": key, "start_s": w["start_s"],
                         "t_s": w["t_s"], "window": w["window"], "error": w["error"], "calibrated": cal,
                         "run_s": short, "full_run_s": cost.get("lease_s"),
                         "gpu_h": None if short is None else short * p["gpus"] / 3600.0,
                         "full_gpu_h": None if not cost.get("lease_s") else cost["lease_s"] * p["gpus"] / 3600.0})
    labels = [*regimes, *(["unassigned"] if any(r["regime"] == "unassigned" for r in rows) else []), "all"]
    t_values = sorted({r["t_s"] for r in rows})
    by_t, by_window, shortest = {}, {}, {}
    for label in labels:
        rs = [r for r in rows if label == "all" or r["regime"] == label]
        by_t[label] = {}
        by_window[label] = {}
        for t in t_values:
            rt = [r for r in rs if r["t_s"] == t]
            by_t[label][f"{t:g}"] = {
                "uncalibrated": {m: _summary([r["error"][m] for r in rt if r["error"][m] is not None])
                                 for m in (*METRICS, *SIDE_METRICS)},
                "calibrated": {m: _summary([r["calibrated"][m] for r in rt if r["calibrated"]]) for m in METRICS}}
            for s in sorted({r["start_s"] for r in rt}):
                rw = [r for r in rt if r["start_s"] == s]
                unc = [abs(r["error"][m]) for r in rw for m in METRICS if r["error"][m] is not None]
                cal = [abs(r["calibrated"][m]) for r in rw if r["calibrated"] for m in METRICS]
                complete = len({r["name"] for r in rw}) == len({r["name"] for r in rs})
                by_window[label][f"{s:g}:{t:g}"] = {
                    "start_s": s, "t_s": t, "points": len(rw), "complete": complete,
                    "worst_uncalibrated": max(unc) if unc else None,
                    "worst_calibrated": max(cal) if cal and all(r["calibrated"] for r in rw) else None,
                    "per_metric_worst": {m: max((abs(r["error"][m]) for r in rw if r["error"][m] is not None),
                                                default=None) for m in METRICS},
                    "per_metric_worst_calibrated": {m: (max(abs(r["calibrated"][m]) for r in rw)
                                                        if rw and all(r["calibrated"] for r in rw) else None)
                                                    for m in METRICS}}
        shortest[label] = {}
        for band in bands:
            for kind_ in ("uncalibrated", "calibrated"):
                ok = [w for w in by_window[label].values() if w["complete"]
                      and w[f"worst_{kind_}"] is not None and w[f"worst_{kind_}"] <= band]
                best = min(ok, key=lambda w: (w["start_s"] + w["t_s"], w["t_s"]), default=None)
                shortest[label][f"{band:g}:{kind_}"] = None if best is None else {
                    "start_s": best["start_s"], "t_s": best["t_s"], "end_s": best["start_s"] + best["t_s"],
                    "worst": best[f"worst_{kind_}"]}
                field = "per_metric_worst" + ("" if kind_ == "uncalibrated" else "_calibrated")
                for m in METRICS:
                    ok = [w for w in by_window[label].values() if w["complete"]
                          and w[field][m] is not None and w[field][m] <= band]
                    best = min(ok, key=lambda w: (w["start_s"] + w["t_s"], w["t_s"]), default=None)
                    shortest[label][f"{band:g}:{kind_}:{m}"] = None if best is None else {
                        "start_s": best["start_s"], "t_s": best["t_s"], "end_s": best["start_s"] + best["t_s"],
                        "worst": best[field][m]}
    rank = {}
    for t in t_values:
        res = {"all": [0, 0], "resolved": [0, 0], "misordered": []}
        for key in sorted({r["key"] for r in rows if r["t_s"] == t}):
            at = {r["name"]: r for r in rows if r["key"] == key}
            for a, b in itertools.combinations([p for p in points if p["name"] in at], 2):
                if a["conc"] != b["conc"] or a["config"] == b["config"]:
                    continue
                for m in METRICS:
                    d = a["hour"][m] / b["hour"][m] - 1
                    same = (d > 0) == (at[a["name"]]["window"][m] > at[b["name"]]["window"][m]) and d != 0
                    res["all"][0] += same
                    res["all"][1] += 1
                    if abs(d) > resolve:
                        res["resolved"][0] += same
                        res["resolved"][1] += 1
                        if not same:
                            res["misordered"].append({"key": key, "metric": m, "a": a["name"], "b": b["name"],
                                                      "hour_a_over_b": 1 + d, "window_a_over_b":
                                                      at[a["name"]]["window"][m] / at[b["name"]]["window"][m]})
        rank[f"{t:g}"] = res
    return {"rule": WINDOW_RULE[rule], "window_rule": rule, "calibrate_by": calibrate_by, "warmup_kind": kind,
            "bands": bands, "resolve": resolve,
            "regimes": regimes, "rows": rows, "by_t": by_t, "by_window": by_window, "shortest": shortest,
            "ranking_by_t": rank}


def starts_table(v: dict, starts: list[float]) -> dict:
    """Per regime, start s (of ``starts``), T and metric: the summary (n, mean |error|, bias, worst) over the regime's
    points, uncalibrated and calibrated, and the mean GPU hours of a run to s + T beside the full points' (each
    point's lease less its full profile plus s + T, x GPUs): fixed windows, chosen before looking, as estimators."""
    out: dict = {}
    for label in v["by_t"]:
        rs = [r for r in v["rows"] if label == "all" or r["regime"] == label]
        out[label] = {}
        for s in starts:
            for t in sorted({r["t_s"] for r in rs}):
                rw = [r for r in rs if r["start_s"] == s and r["t_s"] == t]
                if not rw:
                    continue
                gh = [r["gpu_h"] for r in rw if r["gpu_h"] is not None]
                fh = [r["full_gpu_h"] for r in rw if r["full_gpu_h"] is not None]
                out[label][f"{s:g}:{t:g}"] = {
                    "start_s": s, "t_s": t, "points": len(rw),
                    "uncalibrated": {m: _summary([r["error"][m] for r in rw if r["error"][m] is not None])
                                     for m in (*METRICS, *SIDE_METRICS)},
                    "calibrated": {m: _summary([r["calibrated"][m] for r in rw if r["calibrated"]]) for m in METRICS},
                    "gpu_h": statistics.mean(gh) if gh else None, "full_gpu_h": statistics.mean(fh) if fh else None}
    return out


def markdown_starts(table: dict) -> str:
    f = lambda x: "-" if x is None else f"{100 * x:+.1f}%"  # noqa: E731
    a = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = []
    for label, rows in table.items():
        lines += [f"#### fixed windows: {label}", "", "| s | T | points | GPU-h run / full | " + " | ".join(
            f"{LABELS[m]} mean abs / bias / worst (cal: mean abs / worst)" for m in METRICS) + " | P90 TTFT worst | "
            "median ITL worst |", "|" + "---|" * (6 + len(METRICS))]
        for row in rows.values():
            u, c = row["uncalibrated"], row["calibrated"]
            gh = ("-" if row["gpu_h"] is None or row["full_gpu_h"] is None
                  else f"{row['gpu_h']:.2f} / {row['full_gpu_h']:.2f}")
            lines.append(f"| {row['start_s']:g} | {row['t_s']:g} | {row['points']} | {gh} | " + " | ".join(
                f"{a(u[m]['mean_abs'])} / {f(u[m]['bias'])} / {f(u[m]['worst'])} (cal "
                f"{a(c[m]['mean_abs'])} / {f(c[m]['worst'])})" for m in METRICS)
                + f" | {f(u['ttft_p90']['worst'])} | {f(u['itl_p50']['worst'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def markdown_point_rows(v: dict, keys: list[str]) -> str:
    """Per point (by regime, concurrency) the hour and, for each window S:T of ``keys``, the window's three metrics'
    errors against the hour, uncalibrated and calibrated: the rows behind the regime summaries."""
    f = lambda x: "-" if x is None else f"{100 * x:+.1f}%"  # noqa: E731
    lines = ["| regime | point | configuration | C | GPUs | window s | total / output / P90 error | calibrated | "
             "full-run GPU-h | run to s + T GPU-h |", "|" + "---|" * 10]
    rows = sorted((r for r in v["rows"] if r["key"] in keys),
                  key=lambda r: (list(v["by_t"]).index(r["regime"]) if r["regime"] in v["by_t"] else 99, r["conc"],
                                 r["name"], keys.index(r["key"])))
    for r in rows:
        e, c = r["error"], r["calibrated"]
        lines.append(f"| {r['regime']} | {r['name']} | {r['config']} | {r['conc']} | {r['gpus']} | "
                     f"[{r['start_s']:g}, {r['start_s'] + r['t_s']:g}] | "
                     + " / ".join(f(e[m]) for m in METRICS) + " | "
                     + ("-" if not c else " / ".join(f(c[m]) for m in METRICS)) + " | "
                     + ("-" if r["full_gpu_h"] is None else f"{r['full_gpu_h']:.2f}") + " | "
                     + ("-" if r["gpu_h"] is None else f"{r['gpu_h']:.2f}") + " |")
    return "\n".join(lines) + "\n"


def markdown_windows(v: dict) -> str:
    f = lambda x: "-" if x is None else f"{100 * x:+.1f}%"  # noqa: E731
    a = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"window rule {v['window_rule']}: {v['rule']}; calibrated: leave one configuration out, ratios of the "
             f"same {v['calibrate_by']}", ""]
    for label, per_t in v["by_t"].items():
        lines += [f"#### {label}", "", "| T s | metric | n | mean abs | bias | worst | cal n | cal mean abs | cal bias | "
                  "cal worst |", "|" + "---|" * 10]
        for t, row in per_t.items():
            for m in (*METRICS, *SIDE_METRICS):
                u, c = row["uncalibrated"][m], row["calibrated"].get(m)
                lines.append(f"| {t} | {LABELS.get(m, STATE_LABELS.get(m, m))} | {u['n']} | {a(u['mean_abs'])} | "
                             f"{f(u['bias'])} | {f(u['worst'])} | " + (
                                 f"{c['n']} | {a(c['mean_abs'])} | {f(c['bias'])} | {f(c['worst'])} |" if c
                                 else "- | - | - | - |"))
        lines += ["", "| T s | best start s (uncalibrated) | worst there | best start s (calibrated) | worst there |",
                  "|---|---|---|---|---|"]
        for t in per_t:
            ws = [w for w in v["by_window"][label].values() if f"{w['t_s']:g}" == t and w["complete"]]
            bu = min((w for w in ws if w["worst_uncalibrated"] is not None), key=lambda w: w["worst_uncalibrated"],
                     default=None)
            bc = min((w for w in ws if w["worst_calibrated"] is not None), key=lambda w: w["worst_calibrated"],
                     default=None)
            lines.append(f"| {t} | {'-' if bu is None else format(bu['start_s'], 'g')} | "
                         f"{'-' if bu is None else a(bu['worst_uncalibrated'])} | "
                         f"{'-' if bc is None else format(bc['start_s'], 'g')} | "
                         f"{'-' if bc is None else a(bc['worst_calibrated'])} |")
        lines += ["", "shortest window whose worst |error| over the regime's points and the three metrics is within "
                  "the band (smallest s + T):", ""]
        for key, best in v["shortest"][label].items():
            band, kind, *metric = key.split(":")
            lines.append(f"- ±{100 * float(band):g}% {kind}{' ' + LABELS[metric[0]] if metric else ''}: " + (
                "none" if best is None else f"[{best['start_s']:g}, {best['end_s']:g}] s (T {best['t_s']:g} s, worst "
                f"{a(best['worst'])})"))
        lines.append("")
    lines += ["ranking (pairs of different configurations at one concurrency, over every start; resolved: full values "
              f"differ by more than {100 * v['resolve']:g}%)", "", "| T s | ordered as the hour | resolved |",
              "|---|---|---|"]
    for t, r in v["ranking_by_t"].items():
        lines.append(f"| {t} | {r['all'][0]}/{r['all'][1]} | {r['resolved'][0]}/{r['resolved'][1]} |")
    for t, r in v["ranking_by_t"].items():
        for x in r["misordered"]:
            lines.append(f"- misordered T={t} [s:T]={x['key']} {LABELS[x['metric']]}: {x['a']} / {x['b']} hour "
                         f"{x['hour_a_over_b']:.3f}, window {x['window_a_over_b']:.3f}")
    return "\n".join(lines) + "\n"


# ---- evidence, estimate and ab: the recipe (a short probe with the standard warmup, its window [s, s + T] divided ----
# ---- by the same window's ratio in full points, with the error band its regime had in the recorded full points) ----

RECIPE_RULE = (
    "estimate: a probe is an AgentX run of the configuration with InferenceX's standard warmup (the agentx preset's: "
    "every lane's cold primer, then 10 requests per lane) and a profile of D seconds (manage_server.py run --config C "
    "--client agentic-cN --client-duration agentic-cN=D, D 2400 by default, 1800 at a wider band); its window [s, s + "
    "T] (WINDOW_RULE completed, [0, D] by default) per metric (total and output tok/s/GPU, P90 interactivity) divided "
    "by the median window / hour ratio of the full points (3600 s profiles, standard warmup) given for calibration: "
    "--calibrate-by concurrency (default) those at the probe's concurrency, leaving out a point whose regime is "
    "collapsing when the probe's is not and the reverse (is_collapsing()); regime: those of the probe's --probe-regime at "
    "any concurrency; none: the window itself. The stated error band is recipe_bands()'s for the probe's regime, window "
    "and the calibration used: estimate / hour - 1 over the evidence's full points with the same rule, leave one "
    "configuration out. P90 TTFT and median ITL are the window's own, beside, with their uncalibrated band. A fast or "
    "per-lane-N warmup is refused: its state at t0 is not the standard one (measured fast-warmup probes missed their "
    "full points by up to -31 % on total throughput)")
AB_RULE = (
    "ab: two probes (or full points) of two configurations at one concurrency and GPU count, both with the standard "
    "warmup, over the same window [s, s + T] (WINDOW_RULE completed): B / A - 1 per metric, no calibration (a common "
    "ratio cancels). A difference is resolved when |B / A - 1| exceeds the regime's resolution limit (recipe_ab_limits()): "
    "the larger of the worst |window ratio / hour ratio - 1| over the evidence's pairs of different configurations at one "
    "concurrency with a point in the regime, and the largest window difference between repetitions of one configuration "
    "(the window's own repetition noise); a smaller difference is not resolved")
RECIPE_KEYS = ("0:1200", "0:1800", "0:2400", "600:1200", "600:1800")
RECIPE_WINDOW_RULE = "completed"
RECIPE_METRICS = (*METRICS, *SIDE_METRICS)
LOWER_IS_BETTER = ("ttft_p90", "itl_p50")
CALIBRATIONS = ("concurrency", "regime", "none")
COLLAPSE_TTFT_P90_S = 600.0  # a window's P90 TTFT above which the server looks collapsing (most requests queued)
FULL_POINT_PROFILE_S = 3630.0  # a full point's profile: 3600 s and InferenceX's 30 s grace (published duration_s 3,625.9-3,630.0)


def is_collapsing(regime: str | None) -> bool:
    """A regime label names a collapsing server (most requests queued, a few running) when it contains
    "collapsing"; calibrating across that line fails (a collapsing and a healthy point's window / hour ratios differ
    by orders of magnitude)."""
    return bool(regime) and "collapsing" in regime


def parse_key(key: str) -> tuple[float, float]:
    start, sep, length = key.partition(":")
    if not sep:
        raise SystemExit(f"--window {key}: give S:T (seconds from t0, window length)")
    return float(start), float(length)


def declared_duration(agg_path: Path) -> float | None:
    """The profile length the AgentX run was given: --benchmark-duration of the agentx argv InferenceX ran
    (benchmark_command.txt beside the aggregate, BENCHMARK_COMMAND_LAYOUTS), None without it."""
    for layout in BENCHMARK_COMMAND_LAYOUTS:
        command = agg_path.parent.joinpath(*layout, "benchmark_command.txt")
        if not command.is_file():
            continue
        words = shlex.split(command.read_text())
        for i, word in enumerate(words):
            if word == "--benchmark-duration" and i + 1 < len(words):
                return float(words[i + 1])
            if word.startswith("--benchmark-duration="):
                return float(word.partition("=")[2])
    return None


def run_admission(agg_path: Path) -> dict | None:
    """The admission verdict manage_server.py wrote in run.json's entry of "points" for the aggregate's measure
    (run_json_entry()): admissible and its basis; None without one."""
    found = run_json_entry(agg_path)
    return None if found is None else {"admissible": found[1].get("admissible"), "basis": found[1].get("basis")}


def recipe_point(ix, point: dict, keys: list[str]) -> dict:
    """A point's hour (its whole profile), its windows (WINDOW_RULE completed) at ``keys`` and its cost, in the
    evidence's shape (RECIPE_METRICS per window), with its warmup kind and profile length."""
    p = load_full(ix, point)
    agg_path = Path(point["aggregate"])
    sums = agg_path.parent / "SHA256SUMS"
    out = {"name": p["name"], "aggregate": point["aggregate"], "config": point.get("config"), "conc": p["conc"],
           "gpus": p["gpus"],
           "framework": p["framework"], "warmup": p["warmup_kind"]["kind"],
           "sha256sums": sha256_file(sums) if sums.is_file() else None,
           "lease_s": p["cost"].get("lease_s"), "profile_s": p["cost"]["profile_s"],
           "declared_s": declared_duration(agg_path), "load_s": p["cost"].get("load_s"),
           "warmup_s": p["cost"].get("warmup_s"), "admission": run_admission(agg_path),
           "hour": {m: p["hour"].get(m) for m in RECIPE_METRICS}, "windows": {}, "state": {}}
    length = out["declared_s"] or out["profile_s"]
    for key in keys:
        s, t = parse_key(key)
        if s + t > length + 1e-6:
            continue
        w = window_metrics(ix, p["records"], p["warm"], p["gpus"], p["t0_ns"], s, t, RECIPE_WINDOW_RULE)
        if w is not None:
            out["windows"][key] = {m: w.get(m) for m in RECIPE_METRICS}
            out["state"][key] = {k: w.get(k) for k in ("requests", "ttft_p50", "itl_p90", "median", "isl", "cached")}
    return out


def calibration_partners(target: dict, candidates: list[dict], by: str, leave_out_config: bool) -> list[dict]:
    """The full points that calibrate ``target`` (RECIPE_RULE): by concurrency, those at its concurrency on its side
    of the collapsing line; by regime, those of its regime; none, no point. ``leave_out_config``: not its own
    configuration (the evidence's leave-one-configuration-out)."""
    out = []
    for q in candidates:
        if q is target or q["name"] == target.get("name"):
            continue
        if leave_out_config and target.get("config") is not None and q.get("config") == target["config"]:
            continue
        if by == "concurrency":
            ok = q["conc"] == target["conc"] and is_collapsing(q.get("regime")) == is_collapsing(target.get("regime"))
        elif by == "regime":
            ok = target.get("regime") is not None and q.get("regime") == target["regime"]
        else:
            ok = False
        if ok:
            out.append(q)
    return out


def calibration_row(target: dict, partners: list[dict], key: str) -> dict:
    """predict_one()'s row from ``partners``' window at ``key``: the median window / hour ratio per metric, the
    median window output per GPU and per server, scaled per lane to the target's concurrency (equal to per server at
    one concurrency), and the GPU counts."""
    ratio = {m: statistics.median(q["windows"][key][m] / q["hour"][m] for q in partners) for m in METRICS}
    return {"ratio": ratio, "cut_output_median": statistics.median(q["windows"][key]["output"] for q in partners),
            "cut_output_server_median": statistics.median(
                q["windows"][key]["output"] * q["gpus"] * target["conc"] / q["conc"] for q in partners),
            "gpus": sorted({q["gpus"] for q in partners}), "points": [q["name"] for q in partners]}


def recipe_bands(evidence: dict) -> dict:
    """Per regime of the evidence (and "all"), window and calibration (none, concurrency, regime): the summary (n,
    mean |error|, bias, worst) of estimate / hour - 1 over the evidence's points, each calibrated leave one
    configuration out by calibration_partners() (a point without partners does not count); METRICS calibrated, and
    uncalibrated also SIDE_METRICS; and the mean GPU hours of a run to s + T beside the full points'."""
    points = evidence["points"]
    labels = [*dict.fromkeys(p["regime"] for p in points), "all"]
    keys = [k for k in RECIPE_KEYS if any(k in p["windows"] for p in points)] + sorted(
        {k for p in points for k in p["windows"]} - set(RECIPE_KEYS), key=lambda k: parse_key(k))
    out: dict = {}
    for label in labels:
        members = [p for p in points if label == "all" or p["regime"] == label]
        out[label] = {}
        for key in keys:
            rows = [p for p in members if key in p["windows"]]
            if not rows:
                continue
            s, t = parse_key(key)
            entry = {"points": [p["name"] for p in rows], "none": {
                m: _summary([p["windows"][key][m] / p["hour"][m] - 1 for p in rows
                             if p["windows"][key].get(m) is not None and p["hour"].get(m)]) for m in RECIPE_METRICS}}
            for by in ("concurrency", "regime"):
                errs: dict[str, list[float]] = {m: [] for m in METRICS}
                for p in rows:
                    partners = [q for q in calibration_partners(p, points, by, True) if key in q["windows"]]
                    if not partners:
                        continue
                    row = calibration_row(p, partners, key)
                    for m in METRICS:
                        errs[m].append(p["windows"][key][m] / row["ratio"][m] / p["hour"][m] - 1)
                entry[by] = {m: _summary(errs[m]) for m in METRICS}
            gh = [(p["lease_s"] - p["profile_s"] + s + t) * p["gpus"] / 3600.0 for p in rows
                  if p.get("lease_s") and p.get("profile_s")]
            fh = [p["lease_s"] * p["gpus"] / 3600.0 for p in rows if p.get("lease_s")]
            entry["gpu_h"] = statistics.mean(gh) if gh else None
            entry["full_gpu_h"] = statistics.mean(fh) if fh else None
            out[label][key] = entry
    return out


def _sym(x: float) -> float:
    """|x - 1| or |1 / x - 1|, whichever is larger: a ratio's distance from 1 whichever side is A."""
    return max(abs(x - 1), abs(1 / x - 1)) if x > 0 else math.inf


def recipe_ab_limits(evidence: dict) -> dict:
    """Per regime (and "all"), window and metric (RECIPE_METRICS) the resolution limit of ab (AB_RULE): over the
    evidence's pairs of points of different configurations at one concurrency with a point in the regime, the worst and
    mean |window ratio / hour ratio - 1| (symmetric, _sym()); over the repetitions (pairs of one configuration at one
    concurrency, any regime) the largest |window ratio - 1| and |hour ratio - 1|; the limit is the larger of the
    pairs' worst and the repetitions' window difference."""
    points = evidence["points"]
    labels = [*dict.fromkeys(p["regime"] for p in points), "all"]
    keys = sorted({k for p in points for k in p["windows"]}, key=lambda k: (k not in RECIPE_KEYS, parse_key(k)))
    pairs = [(a, b) for a, b in itertools.combinations(points, 2) if a["conc"] == b["conc"]]
    out: dict = {"repetitions": [[a["name"], b["name"]] for a, b in pairs if a.get("config") == b.get("config")]}
    for label in labels:
        out[label] = {}
        for key in keys:
            entry = {}
            for m in RECIPE_METRICS:
                diff, rep, rep_hour, names = [], [], [], []
                for a, b in pairs:
                    if key not in a["windows"] or key not in b["windows"]:
                        continue
                    wa, wb, ha, hb = a["windows"][key].get(m), b["windows"][key].get(m), a["hour"].get(m), b["hour"].get(m)
                    if None in (wa, wb, ha, hb) or not (wb and hb and ha):
                        continue
                    if a.get("config") == b.get("config"):
                        rep.append(_sym(wa / wb))
                        rep_hour.append(_sym(ha / hb))
                    elif label == "all" or label in (a["regime"], b["regime"]):
                        diff.append(_sym((wa / wb) / (ha / hb)))
                        names.append(f"{a['name']}/{b['name']}")
                entry[m] = {"pairs": len(diff), "pair_worst": max(diff) if diff else None,
                            "pair_mean": statistics.mean(diff) if diff else None, "pair_names": names,
                            "repetition_window": max(rep) if rep else None, "repetition_hour": max(rep_hour) if rep_hour else None,
                            "limit": max([x for x in (max(diff) if diff else None, max(rep) if rep else None)
                                          if x is not None], default=None)}
            out[label][key] = entry
    return out


def load_evidence(path: Path) -> dict:
    """The evidence estimate and ab state their errors from: an evidence mode's JSON (evidence_doc()), the caller's."""
    doc = json.loads(path.read_text())
    if doc.get("schema") != "agentx_probe.evidence/1":
        raise SystemExit(f"{path}: not an evidence file of agentx_probe.py evidence (schema agentx_probe.evidence/1)")
    return doc


def default_key(evidence: dict, length: float) -> str | None:
    """The window a probe of ``length`` seconds of profile is read at by default: [0, T] with the longest T of the
    evidence's windows from s = 0 that fits."""
    keys = {k for p in evidence["points"] for k in p["windows"]}
    fits = [k for k in keys if parse_key(k)[0] == 0 and parse_key(k)[1] <= length + 1e-6]
    return max(fits, key=lambda k: parse_key(k)[1], default=None)


def probe_checks(p: dict, key: str, what: str) -> list[str]:
    """Refusals (SystemExit) and warnings for a probe at ``key``: the standard warmup only, a profile at least s + T
    long (the agentx argv's --benchmark-duration, else the last record's end), the collapse indicator."""
    if p["warmup"] != "standard":
        raise SystemExit(f"{what} {p['name']}: warmup {p['warmup']}; the recipe takes the standard warmup only (a fast or "
                         "per-lane-N warmup leaves another server state at t0)")
    s, t = parse_key(key)
    length = p["declared_s"] or p["profile_s"]
    if key not in p["windows"]:
        raise SystemExit(f"{what} {p['name']}: its profile ({length:g} s) does not cover the window [{s:g}, {s + t:g}] s")
    warnings = []
    if p["admission"] is not None and p["admission"].get("admissible") is False:
        warnings.append(f"{what} {p['name']}: run.json judged its measurement inadmissible ({p['admission'].get('basis')})")
    return warnings


def looks_collapsing(window: dict) -> bool:
    return (window.get("ttft_p90") or 0.0) > COLLAPSE_TTFT_P90_S


def estimate(probe: dict, fulls: list[dict], key: str, by: str, regime: str | None, evidence: dict) -> dict:
    """estimate mode (RECIPE_RULE): the probe's window at ``key`` divided by its calibration's ratio, the band its
    regime had in the evidence, the speed check (predict_one()), the collapse indicator and the GPU time."""
    warnings = probe_checks(probe, key, "probe")
    s, t = parse_key(key)
    window = probe["windows"][key]
    target = {"name": probe["name"], "config": probe.get("config"), "conc": probe["conc"], "gpus": probe["gpus"],
              "regime": regime}
    excluded = []
    for q in fulls:
        if q["warmup"] != "standard":
            raise SystemExit(f"full point {q['name']}: warmup {q['warmup']}; calibrate with standard-warmup full points")
        if q["profile_s"] < FULL_PROFILE_S:
            raise SystemExit(f"full point {q['name']}: profile {q['profile_s']:.0f} s, not a full point "
                             f"(>= {FULL_PROFILE_S:g} s)")
    partners = calibration_partners(target, fulls, by, False) if by != "none" else []
    for q in fulls:
        if any(q is x for x in partners):
            continue
        reason = ("another concurrency" if by == "concurrency" and q["conc"] != probe["conc"] else
                  "the other side of the collapsing line" if by == "concurrency" else
                  "another regime" if by == "regime" else "no calibration")
        excluded.append({"name": q["name"], "regime": q.get("regime"), "conc": q["conc"], "reason": reason})
    used = by if partners else "none"
    if by != "none" and not partners:
        warnings.append(f"no full point calibrates the probe by {by}: the estimate is the window itself "
                        "(uncalibrated band)")
    if partners:
        row = calibration_row(target, partners, key)
        pred = predict_one(window, row, probe["gpus"])
        server = window["output"] * probe["gpus"]
        row["speeds"] = {q["name"]: server / (q["windows"][key]["output"] * q["gpus"] * probe["conc"] / q["conc"])
                         for q in partners}
        far = {n: x for n, x in row["speeds"].items() if abs(x - 1) > SPEED_TOLERANCE}
        if far:
            warnings.append("the probe's speed against " + ", ".join(f"{n} {x:.2f}x" for n, x in far.items())
                            + f" is outside {1 - SPEED_TOLERANCE:g}-{1 + SPEED_TOLERANCE:g}: those points' ratios are "
                            "extrapolated for it (a full point at 0.36x another's speed read -25 % against it at "
                            "[0, 1200]); calibrate with points of its speed, or drop them")
        if by == "regime":
            pred["speed_basis"] = "output tok/s per server and lane, the calibration points scaled to the probe's C"
        else:
            pred["speed_basis"] = "output tok/s per server at the probe's concurrency"
    else:
        row = None
        pred = {"prediction": {m: window[m] for m in METRICS}, "speed": None, "warning": None, "speed_basis": None}
    if pred["warning"]:
        warnings.append(pred["warning"])
    collapse = looks_collapsing(window)
    if collapse and not is_collapsing(regime):
        warnings.append(f"the window's P90 TTFT {window['ttft_p90']:,.0f} s is above {COLLAPSE_TTFT_P90_S:g} s: the server "
                        "looks collapsing (b7), not the declared regime; its band does not apply")
    if is_collapsing(regime) and not collapse:
        warnings.append(f"declared collapsing, but the window's P90 TTFT is {window['ttft_p90']:,.0f} s (<= "
                        f"{COLLAPSE_TTFT_P90_S:g} s)")
    bands = recipe_bands(evidence)
    label = regime if regime in bands else "all"
    if regime is not None and regime not in bands:
        warnings.append(f"regime {regime!r} is not in the evidence ({', '.join(b for b in bands if b != 'all')}): "
                        "the pooled band of all its points is stated")
    entry = (bands.get(label) or {}).get(key)
    if entry is None:
        raise SystemExit(f"the evidence has no window {key} (its windows: "
                         f"{', '.join(sorted({k for p in evidence['points'] for k in p['windows']}))})")
    band_from, band = label, entry[used]
    if not any(band[m]["n"] for m in METRICS):
        warnings.append(f"the evidence has no {used}-calibrated point in {label} at {key} (no leave-one-configuration-out "
                        "partner): the pooled band of all its points is stated")
        band_from, band = "all", bands["all"][key][used]
    rng = {}
    for m in METRICS:
        w = band[m]["worst"]
        est = pred["prediction"][m]
        rng[m] = None if w is None or abs(w) >= 1 else [est / (1 + abs(w)), est / (1 - abs(w))]
    lease = probe.get("lease_s")
    cost = {"probe_lease_s": lease, "probe_gpu_h": None if lease is None else lease * probe["gpus"] / 3600.0,
            "load_s": probe.get("load_s"), "warmup_s": probe.get("warmup_s"), "profile_s": probe["profile_s"]}
    if lease is not None:
        full_s = lease - probe["profile_s"] + FULL_POINT_PROFILE_S
        cost.update({"full_lease_s": full_s, "full_gpu_h": full_s * probe["gpus"] / 3600.0,
                     "saving": 1 - lease / full_s})
    cost["regime_gpu_h"], cost["regime_full_gpu_h"] = entry["gpu_h"], entry["full_gpu_h"]
    check = None
    if (probe["declared_s"] or probe["profile_s"]) >= FULL_PROFILE_S:
        check = {m: pred["prediction"][m] / probe["hour"][m] - 1 for m in METRICS}
    return {"rule": RECIPE_RULE, "window_rule": WINDOW_RULE[RECIPE_WINDOW_RULE], "key": key, "start_s": s, "t_s": t,
            "probe": {k: probe[k] for k in ("name", "config", "conc", "gpus", "framework", "warmup", "sha256sums",
                                            "declared_s", "profile_s", "admission")},
            "regime": regime, "band_regime": band_from, "calibrate_by": by, "calibration_used": used,
            "calibration": row, "excluded": excluded, "window": window, "state": probe["state"].get(key),
            "estimate": pred["prediction"], "speed": pred["speed"], "speed_basis": pred["speed_basis"],
            "band": band, "side_band": {m: entry["none"][m] for m in SIDE_METRICS}, "hour_range": rng,
            "looks_collapsing": collapse, "cost": cost, "full_point_check": check,
            "evidence": evidence.get("provenance"), "warnings": warnings}


def markdown_estimate(r: dict) -> str:
    p, c = r["probe"], r["cost"]
    f = lambda x, d=2: "-" if x is None else f"{x:,.{d}f}"  # noqa: E731
    a = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"estimate of the hour: {p['name']} C={p['conc']} GPUs={p['gpus']} {p['framework']} warmup {p['warmup']}, "
             f"profile {f(p['declared_s'] or p['profile_s'], 0)} s, window [{r['start_s']:g}, {r['start_s'] + r['t_s']:g}] s "
             f"({RECIPE_WINDOW_RULE} rule), regime {r['regime'] or '-'} (band from {r['band_regime']})",
             f"admission: {'-' if not p['admission'] else ('admissible' if p['admission']['admissible'] else 'NOT admissible') + ' (' + str(p['admission']['basis']) + ')'}",
             f"calibration: {r['calibration_used']}" + (
                 "" if r["calibration"] is None else
                 f" over {', '.join(r['calibration']['points'])}: ratio " + " ".join(
                     f"{m} {r['calibration']['ratio'][m]:.4f}" for m in METRICS)
                 + f"; speed {r['speed']:.2f} ({r['speed_basis']}; warned outside "
                 f"{1 - SPEED_TOLERANCE:g}-{1 + SPEED_TOLERANCE:g}; per point " + ", ".join(
                     f"{n} {x:.2f}" for n, x in r["calibration"]["speeds"].items()) + ")"),
             *[f"  not used: {x['name']} (C={x['conc']}, {x['regime'] or 'no regime'}): {x['reason']}" for x in r["excluded"]],
             "", "| metric | window | estimate of the hour | band: mean abs / bias / worst (n) | hour within the worst |"
             + (" full point's own hour, estimate / hour - 1 |" if r["full_point_check"] else ""),
             "|---|---|---|---|---|" + ("---|" if r["full_point_check"] else "")]
    for m in METRICS:
        b, rg = r["band"][m], r["hour_range"][m]
        lines.append(f"| {LABELS[m]} | {f(r['window'][m])} | **{f(r['estimate'][m])}** | {a(b['mean_abs'])} / "
                     f"{pct(b['bias'])} / {pct(b['worst'])} ({b['n']}) | "
                     + ("-" if rg is None else f"{f(rg[0])} - {f(rg[1])}") + " |"
                     + (f" {pct(r['full_point_check'][m])} |" if r["full_point_check"] else ""))
    for m in SIDE_METRICS:
        b = r["side_band"][m]
        lines.append(f"| {STATE_LABELS[m]} (beside, uncalibrated) | {f(r['window'][m])} | {f(r['window'][m])} | "
                     f"{a(b['mean_abs'])} / {pct(b['bias'])} / {pct(b['worst'])} ({b['n']}) | - |"
                     + (" - |" if r["full_point_check"] else ""))
    st = r["state"] or {}
    lines += ["", f"window state: requests {st.get('requests', '-')}, median TTFT {f(st.get('ttft_p50'), 1)} s, P90 TTFT "
              f"{f(r['window'].get('ttft_p90'), 1)} s ({'looks collapsing' if r['looks_collapsing'] else 'not collapsing'}: "
              f"threshold {COLLAPSE_TTFT_P90_S:g} s), mean ISL {f(st.get('isl'), 0)}, cached share {f(st.get('cached'), 3)}",
              "GPU time: " + ("probe lease unknown (no lease/times.txt)" if c["probe_lease_s"] is None else
                              f"probe {f(c['probe_gpu_h'])} GPU-h (lease {f(c['probe_lease_s'], 0)} s: load "
                              f"{f(c['load_s'], 0)}, warmup {f(c['warmup_s'], 0)}, profile {f(c['profile_s'], 0)}) against "
                              f"a full point's {f(c['full_gpu_h'])} GPU-h (the same lease with a {FULL_POINT_PROFILE_S:g} s "
                              f"profile): {100 * c['saving']:.0f}% saved")
              + f"; the evidence's {r['band_regime']} points: {f(c['regime_gpu_h'])} against {f(c['regime_full_gpu_h'])} GPU-h",
              f"evidence: {r['evidence']}"]
    lines += [f"warning: {w}" for w in r["warnings"]]
    return "\n".join(lines) + "\n"


def ab(a: dict, b: dict, key: str, regime: str | None, evidence: dict) -> dict:
    """ab mode (AB_RULE): B / A - 1 per metric over one window, each against its regime's resolution limit."""
    for field in ("conc", "gpus"):
        if a[field] != b[field]:
            raise SystemExit(f"ab: A's {field} {a[field]} is not B's {b[field]}: compare at one concurrency and GPU count")
    warnings = probe_checks(a, key, "A") + probe_checks(b, key, "B")
    limits = recipe_ab_limits(evidence)
    label = regime if regime in limits else "all"
    if regime is not None and regime not in limits:
        warnings.append(f"regime {regime!r} is not in the evidence: the pooled limit of all its pairs is stated")
    entry = (limits.get(label) or {}).get(key)
    if entry is None:
        raise SystemExit(f"the evidence has no window {key}")
    collapse = {"A": looks_collapsing(a["windows"][key]), "B": looks_collapsing(b["windows"][key])}
    if collapse["A"] != collapse["B"]:
        warnings.append("one side looks collapsing (P90 TTFT above "
                        f"{COLLAPSE_TTFT_P90_S:g} s) and the other not: the window orders them, its ratio is not the hour's")
    rows = {}
    for m in RECIPE_METRICS:
        wa, wb = a["windows"][key][m], b["windows"][key][m]
        d = wb / wa - 1 if wa else None
        lim = entry[m]["limit"]
        if d is None or lim is None:
            verdict = "no limit stated"
        elif abs(d) <= lim:
            verdict = "not resolved"
        else:
            better = (d > 0) != (m in LOWER_IS_BETTER)
            verdict = f"B {'better' if better else 'worse'}"
        rows[m] = {"a": wa, "b": wb, "difference": d, "limit": lim, "pairs": entry[m]["pairs"],
                   "pair_worst": entry[m]["pair_worst"], "repetition_window": entry[m]["repetition_window"],
                   "verdict": verdict}
    s, t = parse_key(key)
    side = lambda p: {k: p[k] for k in ("name", "config", "conc", "gpus", "framework", "warmup", "sha256sums",  # noqa: E731
                                        "declared_s", "profile_s", "admission")}
    return {"rule": AB_RULE, "window_rule": WINDOW_RULE[RECIPE_WINDOW_RULE], "key": key, "start_s": s, "t_s": t,
            "regime": regime, "limit_regime": label, "a": side(a), "b": side(b), "metrics": rows,
            "looks_collapsing": collapse, "evidence": evidence.get("provenance"),
            "repetitions": limits["repetitions"], "warnings": warnings}


def markdown_ab(r: dict) -> str:
    f = lambda x: "-" if x is None else f"{x:,.2f}"  # noqa: E731
    a = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"A/B C={r['a']['conc']} GPUs={r['a']['gpus']} window [{r['start_s']:g}, {r['start_s'] + r['t_s']:g}] s "
             f"({RECIPE_WINDOW_RULE} rule), regime {r['regime'] or '-'} (limit from {r['limit_regime']})",
             f"A {r['a']['name']} ({r['a']['framework']}, profile {r['a']['declared_s'] or r['a']['profile_s']:.0f} s); "
             f"B {r['b']['name']} ({r['b']['framework']}, profile {r['b']['declared_s'] or r['b']['profile_s']:.0f} s)", "",
             "| metric | A | B | B / A - 1 | resolution limit (pairs' worst, n; repetition) | verdict |",
             "|---|---|---|---|---|---|"]
    for m, x in r["metrics"].items():
        lines.append(f"| {LABELS.get(m, STATE_LABELS.get(m, m))} | {f(x['a'])} | {f(x['b'])} | {pct(x['difference'])} | "
                     f"{a(x['limit'])} ({a(x['pair_worst'])}, {x['pairs']}; {a(x['repetition_window'])}) | "
                     f"{x['verdict']} |")
    lines.append(f"evidence: {r['evidence']}; repetitions: "
                 + (", ".join("/".join(p) for p in r["repetitions"]) or "none"))
    lines += [f"warning: {w}" for w in r["warnings"]]
    return "\n".join(lines) + "\n"


def evidence_doc(points: list[dict], provenance: str) -> dict:
    """evidence mode: the full points' hours, windows and costs in the shape recipe_bands() and recipe_ab_limits()
    read; load_evidence() reads it back."""
    for p in points:
        if p["warmup"] != "standard" or p["profile_s"] < FULL_PROFILE_S:
            raise SystemExit(f"{p['name']}: evidence takes full standard-warmup points (warmup {p['warmup']}, profile "
                             f"{p['profile_s']:.0f} s)")
    keep = ("name", "config", "regime", "conc", "gpus", "framework", "sha256sums", "lease_s", "profile_s", "hour",
            "windows")
    return {"schema": "agentx_probe.evidence/1", "provenance": provenance, "window_rule": RECIPE_WINDOW_RULE,
            "metrics": list(RECIPE_METRICS), "points": [{k: p.get(k) for k in keep} for p in points]}


def markdown_bands(evidence: dict) -> str:
    """The evidence's bands (recipe_bands) and A/B limits (recipe_ab_limits) as tables, per regime and window."""
    bands, limits = recipe_bands(evidence), recipe_ab_limits(evidence)
    a = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    cell = lambda s: f"{a(s['mean_abs'])} / {pct(s['worst'])} ({s['n']})"  # noqa: E731
    lines = [f"evidence: {evidence.get('provenance')}", "",
             "estimate / hour - 1, mean abs / worst (n points), by the calibration used:", "",
             "| regime | window s | " + " | ".join(f"{LABELS[m]} none / concurrency / regime" for m in METRICS)
             + " | P90 TTFT none | median ITL none | GPU-h run / full |", "|" + "---|" * (5 + len(METRICS))]
    for label, per_key in bands.items():
        for key, e in per_key.items():
            s, t = parse_key(key)
            gh = "-" if e["gpu_h"] is None else f"{e['gpu_h']:.2f} / {e['full_gpu_h']:.2f}"
            lines.append(f"| {label} | [{s:g}, {s + t:g}] | " + " | ".join(
                f"{cell(e['none'][m])}; {cell(e['concurrency'][m])}; {cell(e['regime'][m])}" for m in METRICS)
                + f" | {cell(e['none']['ttft_p90'])} | {cell(e['none']['itl_p50'])} | {gh} |")
    lines += ["", "ab resolution limit (AB_RULE): limit = max(pairs' worst |window ratio / hour ratio - 1|, repetition "
              "window difference); pairs n", "",
              "| regime | window s | " + " | ".join(LABELS.get(m, STATE_LABELS.get(m, m)) for m in RECIPE_METRICS) + " |",
              "|" + "---|" * (2 + len(RECIPE_METRICS))]
    for label in bands:
        for key, e in limits[label].items():
            s, t = parse_key(key)
            lines.append(f"| {label} | [{s:g}, {s + t:g}] | " + " | ".join(
                f"{a(e[m]['limit'])} ({a(e[m]['pair_worst'])}, {e[m]['pairs']}; {a(e[m]['repetition_window'])})"
                for m in RECIPE_METRICS) + " |")
    lines.append("repetitions (one configuration at one concurrency): "
                 + (", ".join("/".join(p) for p in limits["repetitions"]) or "none"))
    return "\n".join(lines) + "\n"


REQUESTS_RULE = ("records by metadata.benchmark_phase; ISL/OSL/reasoning are AIPerf's input_sequence_length, "
                 "output_sequence_length and reasoning_token_count (server token counts under the agentx preset's "
                 "use_server_token_count); OSL fixed = osl_mismatch_diff_pct == 0 (the server returned exactly the "
                 "trace turn's max_tokens); a pair is the first profiling record of each (conversation_id, turn_index) "
                 "in each point")
PAIR_WITHIN = 5  # tokens: the ISL difference counted as the same prompt (the cache-bust prefix varies by a few tokens)
EXTRA_INPUTS_OPTION = "--extra-inputs"
SCENARIO_LINE = re.compile(r"Scenario '[^']+': (injecting|auto-set|setting) (.*)$")


def request_settings(export: Path) -> dict:
    """The --extra-inputs words of the agentx argv (benchmark_command.txt beside the export) and AIPerf's scenario
    lines (aiperf.log beside it): what every request carried beyond the trace."""
    out = {"extra_inputs": None, "benchmark_command": None, "scenario": []}
    command = export.parent / "benchmark_command.txt"
    if command.is_file():
        words = shlex.split(command.read_text())
        out["benchmark_command"] = str(command)
        extra: list[str] = []
        for i, word in enumerate(words):
            if word == EXTRA_INPUTS_OPTION:
                for w in words[i + 1:]:
                    if w.startswith("--"):
                        break
                    extra.append(w)
        out["extra_inputs"] = extra
    log = export.parent / "aiperf.log"
    if log.is_file():
        with log.open(errors="replace") as f:
            for n, line in enumerate(f):
                m = SCENARIO_LINE.search(line.rstrip("\n"))
                if m:
                    out["scenario"].append(f"{m.group(1)} {m.group(2)}")
                if n > 200:  # the scenario validator logs at start
                    break
    return out


def _metric(x: dict, key: str):
    v = x.get(key)
    return v.get("value") if isinstance(v, dict) else None


def request_content(export: Path, keep_pairs: tuple | None = None) -> dict:
    """REQUESTS_RULE over one export, streamed line by line; with keep_pairs, also the first profiling record of
    each key (ISL, OSL, reasoning) for request_pairs()."""
    phases: dict[str, dict] = {}
    pairs: dict[tuple, tuple] = {}
    with export.open() as f:
        for line in f:
            d = json.loads(line)
            meta, x = d.get("metadata") or {}, d.get("metrics") or {}
            ph = phases.setdefault(str(meta.get("benchmark_phase")), {
                "records": 0, "with_metrics": 0, "isl_sum": 0.0, "osl_sum": 0.0, "reasoning_sum": 0.0,
                "reasoning_n": 0, "osl_fixed": 0, "osl_checked": 0, "cancelled": 0})
            ph["records"] += 1
            if meta.get("was_cancelled"):
                ph["cancelled"] += 1
            isl, osl = _metric(x, "input_sequence_length"), _metric(x, "output_sequence_length")
            if isl is None or osl is None:
                continue
            ph["with_metrics"] += 1
            ph["isl_sum"] += isl
            ph["osl_sum"] += osl
            r = _metric(x, "reasoning_token_count")
            if r is not None:
                ph["reasoning_sum"] += r
                ph["reasoning_n"] += 1
            mm = _metric(x, "osl_mismatch_diff_pct")
            if mm is not None:
                ph["osl_checked"] += 1
                ph["osl_fixed"] += mm == 0
            if keep_pairs and meta.get("benchmark_phase") == "profiling":
                key = tuple(meta.get(k) for k in keep_pairs)
                if key not in pairs:
                    pairs[key] = (isl, osl, r)
    out = {}
    for name, ph in phases.items():
        n = ph["with_metrics"]
        out[name] = {
            "records": ph["records"], "with_metrics": n, "cancelled": ph["cancelled"],
            "isl_mean": ph["isl_sum"] / n if n else None, "osl_mean": ph["osl_sum"] / n if n else None,
            "reasoning_mean": ph["reasoning_sum"] / ph["reasoning_n"] if ph["reasoning_n"] else None,
            "reasoning_share": ph["reasoning_sum"] / ph["osl_sum"] if ph["osl_sum"] else None,
            "osl_fixed": ph["osl_fixed"], "osl_checked": ph["osl_checked"]}
    return {"phases": out, "pairs": pairs}


def request_pairs(a: dict, b: dict) -> dict:
    """The same trace turns of two points (request_content()'s pairs): ISL difference b - a, OSL equality, mean
    reasoning tokens of each."""
    common = sorted(set(a) & set(b), key=repr)
    diffs = [b[k][0] - a[k][0] for k in common]
    n = len(common)
    hist: dict[float, int] = {}
    for d in diffs:
        hist[d] = hist.get(d, 0) + 1
    return {
        "keys_a": len(a), "keys_b": len(b), "common": n,
        "isl_diff_mean": statistics.fmean(diffs) if n else None,
        "isl_within": sum(abs(d) <= PAIR_WITHIN for d in diffs), "isl_within_tokens": PAIR_WITHIN,
        "isl_diff_min": min(diffs) if n else None, "isl_diff_max": max(diffs) if n else None,
        "isl_diff_top": sorted(hist.items(), key=lambda kv: (-kv[1], kv[0]))[:11],
        "osl_equal": sum(a[k][1] == b[k][1] for k in common),
        "osl_mean": statistics.fmean(a[k][1] for k in common) if n else None,
        "reasoning_mean_a": statistics.fmean((a[k][2] or 0) for k in common) if n else None,
        "reasoning_mean_b": statistics.fmean((b[k][2] or 0) for k in common) if n else None,
    }


LOOP_RULE = ("closed-loop accounting of the profiling records without an error that have request_start_ns and "
             "request_end_ns, over the window [first start, last end] (T): rate X = records / T; per record the "
             "client's response interval W = end - start (from the client's send to its last response, transport and "
             "router included: not the time the server held the request), its time to first token and W - TTFT "
             "(decode); in flight L = sum W / T (Little's law, L = X x mean W); per stream (x_correlation_id; one "
             "AgentX lane's session tree can have several streams open at once) the client's gap Z = start - the end "
             "of the stream's previous record of any phase (first records have none); idle = sum Z inside T / T; "
             "stream occupancy = L + idle (streams with a request out or between turns: a lane's overlapping streams "
             "each count, so it can exceed the client's concurrency and is not the lanes occupied); share of a "
             "stream's cycle in its response interval = mean W / (mean W + mean Z)")


def loop_accounting(export: Path) -> dict:
    """LOOP_RULE over one export (requests --loop): how a closed-loop client's streams divide between requests out (the
    client's response intervals) and the client's own gaps, the inputs of a Little's-law model of TTFT against
    throughput."""
    recs = []
    with export.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            meta, x = d.get("metadata") or {}, d.get("metrics") or {}
            start, end = meta.get("request_start_ns"), meta.get("request_end_ns")
            if not start or not end:
                continue
            ttft = _metric(x, "time_to_first_token")
            recs.append((str(meta.get("x_correlation_id")), start / 1e9, end / 1e9,
                         None if ttft is None else ttft / 1e3,
                         (meta.get("benchmark_phase") or "profiling") == "profiling" and not d.get("error")))
    recs.sort(key=lambda r: r[1])
    prof = [r for r in recs if r[4]]
    if not prof:
        return {"rule": LOOP_RULE, "records": 0}
    t0, t1 = min(r[1] for r in prof), max(r[2] for r in prof)
    span = t1 - t0
    last_end: dict[str, float] = {}
    gaps, idle = [], 0.0
    for cid, start, end, _, counted in recs:
        prev = last_end.get(cid)
        if counted and prev is not None:
            gaps.append(start - prev)
            idle += max(0.0, min(start, t1) - max(prev, t0))
        last_end[cid] = max(end, prev or end)
    w = [r[2] - r[1] for r in prof]
    tt = [r[3] for r in prof if r[3] is not None]
    dec = [r[2] - r[1] - r[3] for r in prof if r[3] is not None]

    def st(xs):
        xs = sorted(xs)
        q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else None  # noqa: E731
        return {"n": len(xs), "mean": statistics.fmean(xs) if xs else None, "p50": q(.5), "p90": q(.9)}
    in_flight = sum(w) / span
    zs = st(gaps)
    return {"rule": LOOP_RULE, "records": len(prof), "window_s": span, "rate_per_s": len(prof) / span,
            "streams": len({r[0] for r in prof}), "w_s": st(w), "ttft_s": st(tt), "decode_s": st(dec), "gap_s": zs,
            "in_flight": in_flight, "idle": idle / span, "stream_occupancy": in_flight + idle / span,
            "response_share_of_cycle": (statistics.fmean(w) / (statistics.fmean(w) + zs["mean"])) if zs["n"] else None}


def markdown_loop(points: list[dict]) -> str:
    rows = ["", "Closed loop (LOOP_RULE; s): rate X, in flight L = X x mean W, idle streams, stream occupancy = L + idle "
            "(a lane's overlapping streams each count: not the lanes occupied), W = the client's response interval "
            "(transport included: not the server's time), Z = client gap between a stream's turns",
            "| point | records | T s | X req/s | streams | W mean / p50 / p90 | TTFT mean / p50 / p90 | "
            "decode mean | Z mean / p50 / p90 (n) | L in flight | idle | stream occupancy | W / (W + Z) |",
            "|" + "---|" * 13]
    f = lambda v, fmt=".2f": "-" if v is None else format(v, fmt)  # noqa: E731
    for p in points:
        lp = p.get("loop")
        if not lp or not lp.get("records"):
            continue
        w, t, z = lp["w_s"], lp["ttft_s"], lp["gap_s"]
        rows.append(f"| {p['name']} | {lp['records']:,} | {lp['window_s']:.1f} | {lp['rate_per_s']:.3f} | {lp['streams']:,} | "
                    f"{f(w['mean'])} / {f(w['p50'])} / {f(w['p90'])} | {f(t['mean'])} / {f(t['p50'])} / {f(t['p90'])} | "
                    f"{f(lp['decode_s']['mean'])} | {f(z['mean'])} / {f(z['p50'])} / {f(z['p90'])} ({z['n']:,}) | "
                    f"{lp['in_flight']:.1f} | {lp['idle']:.1f} | {lp['stream_occupancy']:.1f} | "
                    f"{f(lp['response_share_of_cycle'], '.3f')} |")
    return "\n".join(rows)


def markdown_requests(points: list[dict], pairs: dict | None) -> str:
    rows = ["| point | --extra-inputs | scenario injections |", "|---|---|---|"]
    for p in points:
        st = p["settings"]
        extra = " ".join(st["extra_inputs"]) if st["extra_inputs"] else "none"
        rows.append(f"| {p['name']} | `{extra}` | {'; '.join(st['scenario']) or 'none logged'} |")
    rows += ["", "| point | phase | records | with metrics | cancelled | mean ISL | mean OSL | mean reasoning | "
             "reasoning / OSL | OSL = max_tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
    for p in points:
        for name, ph in sorted(p["phases"].items()):
            f = lambda v, fmt: "-" if v is None else format(v, fmt)
            rows.append(f"| {p['name']} | {name} | {ph['records']:,} | {ph['with_metrics']:,} | {ph['cancelled']:,} | "
                        f"{f(ph['isl_mean'], ',.1f')} | {f(ph['osl_mean'], ',.2f')} | {f(ph['reasoning_mean'], ',.2f')} | "
                        f"{f(ph['reasoning_share'], '.3f')} | {ph['osl_fixed']:,} of {ph['osl_checked']:,} |")
    if pairs is not None:
        pr = pairs
        rows += ["", f"Same trace turns ({points[0]['name']} = A, {points[1]['name']} = B): {pr['common']:,} keys "
                 f"(A {pr['keys_a']:,}, B {pr['keys_b']:,}); ISL B - A mean {pr['isl_diff_mean']:+.3f}, "
                 f"min {pr['isl_diff_min']:+g}, max {pr['isl_diff_max']:+g}, within +-{pr['isl_within_tokens']} tokens "
                 f"{pr['isl_within']:,} ({pr['isl_within'] / pr['common']:.4f}); most common differences "
                 + ", ".join(f"{d:+g}: {c:,}" for d, c in pr["isl_diff_top"])
                 + f"; OSL equal {pr['osl_equal']:,} of {pr['common']:,}, mean OSL {pr['osl_mean']:,.2f}; mean "
                 f"reasoning tokens A {pr['reasoning_mean_a']:,.2f}, B {pr['reasoning_mean_b']:,.2f}"]
    return "\n".join(rows)


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:+.1f}%"


def markdown_validate(v: dict) -> str:
    lines = [f"cut {v['cut_s']:g} s, estimator {v['estimator']} (calibrated: leave one configuration out)", "",
             "| C | GPUs | point | configuration | full total | full output | full P90 | pred total | pred output | "
             "pred P90 | err total | err output | err P90 |", "|" + "---|" * 13]
    for r in sorted(v["rows"], key=lambda r: (r["conc"], r["config"] or "", r["name"])):
        if r["prediction"] is None:
            lines.append(f"| {r['conc']} | - | {r['name']} | {r['config']} | no other configuration at this "
                         "concurrency |" + " |" * 8)
            continue
        f, p, e = r["full"], r["prediction"], r["error"]
        lines.append(f"| {r['conc']} | {r['gpus']} | {r['name']} | {r['config']} | {f['total']:,.1f} | "
                     f"{f['output']:,.2f} | {f['p90']:.2f} | {p['total']:,.1f} | {p['output']:,.2f} | {p['p90']:.2f} | "
                     f"{pct(e['total'])} | {pct(e['output'])} | {pct(e['p90'])} |")
    lines += ["", "| C | metric | n | mean abs error | bias | worst |", "|---|---|---|---|---|---|"]
    for conc, summary in [*v["summary_by_concurrency"].items(), *v["summary_by_band"].items(), ("all", v["summary"])]:
        for m in METRICS:
            s = summary[m]
            if s["n"]:
                lines.append(f"| {conc} | {LABELS[m]} | {s['n']} | {100 * s['mean_abs']:.1f}% | {pct(s['bias'])} | "
                             f"{pct(s['worst'])} |")
    rk = v["ranking"]
    source = "steady estimate" if v["estimator"].endswith("steady") else "plain cut"
    lines += ["", f"ranking ({source}): {rk['all'][0]}/{rk['all'][1]} pairs ordered as the full values; "
              f"{rk['resolved'][0]}/{rk['resolved'][1]} of the pairs whose full values differ by more than "
              f"{100 * v['resolve']:g}%"]
    for band, r in v["ranking_by_band"].items():
        lines.append(f"- C={band}: {r['all'][0]}/{r['all'][1]} pairs; {r['resolved'][0]}/{r['resolved'][1]} resolved")
    for x in rk["misordered"]:
        lines.append(f"- misordered C={x['conc']} {LABELS[x['metric']]}: {x['a']} / {x['b']} full "
                     f"{x['full_a_over_b']:.3f}, cut {x['cut_a_over_b']:.3f}")
    if v.get("repeatability"):
        lines += ["", f"repeatability (max / min - 1 over the repetitions of one configuration; {source} beside "
                  "the full values)", "", "| C | configuration | n | " + " | ".join(
                      f"{LABELS[m]} probe / full" for m in METRICS) + " |", "|" + "---|" * (3 + len(METRICS))]
        for r in v["repeatability"]:
            lines.append(f"| {r['conc']} | {r['config']} | {r['n']} | " + " | ".join(
                f"{100 * r['probe'][m]:.1f}% / {100 * r['full'][m]:.1f}%" for m in METRICS) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inferencex", help="InferenceX's inferencex-e2e directory (default $INFERENCEX_E2E)")
    ap.add_argument("--json", type=Path, help="write the result here")
    sub = ap.add_subparsers(dest="mode", required=True)
    v = sub.add_parser("verify")
    v.add_argument("points", nargs="+")
    c = sub.add_parser("cut")
    c.add_argument("--cut-s", type=float, action="append")
    c.add_argument("points", nargs="+")
    cal = sub.add_parser("calibrate")
    cal.add_argument("--cut-s", type=float, default=DEFAULT_CUT_S)
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument("points", nargs="+", metavar="CONFIG=POINT")
    bi = sub.add_parser("bias")
    bi.add_argument("--cut-s", type=float, default=DEFAULT_CUT_S)
    bi.add_argument("--ramp-s", type=float, default=600.0)
    bi.add_argument("points", nargs="+")
    pr = sub.add_parser("predict")
    pr.add_argument("--calibration", type=Path, required=True)
    pr.add_argument("--cross-warmup", action="store_true",
                    help="predict a probe whose warmup kind is not the calibration's (WARMUP_RULE), with a warning; "
                    "only for a family whose pair check passed")
    pr.add_argument("points", nargs="+")
    pa = sub.add_parser("pair")
    pa.add_argument("--cut-s", type=float, default=DEFAULT_CUT_S)
    pa.add_argument("--tolerance", action="append", default=[], metavar="METRIC=FRACTION",
                    help=f"|probe cut / full point's cut - 1| <= FRACTION for METRIC ({', '.join(METRICS)}); exit 1 "
                    "when one fails (repeatable)")
    pa.add_argument("full", metavar="FULL")
    pa.add_argument("probe", metavar="PROBE")
    va = sub.add_parser("validate")
    va.add_argument("--cut-s", type=float, default=DEFAULT_CUT_S)
    va.add_argument("--resolve", type=float, default=DEFAULT_RESOLVE)
    va.add_argument("--estimator", choices=ESTIMATORS, default="calibrated-cut",
                    help="the probe (calibrated-cut, default) or a candidate it was judged against")
    va.add_argument("--ramp-s", type=float, default=600.0, help="steady estimators: the ramp left as measured")
    va.add_argument("--band", action="append", default=[], metavar="LO:HI",
                    help="also summarize the points with LO <= C <= HI (repeatable)")
    va.add_argument("points", nargs="+", metavar="CONFIG=POINT")
    se = sub.add_parser("settle")
    se.add_argument("--bin-s", type=float, default=DEFAULT_BIN_S)
    se.add_argument("--band", type=float, default=DEFAULT_BAND, help="settled = within this fraction of the hour")
    se.add_argument("--horizon-s", type=float, default=DEFAULT_HORIZON_S)
    se.add_argument("--windows-out", type=Path, help="write each bin as NAME=START,END (UTC), one per line, for "
                    "batch_log.py pressure / dp-spread --window (TokenSpeed and SGLang server state per bin)")
    se.add_argument("points", nargs="+")
    wi = sub.add_parser("window")
    wi.add_argument("--start-s", type=float, default=0.0)
    wi.add_argument("--t-s", type=float, default=DEFAULT_CUT_S)
    wi.add_argument("--rule", choices=WINDOW_RULES, default="issued")
    wi.add_argument("points", nargs="+")
    ws = sub.add_parser("windows")
    ws.add_argument("--t-s", default=",".join(f"{t:g}" for t in DEFAULT_WINDOW_T), metavar="T[,T...]")
    ws.add_argument("--step-s", type=float, default=DEFAULT_BIN_S)
    ws.add_argument("--horizon-s", type=float, default=DEFAULT_HORIZON_S)
    ws.add_argument("--min-start-s", type=float, default=0.0, help="first start (< 0: inside the warmup)")
    ws.add_argument("--rule", choices=WINDOW_RULES, default="issued")
    ws.add_argument("--within", default="0.03,0.05", metavar="F[,F...]",
                    help="bands of the shortest adequate window (worst |error| <= F)")
    ws.add_argument("--resolve", type=float, default=DEFAULT_RESOLVE)
    ws.add_argument("--starts-table", metavar="S[,S...]",
                    help="also tabulate the fixed windows starting at these s per regime, T and metric (starts_table)")
    ws.add_argument("--point-rows", metavar="S:T[,S:T...]",
                    help="also print each point's errors for these windows (markdown_point_rows)")
    ws.add_argument("--calibrate-by", choices=CALIBRATE_BY, default="concurrency",
                    help="the calibrated error's ratios: the other configurations' points at the same concurrency "
                    "(default, as validate) or of the same --regime")
    ws.add_argument("--regime", action="append", default=[], metavar="LABEL=NAME[,NAME...]",
                    help="summarize these points (by point name) as one regime (repeatable)")
    ws.add_argument("points", nargs="+", metavar="CONFIG=POINT")
    po = sub.add_parser("points")
    po.add_argument("--min-profile-s", type=float, default=FULL_PROFILE_S,
                    help="the shortest profile (duration_seconds) listed (default %(default)g: full points)")
    po.add_argument("--paths", action="store_true", help="print only the aggregates, one per line")
    po.add_argument("roots", nargs="+", metavar="ROOT")
    es = sub.add_parser("estimate", help="the recipe: a short probe's estimate of the hour with its regime's band")
    es.add_argument("--probe", required=True, metavar="[CONFIG=]PROBE",
                    help="the probe: standard warmup, profile D s (--client-duration NAME=D)")
    es.add_argument("--probe-regime", metavar="LABEL", help="the probe's regime, the band's (default: all points pooled)")
    es.add_argument("--window", metavar="S:T", help="the window [S, S + T] (default [0, T], the longest T of the "
                    "evidence that the probe's profile covers)")
    es.add_argument("--calibrate-by", choices=CALIBRATIONS, default="concurrency")
    es.add_argument("--regime", action="append", default=[], metavar="LABEL=NAME[,NAME...]",
                    help="the full points' regimes, by point name (repeatable)")
    es.add_argument("--evidence", type=Path, required=True,
                    help="an evidence mode's JSON: the full points the band is stated from")
    es.add_argument("points", nargs="*", metavar="CONFIG=FULL_POINT", help="full points that calibrate the probe")
    ab_ = sub.add_parser("ab", help="two configurations over one window, against the regime's resolution limit")
    ab_.add_argument("--window", metavar="S:T")
    ab_.add_argument("--regime", metavar="LABEL", help="the regime of the comparison (default: all points pooled)")
    ab_.add_argument("--evidence", type=Path, required=True,
                     help="an evidence mode's JSON: the full points the resolution limit is stated from")
    ab_.add_argument("a", metavar="[CONFIG=]A")
    ab_.add_argument("b", metavar="[CONFIG=]B")
    ev = sub.add_parser("evidence", help="full points as the recipe's evidence (no point: --evidence FILE's tables)")
    ev.add_argument("--keys", default=",".join(RECIPE_KEYS), metavar="S:T[,S:T...]")
    ev.add_argument("--regime", action="append", default=[], metavar="LABEL=NAME[,NAME...]")
    ev.add_argument("--provenance", default="", help="where the points come from, kept in the evidence")
    ev.add_argument("--evidence", type=Path, help="with no point: an evidence mode's JSON whose tables to print")
    ev.add_argument("points", nargs="*", metavar="CONFIG=FULL_POINT")
    rq = sub.add_parser("requests", help="what the client sent and got per point; two points: the same trace turns")
    rq.add_argument("--pair-key", default="conversation_id,turn_index",
                    help="metadata fields naming one trace turn (default %(default)s)")
    rq.add_argument("--loop", action="store_true", help="also the closed-loop accounting of each point (LOOP_RULE: rate, "
                    "the client's response interval, in flight, the client's gaps between a stream's turns, stream "
                    "occupancy)")
    rq.add_argument("points", nargs="+", metavar="POINT")
    args = ap.parse_args(argv)
    status = 0
    if args.mode == "points":
        result = find_points(args.roots, args.min_profile_s)
        if args.paths:
            print("".join(f"{r['aggregate']}\n" for r in result), end="")
        else:
            print("| C | GPUs | framework | TP | EP | DP attention | KV offload | profile s | total tok/s/GPU | "
                  "output tok/s/GPU | copies | export SHA-256 | name | aggregate |")
            print("|" + "---|" * 14)
            for r in result:
                print(f"| {r['conc']} | {r['gpus']} | {r['framework']} | {r['tp']} | {r['ep']} | {r['dp_attention']} | "
                      f"{r['kv_offloading']} | {r['duration_s']:.0f} | {r['total']:,.1f} | {r['output']:,.2f} | "
                      f"{1 + len(r['copies'])} | {r['export_sha256']} | {r['name']} | {r['aggregate']} |")
        if args.json:
            args.json.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        return 0
    if args.mode == "requests":
        if len(args.points) > 2:
            raise SystemExit("requests: give one or two points")
        key = tuple(k for k in args.pair_key.split(",") if k)
        points = []
        for text in args.points:
            p = parse_point(text, False)
            export = Path(p["export"])
            content = request_content(export, key if len(args.points) == 2 else None)
            points.append({"name": p["name"], "aggregate": p["aggregate"], "export": str(export),
                           "settings": request_settings(export), "phases": content["phases"],
                           "_pairs": content["pairs"], **({"loop": loop_accounting(export)} if args.loop else {})})
        pairs = request_pairs(points[0]["_pairs"], points[1]["_pairs"]) if len(points) == 2 else None
        for p in points:
            del p["_pairs"]
        print(markdown_requests(points, pairs) + (markdown_loop(points) if args.loop else ""))
        if args.json:
            args.json.write_text(json.dumps({"rule": REQUESTS_RULE, "points": points, "pairs": pairs}, indent=1,
                                            sort_keys=True, default=str) + "\n")
        return 0
    ix = import_infx(infx_path(args.inferencex))
    if args.mode == "verify":
        result = [verify(ix, parse_point(p, False)) for p in args.points]
        for r in result:
            print(f"{'equal' if r['equal'] else 'DIFFER ' + ','.join(r['differ'])} C={r['conc']} "
                  f"requests={r['requests']} total/GPU {r['recomputed']['per_gpu_total_tput_tps']} "
                  f"p90_itl {r['recomputed']['p90_itl']} {r['aggregate_path'] if 'aggregate_path' in r else r['name']}")
        status = 0 if all(r["equal"] for r in result) else 1
    elif args.mode == "cut":
        cuts = args.cut_s or [DEFAULT_CUT_S]
        result = [load_point(ix, parse_point(p, False), cuts) for p in args.points]
        for r in result:
            r["warmup"] = warmup_span(r["export"])
            print(f"{r['name']} C={r['conc']} GPUs={r['gpus']} warmup {r['warmup_kind']['kind']} "
                  f"{r['warmup']['records']} records "
                  f"{r['warmup']['span_s'] or 0:.0f} s")
            for key, row in [("full", r["full"]), *[(f"cut {k} s", x) for k, x in r["cuts"].items()]]:
                print(f"  {key:>10}: requests {row['requests']} duration {row['duration_s']:.1f} s total "
                      f"{row['total']:,.1f} output {row['output']:,.2f} P90 {row['p90']:.2f} median {row['median']:.2f}")
    elif args.mode == "settle":
        result = []
        names = []
        for text in args.points:
            p = load_full(ix, parse_point(text, False))
            s = settle(ix, p, args.bin_s, args.band, args.horizon_s)
            result.append(s)
            print(markdown_settle(s))
            for b in s["bins"]:
                names.append(f"{p['name']}:{'w' if b['start_s'] < 0 else 'p'}{b['start_s']:+.0f}="
                             f"{b['window']['t0_utc']},{b['window']['cut_end_utc']}")
        if args.windows_out:
            args.windows_out.write_text("".join(n + "\n" for n in names))
        if len(result) > 1:
            print(markdown_settle_summary(result), end="")
    elif args.mode == "window":
        result = []
        for text in args.points:
            p = load_full(ix, parse_point(text, False))
            w = window_metrics(ix, p["records"], p["warm"], p["gpus"], p["t0_ns"], args.start_s, args.t_s, args.rule)
            result.append({"name": p["name"], "conc": p["conc"], "gpus": p["gpus"], "start_s": args.start_s,
                           "t_s": args.t_s, "rule": WINDOW_RULE[args.rule], "window": w, "hour": p["hour"],
                           "window_utc": cut_window(p["t0_ns"] + round(args.start_s * 1e9), args.t_s)})
            print(f"{p['name']} C={p['conc']} GPUs={p['gpus']} window [{args.start_s:g}, {args.start_s + args.t_s:g}] s "
                  f"({args.rule}): " + ("no records" if w is None else " ".join(
                      f"{m} {w[m]:,.2f} ({pct(w[m] / p['hour'][m] - 1)})" for m in METRICS if w.get(m) is not None)))
    elif args.mode == "windows":
        t_list = [float(x) for x in args.t_s.split(",")]
        regimes = {}
        for item in args.regime:
            label, sep, members = item.partition("=")
            if not sep or not label or not members:
                raise SystemExit(f"--regime {item}: LABEL=NAME[,NAME...]")
            regimes[label] = members.split(",")
        points, grids = [], {}
        for text in args.points:
            p = load_full(ix, parse_point(text, True))
            grids[p["name"]] = window_grid(ix, p, t_list, args.step_s, args.horizon_s, args.min_start_s, args.rule)
            p.pop("records"), p.pop("warm")
            points.append(p)
        result = windows_validate(points, grids, regimes, [float(x) for x in args.within.split(",")], args.resolve,
                                  args.rule, args.calibrate_by)
        print(markdown_windows(result), end="")
        if args.starts_table:
            result["starts_table"] = starts_table(result, [float(x) for x in args.starts_table.split(",")])
            print("\n" + markdown_starts(result["starts_table"]), end="")
        if args.point_rows:
            print("\n" + markdown_point_rows(result, args.point_rows.split(",")), end="")
    elif args.mode == "calibrate":
        points = [load_point(ix, parse_point(p, True), [args.cut_s]) for p in args.points]
        kind = one_warmup_kind(points, "calibrate")
        result = {"schema_version": 1, "cut_s": args.cut_s, "rule": CUT_RULE, "warmup_kind": kind,
                  "warmup_rule": WARMUP_RULE, "by_concurrency": ratio_table(points, f"{args.cut_s:g}"),
                  "points": [{k: p[k] for k in ("name", "config", "aggregate", "export", "conc", "gpus", "full",
                                                "warmup_kind")} for p in points]}
        args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
        for conc, row in sorted(result["by_concurrency"].items(), key=lambda kv: int(kv[0])):
            print(f"C={conc}: ratio " + " ".join(f"{m} {row['ratio'][m]:.4f}" for m in METRICS)
                  + f" over {len(row['points'])} points (warmup {kind})")
    elif args.mode == "bias":
        result = []
        print("| point | C | total ramp / steady / rest | output ramp / steady / rest | P90 intvty by start ramp / "
              "steady / rest | in flight at cut (requests, tokens / cut's) | mean ISL cut / full | mean OSL cut / full |")
        print("|" + "---|" * 8)
        for text in args.points:
            point = parse_point(text, False)
            agg = json.loads(Path(point["aggregate"]).read_text())
            records, _ = ix.load(Path(point["export"]))
            b = {**point, "conc": agg["conc"], **bias(records, agg["num_gpus"], args.cut_s, args.ramp_s)}
            result.append(b)
            r, i = b["rates"], b["p90_intvty_by_start"]
            print(f"| {b['name']} | {b['conc']} | " + " / ".join(f"{r[w]['total']:,.0f}" for w in r) + " | "
                  + " / ".join(f"{r[w]['output']:,.0f}" for w in r) + " | "
                  + " / ".join(f"{i.get(w, float('nan')):.2f}" for w in r) + " | "
                  + f"{b['inflight_at_cut']['requests']}, {100 * b['inflight_at_cut']['tokens_share_of_cut']:.1f}% | "
                  f"{b['mean_isl']['cut']:,.0f} / {b['mean_isl']['full']:,.0f} | "
                  f"{b['mean_osl']['cut']:,.0f} / {b['mean_osl']['full']:,.0f} |")
    elif args.mode == "predict":
        cal = json.loads(args.calibration.read_text())
        key = f"{cal['cut_s']:g}"
        cal_kind = cal.get("warmup_kind", LEGACY_CALIBRATION_WARMUP)
        result = []
        for text in args.points:
            p = load_point(ix, parse_point(text, False), [cal["cut_s"]])
            row = cal["by_concurrency"].get(str(p["conc"]))
            if row is None:
                raise SystemExit(f"{p['name']}: the calibration has no point at C={p['conc']}")
            kind = p["warmup_kind"]["kind"]
            if kind != cal_kind and not args.cross_warmup:
                raise SystemExit(f"{p['name']}: a {kind}-warmup probe on a {cal_kind}-warmup calibration (WARMUP_RULE); "
                                 "calibrate with points of its kind, or give --cross-warmup once its pair check passed")
            pred = predict_one(p["cuts"][key], row, p["gpus"])
            if kind != cal_kind:
                pred["warning"] = "; ".join(filter(None, [pred["warning"], (
                    f"cross-warmup: a {kind}-warmup probe on a {cal_kind}-warmup calibration (--cross-warmup), valid "
                    "only where the pair check of this family passed")]))
            result.append({**{k: p[k] for k in ("name", "aggregate", "export", "conc", "gpus")}, "cut": p["cuts"][key],
                           "ratio": row["ratio"], **pred, "probe_aggregate": p["aggregate_values"],
                           "warmup_kind": kind, "calibration_warmup_kind": cal_kind})
            print(f"{p['name']} C={p['conc']}: cut {cal['cut_s']:g} s " + " ".join(
                f"{m} {p['cuts'][key][m]:,.2f}" for m in METRICS) + " -> predicted full " + " ".join(
                f"{m} {pred['prediction'][m]:,.2f}" for m in METRICS) + f" (speed {pred['speed']:.2f})")
            if pred["warning"]:
                print(f"  warning: {pred['warning']}")
    elif args.mode == "pair":
        key = f"{args.cut_s:g}"
        tolerance = {}
        for item in args.tolerance:
            metric, sep, value = item.partition("=")
            if not sep or metric not in METRICS:
                raise SystemExit(f"--tolerance {item}: METRIC=FRACTION with METRIC one of {', '.join(METRICS)}")
            tolerance[metric] = float(value)
        full, probe = (load_point(ix, parse_point(t, False), [args.cut_s]) for t in (args.full, args.probe))
        result = pair(full, probe, key, tolerance)
        print(f"C={result['conc']} GPUs={result['gpus']} cut {key} s")
        for label, side in (("full point", result["full_point"]), ("probe", result["probe"])):
            w, k = side["warmup"], side["warmup_kind"]
            print(f"  {label:>10} {side['name']}: warmup {k['kind']} ({k['source']}; {w['records']} records, "
                  f"{w['span_s'] or 0:.0f} s) cut " + " ".join(f"{m} {side['cut'][m]:,.2f}" for m in METRICS)
                  + f" window {side['cut_window']['t0_utc']} - {side['cut_window']['cut_end_utc']}")
        print("  probe / full point - 1: " + " ".join(
            f"{m} {pct(d)}" + (f" (tolerance {100 * result['checks'][m]['tolerance']:g}%: "
                              f"{'within' if result['checks'][m]['within'] else 'OUTSIDE'})" if m in result["checks"] else "")
            for m, d in result["difference"].items()))
        status = 0 if result["within"] else 1
    elif args.mode in ("estimate", "ab", "evidence"):
        evidence = load_evidence(args.evidence) if args.mode != "evidence" else None
        regime_of = {}
        for item in args.regime if args.mode != "ab" else []:
            label, sep, members = item.partition("=")
            if not sep or not label or not members:
                raise SystemExit(f"--regime {item}: LABEL=NAME[,NAME...]")
            regime_of.update({n: label for n in members.split(",")})
        if args.mode == "evidence":
            if bool(args.points) == (args.evidence is not None):
                raise SystemExit("evidence: give full points (CONFIG=FULL_POINT...) to build the evidence, or "
                                 "--evidence FILE (an evidence mode's JSON) to print its tables, not both")
            keys = args.keys.split(",")
            points = []
            for text in args.points:
                p = recipe_point(ix, parse_point(text, True), keys)
                p["regime"] = regime_of.get(p["name"], "unassigned")
                points.append(p)
            unique_names(points)
            result = evidence_doc(points, args.provenance) if points else load_evidence(args.evidence)
            print(markdown_bands(result), end="")
        elif args.mode == "estimate":
            keys = [args.window] if args.window else sorted({k for q in evidence["points"] for k in q["windows"]})
            probe = recipe_point(ix, parse_point(args.probe, "=" in args.probe.split("/")[0]), keys)
            key = args.window or default_key(evidence, probe["declared_s"] or probe["profile_s"])
            if key is None:
                raise SystemExit(f"probe {probe['name']}: its profile ({probe['declared_s'] or probe['profile_s']:g} s) "
                                 "is shorter than every window of the evidence")
            fulls = []
            for text in args.points:
                q = recipe_point(ix, parse_point(text, True), [key])
                q["regime"] = regime_of.get(q["name"])
                fulls.append(q)
            unique_names([probe, *fulls])
            result = estimate(probe, fulls, key, args.calibrate_by, args.probe_regime, evidence)
            print(markdown_estimate(result), end="")
        else:
            keys = [args.window] if args.window else sorted({k for q in evidence["points"] for k in q["windows"]})
            sides = [recipe_point(ix, parse_point(t, "=" in t.split("/")[0]), keys) for t in (args.a, args.b)]
            key = args.window or default_key(evidence, min(q["declared_s"] or q["profile_s"] for q in sides))
            if key is None:
                raise SystemExit("ab: a profile is shorter than every window of the evidence")
            result = ab(sides[0], sides[1], key, args.regime, evidence)
            print(markdown_ab(result), end="")
    else:
        key = f"{args.cut_s:g}"
        ramp = args.ramp_s if args.estimator.endswith("steady") else None
        points = [load_point(ix, parse_point(p, True), [args.cut_s], ramp) for p in args.points]
        bands = [tuple(int(x) for x in b.split(":")) for b in args.band]
        result = validate(points, key, args.resolve, bands, args.estimator)
        print(markdown_validate(result), end="")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
