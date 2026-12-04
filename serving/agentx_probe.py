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

Warmup kind (WARMUP_RULE, warmup_kind()): every point carries the warmup its AgentX run had, read from the agentx
argv InferenceX ran (benchmark_command.txt in aiperf/ or result/ beside the aggregate): "standard" (no
--warmup-requests-per-lane: the agentx preset's warmup, InferenceX's scenario), "fast" (--warmup-requests-per-lane 1:
InferenceX's fast mode, manage_server.py --client-fast-warmup) or "per-lane-N"; without that file, from the
aggregate's warmup records per lane (below FAST_PER_LANE_MAX: fast). calibrate and validate refuse points of more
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
WARMUP_RULE = ("the agentx argv InferenceX ran (benchmark_command.txt): no --warmup-requests-per-lane = standard (the "
               "agentx preset's warmup), 1 = fast (InferenceX's fast mode, AIPERF_EXPERIMENTAL_FAST=1), N = per-lane-N; "
               f"without it, warmup records per lane < {FAST_PER_LANE_MAX:g} = fast, else standard")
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
    if per_lane is None:
        return {**out, "kind": "unknown", "source": None}
    return {**out, "kind": "fast" if per_lane < FAST_PER_LANE_MAX else "standard", "source": "warmup records"}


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

    def value(r, key):
        v = (r.get("metrics") or {}).get(key)
        v = v.get("value") if isinstance(v, dict) else v
        return float(v) if isinstance(v, (int, float)) else None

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
    po = sub.add_parser("points")
    po.add_argument("--min-profile-s", type=float, default=FULL_PROFILE_S,
                    help="the shortest profile (duration_seconds) listed (default %(default)g: full points)")
    po.add_argument("--paths", action="store_true", help="print only the aggregates, one per line")
    po.add_argument("roots", nargs="+", metavar="ROOT")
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
