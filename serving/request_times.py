#!/usr/bin/env python3
"""Per-request time to first token, decode time per output token and request time of AIPerf profile exports, split
by answer length, with the session rule (requests per second from request time and the client's pauses).

  request_times.py [--json FILE|-] [--pair A,B]... [--resolve PCTS] [--group A,B[,C...]]...
                   [--effect A1,A2[,...]:B1[,B2,...]]... [--throughput-split A,B[=SPLIT_JSON]]...
                   [--window [LABEL=]START,END]...
                   [--feedback WEKA_JSONL [--feedback-families] [--feedback-grace SEC] [--feedback-idle SEC]]
                   [LABEL=]PROFILE_EXPORT_JSONL_OR_POINT...
  request_times.py --credit-events DIR --credit-db NEW_FILE [--credit-log AIPERF_LOG] EXPORT_OR_POINT
  request_times.py --agentx-replay WEKA_JSONL A=POINT B=POINT [C=POINT D=POINT ...]

--credit-events verifies one AgentX v1 diagnostic launch, including warmup, drain and late returns. Reads the
profile export and its sibling aiperf.log (or logs/aiperf.log), writes coverage JSON to stdout and builds a
new SQLite file. Use lifecycle for one row per (phase_index, credit), exports for line numbers and metadata,
events for the observed edges (data is JSON, content.arrivals_perf_ns replaces deltas), roots for lane reuse,
handoffs for resumed warmup state and branches for child prerequisites. Join turn observations by phase_index,
corr and turn. arm_seq identifies a timer through handle replacements. release_evidence gives event, manager
sequence and, where observed, timer arm, releasing credit or last join condition. NULL means unknown or absent.
A push does not prove export. Only exports.included uses this tool's ordinary profiling filter. For a content
arrival t, wall ns = send.timestamp_ns + (t - send.start_perf_ns). Verify engine IDs separately.

--agentx-replay uses agentx-harness 1.0.14 in a dedicated offline process. For each pair of standard AgentX
points it advances the installed timing manager on a virtual clock. Only one hour supplies each simulation's
response times. The opposite endpoint is used for evaluation. Repeated turns cycle in donor issue order.
Unseen turns use corpus lengths and phase medians. No engine load response is modeled. Output is JSON on
stdout. Run with PYTHONHASHSEED=0. The simulated drain suppresses replies to cancelled credits, so the
harness logs an expected cancellation timeout on stderr.

Each input is an AIPerf profile_export.jsonl (an AgentX point's aiperf/profile_export.jsonl or
result/aiperf_artifacts/profile_export.jsonl), or a kept point's directory (its aiperf/profile_export.jsonl, else
result/aiperf_artifacts/profile_export.jsonl; and its agentic-c*.json InferenceX aggregate, whose
request_metrics.throughput.per_gpu total and output tok/s/GPU the --json record and the pair table carry), with a
label (LABEL=PATH; a bare PATH is labelled by itself). Only profiling-phase records that were not cancelled count,
less failed ones (an error and no request_latency: AIPerf's record of an HTTP error). Printed per input, in the order given:
  == LABEL: N profiling requests over SPAN s (first request start to last end), sessions (x_correlation_id, else
     conversation_id)
  in flight, sampled each second from the first start: mean, p10, p90
  the client's gap from a request's end to its session's next credit and to its next start (mean, p50, p90, n)
  mean request time (request_latency), mean TTFT (time_to_first_token), mean output tokens
  per answer-length bin (output tokens 2-99, 100-299, 300-999, 1000-2999, 3000+; requests with a TTFT): requests and
  their share of all requests, the bin's share of the decode tokens (output tokens - 1), the mean of per-request
  (latency - TTFT) / (tokens - 1) and the pooled decode ms per token, sum(latency - TTFT) / sum(tokens - 1)
  and the pooled decode ms per token over every request with at least 2 output tokens.
This text is byte-identical to the explainer's script (campaign dsv41-mi355-dep8-next, request-time-explainer.md's
requests.py, SHA-256 2f4eb221578994f57cb37301745a7ad515994e01c3bf4d0ef770544cbda3ed69) run on the same two inputs as
`request_times.py vLLM=A TS=B`.

--json FILE (or - for stdout, then without the text) also writes, per input, those numbers and: the bins with their
token share and pooled ms per token (and the 1000+ bins pooled), the requests per second measured (requests / span),
and the session rule (SESSION_RULE): busy sessions = (sum of request times + sum of in-session gaps) / span, pause per
request = sum of gaps / requests, cycle = mean request time + pause per request; requests per second = busy sessions /
cycle, so between two hours with the same busy sessions the rate ratio is the inverse cycle ratio. The closed-loop accounting of agentx_probe.py requests --loop (LOOP_RULE) is the same idea over every
phase's records; this tool keeps the explainer's definitions.

--pair A,B (labels of two inputs, repeatable; e.g. two hours of one build) prints after the text, per metric (PAIR_METRICS:
throughput per GPU, mean request time, mean TTFT, pooled decode ms per token, the 1000+ bins' pooled ms per token,
requests per second), A, B, B - A and (B - A) / A; then the run-to-run spread of pooled decode ms per token
(SPREAD_RULE): per pair r = (B - A) / mean(A, B), s = sqrt(mean over pairs of r^2 / 2) (one hour's standard deviation;
a pair's difference has variance 2 s^2), and the hours per side that resolve a difference d, (s/d)^2, and at two
standard errors, 8 (s/d)^2, for each d of --resolve (percent, default 1,2,5). --json carries the same as "pairs" and
"spread".

--group A,B[,C...] (labels of two or more inputs, repeatable; e.g. a build's repeated hours) prints after the pairs, per
metric (GROUP_METRICS: PAIR_METRICS and, from a kept point's aggregate, P90 interactivity and TTFT p50 and p90), each
input's value and their mean, sample sd, min, max, range, sd / mean and range / mean (GROUP_RULE). The --json record
carries the aggregate's ttft_p50_s, ttft_p90_s and intvty_p90 per point input, and the tables as "groups".

--effect A1,A2[,...]:B1[,B2,...] (two groups of input labels, A of two or more, B of one or more, repeatable; e.g.
hours without and with a server option, or a configuration's pooled repeats and one side) prints after the groups,
per metric (GROUP_METRICS), the effect of B against A (EFFECT_RULE): each group's mean and sample sd (B's "-" when
it is one input), the difference of means B - A and (B - A) / mean(A), the pooled within-group sd s_p (one hour's
sd, from both groups, nA + nB - 2 degrees of freedom; with one B input, A's sd alone, nA - 1 degrees of freedom), the
standard error of the difference s_p sqrt(1/nA + 1/nB) (one B: s_p sqrt(1/nA + 1)), the difference in standard
errors (t) and the degrees of freedom; and for pooled decode ms per token the relative one-hour spread
s = s_p / mean(A) with the hours per side that resolve each d of --resolve, (s/d)^2 and 8 (s/d)^2 (SPREAD_RULE's
convention). --json carries them as "effects".

--throughput-split A,B[=SPLIT_JSON] (repeatable) prints B's total tok/s/GPU over A's as factors whose logarithms add
up to the ratio's: busy sessions, the cycle's TTFT, decode and pause, tokens a request (prompt, output) and the
aggregate against the client (THROUGHPUT_SPLIT_RULE); SPLIT_JSON, B's itl-budget chunk_split against A, splits the
decode factor by the ITL split's terms. --json carries "throughput_splits" and each input's "throughput_terms".

--steer A,B (repeatable) [--steer-fit A,B,C...] [--steer-price LABEL=NAME:MS,...]: the steering chain as a model
(STEER_RULE): B's total tok/s/GPU from its pooled decode ms per output token and TTFT through the session rule, with A's
workload terms held (open loop) and with the --steer-fit runs' terms as lines in the cycle (closed loop, and leave-one-
out), each with its error against B's measured total; --steer-price prices pieces of ms per output token at a run in
total tok/s/GPU both ways. --json carries "steer".

--feedback-families adds a donor-only alternative to --feedback. One start anchors each family. First turns use
relative trace times, continuations use trace pauses and all pending timers advance together after family idle.
Only donor successes on roots and direct children are available. This tests timing and selection on that list, without generating new work,
recycling lanes or enforcing joins. Windows integrate successful request intervals by sending quarter and drain.

--window [LABEL=]START,END (UTC, ISO 8601 with or without a Z, e.g. a probe window line of a point's windows-*.txt;
repeatable: LABEL= for one input, without it for every input that has none of its own) keeps an input's profiling
requests that END inside [START, END] (WINDOW_RULE), so an hour's first 2,400 s of profile reads as a probe-length
repeat. Every figure is then over those requests (the span from their first start to their last end), and a kept
point's aggregate figures (total and output tok/s/GPU, P90 interactivity, TTFT p50 and p90) are recomputed over them
by InferenceX's formulas with the aggregate's num_gpus, in place of the whole profile's. The --json record carries
the window and the requests it left out.
"""
import math
import argparse
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

DECODING_IN_FLIGHT_RULE = ("time-averaged requests after their first token, sum over requests of (request_latency - "
                           "TTFT) / span: the decode rows a server carries summed over its DP ranks, client-side; "
                           "before_first_token_mean likewise sum of TTFT / span (queued or in prefill); --json only")
SESSION_RULE = ("busy sessions = (sum of request times + sum of in-session gaps end->next start) / span; pause per "
                "request = sum of those gaps / requests; cycle = mean request time + pause per request; requests per "
                "second = busy sessions / cycle (on one hour this is requests / span exactly); between two hours that "
                "keep the same busy sessions the requests per second scale as the inverse of their cycles")
BUCKETS = [(2, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 10**9)]


_PROFILE_SEND = re.compile(r"PhaseRecordsStats\(phase=CreditPhase.PROFILING, .*?\bstart_ns=(\d+), sent_end_ns=(\d+)")
PROFILE_BOUNDS = re.compile(_PROFILE_SEND.pattern + r", requests_end_ns=(\d+)")


def _profile_included(record):
    metadata = record["metadata"]
    if metadata.get("benchmark_phase") != "profiling" or metadata.get("was_cancelled"):
        return False
    return not record.get("error") or (record["metrics"].get("request_latency") or {}).get("value") is not None


def load(path, *, warm=None, families=False, events=None):
    """The profiling, not-cancelled records of an AIPerf profile_export.jsonl (the explainer's load()), less the
    failed ones: a record with an error and no request_latency (an HTTP error from the server) has no times."""
    rows = []
    for line in open(path):
        r = json.loads(line); m = r["metadata"]; x = r["metrics"]
        g = lambda k: (x.get(k) or {}).get("value")  # noqa: E731
        if events is not None:
            events.append(dict(phase=m["benchmark_phase"], key=(m["conversation_id"], m["turn_index"]),
                               root=m["root_correlation_id"], sess=m["x_correlation_id"],
                               credit=m["credit_issued_ns"], start=m["request_start_ns"], end=m["request_end_ns"],
                               cancelled=m.get("was_cancelled"), error=bool(r.get("error")),
                               error_type=(r.get("error") or {}).get("type") if isinstance(r.get("error"), dict) else None,
                               source=(m["source_trace_id"], m["source_outer_idx"], m.get("source_inner_idx")),
                               isl=g("input_sequence_length"), osl=g("output_sequence_length"),
                               itl=g("inter_token_latency"), ttft=g("time_to_first_token")))
        if warm is not None:
            source = (m["source_trace_id"], m["source_outer_idx"], m.get("source_inner_idx"))
            if m.get("benchmark_phase") == "warmup":
                warm[m["root_correlation_id"]].append(source)
            if m.get("benchmark_phase") == "profiling" and r.get("error"):
                continue
        if not _profile_included(r):
            continue
        rows.append(dict(sess=m.get("x_correlation_id") or m.get("conversation_id"), turn=m.get("turn_index"),
                         start=m["request_start_ns"], end=m["request_end_ns"], credit=m["credit_issued_ns"],
                         ttft=g("time_to_first_token"), lat=g("request_latency"), osl=g("output_sequence_length"),
                         isl=g("input_sequence_length"), itl=g("inter_token_latency")))
        if warm is not None:
            rows[-1].update(source=source, root=m["root_correlation_id"], conversation=m["conversation_id"])
            if families:
                root = m["root_correlation_id"]
                child = m["x_correlation_id"] != root
                if m["agent_depth"] != int(child) or (child and m["parent_correlation_id"] != root):
                    raise ValueError("family windows need roots and direct children only")
    return rows


def summarize(label, rows, out=print):
    """The explainer's per-input text through out(), and the --json record of it."""
    rec = {"label": label}
    t0 = min(r["start"] for r in rows); t1 = max(r["end"] for r in rows)
    span = (t1 - t0) / 1e9
    sessions = len(set(r['sess'] for r in rows))
    out(f"== {label}: {len(rows)} profiling requests over {span:.0f} s, sessions {sessions}")
    rec.update(requests=len(rows), span_s=span, sessions=sessions)
    # in-flight requests, sampled every second
    ev = sorted([(r["start"], 1) for r in rows] + [(r["end"], -1) for r in rows])
    cur = 0; samples = []; nxt = t0; i = 0
    while nxt < t1:
        while i < len(ev) and ev[i][0] <= nxt:
            cur += ev[i][1]; i += 1
        samples.append(cur); nxt += 1_000_000_000
    out(f"   in flight (sampled each s): mean {st.mean(samples):.0f}, p10 {sorted(samples)[len(samples)//10]}, "
        f"p90 {sorted(samples)[9*len(samples)//10]}")
    rec["in_flight"] = {"mean": st.mean(samples), "p10": sorted(samples)[len(samples) // 10],
                        "p90": sorted(samples)[9 * len(samples) // 10]}
    # --json only (the text stays the explainer's): DECODING_IN_FLIGHT_RULE
    dec = [(r["lat"] - r["ttft"]) / 1e3 for r in rows if r["ttft"] is not None and r["lat"] is not None]
    pre = [r["ttft"] / 1e3 for r in rows if r["ttft"] is not None]
    rec["decoding_in_flight"] = {"rule": DECODING_IN_FLIGHT_RULE, "mean": sum(dec) / span if span > 0 else None,
                                 "before_first_token_mean": sum(pre) / span if span > 0 else None,
                                 "requests": len(dec)}
    # client-side gap between a session's request end and its next request start
    by = defaultdict(list)
    for r in rows: by[r["sess"]].append(r)  # noqa: E701
    gaps = []; credit_gaps = []
    for s, rs in by.items():
        rs.sort(key=lambda r: r["start"])
        for a, b in zip(rs, rs[1:]):
            gaps.append((b["start"] - a["end"]) / 1e9)
            credit_gaps.append((b["credit"] - a["end"]) / 1e9)
    gaps.sort(); credit_gaps.sort()
    out(f"   gap end->next credit: mean {st.mean(credit_gaps):.2f} s, p50 {credit_gaps[len(credit_gaps)//2]:.2f}")
    out(f"   gap end->next start in a session: mean {st.mean(gaps):.2f} s, p50 {gaps[len(gaps)//2]:.2f}, "
        f"p90 {gaps[9*len(gaps)//10]:.2f}, n {len(gaps)}")
    rec["gap_credit_s"] = {"mean": st.mean(credit_gaps), "p50": credit_gaps[len(credit_gaps) // 2]}
    rec["gap_start_s"] = {"mean": st.mean(gaps), "p50": gaps[len(gaps) // 2], "p90": gaps[9 * len(gaps) // 10],
                          "n": len(gaps)}
    lat = [r["lat"] / 1e3 for r in rows]; ttft = [r["ttft"] / 1e3 for r in rows if r["ttft"] is not None]
    osl = [r["osl"] for r in rows]
    out(f"   request time mean {st.mean(lat):.2f} s, ttft mean {st.mean(ttft):.2f} s, output tokens mean {st.mean(osl):.1f}")
    rec.update(request_time_mean_s=st.mean(lat), ttft_mean_s=st.mean(ttft), output_tokens_mean=st.mean(osl))
    # decode time per token by output-length bucket
    tot_dec = tot_tok = 0
    dec_rows = [r for r in rows if r["osl"] and r["osl"] > 1 and r["ttft"] is not None]
    all_tok = sum(r["osl"] - 1 for r in dec_rows)
    bins = []
    for lo, hi in BUCKETS:
        sel = [r for r in rows if r["osl"] and lo <= r["osl"] < hi and r["ttft"] is not None]
        if not sel: continue  # noqa: E701
        dec = sum((r["lat"] - r["ttft"]) for r in sel); tok = sum(r["osl"] - 1 for r in sel)
        per_req = st.mean([(r["lat"] - r["ttft"]) / (r["osl"] - 1) for r in sel])
        tot_dec += dec; tot_tok += tok
        out(f"   outputs {lo:>5}-{hi if hi < 10**9 else 'max':>5}: {len(sel):6d} requests ({100*len(sel)/len(rows):4.1f} %), "
            f"{100*tok/all_tok:4.1f} % of tokens, "
            f"mean per-request ITL {per_req:5.1f} ms, decode ms per token (pooled) {dec/tok:5.1f}")
        bins.append({"lo": lo, "hi": hi if hi < 10**9 else None, "requests": len(sel),
                     "request_share": len(sel) / len(rows), "token_share": tok / all_tok,
                     "mean_per_request_itl_ms": per_req, "pooled_ms_per_token": dec / tok,
                     "decode_ms": dec, "decode_tokens": tok})
    out(f"   all requests with >= 2 tokens: pooled decode ms per token {tot_dec/tot_tok:.2f}")
    rec["pooled_decode_ms_per_token"] = tot_dec / tot_tok
    rec["bins"] = bins
    big = [b for b in bins if b["lo"] >= 1000]
    if big:
        dec = sum(b["decode_ms"] for b in big); tok = sum(b["decode_tokens"] for b in big)
        rec["bins_1000_plus"] = {"requests": sum(b["requests"] for b in big), "token_share": tok / all_tok,
                                 "pooled_ms_per_token": dec / tok}
    gap_s = sum(gaps)
    busy = (sum(lat) + gap_s) / span
    pause = gap_s / len(rows)
    rec["requests_per_s"] = len(rows) / span
    rec["session_rule"] = {"rule": SESSION_RULE, "busy_sessions": busy, "pause_per_request_s": pause,
                           "cycle_s": st.mean(lat) + pause}
    # --json only: what THROUGHPUT_SPLIT_RULE reads (every term over all rows, so they add up exactly)
    n = len(rows)
    isl = [r["isl"] for r in rows if r["isl"] is not None]
    ttft_part_s = sum((r["ttft"] or 0.0) for r in rows) / 1e3 / n
    rec["throughput_terms"] = {
        "input_tokens_mean": sum(isl) / n, "output_tokens_mean": sum(r["osl"] or 0 for r in rows) / n,
        "rows_with_isl": len(isl), "ttft_part_s": ttft_part_s,
        "decode_part_s": st.mean(lat) - ttft_part_s,
        "decode_tokens_per_request": all_tok / n,
        "pooled_ms_per_token": sum(r["lat"] - r["ttft"] for r in dec_rows) / all_tok if dec_rows else None}
    return rec


SPREAD_RULE = ("per pair r = (B - A) / mean(A, B) of pooled decode ms per output token; s = sqrt(mean over pairs of "
               "r^2 / 2), one hour's standard deviation; hours per side to resolve d: (s/d)^2, and 8 (s/d)^2 for d at "
               "two standard errors of a difference of two means of n hours each")
PAIR_METRICS = (("total tok/s/GPU", "total_tput_per_gpu"), ("output tok/s/GPU", "output_tput_per_gpu"),
                ("mean request time s", "request_time_mean_s"), ("mean TTFT s", "ttft_mean_s"),
                ("pooled decode ms/token", "pooled_decode_ms_per_token"),
                ("1000+ pooled ms/token", ("bins_1000_plus", "pooled_ms_per_token")),
                ("requests/s", "requests_per_s"))


WINDOW_RULE = ("--window START,END keeps an input's profiling requests (not cancelled, not failed) whose request end "
               "lies in [START, END] (UTC); every figure is then over the kept requests, the span from their first "
               "start to their last end, so a window that starts at the profile's start (a probe-length cut of an "
               "hour) reads as that probe; one that starts later also counts the requests carried into it over a span "
               "reaching back to their starts. A point's aggregate figures are recomputed over the kept requests by "
               "InferenceX's formulas (infx/results/agentic request_metrics: total and output tok/s = token sums / "
               "span, per GPU over the aggregate's num_gpus; TTFT p50, p90 and the P90 interactivity 1 / p90 of the "
               "inter-token latency, linearly interpolated percentiles of the values above 0)")


def utc_ns(text):
    """Nanoseconds since the epoch of a UTC ISO 8601 time (a trailing Z, an offset, or none: UTC)."""
    from datetime import datetime, timezone
    t = text.strip()
    if t.endswith("Z"):
        t = t[:-1] + "+00:00"
    dt = datetime.fromisoformat(t)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    td = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return ((td.days * 86400 + td.seconds) * 10**6 + td.microseconds) * 1000


def parse_window(arg):
    """(label or None, start text, end text, start ns, end ns) of a --window [LABEL=]START,END."""
    label, sep, span = arg.rpartition("=")
    if not sep:
        label, span = None, arg
    a, comma, b = span.partition(",")
    if not comma:
        raise ValueError(f"--window {arg}: takes [LABEL=]START,END")
    try:
        s0, s1 = utc_ns(a), utc_ns(b)
    except ValueError:
        raise ValueError(f"--window {arg}: START and END are UTC ISO 8601 times") from None
    if s1 <= s0:
        raise ValueError(f"--window {arg}: END is not after START")
    return label or None, a.strip(), b.strip(), s0, s1


def _percentile(values, p):
    """InferenceX's percentile (infx/results/agentic/common.py): linear interpolation, 0.0 when empty."""
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * (p / 100)
    f = int(k)
    if f + 1 >= len(v):
        return v[f]
    return v[f] + (k - f) * (v[f + 1] - v[f])


def window_aggregate(rows, num_gpus):
    """The aggregate's figures that --json and the tables read, by InferenceX's formulas over rows (WINDOW_RULE)."""
    out = {}
    span = (max(r["end"] for r in rows) - min(r["start"] for r in rows)) / 1e9
    if num_gpus and span > 0:
        tin = sum(int(r["isl"]) for r in rows if r["isl"] is not None)
        tout = sum(int(r["osl"]) for r in rows if r["osl"] is not None)
        out.update(total_tput_per_gpu=(tin + tout) / span / num_gpus, output_tput_per_gpu=tout / span / num_gpus)
    pos = lambda k: [r[k] / 1e3 for r in rows if r[k] is not None and math.isfinite(r[k]) and r[k] > 0]  # noqa: E731
    ttft, itl = pos("ttft"), pos("itl")
    if ttft:
        out.update(ttft_p50_s=_percentile(ttft, 50), ttft_p90_s=_percentile(ttft, 90))
    if itl and _percentile(itl, 90) > 0:
        out["intvty_p90"] = 1.0 / _percentile(itl, 90)
    return out


def point_files(path):
    """(profile export, InferenceX aggregate or None) of a kept point's directory."""
    from pathlib import Path
    d = Path(path)
    for rel in ("aiperf/profile_export.jsonl", "result/aiperf_artifacts/profile_export.jsonl"):
        if (d / rel).is_file():
            agg = sorted(d.glob("agentic-c*.json"))
            # the run directory's acceptance and dataset records sort beside the aggregate (agentic-c1024.dataset.json
            # before agentic-c1024.json: r2-pool-b's KeyError 'request_metrics' on a job's run directory)
            agg = [a for a in agg if not a.name.endswith((".acceptance.json", ".dataset.json"))]
            return str(d / rel), (str(agg[0]) if agg else None)
    raise SystemExit(f"request_times.py: {path}: no aiperf/profile_export.jsonl or result/aiperf_artifacts/profile_export.jsonl")


def _metric(rec, key):
    if isinstance(key, tuple):
        return (rec.get(key[0]) or {}).get(key[1])
    return rec.get(key)


def pairs_and_spread(recs, pairs, resolve):
    """The --pair table and SPREAD_RULE over the pairs (module docstring)."""
    by = {r["label"]: r for r in recs}
    out, rs = [], []
    for a, b in pairs:
        if a not in by or b not in by:
            raise SystemExit(f"request_times.py: --pair {a},{b}: no input labelled {a if a not in by else b}")
        rows = []
        for name, key in PAIR_METRICS:
            va, vb = _metric(by[a], key), _metric(by[b], key)
            if va is None or vb is None:
                continue
            rows.append({"metric": name, "a": va, "b": vb, "diff": vb - va, "rel": (vb - va) / va})
        r = (by[b]["pooled_decode_ms_per_token"] - by[a]["pooled_decode_ms_per_token"]) / (
            (by[a]["pooled_decode_ms_per_token"] + by[b]["pooled_decode_ms_per_token"]) / 2)
        rs.append(r)
        out.append({"a": a, "b": b, "rows": rows, "r_pooled_ms_per_token": r})
    spread = None
    if rs:
        s = math.sqrt(sum(x * x for x in rs) / len(rs) / 2)
        spread = {"rule": SPREAD_RULE, "pairs": len(rs), "s": s,
                  "hours_per_side": [{"d": d / 100, "n": (s / (d / 100)) ** 2, "n_two_se": 8 * (s / (d / 100)) ** 2}
                                     for d in resolve]}
    return out, spread


GROUP_RULE = ("per metric over the group's inputs: n, mean, sample standard deviation sd (n - 1 in the denominator), "
              "min, max, range = max - min, sd / mean and range / mean; with every pair of the group given to --pair, "
              "SPREAD_RULE's s of pooled decode ms per token equals this sd / mean up to the pairs' means")
GROUP_METRICS = PAIR_METRICS + (("P90 interactivity tok/s/user", "intvty_p90"), ("TTFT p50 s", "ttft_p50_s"),
                                ("TTFT p90 s", "ttft_p90_s"))


def group_stats(recs, groups):
    """The --group tables (GROUP_RULE): per group and GROUP_METRICS metric, the spread over the group's inputs."""
    by = {r["label"]: r for r in recs}
    out = []
    for g in groups:
        for x in g:
            if x not in by:
                raise SystemExit(f"request_times.py: --group {','.join(g)}: no input labelled {x}")
        rows = []
        for name, key in GROUP_METRICS:
            vals = [_metric(by[x], key) for x in g]
            if any(v is None for v in vals):
                continue
            mean = st.mean(vals); sd = st.stdev(vals) if len(vals) > 1 else 0.0
            rows.append({"metric": name, "n": len(vals), "values": vals, "mean": mean, "sd": sd, "min": min(vals),
                         "max": max(vals), "range": max(vals) - min(vals), "sd_rel": sd / mean if mean else None,
                         "range_rel": (max(vals) - min(vals)) / mean if mean else None})
        out.append({"labels": list(g), "rule": GROUP_RULE, "rows": rows})
    return out


EFFECT_RULE = ("per metric: mean and sample sd of group A and of group B; effect = mean(B) - mean(A), relative to "
               "mean(A); pooled within-group sd s_p = sqrt(((nA - 1) sdA^2 + (nB - 1) sdB^2) / (nA + nB - 2)), one "
               "hour's sd with nA + nB - 2 degrees of freedom; standard error of the effect s_p sqrt(1/nA + 1/nB); "
               "with one B input (one side against A's pooled repeats, nA >= 2) s_p = sdA with nA - 1 degrees of "
               "freedom and the standard error s_p sqrt(1/nA + 1); "
               "t = effect / standard error; for pooled decode ms per token s = s_p / mean(A) and the hours per side "
               "that resolve d, (s/d)^2 and 8 (s/d)^2")


def effects(recs, contrasts, resolve):
    """The --effect tables (EFFECT_RULE): per contrast (A labels, B labels) and GROUP_METRICS metric."""
    by = {r["label"]: r for r in recs}
    out = []
    for ga, gb in contrasts:
        for x in ga + gb:
            if x not in by:
                raise SystemExit(f"request_times.py: --effect {','.join(ga)}:{','.join(gb)}: no input labelled {x}")
        rows, spread = [], None
        for name, key in GROUP_METRICS:
            va, vb = [_metric(by[x], key) for x in ga], [_metric(by[x], key) for x in gb]
            if any(v is None for v in va + vb):
                continue
            ma, mb = st.mean(va), st.mean(vb)
            if len(vb) == 1:  # one side against A's repeats: A's sd alone, nA - 1 degrees of freedom
                sa, sb = st.stdev(va), None
                df = len(va) - 1
                sp = sa
                se = sp * math.sqrt(1 / len(va) + 1)
            else:
                sa, sb = st.stdev(va), st.stdev(vb)
                df = len(va) + len(vb) - 2
                sp = math.sqrt(((len(va) - 1) * sa * sa + (len(vb) - 1) * sb * sb) / df)
                se = sp * math.sqrt(1 / len(va) + 1 / len(vb))
            rows.append({"metric": name, "a": va, "b": vb, "mean_a": ma, "mean_b": mb, "sd_a": sa, "sd_b": sb,
                         "effect": mb - ma, "effect_rel": (mb - ma) / ma if ma else None, "sd_pooled": sp,
                         "se": se, "se_rel": se / ma if ma else None, "t": (mb - ma) / se if se else None, "df": df})
            if key == "pooled_decode_ms_per_token":
                s = sp / ma
                spread = {"s": s, "df": df, "hours_per_side": [
                    {"d": d / 100, "n": (s / (d / 100)) ** 2, "n_two_se": 8 * (s / (d / 100)) ** 2} for d in resolve]}
        out.append({"a": list(ga), "b": list(gb), "rule": EFFECT_RULE, "rows": rows, "spread": spread})
    return out


THROUGHPUT_SPLIT_RULE = (
    "B's total tok/s/GPU over A's (a kept point's InferenceX aggregate, else the client's own) as a product of factors "
    "whose logarithms add up to the ratio's exactly. Client side, total tok/s/GPU = requests/s x tokens a request / GPUs "
    "and requests/s = busy sessions / cycle (SESSION_RULE, exact on one hour); cycle = TTFT + decode + pause a request "
    "(TTFT and decode over every request: request time = TTFT part + decode part); tokens a request = prompt (ISL) + "
    "output (OSL) means. ln(B/A) = ln(busy ratio) - ln(cycle ratio) + ln(tokens-a-request ratio) + ln(aggregate / client "
    "ratio, the aggregate's own span and GPUs) [+ ln(GPUs A / B)]; ln(cycle ratio) is shared among TTFT, decode and pause "
    "by their differences' shares of the cycle difference, ln(tokens ratio) among prompt and output likewise. With "
    "--throughput-split A,B=SPLIT (an itl-budget --split-json or --out-json holding B's chunk_split against A, B minus A "
    "ms per token), the decode difference is split further: decode part = pooled ms per token P x decode tokens a "
    "request N + rest, so its difference = each split term x N_B (with length_parts' at-equal-work and load parts, sum "
    "model, where present) + (P_B - P_A - the terms' sum) x N_B (the split's pooled ITL against this pooled decode time) "
    "+ P_A x (N_B - N_A) (decode tokens a request) + the rest's difference (requests with no decode tokens); each part "
    "then takes its share of the decode factor. An arithmetic split of two measurements, not a measurement.")


def throughput_split(ra, rb, split=None):
    """B over A by THROUGHPUT_SPLIT_RULE (two summarize records; split: B's chunk_split against A)."""
    ta, tb = ra["throughput_terms"], rb["throughput_terms"]
    sa, sb = ra["session_rule"], rb["session_rule"]
    tpr = lambda t: t["input_tokens_mean"] + t["output_tokens_mean"]  # noqa: E731
    gpus_a, gpus_b = ra.get("num_gpus"), rb.get("num_gpus")
    client = lambda r, t, g: r["requests_per_s"] * tpr(t) / g if g else None  # noqa: E731
    ca, cb = client(ra, ta, gpus_a), client(rb, tb, gpus_b)
    agg_a, agg_b = ra.get("total_tput_per_gpu"), rb.get("total_tput_per_gpu")
    use_agg = agg_a is not None and agg_b is not None and ca and cb
    ratio = (agg_b / agg_a) if use_agg else (rb["requests_per_s"] * tpr(tb)) / (ra["requests_per_s"] * tpr(ta))
    lr = math.log(ratio)
    ln_busy = math.log(sb["busy_sessions"] / sa["busy_sessions"])
    ln_cycle = math.log(sb["cycle_s"] / sa["cycle_s"])
    ln_tpr = math.log(tpr(tb) / tpr(ta))
    ln_agg = math.log((agg_b / cb) / (agg_a / ca)) if use_agg else 0.0
    ln_gpus = math.log(gpus_a / gpus_b) if (use_agg and gpus_a and gpus_b) else 0.0
    dc = sb["cycle_s"] - sa["cycle_s"]
    cyc = {"ttft": tb["ttft_part_s"] - ta["ttft_part_s"], "decode": tb["decode_part_s"] - ta["decode_part_s"],
           "pause": sb["pause_per_request_s"] - sa["pause_per_request_s"]}
    dtok = {"prompt": tb["input_tokens_mean"] - ta["input_tokens_mean"],
            "output": tb["output_tokens_mean"] - ta["output_tokens_mean"]}
    dt = sum(dtok.values())
    factors = [{"factor": "busy sessions", "a": sa["busy_sessions"], "b": sb["busy_sessions"], "ln": ln_busy}]
    for k, v in cyc.items():
        factors.append({"factor": f"cycle: {k}", "a_s": None, "delta_s": v, "ln": -ln_cycle * v / dc if dc else 0.0})
    for k, v in dtok.items():
        factors.append({"factor": f"tokens a request: {k}", "delta": v, "ln": ln_tpr * v / dt if dt else 0.0})
    factors.append({"factor": "aggregate / client", "ln": ln_agg})
    if ln_gpus:
        factors.append({"factor": "GPUs", "ln": ln_gpus})
    for f in factors:
        f["x"] = math.exp(f["ln"])
    out = {"rule": THROUGHPUT_SPLIT_RULE, "a": ra["label"], "b": rb["label"], "ratio": ratio,
           "basis": "aggregate" if use_agg else "client", "a_total": agg_a if use_agg else ca,
           "b_total": agg_b if use_agg else cb, "ln_ratio": lr, "factors": factors,
           "sum_ln": sum(f["ln"] for f in factors),
           "cycle": {"a": {"ttft_s": ta["ttft_part_s"], "decode_s": ta["decode_part_s"],
                           "pause_s": sa["pause_per_request_s"], "cycle_s": sa["cycle_s"]},
                     "b": {"ttft_s": tb["ttft_part_s"], "decode_s": tb["decode_part_s"],
                           "pause_s": sb["pause_per_request_s"], "cycle_s": sb["cycle_s"]}},
           "requests_per_s": [ra["requests_per_s"], rb["requests_per_s"]],
           "tokens_a_request": [{"prompt": ta["input_tokens_mean"], "output": ta["output_tokens_mean"]},
                                {"prompt": tb["input_tokens_mean"], "output": tb["output_tokens_mean"]}]}
    # the decode difference by the ITL split's terms
    pa, pb, na, nb = ta["pooled_ms_per_token"], tb["pooled_ms_per_token"], ta["decode_tokens_per_request"], tb["decode_tokens_per_request"]
    rest_a, rest_b = ta["decode_part_s"] - pa * na / 1e3, tb["decode_part_s"] - pb * nb / 1e3
    ln_dec = -ln_cycle * cyc["decode"] / dc if dc else 0.0
    parts = []
    if split is not None:
        lp = next((x for x in split.get("length_parts") or [] if x.get("model") == "sum"), None)
        for t in split["terms"]:
            sub = (lp or {}).get(t["term"]) or {}
            if "equal_work" in sub:
                for k in ("equal_work", "work", "rest"):
                    parts.append({"part": f"{t['term']}: {k}", "s": sub[k] * nb / 1e3})
            else:
                parts.append({"part": t["term"], "s": t["ms_per_token"] * nb / 1e3})
        parts.append({"part": "pooled decode time against the split's pooled ITL",
                      "s": ((pb - pa) - sum(t["ms_per_token"] for t in split["terms"])) * nb / 1e3})
    else:
        parts.append({"part": "pooled ms per token", "s": (pb - pa) * nb / 1e3})
    parts.append({"part": "decode tokens a request", "s": pa * (nb - na) / 1e3})
    parts.append({"part": "requests without decode tokens (rest)", "s": rest_b - rest_a})
    for p_ in parts:
        p_["ln"] = ln_dec * p_["s"] / cyc["decode"] if cyc["decode"] else 0.0
        p_["x"] = math.exp(p_["ln"])
    out["decode"] = {"pooled_ms_per_token": [pa, pb], "decode_tokens_per_request": [na, nb], "delta_s": cyc["decode"],
                     "sum_s": sum(p_["s"] for p_ in parts), "parts": parts}
    return out


def render_throughput_split(ts):
    f = lambda v, d=4: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    out = [f"== throughput split (THROUGHPUT_SPLIT_RULE, {ts['basis']} basis): {ts['b']} / {ts['a']} = "
           f"{f(ts['b_total'], 2)} / {f(ts['a_total'], 2)} = {ts['ratio']:.4f} (ln {ts['ln_ratio']:.4f}; factors' ln sum "
           f"{ts['sum_ln']:.4f})", "| factor | ln | x |", "|---|---|---|"]
    for x in ts["factors"]:
        out.append(f"| {x['factor']} | {x['ln']:.4f} | {x['x']:.4f} |")
    ca, cb = ts["cycle"]["a"], ts["cycle"]["b"]
    out.append(f"cycle s ({ts['a']} / {ts['b']}): TTFT {ca['ttft_s']:.4f} / {cb['ttft_s']:.4f}, decode {ca['decode_s']:.4f} / "
               f"{cb['decode_s']:.4f}, pause {ca['pause_s']:.4f} / {cb['pause_s']:.4f}, cycle {ca['cycle_s']:.4f} / "
               f"{cb['cycle_s']:.4f}; requests/s {ts['requests_per_s'][0]:.4f} / {ts['requests_per_s'][1]:.4f}; tokens a "
               f"request prompt {ts['tokens_a_request'][0]['prompt']:.1f} / {ts['tokens_a_request'][1]['prompt']:.1f}, output "
               f"{ts['tokens_a_request'][0]['output']:.2f} / {ts['tokens_a_request'][1]['output']:.2f}")
    d = ts["decode"]
    out += [f"decode part: pooled ms per token {d['pooled_ms_per_token'][0]:.4f} / {d['pooled_ms_per_token'][1]:.4f}, decode "
            f"tokens a request {d['decode_tokens_per_request'][0]:.2f} / {d['decode_tokens_per_request'][1]:.2f}; difference "
            f"{d['delta_s']:.4f} s (parts sum {d['sum_s']:.4f})", "| decode part | s a request | ln | x |", "|---|---|---|---|"]
    for p_ in d["parts"]:
        out.append(f"| {p_['part']} | {p_['s']:.4f} | {p_['ln']:.4f} | {p_['x']:.4f} |")
    return "\n".join(out)


def render_effects(out):
    lines = []
    f = lambda x: "-" if x is None else f"{x:+.3f}"  # noqa: E731
    for e in out:
        lines += ["", f"effect of {', '.join(e['b'])} against {', '.join(e['a'])} (EFFECT_RULE):",
                  "| metric | mean A | sd A | mean B | sd B | B - A | (B - A) / A | s_p | SE | SE / A | t | df |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in e["rows"]:
            rel = lambda x: "-" if x is None else f"{100 * x:+.3f} %"  # noqa: E731
            sdb = "-" if r["sd_b"] is None else f"{r['sd_b']:.4f}"
            lines.append(f"| {r['metric']} | {r['mean_a']:.4f} | {r['sd_a']:.4f} | {r['mean_b']:.4f} | {sdb} | "
                         f"{r['effect']:+.4f} | {rel(r['effect_rel'])} | {r['sd_pooled']:.4f} | {r['se']:.4f} | "
                         f"{rel(r['se_rel'])} | {f(r['t'])} | {r['df']} |")
        sp = e["spread"]
        if sp:
            lines += ["", f"pooled decode ms per token: one hour's s = s_p / mean(A) = {100 * sp['s']:.3f} % "
                      f"({sp['df']} degrees of freedom)", "| d | hours per side (s/d)^2 | at 2 SE, 8 (s/d)^2 |",
                      "|---|---|---|"]
            for h in sp["hours_per_side"]:
                lines.append(f"| {100 * h['d']:g} % | {h['n']:.3f} | {h['n_two_se']:.3f} |")
    return "\n".join(lines)


def render_groups(out):
    lines = []
    for g in out:
        lines += ["", f"group {', '.join(g['labels'])} (GROUP_RULE):",
                  "| metric | " + " | ".join(g["labels"]) + " | mean | sd | min | max | range | sd / mean | range / mean |",
                  "|---|" + "---|" * (len(g["labels"]) + 7)]
        for r in g["rows"]:
            rel = lambda x: "-" if x is None else f"{100 * x:.3f} %"  # noqa: E731
            lines.append(f"| {r['metric']} | " + " | ".join(f"{v:.4f}" for v in r["values"]) +
                         f" | {r['mean']:.4f} | {r['sd']:.4f} | {r['min']:.4f} | {r['max']:.4f} | {r['range']:.4f} | "
                         f"{rel(r['sd_rel'])} | {rel(r['range_rel'])} |")
    return "\n".join(lines)


def render_pairs(out, spread):
    lines = []
    for p in out:
        lines += ["", f"pair {p['a']} -> {p['b']}:", "| metric | A | B | B - A | (B - A) / A |", "|---|---|---|---|---|"]
        for r in p["rows"]:
            lines.append(f"| {r['metric']} | {r['a']:.4f} | {r['b']:.4f} | {r['diff']:+.4f} | {100 * r['rel']:+.3f} % |")
    if spread:
        lines += ["", f"spread (SPREAD_RULE) over {spread['pairs']} pairs: s = {100 * spread['s']:.3f} % of pooled "
                  "decode ms per token", "| d | hours per side (s/d)^2 | at 2 SE, 8 (s/d)^2 |", "|---|---|---|"]
        for h in spread["hours_per_side"]:
            lines.append(f"| {100 * h['d']:g} % | {h['n']:.3f} | {h['n_two_se']:.3f} |")
    return "\n".join(lines)


def parse_input(arg):
    label, sep, path = arg.partition("=")
    if sep and label and "/" not in label:
        return label, path
    return arg, arg


STEER_RULE = (
    "the steering chain as a model (STEER_RULE; a model, not a measurement): time per output token sets request time, "
    "request time with the client's pause sets each session's request rate, the rate times tokens a request sets total "
    "throughput. From a run's two steering numbers, pooled decode ms per output token p and mean TTFT t (s), and the "
    "workload terms w = busy sessions B, pause a request z (s), decode tokens a request N, prompt and output tokens a "
    "request P and O (SESSION_RULE, THROUGHPUT_SPLIT_RULE's cycle): cycle c = t + p N / 1000 + z, requests/s = B / c, "
    "total tok/s/GPU = (B / c) (P + O) / G (G the aggregate's GPUs). Open loop (O): w held at a base run A's. Closed "
    "loop (C): each term of w a least-squares line in the cycle over the fit runs (--steer-fit, runs of one length and "
    "concurrency: a faster engine moves its sessions further through their trajectories, so the requests in the "
    "window carry more prompt tokens), c solved by fixed point c = t + p N(c) / 1000 + z(c); with three or more fit "
    "runs besides B, also leave-one-out (C fitted without B); a fit whose cycle map has slope p b_N / 1000 + b_z "
    "of 1 or more has no fixed point: its cycle and total are NaN, never an unconverged value. Error = measured / predicted - 1. --steer-price "
    "LABEL=NAME:MS,... prices pieces of pooled ms per output token at a run: the total tok/s/GPU ratio if p were lower by "
    "each piece, open loop (that run's w) and closed loop (the fit's w(c)).")


def _line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 0 else 0.0
    return my - b * mx, b


STEER_TERMS = ("busy_sessions", "pause_s", "decode_tokens", "prompt_tokens", "output_tokens")


def steer_terms(r):
    """A summarize record's steering numbers and workload terms (STEER_RULE)."""
    t, sr = r["throughput_terms"], r["session_rule"]
    return {"p_ms": t["pooled_ms_per_token"], "ttft_s": t["ttft_part_s"], "busy_sessions": sr["busy_sessions"],
            "pause_s": sr["pause_per_request_s"], "decode_tokens": t["decode_tokens_per_request"],
            "prompt_tokens": t["input_tokens_mean"], "output_tokens": t["output_tokens_mean"],
            "cycle_s": sr["cycle_s"], "gpus": r.get("num_gpus") or 8,
            "measured_total": r.get("total_tput_per_gpu")}


def steer_fit(recs):
    """STEER_RULE's closed-loop workload: each term a line in the cycle over the records."""
    terms = [steer_terms(r) for r in recs]
    cs = [x["cycle_s"] for x in terms]
    return {k: _line(cs, [x[k] for x in terms]) for k in STEER_TERMS} | {"runs": [r["label"] for r in recs]}


def steer_predict(p_ms, ttft_s, w=None, fit=None, gpus=8):
    """STEER_RULE: total tok/s/GPU from p and t, with w fixed (open) or w(c) from fit (closed)."""
    if fit is None:
        c = ttft_s + p_ms * w["decode_tokens"] / 1e3 + w["pause_s"]
        ww = w
    else:
        f = lambda k, c: fit[k][0] + fit[k][1] * c  # noqa: E731
        slope = p_ms * fit["decode_tokens"][1] / 1e3 + fit["pause_s"][1]
        c = 40.0
        if math.isfinite(p_ms) and abs(slope) >= 1:
            # STEER_RULE: c = t + p N(c) / 1000 + z(c) has no attracting fixed point: the cycle and total are not a
            # number (as for an infinite p, a prediction whose prompt-carrying round never ends), never an
            # unconverged value
            c = float("nan")
        for _ in range(200 if c == c else 0):
            c2 = ttft_s + p_ms * f("decode_tokens", c) / 1e3 + f("pause_s", c)
            if abs(c2 - c) < 1e-12:
                break
            c = c2
        ww = {k: f(k, c) for k in STEER_TERMS}
    total = ww["busy_sessions"] / c * (ww["prompt_tokens"] + ww["output_tokens"]) / gpus
    return {"cycle_s": c, "requests_per_s": ww["busy_sessions"] / c, "total": total, "terms": ww}


def steer(by_label, pairs, fit_labels, prices=()):
    """STEER_RULE over --steer A,B pairs, the --steer-fit runs and --steer-price pieces."""
    fit = steer_fit([by_label[x] for x in fit_labels]) if len(fit_labels) >= 2 else None
    out = {"rule": STEER_RULE, "fit": fit, "pairs": [], "prices": []}
    for a, b in pairs:
        ta, tb = steer_terms(by_label[a]), steer_terms(by_label[b])
        row = {"a": a, "b": b, "measured_b": tb["measured_total"], "p_ms": tb["p_ms"], "ttft_s": tb["ttft_s"]}
        o = steer_predict(tb["p_ms"], tb["ttft_s"], w=ta, gpus=tb["gpus"])
        row["open"] = {"total": o["total"], "error": tb["measured_total"] / o["total"] - 1, "cycle_s": o["cycle_s"]}
        if fit:
            c = steer_predict(tb["p_ms"], tb["ttft_s"], fit=fit, gpus=tb["gpus"])
            row["closed"] = {"total": c["total"], "error": tb["measured_total"] / c["total"] - 1, "cycle_s": c["cycle_s"]}
            rest = [x for x in fit_labels if x != b]
            if b in fit_labels and len(rest) >= 3:
                lf = steer_fit([by_label[x] for x in rest])
                lo = steer_predict(tb["p_ms"], tb["ttft_s"], fit=lf, gpus=tb["gpus"])
                row["closed_loo"] = {"total": lo["total"], "error": tb["measured_total"] / lo["total"] - 1,
                                     "cycle_s": lo["cycle_s"]}
        out["pairs"].append(row)
    for lab, pieces in prices:
        t = steer_terms(by_label[lab])
        base_o = steer_predict(t["p_ms"], t["ttft_s"], w=t, gpus=t["gpus"])
        base_c = steer_predict(t["p_ms"], t["ttft_s"], fit=fit, gpus=t["gpus"]) if fit else None
        for name, ms in pieces:
            o = steer_predict(t["p_ms"] - ms, t["ttft_s"], w=t, gpus=t["gpus"])
            row = {"run": lab, "piece": name, "ms": ms, "open_ratio": o["total"] / base_o["total"]}
            if fit:
                c = steer_predict(t["p_ms"] - ms, t["ttft_s"], fit=fit, gpus=t["gpus"])
                row["closed_ratio"] = c["total"] / base_c["total"]
            out["prices"].append(row)
    return out


def render_steer(st):
    f = lambda v, d=1: "-" if v is None else f"{v:,.{d}f}"  # noqa: E731
    out = ["== steering chain (STEER_RULE)"]
    if st["fit"]:
        out.append("closed-loop fit over " + ", ".join(st["fit"]["runs"]) + ": " + "; ".join(
            f"{k} = {st['fit'][k][0]:.4f} + {st['fit'][k][1]:.6f} x cycle" for k in STEER_TERMS))
    out += ["| A (open-loop base) | B | p ms | TTFT s | B measured total | open: predicted (error) | closed: predicted "
            "(error) | closed, B left out: predicted (error) |", "|---|---|---|---|---|---|---|---|"]
    for r in st["pairs"]:
        cell = lambda k: "-" if k not in r else f"{f(r[k]['total'])} ({100 * r[k]['error']:+.3f} %)"  # noqa: E731
        out.append(f"| {r['a']} | {r['b']} | {r['p_ms']:.4f} | {r['ttft_s']:.4f} | {f(r['measured_b'])} | {cell('open')} | "
                   f"{cell('closed')} | {cell('closed_loo')} |")
    if st["prices"]:
        out += ["", "| run | piece | ms per output token | total tok/s/GPU ratio, open loop | closed loop |",
                "|---|---|---|---|---|"]
        for r in st["prices"]:
            out.append(f"| {r['run']} | {r['piece']} | {r['ms']:.4f} | {r['open_ratio']:.4f} | "
                       f"{'-' if 'closed_ratio' not in r else format(r['closed_ratio'], '.4f')} |")
    return "\n".join(out)


def weka_turns(path):
    """Index Weka request times, durations and output caps by the export's source coordinates."""
    turns = {}
    with open(path) as f:
        for line in f:
            trace = json.loads(line)
            for i, outer in enumerate(trace["requests"]):
                children = outer.get("requests")
                for j, r in enumerate(children if children is not None else [outer]):
                    t = r["t"]
                    if children is not None and t + 1e-6 < outer["t"]:
                        t += outer["t"]
                    duration = r.get("api_time")
                    key = (trace["id"], i, j if children is not None else None)
                    if key in turns:
                        raise ValueError(f"duplicate Weka coordinates {key}")
                    turns[key] = (t, duration if duration is not None and math.isfinite(duration) else 0,
                                  max(1, r["out"]))
    return turns


def _by(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return groups


def _feedback_summary(rows, stop, gpus):
    if not rows:
        raise ValueError("no completed requests inside feedback window")
    start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
    spans = sum(max(r["end"] for r in tree) - min(r["start"] for r in tree)
                for tree in _by(rows, "root").values())
    active = sum(r["end"] - r["start"] for r in rows)
    gaps = sum(max(r["end"] for r in stream) - min(r["start"] for r in stream)
               for stream in _by(rows, "sess").values()) - active
    itls = sorted(r["itl"] for r in rows if _positive_itl(r))
    k = 0.9 * (len(itls) - 1)
    bracket = [itls[math.floor(k)], itls[math.ceil(k)]] if itls else []
    late = [r for r in rows if r["end"] > stop]
    return dict(n=len(rows), inputs=sum(int(r["isl"]) for r in rows), outputs=sum(int(r["osl"]) for r in rows),
                span_s=(end - start) / 1e9, last_minus_stop_s=(end - stop) / 1e9,
                late=len(late), late_tokens=sum(int(r["isl"] + r["osl"]) for r in late),
                active_s=active / 1e9, gaps_s=gaps / 1e9, observed_tree_s=spans / 1e9,
                itls=len(itls), bracket_ms=bracket, p90_ms=_percentile(itls, 90), **window_aggregate(rows, gpus))


def _positive_itl(r):
    return r["itl"] is not None and math.isfinite(r["itl"]) and r["itl"] > 0


def stream_forecast(rows, turns, stop, gpus, grace_s, idle_s):
    """Carry one donor's streams forward using ordinary trace pauses. No target data enter this calculation."""
    predicted = []
    residuals = []
    breaks = long = mismatch = 0
    observed = nominal = 0
    for stream in _by(rows, "sess").values():
        prev = None
        for r in sorted(stream, key=lambda x: x["start"]):
            t, duration, cap = turns[r["source"]]
            mismatch += r["osl"] != cap
            if prev is None or r["turn"] != prev["turn"] + 1:
                # An unobserved intervening turn breaks the chain. Anchor again in the donor.
                breaks += prev is not None
                start = r["start"]
            else:
                delay = max(0, t - prev_t - prev_api)
                long += delay > idle_s
                delay_ns = round(min(delay, idle_s) * 1e9)
                observed += r["start"] - prev["end"]
                nominal += delay_ns
                residuals.append(r["start"] - prev["end"] - delay_ns)
                start = end + delay_ns
            end = start + r["end"] - r["start"]
            if start < stop and end <= stop + round(grace_s * 1e9):
                predicted.append(dict(r, start=start, end=end))
            prev, prev_t, prev_api = r, t, duration
    return dict(pairs=len(residuals), breaks=breaks, over_idle=long, cap_mismatches=mismatch,
                observed_gap_s=observed / 1e9, assumed_gap_s=nominal / 1e9,
                earlier_s=-sum(min(x, 0) for x in residuals) / 1e9,
                later_s=sum(max(x, 0) for x in residuals) / 1e9,
                earlier_by_1s=sum(x < -1e9 for x in residuals), later_by_1s=sum(x > 1e9 for x in residuals),
                predicted=_feedback_summary(predicted, stop, gpus))


def family_forecast(rows, turns, stop, grace_s, idle_s):
    """Schedule a donor's observed stream prefixes on one clock per root, retaining measured service intervals."""
    import heapq

    deadline = stop + round(grace_s * 1e9)
    idle = round(idle_s * 1e9)
    completed = []
    cancelled = 0
    for family in _by(rows, "root").values():
        streams = list(_by(family, "sess").values())
        for stream in streams:
            stream.sort(key=lambda r: r["turn"])
        origin = min(turns[stream[0]["source"]][0] for stream in streams)
        anchor = last_end = min(r["start"] for r in family)
        timers = [(anchor + round((turns[stream[0]["source"]][0] - origin) * 1e9), i, 0)
                  for i, stream in enumerate(streams)]
        heapq.heapify(timers)
        shift = 0
        while timers:
            due, i, j = heapq.heappop(timers)
            # The union of already scheduled intervals ends at last_end. Only a gap after that can jump.
            shift += max(0, due - shift - last_end - idle)
            start = due - shift
            if start >= stop:
                break
            stream = streams[i]
            r = stream[j]
            end = start + (r["end"] - r["start"])
            last_end = max(last_end, end)
            if end > deadline:
                cancelled += 1
                continue
            completed.append(dict(r, start=start, end=end))
            if j + 1 < len(stream):
                t, api, _ = turns[r["source"]]
                delay = max(0, turns[stream[j + 1]["source"]][0] - t - api)
                heapq.heappush(timers, (end + shift + round(delay * 1e9), i, j + 1))
    return dict(completed=completed, cancelled=cancelled, unsent=len(rows) - len(completed) - cancelled)


def family_windows(rows, warm, start, stop, grace_s):
    """Integrate successful requests, active roots and roots with overlapping children over each phase slice."""
    edges = [start + (stop - start) * i // 4 for i in range(5)] + [stop + round(grace_s * 1e9)]
    windows = []
    for lo, hi in zip(edges, edges[1:]):
        events = defaultdict(list)
        starts = warm_starts = children = ends = tokens = 0
        for r in rows:
            if lo <= r["start"] < hi:
                starts += 1
                warm_starts += r["root"] in warm
                children += r["sess"] != r["root"]
            if lo < r["end"] <= hi:
                ends += 1
                tokens += int(r["isl"] + r["osl"])
            a, b = max(lo, r["start"]), min(hi, r["end"])
            if a < b:
                child = int(r["sess"] != r["root"])
                events[r["root"]].extend(((a, 1, child), (b, -1, -child)))
        requests = families = siblings = 0
        for family in events.values():
            active = kids = 0
            prev = lo
            for t, delta, child_delta in sorted(family):
                requests += (t - prev) * active
                families += (t - prev) * (active > 0)
                siblings += (t - prev) * (kids >= 2)
                active += delta
                kids += child_delta
                prev = t
        windows.append(dict(duration_s=(hi - lo) / 1e9, starts=starts, warm_starts=warm_starts,
                            child_starts=children, ends=ends, tokens=tokens, requests_s=requests / 1e9,
                            families_s=families / 1e9, siblings_s=siblings / 1e9))
    return windows


def tree_idle_check(rows, turns, idle_s):
    """How much later could the first tree-idle jump be, given other observed successes before this credit?"""
    trees = _by(rows, "root")
    for tree in trees.values():
        tree.sort(key=lambda r: r["start"])
    idle = round(idle_s * 1e9)
    old, new = [], []
    example = None
    for stream in _by(rows, "sess").values():
        stream.sort(key=lambda r: r["start"])
        for prev, r in zip(stream, stream[1:]):
            if r["turn"] != prev["turn"] + 1:
                continue
            t, duration, _ = turns[prev["source"]]
            delay = round((turns[r["source"]][0] - t - duration) * 1e9)
            if delay <= idle:
                continue
            base = prev["end"] + idle
            deadline = prev["end"] + delay
            earliest = base
            resets = []
            for peer in trees[r["root"]]:
                if peer["start"] >= min(earliest, deadline, r["credit"]):
                    break
                if peer["sess"] != r["sess"] and peer["end"] + idle > earliest:
                    earliest = peer["end"] + idle
                    resets.append(peer)
            old.append(r["start"] - base)
            new.append(r["start"] - min(earliest, deadline))
            if example is None and len(resets) == 1 and earliest < deadline and old[-1] > 1e9 and abs(new[-1]) < 1e7:
                peer = resets[0]
                example = dict(root=r["root"], sources=[prev["source"], peer["source"], r["source"]],
                               previous_end=prev["end"], peer_start=peer["start"], peer_end=peer["end"],
                               credit=r["credit"], start=r["start"], raw_s=delay / 1e9)
    return dict(long_pairs=len(old), later_by_1s=sum(x > 1e9 for x in old),
                later_s=sum(max(x, 0) for x in old) / 1e9, shifted=sum(x != y for x, y in zip(old, new)),
                tree_later_by_1s=sum(x > 1e9 for x in new), tree_earlier_by_1s=sum(x < -1e9 for x in new),
                tree_later_s=sum(max(x, 0) for x in new) / 1e9, tree_earlier_s=-sum(min(x, 0) for x in new) / 1e9,
                example=example)


def selection_bounds(donor, target):
    """Extrema under maximal matching by source turn, allowing arbitrary pairing of repeat visits."""
    a, b = _by(donor, "source"), _by(target, "source")
    threshold = _percentile([r["itl"] for r in donor if _positive_itl(r)], 90)
    lower, upper = [], []
    overlap = min_tokens = max_tokens = unknown = flips = shared_outputs = 0
    for key, right in b.items():
        left = a.get(key, [])
        n = min(len(left), len(right))
        overlap += n
        tokens = sorted(int(r["isl"] + r["osl"]) for r in left)
        if n:
            shared_outputs += n * int(left[0]["osl"])
        min_tokens += sum(tokens[:n])
        max_tokens += sum(tokens[len(tokens) - n:])
        x = sorted(r["itl"] for r in left if _positive_itl(r))
        y = [r["itl"] for r in right if _positive_itl(r)]
        k = min(len(x), len(y))
        lower.extend(x[:k])
        upper.extend(x[len(x) - k:])
        unknown += len(y) - k
        # Pair as many occurrences on the same side of the donor threshold as possible.
        nx, ny = sum(v <= threshold for v in x), sum(v <= threshold for v in y)
        flips += k - min(nx, ny) - min(len(x) - nx, len(y) - ny)
    count = len(upper) + unknown
    # Unseen target ITLs may approach zero or grow without bound.
    high = _percentile(upper, 90) if not unknown else None
    if unknown and math.ceil(0.9 * (count - 1)) < len(upper):
        high = _percentile(upper + [max(upper)] * unknown, 90)
    return dict(shared=overlap, shared_outputs_if_caps_match=shared_outputs,
                shared_token_range=[min_tokens, max_tokens], shared_itls=len(lower),
                new_itls=unknown, min_threshold_crossings=flips,
                p90_ms_range=[_percentile(lower + [0] * unknown, 90), high])


def warm_tree_check(a, b):
    """Compare trees with a unique, identical multiset of exported warm-up turns in each point."""
    def index(point):
        warm, rows, start = point
        trees = _by(rows, "root")
        groups = defaultdict(list)
        for root, keys in warm.items():
            groups[tuple(sorted(keys))].append(trees.get(root, []))
        return groups, start

    x, tx = index(a)
    y, ty = index(b)
    same = changed = different_last = multiple = 0
    example = None
    for keys, trees in x.items():
        if len(trees) != 1 or len(y.get(keys, [])) != 1:
            continue
        left, right = trees[0], y[keys][0]
        if sorted(r["source"] for r in left) != sorted(r["source"] for r in right):
            changed += 1
            continue
        same += 1
        if not left or min(len(_by(rs, "sess")) for rs in (left, right)) < 2:
            continue
        multiple += 1
        u, v = (max(rs, key=lambda r: r["end"]) for rs in (left, right))
        if u["conversation"] == v["conversation"]:
            continue
        different_last += 1
        if example is None:
            def witness(rows, origin):
                return [dict(source=r["source"], stream=r["conversation"], turn=r["turn"],
                             start_s=(r["start"] - origin) / 1e9, end_s=(r["end"] - origin) / 1e9)
                        for r in rows if r["source"] in (u["source"], v["source"])]
            example = dict(warm=len(keys), successes=len(left), a=witness(left, tx), b=witness(right, ty))
    return dict(equal=same, different=changed, equal_multistream=multiple, last_stream_changed=different_last,
                example=example)


def feedback(points, corpus, grace_s, idle_s, *, families=False):
    """Compare two complete Weka points, separating donor-only forecasts from post-hoc checks."""
    from pathlib import Path

    if points[0][0]["label"] == points[1][0]["label"] or points[0][0].get("num_gpus") != points[1][0].get("num_gpus"):
        raise ValueError("feedback needs distinct labels and equal GPU counts")
    turns = weka_turns(corpus)
    hours, results = [], []
    for rec, warm, rows in points:
        log = Path(rec["path"]).with_name("aiperf.log")
        marks = _PROFILE_SEND.findall(log.read_text())
        if len(marks) != 1 or not rec.get("num_gpus"):
            raise ValueError(f"{log}: need one profiling phase and a point with num_gpus")
        start, stop = map(int, marks[0])
        hours.append((warm, rows, start))
        gpus = rec["num_gpus"]
        results.append(dict(label=rec["label"], start_ns=start, stop_ns=stop,
                            measured=_feedback_summary(rows, stop, gpus),
                            through_stop=_feedback_summary([r for r in rows if r["end"] <= stop], stop, gpus),
                            forecast=stream_forecast(rows, turns, stop, gpus, grace_s, idle_s)))
        if families:
            forecast = family_forecast(rows, turns, stop, grace_s, idle_s)
            selected = forecast.pop("completed")
            results[-1]["families"] = dict(
                **forecast, roots=len(_by(rows, "root")), warm_roots=len(warm),
                warm_rows=sum(map(len, warm.values())),
                warm_unmatched=sum(key not in turns for keys in warm.values() for key in keys),
                measured_windows=family_windows(rows, warm, start, stop, grace_s),
                predicted_windows=family_windows(selected, warm, start, stop, grace_s),
                predicted=_feedback_summary(selected, stop, gpus))
    for i, result in enumerate(results):
        result["to"] = results[1 - i]["label"]
        result["tree_idle"] = tree_idle_check(hours[i][1], turns, idle_s)
        result["selection"] = selection_bounds(hours[i][1], hours[1 - i][1])
        other = results[1 - i]["measured"]
        result["error"] = {key: result["forecast"]["predicted"][key] - other[key]
                           for key in ("n", "span_s", "total_tput_per_gpu", "intvty_p90")}
        if families:
            f = result["families"]
            f["error"] = {key: f["predicted"][key] - other[key]
                          for key in ("n", "inputs", "outputs", "late", "span_s", "total_tput_per_gpu", "intvty_p90")}
        donor = result["measured"]
        # Replace the numerator first at donor span, then the span at target tokens.
        scale = donor["span_s"] * points[i][0]["num_gpus"]
        result["token_effect"] = (other["inputs"] + other["outputs"] - donor["inputs"] - donor["outputs"]) / scale
        result["span_effect"] = other["total_tput_per_gpu"] - donor["total_tput_per_gpu"] - result["token_effect"]
    stats = group_stats([dict(r["measured"], label=r["label"]) for r in results],
                        [[r["label"] for r in results]])
    return dict(points=results, warm_trees=warm_tree_check(*hours), spread=stats[0]["rows"])


def _agentx_run(point):
    """Resolve the timing settings of an unmodified AgentX command through the installed preset."""
    import shlex
    from pathlib import Path
    from aiperf.common.scenario.validator import apply_scenario
    from aiperf.config.flags import CLIConfig
    from aiperf.config.flags.converter import convert_cli_to_aiperf
    from aiperf.config.resolution.plan import BenchmarkRun

    argv = shlex.split((Path(point) / "aiperf/benchmark_command.txt").read_text())
    if argv[1] != "profile":
        raise ValueError("expected AgentX profile")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ("url", "model", "tokenizer", "server-metrics", "output-artifact-dir", "public-dataset"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--tokenizer-trust-remote-code", action="store_true")
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--benchmark-duration", type=float, required=True)
    a = parser.parse_args(argv[2:])
    cfg = convert_cli_to_aiperf(CLIConfig(scenario="agentx", model_names=[a.model], concurrency=a.concurrency,
                                         benchmark_duration=a.benchmark_duration, public_dataset=a.public_dataset))
    run = BenchmarkRun(cfg=cfg.benchmark, artifact_dir=".", benchmark_id="offline", random_seed=cfg.random_seed)
    if apply_scenario(run).violations:
        raise ValueError("AgentX scenario violation")
    return run


def _agentx_graph(path, run):
    """Build the installed harness's timing metadata without synthesizing any prompt text."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from aiperf.common.models import DatasetMetadata
    from aiperf.dataset.loader.weka_trace import WekaTraceLoader
    from aiperf.dataset.loader.weka_trace_models import WekaTrace

    class NoText:
        def __init__(self, **kwargs):
            pass

        def init_turn_0(self, **kwargs):
            pass

        advance_turn = init_turn_0

        def turn_delta(self):
            return SimpleNamespace(delta_messages=[{"role": "user", "content": "x"}], reset_context=False)

    loader = WekaTraceLoader(run=run)
    loader.prompt_generator = SimpleNamespace(_bpe_stable_terminator_tokens=[], _cache={},
                                              _hash_id_corpus_rng=SimpleNamespace(set_trace_id=lambda _: None))
    meta, lengths = [], {}
    with open(path, "rb") as f, patch("aiperf.dataset.loader.weka_synth_buf.ConversationReconstructor", NoText):
        for line in f:
            trace = WekaTrace.model_validate_json(line)
            for c in loader.convert_to_conversations({trace.id: [trace]}):
                meta.append(c.to_metadata())
                for i, t in enumerate(c.turns):
                    req = trace.requests[t.source_outer_idx]
                    if t.source_inner_idx is not None:
                        req = req.requests[t.source_inner_idx]
                    lengths[c.session_id, i] = req.input_length, t.max_tokens
    return DatasetMetadata(conversations=meta, sampling_strategy=loader.get_preferred_sampling_strategy()), lengths


class _ResponseBank:
    """Measured credit-to-end intervals in issue order per phase and turn. No target rows."""

    def __init__(self, events, lengths, *, invalid_returns=False):
        self.lengths = lengths
        self.pool = defaultdict(list)
        self.visits = defaultdict(int)
        self.misses = defaultdict(int)
        for e in sorted(events, key=lambda r: r["credit"]):
            if invalid_returns and e["error"] and e.get("error_type") != "InvalidInferenceResultError":
                raise ValueError("expected only invalid-content errors")
            if not e["cancelled"] and (invalid_returns or not e["error"] or e["phase"] == "warmup"):
                self.pool[e["phase"], e["key"]].append(e)
        good = [e for e in events if not e["error"] and not e["cancelled"]]
        self.defaults = {}
        for phase, group in _by(good, "phase").items():
            self.defaults[phase] = (st.median(r["start"] - r["credit"] for r in group),
                                    st.median(r["ttft"] for r in group if r["ttft"] is not None),
                                    st.median([r["itl"] for r in group if _positive_itl(r)] or [0]))

    def draw(self, phase, key):
        pool = self.pool.get((phase, key))
        if pool:
            i = self.visits[phase, key]
            self.visits[phase, key] += 1
            r = pool[i % len(pool)]
            return r["start"] - r["credit"], r["end"] - r["credit"], r["isl"], r["osl"], r["itl"], r["ttft"]
        self.misses[phase] += 1
        lag, ttft, itl = self.defaults[phase]
        isl, osl = self.lengths[key]
        if phase == "warmup":
            osl = 1
        return round(lag), round(lag + (ttft + itl * (osl - 1)) * 1e6), isl, osl, itl if osl > 1 else None, ttft


class _OfflineRouter:
    """In-process replies to the real timing manager, with no worker, network or GPU."""

    def __init__(self, bank, loop):
        self.bank = bank
        self.loop = loop
        self.pending = {}
        self.sent = defaultdict(list)
        self.branches = {}

    def set_return_callback(self, callback):
        self.callback = callback

    def set_first_token_callback(self, callback):
        pass  # No prefill concurrency limit.

    async def wait_for_workers(self, **kwargs):
        pass

    async def publish_progress(self, *args, **kwargs):
        pass

    publish_phase_baseline_request = publish_phase_sending_complete = publish_progress

    async def publish_phase_start(self, config, stats):
        self.origin = self.loop.time()

    async def publish_phase_complete(self, stats, *, branch_stats):
        self.branches[stats.phase.value] = branch_stats.stats_dict() if branch_stats else {}

    async def publish_profile_cancel(self):
        raise RuntimeError("unexpected warmup cancellation")

    async def send_credit(self, credit):
        phase = credit.phase.value
        key = credit.conversation_id, credit.turn_index
        lag, duration, isl, osl, itl, ttft = self.bank.draw(phase, key)
        now = round((self.loop.time() - self.origin) * 1e9)
        row = dict(key=key, credit=now, start=now + lag, end=now + duration, isl=isl, osl=osl, itl=itl,
                   ttft=ttft, root=credit.effective_root_correlation_id, sess=credit.x_correlation_id)
        self.sent[phase].append(row)
        self.pending[credit.id] = self.loop.call_later(duration / 1e9, self._return, credit)

    def _return(self, credit):
        from aiperf.credit.messages import CreditReturn
        self.pending.pop(credit.id)
        self.loop.create_task(self.callback("offline", CreditReturn(credit=credit)))

    async def cancel_all_credits(self):
        for handle in self.pending.values():
            handle.cancel()
        self.pending.clear()


def _agentx_forecast(run, graph, bank, router_factory=_OfflineRouter):
    """Replay the installed AgentX phases on a virtual asyncio clock in a dedicated CLI process."""
    import asyncio
    import selectors
    import uuid
    import itertools
    import time
    from unittest.mock import patch
    from aiperf.common import random_generator as rng
    from aiperf.timing.config import TimingConfig
    from aiperf.timing.phase_orchestrator import PhaseOrchestrator

    class Clock(selectors.SelectSelector):
        now = 10000.0

        def select(self, timeout=None):
            if timeout is None or self.now > 100000:
                raise RuntimeError("virtual clock stalled")
            self.now += timeout
            return []

    rng.reset()
    rng.init(run.random_seed)
    clock = Clock()
    loop = asyncio.SelectorEventLoop(clock)
    loop.time = lambda: clock.now
    router = router_factory(bank, loop)
    errors = []
    loop.set_exception_handler(lambda _, ctx: errors.append(ctx))
    try:
        ids = itertools.count(1)
        # A deterministic order for tied callbacks, independent of the measured UUIDs.
        with patch.object(uuid, "uuid4", lambda: uuid.UUID(int=next(ids))), patch.multiple(
                time, monotonic=loop.time, perf_counter=loop.time,
                time_ns=lambda: round(clock.now * 1e9), perf_counter_ns=lambda: round(clock.now * 1e9)):
            orchestrator = PhaseOrchestrator(config=TimingConfig.from_run(run), phase_publisher=router,
                                             credit_router=router, dataset_metadata=graph, run=run)
            source = orchestrator.conversation_source
            lanes = [(i, t.start_turn_index, len(t.snapshot.states),
                      sum(not s.waiting_on_children for s in t.snapshot.states), t.conversation_id)
                     for i, t in enumerate(source.trajectories)]
            primers = source.warmup_credit_count
            from contextlib import nullcontext
            with _observe_manager(router) if isinstance(router, _ServiceRouter) else nullcontext():
                loop.run_until_complete(orchestrator._execute_phases())
            if isinstance(router, _SubstitutionRouter) and hasattr(router.clock, "issue_failure"):
                raise RuntimeError("lost replay issue") from router.clock.issue_failure
            if errors:
                raise RuntimeError(errors[0])
        return router.sent, lanes, primers, router.branches
    finally:
        loop.close()
        rng.reset()


class ServiceCalibration:
    """From request-work --link-requests, fit advances by length and separate delivery and callback delays."""

    def __init__(self, links):
        from collections import Counter

        self.steps = defaultdict(list)
        samples = defaultdict(list)
        self.counts = Counter()
        for _, r in _json_lines(links):
            w, obs = r["work"], r["observation"]
            self.counts[r["labels"][0]] += 1
            if not obs:
                _require(r["labels"] == ["outside"], "missing observation")
                continue
            d = obs["delays_ns"]
            _require(not w["first_callback"] and not r["attempt"]["error"], "unsupported callback")
            if w["cancelled"]:
                _require(not r["client"], "cancelled attempt exported")
                samples["cancel"].append(d["cancel_send_to_cancel_receive"] + d["cancel_receive_to_receive"])
                self.counts["cancelled_rows"] += w["rows"]
                continue
            samples[obs["phase"]].append(d["end_to_receive"])
            if "scored" in r["labels"]:
                _require(w["output"] == w["handed"] and w["output"] > 0, "inconsistent usage")
                self.steps[w["output"]].append(w["advancing"])
                self.counts["advancing"] += w["advancing"]
                self.counts["rows"] += w["rows"]
                for name in ("service_to_first", "service_to_last", "last_to_export_end"):
                    samples[name].append(d[name])
        self.delays = {k: round(st.median(x)) for k, x in samples.items()}
        _require(self.steps and all(self.delays[k] >= 0 for k in ("cancel", "warmup", "profiling")),
                 "incomplete calibration")


class _ServiceRouter(_OfflineRouter):
    def __init__(self, bank, loop, fit, clock, forced):
        from collections import Counter

        super().__init__(bank, loop)
        self.fit, self.clock, self.forced = fit, clock, forced
        self.visits = Counter()
        self.counts = Counter()
        self.phase = None

    def now(self):
        return round((self.loop.time() - self.origin) * 1e9)

    async def publish_phase_start(self, config, stats):
        await super().publish_phase_start(config, stats)
        self.phase = stats.phase.value

    async def publish_phase_sending_complete(self, stats):
        self.counts[self.phase + "_stop_ns"] = self.now()

    async def publish_phase_complete(self, stats, *, branch_stats):
        self.counts[self.phase + "_end_ns"] = self.now()
        await super().publish_phase_complete(stats, branch_stats=branch_stats)

    def plan(self, key, now):
        d = self.fit.delays
        lag, duration, isl, osl, itl, ttft = self.bank.draw(self.phase, key)
        start = now + lag
        row = dict(key=key, credit=now, start=start, isl=isl, osl=osl, cancelled=False,
                   error=osl is None, receive=None, end=None)
        if self.phase == "profiling" and osl is not None and self.clock is not None:
            choices = self.fit.steps.get(osl)
            if choices:
                n = choices[self.visits[osl] % len(choices)]
                self.visits[osl] += 1
            else:
                n = max(int(osl > 1), round((osl - 1) / self.forced))
                self.counts["unseen_length"] += 1
            pair = self.clock.assign(start, start + round(ttft * 1e6) - d["service_to_first"], n)
            if pair is None:
                self.counts["no_result_in_clock"] += 1
                return row
            first, last = pair
            content = first + d["service_to_first"]
            last_content = last + d["service_to_last"] if n else content
            _require(last_content >= content, "output clock inversion")
            end = last_content + d["last_to_export_end"]
            row.update(first=first, last=last, content=content, last_content=last_content, steps=n)
            ttft = (content - start) / 1e6
            itl = (end - content) / (osl - 1) / 1e6 if osl > 1 else None
        else:
            # Invalid-content exports have a normal manager return but no scored token length.
            end = now + duration
        row.update(end=end, itl=itl, ttft=ttft, receive=end + d[self.phase])
        return row

    async def send_credit(self, credit):
        _require(credit.phase.value == self.phase, "credit crossed phases")
        row = self.plan((credit.conversation_id, credit.turn_index), self.now())
        row.update(root=credit.effective_root_correlation_id, sess=credit.x_correlation_id)
        self.sent[self.phase].append(row)
        handle = None
        if row["receive"] is not None:
            handle = self.loop.call_later((row["receive"] - self.now()) / 1e9, self._return, credit)
        self.pending[credit.id] = credit, row, handle

    def _return(self, credit):
        from aiperf.credit.messages import CreditReturn

        _, row, _ = self.pending.pop(credit.id)
        row["returned"] = self.now()
        reply = CreditReturn(credit=credit, cancelled=row["cancelled"],
                             output_sequence_length=None if row["cancelled"] else row["osl"])
        self.loop.create_task(self.callback("offline", reply))

    async def cancel_all_credits(self):
        self.counts["cancel_ns"] = self.now()
        for credit, row, handle in self.pending.values():
            if row["end"] is not None and row["end"] <= self.now():
                self.counts["return_in_transit"] += 1
                continue
            if handle is not None:
                handle.cancel()
            row.update(cancelled=True, end=None, receive=self.now() + self.fit.delays["cancel"])
            self.loop.call_later(self.fit.delays["cancel"] / 1e9, self._return, credit)


def rank_fit(data, links):
    """Keep diagnostic turn costs and service lags for reuse, without any evaluation-point observations."""
    fit = ServiceCalibration(links)
    samples = []
    lag = []
    for d, rank in enumerate(data["ranks"]):
        for r in rank["requests"]:
            lag.append(r["ready"]-r["start"])
            if r["key"] is not None:
                samples.append([r["credit"], r["key"], d, r["length"], r["hit"], r["replay"]])
    fit.delays["admission"] = round(st.median(lag))
    _require(fit.delays["admission"] >= 0, "negative admission median")
    return dict(engine=data["engine"], delays=fit.delays, samples=sorted(samples), counts=fit.counts)


def _draw_verifies(rng, output, forced, engine):
    """Return advance count, last retained width, stop cut and trailing draw for a capped answer."""
    if output < 1 or not 3 < forced < 4 or engine not in ("T", "V"):
        raise ValueError("need a positive cap and synthetic length between three and four")
    if output == 1:
        return 0, 1, 0, (3 + int(rng.random() < forced-3)) if engine == "T" else 0
    acc = (3 + (rng.random((output-1+2)//3 + 1) < forced-3)).cumsum()
    i = int(acc.searchsorted(output-1))
    last = output-1-(int(acc[i-1]) if i else 0)
    extra = int(acc[i+1]-acc[i]) if engine == "T" or last > 1 else 0
    return i+1, last, int(acc[i])-output+1, extra


class RankForecast:
    """Mutable profile calendars. Only diagnostic samples and server round work may enter here."""

    def __init__(self, calibration, calendar, seed, *, limits):
        import numpy as np
        from collections import Counter
        from e2e_decompose import RankCalendar

        self.engine = calibration["engine"]
        _require(self.engine == calendar["engine"] and len(calendar["streams"]) == limits.ranks,
                 "incompatible calendars")
        self.calendars = [RankCalendar(rows, self.engine, limits=limits) for rows in calendar["streams"]]
        self.rng = np.random.default_rng(seed)
        self.by_key = defaultdict(list)
        self.visits, self.totals, self.placement = Counter(), Counter(), {}
        for _, key, dp, length, hit, replay in calibration["samples"]:
            self.by_key[tuple(key)].append((dp, length, hit, replay))
        self.delays = calibration["delays"]
        self.counts = calibration["counts"]

    def place(self, row, forced):
        key, length = row["key"], row["isl"]
        pool = self.by_key.get(key)
        if pool:
            visit = self.visits[key]
            self.visits[key] += 1
            self.totals["cycled"] += visit >= len(pool)
            dp, seen, hit, replay = pool[visit % len(pool)]
            if seen != length:
                self.totals["different_length"] += 1
                if hit >= length:
                    hit = replay = 0
                    self.totals["invalid_hit"] += 1
        else:
            dp, hit, replay = len(self.placement) % len(self.calendars), 0, 0
            self.totals["cold_default"] += 1
        rank = self.placement.setdefault(row["sess"], dp)
        self.totals["affinity_override"] += rank != dp
        n, last, cut, extra = _draw_verifies(self.rng, row["limit"], forced, self.engine)
        row.update(ready=row["start"]+self.delays["admission"], rank=rank, hit=hit, replay=replay,
                   scheduled=length-hit+replay, n=n, last_width=last, cut=cut, extra_draw=extra, tail=int(extra > 0))
        self.calendars[rank].add(row)

    def audit(self):
        from collections import Counter

        audits = []
        for cal in self.calendars:
            audit = cal.audit()
            times = {i: t for i, t, *_ in cal.rounds}
            for r in cal.requests:
                audit.update(hit=r["hit"], replay=r["replay"], demand=r["scheduled"])
                if not r["cancelled"]:
                    audit.update(advance=r["n"], clipped=r["cut"], post_stop=r["limit"],
                                 pre_stop=r["limit"]+r["cut"], trailing=r["tail"], discarded=r["extra_draw"])
                else:
                    audit["cancelled"] += 1
                    audit["after_return_tokens"] += sum(v for i, v in r["placed"] if times[i] > r["returned"])
                    if "final" in r:
                        for i in range(r["final"]+1, min(r["release_index"], cal.rounds[-1][0])+1):
                            if times.get(i) is None:
                                audit["unobserved_gate"] += 1
                            elif times[i] > r["returned"]:
                                audit["after_return_rows"] += 1
                if "release_index" in r:
                    audit["beyond"] += max(0, r["release_index"]-cal.rounds[-1][0])
            audits.append(audit)
        total = sum(audits, Counter())
        total["peak"] = max(a["peak"] for a in audits)
        return dict(total, ranks=audits, choices=self.totals)


class _RankRouter(_ServiceRouter):
    """Drive local prompt openings on the same virtual loop as the installed timing manager."""

    async def publish_phase_start(self, config, stats):
        await super().publish_phase_start(config, stats)
        if self.phase == "profiling":
            self.openings = []
            for cal in self.clock.calendars:
                for t, i in cal.openings:
                    handle = self.loop.call_at(self.origin+t/1e9, self._open, cal, t, i)
                    self.openings.append((handle, cal, t, i))

    async def send_credit(self, credit):
        if self.phase != "profiling":
            return await super().send_credit(credit)
        key = credit.conversation_id, credit.turn_index
        lag, _, isl, osl, _, _ = self.bank.draw(self.phase, key)
        now = self.now()
        limit = osl
        if osl is None:
            isl, limit = self.bank.lengths[key]
        row = dict(key=key, k=credit.id, credit=now, start=now+lag, isl=isl, osl=osl, limit=limit,
                   root=credit.effective_root_correlation_id, sess=credit.x_correlation_id,
                   error=osl is None, cancelled=False, end=None, receive=None)
        self.clock.place(row, self.forced)
        self.sent[self.phase].append(row)
        self.pending[credit.id] = credit, row, None

    def _open(self, cal, t, i):
        d = self.fit.delays
        for row in cal.open(t, i):
            if row["cancelled"] or "pair" not in row:
                continue
            credit, _, _ = self.pending[row["k"]]
            first, last = row["pair"]
            content = first+d["service_to_first"]
            end = (last+d["service_to_last"] if row["n"] else content)+d["last_to_export_end"]
            _require(self.now() <= content <= end, "invalid service order")
            length = row["limit"]
            row.update(content=content, end=end, receive=end+d["profiling"], steps=row["n"],
                       ttft=(content-row["start"])/1e6, itl=(end-content)/(length-1)/1e6 if length > 1 else None)
            handle = self.loop.call_at(self.origin+row["receive"]/1e9, self._return, credit)
            self.pending[credit.id] = credit, row, handle

    async def publish_phase_complete(self, stats, *, branch_stats):
        if self.phase == "profiling":
            # Credit cancellation need not stop the server. Bound continued work by the recorded clock.
            for handle, cal, t, i in self.openings:
                if t > self.now() and not handle.cancelled():
                    handle.cancel()
                    cal.open(t, i)
        await super().publish_phase_complete(stats, branch_stats=branch_stats)


class _LaneTurns:
    """Index plays by lane and first issued root, retaining the warmup origin of a resumed play."""

    def __init__(self):
        self.plays = defaultdict(dict)
        self.seen = set()

    def identify(self, phase, lane, root, key):
        plays = self.plays[phase, lane]
        play = plays.setdefault(root, len(plays))
        origin = self.plays["warmup", lane].get(root)
        identity = phase, lane, play, origin, tuple(key)
        _require(identity not in self.seen, "ambiguous lane play and source turn")
        self.seen.add(identity)
        return identity


def rank_reference(point, data, credits, links):
    """Join a diagnostic lifecycle to launches and exports, using only available completion pairs."""
    from contextlib import closing
    import orjson
    import sqlite3

    db = sqlite3.connect(credits.resolve(strict=True).as_uri()+"?mode=ro&immutable=1", uri=True)
    phases = ("warmup", "profiling")
    with closing(db):
        starts = {p: orjson.loads(raw) for p, raw in db.execute(
            "select phase_index,data from events where event='phase_start' and credit is null")}
        attempts = {(p, c): dict(lane=lane, root=root, sess=corr, key=(orjson.loads(raw)["dataset"], turn),
                                  credit=issue-starts[p]["start_ns"], returned=end-starts[p]["start_perf_ns"],
                                  cancelled=bool(cancelled), line=line)
                    for p, c, lane, root, corr, turn, issue, end, cancelled, line, raw in db.execute(
                        "select phase_index,credit,lifecycle.lane,root,corr,turn,issued_ns,receive_mono_ns,cancelled,"
                        "export_line,data from lifecycle join events using(phase_index,credit,root,corr,turn) "
                        "where event='issue'")}
        shifts = dict(db.execute("select event,count(*) from events where phase_index=1 and "
                                 "event in ('shift_all','shift_group') group by event"))
    _require(len(attempts) == data["coverage"]["attempts"], "incomplete native issue join")
    for _, r in _json_lines(links):
        if "warmup" in r["labels"] or "warmup_error" in r["labels"]:
            w = r["work"]
            attempts[0, r["observation"]["credit"]].update(rank=r["dp"], scheduled=w["scheduled"],
                                                          n=w["advancing"], tail=w["rows"]-w["advancing"])
    zero = starts[1]["start_perf_ns"]
    streams = []
    for d, rank in enumerate(data["ranks"]):
        stream = [[i, t-zero if t else None, u-zero if u else None, g, p, c]
                  for i, t, u, g, p, c in rank["rounds"]]
        streams.append(stream)
        done = {i: u for i, _, u, *_ in stream}
        for r in rank["requests"]:
            a = attempts[1, r["credit"]]
            _require(a["cancelled"] == bool(r["cancel"]) and a["returned"] == r["receipt"]-zero,
                     "receipt mismatch")
            final = r["chunks"][-1][0]
            a.update(rank=d, ready=r["ready"]-zero, start=r["start"]-zero, k=r["k"], isl=r["length"],
                     hit=r["hit"], replay=r["replay"], scheduled=r["scheduled"], n=r["n"], tail=r["tail"],
                     service=(done.get(final), done.get(final+r["n"])), first=r["first"])
    events = []
    load(point/"aiperf/profile_export.jsonl", events=events)
    index = _LaneTurns()
    by_id = {}
    for (p, c), a in sorted(attempts.items()):
        phase = phases[p]
        _require(a["lane"] is not None and "rank" in a, "missing lane or rank")
        identity = index.identify(phase, a["lane"], a["root"], a["key"])
        a.update(identity=identity, seq=c)
        by_id[identity] = a
        if a["cancelled"]:
            _require(a["line"] is None, "exported cancellation")
            continue
        x = events[a["line"]-1]
        origin = starts[p]["start_ns"]
        _require((phase, a["key"], a["root"], a["sess"], a["credit"]) ==
                 (x["phase"], x["key"], x["root"], x["sess"], x["credit"]-origin), "wrong export")
        a.update(start=x["start"]-origin, end=x["end"]-origin, error=x["error"], osl=x["osl"])
        if p:
            _require(not x["error"] and x["isl"] == a["isl"], "unsupported profile export")
            a["content"] = a["start"]+round(x["ttft"]*1e6)
            first, last = a["service"]
            if first is not None and last is not None:
                a["delivery"] = a["content"]-first, a["end"]-last, a["returned"]-a["end"]
        else:
            a["isl"] = x["isl"]
    return dict(engine=data["engine"], streams=streams, turns=by_id, shifts=shifts)


def _placement_sample(pool, length, draw):
    """Sample a diagnostic hit and replay for a turn. Respect page boundaries and never reuse a whole prompt."""
    if not pool:
        return 0, 0
    _, seen, hit, replay = pool[draw % len(pool)]
    if hit >= length or replay > hit or seen <= hit:
        return 0, 0
    return hit, replay


class RankSubstitution(RankForecast):
    """One clock and calibration. Passing a reference enables conditional, identity-matched inputs."""

    def __init__(self, calibration, calendar, seed, *, limits, lanes, cuts_s, reference=None, omit=(), variant="base"):
        import random

        super().__init__(calibration, calendar, seed, limits=limits)
        self.lanes = lanes
        self.cuts = tuple(cuts_s)
        _require(lanes > 0 and self.cuts and self.cuts[0] > 0 and
                 all(a < b for a, b in zip(self.cuts, self.cuts[1:])), "need lanes and increasing positive cuts")
        self.omit = set(omit)
        self.variant = variant
        self.reference = reference
        self.identities = _LaneTurns()
        self.choice = random.Random(seed)
        self.destinations = [r[2] for r in calibration["samples"]]
        _require(set(omit) <= {"warm", "arrival", "rank", "prompt", "advance", "release",
                               "cancel", "opening", "clock", "delivery", "callback", "length"}, "unknown omission")
        _require(variant in ("base", "balanced", "cold", "mean", "no_tail", "immediate", "open",
                             "no_callback", "no_delivery", "median_warm"), "unknown variant")
        _require(reference is not None or not omit, "missing reference")
        if reference is not None:
            _require(reference["engine"] == self.engine, "wrong reference engine")
        for cal in self.calendars:
            if "opening" in self.omit or variant == "open":
                cal.openings = [(t, i) for i, t, end, *_ in cal.rounds if t is not None and end is not None]
            if "clock" in self.omit:
                delay = round(st.median(end-t for _, t, end, *_ in cal.rounds if t is not None and end is not None))
                cal.done = {i: t+delay if t is not None and end is not None else None
                            for i, t, end, *_ in cal.rounds}

    def identify(self, phase, lane, root, key):
        identity = self.identities.identify(phase, lane, root, key)
        return identity, self.reference["turns"].get(identity) if self.reference else None

    def place(self, row, forced):
        a, now = row.get("observed"), row["credit"]
        def given(name):
            return a is not None and name not in self.omit
        if given("length"):
            row.update(isl=a["isl"])
            if not a["cancelled"]:
                row.update(limit=a["osl"], osl=a["osl"], error=False)
        length = row["isl"]
        lag = 0 if self.variant == "immediate" else self.delays["admission"]
        if given("arrival"):
            row.update(start=now+a["start"]-a["credit"])
            ready = now+a["ready"]-a["credit"]
        else:
            ready = row["start"]+lag
        if row["sess"] not in self.placement:
            dp = self.choice.choice(self.destinations)
            self.placement[row["sess"]] = len(self.placement) % len(self.calendars) if self.variant == "balanced" else dp
        rank = a["rank"] if given("rank") else self.placement[row["sess"]]
        pool = self.by_key.get(row["key"])
        hit, replay = _placement_sample(pool, length, self.choice.getrandbits(32))
        if not pool:
            self.totals["cold_default"] += 1
        if self.variant == "cold":
            hit = replay = 0
        if given("prompt"):
            hit, replay = a["hit"], a["replay"]
            _require(hit < length, "length substitution invalidates supplied reuse")
        n, last, cut, extra = _draw_verifies(self.rng, row["limit"], forced, self.engine)
        if self.variant == "mean":
            n = max(int(row["limit"] > 1), round((row["limit"]-1)/forced))
        tail = 0 if self.variant == "no_tail" else int(extra > 0)
        if given("advance") and (not a["cancelled"] or given("cancel")):
            n = a["n"]
        if given("release") and (not a["cancelled"] or given("cancel")):
            tail = a["tail"]
        row.update(ready=ready, rank=rank, hit=hit, replay=replay, scheduled=length-hit+replay,
                   n=n, last_width=last, cut=cut, extra_draw=extra, tail=tail)
        self.calendars[rank].add(row)

    def deliver(self, row):
        a = row.get("observed")
        d = self.delays
        first, last = row["pair"]
        f, l, callback = d["service_to_first"], d["service_to_last"]+d["last_to_export_end"], d["profiling"]
        if self.variant == "no_delivery":
            f = l = 0
        if self.variant == "no_callback":
            callback = 0
        if a and not a["cancelled"]:
            if "delivery" in a:
                if "delivery" not in self.omit:
                    f, l = a["delivery"][:2]
                if "callback" not in self.omit:
                    callback = a["delivery"][2]
            elif "delivery" not in self.omit:
                self.totals["unsupported_delivery"] += 1
                return False
        content = first+f
        end = last+l if row["n"] or (a and "delivery" in a and "delivery" not in self.omit) else content
        if content < row["start"] or end < content or end+callback < end:
            self.totals["invalid_order"] += 1
            return False
        length = row["limit"]
        row.update(content=content, end=end, receive=end+callback, steps=row["n"],
                   ttft=(content-row["start"])/1e6, itl=(end-content)/(length-1)/1e6 if length > 1 else None)
        return True

    def frozen(self, lengths, forced, gpus, *, send_s, grace_s, permissions=None):
        """Hold issue times fixed. The recorded cancellation mask censors partial answers unless removed."""
        _require(self.reference is not None, "need lifecycle for fixed issues")
        if permissions is not None:
            _require(not self.omit and self.variant == "base", "permissions require fixed diagnostic inputs")
            for cal, modes in zip(self.calendars, permissions, strict=True):
                cal.use_permissions(modes)
        stop = round(send_s * 1e9)
        deadline = stop + round(grace_s * 1e9)
        rows = []
        for a in self.reference["turns"].values():
            if a["identity"][0] != "profiling":
                continue
            cap = lengths[a["key"]][1] if a["cancelled"] else a["osl"]
            row = dict(observed=a, identity=a["identity"], key=a["key"], k=a["k"] if "rank" not in self.omit else a["seq"],
                       credit=a["credit"], start=a["credit"] if "arrival" in self.omit else a["start"],
                       isl=a["isl"], limit=cap, osl=cap, root=a["root"], sess=a["sess"],
                       cancelled=a["cancelled"] and "cancel" not in self.omit, returned=a["returned"], end=None)
            self.place(row, forced)
            rows.append(row)
        for cal in self.calendars:
            for t, i in cal.openings:
                for row in cal.open(t, i):
                    if row["cancelled"] or "pair" not in row or not self.deliver(row):
                        continue
                    row["returned"] = row["receive"]
                    if row["end"] > deadline:
                        row["cancelled"] = True
        good = [r for r in rows if not r["cancelled"] and r["end"] is not None]
        return dict(prediction=_feedback_summary(good, stop, gpus),
                    audit=self.compare(rows), clock=self.audit())

    def _cut_totals(self, rows, cuts):
        """Cumulative issues by lane and work by rank, excluding issues at the cut itself."""
        from bisect import bisect_right
        from collections import Counter

        warm = cuts == (None,)
        edges = [] if warm else [t * 10**9 for t in cuts]
        bins = [(Counter(), Counter(), Counter(), Counter()) for _ in cuts]
        for row in rows:
            i = 0 if warm else bisect_right(edges, row["credit"])
            if i == len(cuts):
                continue
            lane, ranks, prompt, decode = bins[i]
            lane[row["identity"][1]] += 1
            if warm:
                row = row.get("observed", row)
            if row is not None and "rank" in row:
                d = row["rank"]
                ranks[d] += 1
                prompt[d] += row["scheduled"]
                decode[d] += row["n"] + row["tail"]
        for i, counts in enumerate(bins):
            if i:
                for current, previous in zip(counts, bins[i-1]):
                    current.update(previous)
            yield counts[0], [[x[d] for d in range(len(self.calendars))] for x in counts[1:]]

    def compare(self, rows, warm=None):
        from collections import Counter

        result = {}
        for phase, simulated in (("warmup", warm), ("profiling", rows)):
            if simulated is None:
                continue
            observed = [r for r in self.reference["turns"].values() if r["identity"][0] == phase]
            prefix = next((i for i, (a, b) in enumerate(zip(observed, simulated))
                           if a["identity"] != b["identity"]), min(len(observed), len(simulated)))
            def edge(xs):
                if prefix == len(xs):
                    return None
                r = xs[prefix]
                return [r["identity"][1], r["key"][1], r["credit"]]
            stats = Counter()
            for r in simulated:
                a = r["observed"]
                if a is None:
                    continue
                stats.update(matched=1, lag_l1=abs(r["credit"]-a["credit"]))
                if phase == "profiling":
                    stats.update(rank=int(a["rank"] == r["rank"]), work=int(a["scheduled"] == r["scheduled"]),
                                 same_n=int(a["n"] == r["n"]), same_tail=int(a["tail"] == r["tail"]),
                                 work_l1=abs(a["scheduled"]-r["scheduled"]))
                if not a["cancelled"] and not r["cancelled"] and r["end"] is not None:
                    stats.update(paired=1, response_l1=abs((r["end"]-r["start"])-(a["end"]-a["start"])),
                                 return_l1=abs((r["returned"]-r["credit"])-(a["returned"]-a["credit"])))
            cuts = {}
            edges = (None,) if phase == "warmup" else self.cuts
            for sec, (actual, aw), (model, mw) in zip(
                    edges, self._cut_totals(observed, edges), self._cut_totals(simulated, edges)):
                cuts[str(sec)] = dict(issued=[sum(actual.values()), sum(model.values())],
                                      lane_extra=sum((model-actual).values()), lane_missing=sum((actual-model).values()),
                                      equal_lanes=sum(actual[i] == model[i] for i in range(self.lanes)),
                                      observed=aw, generated=mw)
            result[phase] = dict(prefix=prefix, actual=edge(observed), simulated=edge(simulated), counts=stats, cuts=cuts)
        activity = defaultdict(Counter)
        for rank, cal in enumerate(self.calendars):
            for i, gate, (g, p, c), (n, tokens, chunks), _ in cal.activity():
                cut = 0 if gate is None else next((t for t in self.cuts if gate < t*10**9), self.cuts[-1])
                activity[str(cut)].update(local=1, g=g, p=p, c=c, rows=n, tokens=tokens, chunks=chunks,
                                          same=int((g, p, c) == (n, tokens, chunks)))
                if (g, p, c) != (n, tokens, chunks) and gate is not None:
                    first = [gate, rank, i, g, p, c, n, tokens, chunks]
                    result["first_local"] = min(first, result.get("first_local", first))
        result["activity"] = activity
        result["shifts"] = self.reference["shifts"]
        return result


class _SubstitutionRouter(_RankRouter):
    """Match structural identities without relying on global issue order or passing a target to a forecast."""

    def record_lane(self, root, lane):
        _require(self.lanes.setdefault(root, lane) == lane, "tree changed lanes")

    async def send_credit(self, credit):
        try:
            await self._issue(credit)
        except Exception as exc:
            # Some manager tasks turn a router exception into a failed child.
            self.clock.issue_failure = exc
            raise

    async def _issue(self, credit):
        key = credit.conversation_id, credit.turn_index
        root = credit.effective_root_correlation_id
        lane = self.lanes[root]
        identity, a = self.clock.identify(self.phase, lane, root, key)
        now = self.now()
        lag, duration, isl, osl, _, _ = self.bank.draw(self.phase, key)
        row = dict(key=key, k=credit.id, credit=now, start=now+lag, isl=isl, osl=osl,
                   root=root, sess=credit.x_correlation_id, identity=identity, observed=a,
                   error=osl is None, cancelled=False, end=None, receive=None)
        handle = None
        if self.phase == "warmup":
            if self.clock.variant == "median_warm":
                duration = round(lag+self.bank.defaults[self.phase][1]*1e6)
            row.update(end=now+duration, receive=now+duration+self.fit.delays["warmup"])
            if a and "warm" not in self.clock.omit:
                row.update(start=now+a["start"]-a["credit"], end=now+a["end"]-a["credit"],
                           receive=now+a["returned"]-a["credit"], isl=a["isl"], osl=a["osl"], error=a["error"])
            handle = self.loop.call_at(self.origin+row["receive"]/1e9, self._return, credit)
        else:
            if osl is None:
                row["isl"], osl = self.bank.lengths[key]
            row["limit"] = osl
            self.clock.place(row, self.forced)
        self.sent[self.phase].append(row)
        self.pending[credit.id] = credit, row, handle

    def _open(self, cal, t, i):
        for row in cal.open(t, i):
            if row["cancelled"] or "pair" not in row:
                continue
            if not self.clock.deliver(row):
                continue
            _require(self.now() <= row["receive"], "return before opening")
            credit, _, _ = self.pending[row["k"]]
            handle = self.loop.call_at(self.origin+row["receive"]/1e9, self._return, credit)
            self.pending[credit.id] = credit, row, handle


def _observe_manager(router):
    """Count actual handle replacements and pending predecessor submissions in the installed scheduler."""
    from contextlib import ExitStack
    from unittest.mock import patch
    from aiperf.common.loop_scheduler import LoopScheduler
    from aiperf.timing.replay_dependencies import ReplayBarrierCoordinator, ReplayTurnKey

    stack = ExitStack()
    counts = router.counts
    if isinstance(router, _SubstitutionRouter):
        from aiperf.timing.strategies.agentic_replay import AgenticReplayStrategy
        assign = AgenticReplayStrategy._mint_marker_for_session
        router.lanes = {}

        def attach(strategy, root_correlation_id, conversation_id, trajectory_index):
            router.record_lane(root_correlation_id, trajectory_index)
            return assign(strategy, root_correlation_id, conversation_id, trajectory_index)

        stack.enter_context(patch.object(AgenticReplayStrategy, "_mint_marker_for_session", attach))

    def observe(method, name):
        def shift(scheduler, *args, **kwargs):
            before = len(scheduler._handles)
            if name == "shift_group":
                group = args[0] if args else kwargs["group_id"]
                before = len(scheduler._pending_ids_by_group.get(group, ()))
            result = method(scheduler, *args, **kwargs)
            if result > 0 and router.phase == "profiling":
                counts[name] += before
                counts[name+"_calls"] += 1
                counts[name+"_ns"] += round(result*1e9)
            return result
        return shift

    submit = ReplayBarrierCoordinator.submit

    async def observed(coordinator, turn, *args, **kwargs):
        result = await submit(coordinator, turn, *args, **kwargs)
        if router.phase == "profiling":
            state = coordinator._roots.get(turn.effective_root_correlation_id)
            counts["submit"] += 1
            if state and ReplayTurnKey(turn.conversation_id, turn.turn_index) in state.pending:
                counts["deferred"] += 1
        return result

    for key, name in (("cap_pending_delay", "shift_all"), ("cap_pending_delay_for_group", "shift_group")):
        stack.enter_context(patch.object(LoopScheduler, key, observe(getattr(LoopScheduler, key), name)))
    stack.enter_context(patch.object(ReplayBarrierCoordinator, "submit", observed))
    return stack


def service_replay(donor, corpus, calibration, gpus, forced, clock=None, *, graph_lengths=None):
    """Replay a donor. Optional graph_lengths must come from _agentx_graph for this corpus and run."""
    from pathlib import Path

    run = _agentx_run(donor)
    graph, lengths = _agentx_graph(corpus, run) if graph_lengths is None else graph_lengths
    events = []
    load(Path(donor) / "aiperf/profile_export.jsonl", events=events)
    bank = _ResponseBank(events, lengths, invalid_returns=True)
    phase, = run.cfg.get_profiling_phases()
    _require(phase.duration > 0 and forced > 0 and gpus > 0, "invalid replay parameters")
    counts = {}

    def factory(bank, loop):
        router_class = _RankRouter if isinstance(clock, RankForecast) else _ServiceRouter
        if isinstance(clock, RankSubstitution):
            router_class = _SubstitutionRouter
        router = router_class(bank, loop, calibration, clock, forced)
        counts["manager"] = router.counts
        return router

    sent, lanes, primers, branches = _agentx_forecast(run, graph, bank, factory)
    rows = sent["profiling"]
    _require(all("returned" in r for phase_rows in sent.values() for r in phase_rows), "missing virtual return")
    good = [r for r in rows if not r["cancelled"] and not r["error"]]
    counts.update(lanes=len(lanes), primers=primers, warm=len(sent["warmup"]),
                  warm_errors=sum(r["error"] for r in sent["warmup"]), issued=len(rows),
                  cancelled=sum(r["cancelled"] for r in rows), errors=sum(r["error"] for r in rows),
                  branches=branches["profiling"], defaults=bank.defaults, fallback=dict(bank.misses))
    if clock is not None:
        counts.update(clock=clock.audit(), successful_steps=sum(r["steps"] for r in good))
    if isinstance(clock, RankSubstitution):
        _require(not counts["branches"].get("children_errored"), "unexpected failed child")
    if isinstance(clock, RankSubstitution) and clock.reference:
        counts["matching"] = clock.compare(rows, sent["warmup"])
    return dict(counts=counts, delays=calibration.delays, calibration=calibration.counts,
                prediction=_feedback_summary(good, counts["manager"]["profiling_stop_ns"], gpus))


def rank_choices(fit):
    """Compare consecutive diagnostic visits to each repeated turn, without using a visit to predict itself."""
    from collections import Counter

    prior, sample = {}, {}
    counts = Counter()
    for credit, key, rank, length, hit, replay in fit["samples"]:
        key = tuple(key)
        if key in prior:
            previous, dp, n, h, r = prior[key]
            counts["repeats"] += 1
            counts["rank"] += dp == rank
            counts["length"] += n == length
            counts["cost"] += n-h+r == length-hit+replay
            counts["cost_l1"] += abs(n-h+r-(length-hit+replay))
            if dp == rank and n == length:
                counts["same_inputs"] += 1
                counts["different_hit"] += hit != h
                if not sample and hit != h:
                    sample = dict(key=key, dp=dp, length=n, before=(previous, h, r), after=(credit, hit, replay))
        prior[key] = credit, rank, length, hit, replay
    return dict(counts=counts, example=sample)


def rank_validation(point, gpus):
    """Score the evaluation exports after predictions have been frozen. No corpus or fit needed."""
    _, stop, good = _service_exports(point)
    return _feedback_summary(good, stop, gpus)


def _service_exports(point):
    from pathlib import Path

    root = Path(point) / "aiperf"
    events = []
    load(root / "profile_export.jsonl", events=events)
    (_, stop), = _PROFILE_SEND.findall((root / "aiperf.log").read_text())
    good = [r for r in events if r["phase"] == "profiling" and not r["error"] and not r["cancelled"]]
    return events, int(stop), good


def rank_errors(prediction, target, repeat=None):
    """Report absolute residuals in original units and compare production predictions with partner spreads."""
    keys = ("n", "inputs", "outputs", "span_s", "ttft_p50_s", "ttft_p90_s", "late", "p90_ms",
            "total_tput_per_gpu", "intvty_p90")
    return dict(delta={k: prediction[k]-target[k] for k in keys},
                tests=service_errors(prediction, target, repeat) if repeat else None)


def service_validation(point, corpus, gpus):
    """Reduce a held-out client only after forecasting, including graph checks and score denominators."""
    graph, lengths = _agentx_graph(corpus, _agentx_run(point))
    events, stop, good = _service_exports(point)
    observed = _agentx_observed(events, graph, stop)
    return dict(graph=observed["counts"], measured=_feedback_summary(good, stop, gpus))


def service_errors(prediction, target, repeat):
    """Signed relative holdout errors against the relative sample SD of two controls."""
    out = {}
    for k in ("total_tput_per_gpu", "intvty_p90"):
        pair = target[k], repeat[k]
        spread = st.stdev(pair) / st.mean(pair)
        error = prediction[k] / target[k] - 1
        out[k] = dict(error=prediction[k]-target[k], relative=error, spread=spread, within=abs(error) <= spread)
    return out


def _agentx_draws(new, order, warm_roots, empty, lengths):
    """Test sequential reuse after the handoff burst, allowing one missing export at a time."""
    if not 0 <= empty <= len(new):
        raise ValueError("invalid count of handoff roots")
    cursor = (warm_roots + empty) % len(order)
    gaps = []
    for i in range(empty, len(new)):
        if new[i][1] != order[cursor]:
            if i == empty or new[i][1] != order[(cursor + 1) % len(order)]:
                return dict(aligned=False, failed_at=i)
            key = order[cursor], 0
            gaps.append(dict(key=key, lengths=lengths[key], before=new[i - 1], after=new[i]))
            cursor = (cursor + 1) % len(order)
        cursor = (cursor + 1) % len(order)
    return dict(aligned=True, burst=empty, first=new[empty:empty + 1], observed=len(new) - empty, gaps=gaps)


def _agentx_observed(events, graph, stop, lanes=None, lengths=None):
    """Check graph constraints within each observed tree, never across repeated visits."""
    from bisect import bisect_left, bisect_right
    from collections import Counter

    meta = {c.conversation_id: c for c in graph.conversations}
    branches = {b.branch_id: b for c in meta.values() for b in c.branches}
    counts, examples = Counter(), {}
    warm = {r["root"] for r in events if r["phase"] == "warmup"}
    profile = [r for r in events if r["phase"] == "profiling"]
    new, drains = [], []
    for e in events:
        cid, i = e["key"]
        t = meta[cid].turns[i]
        if e["source"] != (t.source_trace_id, t.source_outer_idx, t.source_inner_idx):
            raise ValueError(f"source mismatch at {cid} turn {i}")
        counts[e["phase"]] += 1
        counts[e["phase"] + "_errors"] += int(e["error"])
        counts["cancelled"] += int(e["cancelled"])
    counts["warm_roots"] = len(warm)
    for root, tree in _by(profile, "root").items():
        seen = {e["key"]: e for e in tree}
        if len(seen) != len(tree):
            raise ValueError(f"repeated turn within tree {root}")
        counts["roots"] += 1
        counts["resumed"] += root in warm
        last = max(tree, key=lambda e: e["end"])
        if all((cid, len(meta[cid].turns) - 1) in seen for cid, _ in seen):
            drains.append((last["end"], root))
        for e in tree:
            cid, i = e["key"]
            turn = meta[cid].turns[i]
            if not i and meta[cid].is_root and root not in warm:
                new.append((e["credit"], cid, root))
            if meta[cid].is_root and i + 1 == len(meta[cid].turns) and last["end"] > e["end"]:
                counts["outlived"] += 1
                examples.setdefault("outlived", [root, e["key"], e["end"], last["key"], last["end"]])
            for b in turn.branch_ids:
                for child in branches[b].child_conversation_ids:
                    first = seen.get((child, 0))
                    if first:
                        counts["spawn"] += 1
                        if first["credit"] < e["end"]:
                            counts["overlap"] += 1
                            examples.setdefault("overlap", [root, e["key"], e["credit"], e["end"], child,
                                                            first["credit"], turn.timestamp_ms, turn.api_time_ms,
                                                            branches[b].start_timestamp_ms, meta[child].turns[0].timestamp_ms])
            deps = [(p.conversation_id, p.turn_index) for p in turn.replay_predecessors]
            joins = [(child, len(meta[child].turns) - 1) for p in turn.prerequisites
                     for child in branches[p.branch_id].child_conversation_ids]
            for tag, keys in (("edge", deps), ("join", joins)):
                counts[tag + "_absent"] += sum(k not in seen for k in keys)
                for k in keys:
                    if k in seen:
                        counts[tag] += 1
                        counts[tag + "_early"] += seen[k]["end"] > e["credit"]
            prev = seen.get((cid, i - 1))
            if prev is None:
                continue
            due = prev["end"] + round((turn.delay_ms or 0) * 1e6)
            counts["pairs"] += 1
            counts["before_end"] += e["credit"] < prev["end"]
            counts["near"] += abs(e["credit"] - due) <= 10_000_000
            if e["credit"] < due - 10**9:
                counts["advanced"] += 1
                if abs(e["credit"] - prev["end"] - 300 * 10**9) < 10_000_000:
                    examples.setdefault("cap", [root, e["key"], prev["end"], turn.delay_ms, e["credit"]])
            frontier = max((seen[k] for k in deps + joins if k in seen), key=lambda r: r["end"], default=None)
            if frontier and frontier["end"] > due + 10**9:
                counts["blocked"] += 1
                if abs(e["credit"] - frontier["end"]) <= 10_000_000:
                    counts["explained"] += 1
                    tag = "join_wait" if frontier["key"] in joins else "edge_wait"
                    examples.setdefault(tag, [root, e["key"], prev["end"], turn.delay_ms,
                                               frontier["key"], frontier["end"], e["credit"]])
    drains.sort()
    ends = [d[0] for d in drains]
    order = [c.conversation_id for c in meta.values() if c.is_root]
    new.sort()
    counts["new"] = len(new)
    if lanes is not None:
        examples["draws"] = _agentx_draws(new, order, len(warm), lanes - counts["resumed"], lengths)
    counts["drain_candidates"] = len(drains)
    for i, (credit, cid, root) in enumerate(new):
        if i and order[(order.index(new[i - 1][1]) + 1) % len(order)] == cid:
            counts["sequential"] += 1
        a, b = bisect_left(ends, credit - 10_000_000), bisect_right(ends, credit)
        counts["near_drains_" + ("many" if b - a > 1 else str(b - a))] += 1
        if b - a > 1:
            examples.setdefault("ambiguous", [credit, cid, root, drains[a:b]])
    counts["error_followed"] = sum(r["error"] and any(u["key"][1] == r["key"][1] + 1
                                    for u in profile if u["sess"] == r["sess"]) for r in profile)
    counts["completed_by_stop"] = sum(e["end"] <= stop for e in profile)
    counts["issued_after_stop"] = sum(e["credit"] > stop for e in profile)
    return dict(counts=dict(counts), examples=examples, first_new=new[:2])


def _agentx_hour(label, point, graph, lengths, run):
    from collections import Counter
    from pathlib import Path

    path, agg = point_files(point)
    gpus = json.loads(Path(agg).read_text())["num_gpus"]
    text = Path(path).with_name("aiperf.log").read_text()
    marks = _PROFILE_SEND.findall(text)
    if len(marks) != 1:
        raise ValueError("expected one profile")
    start, stop = map(int, marks[0])
    events = []
    load(path, events=events)
    observed = _agentx_observed(events, graph, stop, run.cfg.get_profiling_phases()[0].concurrency, lengths)
    bank = _ResponseBank(events, lengths)
    sent, lanes, primers, branches = _agentx_forecast(run, graph, bank)
    recorded = [(int(i), int(k), int(n), int(m), cid) for i, k, n, m, cid in re.findall(
        r"lane=(\d+)  sample_time= *\d+%  root_next= *(\d+)/.*?live=(\d+) ready=(\d+)  trace_id=(\S+)", text)]
    if recorded != lanes:
        raise ValueError(f"{label}: initial trajectory table differs from the installed sampler")
    phase, = run.cfg.get_profiling_phases()
    cutoff = round(phase.duration * 1e9)
    deadline = cutoff + round(phase.grace_period * 1e9)
    selected = [e for e in sent["profiling"] if e["end"] <= deadline]
    success = [e for e in events if e["phase"] == "profiling" and not e["error"] and not e["cancelled"]]

    def issued(rows, origin):
        return [sum(origin + j * 900 * 10**9 <= r["credit"] < origin + (j + 1) * 900 * 10**9
                    for r in rows) for j in range(4)]

    out = dict(label=label, observed=observed, fallback=dict(bank.misses), defaults=bank.defaults,
               lanes=len(lanes), primers=primers, branches=branches, conversations=len(graph.conversations),
               turns=len(lengths),
               first=min(e["credit"] for e in events if e["phase"] == "warmup"),
               last=max(e["end"] for e in events if e["phase"] == "warmup"),
               quarters=issued(success, start), predicted_quarters=issued(selected, 0),
               timed_out=len(sent["profiling"]) - len(selected),
               warm_sent=len(sent["warmup"]), sent=len(sent["profiling"]),
               measured=_feedback_summary(success, stop, gpus), prediction=_feedback_summary(selected, cutoff, gpus))

    def keys(rows):
        return Counter(e["key"] for e in rows)

    return out, keys(success), keys(selected), keys(e for e in events if e["phase"] == "warmup"), keys(sent["warmup"])


def _agentx_errors(measured, target, prediction):
    """Signed holdout errors and two-hour sample spreads, in the original units."""
    return {k: dict(error=prediction[k] - target[k], sd=st.stdev((measured[k], target[k])))
            for k in ("n", "inputs", "outputs", "total_tput_per_gpu", "intvty_p90", "late")}


def _agentx_pairs(inputs, path):
    """Evaluate only after generating both predictions, using the other hour as the held-out endpoint."""
    graph = None
    results = []
    for arg in inputs:
        label, point = parse_input(arg)
        run = _agentx_run(point)
        if graph is None:
            graph, lengths = _agentx_graph(path, run)
            dataset = run.cfg.get_default_dataset()
            phase, = run.cfg.get_profiling_phases()
        if run.cfg.get_default_dataset() != dataset or phase != run.cfg.get_profiling_phases()[0]:
            raise ValueError("replay requires the same dataset and timing configuration")
        results.append(_agentx_hour(label, point, graph, lengths, run))
    for i, (out, donor, pred, dwarm, primer) in enumerate(results):
        target, actual, _, warm, _ = results[i ^ 1]
        out["comparison"] = _agentx_errors(out["measured"], target["measured"], out["prediction"])
        out.update(donor_matched=sum((donor & pred).values()), warm_donor_matched=sum((dwarm & primer).values()),
                   target=target["label"], matched=sum((actual & pred).values()), warm_matched=sum((warm & primer).values()))
    return [r[0] for r in results]


# AgentX credit observer v1. Keep joins on disk: a profile can contain millions of
# events, and a push may finish long after the corresponding credit was returned.
_PHASES = ("warmup", "profiling")
_BOUNDARIES = ("setup", "workers_ready", "phase_start", "sending_stop", "phase_end")
_TIMERS = {"arm", "shift_all", "shift_group", "fire", "timer_cancel"}
_JOINS = {"join_wait", "deadline", "deadline_expired", "satisfied", "rollback", "join_release"}
_MANAGER = set(_BOUNDARIES) | _TIMERS | _JOINS | set("""
    phase_cancel drain_timeout worker_ready worker_shutdown cancel_send cancel_sent first_release
    lane_release quota_defer primer accelerated_warmup accelerated handoff resume continuation
    recycle_attempt recycle schedule tree_open descendant_done root_done tree_release barriers_active
    pause_releases frontier deferred predecessor_done released seed abandoned submit pre_child branch
    spawn_child delay_child child_stopped child_error lane_slot ready session_slot prefill_wait
    prefill_slot refused issue assign dispatched receive unregistered late counted session_release
""".split())
_WORKER = set("""
    drop task_done retry_return cancel_receive return return_sent request first_sent content
    result_queued result_pushed result_failed send http_end
""".split())
_PROCESS = {"start", "end", "shutdown"}
_NUMBERED = _WORKER | set("""
    issue assign dispatched receive unregistered late counted session_release first_release
    predecessor_done spawn_child
""".split())
_CLOCK_SLACK = 1_000_000_000  # sanity bound for preemptible clock samples


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json_lines(path):
    with open(path, "rb") as stream:
        for n, line in enumerate(stream, 1):
            _require(line.endswith(b"\n"), f"{path}:{n}: partial line")
            try:
                r = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
            _require(isinstance(r, dict), f"{path}:{n}: expected an object")
            yield n, r


def _credit_phase(phase, index):
    if phase == "warmup" and index is None:
        return 0
    if phase == "profiling" and type(index) is int and index == 0:
        return 1
    _require(phase is None and index is None, f"invalid native phase {phase}/{index}")


def _credit_stream(path, service, pid, prefix=None):
    previous = 0
    ended = False
    allowed = {"spawn"} if service == "controller" else _MANAGER if service == "timing_manager" else _WORKER
    allowed = allowed.union(_PROCESS)
    if prefix is not None and service == "controller":
        allowed.add("kill_request")
    for n, r in _json_lines(path):
        name = r["event"]
        where = f"{path.name}:{n} {name}"
        _require(not ended and r["v"] == 1 and r["seq"] == n and r["service"] == service
                 and r["pid"] == pid and (name == "start") == (n == 1), f"{where}: identity/sequence")
        _require(name in allowed, f"{where}: unexpected event or observation loss")
        if name in _NUMBERED:
            _require(type(r["credit"]) is int and r["credit"] >= 0, f"{where}: credit")
            if name not in ("first_release", "cancel_receive") and not name.startswith("result_"):
                _require(type(r["issued_ns"]) is int and r["corr"] and type(r["turn"]) is int,
                         f"{where}: credit identity")
        else:
            _require("credit" not in r, f"{where}: unexpected credit")
        mono, wall, end = r["mono_ns"], r["wall_ns"], r["anchor_end_ns"]
        _require(all(type(x) is int and x > 0 for x in (mono, wall, end)) and previous <= mono <= end,
                 f"{where}: monotonic anchor")
        if name in ("start", "end"):
            _require(0 <= mono - r["perf_ns"] <= _CLOCK_SLACK, f"{where}: perf clock")
        if name in ("shutdown", "end"):
            _require(r["dropped"] == 0, f"{where}: dropped events")
        if name == "end":
            _require(r["previous"] == n - 1, f"{where}: footer sequence")
            ended = True
        previous = end
        if prefix is not None:
            r["raw_phase_index"] = r["phase_index"]
            r["phase_index"] = _credit_phase(r["phase"], r["phase_index"])
        yield r
    if not ended and previous and prefix is not None and service.startswith("worker_") and name == "shutdown":
        prefix[service] = (pid, n, mono)
    else:
        _require(ended, f"{path}: missing end")


def _credit_roster(directory):
    files = {}
    pids = set()
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as stream:
            header = json.loads(stream.readline())
        service, pid = header["service"], header["pid"]
        _require(service in ("controller", "timing_manager") or re.fullmatch(r"worker_[0-9a-f]{8}", service),
                 f"{path}: unknown service {service}")
        _require(type(pid) is int and pid > 0 and service not in files and pid not in pids,
                 f"{path}: duplicate or invalid service/PID")
        files[service] = (pid, path)
        pids.add(pid)
    return files


def _credit_timer(live, r):
    name, timer, handle = r["event"], r["timer"], r["handle"]
    target = tuple(r.get(k) for k in ("phase_index", "action", "corr", "turn", "lane"))
    _require(r["action"] and r["loop_s"] >= 0 and math.isfinite(r["loop_s"])
             and (r["when_s"] is None or math.isfinite(r["when_s"])),
             "invalid timer clock")
    if name == "arm":
        _require(timer not in live, "duplicate live timer")
        live[timer] = (handle, target, r["seq"], r["loop_s"])
    else:
        _require(timer in live, "timer without arm")
        expected, identity, arm, loop = live.pop(timer)
        _require((handle, target) == (expected, identity) and r["loop_s"] >= loop, "timer handle/clock mismatch")
        if name.startswith("shift_"):
            _require(0 < r["shift_s"] < math.inf and math.isfinite(r["target_s"]) and r["replacement"] != handle,
                     "invalid timer shift")
            live[timer] = (r["replacement"], target, arm, r["loop_s"])
        return arm
    return r["seq"]


def _credit_arrivals(r):
    from itertools import accumulate
    first, count, deltas = r["first_perf_ns"], r["count"], r.pop("delta_ns")
    _require(type(count) is int and count >= 0 and len(deltas) == max(0, count - 1)
             and (first is None if not count else type(first) is int)
             and all(type(d) is int and d >= 0 for d in deltas), "invalid content deltas")
    r["arrivals_perf_ns"] = list(accumulate(deltas, initial=first)) if count else []


def _credit_schema(db):
    db.executescript("""
        PRAGMA cache_size=-16384;
        PRAGMA temp_store=FILE;
        CREATE TABLE events (phase_index, credit, corr, turn, root, lane, event, seq, arm_seq, data);
        CREATE INDEX edges ON events(phase_index,credit) WHERE credit IS NOT NULL;
        CREATE INDEX scheduling ON events(phase_index,corr,turn) WHERE credit IS NULL;
        CREATE TABLE roots (phase_index, root, lane, open_seq, release_seq, cause, lane_release_seq,
                            reused_from, PRIMARY KEY(phase_index,root)) WITHOUT ROWID;
        CREATE TABLE handoffs (corr, turn, root, lane, dataset, parent, blocked, offset_ms, handoff_seq, resume_seq,
                               PRIMARY KEY(corr,turn)) WITHOUT ROWID;
        CREATE TABLE branches (phase_index, child, parent, turn, prerequisite, seq, resolved_seq,
                               UNIQUE(phase_index,child,parent,turn,prerequisite));
        CREATE UNIQUE INDEX child_background ON branches(phase_index,child) WHERE prerequisite IS NULL;
        CREATE TABLE exports (phase_index, credit, line, request TEXT UNIQUE NOT NULL, metadata, error, included,
                              PRIMARY KEY(phase_index,credit)) WITHOUT ROWID;
        CREATE TABLE attempts (phase_index, credit, issued_ns, root, corr, turn, worker,
                               request TEXT UNIQUE, result_request TEXT UNIQUE, response_id, response_header,
                               issued_perf_ns, send_perf_ns, receive_mono_ns, issued_during, sent_during, received_during,
                               disposition, cancel_found, cancelled, error, prefill_release, result,
                               content_count, partial, release_evidence,
                               PRIMARY KEY(phase_index,credit), UNIQUE(phase_index,corr,turn)) WITHOUT ROWID;
        CREATE VIEW lifecycle AS
          SELECT a.*,CASE a.phase_index WHEN 0 THEN 'warmup' ELSE 'profiling' END AS phase,
                 r.lane,r.reused_from,r.release_seq,r.cause AS tree_release,
                 x.line AS export_line,x.included,x.error AS export_error
          FROM attempts a LEFT JOIN roots r USING(phase_index,root)
                          LEFT JOIN exports x USING(phase_index,credit);
    """)


def _credit_tree(db, lanes, r):
    name, i, seq, root = r["event"], r["phase_index"], r["seq"], r["root"]
    key = i, root
    db.execute("INSERT OR IGNORE INTO roots(phase_index,root) VALUES (?,?)", key)
    if r.get("lane") is not None:
        lane = r["lane"]
        _require(db.execute("UPDATE roots SET lane=? WHERE phase_index=? AND root=? AND (lane IS NULL OR lane=?)",
                            (lane, *key, lane)).rowcount, "conflicting root lane")
    if name in ("handoff", "resume"):
        _require(i == (0 if name == "handoff" else 1), "handoff phase")
        if "turn" in r:
            state = tuple(r[k] for k in ("corr", "turn", "root", "lane", "dataset", "parent", "blocked", "offset_ms"))
            if name == "handoff":
                db.execute("INSERT INTO handoffs VALUES(?,?,?,?,?,?,?,?,?,NULL)", (*state, seq))
            else:
                # A lane with no live warmup state can resume a freshly drawn root.
                db.execute("UPDATE handoffs SET resume_seq=? WHERE corr=? AND turn=? AND root=? AND lane=? "
                           "AND dataset=? AND parent IS ? AND blocked=? AND offset_ms=? AND resume_seq IS NULL",
                           (seq, *state))
    elif name == "tree_open":
        _require(db.execute("UPDATE roots SET open_seq=? WHERE phase_index=? AND root=? AND open_seq IS NULL",
                            (seq, *key)).rowcount, "duplicate tree open")
    elif name == "tree_release":
        cause = "teardown" if r["teardown"] else "drained"
        _require(db.execute("UPDATE roots SET release_seq=?,cause=? WHERE phase_index=? AND root=? "
                            "AND open_seq IS NOT NULL AND release_seq IS NULL", (seq, cause, *key)).rowcount,
                 "tree release without live tree")
    elif name == "lane_release":
        _require(db.execute("UPDATE roots SET lane_release_seq=? WHERE phase_index=? AND root=? "
                            "AND lane_release_seq IS NULL AND (open_seq IS NULL OR cause='drained')",
                            (seq, *key)).rowcount, "lane release before tree drain or duplicate")
        if r["lane"] is not None:
            _require((i, lane) not in lanes, "ambiguous lane release")
            lanes[i, lane] = root
    elif name == "recycle":
        old = lanes.pop((i, lane), None)
        _require(old is not None and old != root, "recycle without unique lane release")
        db.execute("UPDATE roots SET reused_from=? WHERE phase_index=? AND root=?", (old, *key))


def _credit_branch(db, r):
    name, i = r["event"], r["phase_index"]
    if name == "branch":
        db.execute("INSERT INTO branches VALUES(?,?,?,?,?,?,NULL)",
                   (i, r["child"], r["parent"], r["turn"], r["prerequisite"], r["seq"]))
        return
    if name in ("satisfied", "rollback"):
        _require(db.execute("UPDATE branches SET resolved_seq=? WHERE phase_index=? AND child=? AND parent=? "
                            "AND turn=? AND prerequisite=? AND resolved_seq IS NULL",
                            (r["seq"], i, r["child"], r["corr"], r["turn"], r["prerequisite"])).rowcount == 1,
                 "missing or ambiguous branch edge")
    waiting = []
    seen = set()
    for key, expected, completed, registered in r["requirements"]:
        _require(key not in seen and 0 <= completed <= expected and type(registered) is bool,
                 "invalid branch requirement")
        seen.add(key)
        if not registered or completed < expected:
            waiting.append(key)
    if name in ("satisfied", "rollback"):
        _require(r["prerequisite"] in seen, "unknown branch prerequisite")
    r["waiting_for"] = waiting
    if name == "join_release":
        _require(not waiting and r["deadline_elapsed"], "join released before requirements or deadline")


def _credit_log(path, phases, workers, cancellations, native=False):
    marks, batches, registrations = [], [], set()
    with path.open() as stream:
        for line in stream:
            m = PROFILE_BOUNDS.search(line)
            if m:
                marks.append(tuple(map(int, m.groups())))
            m = re.search(r"Sent cancellation requests for (\d+) in-flight credits across (\d+) workers", line)
            if m:
                batches.append(tuple(map(int, m.groups())))
            if native:
                m = re.search(r"Registered Worker \(id: '(worker_[0-9a-f]{8})'\)", line)
            else:
                m = re.search(r"Worker registered: (worker_[0-9a-f]{8})\b", line)
            if m:
                registrations.add(m[1])
    profile = phases[1]
    _require(marks == [(profile["start_ns"], profile["stop_ns"], profile["end_ns"])], "profile log boundaries")
    _require(registrations == workers or (not native and not registrations), "client log worker roster")
    _require(batches == [(sum(group.values()), len(group)) for group in cancellations if group],
             "client log cancellation totals")
    return len(registrations)


class _CreditRouting:
    def __init__(self, workers):
        self.workers = workers
        self.registered = set()
        self.ready = set()
        self.live = {}
        self.snapshot = {}
        self.pending = {}
        self.batches = [{}, {}]
        self.sending = None

    def register(self, r):
        w = r["worker"]
        _require(w in self.workers and (w in self.ready) == (r["event"] == "worker_shutdown"),
                 "worker registration")
        if r["event"] == "worker_ready":
            self.registered.add(w)
            self.ready.add(w)
        else:
            self.ready.remove(w)

    def route(self, r):
        i, c, name = r["phase_index"], r["credit"], r["event"]
        if name == "first_release":
            _require((i, c) in self.live, "first-token notice without unique live assignment")
        elif name == "assign":
            _require(r["worker"] in self.ready and (i, c) not in self.live,
                     f"unregistered or ambiguous assignment {i}/{c}")
            self.live[i, c] = r["worker"], r["issued_ns"]
        else:
            _require(self.live.pop((i, c), None) == (r["worker"], r["issued_ns"]), f"unmatched receive {i}/{c}")

    def cancel_batch(self, r):
        i, w, ids = r["phase_index"], r["worker"], r.pop("credits")
        _require(ids and len(ids) == len(set(ids)), "empty or duplicate cancellation")
        batch = i, w, set(ids)
        if r["event"] == "cancel_sent":
            _require(self.sending == batch, "cancel batch completion mismatch")
            self.sending = None
            return ids
        # StickyCreditRouter snapshots every worker before the first await.
        # A later worker can finish between that snapshot and its send.
        if not self.batches[i]:
            _require(not self.snapshot, "incomplete cancellation snapshot")
            self.snapshot = self.live.copy()
        _require(self.sending is None and w not in self.batches[i], "duplicate worker cancel batch")
        self.sending = batch
        self.batches[i][w] = len(ids)
        for c in ids:
            match = self.snapshot.pop((i, c), None)
            _require(match and match[0] == w and (w, c) not in self.pending,
                     f"cancel without unique live assignment {i}/{c}")
            self.pending[w, c] = i, match[1]
        return ids

    def cancel_receive(self, r):
        key = r["service"], r["credit"]
        _require(r["worker"] == r["service"] and key in self.pending, "unmatched cancellation")
        i, issued = self.pending.pop(key)
        if r["found"]:
            _require((r["phase_index"], r["issued_ns"]) == (i, issued), "wrong cancelled task")
        else:
            _require(r["phase_index"] is None, "absent task with credit identity")
        return i  # Identifies the batch even when there is no longer a task.


def _read_credit_events(db, directory, log, native=False):
    import heapq
    from collections import Counter
    from contextlib import ExitStack, closing

    prefix = {} if native else None
    killed = {}
    replacement = None
    roster = _credit_roster(directory)
    workers = set(roster) - {"controller", "timing_manager"}
    _require(workers and len(roster) == len(workers) + 2, "missing controller, timing manager or workers")
    spawned, timers, lanes = {}, {}, {}
    routing = _CreditRouting(workers)
    phases = [dict(phase=p, issued=0, phase_cancel=False) for p in _PHASES]
    boundaries = iter((i, name) for i in range(2) for name in _BOUNDARIES)
    expected = next(boundaries)
    counts = Counter()
    offset_low = offset_high = None
    max_perf_lag = max_bracket = 0
    active = None
    with ExitStack() as stack:
        streams = [stack.enter_context(closing(_credit_stream(path, s, pid, prefix))) for s, (pid, path) in roster.items()]
        for r in heapq.merge(*streams, key=lambda r: r["mono_ns"]):
            s, seq, name = r["service"], r["seq"], r["event"]
            counts[name] += 1
            i, phase, credit = r["phase_index"], r["phase"], r.get("credit")
            _require((i is None and phase is None) or (type(i) is int and i in (0, 1) and phase == _PHASES[i]),
                     f"{s}:{seq}: phase identity")
            mono, wall = r["mono_ns"], r["wall_ns"]
            # Every wall sample lies inside its own monotonic bracket. Compare
            # their offset intervals, not point estimates from different processes.
            low, high = wall - r["anchor_end_ns"], wall - mono
            offset_low = low if offset_low is None else max(low, offset_low)
            offset_high = high if offset_high is None else min(high, offset_high)
            max_bracket = max(max_bracket, high - low)
            _require(offset_low - offset_high <= 1_000_000, f"{s}:{seq}: inconsistent wall clock")
            if name in ("start", "end"):
                max_perf_lag = max(max_perf_lag, mono - r["perf_ns"])
            arm = None
            ids = [credit]
            if name == "kill_request":
                child = r["child"]
                _require(child not in killed and spawned[child] == r["child_pid"], "invalid kill")
                killed[child] = mono
            elif name == "spawn":
                child = r["child"]
                _require(child not in spawned and child != "controller", "duplicate spawn")
                spawned[child] = r["child_pid"]
            elif name in ("worker_ready", "worker_shutdown"):
                routing.register(r)
            elif name in _BOUNDARIES:
                _require(expected == (i, name), f"expected phase boundary {expected}, got {i} {name}")
                expected = next(boundaries, None)
                active = i
                p = phases[i]
                if name == "workers_ready":
                    _require(routing.ready, "no registered workers")
                if name in ("phase_start", "sending_stop", "phase_end"):
                    field = {"phase_start": "start", "sending_stop": "stop", "phase_end": "end"}[name]
                    p[field + "_ns"] = stamp = r[field + "_ns"]
                    p[field + "_mono_ns"] = mono
                    _require(0 <= wall - stamp <= _CLOCK_SLACK, "phase wall clock")
                    if name == "phase_start":
                        p["start_perf_ns"] = r["start_perf_ns"]
                        _require(0 <= mono - p["start_perf_ns"] <= _CLOCK_SLACK, "phase perf clock")
                    elif name == "sending_stop":
                        _require(p["start_ns"] <= stamp, "sending stop before phase start")
                        p["timeout"] = r["timeout"]
                    else:
                        _require(p["stop_ns"] <= stamp, "phase end before sending stop")
                        p["grace"] = r["grace"]
            elif name not in _PROCESS:
                _require(i is not None or name == "cancel_receive", f"{s}:{seq}: missing phase")
                if s == "timing_manager" and credit is None:
                    _require(i == active, f"wrong scheduler phase at {seq}")
                # cap_pending_delay re-enters _track_handle_and_return_id for the same coroutine.
                if replacement is not None and s == "timing_manager":
                    _require(name == "arm" and (r["timer"], r["handle"], seq) == replacement,
                             "missing replacement arm")
                    expected_handle, identity, arm, loop = timers[r["timer"]]
                    target = tuple(r.get(k) for k in ("phase_index", "action", "corr", "turn", "lane"))
                    _require(identity == target and loop <= r["loop_s"] < math.inf
                             and (r["when_s"] is None or math.isfinite(r["when_s"])), "bad replacement arm")
                    timers[r["timer"]] = (expected_handle, identity, arm, r["loop_s"])
                    replacement = None
                elif name in _TIMERS:
                    arm = _credit_timer(timers, r)
                    if native and name.startswith("shift_"):
                        replacement = r["timer"], r["replacement"], seq + 1
                if name in _JOINS or name == "branch":
                    _credit_branch(db, r)
                if name in ("primer", "accelerated", "resume", "handoff", "schedule", "recycle",
                            "tree_open", "tree_release", "lane_release"):
                    _credit_tree(db, lanes, r)
                if name == "issue":
                    p = phases[i]
                    _require(i == active and "start_ns" in p and "end_ns" not in p and credit == p["issued"],
                             f"missing, duplicate or out-of-phase credit {i}/{credit}")
                    p["issued"] += 1
                if name == "phase_cancel":
                    phases[i]["phase_cancel"] = True
                if name in ("assign", "receive", "first_release"):
                    routing.route(r)
                if name in ("cancel_send", "cancel_sent"):
                    ids = routing.cancel_batch(r)
                    phases[i].setdefault("cancel_mono_ns", mono)
                if name == "cancel_receive":
                    i = routing.cancel_receive(r)
                if name == "content":
                    _credit_arrivals(r)
            for c in ids:
                db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (i, c, r.get("corr"), r.get("turn"), r.get("root"), r.get("lane"), name, seq, arm,
                            json.dumps(r, separators=(",", ":"))))
    _require(spawned == {s: roster[s][0] for s in roster if s != "controller"} and routing.registered == workers,
             "spawn/start/registration roster mismatch")
    _require(expected is None and all(p["issued"] for p in phases), f"incomplete phases, next {expected}")
    _require(not routing.live and not routing.pending and not routing.snapshot and not routing.sending and not timers,
             f"unmatched assignments={len(routing.live)}, cancellations={len(routing.pending)}, "
             f"unsent={len(routing.snapshot)}, timers={len(timers)}")
    _require(not db.execute("SELECT 1 FROM roots WHERE open_seq IS NOT NULL AND release_seq IS NULL LIMIT 1").fetchone(),
             "unreleased tree")
    _require(not db.execute("SELECT 1 FROM handoffs WHERE resume_seq IS NULL LIMIT 1").fetchone(),
             "unmatched warmup handoff")
    if native:
        _require(replacement is None, "missing final replacement arm")
        _require(set(prefix) == set(killed), "unmatched shutdown and kill")
        for service, (pid, seq, stamp) in prefix.items():
            _require(phases[1]["end_mono_ns"] < stamp <= killed[service], "kill outside shutdown interval")
            with open(log) as stream:
                _require(any(f"Service worker process (pid: {pid}) still alive after bus shutdown grace; killing"
                             in line for line in stream), "kill absent from log")
    logged = _credit_log(log, phases, workers, routing.batches, native)
    return dict(**({"prefix_only": prefix} if native else {}), phases=phases, events=dict(counts),
                workers=len(workers), logged_registrations=logged,
                max_anchor_width_ns=max_bracket, max_perf_lag_ns=max_perf_lag,
                wall_offset_disagreement_ns=max(0, offset_low - offset_high))


def _read_credit_exports(db, path, native=False):
    n = 0
    for n, r in _json_lines(path):
        m = r["metadata"]
        i = _credit_phase(m["benchmark_phase"], m.get("phase_index")) if native else m["phase_index"]
        _require(type(i) is int and i in (0, 1) and m["benchmark_phase"] == _PHASES[i]
                 and type(m["session_num"]) is int and m["x_request_id"] and m["request_start_ns"] <= m["request_end_ns"],
                 f"export line {n}: identity or clock")
        db.execute("INSERT INTO exports VALUES(?,?,?,?,?,?,?)",
                   (i, m["session_num"], n, m["x_request_id"], json.dumps(m), bool(r.get("error")),
                    _profile_included(r)))
    _require(n > 0, "empty export")
    return n


def _credit_schedule(db, issue):
    evidence = []
    i = issue["phase_index"]
    query = ("SELECT data,arm_seq FROM events WHERE phase_index=? AND credit IS NULL AND corr=? AND turn=? "
             "AND seq<? ORDER BY rowid")
    admission = []
    waiting = False
    blocked = False
    join_cause = None
    for data, arm in db.execute(query, (i, issue["corr"], issue["turn"], issue["seq"])):
        r = json.loads(data)
        name = r["event"]
        if "root" in r:
            _require((r["root"], r["dataset"]) == (issue["root"], issue["dataset"]), "scheduler turn identity")
        if name == "fire":
            evidence.append([name, r["seq"], arm])
        elif name == "frontier":
            blocked = r["paused"] or any(not complete for _, _, complete in r["predecessors"])
        elif name == "deferred":
            _require(blocked and not waiting, "deferred without blocked frontier")
            waiting = True
        elif name == "released":
            prev = db.execute("SELECT issued_ns,root FROM attempts WHERE phase_index=? AND credit=?",
                              (i, r["by"])).fetchone()
            completed = db.execute("SELECT seq FROM events WHERE phase_index=? AND credit=? "
                                   "AND event='predecessor_done'", (i, r["by"])).fetchone()
            _require(waiting and prev == (r["by_issued_ns"], issue["root"]) and completed
                     and completed[0] < r["seq"], "wrong predecessor release")
            waiting = blocked = False
            evidence.append([name, r["seq"], r["by"]])
        elif name == "join_release":
            evidence.append([name, r["seq"], join_cause])
        elif name in _JOINS:
            if r["blocked"] and r["deadline_elapsed"] and not r["waiting_for"] and name != "join_wait":
                join_cause = name
            evidence.append([name, r["seq"]])
        elif name in ("recycle", "primer", "resume", "accelerated", "continuation", "schedule"):
            evidence.append([name, r["seq"]])
        elif name in ("submit", "ready", "session_slot", "prefill_wait", "prefill_slot"):
            admission.append(name)
            _require(not r.get("stopped") and r.get("acquired", True), "stopped or refused credit issued")
        elif name in ("refused", "abandoned"):
            raise ValueError("refused or abandoned turn issued")
    # A root resumed at a nonzero turn can also start a session.
    needs_slot = not issue["depth"] and (issue["turn"] == 0 or "session_slot" in admission)
    session = ["session_slot"] if needs_slot else []
    _require(not blocked and admission == ["submit", "ready", *session, "prefill_wait", "prefill_slot"],
             f"missing or ambiguous admission: {admission}")
    return evidence


def _credit_http(edges, request):
    send = edges.get("send")
    http = edges.get("http_end")
    content = edges.get("content")
    _require(bool(send) == bool(http) and (not content or http), "unpaired HTTP edges")
    if not send:
        return
    _require(request and request == send["request"] == http["request"] == send["header"]
             and http["header"] in (None, request), "HTTP request/header mismatch")
    start = send["start_perf_ns"]
    _require(edges["request"]["mono_ns"] <= start <= send["mono_ns"] <= http["mono_ns"]
             and 0 <= send["wall_ns"] - send["timestamp_ns"] <= _CLOCK_SLACK, "send clock")
    # A non-2xx return can bypass end_perf_ns. The ack and the end of
    # sending are independent when an error arrives during upload.
    end = http["end_perf_ns"] if http["end_perf_ns"] is not None else http["mono_ns"]
    for names in (("send_start", "headers", "sent"), ("ack", "first_chunk", "last_chunk")):
        times = [http[k + "_perf_ns"] for k in names if http[k + "_perf_ns"] is not None]
        chain = [send["mono_ns"], *times, end, http["mono_ns"]]
        _require(chain == sorted(chain), "HTTP perf clock")
    if content:
        arrivals = content["arrivals_perf_ns"]
        _require(content["partial"] == http["cancelled"] and content["seq"] > http["seq"]
                 and (not arrivals or start <= arrivals[0] <= arrivals[-1] <= end), "content clock or partial flag")


def _credit_result(edges, issue, worker, request, export):
    q = edges.get("result_queued")
    outcomes = [name for name in ("result_pushed", "result_failed") if name in edges]
    _require(len(outcomes) == int(bool(q)) == int(edges["task_done"]["record_emitted"]), "result push or queue")
    if not q:
        _require(not export, "export without result")
        return None, "no_record"
    outcome, = outcomes
    result = edges[outcome]
    keys = ("request", "issued_ns", "turn", "origin_request", "origin_issued_ns", "origin_turn", "error")
    _require(q["seq"] < result["seq"] and all(q.get(k) == result.get(k) for k in keys), "result push identity")
    origin = q.get("origin_request"), q.get("origin_issued_ns"), q.get("origin_turn")
    expected = (request, issue["issued_ns"], issue["turn"]) if request else (None, None, None)
    _require(origin == expected and q["request"], "result origin identity")
    if q["issued_ns"] is None:
        _require(q["error"] and q["request"] != request and q["turn"] in (0, issue["turn"]),
                 "invalid synthetic error")
    else:
        _require(q["request"] == request and q["issued_ns"] == issue["issued_ns"] and q["turn"] == issue["turn"],
                 "result request identity")
    if not export:
        return q["request"], "push_failed" if outcome == "result_failed" else "pushed_unexported"
    m = json.loads(export[0])
    _require(outcome == "result_pushed" and m["x_request_id"] == q["request"] and m["worker_id"] == worker
             and m["x_correlation_id"] == issue["corr"] and m["turn_index"] == q["turn"]
             and m["conversation_id"] == issue["dataset"] and m.get("credit_issued_ns") == q["issued_ns"],
             "export identity")
    if q["issued_ns"] is not None:
        _require(m["root_correlation_id"] == issue["root"] and m.get("parent_correlation_id") == issue["parent"]
                 and m["agent_depth"] == issue["depth"], "export tree identity")
        if "send" in edges and not m.get("was_cancelled"):
            send, http = edges["send"], edges["http_end"]
            _require(m["request_start_ns"] == send["timestamp_ns"], "export start clock")
            end = send["start_perf_ns"] + m["request_end_ns"] - m["request_start_ns"]
            _require(end <= (http["end_perf_ns"] or http["mono_ns"]), "export end clock")
    return q["request"], "exported"


def _credit_interval(p, stamp):
    if stamp is None:
        return None
    if stamp >= p["end_mono_ns"]:
        return "after_phase"
    if stamp >= p.get("cancel_mono_ns", math.inf):
        return "cancelling"
    return "grace" if stamp >= p["stop_mono_ns"] else "sending"


def _credit_attempt(db, p, key, records):
    i, credit = key
    edges = {}
    for _, _, data in records:
        r = json.loads(data)
        name = r["event"]
        if name == "spawn_child":
            _require(db.execute("SELECT 1 FROM branches WHERE phase_index=? AND child=? AND parent=? LIMIT 1",
                                (i, r["child"], r["corr"])).fetchone(), "spawn without branch")
        else:
            _require(name not in edges, f"duplicate {name}")
            edges[name] = r
        if name == "issue":
            issue = r
        else:
            _require("issue" in edges, f"{name} without issue")
        if "issued_ns" in r and not name.startswith("result_") and name != "cancel_receive":
            _require(all(r[k] == issue[k] for k in ("issued_ns", "corr", "turn", "root", "dataset", "parent", "depth")),
                     f"{name} credit identity")
        if name.startswith("result_"):
            _require(r["corr"] == issue["corr"], "result correlation")
    required = {"issue", "assign", "dispatched", "drop", "task_done", "receive"}
    _require(required <= edges.keys(), f"missing {sorted(required - edges.keys())}")
    worker = edges["assign"]["worker"]
    for name, r in edges.items():
        _require(r.get("worker", worker) == worker and (name not in _WORKER or r["service"] == worker),
                 f"{name} worker identity")
    start = p["start_perf_ns"] + issue["issued_ns"] - p["start_ns"]
    _require(p["start_perf_ns"] <= start <= issue["mono_ns"] <= edges["assign"]["mono_ns"]
             <= edges["drop"]["drop_perf_ns"] <= edges["drop"]["mono_ns"]
             and edges["assign"]["seq"] < edges["dispatched"]["seq"], "issue/route clock")
    received, done = edges["receive"], edges["task_done"]
    retry = "retry_return" in edges
    _require(done["returned"] == ("return_sent" in edges) == (not retry), "return completion")
    returning = edges["retry_return" if retry else "return"]
    if retry:
        _require(done["seq"] < returning["seq"], "retry before task completion")
    else:
        _require(returning["seq"] < edges["return_sent"]["seq"] < done["seq"], "return/task order")
    _require(edges["drop"]["seq"] < done["seq"] and returning["record_emitted"] == done["record_emitted"],
             "task completion mismatch")
    _require(returning["mono_ns"] <= received["mono_ns"]
             and all(returning[k] == received[k] for k in ("cancelled", "error", "first_token", "output_tokens")),
             "return/receive mismatch")
    dispositions = edges.keys() & {"counted", "late", "unregistered"}
    _require(len(dispositions) == 1, "missing or ambiguous receive disposition")
    disposition, = dispositions
    _require(received["seq"] < edges[disposition]["seq"], "receive disposition order")
    when = received["mono_ns"]
    during = _credit_interval(p, when)
    _require((disposition == "counted") == (during != "after_phase"), "receive outside phase")
    first = received["first_token"]
    _require(first == ("first_sent" in edges) == ("first_release" in edges), "missing first-token edge")
    if first:
        _require(edges["first_sent"]["ttft_ns"] == edges["first_release"]["ttft_ns"] >= 0
                 and edges["send"]["seq"] < edges["first_sent"]["seq"] < edges["http_end"]["seq"],
                 "first-token mismatch")
    if disposition == "counted":
        _require(edges["counted"]["prefill_released"] != first, "conflicting prefill release")
    prefill = "first_release" if first else "counted" if disposition == "counted" else None
    if edges.keys() & {"cancel_send", "cancel_sent", "cancel_receive"}:
        cancel = edges["cancel_receive"]
        _require(edges["cancel_send"]["mono_ns"] <= cancel["mono_ns"]
                 and edges["cancel_send"]["seq"] < edges["cancel_sent"]["seq"]
                 and (not cancel["found"] or edges["drop"]["seq"] < cancel["seq"] < done["seq"]), "cancel order")
    request = edges.get("request", {}).get("request")
    _require(request or received["cancelled"] or received["error"], "missing request")
    if "request" in edges:
        _require(request, "empty request ID")
    if not received["cancelled"] and not received["error"]:
        _require("send" in edges and done["record_emitted"], "completed without HTTP or result")
    for name in ("request", "send", "http_end", "content", "first_sent", "result_queued"):
        if name in edges:
            _require(edges["drop"]["seq"] < edges[name]["seq"] < done["seq"], f"{name} outside task")
    _credit_http(edges, request)
    export = db.execute("SELECT metadata FROM exports WHERE phase_index=? AND credit=?", key).fetchone()
    result_id, result = _credit_result(edges, issue, worker, request, export)
    http, content = edges.get("http_end", {}), edges.get("content", {})
    evidence = _credit_schedule(db, issue)
    sent = edges.get("send", {}).get("start_perf_ns")
    values = (i, credit, issue["issued_ns"], issue["root"], issue["corr"], issue["turn"], worker, request,
              result_id, http.get("response_id"), http.get("response_header"), start, sent, when,
              _credit_interval(p, start), _credit_interval(p, sent), during, disposition,
              edges.get("cancel_receive", {}).get("found"), received["cancelled"], received["error"], prefill, result,
              content.get("count"), content.get("partial"), json.dumps(evidence) if evidence else None)
    db.execute("INSERT INTO attempts VALUES(" + ",".join("?" for _ in values) + ")", values)


def credit_frontier(db):
    """Count manager actions by phase, including turns that never acquired a credit."""
    from collections import Counter

    phases = [Counter(), Counter()]
    for i, event, count in db.execute("""select phase_index,event,count(*) from credit.events
             where phase_index is not null and credit is null group by phase_index,event"""):
        phases[i][event] = count
    for counts in phases:
        counts["deferred_without_close"] = counts["deferred"] - counts["released"] - counts["abandoned"]
        counts["original_arms"] = counts["arm"] - counts["shift_group"] - counts["shift_all"]
        _require(counts["original_arms"] == counts["fire"] + counts["timer_cancel"], "timer balance")
    return phases


def credit_clocks(db, attempt):
    """Read a native HTTP attempt from an attached credit database. Return clocks in ns and observed gate delays."""
    i, credit = attempt["phase_index"], attempt["credit"]
    events = {}
    for data, in db.execute("select data from credit.events where phase_index=? and credit is not null and credit=?",
                            (i, credit)):
        r = json.loads(data)
        if r["event"] == "spawn_child":
            continue
        _require(r["event"] not in events, "duplicate credit edge")
        events[r["event"]] = r
    issue, send, http, content = (events[k] for k in ("issue", "send", "http_end", "content"))
    _require(_credit_phase(issue["phase"], issue["raw_phase_index"]) == i and issue["credit"] == credit
             and send["header"] == attempt["request"] == http["header"], "wrong HTTP origin or raw phase")
    result = events.get("result_pushed")
    if result:
        _require(result["origin_request"] == attempt["request"] and result["request"] == attempt["result_request"],
                 "wrong result origin")
    receive = events["receive"]
    returned = events["return"] if "return" in events else events["retry_return"]
    _require(receive["output_tokens"] == returned["output_tokens"], "worker/manager output mismatch")
    start = send["start_perf_ns"]
    arrivals = content["arrivals_perf_ns"]
    _require(len(arrivals) == attempt["content_count"] and content["partial"] == bool(attempt["partial"]),
             "content prefix mismatch")
    gates = {}
    timers = []
    for data, arm in db.execute("""select data,arm_seq from credit.events
            where phase_index=? and credit is null and corr=? and turn=? and seq<? order by rowid""",
                                (i, issue["corr"], issue["turn"], issue["seq"])):
        r = json.loads(data)
        name = r["event"]
        gates[name] = r["mono_ns"]
        if name == "fire":
            late = None if r["when_s"] is None else round((r["loop_s"] - r["when_s"]) * 1e9)
            timers.append(dict(arm=arm, fire=r["seq"], action=r["action"], late_ns=late, mono_ns=r["mono_ns"]))
    stamps = {name: r["mono_ns"] for name, r in events.items()}
    stamps.update(start=start, http=http["end_perf_ns"], returning=returned["mono_ns"],
                  first_chunk=http["first_chunk_perf_ns"], last_chunk=http["last_chunk_perf_ns"],
                  ack=http["ack_perf_ns"], first=arrivals[0] if arrivals else None,
                  last=arrivals[-1] if arrivals else None)
    delays = {}
    for before, after in (("issue", "drop"), ("drop", "start"), ("start", "ack"), ("first_chunk", "first"),
                          ("last", "http"), ("http", "returning"), ("returning", "receive"),
                          ("receive", "counted"), ("receive", "result_pushed"), ("cancel_send", "cancel_receive"),
                          ("cancel_receive", "receive")):
        if stamps.get(before) is not None and stamps.get(after) is not None:
            delays[before + "_to_" + after] = stamps[after] - stamps[before]
    for before, after in (("ready", "issue"), ("deferred", "released"), ("released", "ready"),
                          ("join_wait", "join_release"), ("join_release", "submit"), ("fire", "submit"),
                          ("continuation", "submit"), ("arm", "fire")):
        if before in gates and (after in gates or after == "issue"):
            delays[before + "_to_" + after] = gates.get(after, issue["mono_ns"]) - gates[before]
    if "fire_to_submit" in delays and "join_release" not in gates:
        delays["fire_to_submit_without_join"] = delays["fire_to_submit"]
    if "continuation" in gates:
        prev = db.execute("""select receive_mono_ns from credit.attempts
                             where phase_index=? and corr=? and turn=?""", (i, issue["corr"], issue["turn"]-1)).fetchone()
        if prev:
            delays["receive_to_continuation"] = gates["continuation"] - prev[0]
    if "join_release" in gates:
        for name in ("deadline", "satisfied", "rollback"):
            if name in gates:
                delays[name + "_to_join"] = gates["join_release"] - gates[name]
    received_during, line = db.execute("select received_during,export_line from credit.lifecycle "
                                       "where phase_index=? and credit=?", (i, credit)).fetchone()
    return dict(received_during=received_during, export_line=line, phase=issue["phase"], raw_phase_index=issue["raw_phase_index"], credit=credit,
                issued_ns=issue["issued_ns"], root=issue["root"], corr=issue["corr"], turn=issue["turn"],
                worker=receive["worker"], start_ns=send["timestamp_ns"], clocks=stamps, gates=gates,
                timers=timers, delays_ns=delays, chunks=http["chunks"], messages=http["messages"],
                usage=receive["output_tokens"], status=http["status"])


def credit_lifecycle(directory, path, output, log=None, *, native=False):
    """Verify one v1 AgentX launch and build a new SQLite file. Return coverage by phase."""
    import sqlite3
    from contextlib import closing
    from itertools import groupby
    from pathlib import Path

    path = Path(point_files(path)[0] if os.path.isdir(path) else path)
    if log is None:
        log = path.with_name("aiperf.log")
        if not log.exists():
            log = path.parent / "logs/aiperf.log"
    output = Path(output)
    output.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(output)) as db:
            _credit_schema(db)
            summary = _read_credit_events(db, Path(directory), Path(log), native)
            if native:
                db.execute("CREATE TABLE worker_prefixes(worker PRIMARY KEY,pid,last_seq,shutdown_mono_ns)")
                db.executemany("INSERT INTO worker_prefixes VALUES(?,?,?,?)",
                               [(w, *values) for w, values in summary["prefix_only"].items()])
            summary["exports"] = _read_credit_exports(db, path, native)
            rows = db.execute("SELECT phase_index,credit,data FROM events WHERE credit IS NOT NULL "
                              "ORDER BY phase_index,credit,rowid")
            for key, group in groupby(rows, key=lambda row: row[:2]):
                try:
                    _credit_attempt(db, summary["phases"][key[0]], key, group)
                except (KeyError, ValueError, TypeError, sqlite3.IntegrityError) as e:
                    raise ValueError(f"credit {key}: {e}") from e
            _require(not db.execute("SELECT 1 FROM exports LEFT JOIN attempts USING(phase_index,credit) "
                                    "WHERE attempts.credit IS NULL LIMIT 1").fetchone(), "export without issue")
            _require(not db.execute("SELECT 1 FROM attempts a JOIN attempts b ON a.result_request=b.request "
                                    "WHERE a.request IS NOT b.request LIMIT 1").fetchone(), "ambiguous request ID")
            for i, p in enumerate(summary["phases"]):
                for field in ("issued_during", "sent_during", "received_during", "disposition", "result",
                              "prefill_release"):
                    p[field] = dict(db.execute(f"SELECT coalesce({field},'unknown'),count(*) FROM attempts "
                                               f"WHERE phase_index=? GROUP BY {field}", (i,)))
                p["exports"], p["included"] = db.execute(
                    "SELECT count(*),coalesce(sum(included),0) FROM exports WHERE phase_index=?", (i,)).fetchone()
                p["cancelled"], p["errors"], p["unknown_content"], p["unknown_response_id"] = db.execute(
                    "SELECT sum(cancelled),sum(error),sum(content_count IS NULL),sum(response_id IS NULL) "
                    "FROM attempts WHERE phase_index=?", (i,)).fetchone()
            db.commit()
            return summary
    except BaseException:
        output.unlink()
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", metavar="[LABEL=]PROFILE_EXPORT_JSONL")
    ap.add_argument("--json", metavar="FILE", help="also write the per-input records as JSON (- for stdout only)")
    ap.add_argument("--pair", action="append", default=[], metavar="A,B", help="two input labels (repeatable)")
    ap.add_argument("--resolve", default="1,2,5", help="differences d in percent for the hours per side")
    ap.add_argument("--group", action="append", default=[], metavar="A,B[,C...]",
                    help="input labels whose spread per metric to tabulate (GROUP_RULE; repeatable)")
    ap.add_argument("--effect", action="append", default=[], metavar="A1,A2[,...]:B1[,B2,...]",
                    help="two groups of input labels, A of two or more and B of one or more: the effect of B against "
                         "A per metric (EFFECT_RULE; one B: s_p = sd of A, nA - 1 degrees of freedom; repeatable)")
    ap.add_argument("--throughput-split", action="append", default=[], metavar="A,B[=SPLIT_JSON]",
                    help="B's total tok/s/GPU over A's as factors (THROUGHPUT_SPLIT_RULE): busy sessions, the cycle's "
                         "TTFT, decode and pause, tokens a request; SPLIT_JSON (an itl-budget --split-json or --out-json "
                         "with B's chunk_split against A) splits the decode part by its terms (repeatable)")
    ap.add_argument("--window", action="append", default=[], metavar="[LABEL=]START,END",
                    help="keep the profiling requests that END inside [START, END] (UTC ISO 8601, e.g. a window line "
                         "of a point's windows-*.txt; WINDOW_RULE): LABEL= for that input, without it for every input "
                         "without its own; a point's aggregate figures are recomputed over the kept requests")
    ap.add_argument("--steer", action="append", default=[], metavar="A,B",
                    help="the steering chain (STEER_RULE): B's total tok/s/GPU predicted from B's pooled ms per output "
                         "token and TTFT, A's workload (open loop) and the --steer-fit runs' (closed loop) (repeatable)")
    ap.add_argument("--steer-fit", default="", metavar="A,B,C...",
                    help="--steer: the runs whose workload terms are fitted as lines in the cycle (one length, one "
                         "concurrency)")
    ap.add_argument("--steer-price", action="append", default=[], metavar="LABEL=NAME:MS[,NAME:MS...]",
                    help="--steer: the total tok/s/GPU ratio at LABEL if its pooled ms per output token were lower by "
                         "each piece MS (repeatable)")
    ap.add_argument("--feedback", metavar="WEKA_JSONL",
                    help="two full kept points: donor-only stream forecasts and post-hoc selection bounds")
    ap.add_argument("--feedback-families", action="store_true",
                    help="also test one anchor and idle clock per family, with quarter and drain statistics")
    ap.add_argument("--feedback-grace", type=float, default=30, help="seconds to drain after sending")
    ap.add_argument("--feedback-idle", type=float, default=300, help="idle limit per stream or family in seconds")
    ap.add_argument("--agentx-replay", metavar="WEKA_JSONL", help="offline installed AgentX scheduler on pairs of kept points (JSON stdout)")
    ap.add_argument("--credit-native", action="store_true",
                    help="AgentX 1.0.14 native phases and kill-bounded worker shutdown prefixes")
    ap.add_argument("--credit-events", metavar="DIR", help="verify AgentX v1 streams for one whole launch")
    ap.add_argument("--credit-db", metavar="NEW_FILE", help="--credit-events SQLite output (required)")
    ap.add_argument("--credit-log", metavar="FILE", help="--credit-events client log (default near the export)")
    a = ap.parse_args(argv)
    analysis = (a.window or a.feedback or a.json or a.group or a.pair or a.effect or a.steer
                or a.throughput_split or a.feedback_families)
    if a.credit_events or a.credit_db or a.credit_log or a.credit_native:
        import sqlite3
        if (not a.credit_events or not a.credit_db or len(a.inputs) != 1 or a.agentx_replay
                or analysis or a.steer_fit or a.steer_price):
            ap.error("--credit-events DIR --credit-db NEW_FILE needs one whole export or point")
        try:
            summary = credit_lifecycle(a.credit_events, a.inputs[0], a.credit_db, a.credit_log, native=a.credit_native)
        except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as e:
            ap.error(f"credit observation: {e}")
        print(json.dumps(summary, indent=2))
        return
    if a.agentx_replay:
        if len(a.inputs) % 2 or analysis:
            ap.error("--agentx-replay needs pairs of whole points and writes JSON to stdout")
        print(json.dumps(_agentx_pairs(a.inputs, a.agentx_replay), indent=2))
        return
    if a.feedback_families and not a.feedback:
        ap.error("--feedback-families needs --feedback")
    if a.feedback and (len(a.inputs) != 2 or a.window or a.feedback_grace < 0 or a.feedback_idle < 0):
        ap.error("--feedback needs two full points, no --window and nonnegative grace and idle limits")
    points = []
    quiet = a.json == "-"
    windows = {}
    for w in a.window:
        try:
            win = parse_window(w)
        except ValueError as e:
            ap.error(str(e))
        if win[0] in windows:
            ap.error(f"--window {w}: a second window for {win[0] or 'every input'}")
        windows[win[0]] = win
    labels = [parse_input(x)[0] for x in a.inputs]
    for lab in windows:
        if lab is not None and lab not in labels:
            ap.error(f"--window {lab}=...: no input labelled {lab}")
    recs = []
    for arg in a.inputs:
        label, path = parse_input(arg)
        agg = None
        if os.path.isdir(path):
            path, agg = point_files(path)
        warm = defaultdict(list) if a.feedback else None
        rows = load(path, warm=warm, families=a.feedback_families)
        win = windows.get(label) or windows.get(None)
        if win:
            n_all = len(rows)
            rows = [r for r in rows if win[3] <= r["end"] <= win[4]]
            if not rows:
                raise SystemExit(f"request_times.py: --window {win[1]},{win[2]}: no request of {label} ends inside it")
        say = (lambda s: None) if quiet else print
        rec = summarize(label, rows, out=say)
        rec["path"] = path
        if win:
            say(f"   window {win[1]},{win[2]} (WINDOW_RULE): {len(rows)} of {n_all} profiling requests end inside it")
            rec["window"] = {"start": win[1], "end": win[2], "rule": WINDOW_RULE, "requests": len(rows),
                             "left_out": n_all - len(rows)}
        if agg:
            doc_ = json.load(open(agg))
            rm = doc_["request_metrics"]
            pg = rm["throughput"]["per_gpu"]
            rec.update(aggregate=agg, total_tput_per_gpu=pg["total_tput_tps"], output_tput_per_gpu=pg["output_tput_tps"],
                       num_gpus=doc_.get("num_gpus"))
            lat_ = rm.get("latency") or {}
            for k, (m, q) in (("ttft_p50_s", ("ttft", "p50")), ("ttft_p90_s", ("ttft", "p90")),
                              ("intvty_p90", ("intvty", "p90"))):
                v = (lat_.get(m) or {}).get(q)
                if v is not None:
                    rec[k] = v
            if win:  # the whole profile's figures do not describe the window: recompute them over its requests
                for k in ("total_tput_per_gpu", "output_tput_per_gpu", "ttft_p50_s", "ttft_p90_s", "intvty_p90"):
                    rec.pop(k, None)
                rec.update(window_aggregate(rows, doc_.get("num_gpus")))
                rec["aggregate_over"] = "window"
        recs.append(rec)
        if a.feedback:
            points.append((rec, warm, rows))
    checks = feedback(points, a.feedback, a.feedback_grace, a.feedback_idle,
                      families=a.feedback_families) if a.feedback else None
    if checks and not quiet:
        print(json.dumps(checks, indent=1))
    pairs = [tuple(p.split(",", 1)) for p in a.pair]
    if any(len(p) != 2 for p in pairs):
        ap.error("--pair takes A,B")
    groups = [tuple(g.split(",")) for g in a.group]
    if any(len(g) < 2 for g in groups):
        ap.error("--group takes two or more labels, A,B[,C...]")
    contrasts = []
    for e in a.effect:
        ga, sep, gb = e.partition(":")
        ga, gb = tuple(x for x in ga.split(",") if x), tuple(x for x in gb.split(",") if x)
        if not sep or len(ga) < 2 or len(gb) < 1:
            ap.error(f"--effect {e}: takes A1,A2[,...]:B1[,B2,...], two or more labels in A and one or more in B")
        contrasts.append((ga, gb))
    resolve = [float(x) for x in a.resolve.split(",")]
    pair_out, spread = pairs_and_spread(recs, pairs, resolve)
    group_out = group_stats(recs, groups)
    effect_out = effects(recs, contrasts, resolve)
    if pairs and not quiet:
        print(render_pairs(pair_out, spread))
    if groups and not quiet:
        print(render_groups(group_out))
    if contrasts and not quiet:
        print(render_effects(effect_out))
    tsplits = []
    by_label = {r["label"]: r for r in recs}
    for x in a.throughput_split:
        pair, _, sp = x.partition("=")
        ab = pair.split(",")
        if len(ab) != 2 or any(y not in by_label for y in ab):
            ap.error(f"--throughput-split {x}: A,B[=SPLIT_JSON], two input labels")
        split = None
        if sp:
            doc_ = json.load(open(sp))
            cands = (doc_.get("splits") or {}).get("chunk_split") or doc_.get("chunk_split")
            split = cands[0] if isinstance(cands, list) else cands
            if not split:
                ap.error(f"--throughput-split {x}: {sp} holds no chunk_split")
        tsplits.append(throughput_split(by_label[ab[0]], by_label[ab[1]], split))
        if not quiet:
            print(render_throughput_split(tsplits[-1]))
    steer_out = None
    if a.steer or a.steer_price:
        sp = [tuple(x.split(",")) for x in a.steer]
        fl = [x for x in a.steer_fit.split(",") if x]
        prices = []
        for x in a.steer_price:
            lab, _, rest = x.partition("=")
            prices.append((lab, [(n, float(v)) for n, _, v in (y.rpartition(":") for y in rest.split(","))]))
        bad = [y for pr in sp for y in pr if y not in by_label] + [y for y in fl if y not in by_label] + \
            [lab for lab, _ in prices if lab not in by_label]
        if bad or any(len(pr) != 2 for pr in sp):
            ap.error(f"--steer / --steer-fit / --steer-price: unknown or malformed labels {bad}")
        steer_out = steer(by_label, sp, fl, prices)
        if not quiet:
            print(render_steer(steer_out))
    if a.json:
        doc = {"session_rule": SESSION_RULE, "inputs": recs}
        if checks:
            doc.update(feedback=checks)
        if steer_out:
            doc.update(steer=steer_out)
        if pairs:
            doc.update(pairs=pair_out, spread=spread)
        if groups:
            doc.update(groups=group_out)
        if contrasts:
            doc.update(effects=effect_out)
        if tsplits:
            doc.update(throughput_splits=tsplits)
        text = json.dumps(doc, indent=1)
        if quiet:
            print(text)
        else:
            with open(a.json, "w") as f:
                f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def _generation_match(counts, current, previous):
    """Compare two sends. Scheduler equality is meaningful only on the same local rank."""
    dp, messages, marker, row = current
    d, m, tag, old = previous
    counts.update(repeated=1, messages=int(m == messages), marker=int(tag == marker), rank=int(dp == d),
                  length=int(row["length"] == old["length"]))
    if dp != d or row["length"] != old["length"]:
        return
    equal = row["equal"] == old["equal"]
    changed = row["hit"] != old["hit"]
    counts.update(same_inputs=1, same_wire=int(m == messages), same_formatted=int(equal),
                  different_hit=int(changed), changed_equal_wire=int(changed and m == messages),
                  changed_equal_formatted=int(changed and equal),
                  changed_with_removal=int(changed and any(x["ever"] > x["hit"] for x in (row, old))),
                  changed_before_publication=int(changed and any(x["estimate"] < x["hit"] for x in (row, old))))
    if changed and "example" not in counts:
        counts["example"] = dict(rank=dp, length=row["length"], wire=m == messages, formatted=equal,
                                 before=[old[k] for k in ("prior", "ready", "ever", "estimate", "hit")],
                                 after=[row[k] for k in ("prior", "ready", "ever", "estimate", "hit")])


def generation_cache(credits, database, cache):
    """Join validated native attempts to ordered cache claims. Return aggregates and cancelled wire caps."""
    from collections import Counter
    from contextlib import closing
    import orjson
    import sqlite3

    def read(path):
        return closing(sqlite3.connect(path.resolve(strict=True).as_uri()+"?mode=ro&immutable=1", uri=True))

    totals = defaultdict(Counter)
    repeats = defaultdict(Counter)
    roots, indices, lanes, previous, destinations, caps = {}, {}, defaultdict(set), {}, {}, {}
    warm = set()
    with read(credits) as db, read(database) as service:
        admissions = {}
        outside = 0
        for dp, k, p, credit, first, pos, queue in service.execute(
                "select dp,k,phase_index,credit,first_i,first_row,queue from admission"):
            row = cache[dp]["claims"][k]
            q = orjson.loads(queue)
            _require((first, pos) == (row["first"], row["pos"]) and q["admit"][0] < first <= q["release"][0],
                     "first prompt outside live queue")
            if p is None:
                outside += 1
            else:
                admissions[p, credit] = dp, row
        _require(len(admissions)+outside == sum(len(r["claims"]) for r in cache), "missing admission")
        starts = [orjson.loads(data)["generation"] for data, in db.execute("select data from events where event='start'")]
        _require(starts and all(v == 1 for v in starts), "generation capture missing")
        edges = db.execute("""select phase_index,credit,event,data from events
                            where credit is not null and event in ('issue','send') order by phase_index,credit,rowid""")
        for p, c, lane, root, reused, cancelled, partial, line in db.execute(
                "select phase_index,credit,lane,root,reused_from,cancelled,partial,export_line "
                "from lifecycle order by phase_index,credit"):
            i, j, name, raw = next(edges)
            ii, jj, send, wire = next(edges)
            _require((i,j,name,ii,jj,send) == (p,c,"issue",p,c,"send"), "missing issue or send")
            issue, sent = orjson.loads(raw), orjson.loads(wire)
            g, s = issue["generation"], sent["generation"]
            _require(lane == g["lane"] and g["mint_index"] >= 0 and g["trace_pass"] >= 0 and
                     bool(issue["parent"]) == (g["branch"] is not None) and s["messages"] and s["trace"] and
                     s["cap"] > 0 and s["outer"] is not None and s["history"] > 0 and
                     (s["last_reset"] is None or 0 <= s["last_reset"] < s["history"]), "generation fields")
            mint = tuple(g[k] for k in ("mint_index", "lane", "base", "trace_pass", "minted_marker"))
            _require(roots.setdefault(root, mint) == mint and indices.setdefault(mint[0], root) == root,
                     "conflicting root mint")
            lanes[p].add(lane)
            dp, row = admissions.pop((p,c))
            phase = "profile" if p else "warmup"
            if not p:
                warm.add(root)
            origin = "recycled" if reused is not None else "carried" if p and root in warm else "initial"
            dest = destinations.setdefault(issue["corr"], dp)
            a = totals[phase]
            a.update(requests=1, children=int(bool(issue["parent"])), reused=int(reused is not None),
                     later_pass=int(g["trace_pass"] > 0), rank_change=int(dest != dp),
                     changed_base=int(s["trace"] != g["base"]), changed_issue=int(g["issued_marker"] != g["minted_marker"]),
                     changed_send=int(s["marker"] != g["issued_marker"]), cap_change=int(s["cap"] != s["planned_cap"]),
                     reset=int(bool(s["reset"])), seeded=int(s["last_reset"] is not None and s["last_reset"] < s["history"]-1),
                     cancelled=cancelled, partial=partial, exported=int(line is not None))
            a["edge_"+s["before"]+"_"+s["after"]+"_"+s["wire_edge"]] += 1
            source = (s["trace"], s["kind"], s["outer"], s["inner"])
            visit = dp, s["messages"], s["marker"], row
            for key, scope in ((source, "source"), ((issue["dataset"], issue["turn"]), "turn")):
                if (scope,p,key) in previous:
                    _generation_match(repeats[phase+"_"+scope], visit, previous[scope,p,key])
                elif p and (scope,0,key) in previous:
                    _generation_match(repeats["across_"+scope], visit, previous[scope,0,key])
                previous[scope,p,key] = visit
            if cancelled:
                key = issue["dataset"], issue["turn"]
                _require(caps.setdefault(key, (0,s["cap"]))[1] == s["cap"], "ambiguous cancelled cap")
            for bucket in (phase, phase+"_"+str(dp), phase+"_"+origin,
                           phase+("_reset" if s["reset"] else "_ordinary"),
                           "cancel" if cancelled else "complete",
                           "reset" if s["reset"] else "ordinary"):
                t = totals[bucket]
                h = row["hit"]
                t.update(claims=1, prompt=row["length"], hit=h, replay=min(h,128), cold=int(not h),
                         prior=row["prior"], ready=row["ready"], ever=row["ever"], estimate=row["estimate"],
                         changed=int(h != row["estimate"]), gained=int(h > row["estimate"]),
                         lost=int(h < row["estimate"]), no_prior=int(row["prior"] < h),
                         prior_over=int(row["prior"] > h), ready_over=int(row["ready"] > h),
                         removed=int(row["ever"] > h), beyond=int(row["full"] > h),
                         only_one=int(row["one"] > h), only_two=int(row["two"] > h),
                         pinned=int(row["pinned"] > 0), pinned_tokens=row["pinned"])
        _require(not admissions and next(edges, None) is None, "unmatched cache or client records")
        lifecycle = db.execute("select phase_index,count(*),count(reused_from),count(lane_release_seq),"
                               "count(case when cause='teardown' then 1 end) from roots group by phase_index").fetchall()
        handoffs = db.execute("select count(*),count(resume_seq) from handoffs").fetchone()
        shifts = dict(db.execute("select event,count(*) from events where event in ('shift_all','shift_group') "
                                 "group by event"))
    return dict(streams=len(starts), outside=outside, mints=len(roots), lanes=[len(lanes[i]) for i in (0,1)],
                roots=lifecycle, handoffs=handoffs, shifts=shifts, totals=totals, repeats=repeats), caps
