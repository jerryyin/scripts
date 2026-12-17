#!/usr/bin/env python3
"""Per-request time to first token, decode time per output token and request time of AIPerf profile exports, split
by answer length, with the session rule (requests per second from request time and the client's pauses).

  request_times.py [--json FILE|-] [--pair A,B]... [--resolve PCTS] [--group A,B[,C...]]...
                   [--effect A1,A2[,...]:B1,B2[,...]]... [LABEL=]PROFILE_EXPORT_JSONL_OR_POINT...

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
cycle, so between two hours with the same busy sessions the rate ratio is the inverse cycle ratio (the explainer's
(21.05 + 19.81) / (24.21 + 19.75) = 0.930 against 0.935 measured). The closed-loop accounting of agentx_probe.py requests --loop (LOOP_RULE) is the same idea over every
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

--effect A1,A2[,...]:B1,B2[,...] (two groups of input labels, each of two or more, repeatable; e.g. hours without and
with a server option) prints after the groups, per metric (GROUP_METRICS), the effect of B against A (EFFECT_RULE):
each group's mean and sample sd, the difference of means B - A and (B - A) / mean(A), the pooled within-group sd
s_p (one hour's sd, from both groups, nA + nB - 2 degrees of freedom), the standard error of the difference
s_p sqrt(1/nA + 1/nB), the difference in standard errors (t) and the degrees of freedom; and for pooled decode ms
per token the relative one-hour spread s = s_p / mean(A) with the hours per side that resolve each d of --resolve,
(s/d)^2 and 8 (s/d)^2 (SPREAD_RULE's convention). --json carries them as "effects".
"""
import math
import argparse
import json
import os
import statistics as st
import sys
from collections import defaultdict

SESSION_RULE = ("busy sessions = (sum of request times + sum of in-session gaps end->next start) / span; pause per "
                "request = sum of those gaps / requests; cycle = mean request time + pause per request; requests per "
                "second = busy sessions / cycle (on one hour this is requests / span exactly); between two hours that "
                "keep the same busy sessions the requests per second scale as the inverse of their cycles")
BUCKETS = [(2, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 10**9)]


def load(path):
    """The profiling, not-cancelled records of an AIPerf profile_export.jsonl (the explainer's load()), less the
    failed ones: a record with an error and no request_latency (an HTTP error from the server) has no times."""
    rows = []
    for line in open(path):
        r = json.loads(line); m = r["metadata"]; x = r["metrics"]
        if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled"):
            continue
        if r.get("error") and (x.get("request_latency") or {}).get("value") is None:
            continue
        g = lambda k: (x.get(k) or {}).get("value")  # noqa: E731
        rows.append(dict(sess=m.get("x_correlation_id") or m.get("conversation_id"), turn=m.get("turn_index"),
                         start=m["request_start_ns"], end=m["request_end_ns"], credit=m["credit_issued_ns"],
                         ttft=g("time_to_first_token"), lat=g("request_latency"), osl=g("output_sequence_length"),
                         isl=g("input_sequence_length"), itl=g("inter_token_latency")))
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
    all_tok = sum(r['osl'] - 1 for r in rows if r['osl'] and r['osl'] > 1 and r['ttft'] is not None)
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
    busy = (sum(lat) + sum(gaps)) / span
    pause = sum(gaps) / len(rows)
    rec["requests_per_s"] = len(rows) / span
    rec["session_rule"] = {"rule": SESSION_RULE, "busy_sessions": busy, "pause_per_request_s": pause,
                           "cycle_s": st.mean(lat) + pause}
    return rec


SPREAD_RULE = ("per pair r = (B - A) / mean(A, B) of pooled decode ms per output token; s = sqrt(mean over pairs of "
               "r^2 / 2), one hour's standard deviation; hours per side to resolve d: (s/d)^2, and 8 (s/d)^2 for d at "
               "two standard errors of a difference of two means of n hours each")
PAIR_METRICS = (("total tok/s/GPU", "total_tput_per_gpu"), ("output tok/s/GPU", "output_tput_per_gpu"),
                ("mean request time s", "request_time_mean_s"), ("mean TTFT s", "ttft_mean_s"),
                ("pooled decode ms/token", "pooled_decode_ms_per_token"),
                ("1000+ pooled ms/token", ("bins_1000_plus", "pooled_ms_per_token")),
                ("requests/s", "requests_per_s"))


def point_files(path):
    """(profile export, InferenceX aggregate or None) of a kept point's directory."""
    from pathlib import Path
    d = Path(path)
    for rel in ("aiperf/profile_export.jsonl", "result/aiperf_artifacts/profile_export.jsonl"):
        if (d / rel).is_file():
            agg = sorted(d.glob("agentic-c*.json"))
            agg = [a for a in agg if not a.name.endswith(".acceptance.json")]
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


def render_effects(out):
    lines = []
    f = lambda x: "-" if x is None else f"{x:+.3f}"  # noqa: E731
    for e in out:
        lines += ["", f"effect of {', '.join(e['b'])} against {', '.join(e['a'])} (EFFECT_RULE):",
                  "| metric | mean A | sd A | mean B | sd B | B - A | (B - A) / A | s_p | SE | SE / A | t | df |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in e["rows"]:
            rel = lambda x: "-" if x is None else f"{100 * x:+.3f} %"  # noqa: E731
            lines.append(f"| {r['metric']} | {r['mean_a']:.4f} | {r['sd_a']:.4f} | {r['mean_b']:.4f} | {r['sd_b']:.4f} | "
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", metavar="[LABEL=]PROFILE_EXPORT_JSONL")
    ap.add_argument("--json", metavar="FILE", help="also write the per-input records as JSON (- for stdout only)")
    ap.add_argument("--pair", action="append", default=[], metavar="A,B", help="two input labels (repeatable)")
    ap.add_argument("--resolve", default="1,2,5", help="differences d in percent for the hours per side")
    ap.add_argument("--group", action="append", default=[], metavar="A,B[,C...]",
                    help="input labels whose spread per metric to tabulate (GROUP_RULE; repeatable)")
    ap.add_argument("--effect", action="append", default=[], metavar="A1,A2[,...]:B1,B2[,...]",
                    help="two groups of input labels: the effect of B against A per metric (EFFECT_RULE; repeatable)")
    a = ap.parse_args(argv)
    quiet = a.json == "-"
    recs = []
    for arg in a.inputs:
        label, path = parse_input(arg)
        agg = None
        if os.path.isdir(path):
            path, agg = point_files(path)
        rec = summarize(label, load(path), out=(lambda s: None) if quiet else print)
        rec["path"] = path
        if agg:
            rm = json.load(open(agg))["request_metrics"]
            pg = rm["throughput"]["per_gpu"]
            rec.update(aggregate=agg, total_tput_per_gpu=pg["total_tput_tps"], output_tput_per_gpu=pg["output_tput_tps"])
            lat_ = rm.get("latency") or {}
            for k, (m, q) in (("ttft_p50_s", ("ttft", "p50")), ("ttft_p90_s", ("ttft", "p90")),
                              ("intvty_p90", ("intvty", "p90"))):
                v = (lat_.get(m) or {}).get(q)
                if v is not None:
                    rec[k] = v
        recs.append(rec)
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
        if not sep or len(ga) < 2 or len(gb) < 2:
            ap.error(f"--effect {e}: takes A1,A2[,...]:B1,B2[,...], two or more labels a side")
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
    if a.json:
        doc = {"session_rule": SESSION_RULE, "inputs": recs}
        if pairs:
            doc.update(pairs=pair_out, spread=spread)
        if groups:
            doc.update(groups=group_out)
        if contrasts:
            doc.update(effects=effect_out)
        text = json.dumps(doc, indent=1)
        if quiet:
            print(text)
        else:
            with open(a.json, "w") as f:
                f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
