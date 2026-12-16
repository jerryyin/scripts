#!/usr/bin/env python3
"""Per-request time to first token, decode time per output token and request time of AIPerf profile exports, split
by answer length, with the session rule (requests per second from request time and the client's pauses).

  request_times.py [--json FILE|-] [LABEL=]PROFILE_EXPORT_JSONL...

Each input is an AIPerf profile_export.jsonl (an AgentX point's aiperf/profile_export.jsonl or
result/aiperf_artifacts/profile_export.jsonl), with a label (LABEL=PATH; a bare PATH is labelled by itself). Only
profiling-phase records that were not cancelled count. Printed per input, in the order given:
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
"""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict

SESSION_RULE = ("busy sessions = (sum of request times + sum of in-session gaps end->next start) / span; pause per "
                "request = sum of those gaps / requests; cycle = mean request time + pause per request; requests per "
                "second = busy sessions / cycle (on one hour this is requests / span exactly); between two hours that "
                "keep the same busy sessions the requests per second scale as the inverse of their cycles")
BUCKETS = [(2, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 10**9)]


def load(path):
    """The profiling, not-cancelled records of an AIPerf profile_export.jsonl (the explainer's load())."""
    rows = []
    for line in open(path):
        r = json.loads(line); m = r["metadata"]; x = r["metrics"]
        if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled"):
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


def parse_input(arg):
    label, sep, path = arg.partition("=")
    if sep and label and "/" not in label:
        return label, path
    return arg, arg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", metavar="[LABEL=]PROFILE_EXPORT_JSONL")
    ap.add_argument("--json", metavar="FILE", help="also write the per-input records as JSON (- for stdout only)")
    a = ap.parse_args(argv)
    quiet = a.json == "-"
    recs = []
    for arg in a.inputs:
        label, path = parse_input(arg)
        rec = summarize(label, load(path), out=(lambda s: None) if quiet else print)
        rec["path"] = path
        recs.append(rec)
    if a.json:
        text = json.dumps({"session_rule": SESSION_RULE, "inputs": recs}, indent=1)
        if quiet:
            print(text)
        else:
            with open(a.json, "w") as f:
                f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
