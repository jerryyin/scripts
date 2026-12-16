#!/usr/bin/env python3
"""Reference-engine (SGLang, vLLM) server records for e2e_decompose.py and batch_log.py (--engine sglang|vllm).

The TokenSpeed breakdown (per attention-DP rank over an AIPerf window: prefill/extend and decode rounds, their
sizes and times, queueing, KV and prefix-cache use) reads TokenSpeed's batch lines. This module turns what SGLang and
vLLM servers record into the same parts where their records allow, and says per part how (PARTS: exact, approximate
and how, or missing with the server setting that would give it and its expected cost):

SGLang (`python -m sglang.launch_server`; scheduler log lines `[YYYY-MM-DD HH:MM:SS DPd TPt PIDp] Prefill batch, ...`
/ `Decode batch, ...`, python logging in the server's local time, whole seconds):
  * parse_sglang_line: a Prefill line is written for every prefill (extend) batch when it is formed, a Decode line at
    the end of every --decode-log-interval-th decode round (SGLang counts decode rounds only; default 40), each with
    its DP rank. Fields map to batch_log.parse_line's names (new_seq, new_token, cached_token, running, queue, gen_tput,
    avg_accept_len, accept_rate) plus input_tput, token_usage (full token usage), full_tokens, pending_token, and on
    Decode lines avg_seq_len = #full token / #running-req (KV tokens per running request: the context, page-rounded).
  * refine_sglang_times: the stamps have whole seconds. A Prefill line's "input throughput" is its #new-token over the
    time since the rank's previous Prefill line, so consecutive Prefill lines' gaps are exact; chained and anchored to
    the stamps (one offset per chain, the intersection of [stamp - C, stamp + 1 - C) over the chain) they give each
    Prefill line's time to about a millisecond (time_refinement reports each rank's widest offset interval). A Decode
    line's "gen throughput" is the tokens of the decode rounds since the previous Decode line over that time; the
    tokens are estimated as interval x the mean #running-req of the two lines x accept len (exact only when the batch
    held still; time_refinement sets the estimates' sum beside the stamps' span per rank), so a Decode line's time is
    the previous Decode line's plus that estimate, clamped to its own second and between the refined Prefill lines
    around it (approximate; exact at --decode-log-interval 1, where one round's tokens are #running-req x accept len).
  * The refined events go through e2e_decompose.decompose and batch_log's modes unchanged, with the SGLang count rule
    in batch_log.interval_fit (two consecutive Decode lines of a rank enclose exactly `interval` decode rounds plus
    the rank's own prefill rounds between them).
vLLM (`vllm serve`, DP ranks = engine cores): the log has no per-round line. parse_vllm_line reads the periodic stats
  lines (Python `Engine 000: Avg prompt throughput: ...` per engine, or the Rust frontend's `Avg prompt tput: ...`
  summed over engines; every VLLM_LOG_STATS_INTERVAL seconds, default 10) and `SpecDecoding metrics:` lines, in the
  server's local time without a year; vllm_log_summary averages them over the window.
Prometheus (both engines, per DP rank: SGLang label dp_rank, vLLM label engine): read_aiperf_server_metrics reads the
  `server_metrics_export.json` AIPerf writes beside profile_export.jsonl (its scrapes of the engine's /metrics over the
  profiling phase: counter deltas, histogram bucket deltas, gauge statistics); prom_snapshot_pair reads two text
  snapshots of /metrics (curl at window start and end) into the same form; metric_parts turns either into per-rank
  parts (rounds, scheduler stage time, tokens by source, queue time, request prefill/decode time, KV use, prefix
  cache, acceptance). Histogram percentiles are bucket estimates (prom_quantile, Prometheus histogram_quantile rule).
"""
import collections, datetime as dt, json, math, re, statistics, time

from batch_log import ANSI, NUM  # the log-line patterns of the one parser of TokenSpeed's lines

# ---------------------------------------------------------------------------------------------------------- SGLang
SGL_RE = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:[.,](\d+))?((?: [A-Z]+\d+)*)\] (Prefill|Decode) batch[,.] (.*)$")
SGL_FIELDS = {"#new-seq": "new_seq", "#new-token": "new_token", "#cached-token": "cached_token",
              "#running-req": "running", "#queue-req": "queue", "#pending-token": "pending_token",
              "full token usage": "token_usage", "token usage": "token_usage", "#full token": "full_tokens",
              "#token": "full_tokens", "input throughput (token/s)": "input_tput",
              "gen throughput (token/s)": "gen_tput", "accept len": "avg_accept_len", "accept rate": "accept_rate",
              "cuda graph": "cuda_graph"}


def utc_offset_s(text):
    """'-05:00' / '+0530' / 'Z' -> seconds east of UTC; None -> None (the analysing process's local time)."""
    if text is None:
        return None
    if text in ("Z", "UTC", "+00:00"):
        return 0
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", text)
    if not m:
        raise ValueError(f"UTC offset {text!r}: give +HH:MM or -HH:MM")
    s = int(m.group(2)) * 3600 + int(m.group(3)) * 60
    return s if m.group(1) == "+" else -s


def naive_epoch(d, offset_s):
    """Epoch seconds of a naive datetime in the server's local time (offset_s east of UTC, None: this process's TZ)."""
    if offset_s is None:
        return time.mktime(d.timetuple()) + d.microsecond / 1e6
    return d.replace(tzinfo=dt.timezone(dt.timedelta(seconds=offset_s))).timestamp()


def _value(v):
    v = v.strip()
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v) if ("." in v or "e" in v) else int(v)
    except ValueError:
        return v


def parse_sglang_line(raw, offset_s=None):
    """One SGLang scheduler batch line -> batch_log-style event (ts whole seconds, subsec False), else None."""
    line = ANSI.sub("", raw.rstrip("\n"))
    m = SGL_RE.search(line)
    if not m:
        return None
    d = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    ts = naive_epoch(d, offset_s)
    if m.group(2):
        ts += int(m.group(2)) / 10 ** len(m.group(2))
    tags = dict(re.findall(r"([A-Z]+)(\d+)", m.group(3)))
    ev = {"ts": ts, "ts_stamp": ts, "subsec": bool(m.group(2)), "tz_explicit": offset_s is not None, "line": line,
          "kind": m.group(4), "dp_rank": int(tags.get("DP", 0)), "engine": "sglang"}
    for part in m.group(5).split(", "):
        k, sep, v = part.partition(": ")
        if sep and k.strip() in SGL_FIELDS:
            ev[SGL_FIELDS[k.strip()]] = _value(v)
    if ev["kind"] == "Decode" and ev.get("running") and isinstance(ev.get("full_tokens"), int):
        ev["avg_seq_len"] = ev["full_tokens"] / ev["running"]  # KV tokens per running request (page-rounded context)
    return ev


def refine_sglang_times(events, interval=40):
    """Sub-second times for SGLang batch events (module docstring), in place; returns per-rank quality figures."""
    quality = {}
    byrank = collections.defaultdict(list)
    for e in events:
        if e.get("engine") == "sglang" and e["kind"] in ("Prefill", "Decode"):
            byrank[e["dp_rank"]].append(e)
    for r, L in byrank.items():
        q = {"prefill_lines": 0, "prefill_chains": 0, "prefill_offset_width_max_s": 0.0, "decode_lines": 0,
             "decode_estimated": 0, "decode_clamped": 0, "decode_gap_estimate_minus_refined_s": 0.0,
             "decode_estimate_sum_s": 0.0, "decode_stamp_span_s": 0.0}
        sub = L[0]["subsec"]
        P = [e for e in L if e["kind"] == "Prefill"]
        q["prefill_lines"] = len(P)
        if not sub:  # chain Prefill lines: gap_i = new_token_i / input_tput_i
            chain, C = [], []
            def close():
                if not chain:
                    return
                lo = max(e["ts_stamp"] - c for e, c in zip(chain, C))
                hi = min(e["ts_stamp"] + 1.0 - c for e, c in zip(chain, C))
                off = (lo + hi) / 2
                for e, c in zip(chain, C):
                    e["ts"] = off + c; e["ts_source"] = "input-throughput chain"
                q["prefill_chains"] += 1
                q["prefill_offset_width_max_s"] = max(q["prefill_offset_width_max_s"], hi - lo)
            lo = hi = None
            for e in P:
                tput = e.get("input_tput") or 0
                g = e.get("new_token", 0) / tput if tput > 0 else None
                if chain and g is not None:
                    c = C[-1] + g
                    nlo, nhi = max(lo, e["ts_stamp"] - c), min(hi, e["ts_stamp"] + 1.0 - c)
                    if nlo <= nhi:
                        chain.append(e); C.append(c); lo, hi = nlo, nhi
                        continue
                close()
                chain, C = [e], [0.0]
                lo, hi = e["ts_stamp"], e["ts_stamp"] + 1.0
            close()
        # Decode lines: previous Decode time + interval x mean running x accept len / gen throughput, within the bounds
        nxt_p = [None] * len(L)
        n = None
        for i in range(len(L) - 1, -1, -1):
            nxt_p[i] = n
            if L[i]["kind"] == "Prefill":
                n = L[i]["ts"]
        last = None; prev_dec = None; prev_run = 0; prev_stamp = None
        for i, e in enumerate(L):
            if e["kind"] == "Decode":
                q["decode_lines"] += 1
                if not sub:
                    lo = e["ts_stamp"] if last is None else max(e["ts_stamp"], last)
                    top = e["ts_stamp"] + 1.0 - 1e-6  # within its own logged second
                    hi = top if nxt_p[i] is None else min(top, nxt_p[i])
                    hi = max(hi, lo)
                    gt = e.get("gen_tput") or 0
                    est = None
                    if prev_dec is not None and gt > 0:
                        b = (prev_run + e.get("running", 0)) / 2
                        est = prev_dec + interval * b * (e.get("avg_accept_len") or 1.0) / gt
                        q["decode_estimated"] += 1
                        # the estimates' sum against the stamps' span over the same lines: the estimate's drift
                        q["decode_estimate_sum_s"] += est - prev_dec
                        q["decode_stamp_span_s"] += e["ts_stamp"] - prev_stamp
                    t = (lo + hi) / 2 if est is None else min(max(est, lo), hi)
                    if est is not None:
                        q["decode_clamped"] += int(t != est)
                        q["decode_gap_estimate_minus_refined_s"] += est - t
                    e["ts"] = t; e["ts_source"] = "gen-throughput estimate" if est is not None else "stamp"
                prev_dec, prev_run, prev_stamp = e["ts"], e.get("running", 0), e["ts_stamp"]
            last = e["ts"]
        quality[str(r)] = q
    return quality


def parse_sglang_lines(lines, offset_s=None, interval=40, quality=None):
    """parse_sglang_line over lines, times refined (refine_sglang_times); quality, a dict, receives the per-rank
    refinement figures."""
    ev = [e for e in (parse_sglang_line(l, offset_s) for l in lines) if e is not None]
    q = refine_sglang_times(ev, interval)
    if quality is not None:
        quality.update(q)
    return ev


# ------------------------------------------------------------------------------------------------------------ vLLM
VLLM_TS = re.compile(r"(?:INFO|WARNING|DEBUG)\s+(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})")
VLLM_STATS = {"prompt_tput": r"Avg prompt (?:throughput|tput): " + NUM, "gen_tput": r"Avg generation (?:throughput|tput): " + NUM,
              "running": r"Running: (\d+)", "waiting": r"Waiting: (\d+)", "finished": r"Finished: (\d+)",
              "deferred": r"Deferred: (\d+)", "kv_used_pct": r"GPU KV cache (?:usage|used): " + NUM + "%",
              "prefix_hit_pct": r"(?<!External )[Pp]refix cache hit rate: " + NUM + "%",
              "external_prefix_hit_pct": r"External prefix cache hit rate: " + NUM + "%"}
VLLM_SPEC = {"mean_acceptance_length": r"Mean acceptance length: " + NUM, "accepted": r"Accepted: (\d+) tokens",
             "drafted": r"Drafted: (\d+) tokens"}
VLLM_ENGINE = re.compile(r"Engine (\d+):")


def parse_vllm_line(raw, year, offset_s=None):
    """A vLLM periodic stats line (kind "Stats") or SpecDecoding line (kind "Spec") -> event, else None. vLLM stamps
    carry no year: `year` supplies it."""
    line = ANSI.sub("", raw.rstrip("\n"))
    kind = "Stats" if re.search(VLLM_STATS["prompt_tput"], line) else "Spec" if "SpecDecoding metrics" in line else None
    m = VLLM_TS.search(line) if kind else None
    if not m:
        return None
    mo, da, hh, mi, ss = (int(x) for x in m.groups())
    ev = {"ts": naive_epoch(dt.datetime(year, mo, da, hh, mi, ss), offset_s), "subsec": False, "line": line,
          "kind": kind, "engine": "vllm"}
    em = VLLM_ENGINE.search(line)
    ev["dp_rank"] = int(em.group(1)) if em else None  # None: the Rust frontend's sum over engines
    for k, rx in (VLLM_STATS if kind == "Stats" else VLLM_SPEC).items():
        mm = re.search(rx, line)
        if mm:
            ev[k] = _value(mm.group(1))
    return ev


def parse_vllm_lines(lines, year, offset_s=None):
    return [e for e in (parse_vllm_line(l, year, offset_s) for l in lines) if e is not None]


def vllm_log_summary(events, window=None):
    """Per engine ("all" for lines without an engine index) over [t0, t1]: the stats lines' running / waiting / KV use
    (median, max), prompt and generation throughput (mean of the lines; x the line interval = tokens), prefix-cache hit
    rates (mean), and the SpecDecoding lines' accepted / drafted tokens with their mean acceptance length."""
    t0, t1 = window or (-math.inf, math.inf)
    out = {}
    for key, grp in _group(e for e in events if t0 <= e["ts"] <= t1).items():
        st = [e for e in grp if e["kind"] == "Stats"]; sp = [e for e in grp if e["kind"] == "Spec"]
        def col(k, xs=st):
            return [e[k] for e in xs if e.get(k) is not None]
        ts = sorted(e["ts"] for e in st)
        o = {"stats_lines": len(st), "line_interval_s": statistics.median([b - a for a, b in zip(ts, ts[1:])]) if len(ts) > 1 else None}
        for k in ("running", "waiting", "kv_used_pct"):
            v = col(k)
            o[k] = {"median": statistics.median(v) if v else None, "max": max(v, default=None)}
        for k in ("prompt_tput", "gen_tput", "prefix_hit_pct", "external_prefix_hit_pct"):
            v = col(k)
            o[k + "_mean"] = statistics.mean(v) if v else None
        acc, dra = sum(col("accepted", sp)), sum(col("drafted", sp))
        w = [(e["mean_acceptance_length"], e.get("drafted", 0)) for e in sp if e.get("mean_acceptance_length")]
        o["spec"] = {"lines": len(sp), "accepted": acc, "drafted": dra,
                     "mean_acceptance_length_drafted_weighted": (sum(a * d for a, d in w) / sum(d for _, d in w)
                                                                 if w and sum(d for _, d in w) else None)}
        out[key] = o
    return out


def _group(events):
    g = collections.defaultdict(list)
    for e in events:
        g["all" if e.get("dp_rank") is None else str(e["dp_rank"])].append(e)
    return g


# ------------------------------------------------------------------------------------------------------ Prometheus
PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+(\S+)(?:\s+\d+)?$")
PROM_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse_prom_text(text):
    """Prometheus text exposition -> ({(name, labels tuple): value}, {family: type})."""
    vals, types = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE"):
            p = line.split()
            if len(p) >= 4:
                types[p[2]] = p[3]
            continue
        if not line or line.startswith("#"):
            continue
        m = PROM_LINE.match(line.strip())
        if not m:
            continue
        labels = tuple(sorted(PROM_LABEL.findall(m.group(3) or "")))
        try:
            vals[(m.group(1), labels)] = float(m.group(4))
        except ValueError:
            continue
    return vals, types


def prom_snapshot_pair(first_text, last_text):
    """Two /metrics snapshots (window start, end) -> the normalized form of read_aiperf_server_metrics: counters'
    and histograms' deltas, gauges' last value (stats avg/min/max of the two)."""
    a, _ = parse_prom_text(first_text)
    b, types = parse_prom_text(last_text)
    fam = {}
    for (name, labels), v in b.items():
        base, kind = name, None
        for suf in ("_bucket", "_sum", "_count", "_total", "_created"):
            if name.endswith(suf) and name[: -len(suf)] in types:
                base = name[: -len(suf)]; kind = suf
                break
        t = types.get(base, types.get(name, "untyped"))
        if kind == "_created":
            continue
        lab = dict(labels)
        le = lab.pop("le", None)
        key = (base, tuple(sorted(lab.items())))
        s = fam.setdefault(base, {"type": t, "series": {}}).setdefault("series", {}).setdefault(
            key, {"labels": lab, "stats": {}, "buckets": {}} if t == "histogram" else {"labels": lab, "stats": {}})
        d = v - a.get((name, labels), 0.0)
        if t == "histogram":
            if kind == "_bucket":
                s["buckets"][le] = d
            elif kind == "_sum":
                s["stats"]["sum"] = d
            elif kind == "_count":
                s["stats"]["count"] = d
        elif t == "counter":
            s["stats"]["total"] = d
        else:
            v0 = a.get((name, labels))
            s["stats"] = {"avg": v if v0 is None else (v + v0) / 2, "min": v if v0 is None else min(v, v0),
                          "max": v if v0 is None else max(v, v0), "last": v}
    return {"source": "prometheus snapshot pair",
            "metrics": {n: {"type": f["type"], "series": list(f["series"].values())} for n, f in fam.items()}}


def read_aiperf_server_metrics(path, endpoint=None):
    """AIPerf server_metrics_export.json (profiling phase) -> {"source", "endpoint", "phase_ns", "metrics": {name:
    {"type", "series": [{"labels", "stats", "buckets"?}]}}}. Several scraped endpoints (a router proxying the engine's
    /metrics and the engine) carry the same series: one endpoint is kept, `endpoint` (a substring) or else the one
    with the most series, ties to an endpoint that is not the client's target URL (the engine, not its router)."""
    d = json.load(open(path))
    count = collections.Counter(s.get("endpoint_url") for m in d["metrics"].values() for s in m["series"])
    target = set((d.get("input_config", {}).get("endpoint", {}) or {}).get("urls", []) or [])
    if endpoint:
        cands = [u for u in count if endpoint in (u or "")]
        if not cands:
            raise SystemExit(f"{path}: no endpoint matching {endpoint!r} among {sorted(count)}")
    else:
        cands = list(count)
    best = max(cands, key=lambda u: (count[u], not any((u or "").startswith(t.rstrip("/")) for t in target), u or ""))
    out = {"source": "aiperf server_metrics_export.json", "path": path, "endpoint": best,
           "endpoints": dict(count), "phase_ns": d.get("summary", {}).get("phase_time_ranges", {}).get(d.get("metrics_phase", "profiling")),
           "metrics": {}}
    for name, m in d["metrics"].items():
        ser = [{"labels": s.get("labels") or {}, "stats": s.get("stats") or {}, **({"buckets": s["buckets"]} if "buckets" in s else {})}
               for s in m["series"] if s.get("endpoint_url") == best]
        if ser:
            out["metrics"][name] = {"type": m["type"], "series": ser}
    return out


def prom_quantile(buckets, q):
    """histogram_quantile over cumulative buckets {le: count} (le as text, '+Inf' last)."""
    bs = sorted(((math.inf if k in ("+Inf", "inf", "Inf") else float(k)), float(v)) for k, v in buckets.items())
    if not bs or bs[-1][1] <= 0:
        return None
    total = bs[-1][1]; rank = q * total; plo, clo = 0.0, 0.0
    for le, c in bs:
        if c >= rank:
            if math.isinf(le):
                return plo
            return plo + (le - plo) * ((rank - clo) / (c - clo) if c > clo else 0.0)
        plo, clo = le, c
    return bs[-2][0] if len(bs) > 1 else None


def _cum_buckets(buckets):
    """Cumulative buckets {le: count} as [(le, count)] sorted by le ('+Inf' as math.inf)."""
    return sorted(((math.inf if k in ("+Inf", "inf", "Inf") else float(k)), float(v)) for k, v in buckets.items())


def prom_quantile_bounds(buckets, q):
    """The bucket that holds the q-quantile of a cumulative histogram: (lower edge, upper edge), the rank q x count
    (Prometheus histogram_quantile's rank) falling in (lower, upper]; the upper edge is math.inf in the +Inf bucket and
    the lower edge 0 in the first. None for an empty histogram. Exact bounds, where prom_quantile interpolates."""
    bs = _cum_buckets(buckets)
    if not bs or bs[-1][1] <= 0:
        return None
    rank, lo = q * bs[-1][1], 0.0
    for le, c in bs:
        if c >= rank and c > 0:
            return (lo, le)
        lo = le
    return (lo, math.inf)


def prom_count_above(buckets, x):
    """Observations above x in a cumulative histogram: (lower, upper) bounds, equal when x is a bucket edge (the
    count above the largest edge <= x is the upper bound, above the smallest edge >= x the lower)."""
    bs = _cum_buckets(buckets)
    if not bs:
        return None
    total = bs[-1][1]
    below = [c for le, c in bs if le <= x]
    above = [c for le, c in bs if le >= x]
    return (total - (above[0] if above else total), total - (below[-1] if below else 0.0))


def prom_sum_bounds_above(buckets, total_sum, x):
    """Bounds of the summed values of the observations above the bucket edge x, from the histogram's exact sum less
    the bounds of the observations at or below x (each in its bucket (lower, upper]): (lower, upper), or None when x
    is not an edge."""
    bs = _cum_buckets(buckets)
    if not any(le == x for le, _ in bs):
        return None
    lo_sum = hi_sum = 0.0
    prev_le, prev_c = 0.0, 0.0
    for le, c in bs:
        if le > x:
            break
        n = c - prev_c
        lo_sum += n * prev_le
        hi_sum += n * le
        prev_le, prev_c = le, c
    return (total_sum - hi_sum, total_sum - lo_sum)


RANK_LABEL = {"sglang": "dp_rank", "vllm": "engine"}


def _series(norm, name):
    return (norm["metrics"].get(name) or {}).get("series", [])


def _by_rank(norm, name, engine, by=None):
    """{rank: {label value of `by` or "": series}} for a metric (rank "all" for series without the rank label)."""
    out = collections.defaultdict(dict)
    for s in _series(norm, name):
        r = s["labels"].get(RANK_LABEL[engine], "all")
        out[str(r)][s["labels"].get(by, "") if by else ""] = s
    return out


def _hist(s):
    st = s["stats"]; b = s.get("buckets") or {}
    n = st.get("count") or 0
    o = {"count": n, "sum": st.get("sum"), "mean": (st["sum"] / n) if n and st.get("sum") is not None else None}
    if b and n:
        o["p50_estimate"] = prom_quantile(b, .5); o["p90_estimate"] = prom_quantile(b, .9)
        o["p99_estimate"] = prom_quantile(b, .99)
    return o


def _gauge(s):
    st = s["stats"]
    return {k: st.get(k) for k in ("avg", "p50", "p90", "max") if k in st} or {"last": st.get("last")}


def _sum_hists(ss):
    """Histogram series summed over a label (e.g. vLLM's is_streaming)."""
    out = {"stats": {"count": 0, "sum": 0.0}, "buckets": collections.Counter()}
    for s in ss:
        out["stats"]["count"] += s["stats"].get("count") or 0
        out["stats"]["sum"] += s["stats"].get("sum") or 0.0
        out["buckets"].update({k: v for k, v in (s.get("buckets") or {}).items()})
    return out


def metric_parts(norm, engine):
    """Per DP rank (and "all" for series without a rank) the breakdown parts the engine's Prometheus metrics give
    over the window (module docstring); every value is exact over the scraped window (counters and histogram
    sums/counts) except the *_estimate percentiles (bucket interpolation) and gauge statistics (scrape samples)."""
    ranks = collections.defaultdict(dict)
    def put(r, k, v):
        ranks[r][k] = v
    if engine == "sglang":
        for r, m in _by_rank(norm, "sglang:cuda_graph_passes", engine, "mode").items():
            put(r, "prefill_rounds", sum(s["stats"].get("total", 0) for k, s in m.items() if k.startswith("prefill")))
            put(r, "decode_rounds", sum(s["stats"].get("total", 0) for k, s in m.items() if k.startswith("decode")))
            put(r, "rounds_by_mode", {k: s["stats"].get("total") for k, s in m.items()})
        for r, m in _by_rank(norm, "sglang:scheduler_iterations", engine).items():
            put(r, "scheduler_iterations", m[""]["stats"].get("total"))
        for r, m in _by_rank(norm, "sglang:scheduler_stage_seconds", engine, "category").items():
            st = {k: s["stats"].get("total") for k, s in m.items()}
            put(r, "scheduler_stage_s", st)
            put(r, "forward_s (run_batch + process_batch_result)", (st.get("run_batch") or 0) + (st.get("process_batch_result") or 0))
        for r, m in _by_rank(norm, "sglang:scheduler_idle_seconds", engine).items():
            put(r, "scheduler_idle_s", m[""]["stats"].get("total"))
        for r, m in _by_rank(norm, "sglang:realtime_tokens", engine, "mode").items():
            t = {k: s["stats"].get("total") for k, s in m.items()}
            put(r, "tokens", t)
            c, p = t.get("prefill_cache") or 0, t.get("prefill_compute") or 0
            put(r, "prefix_cached_share", c / (c + p) if c + p else None)
        for r, m in _by_rank(norm, "sglang:prefill_effective_tokens", engine, "mode").items():
            put(r, "prefill_tokens_by_source", {k: s["stats"].get("total") for k, s in m.items()})
        for r, m in _by_rank(norm, "sglang:queue_time_seconds", engine).items():
            put(r, "queue_time_s", _hist(m[""]))
        for r, m in _by_rank(norm, "sglang:per_stage_req_latency_seconds", engine, "stage").items():
            put(r, "request_stage_s", {k: _hist(s) for k, s in m.items()})
        for r, m in _by_rank(norm, "sglang:prefill_delayer_wait_seconds", engine).items():
            put(r, "prefill_delayer_wait_s", _hist(m[""]))
        for name, key in (("sglang:num_running_reqs", "running"), ("sglang:num_queue_reqs", "queue"),
                          ("sglang:token_usage", "kv_token_usage"), ("sglang:cache_hit_rate", "cache_hit_rate_gauge"),
                          ("sglang:spec_accept_length", "accept_len_gauge"), ("sglang:kv_used_tokens", "kv_used_tokens")):
            for r, m in _by_rank(norm, name, engine).items():
                put(r, key, _gauge(m[""]))
        glob = {}
        for name, key in (("sglang:prompt_tokens_histogram", "prompt_tokens_per_request"),
                          ("sglang:uncached_prompt_tokens_histogram", "uncached_prompt_tokens_per_request"),
                          ("sglang:generation_tokens_histogram", "generation_tokens_per_request"),
                          ("sglang:inter_token_latency_seconds", "inter_token_latency_s"),
                          ("sglang:time_to_first_token_seconds", "time_to_first_token_s"),
                          ("sglang:e2e_request_latency_seconds", "e2e_request_latency_s")):
            ss = _series(norm, name)
            if ss:
                glob[key] = _hist(_sum_hists(ss))
        ver = _series(norm, "sglang:spec_verify_calls")
        if ver:
            glob["spec_verify_calls"] = sum(s["stats"].get("total", 0) for s in ver)
    elif engine == "vllm":
        for r, m in _by_rank(norm, "vllm:iteration_tokens_total", engine).items():
            h = _hist(m[""]); b = m[""].get("buckets") or {}
            n = h["count"] or 0
            def share_le(x):
                return (float(b.get(x, 0)) / n) if n else None
            h["share_le_128"], h["share_le_512"], h["share_le_2048"] = share_le("128.0"), share_le("512.0"), share_le("2048.0")
            put(r, "iteration_tokens (one record per engine-step stats record)", h)
        for name, key in (("vllm:request_queue_time_seconds", "queue_time_s"),
                          ("vllm:request_prefill_time_seconds", "request_prefill_time_s"),
                          ("vllm:request_decode_time_seconds", "request_decode_time_s"),
                          ("vllm:request_inference_time_seconds", "request_inference_time_s"),
                          ("vllm:time_to_first_token_seconds", "time_to_first_token_s"),
                          ("vllm:inter_token_latency_seconds", "inter_token_latency_s"),
                          ("vllm:request_time_per_output_token_seconds", "time_per_output_token_s"),
                          ("vllm:e2e_request_latency_seconds", "e2e_request_latency_s"),
                          ("vllm:request_prompt_tokens", "prompt_tokens_per_request"),
                          ("vllm:request_prefill_kv_computed_tokens", "computed_prompt_tokens_per_request"),
                          ("vllm:request_generation_tokens", "generation_tokens_per_request")):
            for r, m in _by_rank(norm, name, engine).items():
                put(r, key, _hist(m[""]))
        for r, m in _by_rank(norm, "vllm:prompt_tokens_by_source", engine, "source").items():
            t = {k: s["stats"].get("total") for k, s in m.items()}
            put(r, "prompt_tokens_by_source", t)
            c = (t.get("local_cache_hit") or 0) + (t.get("external_kv_transfer") or 0); p = t.get("local_compute") or 0
            put(r, "prefix_cached_share", c / (c + p) if c + p else None)
        for name, key in (("vllm:prompt_tokens", "prompt_tokens"), ("vllm:generation_tokens", "generation_tokens"),
                          ("vllm:prefix_cache_queries", "prefix_cache_queries"), ("vllm:prefix_cache_hits", "prefix_cache_hits"),
                          ("vllm:external_prefix_cache_queries", "external_prefix_cache_queries"),
                          ("vllm:external_prefix_cache_hits", "external_prefix_cache_hits"),
                          ("vllm:num_preemptions", "preemptions"), ("vllm:spec_decode_num_drafts", "spec_drafts"),
                          ("vllm:spec_decode_num_accepted_tokens", "spec_accepted_tokens"),
                          ("vllm:spec_decode_num_draft_tokens", "spec_draft_tokens")):
            for r, m in _by_rank(norm, name, engine).items():
                put(r, key, m[""]["stats"].get("total"))
        for r, x in ranks.items():
            if x.get("spec_drafts"):
                x["acceptance_length"] = 1 + (x.get("spec_accepted_tokens") or 0) / x["spec_drafts"]
        for r, m in _by_rank(norm, "vllm:umbp_transfer_bytes", engine, "operation").items():
            put(r, "kv_offload_bytes", {k: s["stats"].get("total") for k, s in m.items()})
        for name, key in (("vllm:num_requests_running", "running"), ("vllm:num_requests_waiting", "queue"),
                          ("vllm:kv_cache_usage_perc", "kv_cache_usage")):
            for r, m in _by_rank(norm, name, engine).items():
                put(r, key, _gauge(m[""]))
        glob = {}
    else:
        raise ValueError(f"metric_parts: engine {engine!r} has no Prometheus reader")
    return {"source": norm.get("source"), "endpoint": norm.get("endpoint"), "phase_ns": norm.get("phase_ns"),
            "ranks": {r: ranks[r] for r in sorted(ranks)}, "global": glob}


# ------------------------------------------------------------------------------------- vLLM step makeup (batch_log)
VLLM_STEP_MAKEUP_RULE = (
    "vLLM records no per-step line here: per engine (DP rank) and pooled over engines ('all', its per-second rates per "
    "engine), from the Prometheus histograms over the scraped window. iteration_tokens_total holds one record per "
    "engine step, but its value is not the step's scheduled tokens: it is the computed (uncached) prompt tokens of the "
    "requests whose prefill completed in that step, all their chunks at once, plus the tokens generated in it (its sum "
    "equals prompt_tokens_by_source local_compute plus generation_tokens; records above the 32,768-token step budget "
    "show it). A record above M tokens (--prefill-step-min-tokens, a bucket edge) is a step that completed a prefill "
    "when M >= max_num_seqs x (1 + speculative tokens), the most a step can generate: their count is a lower bound of "
    "the prefill-carrying steps (a step carrying only a middle chunk records no prompt token), so computed prompt "
    "tokens / that count is an upper bound of the mean prompt tokens a prefill-carrying step (round 12's 27,511 read "
    "M = 2048 as prefill steps). The records' own tokens above M are bounded from the histogram's exact sum "
    "(prom_sum_bounds_above) and their p10/median/p90 by their buckets (prom_quantile_bounds). Requests with prompt "
    "tokens a step and capped steps are not in these records. Requests whose computed prompt exceeds T "
    "(request_prefill_kv_computed_tokens, bounds between bucket edges) are those a cap at T split when it applied. "
    "Queue time (engine arrival to first scheduled) and TTFT (request_queue_time_seconds, "
    "time_to_first_token_seconds) percentiles are bucket bounds beside histogram_quantile's estimate.")


def vllm_step_makeup(norm, threshold=None, min_tokens=2048.0, seconds=None):
    """VLLM_STEP_MAKEUP_RULE over read_aiperf_server_metrics(...) (or prom_snapshot_pair's form): per engine and "all"
    the steps, steps/s per engine (seconds: the window, default the export's phase span), the records above
    min_tokens (prefill-completing steps), prompt tokens computed and per such record, those records' token bounds,
    the identity check (records' sum = computed prompt + generated tokens), computed prompt tokens per request above
    threshold, and queue time / TTFT percentile bounds (p50, p90, p99)."""
    if seconds is None and norm.get("phase_ns"):
        seconds = (norm["phase_ns"]["end_ns"] - norm["phase_ns"]["start_ns"]) / 1e9
    per = collections.defaultdict(dict)

    def pool(name, by=None):
        out = {}
        for r, m in _by_rank(norm, name, "vllm", by).items():
            out[r] = m
        if out:
            ss = [s for m in out.values() for s in m.values()]
            if by is None:
                out["all"] = {"": _sum_hists(ss) if ss and "buckets" in ss[0] else
                              {"stats": {"total": sum(s["stats"].get("total") or 0 for s in ss)}}}
        return out

    it = pool("vllm:iteration_tokens_total")
    engines = max(len([r for r in it if r != "all"]), 1)
    for r, m in it.items():
        div = engines if r == "all" else 1
        s = m[""]; b = s.get("buckets") or {}; n = s["stats"].get("count") or 0
        above = prom_count_above(b, min_tokens)
        steps_above = above[0] if above and above[0] == above[1] else None
        sb = prom_sum_bounds_above(b, s["stats"].get("sum") or 0.0, min_tokens)
        tail = {}
        if b and steps_above:
            # the counted steps' buckets alone: the cumulative counts above min_tokens, shifted
            bs = _cum_buckets(b); base = max([c for le, c in bs if le <= min_tokens], default=0.0)
            sub = {("+Inf" if math.isinf(le) else str(le)): c - base for le, c in bs if le > min_tokens}
            for q in (0.1, 0.5, 0.9):
                lo, hi = prom_quantile_bounds(sub, q)
                tail[f"p{int(q * 100)}"] = [max(lo, min_tokens), hi]
        per[r].update({"steps": n, "steps_per_s": n / seconds / div if seconds and n else None,
                       "records_sum": s["stats"].get("sum"),
                       "steps_above_min_tokens": steps_above,
                       "steps_above_min_tokens_per_s": steps_above / seconds / div if seconds and steps_above else None,
                       "steps_per_step_above_min_tokens": n / steps_above if steps_above else None,
                       "step_tokens_above_min_tokens_mean_bounds": [sb[0] / steps_above, sb[1] / steps_above]
                       if sb and steps_above else None,
                       "step_tokens_above_min_tokens_bucket_bounds": tail or None,
                       "step_tokens_buckets": dict(b)})
    src = pool("vllm:prompt_tokens_by_source", "source")
    comp = {}
    for r, m in src.items():
        comp[r] = (m.get("local_compute") or {}).get("stats", {}).get("total")
    if comp:
        comp["all"] = sum(v or 0 for v in comp.values())
    gen = pool("vllm:generation_tokens")
    for r, v in comp.items():
        x = per[r]
        x["prompt_tokens_computed"] = v
        g = ((gen.get(r) or {}).get("") or {}).get("stats", {}).get("total")
        x["generation_tokens"] = g
        x["records_sum_is_computed_plus_generated"] = (x.get("records_sum") is not None and v is not None
                                                       and g is not None and abs(x["records_sum"] - v - g) < 0.5)
        x["prompt_tokens_per_step_above_min_tokens"] = (v / x["steps_above_min_tokens"]
                                                         if v is not None and x.get("steps_above_min_tokens") else None)
    req = pool("vllm:request_prefill_kv_computed_tokens")
    for r, m in req.items():
        s = m[""]; b = s.get("buckets") or {}
        per[r]["requests"] = s["stats"].get("count")
        per[r]["computed_prompt_tokens_per_request_mean"] = ((s["stats"].get("sum") or 0) / s["stats"]["count"]
                                                             if s["stats"].get("count") else None)
        if threshold is not None:
            per[r]["requests_computed_above_threshold_bounds"] = prom_count_above(b, threshold)
    for name, key in (("vllm:request_queue_time_seconds", "queue_s"), ("vllm:time_to_first_token_seconds", "ttft_s")):
        for r, m in pool(name).items():
            s = m[""]; b = s.get("buckets") or {}; n = s["stats"].get("count") or 0
            per[r][key] = {"n": n, "mean": (s["stats"].get("sum") or 0) / n if n else None,
                           **{f"p{int(q * 100)}_bounds": prom_quantile_bounds(b, q) for q in (0.5, 0.9, 0.99)},
                           **{f"p{int(q * 100)}_estimate": prom_quantile(b, q) for q in (0.5, 0.9, 0.99)}}
    return {"engine": "vllm", "rule": VLLM_STEP_MAKEUP_RULE, "source": norm.get("source"), "path": norm.get("path"),
            "endpoint": norm.get("endpoint"), "phase_ns": norm.get("phase_ns"), "seconds": seconds,
            "min_tokens": min_tokens, "threshold": threshold,
            "missing": {"requests_with_prompt_tokens_a_step": "no per-step record: iteration_tokens_total counts "
                        "tokens, not requests (a vLLM served with the toolkit recipe's RECIPE_STEP_RECORD=on gives it per step: "
                        "batch_log.py vllm-steps)",
                        "capped_steps": "no per-step record of the long_prefill_token_threshold cut (the cap is "
                        "always on in vLLM's recipe; only requests whose computed prompt exceeds T are bounded)"},
            "ranks": {r: per[r] for r in sorted(per, key=lambda k: (k == "all", k))}}


# ----------------------------------------------------------------------------------------- the parts and their source
# One row per part of the TokenSpeed breakdown: how each engine's records give it at the InferenceX settings (SGLang
# decode-log-interval 40, vLLM stats every 10 s, both with Prometheus metrics), and what would make it exact.
PARTS = [
    ("prefill (extend) rounds per rank", "exact: Prefill/Mix lines",
     "exact: Prefill lines; Prometheus cuda_graph_passes{mode=prefill_*}",
     "approximate: no prefill-only round (chunked prefill rides with decode in every step); steps with prompt tokens "
     "are not counted apart. Exact: per-step record (setting below)"),
    ("prefill tokens / prefix-cached tokens per rank", "exact: #new-token / #cached-token",
     "exact: Prefill lines #new-token / #cached-token; realtime_tokens{prefill_compute,prefill_cache}",
     "exact: prompt_tokens_by_source{local_compute,local_cache_hit,external_kv_transfer}"),
    ("prefill round size distribution", "exact: round-sizes",
     "exact: Prefill lines (round-sizes --engine sglang)",
     "approximate: iteration_tokens_total histogram (bucketed, one record per engine step: the computed prompt tokens of "
     "the requests whose prefill completed in it, all their chunks at once, plus its generated tokens; not the step's "
     "scheduled tokens, VLLM_STEP_MAKEUP_RULE)"),
    ("prefill time per rank", "exact at --decode-log-interval 1, else chunk median + interval fit",
     "approximate: Prefill-line times exact (input-throughput chain, ~1 ms), round time = chunk median of Prefill->Prefill "
     "gaps; unlogged decode rounds between them unattributed or the interval fit. Exact: --decode-log-interval 1",
     "missing: only per-request request_prefill_time (overlapping requests, not rank time). Needs a per-step record"),
    ("decode rounds per rank", "exact at interval 1, lines x interval otherwise",
     "exact: Prometheus cuda_graph_passes{mode=decode_*}; Decode lines x interval (+-interval at the edges)",
     "approximate: spec_decode_num_drafts = request-rounds, not rounds"),
    ("decode time / decode round time by batch", "exact at interval 1; step table from clean Decode gaps",
     "approximate: Decode-line times estimated (interval x mean running x accept len / gen throughput) and clamped; step table "
     "from clean intervals. Exact: --decode-log-interval 1",
     "missing: only per-request request_decode_time / inter-token latency. Needs a per-step record"),
    ("idle per rank", "exact at interval 1", "approximate: window - prefill - decode - unattributed (as TokenSpeed at "
     "interval > 1); Prometheus scheduler_idle_seconds and scheduler_stage_seconds{category=idle} exact",
     "missing: needs a per-step record"),
    ("busy (forward) time per rank", "= prefill + decode", "exact: scheduler_stage_seconds{run_batch,process_batch_result}",
     "approximate: window / step records x mean step (no per-step time)"),
    ("queueing", "#queue-req on lines; client TTFT", "exact: queue_time_seconds per rank (sum/count; percentiles bucketed); "
     "#queue-req on lines", "exact: request_queue_time_seconds per rank (sum/count); num_requests_waiting gauge (scrapes)"),
    ("running batch / slots", "exact: #running-req on lines", "exact on lines (Decode lines every interval rounds); "
     "num_running_reqs gauge", "approximate: num_requests_running gauge (scrape samples); stats lines every 10 s (all engines summed)"),
    ("KV use", "exact: #pages(active/cached/total) on Decode lines", "exact on lines: full token usage / #full token; "
     "token_usage, kv_used_tokens gauges", "approximate: kv_cache_usage_perc gauge (scrapes); KV offload bytes (umbp_transfer_bytes)"),
    ("prefix-cache hit share", "exact: event=ts_request_finished", "exact: realtime_tokens prefill_cache / (cache + compute)",
     "exact: prefix_cache_hits / queries and prompt_tokens_by_source"),
    ("acceptance length", "exact: Finish lines acc_len", "exact per interval: accept len on Decode lines; spec_accept_length gauge",
     "exact: 1 + spec_decode_num_accepted_tokens / spec_decode_num_drafts"),
    ("DP-rank split of all above", "exact: #dp-rank", "exact: DPn in the line prefix; dp_rank label",
     "exact for Prometheus (engine label); the Rust frontend's stats lines sum the engines"),
]
SETTINGS = {
    "sglang": "--decode-log-interval 1 (toolkit recipe RECIPE_DECODE_LOG_INTERVAL=1): one Decode line per decode round per "
              "rank, whose gen throughput then gives that round's time (#running-req x accept len / gen throughput) and "
              "chains like the Prefill lines; every decode round then adds SGLang's decode-stats pass (pool and cache "
              "counts, the Prometheus gauges with --enable-metrics) and one log write; a breakdown run's setting: screen "
              "its cost against the default before relying on it, never on a reported point",
    "vllm": "a per-step record: the toolkit recipe's RECIPE_STEP_RECORD=on (--enable-logging-iteration-details, which "
            "times every step with two GPU events on the output worker, plus serving/recipes/vllm-step-record's "
            "sitecustomize.py, which prints the records from the engine's own processes as vllm-step lines with "
            "their wall-clock start and end, and the prefill delayer's decisions as vllm-delayer lines; the Rust "
            "frontend every toolkit vLLM layout serves drops vLLM's own Iteration lines, so RECIPE_ITERATION_DETAILS=on "
            "alone logs no step), read by e2e_decompose.py --vllm-step-log and batch_log.py vllm-steps; "
            "VLLM_LOG_STATS_INTERVAL=1 (RECIPE_LOG_STATS_INTERVAL=1) only shortens the stats lines to 1 s (still "
            "summed over engines, no step time); the record adds one line per step per engine: screen its cost "
            "against the default before relying on it, never on a reported point",
}


def parts_table():
    return [{"part": p, "tokenspeed": t, "sglang": s, "vllm": v} for p, t, s, v in PARTS]


def parts_markdown():
    out = ["| part | TokenSpeed | SGLang | vLLM |", "|---|---|---|---|"]
    out += [f"| {p} | {t} | {s} | {v} |" for p, t, s, v in PARTS]
    out += ["", "Missing or approximate parts become exact with:"]
    out += [f"- {k}: {v}" for k, v in SETTINGS.items()]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------- vLLM run breakdown
def vllm_decompose(log, window, parts=None, year=None, offset_s=None):
    """A vLLM run over window (t0, t1): the stats lines' summary (vllm_log_summary) and, from the Prometheus parts
    (metric_parts), per engine (DP rank) the fields of e2e_decompose.decompose that vLLM's records give: prefill
    (computed) and prefix-cached prompt tokens, decode tokens, residency and queue (gauges), queue time, and the
    request-level prefill / decode time sums. prefill_time_s, decode_time_s and idle_s are None: vLLM records no
    per-step time (PARTS, SETTINGS["vllm"])."""
    t0, t1 = window if window else (None, None)
    if year is None:
        year = dt.datetime.fromtimestamp(t0 if t0 is not None else time.time(), dt.timezone.utc).year
    with open(log, errors="replace") as fh:
        ev = parse_vllm_lines(fh, year, offset_s)
    if t0 is None and ev:
        t0, t1 = ev[0]["ts"], ev[-1]["ts"]
    res = {"engine": "vllm", "log": log, "run_start_utc_epoch": t0, "run_end_utc_epoch": t1,
           "server_span_s": (t1 - t0) if t0 is not None else None, "run_start_rule": "given window" if window else
           "first and last stats line", "log_stats": vllm_log_summary(ev, (t0, t1) if t0 is not None else None),
           "ranks": {}, "warnings": []}
    if parts is None:
        res["warnings"].append("no --server-metrics / --metrics-snapshot: per-rank parts need vLLM's Prometheus metrics")
        return res
    span = res["server_span_s"]
    for r, x in parts["ranks"].items():
        src = x.get("prompt_tokens_by_source") or {}
        it = x.get("iteration_tokens (one record per engine-step stats record)") or {}
        run, que = x.get("running") or {}, x.get("queue") or {}
        res["ranks"][r] = {
            "prefill_tokens": src.get("local_compute"),
            "prefix_cached_tokens": (src.get("local_cache_hit") or 0) + (src.get("external_kv_transfer") or 0) if src else None,
            "prefix_cached_share": x.get("prefix_cached_share"),
            "external_kv_tokens": src.get("external_kv_transfer"),
            "decode_tokens": x.get("generation_tokens"),
            "step_records": it.get("count"), "tokens_per_step_record": it.get("mean"),
            "mean_step_record_s": (span / it["count"]) if it.get("count") and span else None,
            "max_running": run.get("max"), "running_avg": run.get("avg"),
            "max_queue": que.get("max"), "queue_avg": que.get("avg"),
            "queue_time_s": x.get("queue_time_s"), "request_prefill_time_s": x.get("request_prefill_time_s"),
            "request_decode_time_s": x.get("request_decode_time_s"), "acceptance_length": x.get("acceptance_length"),
            "kv_cache_usage": x.get("kv_cache_usage"), "kv_offload_bytes": x.get("kv_offload_bytes"),
            "preemptions": x.get("preemptions"),
            "prefill_time_s": None, "decode_time_s": None, "idle_s": None,
            "missing": "prefill_time_s, decode_time_s, idle_s: no per-step time in vLLM's records (" + SETTINGS["vllm"] + ")"}
    return res
