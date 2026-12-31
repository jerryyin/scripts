#!/usr/bin/env python3
"""Reference-engine (SGLang, vLLM, ATOM) server records for e2e_decompose.py and batch_log.py (--engine sglang|vllm|atom).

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
ATOM (`python3 -m atom.entrypoints.openai_server`, DP ranks = EngineCore-DP<r>; the ATOM section below): parse_atom_lines
  reads the engine-status lines (every 10 s per DP engine as InferenceX serves, every N forwards with the toolkit
  recipe's RECIPE_THROUGHPUT_LOG_STEPS=N, millisecond stamps with RECIPE_LOG_MORE=on) and atom_steps turns them into
  forwards, loop time and, at one line a forward, the forwards by kind (ATOM_STEPS_RULE); atom_step_makeup reads the
  atom: histograms of the AIPerf export per dp_rank (forwards carrying prompt tokens and decode rows, prompt tokens,
  rows, contexts, and with RECIPE_DEVICE_TIMER=on every real forward's device time: ATOM_STEP_MAKEUP_RULE);
  atom_decompose joins both for e2e_decompose.py --engine atom.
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
# vLLM's cross-DP prefill hold (vllm/v1/core/sched/dp_prefill_hold.py PrefillHoldPolicy._log, --enable-prefill-hold;
# e.g. the nightly-124544149 image): DP rank 0's summary every 30 s, with no flag beyond the hold itself,
#   DP prefill hold: <reason>=<count> ... | t_dec=<ms>ms F=<ms>ms a=<ms>ms/ktok b=<ms>ms/ktok w=<steps>
# t_dec the policy's pure-decode step period (an EWMA with a 10 s time constant of rank 0's wall-clock step period,
# stalls rejected), F + a * M + b * S its fitted mixed-step overhead (M the slowest rank's and S all ranks' prompt
# ktokens; w the fit's weight in steps), the reasons the decisions taken since the previous summary (VLLM_HOLD_RULE).
VLLM_HOLD = re.compile(r"DP prefill hold: (.*?) \| t_dec=" + NUM + r"ms F=" + NUM + r"ms a=" + NUM + r"ms/ktok b="
                       + NUM + r"ms/ktok w=" + NUM)
VLLM_HOLD_RULE = ("hold lines: vLLM's cross-DP prefill hold summary (DP rank 0, every 30 s; a server log with "
                  "--enable-prefill-hold needs no other flag) over the window: lines; t_dec, the policy's own estimate "
                  "of a pure-decode step period (EWMA, 10 s time constant), as the mean, median and p10 / p90 of the "
                  "lines with t_dec > 0 (the cold lines before its first estimate print 0); the mixed-step fit F, a, b "
                  "(means over the lines with w >= 1); and the decisions by reason summed over the lines")


VLLM_ITERATION = re.compile(
    r"Engine (\d+): Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
    r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([\d.]+) ms( \(dummy\))?,"
)


def vllm_iterations(lines):
    """Yield rank, index, prompt and generation sizes, elapsed ms and dummy flag from Rust frontend lines."""
    for raw in lines:
        if "Iteration(" in raw:
            match = VLLM_ITERATION.search(ANSI.sub("", raw))
            if not match:
                raise ValueError("malformed Rust iteration: " + raw[:250])
            yield (*map(int, match.groups()[:6]), float(match[7]), bool(match[8]))


def parse_vllm_line(raw, year, offset_s=None):
    """A vLLM periodic stats line (kind "Stats") or SpecDecoding line (kind "Spec") -> event, else None. vLLM stamps
    carry no year: `year` supplies it."""
    line = ANSI.sub("", raw.rstrip("\n"))
    kind = ("Stats" if re.search(VLLM_STATS["prompt_tput"], line) else "Spec" if "SpecDecoding metrics" in line
            else "Hold" if "DP prefill hold: " in line else None)
    m = VLLM_TS.search(line) if kind else None
    if not m:
        return None
    mo, da, hh, mi, ss = (int(x) for x in m.groups())
    ev = {"ts": naive_epoch(dt.datetime(year, mo, da, hh, mi, ss), offset_s), "subsec": False, "line": line,
          "kind": kind, "engine": "vllm"}
    if kind == "Hold":
        hm = VLLM_HOLD.search(line)
        if not hm:
            return None
        ev["dp_rank"] = None  # the policy is global: one summary, from DP rank 0
        ev["reasons"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", hm.group(1))}
        ev["t_dec_ms"], ev["f_ms"], ev["a_ms_ktok"], ev["b_ms_ktok"], ev["w"] = (_value(x) for x in hm.groups()[1:])
        return ev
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
        ho = [e for e in grp if e["kind"] == "Hold"]
        if ho:
            o["hold"] = vllm_hold_summary(ho)
        out[key] = o
    return out


def vllm_hold_summary(lines):
    """VLLM_HOLD_RULE over parse_vllm_line "Hold" events."""
    td = sorted(e["t_dec_ms"] for e in lines if e["t_dec_ms"] > 0)
    fit = [e for e in lines if e["w"] >= 1]
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None  # noqa: E731
    reasons = collections.Counter()
    for e in lines:
        reasons.update(e["reasons"])
    return {"rule": VLLM_HOLD_RULE, "lines": len(lines), "t_dec_lines": len(td),
            "t_dec_ms": {"mean": statistics.mean(td) if td else None, "median": statistics.median(td) if td else None,
                         "p10": q(td, 0.1), "p90": q(td, 0.9)},
            "fit_lines": len(fit), **{k + "_mean": statistics.mean(e[k] for e in fit) if fit else None
                                      for k in ("f_ms", "a_ms_ktok", "b_ms_ktok")},
            "reasons": dict(sorted(reasons.items()))}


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


# the metrics whose 1 s timeslices read_aiperf_server_metrics keeps (vllm_dp_balance); the others' are dropped
TIMESLICE_METRICS = ("vllm:generation_tokens", "vllm:iteration_tokens_total")
VLLM_DP_BALANCE_RULE = (
    "dp_balance: per 1 s timeslice of AIPerf's server-metrics export inside the phase, each DP engine's decode rows a "
    "step = its vllm:generation_tokens in the slice / (its acceptance length x its vllm:iteration_tokens_total count in "
    "the slice, its steps); per slice the largest engine's rows and the engines' mean, and the slices' step-weighted "
    "means of both, their ratio and difference (the rows a lockstep DP step waits on beyond the mean, at 1 s "
    "resolution: within-second imbalance is not seen). Slices where an engine ran no step are left out")


def vllm_dp_balance(norm):
    """VLLM_DP_BALANCE_RULE over a read_aiperf_server_metrics result (None without the timeslices)."""
    gen = {s["labels"].get("engine"): s for s in (norm["metrics"].get("vllm:generation_tokens") or {}).get("series", [])
           if s.get("timeslices")}
    it = {s["labels"].get("engine"): s for s in (norm["metrics"].get("vllm:iteration_tokens_total") or {}).get("series", [])
          if s.get("timeslices")}
    acc, dra = {}, {}
    for name, store in (("vllm:spec_decode_num_accepted_tokens", acc), ("vllm:spec_decode_num_drafts", dra)):
        for s in (norm["metrics"].get(name) or {}).get("series", []):
            store[s["labels"].get("engine")] = (s.get("stats") or {}).get("total") or 0.0
    engines = sorted(set(gen) & set(it), key=lambda e: (e is None, str(e)))
    if not engines:
        return None
    al = {e: (1 + acc[e] / dra[e]) if dra.get(e) else 1.0 for e in engines}
    ph = norm.get("phase_ns") or {}
    lo, hi = ph.get("start_ns", -math.inf), ph.get("end_ns", math.inf)
    slices = collections.defaultdict(dict)
    for e in engines:
        steps = {x["start_ns"]: x.get("count") or 0 for x in it[e]["timeslices"]}
        for x in gen[e]["timeslices"]:
            t = x["start_ns"]
            if lo <= t and x["end_ns"] <= hi and steps.get(t):
                slices[t][e] = ((x.get("total") or 0.0) / (al[e] * steps[t]), steps[t])
    w = sm = sx = 0.0
    n = 0
    for t, v in slices.items():
        if len(v) != len(engines):
            continue
        rows = [r for r, _ in v.values()]
        k = sum(c for _, c in v.values()) / len(v)
        w += k; sm += k * sum(rows) / len(rows); sx += k * max(rows); n += 1
    if not n or not sm:
        return None
    return {"rule": VLLM_DP_BALANCE_RULE, "engines": len(engines), "slices": n,
            "acceptance_length": {str(e): al[e] for e in engines},
            "mean_rows_a_step": sm / w, "max_engine_rows_a_step": sx / w, "max_over_mean": sx / sm,
            "max_minus_mean_rows": (sx - sm) / w}


def read_aiperf_server_metrics(path, endpoint=None, phase=None):
    """AIPerf server_metrics_export.json (profiling phase) -> {"source", "endpoint", "phase_ns", "metrics": {name:
    {"type", "series": [{"labels", "stats", "buckets"?}]}}}. Several scraped endpoints (a router proxying the engine's
    /metrics and the engine) carry the same series: one endpoint is kept, `endpoint` (a substring) or else the one
    with the most series, ties to an endpoint that is not the client's target URL (the engine, not its router).
    phase "warmup" reads the export's warmup_metrics and the warm-up phase's span instead (AIPerf 1.0.14 keeps both)."""
    d = json.load(open(path))
    if phase == "warmup":
        if "warmup_metrics" not in d:
            raise SystemExit(f"{path}: no warmup_metrics")
        d = {**d, "metrics": d["warmup_metrics"], "metrics_phase": "warmup"}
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
    if phase == "warmup":
        out.update(schema_version=d.get("schema_version"), aiperf_version=d.get("aiperf_version"))
    for name, m in d["metrics"].items():
        ser = [{"labels": s.get("labels") or {}, "stats": s.get("stats") or {}, **({"buckets": s["buckets"]} if "buckets" in s else {}),
                **({"timeslices": [{k: x.get(k) for k in ("start_ns", "end_ns", "total", "count")} for x in s["timeslices"]]}
                   if name in TIMESLICE_METRICS and "timeslices" in s else {})}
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


# ------------------------------------------------------------------------------------------------------------ ATOM
# ATOM (`python3 -m atom.entrypoints.openai_server`, ATOM 55f811b4 of rocm/atom-dev:nightly_202612050750; DP ranks =
# EngineCore-DP<r> processes). Its log has no per-round batch line; each DP engine writes the engine-status line
# (atom/model_engine/engine_stats.py EngineStats.maybe_log_throughput)
#   [Engine RRR: ][step S: ]Avg prompt throughput: P tokens/s, Avg generation throughput: G tokens/s, Running: R reqs,
#   Waiting: W reqs, GPU KV cache usage: K%|n/a, Prefix cache hit rate: H%|n/a
# every --throughput-log-interval s (10, as InferenceX serves) or, with --throughput-log-interval-steps N (the toolkit
# recipe's RECIPE_THROUGHPUT_LOG_STEPS=N), every N forwards, led by `step S:`, S the engine's cumulative forward count
# (dummy forwards of an idle DP rank included, so equal across ranks in lockstep). The line closes a window in the
# engine loop's heartbeat, before the next schedule(): with N=1 the line of step S holds exactly forward S's scheduled
# prompt tokens (schedule() -> _record_throughput) and its committed tokens (postprocess, synchronous in the same
# pass), each over the window's wall time from the previous line (idle stretches excluded: note_idle/note_busy), which
# the line does not print. Format (atom/utils/__init__.py getLogger, records of the EngineCore processes): default
# "[atom HH:MM:SS] message" (whole seconds, no date); ATOM_LOG_MORE=1 (RECIPE_LOG_MORE=on) "[atom LEVEL] YYYY-MM-DD
# HH:MM:SS.<ms> - <process>:<pid> - <file>:<line> - <function>" and the message on the next line, <ms> the integer
# milliseconds, not zero-padded ("05.7" is 5 s 7 ms).
ATOM_STATUS = re.compile(r"(?:(\S*)Engine (\d+): )(?:step (\d+): )?Avg prompt throughput: " + NUM + r" tokens/s, "
                         r"Avg generation throughput: " + NUM + r" tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
                         r"GPU KV cache usage: (n/a|" + NUM[1:-1] + r")%?, Prefix cache hit rate: (n/a|" + NUM[1:-1] + r")%?")
ATOM_TS = re.compile(r"^\[atom (\d{2}):(\d{2}):(\d{2})\] ")
ATOM_MORE = re.compile(r"^\[atom [A-Z]+\] (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\.(\d+) - (.+?):(\d+) - ")
ATOM_STEPS_RULE = (
    "Per DP engine over the window, from the engine-status lines (engine_logs ATOM comment): a line in step mode "
    "(`step S:`) closes S - S_prev forwards. Forwards = the last line's S - the first line's S (dummies included); "
    "loop time a forward = the lines' time span / forwards (with whole-second stamps bounded by span -+ 1 s). When "
    "every consecutive pair of an engine's lines is one forward apart (N=1), each line is one forward: kind prompt "
    "(P > 0: it scheduled prompt tokens), decode-only (P = 0, G > 0: it committed tokens and scheduled none) or empty "
    "(P = G = 0: a dummy forward for busy peers, or one that committed nothing); with millisecond stamps "
    "(ATOM_LOG_MORE) its loop time is the gap to the previous line (schedule, forward, postprocess and the DP "
    "synchronisation of the engine loop, not the device time alone) and its prompt and committed tokens are P and G "
    "x that gap (estimates: the line prints rates to 0.1 token/s over a window that excludes idle stretches, so they "
    "overstate tokens when the engine idled inside the gap). Rows (decode requests a forward) are not on the line: "
    "they are in the atom:decode_batch_size histogram (atom_step_makeup).")


def parse_atom_lines(lines, date=None, offset_s=None):
    """ATOM engine-status lines -> events {"ts" (epoch s or None), "subsec", "kind": "AtomStatus", "engine": "atom",
    "dp_rank", "step" (None in time mode), "prompt_tput", "gen_tput", "running", "waiting", "kv_used_pct",
    "prefix_hit_pct" (None for n/a), "process", "pid", "label", "line"}. A default-format stamp has no date: `date`
    (a datetime.date, the server's local date of the first line) supplies it and a stamp more than 12 h before the
    previous one starts the next day; without `date` those lines get ts None. ATOM_LOG_MORE headers carry their date."""
    out, header, day, last_tod = [], None, date, None
    for raw in lines:
        line = ANSI.sub("", raw.rstrip("\n"))
        hm = ATOM_MORE.match(line)
        if hm:
            header = hm
            continue
        m = ATOM_STATUS.search(line)
        if not m:
            header = None
            continue
        ts, subsec, proc, pid = None, False, None, None
        tm = ATOM_TS.match(line)
        if tm:
            tod = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + int(tm.group(3))
            if day is not None:
                if last_tod is not None and tod < last_tod - 43200:
                    day += dt.timedelta(days=1)
                last_tod = tod
                ts = naive_epoch(dt.datetime.combine(day, dt.time(0)) + dt.timedelta(seconds=tod), offset_s)
        elif header is not None:
            d = dt.datetime.strptime(header.group(1), "%Y-%m-%d %H:%M:%S")
            ts = naive_epoch(d, offset_s) + int(header.group(2)) / 1000.0
            subsec, proc, pid = True, header.group(3), int(header.group(4))
        header = None
        pct = lambda v: None if v == "n/a" else float(v)  # noqa: E731
        out.append({"ts": ts, "subsec": subsec, "kind": "AtomStatus", "engine": "atom", "label": m.group(1) or "",
                    "dp_rank": int(m.group(2)), "step": int(m.group(3)) if m.group(3) else None,
                    "prompt_tput": float(m.group(4)), "gen_tput": float(m.group(5)), "running": int(m.group(6)),
                    "waiting": int(m.group(7)), "kv_used_pct": pct(m.group(8)), "prefix_hit_pct": pct(m.group(9)),
                    "process": proc, "pid": pid, "line": line})
    return out


def _dist(xs):
    xs = sorted(xs)
    if not xs:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "max": None}
    q = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]  # noqa: E731
    return {"n": len(xs), "mean": statistics.mean(xs), "p50": q(0.5), "p90": q(0.9), "max": xs[-1]}


def atom_steps(events, window=None):
    """ATOM_STEPS_RULE over parse_atom_lines events in window (t0, t1) (all with a ts when None): per DP engine the
    lines, mode, forwards, loop time, and with one line a forward the forwards by kind with their loop times and
    tokens; running / waiting / KV use (median, max) and the prefix-cache hit rate's mean."""
    t0, t1 = window or (-math.inf, math.inf)
    by = collections.defaultdict(list)
    for e in events:
        if e["ts"] is not None and t0 <= e["ts"] <= t1:
            by[e["dp_rank"]].append(e)
    ranks = {}
    for r in sorted(by):
        ev = sorted(by[r], key=lambda e: (e["ts"], e["step"] or 0))
        steps = [e for e in ev if e["step"] is not None]
        sub = all(e["subsec"] for e in ev)
        o = {"lines": len(ev), "step_lines": len(steps), "subsec": sub,
             "mode": "steps" if steps and len(steps) == len(ev) else "time" if not steps else "mixed",
             "processes": sorted({f"{e['process']}:{e['pid']}" for e in ev if e["process"]})}
        for k in ("running", "waiting", "kv_used_pct"):
            v = [e[k] for e in ev if e[k] is not None]
            o[k] = {"median": statistics.median(v) if v else None, "max": max(v, default=None)}
        hit = [e["prefix_hit_pct"] for e in ev if e["prefix_hit_pct"] is not None]
        o["prefix_hit_pct_mean"] = statistics.mean(hit) if hit else None
        if len(ev) > 1:
            span = ev[-1]["ts"] - ev[0]["ts"]
            o["span_s"] = span
            o["line_gap_s_median"] = statistics.median(b["ts"] - a["ts"] for a, b in zip(ev, ev[1:]))
        if len(steps) > 1:
            diffs = [b["step"] - a["step"] for a, b in zip(steps, steps[1:])]
            fw = steps[-1]["step"] - steps[0]["step"]
            span = steps[-1]["ts"] - steps[0]["ts"]
            o["forwards"] = fw
            o["first_step"], o["last_step"] = steps[0]["step"], steps[-1]["step"]
            o["steps_per_line"] = statistics.median(diffs)
            o["step_gaps_not_interval"] = sum(1 for d in diffs if d != o["steps_per_line"])
            if fw > 0:
                o["loop_ms_mean"] = span / fw * 1e3
                o["loop_ms_mean_bounds"] = ([span / fw * 1e3] * 2 if sub else
                                            [max(span - 1.0, 0.0) / fw * 1e3, (span + 1.0) / fw * 1e3])
                o["forwards_per_s"] = fw / span if span > 0 else None
            if all(d == 1 for d in diffs):
                kinds = {k: {"forwards": 0, "loop_ms": [], "prompt_tokens_est": 0.0, "gen_tokens_est": 0.0}
                         for k in ("prompt", "decode_only", "empty")}
                for i, e in enumerate(steps):
                    k = "prompt" if e["prompt_tput"] > 0 else "decode_only" if e["gen_tput"] > 0 else "empty"
                    x = kinds[k]
                    if i == 0:
                        continue  # its window opened before the first line in the window
                    x["forwards"] += 1
                    if sub:
                        gap = e["ts"] - steps[i - 1]["ts"]
                        x["loop_ms"].append(gap * 1e3)
                        x["prompt_tokens_est"] += e["prompt_tput"] * gap
                        x["gen_tokens_est"] += e["gen_tput"] * gap
                n = sum(x["forwards"] for x in kinds.values())
                for k, x in kinds.items():
                    x["share"] = x["forwards"] / n if n else None
                    ms = x.pop("loop_ms")
                    x["loop_ms"] = _dist(ms) if sub else None
                    x["seconds"] = sum(ms) / 1e3 if sub else None
                    if not sub:
                        x["prompt_tokens_est"] = x["gen_tokens_est"] = None
                    x["prompt_tokens_per_forward_est"] = (x["prompt_tokens_est"] / x["forwards"]
                                                          if sub and x["forwards"] else None)
                o["per_forward"] = kinds
                if sub:
                    o["time_share"] = {k: (x["seconds"] / (span or 1.0)) for k, x in kinds.items()}
        else:
            # time mode: rate x the gap to the previous line approximates the tokens of that window
            pts = [b["prompt_tput"] * (b["ts"] - a["ts"]) for a, b in zip(ev, ev[1:])]
            gts = [b["gen_tput"] * (b["ts"] - a["ts"]) for a, b in zip(ev, ev[1:])]
            o["prompt_tokens_est"] = sum(pts) if pts else None
            o["gen_tokens_est"] = sum(gts) if gts else None
        ranks[str(r)] = o
    return {"engine": "atom", "rule": ATOM_STEPS_RULE, "window": None if window is None else list(window),
            "ranks": ranks}


ATOM_STEP_MAKEUP_RULE = (
    "Per DP rank (label dp_rank) over the scraped window, from ATOM's Prometheus histograms in AIPerf's "
    "server_metrics_export.json (atom/metrics/scheduler.py SchedulerMetrics.record_forward, once per real forward; "
    "dummy forwards are never observed): atom:prefill_batch_tokens counts the forwards that carry prompt tokens and "
    "sums their scheduled (uncached) prompt tokens; atom:decode_batch_size counts the forwards with decode rows and "
    "sums the rows; atom:prefill_context_tokens / atom:decode_context_tokens sum the contexts of those rows. With "
    "ATOM_ENABLE_METRICS_DEVICE_TIMER=1 (RECIPE_DEVICE_TIMER=on) atom:gpu_forward_seconds (tp_rank 0 of the rank) "
    "counts every real forward and sums its device time (target model only: no input preparation, sampling or "
    "drafting), so real forwards F, prompt-carrying P and decode-carrying D give decode-only F - P, prompt-only F - D "
    "and mixed P + D - F exactly; without it F lies in [max(P, D), P + D] and decode-only in [max(D - P, 0), D]. The "
    "device time is pooled over every kind (no per-kind split in the histogram). atom:mtp_decode_steps (summed over "
    "ranks and accepted_tokens) counts speculative verifications, one per decode row a forward, against the summed "
    "decode rows; acceptance = 1 + atom:mtp_accepted_tokens / those steps. ATOM_OFFLOAD_RULE (global): the KV offload "
    "store's traffic over the window from the atom:lmcache_* counters (load and save operations, tokens, load failures) "
    "and gauges (loads and saves in flight, requests parked on a KV load: summed over series, the window's mean and "
    "the sum of each series' largest sample, a bound on the largest total when several series); the prefix-cache hit "
    "atom:prefix_cache_cached_tokens / prefix_cache_full_tokens, of which atom:prefix_cache_offload_tokens came from "
    "the store (the scheduler counts offload = cached - HBM cached) and the rest from HBM.")


def _atom_series(norm, name):
    return _series(norm, name) or _series(norm, name + "_total")


def _atom_by_rank(norm, name):
    """{dp_rank: [series]} of an ATOM histogram (rank "all" for series without dp_rank)."""
    out = collections.defaultdict(list)
    for s in _atom_series(norm, name):
        out[str(s["labels"].get("dp_rank", "all"))].append(s)
    return out


def atom_step_makeup(norm, seconds=None):
    """ATOM_STEP_MAKEUP_RULE over read_aiperf_server_metrics(...) (or prom_snapshot_pair's form): per DP rank and
    "all" (summed) the forwards by kind with prompt tokens, decode rows and contexts per forward, the device forward
    time with the timer, and the global speculative counters; seconds (default the export's phase span) gives rates."""
    if seconds is None and norm.get("phase_ns"):
        seconds = (norm["phase_ns"]["end_ns"] - norm["phase_ns"]["start_ns"]) / 1e9

    def hist(ss):
        h = _sum_hists(ss)
        return h["stats"]["count"], h["stats"]["sum"], dict(h["buckets"])
    per = collections.defaultdict(dict)
    names = (("atom:prefill_batch_tokens", "prompt"), ("atom:decode_batch_size", "decode"),
             ("atom:prefill_context_tokens", "prefill_context"), ("atom:decode_context_tokens", "decode_context"),
             ("atom:prefill_request_tokens", "prefill_request"), ("atom:request_queue_time_seconds", "queue"))
    for name, key in names:
        for r, ss in _atom_by_rank(norm, name).items():
            n, s, b = hist(ss)
            per[r][key] = {"count": n, "sum": s, "mean": s / n if n else None,
                           **({"p50_estimate": prom_quantile(b, .5), "p90_estimate": prom_quantile(b, .9)} if b and n else {})}
    timed = collections.defaultdict(list)
    for s in _atom_series(norm, "atom:gpu_forward_seconds"):
        lab = s["labels"]
        if str(lab.get("pp_rank", "0")) == "0" and str(lab.get("tp_rank", "0")) == "0":
            timed[str(lab.get("dp_rank", "all"))].append(s)
    for r, ss in timed.items():
        n, s, b = hist(ss)
        per[r]["forward_device"] = {"count": n, "sum_s": s, "mean_ms": s / n * 1e3 if n else None,
                                    "p50_ms_estimate": (prom_quantile(b, .5) or 0) * 1e3 if b and n else None,
                                    "p90_ms_estimate": (prom_quantile(b, .9) or 0) * 1e3 if b and n else None,
                                    "p50_ms_bounds": [x * 1e3 for x in prom_quantile_bounds(b, .5)] if b and n else None}
    ranks = sorted((r for r in per if r != "all"), key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else k))
    if ranks:
        tot = {}
        for key in ("prompt", "decode", "prefill_context", "decode_context", "prefill_request", "queue"):
            xs = [per[r][key] for r in ranks if key in per[r]]
            if xs:
                n, s = sum(x["count"] for x in xs), sum(x["sum"] for x in xs)
                tot[key] = {"count": n, "sum": s, "mean": s / n if n else None}
        xs = [per[r]["forward_device"] for r in ranks if "forward_device" in per[r]]
        if xs:
            n, s = sum(x["count"] for x in xs), sum(x["sum_s"] for x in xs)
            tot["forward_device"] = {"count": n, "sum_s": s, "mean_ms": s / n * 1e3 if n else None}
        per["all"].update(tot)
    out = {}
    for r in ranks + (["all"] if ranks else []):
        x = per[r]
        P = (x.get("prompt") or {}).get("count") or 0
        D = (x.get("decode") or {}).get("count") or 0
        F = (x.get("forward_device") or {}).get("count")
        div = len(ranks) if r == "all" else 1
        o = {"prompt_forwards": P, "decode_forwards": D,
             "prompt_tokens": (x.get("prompt") or {}).get("sum"),
             "prompt_tokens_per_prompt_forward": (x.get("prompt") or {}).get("mean"),
             "decode_rows": (x.get("decode") or {}).get("sum"),
             "decode_rows_per_decode_forward": (x.get("decode") or {}).get("mean"),
             "prefill_context_tokens_per_prompt_forward": (x.get("prefill_context") or {}).get("mean"),
             "decode_context_tokens_per_decode_forward": (x.get("decode_context") or {}).get("mean"),
             "decode_context_per_row": ((x.get("decode_context") or {}).get("sum") / x["decode"]["sum"]
                                        if (x.get("decode") or {}).get("sum") and x.get("decode_context") else None),
             "requests_prefilled": (x.get("prefill_request") or {}).get("count"),
             "uncached_prompt_tokens_per_request": (x.get("prefill_request") or {}).get("mean"),
             "queue_s_mean": (x.get("queue") or {}).get("mean"),
             "forward_device": x.get("forward_device"), "device_timer": F is not None}
        if F is not None:
            o.update({"real_forwards": F, "decode_only_forwards": F - P, "prompt_only_forwards": F - D,
                      "mixed_forwards": P + D - F,
                      "consistent": F - P >= 0 and F - D >= 0 and P + D - F >= 0})
        else:
            o.update({"real_forwards_bounds": [max(P, D), P + D], "decode_only_forwards_bounds": [max(D - P, 0), D]})
        if seconds:
            o["seconds"] = seconds
            o["prompt_forwards_per_s"] = P / seconds / div
            o["decode_forwards_per_s"] = D / seconds / div
            if F is not None:
                o["real_forwards_per_s"] = F / seconds / div
                o["device_busy_share"] = (x["forward_device"]["sum_s"] / seconds / div) if x["forward_device"]["sum_s"] else 0.0
        out[r] = o
    spec = {"decode_steps": None, "accepted_tokens": None, "acceptance_length": None}
    st = _atom_series(norm, "atom:mtp_decode_steps")
    if st:
        spec["decode_steps"] = sum(s["stats"].get("total") or 0 for s in st)
        spec["by_accepted_tokens"] = {s["labels"].get("accepted_tokens", ""): s["stats"].get("total") for s in st}
    acc = _atom_series(norm, "atom:mtp_accepted_tokens")
    if acc:
        spec["accepted_tokens"] = sum(s["stats"].get("total") or 0 for s in acc)
    if spec["decode_steps"]:
        spec["acceptance_length"] = 1 + (spec["accepted_tokens"] or 0) / spec["decode_steps"]
        rows = (out.get("all") or {}).get("decode_rows")
        spec["decode_steps_per_decode_row"] = spec["decode_steps"] / rows if rows else None
    glob = {}
    for name, key in (("atom:prompt_tokens", "prompt_tokens_finished"), ("atom:generation_tokens", "generation_tokens_finished"),
                      ("atom:requests_finished", "requests_finished"), ("atom:prefix_cache_cached_tokens", "prefix_cached_tokens"),
                      ("atom:prefix_cache_full_tokens", "prefix_full_tokens"), ("atom:preemptions", "preemptions"),
                      ("atom:prefix_cache_offload_tokens", "prefix_offload_tokens"),
                      ("atom:lmcache_load_requests", "offload_load_requests"),
                      ("atom:lmcache_loaded_tokens", "offload_loaded_tokens"),
                      ("atom:lmcache_load_failures", "offload_load_failures"),
                      ("atom:lmcache_save_requests", "offload_save_requests"),
                      ("atom:lmcache_saved_tokens", "offload_saved_tokens")):
        ss = _atom_series(norm, name)
        if ss:
            glob[key] = sum(s["stats"].get("total") or 0 for s in ss)
    full = glob.get("prefix_full_tokens")
    if full:  # ATOM_OFFLOAD_RULE: cached tokens include the offload store's (scheduler: offload = cached - HBM cached)
        glob["prefix_hit"] = (glob.get("prefix_cached_tokens") or 0) / full
        if "prefix_offload_tokens" in glob:
            glob["prefix_hit_offload"] = glob["prefix_offload_tokens"] / full
            glob["prefix_hit_hbm"] = ((glob.get("prefix_cached_tokens") or 0) - glob["prefix_offload_tokens"]) / full
    for name, key in (("atom:lmcache_loads_pending", "offload_loads_pending"),
                      ("atom:lmcache_saves_pending", "offload_saves_pending"),
                      ("atom:requests_parked_kv_load", "requests_parked_kv_load")):
        ss = _atom_series(norm, name)
        if ss:  # gauges, summed over series: the window's mean and the sum of the series' largest samples (a bound)
            glob[key] = {"avg": sum(s["stats"].get("avg") or 0 for s in ss),
                         "max": sum(s["stats"].get("max") or 0 for s in ss)}
    return {"engine": "atom", "rule": ATOM_STEP_MAKEUP_RULE, "source": norm.get("source"), "path": norm.get("path"),
            "endpoint": norm.get("endpoint"), "phase_ns": norm.get("phase_ns"), "seconds": seconds,
            "ranks": out, "spec": spec, "global": glob,
            "missing": {"per_forward_device_time_by_kind": "atom:gpu_forward_seconds pools every kind (one histogram a "
                        "worker): per-kind loop time comes from the engine-status lines at one line a forward with "
                        "ATOM_LOG_MORE (batch_log.py atom-steps), device time per kind from a kernel trace",
                        "dummy_forwards": "never observed by the histograms: the engine-status lines' step count "
                        "(RECIPE_THROUGHPUT_LOG_STEPS) less real_forwards"}
            | ({} if any(v.get("device_timer") for v in out.values()) else
               {"real_forwards": "atom:gpu_forward_seconds absent (serve with RECIPE_DEVICE_TIMER=on): bounds only"})}


def atom_decompose(log, window, norm=None, date=None, offset_s=None):
    """An ATOM run over window (t0, t1): the engine-status lines per DP engine (atom_steps) and, from the Prometheus
    export, the per-rank step makeup (atom_step_makeup). prefill_time_s, decode_time_s and idle_s per rank are None:
    ATOM's records give loop time per forward kind only at one line a forward with millisecond stamps
    (SETTINGS["atom"])."""
    t0, t1 = window if window else (None, None)
    if date is None and t0 is not None:
        tz = dt.timezone(dt.timedelta(seconds=offset_s)) if offset_s is not None else None
        date = dt.datetime.fromtimestamp(t0, tz).date()
    with open(log, errors="replace") as fh:
        ev = parse_atom_lines(fh, date, offset_s)
    timed = [e["ts"] for e in ev if e["ts"] is not None]
    if t0 is None and timed:
        t0, t1 = min(timed), max(timed)
    res = {"engine": "atom", "log": log, "run_start_utc_epoch": t0, "run_end_utc_epoch": t1,
           "server_span_s": (t1 - t0) if t0 is not None else None,
           "run_start_rule": "given window" if window else "first and last engine-status line",
           "status_lines": len(ev), "status_lines_without_time": len(ev) - len(timed),
           "log_steps": atom_steps(ev, (t0, t1) if t0 is not None else None), "ranks": {}, "warnings": []}
    if len(ev) > len(timed):
        res["warnings"].append(f"{len(ev) - len(timed)} engine-status lines without a date (give the log's date)")
    if norm is None:
        res["warnings"].append("no --server-metrics: per-rank forwards, rows and prompt tokens need ATOM's Prometheus "
                               "metrics (AIPerf's server_metrics_export.json)")
        return res
    sm = atom_step_makeup(norm, None)  # rates over the export's phase span
    res["step_makeup"] = sm
    for r, x in sm["ranks"].items():
        ls = res["log_steps"]["ranks"].get(r, {})
        res["ranks"][r] = {**{k: x.get(k) for k in ("prompt_forwards", "decode_forwards", "real_forwards",
                                                      "decode_only_forwards", "mixed_forwards", "prompt_tokens",
                                                      "decode_rows", "decode_rows_per_decode_forward",
                                                      "prompt_tokens_per_prompt_forward")},
                           "forward_device_s": (x.get("forward_device") or {}).get("sum_s"),
                           "forwards_from_lines": ls.get("forwards"), "loop_ms_mean_from_lines": ls.get("loop_ms_mean"),
                           # the lines count dummies, the histograms do not; their windows differ (the lines' window,
                           # the export's phase), so the estimate compares rates
                           "dummy_forwards_per_s_est": (ls["forwards_per_s"] - x["real_forwards_per_s"]
                                                        if ls.get("forwards_per_s") is not None
                                                        and x.get("real_forwards_per_s") is not None else None),
                           "prefill_time_s": None, "decode_time_s": None, "idle_s": None,
                           "missing": "prefill_time_s, decode_time_s, idle_s: " + SETTINGS["atom"]}
    return res


ATOM_TTFT_PARTS_RULE = (
    "Where an ATOM request's time to first token goes, from the atom: Prometheus metrics of AIPerf's "
    "server_metrics_export.json (ATOM 55f811b4 logs no per-request event). Per DP rank r: arrivals lambda_r = "
    "atom:request_queue_time_seconds count over the export's phase seconds; queue = its sum / count (engine receipt "
    "to first real forward dispatch, KV-load waits included). The queue's parts by Little's law, mean time in a "
    "state = the state's mean occupancy (the gauge's scrape average) / lambda: atom:scheduler_requests{state="
    "waiting_kv} (parked for an external KV load: the offload Store), {state=waiting} (admitted to the scheduler, "
    "waiting for a prefill slot), {state=running} (prefill chunks and decode); the engine-wide gauges "
    "atom:requests_waiting (= waiting + waiting_kv) and atom:requests_parked_kv_load give the same over all ranks, and "
    "little_check sets the Little queue (requests_waiting / lambda) beside the histogram's mean queue. TTFT = "
    "atom:time_to_first_token_seconds{streaming=true} sum / count (API arrival to first SSE payload); first forward "
    "to first token = TTFT mean - queue mean (prefill chunks, the frontend). The offload Store: "
    "atom:lmcache_load_requests / _failures / _loaded_tokens and atom:lmcache_loads_pending (loads in flight), "
    "atom:lmcache_save_requests / _saved_tokens and atom:lmcache_saves_pending against the save cap (DP ranks x "
    "OFFLOAD_MAX_PENDING_SAVES); prompt tokens by source: atom:prefix_cache_full_tokens = GPU-admitted prefix "
    "(atom:prefix_cache_cached_tokens) + Store-served beyond it (atom:prefix_cache_offload_tokens) + computed (the "
    "rest; cross-check: the summed atom:prefill_batch_tokens); share_cache placement: atom:dp_share_cache_{hit,cold,"
    "stale,source_rank} (stale: a placement hint the actual reuse corrected). With the server log, the Store's "
    "failure lines over the whole log (load, warm-up and profile): Mooncake's lease_expired_before_data_transfer_"
    "completed (a read whose object lease, the master's --default_kv_lease_ttl, ran out before its transfer ended), "
    "ATOM's 'Offload KV load failed ... falling back to prefill', 'a load failed (get_failed', the abandoned saves "
    "('Abandoned N offload save(s)', N summed), Mooncake's TRANSFER_FAIL lines, ATOM's quarantined transfer slots (a "
    "transfer that gave up, its slot out of use for good) and its Store taint marker lines (from then on no client "
    "loads from the Store until it restarts), and the Engram mlock refusals.")

ATOM_STORE_LOG_PATTERNS = (
    ("lease_expired_before_data_transfer_completed", "lease_expired_before_data_transfer_completed"),
    ("batchget_failed", "BatchGet failed for key"),
    ("load_failed_fallback_to_prefill", "Offload KV load failed for request"),
    ("load_failed_get_failed", "Mooncake Store offload: a load failed (get_failed"),
    ("abandoned_save_lines", "offload save(s) still deferred after"),
    ("transfer_fail", "TRANSFER_FAIL"),
    ("slots_quarantined_lines", "transfer slot(s) for good"),
    ("store_tainted_lines", "taint marker atomkv/store-tainted"),
    ("engram_mlock_refused", "engram: mlock of"),
    ("engram_page_locked", "engram: page-locked"),
)
ATOM_ABANDONED = re.compile(r"Abandoned (\d+) offload save\(s\)")


def atom_store_log_counts(lines):
    """The Store's failure lines of an ATOM server log (ATOM_TTFT_PARTS_RULE), counted over every line given, and the
    abandoned saves summed from 'Abandoned N offload save(s)'."""
    out = {k: 0 for k, _ in ATOM_STORE_LOG_PATTERNS}
    out["abandoned_saves"] = 0
    for line in lines:
        for k, pat in ATOM_STORE_LOG_PATTERNS:
            if pat in line:
                out[k] += 1
        m = ATOM_ABANDONED.search(line)
        if m:
            out["abandoned_saves"] += int(m.group(1))
    return out


def _atom_total(norm, name):
    ss = _atom_series(norm, name)
    return sum(s["stats"].get("total") or 0 for s in ss) if ss else None


def _atom_gauge(norm, name, **labels):
    """Engine-wide gauge statistics: the scrape average summed over the series matching labels (avg), and the single
    series' p50, p90 and max when one series matches."""
    ss = [s for s in _atom_series(norm, name) if all(str(s["labels"].get(k)) == str(v) for k, v in labels.items())]
    if not ss:
        return None
    out = {"avg": sum(s["stats"].get("avg") or 0.0 for s in ss)}
    if len(ss) == 1:
        out.update({k: ss[0]["stats"].get(k) for k in ("p50", "p90", "max")})
    return out


def atom_ttft_parts(norm, seconds=None, max_pending_saves=8, log_counts=None):
    """ATOM_TTFT_PARTS_RULE over read_aiperf_server_metrics(...): per DP rank and "all" the arrivals, the mean queue
    and its Little's-law parts, the prefill computed a second; engine-wide TTFT, the Store's loads and saves, prompt
    tokens by source and share_cache placement; log_counts (atom_store_log_counts) is carried as given."""
    if seconds is None and norm.get("phase_ns"):
        seconds = (norm["phase_ns"]["end_ns"] - norm["phase_ns"]["start_ns"]) / 1e9
    if not seconds:
        raise ValueError("atom_ttft_parts: no phase seconds (give seconds)")
    states = collections.defaultdict(dict)
    for s in _atom_series(norm, "atom:scheduler_requests"):
        states[str(s["labels"].get("dp_rank", "all"))][s["labels"].get("state", "")] = s["stats"].get("avg")
    gauges = {}
    for name, key in (("atom:dp_inflight_requests", "inflight"), ("atom:dp_queued_prefill_tokens", "queued_prefill_tokens")):
        for s in _atom_series(norm, name):
            r = str(s["labels"].get("rank", s["labels"].get("dp_rank", "all")))
            gauges.setdefault(r, {})[key] = s["stats"].get("avg")
    routed = {str(s["labels"].get("rank", s["labels"].get("dp_rank", "all"))): s["stats"].get("total")
              for s in _atom_series(norm, "atom:dp_requests_routed")}
    queue = {r: _sum_hists(ss) for r, ss in _atom_by_rank(norm, "atom:request_queue_time_seconds").items()}
    prompt = {r: _sum_hists(ss) for r, ss in _atom_by_rank(norm, "atom:prefill_batch_tokens").items()}
    ranks = sorted((r for r in queue if r != "all"), key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else k))
    per = {}
    for r in ranks:
        q = queue[r]["stats"]
        n = q["count"]
        lam = n / seconds
        st = states.get(r, {})
        o = {"arrivals": n, "arrivals_per_s": lam, "routed": routed.get(r),
             "queue_s_mean": q["sum"] / n if n else None,
             "inflight_avg": (gauges.get(r) or {}).get("inflight"),
             "queued_prefill_tokens_avg": (gauges.get(r) or {}).get("queued_prefill_tokens"),
             "waiting_kv_avg": st.get("waiting_kv"), "waiting_avg": st.get("waiting"), "running_avg": st.get("running")}
        for k in ("waiting_kv", "waiting", "running"):
            o[f"{k}_s_little"] = st[k] / lam if lam and st.get(k) is not None else None
        o["inflight_s_little"] = o["inflight_avg"] / lam if lam and o["inflight_avg"] is not None else None
        p = (prompt.get(r) or {}).get("stats") or {}
        o["prompt_forwards_per_s"] = (p.get("count") or 0) / seconds
        o["computed_prompt_tokens_per_s"] = (p.get("sum") or 0.0) / seconds
        o["computed_prompt_tokens_per_request"] = (p.get("sum") or 0.0) / n if n else None
        per[r] = o
    allq = _sum_hists([x for r in ranks for x in _atom_by_rank(norm, "atom:request_queue_time_seconds")[r]])
    n_all = allq["stats"]["count"]
    lam_all = n_all / seconds
    tot = {"arrivals": n_all, "arrivals_per_s": lam_all,
           "queue_s_mean": allq["stats"]["sum"] / n_all if n_all else None,
           "queue_s_p50_estimate": prom_quantile(dict(allq["buckets"]), .5) if n_all and allq["buckets"] else None,
           "queue_s_p90_estimate": prom_quantile(dict(allq["buckets"]), .9) if n_all and allq["buckets"] else None}
    for k in ("waiting_kv", "waiting", "running"):
        xs = [per[r][f"{k}_avg"] for r in ranks if per[r][f"{k}_avg"] is not None]
        tot[f"{k}_avg"] = sum(xs) if xs else None
        tot[f"{k}_s_little"] = tot[f"{k}_avg"] / lam_all if xs and lam_all else None
    xs = [per[r]["inflight_avg"] for r in ranks if per[r]["inflight_avg"] is not None]
    tot["inflight_avg"] = sum(xs) if xs else None
    tot["computed_prompt_tokens_per_s"] = sum(per[r]["computed_prompt_tokens_per_s"] for r in ranks)
    tot["prompt_forwards_per_s"] = sum(per[r]["prompt_forwards_per_s"] for r in ranks)
    tot["computed_prompt_tokens_per_request"] = (tot["computed_prompt_tokens_per_s"] * seconds / n_all) if n_all else None
    if ranks:
        tot["computed_prompt_tokens_per_s_per_rank"] = tot["computed_prompt_tokens_per_s"] / len(ranks)
        tot["prompt_forwards_per_s_per_rank"] = tot["prompt_forwards_per_s"] / len(ranks)
    per["all"] = tot
    eng = {}
    for name, key in (("atom:requests_waiting", "requests_waiting"), ("atom:requests_parked_kv_load", "requests_parked_kv_load"),
                      ("atom:requests_running", "requests_running"), ("atom:lmcache_loads_pending", "loads_pending"),
                      ("atom:lmcache_saves_pending", "saves_pending"), ("atom:kv_cache_usage_ratio", "kv_cache_usage_ratio")):
        g = _atom_gauge(norm, name)
        if g is not None:
            eng[key] = g
            if key.startswith("requests_") and lam_all:
                eng[key + "_s_little"] = g["avg"] / lam_all
    ttft = None
    tt = [s for s in _atom_series(norm, "atom:time_to_first_token_seconds") if str(s["labels"].get("streaming", "true")) == "true"]
    if tt:
        h = _sum_hists(tt)
        n = h["stats"]["count"]
        if n:
            b = dict(h["buckets"])
            ttft = {"count": n, "mean_s": h["stats"]["sum"] / n,
                    "p50_s_estimate": prom_quantile(b, .5) if b else None, "p90_s_estimate": prom_quantile(b, .9) if b else None}
    little = None
    if eng.get("requests_waiting") and tot["queue_s_mean"]:
        little = {"queue_s_little": eng["requests_waiting_s_little"], "queue_s_histogram": tot["queue_s_mean"],
                  "ratio": eng["requests_waiting_s_little"] / tot["queue_s_mean"]}
    parts = {"ttft_s_mean": ttft and ttft["mean_s"], "queue_s_mean": tot["queue_s_mean"],
             "waiting_kv_s": tot.get("waiting_kv_s_little"), "waiting_s": tot.get("waiting_s_little"),
             "first_forward_to_first_token_s": (ttft["mean_s"] - tot["queue_s_mean"]) if ttft and tot["queue_s_mean"] is not None else None}
    loads = _atom_total(norm, "atom:lmcache_load_requests")
    saves = _atom_total(norm, "atom:lmcache_save_requests")
    store = {"loads": loads, "loads_per_s": loads / seconds if loads is not None else None,
             "load_failures": _atom_total(norm, "atom:lmcache_load_failures"),
             "loaded_tokens": _atom_total(norm, "atom:lmcache_loaded_tokens"),
             "saves": saves, "saves_per_s": saves / seconds if saves is not None else None,
             "saved_tokens": _atom_total(norm, "atom:lmcache_saved_tokens"),
             "loads_pending": eng.get("loads_pending"), "saves_pending": eng.get("saves_pending"),
             "save_cap": len(ranks) * max_pending_saves if ranks else None, "max_pending_saves": max_pending_saves}
    for k in ("loaded_tokens", "saved_tokens"):
        store[k + "_per_s"] = store[k] / seconds if store[k] is not None else None
    if loads:
        store["tokens_per_load"] = (store["loaded_tokens"] or 0) / loads
        store["load_failure_share"] = (store["load_failures"] or 0) / loads
    if store["save_cap"] and eng.get("saves_pending"):
        store["saves_pending_avg_over_cap"] = eng["saves_pending"]["avg"] / store["save_cap"]
    full = _atom_total(norm, "atom:prefix_cache_full_tokens")
    cached = _atom_total(norm, "atom:prefix_cache_cached_tokens")
    offl = _atom_total(norm, "atom:prefix_cache_offload_tokens")
    reqs = _atom_total(norm, "atom:prefix_cache_requests")
    src = None
    if full:
        comp = full - (cached or 0) - (offl or 0)
        src = {"prompt_tokens": full, "gpu_prefix_tokens": cached, "store_tokens": offl, "computed_tokens": comp,
               "gpu_share": (cached or 0) / full, "store_share": (offl or 0) / full, "computed_share": comp / full,
               "requests": reqs, "prompt_tokens_per_request": full / reqs if reqs else None,
               "computed_tokens_per_request": comp / reqs if reqs else None,
               "prefill_batch_tokens_sum": tot["computed_prompt_tokens_per_s"] * seconds}
    place = {k: _atom_total(norm, f"atom:dp_share_cache_{k}") for k in ("hit", "cold", "stale", "source_rank")}
    if place.get("hit") is not None:
        n = (place["hit"] or 0) + (place["cold"] or 0) + (place["source_rank"] or 0)
        place["placed"] = n
        place["stale_share"] = (place["stale"] or 0) / n if n else None
    return {"engine": "atom", "rule": ATOM_TTFT_PARTS_RULE, "path": norm.get("path"), "endpoint": norm.get("endpoint"),
            "phase_ns": norm.get("phase_ns"), "seconds": seconds, "ttft": ttft, "parts": parts, "little_check": little,
            "ranks": per, "engine_gauges": eng, "store": store, "prompt_sources": src, "share_cache": place,
            "log_counts": log_counts}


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
            "frontend every toolkit vLLM layout serves drops vLLM's own Iteration lines on the deepseek-v41-flash-8a13616 "
            "image, so RECIPE_ITERATION_DETAILS=on alone logs no step there, and prints them without a wall-clock time "
            "on the nightly-124544149 image), read by e2e_decompose.py --vllm-step-log and batch_log.py vllm-steps; "
            "VLLM_LOG_STATS_INTERVAL=1 (RECIPE_LOG_STATS_INTERVAL=1) only shortens the stats lines to 1 s (still "
            "summed over engines, no step time); the record adds one line per step per engine: screen its cost "
            "against the default before relying on it, never on a reported point",
    "atom": "per-step records (the toolkit recipe's opt-ins, atom-dspark5-common.sh): RECIPE_THROUGHPUT_LOG_STEPS=1 "
            "(--throughput-log-interval-steps 1: one engine-status line a forward and DP engine, its kind from the "
            "prompt throughput) with RECIPE_LOG_MORE=on (ATOM_LOG_MORE=1: millisecond stamps, so a forward's loop time "
            "is the gap to the previous line), read by batch_log.py atom-steps; RECIPE_DEVICE_TIMER=on "
            "(ATOM_ENABLE_METRICS_DEVICE_TIMER=1: atom:gpu_forward_seconds, every real forward's device time per DP "
            "rank, pooled over kinds), read by batch_log.py step-makeup --engine atom; each adds host work a forward "
            "(a log record; two timing events and a non-blocking query) and no synchronization: screen its cost "
            "against the default once before relying on it on a reported point",
}
# How ATOM's records give each part (ATOM 55f811b4 at the InferenceX recipe's settings: engine-status line every 10 s
# per DP engine, the atom: Prometheus metrics the AgentX client scrapes), by part name of PARTS.
ATOM_PARTS = {
    "prefill (extend) rounds per rank": "exact: atom:prefill_batch_tokens count (forwards carrying prompt tokens; "
    "prompt-only and mixed apart only with atom:gpu_forward_seconds, RECIPE_DEVICE_TIMER=on)",
    "prefill tokens / prefix-cached tokens per rank": "exact per rank: atom:prefill_batch_tokens sum (uncached "
    "scheduled); prefix-cached: atom:prefix_cache_cached_tokens / full_tokens, summed over ranks",
    "prefill round size distribution": "approximate: atom:prefill_batch_tokens histogram (buckets)",
    "prefill time per rank": "missing at the published settings; loop time of prompt-carrying forwards with "
    "RECIPE_THROUGHPUT_LOG_STEPS=1 and RECIPE_LOG_MORE=on (batch_log.py atom-steps)",
    "decode rounds per rank": "exact: atom:decode_batch_size count (forwards with decode rows); decode-only = "
    "atom:gpu_forward_seconds count - prompt forwards with the device timer, else bounds",
    "decode time / decode round time by batch": "missing: loop time of decode-only forwards with "
    "RECIPE_THROUGHPUT_LOG_STEPS=1 and RECIPE_LOG_MORE=on; not by batch (rows are not on the line)",
    "idle per rank": "approximate: span - forwards x mean loop time from the step lines; dummy forwards = step "
    "count - real forwards (device timer)",
    "busy (forward) time per rank": "exact with RECIPE_DEVICE_TIMER=on: atom:gpu_forward_seconds sum (target "
    "forward device time, every kind pooled)",
    "queueing": "exact: atom:request_queue_time_seconds per rank (sum/count); Waiting on the status lines",
    "running batch / slots": "exact mean: atom:decode_batch_size sum / count per rank; Running on the status lines",
    "KV use": "approximate: GPU KV cache usage on the status lines; atom:kv_cache_usage_ratio gauge (all ranks)",
    "prefix-cache hit share": "exact over ranks: atom:prefix_cache_cached_tokens / prefix_cache_full_tokens",
    "acceptance length": "exact: 1 + atom:mtp_accepted_tokens / atom:mtp_decode_steps (summed over ranks)",
    "DP-rank split of all above": "exact for the histograms (dp_rank label) and the status lines (Engine RRR); the "
    "counters and gauges of the engine snapshot are summed over ranks",
}


def parts_table():
    return [{"part": p, "tokenspeed": t, "sglang": s, "vllm": v, "atom": ATOM_PARTS.get(p)} for p, t, s, v in PARTS]


def parts_markdown():
    out = ["| part | TokenSpeed | SGLang | vLLM | ATOM |", "|---|---|---|---|---|"]
    out += [f"| {p} | {t} | {s} | {v} | {ATOM_PARTS.get(p, '-')} |" for p, t, s, v in PARTS]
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
    res["pooled"] = vllm_pooled(res["ranks"], parts)
    return res


VLLM_POOLED_RULE = (
    "pooled over the DP engines, from the Prometheus parts of the metrics phase: computed prompt tokens and decode "
    "tokens summed; the step counter (vllm:iteration_tokens_total's count) of engine 0 and of the busiest and least busy "
    "engine, and engine 0's steps a second over the metrics phase (phase_ns: AIPerf's profiling phase, not the "
    "client's request span); the server's own decode time per output token, sum over engines of "
    "vllm:request_time_per_output_token_seconds' sum / the sum of its counts (a request-weighted mean, the server-side "
    "twin of the client's ITL mean), and the inter-token latency a chunk likewise (vllm:inter_token_latency_seconds)")


def vllm_pooled(ranks, parts):
    """VLLM_POOLED_RULE over vllm_decompose's ranks and metric_parts' parts (None without ranks)."""
    if not ranks:
        return None
    ks = sorted(ranks, key=lambda k: (len(k), k))
    tot = lambda f: sum(ranks[k][f] or 0 for k in ks) if all(ranks[k].get(f) is not None for k in ks) else None  # noqa: E731
    steps = {k: ranks[k]["step_records"] for k in ks if ranks[k].get("step_records") is not None}
    ph = (parts or {}).get("phase_ns") or {}
    secs = (ph["end_ns"] - ph["start_ns"]) / 1e9 if ph.get("start_ns") is not None and ph.get("end_ns") is not None else None

    def pooled_mean_ms(name):
        xs = [((parts["ranks"].get(k) or {}).get(name) or {}) for k in ks]
        n, s = sum(x.get("count") or 0 for x in xs), sum(x.get("sum") or 0.0 for x in xs)
        return s / n * 1e3 if n else None
    first = ks[0]
    return {"rule": VLLM_POOLED_RULE, "engines": len(ks), "phase_s": secs,
            "prefill_tokens": tot("prefill_tokens"), "decode_tokens": tot("decode_tokens"),
            "steps_engine0": steps.get(first), "steps_max": max(steps.values()) if steps else None,
            "steps_min": min(steps.values()) if steps else None,
            "steps_per_s_engine0": steps[first] / secs if secs and steps.get(first) else None,
            "tpot_ms": pooled_mean_ms("time_per_output_token_s") if parts else None,
            "itl_chunk_ms": pooled_mean_ms("inter_token_latency_s") if parts else None}
