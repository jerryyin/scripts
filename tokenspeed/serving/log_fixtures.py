"""Synthetic TokenSpeed server-log lines and EvalScope databases for this directory's tests."""

import datetime as dt
import json
import sqlite3
from pathlib import Path


def ts(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def batch(t, kind, rank, **f):
    fields = {"Prefill": ["new-seq", "new-token", "cached-token", "running-req", "queue-req"],
              "Mix": ["new-seq", "new-token", "cached-token", "running-req", "queue-req"],
              "Decode": ["running-req", "gen", "queue-req"]}[kind]
    parts = [f"#dp-rank: {rank}"]
    for name in fields:
        if name == "gen":
            parts.append(f"gen throughput (token/s): {f.get('gen', 100.0)}")
        else:
            parts.append(f"#{name}: {f.get(name.replace('-', '_'), 0)}")
    if "acc" in f:
        parts.append(f"avg_accept_len: {f['acc']}")
    if "seq" in f:
        parts.append(f"avg_seq_len: {f['seq']}")
    return f"[ts] {ts(t)}  INFO ts_control::batch_log: {kind} batch. " + ", ".join(parts) + "\n"


def finish(t, rid, prompt, cache, out=500, commit=None, acc=None):
    return (f"[ts] {ts(t)}  INFO ts_control::output: Req: {rid} Finish! RequestStats(status='finished', "
            f"reason='length', prompt_tokens={prompt}, cache_tokens={cache}, output_tokens={out}, prefill_ms=10.0, "
            f"acc_len={acc}, commit_ts={commit if commit is not None else t}, finish_ts={t})\n")


def finish_acc(t, rid, acc):
    """The Finish line of builds that log only the request's mean accepted tokens per verify step (1be88db0)."""
    return f"[ts] {ts(t)}  INFO ts_control::output: Req: {rid} Finish! Accept_num_tokens_avg: {acc}\n"


# (prefill chunks, decode rounds, client gap after the turn's Finish s, context at the turn's start) per turn:
# long turns log Decode lines, short turns (< interval rounds) none, so their Prefill line is followed by the
# Finish and the next turn's Prefill; multi-chunk turns give the chunk time; a turn's last chunk holds its
# remaining new tokens (1000 + 97 x turn index here, a different size per turn as in a real log)
AGENTIC_C1_TURNS = ((2, 410, 3.0, 300000), (1, 20, 8.0, 310000), (1, 130, 10.0, 320000), (3, 35, 2.5, 330000),
                    (1, 810, 6.0, 600000), (2, 10, 4.0, 610000), (1, 250, 0.0, 620000))


def agentic_c1(T, turns=AGENTIC_C1_TURNS, interval=40, step=0.01066, chunk=0.125, acc=3.5, chunk_tokens=8192):
    """One rank serving an open-loop multi-turn client at concurrency 1 (InferenceX AgentX at C=1, as on TP4):
    each turn is its prefill chunks (`chunk` s each), its decode rounds (`step` s each; a Decode line per
    `interval` rounds, logged at the end of the interval) and a Finish line, then the client's gap.
    Returns (log lines, AIPerf profile_export.jsonl records, truth) where truth holds the window (first
    request start, last request end) and the prefill, decode and idle seconds of the window."""
    lines, recs, t = [], [], T
    tp = td = 0.0
    for k, (nch, rounds, gap, seq) in enumerate(turns):
        start = t
        for c in range(nch):
            last = c == nch - 1
            lines.append(batch(t, "Prefill", 0, new_seq=1 if last else 0, new_token=1000 + 97 * k if last else chunk_tokens,
                               cached_token=seq, running_req=1))
            t += chunk; tp += chunk
        for j in range(1, rounds // interval + 1):
            lines.append(batch(t + j * interval * step, "Decode", 0, running_req=1, gen=round(acc / step, 1),
                               acc=acc, seq=int(seq + j * interval * acc)))
        t += rounds * step; td += rounds * step
        lines.append(finish_acc(t, f"turn{k}", acc))
        recs.append({"metadata": {"benchmark_phase": "profiling", "request_start_ns": int(round((start - 0.002) * 1e9)),
                                  "request_end_ns": int(round((t + 0.001) * 1e9))}})
        t += gap
    window = (recs[0]["metadata"]["request_start_ns"] / 1e9, recs[-1]["metadata"]["request_end_ns"] / 1e9)
    span = window[1] - window[0]
    return lines, recs, {"window": window, "prefill_s": tp, "decode_s": td, "idle_s": span - tp - td,
                         "decode_step_s": step, "turns": len(turns)}


def write_agentic_c1(d, T=1_800_000_000.0):
    """Write agentic_c1()'s server.log, profile_export.jsonl and truth.json into directory d."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    lines, recs, truth = agentic_c1(T)
    (d / "server.log").write_text("".join(lines))
    (d / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    return truth


def request_finished(t, rid, prompt, cached, out=500):
    """ts-control's `event=ts_request_finished` line (output.rs)."""
    return (f"[ts] {ts(t)}  INFO ts_control::output: event=ts_request_finished rid=\"{rid}\" finish_reason=\"length\" "
            f"prompt_tokens={prompt} completion_tokens={out} cached_tokens={cached}\n")


def request_accepted(t, rid, input_tokens, max_new=500):
    """ts-control's `event=ts_request_accepted` line (output.rs)."""
    return (f"[ts] {ts(t)}  INFO ts_control::output: event=ts_request_accepted rid=\"{rid}\" role=Plain "
            f"input_tokens={input_tokens} max_new_tokens={max_new}\n")


def prefix_share_hour(T, requests=True):
    """A 60 s AIPerf profiling window [T+10, T+70) on 2 attention-DP ranks, for `batch_log.py prefix-share`.
    Returns (log lines, profile_export.jsonl records, aiperf.log text, truth). Inside the window: Prefill lines at
    T+10 (the window start, kept), T+20, T+60 and Mix lines at T+30, T+45 (new / cached 4000/36000 r0, 3000/27000 r1,
    4970/63000 r0 and 1012/9000 r0, 2018/0 r1: 15,000 new, 135,000 cached, share 0.9; the Mix lines hold 2 and 3
    decode rows of 6 verify tokens, so their prompt tokens are 1000 and 2000), two Decode lines carrying
    #new-token / #cached-token that must not be read, and just outside the window a Prefill line at T+9.999 and
    one at T+70.001. The records: the profiling window's first start / last end, a warm-up record and an errored
    profiling record reaching far outside it (they must not set the window), a record without benchmark_phase
    (profiling). aiperf.log has three theoretical_prefix_cache_hit lines (the last one, 96.0 %, counts; the middle one carries ANSI codes).
    requests: `event=ts_request_finished` lines, two (T+40, T+65: 150,000 prompt, 135,000 cached) in the window
    and one each at T+5 and T+71."""
    lines = [batch(T + 9.999, "Prefill", 0, new_seq=1, new_token=777, cached_token=7777, running_req=1),
             batch(T + 10.0, "Prefill", 0, new_seq=1, new_token=4000, cached_token=36000, running_req=1),
             batch(T + 20.0, "Prefill", 1, new_seq=2, new_token=3000, cached_token=27000, running_req=2),
             batch(T + 25.0, "Decode", 0, running_req=3).rstrip("\n") + ", #new-token: 99999, #cached-token: 99999\n",
             batch(T + 30.0, "Mix", 0, new_seq=1, new_token=1012, cached_token=9000, running_req=3),
             batch(T + 45.0, "Mix", 1, new_seq=1, new_token=2018, cached_token=0, running_req=4),
             batch(T + 50.0, "Decode", 1, running_req=4).rstrip("\n") + ", #new-token: 99999, #cached-token: 99999\n",
             batch(T + 60.0, "Prefill", 0, new_seq=1, new_token=4970, cached_token=63000, running_req=1),
             batch(T + 70.001, "Prefill", 1, new_seq=1, new_token=888, cached_token=8888, running_req=1)]
    if requests:
        lines += [request_finished(T + 5, "r0", 1000, 900), request_finished(T + 40, "r1", 100000, 90000),
                  request_finished(T + 65, "r2", 50000, 45000), request_finished(T + 71, "r3", 2000, 1000)]
    ns = lambda t: int(round(t * 1e9))  # noqa: E731
    recs = [{"metadata": {"benchmark_phase": "warmup", "request_start_ns": ns(T - 100), "request_end_ns": ns(T + 500)}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": ns(T), "request_end_ns": ns(T + 900)},
             "error": {"code": 500}},
            {"metadata": {"request_start_ns": ns(T + 10), "request_end_ns": ns(T + 40)}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": ns(T + 20), "request_end_ns": ns(T + 70)}}]
    log = ("2027-01-15 08:00:00 INFO [realtime 00:00 warmup]\n"
           "  trace   theoretical_prefix_cache_hit=90.0%\n"
           "\x1b[2m2027-01-15 08:00:40 INFO\x1b[0m   trace   theoretical_prefix_cache_hit=95.0%\n"
           "  rps=1.0 (avg 1.0)  done=3 ok=3 err=0\n"
           "  trace   theoretical_prefix_cache_hit=96.0%\n")
    return lines, recs, log, {"window": (T + 10, T + 70)}


def write_prefix_share_hour(d, T=1_800_000_000.0, layout="run"):
    """prefix_share_hour()'s server.log and AIPerf artifacts in directory d: AIPerf's artifacts at d/aiperf (layout
    "point": profile_export.jsonl and aiperf.log, a kept point's) or d/aiperf_artifacts (layout "run": aiperf.log in
    logs/, a run directory's). Returns (server log path, aiperf dir, truth)."""
    d = Path(d)
    lines, recs, log, truth = prefix_share_hour(T)
    art = d / ("aiperf" if layout == "point" else "aiperf_artifacts")
    (art / ("" if layout == "point" else "logs")).mkdir(parents=True, exist_ok=True)
    (d / "server.log").write_text("".join(lines))
    (art / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (art / ("aiperf.log" if layout == "point" else "logs/aiperf.log")).write_text(log)
    return d / "server.log", art, truth


def hidden_decode_log(T, finish_in_gap=False):
    """One rank (e2e_decompose.py --decode-log-interval): Prefill chunks of 8192 tokens every 0.1 s, one
    Prefill -> Prefill gap of 0.6 s (0.5 s of decode rounds a --decode-log-interval of 40 leaves unlogged), two
    more chunks, then Decode lines every 0.4 s; finish_in_gap puts a Finish line inside the long gap."""
    pf = lambda t: batch(t, "Prefill", 0, new_seq=1, new_token=8192, running_req=2)  # noqa: E731
    lines = [pf(T + 0.1 * i) for i in range(4)] + [pf(T + 0.9), pf(T + 1.0), pf(T + 1.1)]
    if finish_in_gap:
        lines.insert(4, finish_acc(T + 0.6, "early", 3.5))
    lines += [batch(T + 1.2 + 0.4 * i, "Decode", 0, running_req=2, gen=700.0, acc=3.5) for i in range(4)]
    return lines


def lockstep_engine_log(T, rounds=6000, interval=40, ranks=2, seed=11, p_prefill=0.12, gen=700.0, jitter=0.002, lag=0):
    """Attention-DP ranks as the engine logs them (batch_log.py interval-fit, e2e_decompose.py --decode-log-interval):
    every round all ranks dispatch together and the round lasts its slowest rank; each rank counts every round, logs a
    Prefill line per prefill round and a Decode line only on a decode round whose count is a multiple of `interval`.
    Prefill round = 60 ms + 20 ms/request + 25 us/new token + 100 ns/cached token, decode round = 30 ms (10 running),
    each round +-`jitter` s of dispatch jitter (none at 0). lag 1 writes each round's lines when the previous round
    starts (TokenSpeed's overlap scheduler, batch_log.ROUND_LAG: the gap after round i+1's line is round i's time; the
    first round's lines 30 ms before it starts); lag 0 when the round itself starts.
    Returns (lines, truth): truth per rank the seconds of own prefill, peer-wait (its decode rounds lasting a peer's
    prefill) and decode, and the time from its first to its last Decode line, and over the whole log its rounds by
    kind (rounds_prefill, rounds_decode_only)."""
    import random
    rng = random.Random(seed)
    t, lines = T, []
    hist, dec = [], {r: [] for r in range(ranks)}  # (t, dur, {rank: prefilled}) per round; Decode-line times
    kinds = {r: {"rounds_prefill": 0, "rounds_decode_only": 0} for r in range(ranks)}
    prev_t = T - 0.030
    for step in range(1, rounds + 1):
        cost = {}
        line_t = prev_t if lag else t
        for r in range(ranks):
            if rng.random() < p_prefill:
                seq = rng.choice([1, 1, 1, 2, 3]); tok = rng.choice([200, 900, 2500, 4000, 8192])
                cached = rng.choice([0, 0, 40_000, 120_000])
                lines.append(batch(line_t + 0.0005 * r, "Prefill", r, new_seq=seq, new_token=tok, cached_token=cached,
                                   running_req=10))
                cost[r] = 0.060 + 0.020 * seq + 25e-6 * tok + 100e-9 * cached
                kinds[r]["rounds_prefill"] += 1
                continue
            kinds[r]["rounds_decode_only"] += 1
            if step % interval == 0:
                lines.append(batch(line_t + 0.0005 * r, "Decode", r, running_req=10, gen=gen))
                dec[r].append(t)  # the round's start: truth spans the rounds [first, last Decode line's round)
        dur = max([0.030] + list(cost.values())) + (rng.uniform(-jitter, jitter) if jitter else 0.0)
        hist.append((t, dur, cost))
        prev_t = t
        t += dur
    truth = {}
    for r in range(ranks):
        lo, hi = dec[r][0], dec[r][-1]
        d = {"prefill_s": 0.0, "peer_wait_s": 0.0, "decode_s": 0.0, "span_s": hi - lo}
        for t0, dur, cost in hist:
            if lo <= t0 < hi:
                d["prefill_s" if r in cost else "peer_wait_s" if cost else "decode_s"] += dur
        truth[r] = {**d, **kinds[r]}
    return lines, truth


def evalscope_db(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE result(request TEXT, start_time REAL, completed_time REAL, success INTEGER, latency REAL, "
              "first_chunk_latency REAL, prompt_tokens INTEGER, completion_tokens INTEGER, response_messages TEXT)")
    for r in rows:
        c.execute("INSERT INTO result VALUES (?,?,?,?,?,?,?,?,?)", r)
    c.commit()
    c.close()


# prefix_misses_hour: (session, depth, turn_index, start s after T, phase, prompt, cached, rank of its first-chunk line or None)
# 3 sessions in a 310 s profiling window [T+110, T+420) on 2 ranks (S1, S2, S3), three first requests of their own (S4, S5, S6)
MISS_REQUESTS = (
    ("S1", 0, 4, 10, "warmup", 20000, 0, None),          # first (warm-up, not counted)
    ("S1", 0, 5, 110, "profiling", 20500, 19968, 0),     # partial_complete (reprefill 32), rank 0
    ("S1", 0, 6, 210, "profiling", 21000, 256, 1),       # near_zero (hit 1.2 %, reprefill 20244), rank 1: changed
    ("S2", 1, 2, 120, "profiling", 30000, 5120, 1),      # first (shared prefix hit), rank 1
    ("S2", 1, 3, 220, "profiling", 31000, 12800, 0),     # partial_tail_lost (reprefill 17200), rank 0: changed
    ("S2", 1, 4, 320, "profiling", 31500, 30976, 0),     # partial_complete (reprefill 24), rank 0: kept
    ("S3", 0, 9, 400, "profiling", 10000, 0, None),      # first, cold (no cached tokens: no line key)
    ("S4", 0, 1, 150, "profiling", 40000, 5120, 0),      # first, same key as S2's first but 30 s later: no overlap
    ("S5", 0, 1, 250, "profiling", 40000, 7680, 0),      # first; S5 and S6 share a key, their lines are on both ranks
    ("S6", 0, 1, 250.2, "profiling", 40000, 7680, 1))


def prefix_misses_hour(T):
    """A synthetic hour for `batch_log.py prefix-misses`: MISS_REQUESTS (each AIPerf start, 1 s time_to_first_token, finished 5 s
    later; the server accepts it 10 ms after its start and its first-chunk Prefill line, #cached-token = cached - 128, is
    0.5 s after) plus an errored profiling record (not counted) and a record without server lines (unjoined). Pool: two
    `Cache profile` lines (1000 pages of 256 tokens), Decode lines with #pages (rank 0 full at T+300) and a
    server_metrics_export.json (1 s slices over T..T+420: warm-up T..T+110 at 30 %, rank 0 resident 50 % then 100 % from
    T+205, rank 1 100 % from T+300; cache_releases counters: rank 0 releases 7 group-1 parents at T+210..216, rank 1 9 at T+305..313). Returns (log lines, AIPerf records, metrics dict, truth)."""
    ns = lambda t: int(round(t * 1e9))  # noqa: E731
    lines, recs = [], []
    lines.append("[ts] [2027-01-15 07:59:00 ATTN TP RANK 0] Cache profile: parent_bytes=3225600, P=256, parents=1000, "
                 "token_capacity=256000, layers=40\n" * 2)
    for i, (sid, depth, turn, s, phase, prompt, cached, rank) in enumerate(MISS_REQUESTS):
        xid = f"{i:08d}-0000-4000-8000-000000000000"
        rid = f"{xid}-{i:08d}-1111-4111-8111-111111111111"
        start = T + s
        lines.append(request_accepted(start + 0.01, rid, prompt))
        if rank is not None:
            lines.append(batch(start + 0.5, "Prefill", rank, new_seq=1, new_token=8192, cached_token=cached - 128, running_req=1))
        lines.append(request_finished(start + 5, rid, prompt, cached))
        recs.append({"metadata": {"x_request_id": xid, "x_correlation_id": sid, "conversation_id": sid + "-conv",
                                  "turn_index": turn, "agent_depth": depth, "benchmark_phase": phase,
                                  "request_start_ns": ns(start), "request_end_ns": ns(start + 5 if i != 6 else T + 420)},
                     "metrics": {"input_sequence_length": {"value": prompt}, "usage_prompt_cache_read_tokens": {"value": cached},
                                 "time_to_first_token": {"value": 1000.0}}})
    recs.append({"metadata": {"x_request_id": "e" * 36, "x_correlation_id": "S7", "benchmark_phase": "profiling",
                              "request_start_ns": ns(T + 300), "request_end_ns": ns(T + 305), "turn_index": 3, "agent_depth": 0},
                 "metrics": {}, "error": {"code": 500}})
    recs.append({"metadata": {"x_request_id": "f" * 36, "x_correlation_id": "S8", "benchmark_phase": "profiling",
                              "request_start_ns": ns(T + 310), "request_end_ns": ns(T + 315), "turn_index": 3, "agent_depth": 0},
                 "metrics": {"input_sequence_length": {"value": 1000}}})
    dec = lambda t, rank, a, c: batch(t, "Decode", rank, running_req=3).rstrip("\n").replace(  # noqa: E731
        ", gen throughput", f", #pages(active/cached/total): {a}/{c}/1000, page ratio: 0.00, gen throughput") + "\n"
    lines += [dec(T + 150, 0, 100, 200), dec(T + 300, 0, 500, 495), dec(T + 300, 1, 100, 100)]
    series = lambda rank, f: [{"start_ns": ns(T + k), "end_ns": ns(T + k + 1), "avg": f(k), "min": f(k), "max": f(k)}  # noqa: E731
                              for k in range(0, 420)]
    r0 = lambda k: 0.3 if k < 110 else 0.5 if k < 205 else 1.0  # noqa: E731
    r1 = lambda k: 0.3 if k < 110 else 0.6 if k < 300 else 1.0  # noqa: E731

    def gauge(name, fn0, fn1, lo, hi):
        return {name: {"series": [{"labels": {"dp_rank": str(r)}, "timeslices": [x for x in series(r, fn) if lo <= x["start_ns"] / 1e9 - T < hi]}
                                  for r, fn in ((0, fn0), (1, fn1))]}}

    metrics = {"summary": {"phase_time_ranges": {"warmup": {"start_ns": ns(T), "end_ns": ns(T + 110)},
                                                 "profiling": {"start_ns": ns(T + 110), "end_ns": ns(T + 420)}}},
               "metrics": {**gauge("tokenspeed:kv_cache_resident_usage_perc", r0, r1, 110, 420),
                           **gauge("tokenspeed:num_used_tokens", lambda k: 1000, lambda k: 2000, 110, 420),
                           "tokenspeed:cache_releases": {"series": [
                               {"labels": {"dp_rank": "0", "group": "1", "tier": "device", "unit": "parents"}, "stats": {"total": 7.0},
                                "timeslices": [{"start_ns": ns(T + k), "end_ns": ns(T + k + 1), "total": 1.0} for k in range(210, 217)]},
                               {"labels": {"dp_rank": "1", "group": "1", "tier": "device", "unit": "parents"}, "stats": {"total": 9.0},
                                "timeslices": [{"start_ns": ns(T + k), "end_ns": ns(T + k + 1), "total": 1.0} for k in range(305, 314)]}]}},
               "warmup_metrics": gauge("tokenspeed:kv_cache_resident_usage_perc", r0, r1, 0, 110)}
    return lines, recs, metrics, {"window": (T + 110, T + 420)}


def write_prefix_misses_hour(d, T=1_800_000_000.0):
    """prefix_misses_hour()'s server.log and AIPerf artifacts (profile_export.jsonl, server_metrics_export.json) in d/aiperf_artifacts.
    Returns (server log path, aiperf dir, truth)."""
    d = Path(d)
    lines, recs, metrics, truth = prefix_misses_hour(T)
    art = d / "aiperf_artifacts"
    art.mkdir(parents=True, exist_ok=True)
    (d / "server.log").write_text("".join(lines))
    (art / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (art / "server_metrics_export.json").write_text(json.dumps(metrics))
    return d / "server.log", art, truth


def gateway_snapshot(stamp, r0, r1, active0, active1, reason0, overloaded, worker="ipc:///tmp/x/ts-serve-1"):
    """One smg gateway /metrics snapshot, as `metrics-STAMP.txt` (STAMP = YYYYmmddTHHMMSSZ): requests_total and requests_active of
    the two attention-DP rank workers (`worker="...@0"`, `@1`), rank 0 excluded for REASON0, `smg_workers_overloaded`, the
    passthrough selection total and a series the gateway analysis ignores. Returns (file name, text)."""
    text = "\n".join([
        "# HELP smg_worker_requests_total x",
        f'smg_worker_requests_total{{worker="{worker}@0",model="m"}} {r0}',
        f'smg_worker_requests_total{{worker="{worker}@1",model="m"}} {r1}',
        f'smg_worker_requests_active{{worker="{worker}@0"}} {active0}',
        f'smg_worker_requests_active{{worker="{worker}@1"}} {active1}',
        f'smg_worker_state{{worker="{worker}@0",state="excluded",reason="{reason0}"}} 1',
        f'smg_worker_state{{worker="{worker}@1",state="available",reason="none"}} 1',
        f'smg_workers_overloaded{{model="m"}} {overloaded}',
        f'smg_worker_selection_total{{worker_type="regular",policy="passthrough"}} {r0 + r1}',
        'smg_tokio_worker_parks_total{worker="0"} 5',
        ""])
    return f"metrics-{stamp}.txt", text


def write_gateway_snapshots(d):
    """Three snapshots 30 min apart in d (2025-12-31T23:30:00Z, 2026-01-01T00:30:00Z, 01:30:00Z): rank 0 / 1 requests_total 0 / 0,
    100 / 40 and 300 / 80. Returns d."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    for args in (("20251231T233000Z", 0, 0, 0, 0, "pending", 0), ("20260101T003000Z", 100, 40, 90, 10, "overloaded", 1),
                 ("20260101T013000Z", 300, 80, 200, 20, "overloaded", 1)):
        name, text = gateway_snapshot(*args)
        (d / name).write_text(text)
    return d


# ttft_parts_hour: (session, turn, accepted offset s, cached tokens, rank, first-chunk offset, first-token offset): S1's cold
# first turn and S2 start in the prefill round at +10, S3 in the round at +12, S1's second turn is passed over at +12 (its rank
# extends S3) and starts at +14 beside S4; S2's prompt takes the rounds at +10 and +12.
TTFT_REQUESTS = (("S1", 0, 9.5, 0, 0, 10.0, 11.0), ("S2", 0, 9.8, 512, 1, 10.0, 13.0), ("S3", 0, 11.9, 256, 0, 12.0, 13.0),
                 ("S1", 1, 11.5, 1024, 0, 14.0, 15.0), ("S4", 0, 13.9, 768, 1, 14.0, 15.0))


def ttft_parts_hour(T):
    """A synthetic run for `batch_log.py ttft-parts` on 2 attention-DP ranks: TTFT_REQUESTS (AIPerf start 10 ms before the server
    accepts it, TTFT = first token + 2 ms - start), prefill rounds at T+10, T+12 and T+14 whose #cached-token per rank is the
    sum of (cached - 128) of the requests whose first chunk it holds, Decode lines between them (rank 0's #queue-req 3 at T+11)
    and one OTLP span per request as serving/otlp_sink.py writes it. Returns (log lines, AIPerf records, span lines)."""
    ns = lambda t: int(round(t * 1e9))  # noqa: E731
    lines = [batch(T + 10, "Prefill", 0, new_seq=1, new_token=4000), batch(T + 10, "Prefill", 1, new_seq=1, new_token=8192, cached_token=384),
             batch(T + 11, "Decode", 0, running_req=1, queue_req=3), batch(T + 11, "Decode", 1, running_req=1),
             batch(T + 12, "Mix", 0, new_seq=1, new_token=2000, cached_token=128, running_req=2, queue_req=2),
             batch(T + 12, "Mix", 1, new_seq=1, new_token=3000, running_req=1),
             batch(T + 13, "Decode", 0, running_req=2, queue_req=1), batch(T + 13, "Decode", 1, running_req=1),
             batch(T + 14, "Mix", 0, new_seq=1, new_token=1000, cached_token=896, running_req=2),
             batch(T + 14, "Mix", 1, new_seq=1, new_token=500, cached_token=640, running_req=2),
             batch(T + 16, "Decode", 0, running_req=2), batch(T + 16, "Decode", 1, running_req=2)]
    recs, spans = [], []
    for i, (sid, turn, acc, cached, rank, chunk, first) in enumerate(TTFT_REQUESTS):
        xid = f"{i:08d}-0000-4000-8000-000000000000"
        rid = f"{xid}-{i:08d}-1111-4111-8111-111111111111"
        prompt = cached + 4000
        lines.append(request_accepted(T + acc, rid, prompt))
        lines.append(request_finished(T + first + 5, rid, prompt, cached))
        start = T + acc - 0.01
        recs.append({"metadata": {"x_request_id": xid, "x_correlation_id": sid, "conversation_id": sid, "turn_index": turn,
                                  "agent_depth": 0, "benchmark_phase": "profiling", "request_start_ns": ns(start),
                                  "request_end_ns": ns(T + first + 5)},
                     "metrics": {"input_sequence_length": {"value": prompt}, "usage_prompt_cache_read_tokens": {"value": cached},
                                 "time_to_first_token": {"value": (T + first + 0.002 - start) * 1e3}}})
        attrs = [{"key": "gen_ai.response.id", "value": {"stringValue": rid}},
                 {"key": "tokenspeed.prompt_cached_tokens", "value": {"intValue": str(cached)}}]
        events = [{"name": f"tokenspeed.request.{k}", "timeUnixNano": str(ns(T + t))}
                  for k, t in (("scheduled", chunk), ("prefill_done", first), ("first_token", first))]
        spans.append(json.dumps({"received_ns": ns(T + first + 6), "post": i + 1, "span": {
            "attributes": attrs, "events": events, "endTimeUnixNano": str(ns(T + first + 5))}}) + "\n")
    lines.sort(key=lambda x: x[5:32])
    return lines, recs, spans


def write_ttft_parts_hour(d, T=1_800_000_000.0):
    """ttft_parts_hour()'s server.log, aiperf/profile_export.jsonl and otlp-traces.jsonl in d. Returns (log, aiperf dir, spans)."""
    d = Path(d)
    lines, recs, spans = ttft_parts_hour(T)
    (d / "aiperf").mkdir(parents=True, exist_ok=True)
    (d / "server.log").write_text("".join(lines))
    (d / "aiperf" / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "otlp-traces.jsonl").write_text("".join(spans))
    return d / "server.log", d / "aiperf", d / "otlp-traces.jsonl"


# TokenSpeed main's live-rebalancing lines (--enable-eplb), from its format strings at
# 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231: tokenspeed-engine/crates/ts-control/src/eplb/mod.rs (tracing::info! at 369,
# 430, 535, 594; the default fmt layer writes the message, then the fields) and
# python/tokenspeed/runtime/moe/expert_location_updater.py (logger.info at 238 and 302; configure_logger's
# "[%(asctime)s{prefix}] %(message)s" with datefmt "%Y-%m-%d %H:%M:%S": local time, no fraction, prefix " ATTN TP RANK 0").
def eplb_window(t, forward, sampled):
    return f"[ts] {ts(t)}  INFO ts_control::eplb: EPLB recording window closed forward={forward} sampled_forwards={sampled}\n"


def eplb_snapshot(t, routes, layers, lo, mean, model="target"):
    return (f"[ts] {ts(t)}  INFO ts_control::eplb: Expert rebalance {model}: snapshot of {routes} routes over {layers} "
            f"layers; balancedness min {lo:.3f} mean {mean:.3f}\n")


def eplb_commit(t, moved, lo, mean, model="target"):
    return (f"[ts] {ts(t)}  INFO ts_control::eplb: Expert rebalance {model}: committed placement moves {moved} local "
            f"slots; expected balancedness min {lo:.3f} mean {mean:.3f}\n")


def eplb_applied(t, k):
    return f"[ts] {ts(t)}  INFO ts_control::eplb: Expert rebalance {k} applied\n"


def eplb_hold(t, kept, layers, gain, model="target"):
    """--eplb-min-balance-gain's line (TokenSpeed 55dde97d ts-control eplb/mod.rs; G as Rust's f64 Display prints it)."""
    return (f"[ts] {ts(t)}  INFO ts_control::eplb: Expert rebalance {model}: {kept} of {layers} layers keep their live "
            f"rows (the replan lowers their expected busiest/mean by {gain} or less)\n")


def py_local(t):
    """python logging's asctime under datefmt "%Y-%m-%d %H:%M:%S": this process's local time, whole seconds."""
    return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")


def eplb_layer(t, layer, slots_in, slots_out, same, free, plan="0a1b2c3d"):
    return (f"[{py_local(t)} ATTN TP RANK 0] Expert rebalance layer {layer}: {slots_in} slots in, {slots_out} slots "
            f"out, {same} same-GPU, {free} free-riders (plan {plan})\n")


def eplb_staging(t, mib, ranks):
    return (f"[{py_local(t)} ATTN TP RANK 0] Expert rebalance: staging buffer of {mib:.1f} MiB reserved; P2P channels "
            f"warmed over {ranks} EP ranks\n")


# The cost lines of r2-eplb-dev2's updater (expert_location_updater.py note_snapshot and log_chunk), each with its own
# UTC stamp to the microsecond; fixtures/eplb-cost/tokenspeed-updater-lines.log holds three the updater wrote itself.
def utc_iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="microseconds")


def eplb_cost_snapshot(t, k, rank, routes, split=None, reduce=None, model="target"):
    """split: {kind: routes}; reduce: (ranks, ms) when summed over the EP gloo group, else the group's own load."""
    parts = f" ({', '.join(f'{kind} {n}' for kind, n in split.items())})" if split else ""
    load = (f"summed over {reduce[0]} EP ranks in {reduce[1]:.3f} ms" if reduce
            else "the group's (every rank counts every token)")
    return (f"[{py_local(t)} ATTN TP RANK 0] Expert rebalance {k} {model} snapshot: EP rank {rank} counted {routes} "
            f"routes{parts}; load {load}; at {utc_iso(t)}\n")


def eplb_cost_chunk(t, k, chunk, layers, rank, recv, sent, same, free, slot_bytes, host_ms, device_ms=None,
                    model="target"):
    device = "-" if device_ms is None else f"{device_ms:.3f}"
    return (f"[{py_local(t)} ATTN TP RANK 0] Expert rebalance {k} {model} chunk {chunk} layers "
            f"{','.join(map(str, layers))}: EP rank {rank} received {recv} slots, sent {sent}, same-GPU {same}, "
            f"free-riders {free}; wrote {(recv + same + free) * slot_bytes} bytes, sent {sent * slot_bytes} bytes "
            f"({slot_bytes} a slot); apply {host_ms:.3f} ms host, {device} ms device; started {utc_iso(t)}\n")


def eplb_cost_balance(t, k, chunk, layers, series, model="target"):
    """series: {"observed total": [per layer], "expected total": [...], ...} in the updater's order."""
    body = "; ".join(f"{name} {','.join(f'{v:.4f}' for v in values)}" for name, values in series.items())
    return (f"[{py_local(t)} ATTN TP RANK 0] Expert rebalance {k} {model} chunk {chunk} balance, busiest/mean per "
            f"layer {','.join(map(str, layers))}: {body}\n")


def rebalance_log(t0, ranks=2, rounds=400, base_ms=50.0, running=100, rebalances=((100, 101, 120, 1000),),
                  stalls=None, layer_lines=None, moved=None, cost_lines=False):
    """A TokenSpeed DP log of `rounds` decode rounds a `base_ms` apart on `ranks` ranks (every round logged), with live
    rebalances: per (window_round, snapshot_round, commit_round, forward) the window-closed, snapshot and commit copies
    (one a rank, 1 ms into the round), one ApplyChunk round after the commit per chunk of layer_lines (the
    'applied' copies in the last), and stalls {round: extra ms} added to those rounds' times. layer_lines: per chunk,
    per rank, the (layer, in, out, same, free) lines; moved: the commit copies' moved slots per rank. cost_lines: also
    the updater's cost lines (eplb_cost_*): a snapshot line a rank (rank r counted 1000 (r + 1) routes, 600 (r + 1)
    decode and 400 (r + 1) prefill, summed over the ranks in 2 ms), per chunk a line a rank with its layer lines'
    slots summed, 1,000,000-byte slots, host ms = the chunk round's stall + 1 and device ms = the stall, and rank 0's
    balance line (observed 1.5 + layer / 10, expected 1.01 per layer, total and decode). Lines in the order of the
    times they were written (a Python line's own stamp is whole seconds)."""
    stalls = dict(stalls or {})
    layer_lines = layer_lines or [[[(0, 2, 1, 1, 0), (1, 1, 2, 0, 0)], [(0, 1, 2, 0, 1)]],
                                  [[(2, 1, 1, 0, 0)], [(3, 2, 2, 1, 0), (2, 1, 1, 0, 0)]]]
    moved = moved or ([5, 3] + [0] * ranks)[:ranks]
    starts, t = [], t0
    for j in range(rounds):
        starts.append(t)
        t += (base_ms + stalls.get(j, 0.0)) / 1e3
    out = [(t0 - 60, eplb_staging(t0 - 60, 1036.0, ranks)) for _ in range(ranks)]
    for s in starts:
        out += [(s + 0.0001 * r, batch(s + 0.0001 * r, "Decode", r, running_req=running)) for r in range(ranks)]
    for k, (wr, sr, cr, forward) in enumerate(rebalances, 1):
        out += [(starts[wr] + 0.001, eplb_window(starts[wr] + 0.001, forward, forward)) for _ in range(ranks)]
        out += [(starts[sr] + 0.001, eplb_snapshot(starts[sr] + 0.001, 123456, 4, 0.64, 0.81)) for _ in range(ranks)]
        if cost_lines:
            out += [(starts[sr] + 0.0005, eplb_cost_snapshot(starts[sr] + 0.0005, k, r, 1000 * (r + 1),
                                                             {"decode": 600 * (r + 1), "prefill": 400 * (r + 1)},
                                                             (ranks, 2.0))) for r in range(ranks)]
        out += [(starts[cr] + 0.001, eplb_commit(starts[cr] + 0.001, moved[r], 0.95, 0.99)) for r in range(ranks)]
        for c, per_rank in enumerate(layer_lines):
            for lines in per_rank:
                out += [(starts[cr + 1 + c] + 0.001, eplb_layer(starts[cr + 1 + c] + 0.001, *x)) for x in lines]
            if cost_lines:
                t = starts[cr + 1 + c] + 0.0015
                layers = sorted({x[0] for lines in per_rank for x in lines})
                stall = stalls.get(cr + 1 + c, 0.0)
                for r, lines in enumerate(per_rank):
                    recv, sent, same, free = (sum(x[i] for x in lines) for i in range(1, 5))
                    out.append((t, eplb_cost_chunk(t, k, c + 1, layers, r, recv, sent, same, free, 1000000,
                                                   stall + 1.0, stall)))
                out.append((t, eplb_cost_balance(t, k, c + 1, layers, {
                    "observed total": [1.5 + layer / 10 for layer in layers],
                    "expected total": [1.01] * len(layers),
                    "observed decode": [1.5 + layer / 10 for layer in layers],
                    "expected decode": [1.01] * len(layers)})))
        last = starts[cr + len(layer_lines)] + 0.002
        out += [(last, eplb_applied(last, k)) for _ in range(ranks)]
    out.sort(key=lambda x: x[0])
    return [line for _, line in out]
