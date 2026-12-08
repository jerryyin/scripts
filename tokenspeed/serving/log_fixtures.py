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


def lockstep_engine_log(T, rounds=6000, interval=40, ranks=2, seed=11, p_prefill=0.12, gen=700.0, jitter=0.002):
    """Attention-DP ranks as the engine logs them (batch_log.py interval-fit, e2e_decompose.py --decode-log-interval):
    every round all ranks dispatch together and the round lasts its slowest rank; each rank counts every round, logs a
    Prefill line per prefill round and a Decode line only on a decode round whose count is a multiple of `interval`.
    Prefill round = 60 ms + 20 ms/request + 25 us/new token + 100 ns/cached token, decode round = 30 ms (10 running),
    each round +-`jitter` s of dispatch jitter (none at 0).
    Returns (lines, truth): truth per rank the seconds of own prefill, peer-wait (its decode rounds lasting a peer's
    prefill) and decode, and the time from its first to its last Decode line, and over the whole log its rounds by
    kind (rounds_prefill, rounds_decode_only)."""
    import random
    rng = random.Random(seed)
    t, lines = T, []
    hist, dec = [], {r: [] for r in range(ranks)}  # (t, dur, {rank: prefilled}) per round; Decode-line times
    kinds = {r: {"rounds_prefill": 0, "rounds_decode_only": 0} for r in range(ranks)}
    for step in range(1, rounds + 1):
        cost = {}
        for r in range(ranks):
            if rng.random() < p_prefill:
                seq = rng.choice([1, 1, 1, 2, 3]); tok = rng.choice([200, 900, 2500, 4000, 8192])
                cached = rng.choice([0, 0, 40_000, 120_000])
                lines.append(batch(t + 0.0005 * r, "Prefill", r, new_seq=seq, new_token=tok, cached_token=cached,
                                   running_req=10))
                cost[r] = 0.060 + 0.020 * seq + 25e-6 * tok + 100e-9 * cached
                kinds[r]["rounds_prefill"] += 1
                continue
            kinds[r]["rounds_decode_only"] += 1
            if step % interval == 0:
                lines.append(batch(t + 0.0005 * r, "Decode", r, running_req=10, gen=gen))
                dec[r].append(t)
        dur = max([0.030] + list(cost.values())) + (rng.uniform(-jitter, jitter) if jitter else 0.0)
        hist.append((t, dur, cost))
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
