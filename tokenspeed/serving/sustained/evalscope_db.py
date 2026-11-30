#!/usr/bin/env python3
"""Read an EvalScope perf database (benchmark_data.db) of a multi-turn agentic run, and the steady
window shared by this directory's analyses.

read_results(db) returns one dict per request (start_time, completed_time, success, latency,
first_chunk_latency, prompt_tokens, completion_tokens, request, response_id, salt, user_turns),
without unpickling the stored responses: the response id is searched in their decoded bytes.
salt is the conversation salt build_workload.py puts in the first user message ("[session S]").

steady_bounds(anchor, "A:B", end) is the window [anchor + A, min(anchor + B, end)]. Each analysis
names its anchor in its output: analyze_sustained.py uses the first request start (client) and the
first batch line (server); prefix_reuse.py uses the first commit.

full_batch_itl(db, margin_s) is the inter-chunk latency (ITL) of a fixed batch of requests (for example
run_evalscope_matrix.py with --number equal to --concurrencies) while every request decodes at once: the
window runs from the last request's first chunk to the first request's completion, each end shrunk by
margin_s, and holds the chunks whose arrival (start_time + first_chunk_latency + the ITLs up to it) falls
in it. Under speculative decoding a chunk is one decode round (its accepted tokens stream together).
As a command:  evalscope_db.py full-batch-itl BENCHMARK_DATA_DB [--margin-s 0.5] [--json OUT]
prints the window, its chunk count and their ITL median / p10 / p90 / mean in ms.
"""
import base64
import json
import re
import sqlite3
import statistics

SALT = re.compile(r"\[session ([^\]]+)\]")
RESPONSE_ID = re.compile(
    rb"chatcmpl-[A-Za-z0-9]+-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
COLUMNS = ("start_time", "completed_time", "success", "latency", "first_chunk_latency", "prompt_tokens",
           "completion_tokens", "request", "response_messages")


def salt_of(text):
    """The conversation salt in TEXT (a message or a whole request), or None."""
    if not isinstance(text, str):
        text = json.dumps(text) if not isinstance(text, bytes) else text.decode("utf-8", "ignore")
    m = SALT.search(text)
    return m.group(1) if m else None


def select_results(db, columns, where=""):
    """Rows of the database's result table (tuples in `columns` order, those matching `where`), opened read-only."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute(f"select {', '.join(columns)} from result{' where ' + where if where else ''}").fetchall()
    finally:
        con.close()


def read_results(db):
    rows = select_results(db, COLUMNS)
    out = []
    for row in rows:
        r = dict(zip(COLUMNS, row))
        encoded = r.pop("response_messages")
        m = RESPONSE_ID.search(base64.b64decode(encoded)) if encoded else None
        r["response_id"] = m.group(0).decode() if m else None
        msgs = json.loads(r["request"]).get("messages") or []
        users = [x["content"] for x in msgs if x.get("role") == "user"]
        r["salt"] = salt_of(users[0]) if users else None
        r["user_turns"] = len(users)
        out.append(r)
    return out


def parse_steady(spec):
    """'A:B' -> (A, B) seconds, or None for '' / None."""
    if not spec:
        return None
    try:
        a, b = (float(x) for x in spec.split(":"))
    except ValueError:
        raise ValueError(f"steady window {spec!r}: expected A:B seconds") from None
    if not 0 <= a < b:
        raise ValueError(f"steady window {spec!r}: needs 0 <= A < B")
    return a, b


def steady_bounds(anchor, steady, end=None):
    s0, s1 = anchor + steady[0], anchor + steady[1]
    return s0, s1 if end is None else min(s1, end)


def full_batch_itl(db, margin_s=0.5):
    """ITL (ms) of the chunks that arrive while every successful request of DB decodes (see the module doc)."""
    reqs = [(s, f, json.loads(itl or "[]"), c) for s, f, itl, c in select_results(
        db, ("start_time", "first_chunk_latency", "inter_token_latencies", "completed_time"), "success=1")]
    if not reqs:
        raise ValueError(f"{db}: no successful request")
    lo = max(s + f for s, f, _, _ in reqs) + margin_s
    hi = min(c for _, _, _, c in reqs) - margin_s
    if hi <= lo:
        raise ValueError(f"{db}: the requests never all decode together for longer than 2 x {margin_s} s")
    vals = []
    for s, f, itl, _ in reqs:
        t = s + f
        for d in itl:
            t += d
            if lo <= t <= hi:
                vals.append(d * 1e3)
    if not vals:
        raise ValueError(f"{db}: no chunk in the full-batch window")
    vals.sort()
    q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]  # noqa: E731
    return dict(requests=len(reqs), window_s=hi - lo, chunks=len(vals), median_ms=statistics.median(vals),
                p10_ms=q(0.1), p90_ms=q(0.9), mean_ms=statistics.mean(vals))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="EvalScope perf database readers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    fb = sub.add_parser("full-batch-itl", help="ITL while every request of a fixed batch decodes at once")
    fb.add_argument("db")
    fb.add_argument("--margin-s", type=float, default=0.5)
    fb.add_argument("--json", help="also write the result as JSON here")
    a = ap.parse_args(argv)
    r = full_batch_itl(a.db, a.margin_s)
    print(f"requests {r['requests']} window {r['window_s']:.2f} s chunks {r['chunks']} ITL ms median "
          f"{r['median_ms']:.3f} p10 {r['p10_ms']:.3f} p90 {r['p90_ms']:.3f} mean {r['mean_ms']:.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=1)
    return r


if __name__ == "__main__":
    main()
