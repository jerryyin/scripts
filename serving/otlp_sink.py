#!/usr/bin/env python3
"""otlp_sink.py: an OTLP/HTTP JSON trace receiver for one serving job, standard library only. No GPU.

TokenSpeed exports one span per finished request when its engine runs with --otlp-traces-endpoint URL and a
--trace-sample-ratio above 0 (the toolkit's TokenSpeed recipes: RECIPE_OTLP_TRACES_ENDPOINT): a thread per exporting
rank batches up to 128 spans or 100 ms and POSTs one ExportTraceServiceRequest as JSON (Content-Type:
application/json, ureq, 5 s timeout; a failed POST drops its batch), TokenSpeed tokenspeed-engine/crates/ts-control/
src/trace.rs (export_loop, export, otlp_request, span) at 7a4ac5058ec817770c60c446fbb844bb7de45dbd and
8ff7585305fe7639c60b1eda2fa4ac7ad7623c43. No collector is installed on the host and no toolkit, amd-tracking or
campaign tool receives traces, so this is the job's receiver; serving/manage_server.py run --otlp-sink starts it before
the server and stops it after, in its own process group.

  otlp_sink.py run --listen HOST:PORT --out FILE [--stats FILE] [--max-body-bytes N]
      Serve POST /v1/traces (SINK_RULE). Each span of an accepted body is one line appended to FILE:
      {"received_ns", "post", "peer", "resource", "scope", "span"} (resource: its attributes as a flat object; peer:
      HOST:PORT of the exporting connection, the only hint of the exporting rank: the span carries none). The reply
      is 200 {"partialSuccess":{}}. Counted and not written, each with its HTTP status: a body that is not OTLP JSON
      (400), a protobuf or other content type (415: TokenSpeed sends JSON only), a body over --max-body-bytes (413), a
      method or path other than POST /v1/traces (404/405). --stats (default FILE + ".stats.json") holds the counters,
      rewritten (atomically) at the start ("listening": true), after every request and at the stop ("stopped": true):
      posts, spans, bytes (request bodies received) and written (bytes appended), drops by reason, connection errors
      by reason (CONNECTION_RULE), first and last receive times. SIGTERM or SIGINT: finish the request in hand,
      flush, write the stats, exit 0.
  otlp_sink.py summary FILE [--stats FILE] [--json]
      The spans FILE holds: lines, malformed lines, POSTs, spans, distinct and duplicate gen_ai.response.id, spans
      whose startTimeUnixNano is 0 (the request's created time unset), spans per event set
      (scheduled/prefill_done/first_token), error-status spans, peers, first and last span end; beside the sink's
      counters when its stats file exists.
  otlp_sink.py join [SPANS] [--point DIR] [--log SERVER_LOG] [--aiperf PROFILE_EXPORT] [--json] [--parts]
                    [--wait [--threshold T]]
      The spans against the server log and AIPerf's records (JOIN_RULE), as a table or JSON: span rids against the
      log's `event=ts_request_finished` rids (sets equal, rids on one side only, prompt/completion/cached tokens and
      finish reason equal) and its `event=ts_request_accepted` lines; AIPerf's records (profile_export.jsonl) joined
      on x_request_id = rid[:36] per phase (warmup, profiling), the records left unjoined and the spans left unjoined
      by reason (smoke, cancelled, other); the event order scheduled <= prefill_done <= first_token <= end; per
      phase the span against AIPerf in ms (p10, median, p90): first_token - request_start - AIPerf TTFT,
      tokenspeed.tpot_ms - AIPerf ITL, AIPerf end - span end and scheduled - request_start (gateway, tokenization
      and queue), with input/output/cached tokens equal; and each request's attention-DP rank where a log line
      names it (the span has no rank attribute; ts-control's request lines name none at 7a4ac505 and 8ff75853,
      so the table says so). --parts adds each joined request's time split at its span events (PARTS: queue,
      prefill, first token, decode); --wait how long each waited to start (WAIT_RULE: queue to the first scheduled
      chunk and first token, median/p90/p99 per phase) and, with --threshold T, the requests whose computed prompt
      tokens exceed T. --point DIR reads a kept point (keep_point.sh): DIR/otlp-traces.jsonl,
      DIR/server.stderr.log and DIR/aiperf/profile_export.jsonl, each unless given. The log is parsed by
      tokenspeed/serving/batch_log.py request_lines, percentiles are numerics/range_compare.py's.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SINK_RULE = ("POST /v1/traces with a JSON content type and an OTLP ExportTraceServiceRequest body (resourceSpans[]."
             "scopeSpans[].spans[]): every span appended to the output, one line each, reply 200; anything else "
             "counted as a drop by reason and not written")
TRACES_PATH = "/v1/traces"
MAX_BODY_BYTES = 64 * 1024 * 1024  # one TokenSpeed batch is at most 128 spans of about 2 KB
DROP_REASONS = ("not-json", "not-otlp", "content-type", "too-large", "path", "method")
# A peer that resets or drops its connection is counted, not traced back: TokenSpeed's exporter (ureq) resets its
# kept-alive connection between POSTs, and the stdlib server would print one traceback per reset. "idle": the
# error came while waiting for the next request line, after every earlier request on the connection was answered
# (nothing lost); "in-request": while reading a request's body or writing its reply (a request whose spans were not
# appended is lost to the sink; the exporter counts it as a failed POST).
CONNECTION_REASONS = ("idle", "in-request")
CONNECTION_RULE = ("a ConnectionError (reset, broken pipe, aborted) on a connection is counted by reason, idle "
                   "(between requests: nothing lost) or in-request (reading a body or writing a reply), and not "
                   "printed; any other exception in a handler is printed as the server would")


def flat_attributes(attributes: object) -> dict:
    """OTLP attributes [{"key", "value": {"stringValue"|"intValue"|...}}] as {key: value}."""
    out = {}
    for item in attributes if isinstance(attributes, list) else []:
        if isinstance(item, dict) and isinstance(item.get("key"), str) and isinstance(item.get("value"), dict):
            value = item["value"]
            out[item["key"]] = next(iter(value.values()), None) if len(value) == 1 else value
    return out


def otlp_spans(body: object) -> list[tuple[dict, dict, dict]] | None:
    """(resource attributes, scope, span) of every span of an ExportTraceServiceRequest, None when it is not one."""
    if not isinstance(body, dict) or not isinstance(body.get("resourceSpans"), list):
        return None
    found = []
    for resource_spans in body["resourceSpans"]:
        if not isinstance(resource_spans, dict):
            return None
        resource = flat_attributes((resource_spans.get("resource") or {}).get("attributes"))
        for scope_spans in resource_spans.get("scopeSpans") or []:
            if not isinstance(scope_spans, dict) or not isinstance(scope_spans.get("spans", []), list):
                return None
            scope = scope_spans.get("scope") if isinstance(scope_spans.get("scope"), dict) else {}
            for span in scope_spans.get("spans", []):
                if not isinstance(span, dict):
                    return None
                found.append((resource, scope, span))
    return found


class Sink:
    """The counters and the output file of one receiver; one lock orders the writes."""

    def __init__(self, out: Path, stats: Path, listen: str) -> None:
        self.out, self.stats, self.listen = out, stats, listen
        self.lock = threading.Lock()
        out.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(out, "a", encoding="utf-8")
        self.counters = {"posts": 0, "spans": 0, "bytes": 0, "written": 0,
                         "drops": {reason: 0 for reason in DROP_REASONS},
                         "connection_errors": {reason: 0 for reason in CONNECTION_REASONS}, "first_received_ns": None,
                         "last_received_ns": None}
        self.started_ns = time.time_ns()

    def snapshot(self, **state: object) -> dict:
        return {"schema_version": 1, "listen": self.listen, "endpoint": f"http://{self.listen}{TRACES_PATH}",
                "out": str(self.out), "pid": os.getpid(), "started_ns": self.started_ns, "rule": SINK_RULE,
                "connection_rule": CONNECTION_RULE, **self.counters, "drops": dict(self.counters["drops"]),
                "connection_errors": dict(self.counters["connection_errors"]), **state}

    def write_stats(self, **state: object) -> None:
        tmp = self.stats.with_name(self.stats.name + ".tmp")
        tmp.write_text(json.dumps(self.snapshot(**state), indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.stats)

    def drop(self, reason: str, size: int) -> None:
        with self.lock:
            self.counters["drops"][reason] += 1
            self.counters["bytes"] += size
            self.write_stats(listening=True)

    def connection_error(self, reason: str) -> None:
        with self.lock:
            self.counters["connection_errors"][reason] += 1
            self.write_stats(listening=True)

    def accept(self, spans: list[tuple[dict, dict, dict]], size: int, peer: str) -> None:
        now = time.time_ns()
        with self.lock:
            self.counters["posts"] += 1
            post = self.counters["posts"]
            lines = "".join(json.dumps({"received_ns": now, "post": post, "peer": peer, "resource": resource,
                                        "scope": scope, "span": span}, separators=(",", ":")) + "\n"
                            for resource, scope, span in spans)
            self.handle.write(lines)
            self.handle.flush()
            self.counters["spans"] += len(spans)
            self.counters["bytes"] += size
            self.counters["written"] += len(lines.encode("utf-8"))
            self.counters["first_received_ns"] = self.counters["first_received_ns"] or now
            self.counters["last_received_ns"] = now
            self.write_stats(listening=True)

    def close(self) -> None:
        with self.lock:
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.handle.close()
            self.write_stats(listening=False, stopped=True, stopped_ns=time.time_ns())


def handler_for(sink: Sink, max_body: int) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, as ureq's agent reuses its connection
        in_request = False  # set while a request's body is read and its reply written (CONNECTION_RULE)

        def handle(self) -> None:
            try:
                super().handle()
            except ConnectionError:
                sink.connection_error("in-request" if self.in_request else "idle")
                self.close_connection = True

        def handle_one_request(self) -> None:
            self.in_request = False
            super().handle_one_request()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - BaseHTTPRequestHandler's name
            pass

        def reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refuse(self, status: int, reason: str, size: int) -> None:
            sink.drop(reason, size)
            self.reply(status, {"error": reason})

        def do_GET(self) -> None:  # noqa: N802 - http.server's name
            self.in_request = True
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            self.refuse(405 if self.path.split("?")[0] == TRACES_PATH else 404,
                        "method" if self.path.split("?")[0] == TRACES_PATH else "path", length)

        do_PUT = do_GET

        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            self.in_request = True
            length = int(self.headers.get("Content-Length") or 0)
            if length > max_body:
                self.close_connection = True
                self.refuse(413, "too-large", 0)
                return
            raw = self.rfile.read(length)
            if self.path.split("?")[0] != TRACES_PATH:
                self.refuse(404, "path", length)
                return
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if kind != "application/json":
                self.refuse(415, "content-type", length)
                return
            try:
                body = json.loads(raw)
            except ValueError:
                self.refuse(400, "not-json", length)
                return
            spans = otlp_spans(body)
            if spans is None:
                self.refuse(400, "not-otlp", length)
                return
            sink.accept(spans, length, f"{self.client_address[0]}:{self.client_address[1]}")
            self.reply(200, {"partialSuccess": {}})

    return Handler


def split_listen(listen: str) -> tuple[str, int]:
    host, sep, port = listen.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 <= int(port) <= 65535:
        raise SystemExit(f"otlp_sink.py: --listen {listen}: expected HOST:PORT")
    return host, int(port)


def run(args: argparse.Namespace) -> int:
    host, port = split_listen(args.listen)
    stats = args.stats or args.out.with_name(args.out.name + ".stats.json")
    server = ThreadingHTTPServer((host, port), None)
    listen = f"{host}:{server.server_address[1]}"
    sink = Sink(args.out, stats, listen)
    server.RequestHandlerClass = handler_for(sink, args.max_body_bytes)
    server.daemon_threads = True

    def stop(signum: int, frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    sink.write_stats(listening=True)
    print(f"otlp_sink: listening on {listen}, spans to {args.out}, stats {stats}", file=sys.stderr, flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        sink.close()
    counters = sink.counters
    print(f"otlp_sink: stopped: {counters['posts']} posts, {counters['spans']} spans, {counters['bytes']} bytes, "
          f"drops {sum(counters['drops'].values())}, connection errors "
          + ", ".join(f"{k} {v}" for k, v in counters["connection_errors"].items()), file=sys.stderr, flush=True)
    return 0


def summary(path: Path, stats: Path | None) -> dict:
    lines = malformed = 0
    posts, peers, events, rids = set(), Counter(), Counter(), Counter()
    start_zero = errors = 0
    first_end = last_end = None
    for line in path.read_text(encoding="utf-8").splitlines():
        lines += 1
        try:
            row = json.loads(line)
            span = row["span"]
            attributes = flat_attributes(span.get("attributes"))
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed += 1
            continue
        posts.add(row.get("post"))
        peers[row.get("peer")] += 1
        rids[attributes.get("gen_ai.response.id")] += 1
        start_zero += str(span.get("startTimeUnixNano")) in ("0", "")
        errors += (span.get("status") or {}).get("code") == 2
        names = sorted(str(e.get("name", "")).rsplit(".", 1)[-1] for e in span.get("events") or [] if isinstance(e, dict))
        events["+".join(names) or "none"] += 1
        try:
            end = int(span.get("endTimeUnixNano"))
        except (TypeError, ValueError):
            end = None
        if end:
            first_end = end if first_end is None else min(first_end, end)
            last_end = end if last_end is None else max(last_end, end)
    spans = lines - malformed
    doc = {"file": str(path), "lines": lines, "malformed": malformed, "posts": len(posts), "spans": spans,
           "distinct_rids": sum(1 for rid in rids if rid is not None),
           "duplicate_rids": sum(n - 1 for rid, n in rids.items() if rid is not None and n > 1),
           "spans_without_rid": rids.get(None, 0), "start_time_zero": start_zero, "error_status": errors,
           "events": dict(sorted(events.items())), "peers": len(peers), "spans_per_peer": dict(sorted(
               (str(k), v) for k, v in peers.items())), "first_end_ns": first_end, "last_end_ns": last_end}
    stats = stats or path.with_name(path.name + ".stats.json")
    if stats.is_file():
        doc["sink"] = json.loads(stats.read_text(encoding="utf-8"))
    return doc


JOIN_RULE = ("spans join the log's request lines on the whole rid and AIPerf's records on x_request_id = rid[:36] "
             "(the gateway appends -<uuidv7> to the client's id); an AIPerf record's phase is metadata.benchmark_phase "
             "(profiling when absent); a span no record joins is smoke when its rid[:36] is not a UUID (the job's "
             "cmpl-... smoke request) or it ended before the first record started, cancelled when its finish reason "
             "is abort, else other; percentiles are linear (numerics/range_compare.py percentile)")
UUID_RE = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
EVENT_ORDER = ("scheduled", "prefill_done", "first_token")
EXAMPLES = 5


def _toolkit_imports():
    """batch_log (the one TokenSpeed log parser) and range_compare.percentile, from this toolkit checkout."""
    root = Path(__file__).resolve().parent.parent
    for sub in ("tokenspeed/serving", "numerics"):
        if str(root / sub) not in sys.path:
            sys.path.insert(0, str(root / sub))
    import batch_log
    from range_compare import percentile
    return batch_log, percentile


def span_records(path: Path) -> tuple[list[dict], int]:
    """Each well-formed span line as {rid, finish_reason, events {short name: ns}, end_ns, received_ns, attributes};
    and the count of malformed lines."""
    out, malformed = [], 0
    handle = open(path, encoding="utf-8")
    for line in handle:  # streamed: a span is ~1.6 KB, an hour at C=1024 (~112k spans) ~180 MB
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            span = row["span"]
            attributes = flat_attributes(span.get("attributes"))
            events = {str(e.get("name", "")).rsplit(".", 1)[-1]: int(e["timeUnixNano"])
                      for e in span.get("events") or [] if isinstance(e, dict)}
            end = int(span.get("endTimeUnixNano") or 0) or None
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed += 1
            continue
        reasons = attributes.get("gen_ai.response.finish_reasons")
        if isinstance(reasons, dict):  # flat_attributes leaves an arrayValue as {"values": [...]}
            reasons = reasons.get("arrayValue", reasons)
        values = reasons.get("values", []) if isinstance(reasons, dict) else []
        reason = next(iter(values[0].values()), None) if values and isinstance(values[0], dict) else None
        out.append({"rid": attributes.get("gen_ai.response.id"), "finish_reason": reason, "events": events,
                    "end_ns": end, "received_ns": row.get("received_ns"), "attributes": attributes})
    handle.close()
    return out, malformed


def _stats(values: list[float], percentile) -> dict:
    return {"n": len(values), "p10": percentile(values, 0.1), "median": percentile(values, 0.5),
            "p90": percentile(values, 0.9)}


def _num(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# join --parts: a joined request's time split at its span events, per phase (p10, median, p90 ms): queue (AIPerf start
# to scheduled: gateway, tokenization and the scheduler's queue), prefill (scheduled to prefill_done), first token
# (prefill_done to first_token) and decode (first_token to the span's end). Without --parts the output is unchanged.
PARTS = (("queue_ms", None, "scheduled"), ("prefill_ms", "scheduled", "prefill_done"),
         ("first_token_ms", "prefill_done", "first_token"), ("decode_ms", "first_token", None))
# join --wait: how long each joined request waited to start, per phase (n, mean, p10, median, p90, p99 ms): queue (AIPerf
# request start to the span's scheduled event, TokenSpeed's first dispatch of the request into a forward batch: its
# first prompt chunk, ts-control request_stats.rs mark_scheduled, set once) and first token (AIPerf start to the span's
# first_token event); AIPerf's start is the arrival, as TokenSpeed leaves the span's start (the frontend's creation
# time) 0 when the gateway does not set it. With --threshold T also the computed prompt tokens of each joined request
# (gen_ai.usage.input_tokens - tokenspeed.prompt_cached_tokens) and the requests above T: those a per-request prefill
# cap at T splits when it applies. Without --wait the output is unchanged.
WAIT_RULE = ("per joined request: queue_ms = span scheduled - AIPerf request_start_ns, first_token_ms = span first_token "
             "- AIPerf request_start_ns (n, mean, p10, median, p90, p99; numerics/range_compare.py percentile, linear); "
             "computed prompt tokens = input_tokens - prompt_cached_tokens, requests above --threshold T")


def _wait_stats(values: list[float], percentile) -> dict:
    return {"n": len(values), "mean": (sum(values) / len(values)) if values else None,
            **{k: percentile(values, q) for k, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9), ("p99", 0.99))}}


def join(spans_path: Path, log: Path | None = None, aiperf: Path | None = None, parts: bool = False,
         wait: bool = False, threshold: int | None = None) -> dict:
    """JOIN_RULE: the spans of spans_path against the server log's request lines and AIPerf's records (module doc)."""
    import re
    batch_log, percentile = _toolkit_imports()
    spans, malformed = span_records(spans_path)
    by_rid: dict[str, dict] = {}
    rids = Counter(s["rid"] for s in spans)
    for s in spans:
        if s["rid"] is not None:
            by_rid.setdefault(s["rid"], s)
    doc: dict = {"rule": JOIN_RULE, "files": {"spans": str(spans_path), "log": str(log) if log else None,
                                              "aiperf": str(aiperf) if aiperf else None},
                 "spans": {"n": len(spans), "malformed": malformed, "distinct_rids": len(by_rid),
                           "duplicate_rids": sum(n - 1 for r, n in rids.items() if r is not None and n > 1),
                           "without_rid": rids.get(None, 0),
                           "finish_reasons": dict(sorted(Counter(str(s["finish_reason"]) for s in spans).items()))}}
    # event order
    order = {"complete": 0, "violations": 0, "missing": Counter(), "examples": []}
    for s in spans:
        ev = s["events"]
        missing = [e for e in EVENT_ORDER if e not in ev]
        if missing:
            order["missing"]["+".join(missing)] += 1
        times = [ev[e] for e in EVENT_ORDER if e in ev] + ([s["end_ns"]] if s["end_ns"] else [])
        order["complete"] += not missing
        if any(a > b for a, b in zip(times, times[1:])):
            order["violations"] += 1
            if len(order["examples"]) < EXAMPLES:
                order["examples"].append(s["rid"])
    order["missing"] = dict(sorted(order["missing"].items()))
    doc["event_order"] = order
    # the server log's request lines
    if log is not None:
        with open(log, errors="replace") as handle:
            lines = batch_log.request_lines(handle)
        finished = {e["rid"]: e for e in lines if e["kind"] == "finished"}
        accepted = {e["rid"] for e in lines if e["kind"] == "accepted"}
        only_spans = sorted(set(by_rid) - set(finished))
        only_log = sorted(set(finished) - set(by_rid))
        fields = {}
        for key, attr in (("prompt_tokens", "gen_ai.usage.input_tokens"), ("completion_tokens",
                          "gen_ai.usage.output_tokens"), ("cached_tokens", "tokenspeed.prompt_cached_tokens"),
                          ("finish_reason", None)):
            pairs = [(finished[r].get(key), by_rid[r]["finish_reason"] if attr is None else _num(
                by_rid[r]["attributes"].get(attr))) for r in set(finished) & set(by_rid)]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            fields[key] = {"equal": sum(1 for a, b in pairs if (a == b if attr is None else float(a) == b)),
                           "compared": len(pairs)}
        doc["log"] = {"finished_lines": sum(1 for e in lines if e["kind"] == "finished"),
                      "finished_rids": len(finished), "accepted_rids": len(accepted),
                      "accepted_not_finished": len(accepted - set(finished)), "both": len(set(finished) & set(by_rid)),
                      "spans_only": len(only_spans), "log_only": len(only_log),
                      "sets_equal": not only_spans and not only_log,
                      "examples": {"spans_only": only_spans[:EXAMPLES], "log_only": only_log[:EXAMPLES]},
                      "fields_equal": fields}
        ranks = {e["rid"]: e["dp_rank"] for e in lines if e["dp_rank"] is not None}
        joined = [ranks[r] for r in by_rid if r in ranks]
        doc["rank"] = ({"source": "log", "spans_with_rank": len(joined),
                        "by_rank": {str(k): v for k, v in sorted(Counter(joined).items())}} if ranks else
                       {"source": None, "spans_with_rank": 0, "by_rank": {},
                        "reason": "no ts_request_accepted/finished line of the log names a DP rank and the span has "
                                  "no rank attribute"})
    # AIPerf's records
    if aiperf is not None:
        prefix: dict[str, list[dict]] = {}
        for s in spans:
            if s["rid"]:
                prefix.setdefault(s["rid"][:36], []).append(s)
        records = Counter(); joined_n = Counter(); errors = Counter(); unjoined: dict[str, list[str]] = {}
        joined_rids: set[str] = set()
        diffs: dict[str, dict[str, list[float]]] = {}
        waits: dict[str, dict[str, list[float]]] = {}
        tokens: dict[str, dict[str, list[int]]] = {}
        first_start = None
        handle = open(aiperf, encoding="utf-8")
        for line in handle:  # streamed: an hour's export at C=1024 is ~0.6 GB
            if not line.strip():
                continue
            rec = json.loads(line)
            md = rec.get("metadata") or {}
            phase = md.get("benchmark_phase") or "profiling"
            records[phase] += 1
            errors[phase] += bool(rec.get("error"))
            start = md.get("request_start_ns")
            if start:
                first_start = start if first_start is None else min(first_start, start)
            found = prefix.get(str(md.get("x_request_id")), [])
            if not found:
                unjoined.setdefault(phase, []).append(str(md.get("x_request_id")))
                continue
            joined_n[phase] += 1
            span = found[0]
            joined_rids.add(span["rid"])
            metrics = rec.get("metrics") or {}
            value = lambda k: _num((metrics.get(k) or {}).get("value"))  # noqa: E731
            d = diffs.setdefault(phase, {"ttft_ms": [], "itl_ms": [], "end_ms": [], "scheduled_after_start_ms": []})
            ev, attrs = span["events"], span["attributes"]
            ttft = value("time_to_first_token")
            if start and "first_token" in ev and ttft is not None:
                d["ttft_ms"].append((ev["first_token"] - start) / 1e6 - ttft)
            itl, tpot = value("inter_token_latency"), _num(attrs.get("tokenspeed.tpot_ms"))
            if itl is not None and tpot is not None:
                d["itl_ms"].append(tpot - itl)
            if md.get("request_end_ns") and span["end_ns"]:
                d["end_ms"].append((md["request_end_ns"] - span["end_ns"]) / 1e6)
            if start and "scheduled" in ev:
                d["scheduled_after_start_ms"].append((ev["scheduled"] - start) / 1e6)
            if wait:
                w = waits.setdefault(phase, {"queue_ms": [], "first_token_ms": [], "computed_prompt_tokens": []})
                if start and "scheduled" in ev:
                    w["queue_ms"].append((ev["scheduled"] - start) / 1e6)
                if start and "first_token" in ev:
                    w["first_token_ms"].append((ev["first_token"] - start) / 1e6)
                inp, cached = _num(attrs.get("gen_ai.usage.input_tokens")), _num(attrs.get("tokenspeed.prompt_cached_tokens"))
                if inp is not None:
                    w["computed_prompt_tokens"].append(inp - (cached or 0))
            if parts:
                for key, a, b in PARTS:
                    lo = start if a is None else ev.get(a)
                    hi = span["end_ns"] if b is None else ev.get(b)
                    if lo and hi:
                        d.setdefault(key, []).append((hi - lo) / 1e6)
            t = tokens.setdefault(phase, {"input": [0, 0], "output": [0, 0], "cached": [0, 0]})
            for key, metric, attr in (("input", "input_sequence_length", "gen_ai.usage.input_tokens"),
                                      ("output", "output_sequence_length", "gen_ai.usage.output_tokens"),
                                      ("cached", "usage_prompt_cache_read_tokens", "tokenspeed.prompt_cached_tokens")):
                a, b = value(metric), _num(attrs.get(attr))
                if a is not None and b is not None:
                    t[key][0] += a == b
                    t[key][1] += 1
        handle.close()
        left = Counter(); left_examples: dict[str, list[str]] = {}
        for s in spans:
            if s["rid"] in joined_rids:
                continue
            rid = s["rid"] or ""
            if not re.fullmatch(UUID_RE, rid[:36]) or (first_start and s["end_ns"] and s["end_ns"] < first_start):
                why = "smoke"
            elif s["finish_reason"] == "abort":
                why = "cancelled"
            else:
                why = "other"
            left[why] += 1
            if len(left_examples.setdefault(why, [])) < EXAMPLES:
                left_examples[why].append(rid)
        phases = sorted(records)
        doc["aiperf"] = {"records": {p: records[p] for p in phases}, "error_records": {p: errors[p] for p in phases},
                         "joined": {p: joined_n[p] for p in phases},
                         "unjoined_records": {p: len(unjoined.get(p, [])) for p in phases},
                         "unjoined_record_examples": {p: v[:EXAMPLES] for p, v in sorted(unjoined.items())},
                         "spans_joined": len(joined_rids),
                         "unjoined_spans": {k: left.get(k, 0) for k in ("smoke", "cancelled", "other")},
                         "unjoined_span_examples": dict(sorted(left_examples.items())),
                         "prefix_shared_by_spans": sum(1 for v in prefix.values() if len(v) > 1),
                         "timing_ms": {p: {k: _stats(v, percentile) for k, v in diffs.get(p, {}).items()}
                                       for p in phases},
                         "tokens_equal": {p: {k: {"equal": v[0], "compared": v[1]} for k, v in tokens.get(p, {}).items()}
                                          for p in phases}}
        if wait:
            doc["aiperf"]["wait"] = {"rule": WAIT_RULE, "threshold": threshold, "phases": {}}
            for p in phases:
                w = waits.get(p, {"queue_ms": [], "first_token_ms": [], "computed_prompt_tokens": []})
                comp = w["computed_prompt_tokens"]
                doc["aiperf"]["wait"]["phases"][p] = {
                    "queue_ms": _wait_stats(w["queue_ms"], percentile),
                    "first_token_ms": _wait_stats(w["first_token_ms"], percentile),
                    "computed_prompt_tokens": _wait_stats(comp, percentile),
                    "requests_computed_above_threshold": (sum(1 for c in comp if c > threshold)
                                                          if threshold is not None else None)}
    return doc


def _fmt(value: object, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def join_lines(doc: dict) -> list[str]:
    """The join as a markdown table, one row per check."""
    sp = doc["spans"]
    rows = [("spans", f"{sp['n']} ({sp['distinct_rids']} rids, {sp['duplicate_rids']} duplicates, {sp['without_rid']} "
                      f"without, {sp['malformed']} malformed); finish reasons "
                      + ", ".join(f"{k} {v}" for k, v in sp["finish_reasons"].items()))]
    eo = doc["event_order"]
    rows.append(("event order scheduled <= prefill_done <= first_token <= end",
                 f"{eo['violations']} violations of {sp['n']}; {eo['complete']} with all three events"
                 + ("; missing " + ", ".join(f"{k} {v}" for k, v in eo["missing"].items()) if eo["missing"] else "")
                 + (f"; e.g. {', '.join(map(str, eo['examples']))}" if eo["examples"] else "")))
    lg = doc.get("log")
    if lg:
        rows.append(("span rids = log ts_request_finished rids",
                     f"{'equal' if lg['sets_equal'] else 'NOT equal'}: {lg['both']} both, {lg['spans_only']} spans only, "
                     f"{lg['log_only']} log only ({lg['finished_lines']} finished lines, {lg['finished_rids']} rids; "
                     f"{lg['accepted_rids']} accepted, {lg['accepted_not_finished']} accepted not finished)"
                     + "".join(f"; {k} e.g. {', '.join(v)}" for k, v in lg["examples"].items() if v)))
        rows.append(("span = log fields (prompt, completion, cached tokens; finish reason)",
                     ", ".join(f"{k} {v['equal']}/{v['compared']}" for k, v in lg["fields_equal"].items())))
        rk = doc["rank"]
        rows.append(("attention-DP rank of each request",
                     f"from the log for {rk['spans_with_rank']} spans: "
                     + ", ".join(f"rank {k} {v}" for k, v in rk["by_rank"].items()) if rk["source"] else
                     f"not given: {rk['reason']}"))
    ap = doc.get("aiperf")
    if ap:
        for p, n in ap["records"].items():
            rows.append((f"AIPerf {p} records joined on rid[:36]",
                         f"{ap['joined'][p]} of {n} ({ap['error_records'][p]} with an error); {ap['unjoined_records'][p]} "
                         "unjoined" + (f", e.g. {', '.join(ap['unjoined_record_examples'][p])}"
                                       if ap["unjoined_record_examples"].get(p) else "")))
        rows.append(("spans no AIPerf record joins",
                     ", ".join(f"{k} {v}" for k, v in ap["unjoined_spans"].items())
                     + "".join(f"; {k} e.g. {', '.join(v)}" for k, v in ap["unjoined_span_examples"].items())
                     + f"; rid[:36] shared by several spans: {ap['prefix_shared_by_spans']}"))
        labels = {"ttft_ms": "span first_token - AIPerf start - AIPerf TTFT", "itl_ms": "span tpot_ms - AIPerf ITL",
                  "end_ms": "AIPerf end - span end", "scheduled_after_start_ms": "span scheduled - AIPerf start",
                  "queue_ms": "part: queue, AIPerf start to scheduled", "prefill_ms": "part: prefill, scheduled to "
                  "prefill_done", "first_token_ms": "part: prefill_done to first_token",
                  "decode_ms": "part: decode, first_token to span end"}
        for p, parts in ap["timing_ms"].items():
            for k, label in labels.items():
                st = parts.get(k)
                if st and st["n"]:
                    rows.append((f"{p}: {label} (ms)", f"median {_fmt(st['median'])} [p10 {_fmt(st['p10'])}, p90 "
                                 f"{_fmt(st['p90'])}] (n {st['n']})"))
            wt = ((ap.get("wait") or {}).get("phases") or {}).get(p)
            if wt:
                for k, label in (("queue_ms", "wait: queue, AIPerf start to scheduled (ms)"),
                                 ("first_token_ms", "wait: first token, AIPerf start to first_token (ms)"),
                                 ("computed_prompt_tokens", "computed prompt tokens a request")):
                    st = wt[k]
                    if st["n"]:
                        rows.append((f"{p}: {label}", f"median {_fmt(st['median'])}, p90 {_fmt(st['p90'])}, p99 "
                                     f"{_fmt(st['p99'])} [mean {_fmt(st['mean'])}, p10 {_fmt(st['p10'])}] (n {st['n']})"))
                if wt["requests_computed_above_threshold"] is not None:
                    rows.append((f"{p}: requests with computed prompt tokens > {ap['wait']['threshold']}",
                                 f"{wt['requests_computed_above_threshold']} of {wt['computed_prompt_tokens']['n']}"))
            eq = ap["tokens_equal"].get(p)
            if eq:
                rows.append((f"{p}: input / output / cached tokens equal",
                             " / ".join(f"{v['equal']} of {v['compared']}" for v in eq.values())))
    return ["| join | result |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("run", help="receive OTLP/HTTP JSON spans until SIGTERM")
    serve.add_argument("--listen", required=True, help="HOST:PORT (PORT 0: any free port, named in the stats)")
    serve.add_argument("--out", type=Path, required=True, help="JSONL file the spans are appended to")
    serve.add_argument("--stats", type=Path, help="counters file (default OUT.stats.json)")
    serve.add_argument("--max-body-bytes", type=int, default=MAX_BODY_BYTES)
    report = sub.add_parser("summary", help="what a span file holds")
    report.add_argument("file", type=Path)
    report.add_argument("--stats", type=Path)
    report.add_argument("--json", action="store_true")
    joiner = sub.add_parser("join", help="spans against the server log's request lines and AIPerf's records")
    joiner.add_argument("spans", type=Path, nargs="?", help="span file (default DIR/otlp-traces.jsonl of --point)")
    joiner.add_argument("--point", type=Path, help="a kept point (keep_point.sh): its span file, server log and "
                        "aiperf/profile_export.jsonl, each unless given")
    joiner.add_argument("--log", type=Path, help="the server log (event=ts_request_finished / accepted lines)")
    joiner.add_argument("--aiperf", type=Path, help="AIPerf's profile_export.jsonl")
    joiner.add_argument("--json", action="store_true")
    joiner.add_argument("--parts", action="store_true", help="also each joined request's time split at its span "
                        "events (queue, prefill, first token, decode), p10/median/p90 ms per phase (PARTS)")
    joiner.add_argument("--wait", action="store_true", help="also how long each joined request waited to start: queue "
                        "(AIPerf start to scheduled) and first token, n/mean/p10/median/p90/p99 ms per phase (WAIT_RULE)")
    joiner.add_argument("--threshold", type=int, metavar="T", help="with --wait: the requests whose computed prompt "
                        "tokens exceed T (a per-request prefill cap at T splits them)")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    if args.command == "join":
        point = args.point
        spans = args.spans or (point / "otlp-traces.jsonl" if point else None)
        if spans is None:
            parser.error("join needs SPANS or --point DIR")
        log = args.log or (point / "server.stderr.log" if point and (point / "server.stderr.log").is_file() else None)
        aiperf = args.aiperf or (point / "aiperf" / "profile_export.jsonl"
                                 if point and (point / "aiperf" / "profile_export.jsonl").is_file() else None)
        if args.threshold is not None and (not args.wait or args.threshold < 1):
            parser.error("--threshold T needs --wait and a positive T")
        doc = join(spans, log, aiperf, parts=args.parts, wait=args.wait, threshold=args.threshold)
        print(json.dumps(doc, indent=1, sort_keys=True) if args.json else "\n".join(join_lines(doc)))
        return 0
    doc = summary(args.file, args.stats)
    if args.json:
        print(json.dumps(doc, indent=1, sort_keys=True))
    else:
        sink = doc.get("sink") or {}
        print(f"{doc['spans']} spans in {doc['posts']} posts from {doc['peers']} peers; {doc['distinct_rids']} rids, "
              f"{doc['duplicate_rids']} duplicates, {doc['spans_without_rid']} without; start time 0: "
              f"{doc['start_time_zero']}; error status: {doc['error_status']}; malformed lines: {doc['malformed']}")
        print("events: " + ", ".join(f"{k} {v}" for k, v in doc["events"].items()))
        if sink:
            print(f"sink: {sink.get('posts')} posts, {sink.get('spans')} spans, {sink.get('bytes')} bytes, drops "
                  + ", ".join(f"{k} {v}" for k, v in (sink.get("drops") or {}).items())
                  + ("; connection errors " + ", ".join(f"{k} {v}" for k, v in sink["connection_errors"].items())
                     if "connection_errors" in sink else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
