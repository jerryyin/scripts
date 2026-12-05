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
# kept-alive connection between POSTs, and the stdlib server would print one traceback per reset (1,750 in one
# 53-minute run, r9-b-traced). "idle": the error came while waiting for the next request line, after every earlier
# request on the connection was answered (nothing lost); "in-request": while reading a request's body or writing its
# reply (a request whose spans were not appended is lost to the sink; the exporter counts it as a failed POST).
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
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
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
