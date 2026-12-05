"""otlp_sink.py: a span posted in the shape TokenSpeed's exporter sends (ts-control/src/trace.rs otlp_request and span
at 7a4ac5058ec817770c60c446fbb844bb7de45dbd: one ExportTraceServiceRequest of OTLP/HTTP JSON, 64-bit integers as
strings, attributes as typed values) is written and counted, what is not OTLP JSON is counted as a drop and not
written, SIGTERM stops it cleanly, and summary reports the file. No GPU, no network beyond 127.0.0.1."""

from __future__ import annotations

import json
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SINK = HERE / "otlp_sink.py"
RID = "a596e76b-50ff-4a89-ad53-8f75894c5ea4-01a24417-7cd6-70f8-b74c-2bfc090f0c25"


def attribute(key: str, kind: str, value: object) -> dict:
    return {"key": key, "value": {kind: value}}


def trace_rs_span(rid: str, created: str, events: tuple[str, ...], finish: str = "abort") -> dict:
    """One span as trace.rs span() builds it (a request created at `created` ns, released at 1800000002.5 s)."""
    names = {"scheduled": "1800000000500000000", "prefill_done": "1800000001000000000",
             "first_token": "1800000001100000000"}
    attributes = [attribute("gen_ai.response.id", "stringValue", rid),
                  attribute("gen_ai.usage.input_tokens", "intValue", "113222"),
                  attribute("gen_ai.usage.output_tokens", "intValue", "512"),
                  attribute("tokenspeed.prompt_cached_tokens", "intValue", "107520"),
                  {"key": "gen_ai.response.finish_reasons",
                   "value": {"arrayValue": {"values": [{"stringValue": finish}]}}},
                  attribute("tokenspeed.preempt_count", "intValue", "3"),
                  attribute("tokenspeed.preempt_seconds", "doubleValue", 0.042),
                  attribute("tokenspeed.timing_scope", "stringValue", "request_created_to_engine_release"),
                  attribute("tokenspeed.engine_role", "stringValue", "plain")]
    if created != "0":
        attributes += [attribute("tokenspeed.ttft_ms", "doubleValue", 1100.0),
                       attribute("tokenspeed.total_ms", "doubleValue", 2500.0),
                       attribute("tokenspeed.queue_ms", "doubleValue", 500.0)]
    attributes += [attribute("tokenspeed.prefill_process_ms", "doubleValue", 500.0),
                   attribute("tokenspeed.decode_process_ms", "doubleValue", 1400.0),
                   attribute("tokenspeed.tpot_ms", "doubleValue", 1400.0 / 511)]
    return {"traceId": "0f1e2d3c4b5a69788796a5b4c3d2e1f0", "spanId": "1234567890abcdef", "name": "tokenspeed.request",
            "kind": 2, "startTimeUnixNano": created, "endTimeUnixNano": "1800000002500000000",
            "attributes": attributes, "events": [{"name": f"tokenspeed.request.{e}", "timeUnixNano": names[e]}
                                                 for e in events],
            "status": {"code": 2, "message": finish} if finish in ("abort", "unknown") else {}}


def trace_rs_body(spans: list[dict]) -> dict:
    return {"resourceSpans": [{"resource": {"attributes": [
                attribute("service.name", "stringValue", "tokenspeed"),
                attribute("gen_ai.system", "stringValue", "tokenspeed"),
                attribute("gen_ai.request.model", "stringValue", "deepseek-ai/DeepSeek-V4.1-Flash")]},
            "scopeSpans": [{"scope": {"name": "tokenspeed"}, "spans": spans}]}]}


def post(url: str, data: bytes, kind: str = "application/json", method: str = "POST") -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=data if method == "POST" else None, method=method,
                                     headers={"Content-Type": kind})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


class OtlpSinkTest(unittest.TestCase):
    def test_a_trace_rs_span_is_written_and_counted_and_the_rest_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            out, stats = tmp / "otlp-traces.jsonl", tmp / "otlp-sink.json"
            proc = subprocess.Popen([sys.executable, str(SINK), "run", "--listen", "127.0.0.1:0", "--out", str(out),
                                     "--stats", str(stats), "--max-body-bytes", "100000"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                for _ in range(100):
                    if stats.is_file():
                        break
                    time.sleep(0.05)
                state = json.loads(stats.read_text())
                self.assertTrue(state["listening"])
                endpoint = state["endpoint"]
                self.assertRegex(endpoint, r"^http://127\.0\.0\.1:\d+/v1/traces$")
                full = trace_rs_span(RID, "1800000000000000000", ("scheduled", "prefill_done", "first_token"), "length")
                zero = trace_rs_span(RID[:36] + "-x", "0", ("scheduled",))
                body = json.dumps(trace_rs_body([full, zero]), separators=(",", ":")).encode()
                self.assertEqual(post(endpoint, body), (200, b'{"partialSuccess": {}}'))
                self.assertEqual(post(endpoint, b'{"resourceSpans": [', "application/json")[0], 400)
                self.assertEqual(post(endpoint, b'{"spans": []}')[0], 400)
                self.assertEqual(post(endpoint, b"\x0a\x02", "application/x-protobuf")[0], 415)
                self.assertEqual(post(endpoint.replace("/v1/traces", "/v1/metrics"), body)[0], 404)
                self.assertEqual(post(endpoint, b"", method="GET")[0], 405)
                self.assertEqual(post(endpoint, b"x" * 100001)[0], 413)
                lines = [json.loads(line) for line in out.read_text().splitlines()]
                self.assertEqual(len(lines), 2)
                self.assertEqual([row["span"] for row in lines], [full, zero])
                self.assertEqual({row["post"] for row in lines}, {1})
                self.assertEqual(lines[0]["resource"], {"service.name": "tokenspeed", "gen_ai.system": "tokenspeed",
                                                        "gen_ai.request.model": "deepseek-ai/DeepSeek-V4.1-Flash"})
                self.assertEqual(lines[0]["scope"], {"name": "tokenspeed"})
                self.assertTrue(lines[0]["peer"].startswith("127.0.0.1:"))
                state = json.loads(stats.read_text())
                self.assertEqual((state["posts"], state["spans"], state["written"]),
                                 (1, 2, len(out.read_bytes())))
                self.assertEqual(state["drops"], {"not-json": 1, "not-otlp": 1, "content-type": 1, "too-large": 1,
                                                  "path": 1, "method": 1})
                self.assertEqual(state["connection_errors"], {"idle": 0, "in-request": 0})
                self.assertEqual(state["bytes"], 2 * len(body) + len(b'{"resourceSpans": [') + len(b'{"spans": []}') + 2)
            finally:
                proc.send_signal(signal.SIGTERM)
                _, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, err)
            self.assertIn("stopped: 1 posts, 2 spans", err)
            state = json.loads(stats.read_text())
            self.assertEqual((state["stopped"], state["listening"], state["spans"]), (True, False, 2))
            done = subprocess.run([sys.executable, str(SINK), "summary", str(out), "--stats", str(stats), "--json"],
                                  capture_output=True, text=True, check=True)
            doc = json.loads(done.stdout)
            self.assertEqual((doc["spans"], doc["posts"], doc["distinct_rids"], doc["duplicate_rids"],
                              doc["start_time_zero"], doc["error_status"], doc["malformed"], doc["peers"]),
                             (2, 1, 2, 0, 1, 1, 0, 1))
            self.assertEqual(doc["events"], {"first_token+prefill_done+scheduled": 1, "scheduled": 1})
            self.assertEqual(doc["sink"]["drops"]["content-type"], 1)
            text = subprocess.run([sys.executable, str(SINK), "summary", str(out), "--stats", str(stats)],
                                  capture_output=True, text=True, check=True).stdout
            self.assertIn("2 spans in 1 posts from 1 peers; 2 rids, 0 duplicates", text)

    def test_a_reset_connection_is_counted_by_reason_and_not_traced_back(self) -> None:
        """The exporter's reset of its kept-alive connection after an answered POST is counted "idle" and its spans are
        kept; a reset in the middle of a body is counted "in-request" and writes nothing; neither prints a traceback."""
        def reset(sock: socket.socket) -> None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))  # close sends RST
            sock.close()

        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            out, stats = tmp / "otlp-traces.jsonl", tmp / "otlp-sink.json"
            proc = subprocess.Popen([sys.executable, str(SINK), "run", "--listen", "127.0.0.1:0", "--out", str(out),
                                     "--stats", str(stats)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                for _ in range(100):
                    if stats.is_file():
                        break
                    time.sleep(0.05)
                port = int(json.loads(stats.read_text())["listen"].rsplit(":", 1)[1])
                body = json.dumps(trace_rs_body([trace_rs_span(RID, "0", ("scheduled",))])).encode()
                head = (f"POST /v1/traces HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n").encode()
                for _ in range(3):  # answered, then reset while the server waits for the next request line
                    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
                    sock.sendall(head + body)
                    reply = b""
                    while b"partialSuccess" not in reply:
                        reply += sock.recv(4096)
                    self.assertTrue(reply.startswith(b"HTTP/1.1 200"))
                    reset(sock)
                sock = socket.create_connection(("127.0.0.1", port), timeout=10)  # reset half way through a body
                sock.sendall(head + body[:10])
                time.sleep(0.2)
                reset(sock)
                for _ in range(100):
                    state = json.loads(stats.read_text())
                    if sum(state["connection_errors"].values()) == 4:
                        break
                    time.sleep(0.05)
                self.assertEqual(state["connection_errors"], {"idle": 3, "in-request": 1})
                self.assertEqual((state["posts"], state["spans"]), (3, 3))
                self.assertEqual(len(out.read_text().splitlines()), 3)
            finally:
                proc.send_signal(signal.SIGTERM)
                _, err = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0, err)
            self.assertNotIn("Traceback", err)
            self.assertNotIn("ConnectionResetError", err)
            self.assertIn("connection errors idle 3, in-request 1", err)
            text = subprocess.run([sys.executable, str(SINK), "summary", str(out), "--stats", str(stats)],
                                  capture_output=True, text=True, check=True).stdout
            self.assertIn("; connection errors idle 3, in-request 1", text)

    def test_summary_counts_spans_without_a_rid_apart_from_the_rids(self) -> None:
        """Spans without gen_ai.response.id are spans_without_rid only: no distinct rid, no duplicate."""
        def line(post: int, rid: str | None) -> str:
            attributes = [] if rid is None else [{"key": "gen_ai.response.id", "value": {"stringValue": rid}}]
            return json.dumps({"received_ns": 1, "post": post, "peer": "127.0.0.1:1", "resource": {}, "scope": {},
                               "span": {"startTimeUnixNano": "5", "endTimeUnixNano": "9", "attributes": attributes,
                                        "events": []}}) + "\n"

        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "spans.jsonl"
            out.write_text(line(1, "a") + line(1, "a") + line(2, None) + line(2, None) + line(2, "b"))
            done = subprocess.run([sys.executable, str(SINK), "summary", str(out), "--json"],
                                  capture_output=True, text=True, check=True)
            doc = json.loads(done.stdout)
            self.assertEqual((doc["spans"], doc["posts"], doc["distinct_rids"], doc["duplicate_rids"],
                              doc["spans_without_rid"]), (5, 2, 2, 1, 2))

    def test_a_bad_listen_address_fails(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            bad = subprocess.run([sys.executable, str(SINK), "run", "--listen", "nohost", "--out", str(tmp / "o")],
                                 capture_output=True, text=True, timeout=30)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("expected HOST:PORT", bad.stderr)


if __name__ == "__main__":
    unittest.main()
