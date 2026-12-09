"""otlp_sink.py: a span posted in the shape TokenSpeed's exporter sends (ts-control/src/trace.rs otlp_request and span
at 7a4ac5058ec817770c60c446fbb844bb7de45dbd: one ExportTraceServiceRequest of OTLP/HTTP JSON, 64-bit integers as
strings, attributes as typed values) is written and counted, what is not OTLP JSON is counted as a drop and not
written, SIGTERM stops it cleanly, and summary reports the file; join (with --parts and --wait) against a log and an
AIPerf export. No GPU, no network beyond 127.0.0.1."""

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

    def test_join_against_the_log_and_aiperf_records(self) -> None:
        """join on spans of trace.rs's shape, a server log of ts-control's request lines (ANSI-coloured as the server
        writes them) and an AIPerf export: rid sets, fields, the unjoined spans by reason, the unjoined record, the
        event order, TTFT/ITL/end against AIPerf per phase and the DP rank a log line names."""
        uid = lambda n: f"{n:08x}-1111-4222-8333-444455556666"  # noqa: E731 - an AIPerf x_request_id
        suffix = "-01a24417-7cd6-70f8-b74c-2bfc090f0c25"  # the gateway's uuidv7
        events = ("scheduled", "prefill_done", "first_token")
        prof, warm, cancel, late = uid(1) + suffix, uid(2) + suffix, uid(3) + suffix, uid(4) + suffix
        smoke = "cmpl-fPRj7zw63IByHeBkZU7vzq0v" + suffix
        spans = [trace_rs_span(prof, "0", events, "length"), trace_rs_span(warm, "0", events, "length"),
                 trace_rs_span(smoke, "0", events, "length"), trace_rs_span(cancel, "0", events, "abort"),
                 trace_rs_span(late, "0", events, "length")]
        spans[4]["events"][0]["timeUnixNano"] = "1800000001050000000"  # scheduled after prefill_done
        c = lambda code, text: f"\x1b[{code}m{text}\x1b[0m"  # noqa: E731

        def request_line(event: str, rid: str, rank: int | None = None, cached: int = 107520) -> str:
            fields = (f" {c(3, 'rid')}{c(2, '=')}\"{rid}\" {c(3, 'role')}{c(2, '=')}Plain"
                      + (f" {c(3, 'dp_rank')}{c(2, '=')}{rank}" if rank is not None else ""))
            fields += (f" {c(3, 'input_tokens')}{c(2, '=')}113222 {c(3, 'max_new_tokens')}{c(2, '=')}512"
                       if event == "accepted" else
                       f" {c(3, 'prompt_tokens')}{c(2, '=')}113222 {c(3, 'completion_tokens')}{c(2, '=')}512 "
                       f"{c(3, 'finish_reason')}{c(2, '=')}\"length\" {c(3, 'cached_tokens')}{c(2, '=')}{cached}")
            return (f"[ts] {c(2, '2027-01-15T08:00:02.500000Z')} {c(32, ' INFO')} {c(2, 'ts_control::output')}: "
                    f"event=ts_request_{event}{fields}\n")

        log = "".join(request_line("accepted", r) for r in (prof, warm, smoke, cancel, late))
        log += request_line("finished", prof, rank=1) + request_line("finished", warm, cached=0)
        log += "".join(request_line("finished", r) for r in (smoke, cancel, late))
        log += request_line("finished", uid(9) + suffix)  # a request the sink never received
        log += "[ts] 2027-01-15T08:00:02.6Z  INFO ts_control::batch_log: Decode batch. #dp-rank: 1, #running-req: 1\n"
        first_token_ns, end_ns = 1800000001100000000, 1800000002500000000

        def record(rid: str, phase: str, start_ns: int, ttft_ms: float, itl_ms: float | None) -> str:
            metrics = {"time_to_first_token": {"value": ttft_ms, "unit": "ms"},
                       "input_sequence_length": {"value": 113222, "unit": "tokens"},
                       "output_sequence_length": {"value": 512, "unit": "tokens"},
                       "usage_prompt_cache_read_tokens": {"value": 107520, "unit": "tokens"}}
            if itl_ms is not None:
                metrics["inter_token_latency"] = {"value": itl_ms, "unit": "ms"}
            return json.dumps({"metadata": {"x_request_id": rid, "benchmark_phase": phase,
                                            "request_start_ns": start_ns, "request_end_ns": end_ns + 1_000_000},
                               "metrics": metrics}) + "\n"

        export = (record(prof[:36], "profiling", first_token_ns - 2_000_000_000, 2000.75, 1400.0 / 511 - 0.25)
                  + record(warm[:36], "warmup", first_token_ns - 1_000_000_000, 1000.5, None)
                  + record(late[:36], "profiling", first_token_ns - 1_500_000_000, 1500.25, 1400.0 / 511 + 0.25)
                  + record(uid(7), "profiling", first_token_ns - 2_000_000_000, 2000.0, 1.0))  # no span
        with tempfile.TemporaryDirectory() as name:
            point = Path(name)
            (point / "aiperf").mkdir()
            (point / "otlp-traces.jsonl").write_text("".join(
                json.dumps({"received_ns": end_ns + 100_000_000, "post": i + 1, "peer": "127.0.0.1:1",
                            "resource": {}, "scope": {"name": "tokenspeed"}, "span": sp}) + "\n"
                for i, sp in enumerate(spans)))
            (point / "server.stderr.log").write_text(log)
            (point / "aiperf" / "profile_export.jsonl").write_text(export)
            done = subprocess.run([sys.executable, str(SINK), "join", "--point", str(point), "--json"],
                                  capture_output=True, text=True, check=True)
            doc = json.loads(done.stdout)
            self.assertEqual((doc["spans"]["n"], doc["spans"]["finish_reasons"]), (5, {"abort": 1, "length": 4}))
            self.assertEqual((doc["event_order"]["violations"], doc["event_order"]["examples"]), (1, [late]))
            lg = doc["log"]
            self.assertEqual((lg["sets_equal"], lg["both"], lg["spans_only"], lg["log_only"], lg["accepted_rids"],
                              lg["accepted_not_finished"], lg["examples"]["log_only"]),
                             (False, 5, 0, 1, 5, 0, [uid(9) + suffix]))
            self.assertEqual(lg["fields_equal"], {"prompt_tokens": {"equal": 5, "compared": 5},
                                                  "completion_tokens": {"equal": 5, "compared": 5},
                                                  "cached_tokens": {"equal": 4, "compared": 5},
                                                  "finish_reason": {"equal": 4, "compared": 5}})
            self.assertEqual(doc["rank"], {"source": "log", "spans_with_rank": 1, "by_rank": {"1": 1}})
            ap = doc["aiperf"]
            self.assertEqual((ap["records"], ap["joined"], ap["unjoined_records"], ap["unjoined_record_examples"]),
                             ({"profiling": 3, "warmup": 1}, {"profiling": 2, "warmup": 1},
                              {"profiling": 1, "warmup": 0}, {"profiling": [uid(7)]}))
            self.assertEqual(ap["unjoined_spans"], {"smoke": 1, "cancelled": 1, "other": 0})
            self.assertEqual(ap["unjoined_span_examples"], {"cancelled": [cancel], "smoke": [smoke]})
            t = ap["timing_ms"]["profiling"]
            self.assertAlmostEqual(t["ttft_ms"]["median"], -0.5, places=6)  # -0.75 and -0.25
            self.assertAlmostEqual(t["ttft_ms"]["p10"], -0.7, places=6)
            self.assertAlmostEqual(t["itl_ms"]["median"], 0.0, places=6)  # +0.25 and -0.25
            self.assertAlmostEqual(t["end_ms"]["median"], 1.0, places=6)
            self.assertAlmostEqual(t["scheduled_after_start_ms"]["median"], 1425.0, places=3)  # 1,400 and 1,450 (late)
            self.assertEqual(ap["timing_ms"]["warmup"]["ttft_ms"]["n"], 1)
            self.assertNotIn("itl_ms", {k for k, v in ap["timing_ms"]["warmup"].items() if v["n"]})
            self.assertEqual(ap["tokens_equal"]["profiling"]["cached"], {"equal": 2, "compared": 2})
            text = subprocess.run([sys.executable, str(SINK), "join", "--point", str(point)],
                                  capture_output=True, text=True, check=True).stdout
            self.assertIn("| span rids = log ts_request_finished rids | NOT equal: 5 both, 0 spans only, 1 log only", text)
            self.assertIn("| attention-DP rank of each request | from the log for 1 spans: rank 1 1 |", text)
            self.assertIn("| spans no AIPerf record joins | smoke 1, cancelled 1, other 0;", text)
            self.assertIn("| profiling: span first_token - AIPerf start - AIPerf TTFT (ms) | median -0.50 [p10 -0.70, "
                          "p90 -0.30] (n 2) |", text)
            self.assertNotIn("queue_ms", t)  # the parts only with --parts
            parted = json.loads(subprocess.run([sys.executable, str(SINK), "join", "--point", str(point), "--json",
                                                "--parts"], capture_output=True, text=True, check=True).stdout)
            pt = parted["aiperf"]["timing_ms"]["profiling"]
            self.assertEqual({k: pt[k]["n"] for k in ("queue_ms", "prefill_ms", "first_token_ms", "decode_ms")},
                             {"queue_ms": 2, "prefill_ms": 2, "first_token_ms": 2, "decode_ms": 2})
            self.assertAlmostEqual(pt["decode_ms"]["median"], 1400.0, places=3)  # first_token to the span's end
            self.assertEqual(pt["queue_ms"], t["scheduled_after_start_ms"])
            self.assertEqual({k: v for k, v in pt.items() if k in t}, t)  # the rest unchanged
            waited = json.loads(subprocess.run([sys.executable, str(SINK), "join", "--point", str(point), "--json",
                                                "--wait", "--threshold", "5000"],
                                               capture_output=True, text=True, check=True).stdout)
            self.assertEqual({k: v for k, v in waited["aiperf"].items() if k != "wait"}, doc["aiperf"])  # unchanged
            wt = waited["aiperf"]["wait"]["phases"]["profiling"]
            # prof: start 2.0 s before first_token, scheduled 0.6 s before it; late: 1.5 s and scheduled 0.05 s before
            self.assertEqual((wt["queue_ms"]["n"], wt["first_token_ms"]["n"]), (2, 2))
            self.assertAlmostEqual(wt["queue_ms"]["median"], 1425.0, places=3)
            self.assertAlmostEqual(wt["queue_ms"]["p99"], 1449.5, places=3)
            self.assertAlmostEqual(wt["first_token_ms"]["median"], 1750.0, places=3)
            self.assertAlmostEqual(wt["first_token_ms"]["p99"], 1995.0, places=3)
            self.assertEqual((wt["computed_prompt_tokens"]["median"], wt["requests_computed_above_threshold"]),
                             (113222 - 107520, 2))  # 5,702 computed tokens each, above 5,000
            self.assertEqual(waited["aiperf"]["wait"]["phases"]["warmup"]["queue_ms"]["n"], 1)
            text = subprocess.run([sys.executable, str(SINK), "join", "--point", str(point), "--wait", "--threshold",
                                   "8192"], capture_output=True, text=True, check=True).stdout
            self.assertIn("| profiling: wait: queue, AIPerf start to scheduled (ms) | median 1425.00, p90 1445.00, p99 "
                          "1449.50 [mean 1425.00, p10 1405.00] (n 2) |", text)
            self.assertIn("| profiling: requests with computed prompt tokens > 8192 | 0 of 2 |", text)
            refused = subprocess.run([sys.executable, str(SINK), "join", "--point", str(point), "--threshold", "8192"],
                                     capture_output=True, text=True)
            self.assertEqual(refused.returncode, 2)
            self.assertIn("--threshold T needs --wait", refused.stderr)
            (point / "server.stderr.log").write_text(log.replace(f" {c(3, 'dp_rank')}{c(2, '=')}1", ""))
            norank = json.loads(subprocess.run([sys.executable, str(SINK), "join", str(point / "otlp-traces.jsonl"),
                                                "--log", str(point / "server.stderr.log"), "--json"],
                                               capture_output=True, text=True, check=True).stdout)
            self.assertIsNone(norank["rank"]["source"])
            self.assertNotIn("aiperf", norank)

    def test_a_bad_listen_address_fails(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            bad = subprocess.run([sys.executable, str(SINK), "run", "--listen", "nohost", "--out", str(tmp / "o")],
                                 capture_output=True, text=True, timeout=30)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("expected HOST:PORT", bad.stderr)


if __name__ == "__main__":
    unittest.main()
