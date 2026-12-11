"""serving/server_profile.py: the two control calls against a stand-in HTTP server, and an unreachable server
recorded rather than raised. No GPU, no engine."""

from __future__ import annotations

import http.server
import json
import os
import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_profile  # noqa: E402


def serve(start_status: int = 200):
    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            calls.append((self.path, body))
            if self.path == "/stop_profile":
                Path(calls[0][1]["output_dir"], "p-DP0.expert-load.pt").write_bytes(b"x")
            self.send_response(start_status if self.path == "/start_profile" else 200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


def test_start_and_stop_post_the_profile_and_list_its_files(tmp_path) -> None:
    srv, calls = serve()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        out = tmp_path / "prof" / "hour"
        start = server_profile.start(url, "EXPERT_LOAD, ,CPU", str(out))
        stop = server_profile.stop(url, str(out))
    finally:
        srv.shutdown()
    assert calls == [("/start_profile", {"activities": ["EXPERT_LOAD", "CPU"], "output_dir": str(out)}),
                     ("/stop_profile", {})]
    assert (start["ok"], start["status"], start["activities"], start["output_dir"]) == (
        True, 200, ["EXPERT_LOAD", "CPU"], str(out))
    assert start["requested_at"] <= start["answered_at"] and start["response"] == '{"ok": true}'
    assert (stop["ok"], stop["files"], stop["call"]) == (True, ["p-DP0.expert-load.pt"], "/stop_profile")


def test_a_refused_start_and_an_unreachable_stop_are_records(tmp_path) -> None:
    srv, _ = serve(start_status=400)
    try:
        start = server_profile.start(f"http://127.0.0.1:{srv.server_address[1]}", ["EXPERT_LOAD"], str(tmp_path))
    finally:
        srv.shutdown()
    assert (start["ok"], start["status"]) == (False, 400)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    stop = server_profile.stop(f"http://127.0.0.1:{port}", str(tmp_path / "none"), timeout=5)
    assert (stop["ok"], stop["status"], stop["files"]) == (False, None, [])
    assert stop["response"].startswith("ConnectionRefusedError")
    assert os.path.isdir(tmp_path)


def test_a_gateway_partial_success_of_duplicate_calls_is_ok(tmp_path) -> None:
    """PARTIAL_RULE (r2-place-rec): smg's fan-out over 8 DP workers answers 206 with 1 success and 7 duplicates."""
    def gateway(call: str, duplicate: str, errors: list[str] | None = None) -> dict:
        failed = [{"worker": f"ipc:///s/ts-serve-1@{i}", "error": f"{call[1:]} failed for worker ipc:///s/ts-serve-1@{i}: "
                   + (errors[i - 2] if errors else " | ".join([duplicate] * 8))} for i in range(2, 9)]
        body = {"status": "partial_success", "message": f"Profile x: 1 succeeded, {len(failed)} failed",
                "workers_profiled": 1, "total_workers": 8, "successful": ["ipc:///s/ts-serve-1@1"], "failed": failed}
        return {"call": call, "status": 206, "response": json.dumps(body)}
    start = gateway("/start_profile", "Profiling is already in progress. Call /stop_profile first.")
    assert server_profile.call_ok(start) and start["partial"] is True
    stop = gateway("/stop_profile", "Profiling is not in progress. Call /start_profile first.")
    assert server_profile.call_ok(stop) and stop["partial"] is True
    # another failure, no success, a cut body or another status is not ok
    other = gateway("/start_profile", "", errors=["CUDA error"] * 7)
    assert not server_profile.call_ok(other) and "partial" not in other
    none = gateway("/stop_profile", "Profiling is not in progress.")
    none["response"] = none["response"].replace('"successful": ["ipc:///s/ts-serve-1@1"]', '"successful": []')
    assert not server_profile.call_ok(none)
    cut = gateway("/start_profile", "Profiling is already in progress.")
    cut["response"] = cut["response"][:100]
    assert not server_profile.call_ok(cut)
    assert server_profile.call_ok({"call": "/stop_profile", "status": 200, "response": "{}"})
    assert not server_profile.call_ok({"call": "/stop_profile", "status": 500, "response": "{}"})
    assert not server_profile.call_ok({"call": "/stop_profile", "status": None, "response": "ConnectionRefusedError"})


def test_start_and_stop_through_a_partial_success_gateway(tmp_path) -> None:
    """start() and stop() against a stand-in that answers 206 with duplicate failures: both ok, partial."""
    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            calls.append((self.path, body))
            dup = "already in progress" if self.path == "/start_profile" else "not in progress"
            if self.path == "/stop_profile":
                Path(calls[0][1]["output_dir"], "p-DP0.expert-load.pt").write_bytes(b"x")
            self.send_response(206)
            self.end_headers()
            # the gateway's body for 8 DP workers (each failure repeats the message for 8 ranks) is ~13 KB,
            # longer than the record keeps: the call is judged on the whole body
            failed = [{"worker": f"w@{i}", "error": " | ".join([f"Profiling is {dup}. Call it first."] * 8)}
                      for i in range(2, 9)] * 8
            self.wfile.write(json.dumps({"status": "partial_success", "successful": ["w@1"],
                                         "failed": failed}).encode())

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        start = server_profile.start(url, "EXPERT_LOAD", str(tmp_path / "p"))
        stop = server_profile.stop(url, str(tmp_path / "p"))
    finally:
        srv.shutdown()
    assert start["ok"] and start["partial"] and stop["ok"] and stop["partial"]
    assert stop["files"] == ["p-DP0.expert-load.pt"]
    assert stop["response_bytes"] > server_profile.RECORD_BODY_BYTES == len(stop["response"])
