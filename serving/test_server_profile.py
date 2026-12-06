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
