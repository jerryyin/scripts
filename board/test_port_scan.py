#!/usr/bin/env python3
"""Tests of port-scan.py (standard library unittest; loopback only, no other network). In this directory:

  python3 -m unittest test_port_scan.py

A free loopback port connects and is not dropped; a port another socket listens on is in use, not judged; a connect
that times out is dropped and any other connect error listed apart (a stand-in connect, as no port of a test host is
known to drop); --block HTTP asks HTTP - 90 to HTTP + 1000; exit 0 without a dropped port, 1 with one, 2 on a usage
error; --json writes the result."""
import contextlib
import importlib.util
import io
import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "port-scan.py"
spec = importlib.util.spec_from_file_location("port_scan", TOOL)
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class PortScanTest(unittest.TestCase):
    def test_block_is_the_servers_ports(self):
        b = ps.block(28480)
        self.assertEqual((b[0], b[-1], len(b)), (28390, 29480, 1091))

    def test_free_port_connects_on_loopback(self):
        p = free_port()
        r = ps.scan([p])
        self.assertEqual((r["checked"], r["dropped"], r["in_use"], r["error"]), (1, [], [], {}))

    def test_port_in_use_is_not_judged(self):
        held = socket.socket()
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        try:
            p = held.getsockname()[1]
            r = ps.scan([p])
            self.assertEqual((r["checked"], r["in_use"], r["dropped"]), (0, [p], []))
        finally:
            held.close()

    def test_timeout_is_dropped_and_other_errors_apart(self):
        a, b, c = free_port(), free_port(), free_port()

        def connect(host, port, timeout):
            if port == a:
                raise socket.timeout("timed out")
            if port == b:
                raise ConnectionRefusedError(111, "refused")
            ps._connect(host, port, timeout)
        r = ps.scan(sorted({a, b, c}), connect=connect)
        self.assertEqual(r["dropped"], [a])
        self.assertEqual(list(r["error"]), [b])
        self.assertIn("ConnectionRefusedError", r["error"][b])

    def test_cli_exit_status_and_json(self):
        p = free_port()
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "scan.json"
            done = subprocess.run([sys.executable, str(TOOL), "--ports", str(p), "--json", str(out)],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("timed-out ports []", done.stdout)
            rec = json.loads(out.read_text())
            self.assertEqual((rec["asked"], rec["dropped"], rec["checked"]), ([p, p, 1], [], 1))
        orig = ps._connect
        ps._connect = lambda host, port, timeout: (_ for _ in ()).throw(socket.timeout("timed out"))
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(ps.main(["--ports", str(p)]), 1)
            self.assertIn(f"timed-out ports [{p}]", buf.getvalue())
        finally:
            ps._connect = orig
        for bad in (["1", "2", "3"], ["5", "4"], ["--block", "65000"], ["--ports", "x"], []):
            with self.subTest(bad=bad):
                done = subprocess.run([sys.executable, str(TOOL), *bad], capture_output=True, text=True)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
