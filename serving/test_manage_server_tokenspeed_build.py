"""manage_server.py run's tokenspeed_build: the stamp tokenspeed/install.sh writes beside the compiled TokenSpeed
packages (their metadata names no commit; round 0012's r12-smoke could only infer the build commit), read through
the interpreter TS_BIN's #! line names. No GPU, no server. AMD_TRACKING_ROOT names the amd-tracking checkout
manage_server.py needs; without it every test is skipped.
"""

from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMD = os.environ.get("AMD_TRACKING_ROOT")


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class TokenSpeedBuildTest(unittest.TestCase):
    def setUp(self) -> None:
        spec = importlib.util.spec_from_file_location("manage_server_port", HERE / "manage_server.py")
        self.m = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(self.m)

    def ts_bin(self, tmp: Path, purelib: Path) -> Path:
        """A ts launcher whose #! interpreter prints `purelib` as its sysconfig purelib."""
        python = tmp / "python"
        python.write_text(f"#!/bin/sh\necho {purelib}\n")
        python.chmod(0o755)
        ts = tmp / "ts"
        ts.write_text(f"#!{python}\nimport sys\n")
        return ts

    def test_reads_the_stamp_of_ts_bins_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            purelib = tmp / "site"
            purelib.mkdir()
            ts = self.ts_bin(tmp, purelib)
            missing = self.m.installed_tokenspeed_build(str(ts))
            self.assertEqual(missing["stamp"], str(purelib / "tokenspeed-build.json"))
            self.assertIn("no stamp", missing["reason"])
            (purelib / "tokenspeed-build.json").write_text(json.dumps(
                {"schema_version": 1, "head": "a" * 40, "compiled": ["tokenspeed-scheduler"], "compiled_changes": []}))
            build = self.m.installed_tokenspeed_build(str(ts))
        self.assertEqual((build["ts_bin"], build["head"], build["compiled_changes"]), (str(ts), "a" * 40, []))
        self.assertNotIn("reason", build)

    def test_no_ts_bin_or_no_interpreter_line(self) -> None:
        self.assertIsNone(self.m.installed_tokenspeed_build(None))
        with tempfile.TemporaryDirectory() as name:
            plain = Path(name) / "ts"
            plain.write_bytes(b"\x7fELF")
            self.assertIn("no #! line", self.m.installed_tokenspeed_build(str(plain))["reason"])
            self.assertIn("not readable", self.m.installed_tokenspeed_build(str(Path(name) / "absent"))["reason"])


if __name__ == "__main__":
    unittest.main()
