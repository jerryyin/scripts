"""Tests for hip_flag_defaults.py on a small shared library built with the host's C compiler, whose flag table has
CLR's layout: {name, &variable, type, isDefault} with hidden globals initialized to their defaults."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOL = Path(__file__).resolve().parent / "hip_flag_defaults.py"
hfd = SimpleNamespace(**runpy.run_path(str(TOOL)))
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")

SOURCE = r"""
#include <stdbool.h>
typedef struct { const char* name; void* value; int type; int is_default; } Flag;
bool FAKE_FORCE_DEV_KERNARG = true;
bool FAKE_ENABLE_P2P = false;
unsigned int FAKE_MAX_QUEUES = 4;
Flag flags_[] = {
  {"FAKE_FORCE_DEV_KERNARG", &FAKE_FORCE_DEV_KERNARG, 1, 1},
  {"FAKE_ENABLE_P2P", &FAKE_ENABLE_P2P, 1, 1},
  {"FAKE_MAX_QUEUES", &FAKE_MAX_QUEUES, 3, 1},
};
const char* mention = "FAKE_ABSENT";
"""


@unittest.skipUnless(CC and sys.platform.startswith("linux"), "needs a C compiler on Linux x86-64")
class FlagDefaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        src = Path(cls.tmp.name) / "flags.c"
        src.write_text(SOURCE)
        cls.lib = Path(cls.tmp.name) / "libflags.so"
        subprocess.run([CC, "-shared", "-fPIC", "-fvisibility=hidden", "-O0", "-o", str(cls.lib), str(src)], check=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_reads_initialized_and_zero_defaults(self) -> None:
        r = hfd.flag_defaults(str(self.lib), ["FAKE_FORCE_DEV_KERNARG", "FAKE_ENABLE_P2P", "FAKE_MAX_QUEUES",
                                              "FAKE_ABSENT"])
        f = r["flags"]
        self.assertEqual((f["FAKE_FORCE_DEV_KERNARG"]["as_bool"], f["FAKE_FORCE_DEV_KERNARG"]["type_code"]), (True, 1))
        self.assertEqual((f["FAKE_ENABLE_P2P"]["as_bool"], f["FAKE_ENABLE_P2P"]["is_default"]), (False, 1))
        self.assertEqual((f["FAKE_MAX_QUEUES"]["as_int32"], f["FAKE_MAX_QUEUES"]["type_code"]), (4, 3))
        self.assertEqual(f["FAKE_ABSENT"], {"status": "absent"})
        self.assertEqual(len(r["sha256"]), 64)

    def test_runs_copied_outside_the_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "hip_flag_defaults.py"
            shutil.copy(TOOL, copy)
            out = subprocess.run([sys.executable, str(copy), str(self.lib), "FAKE_FORCE_DEV_KERNARG", "--json"],
                                 capture_output=True, text=True, check=True, cwd=tmp)
            self.assertTrue(json.loads(out.stdout)["flags"]["FAKE_FORCE_DEV_KERNARG"]["as_bool"])
            missing = subprocess.run([sys.executable, str(copy), str(self.lib), "FAKE_ABSENT"],
                                     capture_output=True, text=True, cwd=tmp)
            self.assertEqual(missing.returncode, 1)
            self.assertIn("FAKE_ABSENT: absent", missing.stdout)


if __name__ == "__main__":
    unittest.main()
