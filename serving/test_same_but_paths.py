#!/usr/bin/env python3
"""Tests for same_but_paths.py (standard library unittest; no network, no GPU). In this directory:

  python3 -m unittest test_same_but_paths.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "same_but_paths.py"


def output_dir(root: Path, side: str, tput: float = 49.17) -> Path:
    """A reference_table.py-shaped output directory whose input locations all lie under root/side."""
    base = root / side
    out = base / "out"
    (out / "sub").mkdir(parents=True)
    table, tree = f"{base}/ref/table.json", f"{base}/toolkit"
    reps = [f"{base}/points/rep-{i}" for i in (1, 2)]
    positioning = {"reference": {"table": table, "output_tput_per_gpu": tput},
                   "rule": {"range_compare": f"{tree}/numerics/range_compare.py",
                            "admission_from": {"tree": tree}},
                   "repetitions": [{"dir": d, "output_tput_per_gpu": 50.0 + i} for i, d in enumerate(reps)]}
    (out / "positioning.json").write_text(json.dumps(positioning, indent=1) + "\n")
    (out / "positioning.md").write_text(
        f"Reference {table}: {tput} tok/s/GPU\nRule {tree}/numerics/range_compare.py, admission from {tree}\n"
        + "".join(f"- {d}\n" for d in reps))
    case = {"replayed_from": f"{base}/responses.json.gz",
            "binding": {"clone": f"{base}/clone", "inferencex": f"{base}/inferencex"},
            "rows": [{"id": 448426, "output_tput_per_gpu": tput}]}
    (out / "table.json").write_text(json.dumps(case, indent=1) + "\n")
    (out / "sub" / "notes.txt").write_text(f"points {reps[0]}\n")
    (out / "sub" / "table.stdout").write_text(f"not compared: {base}\n")
    (base / "run.stdout").write_text(f"read {table} and {base}/responses.json.gz\n")
    return out


def run(*args: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


class SameButPaths(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.rec = output_dir(self.root, "recorded")

    def tearDown(self):
        self._tmp.cleanup()

    def test_equal_but_paths_is_same(self):
        mine = output_dir(self.root, "replayed-elsewhere")
        p = run(mine, self.rec)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        lines = p.stdout.splitlines()
        self.assertEqual([ln.split()[:2] for ln in lines],
                         [["same", "positioning.json"], ["same", "positioning.md"], ["same", "sub/notes.txt"],
                          ["same", "table.json"]])

    def test_stdout_pair_is_compared(self):
        mine = output_dir(self.root, "replayed-elsewhere")
        p = run(mine, self.rec, mine.parent / "run.stdout", self.rec.parent / "run.stdout")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.splitlines()[-1].split()[:2], ["same", "run.stdout"])

    def test_one_changed_number_is_different(self):
        mine = output_dir(self.root, "replayed-elsewhere", tput=49.18)
        p = run(mine, self.rec)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("DIFFERENT positioning.json", p.stdout)
        self.assertIn("DIFFERENT table.json", p.stdout)

    def test_missing_file_is_different(self):
        mine = output_dir(self.root, "replayed-elsewhere")
        (mine / "positioning.md").unlink()
        p = run(mine, self.rec)
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("DIFFERENT positioning.md", p.stdout)
        self.assertIn("same positioning.json", p.stdout)

    def test_one_stdout_file_alone_is_refused(self):
        mine = output_dir(self.root, "replayed-elsewhere")
        p = run(mine, self.rec, mine.parent / "run.stdout")
        self.assertEqual(p.returncode, 2)
        self.assertIn("given together", p.stderr)


if __name__ == "__main__":
    unittest.main()
