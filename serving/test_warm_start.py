#!/usr/bin/env python3
"""Tests of warm-start.sh, the kernel-cache warm-up of a traced start (standard library unittest; no GPU, no server:
the toolkit's serving/server-job.sh and board/port-scan.py are stand-ins that record their calls, the server-job
stand-in adds Triton cache entries as a compiling start does). In this directory:

  python3 -m unittest test_warm_start.py

The emitted job's call (TOOLKIT_DIR=TK TK/serving/server-job.sh JOBS_DIR/warm.job JOBS_DIR/warm), the cache read
from the job's env file, the new entries by kernel name and the summary, the exit status (server-job.sh's),
--port-scan on the job's port from its emission record (a dropped port starts nothing, exit 3), --name, --dry-run
(nothing run or written) and the refusals.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "warm-start.sh"
# the server-job stand-in: records its call, adds the cache entries named in STANDIN_ENTRIES ("dir:kernel" words,
# kernel - for none) under STANDIN_KT, exits $SJ_RC
SERVER_JOB = r'''#!/bin/bash
echo "server-job TOOLKIT_DIR=$TOOLKIT_DIR HIP=${HIP_VISIBLE_DEVICES:-} $*" >> "$STANDIN_LOG"
for e in ${STANDIN_ENTRIES:-}; do
  mkdir -p "$STANDIN_KT/${e%%:*}"
  [[ ${e#*:} == - ]] || echo '{}' > "$STANDIN_KT/${e%%:*}/__grp__${e#*:}.json"
done
exit ${SJ_RC:-0}
'''
RECORDER = '#!/bin/bash\necho "{name} $*" >> "$STANDIN_LOG"\nexit ${{{rc}:-0}}\n'


class WarmStartTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        r = self.root = Path(self.tmp.name).resolve()
        self.tk = r / "tk"
        sj = self.tk / "serving/server-job.sh"
        sj.parent.mkdir(parents=True)
        sj.write_text(SERVER_JOB)
        sj.chmod(0o755)
        self.sj = sj
        self.kt = r / "kernels/triton"
        (self.kt / "old").mkdir(parents=True)
        past = time.time() - 3600
        os.utime(self.kt / "old", (past, past))
        self.j = r / "warm-jobs"
        self.j.mkdir()
        self.emit(self.j, "warm", 25180)
        self.out, self.log = r / "rec/warm", r / "calls.txt"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def emit(self, j: Path, name: str, port: int, kt: Path | None = None) -> None:
        """emit.sh's three files of a job, as far as warm-start.sh reads them."""
        (j / f"{name}.job").write_text("")
        (j / f"{name}.env").write_text(
            f"export TS_BIN=/stub/ts\nexport TRITON_CACHE_DIR={kt or self.kt} AMD_COMGR_CACHE_DIR=/stub/comgr\n"
            "_d=$(date -u -d '+120 minutes' +%s)\nexport SERVING_DEADLINE_UTC=$(date -u -d @$_d +%FT%TZ)\n")
        (j / f"{name}.emit.json").write_text(json.dumps({"server_port": port, "selected_clients": ["smoke"]}))

    def run_tool(self, *args, sj_rc=0, entries="", extra_env=None, opts=None):
        env = dict(os.environ, STANDIN_LOG=str(self.log), STANDIN_KT=str(self.kt), STANDIN_ENTRIES=entries,
                   SJ_RC=str(sj_rc), HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
        for k in ("TOOLKIT", "TRITON_CACHE_DIR", "WARM_START_PORT_SCAN"):
            env.pop(k, None)
        if extra_env:
            env.update(extra_env)
        if opts is None:
            opts = ["--toolkit", str(self.tk), "--out", str(self.out)]
        return subprocess.run(["bash", str(TOOL), *opts, *args], capture_output=True, text=True, env=env)

    def test_start_records_and_status(self) -> None:
        entries = "a1:MegaMoEStage12Combine a2:MegaMoEStage12Combine b1:gluon_mm_mxfp8_decode_gfx950 c1:-"
        done = self.run_tool(str(self.j), entries=entries)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.log.read_text().splitlines(),
                         [f"server-job TOOLKIT_DIR={self.tk} HIP=0,1,2,3,4,5,6,7 {self.j}/warm.job {self.j}/warm"])
        self.assertTrue((self.out / "cache-marker").is_file())
        rows = (self.out / "new-entries.txt").read_text().splitlines()
        self.assertEqual(sorted(x.split()[1] for x in rows), [str(self.kt / d) for d in ("a1", "a2", "b1", "c1")])
        self.assertTrue(all(re.match(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d", x) for x in rows))
        named = (self.out / "new-entries-named.txt").read_text().splitlines()
        self.assertEqual(sorted(x.split()[1] for x in named),
                         ["?", "MegaMoEStage12Combine", "MegaMoEStage12Combine", "gluon_mm_mxfp8_decode_gfx950"])
        summary = (self.out / "warm-summary.txt").read_text().splitlines()
        self.assertRegex(summary[0], r"^warm start rc=0 begin \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z end "
                                     r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z wall \d+\.\d s; cache dirs before 1 after 5; new 4$")
        self.assertEqual([x.split() for x in summary[1:]],
                         [["2", "MegaMoEStage12Combine"], ["1", "?"], ["1", "gluon_mm_mxfp8_decode_gfx950"]])
        self.assertEqual(done.stdout, (self.out / "warm-summary.txt").read_text())
        # a failed start: its status, the records of what it compiled
        self.log.unlink()
        done = self.run_tool(str(self.j), sj_rc=5, entries="d1:_block_step_kernel")
        self.assertEqual(done.returncode, 5, done.stderr)
        summary = (self.out / "warm-summary.txt").read_text().splitlines()
        self.assertIn("warm start rc=5 ", summary[0])
        self.assertTrue(summary[0].endswith("cache dirs before 5 after 6; new 1"), summary[0])
        # a cache directory that does not exist yet: counted 0 before
        self.log.unlink()
        j2 = self.root / "j2"
        j2.mkdir()
        self.emit(j2, "w2", 24180, kt=self.root / "fresh/triton")
        done = self.run_tool("--name", "w2", str(j2), extra_env={"STANDIN_KT": str(self.root / "fresh/triton")},
                             entries="e1:x")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"{j2}/w2.job {j2}/w2", self.log.read_text())
        self.assertTrue((self.out / "warm-summary.txt").read_text().splitlines()[0]
                        .endswith("cache dirs before 0 after 1; new 1"))

    def test_port_scan(self) -> None:
        scan = self.root / "scan.sh"
        scan.write_text(RECORDER.format(name="port-scan", rc="SCAN_RC"))
        opts = ["--toolkit", str(self.tk), "--out", str(self.out), "--port-scan"]
        done = self.run_tool(str(self.j), opts=opts, extra_env={"WARM_START_PORT_SCAN": f"bash {scan}"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([x.split()[0:3] for x in self.log.read_text().splitlines()],
                         [["port-scan", "--block", "25180"], ["server-job", f"TOOLKIT_DIR={self.tk}", "HIP=0,1,2,3,4,5,6,7"]])
        self.assertTrue((self.out / "port-scan.txt").is_file())
        self.log.unlink()
        done = self.run_tool(str(self.j), opts=opts, extra_env={"WARM_START_PORT_SCAN": f"bash {scan}", "SCAN_RC": "1"})
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertEqual(self.log.read_text().splitlines(), ["port-scan --block 25180"])
        self.assertIn("port block 25180 not clean: no warm start", done.stdout)

    def test_dry_run_and_refusals(self) -> None:
        done = self.run_tool("--dry-run", "--port-scan", str(self.j))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(), [
            f"port scan: python3 {self.tk}/board/port-scan.py --block 25180 > {self.out}/port-scan.txt (a dropped port: exit 3, no start)",
            f"warm start: TOOLKIT_DIR={self.tk} {self.sj} {self.j}/warm.job {self.j}/warm > (stdout); port 25180",
            f"  new cache entries: directories of {self.kt} newer than {self.out}/cache-marker -> {self.out}/new-entries.txt, "
            f"{self.out}/new-entries-named.txt, {self.out}/warm-summary.txt",
            "exit: server-job.sh's status"])
        self.assertFalse(self.log.exists())
        self.assertFalse(self.out.exists())
        (self.root / "noenv").mkdir()
        self.emit(self.root / "noenv", "warm", 25180)
        (self.root / "noenv/warm.env").write_text("export TS_BIN=/stub/ts\n")
        for args, opts, why in (
                ((str(self.root / "none"),), None, "no "),
                ((str(self.root / "noenv"),), None, "exports no TRITON_CACHE_DIR"),
                ((str(self.j),), ["--out", str(self.out)], "warm-start.sh [--dry-run]"),
                ((str(self.j),), ["--toolkit", str(self.tk)], "warm-start.sh [--dry-run]"),
                ((str(self.j),), ["--toolkit", str(self.root), "--out", str(self.out)], "serving/server-job.sh"),
                ((str(self.j),), ["--toolkit", str(self.tk), "--out", str(self.out), "--name", "a b"], "not a job name"),
                ((str(self.j),), ["--toolkit", str(self.tk), "--out", str(self.out), "--bogus", "1"], "unknown option --bogus")):
            with self.subTest(why=why):
                done = self.run_tool(*args, opts=opts)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn(why, done.stderr)
                self.assertFalse(self.log.exists())
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
