#!/usr/bin/env python3
"""No-GPU tests of screen-lane.sh (standard library unittest). In this directory:

  python3 -m unittest test_screen_lane.py

Lane: one lease per JOB, each JOB under a fake locked-job.sh (leases nothing, writes the record's gpus file)
and a fake serving/server-job.sh in the --toolkit tree, with fake gpu-lease and amd-smi snapshot commands (SCREEN_LANE_GPU_LEASE,
SCREEN_LANE_AMD_SMI) and a scratch git repository for --require-head.

InLease: --in-lease, the lane run inside the caller's one lease. Every fake records its calls in one file: the
locked-job.sh (given as SCREEN_LANE_LOCKED_JOB, and first on PATH) and gpu-lease `run` must never be called (a nested
lease); the fake server-job.sh records whether $GPU_LEASE_GRACE_FILE exists when it starts and removes it when it ends;
the fake amd-smi records whether it exists at each snapshot and removes it at the before-snapshot. So a job that saw
no grace file, or an after-snapshot that saw none, is a missing touch before or after that job. Stub gpu-lease,
amd-smi and locked-job.sh lead PATH, so no host command runs. No lease, no GPU.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = HERE / "screen-lane.sh"


def _exe(path: Path, text: str) -> Path:
    """write an executable file (and its parent directories)"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


FAKE_LOCKED = """#!/usr/bin/env bash
# fake locked-job.sh REC CMD...: records the call and the lease variables, writes REC/gpus as leased-job.sh does
# (with GPU_LEASE_COUNT the "granted" set FAKE_GRANT, default 6,7) and runs CMD on that set (no lease)
set -euo pipefail
echo "locked-job.sh $*" >> "${FAKE_CALLS:-/dev/null}"
rec=$1; shift; mkdir -p "$rec"
echo "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-unset} GPU_LEASE_NAME=$GPU_LEASE_NAME TOOLKIT_DIR=$TOOLKIT_DIR" > "$rec/env.txt"
echo "GPU_LEASE_COUNT=${GPU_LEASE_COUNT-unset}" > "$rec/lease-env.txt"
if [ -n "${GPU_LEASE_COUNT:-}" ]; then export HIP_VISIBLE_DEVICES=${FAKE_GRANT:-6,7}; fi
echo "$HIP_VISIBLE_DEVICES" > "$rec/gpus"
exec "$@"
"""
# gpu-lease: records the call; `run` (a nested lease) fails
FAKE_LEASE = """#!/usr/bin/env bash
echo "gpu-lease $*" >> "${FAKE_CALLS:-/dev/null}"
[ "${1:-}" != run ] || exit 99
echo "fake gpu-lease $*"
"""
# amd-smi: records whether the grace file exists at this snapshot; removes it at a before-snapshot
FAKE_SMI = """#!/usr/bin/env bash
out=$(readlink "/proc/$$/fd/1" || true); g=${GPU_LEASE_GRACE_FILE:-}
state=no; if [ -n "$g" ] && [ -e "$g" ]; then state=yes; fi
echo "amd-smi $* $(basename "$out") grace=$state" >> "${FAKE_CALLS:-/dev/null}"
case $out in *-before.txt) if [ -n "$g" ]; then rm -f "$g"; fi ;; esac
echo "fake amd-smi $*"
"""
FAKE_SERVER_JOB = """#!/usr/bin/env bash
# fake server-job.sh JOB RUN: records the grace file and the GPU variables, runs the job as the real one does, removes
# the grace file and exits with the job's status
set -euo pipefail
mkdir -p "$2"; g=${GPU_LEASE_GRACE_FILE:-}
state=no; if [ -n "$g" ] && [ -e "$g" ]; then state=yes; fi
echo "server-job.sh $1 grace=$state HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES-unset} TOOLKIT_DIR=${TOOLKIT_DIR-unset}" \\
  >> "${FAKE_CALLS:-/dev/null}"
rc=0; bash "$1" || rc=$?; echo "job rc=$rc" > "$2.disk.log"
if [ -n "$g" ]; then rm -f "$g"; fi
exit "$rc"
"""


class _LaneCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.tmp.name)
        self.jobs = d / "jobs"
        self.jobs.mkdir()
        self.calls = d / "calls.txt"
        self.locked = _exe(d / "locked-job.sh", FAKE_LOCKED)
        self.amdt = d / "amdt"  # --amd-tracking: accepted, unused (the lane runs the toolkit's server-job.sh)
        self.toolkit = d / "toolkit"
        self.server_job = _exe(self.toolkit / "serving/server-job.sh", FAKE_SERVER_JOB)
        self.snap = {"SCREEN_LANE_GPU_LEASE": str(_exe(d / "gpu-lease", FAKE_LEASE)),
                     "SCREEN_LANE_AMD_SMI": str(_exe(d / "amd-smi", FAKE_SMI))}
        stub = d / "stub-bin"  # nothing of the host's: gpu-lease, amd-smi, locked-job.sh on PATH are the fakes
        for name, text in (("gpu-lease", FAKE_LEASE), ("amd-smi", FAKE_SMI), ("locked-job.sh", FAKE_LOCKED)):
            _exe(stub / name, text)
        self.path = f"{stub}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}"
        (self.jobs / "a.job").write_text("sleep 2; echo ran-a\n")
        (self.jobs / "b.job").write_text("echo ran-b; exit 3\n")
        (self.jobs / "c.job").write_text("echo ran-c\n")

    def tearDown(self):
        self.tmp.cleanup()

    def base_env(self) -> dict:
        drop = ("SCREEN_LANE_", "GPU_LEASE_", "HIP_VISIBLE_DEVICES", "SERVER_JOB_")
        e = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
        e.update(self.snap, PATH=self.path, FAKE_CALLS=str(self.calls))
        return e

    def events(self):
        """lane.log's lines without their UTC stamps"""
        return [line.split(" ", 1)[1] for line in (self.jobs / "lane.log").read_text().splitlines()]

    def call_lines(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def git_repo(self):
        repo = self.d / "repo"
        repo.mkdir()
        g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(g + ["init", "-q"], check=True)
        (repo / "f").write_text("x\n")
        subprocess.run(g + ["add", "f"], check=True)
        subprocess.run(g + ["commit", "-q", "-m", "c"], check=True)
        head = subprocess.run(g + ["rev-parse", "HEAD"], check=True, text=True, capture_output=True).stdout.strip()
        return repo, head


class Lane(_LaneCase):
    """One lease per JOB."""

    def lane(self, *argv, cutoff=None, gpus=("--gpus", "4,5"), env=None, locked_env=True):
        cmd = ["bash", str(LANE), *gpus, "--jobs-dir", str(self.jobs),
               "--lease-prefix", "test", "--toolkit", str(self.toolkit)]
        if cutoff:
            cmd += ["--cutoff-utc", cutoff]
        e = self.base_env()
        if locked_env:
            e["SCREEN_LANE_LOCKED_JOB"] = str(self.locked)
        e.update(env or {})
        return subprocess.run(cmd + list(argv), text=True, capture_output=True, env=e)

    def test_runs_in_order_with_lease_variables_and_exit_statuses(self):
        p = self.lane("a", "b", "c", cutoff="@%d" % (time.time() + 3600))
        self.assertEqual(p.returncode, 1, p.stderr)  # b exited 3
        log = (self.jobs / "lane.log").read_text()
        self.assertEqual([e.split(" lease=")[0] for e in self.events()[1:]],
                         ["start a", "end a rc=0", "start b", "end b rc=3", "start c", "end c rc=0",
                          "lane done: ran=3 failed=1 skipped=0"])
        self.assertIn("start a lease=test-a", log)
        self.assertEqual((self.jobs / "a-rec/env.txt").read_text().strip(),
                         f"HIP_VISIBLE_DEVICES=4,5 GPU_LEASE_NAME=test-a TOOLKIT_DIR={self.toolkit}")
        self.assertEqual((self.jobs / "b.job.log").read_text().strip(), "ran-b")
        self.assertTrue((self.jobs / "c").is_dir() and (self.jobs / "c.meminfo-before.txt").read_text().startswith("Mem"))
        self.assertEqual(p.stdout, log)
        self.assertEqual(len([c for c in self.call_lines() if c.startswith("locked-job.sh ")]), 3)
        # each job runs under the toolkit's server-job.sh (--toolkit TREE/serving/), not amd-tracking's
        self.assertEqual([c.split()[2] for c in self.call_lines() if c.startswith("locked-job.sh ")],
                         [str(self.server_job)] * 3)

    def test_later_job_after_cutoff_is_skipped_first_always_runs(self):
        p = self.lane("a", "b", "c", cutoff="@%d" % (time.time() + 1))
        self.assertEqual(p.returncode, 0, p.stderr)
        log = (self.jobs / "lane.log").read_text()
        self.assertIn("end a rc=0", log)
        self.assertIn("skip b: past cutoff", log)
        self.assertIn("skip c: past cutoff", log)
        self.assertIn("lane done: ran=1 failed=0 skipped=2", log)
        self.assertFalse((self.jobs / "b.job.log").exists())

    def test_usage_errors_start_nothing(self):
        p = self.lane("a", "missing")
        self.assertEqual(p.returncode, 2)
        self.assertIn("no %s/missing.job" % self.jobs, p.stderr)
        p = self.lane("a", cutoff="not a time")
        self.assertEqual(p.returncode, 2)
        self.assertFalse((self.jobs / "lane.log").exists())

    def test_gpu_count_passes_lease_count_and_logs_the_granted_set(self):
        (self.jobs / "a.job").write_text('echo "ran-a on $HIP_VISIBLE_DEVICES"\n')
        p = self.lane("a", "c", gpus=("--gpu-count", "2"), env={"HIP_VISIBLE_DEVICES": "0,1", "FAKE_GRANT": "2,3"})
        self.assertEqual(p.returncode, 0, p.stderr)
        ev = self.events()
        self.assertTrue(ev[0].startswith("lane gpu-count=2 cutoff=none locked-job=%s sha256=" % self.locked), ev[0])
        self.assertEqual(ev[1:], ["start a lease=test-a count=2", "end a rc=0 gpus=2,3",
                                  "start c lease=test-c count=2", "end c rc=0 gpus=2,3",
                                  "lane done: ran=2 failed=0 skipped=0"])
        self.assertEqual((self.jobs / "a-rec/lease-env.txt").read_text().strip(), "GPU_LEASE_COUNT=2")
        self.assertEqual((self.jobs / "a.job.log").read_text().strip(), "ran-a on 2,3")
        for when in ("before", "after"):
            lease = (self.jobs / f"a.lease-{when}.txt").read_text().splitlines()
            smi = (self.jobs / f"c.amdsmi-{when}.txt").read_text().splitlines()
            self.assertRegex(lease[0], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
            self.assertEqual((lease[1], smi[1]), ("fake gpu-lease status", "fake amd-smi process"))

    def test_gpu_set_options_are_exclusive_and_checked(self):
        for gpus in (("--gpus", "4,5", "--gpu-count", "2"), ("--gpu-count", "3"), ()):
            p = self.lane("a", gpus=gpus)
            self.assertEqual(p.returncode, 2, (gpus, p.stderr))
        self.assertFalse((self.jobs / "lane.log").exists())

    def test_wall_skips_a_job_that_cannot_fit_before_the_deadline(self):
        deadline = "@%d" % (time.time() + 100)
        p = self.lane("--deadline-utc", deadline, "--reserve", "30", "--wall", "a=10", "--wall", "b=200",
                      "--wall", "c=10", "a", "b", "c")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.events()[1:], ["start a lease=test-a", "end a rc=0",
                                             f"skip b: wall 200 s + reserve 30 s does not fit before deadline {deadline}",
                                             "start c lease=test-c", "end c rc=0",
                                             "lane done: ran=2 failed=0 skipped=1"])

    def test_job_env_reaches_only_its_job_through_the_lease(self):
        for j in "ac":
            (self.jobs / f"{j}.job").write_text(f'echo "{j} stop=${{SERVER_JOB_STALL_STOP-unset}} '
                                                f'dump=${{SERVER_JOB_STALL_DUMP-unset}}"\n')
        p = self.lane("--job-env", "a=SERVER_JOB_STALL_DUMP=120", "--job-env", "a=SERVER_JOB_STALL_STOP=1", "a", "c")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.events()[1:], [
            "start a lease=test-a env=SERVER_JOB_STALL_DUMP=120,SERVER_JOB_STALL_STOP=1", "end a rc=0",
            "start c lease=test-c", "end c rc=0", "lane done: ran=2 failed=0 skipped=0"])
        self.assertEqual((self.jobs / "a.job.log").read_text().strip(), "a stop=1 dump=120")
        self.assertEqual((self.jobs / "c.job.log").read_text().strip(), "c stop=unset dump=unset")

    def test_stop_after_failure_skips_every_later_job(self):
        p = self.lane("--stop-after-failure", "a", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual([e.split(" lease=")[0] for e in self.events()[1:]],
                         ["start a", "end a rc=0", "start b", "end b rc=3", "skip c: after failed b rc=3",
                          "lane done: ran=2 failed=1 skipped=1 (stopped after failed b rc=3)"])
        self.assertFalse((self.jobs / "c.job.log").exists() or (self.jobs / "c-rec").exists())

    def test_job_env_and_stop_usage_errors_start_nothing(self):
        for bad in ("a=SERVER_JOB_STALL_STOP", "a=1BAD=x", "=X=1", "missing=X=1", "a=X=one\ntwo"):
            with self.subTest(bad=bad):
                p = self.lane("--job-env", bad.replace("\\n", "\n"), "a", "c")
                self.assertEqual(p.returncode, 2, (bad, p.stderr))
                self.assertIn("--job-env", p.stderr)
                self.assertFalse((self.jobs / "lane.log").exists())

    def test_locked_job_is_required_and_logged(self):
        p = self.lane("c", locked_env=False)
        self.assertEqual(p.returncode, 2)
        self.assertIn("no locked-job.sh", p.stderr)
        p = self.lane("--locked-job", str(self.locked), "c", locked_env=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        sha = hashlib.sha256(self.locked.read_bytes()).hexdigest()
        self.assertIn(f" locked-job={self.locked} sha256={sha} jobs=c", self.events()[0])


class InLease(_LaneCase):
    """--in-lease: every JOB inside the caller's one lease."""

    def setUp(self):
        super().setUp()
        self.grace = self.d / "lease-grace"

    def lane(self, *argv, env=None, drop=()):
        cmd = ["bash", str(LANE), "--in-lease", "--jobs-dir", str(self.jobs), "--toolkit", str(self.toolkit),
               "--amd-tracking", str(self.amdt)]
        e = self.base_env()
        # the caller's lease, as locked-job.sh sets it; a locked-job.sh a nested lease would find
        e.update(HIP_VISIBLE_DEVICES="0,1,2,3", GPU_LEASE_GRACE_FILE=str(self.grace), GPU_LEASE_NAME="caller-ab",
                 SCREEN_LANE_LOCKED_JOB=str(self.locked))
        e.update(env or {})
        for k in drop:
            e.pop(k, None)
        return subprocess.run(cmd + list(argv), text=True, capture_output=True, env=e)

    def assert_no_nested_lease(self):
        nested = [c for c in self.call_lines() if c.startswith("locked-job.sh ") or c.startswith("gpu-lease run")]
        self.assertEqual(nested, [])
        self.assertFalse(list(self.jobs.glob("*-rec")))

    def test_runs_every_job_in_the_callers_lease_touching_the_grace_file(self):
        p = self.lane("a", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)  # b exited 3
        ev = self.events()
        sha = hashlib.sha256(self.server_job.read_bytes()).hexdigest()
        self.assertEqual(ev[0], f"lane in-lease gpus=0,1,2,3 grace={self.grace} cutoff=none "
                                f"server-job={self.server_job} sha256={sha} jobs=a b c")
        self.assertEqual(ev[1:], ["start a in-lease gpus=0,1,2,3", "end a rc=0 in-lease gpus=0,1,2,3",
                                  "start b in-lease gpus=0,1,2,3", "end b rc=3 in-lease gpus=0,1,2,3",
                                  "start c in-lease gpus=0,1,2,3", "end c rc=0 in-lease gpus=0,1,2,3",
                                  "lane done: ran=3 failed=1 skipped=0"])
        self.assertEqual(p.stdout, (self.jobs / "lane.log").read_text())
        self.assert_no_nested_lease()
        calls = self.call_lines()
        # each job ran once, in order, on the caller's GPUs, with the grace file touched after the before-snapshot
        self.assertEqual([c for c in calls if c.startswith("server-job.sh ")],
                         [f"server-job.sh {self.jobs}/{j}.job grace=yes HIP_VISIBLE_DEVICES=0,1,2,3 "
                          f"TOOLKIT_DIR={self.toolkit}" for j in "abc"])
        # the server job removed the grace file: every after-snapshot saw it touched again
        self.assertEqual([c for c in calls if ".amdsmi-after.txt" in c],
                         [f"amd-smi process {j}.amdsmi-after.txt grace=yes" for j in "abc"])
        self.assertEqual([c for c in calls if c.startswith("gpu-lease ")], ["gpu-lease status"] * 6)
        for j in "abc":
            for name in ("lease-before", "lease-after", "amdsmi-before", "amdsmi-after"):
                self.assertTrue((self.jobs / f"{j}.{name}.txt").is_file(), (j, name))
            self.assertTrue((self.jobs / f"{j}.meminfo-before.txt").read_text().startswith("Mem"))
            self.assertEqual((self.jobs / f"{j}.disk.log").read_text().strip(), f"job rc={3 if j == 'b' else 0}")
        self.assertEqual((self.jobs / "b.job.log").read_text().strip(), "ran-b")

    def test_deadline_and_cutoff_skips_are_reported(self):
        deadline = "@%d" % (time.time() + 100)
        p = self.lane("--deadline-utc", deadline, "--reserve", "30", "--wall", "a=10", "--wall", "b=200",
                      "--wall", "c=10", "a", "b", "c")
        self.assertEqual(p.returncode, 0, p.stderr)  # b (exit 3) never started
        self.assertEqual(self.events()[1:], ["start a in-lease gpus=0,1,2,3", "end a rc=0 in-lease gpus=0,1,2,3",
                                             f"skip b: wall 200 s + reserve 30 s does not fit before deadline {deadline}",
                                             "start c in-lease gpus=0,1,2,3", "end c rc=0 in-lease gpus=0,1,2,3",
                                             "lane done: ran=2 failed=0 skipped=1"])
        self.assertFalse((self.jobs / "b.job.log").exists() or (self.jobs / "b.lease-before.txt").exists())
        self.assertNotIn(f"server-job.sh {self.jobs}/b.job", self.calls.read_text())
        (self.jobs / "lane.log").unlink()
        # the cutoff passes while a (2 s) runs: b and c are skipped and reported
        cutoff = "@%d" % (time.time() + 1)
        p = self.lane("--cutoff-utc", cutoff, "a", "b", "c")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.events()[1:], ["start a in-lease gpus=0,1,2,3", "end a rc=0 in-lease gpus=0,1,2,3",
                                             f"skip b: past cutoff {cutoff}", f"skip c: past cutoff {cutoff}",
                                             "lane done: ran=1 failed=0 skipped=2"])
        self.assert_no_nested_lease()

    def test_failing_head_check_skips_the_job_and_every_later_one(self):
        repo, head = self.git_repo()
        (self.jobs / "a.job").write_text(f"echo ran-a; echo dirt > {repo}/untracked\n")
        p = self.lane("--require-head", f"{repo}={head}", "a", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)
        ev = self.events()
        self.assertEqual(ev[1:4], [f"heads ok a: {repo}={head} clean", "start a in-lease gpus=0,1,2,3",
                                   "end a rc=0 in-lease gpus=0,1,2,3"])
        self.assertEqual(ev[4], f"skip b: head check failed: {repo} is not clean (1 porcelain lines)")
        self.assertEqual(ev[6], "lane done: ran=1 failed=0 skipped=2 (head check failed)")
        self.assertIn("head check failed", (self.jobs / "b.prechecks.txt").read_text())

    def test_job_env_and_stop_after_failure_replace_a_chain_of_lanes(self):
        """A lane of two GSM8K jobs with the stall stop, then the hour without it, the hour only if both
        checks passed; one lane call instead of three chained by &&."""
        (self.jobs / "refcheck.job").write_text('echo "refcheck stop=${SERVER_JOB_STALL_STOP-unset}"; exit 4\n')
        (self.jobs / "hour.job").write_text('echo "hour stop=${SERVER_JOB_STALL_STOP-unset}"\n')
        p = self.lane("--job-env", "refcheck=SERVER_JOB_STALL_STOP=1", "--stop-after-failure", "refcheck", "hour")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(self.events()[1:], [
            "start refcheck in-lease gpus=0,1,2,3 env=SERVER_JOB_STALL_STOP=1", "end refcheck rc=4 in-lease gpus=0,1,2,3",
            "skip hour: after failed refcheck rc=4",
            "lane done: ran=1 failed=1 skipped=1 (stopped after failed refcheck rc=4)"])
        self.assertEqual((self.jobs / "refcheck.job.log").read_text().strip(), "refcheck stop=1")
        self.assertFalse((self.jobs / "hour.job.log").exists())
        self.assert_no_nested_lease()
        (self.jobs / "lane.log").unlink()
        (self.jobs / "refcheck.job").write_text('echo "refcheck stop=${SERVER_JOB_STALL_STOP-unset}"\n')
        p = self.lane("--job-env", "refcheck=SERVER_JOB_STALL_STOP=1", "--stop-after-failure", "refcheck", "hour")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual((self.jobs / "hour.job.log").read_text().strip(), "hour stop=unset")
        self.assertEqual(self.events()[-1], "lane done: ran=2 failed=0 skipped=0")

    def test_retry_runs_once_after_a_failed_job_only(self):
        """A start that fails (e.g. one hung at its first decode step, stopped by its stall watchdog) is restarted once
        from a second emission; one that passes is not."""
        (self.jobs / "a-r.job").write_text("echo ran-a-r\n")
        (self.jobs / "b-r.job").write_text('echo "ran-b-r dump=${SERVER_JOB_STALL_DUMP-unset}"\n')
        p = self.lane("--job-env", "b=SERVER_JOB_STALL_DUMP=600", "--retry", "a=a-r", "--retry", "b=b-r",
                      "a", "b", "c")
        self.assertEqual(p.returncode, 0, p.stderr)
        g = "in-lease gpus=0,1,2,3"
        self.assertEqual(self.events()[1:], [
            f"start a {g}", f"end a rc=0 {g}",
            f"start b {g} env=SERVER_JOB_STALL_DUMP=600", f"end b rc=3 {g}", "retry b-r after failed b rc=3",
            f"start b-r {g} env=SERVER_JOB_STALL_DUMP=600", f"end b-r rc=0 {g}",
            f"start c {g}", f"end c rc=0 {g}",
            "lane done: ran=4 failed=0 skipped=0 recovered=1"])
        self.assertFalse((self.jobs / "a-r.job.log").exists())
        self.assertEqual((self.jobs / "b-r.job.log").read_text().strip(), "ran-b-r dump=600")
        self.assertTrue((self.jobs / "b-r.lease-before.txt").is_file() and (self.jobs / "b-r.amdsmi-after.txt").is_file())
        self.assert_no_nested_lease()

    def test_failed_retry_counts_and_stops_the_lane(self):
        (self.jobs / "b-r.job").write_text("echo ran-b-r; exit 5\n")
        p = self.lane("--retry", "b=b-r", "--stop-after-failure", "a", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)
        g = "in-lease gpus=0,1,2,3"
        self.assertEqual(self.events()[1:], [
            f"start a {g}", f"end a rc=0 {g}", f"start b {g}", f"end b rc=3 {g}", "retry b-r after failed b rc=3",
            f"start b-r {g}", f"end b-r rc=5 {g}", "skip c: after failed b-r rc=5",
            "lane done: ran=3 failed=2 skipped=1 (stopped after failed b-r rc=5)"])
        # a retry that cannot fit before the deadline (its JOB's --wall) is skipped and the failure stays
        (self.jobs / "lane.log").unlink()
        (self.jobs / "b.job").write_text("sleep 6; exit 3\n")
        deadline = "@%d" % (time.time() + 40)
        p = self.lane("--deadline-utc", deadline, "--reserve", "20", "--wall", "b=15", "--wall", "c=1",
                      "--retry", "b=b-r", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertEqual(self.events()[1:], [
            f"start b {g}", f"end b rc=3 {g}", "retry b-r after failed b rc=3",
            f"skip b-r: wall 15 s + reserve 20 s does not fit before deadline {deadline}",
            f"start c {g}", f"end c rc=0 {g}", "lane done: ran=2 failed=1 skipped=1"])

    def test_retry_not_run_keeps_stop_after_failure(self):
        """A RETRY skipped (here by the deadline: its own --wall does not fit) leaves its
        JOB's failure, so --stop-after-failure skips every later JOB as it would without --retry."""
        (self.jobs / "b-r.job").write_text("echo ran-b-r\n")
        deadline = "@%d" % (time.time() + 40)
        p = self.lane("--deadline-utc", deadline, "--reserve", "20", "--wall", "b=15", "--wall", "b-r=30",
                      "--wall", "c=1", "--retry", "b=b-r", "--stop-after-failure", "b", "c")
        self.assertEqual(p.returncode, 1, p.stderr)
        g = "in-lease gpus=0,1,2,3"
        self.assertEqual(self.events()[1:], [
            f"start b {g}", f"end b rc=3 {g}", "retry b-r after failed b rc=3",
            f"skip b-r: wall 30 s + reserve 20 s does not fit before deadline {deadline}",
            "skip c: after failed b, retry b-r not run",
            "lane done: ran=1 failed=1 skipped=2 (stopped after failed b, retry b-r not run)"])
        self.assertFalse((self.jobs / "b-r.job.log").exists())
        self.assertFalse((self.jobs / "c.job.log").exists())

    def test_retry_usage_errors_start_nothing(self):
        (self.jobs / "b-r.job").write_text("echo ran-b-r\n")
        for argv, why in (((" --retry", "x=b-r"), "names no JOB"), (("--retry", "b=c"), "is a JOB of the lane"),
                          (("--retry", "b=missing"), "no %s/missing.job" % self.jobs),
                          (("--retry", "b=b-r", "--retry", "b=b-r"), "given twice"),
                          (("--retry", "a=b-r", "--retry", "b=b-r"), "the retry of both"),
                          (("--retry", "b"), "bad --retry")):
            with self.subTest(argv=argv):
                p = self.lane(*(a.strip() for a in argv), "a", "b", "c")
                self.assertEqual(p.returncode, 2, (argv, p.stderr))
                self.assertIn(why, p.stderr)
                self.assertFalse((self.jobs / "lane.log").exists())
                self.assertEqual(self.call_lines(), [])

    def test_refuses_outside_a_lease_or_with_lease_options(self):
        cases = {
            "no grace file variable": dict(drop=("GPU_LEASE_GRACE_FILE",)),
            "empty grace file variable": dict(env={"GPU_LEASE_GRACE_FILE": ""}),
            "no HIP_VISIBLE_DEVICES": dict(drop=("HIP_VISIBLE_DEVICES",)),
            "empty HIP_VISIBLE_DEVICES": dict(env={"HIP_VISIBLE_DEVICES": ""}),
            "grace file cannot be touched": dict(env={"GPU_LEASE_GRACE_FILE": str(self.d / "missing-dir/grace")}),
            "--gpus": dict(argv=("--gpus", "0,1,2,3")),
            "--gpu-count": dict(argv=("--gpu-count", "4")),
            "--lease-prefix": dict(argv=("--lease-prefix", "x")),
            "--locked-job": dict(argv=("--locked-job", str(self.locked))),
        }
        for why, case in cases.items():
            with self.subTest(why=why):
                p = self.lane(*case.get("argv", ()), "a", env=case.get("env"), drop=case.get("drop", ()))
                self.assertEqual(p.returncode, 2, (why, p.stderr))
                self.assertIn("screen-lane:", p.stderr)
                self.assertFalse((self.jobs / "lane.log").exists())
                self.assertFalse((self.jobs / "a.job.log").exists())
                self.assertFalse(self.grace.exists())
                self.assertEqual(self.call_lines(), [])
        self.server_job.chmod(0o644)
        p = self.lane("a")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("no executable", p.stderr)


if __name__ == "__main__":
    unittest.main()
