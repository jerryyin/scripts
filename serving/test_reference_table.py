#!/usr/bin/env python3
"""Regression fixtures for reference_table.py (standard library unittest; no network, no GPU). In this directory:

  INFERENCEX_E2E=<InferenceX>/inferencex-e2e AMD_TRACKING_TREE=<amd-tracking> python3 -m unittest test_reference_table.py

TOOLKIT_DIR names another toolkit checkout than this one. A test whose variable is unset (or names a tree without the
file it needs) is skipped, with the reason.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
import reference_table as rt  # noqa: E402


def row(**over):
    base = {"prefill_tp": 4, "prefill_ep": 1, "prefill_dp_attention": False, "disagg": False,
            "metrics": {"kv_offloading": "none"}}
    base.update(over)
    return base


class Layout(unittest.TestCase):
    def test_no_offload_mode_and_kv_none_has_no_suffix(self):
        # The defect: offload_mode absent, kv_offloading "none" gave "TP4 offload=none".
        self.assertEqual(rt.layout(row()), "TP4")

    def test_offload_off(self):
        self.assertEqual(rt.layout(row(offload_mode="off")), "TP4")

    def test_kv_offload_named(self):
        self.assertEqual(rt.layout(row(offload_mode="on", prefill_tp=2, prefill_ep=1,
                                       prefill_dp_attention=True,
                                       metrics={"kv_offloading": "dram"})),
                         "TP2+DPA kv-offload=dram")

    def test_other_offload_mode_kept(self):
        self.assertEqual(rt.layout(row(offload_mode="weights", metrics={})), "TP4 offload=weights")


class ConfigurationVariant(unittest.TestCase):
    """A job that overrode a recipe variable beyond logging, traces, ports and state is its own configuration."""

    def test_point_config_names_the_overrides_that_change_what_is_served(self):
        with tempfile.TemporaryDirectory() as name:
            point = Path(name)
            emit = {"config": "/c/agentic-dp8ep8-gate10-16.json", "recipe_env_overrides": {
                "RECIPE_DECODE_LOG_INTERVAL": "1", "RECIPE_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:35454/v1/traces",
                "RECIPE_TRACE_SAMPLE_RATIO": "1"}}
            (point / "job.job.emit.json").write_text(json.dumps(emit))
            self.assertEqual(rt.point_config(point, None), "agentic-dp8ep8-gate10-16")
            emit["recipe_env_overrides"].update(RECIPE_PREFILL_ATTEMPT_INTERVAL="default",
                                                RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL="default")
            (point / "job.job.emit.json").write_text(json.dumps(emit))
            self.assertEqual(rt.point_config(point, None), "agentic-dp8ep8-gate10-16"
                             "+RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=default+RECIPE_PREFILL_ATTEMPT_INTERVAL=default")

    def test_the_watchdog_directory_is_a_run_path_not_a_variant(self):
        """Two hours with the same memory watchdog write its dumps under their own run directories; the
        directory leaves the label, the watchdog's threshold stays in it."""
        with tempfile.TemporaryDirectory() as name:
            labels = []
            for run in ("hour-a", "hour-b"):
                point = Path(name) / run
                point.mkdir()
                emit = {"config": "/c/agentic-dp8ep8-gate10-16.json", "recipe_env_overrides": {
                    "RECIPE_MEMORY_LOG": "on", "RECIPE_MEMORY_WATCHDOG_GIB": "8",
                    "RECIPE_MEMORY_WATCHDOG_DIR": f"/state/{run}/jobs/hour/memory-watchdog"}}
                (point / "job.job.emit.json").write_text(json.dumps(emit))
                labels.append(rt.point_config(point, None))
            self.assertEqual(labels, ["agentic-dp8ep8-gate10-16+RECIPE_MEMORY_LOG=on+RECIPE_MEMORY_WATCHDOG_GIB=8"] * 2)


# No host-path defaults (as AMD_TREE below): a default named one host's checkout and skipped elsewhere without saying why.
TOOLKIT = Path(os.environ.get("TOOLKIT_DIR") or Path(__file__).resolve().parents[1])  # this checkout unless named
INFERENCEX = Path(os.environ.get("INFERENCEX_E2E", "/nonexistent-inferencex-e2e"))
NEEDS_TOOLKIT = unittest.skipUnless((TOOLKIT / "numerics" / "range_compare.py").is_file(),
                                    "set TOOLKIT_DIR to a toolkit checkout with numerics/range_compare.py")
NEEDS_INFERENCEX = unittest.skipUnless((INFERENCEX / "infx" / "klaud" / "reporting.py").is_file(),
                                       "set INFERENCEX_E2E (an InferenceX checkout's inferencex-e2e)")
# the scenario of InferenceX's DeepSeek V4.1 Flash AgentX points, which --position takes as required inputs
SCENARIO = ["--dataset", "semianalysisai/cc-traces-weka-062126", "--min-benchmark-duration-s", "3600",
            "--min-repetitions", "3"]

REF = {"id": 448426, "engine": "vllm", "layout": "TP4", "gpus": 4, "conc": 1,
       "output_tput_per_gpu": 49.17, "tput_per_gpu": 8085.9, "intvty_p90": 740.7}


TS_OLD = "c4dde9666b4b4492e1e3ab5c8a5e30f5cfdc9478"
TS_NEW = "3d23402ee51667a4a8996ff065fa05937ec82165"
AMD = "220dd2acdebe7eb6019e4240a3a19d159c27480b"


def rep(tput, intvty, admissible=True, total=8000.0, ts=TS_OLD, amd=AMD):
    return {"config": "agentic-tp4-fp8", "gpus": 4, "conc": 1, "tokenspeed_commit": ts,
            "amd_tracking_commit": amd, "admissible": admissible,
            "output_tput_per_gpu": tput, "tput_per_gpu": total, "intvty_p90": intvty}


def quiet_main(argv: list[str]) -> int:
    """reference_table.main with its printed table discarded."""
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        return rt.main(argv)


@contextlib.contextmanager
def quiet_stderr():
    """argparse's usage message (a refused option) discarded."""
    with open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
        yield


@contextlib.contextmanager
def scratch():
    """A temporary directory as a Path, removed afterwards."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def table_json(root: Path, *rows: dict) -> Path:
    """A saved table.json of the given reference rows."""
    table = root / "table.json"
    table.write_text(json.dumps({"rows": list(rows), "source": {}, "read_at": "t"}))
    return table


def position_argv(inferencex: Path, table: Path, out: Path, points: list[Path], *extra: str) -> list[str]:
    """--position of a saved table over the --point directories, with TOOLKIT and the SCENARIO."""
    argv = ["--inferencex", str(inferencex), "--out", str(out), "--position", str(table), "--toolkit", str(TOOLKIT),
            *SCENARIO, *extra]
    for point in points:
        argv += ["--point", str(point)]
    return argv


class RangeCompareCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rc = rt.load_range_compare(TOOLKIT)


@NEEDS_TOOLKIT
class Verdict(RangeCompareCase):
    """The same-cell rule on (output tput/GPU, P90 interactivity) against one reference row."""

    def verdict(self, reps):
        (group,) = rt.position({"rows": [REF]}, reps, self.rc, 3)
        (ref,) = group["references"]
        return ref["verdict_output"], group

    def test_fewer_than_three_is_positioned(self):
        self.assertEqual(self.verdict([rep(60, 900), rep(61, 901)])[0], "positioned (n=2)")

    def test_inadmissible_not_counted(self):
        v, group = self.verdict([rep(60, 900), rep(61, 901), rep(62, 902), rep(1, 1, admissible=False)])
        self.assertEqual((v, group["n_admissible"], group["n_total"]), ("beats", 3, 4))
        self.assertEqual(group["summary"]["output_tput_per_gpu"]["min"], 60)

    def test_matches_when_max_reaches_both(self):
        self.assertEqual(self.verdict([rep(48, 735), rep(49, 745), rep(50, 760)])[0], "matches")

    def test_beats_one_axis_disjoint_other_overlapping(self):
        self.assertEqual(self.verdict([rep(50, 735), rep(51, 745), rep(52, 750)])[0], "beats")

    def test_behind_when_one_axis_entirely_below(self):
        self.assertEqual(self.verdict([rep(50, 700), rep(51, 710), rep(52, 720)])[0], "behind")
        self.assertEqual(self.verdict([rep(40, 800), rep(41, 810), rep(42, 820)])[0], "behind")

    def test_total_throughput_verdict_beside(self):
        reps = [rep(50, 800, total=7000), rep(51, 810, total=7100), rep(52, 820, total=7200)]
        (group,) = rt.position({"rows": [REF]}, reps, self.rc, 3)
        self.assertEqual((group["references"][0]["verdict_output"],
                          group["references"][0]["verdict_total"]), ("beats", "behind"))

    def test_ratio_is_median_over_reference(self):
        _, group = self.verdict([rep(49.17 * 2, 740.7)] * 3)
        self.assertAlmostEqual(group["references"][0]["ratios"]["output_tput_per_gpu"]["ratio"], 2.0)


@NEEDS_TOOLKIT
class Cells(RangeCompareCase):
    """--cells: each reference row beside the best configuration point at its GPU count and concurrency."""

    def table(self, reps, pending=None, scope=None, rows=(REF,)):
        groups = rt.position({"rows": list(rows)}, reps, self.rc, 3)
        return rt.cells(groups, {"rows": list(rows)}, 3, scope, pending)

    def test_best_is_the_highest_output_when_every_point_is_behind(self):
        reps = [rep(40, 300) for _ in range(3)] + [rep(45, 290, ts=TS_NEW) for _ in range(3)]
        (cell,) = self.table(reps)
        self.assertEqual((cell["status"], cell["best"]["tokenspeed_commit"], cell["best"]["verdict_output"]),
                         ("complete", TS_NEW, "behind"))
        self.assertEqual([g["tokenspeed_commit"] for g in cell["others"]], [TS_OLD])
        self.assertAlmostEqual(cell["best"]["ratios"]["output_tput_per_gpu"], 45 / 49.17, places=6)

    def test_a_point_ahead_on_the_match_rule_wins_over_more_output(self):
        reps = [rep(48, 735), rep(49, 745), rep(50, 760)] + [rep(60, 300, ts=TS_NEW) for _ in range(3)]
        (cell,) = self.table(reps)
        self.assertEqual((cell["best"]["tokenspeed_commit"], cell["best"]["verdict_output"]), (TS_OLD, "matches"))

    def test_incomplete_cell_names_its_count_and_a_three_rep_point_beats_more_output(self):
        reps = [rep(40, 300) for _ in range(3)] + [rep(70, 900, ts=TS_NEW) for _ in range(2)]
        (cell,) = self.table(reps)
        self.assertEqual(cell["best"]["tokenspeed_commit"], TS_OLD)
        (cell,) = self.table([rep(70, 900, ts=TS_NEW) for _ in range(2)], pending={(4, 1): "measured this round"})
        self.assertEqual((cell["status"], cell["reason"]), ("pending this round", "measured this round; 2 of 3 admissible"))
        (cell,) = self.table([rep(70, 900, ts=TS_NEW) for _ in range(2)])
        self.assertEqual((cell["status"], cell["reason"]), ("incomplete", "2 of 3 admissible"))

    def test_out_of_scope_and_empty_cells(self):
        other = {**REF, "id": 447684, "engine": "tilert", "gpus": 12}
        tp8 = {**REF, "id": 448428, "gpus": 8}
        table = self.table([rep(40, 300) for _ in range(3)], pending={(8, 1): "TP8 lane queued"},
                           scope={"447684": "user decision"}, rows=(REF, tp8, other))
        self.assertEqual([(c["reference"]["id"], c["status"]) for c in table],
                         [("448426", "complete"), ("448428", "pending this round"), ("447684", "out of scope")])
        self.assertIsNone(table[1]["best"])
        self.assertIn("pending this round (TP8 lane queued; 0 of 3 admissible)", rt.cells_markdown(table, 3))

    def test_options_parse_and_refuse(self):
        self.assertEqual(rt.parse_cell_options(["1=a"], ["8:1=b"]), ({"1": "a"}, {(8, 1): "b"}))
        with self.assertRaises(SystemExit):
            rt.parse_cell_options([], ["8-1=b"])


@NEEDS_TOOLKIT
class CommitKey(RangeCompareCase):
    """The defect: repetitions of one configuration, GPUs and C at different TokenSpeed (or amd-tracking)
    commits were pooled into one median over different code. They must form separate groups."""

    def test_same_commits_form_one_group(self):
        (group,) = rt.position({"rows": [REF]}, [rep(38, 309), rep(37.6, 298.5)], self.rc, 3)
        self.assertEqual((group["tokenspeed_commit"], group["amd_tracking_commit"], group["n_total"]),
                         (TS_OLD, AMD, 2))

    def test_different_tokenspeed_commit_forms_two_groups(self):
        groups = rt.position({"rows": [REF]}, [rep(38, 309), rep(38, 309, ts=TS_NEW)], self.rc, 3)
        self.assertEqual(sorted((g["tokenspeed_commit"], g["n_total"]) for g in groups),
                         [(TS_NEW, 1), (TS_OLD, 1)])
        for g in groups:  # each still beside the reference rows at its GPUs and C
            self.assertEqual([r["id"] for r in g["references"]], [REF["id"]])

    def test_different_amd_tracking_commit_forms_two_groups(self):
        groups = rt.position({"rows": [REF]}, [rep(38, 309), rep(38, 309, amd="3607f6e4acc8c0c33c93349a50be0c7a9b3e5b1a")],
                             self.rc, 3)
        self.assertEqual(len(groups), 2)

    def test_commits_read_from_run_json(self):
        self.assertEqual(rt.source_commits({"tokenspeed_source_check": {"head": TS_NEW, "status": "ok"},
                                            "amd_tracking_source": {"head": AMD}}), (TS_NEW, AMD))
        self.assertEqual(rt.source_commits(None), (None, None))
        self.assertEqual(rt.source_commits({"tokenspeed_source_check": {"status": "ok"}}), (None, None))


HERE = Path(__file__).resolve().parent


@NEEDS_TOOLKIT
class FailedPoint(unittest.TestCase):
    """keep_point.sh --failed keeps a point whose client wrote no aggregate (a server crash), and
    reference_table.py --position lists it as not admissible with the reason instead of erroring."""

    def make_run(self, root: Path, measure: str = "agentic-c64") -> tuple[Path, Path]:
        run, rec = root / "run", root / "rec"
        files = {  # the files the tests assert were kept
            "run.json": json.dumps({"status": "failed", "points": []}),
            "server-capacity.json": "{}", "kv-capacity-check.json": "{}",
            "server.stdout.log": "o\n", "server.stderr.log": "ValueError: crash\n",
            "client-2.stdout.log": "c\n", "client-2.stderr.log": "aborted\n",
            "load-window/verdict.json": "{}",
            f"{measure}/result/aiperf_artifacts/logs/aiperf.log": "request failed\n",
        }
        for name, text in files.items():
            (run / name).parent.mkdir(parents=True, exist_ok=True)
            (run / name).write_text(text)
        rec.mkdir()
        for name in ("times.txt", "lock-requested-utc"):
            (rec / name).write_text("x\n")
        (rec / "lease-1").mkdir()
        (rec / "lease-1" / "job.json").write_text("{}")
        return run, rec

    def keep(self, *argv: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(HERE / "keep_point.sh"), *argv], text=True,
                              capture_output=True, check=check)

    def test_files_mode_keeps_named_files_with_their_sums(self):
        """--files keeps a reduction-only directory (trace reductions with no run of their own)."""
        with scratch() as root:
            a, b = root / "a" / "ts-trace.json", root / "b" / "vllm-trace.json"
            for f, text in ((a, "{}\n"), (b, "[]\n")):
                f.parent.mkdir(parents=True)
                f.write_text(text)
            done = self.keep("--files", str(root / "kept"), str(a), str(b))
            self.assertIn("2 files", done.stdout)
            sums = (root / "kept" / "SHA256SUMS").read_text().splitlines()
            self.assertEqual([line.split()[1] for line in sums], ["./ts-trace.json", "./vllm-trace.json"])
            for refused in ((str(root / "kept"), str(a)), (str(root / "x"), str(root / "a")),
                            (str(root / "y"), str(a), str(a)), (str(root / "z"),)):
                self.assertEqual(self.keep("--files", *refused, check=False).returncode, 2, refused)
            self.assertFalse((root / "x").exists() or (root / "y").exists())

    def test_lease_host_records_are_kept(self):
        """A lease's lease-status-during.txt and host-cpu.jsonl (board/gpu-job.sh's GPU_JOB_LEASE_STATUS_EVERY_S and
        GPU_JOB_HOST_CPU_EVERY_S) are kept under DEST/lease/, the host record gzipped (gzip -n) as host-cpu.jsonl.gz,
        both in SHA256SUMS (r3-late: a kept traced start had neither, so its host placement went with the cache)."""
        with scratch() as root:
            run, rec = self.make_run(root)
            sample = '{"kind": "header", "format": 2}\n{"kind": "sample", "utc": "2026-12-18T10:00:00Z"}\n'
            (rec / "host-cpu.jsonl").write_text(sample)
            (rec / "lease-status-during.txt").write_text("=== 2026-12-18T10:00:00Z\nGPU 0 held by r2-trace\n")
            (rec / "lease-status-before.txt").write_text("GPU 0 free\n")
            dest = root / "point"
            self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(dest))
            self.assertEqual(gzip.decompress((dest / "lease/host-cpu.jsonl.gz").read_bytes()).decode(), sample)
            self.assertEqual((dest / "lease/lease-status-during.txt").read_text(),
                             (rec / "lease-status-during.txt").read_text())
            self.assertTrue((dest / "lease/lease-status-before.txt").is_file())
            self.assertFalse((dest / "lease/host-cpu.jsonl").exists())
            sums = (dest / "SHA256SUMS").read_text()
            for name in ("./lease/host-cpu.jsonl.gz", "./lease/lease-status-during.txt"):
                self.assertIn(name, sums)
            # gzip -n: the kept bytes do not depend on when the point was kept
            again = root / "again"
            self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(again))
            self.assertEqual((again / "lease/host-cpu.jsonl.gz").read_bytes(),
                             (dest / "lease/host-cpu.jsonl.gz").read_bytes())

    def test_lease_gpu_metrics_are_kept(self):
        """A lease's gpu-metrics.jsonl (board/gpu-job.sh's GPU_JOB_GPU_METRICS_EVERY_S: the GPUs' power, clocks and
        temperatures) is kept gzipped (gzip -n) as DEST/lease/gpu-metrics.jsonl.gz and its gpu-metrics.err as it is,
        both in SHA256SUMS; a lease without them keeps neither (r1c-gpu-power)."""
        with scratch() as root:
            run, rec = self.make_run(root)
            sample = '{"kind":"header","format":1}\n{"kind":"sample","t":1.0,"gpus":{"0":{"power_w":800.0}}}\n'
            (rec / "gpu-metrics.jsonl").write_text(sample)
            (rec / "gpu-metrics.err").write_text("gpu-sample: x: error\n")
            dest = root / "point"
            self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(dest))
            self.assertEqual(gzip.decompress((dest / "lease/gpu-metrics.jsonl.gz").read_bytes()).decode(), sample)
            self.assertFalse((dest / "lease/gpu-metrics.jsonl").exists())
            self.assertEqual((dest / "lease/gpu-metrics.err").read_text(), "gpu-sample: x: error\n")
            sums = (dest / "SHA256SUMS").read_text()
            for name in ("./lease/gpu-metrics.jsonl.gz", "./lease/gpu-metrics.err"):
                self.assertIn(name, sums)
            again = root / "again"
            self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(again))
            self.assertEqual((again / "lease/gpu-metrics.jsonl.gz").read_bytes(),
                             (dest / "lease/gpu-metrics.jsonl.gz").read_bytes())
            run2, rec2 = self.make_run(root / "plain")
            plain = root / "plain-point"
            self.keep("--failed", "server crashed", str(run2), str(rec2), "agentic-c64", str(plain))
            self.assertFalse((plain / "lease/gpu-metrics.jsonl.gz").exists() or (plain / "lease/gpu-metrics.err").exists())

    def test_the_recipes_service_logs_are_kept(self):
        """The logs the run's recipe record names for its own services (ATOM's Mooncake master and owners, under the
        run directory by default, SERVER_RUN_DIR; or elsewhere, as RECIPE_MOONCAKE_DIR named them) are kept under
        DEST/services/ and in SHA256SUMS (r1-atom-hours' Mooncake logs went to the job's TMPDIR, the shared kernel
        cache, and its kept points had none); a named log that is absent is reported, not required."""
        with scratch() as root:
            run, rec = self.make_run(root)
            elsewhere = root / "tmp" / "atom-mooncake-21000" / "mc-owner-numa1.log"
            logs = [run / "mooncake" / "mc-master.log", run / "mooncake" / "mc-owner-numa0.log", elsewhere]
            for path in logs:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"{path.name}\n")
            services = [{"name": f"svc{i}", "log": str(path)} for i, path in enumerate(logs)]
            services.append({"name": "gone", "log": str(run / "mooncake" / "absent.log")})
            record = {"engine": "atom", "services": services, "service": None}
            (run / "run.json").write_text(json.dumps({"status": "failed", "points": [], "records": {
                "recipe_argv": {"command": "bash r --print-argv", "rc": 0, "output": "argv\n" + json.dumps(record)}}}))
            dest = root / "point"
            done = self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(dest))
            self.assertEqual(sorted(p.name for p in (dest / "services").iterdir()),
                             ["mc-master.log", "mc-owner-numa0.log", "mc-owner-numa1.log"])
            self.assertEqual((dest / "services" / "mc-owner-numa1.log").read_text(), "mc-owner-numa1.log\n")
            self.assertIn("absent (optional) service log", done.stderr)
            self.assertIn("./services/mc-master.log", (dest / "SHA256SUMS").read_text())
            # two services' logs of one name keep both, named by their service
            record = {"services": [{"name": "a", "log": str(logs[0])}, {"name": "b", "log": str(elsewhere.parent /
                                                                                              "mc-master.log")}]}
            (elsewhere.parent / "mc-master.log").write_text("other\n")
            (run / "run.json").write_text(json.dumps({"records": {"recipe_argv": {"output": json.dumps(record)}}}))
            self.keep("--failed", "x", str(run), str(rec), "agentic-c64", str(root / "point2"))
            self.assertEqual(sorted(p.name for p in (root / "point2" / "services").iterdir()),
                             ["a-mc-master.log", "b-mc-master.log"])
            # a run without a recipe record (or without services) keeps no services/ directory
            (run / "run.json").write_text(json.dumps({"status": "failed"}))
            self.keep("--failed", "x", str(run), str(rec), "agentic-c64", str(root / "point3"))
            self.assertFalse((root / "point3" / "services").exists())

    def test_a_requeued_record_dirs_earlier_lease_is_kept(self):
        """A record dir queued twice through board/leased-job.sh (its stand-ins: no GPU, no lock) moves the first
        lease's once-per-lease records into that lease's lease-<UTC>/ (r1-tk-lease); a point kept afterwards holds
        both leases' times.txt and *-before.txt, the first under DEST/lease/lease-<UTC>/, the time series whole."""
        with scratch() as root:
            run, _ = self.make_run(root)
            rec, stand = root / "lease", HERE.parent / "board" / "stand-ins"
            env = {**os.environ, "GPU_LEASE_BIN": str(stand / "gpu-lease"), "FAKE_LEASE_LOG": str(root / "lease.log"),
                   "GPU_LEASE_PREFIX": "test-", "GPU_JOB_AMD_SMI": str(stand / "smi"),
                   "GPU_JOB_ROCM_SMI": str(stand / "smi"), "GPU_JOB_DF_PATH": str(root), "GPU_JOB_MIN_FREE_GB": "0",
                   "GPU_JOB_LEASE_STATUS_EVERY_S": "1"}
            for k in ("HIP_VISIBLE_DEVICES", "GPU_LEASE_SETS", "GPU_LEASE_LOCK", "GPU_LEASE_SOLE", "FAKE_FREE"):
                env.pop(k, None)
            leases = []
            for status in (3, 0):
                done = subprocess.run(["bash", str(HERE.parent / "board" / "leased-job.sh"), str(rec), "bash", "-c",
                                       f"sleep 0.3; exit {status}"], env=env, text=True, capture_output=True)
                self.assertEqual(done.returncode, status, done.stderr)
                leases.append(Path((rec / "lease-dir").read_text().strip()).name)
                (rec / leases[-1] / "status.json").write_text("{}")  # gpu-lease's own record (the stand-in writes none)
            dest = root / "point"
            self.keep("--failed", "server crashed", str(run), str(rec), "agentic-c64", str(dest))
            self.assertIn("exit_status 0", (dest / "lease/times.txt").read_text())
            self.assertIn("exit_status 3", (dest / "lease" / leases[0] / "times.txt").read_text())
            for name in ("lease-status-before.txt", "amd-smi-before.txt", "lock-requested-utc", "settings.txt"):
                self.assertTrue((dest / "lease" / leases[0] / name).is_file(), name)
                self.assertIn(f"./lease/{leases[0]}/{name}", (dest / "SHA256SUMS").read_text())
            during = (dest / "lease/lease-status-during.txt").read_text()
            self.assertEqual(during, (rec / "lease-status-during.txt").read_text())
            self.assertGreaterEqual(during.count("=== "), 2)

    def test_eval_point_keeps_each_evalscope_client(self):
        """--eval keeps a GSM8K job (manage_server.py's gsm8k-N clients), which writes no AgentX aggregate: each
        client's EvalScope work directory and measurement files, beside the run's own files; a missing client
        fails and writes nothing, and --eval with --failed is refused."""
        with scratch() as root:
            run, rec = self.make_run(root)
            (run / "run.json").write_text(json.dumps({"status": "ok", "points": []}))
            for c in ("gsm8k-1", "gsm8k-2"):
                review = run / c / "20261209_113610" / "reviews" / "DeepSeek-V4.1-Flash" / "gsm8k_main.jsonl"
                review.parent.mkdir(parents=True)
                review.write_text('{"index": 0}\n')
                (run / "measure" / c / "admission").mkdir(parents=True)
                (run / "measure" / c / "record.json").write_text("{}")
                (run / "measure" / c / "admission" / "samples.jsonl").write_text('{"t": 1}\n')
            emit = root / "refcheck.emit.json"
            emit.write_text(json.dumps({"config": "/x/agentic-dp8ep8-petit-fp8.json", "gpu_count": 8}))
            refused = self.keep("--eval", str(run), str(rec), "gsm8k-1,gsm8k-3", str(root / "none"), check=False)
            self.assertEqual(refused.returncode, 1)
            self.assertIn("gsm8k-3", refused.stderr)
            self.assertFalse((root / "none").exists())
            self.assertEqual(self.keep("--eval", "--failed", "x", str(run), str(rec), "gsm8k-1",
                                       str(root / "both"), check=False).returncode, 2)
            # without --eval the missing AgentX aggregate still fails
            self.assertEqual(self.keep(str(run), str(rec), "gsm8k-1", str(root / "plain"), check=False).returncode, 1)
            dest = root / "point"
            self.keep("--eval", str(run), str(rec), "gsm8k-1,gsm8k-2", str(dest), str(emit))
            for name in ("run.json", "server.stderr.log", "client-2.stdout.log", "load-window/verdict.json",
                         "lease/times.txt", "lease/lease-1/job.json", "refcheck.emit.json",
                         "gsm8k-1/20261209_113610/reviews/DeepSeek-V4.1-Flash/gsm8k_main.jsonl",
                         "gsm8k-2/20261209_113610/reviews/DeepSeek-V4.1-Flash/gsm8k_main.jsonl",
                         "measure/gsm8k-1/record.json", "measure/gsm8k-2/admission/samples.jsonl.gz"):
                self.assertTrue((dest / name).is_file(), name)
            self.assertFalse((dest / "aiperf").exists() or (dest / "failed.json").exists()
                             or (dest / "measure/gsm8k-1/admission/samples.jsonl").exists())
            sums = (dest / "SHA256SUMS").read_text()
            self.assertIn("./gsm8k-2/20261209_113610/reviews/DeepSeek-V4.1-Flash/gsm8k_main.jsonl", sums)

    def test_failed_point_is_kept_and_listed_not_admissible(self):
        with scratch() as root:
            run, rec = self.make_run(root)
            emit = root / "tp2-c64.emit.json"
            emit.write_text(json.dumps({"config": "/x/agentic-tp2-fp8.json", "gpu_count": 2, "clients": [
                {"name": "smoke", "kind": "smoke"},
                {"name": "agentic-c64", "kind": "infx-agentic", "env": {"CONC": "64"}}]}))
            # without --failed the missing aggregate still fails, and nothing is written
            refused = self.keep(str(run), str(rec), "agentic-c64", str(root / "plain"), check=False)
            self.assertEqual(refused.returncode, 1)
            self.assertIn("missing", refused.stderr)
            self.assertFalse((root / "plain").exists())
            dest = root / "point"
            self.keep("--failed", "server crashed: q and kv must each be smaller than 2 GiB",
                      str(run), str(rec), "agentic-c64", str(dest), str(emit))
            for name in ("run.json", "server.stdout.log", "server.stderr.log", "client-2.stdout.log",
                         "client-2.stderr.log", "aiperf/aiperf.log", "server-capacity.json",
                         "kv-capacity-check.json", "load-window/verdict.json", "lease/times.txt",
                         "lease/lock-requested-utc", "lease/lease-1/job.json", "tp2-c64.emit.json"):
                self.assertTrue((dest / name).is_file(), name)
            failed = json.loads((dest / "failed.json").read_text())
            self.assertEqual(failed, {"schema_version": 1, "measure": "agentic-c64",
                                      "reason": "server crashed: q and kv must each be smaller than 2 GiB",
                                      "run_status": "failed",
                                      "missing": ["agentic-c64/agentic-c64.json",
                                                  "measure/agentic-c64/record.json"]})
            sums = (dest / "SHA256SUMS").read_text()
            self.assertIn("./failed.json", sums)
            self.assertIn("./client-2.stderr.log", sums)
            # --failed without a reason is refused
            self.assertEqual(self.keep("--failed", "", str(run), str(rec), "agentic-c64",
                                       str(root / "noreason"), check=False).returncode, 2)
            # a job stopped before run.json was written is kept from its record directory, not started
            saved = (run / "run.json").read_text()
            (run / "run.json").unlink()
            self.keep("--failed", "stopped while queued", str(run), str(rec), "agentic-c64", str(root / "norun"),
                      str(emit))
            norun = json.loads((root / "norun" / "failed.json").read_text())
            self.assertEqual((norun["run_status"], norun["missing"]),
                             ("not-started", ["agentic-c64/agentic-c64.json", "run.json",
                                              "measure/agentic-c64/record.json"]))
            self.assertTrue((root / "norun" / "lease" / "times.txt").is_file())
            (run / "run.json").write_text(saved)

            table = table_json(root, dict(REF, gpus=2, conc=64))
            out = root / "position"
            self.assertEqual(quiet_main(position_argv(root, table, out, [dest])), 0)
            doc = json.loads((out / "positioning.json").read_text())
            (r,) = doc["repetitions"]
            self.assertEqual((r["admissible"], r["config"], r["gpus"], r["conc"], r["output_tput_per_gpu"]),
                             (False, "agentic-tp2-fp8", 2, 64, None))
            self.assertEqual(r["reasons"][0], "failed point: server crashed: q and kv must each be smaller "
                                              "than 2 GiB (run status 'failed')")
            (group,) = doc["groups"]
            self.assertEqual((group["n_admissible"], group["n_total"]), (0, 1))
            self.assertEqual(group["references"][0]["verdict_output"], "positioned (n=0)")
            md = (out / "positioning.md").read_text()
            self.assertIn("| no | failed point: server crashed", md)
            out = root / "position-norun"
            self.assertEqual(quiet_main(position_argv(root, table, out, [root / "norun"])), 0)
            (r,) = json.loads((out / "positioning.json").read_text())["repetitions"]
            self.assertEqual((r["admissible"], r["config"]), (False, "agentic-tp2-fp8"))
            self.assertEqual(r["reasons"][0], "failed point: stopped while queued (run status 'not-started')")

    def test_complete_point_is_kept_without_marker(self):
        with scratch() as root:
            run, rec = self.make_run(root)
            (run / "agentic-c64" / "agentic-c64.json").write_text('{"request_metrics": {}}')
            (run / "measure/agentic-c64/admission").mkdir(parents=True)
            (run / "measure/agentic-c64/record.json").write_text("{}")
            (run / "measure/agentic-c64/admission/samples.jsonl").write_text("{}\n")
            dest = root / "point"
            self.keep(str(run), str(rec), "agentic-c64", str(dest))
            for name in ("agentic-c64.json", "measure/agentic-c64/record.json", "aiperf/aiperf.log",
                         "client-2.stderr.log", "lease/lease-1/job.json"):
                self.assertTrue((dest / name).is_file(), name)
            self.assertFalse((dest / "failed.json").exists())
            self.assertFalse((dest / "measure/agentic-c64/admission/samples.jsonl").exists())
            # the window's samples are kept gzipped, for gpu_admission.py rejudge
            self.assertEqual(gzip.decompress((dest / "measure/agentic-c64/admission/samples.jsonl.gz").read_bytes()),
                             b"{}\n")
            self.assertIn("./measure/agentic-c64/admission/samples.jsonl.gz", (dest / "SHA256SUMS").read_text())
            # a run without snapshot clients keeps no snapshot directory
            self.assertEqual(sorted(p.name for p in dest.glob("snapshot-*")), [])

    def test_snapshot_windows_are_kept(self):
        """An hour's snapshot clients (manage_server.py's kind "snapshot": snapshot-first and snapshot-last, each a
        gpu_admission.py window) are kept as DEST/snapshot-<name>/ with verdict.json, window.json and the samples
        gzipped, as the load window's are (r6-hour: points/r6-hour-h1 had no snapshot directory)."""
        with scratch() as root:
            run, rec = self.make_run(root)
            (run / "agentic-c64" / "agentic-c64.json").write_text('{"request_metrics": {}}')
            (run / "measure/agentic-c64").mkdir(parents=True)
            (run / "measure/agentic-c64/record.json").write_text("{}")
            for name in ("snapshot-first", "snapshot-last"):
                (run / name).mkdir()
                (run / name / "verdict.json").write_text(json.dumps({"admissible": True, "name": name}))
                (run / name / "window.json").write_text("{}")
                (run / name / "samples.jsonl").write_text(f'{{"t": 1, "name": "{name}"}}\n')
            dest = root / "point"
            self.keep(str(run), str(rec), "agentic-c64", str(dest))
            sums = (dest / "SHA256SUMS").read_text()
            for name in ("snapshot-first", "snapshot-last"):
                self.assertEqual(json.loads((dest / name / "verdict.json").read_text()),
                                 {"admissible": True, "name": name})
                self.assertTrue((dest / name / "window.json").is_file())
                self.assertFalse((dest / name / "samples.jsonl").exists())
                self.assertEqual(gzip.decompress((dest / name / "samples.jsonl.gz").read_bytes()),
                                 f'{{"t": 1, "name": "{name}"}}\n'.encode())
                for f in ("verdict.json", "window.json", "samples.jsonl.gz"):
                    self.assertIn(f"./{name}/{f}", sums)
            # --failed keeps them too
            self.keep("--failed", "x", str(run), str(rec), "agentic-c64", str(root / "failed"))
            self.assertTrue((root / "failed" / "snapshot-last" / "samples.jsonl.gz").is_file())

    def test_point_without_aggregate_or_marker_still_errors(self):
        with scratch() as root:
            (root / "point").mkdir()
            table = table_json(root, REF)
            with self.assertRaises(SystemExit) as raised:
                rt.main(position_argv(root, table, root / "out", [root / "point"]))
            self.assertIn("no failed.json", str(raised.exception))


@NEEDS_TOOLKIT
class KeepPointEmitRecord(unittest.TestCase):
    """keep_point.sh keeps the emit record as *.emit.json, the only name the toolkit's gpu_admission.py
    point_layout() reads (r5-ep8 kept a point with it named emit.json and rejudge --kv-table found no layout)."""

    make_run, keep = FailedPoint.make_run, FailedPoint.keep

    def complete_run(self, root: Path) -> tuple[Path, Path]:
        run, rec = self.make_run(root)
        (run / "agentic-c64" / "agentic-c64.json").write_text('{"request_metrics": {}}')
        (run / "measure/agentic-c64").mkdir(parents=True)
        (run / "measure/agentic-c64/record.json").write_text("{}")
        return run, rec

    def layout(self, point: Path):
        out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                              "import gpu_admission as g; print(g.point_layout(sys.argv[2]))",
                              str(TOOLKIT / "serving"), str(point)], text=True, capture_output=True, check=True)
        return out.stdout.strip()

    def emit_record(self, path: Path, **extra) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"config": "/x/agentic-dp8ep8-petit-fp8-c1024.json", **extra}))
        return path

    def test_emit_json_is_kept_as_job_emit_json(self):
        with scratch() as root:
            run, rec = self.complete_run(root)
            emit = self.emit_record(root / "e" / "emit.json", emitted_job="/w/jobs/ep8-c1024.sh")
            job = root / "e" / "ep8-c1024.sh"
            job.write_text("#!/bin/sh\n")
            kept = self.keep(str(run), str(rec), "agentic-c64", str(root / "point"), str(job), str(emit))
            self.assertIn("keeping emit record", kept.stderr)
            names = sorted(p.name for p in (root / "point").iterdir() if p.is_file())
            self.assertIn("ep8-c1024.emit.json", names)
            self.assertIn("ep8-c1024.sh", names)
            self.assertNotIn("emit.json", names)
            self.assertEqual((root / "point" / "ep8-c1024.emit.json").read_bytes(), emit.read_bytes())
            self.assertIn("./ep8-c1024.emit.json", (root / "point" / "SHA256SUMS").read_text())
            self.assertEqual(self.layout(root / "point"), "agentic-dp8ep8-petit-fp8-c1024")
            # without emitted_job: RUN_DIR's name; --emit names a record of any name
            self.emit_record(root / "f" / "emit.json")
            self.keep(str(run), str(rec), "agentic-c64", str(root / "p2"), str(root / "f" / "emit.json"))
            self.assertTrue((root / "p2" / "run.emit.json").is_file())
            self.assertEqual(self.layout(root / "p2"), "agentic-dp8ep8-petit-fp8-c1024")
            other = self.emit_record(root / "g" / "record.json", emitted_job="/w/c512")
            self.keep("--emit", str(other), str(run), str(rec), "agentic-c64", str(root / "p3"))
            self.assertTrue((root / "p3" / "c512.emit.json").is_file())
            # --failed and --emit together
            self.keep("--failed", "crash", "--emit", str(other), str(run), str(rec), "agentic-c64", str(root / "p4"))
            self.assertTrue((root / "p4" / "c512.emit.json").is_file() and (root / "p4" / "failed.json").is_file())

    def test_the_otlp_sink_files_are_kept_when_the_run_has_them(self):
        """manage_server.py run --otlp-sink's spans, counters and log (OTLP_SINK_FILES) are kept and summed; a run
        without them keeps what it kept before, with no warning about them."""
        with scratch() as root:
            run, rec = self.complete_run(root)
            plain = self.keep(str(run), str(rec), "agentic-c64", str(root / "plain"))
            self.assertNotIn("otlp", plain.stderr)
            self.assertFalse(any("otlp" in p.name for p in (root / "plain").iterdir()))
            files = {"otlp-traces.jsonl": '{"span": {}}\n', "otlp-sink.json": '{"spans": 1}\n',
                     "otlp-sink.log": "otlp_sink: stopped\n"}
            for file, text in files.items():
                (run / file).write_text(text)
            self.keep(str(run), str(rec), "agentic-c64", str(root / "traced"))
            sums = (root / "traced" / "SHA256SUMS").read_text()
            for file, text in files.items():
                self.assertEqual((root / "traced" / file).read_text(), text)
                self.assertIn(f"./{file}", sums)

    def test_the_gateway_snapshots_are_kept_when_the_run_has_them(self):
        """server-job.sh's gateway /metrics snapshots (RUN/gateway/metrics-<UTC>.txt) are kept as DEST/gateway/ and
        summed, other files there left out; a run without them keeps what it kept before."""
        with scratch() as root:
            run, rec = self.complete_run(root)
            plain = self.keep(str(run), str(rec), "agentic-c64", str(root / "plain"))
            self.assertNotIn("gateway", plain.stderr)
            self.assertFalse((root / "plain" / "gateway").exists())
            (run / "gateway").mkdir()
            files = {f"metrics-20261226T0{m}0000Z.txt": f'smg_worker_requests_total{{worker="grpc://h:1@0"}} {m}\n'
                     for m in (7, 8)}
            for file, text in files.items():
                (run / "gateway" / file).write_text(text)
            (run / "gateway" / ".metrics-20261226T090000Z.part").write_text("partial\n")
            self.keep(str(run), str(rec), "agentic-c64", str(root / "gw"))
            sums = (root / "gw" / "SHA256SUMS").read_text()
            self.assertEqual(sorted(p.name for p in (root / "gw" / "gateway").iterdir()), sorted(files))
            self.assertEqual(len(sums.splitlines()), len((root / "plain" / "SHA256SUMS").read_text().splitlines()) + 2)
            for file, text in files.items():
                self.assertEqual((root / "gw" / "gateway" / file).read_text(), text)
                self.assertIn(f"./gateway/{file}", sums)

    def test_the_smoke_completion_and_routing_counters_are_kept_when_the_run_has_them(self):
        """smoke/smoke.json (the smoke client's completion) and routing.txt (a routing probe client step) are kept
        under the same names and summed, so a start check can re-judge the kept point; a run without them keeps
        what it kept before, with no warning about them, and an EvalScope point keeps them alike."""
        with scratch() as root:
            run, rec = self.complete_run(root)
            plain = self.keep(str(run), str(rec), "agentic-c64", str(root / "plain"))
            self.assertNotIn("smoke", plain.stderr)
            self.assertNotIn("routing", plain.stderr)
            self.assertFalse((root / "plain" / "smoke").exists() or (root / "plain" / "routing.txt").exists())
            files = {"smoke/smoke.json": '{"choices": [{"text": " Paris"}]}',
                     "routing.txt": 'smg_worker_selection_total{policy="consistent_hashing"} 2640\n'}
            for file, text in files.items():
                (run / file).parent.mkdir(parents=True, exist_ok=True)
                (run / file).write_text(text)
            kept = self.keep(str(run), str(rec), "agentic-c64", str(root / "started"))
            sums = (root / "started" / "SHA256SUMS").read_text()
            self.assertEqual(len(sums.splitlines()), len((root / "plain" / "SHA256SUMS").read_text().splitlines()) + 2)
            self.assertIn(f"{len(sums.splitlines())} files", kept.stdout)
            for file, text in files.items():
                self.assertEqual((root / "started" / file).read_text(), text)
                self.assertIn(f"./{file}", sums)
            (run / "gsm8k-1").mkdir()
            (run / "measure" / "gsm8k-1").mkdir(parents=True)
            (run / "measure" / "gsm8k-1" / "record.json").write_text("{}")
            self.keep("--eval", str(run), str(rec), "gsm8k-1", str(root / "eval"))
            for file, text in files.items():
                self.assertEqual((root / "eval" / file).read_text(), text)

    def test_named_emit_json_kept_as_named_and_no_record_warns(self):
        with scratch() as root:
            run, rec = self.complete_run(root)
            named = self.emit_record(root / "e" / "tp2-c64.emit.json")
            plain = self.emit_record(root / "e2" / "emit.json", config="/x/other.json")
            self.keep(str(run), str(rec), "agentic-c64", str(root / "point"), str(named), str(plain))
            self.assertTrue((root / "point" / "tp2-c64.emit.json").is_file())
            self.assertTrue((root / "point" / "emit.json").is_file())  # an *.emit.json is given: copied as named
            self.assertEqual(self.layout(root / "point"), "agentic-dp8ep8-petit-fp8-c1024")
            kept = self.keep(str(run), str(rec), "agentic-c64", str(root / "bare"))
            self.assertIn("warning: no emit record", kept.stderr)
            self.assertEqual(self.layout(root / "bare"), "None")

    def test_bad_or_ambiguous_emit_record_refused(self):
        with scratch() as root:
            run, rec = self.complete_run(root)
            noconf = root / "a" / "emit.json"
            noconf.parent.mkdir()
            noconf.write_text('{"gpu_count": 8}')
            notjson = root / "b" / "emit.json"
            notjson.parent.mkdir()
            notjson.write_text("server started\n")
            one, two = self.emit_record(root / "c" / "emit.json"), self.emit_record(root / "d" / "emit.json")
            clash = root / "e" / "run.emit.json"
            clash.parent.mkdir()
            clash.write_text("{}")
            cases = [((str(noconf),), 'has no "config"'), ((str(notjson),), "is not JSON"),
                     ((str(one), str(two)), "name the emit record with --emit"),
                     (("--emit", str(one), str(clash)), "which extra file")]
            for i, (extra, message) in enumerate(cases):
                emit_opt = list(extra[:2]) if extra[0] == "--emit" else []
                files = list(extra[2:]) if emit_opt else list(extra)
                dest = root / f"refused{i}"
                out = self.keep(*emit_opt, str(run), str(rec), "agentic-c64", str(dest), *files, check=False)
                self.assertEqual(out.returncode, 2, (extra, out.stderr))
                self.assertIn(message, out.stderr)
                self.assertFalse(dest.exists())
            self.assertEqual(self.keep("--emit", str(root / "absent.json"), str(run), str(rec), "agentic-c64",
                                       str(root / "x"), check=False).returncode, 2)


COMMAND = ("agentx profile --url http://127.0.0.1:31980 --model deepseek-ai/DeepSeek-V4.1-Flash "
           "--concurrency 1 --benchmark-duration {d} --extra-inputs '{{\"temperature\":1}}' "
           "--tokenizer-trust-remote-code --public-dataset semianalysis_cc_traces_weka_062126\n")


def kept_point(root: Path, configured: int | None, measured: float = 3599.77174, ts: str = TS_OLD,
               name: str | None = None, warmup: str | None = None) -> Path:
    """A point as keep_point.sh keeps it, reduced to what --position reads: the AgentX aggregate
    (a recorded TP4 C=1 point's throughput, latency and accounting), run.json with an admissible point
    verdict and TokenSpeed head TS, the emitted job's .emit.json (configuration agentic-tp4-fp8), and
    aiperf/benchmark_command.txt with --benchmark-duration CONFIGURED (None: no file) and, with WARMUP,
    --warmup-requests-per-lane WARMUP (InferenceX's fast mode: "1")."""
    point = root / (name or f"point-{configured}")
    (point / "aiperf").mkdir(parents=True)
    (point / "agentic-c1.json").write_text(json.dumps({
        "conc": 1, "num_gpus": 4,
        "request_accounting": {"records_total": 292, "records_profiled": 281, "records_dropped_total": 11,
                               "records_warmup_dropped": 11},
        "dataset": {"hf_dataset_name": "semianalysisai/cc-traces-weka-062126"},
        "request_metrics": {
            "throughput": {"duration_seconds": measured,
                           "per_gpu": {"total_tput_tps": 5556.77845, "output_tput_tps": 37.97956}},
            "latency": {"ttft": {"mean": 0.3, "p50": 0.25, "p90": 0.5}, "tpot": {"mean": 0.003},
                        "itl": {"p50": 0.003, "p90": 0.0032}}}}))
    (point / "run.json").write_text(json.dumps({
        "status": "ok", "tokenspeed_source_check": {"status": "ok", "head": ts},
        "amd_tracking_source": {"head": AMD},
        "points": [{"measure": "agentic-c1", "admissible": True}]}))
    (point / "tp4-c1.emit.json").write_text(json.dumps({"config": "/x/agentic-tp4-fp8.json", "gpu_count": 4}))
    if configured is not None:
        command = COMMAND.format(d=configured)
        if warmup is not None:
            command = command.replace(" --tokenizer", f" --warmup-requests-per-lane {warmup} --tokenizer")
        (point / "aiperf" / "benchmark_command.txt").write_text(command)
    return point


class DurationRule(unittest.TestCase):
    """The scenario's duration is the configured agentx profile --benchmark-duration (3600 s), not the
    measured duration_seconds, which a complete 3600 s profile can fall just short of."""

    def test_configured_duration_read_from_benchmark_command(self):
        with scratch() as root:
            self.assertEqual(rt.configured_benchmark_duration(kept_point(root, 3600)), 3600.0)
            self.assertIsNone(rt.configured_benchmark_duration(kept_point(root, None)))
            other = root / "eq"
            (other / "aiperf").mkdir(parents=True)
            (other / "aiperf" / "benchmark_command.txt").write_text("agentx profile --benchmark-duration=300\n")
            self.assertEqual(rt.configured_benchmark_duration(other), 300.0)

    def test_configured_3600_measured_3599_77_counts(self):
        self.assertEqual(rt.duration_reasons(3600.0, 3599.77174, 3600.0), [])

    def test_configured_300_does_not_count(self):
        self.assertEqual(rt.duration_reasons(300.0, 299.5, 3600.0),
                         ["configured --benchmark-duration 300 s < 3600 s (not the scenario's AgentX profile)"])

    def test_configured_warmup_read_from_benchmark_command(self):
        with scratch() as root:
            self.assertIsNone(rt.configured_warmup_per_lane(kept_point(root, 3600)))
            self.assertIsNone(rt.configured_warmup_per_lane(kept_point(root, None)))
            self.assertEqual(rt.configured_warmup_per_lane(kept_point(root, 1200, warmup="1")), "1")
            other = root / "eq"
            (other / "aiperf").mkdir(parents=True)
            (other / "aiperf" / "benchmark_command.txt").write_text("agentx profile --warmup-requests-per-lane=3\n")
            self.assertEqual(rt.configured_warmup_per_lane(other), "3")
        self.assertEqual(rt.warmup_reasons(None), [])
        self.assertEqual(rt.warmup_reasons("1"), ["warmup --warmup-requests-per-lane 1 (InferenceX's fast mode), "
                                                  "not the scenario's (the agentx preset's) warmup"])

    def test_no_configured_duration_does_not_count(self):
        (reason,) = rt.duration_reasons(None, 3599.77, 3600.0)
        self.assertIn("no configured --benchmark-duration", reason)


def recorded_argv(point: Path, argv: list[str], env: dict | None = None, emit: bool = False) -> Path:
    """A point's recorded server command: run.json's recipe_argv record as manage_server.py keeps it (the
    --print-argv output, argv lines and env lines before the JSON record line), or (emit) the *.emit.json's."""
    point.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": 1, "argv": argv, "env": env or {}}
    if emit:
        (point / "job.emit.json").write_text(json.dumps({"config": "/c/x.json", "recipe_argv": record}))
        return point
    run = json.loads((point / "run.json").read_text()) if (point / "run.json").is_file() else {}
    output = "\n".join(argv + [f"env {k}={v}" for k, v in (env or {}).items()] + [json.dumps(record)])
    run["records"] = {"recipe_argv": {"command": "bash recipe.sh --print-argv", "rc": 0, "output": output}}
    (point / "run.json").write_text(json.dumps(run))
    return point


class ForcedAcceptance(unittest.TestCase):
    """cells.md's "(forced X)": each point's own forced acceptance, read from the server command it recorded."""

    def test_tokenspeed_flag_in_run_json_before_the_emitted_job(self):
        with scratch() as tmp:
            point = tmp / "p"
            recorded_argv(point, ["serve", "--synthetic-acceptance-length", "3.51"], emit=True)
            recorded_argv(point, ["serve", "--speculative-config", '{"method":"dspark","num_speculative_tokens":5}',
                                  "--synthetic-acceptance-length", "2.8", "--port", "1"])
            run = json.loads((point / "run.json").read_text())
            self.assertEqual(rt.forced_acceptance(point, run), {"value": 2.8, "setting": "--synthetic-acceptance-length",
                                                                "source": "run.json recipe_argv"})
            self.assertEqual(rt.forced_acceptance(point, None)["value"], 3.51)  # the emitted job's when no run.json

    def test_reference_engines_settings(self):
        with scratch() as tmp:
            vllm = recorded_argv(tmp / "vllm", ["-m", "vllm", "--speculative-config", json.dumps(
                {"method": "dspark", "rejection_sample_method": "synthetic", "synthetic_acceptance_length": 3.0})],
                emit=True)
            self.assertEqual(rt.forced_acceptance(vllm, None),
                             {"value": 3.0, "setting": "--speculative-config synthetic_acceptance_length",
                              "source": "emit.json recipe_argv"})
            sglang = recorded_argv(tmp / "sglang", ["-m", "sglang.launch_server", "--port", "1"],
                                   {"SGLANG_SIMULATE_ACC_LEN": "2.5", "SGLANG_SIMULATE_ACC_METHOD": "match-expected"})
            self.assertEqual(rt.forced_acceptance(sglang, json.loads((sglang / "run.json").read_text()))["value"], 2.5)

    def test_absent_is_unknown(self):
        with scratch() as tmp:
            point = recorded_argv(tmp / "p", ["serve", "--port", "1"])
            self.assertEqual(rt.forced_acceptance(point, json.loads((point / "run.json").read_text())),
                             {"value": None, "setting": None, "source": None})
        self.assertEqual(rt.forced_cell([None]), "(forced unknown)")
        self.assertEqual(rt.forced_cell([]), "(forced unknown)")
        self.assertEqual(rt.forced_cell([3.51]), "(forced 3.51)")
        self.assertEqual(rt.forced_cell([2.8, None]), "(forced 2.8, unknown)")


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
class PositionEndToEnd(unittest.TestCase):
    """--position over kept_point fixtures with InferenceX's metric and error-rate code."""

    def position(self, root: Path, points: list[Path], *extra: str) -> tuple[dict, str]:
        out = root / f"out{len(list(root.glob('out*')))}"
        quiet_main(position_argv(INFERENCEX, table_json(root, REF), out, points, *extra))
        return json.loads((out / "positioning.json").read_text()), (out / "positioning.md").read_text()

    def test_position_counts_configured_3600_and_smoke_rule_still_works(self):
        with scratch() as root:
            full, smoke = kept_point(root, 3600), kept_point(root, 300, measured=299.5)
            doc, _ = self.position(root, [full, smoke])
            reps = {r["dir"]: r for r in doc["repetitions"]}
            self.assertEqual((reps[str(full)]["admissible"], reps[str(full)]["reasons"],
                              reps[str(full)]["benchmark_duration_s"], reps[str(full)]["duration_s"]),
                             (True, [], 3600.0, 3599.77174))
            self.assertEqual((reps[str(smoke)]["admissible"], reps[str(smoke)]["reasons"]),
                             (False, ["configured --benchmark-duration 300 s < 3600 s "
                                      "(not the scenario's AgentX profile)"]))
            self.assertEqual(doc["rule"]["min_benchmark_duration_s"], 3600.0)
            (group,) = doc["groups"]
            self.assertEqual((group["n_admissible"], group["n_total"]), (1, 2))
            # the smoke use: --min-duration-s 300 --min-repetitions 1 admits the 300 s profile too
            doc, md = self.position(root, [full, smoke], "--min-duration-s", "300", "--min-repetitions", "1")
            self.assertTrue(all(r["admissible"] for r in doc["repetitions"]))
            self.assertEqual(doc["rule"]["min_benchmark_duration_s"], 300.0)
            self.assertIn("| configured s | duration s |", md)
            self.assertIn("| 3600 | 3599.8 |", md)

    def test_cells_print_each_points_own_forced_acceptance(self):
        """The defect: cells.md printed "(forced 3.51)" for every point; a point forced to 2.8 prints 2.8, a point
        whose record sets none prints unknown, each recorded per repetition and per group."""
        with scratch() as root:
            forced = recorded_argv(kept_point(root, 3600, name="forced-2.8"),
                                   ["serve", "--synthetic-acceptance-length", "2.8"])
            (forced / "agentic-c1.acceptance.json").write_text(json.dumps({"acceptance_length": 2.79}))
            doc, _ = self.position(root, [forced], "--min-repetitions", "1", "--cells")
            out = root / "out0"
            (rep_,) = doc["repetitions"]
            self.assertEqual((rep_["forced_acceptance_length"], rep_["forced_acceptance"]["setting"]),
                             (2.8, "--synthetic-acceptance-length"))
            self.assertEqual(doc["groups"][0]["forced_acceptance_length"], [2.8])
            cells_md = (out / "cells.md").read_text()
            self.assertIn("| 2.79 (forced 2.8) |", cells_md)
            self.assertNotIn("3.51", cells_md)
            unknown = kept_point(root, 3600, name="no-record")
            doc, _ = self.position(root, [unknown], "--min-repetitions", "1", "--cells")
            self.assertIsNone(doc["repetitions"][0]["forced_acceptance_length"])
            self.assertIn("(forced unknown)", (root / "out1" / "cells.md").read_text())

    def test_cells_of_a_reference_engines_point(self):
        """The defect: --cells with --engine-point raised TypeError on the point's absent TokenSpeed commit; it
        prints '-' there and the engine's own forced acceptance (vLLM's --speculative-config)."""
        with scratch() as root:
            point = kept_point(root, 3600, name="vllm-full")
            agg = json.loads((point / "agentic-c1.json").read_text())
            (point / "agentic-c1.json").write_text(json.dumps({**agg, "framework": "vllm"}))
            run = json.loads((point / "run.json").read_text())
            del run["tokenspeed_source_check"]
            (point / "run.json").write_text(json.dumps(run))
            recorded_argv(point, ["-m", "vllm.entrypoints.cli.main", "serve", "--speculative-config",
                                  json.dumps({"method": "dspark", "synthetic_acceptance_length": 3.2})])
            doc, _ = self.position(root, [point], "--min-repetitions", "1", "--engine-point", "--cells")
            cells_md = (root / "out0" / "cells.md").read_text()
            self.assertIn(f"| agentic-tp4-fp8 | - / {AMD[:8]} | 1 of 1 |", cells_md)
            self.assertIn("(forced 3.2)", cells_md)

    def test_a_fast_warmup_point_is_labelled_and_never_admissible(self):
        """A point of InferenceX's fast mode (--warmup-requests-per-lane 1, 1200 s) is its own configuration
        (<config>+warmup1) and not admissible for its warmup, even where --min-duration-s admits its profile."""
        with scratch() as root:
            full = kept_point(root, 3600)
            fast = kept_point(root, 1200, measured=1230.0, name="fast", warmup="1")
            short = kept_point(root, 1200, measured=1230.0, name="short")
            for extra in ((), ("--min-duration-s", "1200", "--min-repetitions", "1")):
                with self.subTest(extra=extra):
                    doc, md = self.position(root, [full, fast, short], *extra)
                    reps = {Path(r["dir"]).name: r for r in doc["repetitions"]}
                    self.assertEqual(reps["fast"]["config"], "agentic-tp4-fp8+warmup1")
                    self.assertEqual((reps["point-3600"]["config"], reps["short"]["config"]),
                                     ("agentic-tp4-fp8", "agentic-tp4-fp8"))
                    self.assertFalse(reps["fast"]["admissible"])
                    self.assertIn("warmup --warmup-requests-per-lane 1 (InferenceX's fast mode), not the scenario's "
                                  "(the agentx preset's) warmup", reps["fast"]["reasons"])
                    self.assertEqual(reps["short"]["admissible"], bool(extra))
                    self.assertEqual(sorted(g["config"] for g in doc["groups"]),
                                     ["agentic-tp4-fp8", "agentic-tp4-fp8+warmup1"])
                    self.assertIn("agentic-tp4-fp8+warmup1", md)
            # without its agentx argv, run.json's point entry ("warmup": "infx-fast", manage_server.py
            # --fast-warmup-measure) labels it the same; --profile-cut-s never pools it (not screen-eligible), while the
            # standard short point stays a screen; --cells and --curve keep it apart, the curve on the full point only
            bare = kept_point(root, None, measured=1230.0, name="fast-bare")
            run = json.loads((bare / "run.json").read_text())
            run["points"][0]["warmup"] = "infx-fast"
            (bare / "run.json").write_text(json.dumps(run))
            doc, md = self.position(root, [full, fast, short, bare], "--min-repetitions", "1", "--profile-cut-s", "300",
                                    "--cells", "--curve", "--target", str(REF["id"]))
            out = root / f"out{len(list(root.glob('out*'))) - 1}"
            reps = {Path(r["dir"]).name: r for r in doc["repetitions"]}
            self.assertEqual(reps["fast-bare"]["config"], "agentic-tp4-fp8+warmup1")
            self.assertEqual({n: r["profile_cut"]["screen_eligible"] for n, r in reps.items()},
                             {"point-3600": True, "short": True, "fast": False, "fast-bare": False})
            (fast_group,) = [g for g in doc["profile_cut"]["groups"] if g["config"].endswith("+warmup1")]
            self.assertEqual(fast_group["n"], 0)
            cells = json.loads((out / "cells.json").read_text())
            (cell,) = cells["cells"] if isinstance(cells, dict) and "cells" in cells else cells
            self.assertEqual(cell["best"]["config"], "agentic-tp4-fp8")
            self.assertEqual([g["config"] for g in cell["others"]], ["agentic-tp4-fp8+warmup1"])
            curve = json.loads((out / "curve.json").read_text())
            self.assertEqual([p["config"] for p in curve["points"]], ["agentic-tp4-fp8"])
            # manage_server.py --client-warmup-requests NAME=3: run.json's point entry "warmup": "per-lane-3" labels
            # a point without its agentx argv <config>+warmup3, not admissible for its warmup
            per_lane = kept_point(root, None, measured=1230.0, name="warmup3-bare")
            run = json.loads((per_lane / "run.json").read_text())
            run["points"][0]["warmup"] = "per-lane-3"
            (per_lane / "run.json").write_text(json.dumps(run))
            doc3, _ = self.position(root, [full, per_lane], "--min-repetitions", "1")
            reps3 = {Path(r["dir"]).name: r for r in doc3["repetitions"]}
            self.assertEqual(reps3["warmup3-bare"]["config"], "agentic-tp4-fp8+warmup3")
            self.assertFalse(reps3["warmup3-bare"]["admissible"])
            self.assertIn("warmup --warmup-requests-per-lane 3, not the scenario's (the agentx preset's) warmup",
                          reps3["warmup3-bare"]["reasons"])
            # curve.json records the positioning rule (admission tree, KV table) beside the curve rule
            self.assertEqual(curve["positioning_rule"], doc["rule"])
            self.assertNotEqual(curve["rule"], doc["rule"])

    def test_engine_point_waives_the_tokenspeed_check_and_lists_run_over_row_ratios(self):
        """A reference engine's run (aggregate framework sglang, run.json without tokenspeed_source_check):
        without --engine-point it is not admissible for that reason and nothing is added; with it, it is admissible,
        a run without the check whose framework is not a reference engine's still is not, and repetition_ratios
        lists every repetition, admissible or not, beside REF (same GPU count and concurrency), value / row; a
        present check that is not ok still refuses a reference engine's run."""
        def engine_point(root, configured, name, framework, check=None, **kw):
            point = kept_point(root, configured, name=name, **kw)
            agg = json.loads((point / "agentic-c1.json").read_text())
            (point / "agentic-c1.json").write_text(json.dumps({**agg, "framework": framework}))
            run = json.loads((point / "run.json").read_text())
            run["tokenspeed_source_check"] = check
            if check is None:
                del run["tokenspeed_source_check"]
            (point / "run.json").write_text(json.dumps(run))
            return point

        with scratch() as root:
            full = engine_point(root, 3600, "sglang-full", "sglang")
            smoke = engine_point(root, 300, "vllm-smoke", "vllm", measured=299.5)
            other = engine_point(root, 3600, "other-full", "tokenspeed")
            dirty = engine_point(root, 3600, "sglang-dirty", "sglang", check={"status": "dirty"})
            atom = engine_point(root, 3600, "atom-full", "atom")
            doc, md = self.position(root, [full], "--min-repetitions", "1")
            self.assertEqual(doc["repetitions"][0]["reasons"], ["tokenspeed_source_check None"])
            self.assertNotIn("repetition_ratios", doc)
            self.assertNotIn("engine_point_frameworks", doc["rule"])
            self.assertNotIn("framework", doc["repetitions"][0])
            self.assertNotIn("--engine-point", md)
            doc, md = self.position(root, [full, smoke, other, dirty, atom], "--min-repetitions", "1", "--engine-point")
            self.assertEqual(doc["rule"]["engine_point_frameworks"], ["atom", "sglang", "vllm"])
            reps = {r["point"]: r for r in doc["repetitions"]}
            self.assertEqual((reps["sglang-full"]["admissible"], reps["sglang-full"]["reasons"],
                              reps["sglang-full"]["framework"]), (True, [], "sglang"))
            self.assertEqual((reps["atom-full"]["admissible"], reps["atom-full"]["framework"]), (True, "atom"))
            self.assertEqual(reps["vllm-smoke"]["reasons"], ["configured --benchmark-duration 300 s < 3600 s "
                                                             "(not the scenario's AgentX profile)"])
            self.assertEqual(reps["other-full"]["reasons"], ["tokenspeed_source_check None"])
            self.assertEqual(reps["sglang-dirty"]["reasons"], ["tokenspeed_source_check 'dirty'"])
            ratios = {x["point"]: x for x in doc["repetition_ratios"]}
            self.assertEqual(sorted(ratios), ["atom-full", "other-full", "sglang-dirty", "sglang-full", "vllm-smoke"])
            for name, x in ratios.items():
                self.assertEqual((x["id"], x["admissible"], x["framework"]),
                                 (REF["id"], reps[name]["admissible"], reps[name]["framework"]))
                self.assertAlmostEqual(x["ratios"]["tput_per_gpu"], reps[name]["tput_per_gpu"] / REF["tput_per_gpu"])
                self.assertIsNone(x["ratios"]["ttft_p90_s"])  # REF has no TTFT
            self.assertIn("### Each repetition against the published rows (--engine-point", md)
            self.assertIn("| vllm-smoke (no SHA256SUMS) | vllm | no | vllm TP4 #448426 | total tput/GPU (tok/s) | "
                          "5556.8 | 8085.9 | 0.6872 |", md)

    def test_engine_point_ratios_requests_and_server_prefix_cache_hit(self):
        """--engine-point also sets the run's completed requests and server GPU prefix-cache hit rate (the aggregate's
        server_metrics, as InferenceX publishes total_requests_completed and server_gpu_cache_hit_rate) beside the
        row's requests and server_gpu_cache_hit_rate (r9-c-vllm's 111,807 / 112,412 and 0.959210 / 0.958910)."""
        with scratch() as root:
            point = kept_point(root, 3600, name="vllm-dep8")
            agg = json.loads((point / "agentic-c1.json").read_text())
            agg.update(framework="vllm", server_metrics={"tokens": {"requests_completed": 111807},
                                                         "cache": {"gpu_cache_hit_rate": 0.95921}})
            (point / "agentic-c1.json").write_text(json.dumps(agg))
            run = json.loads((point / "run.json").read_text())
            del run["tokenspeed_source_check"]
            (point / "run.json").write_text(json.dumps(run))
            ref = {**REF, "requests": 112412, "server_gpu_cache_hit_rate": 0.95891}
            out = root / "out"
            quiet_main(position_argv(INFERENCEX, table_json(root, ref), out, [point], "--min-repetitions", "1",
                                     "--engine-point"))
            doc = json.loads((out / "positioning.json").read_text())
            md = (out / "positioning.md").read_text()
            (r,) = doc["repetitions"]
            self.assertEqual((r["requests"], r["server_gpu_cache_hit_rate"]), (111807, 0.95921))
            (x,) = doc["repetition_ratios"]
            self.assertAlmostEqual(x["ratios"]["requests"], 111807 / 112412)
            self.assertAlmostEqual(x["ratios"]["server_gpu_cache_hit_rate"], 0.95921 / 0.95891)
            self.assertEqual(x["row_values"]["requests"], 112412)
            self.assertIn("| requests (completed, profile) | 111807 | 112412 | 0.9946 |", md)
            self.assertIn("| server prefix-cache hit (GPU) | 0.9592 | 0.9589 | 1.0003 |", md)
            # without --engine-point neither value is recorded
            out2 = root / "out2"
            quiet_main(position_argv(INFERENCEX, table_json(root, ref), out2, [point], "--min-repetitions", "1"))
            (r2,) = json.loads((out2 / "positioning.json").read_text())["repetitions"]
            self.assertNotIn("requests", r2)
            self.assertNotIn("server_gpu_cache_hit_rate", r2)

    def test_failed_point_with_an_empty_aggregate_is_listed_not_admissible(self):
        """The defect (a8-c256, a8-c128): a point keep_point.sh --failed kept beside the aggregate an AgentX
        client wrote after profiling no request (request_metrics.throughput = {}) raised KeyError 'per_gpu' in
        InferenceX's values(); it is listed as not admissible with no metric value, the failed reason first, the
        --curve target is "no data" and --engine-point lists it beside the row."""
        with scratch() as root:
            point = root / "failed-empty"
            point.mkdir()
            (point / "failed.json").write_text(json.dumps({"measure": "agentic-c1", "reason": "server crash",
                                                           "run_status": "client-failed"}))
            (point / "agentic-c1.json").write_text(json.dumps({"conc": 1, "num_gpus": 4, "request_metrics": {
                "latency": {"ttft": {}, "itl": {}}, "throughput": {}}}))
            doc, md = self.position(root, [point], "--engine-point", "--curve", "--target", str(REF["id"]))
            (r,) = doc["repetitions"]
            self.assertEqual((r["admissible"], r["gpus"], r["conc"]), (False, 4, 1))
            self.assertEqual(r["reasons"][:2], ["failed point: server crash (run status 'client-failed')",
                                                "aggregate has no per-GPU throughput "
                                                "(request_metrics.throughput.per_gpu)"])
            self.assertEqual({m: r[m] for m, _, _ in rt.POSITION_METRICS},
                             dict.fromkeys((m for m, _, _ in rt.POSITION_METRICS), None))
            self.assertIn("| no | failed point: server crash (run status 'client-failed'); aggregate has no", md)
            (x,) = doc["repetition_ratios"]
            self.assertEqual((x["id"], x["admissible"], x["ratios"]["tput_per_gpu"]), (REF["id"], False, None))
            curve = json.loads((root / "out0" / "curve.json").read_text())
            (target,) = curve["targets"]
            self.assertEqual((target["verdict"], target["reason"]), ("no data", "no curve point"))

    def test_position_splits_points_at_different_tokenspeed_heads(self):
        """Two kept points identical except run.json's tokenspeed_source_check.head: two groups, each
        heading and repetition row naming its commits."""
        with scratch() as root:
            a, b_new = kept_point(root, 3600, name="a"), kept_point(root, 3600, name="b-new", ts=TS_NEW)
            doc, md = self.position(root, [a, b_new], "--min-repetitions", "1")
            self.assertEqual(sorted((g["tokenspeed_commit"], g["amd_tracking_commit"], g["n_admissible"])
                                    for g in doc["groups"]), [(TS_NEW, AMD, 1), (TS_OLD, AMD, 1)])
            self.assertEqual({r["dir"]: r["tokenspeed_commit"] for r in doc["repetitions"]},
                             {str(a): TS_OLD, str(b_new): TS_NEW})
            self.assertIn(f"C=1, TokenSpeed {TS_OLD}, amd-tracking {AMD}: 1 admissible of 1", md)
            self.assertIn(f"C=1, TokenSpeed {TS_NEW}, amd-tracking {AMD}: 1 admissible of 1", md)
            self.assertIn(f"| 4 | 1 | {TS_NEW} | {AMD} |", md)

    def test_point_labelled_by_basename_and_sha256sums_not_host_path(self):
        """positioning.md names a point by its directory's basename and its SHA256SUMS' SHA-256, never by the
        host path; the json keeps the label beside the directory as given."""
        with scratch() as root:
            kept, bare = kept_point(root, 3600, name="req-a"), kept_point(root, 3600, name="req-b")
            (kept / "SHA256SUMS").write_text("0" * 64 + "  ./agentic-c1.json\n")
            sums = hashlib.sha256((kept / "SHA256SUMS").read_bytes()).hexdigest()
            profile_export(kept, EXPORT)
            doc, md = self.position(root, [kept, bare], "--min-repetitions", "1", "--profile-cut-s", "300")
            self.assertEqual([(r["point"], r["point_sha256sums"], r["dir"]) for r in doc["repetitions"]],
                             [("req-a", sums, str(kept)), ("req-b", None, str(bare))])
            self.assertIn(f"| req-a (SHA256SUMS {sums}) | agentic-c1 | agentic-tp4-fp8 | 4 | 1 |", md)
            self.assertIn("| req-b (no SHA256SUMS) | agentic-c1 | agentic-tp4-fp8 | 4 | 1 |", md)
            self.assertIn(f"| req-a (SHA256SUMS {sums}) | agentic-c1 | yes |", md)  # the screen-cut table
            self.assertEqual(doc["profile_cut"]["groups"][0]["points"],  # req-b has no export: not a member
                             [{"point": "req-a", "point_sha256sums": sums}])
            self.assertNotIn(str(root), md)

    def test_stored_verdict_reason_names_the_failed_window_and_its_violations(self):
        """Without --admission-from, a point whose only failure is its measurement window's sampler gaps gives
        that window and its violations as the reason, the verdict's basis in parentheses."""
        with scratch() as root:
            point = kept_point(root, 3600, name="gaps")
            run = json.loads((point / "run.json").read_text())
            run["points"] = [{"measure": "agentic-c1", "admissible": False, "basis": "load window admissible",
                              "measurement_windows": {"agentic-c1": {"admissible": False,
                                                                     "kinds": {"sampler-gap": 2}}}}]
            (point / "run.json").write_text(json.dumps(run))
            doc, md = self.position(root, [point], "--min-repetitions", "1")
            self.assertEqual(doc["repetitions"][0]["reasons"],
                             ["measurement window inadmissible: sampler-gap ×2 (load window admissible)"])
            self.assertIn("| no | measurement window inadmissible: sampler-gap ×2 (load window admissible) |", md)

    def test_stored_verdict_reason_other_window_and_basis_only(self):
        point = {"admissible": False, "basis": "load window admissible", "measurement_windows": {
            "agentic-c1": {"admissible": True, "kinds": {}},
            "warmup": {"admissible": False, "kinds": {"foreign-pid": 1, "sampler-gap": 3}}}}
        self.assertEqual(rt.stored_point_reason(point, "agentic-c1"),
                         "measurement window warmup inadmissible: foreign-pid ×1, sampler-gap ×3 "
                         "(load window admissible)")
        self.assertEqual(rt.stored_point_reason({"admissible": False, "basis": "load window not admissible (x)",
                                                 "measurement_windows": {"agentic-c1": {"admissible": True}}},
                                                "agentic-c1"), "point verdict inadmissible (load window not admissible (x))")
        self.assertEqual(rt.stored_point_reason({"admissible": False, "basis": "foreign process"}, "agentic-c1"),
                         "point verdict inadmissible (foreign process)")


# No default: a host path here made the rejudge tests skip on any other host without saying why.
AMD_TREE = Path(os.environ.get("AMD_TRACKING_TREE", "/nonexistent-amd-tracking-tree"))
NEEDS_REJUDGE = unittest.skipUnless(
    (AMD_TREE / rt.ADMISSION_TOOL).is_file() and "def rejudge_point" in (AMD_TREE / rt.ADMISSION_TOOL).read_text(),
    "set AMD_TRACKING_TREE to an amd-tracking tree whose apps/shared/gpu_admission.py has rejudge")
GIB = 1 << 30


def admission_files(point: Path, gaps: dict[int, float], keep_samples: bool) -> str:
    """A kept point's admission files as manage_server.py and keep_point.sh leave them: load-window/verdict.json
    (admissible), measure/agentic-c1/admission/{window,verdict}.json with a strict verdict (a
    sampler gap voids) and, when keep_samples, samples.jsonl: one own rank on GPU 0, 2000 samples 0.5 s apart
    with the given gaps {sample index: seconds}; run.json's recorded point verdict inadmissible."""
    meta = {"gpu_ids": [0], "own_pgids": [500], "interval_s": 0.5, "max_gap_s": 1.0, "load": False}
    samples, t = [], 1_764_316_800.0
    for index in range(2000):
        t += gaps.get(index, 0.5) if index else 0.0
        samples.append({"t": t, "utc": f"t{index}", "cost_ms": 15.0, "busy": {"0": 100},
                        "kfd": {"1001": {"0": {"vram": 150 * GIB, "queues": 6, "cu_occupancy": 0, "sdma_us": 0}}},
                        "own": {"501": {"comm": "tokenspeed::sch", "drm_vram": 150 * GIB, "kfd_open": True,
                                        "pgid": 500}}})
    violations = [{"sample": i, "utc": f"t{i}", "kind": "sampler-gap", "pid": None, "gpu": None,
                   "detail": f"{s:.3f} s since sample {i - 1} > 1.0 s"} for i, s in sorted(gaps.items())]
    text = "".join(json.dumps(x) + "\n" for x in samples)
    verdict = {"admissible": not violations, "gpus": [0], "violations": violations, "foreign_at_start": [],
               "residents": {}, "tolerated": {}, "load_window": False,
               "own": {"pgids": [500], "kfd_pids": {"1001": "drm-vram-match:501"}},
               "window": {"start_utc": "2025-11-28T08:00:00Z", "end_utc": "2025-11-28T08:16:40Z",
                          "max_gap_limit_s": 1.0},
               "samples_file": {"path": "samples.jsonl", "sha256": hashlib.sha256(text.encode()).hexdigest()}}
    admission = point / "measure" / "agentic-c1" / "admission"
    admission.mkdir(parents=True)
    (admission / "window.json").write_text(json.dumps(meta))
    (admission / "verdict.json").write_text(json.dumps(verdict))
    if keep_samples:
        (admission / "samples.jsonl").write_text(text)
    (point / "load-window").mkdir()
    (point / "load-window" / "verdict.json").write_text(json.dumps(
        {"admissible": True, "violations": [], "foreign_at_start": [], "residents": {}, "tolerated": {},
         "load_window": True, "gpus": [0], "own": {"kfd_pids": {"1001": "x"}}}))
    run = json.loads((point / "run.json").read_text())
    run["points"] = [{"measure": "agentic-c1", "admissible": not violations, "basis": "load window admissible"}]
    (point / "run.json").write_text(json.dumps(run))
    return text


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
@NEEDS_REJUDGE
class AdmissionFrom(unittest.TestCase):
    """--admission-from re-derives admissibility through the named amd-tracking tree's gpu_admission.py."""

    position = PositionEndToEnd.position

    def test_gap_only_window_rejudged_admissible_and_listed(self):
        with scratch() as root:
            kept = kept_point(root, 3600, name="kept-samples")
            admission_files(kept, {1000: 4.189}, keep_samples=True)
            bare = kept_point(root, 3600, name="no-samples")
            admission_files(bare, {1000: 4.189}, keep_samples=False)
            files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            doc, md = self.position(root, [kept, bare], "--min-repetitions", "1")
            self.assertEqual([r["admissible"] for r in doc["repetitions"]], [False, False])  # recorded verdicts
            self.assertNotIn("sampler gaps", md)
            doc, md = self.position(root, [kept, bare], "--min-repetitions", "1",
                                    "--admission-from", str(AMD_TREE))
            self.assertEqual({p: p.read_bytes() for p in files}, files)  # the points are not modified
            reps = {Path(r["dir"]).name: r for r in doc["repetitions"]}
            commit = subprocess.run(["git", "-C", str(AMD_TREE), "rev-parse", "HEAD"], capture_output=True,
                                    text=True, check=True).stdout.strip()
            self.assertEqual(doc["rule"]["admission_from"]["commit"], commit)
            good = reps["kept-samples"]
            self.assertEqual((good["admissible"], good["reasons"]), (True, []))
            self.assertEqual(good["admission_rejudged"]["window_stored_admissible"], False)
            self.assertEqual([g["gap_s"] for g in good["admission_rejudged"]["gaps"]], [4.189])
            self.assertEqual(good["admission_rejudged"]["amd_tracking_commit"], commit)
            void = reps["no-samples"]
            self.assertFalse(void["admissible"])
            (reason,) = void["reasons"]
            self.assertIn("process_set_across_gaps, own_memory_across_gaps", reason)
            self.assertIn("unchecked", reason)
            self.assertIn("| 2025-11-28T08:08:23.689000Z 4.189 s (tolerated) |", md)
            self.assertIn("| t1000 4.189 s (not tolerated) |", md)
            self.assertIn(f"at amd-tracking {commit}", md)


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
@NEEDS_REJUDGE
class SealedSamples(unittest.TestCase):
    """--samples POINT_DIR:MEASURE=FILE hands a window's samples sealed outside the point to rejudge --samples."""

    position = PositionEndToEnd.position

    def test_sealed_samples_rejudge_admissible_and_listed_with_sha256(self):
        with scratch() as root:
            bare = kept_point(root, 3600, name="no-samples")
            text = admission_files(bare, {1000: 4.189}, keep_samples=False)
            sealed = root / "sealed-samples.jsonl"
            sealed.write_text(text)
            digest = hashlib.sha256(text.encode()).hexdigest()
            doc, md = self.position(root, [bare], "--min-repetitions", "1", "--admission-from", str(AMD_TREE))
            self.assertFalse(doc["repetitions"][0]["admissible"])  # without the sealed file: unchecked, void
            self.assertNotIn("sealed outside", md)
            doc, md = self.position(root, [bare], "--min-repetitions", "1", "--admission-from", str(AMD_TREE),
                                    "--samples", f"{bare}:agentic-c1={sealed}")
            (r,) = doc["repetitions"]
            self.assertEqual((r["admissible"], r["reasons"]), (True, []))
            self.assertEqual(r["admission_rejudged"]["samples_file"],
                             {"file": "sealed-samples.jsonl", "path": str(sealed), "sha256": digest})
            self.assertIn(f"sealed-samples.jsonl (sha256 {digest})", r["admission_rejudged"]["source"])
            self.assertIn("Window samples sealed outside the point: no-samples (no SHA256SUMS) agentic-c1 "
                          f"sealed-samples.jsonl sha256 {digest}", md)
            self.assertNotIn(str(root), md)
            self.assertIn("4.189 s (tolerated)", md)

    def test_wrong_samples_file_or_point_is_refused(self):
        with scratch() as root:
            bare = kept_point(root, 3600, name="no-samples")
            admission_files(bare, {1000: 4.189}, keep_samples=False)
            other = root / "other.jsonl"
            other.write_text("{}\n")
            with self.assertRaises(SystemExit) as refused:  # rejudge refuses a file whose SHA-256 differs
                self.position(root, [bare], "--admission-from", str(AMD_TREE),
                              "--samples", f"{bare}:agentic-c1={other}")
            self.assertIn("sha256", str(refused.exception))
            with self.assertRaises(SystemExit) as refused:
                self.position(root, [bare], "--admission-from", str(AMD_TREE),
                              "--samples", f"{root / 'elsewhere'}:agentic-c1={other}")
            self.assertIn("not a --point directory", str(refused.exception))
            with self.assertRaises(SystemExit):  # --samples needs --admission-from
                self.position(root, [bare], "--samples", f"{bare}:agentic-c1={other}")


class AdmissionTreeKinds(unittest.TestCase):
    """--admission-from names an amd-tracking tree (apps/shared/gpu_admission.py) or a toolkit tree (the
    serving/gpu_admission.py port), never both or neither; the file must be committed in either."""

    def tree(self, root: Path, *tools: Path) -> Path:
        repo = root / "tree"
        repo.mkdir()
        run_git(repo, "init", "-q")
        for tool in tools:
            (repo / tool).parent.mkdir(parents=True, exist_ok=True)
            (repo / tool).write_text("# rejudge\n")
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-q", "--allow-empty", "-m", "tools")
        return repo

    def test_toolkit_tree_recorded_with_owner_and_amd_tracking_tree_unchanged(self):
        with scratch() as tmp:
            repo = self.tree(tmp, rt.TOOLKIT_ADMISSION_TOOL)
            got = rt.admission_tree(repo)
            tool = repo.resolve() / "serving" / "gpu_admission.py"
            self.assertEqual(got, {"tree": str(repo.resolve()), "commit": run_git(repo, "rev-parse", "HEAD"),
                                   "tool": str(tool), "sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
                                   "owner": "toolkit", "relative": "serving/gpu_admission.py"})
            self.assertEqual(rt.admission_owner(got), "toolkit")
        with scratch() as tmp:
            repo = self.tree(tmp, rt.ADMISSION_TOOL)
            got = rt.admission_tree(repo)
            self.assertEqual(sorted(got), ["commit", "sha256", "tool", "tree"])  # no owner key: as before
            self.assertEqual(rt.admission_owner(got), "amd-tracking")

    def test_uncommitted_toolkit_tool_both_or_neither_refused(self):
        with scratch() as tmp:
            repo = self.tree(tmp, rt.TOOLKIT_ADMISSION_TOOL)
            (repo / rt.TOOLKIT_ADMISSION_TOOL).write_text("# changed\n")
            with self.assertRaises(SystemExit) as refused:
                rt.admission_tree(repo)
            self.assertIn("serving/gpu_admission.py has uncommitted changes", str(refused.exception))
        with scratch() as tmp:
            repo = self.tree(tmp, rt.TOOLKIT_ADMISSION_TOOL, rt.ADMISSION_TOOL)
            with self.assertRaises(SystemExit) as refused:
                rt.admission_tree(repo)
            self.assertIn("holds both", str(refused.exception))
        with scratch() as tmp:
            repo = self.tree(tmp)
            with self.assertRaises(SystemExit) as refused:
                rt.admission_tree(repo)
            self.assertIn("no apps/shared/gpu_admission.py (amd-tracking) or serving/gpu_admission.py (toolkit)",
                          str(refused.exception))

    def test_an_extracted_tree_is_refused_with_the_checkout_to_use(self):
        """A `git archive` extraction has no HEAD: refused with a message, not a CalledProcessError traceback
        (round 0008 a8-c384 and a8-c64-k8 ran --admission-from on one)."""
        with scratch() as tmp:
            repo = self.tree(tmp, rt.TOOLKIT_ADMISSION_TOOL)
            extract = tmp / "extract"
            extract.mkdir()
            archive = subprocess.run(["git", "-C", str(repo), "archive", "HEAD"], capture_output=True, check=True)
            subprocess.run(["tar", "-x", "-C", str(extract)], input=archive.stdout, check=True)
            with self.assertRaises(SystemExit) as refused:
                rt.admission_tree(extract)
            self.assertIn("not a git checkout", str(refused.exception))
            self.assertIn("git -C DIR checkout --detach <commit>", str(refused.exception))


NEEDS_TOOLKIT_REJUDGE = unittest.skipUnless(
    (TOOLKIT / rt.TOOLKIT_ADMISSION_TOOL).is_file()
    and "def rejudge_point" in (TOOLKIT / rt.TOOLKIT_ADMISSION_TOOL).read_text(),
    "set TOOLKIT_DIR to a toolkit checkout whose serving/gpu_admission.py has rejudge")


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
@NEEDS_REJUDGE
@NEEDS_TOOLKIT_REJUDGE
class ToolkitAdmissionFrom(unittest.TestCase):
    """The toolkit and amd-tracking agree on these sampled windows. Without samples only the toolkit
    treats the server's process set and memory across a gap as optional records (SAMPLER_GAP_RULE)."""

    position = PositionEndToEnd.position
    SAME = ("source", "stored_verdict_sha256", "window_stored_admissible", "window_admissible",
            "gaps", "gaps_tolerated", "gap_rule_failed", "point_admissible", "point_basis")

    def test_port_verdicts_with_and_without_samples_record_the_toolkit(self):
        with scratch() as root:
            points = []
            for name, gaps, keep in (("clean", {}, True), ("kept-samples", {1000: 4.189}, True),
                                     ("long-gap", {1000: 30.5}, True), ("no-samples", {1000: 4.189}, False)):
                points.append(kept_point(root, 3600, name=name))
                admission_files(points[-1], gaps, keep_samples=keep)
            amd, amd_md = self.position(root, points, "--min-repetitions", "1", "--admission-from", str(AMD_TREE))
            port, port_md = self.position(root, points, "--min-repetitions", "1", "--admission-from", str(TOOLKIT))
            amd_commit = run_git(AMD_TREE, "rev-parse", "HEAD")
            commit = run_git(TOOLKIT, "rev-parse", "HEAD")
            tool = TOOLKIT.resolve() / "serving" / "gpu_admission.py"
            self.assertEqual(port["rule"]["admission_from"],
                             {"tree": str(TOOLKIT.resolve()), "commit": commit, "tool": str(tool),
                              "sha256": hashlib.sha256(tool.read_bytes()).hexdigest(), "owner": "toolkit",
                              "relative": "serving/gpu_admission.py"})
            self.assertNotIn("owner", amd["rule"]["admission_from"])

            def repetitions(doc):
                return {Path(r["dir"]).name: r for r in doc["repetitions"]}

            original, toolkit = repetitions(amd), repetitions(port)
            self.assertEqual({k: v["admissible"] for k, v in original.items()},
                             {"clean": True, "kept-samples": True, "long-gap": False, "no-samples": False})
            self.assertEqual({k: v["admissible"] for k, v in toolkit.items()},
                             {"clean": True, "kept-samples": True, "long-gap": False, "no-samples": True})
            for name, t in toolkit.items():
                a = original[name]
                old, new = a["admission_rejudged"], t["admission_rejudged"]
                self.assertEqual(old["amd_tracking_commit"], amd_commit)
                self.assertEqual(new["toolkit_commit"], commit)
                self.assertNotIn("amd_tracking_commit", new)
                expected = {k: old.get(k) for k in self.SAME}
                if name == "no-samples":
                    self.assertEqual(old["gap_rule_failed"], ["process_set_across_gaps", "own_memory_across_gaps"])
                    self.assertEqual((old["window_admissible"], old["gaps_tolerated"], old["point_admissible"]),
                                     (False, False, False))
                    expected.update(window_admissible=True, gaps_tolerated=True, gap_rule_failed=[], point_admissible=True)
                    self.assertEqual(t["reasons"], [])
                else:
                    self.assertEqual([x.replace(f"gpu_admission.py at {amd_commit}", "JUDGE") for x in a["reasons"]],
                                     [x.replace(f"toolkit serving/gpu_admission.py at {commit}", "JUDGE")
                                      for x in t["reasons"]])
                self.assertEqual({k: new.get(k) for k in expected}, expected)
            (reason,) = toolkit["long-gap"]["reasons"]
            self.assertIn(f"toolkit serving/gpu_admission.py at {commit})", reason)
            self.assertIn("| t1000 4.189 s (tolerated) |", port_md)
            self.assertIn(f"by {tool} at toolkit {commit} (sha256 ", port_md)
            self.assertIn("| 2025-11-28T08:08:23.689000Z 4.189 s (tolerated) |", port_md)
            self.assertIn(f"at amd-tracking {amd_commit}", amd_md)


def profile_export(point: Path, records: list[tuple]) -> None:
    """aiperf/profile_export.jsonl of a point: per record (phase, issued_s, start_s, end_s, ttft_ms, itl_ms, isl, osl,
    error), times in seconds from an epoch base."""
    base = 1_764_316_800_000_000_000
    lines = []
    for phase, issued, start, end, ttft, itl, isl, osl, error in records:
        rec = {"metadata": {"benchmark_phase": phase, "credit_issued_ns": base + int(issued * 1e9),
                            "request_start_ns": base + int(start * 1e9), "request_end_ns": base + int(end * 1e9)},
               "metrics": {"time_to_first_token": {"value": ttft}, "inter_token_latency": {"value": itl},
                           "request_latency": {"value": (end - start) * 1e3},
                           "input_sequence_length": {"value": isl}, "output_sequence_length": {"value": osl}}}
        if error:
            rec["error"] = {"type": "x"}
        lines.append(json.dumps(rec) + "\n")
    (point / "aiperf" / "profile_export.jsonl").write_text("".join(lines))


# phase, issued s, start s, end s, TTFT ms, ITL ms, ISL, OSL, error
EXPORT = [("warmup", 0, 0, 50, 900, 9.0, 1000, 100, False),      # warmup: not a profiling record
          ("profiling", 100, 100, 200, 200, 3.0, 10000, 800, False),
          ("profiling", 210, 210, 290, 300, 3.2, 20000, 600, False),
          ("profiling", 300, 300, 350, 100, 2.8, 30000, 400, True),  # errored: dropped
          ("profiling", 360, 360, 399, 400, 3.4, 40000, 300, False),
          ("profiling", 405, 405, 600, 250, 3.1, 50000, 1000, False),
          ("profiling", 610, 610, 1000, 150, 2.9, 60000, 900, False)]


def pctl(values: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (InferenceX's infx.results.agentic.common.percentile)."""
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    f = int(k)
    return v[f] if f + 1 >= len(v) else v[f] + (k - f) * (v[f + 1] - v[f])


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
class ProfileCut(unittest.TestCase):
    """--profile-cut-s: InferenceX's metrics over the requests a profile of S s would have kept."""

    position = PositionEndToEnd.position

    def test_cut_keeps_requests_ending_by_t0_plus_s_and_uses_infx_metrics(self):
        with scratch() as root:
            point = kept_point(root, 3600, name="a")
            profile_export(point, EXPORT)
            doc, md = self.position(root, [point], "--min-repetitions", "1", "--profile-cut-s", "300", "1e6")
            pc = doc["repetitions"][0]["profile_cut"]
            self.assertTrue(pc["screen_eligible"])
            self.assertEqual(pc["t0_ns"], 1_764_316_800_000_000_000 + 100 * 10**9)  # earliest profiling credit
            cut = pc["cuts"]["300"]  # t0 + 300 s = 400 s: the requests ending at 200, 290 and 399 s
            self.assertEqual((cut["requests"], cut["duration_s"]), (3, 299.0))
            self.assertAlmostEqual(cut["output_tput_per_gpu"], (800 + 600 + 300) / 299.0 / 4)
            self.assertAlmostEqual(cut["tput_per_gpu"], (10800 + 20600 + 40300) / 299.0 / 4)
            self.assertAlmostEqual(cut["intvty_p90"], 1 / (pctl([3.0, 3.2, 3.4], 90) / 1e3))
            self.assertAlmostEqual(cut["intvty_median"], 1 / 3.2e-3)
            self.assertAlmostEqual(cut["ttft_p90_s"], pctl([0.2, 0.3, 0.4], 90))
            self.assertEqual(pc["cuts"]["1e+06"]["requests"], 5)
            (group,) = doc["profile_cut"]["groups"]
            self.assertEqual(group["n"], 1)
            self.assertEqual(group["summary"]["300"]["requests"], {"median": 3, "min": 3, "max": 3})
            self.assertEqual(group["summary"]["full"]["output_tput_per_gpu"]["median"], 37.97956)  # the aggregate
            self.assertEqual(doc["profile_cut"]["ratios"], [])
            self.assertIn("### Screen cuts (--profile-cut-s): a screen, never admissible, never a verdict", md)
            self.assertIn("| 300 | 3 | 1.4 | 59.9 | 297.6 | 312.5 | 0.380 | 0.300 |", md)

    def test_same_cut_ratio_between_groups_and_screen_eligibility(self):
        with scratch() as root:
            old, new = kept_point(root, 3600, name="old"), kept_point(root, 600, measured=599.0, name="new", ts=TS_NEW)
            profile_export(old, EXPORT)
            faster = [(p, i, s, e, t, itl * 0.9, isl, osl, err) for p, i, s, e, t, itl, isl, osl, err in EXPORT]
            profile_export(new, faster)
            void = kept_point(root, 3600, name="void", ts=TS_NEW)
            profile_export(void, faster)
            run = json.loads((void / "run.json").read_text())
            run["points"] = [{"measure": "agentic-c1", "admissible": False, "basis": "foreign process"}]
            (void / "run.json").write_text(json.dumps(run))
            doc, md = self.position(root, [old, new, void], "--min-repetitions", "1", "--profile-cut-s", "300",
                                    "--profile-cut-over", TS_OLD)
            reps = {Path(r["dir"]).name: r for r in doc["repetitions"]}
            # the 600 s profile is inadmissible only by the duration rule: a screen counts it, a summary does not
            self.assertFalse(reps["new"]["admissible"])
            self.assertTrue(reps["new"]["profile_cut"]["screen_eligible"])
            self.assertFalse(reps["void"]["profile_cut"]["screen_eligible"])
            (ratio,) = doc["profile_cut"]["ratios"]
            self.assertEqual(ratio["over"]["tokenspeed_commit"], TS_OLD)
            self.assertEqual(ratio["group"]["tokenspeed_commit"], TS_NEW)
            self.assertAlmostEqual(ratio["ratio"]["300"]["intvty_median"], 1 / 0.9)
            self.assertAlmostEqual(ratio["ratio"]["full"]["intvty_median"], 1.0)
            self.assertAlmostEqual(ratio["points_from_full"]["300"]["intvty_median"], 100 * (1 / 0.9 - 1))
            self.assertIn("| 300 | 1.000 (+0.0 pt) | 1.000 (+0.0 pt) | 1.111 (+11.1 pt) | 1.111 (+11.1 pt) |", md)
            groups = {g["tokenspeed_commit"]: g for g in doc["groups"]}
            self.assertEqual(groups[TS_NEW]["n_admissible"], 0)  # never admissible
            doc, _ = self.position(root, [old, new], "--min-repetitions", "1", "--profile-cut-s", "300")
            self.assertEqual(doc["profile_cut"]["ratios"][0]["over"]["tokenspeed_commit"], TS_NEW)  # default: first
            with self.assertRaises(SystemExit):
                self.position(root, [old, new], "--profile-cut-s", "300", "--profile-cut-over", "f" * 40)

    def test_without_options_no_screen_section(self):
        with scratch() as root:
            point = kept_point(root, 3600, name="a")
            profile_export(point, EXPORT)
            doc, md = self.position(root, [point], "--min-repetitions", "1")
            self.assertNotIn("profile_cut", doc)
            self.assertNotIn("profile_cut", doc["repetitions"][0])
            self.assertNotIn("Screen cuts", md)

    def test_point_without_export_is_listed(self):
        with scratch() as root:
            point = kept_point(root, 3600, name="a")
            doc, md = self.position(root, [point], "--min-repetitions", "1", "--profile-cut-s", "300")
            self.assertEqual(doc["repetitions"][0]["profile_cut"]["export"], None)
            self.assertEqual(doc["profile_cut"]["groups"][0]["n"], 0)
            self.assertIn("no aiperf/profile_export.jsonl", md)


GIT_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          env=GIT_ENV).stdout.strip()


def git_repo(root: Path) -> tuple[Path, str, str, str]:
    """A repository with commits A, B (A plus a README.md change) and C (B plus a .py change)."""
    repo = root / "repo"
    repo.mkdir()
    run_git(repo, "init", "-q")
    commits = []
    for path, text in (("ops/kernel.py", "x = 1\n"), ("ops/README.md", "docs\n"), ("ops/kernel.py", "x = 2\n")):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
        run_git(repo, "add", "-A")
        run_git(repo, "commit", "-q", "-m", path)
        commits.append(run_git(repo, "rev-parse", "HEAD"))
    return repo, *commits


class EquivalentCommits(unittest.TestCase):
    """--equivalent-tokenspeed REPO A B pools only across a documentation-only diff."""

    def test_documentation_only_diff_is_accepted(self):
        with scratch() as tmp:
            repo, a, b, _ = git_repo(tmp)
            eq = rt.equivalence("tokenspeed", repo, a, b)
            self.assertEqual(eq["files"], ["ops/README.md"])
            self.assertEqual(rt.commit_aliases([eq]), {"tokenspeed_commit": {a: f"{a}+{b}", b: f"{a}+{b}"}})

    def test_non_documentation_diff_is_refused(self):
        with scratch() as tmp:
            repo, a, b, c = git_repo(tmp)
            with self.assertRaises(SystemExit) as refused:
                rt.equivalence("tokenspeed", repo, b, c)
            self.assertIn("refused", str(refused.exception))
            self.assertIn("ops/kernel.py", str(refused.exception))
            with self.assertRaises(SystemExit):  # a shortened hash is not accepted
                rt.equivalence("tokenspeed", repo, a, b[:12])

    def test_additions_accept_added_files_but_not_a_modified_one(self):
        with scratch() as tmp:
            repo, a, b, c = git_repo(tmp)
            run_git(repo, "checkout", "-q", b)
            (repo / "config").mkdir()
            (repo / "config" / "new.json").write_text("{}\n")
            (repo / "ops" / "README.md").write_text("more docs\n")
            run_git(repo, "add", "-A")
            run_git(repo, "commit", "-q", "-m", "add a configuration")
            d = run_git(repo, "rev-parse", "HEAD")
            eq = rt.equivalence("amd-tracking", repo, b, d, additions=True)
            self.assertEqual((eq["added"], sorted(eq["files"])), (["config/new.json"], ["config/new.json", "ops/README.md"]))
            with self.assertRaises(SystemExit):  # without the option an added file is refused
                rt.equivalence("amd-tracking", repo, b, d)
            with self.assertRaises(SystemExit) as refused:  # a modified file is refused either way
                rt.equivalence("amd-tracking", repo, b, c, additions=True)
            self.assertIn("modifies or deletes non-documentation paths: ops/kernel.py", str(refused.exception))

    def test_chained_equivalences_form_one_label(self):
        eqs = [{"kind": "tokenspeed", "commits": ["a", "b"]}, {"kind": "tokenspeed", "commits": ["b", "c"]},
               {"kind": "amd-tracking", "commits": ["x", "y"]}]
        self.assertEqual(rt.commit_aliases(eqs), {"tokenspeed_commit": {"a": "a+b+c", "b": "a+b+c", "c": "a+b+c"},
                                                  "amd_tracking_commit": {"x": "x+y", "y": "x+y"}})


@NEEDS_TOOLKIT
class PooledPosition(RangeCompareCase):
    def test_equivalent_commits_pool_into_one_group(self):
        aliases = rt.commit_aliases([{"kind": "tokenspeed", "commits": [TS_OLD, TS_NEW]}])
        (group,) = rt.position({"rows": [REF]}, [rep(38, 309), rep(38.5, 312, ts=TS_NEW), rep(37.9, 305)],
                               self.rc, 3, aliases)
        self.assertEqual((group["tokenspeed_commit"], group["n_admissible"]), (f"{TS_OLD}+{TS_NEW}", 3))
        self.assertEqual(group["summary"]["output_tput_per_gpu"], {"median": 38, "min": 37.9, "max": 38.5})
        self.assertEqual(len(rt.position({"rows": [REF]}, [rep(38, 309), rep(38.5, 312, ts=TS_NEW)], self.rc, 3)), 2)


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
class EquivalentEndToEnd(unittest.TestCase):
    position = PositionEndToEnd.position

    def test_pooled_group_prints_the_diff(self):
        with scratch() as root:
            repo, a, b, c = git_repo(root)
            pa, pb = kept_point(root, 3600, name="a", ts=a), kept_point(root, 3600, name="b", ts=b)
            doc, md = self.position(root, [pa, pb], "--min-repetitions", "1",
                                    "--equivalent-tokenspeed", str(repo), a, b)
            (group,) = doc["groups"]
            self.assertEqual((group["tokenspeed_commit"], group["n_admissible"]), (f"{a}+{b}", 2))
            self.assertEqual(doc["rule"]["equivalent_commits"][0]["files"], ["ops/README.md"])
            self.assertIn("changes only documentation: ops/README.md", md)
            with self.assertRaises(SystemExit):
                self.position(root, [pa, pb], "--equivalent-tokenspeed", str(repo), a, c)


# ---- the curve rule (--curve) -------------------------------------------------------------------------------

TARGET = {"id": 448795, "engine": "vllm", "layout": "TP2", "gpus": 2, "conc": 64, "bound_commit": "b" * 40,
          "bind": "exact", "tput_per_gpu": 193000.0, "output_tput_per_gpu": 1400.0, "intvty_p90": 70.0}


def crep(config, gpus, conc, total, output, intvty, n, admissible=True):
    """One synthetic repetition of a curve point."""
    return {"config": config, "gpus": gpus, "conc": conc, "tokenspeed_commit": TS_OLD, "amd_tracking_commit": AMD,
            "admissible": admissible, "tput_per_gpu": total, "output_tput_per_gpu": output, "intvty_p90": intvty,
            "point": f"{config}-g{gpus}-c{conc}-r{n}", "point_sha256sums": None, "measure": f"agentic-c{conc}",
            "reasons": [], "acceptance_length": 3.5}


def three(config, gpus, conc, totals, outputs, intvtys):
    """A point's three repetitions from three values per axis."""
    return [crep(config, gpus, conc, t, o, i, n) for n, (t, o, i) in enumerate(zip(totals, outputs, intvtys), 1)]


def flat(config, gpus, conc, total, output, intvty):
    """Three repetitions spread +-1% around the given medians (ranges disjoint from a target 5% away)."""
    s = (0.99, 1.0, 1.01)
    return three(config, gpus, conc, [total * x for x in s], [output * x for x in s], [intvty * x for x in s])


# Configuration A (2 GPUs): C=64 (180k, 1300, 80) and C=128 (260k, 2100, 40); at interactivity 60 the line between
# them is halfway: 220k total, 1700 output.
CURVE_A = flat("cfg-a", 2, 64, 180000, 1300, 80) + flat("cfg-a", 2, 128, 260000, 2100, 40)


@NEEDS_TOOLKIT
class Curve(RangeCompareCase):
    """--curve: the curve rule, on synthetic points."""

    def judge(self, reps, **target):
        groups = rt.position({"rows": []}, reps, self.rc, 3)
        row = {**TARGET, **target}
        doc = rt.curve(self.rc, groups, reps, {"rows": [row]}, 3, [str(row["id"])], [])
        (t,) = doc["targets"]
        return t, doc

    def test_point_matches_directly_with_overlapping_ranges(self):
        reps = three("cfg-m", 2, 64, [192000, 194000, 196000], [1395, 1410, 1420], [69, 71, 72])
        t, _ = self.judge(reps)
        self.assertEqual((t["verdict"], t["holding"]["kind"], t["holding"]["concs"]), ("matches", "point", [64]))
        self.assertEqual(t["holding"]["axis_verdicts"],
                         {"tput_per_gpu": "overlap", "output_tput_per_gpu": "overlap", "intvty_p90": "overlap"})
        self.assertAlmostEqual(t["holding"]["need"], 193000 / 194000)  # the worst axis: total, 0.5% above
        self.assertAlmostEqual(t["holding"]["ratios"]["tput_per_gpu"]["point_over_target"], 194000 / 193000)

    def test_beats_with_a_disjoint_range_on_one_chart_axis(self):
        reps = three("cfg-b", 2, 64, [200000, 201000, 202000], [1450, 1460, 1470], [69, 71, 72])
        t, _ = self.judge(reps)
        self.assertEqual(t["verdict"], "beats")
        self.assertEqual(t["holding"]["axis_verdicts"]["tput_per_gpu"], "higher")
        self.assertEqual(t["holding"]["axis_verdicts"]["intvty_p90"], "overlap")

    def test_disjoint_higher_total_but_lower_median_interactivity_is_behind(self):
        reps = three("cfg-b", 2, 64, [200000, 201000, 202000], [1450, 1460, 1470], [68, 69.5, 72])
        t, _ = self.judge(reps)
        self.assertEqual(t["verdict"], "behind")
        self.assertAlmostEqual(t["holding"]["need"], 70 / 69.5)

    def test_matched_only_by_the_segment_between_adjacent_concurrencies(self):
        t, doc = self.judge(CURVE_A, tput_per_gpu=210000.0, output_tput_per_gpu=1500.0, intvty_p90=60.0)
        self.assertEqual(doc["segments"], [{"config": "cfg-a", "gpus": 2, "tokenspeed_commit": TS_OLD,
                                            "amd_tracking_commit": AMD, "concs": [64, 128]}])
        self.assertEqual((t["verdict"], t["holding"]["kind"], t["holding"]["concs"]), ("matches", "segment", [64, 128]))
        self.assertAlmostEqual(t["holding"]["fraction"], 0.5)
        self.assertAlmostEqual(t["holding"]["values"]["tput_per_gpu"], 220000)
        self.assertAlmostEqual(t["holding"]["values"]["output_tput_per_gpu"], 1700)
        points = [c for c in t["candidates"] if c["kind"] == "point"]
        self.assertFalse(any(c["matches"] for c in points))  # neither end matches by itself

    def test_matched_on_total_but_not_output_is_behind(self):
        t, _ = self.judge(CURVE_A, tput_per_gpu=210000.0, output_tput_per_gpu=1800.0, intvty_p90=60.0)
        self.assertEqual((t["verdict"], t["holding"]["kind"]), ("behind", "segment"))
        self.assertGreaterEqual(t["holding"]["values"]["tput_per_gpu"], 210000)  # on or under the total line
        self.assertAlmostEqual(t["holding"]["need"], 1800 / 1700)
        # the same at one point: total and interactivity reached, output not
        reps = three("cfg-o", 2, 64, [194000] * 3, [1390] * 3, [71] * 3)
        t, _ = self.judge(reps)
        self.assertEqual(t["verdict"], "behind")
        self.assertAlmostEqual(t["holding"]["ratios"]["output_tput_per_gpu"]["target_over_point"], 1400 / 1390)

    def test_behind_states_the_distance_on_each_axis_and_the_closest_candidate(self):
        t, doc = self.judge(CURVE_A, tput_per_gpu=300000.0, output_tput_per_gpu=2500.0, intvty_p90=50.0)
        self.assertEqual(t["verdict"], "behind")
        # C=128: need max(300/260, 2500/2100, 50/40) = 1.25; the segment at x=50: max(300/240, 2500/1900) = 1.316;
        # C=64: max(300/180, 2500/1300) = 1.923. The closest is the C=128 point.
        self.assertEqual((t["holding"]["kind"], t["holding"]["concs"]), ("point", [128]))
        self.assertAlmostEqual(t["holding"]["need"], 1.25)
        r = t["holding"]["ratios"]
        self.assertAlmostEqual(r["tput_per_gpu"]["point_over_target"], 260000 / 300000)
        self.assertAlmostEqual(r["tput_per_gpu"]["target_over_point"], 300000 / 260000)
        self.assertAlmostEqual(r["output_tput_per_gpu"]["point_over_target"], 2100 / 2500)
        self.assertAlmostEqual(r["intvty_p90"]["target_over_point"], 50 / 40)
        self.assertIs(t["nearest_point"], t["holding"])
        needs = sorted(round(c["need"], 3) for c in t["candidates"])
        self.assertEqual(needs, [1.25, 1.316, 1.923])
        md = rt.curve_markdown(doc)
        self.assertIn("| 448795 | target | vllm | TP2 | 2 | 64 | " + "b" * 40 + " (exact) |", md)
        self.assertIn("**behind**", md)
        self.assertIn("| 448795 | holding: point cfg-a 2 GPUs C=128", md)

    def test_a_point_on_another_gpu_count_matches_a_two_gpu_target(self):
        reps = CURVE_A + flat("cfg-ep4", 4, 256, 230000, 1600, 76)
        t, doc = self.judge(reps)  # the 2-GPU C=64 target (193k, 1400, 70)
        self.assertEqual(t["verdict"], "beats")
        self.assertEqual((t["holding"]["key"]["config"], t["holding"]["key"]["gpus"], t["holding"]["concs"]),
                         ("cfg-ep4", 4, [256]))
        # no segment joins two configurations or GPU counts
        self.assertEqual([(s["config"], s["concs"]) for s in doc["segments"]], [("cfg-a", [64, 128])])

    def test_an_eight_gpu_point_at_c1024_sits_beside_the_dep8_row_and_is_judged_on_the_curve(self):
        dep8 = {**TARGET, "id": 448799, "layout": "TP8/EP8+DPA", "gpus": 8, "conc": 1024,
                "tput_per_gpu": 515633.1, "output_tput_per_gpu": 3829.1, "intvty_p90": 32.68}
        reps = flat("cfg-dep8", 8, 512, 400000, 2900, 60) + flat("cfg-dep8", 8, 1024, 560000, 4100, 34)
        groups = rt.position({"rows": [TARGET, dep8]}, reps, self.rc, 3)
        self.assertEqual([(g["gpus"], g["conc"], [r["id"] for r in g["references"]]) for g in groups],
                         [(8, 1024, [448799]), (8, 512, [])])
        self.assertEqual(groups[0]["references"][0]["verdict_total"], "beats")
        t, doc = self.judge(reps, **dep8)
        self.assertEqual((t["verdict"], t["holding"]["key"]["gpus"], t["holding"]["concs"]), ("beats", 8, [1024]))
        self.assertEqual([(s["gpus"], s["concs"]) for s in doc["segments"]], [(8, [512, 1024])])

    def test_segments_join_adjacent_measured_concurrencies_only_and_need_three_repetitions(self):
        reps = (CURVE_A + flat("cfg-a", 2, 256, 300000, 2400, 20)
                + [crep("cfg-a", 2, 192, 280000, 2200, 30, n) for n in (1, 2)])
        groups = rt.position({"rows": []}, reps, self.rc, 3)
        points, left = rt.curve_points(groups, 3)
        self.assertEqual([p["conc"] for p in points], [64, 128, 256])
        self.assertEqual([(g["conc"], g["reason"]) for g in left], [(192, "2 of 3 admissible repetitions")])
        self.assertEqual([s["concs"] for s in rt.curve_segments(points)], [[64, 128], [128, 256]])

    def test_targets_context_and_unknown_ids(self):
        groups = rt.position({"rows": []}, CURVE_A, self.rc, 3)
        rows = [TARGET, {**TARGET, "id": 448102, "engine": "atom"}]
        doc = rt.curve(self.rc, groups, CURVE_A, {"rows": rows}, 3, ["448795"], ["448102"])
        self.assertEqual([(t["id"], t["role"]) for t in doc["targets"]], [("448795", "target"), ("448102", "context")])
        doc = rt.curve(self.rc, groups, CURVE_A, {"rows": rows}, 3, [], ["448102"])
        self.assertEqual([(t["id"], t["role"]) for t in doc["targets"]], [("448795", "target"), ("448102", "context")])
        with self.assertRaises(SystemExit):
            rt.curve(self.rc, groups, CURVE_A, {"rows": rows}, 3, ["1"], [])
        with self.assertRaises(SystemExit), quiet_stderr():
            rt.main(["--inferencex", "x", "--out", "y", "--position", "t", "--target", "448795"])


def emit_argv(directory: Path, seqs: int, graph: int, port: int, extra: tuple = ()) -> None:
    """An emitted job record (*.emit.json) whose recipe_argv sets the slot cap seqs, the CUDA-graph capture up to
    graph and the server on port: what --curve-config compares."""
    sizes = [str(1 << i) for i in range(graph.bit_length()) if 1 << i <= graph]
    argv = ["serve", "--model", "/m", "--dist-init-addr", f"127.0.0.1:{port + 10}", "--max-num-seqs", str(seqs),
            "--enable-mixed-batch", "--max-cudagraph-capture-size", str(graph), "--cudagraph-capture-sizes", *sizes,
            "--kv-cache-dtype", "fp8", "--metrics-port", str(port + 1), *extra, "--port", str(port)]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "job.emit.json").write_text(json.dumps({"config": "/c/x.json", "recipe_argv": {
        "argv": argv, "recipe_sha256": "r" * 64, "common_sha256": "c" * 64}}))


@NEEDS_TOOLKIT
class CurveConfig(RangeCompareCase):
    """--curve-config: configurations that differ only in their per-concurrency slot settings drawn as one curve."""

    def reps(self, root: Path, extra: tuple = ()) -> list[dict]:
        reps = flat("cfg-a-c64", 2, 64, 180000, 1300, 80) + flat("cfg-a-c128", 2, 128, 260000, 2100, 40)
        for r in reps:
            seqs, extra_ = (192, ()) if r["conc"] == 64 else (320, extra)
            r["dir"] = str(root / r["point"])
            emit_argv(root / r["point"], seqs, seqs // 2, 32000 + r["conc"], extra_)
        return reps

    def test_one_curve_joins_the_configurations_into_a_segment(self):
        with scratch() as tmp:
            reps = self.reps(tmp)
            groups = rt.position({"rows": []}, reps, self.rc, 3)
            row = {**TARGET, "tput_per_gpu": 210000.0, "output_tput_per_gpu": 1500.0, "intvty_p90": 60.0}
            apart = rt.curve(self.rc, groups, reps, {"rows": [row]}, 3, [str(row["id"])], [])
            self.assertEqual((apart["segments"], apart["targets"][0]["verdict"]), ([], "behind"))
            self.assertNotIn("curve_configs", apart)
            families = rt.parse_curve_configs(["cfg-a=cfg-a-c64,cfg-a-c128"])
            doc = rt.curve(self.rc, groups, reps, {"rows": [row]}, 3, [str(row["id"])], [], None, families)
            self.assertEqual(doc["segments"], [{"config": "cfg-a", "gpus": 2, "tokenspeed_commit": TS_OLD,
                                                "amd_tracking_commit": AMD, "concs": [64, 128],
                                                "configs": ["cfg-a-c64", "cfg-a-c128"]}])
            (t,) = doc["targets"]
            self.assertEqual((t["verdict"], t["holding"]["kind"], t["holding"]["concs"]), ("matches", "segment", [64, 128]))
            self.assertAlmostEqual(t["holding"]["values"]["tput_per_gpu"], 220000)
            slots = doc["curve_configs"]["cfg-a"]["slots"]
            self.assertEqual(slots["cfg-a-c128"]["128"], {"--max-num-seqs": "320", "--max-cudagraph-capture-size": "160",
                                                          "--cudagraph-capture-sizes": "1 2 4 8 16 32 64 128"})
            md = rt.curve_markdown(doc)
            self.assertIn("cfg-a 2 GPUs C=64-128 (cfg-a-c64 / cfg-a-c128)", md)
            self.assertIn("Curve cfg-a (--curve-config): cfg-a-c128, cfg-a-c64;", md)
            self.assertEqual(rt.curve_markdown(apart).count("--curve-config"), 0)

    def test_refused_when_the_configurations_differ_beyond_the_slots(self):
        with scratch() as tmp:
            reps = self.reps(tmp, extra=("--disable-prefill-graph",))
            groups = rt.position({"rows": []}, reps, self.rc, 3)
            families = rt.parse_curve_configs(["cfg-a=cfg-a-c64,cfg-a-c128"])
            with self.assertRaises(SystemExit) as raised:
                rt.curve(self.rc, groups, reps, {"rows": [TARGET]}, 3, [], [], None, families)
            self.assertIn("--disable-prefill-graph", str(raised.exception))

    def test_curve_config_options(self):
        with self.assertRaises(SystemExit):
            rt.parse_curve_configs(["cfg-a=cfg-a-c64"])
        with self.assertRaises(SystemExit):
            rt.parse_curve_configs(["a=x,y", "b=y,z"])
        with self.assertRaises(SystemExit), quiet_stderr():
            rt.main(["--inferencex", "x", "--out", "y", "--position", "t", "--curve-config", "a=x,y"])
        with self.assertRaises(SystemExit), quiet_stderr():
            rt.main(["--inferencex", "x", "--out", "y", "--position", "t", "--admission-kv-table", "k.json"])

    def test_a_curve_named_as_a_measured_configuration_is_refused(self):
        """The defect: curve_segments keys a curve's points by NAME and any other point by its configuration, so
        NAME = cfg-b drew cfg-b's C=256 point (a different server argv, never checked) on curve cfg-b."""
        with scratch() as tmp:
            reps = self.reps(tmp)
            other = flat("cfg-b", 2, 256, 300000, 2400, 20)
            for r in other:
                r["dir"] = str(tmp / r["point"])
                emit_argv(Path(r["dir"]), 512, 256, 32256, ("--disable-prefill-graph",))
            groups = rt.position({"rows": []}, reps + other, self.rc, 3)
            families = rt.parse_curve_configs(["cfg-b=cfg-a-c64,cfg-a-c128"])
            with self.assertRaises(SystemExit) as raised:
                rt.curve(self.rc, groups, reps + other, {"rows": [TARGET]}, 3, [], [], None, families)
            self.assertIn("--curve-config cfg-b: the curve name is also the configuration cfg-b (measured and not "
                          "listed on that curve)", str(raised.exception))
            # a name no configuration has: cfg-b stays apart, only the listed two join
            doc = rt.curve(self.rc, groups, reps + other, {"rows": [TARGET]}, 3, [], [], None,
                           rt.parse_curve_configs(["cfg-a=cfg-a-c64,cfg-a-c128"]))
            self.assertEqual([(s["config"], s["concs"]) for s in doc["segments"]], [("cfg-a", [64, 128])])
            # a configuration may name its own curve: its points are on it and checked
            doc = rt.curve(self.rc, groups, reps + other, {"rows": [TARGET]}, 3, [], [], None,
                           rt.parse_curve_configs(["cfg-a-c64=cfg-a-c64,cfg-a-c128"]))
            self.assertEqual([(s["config"], s["concs"], s["configs"]) for s in doc["segments"]],
                             [("cfg-a-c64", [64, 128], ["cfg-a-c64", "cfg-a-c128"])])
        with self.assertRaises(SystemExit) as raised:
            rt.parse_curve_configs(["a=x,y", "x=p,q"])
        self.assertIn("--curve-config x: the curve name is also the configuration x (listed on curve a)",
                      str(raised.exception))


class AdmissionKvTable(unittest.TestCase):
    """--admission-kv-table passes --kv-table to the tree's gpu_admission.py rejudge and names the table."""

    def test_rejudge_gets_the_table(self):
        seen = []

        class Done:
            returncode, stderr = 0, ""
            stdout = json.dumps({"windows": {"agentic-c1": {"admissible": True}},
                                 "points": {"agentic-c1": {"admissible": True, "basis": "x"}}})

        def fake_run(argv, **kw):
            seen.append(argv)
            return Done()

        admission = {"tool": "/t/serving/gpu_admission.py", "commit": "t" * 40, "sha256": "s" * 64,
                     "owner": "toolkit", "relative": "serving/gpu_admission.py"}
        real = rt.subprocess.run
        rt.subprocess.run = fake_run
        try:
            rt.rejudge(admission, Path("/p"), "agentic-c1")
            rt.rejudge({**admission, "kv_table": {"path": "/k/table.json", "sha256": "k" * 64}}, Path("/p"),
                       "agentic-c1")
        finally:
            rt.subprocess.run = real
        self.assertNotIn("--kv-table", seen[0])
        self.assertEqual(seen[1][-2:], ["--kv-table", "/k/table.json"])


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
class CurveEndToEnd(unittest.TestCase):
    position = PositionEndToEnd.position

    def test_a_target_without_curve_turns_it_on(self):
        """Round 0008's briefs wrote --position ... --target ID without --curve (a8-c64, a8-c256, a8-c384)."""
        with scratch() as root:
            point = kept_point(root, 3600, name="req-a")
            self.position(root, [point], "--min-repetitions", "1", "--target", str(REF["id"]))
            (t,) = json.loads((root / "out0" / "curve.json").read_text())["targets"]
            self.assertEqual((t["id"], t["verdict"]), ("448426", "behind"))

    def test_curve_files_written_with_the_repetitions(self):
        with scratch() as root:
            point = kept_point(root, 3600, name="req-a")
            self.position(root, [point], "--min-repetitions", "1", "--curve", "--target", str(REF["id"]))
            out = root / "out0"
            doc = json.loads((out / "curve.json").read_text())
            (t,) = doc["targets"]
            self.assertEqual((t["id"], t["verdict"], t["holding"]["key"]["config"]),
                             ("448426", "behind", "agentic-tp4-fp8"))
            self.assertAlmostEqual(t["holding"]["values"]["tput_per_gpu"], 5556.77845)
            self.assertEqual([r["point"] for r in doc["points"][0]["repetitions"]], ["req-a"])
            md = (out / "curve.md").read_text()
            self.assertIn("| req-a (no SHA256SUMS) | agentic-c1 | agentic-tp4-fp8 | 1 | yes | 5556.8 |", md)



# ---- binding each reference row at its producing commit (--bind-at-producer) ---------------------------------

def infx_clones(root: Path) -> tuple[Path, Path, str, str]:
    """An srt-slurm repository with one commit, and an InferenceX-like repository whose one commit holds
    inferencex-e2e/configs/x.yaml and pins that srt-slurm commit at inferencex-e2e/utils/srt-slurm (a gitlink)."""
    srt, clone = root / "srt-slurm", root / "InferenceX"
    for repo in (srt, clone):
        repo.mkdir()
        run_git(repo, "init", "-q")
    (srt / "src" / "srtctl").mkdir(parents=True)
    (srt / "src" / "srtctl" / "__init__.py").write_text("PINNED = True\n")
    run_git(srt, "add", "-A")
    run_git(srt, "commit", "-q", "-m", "srt")
    pinned = run_git(srt, "rev-parse", "HEAD")
    (clone / "inferencex-e2e" / "configs").mkdir(parents=True)
    (clone / "inferencex-e2e" / "configs" / "x.yaml").write_text("a: 1\n")
    run_git(clone, "add", "-A")
    run_git(clone, "update-index", "--add", "--cacheinfo", f"160000,{pinned},inferencex-e2e/utils/srt-slurm")
    run_git(clone, "commit", "-q", "-m", "infx")
    return clone, srt, run_git(clone, "rev-parse", "HEAD"), pinned


class ProducerTree(unittest.TestCase):
    """producer_tree: `git archive` of a producing commit with the srt-slurm commit it pins."""

    def test_archive_with_the_pinned_submodule(self):
        with scratch() as root:
            clone, srt, commit, pinned = infx_clones(root)
            self.assertEqual(rt.submodule_pin(clone, commit), ("inferencex-e2e/utils/srt-slurm", pinned))
            tree = rt.producer_tree(clone, commit, srt, root / "tree")
            self.assertEqual((tree["commit"], tree["srt_slurm_commit"], tree["root"]),
                             (commit, pinned, root / "tree" / "inferencex-e2e"))
            self.assertEqual((tree["root"] / "configs" / "x.yaml").read_text(), "a: 1\n")
            self.assertEqual((tree["root"] / "utils" / "srt-slurm" / "src" / "srtctl" / "__init__.py").read_text(),
                             "PINNED = True\n")

    def test_missing_pinned_commit_is_refused(self):
        with scratch() as root:
            clone, _, commit, pinned = infx_clones(root)
            other = root / "other-srt"
            other.mkdir()
            run_git(other, "init", "-q")
            with self.assertRaises(SystemExit) as raised:
                rt.producer_tree(clone, commit, other, root / "tree")
            self.assertIn(pinned, str(raised.exception))
            with self.assertRaises(SystemExit):  # no --srt-slurm and no initialized submodule
                rt.producer_tree(clone, commit, None, root / "tree2")


def api_row(rid, framework, fingerprint, run, date, tp=2):
    """A published row reduced to what table mode reads."""
    return {"id": rid, "hardware": "mi355x", "framework": framework, "model": "dsv41flash", "precision": "fp4",
            "spec_method": "mtp", "disagg": False, "prefill_tp": tp, "prefill_ep": 1, "prefill_dp_attention": False,
            "num_prefill_gpu": tp, "benchmark_type": "agentic_traces", "offload_mode": "off", "conc": 64,
            "recipe_fingerprint": fingerprint, "date": date, "run_started_at": f"{date}T01:00:00Z",
            "run_url": run, "metrics": {"tput_per_gpu": 1000.0, "output_tput_per_gpu": 10.0, "p90_intvty": 50.0,
                                        "median_intvty": 60.0, "kv_offloading": "none"}}


def saved_responses(root: Path, rows: list[dict], infos: dict[str, dict], as_of: str | None = None) -> Path:
    """A responses/ directory as Responses.save writes it, for the benchmarks read (as of AS_OF: date=AS_OF,
    exact=false) and each day's workflow-info."""
    from infx.klaud.api import ENDPOINTS
    import urllib.parse

    out = root / "responses"
    out.mkdir(parents=True)
    query = {"model": "DeepSeek-V4.1-Flash", **({"date": as_of} if as_of else {})}
    bodies = {ENDPOINTS["benchmarks"] + "?" + urllib.parse.urlencode(query): rows}
    for day, info in infos.items():
        query = urllib.parse.urlencode({"date": day, "benchmarkType": "agentic_traces"})
        bodies[ENDPOINTS["workflow-info"] + "?" + query] = info
    index = {"read_at": "2026-12-03T04:07:45+00:00", "responses": {}}
    for url, body in bodies.items():
        raw = json.dumps(body).encode()
        sha = hashlib.sha256(raw).hexdigest()
        (out / f"{sha}.json").write_bytes(raw)
        index["responses"][url] = {"sha256": sha, "bytes": len(raw)}
    (out / "index.json").write_text(json.dumps(index))
    return out


def run_info(run: str, head: str) -> dict:
    return {"runs": [], "changelogs": [], "configs": [],
            "runConfigs": [{"github_run_id": run, "head_sha": head,
                            "html_url": f"https://github.com/SemiAnalysisAI/InferenceX/actions/runs/{run}"}]}


@NEEDS_INFERENCEX
class BindAtProducer(unittest.TestCase):
    """Table mode binds each row at its own producing commit with --bind-at-producer (the matrix and the variant
    resolution stubbed: each commit's matrix holds only its own engine's current recipe fingerprint, as a producer
    commit's matrix can), else at the --inferencex checkout."""

    VLLM, SGLANG = "a" * 40, "b" * 40

    @classmethod
    def setUpClass(cls):
        # saved_responses imports infx before main() puts --inferencex on sys.path: without this the class passed
        # only after another class's main() had, and errored when run alone.
        sys.path.insert(0, str(INFERENCEX.resolve()))

    def setUp(self):
        self.saved = {n: getattr(rt, n) for n in ("ProducerIndexes", "matrix_index", "own_selectors",
                                                  "reader_selectors")}
        test = self

        def index(points):
            exact = {(p["framework"], p["recipe-fingerprint"], p["conc"]): p for p in points}
            return {"revision": None, "matrix": points, "exact": exact, "by_layout": {}, "entries": {}}

        self.indexes = {
            self.VLLM: index([{"framework": "vllm", "recipe-fingerprint": "fv", "conc": 64, "exp-name": "v"},
                              {"framework": "sglang", "recipe-fingerprint": "old-sglang", "conc": 64}]),
            self.SGLANG: index([{"framework": "sglang", "recipe-fingerprint": "fs", "conc": 64, "exp-name": "s"},
                                {"framework": "vllm", "recipe-fingerprint": "old-vllm", "conc": 64}]),
            "checkout": index([{"framework": "tilert", "recipe-fingerprint": "ft", "conc": 64, "exp-name": "t"}])}

        class FakeProducers:
            def __init__(self, clone, srt, *args):
                test.assertEqual((clone, srt), (Path("clone"), Path("srt")))
                self.temp = tempfile.TemporaryDirectory()

            def get(self, commit, pull):
                return {"tree": {"commit": commit, "srt_slurm_commit": "c" * 40, "root": Path(commit),
                                 "srt_slurm_path": "inferencex-e2e/utils/srt-slurm", "fetched": False},
                        "index": test.indexes[commit]}

            def close(self):
                self.temp.cleanup()

        rt.ProducerIndexes = FakeProducers
        rt.matrix_index = lambda revision, *a: self.indexes["checkout"]
        rt.own_selectors = lambda root, points, scratch: [f"own-{root}-{p['exp-name']}" for p in points]
        rt.reader_selectors = lambda revision, points: [f"reader-{p['exp-name']}" for p in points]

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(rt, name, value)

    def table(self, root: Path, *extra: str, as_of: str | None = None) -> dict:
        rows = [api_row("1", "vllm", "fv", "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/11", "2026-12-03"),
                api_row("2", "sglang", "fs", "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/22", "2026-11-17"),
                api_row("3", "tilert", "ft", "https://github.com/someone/fork/actions/runs/33", "2026-11-07")]
        infos = {"2026-12-03": run_info("11", self.VLLM), "2026-11-17": run_info("22", self.SGLANG),
                 "2026-11-07": run_info("99", "d" * 40)}
        out = root / f"out{len(list(root.glob('out*')))}"
        quiet_main(["--inferencex", str(INFERENCEX), "--model", "DeepSeek-V4.1-Flash", "--model-key", "dsv41flash",
                    "--hardware", "mi355x", "--precision", "fp4", "--replay",
                    str(saved_responses(root / f"in-{out.name}", rows, infos, as_of)), "--out", str(out),
                    *(["--as-of", as_of] if as_of else []), *extra])
        return json.loads((out / "table.json").read_text())

    def test_as_of_reads_the_dated_benchmarks_url_and_records_it(self):
        with scratch() as tmp:
            doc = self.table(tmp, as_of="2026-12-19")
            self.assertEqual(doc["as_of"], "2026-12-19")
            (url,) = doc["source"]
            self.assertTrue(url.endswith("?model=DeepSeek-V4.1-Flash&date=2026-12-19"), url)  # exact=false: no flag
            self.assertEqual(self.table(tmp)["as_of"], None)
        for bad in ("2026-12-1", "19-12-2026", "yesterday"):
            with self.subTest(bad=bad), scratch() as tmp, self.assertRaises(SystemExit), quiet_stderr():
                self.table(tmp, as_of=bad)

    def test_each_row_binds_exact_at_its_own_producer_commit(self):
        with scratch() as tmp:
            doc = self.table(tmp, "--bind-at-producer", "clone", "--srt-slurm", "srt")
            got = {r["id"]: (r["bind"], r["bound_commit"], r["srt_slurm_commit"], r["variant_selector"],
                             r["variant_code"]) for r in doc["rows"]}
            head = rt.checkout_commits(INFERENCEX)[0]
            self.assertEqual(got["1"], ("exact", self.VLLM, "c" * 40, f"own-{self.VLLM}-v", f"producer {self.VLLM}"))
            self.assertEqual(got["2"], ("exact", self.SGLANG, "c" * 40, f"own-{self.SGLANG}-s",
                                        f"producer {self.SGLANG}"))
            self.assertEqual(got["3"][:2], ("exact", head))  # no producer commit: the checkout binds it
            self.assertEqual(got["3"][3:], ("reader-t", f"reader {head or INFERENCEX}"))
            notes = {r["id"]: r["bind_note"] for r in doc["rows"]}
            self.assertEqual((notes["1"], notes["2"]), (None, None))
            self.assertIn("no producer commit", notes["3"])
            self.assertEqual(doc["binding"]["mode"], "producer commit")
            self.assertEqual(sorted((r["commit"] or "-", r["rows"]) for r in doc["binding"]["revisions"]),
                             sorted([(self.VLLM, 1), (self.SGLANG, 1), (head or "-", 1)]))
            # unpublished points: only of the engines bound at each commit (not the other engines' old recipes)
            self.assertEqual(doc["matrix_points_without_published_row"], [])

    def test_one_checkout_binds_only_the_engine_whose_recipe_it_holds(self):
        with scratch() as tmp:
            self.indexes["checkout"] = self.indexes[self.VLLM]
            doc = self.table(tmp)
            self.assertEqual({r["id"]: r["bind"] for r in doc["rows"]}, {"1": "exact", "2": "none", "3": "none"})
            self.assertEqual(doc["binding"]["mode"], "checkout")
            self.assertEqual({r["bound_commit"] for r in doc["rows"]}, {rt.checkout_commits(INFERENCEX)[0]})

    def test_srt_slurm_needs_bind_at_producer(self):
        with scratch() as tmp, self.assertRaises(SystemExit), quiet_stderr():
            self.table(tmp, "--srt-slurm", "srt")



# The DEP8 C=1024 row of the 2026-12-03T23:15:02Z read (448799), rounded.
DEP8 = {"id": 448799, "engine": "vllm", "layout": "TP8/EP8+DPA", "gpus": 8, "conc": 1024, "tput_per_gpu": 515600.0,
        "output_tput_per_gpu": 3800.0, "intvty_p90": 32.68, "itl_median_ms": 17.5, "itl_p90_ms": 30.6,
        "server_gpu_cache_hit_rate": 0.96}


class Budget(unittest.TestCase):
    """--budget: what a published row asks of one GPU (BUDGET_RULE), no API read and no variables."""

    def run_budget(self, root: Path, *extra: str) -> dict:
        table = table_json(root, DEP8, {**DEP8, "id": 1, "conc": 512, "itl_median_ms": None})
        self.assertEqual(quiet_main(["--inferencex", str(root / "unused"), "--budget", str(table),
                                     "--out", str(root / "out"), "--acceptance", "3.51", *extra]), 0)
        return json.loads((root / "out" / "budget.json").read_text())

    def test_per_gpu_arithmetic_and_layout_shares(self):
        with scratch() as tmp:
            doc = self.run_budget(tmp, "--target", "448799", "--prefill-rate", "a=29000",
                                  "--prefill-rate", "b=10000")
            (r,) = doc["rows"]
            self.assertEqual((r["id"], r["sessions_per_gpu"]), ("448799", 128.0))
            self.assertAlmostEqual(r["input_per_gpu"], 511800.0)
            self.assertAlmostEqual(r["computed_prefill_per_gpu"], 511800.0 * 0.04)
            self.assertAlmostEqual(r["decoding_per_gpu"], 3800.0 * 0.0175)
            self.assertAlmostEqual(r["round_ms_median"], 17.5 * 3.51)
            self.assertAlmostEqual(r["round_ms_p90"], 30.6 * 3.51)
            a, b = r["layouts"]["a"], r["layouts"]["b"]
            self.assertAlmostEqual(a["prefill_share"], 20472.0 / 29000)
            self.assertAlmostEqual(a["decode_round_budget_ms"], (1 - 20472.0 / 29000) * 17.5 * 3.51)
            self.assertTrue(a["feasible"])
            self.assertEqual((b["decode_round_budget_ms"], b["feasible"]), (0.0, False))
            md = (tmp / "out" / "budget.md").read_text()
            self.assertIn("| 448799 | vllm | TP8/EP8+DPA | 8 | 1024 | 128.0 | 511800 | 20472 | 3800.0 | 66.5 |", md)
            self.assertIn("| 448799 | b | 10000 | 2.047 | 0.00 | no |", md)

    def test_every_row_without_target_a_missing_axis_listed_and_acceptance(self):
        with scratch() as tmp:
            doc = self.run_budget(tmp, "--acceptance", "3")
            self.assertEqual([r["id"] for r in doc["rows"]], ["448799", "1"])
            self.assertEqual(doc["rows"][1]["missing"], ["itl_median_ms"])
            self.assertAlmostEqual(doc["rows"][0]["round_ms_median"], 52.5)

    def test_refused_options(self):
        with scratch() as root:
            table = table_json(root, DEP8)
            base = ["--inferencex", "x", "--out", str(root / "o")]
            for extra in (["--budget", str(table), "--target", "7"],
                          ["--budget", str(table), "--prefill-rate", "a=0"],
                          ["--budget", str(table), "--prefill-rate", "a=1", "--prefill-rate", "a=2"],
                          ["--budget", str(table), "--curve"],
                          ["--budget", str(table), "--acceptance", "0"],
                          ["--budget", str(table)],  # the forced acceptance is the caller's input
                          ["--prefill-rate", "a=1", "--position", str(table)],
                          # the scenario is the caller's input too
                          ["--position", str(table), "--point", str(root), "--toolkit", str(root)],
                          ["--position", str(table), "--point", str(root), "--toolkit", str(root), *SCENARIO[:4]]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit), quiet_stderr():
                    quiet_main(base + extra)


def rank_point(root: Path, name: str, conc: int, total: float, itl_p90_s: float, framework: str = "tokenspeed",
               admissible: bool = True, ts: str = TS_OLD, export: bool = True) -> Path:
    """A kept 8-GPU point of one engine at C for --rank-rule: kept_point's files at concurrency CONC with total
    tok/s/GPU TOTAL (output TOTAL / 100), ITL p90 ITL_P90_S (P90 interactivity 1 / ITL_P90_S), the run.json point
    verdict ADMISSIBLE, a reference engine's run.json without a TokenSpeed source check (FRAMEWORK not tokenspeed),
    and with EXPORT the client records EXPORT."""
    point = kept_point(root, 3600, name=name, ts=ts)
    agg = json.loads((point / "agentic-c1.json").read_text())
    (point / "agentic-c1.json").unlink()
    agg.update(conc=conc, num_gpus=8, framework=framework)
    agg["request_metrics"]["throughput"]["per_gpu"] = {"total_tput_tps": total, "output_tput_tps": total / 100}
    agg["request_metrics"]["latency"] = {"ttft": {"mean": 0.6 * conc / 256, "p50": 0.5 * conc / 256,
                                                  "p90": 1.0 * conc / 256}, "tpot": {"mean": itl_p90_s * 0.8},
                                         "itl": {"p50": itl_p90_s * 0.9, "p90": itl_p90_s}}
    (point / f"agentic-c{conc}.json").write_text(json.dumps(agg))
    run = json.loads((point / "run.json").read_text())
    run["points"] = [{"measure": f"agentic-c{conc}", "admissible": admissible,
                      **({} if admissible else {"basis": "a visitor on GPU 0"})}]
    if framework != "tokenspeed":
        del run["tokenspeed_source_check"]
    (point / "run.json").write_text(json.dumps(run))
    if export:
        profile_export(point, EXPORT)
    return point


def rank_row(id_: int, conc: int, total: float, intvty: float, date: str = "2026-12-21") -> dict:
    return {"id": id_, "engine": "vllm", "layout": "TP8/EP8+DPA", "gpus": 8, "conc": conc, "tput_per_gpu": total,
            "output_tput_per_gpu": total / 100, "intvty_p90": intvty, "date": date,
            "run_started_at": f"{date} 02:43:16+00"}


def sd1(h1: float, h2: float) -> float:
    """RANK_SPREAD_RULE's one-hour relative SD of a pair, written out."""
    return abs(h1 - h2) / 2 ** 0.5 / ((h1 + h2) / 2)


class RankVerdict(unittest.TestCase):
    """rank_verdict(): the smallest s is the worst point only beyond 2 sqrt(sigma_min^2 + sigma_next^2)."""

    @staticmethod
    def entries(*pairs, sigma=0.01, provisional=False):
        return [{"conc": c, "s": s, "sigma_s": sigma, "provisional": provisional} for c, s in pairs]

    def test_called_when_the_next_is_beyond_the_bound(self):
        v = rt.rank_verdict(self.entries((256, 0.90), (512, 0.80), (1024, 0.70)))
        self.assertEqual((v["verdict"], v["worst"], v["tied"], v["named"]), ("worst", 1024, [], [1024]))
        self.assertAlmostEqual(v["checks"][0]["gap"], 0.80 / 0.70 - 1)
        self.assertAlmostEqual(v["checks"][0]["bound"], 2 * (2 * 0.01 ** 2) ** 0.5)
        self.assertIn("worst point C=1024", rt.verdict_text(v))

    def test_tied_names_every_point_within_its_bound(self):
        # 0.70 -> 0.72 is 2.86 %, within the bound 2 sqrt(2) x 1.5 % = 4.24 %, so 512 ties; 256 at 28.6 % does not
        v = rt.rank_verdict(self.entries((256, 0.90), (512, 0.72), (1024, 0.70), sigma=0.015))
        self.assertEqual((v["verdict"], v["worst"], v["named"]), ("tied", None, [1024, 512]))
        self.assertEqual([c["within"] for c in v["checks"]], [True, False])
        self.assertIn("tied: C=1024, C=512", rt.verdict_text(v))

    def test_one_point_is_no_ranking_and_provisional_is_carried(self):
        v = rt.rank_verdict(self.entries((256, 0.9)) + [{"conc": 512, "s": None, "sigma_s": 0.01,
                                                          "provisional": False}])
        self.assertEqual(v["verdict"], "no ranking")
        v = rt.rank_verdict(self.entries((256, 0.9), (512, 0.5), provisional=True))
        self.assertTrue(v["provisional"])
        self.assertIn("(provisional)", rt.verdict_text(v))

    def test_sigma_formulas(self):
        self.assertAlmostEqual(rt.sigma_s([0.03, 0.04, 0.0, 0.0]), 0.025)
        a = {"admissible": True, "dir": "a", "point": "a", "conc": 512, "tput_per_gpu": 400.0, "intvty_p90": 100.0,
             "reasons": []}
        b = {**a, "dir": "b", "point": "b", "tput_per_gpu": 410.0, "intvty_p90": 95.0}
        s = rt.sigma_pair("reference", a, b, False)
        self.assertAlmostEqual(s["axes"]["total"]["sigma"], sd1(400, 410))
        self.assertAlmostEqual(s["axes"]["p90_interactivity"]["sigma"], sd1(100, 95))
        with self.assertRaises(SystemExit):  # an inadmissible pair needs --rank-provisional
            rt.sigma_pair("reference", a, {**b, "admissible": False, "reasons": ["visitor"]}, False)
        self.assertTrue(rt.sigma_pair("reference", a, {**b, "admissible": False, "reasons": ["visitor"]},
                                      True)["provisional"])


@NEEDS_TOOLKIT
@NEEDS_INFERENCEX
class RankEndToEnd(unittest.TestCase):
    """--rank-rule geomean-total-p90 over kept-point fixtures of two engines at three concurrencies."""

    ROWS = (rank_row(450084, 256, 200.0, 210.0), rank_row(450085, 512, 400.0, 100.0),
            rank_row(450081, 1024, 640.0, 80.0), rank_row(449000, 1024, 600.0, 70.0, date="2026-12-01"))

    def build(self, root: Path, ref_1024_admissible: bool = True) -> dict:
        p = {
            "ts256": rank_point(root, "ts256", 256, 100.0, 0.010),
            "ts512": rank_point(root, "ts512", 512, 300.0, 0.0125),
            "ts1024a": rank_point(root, "ts1024a", 1024, 500.0, 0.020),
            "ts1024b": rank_point(root, "ts1024b", 1024, 515.0, 0.020, export=False),
            "v256": rank_point(root, "v256", 256, 200.0, 0.005, "vllm"),
            "v512a": rank_point(root, "v512a", 512, 400.0, 0.010, "vllm"),
            "v512b": rank_point(root, "v512b", 512, 410.0, 0.0105, "vllm"),
            "v1024": rank_point(root, "v1024", 1024, 600.0, 0.0125, "vllm", admissible=ref_1024_admissible),
        }
        return p

    def rank(self, root: Path, p: dict, *extra: str) -> tuple[dict, str, str]:
        out = root / f"out{len(list(root.glob('out*')))}"
        argv = position_argv(INFERENCEX, table_json(root, *self.ROWS), out,
                             [p["ts256"], p["ts512"], p["ts1024a"], p["ts1024b"]], "--min-repetitions", "1",
                             "--rank-rule", "geomean-total-p90",
                             "--rank-spread", f"target={p['ts1024a']},{p['ts1024b']}",
                             "--rank-spread", f"reference={p['v512a']},{p['v512b']}",
                             "--rank-row", "450084", "--rank-row", "450085", "--rank-row", "450081", *extra)
        for name in ("v256", "v512a", "v512b", "v1024"):
            argv += ["--rank-reference-point", str(p[name])]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(rt.main(argv), 0)
        return json.loads((out / "rank.json").read_text()), (out / "rank.md").read_text(), printed.getvalue()

    def test_both_bases_sigma_verdict_and_beside_values(self):
        with scratch() as root:
            doc, md, printed = self.rank(root, self.build(root))
            st_t, si_t = sd1(500, 515), sd1(50, 50)
            st_r, si_r = sd1(400, 410), sd1(100, 1 / 0.0105)
            sig_local = 0.5 * (st_t ** 2 + si_t ** 2 + st_r ** 2 + si_r ** 2) ** 0.5
            self.assertAlmostEqual(doc["sigma_s_local"], sig_local)
            self.assertAlmostEqual(doc["sigma_s_published"], 0.5 * (st_t ** 2 + si_t ** 2) ** 0.5)
            local = {e["conc"]: e for e in doc["local"]["entries"]}
            self.assertAlmostEqual(local[256]["s"], 0.5)  # r_T 100/200, r_I 100/200
            self.assertAlmostEqual(local[512]["r_T"], 300 / 405)  # the reference's median of its two hours
            self.assertAlmostEqual(local[512]["r_I"], 80 / ((100 + 1 / 0.0105) / 2))
            self.assertAlmostEqual(local[1024]["s"], ((507.5 / 600) * (50 / 80)) ** 0.5)
            v = doc["local"]["verdict"]
            self.assertEqual((v["verdict"], v["worst"], v["provisional"]), ("worst", 256, False))
            pub = {e["conc"]: e for e in doc["published"]["entries"]}
            self.assertAlmostEqual(pub[256]["s"], ((100 / 200) * (100 / 210)) ** 0.5)
            self.assertAlmostEqual(pub[1024]["r_T"], 507.5 / 640)
            self.assertEqual(doc["published"]["verdict"]["worst"], 256)
            self.assertTrue(doc["verdicts_agree"])
            # the rule and its spread formula are printed; the table's other C=1024 vLLM row is listed, older
            for text in (rt.RANK_RULE, rt.RANK_SPREAD_RULE, "#449000 TP8/EP8+DPA 2026-12-01 (older)",
                         "Local and published verdicts agree."):
                self.assertIn(text, md)
            self.assertIn(rt.RANK_RULE, printed)
            # beside the ranking: request_times.py's pooled ms per output token and mean request time of EXPORT
            # (the owner's rule: an errored record with a request latency is a timed request and counts)
            kept = [x for x in EXPORT if x[0] == "profiling"]
            pooled = sum((end - start) * 1e3 - ttft for _, _, start, end, ttft, *_ in kept) / sum(
                x[7] - 1 for x in kept)
            mean_s = sum(end - start for _, _, start, end, *_ in kept) / len(kept)
            ts1024 = doc["per_concurrency"]["1024"]["target"]
            self.assertEqual((ts1024["n_used"], ts1024["n_admissible"]), (2, 2))
            self.assertAlmostEqual(ts1024["summary"]["pooled_ms_per_output_token"]["median"], pooled)
            self.assertAlmostEqual(ts1024["summary"]["mean_request_time_s"]["median"], mean_s)
            self.assertEqual(ts1024["summary"]["tput_per_gpu"], {"median": 507.5, "min": 500.0, "max": 515.0})
            self.assertAlmostEqual(doc["per_concurrency"]["256"]["reference"]["summary"]["ttft_p90_s"]["median"], 1.0)
            self.assertIn("| 1024 | target | 2 (2 of 2) | 507.5 [500.0, 515.0] |", md)

    def test_an_inadmissible_hour_is_missing_or_provisional(self):
        with scratch() as root:
            p = self.build(root, ref_1024_admissible=False)
            doc, md, _ = self.rank(root, p)
            local = {e["conc"]: e for e in doc["local"]["entries"]}
            self.assertEqual((local[1024]["s"], local[1024]["missing"]), (None, "no admissible reference hour"))
            self.assertFalse(doc["local"]["verdict"]["provisional"])
            doc, md, _ = self.rank(root, p, "--rank-provisional")
            local = {e["conc"]: e for e in doc["local"]["entries"]}
            self.assertTrue(local[1024]["provisional"])
            self.assertFalse(local[256]["provisional"])
            self.assertTrue(doc["local"]["verdict"]["provisional"])  # a provisional s enters the ranking
            self.assertFalse(doc["published"]["verdict"]["provisional"])  # the target's hours are all admitted
            self.assertIn(rt.RANK_PROVISIONAL_RULE, md)
            self.assertIn("| 1024 | reference | 1 (0 of 1) |", md)

    def test_refusals(self):
        with scratch() as root:
            p = self.build(root)
            for extra in (["--rank-provisional"], ["--rank-row", "450084"]):  # without --rank-rule
                with self.subTest(extra=extra), self.assertRaises(SystemExit), quiet_stderr():
                    quiet_main(position_argv(INFERENCEX, table_json(root, *self.ROWS), root / "x", [p["ts256"]],
                                             *extra))
            base = position_argv(INFERENCEX, table_json(root, *self.ROWS), root / "y", [p["ts256"]],
                                 "--rank-rule", "geomean-total-p90", "--rank-reference-point", str(p["v256"]))
            with self.assertRaises(SystemExit), quiet_stderr():  # no spread pairs
                quiet_main(base)
            other = rank_point(root, "ts256-other-build", 256, 110.0, 0.010, ts=TS_NEW)
            with self.assertRaises(SystemExit) as refused:  # two builds of one engine at one C
                quiet_main(base + ["--point", str(other), "--rank-spread", f"target={p['ts1024a']},{p['ts1024b']}",
                                   "--rank-spread", f"reference={p['v512a']},{p['v512b']}"])
            self.assertIn("several builds", str(refused.exception))


if __name__ == "__main__":
    unittest.main()
