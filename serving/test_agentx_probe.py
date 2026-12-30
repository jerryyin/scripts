"""serving/agentx_probe.py on cut AIPerf exports (fixtures/agentx-probe/, README there). No GPU, no server.

INFERENCEX_E2E names InferenceX's inferencex-e2e directory (SemiAnalysisAI/InferenceX
d490919c996b5169a3e9345ae3c64e32ccfba357 or later), whose code computes every metric; without it every test is
skipped.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "agentx_probe.py"
FIXTURES = HERE / "fixtures" / "agentx-probe"
TS384 = FIXTURES / "tokenspeed-dp2tp2-c384-records.jsonl"
VLLM256 = FIXTURES / "vllm-dp2-umbp-c256-records.jsonl"
EVIDENCE = FIXTURES / "evidence-three-points.json"  # an evidence mode JSON: two 2gpu-queueing points, one ep-healthy
INFX = os.environ.get("INFERENCEX_E2E")
sys.path.insert(0, str(HERE))
import agentx_probe as AP  # noqa: E402


def command_line(conc: int, warmup: str) -> str:
    """The agentx argv InferenceX's replay_argv writes (benchmark_command.txt): standard (no warmup option, the
    preset's), fast (InferenceX's fast mode: 1200 s, --warmup-requests-per-lane 1) or the option's value."""
    duration, option = ("3600", []) if warmup == "standard" else (
        ("1200", ["--warmup-requests-per-lane", "1"]) if warmup == "fast" else ("1200", [warmup]))
    return " ".join(["/x/agentx", "profile", "--url", "http://127.0.0.1:1", "--concurrency", str(conc),
                     "--benchmark-duration", duration, *option, "--tokenizer-trust-remote-code",
                     "--public-dataset", "semianalysis_cc_traces_weka_062126"]) + "\n"


@unittest.skipUnless(INFX, "set INFERENCEX_E2E to InferenceX's inferencex-e2e directory")
class AgentxProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ix = AP.import_infx(Path(INFX))

    def point(self, tmp: Path, name: str, source: Path, conc: int, gpus: int = 2, osl_scale: int = 1,
              warmup: str | None = "standard") -> Path:
        """A kept point: aiperf/profile_export.jsonl (the fixture, output lengths scaled by osl_scale), the
        aggregate InferenceX's code gives for it (request_metrics as process_agentic_result nests them) and
        aiperf/benchmark_command.txt, the agentx argv of a standard (InferenceX's default) or fast
        (AIPERF_EXPERIMENTAL_FAST=1) warmup; warmup None writes none."""
        d = tmp / name
        (d / "aiperf").mkdir(parents=True)
        lines = []
        for line in source.read_text().splitlines():
            rec = json.loads(line)
            if osl_scale != 1 and "output_sequence_length" in rec["metrics"]:
                rec["metrics"]["output_sequence_length"]["value"] *= osl_scale
            lines.append(json.dumps(rec))
        export = d / "aiperf" / "profile_export.jsonl"
        export.write_text("\n".join(lines) + "\n")
        records, accounting = self.ix.load(export)
        _, nested = self.ix.request(records, {})
        flat, _ = self.ix.request(records, {})
        nested["throughput"]["per_gpu"] = {"total_tput_tps": flat["total_tput_tps"] / gpus,
                                           "output_tput_tps": flat["output_tput_tps"] / gpus}
        agg = self.ix.round_floats({"conc": conc, "num_gpus": gpus, "framework": "tokenspeed",
                                    "request_accounting": accounting, "request_metrics": nested})
        path = d / f"agentic-c{conc}.json"
        path.write_text(json.dumps(agg))
        if warmup is not None:
            (d / "aiperf" / "benchmark_command.txt").write_text(command_line(conc, warmup))
        return path

    def run_tool(self, *argv: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "INFERENCEX_E2E": INFX, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run([sys.executable, str(TOOL), *argv], env=env, text=True, capture_output=True)

    def test_cut_keeps_the_profiling_records_ended_by_t0_plus_t(self) -> None:
        """The cut drops warmup and errored records (InferenceX's loader), then every record ending after t0 + T,
        t0 the earliest credit_issued_ns; its metrics are InferenceX's over exactly those records."""
        for source, warmup, errored in ((TS384, 11, 0), (VLLM256, 9, 2)):
            with self.subTest(source=source.name):
                records, accounting = self.ix.load(source)
                self.assertEqual((accounting["records_warmup_dropped"], accounting["records_error_dropped"]),
                                 (warmup, errored))
                t0 = min(int(r["metadata"]["credit_issued_ns"]) for r in records)
                kept = AP.cut_records(records, 1200)
                self.assertTrue(kept and len(kept) < len(records))
                self.assertEqual(kept, [r for r in records if int(r["metadata"]["request_end_ns"]) <= t0 + 1200e9])
                self.assertIs(AP.cut_records(records, None), records)
                m = AP.metrics(self.ix, kept, 2)
                flat, _ = self.ix.latency(kept)
                tput, _ = self.ix.throughput(kept)
                self.assertEqual(m["total"], tput["total_tput_tps"] / 2)
                self.assertEqual(m["output"], tput["output_tput_tps"] / 2)
                # the dashboard's AgentX interactivity: 1 / the full-response ITL percentile where records have it
                self.assertEqual(m["p90"], 1 / flat["p90_full_response_itl"])
                self.assertEqual(m["requests"], len(kept))

    def test_verify_reproduces_the_aggregate_and_reports_a_difference(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            agg = self.point(tmp, "p", TS384, 384)
            done = self.run_tool("verify", str(agg))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertTrue(done.stdout.startswith("equal C=384"), done.stdout)
            data = json.loads(agg.read_text())
            data["request_metrics"]["throughput"]["per_gpu"]["output_tput_tps"] += 1
            agg.write_text(json.dumps(data))
            done = self.run_tool("verify", str(agg))
            self.assertEqual(done.returncode, 1)
            self.assertIn("DIFFER per_gpu_output_tput_tps", done.stdout)

    def test_calibrate_then_predict_divides_the_cut_by_the_ratio_and_flags_another_speed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a = self.point(tmp, "a", TS384, 384)
            fast = self.point(tmp, "fast", TS384, 384, osl_scale=2)
            cal = tmp / "cal.json"
            done = self.run_tool("calibrate", "--cut-s", "1200", "--out", str(cal), f"x={a}")
            self.assertEqual(done.returncode, 0, done.stderr)
            table = json.loads(cal.read_text())
            self.assertEqual(table["cut_s"], 1200)
            row = table["by_concurrency"]["384"]
            records, _ = self.ix.load(a.parent / "aiperf" / "profile_export.jsonl")
            full, cut = AP.metrics(self.ix, records, 2), AP.metrics(self.ix, AP.cut_records(records, 1200), 2)
            for m in AP.METRICS:
                self.assertAlmostEqual(row["ratio"][m], cut[m] / full[m], places=12)
            out = tmp / "pred.json"
            done = self.run_tool("--json", str(out), "predict", "--calibration", str(cal), str(a), str(fast))
            self.assertEqual(done.returncode, 0, done.stderr)
            same, other = json.loads(out.read_text())
            for m in AP.METRICS:  # the calibration point predicts its own full values
                self.assertAlmostEqual(same["prediction"][m], full[m], delta=1e-9 * full[m])
            self.assertIsNone(same["warning"])
            self.assertAlmostEqual(other["speed"], 2.0, places=2)
            self.assertIn("extrapolated", other["warning"])
            # the same records served by 8 GPUs: per-lane progress (output per server) is the calibration's, so the
            # speed is 1, but no 8-GPU full point calibrates it
            eight = self.point(tmp, "eight", TS384, 384, gpus=8)
            done = self.run_tool("--json", str(out), "predict", "--calibration", str(cal), str(eight))
            self.assertEqual(done.returncode, 0, done.stderr)
            (wide,) = json.loads(out.read_text())
            self.assertAlmostEqual(wide["speed"], 1.0, places=9)
            self.assertIn("ran on 8 GPUs, the calibration points on [2]", wide["warning"])
            self.assertNotIn("extrapolated", wide["warning"])
            refused = self.run_tool("predict", "--calibration", str(cal), str(self.point(tmp, "c64", TS384, 64)))
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("no point at C=64", refused.stderr)

    def test_validate_leaves_the_configuration_out_and_counts_pairs_across_configurations(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a1, a2 = self.point(tmp, "a1", TS384, 384), self.point(tmp, "a2", TS384, 384)
            b = self.point(tmp, "b", TS384, 384, osl_scale=2)
            lone = self.point(tmp, "lone", VLLM256, 256)
            out = tmp / "v.json"
            done = self.run_tool("--json", str(out), "validate", "--cut-s", "1200", "--band", "256:384",
                                 f"x={a1}", f"x={a2}", f"y={b}", f"z={lone}")
            self.assertEqual(done.returncode, 0, done.stderr)
            v = json.loads(out.read_text())
            rows = {r["name"]: r for r in v["rows"]}
            self.assertIsNone(rows["lone"]["prediction"])  # no other configuration at C=256
            # a1 is predicted from y's ratio alone (a2 is its own configuration): output scales with OSL in both,
            # so the ratios are equal up to the ISL share of total
            ratio_b = json.loads(json.dumps(AP.ratio_table(
                [AP.load_point(self.ix, AP.parse_point(f"y={b}", True), [1200.0])], "1200")))["384"]["ratio"]
            a = AP.load_point(self.ix, AP.parse_point(f"x={a1}", True), [1200.0])
            for m in AP.METRICS:
                self.assertAlmostEqual(rows["a1"]["prediction"][m], a["cuts"]["1200"][m] / ratio_b[m], places=6)
            # pairs across configurations at one concurrency: (a1, b), (a2, b), three metrics each
            self.assertEqual(v["ranking"]["all"][1], 6)
            self.assertEqual(v["ranking_by_band"]["256-384"]["all"][1], 6)
            self.assertEqual(v["summary"]["output"]["n"], 3)
            self.assertIn("| 256-384 | output tok/s/GPU | 3 |", done.stdout)

    def test_validate_reports_repeatability_and_refuses_duplicate_names(self) -> None:
        """Repetitions of one configuration at one concurrency: the spread of the cut beside the spread of the
        full values; two points of one name would merge their predictions, so validate refuses them."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a1, a2 = self.point(tmp, "a1", TS384, 384), self.point(tmp, "a2", TS384, 384, osl_scale=2)
            b = self.point(tmp, "b", TS384, 384, osl_scale=3)
            out = tmp / "v.json"
            done = self.run_tool("--json", str(out), "validate", f"x={a1}", f"x={a2}", f"y={b}")
            self.assertEqual(done.returncode, 0, done.stderr)
            (rep,) = json.loads(out.read_text())["repeatability"]
            self.assertEqual((rep["conc"], rep["config"], rep["n"]), (384, "x", 2))
            pa1, pa2 = (AP.load_point(self.ix, AP.parse_point(f"x={p}", True), [1200.0]) for p in (a1, a2))
            for m in AP.METRICS:
                cuts = [pa1["cuts"]["1200"][m], pa2["cuts"]["1200"][m]]
                fulls = [pa1["full"][m], pa2["full"][m]]
                self.assertAlmostEqual(rep["probe"][m], max(cuts) / min(cuts) - 1, places=12)
                self.assertAlmostEqual(rep["full"][m], max(fulls) / min(fulls) - 1, places=12)
            self.assertIn("| 384 | x | 2 |", done.stdout)
            run = tmp / "job" / "run" / "agentic-c384"
            run.mkdir(parents=True)
            (run / "agentic-c384.json").write_text(a1.read_text())
            (run / "result" / "aiperf_artifacts").mkdir(parents=True)
            (run / "result" / "aiperf_artifacts" / "profile_export.jsonl").write_text(
                (a1.parent / "aiperf" / "profile_export.jsonl").read_text())
            self.assertEqual(AP.parse_point(str(run / "agentic-c384.json"), False)["name"], "job")
            twin = tmp / "again" / "a1"
            (twin / "aiperf").mkdir(parents=True)
            (twin / "agentic-c384.json").write_text(a1.read_text())
            (twin / "aiperf" / "profile_export.jsonl").write_text(
                (a1.parent / "aiperf" / "profile_export.jsonl").read_text())
            refused = self.run_tool("validate", f"x={a1}", f"y={twin / 'agentic-c384.json'}")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("two points are named 'a1'", refused.stderr)

    def test_points_lists_full_points_once_per_export(self) -> None:
        """points: every aggregate with its export beside it and a full-length profile, one row per distinct export
        (the kept copy named over a run directory's copy of the same export), probes and non-aggregates left out."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            kept = self.point(tmp / "kept", "a1", TS384, 384)
            other = self.point(tmp / "kept", "b", TS384, 384, osl_scale=2)
            run = tmp / "jobs" / "job" / "run" / "agentic-c384"
            (run / "result" / "aiperf_artifacts").mkdir(parents=True)
            (run / "agentic-c384.json").write_text(kept.read_text())
            (run / "result" / "aiperf_artifacts" / "profile_export.jsonl").write_bytes(
                (kept.parent / "aiperf" / "profile_export.jsonl").read_bytes())
            (run / "agentic-c384.acceptance.json").write_text("{}")
            probe = self.point(tmp / "kept", "probe", TS384, 384, osl_scale=3)
            data = json.loads(probe.read_text())
            data["request_metrics"]["throughput"]["duration_seconds"] = 1260.0
            probe.write_text(json.dumps(data))
            notagg = tmp / "kept" / "c" / "agentic-c64.json"
            (notagg.parent / "aiperf").mkdir(parents=True)
            notagg.write_text("[]")
            (notagg.parent / "aiperf" / "profile_export.jsonl").write_text("")
            duration = json.loads(kept.read_text())["request_metrics"]["throughput"]["duration_seconds"]
            out = tmp / "points.json"
            done = self.run_tool("--json", str(out), "points", "--min-profile-s", str(duration - 1), str(tmp))
            self.assertEqual(done.returncode, 0, done.stderr)
            rows = json.loads(out.read_text())
            self.assertEqual([r["name"] for r in rows], ["a1", "b"])
            a1 = rows[0]
            self.assertEqual((a1["aggregate"], a1["copies"]), (str(kept), [str(run / "agentic-c384.json")]))
            export = kept.parent / "aiperf" / "profile_export.jsonl"
            self.assertEqual(a1["export_sha256"], hashlib.sha256(export.read_bytes()).hexdigest())
            self.assertEqual((a1["conc"], a1["gpus"], a1["duration_s"]), (384, 2, duration))
            agg = json.loads(other.read_text())["request_metrics"]["throughput"]["per_gpu"]
            self.assertEqual((rows[1]["total"], rows[1]["output"]), (agg["total_tput_tps"], agg["output_tput_tps"]))
            self.assertIn("| 384 | 2 | tokenspeed |", done.stdout)
            paths = self.run_tool("points", "--paths", "--min-profile-s", "1000", str(tmp / "kept"), str(tmp / "jobs"))
            self.assertEqual(paths.returncode, 0, paths.stderr)
            self.assertEqual(paths.stdout.splitlines(), [str(kept), str(other), str(probe)])
            # the fixture spans the hour's profile, so the default threshold (a full point) keeps a1 and b
            self.assertGreater(duration, AP.FULL_PROFILE_S)
            full = self.run_tool("points", "--paths", str(tmp))
            self.assertEqual(full.stdout, f"{kept}\n{other}\n")

    def test_candidate_estimators(self) -> None:
        """--estimator cut predicts the cut itself; steady keeps the ramp's records and weighs the later ones to fill
        the hour: with a horizon of the cut's own length every weight is 1, so its throughput is the cut's tokens
        over the cut's duration and its P90 the cut's up to the weighted percentile's interpolation."""
        records, _ = self.ix.load(TS384)
        cut = AP.metrics(self.ix, AP.cut_records(records, 1200), 2)
        full_weight = AP.steady(records, 2, 1200, 600, horizon_s=1200)  # weight (1200-600)/(1200-600) = 1
        self.assertAlmostEqual(full_weight["output"], cut["output"] * cut["duration_s"] / (1200 + cut["duration_s"]
                               - 1200), places=6)
        self.assertAlmostEqual(full_weight["p90"], cut["p90"], delta=0.05 * cut["p90"])
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a, b = self.point(tmp, "a", TS384, 384), self.point(tmp, "b", TS384, 384, osl_scale=2)
            out = tmp / "v.json"
            done = self.run_tool("--json", str(out), "validate", "--estimator", "cut", f"x={a}", f"y={b}")
            self.assertEqual(done.returncode, 0, done.stderr)
            rows = {r["name"]: r for r in json.loads(out.read_text())["rows"]}
            for m in AP.METRICS:
                self.assertAlmostEqual(rows["a"]["prediction"][m], cut[m], places=9)
            done = self.run_tool("--json", str(out), "validate", "--estimator", "steady", "--ramp-s", "600",
                                 f"x={a}", f"y={b}")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("ranking (steady estimate)", done.stdout)

    def test_warmup_kind_reads_the_agentx_argv_else_the_warmup_records(self) -> None:
        """WARMUP_RULE: benchmark_command.txt (aiperf/ of a kept point, result/ of a run directory) declares the
        kind; without it the aggregate's warmup records per lane decide; without both it is unknown."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            cases = (("standard", "standard", None), ("fast", "fast", "1"),
                     ("--warmup-requests-per-lane=1", "fast", "1"), ("--warmup-requests-per-lane=5", "per-lane-5", "5"))
            for warmup, kind, declared in cases:
                with self.subTest(warmup=warmup):
                    agg = self.point(tmp, f"k-{kind}-{len(warmup)}", TS384, 384, warmup=warmup)
                    got = AP.warmup_kind(agg, json.loads(agg.read_text()))
                    self.assertEqual((got["kind"], got["declared_per_lane"], got["source"], got["records"]),
                                     (kind, declared, "aiperf/benchmark_command.txt", 11))
            run = tmp / "job" / "run" / "agentic-c384-fast-warmup"
            (run / "result").mkdir(parents=True)
            (run / "result" / "benchmark_command.txt").write_text(command_line(384, "fast"))
            got = AP.warmup_kind(run / "agentic-c384-fast-warmup.json", {"conc": 384})
            self.assertEqual((got["kind"], got["source"]), ("fast", "result/benchmark_command.txt"))
            bare = tmp / "bare" / "agentic-c384.json"
            for warm, kind in ((4249, "standard"), (384, "fast")):
                got = AP.warmup_kind(bare, {"conc": 384, "request_accounting": {"records_warmup_dropped": warm}})
                self.assertEqual((got["kind"], got["source"], got["per_lane"]), (kind, "warmup records", warm / 384))
            self.assertEqual(AP.warmup_kind(bare, {"conc": 384})["kind"], "unknown")

    def test_warmup_kind_without_the_argv_reads_run_json_s_warmup_label(self) -> None:
        """WARMUP_RULE: a point without benchmark_command.txt takes its kind from manage_server.py's run.json label of
        its measure (per-lane-N from --client-warmup-requests, infx-fast from --client-fast-warmup), beside the
        aggregate (a kept point) or above it (a run directory), before the warmup records per lane; an unlabelled or
        absent entry leaves the records to decide; the argv, when present, still decides."""
        def run_json(directory: Path, *points: dict) -> None:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "run.json").write_text(json.dumps({"points": list(points)}))

        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            # warmup records 3 per lane: the records alone read standard, the label says per-lane-3
            kept = tmp / "kept" / "agentic-c64-warmup-3.json"
            run_json(kept.parent, {"measure": "agentic-c64", "admissible": True},
                     {"measure": "agentic-c64-warmup-3", "warmup": "per-lane-3"})
            agg = {"conc": 64, "request_accounting": {"records_warmup_dropped": 192}}
            got = AP.warmup_kind(kept, agg)
            self.assertEqual((got["kind"], got["declared_per_lane"], got["source"], got["per_lane"]),
                             ("per-lane-3", "3", "run.json", 3.0))
            # a run directory <run>/<measure>/<measure>.json, run.json two levels up; 2 per lane read fast alone
            run = tmp / "job" / "run"
            run_json(run, {"measure": "agentic-c64-warmup-2", "warmup": "per-lane-2"},
                     {"measure": "agentic-c64-warmup-1", "warmup": "per-lane-1"},
                     {"measure": "agentic-c64-fast-warmup", "warmup": "infx-fast"},
                     {"measure": "agentic-c64"})
            cases = (("agentic-c64-warmup-2", 128, "per-lane-2", "2"), ("agentic-c64-warmup-1", 64, "fast", "1"),
                     ("agentic-c64-fast-warmup", 64, "fast", "1"))
            for measure, warm, kind, declared in cases:
                with self.subTest(measure=measure):
                    got = AP.warmup_kind(run / measure / f"{measure}.json",
                                         {"conc": 64, "request_accounting": {"records_warmup_dropped": warm}})
                    self.assertEqual((got["kind"], got["declared_per_lane"], got["source"]),
                                     (kind, declared, "../run.json"))
            # unlabelled entry, or no entry for the measure: the warmup records decide, as before
            for measure in ("agentic-c64", "agentic-c64-other"):
                with self.subTest(measure=measure):
                    got = AP.warmup_kind(run / measure / f"{measure}.json",
                                         {"conc": 64, "request_accounting": {"records_warmup_dropped": 640}})
                    self.assertEqual((got["kind"], got["source"]), ("standard", "warmup records"))
            # the argv still decides when it is there
            (kept.parent / "aiperf").mkdir()
            (kept.parent / "aiperf" / "benchmark_command.txt").write_text(command_line(64, "--warmup-requests-per-lane=5"))
            got = AP.warmup_kind(kept, agg)
            self.assertEqual((got["kind"], got["source"]), ("per-lane-5", "aiperf/benchmark_command.txt"))
            # a run.json that is not JSON is skipped
            (kept.parent / "aiperf" / "benchmark_command.txt").unlink()
            (kept.parent / "run.json").write_text("{")
            self.assertEqual(AP.warmup_kind(kept, agg)["source"], "warmup records")

    def test_calibrate_and_validate_refuse_mixed_warmup_and_predict_refuses_another_kind(self) -> None:
        """calibrate and validate refuse points of two warmup kinds; calibrate records its kind; predict refuses a
        probe of another kind unless --cross-warmup, which warns; a calibration without a kind is standard."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a, b = self.point(tmp, "a", TS384, 384), self.point(tmp, "b", TS384, 384, osl_scale=2)
            fast = self.point(tmp, "f", TS384, 384, warmup="fast")
            cal = tmp / "cal.json"
            for mode in (("calibrate", "--cut-s", "1200", "--out", str(cal)), ("validate",)):
                with self.subTest(mode=mode[0]):
                    refused = self.run_tool(*mode, f"x={a}", f"y={fast}")
                    self.assertNotEqual(refused.returncode, 0)
                    self.assertIn(f"{mode[0]}: the points mix warmup kinds ['fast', 'standard']", refused.stderr)
            done = self.run_tool("calibrate", "--cut-s", "1200", "--out", str(cal), f"x={a}", f"y={b}")
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("(warmup standard)", done.stdout)
            table = json.loads(cal.read_text())
            self.assertEqual(table["warmup_kind"], "standard")
            self.assertEqual({p["warmup_kind"]["kind"] for p in table["points"]}, {"standard"})
            refused = self.run_tool("predict", "--calibration", str(cal), str(fast))
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("a fast-warmup probe on a standard-warmup calibration", refused.stderr)
            out = tmp / "pred.json"
            done = self.run_tool("--json", str(out), "predict", "--cross-warmup", "--calibration", str(cal), str(fast))
            self.assertEqual(done.returncode, 0, done.stderr)
            (row,) = json.loads(out.read_text())
            self.assertEqual((row["warmup_kind"], row["calibration_warmup_kind"]), ("fast", "standard"))
            self.assertIn("cross-warmup: a fast-warmup probe on a standard-warmup calibration", row["warning"])
            done = self.run_tool("--json", str(out), "predict", "--calibration", str(cal), str(a))
            self.assertEqual(done.returncode, 0, done.stderr)
            (row,) = json.loads(out.read_text())
            self.assertNotIn("cross-warmup", row["warning"] or "")
            self.assertEqual(row["calibration_warmup_kind"], "standard")
            del table["warmup_kind"]  # a calibration written before the warmup rule
            cal.write_text(json.dumps(table))
            done = self.run_tool("--json", str(out), "predict", "--calibration", str(cal), str(a))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(out.read_text())[0]["calibration_warmup_kind"], "standard")
            self.assertNotEqual(self.run_tool("predict", "--calibration", str(cal), str(fast)).returncode, 0)

    def test_pair_compares_the_probes_cut_with_the_full_points_cut(self) -> None:
        """pair: probe cut / full point's cut - 1 per metric at T, each point's warmup kind and span, exit 1 when a
        tolerance fails; points of another concurrency are refused."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            full = self.point(tmp, "full", TS384, 384)
            same = self.point(tmp, "same", TS384, 384, warmup="fast")
            other = self.point(tmp, "other", TS384, 384, osl_scale=2, warmup="fast")
            out = tmp / "pair.json"
            done = self.run_tool("--json", str(out), "pair", "--tolerance", "total=0.003", "--tolerance",
                                 "output=0.017", "--tolerance", "p90=0.056", str(full), str(same))
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            result = json.loads(out.read_text())
            self.assertEqual((result["full_point"]["warmup_kind"]["kind"], result["probe"]["warmup_kind"]["kind"]),
                             ("standard", "fast"))
            self.assertEqual(result["difference"], {m: 0.0 for m in AP.METRICS})
            self.assertTrue(result["within"])
            self.assertEqual(result["probe"]["warmup"]["records"], 11)
            records, _ = self.ix.load(TS384)
            t0 = min(int(r["metadata"]["credit_issued_ns"]) for r in records)
            window = result["probe"]["cut_window"]
            self.assertEqual(window, result["full_point"]["cut_window"])
            parse = lambda s: datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()  # noqa: E731
            self.assertAlmostEqual(parse(window["t0_utc"]), t0 / 1e9, places=5)
            self.assertAlmostEqual(parse(window["cut_end_utc"]) - parse(window["t0_utc"]), 1200.0, places=5)
            self.assertIn("output +0.0% (tolerance 1.7%: within)", done.stdout)
            self.assertIn(f"window {window['t0_utc']} - {window['cut_end_utc']}", done.stdout)
            # the window's t0 is the cut's (t0_of the records InferenceX loads): a profiling record that errored,
            # issued a minute before the first one InferenceX keeps, moves neither the cut nor its window
            errored = tmp / "errored.jsonl"
            errored.write_text(json.dumps({"metadata": {"benchmark_phase": "profiling",
                                                        "credit_issued_ns": t0 - 60 * 10**9,
                                                        "request_start_ns": t0 - 60 * 10**9,
                                                        "request_end_ns": t0 - 59 * 10**9},
                                           "metrics": {}, "error": {"type": "ClientError", "message": "refused"}})
                               + "\n" + TS384.read_text())
            with_error = self.point(tmp, "with-error", errored, 384, warmup="fast")
            done = self.run_tool("--json", str(out), "pair", str(full), str(with_error))
            self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
            result = json.loads(out.read_text())
            self.assertEqual(result["difference"], {m: 0.0 for m in AP.METRICS})
            self.assertEqual(result["probe"]["cut_window"], window)
            done = self.run_tool("--json", str(out), "pair", "--tolerance", "output=0.017", str(full), str(other))
            self.assertEqual(done.returncode, 1, done.stderr)
            result = json.loads(out.read_text())
            self.assertFalse(result["checks"]["output"]["within"])
            self.assertGreater(result["difference"]["output"], 0.5)
            self.assertIn("OUTSIDE", done.stdout)
            refused = self.run_tool("pair", str(full), str(self.point(tmp, "c64", TS384, 64, warmup="fast")))
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("pair: the full point's conc 384 is not the probe's 64", refused.stderr)
            bad = self.run_tool("pair", "--tolerance", "ttft=0.1", str(full), str(same))
            self.assertNotEqual(bad.returncode, 0)

    def test_bias_splits_the_profile_into_ramp_steady_and_rest(self) -> None:
        records, _ = self.ix.load(TS384)
        b = AP.bias(records, 2, 1200, 600)
        self.assertEqual(sum(w["requests"] for w in b["rates"].values()), len(records))
        t0 = AP.t0_of(records)
        inflight = [r for r in records if int(r["metadata"]["request_start_ns"]) <= t0 + 1200e9
                    < int(r["metadata"]["request_end_ns"])]
        self.assertEqual(b["inflight_at_cut"]["requests"], len(inflight))
        kept = AP.cut_records(records, 1200)
        self.assertAlmostEqual(b["mean_osl"]["cut"], statistics.mean(
            r["metrics"]["output_sequence_length"]["value"] for r in kept))
        self.assertEqual(set(b["p90_intvty_by_start"]), {"ramp", "steady", "rest"})
        warm = AP.warmup_span(str(TS384))
        self.assertEqual(warm["records"], 11)
        self.assertGreater(warm["span_s"], 0)
        with tempfile.TemporaryDirectory() as name:
            done = self.run_tool("bias", "--cut-s", "1200", str(self.point(Path(name), "p", TS384, 384)))
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("| p | 384 |", done.stdout)


    def test_window_at_start_zero_is_the_cut_and_the_rules_select_their_records(self) -> None:
        """WINDOW_RULE: issued [0, T] is the cut at T; issued [s, s + T] keeps the profiling records issued at or
        after t0 + s that ended by t0 + s + T (warmup records only for s < 0); completed keeps every record ended in
        (t0 + s, t0 + s + T] and divides its tokens by T."""
        records, _ = self.ix.load(TS384)
        warm = AP.warmup_records(str(TS384))
        self.assertEqual(len(warm), 11)
        self.assertTrue(all(r["metadata"]["benchmark_phase"] != "profiling" for r in warm))
        t0 = AP.t0_of(records)
        cut = AP.metrics(self.ix, AP.cut_records(records, 1200), 2)
        win = AP.window_metrics(self.ix, records, warm, 2, t0, 0, 1200, "issued")
        for m in AP.METRICS:
            self.assertAlmostEqual(win[m], cut[m], places=9)
        ns = lambda r, k: int(r["metadata"][k])  # noqa: E731
        later = AP.select_window(records, warm, t0, 600, 1200, "issued")
        self.assertEqual(sorted(id(r) for r in later), sorted(
            id(r) for r in records if ns(r, "credit_issued_ns") >= t0 + 600e9 and ns(r, "request_end_ns") <= t0 + 1800e9))
        early = AP.select_window(records, warm, t0, -3000, 3600, "issued")
        self.assertTrue(any(r["metadata"]["benchmark_phase"] == "warmup" for r in early))
        done = AP.select_window(records, warm, t0, 600, 1200, "completed")
        self.assertEqual(len(done), sum(1 for r in records + warm if t0 + 600e9 < ns(r, "request_end_ns") <= t0 + 1800e9))
        rate = AP.window_metrics(self.ix, records, warm, 2, t0, 600, 1200, "completed")
        tokens = sum((AP._value(r, "input_sequence_length") or 0) + (AP._value(r, "output_sequence_length") or 0)
                     for r in done)
        self.assertAlmostEqual(rate["total"], tokens / 1200 / 2, places=6)
        self.assertEqual(rate["duration_s"], 1200)
        self.assertEqual(rate["requests"], len(done))
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "w.json"
            ran = self.run_tool("--json", str(out), "window", "--start-s", "0", "--t-s", "1200",
                                str(self.point(Path(name), "p", TS384, 384)))
            self.assertEqual(ran.returncode, 0, ran.stderr)
            (row,) = json.loads(out.read_text())
            for m in AP.METRICS:
                self.assertAlmostEqual(row["window"][m], cut[m], places=9)

    def test_settle_bins_the_warmup_and_the_profile_from_t0(self) -> None:
        """settle: bins end at t0 on the warmup side and start at t0 on the profile side; every record (both
        phases) ends in exactly one bin, so the bins' completed tokens add up; the hour is InferenceX's full value;
        the cut settle time is the first grid T after which every cut stays within the band; --windows-out writes
        NAME=START,END per bin."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            agg = self.point(tmp, "p", TS384, 384)
            p = AP.load_full(self.ix, AP.parse_point(str(agg), False))
            s = AP.settle(self.ix, p, 300.0, 0.03, 3600.0)
            starts = [b["start_s"] for b in s["bins"]]
            self.assertEqual(starts, sorted(starts))
            self.assertIn(0.0, starts)
            self.assertTrue(all(abs(x / 300 - round(x / 300)) < 1e-9 for x in starts))
            self.assertTrue(any(b["phase"] == "warmup" for b in s["bins"]))
            tokens = sum(b["completed"]["total"] * (b["completed"]["duration_s"]) * 2 for b in s["bins"]
                         if b["completed"])
            everything = p["records"] + p["warm"]
            self.assertAlmostEqual(tokens, sum((AP._value(r, "input_sequence_length") or 0)
                                               + (AP._value(r, "output_sequence_length") or 0) for r in everything),
                                   delta=1e-6 * tokens)
            full = AP.metrics(self.ix, p["records"], 2)
            for m in AP.METRICS:
                self.assertAlmostEqual(s["hour"][m], full[m], places=9)
            for m in AP.METRICS:
                t = s["settle"][m]["cut_s"]
                later = [c for c in s["cuts"] if t is not None and c["cut_s"] >= t]
                self.assertTrue(all(abs(c[m] / s["hour"][m] - 1) <= 0.03 for c in later))
                before = [c for c in s["cuts"] if t is None or c["cut_s"] < t]
                if before:
                    self.assertGreater(abs(before[-1][m] / s["hour"][m] - 1), 0.03)
            self.assertEqual(s["cold_burst"]["records"] + s["cold_burst"]["rest_records"], len(p["warm"]))
            windows = tmp / "bins.txt"
            ran = self.run_tool("settle", "--windows-out", str(windows), str(agg))
            self.assertEqual(ran.returncode, 0, ran.stderr)
            lines = windows.read_text().splitlines()
            self.assertEqual(len(lines), len(s["bins"]))
            self.assertTrue(lines[0].startswith("p:w-"))
            name0, _, span = lines[0].partition("=")
            self.assertEqual(len(span.split(",")), 2)
            self.assertIn("| metric | hour | cut settles at T s |", ran.stdout)

    def test_windows_calibrates_leave_one_configuration_out_per_window_and_regime(self) -> None:
        """windows: each window's calibrated error divides it by the median window / hour ratio of the other
        configurations' points at its concurrency (or of its --regime); per regime and T the summary; ranking pairs
        across configurations; an unknown regime member is refused; a mixed warmup kind is refused."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a = self.point(tmp, "a", TS384, 384)
            b = self.point(tmp, "b", TS384, 384, osl_scale=2)
            c = self.point(tmp, "c", TS384, 384, osl_scale=3)
            out = tmp / "w.json"
            ran = self.run_tool("--json", str(out), "windows", "--t-s", "600,1200", "--starts-table", "0,600",
                                "--regime", "one=a,b", "--regime", "two=c", f"x={a}", f"y={b}", f"z={c}")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            v = json.loads(out.read_text())
            rows = {(r["name"], r["key"]): r for r in v["rows"]}
            self.assertIn(("a", "600:1200"), rows)
            self.assertNotIn(("a", "2700:1200"), rows)  # s + T beyond the 3600 s horizon
            ra = rows[("a", "600:1200")]
            peers = [rows[(n, "600:1200")] for n in ("b", "c")]
            for m in AP.METRICS:
                ratio = statistics.median(1 + q["error"][m] for q in peers)
                self.assertAlmostEqual(ra["calibrated"][m], (1 + ra["error"][m]) / ratio - 1, places=9)
            pa = AP.load_full(self.ix, AP.parse_point(f"x={a}", True))
            w = AP.window_metrics(self.ix, pa["records"], pa["warm"], 2, pa["t0_ns"], 600, 1200, "issued")
            for m in AP.METRICS:
                self.assertAlmostEqual(ra["error"][m], w[m] / pa["hour"][m] - 1, places=9)
            self.assertEqual(set(v["by_t"]), {"one", "two", "all"})
            self.assertEqual(v["by_t"]["one"]["1200"]["uncalibrated"]["total"]["n"],
                             sum(1 for r in v["rows"] if r["regime"] == "one" and r["t_s"] == 1200))
            self.assertEqual(v["ranking_by_t"]["1200"]["all"][1],
                             3 * 3 * len(AP.window_starts(1200, 300, 3600, 0)))
            self.assertIn("0:600", v["starts_table"]["one"])
            self.assertIn("#### fixed windows: one", ran.stdout)
            ran = self.run_tool("windows", "--t-s", "1200", "--point-rows", "0:1200,600:1200", "--regime", "one=a,b",
                                "--regime", "two=c", f"x={a}", f"y={b}", f"z={c}")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            point_lines = [line for line in ran.stdout.splitlines() if line.startswith("| one | a | x | 384 |")]
            self.assertEqual(len(point_lines), 2)
            self.assertIn("[600, 1800]", point_lines[1])
            self.assertEqual({"0.03:uncalibrated", "0.05:calibrated:p90"} - set(v["shortest"]["one"]), set())
            ran = self.run_tool("--json", str(out), "windows", "--t-s", "1200", "--calibrate-by", "regime",
                                "--regime", "one=a,b", "--regime", "two=c", f"x={a}", f"y={b}", f"z={c}")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            v = json.loads(out.read_text())
            rows = {(r["name"], r["key"]): r for r in v["rows"]}
            self.assertIsNone(rows[("c", "0:1200")]["calibrated"])  # alone in its regime
            rb = rows[("b", "0:1200")]
            for m in AP.METRICS:  # calibrated from a alone, its regime's other configuration
                self.assertAlmostEqual(rb["calibrated"][m], (1 + rb["error"][m]) / (1 + rows[("a", "0:1200")]["error"][m])
                                       - 1, places=9)
            bad = self.run_tool("windows", "--regime", "one=a,nope", f"x={a}", f"y={b}")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("no point named nope", bad.stderr)
            fast = self.point(tmp, "fast", TS384, 384, warmup="fast")
            bad = self.run_tool("windows", f"x={a}", f"f={fast}")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("mix warmup kinds", bad.stderr)

    def test_run_cost_reads_the_kept_points_run_record_and_lease_times(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            agg = self.point(tmp, "p", TS384, 384)
            (agg.parent / "run.json").write_text(json.dumps({
                "load_window": {"started_at": "2026-12-05T02:40:37Z", "stopped_at": "2026-12-05T02:43:03Z"},
                "clients": [{"started_at": "2026-12-05T02:43:03Z", "finished_at": "2026-12-05T02:43:06Z"},
                            {"measure": "agentic-c384", "started_at": "2026-12-05T02:43:07Z",
                             "finished_at": "2026-12-05T04:43:24Z"}]}))
            (agg.parent / "lease").mkdir()
            (agg.parent / "lease" / "times.txt").write_text(
                "lock_acquired_utc 2026-12-05T02:40:36.841Z\nstart_utc 2026-12-05T02:40:37.150Z\n"
                "end_utc 2026-12-05T04:43:40.135Z\nexit_status 0\n")
            p = AP.load_full(self.ix, AP.parse_point(str(agg), False))
            self.assertEqual(p["cost"]["load_s"], 146.0)
            self.assertEqual(p["cost"]["client_s"], 7217.0)
            self.assertAlmostEqual(p["cost"]["lease_s"], 7382.985, places=6)
            self.assertEqual(p["cost"]["warmup_records"], 11)
            self.assertGreater(p["cost"]["profile_s"], 3000)

    def test_run_cost_takes_the_kept_lease_that_holds_t0_of_a_requeued_record_dir(self) -> None:
        """board/leased-job.sh keeps an earlier lease's times.txt in lease-<UTC>/ when the record dir is queued
        again (r1-tk-lease): a point served in that earlier lease costs that lease, not the latest (top) one; a t0 no
        lease holds falls back to the top one, as before."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            agg = self.point(tmp, "p", TS384, 384)
            t0 = AP.load_full(self.ix, AP.parse_point(str(agg), False))["t0_ns"] / 1e9
            def utc(s: float) -> str:
                return datetime.datetime.fromtimestamp(s, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

            def times(a: float, b: float) -> str:
                return f"lock_acquired_utc {utc(a)}\nstart_utc {utc(a)}\nend_utc {utc(b)}\nexit_status 0\n"

            lease = agg.parent / "lease"
            (lease / "lease-20261205T010000000000000").mkdir(parents=True)
            (lease / "lease-20261205T020000000000000").mkdir()
            (lease / "lease-20261205T010000000000000" / "times.txt").write_text(times(t0 - 9000, t0 - 5000))
            (lease / "lease-20261205T020000000000000" / "times.txt").write_text(times(t0 - 100, t0 + 4000))
            (lease / "times.txt").write_text(times(t0 + 5000, t0 + 6000))
            p = AP.load_full(self.ix, AP.parse_point(str(agg), False))
            self.assertAlmostEqual(p["cost"]["lease_s"], 4100.0, places=3)
            (lease / "lease-20261205T020000000000000" / "times.txt").unlink()
            p = AP.load_full(self.ix, AP.parse_point(str(agg), False))
            self.assertAlmostEqual(p["cost"]["lease_s"], 1000.0, places=3)

    def probe_of(self, tmp: Path, name: str, source: Path, conc: int, duration: int, osl_scale: int = 1,
                 warmup: str = "standard") -> Path:
        """A probe: the point with the agentx argv of a --client-duration NAME=duration run (InferenceX's
        --benchmark-duration; the records that end by t0 + duration are a full run's, CUT_RULE)."""
        agg = self.point(tmp, name, source, conc, osl_scale=osl_scale, warmup=warmup)
        command = agg.parent / "aiperf" / "benchmark_command.txt"
        command.write_text(command.read_text().replace("--benchmark-duration 3600", f"--benchmark-duration {duration}")
                           .replace("--benchmark-duration 1200", f"--benchmark-duration {duration}"))
        return agg

    def test_estimate_divides_the_probe_window_by_its_calibration_and_states_the_regime_band(self) -> None:
        """estimate: the probe's window [0, D] (D its --benchmark-duration) divided by the median window / hour ratio
        of the full points at its concurrency, the band recipe_bands() gives its regime and calibration, the speed
        warnings; a point across the collapsing line does not calibrate; no partner leaves it uncalibrated; a fast
        warmup and a window beyond the profile are refused; without --evidence it refuses to run; evidence mode builds
        an evidence file and, given one, prints its tables."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a = self.point(tmp, "a", TS384, 384)
            b = self.point(tmp, "b", TS384, 384, osl_scale=2)
            probe = self.probe_of(tmp, "probe", TS384, 384, 2400, osl_scale=3)
            out = tmp / "e.json"
            ran = self.run_tool("--json", str(out), "estimate", "--evidence", str(EVIDENCE), "--probe", str(probe),
                                "--probe-regime", "2gpu-queueing", f"x={a}", f"y={b}")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            r = json.loads(out.read_text())
            self.assertEqual((r["key"], r["calibration_used"]), ("0:2400", "concurrency"))
            pts = {n: AP.recipe_point(self.ix, AP.parse_point(str(p), False), ["0:2400"])
                   for n, p in (("a", a), ("b", b), ("probe", probe))}
            for m in AP.METRICS:
                ratio = statistics.median(pts[n]["windows"]["0:2400"][m] / pts[n]["hour"][m] for n in ("a", "b"))
                self.assertAlmostEqual(r["window"][m], pts["probe"]["windows"]["0:2400"][m], places=9)
                self.assertAlmostEqual(r["estimate"][m], r["window"][m] / ratio, places=6)
            band = AP.recipe_bands(AP.load_evidence(EVIDENCE))["2gpu-queueing"]["0:2400"]["concurrency"]
            self.assertEqual(r["band"], json.loads(json.dumps(band)))
            self.assertTrue(any("extrapolated" in w for w in r["warnings"]))  # 3x the output of a, 1.5x b's
            self.assertEqual(set(r["calibration"]["speeds"]), {"a", "b"})
            self.assertIsNone(r["full_point_check"])  # a 2400 s probe has no hour of its own
            self.assertIn("| output tok/s/GPU |", ran.stdout)
            ran = self.run_tool("--json", str(out), "estimate", "--evidence", str(EVIDENCE), "--probe", str(probe),
                                "--probe-regime", "2gpu-queueing", "--regime", "8gpu-collapsing=b", f"x={a}", f"y={b}")
            r = json.loads(out.read_text())
            self.assertEqual(r["calibration"]["points"], ["a"])
            self.assertEqual(r["excluded"][0]["reason"], "the other side of the collapsing line")
            ran = self.run_tool("--json", str(out), "estimate", "--evidence", str(EVIDENCE), "--probe", str(probe),
                                "--probe-regime", "ep-healthy")
            r = json.loads(out.read_text())
            self.assertEqual(r["calibration_used"], "none")
            self.assertEqual(r["estimate"], {m: r["window"][m] for m in AP.METRICS})
            self.assertEqual(r["band"]["total"], json.loads(json.dumps(
                AP.recipe_bands(AP.load_evidence(EVIDENCE))["ep-healthy"]["0:2400"]["none"]["total"])))
            short = self.run_tool("estimate", "--evidence", str(EVIDENCE), "--probe", str(probe), "--window", "0:3000",
                                  f"x={a}")
            self.assertNotEqual(short.returncode, 0)
            self.assertIn("does not cover the window [0, 3000]", short.stderr)
            fast = self.probe_of(tmp, "fast", TS384, 384, 1200, warmup="fast")
            refused = self.run_tool("estimate", "--evidence", str(EVIDENCE), "--probe", str(fast), f"x={a}")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("standard warmup only", refused.stderr)
            refused = self.run_tool("estimate", "--probe", str(probe), f"x={a}")
            self.assertEqual(refused.returncode, 2)
            self.assertIn("the following arguments are required: --evidence", refused.stderr)
            ev = tmp / "ev.json"
            made = self.run_tool("--json", str(ev), "evidence", "--keys", "0:1200,0:2400", "--regime", "one=a,b",
                                 "--provenance", "two fixture points", f"x={a}", f"y={b}")
            self.assertEqual(made.returncode, 0, made.stderr)
            doc = json.loads(ev.read_text())
            self.assertEqual((doc["schema"], doc["provenance"], [p["regime"] for p in doc["points"]]),
                             ("agentx_probe.evidence/1", "two fixture points", ["one", "one"]))
            self.assertEqual(set(doc["points"][0]["windows"]), {"0:1200", "0:2400"})
            tables = self.run_tool("evidence", "--evidence", str(ev))
            self.assertEqual((tables.returncode, tables.stdout), (0, AP.markdown_bands(doc)))
            for extra in ([], [f"x={a}"]):  # neither points nor --evidence, or both
                refused = self.run_tool("evidence", *(["--evidence", str(ev)] if extra else []), *extra)
                self.assertNotEqual(refused.returncode, 0)
                self.assertIn("or --evidence FILE", refused.stderr)
            ran = self.run_tool("--json", str(out), "estimate", "--evidence", str(ev), "--probe", str(probe),
                                "--probe-regime", "one", f"x={a}", f"y={b}")
            self.assertEqual(ran.returncode, 0, ran.stderr)
            r = json.loads(out.read_text())
            self.assertEqual(r["band"], json.loads(json.dumps(AP.recipe_bands(doc)["one"]["0:2400"]["concurrency"])))
            self.assertEqual(r["evidence"], "two fixture points")

    def test_ab_compares_one_window_against_the_regime_resolution_limit(self) -> None:
        """ab: B / A - 1 per metric over one window, each against recipe_ab_limits()' limit of the regime: resolved
        (better / worse, lower TTFT and ITL better) or not; another concurrency and a fast warmup are refused."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            a = self.probe_of(tmp, "a", TS384, 384, 2400)
            b = self.probe_of(tmp, "b", TS384, 384, 2400, osl_scale=2)
            out = tmp / "ab.json"
            ran = self.run_tool("--json", str(out), "ab", "--evidence", str(EVIDENCE), "--regime", "2gpu-queueing",
                                str(a), str(b))
            self.assertEqual(ran.returncode, 0, ran.stderr)
            r = json.loads(out.read_text())
            self.assertEqual(r["key"], "0:2400")
            limits = AP.recipe_ab_limits(AP.load_evidence(EVIDENCE))["2gpu-queueing"]["0:2400"]
            pa, pb = (AP.recipe_point(self.ix, AP.parse_point(str(p), False), ["0:2400"]) for p in (a, b))
            for m in AP.RECIPE_METRICS:
                x = r["metrics"][m]
                self.assertAlmostEqual(x["difference"], pb["windows"]["0:2400"][m] / pa["windows"]["0:2400"][m] - 1,
                                       places=9)
                self.assertEqual(x["limit"], limits[m]["limit"])
            self.assertAlmostEqual(r["metrics"]["output"]["difference"], 1.0, places=6)  # twice the output tokens
            self.assertEqual(r["metrics"]["output"]["verdict"], "B better")
            self.assertEqual(r["metrics"]["p90"]["verdict"], "not resolved")  # same ITLs
            other = self.probe_of(tmp, "v", VLLM256, 256, 2400)
            bad = self.run_tool("ab", "--evidence", str(EVIDENCE), str(a), str(other))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("one concurrency", bad.stderr)
            fast = self.probe_of(tmp, "fast", TS384, 384, 2400, warmup="fast")
            bad = self.run_tool("ab", "--evidence", str(EVIDENCE), str(a), str(fast))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("standard warmup only", bad.stderr)
            bad = self.run_tool("ab", str(a), str(b))
            self.assertEqual(bad.returncode, 2)
            self.assertIn("the following arguments are required: --evidence", bad.stderr)


class RecipeEvidenceTest(unittest.TestCase):
    """recipe_bands() and recipe_ab_limits() on a small evidence. No InferenceX."""

    @staticmethod
    def pt(name, config, regime, conc, ratios, hour=100.0):
        """A point whose window at 0:2400 is hour x ratio for every metric (ratios: total, output, p90, ttft, itl)."""
        return {"name": name, "config": config, "regime": regime, "conc": conc, "gpus": 2, "lease_s": 6000.0,
                "profile_s": 3630.0, "hour": {m: hour for m in AP.RECIPE_METRICS},
                "windows": {"0:2400": {m: hour * x for m, x in zip(AP.RECIPE_METRICS, ratios)}}}

    def test_bands_calibrate_leave_one_configuration_out_and_not_across_the_collapsing_line(self) -> None:
        ev = {"schema": "agentx_probe.evidence/1", "provenance": "t", "points": [
            self.pt("a", "x", "healthy", 64, [0.90] * 5), self.pt("b", "y", "healthy", 64, [0.95] * 5),
            self.pt("c", "y", "healthy", 64, [0.99] * 5, hour=110.0), self.pt("d", "z", "collapsing", 64, [0.80] * 5)]}
        bands = AP.recipe_bands(ev)
        self.assertEqual(list(bands), ["healthy", "collapsing", "all"])
        h = bands["healthy"]["0:2400"]
        self.assertAlmostEqual(h["none"]["total"]["mean_abs"], (0.10 + 0.05 + 0.01) / 3)
        # a is calibrated by b and c (median 0.97), b and c by a alone (their own configuration left out); d by none
        self.assertAlmostEqual(h["concurrency"]["total"]["worst"], 0.99 / 0.90 - 1)
        errs = sorted([0.90 / 0.97 - 1, 0.95 / 0.90 - 1, 0.99 / 0.90 - 1])
        self.assertAlmostEqual(h["concurrency"]["output"]["bias"], statistics.mean(errs))
        self.assertEqual(bands["collapsing"]["0:2400"]["concurrency"]["total"]["n"], 0)
        self.assertEqual(bands["collapsing"]["0:2400"]["none"]["total"]["n"], 1)
        self.assertEqual(h["regime"]["total"]["n"], 3)
        self.assertAlmostEqual(h["gpu_h"], (6000 - 3630 + 2400) * 2 / 3600)
        limits = AP.recipe_ab_limits(ev)
        self.assertEqual(limits["repetitions"], [["b", "c"]])
        lim = limits["healthy"]["0:2400"]["total"]
        self.assertEqual(lim["pairs"], 5)  # a-b, a-c, a-d, b-d, c-d: each with a healthy point
        self.assertAlmostEqual(lim["pair_worst"], 0.99 / 0.80 - 1)  # c against d, symmetric
        self.assertAlmostEqual(lim["repetition_window"], (110 * 0.99) / (100 * 0.95) - 1)
        self.assertEqual(lim["limit"], max(lim["pair_worst"], lim["repetition_window"]))
        self.assertEqual(limits["collapsing"]["0:2400"]["total"]["pairs"], 3)


class RequestsModeTest(unittest.TestCase):
    """requests: what the client sent (--extra-inputs, scenario injections) and got (ISL, OSL, reasoning, OSL fixed by
    the trace), and the same trace turns of two points. Synthetic records: no InferenceX needed."""

    @staticmethod
    def record(phase: str, conv: str, turn: int, isl: int, osl: int, reasoning: int, mismatch: float = 0.0) -> str:
        m = {"input_sequence_length": isl, "output_sequence_length": osl, "reasoning_token_count": reasoning,
             "osl_mismatch_diff_pct": mismatch}
        return json.dumps({"metadata": {"benchmark_phase": phase, "conversation_id": conv, "turn_index": turn,
                                        "was_cancelled": False},
                           "metrics": {k: {"value": v, "unit": "tokens"} for k, v in m.items()}})

    def point(self, tmp: Path, name: str, rows: list[str], extra: str | None) -> Path:
        d = tmp / name / "aiperf"
        d.mkdir(parents=True)
        (d / "profile_export.jsonl").write_text("\n".join(rows) + "\n")
        words = ["/x/agentx", "profile", "--concurrency", "4"]
        if extra is not None:
            words += ["--extra-inputs", extra]
        words += ["--tokenizer-trust-remote-code", "--public-dataset", "semianalysis_cc_traces_weka_062126"]
        import shlex
        (d / "benchmark_command.txt").write_text(shlex.join(words) + "\n")
        (d / "aiperf.log").write_text("2026-12-05 05:38:37.448 - aiperf.common.scenario.validator - INFO - Scenario "
                                      "'agentx': injecting extra_inputs.ignore_eos=true (was absent).\n")
        agg = tmp / name / "agentic-c4.json"
        agg.write_text("{}\n")
        return agg

    def test_requests_reports_inputs_lengths_and_same_turn_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            a = self.point(tmp, "a", [self.record("warmup", "c1", 0, 100, 1, 1),
                                      self.record("profiling", "c1", 1, 1000, 10, 6),
                                      self.record("profiling", "c1", 1, 1005, 10, 6),  # a repeat: first record kept
                                      self.record("profiling", "c2", 1, 2000, 30, 10)], None)
            extra = '{"chat_template_kwargs":{"thinking":true},"temperature":1}'
            b = self.point(tmp, "b", [self.record("profiling", "c1", 1, 1002, 10, 9),
                                      self.record("profiling", "c2", 1, 1990, 30, 20, mismatch=-5.0),
                                      self.record("profiling", "c3", 1, 50, 5, 1)], extra)
            out = tmp / "r.json"
            run = subprocess.run([sys.executable, str(TOOL), "--json", str(out), "requests", str(a), str(b)],
                                 capture_output=True, text=True, check=True)
            self.assertIn("| a | `none` | injecting extra_inputs.ignore_eos=true (was absent). |", run.stdout)
            self.assertIn(f"| b | `{extra}` |", run.stdout)
            doc = json.loads(out.read_text())
            pa, pb = doc["points"]
            self.assertEqual(pa["settings"]["extra_inputs"], [])
            self.assertEqual(pb["settings"]["extra_inputs"], [extra])
            prof = pa["phases"]["profiling"]
            self.assertEqual((prof["records"], prof["with_metrics"], prof["osl_fixed"], prof["osl_checked"]),
                             (3, 3, 3, 3))
            self.assertAlmostEqual(prof["isl_mean"], (1000 + 1005 + 2000) / 3)
            self.assertAlmostEqual(prof["reasoning_share"], 22 / 50)
            self.assertEqual(pa["phases"]["warmup"]["osl_mean"], 1.0)
            self.assertEqual(pb["phases"]["profiling"]["osl_fixed"], 2)  # the -5 % mismatch is not fixed
            pr = doc["pairs"]
            self.assertEqual((pr["keys_a"], pr["keys_b"], pr["common"]), (2, 3, 2))
            self.assertAlmostEqual(pr["isl_diff_mean"], (2 - 10) / 2)
            self.assertEqual((pr["isl_within"], pr["isl_diff_min"], pr["isl_diff_max"]), (1, -10, 2))
            self.assertEqual(pr["osl_equal"], 2)
            self.assertAlmostEqual(pr["reasoning_mean_b"], (9 + 20) / 2)
            with self.assertRaises(SystemExit):
                AP.main(["requests", str(a), str(b), str(a)])


    def test_requests_loop_accounts_the_closed_loop(self) -> None:
        """--loop: two sessions over the window [100, 120] s: c1's warm-up turn ends at 99 and its profiling turns run
        [100, 104] and [106, 112] (gaps 1 and 2 s), c2's [101, 120] with no earlier turn; an errored record is not counted.
        X = 3 / 20, mean W = (4 + 6 + 19) / 3, L = 29 / 20, idle = the gap inside the window (2 s) / 20."""
        def rec(phase, cid, start, end, ttft, error=False):
            d = {"metadata": {"benchmark_phase": phase, "x_correlation_id": cid, "conversation_id": cid, "turn_index": 0,
                              "request_start_ns": int(start * 1e9), "request_end_ns": int(end * 1e9)},
                 "metrics": {"time_to_first_token": {"value": ttft * 1e3, "unit": "ms"}}}
            if error:
                d["error"] = {"code": 500}
            return json.dumps(d)
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            a = self.point(tmp, "a", [rec("warmup", "c1", 90, 99, 9), rec("profiling", "c1", 100, 104, 1),
                                      rec("profiling", "c2", 101, 120, 3), rec("profiling", "c1", 106, 112, 2),
                                      rec("profiling", "c3", 105, 106, 1, error=True)], None)
            out = tmp / "r.json"
            run = subprocess.run([sys.executable, str(TOOL), "--json", str(out), "requests", "--loop", str(a)],
                                 capture_output=True, text=True, check=True)
            lp = json.loads(out.read_text())["points"][0]["loop"]
        self.assertIn("Closed loop (LOOP_RULE", run.stdout)
        self.assertEqual((lp["records"], lp["streams"], lp["window_s"]), (3, 2, 20.0))
        self.assertAlmostEqual(lp["rate_per_s"], 3 / 20)
        self.assertAlmostEqual(lp["w_s"]["mean"], 29 / 3)
        self.assertAlmostEqual(lp["in_flight"], 29 / 20)
        self.assertEqual(lp["gap_s"]["n"], 2)
        self.assertAlmostEqual(lp["gap_s"]["mean"], 1.5)
        self.assertAlmostEqual(lp["idle"], 2 / 20)
        self.assertAlmostEqual(lp["stream_occupancy"], 29 / 20 + 2 / 20)
        self.assertAlmostEqual(lp["decode_s"]["mean"], (3 + 16 + 4) / 3)
        self.assertAlmostEqual(lp["response_share_of_cycle"], (29 / 3) / (29 / 3 + 1.5))

    def test_requests_loop_counts_a_lanes_overlapping_streams_as_stream_occupancy(self) -> None:
        """--loop on the records of one lane whose session tree branches: the parent stream p's turns run [100, 110]
        and [112, 120], a child stream k's [104, 116] beside them. In flight L = (10 + 8 + 12) / 20 and idle = p's 2 s gap
        / 20 give a stream occupancy of 1.6 on one lane (dsv41-mi355-dep8-first-principles r2-client: 1397.0 and 1397.5
        at 1,024 lanes, printed as "lanes"); W is the client's response interval, not the server's time."""
        def rec(cid, start, end):
            return json.dumps({"metadata": {"benchmark_phase": "profiling", "x_correlation_id": cid,
                                            "conversation_id": "tree", "turn_index": 0,
                                            "request_start_ns": int(start * 1e9), "request_end_ns": int(end * 1e9)},
                               "metrics": {"time_to_first_token": {"value": 500.0, "unit": "ms"}}})
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            a = self.point(tmp, "a", [rec("p", 100, 110), rec("k", 104, 116), rec("p", 112, 120)], None)
            out = tmp / "r.json"
            run = subprocess.run([sys.executable, str(TOOL), "--json", str(out), "requests", "--loop", str(a)],
                                 capture_output=True, text=True, check=True)
            lp = json.loads(out.read_text())["points"][0]["loop"]
        self.assertEqual((lp["records"], lp["streams"]), (3, 2))
        self.assertAlmostEqual(lp["in_flight"], 30 / 20)
        self.assertAlmostEqual(lp["idle"], 2 / 20)
        self.assertAlmostEqual(lp["stream_occupancy"], 1.6)
        self.assertNotIn("lanes", lp)
        self.assertNotIn("server_share_of_cycle", lp)
        self.assertIn("not the lanes occupied", lp["rule"])
        self.assertIn("not the time the server held the request", lp["rule"])
        header = next(line for line in run.stdout.splitlines() if line.startswith("| point | records"))
        self.assertIn("| streams |", header)
        self.assertIn("| stream occupancy |", header)
        self.assertNotIn("lanes", header)
        self.assertIn("W = the client's response interval", run.stdout)
        self.assertNotIn("W = in server", run.stdout)

if __name__ == "__main__":
    unittest.main()
