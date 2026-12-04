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


if __name__ == "__main__":
    unittest.main()
