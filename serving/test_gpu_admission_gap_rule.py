"""SAMPLER_GAP_RULE (gpu_admission.gap_tolerance) as the user amended the void rule on 2026-12-26 (only other users'
processes void a window): a measurement window whose only violations are sampler gaps and no-compute visitors'
presence (NO_COMPUTE_VISITOR_RULE) is admissible when no other user's process but such a visitor appears in it (none
at its start, none in any sample) and, in the warm-up and profile windows (GAP_LIMIT_WINDOWS, or a window of unknown
name), no gap exceeds 30 s and all gaps together are under 1 % of the window, whatever our own server's processes or
memory did across a gap (recorded, not required); in any other measurement window (gsm8k-N) the gap limits are recorded
only; a load window's gaps alone never void a point (LOAD_WINDOW_RULE, the KV pool recorded beside it). Synthetic
windows: one own rank (KFD PID 1001, own PID 501) on GPU 0."""
# Toolkit port (jerryyin/scripts serving/) of lightseekorg/amd-tracking apps/shared/tests/test_gpu_admission_gap_rule.py at
# 312e8f3099daeebd3105280acee3369d1f104b16: the tests of serving/gpu_admission.py, its fixtures in
# serving/fixtures/gpu-admission/.


from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SHARED_DIR = Path(__file__).resolve().parent  # serving/: gpu_admission.py
GIB = 1 << 30
V = 150 * GIB


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


g = load_module("gpu_admission_gap_rule", SHARED_DIR / "gpu_admission.py")
META = {"gpu_ids": [0], "own_pgids": [500], "interval_s": 0.5, "max_gap_s": 1.0, "load": False}


def window(count: int = 2000, gaps: dict[int, float] | None = None, interval: float = 0.5) -> list[dict]:
    """count samples ``interval`` s apart; gaps {index: seconds} puts that gap before sample index."""
    samples, t = [], 1_764_316_800.0
    for index in range(count):
        if index:
            t += (gaps or {}).get(index, interval)
        samples.append(
            {
                "t": t,
                "utc": g._utc(t),
                "kfd": {"1001": {"0": {"vram": V, "queues": 6, "cu_occupancy": 0, "sdma_us": 0}}},
                "busy": {"0": 100},
                "own": {"501": {"comm": "tokenspeed::sch", "drm_vram": V, "kfd_open": True, "pgid": 500}},
                "cost_ms": 15.0,
            }
        )
    return samples


class GapRuleTest(unittest.TestCase):
    def verdict(self, samples, meta=META):
        return g.window_verdict(meta, samples)

    def assert_void_by(self, verdict, failed: list[str]) -> None:
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["gap_rule"]["failed"], failed)
        self.assertFalse(verdict["gap_rule"]["tolerated"])

    def test_admissible_gap_is_listed_with_both_sides(self) -> None:
        verdict = self.verdict(window(gaps={200: 4.189}))
        self.assertEqual(g._violation_kinds(verdict), {"sampler-gap": 1})
        self.assertTrue(verdict["admissible"])
        rule = verdict["gap_rule"]
        self.assertTrue(rule["tolerated"])
        self.assertEqual(rule["failed"], [])
        self.assertTrue(all(c["ok"] for c in rule["conditions"].values()))
        (gap,) = rule["gaps"]
        self.assertEqual(gap["gap_s"], 4.189)
        self.assertEqual(gap["before"]["processes"], {"0": [1001]})
        self.assertEqual(gap["before"]["own_vram"], {"0": V})
        self.assertEqual(gap["after"], {**gap["before"], "utc": gap["end_utc"]})
        self.assertLess(rule["conditions"]["gap_fraction"]["fraction"], 0.01)

    def test_window_without_gap_has_no_gap_rule(self) -> None:
        verdict = self.verdict(window())
        self.assertTrue(verdict["admissible"])
        self.assertNotIn("gap_rule", verdict)

    def test_foreign_process_at_start_voids(self) -> None:
        samples = window(gaps={200: 2.0})
        for sample in samples:  # a resident (<= 1 GiB, unchanged): ADMISSIBILITY_RULE alone allows it
            sample["kfd"]["2002"] = {"0": {"vram": GIB // 2, "queues": 0, "cu_occupancy": 0, "sdma_us": 0}}
        verdict = self.verdict(samples)
        self.assertEqual(g._violation_kinds(verdict), {"sampler-gap": 1})
        self.assert_void_by(verdict, ["no_foreign_at_start", "no_foreign_in_samples"])
        self.assertEqual(verdict["gap_rule"]["conditions"]["no_foreign_at_start"]["pids"], ["2002"])

    def test_foreign_process_in_a_sample_voids(self) -> None:
        # another user's process with GPU time of its own (cu_occupancy) in a window with a gap
        samples = window(gaps={200: 2.0})
        samples[300]["kfd"]["2002"] = {"0": {"vram": 4 * GIB, "queues": 1, "cu_occupancy": 7, "sdma_us": 0}}
        verdict = self.verdict(samples)
        self.assert_void_by(verdict, ["only_sampler_gaps", "no_foreign_in_samples"])
        self.assertEqual(verdict["gap_rule"]["conditions"]["no_foreign_in_samples"]["pids"], ["2002"])
        self.assertEqual(verdict["gap_rule"]["allowed_visitors"], [])

    def visited(self, first: int = 300, last: int = 305, gaps: dict[int, float] | None = None,
                server_after: int | None = None) -> list[dict]:
        """A window with a gap (default 2 s before sample 200) and another user's process holding 4 GiB on GPU 0 in
        samples first..last without compute; ``server_after``: our rank's VRAM from sample last + 1 on."""
        samples = window(gaps={200: 2.0} if gaps is None else gaps)
        for sample in samples[first:last + 1]:
            sample["kfd"]["2002"] = {"0": {"vram": 4 * GIB, "queues": 1, "cu_occupancy": 0, "sdma_us": 0}}
        for sample in samples[last + 1:] if server_after is not None else []:
            sample["kfd"]["1001"]["0"]["vram"] = server_after
            sample["own"]["501"]["drm_vram"] = server_after
        return samples

    def test_a_no_compute_visitor_beside_a_gap_is_admissible_and_listed(self) -> None:
        """NO_COMPUTE_VISITOR_RULE with the gap rule: another user's process that holds memory, does no compute,
        lasts at most 30 s and leaves our server's memory unchanged is allowed in a window with sampler gaps (and in
        one without), and listed; across the gap too."""
        for samples in (self.visited(), self.visited(gaps={}), self.visited(195, 205)):
            verdict = self.verdict(samples)
            self.assertTrue(verdict["admissible"], verdict.get("gap_rule", {}).get("failed"))
            rule = verdict["gap_rule"]
            self.assertEqual(rule["allowed_visitors"], ["2002"])
            (visitor,) = rule["visitors"]
            self.assertEqual((visitor["pid"], visitor["gpu"], visitor["passes"]), (2002, 0, True))
            self.assertEqual(rule["conditions"]["no_foreign_in_samples"]["allowed_visitors"], ["2002"])
            self.assertEqual(rule["conditions"]["no_foreign_in_samples"]["pids"], [])
        # the point lists it and does not call it foreign
        load = self.verdict(window(count=20), {**META, "load": True})
        point = g.point_verdict(load, {"agentic-c1": self.verdict(self.visited())}, None)
        self.assertTrue(point["admissible"], point["basis"])
        self.assertEqual(point["measurement_windows"]["agentic-c1"]["allowed_visitors"], ["2002"])
        self.assertEqual(point["measurement_windows"]["agentic-c1"]["foreign_pids"], [])
        self.assertEqual(point["conditions"]["no_foreign_process"]["allowed_visitors"], {"agentic-c1": ["2002"]})

    def test_a_visitor_over_30_s_or_moving_our_memory_or_without_samples_voids(self) -> None:
        long = self.visited(300, 362)  # 31 s seen, 32 s bound
        verdict = self.verdict(long)
        self.assert_void_by(verdict, ["only_sampler_gaps", "no_foreign_in_samples"])
        self.assertFalse(verdict["gap_rule"]["visitors"][0]["checks"]["within_max_s"])
        moved = self.verdict(self.visited(server_after=V - GIB))  # our memory on its GPU fell while it was there
        self.assert_void_by(moved, ["only_sampler_gaps", "no_foreign_in_samples"])
        self.assertFalse(moved["gap_rule"]["visitors"][0]["checks"]["server_memory_unchanged"])
        to_end = self.visited(1990, 1999)  # present in the last sample: no sample after it bounds the visit
        self.assertFalse(self.verdict(to_end)["admissible"])
        stored = self.verdict(self.visited())
        bare = g.judge_gaps(dict(stored), None)  # no samples: no visitor can be checked
        self.assertFalse(bare["admissible"])
        self.assertEqual(bare["gap_rule"]["failed"], ["only_sampler_gaps", "no_foreign_in_samples"])

    def assert_recorded(self, verdict, changed: list[str]) -> None:
        """Admissible; our own processes and memory across the gap recorded (required false), not deciding."""
        self.assertTrue(verdict["admissible"], verdict["gap_rule"]["failed"])
        rule = verdict["gap_rule"]
        self.assertEqual(rule["failed"], [])
        start = rule["gaps"][0]["start_utc"]
        for name in ("process_set_across_gaps", "own_memory_across_gaps"):
            condition = rule["conditions"][name]
            self.assertEqual((condition["ok"], condition["required"]), (True, False))
            self.assertEqual(condition["changed_at"], [start] if name in changed else [])

    def test_own_process_set_change_across_a_gap_is_recorded(self) -> None:
        samples = window(gaps={200: 2.0})
        for sample in samples[200:]:  # a second own rank appears in the sample after the gap
            sample["kfd"]["1002"] = {"0": {"vram": 2 * GIB, "queues": 1, "cu_occupancy": 0, "sdma_us": 0}}
            sample["own"]["502"] = {"comm": "python3", "drm_vram": 2 * GIB, "kfd_open": True, "pgid": 500}
        verdict = self.verdict(samples)
        self.assertEqual(g._violation_kinds(verdict), {"sampler-gap": 1})
        self.assert_recorded(verdict, ["process_set_across_gaps", "own_memory_across_gaps"])
        (gap,) = verdict["gap_rule"]["gaps"]
        self.assertEqual((gap["before"]["processes"], gap["after"]["processes"]), ({"0": [1001]}, {"0": [1001, 1002]}))

    def test_own_memory_change_across_a_gap_is_recorded(self) -> None:
        """r1-vllm-hour-vllm-c1024-h1's warm-up gap: our server's VRAM moved across a 1.18 s gap, no other user's
        process in the window; void under the old condition (3), admissible since the amendment."""
        for delta in (2 << 20, -(2 << 20), 3 * GIB):
            samples = window(gaps={200: 1.18})
            for sample in samples[200:]:
                sample["kfd"]["1001"]["0"]["vram"] = V + delta
                sample["own"]["501"]["drm_vram"] = V + delta
            verdict = self.verdict(samples)
            self.assertEqual(g._violation_kinds(verdict), {"sampler-gap": 1})
            self.assert_recorded(verdict, ["own_memory_across_gaps"])
            (gap,) = verdict["gap_rule"]["gaps"]
            self.assertEqual((gap["before"]["own_vram"], gap["after"]["own_vram"]), ({"0": V}, {"0": V + delta}))

    def grown(self, delta: int, gpus: tuple[int, ...] = (0,)) -> list[dict]:
        """A window whose own VRAM changes by ``delta`` bytes after its gap (our rank 1001 on each of ``gpus``)."""
        samples = window(gaps={200: 2.14})
        for sample in samples:
            sample["kfd"]["1001"] = {str(gpu): dict(sample["kfd"]["1001"]["0"]) for gpu in gpus}
        for sample in samples[200:]:
            for gpu in gpus:
                sample["kfd"]["1001"][str(gpu)]["vram"] = V + delta
        return samples

    def test_own_memory_growth_option_only_lists_the_growth(self) -> None:
        """sampler_gap_rule's own_vram_growth_mib, kept for the records that used it: since the amendment it decides
        nothing (every growth, decrease or own process-set change across a gap is admissible); at 2 MiB the growths of
        up to 2 MiB per GPU are listed as tolerated_growth, larger ones and decreases are not."""
        meta = {**META, "gpu_ids": [0, 1, 2]}
        verdict = g.window_verdict(meta, self.grown(2 << 20, (0, 1, 2)))
        self.assertTrue(verdict["admissible"])
        self.assertEqual(verdict["gap_rule"]["rule"], g.SAMPLER_GAP_RULE)
        self.assertNotIn("own_vram_growth_mib", verdict["gap_rule"])
        self.assertEqual(g.sampler_gap_rule(0.0), g.SAMPLER_GAP_RULE)
        judged = g.judge_gaps(verdict, self.grown(2 << 20, (0, 1, 2)), 2.0)
        self.assertTrue(judged["admissible"])
        rule = judged["gap_rule"]
        self.assertEqual((rule["failed"], rule["own_vram_growth_mib"]), ([], 2.0))
        self.assertTrue(rule["rule"].startswith(g.SAMPLER_GAP_RULE) and "own_vram_growth_mib=2" in rule["rule"])
        memory = rule["conditions"]["own_memory_across_gaps"]
        self.assertEqual(memory["growth_limit_mib"], 2.0)
        self.assertEqual(memory["tolerated_growth"], [{"start_utc": rule["gaps"][0]["start_utc"],
                                                       "growth_bytes": {"0": 2 << 20, "1": 2 << 20, "2": 2 << 20}}])
        for delta, limit in (((2 << 20) + 1, 2.0), (-(1 << 20), 2.0), (2 << 20, 1.0)):
            samples = self.grown(delta, (0, 1, 2))
            judged = g.judge_gaps(g.window_verdict(meta, samples), samples, limit)
            self.assertTrue(judged["admissible"])
            self.assertEqual(judged["gap_rule"]["conditions"]["own_memory_across_gaps"]["tolerated_growth"], [])

    def test_gap_over_30_s_voids(self) -> None:
        samples = window(count=4200, gaps={2000: 30.5}, interval=0.9)  # 3809 s: 30.5 s is 0.8 %
        verdict = self.verdict(samples)
        self.assert_void_by(verdict, ["max_gap"])
        self.assertLess(verdict["gap_rule"]["conditions"]["gap_fraction"]["fraction"], 0.01)
        self.assertTrue(self.verdict(window(count=4200, gaps={2000: 30.0}, interval=0.9))["admissible"])

    def test_gaps_summing_to_one_percent_void(self) -> None:
        verdict = self.verdict(window(count=400, gaps={100: 1.5, 200: 1.5, 300: 1.5}))  # 4.5 s of 204 s
        self.assert_void_by(verdict, ["gap_fraction"])
        self.assertEqual(len(verdict["gap_rule"]["gaps"]), 3)
        self.assertEqual(verdict["gap_rule"]["conditions"]["gap_fraction"]["gaps_total_s"], 4.5)

    def test_gap_limits_hold_only_in_warm_up_and_profile_windows(self) -> None:
        """r2-h5-gR's gsm8k-2: one 3.221 s sampler gap in a 148 s window (2.2 %), no other user's process. The gap
        limits (30 s, 1 %) hold in the warm-up and profile windows (the AgentX client's agentic-c<N> window) and in a
        window whose name is not known; a GSM8K window with only sampler gaps is admissible, its gap listed."""
        samples = window(count=292, gaps={150: 3.221})  # 290 x 0.5 s + 3.221 s = 148.221 s
        gsm8k = g.window_verdict(META, samples, window_name="gsm8k-2")
        self.assertEqual(gsm8k["window_name"], "gsm8k-2")
        self.assertEqual(g._violation_kinds(gsm8k), {"sampler-gap": 1})
        self.assertTrue(gsm8k["admissible"], gsm8k["gap_rule"]["failed"])
        rule = gsm8k["gap_rule"]
        self.assertEqual((rule["tolerated"], rule["failed"]), (True, []))
        self.assertEqual(rule["gap_limits"], {"window": "gsm8k-2", "apply": False, "windows": g.GAP_LIMIT_WINDOWS})
        self.assertEqual([x["gap_s"] for x in rule["gaps"]], [3.221])
        fraction = rule["conditions"]["gap_fraction"]
        self.assertEqual((fraction["ok"], fraction["required"], fraction["gaps_total_s"]), (True, False, 3.221))
        self.assertGreaterEqual(fraction["fraction"], 0.01)  # recorded: 3.221 s of 148.221 s
        self.assertIn("recorded only: gsm8k-2 is not a warm-up or profile window", fraction["reason"])
        self.assertEqual((rule["conditions"]["max_gap"]["ok"], rule["conditions"]["max_gap"]["required"]),
                         (True, False))
        for name in ("agentic-c1024", None):  # the warm-up and profile window, and a window of unknown name
            verdict = g.window_verdict(META, samples, window_name=name)
            self.assert_void_by(verdict, ["gap_fraction"])
            self.assertTrue(verdict["gap_rule"]["conditions"]["gap_fraction"]["required"])
            self.assertEqual(verdict["gap_rule"]["gap_limits"]["apply"], True)
        long = window(count=4200, gaps={2000: 30.5}, interval=0.9)  # a gap over 30 s: void only in a profile window
        self.assertTrue(g.window_verdict(META, long, window_name="gsm8k-1")["admissible"])
        self.assert_void_by(g.window_verdict(META, long, window_name="agentic-c1024"), ["max_gap"])
        foreign = window(count=292, gaps={150: 3.221})  # another user's process still voids a GSM8K window
        foreign[200]["kfd"]["2002"] = {"0": {"vram": 4 * GIB, "queues": 1, "cu_occupancy": 7, "sdma_us": 0}}
        self.assert_void_by(g.window_verdict(META, foreign, window_name="gsm8k-2"),
                            ["only_sampler_gaps", "no_foreign_in_samples"])
        # the point lists the GSM8K window's gap and counts
        load = self.verdict(window(count=20), {**META, "load": True})
        point = g.point_verdict(load, {"gsm8k-2": gsm8k}, None)
        self.assertTrue(point["admissible"], point["basis"])
        self.assertEqual([x["gap_s"] for x in point["measurement_windows"]["gsm8k-2"]["tolerated_gaps"]], [3.221])

    def test_gap_limit_windows_by_name(self) -> None:
        for name in ("agentic-c1024", "agentic-c64", "agentic-c1024-fast-warmup", "agentic-c1024-warmup-1", None):
            self.assertTrue(g.gap_limits_apply(name), name)
        for name in ("gsm8k-1", "gsm8k-2", "smoke-agentic-c1024", "snapshot-first", "load-window", "agentic-c1024x"):
            self.assertFalse(g.gap_limits_apply(name), name)
        self.assertEqual(g.window_name_of(Path("/p/measure/gsm8k-2/admission")), "gsm8k-2")
        self.assertEqual(g.window_name_of(Path("/p/measure/agentic-c1024/admission-measured")), "agentic-c1024")
        self.assertEqual(g.window_name_of(Path("/p/snapshot-first")), "snapshot-first")

    def test_load_window_keeps_its_rule(self) -> None:
        samples = window(gaps={200: 2.0})
        for sample in samples[200:]:  # a loading server's memory grows across its gaps
            sample["kfd"]["1001"]["0"]["vram"] = V + GIB
            sample["own"]["501"]["drm_vram"] = V + GIB
        verdict = self.verdict(samples, {**META, "load": True})
        self.assertFalse(verdict["admissible"])
        self.assertNotIn("gap_rule", verdict)
        judgement = g.load_window_judgement(verdict, samples)
        self.assertEqual(judgement["status"], "tolerable")
        self.assertEqual(judgement["gap_rule"]["failed"], [])
        self.assertNotIn("visitors", judgement["gap_rule"])  # a load window keeps its own foreign-process rule
        self.assertEqual(len(judgement["gap_rule"]["conditions"]["own_memory_across_gaps"]["changed_at"]), 1)
        self.assertEqual(judgement["tolerated_gaps"][0]["gap_s"], 2.0)

    def test_point_lists_measurement_gaps(self) -> None:
        load = self.verdict(window(count=20), {**META, "load": True})
        measured = self.verdict(window(gaps={200: 4.189}))
        point = g.point_verdict(load, {"agentic-c1": measured}, None)
        self.assertTrue(point["admissible"])
        self.assertEqual([x["gap_s"] for x in point["measurement_windows"]["agentic-c1"]["tolerated_gaps"]], [4.189])

    def test_span_verdict_judges_kept_gaps(self) -> None:
        samples = window(count=400, gaps={100: 1.5, 200: 1.5, 300: 1.5})
        whole = self.verdict(samples)
        self.assertFalse(whole["admissible"])
        spanned = g.span_verdict(whole, samples, samples[150]["utc"], samples[399]["utc"])
        self.assertEqual(len(spanned["measured_span"]["excluded_gaps"]), 1)
        self.assertFalse(spanned["admissible"])  # 3.0 s of 204 s
        spanned = g.span_verdict(whole, samples, samples[150]["utc"], samples[250]["utc"])
        self.assertTrue(spanned["admissible"])
        self.assertEqual([x["gap_s"] for x in spanned["gap_rule"]["gaps"]], [1.5])


class RejudgeTest(unittest.TestCase):
    """rejudge reads a kept point (keep_point.sh layout, samples.jsonl left out) and writes nothing."""

    def make_point(self, root: Path, samples: list[dict], keep_samples: bool, measure: str = "agentic-c1") -> Path:
        point = root / "point"
        admission = point / "measure" / measure / "admission"
        admission.mkdir(parents=True)
        (point / "load-window").mkdir()
        load = g.window_verdict({**META, "load": True}, window(count=20))
        (point / "load-window" / "verdict.json").write_text(json.dumps(load))
        (admission / "window.json").write_text(json.dumps(META))
        text = "".join(json.dumps(s) + "\n" for s in samples)
        raw = root / "samples.jsonl"
        raw.write_text(text)
        stored = g.window_verdict({**META, "max_gap_s": 1.0}, samples)
        stored["admissible"] = not stored["violations"]  # a stored verdict that SAMPLER_GAP_RULE did not judge
        stored.pop("gap_rule", None)
        stored["samples_file"] = {"path": str(raw), "sha256": hashlib.sha256(text.encode()).hexdigest()}
        (admission / "verdict.json").write_text(json.dumps(stored))
        if keep_samples:
            (admission / "samples.jsonl").write_text(text)
        return point

    def tree(self, point: Path) -> dict:
        return {str(p): p.read_bytes() for p in sorted(point.rglob("*")) if p.is_file()}

    def test_rejudge_without_samples_judges_gaps_from_the_verdict(self) -> None:
        """Without samples the across-gap records are unchecked (not required); the gaps, their limits and the
        verdict's foreign PIDs still judge the window."""
        with tempfile.TemporaryDirectory() as tmp:
            point = self.make_point(Path(tmp), window(gaps={200: 4.189}), keep_samples=False)
            before = self.tree(point)
            result = g.rejudge_point(point)
            self.assertEqual(self.tree(point), before)
            rule = result["windows"]["agentic-c1"]["gap_rule"]
            self.assertEqual(rule["failed"], [])
            self.assertTrue(rule["conditions"]["own_memory_across_gaps"]["unchecked"])
            self.assertFalse(rule["conditions"]["own_memory_across_gaps"]["required"])
            self.assertEqual(rule["gaps"][0]["gap_s"], 4.189)
            self.assertEqual(rule["gaps"][0]["start_utc"], g._utc(window(gaps={200: 4.189})[199]["t"]))
            self.assertTrue(result["points"]["agentic-c1"]["admissible"])
            # the samples kept elsewhere, checked against the stored verdict's sha256
            result = g.rejudge_point(point, samples={"agentic-c1": Path(tmp) / "samples.jsonl"})
            self.assertTrue(result["windows"]["agentic-c1"]["admissible"])
            self.assertTrue(result["points"]["agentic-c1"]["admissible"])
            other = Path(tmp) / "other.jsonl"
            other.write_text("".join(json.dumps(s) + "\n" for s in window()))
            with self.assertRaises(ValueError):
                g.rejudge_point(point, samples={"agentic-c1": other})

    def test_rejudge_cli_with_samples_in_the_point(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            point = self.make_point(Path(tmp), window(gaps={200: 4.189}), keep_samples=True)
            before = self.tree(point)
            run = subprocess.run(
                [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--point", str(point)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(self.tree(point), before)
            result = json.loads(run.stdout)
            window_verdict = result["windows"]["agentic-c1"]
            self.assertTrue(window_verdict["admissible"])
            self.assertFalse(window_verdict["rejudged"]["stored_admissible"])
            self.assertEqual(window_verdict["rejudged"]["from"], "samples")
            self.assertTrue(result["points"]["agentic-c1"]["admissible"])

    def test_rejudge_cli_own_vram_growth_option(self) -> None:
        """rejudge --own-vram-growth-mib 2: a window with a 2 MiB growth of our VRAM across its gap, admissible with or
        without the option since the amendment (exit 0); the option is recorded in gap_rule and rejudged."""
        with tempfile.TemporaryDirectory() as tmp:
            samples = window(gaps={200: 2.14})
            for sample in samples[200:]:
                sample["kfd"]["1001"]["0"]["vram"] = V + (2 << 20)
            point = self.make_point(Path(tmp), samples, keep_samples=True)

            def rejudge(*extra):
                return subprocess.run([sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge",
                                       "--point", str(point), *extra], capture_output=True, text=True, check=False)
            run = rejudge()
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["windows"]["agentic-c1"]["gap_rule"]["failed"], [])
            run = rejudge("--own-vram-growth-mib", "2")
            self.assertEqual(run.returncode, 0, run.stderr)
            verdict = json.loads(run.stdout)["windows"]["agentic-c1"]
            self.assertTrue(verdict["admissible"])
            self.assertEqual(verdict["rejudged"]["own_vram_growth_mib"], 2.0)
            self.assertEqual(verdict["gap_rule"]["own_vram_growth_mib"], 2.0)
            self.assertEqual(rejudge("--own-vram-growth-mib", "-1").returncode, 2)

    def test_rejudge_reads_gzipped_samples_checked_against_the_verdict(self) -> None:
        import gzip

        with tempfile.TemporaryDirectory() as tmp:
            point = self.make_point(Path(tmp), window(gaps={200: 4.189}), keep_samples=False)
            admission = point / "measure" / "agentic-c1" / "admission"
            (admission / "samples.jsonl.gz").write_bytes(gzip.compress((Path(tmp) / "samples.jsonl").read_bytes()))
            result = g.rejudge_point(point)
            self.assertTrue(result["windows"]["agentic-c1"]["rejudged"]["samples_sha256_checked"])
            self.assertTrue(result["points"]["agentic-c1"]["admissible"])
            other = "".join(json.dumps(s) + "\n" for s in window())
            (admission / "samples.jsonl.gz").write_bytes(gzip.compress(other.encode()))
            with self.assertRaises(ValueError):
                g.rejudge_point(point)

    def kv_point(self, root: Path, layout: str = "agentic-dp2tp2-fp8-c384-slots256", commit: str = "b" * 40,
                 parents: int = 25580, ranks: int = 2, engine: str | None = None,
                 samples: list[dict] | None = None) -> Path:
        """make_point with a load window whose only violation is one sampler gap (its samples kept), a stored KV
        check without an expected value, the server's Cache profile (``parents`` on each of ``ranks`` DP ranks,
        TokenSpeed ``commit``) and an emitted job naming its configuration ``layout`` (and its recipe's ``engine``
        when given); ``samples``: the measurement window's (default window(), admissible)."""
        point = self.make_point(root, window() if samples is None else samples, keep_samples=True)
        load = window(count=400, gaps={100: 1.706})
        (point / "load-window" / "verdict.json").write_text(json.dumps(g.window_verdict({**META, "load": True}, load)))
        (point / "load-window" / "window.json").write_text(json.dumps({**META, "load": True}))
        (point / "load-window" / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in load))
        (point / "kv-capacity-check.json").write_text(json.dumps({
            "status": "no-expected-value", "reason": "layout None not in the kv-capacity table", "layout": None,
            "start_method": "unguarded", "tokenspeed_commit": commit, "kv_table": "amd-tracking table"}))
        profile = {"parent_bytes": 3225600, "P": 256, "parents": parents, "token_capacity": parents * 3306}
        (point / "server-capacity.json").write_text(json.dumps({"cache_profiles": [profile] * ranks}))
        (point / "run.emit.json").write_text(json.dumps({"config": f"/x/{layout}.json",
                                                         **({"engine": engine} if engine else {})}))
        return point

    def kv_table(self, root: Path, gib: float) -> Path:
        entry = {"kv_pool_gib_per_rank": gib, "tokenspeed_from": "b" * 40, "tokenspeed_through": "b" * 40}
        table = {"tolerance_gib": 0.5, "layouts": {"agentic-dp2tp2-fp8-c384-slots256": {
            "expected": {"unguarded": [entry], "guarded": []}}}}
        path = root / f"kv-{gib}.json"
        path.write_text(json.dumps(table))
        return path

    def test_rejudge_kv_table_rechecks_the_pool_of_a_tolerable_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp))
            before = self.tree(point)
            stored = g.rejudge_point(point)["points"]["agentic-c1"]
            self.assertTrue(stored["admissible"])  # a load window's gaps alone never void: the KV pool is recorded
            self.assertEqual(stored["conditions"]["kv_capacity"]["status"], "no-expected-value")
            self.assertFalse(stored["conditions"]["kv_capacity"]["required"])
            self.assertEqual(stored["load_window"]["status"], "tolerable")
            match = g.rejudge_point(point, kv_table=self.kv_table(Path(tmp), 76.844))["points"]["agentic-c1"]
            self.assertTrue(match["admissible"])
            check = match["conditions"]["kv_capacity"]["check"]
            self.assertEqual((check["status"], check["layout"], check["kv_pool_gib_min_rank"]),
                             ("match", "agentic-dp2tp2-fp8-c384-slots256", 76.844))
            self.assertEqual(check["rechecked"]["stored_status"], "no-expected-value")
            off = g.rejudge_point(point, kv_table=self.kv_table(Path(tmp), 80.0))["points"]["agentic-c1"]
            self.assertTrue(off["admissible"])
            self.assertEqual(off["conditions"]["kv_capacity"]["status"], "mismatch")
            self.assertFalse(off["conditions"]["kv_capacity"]["ok"])
            self.assertEqual(self.tree(point), before)

    def test_rejudge_cli_kv_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp))
            cmd = [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--point", str(point)]
            self.assertEqual(subprocess.run(cmd, capture_output=True, text=True, check=False).returncode, 0)
            run = subprocess.run(cmd + ["--rule-only", "--kv-table", str(self.kv_table(Path(tmp), 76.844))],
                                 capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertTrue(json.loads(run.stdout)["points"]["agentic-c1"]["admissible"])
            bad = subprocess.run(cmd + ["--tokenspeed-source", tmp], capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)

    def test_a_reference_point_without_an_expected_pool_reads_its_windows(self) -> None:
        """KV_REFERENCE_RULE (dsv41-mi355-dep8-catch-up-vllm r2-tk-fix): a vLLM point (its emit record's engine) whose
        stored KV check has no expected value (r2-trace's traced vLLM start: 'layout None not in the kv-capacity
        table') holds its KV condition as not-applicable, so its tolerable load window's point reads its measurement
        windows' verdicts; a TokenSpeed point, or one whose emit record names no engine, keeps no-expected-value,
        which is recorded, not required (a load window's gaps alone never void a point)."""
        layout = "agentic-vllm-dep8-ee51a202-c1024-traced"
        with tempfile.TemporaryDirectory() as tmp:
            vllm = self.kv_point(Path(tmp) / "vllm", layout, engine="vllm")
            before = self.tree(vllm)
            pv = g.rejudge_point(vllm)["points"]["agentic-c1"]
            self.assertEqual(pv["load_window"]["status"], "tolerable")
            self.assertTrue(pv["admissible"], pv["basis"])
            kv = pv["conditions"]["kv_capacity"]
            self.assertEqual((kv["ok"], kv["status"]), (True, "not-applicable"))
            self.assertEqual(kv["reason"], "vllm server without an expected KV pool in the table (layout None not in "
                                           "the kv-capacity table): no TokenSpeed layout to check")
            self.assertEqual(kv["check"]["engine"], "vllm")
            self.assertIn("reference engine", kv["check"]["reference_rule"])
            self.assertEqual(self.tree(vllm), before)
            # its measurement window void (a 40 s sampler gap): the point reads that verdict
            void = self.kv_point(Path(tmp) / "void", layout, engine="vllm", samples=window(gaps={200: 40.0}))
            pv = g.rejudge_point(void)["points"]["agentic-c1"]
            self.assertFalse(pv["admissible"])
            self.assertEqual(pv["basis"], "load window tolerable (sampler gaps only): conditions fail: "
                                          "measurement_windows")
            self.assertTrue(pv["conditions"]["kv_capacity"]["ok"])
            for engine in ("tokenspeed", None):  # unchanged
                with self.subTest(engine=engine):
                    ts = self.kv_point(Path(tmp) / f"ts-{engine}", engine=engine)
                    pv = g.rejudge_point(ts)["points"]["agentic-c1"]
                    self.assertTrue(pv["admissible"])
                    kv = pv["conditions"]["kv_capacity"]
                    self.assertEqual((kv["ok"], kv["status"], kv["reason"]),
                                     (False, "no-expected-value", "layout None not in the kv-capacity table"))
            cmd = [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--rule-only"]
            run = subprocess.run(cmd + ["--point", str(vllm)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["points"]["agentic-c1"]["conditions"],
                             {"kv_capacity": {"status": "not-applicable", "layout": None}})
            run = subprocess.run(cmd + ["--point", str(Path(tmp) / "ts-tokenspeed" / "point")], capture_output=True,
                                 text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["points"]["agentic-c1"]["conditions"]["kv_capacity"]["status"],
                             "no-expected-value")

    def test_a_reference_layout_with_its_pool_in_the_table_is_checked(self) -> None:
        """KV_REFERENCE_RULE's exception: a reference engine's layout with an expected pool in the table (the
        reference's own entry, any TokenSpeed commit) is matched as any layout, a mismatch failing the KV condition
        (recorded, not required: the point stands on its windows); one whose table entry has no measured value for its
        start method is not-applicable."""
        layout = "agentic-vllm-dep8-ee51a202-c1024"
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp), layout, engine="vllm")
            for gib, status, ok in ((76.844, "match", True), (80.0, "mismatch", False)):
                entry = {"engine": "vllm", "image": "vllm/vllm-openai-rocm@sha256:" + "f" * 64,
                         "kv_pool_gib_per_rank": gib}
                table = Path(tmp) / f"ref-{gib}.json"
                table.write_text(json.dumps({"tolerance_gib": 0.5, "layouts": {layout: {
                    "expected": {"unguarded": [entry], "guarded": []}}}}))
                with self.subTest(gib=gib):
                    pv = g.rejudge_point(point, kv_table=table)["points"]["agentic-c1"]
                    self.assertEqual(pv["conditions"]["kv_capacity"]["status"], status)
                    self.assertEqual(pv["conditions"]["kv_capacity"]["ok"], ok)
                    self.assertTrue(pv["admissible"])
            guarded = Path(tmp) / "guarded.json"
            guarded.write_text(json.dumps({"tolerance_gib": 0.5, "layouts": {layout: {
                "expected": {"unguarded": [], "guarded": [{"engine": "vllm", "kv_pool_gib_per_rank": 76.844}]}}}}))
            pv = g.rejudge_point(point, kv_table=guarded)["points"]["agentic-c1"]
            self.assertEqual(pv["conditions"]["kv_capacity"]["status"], "not-applicable")
            self.assertIn(f"no measured value for {layout} started unguarded", pv["conditions"]["kv_capacity"]["reason"])
            self.assertTrue(pv["admissible"])

    def test_the_kv_check_and_the_point_command_take_the_engine(self) -> None:
        none = g.kv_expected(None, None, "unguarded", "b" * 40)
        self.assertEqual(g.kv_capacity_check({}, none)["status"], "no-expected-value")
        self.assertEqual(g.kv_capacity_check({}, none, "tokenspeed")["status"], "no-expected-value")
        self.assertEqual(g.kv_capacity_check({}, none, "atom")["status"], "not-applicable")
        self.assertEqual(g.kv_capacity_check({}, none, "atom")["reason"],
                         "atom server without an expected KV pool in the table (no kv-capacity table): no TokenSpeed "
                         "layout to check")
        match = {"status": "match", "layout": "x"}
        self.assertIs(g.kv_not_applicable(match, "vllm"), match)
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp), engine="vllm")
            cmd = [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "point", "--load-window",
                   str(point / "load-window"), "--measure",
                   f"agentic-c1={point / 'measure' / 'agentic-c1' / 'admission'}",
                   "--capacity", str(point / "server-capacity.json"), "--start-method", "unguarded"]
            for extra, code, status in (([], 0, "no-expected-value"), (["--engine", "vllm"], 0, "not-applicable"),
                                        (["--engine", "tokenspeed"], 0, "no-expected-value")):
                with self.subTest(extra=extra):
                    run = subprocess.run(cmd + extra, capture_output=True, text=True, check=False)
                    self.assertEqual(run.returncode, code, run.stderr)
                    self.assertEqual(json.loads(run.stdout)["conditions"]["kv_capacity"]["status"], status)

    def test_rejudge_cli_rule_only_keeps_the_kv_status(self) -> None:
        # a tolerable load window: the KV pool is recorded beside the point (not required), and --rule-only keeps that
        # condition's status and layout (and nothing else of conditions); every other field as the full output's
        layout = "agentic-dp2tp2-fp8-c384-slots256"
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp))
            cmd = [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--point", str(point)]
            for extra, code, kv in (
                ([], 0, {"status": "no-expected-value", "layout": None}),  # the stored check
                (["--kv-table", str(self.kv_table(Path(tmp), 76.844))], 0, {"status": "match", "layout": layout}),
                (["--kv-table", str(self.kv_table(Path(tmp), 80.0))], 0, {"status": "mismatch", "layout": layout}),
            ):
                with self.subTest(extra=extra):
                    short = subprocess.run(cmd + ["--rule-only"] + extra, capture_output=True, text=True, check=False)
                    full = subprocess.run(cmd + extra, capture_output=True, text=True, check=False)
                    self.assertEqual((short.returncode, full.returncode), (code, code), short.stderr)
                    pv, fv = (json.loads(r.stdout)["points"]["agentic-c1"] for r in (short, full))
                    self.assertEqual(pv["conditions"], {"kv_capacity": kv})
                    self.assertEqual(fv["conditions"]["kv_capacity"]["status"], kv["status"])
                    self.assertEqual(pv["admissible"], code == 0)
                    self.assertEqual(
                        {k: v for k, v in pv.items() if k != "conditions"},
                        {k: fv[k] for k in ("admissible", "basis", "measurement_windows", "tolerated_gaps")})
            # a verdict without a KV condition keeps no conditions
            self.assertEqual(g._rule_only_conditions({"admissible": True}), {})

    # DP2TP2 starts (unguarded, load window admissible): layout, TokenSpeed commit, Cache profile parents (parent_bytes
    # 3,225,600 on both DP ranks), and the run each entry cites.
    DP2TP2_STARTS = (
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "fb0d2109ef24824d34908863b2f6471dbac554bd", 27319, "r2-bis-c31"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "ad448e9c877fb638b0834d10e54dc77926f7a183", 27414, "r2-bis-p0"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "06246b7f7c28f58d1be281ca63bd76f38241b568", 27319, "r2-bis-q30"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "a86b4f59696c1d64ab28d19b7be230001b8a192d", 27319, "r2-bis-q67"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "a2e3a361a2e302cac06713a8c91bfb4a71d51d7f", 27319, "r2-bis-q86"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "4d98489426b13a170c1c8db4d500fe35980e28ff", 27653, "r2-fix-a"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "55f5924639c79a885c25fd4b8409da3ab1311939", 27653, "r2-fix2-a"),
        ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", "148e53edbd5303f6ec452e31b421b729e8577d65", 29151, "r2-latest-a"),
        ("agentic-baseline-vllm-mimic-dp2tp2-c256", "4d98489426b13a170c1c8db4d500fe35980e28ff", 26839, "r2-fix-b"),
        ("agentic-baseline-vllm-mimic-dp2tp2-c256", "55f5924639c79a885c25fd4b8409da3ab1311939", 28337, "r2-fix2-b"),
        ("agentic-baseline-vllm-mimic-dp2tp2-c256", "7a4ac5058ec817770c60c446fbb844bb7de45dbd", 26703, "r2-hour-b2"),
        ("agentic-baseline-vllm-mimic-dp2tp2-c256", "148e53edbd5303f6ec452e31b421b729e8577d65", 26839, "r2-latest-b2"),
    )

    def test_toolkit_kv_table_holds_the_dp2tp2_layouts(self) -> None:
        table = json.loads((SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json").read_text())
        for layout, gib in (("agentic-dp2tp2-fp8-mixed-gate10-16", 87.292),
                            ("agentic-dp2tp2-fp8-c256-mixed-gate10-16", 83.249),
                            ("agentic-dp2tp2-fp8-c384-slots256-mixed-gate10-16", 76.844)):
            got = g.kv_expected(table, layout, "unguarded", "b85468084261697acbf23ceea705675b82c67283")
            self.assertEqual((got["status"], got["kv_pool_gib_per_rank"]), ("expected", gib))

        a = table["layouts"]["agentic-dp2tp2-fp8-c256-mixed-gate10-16"]
        self.assertEqual(g.kv_layout(table, a["recipe"], a["recipe_env"]), "agentic-dp2tp2-fp8-c256-mixed-gate10-16")
        for layout, commit, parents, run in self.DP2TP2_STARTS:
            got = g.kv_expected(table, layout, "unguarded", commit)
            self.assertEqual((got["status"], got["kv_pool_gib_per_rank"]), ("expected", round(parents * 3225600 / GIB, 3)), run)
            self.assertIn(f"request {run},", got["entry"]["source"])
            self.assertIn(f"parents={parents} x parent_bytes=3225600 B", got["entry"]["source"])
            self.assertEqual(got["entry"]["tokenspeed_from"], got["entry"]["tokenspeed_through"])
        # b85468084 stays one entry: a second for one commit would never be read (the first match wins)
        self.assertEqual(len(table["layouts"]["agentic-dp2tp2-fp8-c256-mixed-gate10-16"]["expected"]["unguarded"]), 1 + 8)
        # b85468084's two measured pools (27712 parents, and the third measured start's 27906, 0.583 GiB apart) both read match under its tolerance
        expected = g.kv_expected(table, "agentic-dp2tp2-fp8-c256-mixed-gate10-16", "unguarded",
                                 "b85468084261697acbf23ceea705675b82c67283")
        self.assertEqual(expected["tolerance_gib"], 1.0)
        for parents, difference in ((27712, 0.0), (27906, 0.583), (27906 + 200, 0.583 + 0.601)):
            capacity = {"cache_profiles": [{"parents": parents, "parent_bytes": 3225600}] * 2}
            check = g.kv_capacity_check(capacity, expected)
            self.assertEqual((check["status"], check["difference_gib"]),
                             ("match" if parents < 28000 else "mismatch", difference), parents)
        # a commit no start measured stays without a value
        self.assertEqual(g.kv_expected(table, "agentic-baseline-vllm-mimic-dp2tp2-c256", "unguarded", "b" * 40)["status"],
                         "no-expected-value")

    def test_a_dp2tp2_layout_with_a_chunk_override_is_the_configuration_with_that_override_only(self) -> None:
        """A job of the vLLM-mimic configuration with --recipe-env RECIPE_PREFILL_CHUNK=8192 (its decode log interval
        pool-neutral) reads this layout; the configuration as it stands (chunk 16384) reads none."""
        table = json.loads((SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json").read_text())
        b = "agentic-baseline-vllm-mimic-dp2tp2-c256"
        layout = table["layouts"][b]
        self.assertEqual(layout["recipe"], "tokenspeed-dspark5-dp2tp2.sh")
        self.assertEqual({k: layout["recipe_env"][k] for k in ("RECIPE_PREFILL_CHUNK", "RECIPE_MAX_NUM_SEQS", "RECIPE_CUDAGRAPH_MAX_BS")},
                         {"RECIPE_PREFILL_CHUNK": "8192", "RECIPE_MAX_NUM_SEQS": "512", "RECIPE_CUDAGRAPH_MAX_BS": "170"})
        env = dict(layout["recipe_env"])
        self.assertEqual(g.kv_layout(table, layout["recipe"], env), b)
        self.assertEqual(g.kv_layout(table, layout["recipe"], {**env, "RECIPE_DECODE_LOG_INTERVAL": "7"}), b)  # pool-neutral
        self.assertIsNone(g.kv_layout(table, layout["recipe"], {**env, "RECIPE_PREFILL_CHUNK": "16384"}))

    EP_LAYOUTS = (  # layout, DP ranks, Cache profile parents, GiB per rank, all at TokenSpeed f6e1f5d2
        ("agentic-dp8ep8-petit-fp8-chunk2560-sharedaux-c1024-mixed-gate10-16", 8, 61113, 183.588),
        ("agentic-dp8ep8-petit-fp8-chunk2560-sharedaux-c512-mixed-gate10-16", 8, 62438, 187.568),
        ("agentic-dp4ep4-petit-fp8-chunk4096-sharedaux-c512-mixed-gate10-16", 4, 49164, 147.692),
    )

    def test_toolkit_kv_table_holds_the_measured_ep_layouts(self) -> None:
        table = json.loads((SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json").read_text())
        commit = "f6e1f5d2a72efbe67cdfe96c34462497f435ad74"
        for layout, _ranks, parents, gib in self.EP_LAYOUTS:
            self.assertEqual(round(parents * 3225600 / GIB, 3), gib)
            got = g.kv_expected(table, layout, "unguarded", commit)
            self.assertEqual((got["status"], got["kv_pool_gib_per_rank"]), ("expected", gib))
            self.assertEqual(g.kv_expected(table, layout, "unguarded", "b" * 40)["status"], "no-expected-value")
        # Slot variants are separate layouts (the pool depends on the slots); these are not measured yet.
        for layout in ("agentic-dp8ep8-petit-fp8-chunk2560-sharedaux-c256-mixed-gate10-16",
                       "agentic-dp4ep4-petit-fp8-chunk4096-sharedaux-c256-mixed-gate10-16",
                       "agentic-dp4ep4-petit-fp8-chunk4096-sharedaux-c128-mixed-gate10-16"):
            self.assertNotIn(layout, table["layouts"])

    # The campaign's DP8 C=1024 layout on later builds, by line of history (KV_CAPACITY_RULE ancestry): commit, Cache
    # profile parents measured there (or at a commit of the same tree), GiB per rank of its entry.
    DP8_BUILDS = (
        ("8ff7585305fe7639c60b1eda2fa4ac7ad7623c43", 61113, 183.588),  # r9-c-ts-c1024
        ("090f50e0d1650c25004fbc16fa9219894dab1a05", 61114, 183.588),  # tree of 80235a54 (r10-fix1-c1024)
        ("80235a540d673a8d0738f84d54cf4f815d664289", 61114, 183.591),  # r10-fix1-c1024, the pre-fold line
        ("b2cf9fc60c3550bdf1ae56d6738dc1d8b9a5e51d", 61062, 183.435),  # tree of eca9e6d3 (r10-fix2 p1)
        ("ef2d47b24995bc418f6a7d5332a92446fe8ff85b", 61062, 183.435),  # r10-confirm-c1024
        ("eca9e6d36eb05f31a0e36c50cafa5e2739fa79cf", 61062, 183.435),  # r10-fix2 p1, the pre-fold line
        ("9a2ef94093784928049d14ef2995f2b9b38e2c97", 61060, 183.435),  # r10-eplb-c1024 (with a placement)
    )

    def test_toolkit_kv_table_binds_the_dp8_layout_to_the_campaign_builds(self) -> None:
        table = json.loads((SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json").read_text())
        layout = self.EP_LAYOUTS[0][0]
        for commit, parents, gib in self.DP8_BUILDS:
            with self.subTest(commit=commit):
                got = g.kv_expected(table, layout, "unguarded", commit)  # a range's own ends: no checkout needed
                self.assertEqual((got["status"], got["kv_pool_gib_per_rank"]), ("expected", gib))
                check = g.kv_capacity_check({"cache_profiles": [{"parents": parents, "parent_bytes": 3225600}] * 8},
                                            got)
                self.assertEqual(check["status"], "match")
        # a commit inside a range is bound by git ancestry in the --tokenspeed-source checkout: a synthetic line
        with tempfile.TemporaryDirectory() as tmp:
            git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", tmp], check=True)
            heads = []
            for n in range(3):
                subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", str(n)], check=True)
                heads.append(subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                                            check=True).stdout.strip())
            ranged = {"layouts": {layout: {"expected": {"unguarded": [
                {"kv_pool_gib_per_rank": 183.435, "tokenspeed_from": heads[0], "tokenspeed_through": heads[2]}]}}}}
            self.assertEqual(g.kv_expected(ranged, layout, "unguarded", heads[1], tmp)["status"], "expected")
            self.assertEqual(g.kv_expected(ranged, layout, "unguarded", heads[1])["status"], "no-expected-value")

    def test_kv_layout_leaves_the_tables_pool_neutral_variables_out(self) -> None:
        table = json.loads((SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json").read_text())
        layout = self.EP_LAYOUTS[0][0]
        entry = table["layouts"][layout]
        self.assertEqual(sorted(table["pool_neutral_recipe_env"]), [
            "RECIPE_DECODE_LOG_INTERVAL", "RECIPE_EXPERT_LOAD_RECORD", "RECIPE_EXPERT_PLACEMENT",
            "RECIPE_MC_KV_LEASE_TTL_MS", "RECIPE_MC_TCP_IO_THREADS", "RECIPE_MC_TCP_LANES_PER_PEER",
            "RECIPE_MEMORY_LOG", "RECIPE_MEMORY_LOG_LARGEST_FREE", "RECIPE_MEMORY_WATCHDOG_DIR",
            "RECIPE_MEMORY_WATCHDOG_GIB", "RECIPE_MEMORY_WATCHDOG_HISTORY", "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S",
            "RECIPE_MOONCAKE_DIR", "RECIPE_OTLP_TRACES_ENDPOINT", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL", "RECIPE_PREFILL_ATTEMPT_INTERVAL",
            "RECIPE_STATE_DIR", "RECIPE_STEP_RECORD", "RECIPE_TORCH_MEMORY_RESERVE_GIB", "RECIPE_TRACE_SAMPLE_RATIO"])
        jobs = {**entry["recipe_env"], "RECIPE_DECODE_LOG_INTERVAL": "1", "RECIPE_TRACE_SAMPLE_RATIO": "1",
                "RECIPE_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:34454/v1/traces"}  # r10-confirm-c1024's overrides
        self.assertEqual(g.kv_layout(table, entry["recipe"], entry["recipe_env"]), layout)
        self.assertEqual(g.kv_layout(table, entry["recipe"], jobs), layout)
        self.assertEqual(g.kv_layout(table, entry["recipe"], {**jobs, "RECIPE_EXPERT_PLACEMENT": "/p/plan.pt"}), layout)
        # a gate-off hour and a recording hour kept the gate-on pool (61062, 61064 parents)
        gate_off = {**jobs, "RECIPE_PREFILL_ATTEMPT_INTERVAL": "default", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "default"}
        self.assertEqual(g.kv_layout(table, entry["recipe"], gate_off), layout)
        self.assertEqual(g.kv_layout(table, entry["recipe"], {**gate_off, "RECIPE_EXPERT_LOAD_RECORD": "on"}), layout)
        # the device-memory records and watchdog keep the pool (r16-memlog: equal parents with and without)
        memory = {"RECIPE_MEMORY_LOG": "on", "RECIPE_MEMORY_WATCHDOG_GIB": "8", "RECIPE_MEMORY_WATCHDOG_DIR": "/run/mw",
                  "RECIPE_MEMORY_WATCHDOG_MIN_INTERVAL_S": "300", "RECIPE_MEMORY_WATCHDOG_HISTORY": "off"}
        self.assertEqual(g.kv_layout(table, entry["recipe"], {**gate_off, **memory}), layout)
        # the allocator cap is applied after the pool is sized; the runtime and allocator settings may move it
        self.assertEqual(g.kv_layout(table, entry["recipe"], {**gate_off, "RECIPE_TORCH_MEMORY_RESERVE_GIB": "2"}),
                         layout)
        for name, value in (("RECIPE_HSA_NO_SCRATCH_RECLAIM", "1"),
                            ("RECIPE_PYTORCH_ALLOC_CONF", "expandable_segments:True")):
            self.assertIsNone(g.kv_layout(table, entry["recipe"], {**gate_off, name: value}))
        self.assertIsNone(g.kv_layout(table, entry["recipe"], {**jobs, "RECIPE_PREFILL_CHUNK": "4096"}))
        # a larger chunk served through Petit sub-batches is its own layout
        self.assertEqual(g.kv_layout(table, entry["recipe"], {**gate_off, "RECIPE_PREFILL_CHUNK": "4096",
                                                              "RECIPE_PETIT_SUB_BATCH": "2560"}),
                         "agentic-dp8ep8-petit-fp8-chunk4096-subbatch2560-sharedaux-c1024-mixed-gate10-16")
        # a table without pool_neutral_recipe_env (amd-tracking's) matches exactly
        exact = {k: v for k, v in table.items() if k != "pool_neutral_recipe_env"}
        self.assertIsNone(g.kv_layout(exact, entry["recipe"], jobs))

    def test_rejudge_toolkit_kv_table_matches_a_synthetic_ep_point(self) -> None:
        table = SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json"
        commit = "f6e1f5d2a72efbe67cdfe96c34462497f435ad74"
        for layout, ranks, parents, gib in self.EP_LAYOUTS:
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as tmp:
                point = self.kv_point(Path(tmp), layout, commit, parents, ranks)
                verdict = g.rejudge_point(point, kv_table=table)["points"]["agentic-c1"]
                check = verdict["conditions"]["kv_capacity"]["check"]
                self.assertEqual((check["status"], check["layout"], check["kv_pool_gib_min_rank"]),
                                 ("match", layout, gib))
                self.assertTrue(verdict["admissible"])
                short = self.kv_point(Path(tmp) / "short", layout, commit, parents - 200, ranks)
                self.assertEqual(g.rejudge_point(short, kv_table=table)["points"]["agentic-c1"]["conditions"]
                                 ["kv_capacity"]["status"], "mismatch")

    def test_point_layout_reads_emit_json_and_the_job_header(self) -> None:
        import contextlib
        import io

        layout, commit = self.EP_LAYOUTS[0][0], "f6e1f5d2a72efbe67cdfe96c34462497f435ad74"
        table = SHARED_DIR / "config" / "kv-capacity" / "deepseek-v4.1-flash.json"
        # manage_server.py's emitted-job header line, as JOB renders it
        template = next(line for line in (SHARED_DIR / "manage_server.py").read_text().splitlines()
                        if line.startswith("# config: @CONFIG@"))
        header = template.replace("@CONFIG@", f"/w/cfg/{layout}.json").replace("@CONFIG_SHA256@", "c" * 64)
        with tempfile.TemporaryDirectory() as tmp:
            point = self.kv_point(Path(tmp), layout, commit, 61113, 8)
            emitted = (point / "run.emit.json").read_text()
            (point / "run.emit.json").unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(g.point_layout(point))
                none = g.rejudge_point(point, kv_table=table)["points"]["agentic-c1"]
            self.assertIn("no layout source", err.getvalue())
            self.assertEqual(none["conditions"]["kv_capacity"]["check"]["rechecked"]["layout_from"], "stored check")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertIsNone(g.point_layout(point, warn=False))
            self.assertEqual(err.getvalue(), "")
            (point / "emit.json").write_text(emitted)  # r5-ep8's name: run-dir/emit.json copied as is
            self.assertEqual(g.point_layout_source(point), (layout, "emit.json"))
            check = g.rejudge_point(point, kv_table=table)["points"]["agentic-c1"]["conditions"]["kv_capacity"]["check"]
            self.assertEqual((check["status"], check["layout"]), ("match", layout))
            self.assertEqual(check["rechecked"]["layout_from"], "emitted job's config stem (emit.json)")
            (point / "emit.json").unlink()
            (point / "full-c1024.job").write_text("#!/usr/bin/env bash\n# Generated by manage_server.py\n" + header
                                                  + "\n# recipe: r.sh sha256 " + "d" * 64 + "\n")
            self.assertEqual(g.point_layout_source(point), (layout, "full-c1024.job # config: header"))
            check = g.rejudge_point(point, kv_table=table)["points"]["agentic-c1"]["conditions"]["kv_capacity"]["check"]
            self.assertEqual((check["status"], check["layout"]), ("match", layout))
            (point / "x.emit.json").write_text(json.dumps({"config": "/x/other-layout.json"}))  # the record first
            self.assertEqual(g.point_layout_source(point), ("other-layout", "x.emit.json"))

    def test_rejudge_cli_exit_3_when_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            samples = window(count=400, gaps={100: 1.5, 200: 1.5, 300: 1.5})
            point = self.make_point(Path(tmp), samples, keep_samples=True)
            run = subprocess.run(
                [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--point", str(point),
                 "--rule-only"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(run.returncode, 3, run.stderr)
            self.assertEqual(json.loads(run.stdout)["windows"]["agentic-c1"]["gap_rule"]["failed"], ["gap_fraction"])

    def test_rejudge_cli_admits_a_gsm8k_window_with_only_sampler_gaps(self) -> None:
        """The window's name is its measure NAME: a gsm8k-2 window with one 3.221 s gap in 148 s is admissible
        from its samples and from its stored verdict alone; the same window as agentic-c1 is void."""
        samples = window(count=292, gaps={150: 3.221})
        for keep in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                point = self.make_point(Path(tmp), samples, keep_samples=keep, measure="gsm8k-2")
                before = self.tree(point)
                run = subprocess.run(
                    [sys.executable, "-B", str(SHARED_DIR / "gpu_admission.py"), "rejudge", "--point", str(point)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr)
                self.assertEqual(self.tree(point), before)
                result = json.loads(run.stdout)
                rule = result["windows"]["gsm8k-2"]["gap_rule"]
                self.assertEqual((rule["failed"], rule["gap_limits"]["apply"]), ([], False))
                self.assertEqual([x["gap_s"] for x in rule["gaps"]], [3.221])
                self.assertTrue(result["points"]["gsm8k-2"]["admissible"])
                listed = result["points"]["gsm8k-2"]["measurement_windows"]["gsm8k-2"]["tolerated_gaps"]
                self.assertEqual([x["gap_s"] for x in listed], [3.221])
        with tempfile.TemporaryDirectory() as tmp:
            point = self.make_point(Path(tmp), samples, keep_samples=True)
            result = g.rejudge_point(point)
            self.assertEqual(result["windows"]["agentic-c1"]["gap_rule"]["failed"], ["gap_fraction"])
            self.assertFalse(result["points"]["agentic-c1"]["admissible"])


if __name__ == "__main__":
    unittest.main()
