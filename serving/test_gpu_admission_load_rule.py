"""The load-window rule (gpu_admission.LOAD_WINDOW_RULE, point_verdict, KV_CAPACITY_RULE) on samples cut from
r0002-d2's DP4 aux load window (accept-ep4-petit-fp8-chunk4096-sharedaux-r2, kept attempt: samples 217-223,
one 1.648 s sampler gap, no foreign process) and its server-capacity.json (old start guard: 61939 parents)."""
# Toolkit port (jerryyin/scripts serving/) of lightseekorg/amd-tracking apps/shared/tests/test_gpu_admission_load_rule.py at
# 312e8f3099daeebd3105280acee3369d1f104b16: the tests of serving/gpu_admission.py, its fixtures in
# serving/fixtures/gpu-admission/.


from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SHARED_DIR = Path(__file__).resolve().parent  # serving/: gpu_admission.py
# amd-tracking's serving configurations and kv-capacity tables (AppKvCapacityTablesTest), from the checkout
# AMD_TRACKING_ROOT names; without it that test is skipped.
ROOT = Path(os.environ["AMD_TRACKING_ROOT"]) if os.environ.get("AMD_TRACKING_ROOT") else None
FIXTURE = SHARED_DIR / "fixtures/gpu-admission/admission-windows/accept-ep4-petit-r0002-d2-load-gaps"
KV_TABLE = SHARED_DIR / "fixtures/gpu-admission/kv-capacity/deepseek-v4.1-flash.json"
LAYOUT = "ep4-petit-fp8-chunk4096-sharedaux"
D2_COMMIT = "2a2cc1ea05a50745fe04b40ca546bcb8fde4a02c"
G3_COMMIT = "4b76ebccdbac7880f367280552e5757a63b23c8d"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class LoadWindowRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_load_rule", SHARED_DIR / "gpu_admission.py")
        cls.meta, cls.samples = cls.g.read_window(FIXTURE)
        cls.table = json.loads(KV_TABLE.read_text(encoding="utf-8"))
        cls.capacity = json.loads((FIXTURE / "server-capacity.json").read_text(encoding="utf-8"))

    def load_verdict(self, samples=None):
        return self.g.window_verdict(self.meta, samples or self.samples)

    def measurement_verdict(self, samples):
        meta = {**self.meta, "load": False}
        return self.g.window_verdict(meta, samples)

    def matching_capacity(self):
        capacity = copy.deepcopy(self.capacity)
        for profile in capacity["cache_profiles"]:
            profile["parents"] = 55015  # the unguarded starts of r0002-g3/g5 (165.269 GiB)
        return capacity

    def kv(self, capacity, method="unguarded", commit=G3_COMMIT):
        return self.g.kv_capacity_check(
            capacity, self.g.kv_expected(self.table, LAYOUT, method, commit)
        )

    def with_foreign(self, pid: str, vram: int, from_sample: int = 0):
        samples = copy.deepcopy(self.samples)
        for sample in samples[from_sample:]:
            sample["kfd"][pid] = {"1": {"cu_occupancy": 0, "queues": 1, "sdma_us": 5, "vram": vram}}
        return samples

    def test_rejudge_of_a_load_window_gives_its_load_window_status(self) -> None:
        """dsv41-mi355-dep8-rebuild-on-main r3-final and r3-final2 read rejudge --window's admissible false and
        gap_rule_tolerated null for a gap-only load window as a void; its LOAD_WINDOW_RULE status is beside them."""
        verdict = self.g.rejudge_window(FIXTURE)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["load_window_judgement"]["status"], "tolerable")
        summary = self.g.window_summary(FIXTURE)
        self.assertFalse(summary["admissible"])
        self.assertIsNone(summary["gap_rule_tolerated"])
        self.assertEqual(summary["load_window_status"], "tolerable")
        # A measurement window's verdict carries no load-window judgement.
        measured = self.g._with_load_judgement(self.measurement_verdict(self.samples), self.samples)
        self.assertNotIn("load_window_judgement", measured)

    def test_gap_only_load_window_is_tolerable_with_its_gaps(self) -> None:
        verdict = self.load_verdict()
        self.assertFalse(verdict["admissible"])
        judgement = self.g.load_window_judgement(verdict, self.samples)
        self.assertEqual(judgement["status"], "tolerable")
        self.assertEqual(judgement["kinds"], {"sampler-gap": 1})
        self.assertEqual(judgement["foreign_pids"], [])
        (gap,) = judgement["tolerated_gaps"]
        self.assertEqual(
            (gap["start_utc"], gap["end_utc"], gap["gap_s"], gap["read_s"]),
            ("2026-11-22T17:58:58.705329Z", "2026-11-22T17:59:00.353142Z", 1.648, 1.144),
        )
        # without samples the gaps come from the verdict's violations
        (bare,) = self.g.load_window_judgement(verdict)["tolerated_gaps"]
        self.assertEqual(bare["gap_s"], 1.648)

    def test_same_window_with_a_foreign_pid_is_not_tolerable(self) -> None:
        for samples in (
            self.with_foreign(
                "999001", 97 << 30, from_sample=3
            ),  # a tenant arrives and holds 97 GiB
            self.with_foreign("999002", 64 << 20),  # a small resident present from the start
        ):
            verdict = self.load_verdict(samples)
            judgement = self.g.load_window_judgement(verdict, samples)
            self.assertEqual(judgement["status"], "not-admissible")
            self.assertTrue(judgement["foreign_pids"])
            point = self.g.point_verdict(
                verdict,
                {"m": self.measurement_verdict(self.samples[:5])},
                self.kv(self.matching_capacity()),
                samples,
            )
            self.assertFalse(point["admissible"])

    def test_tolerable_load_counts_when_no_foreign_process_and_every_window_admissible(self) -> None:
        clean = self.measurement_verdict(self.samples[:5])
        self.assertTrue(clean["admissible"])
        point = self.g.point_verdict(
            self.load_verdict(), {"m": clean}, self.kv(self.matching_capacity()), self.samples
        )
        self.assertTrue(point["admissible"], point["basis"])
        self.assertEqual(len(point["tolerated_gaps"]), 1)
        self.assertTrue(all(c["ok"] for c in point["conditions"].values()))

    def test_a_gap_in_a_measurement_window_still_voids(self) -> None:
        gapped = self.measurement_verdict(self.samples)
        self.assertEqual([v["kind"] for v in gapped["violations"]], ["sampler-gap"])
        point = self.g.point_verdict(
            self.load_verdict(), {"m": gapped}, self.kv(self.matching_capacity()), self.samples
        )
        self.assertFalse(point["admissible"])
        self.assertFalse(point["conditions"]["measurement_windows"]["ok"])
        # an admissible load window with the same measurement window is void as before
        admissible_load = self.load_verdict(self.samples[:5])
        self.assertTrue(admissible_load["admissible"])
        self.assertFalse(self.g.point_verdict(admissible_load, {"m": gapped}, None)["admissible"])

    def test_measured_span_excludes_only_gaps_outside_it(self) -> None:
        # MEASURED_SPAN_RULE: a matrix window's gap during a warmup ladder (before the measured span) does
        # not void the measured points; a gap inside the span, or any foreign process, still does.
        gapped = self.measurement_verdict(self.samples)
        [gap] = gapped["violations"]
        index = gap["sample"]
        before, after = self.samples[index - 1]["t"], self.samples[index]["t"]
        utc = self.g._utc
        later = self.g.span_verdict(gapped, self.samples, utc(after + 0.001), utc(self.samples[-1]["t"]))
        self.assertTrue(later["admissible"])
        self.assertEqual(later["violations"], [])
        self.assertEqual(
            [(g["sample"], g["where"]) for g in later["measured_span"]["excluded_gaps"]],
            [(index, "before the measured span")],
        )
        self.assertFalse(later["measured_span"]["window_verdict"]["admissible"])
        self.assertEqual(later["measured_span"]["window_verdict"]["violation_kinds"], {"sampler-gap": 1})
        earlier = self.g.span_verdict(gapped, self.samples, utc(self.samples[0]["t"]), utc(before - 0.001))
        self.assertTrue(earlier["admissible"])
        self.assertEqual(earlier["measured_span"]["excluded_gaps"][0]["where"], "after the measured span")
        across = self.g.span_verdict(gapped, self.samples, utc(before + 0.001), utc(after + 1))
        self.assertFalse(across["admissible"])
        self.assertEqual(across["violations"], [gap])
        foreign = self.measurement_verdict(self.with_foreign("999", 2**30, from_sample=1))
        span = self.g.span_verdict(foreign, self.samples, utc(after + 0.001), utc(self.samples[-1]["t"]))
        self.assertFalse(span["admissible"])
        self.assertTrue(any(v["kind"] != "sampler-gap" for v in span["violations"]))

    def test_kv_mismatch_or_no_expected_value_is_recorded_not_required(self) -> None:
        # A load window's sampler gaps alone never void a point (the user's amendment of 2026-12-26): the KV pool
        # against its expected value, once required beside a gap-only load window, is recorded beside it.
        clean = self.measurement_verdict(self.samples[:5])
        # the old guard's 186.069 GiB vs 165.269 expected (exact commit: no TokenSpeed checkout for ancestry)
        mismatch = self.kv(self.capacity)
        self.assertEqual((mismatch["status"], mismatch["difference_gib"]), ("mismatch", 20.8))
        for kv in (
            mismatch,
            self.kv(self.matching_capacity(), method="guarded"),  # no measured guarded value
            self.kv(
                self.matching_capacity(), commit=D2_COMMIT
            ),  # inside the range only by ancestry: no checkout
            self.kv(self.matching_capacity(), commit="0" * 40),  # commit outside every range
            self.g.kv_capacity_check(
                self.matching_capacity(), self.g.kv_expected(None, LAYOUT, "unguarded", G3_COMMIT)
            ),
            None,
        ):
            point = self.g.point_verdict(self.load_verdict(), {"m": clean}, kv, self.samples)
            self.assertTrue(point["admissible"], kv)
            self.assertEqual(point["basis"], "load window tolerable (sampler gaps only): conditions hold")
            self.assertFalse(point["conditions"]["kv_capacity"]["ok"])
            self.assertFalse(point["conditions"]["kv_capacity"]["required"])
        guarded = self.kv(self.matching_capacity(), method="guarded")
        self.assertEqual(guarded["status"], "no-expected-value")
        self.assertIn("predicted", guarded)

    def test_kv_layout_matches_recipe_and_env_exactly(self) -> None:
        env = {
            "RECIPE_KV_CACHE_DTYPE": "fp8",
            "RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM": "on",
            "RECIPE_PREFILL_CHUNK": "4096",
        }
        self.assertEqual(
            self.g.kv_layout(self.table, "tokenspeed-dspark5-dp4ep4-petit.sh", env), LAYOUT
        )
        self.assertIsNone(
            self.g.kv_layout(
                self.table,
                "tokenspeed-dspark5-dp4ep4-petit.sh",
                {**env, "RECIPE_PREFILL_CHUNK": "2048"},
            )
        )
        self.assertEqual(
            self.g.kv_layout(
                self.table, "tokenspeed-dspark5-tp4ep1.sh", {"RECIPE_KV_CACHE_DTYPE": "fp8"}
            ),
            "tp4-fp8",
        )

    def test_point_command_on_recorded_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            load, measure = root / "load", root / "measure"
            for directory, verdict in (
                (load, self.load_verdict()),
                (measure, self.measurement_verdict(self.samples[:5])),
            ):
                directory.mkdir()
                (directory / "verdict.json").write_text(json.dumps(verdict), encoding="utf-8")
            (load / "window.json").write_text(json.dumps(self.meta), encoding="utf-8")
            (load / "samples.jsonl").write_text(
                (FIXTURE / "samples.jsonl").read_text(), encoding="utf-8"
            )
            capacity = root / "capacity.json"
            capacity.write_text(json.dumps(self.matching_capacity()), encoding="utf-8")
            argv = [
                sys.executable,
                str(SHARED_DIR / "gpu_admission.py"),
                "point",
                "--load-window",
                str(load),
                "--measure",
                f"m={measure}",
                "--capacity",
                str(capacity),
                "--kv-table",
                str(KV_TABLE),
                "--layout",
                LAYOUT,
                "--start-method",
                "unguarded",
                "--tokenspeed-commit",
                G3_COMMIT,
                "--out",
                str(root / "point.json"),
            ]
            done = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            point = json.loads((root / "point.json").read_text())
            self.assertEqual(point["load_window"]["status"], "tolerable")
            # a KV mismatch is recorded, not required: a load window's gaps alone never void the point
            capacity.write_text(json.dumps(self.capacity), encoding="utf-8")
            done = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            point = json.loads((root / "point.json").read_text())
            self.assertEqual(point["conditions"]["kv_capacity"]["status"], "mismatch")
            # another user's process present to the end of the measurement window (no bound within 30 s) voids it
            foreign = self.measurement_verdict(self.with_foreign("999003", 4 << 30, from_sample=1)[:5])
            (measure / "verdict.json").write_text(json.dumps(foreign), encoding="utf-8")
            done = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(done.returncode, 3, done.stdout + done.stderr)


@unittest.skipUnless(ROOT, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class AppKvCapacityTablesTest(unittest.TestCase):
    """config/kv-capacity/<model>.json of the inference-engine benchmark: every layout is the one of its
    serving configuration, canonical-<layout>.json or, for a layout named by its configuration (agentic-*),
    <layout>.json (kv_layout finds it from the configuration's recipe and recipe_env), and every measured
    entry gives an expected value that a pool of exactly that size matches."""

    APP = (ROOT or Path("/nonexistent")) / "apps/inference_engine_benchmark"

    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_app_tables", SHARED_DIR / "gpu_admission.py")

    def test_each_layout_resolves_from_its_canonical_configuration(self) -> None:
        tables = sorted((self.APP / "config/kv-capacity").glob("*.json"))
        self.assertEqual(
            [t.stem for t in tables],
            ["deepseek-v4.1-flash", "glm-5.3-flash", "kimi-k3", "muse-spark-open"],
        )
        for path in tables:
            table = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(table["model"], path.stem)
            for name, layout in table["layouts"].items():
                with self.subTest(table=path.stem, layout=name):
                    serving = self.APP / f"config/serving/{path.stem}"
                    config_path = serving / f"canonical-{name}.json"
                    if name.startswith("agentic-"):
                        config_path = serving / f"{name}.json"
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                    self.assertEqual(
                        self.g.kv_layout(table, config["recipe"], config["recipe_env"]), name
                    )
                    entries = layout["expected"]["unguarded"]
                    self.assertTrue(entries)
                    for entry in entries:
                        expected = self.g.kv_expected(
                            table, name, "unguarded", entry["tokenspeed_from"]
                        )
                        self.assertEqual(expected["status"], "expected")
                        parents, parent_bytes = (
                            int(v)
                            for v in re.search(
                                r"parents=(\d+) x parent_bytes=(\d+)", entry["source"]
                            ).groups()
                        )
                        capacity = {
                            "cache_profiles": [{"parents": parents, "parent_bytes": parent_bytes}]
                        }
                        check = self.g.kv_capacity_check(capacity, expected)
                        self.assertEqual(check["status"], "match")
                        self.assertEqual(check["difference_gib"], 0.0)
                        self.assertEqual(
                            self.g.kv_expected(table, name, "guarded", entry["tokenspeed_from"])[
                                "status"
                            ],
                            "no-expected-value",
                        )


if __name__ == "__main__":
    unittest.main()
