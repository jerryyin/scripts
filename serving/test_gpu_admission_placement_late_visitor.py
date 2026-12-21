"""PLACEMENT_INCUMBENT_MEASUREMENT_RULE: a visitor late in a measurement window is flagged from its own samples; our
ranks, alone on their GPUs from the window's first sample, stay own.

Fixture dep8-placement-r1d-R5-measure-late-visitor: campaign dsv41-mi355-dep8-feature-ablation, round 0001,
r1-lease-d point r1d-R5, measure/agentic-c1024/admission (placement attribution, DEP8 on eight MI355X; window.json as
recorded; samples.jsonl.gz as recorded, SHA-256 0eae7d0b55244c6910f6e7d01c0809c6026e3616b87bba1f3708509f153b29b6,
6940 samples, uncompressed SHA-256 6774cac07e27f3d3a72e0daec612c6f6ac64fee9f51b3d7cfbe785436f3d769e), cut by
testing/cut_window_samples.py to samples 0, 1 (our eight ranks alone, KFD host PIDs 4178004-4178491, from
03:52:23Z), 6818 (still alone), 6819, 6820 and 6843 (visitors 498937-498944 on the eight GPUs, from 04:49:13Z), 6844
(gone) and 6939 (the window's last). Recorded verdict: not admissible, foreign_at_start our eight ranks, 56221
foreign-vram and 55520 placement-rank-missing violations from sample 0, 701 foreign-appeared from sample 6819. The
cut's gaps add sampler-gap violations of their own.
"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LATE = HERE / "fixtures/gpu-admission/admission-windows/dep8-placement-r1d-R5-measure-late-visitor"
RANKS = {"4178004": 0, "4178008": 1, "4178013": 2, "4178017": 3, "4178021": 4, "4178025": 5, "4178266": 6,
         "4178491": 7}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlacementLateVisitorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_placement_late_visitor", HERE / "gpu_admission.py")

    def test_only_the_visitors_and_their_samples_are_flagged(self) -> None:
        meta, samples = self.g.read_window(LATE)
        self.assertEqual((meta["attribution"], meta["load"], len(samples)), ("placement", False, 8))
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])  # the visitors are foreign
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in RANKS.items()})
        self.assertEqual(verdict["foreign_at_start"], [])
        foreign = self.g.window_foreign_pids(verdict)
        self.assertTrue(foreign)
        self.assertFalse(set(foreign) & set(RANKS))
        flagged = [v for v in verdict["violations"] if v["kind"] != "sampler-gap"]
        # every violation is a visitor's, in the samples it is there (cut samples 3-5, recorded 6819, 6820, 6843)
        self.assertEqual({v["sample"] for v in flagged}, {3, 4, 5})
        self.assertTrue(all(str(v["pid"]) in foreign for v in flagged))
        self.assertIn("foreign-appeared", {v["kind"] for v in flagged})
        self.assertNotIn("placement-rank-missing", {v["kind"] for v in verdict["violations"]})
        self.assertEqual(verdict["placement_incumbents"], sorted(RANKS))
        self.assertEqual(verdict["placement_incumbent_measurement_rule"], self.g.PLACEMENT_INCUMBENT_MEASUREMENT_RULE)

    def test_the_window_before_the_visitors_is_unchanged(self) -> None:
        meta, samples = self.g.read_window(LATE)
        verdict = self.g.window_verdict(meta, samples[:3])
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in RANKS.items()})
        self.assertNotIn("placement_incumbent_rule", verdict)
        self.assertNotIn("placement_incumbent_measurement_rule", verdict)
        self.assertEqual({v["kind"] for v in verdict["violations"]}, {"sampler-gap"})  # the cut's gap only


if __name__ == "__main__":
    unittest.main()
