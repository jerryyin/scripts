"""PLACEMENT_INCUMBENT_RULE (toolkit amendment of PLACEMENT_RULE, load windows): another user's process that joins
our rank's GPU during a load is foreign; it no longer makes our rank, already alone there, foreign for the rest of
the window.

In campaign dsv41-mi355-dep8-feature-ablation (2026-12-20, r1-lease-b and r1-lease-c, DEP8 on eight MI355X, placement
attribution) processes of another PID namespace came onto all eight leased GPUs in sets of eight, one per GPU,
1.8-3.6 GB for 2-20 s. Under PLACEMENT_RULE alone a PID on a GPU it ever shared is not own, so each visit made the
rank on that GPU foreign for good, and the load-window abort (ABORT_RULE: one foreign PID above 1 GiB for 3 s) named
one of our own ranks once the visitor had gone.

Fixtures (window.json and abort.json as recorded; samples gzip -n compressed, then cut by
testing/cut_window_samples.py):
- dep8-placement-r1c-g5-load-attempt-2-visitor: r1-lease-c jobs/g5/load-window.attempt-2 (samples.jsonl SHA-256
  41630230459a459a8d77d380d3d87d0f35464197a1c2e612fdb8729c2fa1666d, 1216 samples), samples 0 (pre-window, empty), 41
  and 42 (our eight ranks appear, KFD host PIDs 305194-305307), 1128 (ranks at 132 GB), 1129-1134 (visitors
  381517-381524: 1.05 GB on GPUs 2, 3, 5 and 7, then 2.7-3.2 GB on all eight, 2.5 s in all), 1135-1136 (visitors
  gone). The recorded abort, at sample 1135, named our rank 305307 on GPU 7 (132672049152 bytes, foreign for 3.0 s).
- dep8-placement-r1b-gT1b-load-attempt-2-foreign: r1-lease-b stale/gT1b-run3-dir/load-window.attempt-2 (samples.jsonl
  SHA-256 d8225c88c90c5e3d83b5ce842be1edc32817e166f5eb2680777c10c681bc79b5, 142 samples), samples 0, 42 (ranks appear,
  4025995-4026532), 59 and 60-67 (foreign PID 4033077 joins GPU 0 at 2.69 GB and stays). The recorded abort, at
  sample 66, named 4033077 (foreign for 3.0 s): the amendment keeps that abort.
"""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = HERE / "fixtures/gpu-admission/admission-windows"
VISITOR = WINDOWS / "dep8-placement-r1c-g5-load-attempt-2-visitor"
FOREIGN = WINDOWS / "dep8-placement-r1b-gT1b-load-attempt-2-foreign"
G5_RANKS = {"305194": 0, "305197": 1, "305201": 2, "305205": 3, "305209": 4, "305213": 5, "305217": 6, "305307": 7}
G5_VISITORS = [str(pid) for pid in range(381517, 381525)]
GT1B_RANKS = {"4025995": 0, "4026002": 1, "4026006": 2, "4026015": 3, "4026033": 4, "4026117": 5, "4026281": 6,
              "4026532": 7}
GiB = 1 << 30


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlacementIncumbentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_placement_incumbent", HERE / "gpu_admission.py")

    def kinds(self, verdict: dict) -> set[str]:
        return {v["kind"] for v in verdict["violations"]}

    def recorded_abort(self, directory: Path) -> dict:
        import json

        return json.loads((directory / "abort.json").read_text(encoding="utf-8"))

    def test_visitors_that_left_no_longer_make_our_rank_abort_the_start(self) -> None:
        meta, samples = self.g.read_window(VISITOR)
        self.assertEqual((meta["attribution"], meta["load"], meta["abort"]["after_s"]), ("placement", True, 3.0))
        recorded = self.recorded_abort(VISITOR)
        self.assertEqual((recorded["pid"], recorded["gpu"], recorded["vram"]), (305307, 7, 132672049152))
        self.assertIn(str(recorded["pid"]), G5_RANKS)  # the abort named one of our own ranks
        # the amendment: no abort in the cut (the visitors held more than 1 GiB for 2.0 s, then left)
        self.assertIsNone(self.g.replay_abort(meta, samples))
        verdict = self.g.window_verdict(meta, samples)
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in G5_RANKS.items()})
        self.assertEqual(verdict["placement_incumbents"], sorted(G5_RANKS))
        self.assertEqual(verdict["placement_incumbent_rule"], self.g.PLACEMENT_INCUMBENT_RULE)
        # the visitors are foreign: the load window is still void, but no rank is missing at its end
        self.assertFalse(verdict["admissible"])
        self.assertEqual(self.g.window_foreign_pids(verdict), G5_VISITORS)
        self.assertIn("foreign-appeared", self.kinds(verdict))
        self.assertNotIn("placement-rank-missing", self.kinds(verdict))
        # at the visitors' last sample the abort rule's candidates are the visitors, not our ranks, and an abort time
        # of 2.0 s (their time above 1 GiB) would abort the start naming one of them
        large = self.g.abort_candidates(meta, samples[:10])
        self.assertTrue(large)
        self.assertTrue(set(map(str, large)) <= set(G5_VISITORS))
        self.assertIn(str(self.g.replay_abort(meta, samples, abort_after=2.0)["pid"]), G5_VISITORS)

    def test_a_foreign_process_that_stays_still_aborts_the_start_and_is_named(self) -> None:
        meta, samples = self.g.read_window(FOREIGN)
        recorded = self.recorded_abort(FOREIGN)
        replayed = self.g.replay_abort(meta, samples)
        self.assertIsNotNone(replayed)
        self.assertEqual(
            (replayed["utc"], replayed["pid"], replayed["gpu"], replayed["vram"], replayed["foreign_for_s"]),
            (recorded["utc"], 4033077, 0, 2688917504, 3.0),
        )
        self.assertEqual(replayed["sample"], 9)  # recorded sample 66
        verdict = self.g.window_verdict(meta, samples[:10])
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in GT1B_RANKS.items()})
        self.assertEqual(self.g.window_foreign_pids(verdict), ["4033077"])
        self.assertFalse(verdict["admissible"])

    def foreign_first(self, crowded: bool) -> tuple[dict, list[dict]]:
        """The second fixture's foreign PID moved to arrive on GPU 0 one sample before our ranks and stay; with
        ``crowded``, none of our processes has opened /dev/kfd yet when it arrives."""
        meta, samples = self.g.read_window(FOREIGN)
        samples = copy.deepcopy(samples[:10])
        visitor = samples[3]["kfd"]["4033077"]
        for sample in samples[1:]:
            sample["kfd"]["4033077"] = visitor
        first = copy.deepcopy(samples[1])
        first["kfd"] = {"4033077": visitor}
        first["t"] -= 0.5
        if crowded:
            for info in first["own"].values():
                info["kfd_open"] = False
            samples[0]["own"] = copy.deepcopy(first["own"])
        samples.insert(1, first)
        return meta, samples

    def test_a_process_already_on_the_gpu_before_our_rank_still_fails_the_start(self) -> None:
        # Our rank on GPU 0 is the later arrival: it shares its GPU, is foreign, and the start aborts at the same
        # sample as under PLACEMENT_RULE alone; GPU 0 has no own rank. The earlier process, arriving in a sample
        # every KFD PID of which can be ours, is that GPU's incumbent (placement cannot tell them apart); arriving
        # in a crowded sample it is not, and shares the GPU as before.
        for crowded in (False, True):
            meta, samples = self.foreign_first(crowded)
            verdict = self.g.window_verdict(meta, samples)
            self.assertFalse(verdict["admissible"])
            self.assertNotIn("4025995", verdict["own"]["kfd_pids"])
            self.assertIn("4025995", self.g.window_foreign_pids(verdict))
            self.assertEqual(
                ("4033077" in verdict["own"]["kfd_pids"], "4033077" in self.g.window_foreign_pids(verdict)),
                (not crowded, crowded),
            )
            abort = self.g.replay_abort(meta, samples)
            self.assertIsNotNone(abort)
            # at the cut's next sample, 8.5 s after our ranks appeared (recorded sample 59)
            self.assertEqual(abort["sample"], 3)
            self.assertEqual((abort["pid"], abort["gpu"]), (4025995, 0))

    def test_a_visitor_that_arrives_with_our_rank_shares_its_gpu(self) -> None:
        # Arrival in the same sample: no incumbent, both share GPU 0 (as PLACEMENT_RULE alone).
        meta, samples = self.g.read_window(FOREIGN)
        samples = copy.deepcopy(samples[:10])
        visitor = samples[3]["kfd"]["4033077"]
        for sample in samples[1:]:
            sample["kfd"]["4033077"] = visitor
        verdict = self.g.window_verdict(meta, samples)
        self.assertNotIn("4025995", verdict["own"]["kfd_pids"])
        self.assertIn("4025995", self.g.window_foreign_pids(verdict))
        self.assertIn("4033077", self.g.window_foreign_pids(verdict))

    def test_measurement_windows_keep_the_incumbent_rank(self) -> None:
        # PLACEMENT_INCUMBENT_MEASUREMENT_RULE: in a measurement window as in a load window, the visitors are foreign
        # and our ranks, alone on their GPUs in the window's first sample, stay own (until 2026-12-21 a rank that
        # shared its GPU in a measurement window was not own: 305307 foreign, every GPU's rank missing).
        meta, samples = self.g.read_window(VISITOR)
        measure = {**meta, "load": False}
        measure.pop("abort")
        verdict = self.g.window_verdict(measure, samples[3:])
        self.assertEqual(verdict["placement_incumbent_rule"], self.g.PLACEMENT_INCUMBENT_RULE)
        self.assertEqual(verdict["placement_incumbent_measurement_rule"], self.g.PLACEMENT_INCUMBENT_MEASUREMENT_RULE)
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in G5_RANKS.items()})
        self.assertFalse(verdict["admissible"])
        self.assertEqual(self.g.window_foreign_pids(verdict), G5_VISITORS)
        self.assertNotIn("placement-rank-missing", self.kinds(verdict))
        # a load window's verdict states no measurement amendment
        self.assertNotIn("placement_incumbent_measurement_rule", self.g.window_verdict(meta, samples))


if __name__ == "__main__":
    unittest.main()
