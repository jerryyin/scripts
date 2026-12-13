"""drm-vram's drop rule and the KFD reap lag (toolkit port of gpu_admission.py): an exited rank's KFD entry outlives its
process until the driver reaps it, by more than one 0.5 s sample. r5-trace's EP8 Gluon Petit layer bench (campaign
dsv41-mi355-dep8-top3 round 0005; petit_layer.py under torchrun, eight ranks on GPUs 0-7, one admission window a run)
judged 7 of its 129 windows not admissible (232 violations: foreign-appeared, foreign-vram, foreign-activity-*): the
eight ranks' KFD PIDs, attributed drm-vram-near (their DRM fdinfo VRAM counts 2-3 GiB of peer memory they import, so
only an early sample matches within 1 GiB), were all present in the window's next-to-last sample while the ranks had
left /proc or closed /dev/kfd in it and one or more in the sample before, so the count of "this sample and the one
before" was 5-7 < 8 and the drop rule took every attribution. The count now takes the own processes of the samples up
to KFD_REAP_LAG_S (5 s) before.

Fixture ep8-petit-layer-r5-trace-L9-f12: window petit-rep1-L9-f12 of r5-trace's lease E1 (window.json as recorded;
samples.jsonl SHA-256 6fe5114bbf09c51cdb4cf5145d945b96c90bbf6a18866a49a2b0879f2f754897, 20 samples), cut by
testing/cut_window_samples.py to samples 0 (the pre-window sample, empty), 6 (the ranks' first VRAM: KFD 1.4 GiB, DRM
1.0 GiB, the drm-vram-near match), 16 (eight ranks), 17 (seven: one has exited), 18 (KFD still lists the eight, no
rank holds /dev/kfd) and 19 (KFD empty). Its sampler gaps are the cut's (the judged meta's max_gap_s covers them).
"""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = HERE / "fixtures/gpu-admission/admission-windows/ep8-petit-layer-r5-trace-L9-f12"
KFD = [str(pid) for pid in range(3215391, 3215399)]  # the eight ranks' KFD PIDs (host PID namespace)
GiB = 1 << 30


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReapLagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_reap_lag", HERE / "gpu_admission.py")

    def window(self) -> tuple[dict, list[dict]]:
        meta, samples = self.g.read_window(WINDOW)
        return {**meta, "max_gap_s": 10.0}, samples  # the cut's gaps are not the recorded window's

    def kinds(self, verdict: dict) -> set[str]:
        return {v["kind"] for v in verdict["violations"]}

    def test_the_cut_is_the_recorded_window(self) -> None:
        meta, samples = self.g.read_window(WINDOW)
        self.assertEqual([s["utc"][11:] for s in samples], ["08:56:09.173567Z", "08:56:12.183395Z", "08:56:17.183387Z",
                                                            "08:56:17.683365Z", "08:56:18.183393Z", "08:56:18.583723Z"])
        self.assertEqual(meta["own_pgids"], [3416229])
        self.assertEqual([sorted(s["kfd"]) for s in samples], [[], KFD, KFD, KFD, KFD, []])
        holders = [sum(1 for i in s["own"].values() if i["kfd_open"] and i["drm_vram"] >= 1 << 20) for s in samples]
        self.assertEqual(holders, [0, 8, 8, 7, 0, 0])

    def test_the_ranks_are_the_jobs_own(self) -> None:
        verdict = self.g.window_verdict(*self.window())
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        own = verdict["own"]["kfd_pids"]
        self.assertEqual(sorted(own), KFD)
        self.assertTrue(all(label.startswith("drm-vram-near:") for label in own.values()), own)

    def test_the_count_of_one_sample_before_called_them_foreign(self) -> None:
        meta, samples = self.window()
        normed = [self.g._norm_sample(s) for s in samples]
        self.assertEqual(self.g.own_counts(normed, self.g.OWN_MIN_DRM_VRAM_BYTES), [0, 8, 8, 8, 7, 0])
        self.assertEqual(self.g.own_counts(normed, self.g.OWN_MIN_DRM_VRAM_BYTES, self.g.KFD_REAP_LAG_S),
                         [0, 8, 8, 8, 8, 8])
        lag = self.g.KFD_REAP_LAG_S
        try:
            self.g.KFD_REAP_LAG_S = None  # the rule before: this sample and the one before
            verdict = self.g.window_verdict(meta, samples)
        finally:
            self.g.KFD_REAP_LAG_S = lag
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["own"]["kfd_pids"], {})
        self.assertEqual(self.kinds(verdict), {"foreign-appeared", "foreign-vram", "foreign-activity-sdma",
                                               "foreign-activity-cu-occupancy"})

    def test_a_foreign_process_beside_the_ranks_still_fails(self) -> None:
        meta, samples = self.window()
        samples = copy.deepcopy(samples)
        for sample in samples[2:5]:  # appears with 2 GiB on GPU 3 while the ranks run and exit; no own process
            sample["kfd"]["4000001"] = {"3": {"cu_occupancy": 0, "queues": 1, "sdma_us": 0, "vram": 2 * GiB}}
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(sorted(verdict["own"]["kfd_pids"]), KFD)
        self.assertEqual({str(v["pid"]) for v in verdict["violations"]}, {"4000001"})
        self.assertIn("foreign-appeared", self.kinds(verdict))

    def test_an_entry_outliving_the_lag_is_foreign(self) -> None:
        meta, samples = self.window()
        samples = copy.deepcopy(samples)
        late = copy.deepcopy(samples[4])  # the eight KFD entries, no rank holding /dev/kfd, 6 s later
        late["t"] = float(late["t"]) + 6.0
        late["utc"] = "2026-12-13T08:56:24.183393Z"
        samples[5]["t"] = float(late["t"]) + 0.4
        samples[5]["utc"] = "2026-12-13T08:56:24.583723Z"
        samples.insert(5, late)
        normed = [self.g._norm_sample(s) for s in samples]
        self.assertEqual(self.g.own_counts(normed, self.g.OWN_MIN_DRM_VRAM_BYTES, self.g.KFD_REAP_LAG_S)[5], 0)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["own"]["kfd_pids"], {})


if __name__ == "__main__":
    unittest.main()
