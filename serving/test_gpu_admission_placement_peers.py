"""PLACEMENT_RULE's peer-row amendment (toolkit port of gpu_admission.py): vLLM DEP8 workers each hold their rank's
memory on one GPU and 2 MiB on every peer GPU (MoRI / IPC), so no worker is "on exactly one GPU" and amd-tracking
312e8f30's placement aborted every DEP8 start; their DRM fdinfo VRAM counts ~458 GiB of imported peer memory, so
drm-vram cannot match them either. A PID is now placed by its home GPUs (more than 1 GiB), and a load window's small
newcomers (vLLM's 224 short-lived 2 MiB subprocesses) are ours by count.

Fixtures, from r9-c-vllm's kept point r9-c-vllm-c1024 (campaign dsv41-mi355-c64-384 round 0009, vLLM DEP8 C=1024,
recorded with drm-vram attribution; the kept SHA256SUMS 3675cfdb37f30e0afa69385cc7b10877162fc225c732ee32114fcf6c289de5a9):
vllm-dep8-c1024-r9-c-vllm-measure, the measurement window's first 4 samples (8 workers, KFD PIDs 2942880...); and
vllm-dep8-c1024-r9-c-vllm-load, 5 samples of its load window (the pre-window sample 0, sample 44 where the eight
ranks have appeared, 133 where 108 newcomers are present with as many of our processes holding /dev/kfd, and the
last two, at readiness), so its sampler gaps are the cut's; every attribution judges the cut as it judged the
recorded window (tolerable, sampler gaps only).
"""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = HERE / "fixtures/gpu-admission/admission-windows"
MEASURE, LOAD = WINDOWS / "vllm-dep8-c1024-r9-c-vllm-measure", WINDOWS / "vllm-dep8-c1024-r9-c-vllm-load"
# r9-c-trace's traced vLLM DEP8 load (round 0009, placement attribution, rocprofv3 kernel trace): 7 samples, the
# pre-window sample 0, 172-173 and 197-198 where JIT subprocesses exit (sample 173: 113 KFD PIDs, 112 of our
# processes with /dev/kfd open; 198: 20 and 19; each with the sample before) and the last two, at readiness
TRACE_LOAD = WINDOWS / "vllm-dep8-c1024-r9-c-trace-load"
RANKS = {"2942899": 0, "2942897": 1, "2942886": 2, "2942880": 3, "2942898": 4, "2942894": 5, "2942883": 6, "2942887": 7}
GiB = 1 << 30


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PlacementPeerRowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_placement_peers", HERE / "gpu_admission.py")

    def window(self, directory: Path, **meta) -> tuple[dict, list[dict]]:
        recorded, samples = self.g.read_window(directory)
        return {**recorded, "attribution": "placement", **meta}, samples

    def kinds(self, verdict: dict) -> set[str]:
        return {v["kind"] for v in verdict["violations"]}

    def test_dep8_workers_are_one_rank_per_gpu(self) -> None:
        meta, samples = self.window(MEASURE)
        verdict = self.g.window_verdict(meta, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, gpu in RANKS.items()})
        # the workers' own GPUs as DRM fdinfo names them (drm_gpu of each VLLM::Worker_DP process)
        self.assertEqual(sorted(info.get("drm_gpu") for info in samples[0]["own"].values() if info["kfd_open"]),
                         list(range(8)))

    def test_as_recorded_drm_vram_calls_them_foreign_without_the_exporter_pass(self) -> None:
        recorded, samples = self.g.read_window(MEASURE)
        self.assertEqual(recorded["attribution"], "drm-vram")
        # near_slack 0: the first pass alone (no near, importer or exporter pass), as the window was recorded
        verdict = self.g.window_verdict(recorded, samples, near_slack=0)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["own"]["kfd_pids"], {})
        self.assertIn("foreign-vram", self.kinds(verdict))
        # the exporter pass (EXPORTER_RULE, test_gpu_admission_exporter.py) attributes each worker on its GPU
        verdict = self.g.window_verdict(recorded, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(sorted(verdict["own"]["kfd_pids"]), sorted(RANKS))
        self.assertTrue(all(how.startswith("drm-vram-exporter:") for how in verdict["own"]["kfd_pids"].values()))
        # DRM VRAM on the worker's own device is its KFD VRAM plus ~458 GiB of peer memory it maps
        worker = next(i for i in samples[0]["own"].values() if i.get("drm_gpu") == 3)
        excess = max(worker["drm_vram_by_pdev"].values()) - samples[0]["kfd"]["2942880"]["3"]["vram"]
        self.assertGreater(excess, 450 * GiB)

    def test_without_the_amendment_no_worker_is_placed(self) -> None:
        # a peer bound of 0 makes every 2 MiB row a home GPU: amd-tracking 312e8f30's placement
        meta, samples = self.window(MEASURE, placement_peer_max_vram_bytes=0)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["own"]["kfd_pids"], {})
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_a_peer_row_above_the_bound_makes_two_home_gpus(self) -> None:
        meta, samples = self.window(MEASURE)
        samples = copy.deepcopy(samples)
        samples[2]["kfd"]["2942880"]["5"]["vram"] = 2 * GiB  # the GPU-3 worker grows on GPU 5
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertNotIn("2942880", verdict["own"]["kfd_pids"])
        self.assertNotIn("2942894", verdict["own"]["kfd_pids"])  # GPU 5's worker shares its GPU now
        self.assertEqual({v["gpu"] for v in verdict["violations"] if v["kind"] == "placement-rank-missing"}, {3, 5})

    def test_another_tenant_on_a_workers_gpu_is_foreign_and_unplaces_it(self) -> None:
        meta, samples = self.window(MEASURE)
        samples = copy.deepcopy(samples)
        for sample in samples[1:]:
            sample["kfd"]["5555"] = {"2": {"cu_occupancy": 0, "queues": 1, "sdma_us": 0, "vram": 40 * GiB}}
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertIn("5555", self.g.window_foreign_pids(verdict))
        # the worker, alone on GPU 2 in the first sample, is that GPU's incumbent (PLACEMENT_INCUMBENT_MEASUREMENT_RULE)
        self.assertEqual(verdict["own"]["kfd_pids"]["2942886"], "placement:gpu2")
        self.assertNotIn("placement-rank-missing", self.kinds(verdict))
        # a tenant there from the first sample shares the GPU with the worker: the worker is not placed
        for sample in samples:
            sample["kfd"]["5555"] = {"2": {"cu_occupancy": 0, "queues": 1, "sdma_us": 0, "vram": 40 * GiB}}
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertIn("5555", self.g.window_foreign_pids(verdict))
        self.assertNotIn("2942886", verdict["own"]["kfd_pids"])
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_a_small_process_in_a_measurement_window_is_still_foreign(self) -> None:
        # Foreign, never own; doing no compute in one sample it is a no-compute visitor (NO_COMPUTE_VISITOR_RULE) that
        # the window's verdict allows and lists; with GPU time of its own (cu_occupancy) it voids the window.
        meta, samples = self.window(MEASURE)
        for occupancy, admissible in ((0, True), (3, False)):
            cut = copy.deepcopy(samples)
            cut[2]["kfd"]["6666"] = {"4": {"cu_occupancy": occupancy, "queues": 0, "sdma_us": 0,
                                           "vram": 2 * 1024 * 1024}}
            verdict = self.g.window_verdict(meta, cut)
            self.assertEqual(verdict["admissible"], admissible, occupancy)
            self.assertIn("6666", self.g.window_foreign_pids(verdict))
            self.assertNotIn("6666", verdict["own"]["kfd_pids"])
            self.assertIn("foreign-appeared", self.kinds(verdict))
            self.assertEqual(verdict.get("gap_rule", {}).get("allowed_visitors", []), ["6666"] if admissible else [])

    def test_dep8_load_newcomers_are_ours_by_count(self) -> None:
        meta, samples = self.window(LOAD)
        verdict = self.g.window_verdict(meta, samples)
        own = verdict["own"]["kfd_pids"]
        ranks = {pid: how for pid, how in own.items() if how.startswith("placement:gpu")}
        self.assertEqual(ranks, {pid: f"placement:gpu{gpu}" for pid, gpu in RANKS.items()})
        newcomers = [how for how in own.values() if how.startswith("placement-newcomer")]
        self.assertEqual(len(newcomers), len(own) - 8)
        self.assertGreater(len(newcomers), 100)
        self.assertEqual(self.kinds(verdict), {"sampler-gap"})  # the cut's gaps only
        self.assertEqual(self.g.window_foreign_pids(verdict), [])
        self.assertEqual(self.g.load_window_judgement(verdict, samples)["status"], "tolerable")
        self.assertIsNone(self.g.replay_abort(meta, samples))
        # amd-tracking 312e8f30's placement (peer bound 0) aborts this load, as it did r9-c-vllm's runs 1 and 2
        old = {**meta, "placement_peer_max_vram_bytes": 0}
        self.assertIsNotNone(self.g.replay_abort(old, samples))

    def test_newcomers_beyond_our_kfd_processes_are_foreign(self) -> None:
        meta, samples = self.window(LOAD)
        samples = copy.deepcopy(samples)
        crowded = samples[2]  # 116 KFD PIDs, 116 of our processes with /dev/kfd open
        self.assertEqual(len(crowded["kfd"]), sum(1 for i in crowded["own"].values() if i["kfd_open"]))
        crowded["kfd"]["7777"] = {"3": {"cu_occupancy": 0, "queues": 0, "sdma_us": 0, "vram": 2 * 1024 * 1024}}
        verdict = self.g.window_verdict(meta, samples)
        self.assertNotIn("7777", verdict["own"]["kfd_pids"])
        foreign = self.g.window_foreign_pids(verdict)
        self.assertIn("7777", foreign)
        # every PID of that sample lost the count; the GPU-3 rank shares with them and is not placed either
        self.assertGreater(len(foreign), 100)
        self.assertEqual(self.g.load_window_judgement(verdict, samples)["status"], "not-admissible")

    def test_a_subprocess_that_just_closed_kfd_is_still_counted(self) -> None:
        # an exiting subprocess has closed /dev/kfd while its KFD entry lingers one sample: counted by the sample
        # before, the load is tolerable (sampler gaps only) and kept, not retried
        meta, samples = self.window(TRACE_LOAD)
        crowded = [len(s["kfd"]) - sum(1 for i in s["own"].values() if i["kfd_open"]) for s in samples]
        self.assertEqual(sorted(c for c in crowded if c > 0), [1, 1])
        verdict = self.g.window_verdict(meta, samples)
        self.assertEqual(self.kinds(verdict), {"sampler-gap"})
        self.assertEqual(self.g.window_foreign_pids(verdict), [])
        self.assertEqual(self.g.load_window_judgement(verdict, samples)["status"], "tolerable")
        self.assertIsNone(self.g.replay_abort(meta, samples))
        # a KFD PID beyond our processes of both samples is still one too many
        samples = copy.deepcopy(samples)
        samples[1]["kfd"]["7777"] = {"3": {"cu_occupancy": 0, "queues": 0, "sdma_us": 0, "vram": 2 * 1024 * 1024}}
        samples[2]["kfd"]["7777"] = samples[1]["kfd"]["7777"]
        verdict = self.g.window_verdict(meta, samples)
        self.assertNotEqual(self.g.load_window_judgement(verdict, samples)["status"], "tolerable")

    def test_rejudge_with_an_attribution_rederives_every_window(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            point = Path(name) / "point"
            shutil.copytree(LOAD, point / "load-window")
            shutil.copytree(MEASURE, point / "measure" / "agentic-c1024" / "admission")
            meta, samples = self.g.read_window(point / "load-window")
            stored = self.g.window_verdict(meta, samples)  # the stored load verdict, as recorded (drm-vram)
            (point / "load-window" / "verdict.json").write_text(json.dumps(stored))
            recorded = self.g.rejudge_point(point)
            # as recorded (drm-vram): admissible since the exporter pass attributes the workers
            self.assertTrue(recorded["windows"]["agentic-c1024"]["admissible"])
            self.assertNotIn("attribution", recorded)
            placed = self.g.rejudge_point(point, attribution="placement")
            window = placed["windows"]["agentic-c1024"]
            self.assertTrue(window["admissible"], window["violations"][:3])
            self.assertEqual(window["rejudged"]["attribution"], "placement")
            self.assertEqual(window["rejudged"]["recorded_attribution"], "drm-vram")
            self.assertEqual(placed["attribution"], "placement")
            self.assertEqual(placed["load_window"]["from"], "samples")
            self.assertEqual(set(placed["load_window"]["violation_kinds"]), {"sampler-gap"})  # the cut's gaps
            point_verdict = placed["points"]["agentic-c1024"]
            conditions = point_verdict["conditions"]
            self.assertTrue(conditions["no_foreign_process"]["ok"])
            self.assertTrue(conditions["measurement_windows"]["ok"])
            self.assertFalse(conditions["kv_capacity"]["ok"])  # no kv-capacity-check.json in this cut
            with self.assertRaises(ValueError):
                self.g.rejudge_window(point / "load-window", None, "count")


if __name__ == "__main__":
    unittest.main()
