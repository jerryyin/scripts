"""PLACEMENT_SATELLITE_RULE: in a measurement window, the small processes of our server that open every GPU (ATOM DEP8's
engine-core and API-server processes, 2 MiB on each of the eight GPUs) are own when the window's drm-vram cross-check
attributes them to one of our processes, so they no longer make our ranks share their GPUs; a visitor still voids the
window.

Fixture atom-dep8-c256-r1-ref-up-measure: campaign dsv41-mi355-c256-1024-vs-vllm-atom, round 0001, request r1-ref-up,
job atom-c256 (ATOM DEP8 C=256, image rocm/atom-dev:nightly_202612050750, Mooncake Store over TCP),
measure/agentic-c256/admission (placement attribution on eight MI355X; window.json as recorded, SHA-256
26b8ea608bb85f7f63c2359aff1630db3414123c3104a5944ef8d12066ffc910; samples.jsonl as recorded 3680 samples, SHA-256
ca17398474298d1e78ff7f76cb984b48c9d2d5391465e5adf035cd48c2c9e522), cut by testing/cut_window_samples.py to samples
0-3 (11:08:25.205Z to 11:08:26.765Z): 25 KFD PIDs in each, the eight DP ranks (about 254 GiB KFD VRAM, one per GPU,
2 MiB peer rows on the other seven) and 17 PIDs at 2 MiB on every GPU; 27 processes of the server's group 350106 with
/dev/kfd open (8 ATOM::DP<N>TP0 ranks, 8 ATOM::EngineCore, 9 python3 API-server processes at about 2.15 MB DRM VRAM,
2 mooncake_client at 44 KiB). Recorded verdict (toolkit 204a7fb6): not admissible, all 25 foreign_at_start,
foreign-vram 235520, foreign-vram-changed 27698, foreign-activity-cu-occupancy 19699, placement-rank-missing 29440;
its cross_check (drm-vram) attributed the 17 small PIDs drm-vram-near to the server's processes.
"""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = HERE / "fixtures/gpu-admission/admission-windows"
ATOM = WINDOWS / "atom-dep8-c256-r1-ref-up-measure"
VLLM_MEASURE = WINDOWS / "vllm-dep8-c1024-r9-c-vllm-measure"
LATE = WINDOWS / "dep8-placement-r1d-R5-measure-late-visitor"
RANKS = {"185971": 0, "185991": 1, "185980": 2, "185946": 3, "185939": 4, "185981": 5, "185947": 6, "185938": 7}
SATELLITES = {"184868", "185374", "185375", "185376", "185378", "185379", "185380", "185381", "185383", "203044",
              "203046", "203051", "203057", "203059", "203061", "203063", "203068"}
SERVER_PGID = 350106
MiB, GiB = 1 << 20, 1 << 30


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def row(gpus, vram: int) -> dict:
    return {str(gpu): {"cu_occupancy": 0, "queues": 0, "sdma_us": 0, "vram": vram} for gpu in gpus}


class PlacementSatelliteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_placement_satellites", HERE / "gpu_admission.py")

    def window(self, directory: Path = ATOM) -> tuple[dict, list[dict]]:
        meta, samples = self.g.read_window(directory)
        return meta, copy.deepcopy(samples)

    def kinds(self, verdict: dict) -> set[str]:
        return {v["kind"] for v in verdict["violations"]}

    def ranks(self, verdict: dict) -> dict:
        return {pid: how for pid, how in verdict["own"]["kfd_pids"].items() if how.startswith("placement:gpu")}

    def satellites(self, verdict: dict) -> set[str]:
        return {pid for pid, how in verdict["own"]["kfd_pids"].items() if how.startswith("placement-satellite:")}

    def test_atom_dep8_is_eight_ranks_and_seventeen_satellites(self) -> None:
        meta, samples = self.window()
        self.assertEqual((meta["attribution"], bool(meta.get("load")), len(samples)), ("placement", False, 4))
        self.assertTrue(all(len(sample["kfd"]) == 25 for sample in samples))
        verdict = self.g.window_verdict(meta, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(self.ranks(verdict), {pid: f"placement:gpu{gpu}" for pid, gpu in RANKS.items()})
        self.assertEqual(self.satellites(verdict), SATELLITES)
        self.assertEqual(verdict["foreign_at_start"], [])
        self.assertEqual(self.g.window_foreign_pids(verdict), [])
        self.assertEqual(verdict["placement_satellite_rule"], self.g.PLACEMENT_SATELLITE_RULE)
        self.assertNotIn("placement_incumbent_rule", verdict)
        # each satellite names the cross-check's attribution: a process of the server's group, none twice
        processes = verdict["own"]["processes"]
        owners = [verdict["own"]["kfd_pids"][pid].rsplit(":", 1)[1] for pid in sorted(SATELLITES)]
        self.assertEqual(len(set(owners)), 17)
        self.assertTrue(all(processes[own]["pgid"] == SERVER_PGID and processes[own]["kfd_open"] for own in owners))
        self.assertEqual({processes[own]["comm"] for own in owners}, {"ATOM::EngineCor", "python3"})
        for pid in SATELLITES:
            label = verdict["own"]["kfd_pids"][pid].removeprefix("placement-satellite:")
            self.assertEqual(verdict["cross_check"]["kfd_pids"][pid], label)

    def test_without_the_amendment_every_pid_is_foreign_as_recorded(self) -> None:
        meta, samples = self.window()
        samples = [self.g._norm_sample(sample) for sample in samples]
        own, violations, _ = self.g._placement(meta, samples)  # no cross-check: PLACEMENT_RULE as before
        self.assertEqual(own, {})
        missing = [v for v in violations if v["kind"] == "placement-rank-missing"]
        self.assertEqual(len(missing), 8 * len(samples))  # recorded: 29440 = 8 x 3680

    def test_a_small_visitor_on_every_gpu_later_is_foreign(self) -> None:
        meta, samples = self.window()
        for sample in samples[2:]:
            sample["kfd"]["999999"] = row(range(8), 2 * MiB)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(self.g.window_foreign_pids(verdict), ["999999"])
        self.assertIn("foreign-appeared", self.kinds(verdict))
        self.assertEqual({v["sample"] for v in verdict["violations"]}, {2, 3})
        self.assertEqual(self.satellites(verdict), SATELLITES)
        self.assertEqual(len(self.ranks(verdict)), 8)  # incumbents of their GPUs
        self.assertNotIn("placement-rank-missing", self.kinds(verdict))

    def test_a_small_visitor_on_every_gpu_from_the_start_is_foreign(self) -> None:
        meta, samples = self.window()
        for sample in samples:
            sample["kfd"]["999999"] = row(range(8), 2 * MiB)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertIn("999999", self.g.window_foreign_pids(verdict))
        self.assertNotIn("999999", verdict["own"]["kfd_pids"])
        self.assertIn("foreign-vram", self.kinds(verdict))

    def test_a_small_visitor_that_displaces_one_of_ours_still_voids_the_window(self) -> None:
        # a lower PID is paired first by the cross-check (one-to-one, largest VRAM then PID first): the visitor takes
        # the slot of one of our small processes, which is then foreign, and its rows make every rank share its GPU
        meta, samples = self.window()
        for sample in samples:
            sample["kfd"]["100"] = row(range(8), 2 * MiB)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        foreign = set(self.g.window_foreign_pids(verdict))
        self.assertEqual(foreign, set(RANKS) | {"203068"})  # the displaced API server, and the ranks it shares with
        self.assertEqual(self.satellites(verdict), SATELLITES - {"203068"} | {"100"})  # 17, never 18
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_a_large_visitor_on_a_ranks_gpu_is_foreign(self) -> None:
        meta, samples = self.window()
        for sample in samples[1:]:
            sample["kfd"]["5555"] = row([2], 40 * GiB)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(self.g.window_foreign_pids(verdict), ["5555"])
        self.assertIn("foreign-vram", self.kinds(verdict))
        self.assertEqual(self.ranks(verdict)["185980"], "placement:gpu2")  # the incumbent of GPU 2
        self.assertEqual(self.satellites(verdict), SATELLITES)
        # the same visitor there from the first sample shares GPU 2 with our rank: the rank is not placed
        for sample in samples:
            sample["kfd"]["5555"] = row([2], 40 * GiB)
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertNotIn("185980", verdict["own"]["kfd_pids"])
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_satellites_beyond_our_kfd_processes_are_counted(self) -> None:
        # our processes with /dev/kfd open fall to 24 in samples 2 and 3 (three API servers closed it): 25 own KFD
        # PIDs are more than our processes, as for every own label
        meta, samples = self.window()
        for sample in samples[1:]:
            for pid in ("353700", "353702", "353707"):
                sample["own"][pid]["kfd_open"] = False
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        self.assertIn("placement-more-owners-than-own-processes", self.kinds(verdict))

    def test_memory_counts_ranks_and_satellites_as_the_servers(self) -> None:
        meta, samples = self.window()
        timeline = self.g.memory_timeline(meta, samples, 288 * GiB)
        self.assertEqual(timeline["attribution"], "placement")
        self.assertEqual(timeline["own_kfd"], {pid: "server" for pid in sorted(set(RANKS) | SATELLITES)})
        self.assertEqual((timeline["large_foreign"], timeline["short_jobs"], timeline["grabs"]), ([], [], []))
        self.assertTrue(all(not r["foreign"] for rows in timeline["series"].values() for r in rows))

    def test_vllm_dep8_and_late_visitor_verdicts_name_no_satellite(self) -> None:
        for directory in (VLLM_MEASURE, LATE):
            meta, samples = self.window(directory)
            verdict = self.g.window_verdict({**meta, "attribution": "placement"}, samples)
            self.assertNotIn("placement_satellite_rule", verdict)
            self.assertEqual(self.satellites(verdict), set())

    def test_load_windows_take_no_satellite(self) -> None:
        meta, samples = self.window()
        samples = [self.g._norm_sample(sample) for sample in samples]
        cross = {pid: "drm-vram-near:1" for pid in samples[0]["kfd"]}
        own, _, _ = self.g._placement({**meta, "load": True}, samples, cross)
        self.assertFalse(any(how.startswith("placement-satellite") for how in own.values()))


if __name__ == "__main__":
    unittest.main()
