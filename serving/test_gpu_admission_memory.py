"""gpu_admission.memory_timeline (``window memory``): roles, free memory, grabs and short foreign jobs."""
# Toolkit port (jerryyin/scripts serving/) of lightseekorg/amd-tracking apps/shared/tests/test_gpu_admission_memory.py at
# 312e8f3099daeebd3105280acee3369d1f104b16: the tests of serving/gpu_admission.py, its fixtures in
# serving/fixtures/gpu-admission/.


from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SHARED_DIR = Path(__file__).resolve().parent  # serving/: gpu_admission.py
GiB = 1 << 30
TOTAL = 288 * GiB


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sample(t: float, holder: int, server: int, foreign: dict[int, tuple[int, bool]]) -> dict:
    """GPU 5: holder KFD PID 900 (own 10, pgid 2), server KFD PID 901 (own 20, pgid 1), foreign PIDs."""
    kfd = {}
    own = {10: {"comm": "python3", "drm_vram": holder, "kfd_open": True, "pgid": 2}}
    if holder:
        kfd[900] = {5: {"vram": holder, "cu_occupancy": 0, "queues": 0, "sdma_us": 0}}
    if server:
        kfd[901] = {5: {"vram": server, "cu_occupancy": 0, "queues": 0, "sdma_us": 0}}
        own[20] = {"comm": "tokenspeed::sch", "drm_vram": server, "kfd_open": True, "pgid": 1}
    for pid, (vram, active) in foreign.items():
        kfd[pid] = {
            5: {"vram": vram, "cu_occupancy": 4 if active else 0, "queues": 0, "sdma_us": 0}
        }
    return {"t": 1000.0 + t, "utc": "x", "busy": {5: 0}, "kfd": kfd, "own": own}


META = {"gpu_ids": [5], "own_pgids": [1, 2], "match_tolerance": 0.02}


class MemoryTimelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def test_grab_after_the_holder_yields_and_a_short_job(self) -> None:
        samples = [
            sample(0.0, 286 * GiB, 0, {}),  # hold: 2 GiB free
            sample(0.5, 47 * GiB, 0, {}),  # busy: 241 free
            sample(1.0, 47 * GiB, 0, {77: (2 * GiB, True)}),  # a short active job
            sample(1.5, 0, 123 * GiB, {}),  # weights in, holder at 0
            sample(2.0, 0, 123 * GiB, {88: (140 * GiB, False)}),  # a tenant takes 140 of 165
        ]
        timeline = self.admission.memory_timeline(META, samples, TOTAL)
        rows = timeline["series"]["5"]
        self.assertEqual([round(r["free"] / GiB) for r in rows], [2, 241, 239, 165, 25])
        self.assertEqual(rows[1]["holder"], 47 * GiB)
        self.assertEqual(rows[3]["server"], 123 * GiB)
        self.assertEqual(timeline["own_kfd"], {"900": "holder", "901": "server"})
        (grab,) = timeline["grabs"]
        self.assertEqual(
            (grab["pid"], grab["free_before_gib"], grab["grab_gib"], grab["s_since_free_rose"]),
            (88, 165.0, 140.0, 1.5),
        )
        self.assertEqual([s["pid"] for s in timeline["short_jobs"]], [77])
        self.assertTrue(timeline["short_jobs"][0]["active"])
        self.assertEqual([s["pid"] for s in timeline["large_foreign"]], [88])
        self.assertEqual(timeline["server"][5]["largest_rise_gib"], 123.0)
        self.assertIn("grab", self.admission.render_memory(timeline, every=0))

    def test_a_grab_that_leaves_no_free_memory_is_still_timed(self) -> None:
        # The tenant takes 36 of 38 GiB: free falls to 2 GiB in the grab's own sample; the time since the
        # free memory rose is measured up to the sample before (here 2.0 - 0.5 s).
        samples = [
            sample(0.0, 286 * GiB, 0, {}),
            sample(0.5, 250 * GiB, 0, {}),  # 38 GiB free
            sample(1.0, 250 * GiB, 0, {}),
            sample(2.0, 250 * GiB, 0, {99: (36 * GiB, True)}),
            sample(2.5, 250 * GiB, 0, {99: (36 * GiB, True)}),
        ]
        timeline = self.admission.memory_timeline(META, samples, TOTAL)
        (grab,) = timeline["grabs"]
        self.assertEqual((grab["free_before_gib"], grab["grab_gib"]), (38.0, 36.0))
        self.assertEqual(grab["s_since_free_rose"], 1.5)
        self.assertEqual(grab["fraction_of_free"], round(36 / 38, 3))
        self.assertEqual(grab["holder_gib"], 250.0)

    def test_foreign_starts_groups_a_tenant_job_by_its_first_sample(self) -> None:
        samples = [
            sample(0.0, 286 * GiB, 0, {}),
            sample(0.5, 47 * GiB, 0, {77: (1 * GiB, True)}),
            sample(1.0, 47 * GiB, 0, {77: (1 * GiB, True), 78: (1 * GiB, False)}),
            sample(1.5, 47 * GiB, 0, {}),
            sample(5.0, 47 * GiB, 0, {79: (2 * GiB, True)}),
        ]
        timeline = self.admission.memory_timeline(META, samples, TOTAL)
        lines = self.admission.render_foreign_starts(timeline).splitlines()
        self.assertTrue(lines[0].startswith("3 foreign PID-GPU pairs (3 short) in 2 starts"))
        self.assertEqual(lines[2].split(), ["0.5", "1.0", "-", "-", "5", "77-78(2)", "1.0", "1/2"])
        self.assertEqual(lines[3].split(), ["5.0", "5.0", "-", "-", "5", "79", "2.0", "1/1"])
        timeline["start_utc"] = "2026-12-20T23:26:39.995927Z"
        self.assertIn("23:26:40.49Z", self.admission.render_foreign_starts(timeline))

    def test_placement_window_counts_our_ranks_as_the_servers(self) -> None:
        # A PID-namespaced container: the ranks' KFD host PIDs (774450, 774451) match no own process's DRM VRAM,
        # each is alone on its GPU from the first sample; a visitor opens both GPUs later (r1-lease-c S7 run 2).
        def placed(t: float, visitors: bool) -> dict:
            kfd = {
                774450: {0: {"vram": 267 * GiB, "cu_occupancy": 30, "queues": 0, "sdma_us": 0}},
                774451: {1: {"vram": 267 * GiB, "cu_occupancy": 30, "queues": 0, "sdma_us": 0}},
            }
            if visitors:
                kfd[1020557] = {0: {"vram": GiB // 2, "cu_occupancy": 4, "queues": 0, "sdma_us": 0}}
                kfd[1020558] = {1: {"vram": GiB // 2, "cu_occupancy": 4, "queues": 0, "sdma_us": 0}}
            own = {
                pid: {"comm": "python3", "drm_vram": 57344, "kfd_open": True, "pgid": 1} for pid in (20, 21, 22)
            }
            return {"t": 1000.0 + t, "utc": "x", "busy": {0: 0, 1: 0}, "kfd": kfd, "own": own}

        samples = [placed(0.0, False), placed(0.5, False), placed(1.0, True), placed(1.5, False)]
        meta = {"gpu_ids": [0, 1], "gpu_count": 2, "own_pgids": [1], "match_tolerance": 0.02}
        before = self.admission.memory_timeline(meta, samples, TOTAL)  # drm-vram: unchanged
        self.assertEqual(before["own_kfd"], {})
        self.assertNotIn("attribution", before)
        self.assertEqual([j["pid"] for j in before["large_foreign"]], [774450, 774451])
        timeline = self.admission.memory_timeline({**meta, "attribution": "placement"}, samples, TOTAL)
        self.assertEqual(timeline["attribution"], "placement")
        self.assertEqual(timeline["placement_rule"], self.admission.MEMORY_PLACEMENT_RULE)
        self.assertEqual(timeline["own_kfd"], {"774450": "server", "774451": "server"})
        self.assertEqual(timeline["large_foreign"], [])
        self.assertEqual([j["pid"] for j in timeline["short_jobs"]], [1020557, 1020558])
        self.assertEqual(timeline["series"]["0"][0]["server"], 267 * GiB)
        self.assertEqual(timeline["server"][1]["server_max_gib"], 267.0)
        lines = self.admission.render_foreign_starts(timeline).splitlines()
        self.assertTrue(lines[0].startswith("2 foreign PID-GPU pairs (2 short) in 1 starts"))
        self.assertEqual(lines[2].split()[:6], ["1.0", "1.0", "-", "-", "0,1", "1020557-1020558(2)"])

    def test_cli_reads_a_recorded_window(self) -> None:
        samples = [
            sample(0.0, 286 * GiB, 0, {}),
            sample(0.5, 47 * GiB, 0, {}),
            sample(1.0, 47 * GiB, 0, {88: (200 * GiB, False)}),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "load-window"
            out.mkdir()
            (out / "window.json").write_text(json.dumps(META), encoding="utf-8")
            (out / "samples.jsonl").write_text(
                "".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8"
            )
            script = str(SHARED_DIR / "gpu_admission.py")
            base = [sys.executable, script, "window", "memory", "--out", str(out)]
            done = subprocess.run(
                [*base, "--vram-total", str(TOTAL), "--no-series"],
                capture_output=True,
                text=True,
                check=True,
            )
            (line,) = done.stdout.splitlines()
            result = json.loads(line)
            self.assertNotIn("series", result)
            self.assertEqual(result["window"], str(out))
            self.assertEqual([(g["pid"], g["grab_gib"]) for g in result["grabs"]], [(88, 200.0)])
            text = subprocess.run(
                [*base, "--vram-total", str(TOTAL), "--text", "--every", "0"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn(f"== {out}", text)
            self.assertIn("88:200.0", text)


class NoComputeVisitorTest(unittest.TestCase):
    """no_compute_visitors (window memory --no-compute-visitors, NO_COMPUTE_VISITOR_RULE)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission_ncv", SHARED_DIR / "gpu_admission.py")

    def window(self, visitor_active=False, server_after=123 * GiB, last=3.0):
        meta = dict(META, max_gap_s=1.0)
        s = [sample(0.5 * i, 0, 123 * GiB, {}) for i in range(4)]
        t = 2.0
        while t <= last:
            s.append(sample(t, 0, 123 * GiB, {77: (GiB // 2, visitor_active)}))
            t += 0.5
        s += [sample(t + 0.5 * i, 0, server_after, {}) for i in range(4)]
        return meta, s

    def test_a_brief_visitor_without_compute_is_admissible(self) -> None:
        res = self.admission.no_compute_visitors(*self.window())
        self.assertFalse(res["window_verdict_admissible"])
        self.assertTrue(res["admissible"])
        (v,) = res["visitors"]
        self.assertEqual((v["pid"], v["gpu"], v["max_cu_occupancy"], v["sdma_change_us"]), (77, 5, 0, 0))
        self.assertTrue(all(v["checks"].values()))
        self.assertEqual(v["server_vram_before"], v["server_vram_after"])

    def test_compute_memory_change_or_a_long_visit_voids(self) -> None:
        self.assertFalse(self.admission.no_compute_visitors(*self.window(visitor_active=True))["admissible"])
        self.assertFalse(self.admission.no_compute_visitors(*self.window(server_after=124 * GiB))["admissible"])
        self.assertFalse(self.admission.no_compute_visitors(*self.window(last=40.0))["admissible"])
        self.assertTrue(self.admission.no_compute_visitors(*self.window(last=40.0), max_visit_s=60.0)["admissible"])


if __name__ == "__main__":
    unittest.main()
