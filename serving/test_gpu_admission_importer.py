"""The drm-vram-importer attribution of the toolkit port of gpu_admission.py (serving/gpu_admission.py).

Fixture: the first 37 samples (0.5 s apart) of night 1's vLLM DP2 + UMBP C=256 smoke measurement window
(dsv41-mi355-c64-384 round 0001, r1-ref-serve, jobs/vllm-smoke/run/measure/smoke-agentic-c256/admission). Our
UMBP KV-offload server (umbp_standalone, PID 630971 in our namespace) reads 129.8 GB of DRM VRAM (the two vLLM
workers' KV caches it imported for IPC) while its KFD PID 1217139 holds 2 MiB, then 698 MiB per GPU from sample 34
with SDMA activity. amd-tracking 312e8f30's verdict called that PID foreign (resident-vram-changed,
foreign-activity-sdma); the port's third pass attributes it, and only under the stated conditions.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOW = HERE / "fixtures/gpu-admission/admission-windows/vllm-dp2-umbp-c256-r1-ref-serve-importer"
UMBP_KFD, UMBP_OWN = 1217139, 630971


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ImporterAttributionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_importer", HERE / "gpu_admission.py")
        cls.meta, cls.samples = cls.g.read_window(WINDOW)

    def verdict(self, samples=None, **options):
        return self.g.window_verdict(self.meta, samples if samples is not None else self.samples, **options)

    def test_our_umbp_server_is_ours(self) -> None:
        verdict = self.verdict()
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(verdict["own"]["kfd_pids"][str(UMBP_KFD)], f"drm-vram-importer:{UMBP_OWN}")
        self.assertEqual(verdict["foreign_at_start"], [])

    def test_without_the_passes_after_the_first_it_is_foreign_as_in_the_original(self) -> None:
        verdict = self.verdict(near_slack=0)
        self.assertFalse(verdict["admissible"])
        kinds = {v["kind"] for v in verdict["violations"]}
        self.assertIn("resident-vram-changed", kinds)
        self.assertNotIn(str(UMBP_KFD), verdict["own"]["kfd_pids"])

    def with_kfd(self, pid: int, vram: int) -> list[dict]:
        samples = copy.deepcopy(self.samples)
        for sample in samples:
            sample["kfd"][str(pid)] = {
                g: {"cu_occupancy": 0, "queues": 0, "sdma_us": 0, "vram": vram} for g in ("6", "7")
            }
        return samples

    def test_two_small_candidates_for_one_importer_attribute_none(self) -> None:
        verdict = self.verdict(self.with_kfd(4242, 2097152))
        self.assertNotIn(str(UMBP_KFD), verdict["own"]["kfd_pids"])
        self.assertNotIn("4242", verdict["own"]["kfd_pids"])
        self.assertFalse(verdict["admissible"])

    def test_a_kfd_pid_above_1_gib_is_never_an_importer_candidate(self) -> None:
        samples = copy.deepcopy(self.samples)
        for sample in samples:
            for row in sample["kfd"][str(UMBP_KFD)].values():
                row["vram"] = (1 << 30) + 1
        verdict = self.verdict(samples)
        self.assertNotIn(str(UMBP_KFD), verdict["own"]["kfd_pids"])

    def test_an_excess_beyond_our_vram_is_not_imported_from_us(self) -> None:
        samples = copy.deepcopy(self.samples)
        for sample in samples:
            sample["own"][str(UMBP_OWN)]["drm_vram"] = 10 << 40  # 10 TiB: more than our workers hold
        verdict = self.verdict(samples)
        self.assertNotIn(str(UMBP_KFD), verdict["own"]["kfd_pids"])

    def test_drm_shared_vram_where_recorded_bounds_the_candidate(self) -> None:
        for shared, own in ((129_000_000_000, True), (1_000_000_000, False)):
            with self.subTest(shared=shared):
                samples = copy.deepcopy(self.samples)
                for sample in samples:
                    sample["own"][str(UMBP_OWN)]["drm_shared_vram"] = shared
                verdict = self.verdict(samples)
                self.assertEqual(str(UMBP_KFD) in verdict["own"]["kfd_pids"], own)

    def test_fdinfo_drm_shared_vram_is_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            proc = Path(name)
            for pid, shared in ((11, "129000000 KiB"), (12, None)):
                (proc / str(pid) / "fdinfo").mkdir(parents=True)
                text = "drm-driver:\tamdgpu\ndrm-pdev:\t0000:e5:00.0\ndrm-memory-vram:\t130000000 KiB\n"
                if shared:
                    text += f"drm-shared-vram:\t{shared}\n"
                (proc / str(pid) / "fdinfo" / "5").write_text(text)
            shared_out: dict[int, int] = {}
            held = self.g.drm_vram_per_process([11, 12], proc, shared=shared_out)
        self.assertEqual(held, {11: 130000000 << 10, 12: 130000000 << 10})
        self.assertEqual(shared_out, {11: 129000000 << 10})

    def test_rejudge_window_prints_both_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done = subprocess.run(
                [sys.executable, "-B", str(HERE / "gpu_admission.py"), "rejudge", "--window", str(WINDOW)],
                capture_output=True, text=True, cwd=name,
            )
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout)
        self.assertTrue(summary["admissible"])
        self.assertEqual(summary["own_kfd_pids"][str(UMBP_KFD)], f"drm-vram-importer:{UMBP_OWN}")
        self.assertIsNone(summary["stored"]["admissible"])  # the fixture keeps no verdict.json


if __name__ == "__main__":
    unittest.main()
