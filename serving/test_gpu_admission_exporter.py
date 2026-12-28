"""drm-vram's exporter pass (EXPORTER_RULE, toolkit port addition) and the vLLM DEP8 layout of a configuration
copied under another name (point_recipe_layout), from the vLLM DEP8 hours of campaign dsv41-mi355-dep8-token-time
round 0001 (requests r1-vllm-hour and r1-vllm-pair, vLLM image @sha256:656af39d..., C=1024, recorded with drm-vram).

Every vLLM DEP8 worker maps its seven peers' exported memory and exports its own, so its DRM fdinfo VRAM counts the
imported buffers (drm_shared_vram) and its KFD VRAM counts its own exported ones: in r1-vllm-pair-a's measurement
sample 2026-12-17T04:10:05.499Z, each worker's KFD VRAM exceeds its DRM VRAM less drm_shared_vram by the same
~120.31 GB on all 8 GPUs (GPU 0: KFD 297465188352, DRM 787847639040, shared 610690662400), and the relative, near
and importer passes called all eight workers foreign (rejudge: no_foreign_process failed, naming the job's own 8
worker PIDs). Fixtures (testing/cut_window_samples.py of the kept points' measurement windows):
vllm-dep8-c1024-r1-vllm-pair-a-measure-exporter, samples 2999-3001 of a's window (3000 is the quoted one); and
vllm-dep8-c1024-r1-vllm-pair-b-measure-gap, samples 2475-2478 of b's window: the 2.078 s sampler gap at
05:39:32.206Z across which our own workers' VRAM grew on GPUs 2 and 3, and the 1.082 s gap after it.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = HERE / "fixtures/gpu-admission/admission-windows"
PAIR_A = WINDOWS / "vllm-dep8-c1024-r1-vllm-pair-a-measure-exporter"
PAIR_B_GAP = WINDOWS / "vllm-dep8-c1024-r1-vllm-pair-b-measure-gap"
KV_TABLE = HERE / "config/kv-capacity/deepseek-v4.1-flash.json"
# a's KFD PID of each GPU's worker (lease-status-during.txt's only PIDs in a's window) and its own process (drm_gpu)
A_RANKS = {"2439200": (0, 3481911), "2439184": (1, 3481895), "2439194": (2, 3481905), "2439199": (3, 3481910),
           "2439192": (4, 3481903), "2439185": (5, 3481896), "2439193": (6, 3481904), "2439183": (7, 3481894)}
GB = 10**9


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ExporterPassTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_exporter", HERE / "gpu_admission.py")

    def kinds(self, verdict: dict) -> set[str]:
        return {v["kind"] for v in verdict["violations"]}

    def test_the_quoted_sample(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        self.assertEqual(meta.get("attribution", "drm-vram"), "drm-vram")
        sample = samples[1]
        self.assertEqual(sample["utc"], "2026-12-17T04:10:05.498569Z")
        gpu0 = sample["own"]["3481911"]
        self.assertEqual((sample["kfd"]["2439200"]["0"]["vram"], gpu0["drm_vram"], gpu0["drm_shared_vram"]),
                         (297465188352, 787847639040, 610690662400))
        for pid, (gpu, own) in A_RANKS.items():
            info = sample["own"][str(own)]
            kfd = sample["kfd"][pid][str(gpu)]["vram"]
            self.assertEqual(info["drm_gpu"], gpu)
            excess = kfd - (info["drm_vram"] - info["drm_shared_vram"])
            self.assertTrue(120.2 * GB < excess < 120.4 * GB, (pid, excess))  # the same ~120.31 GB on every GPU
            self.assertLessEqual(kfd, info["drm_vram"])

    def test_without_the_exporter_pass_the_workers_are_foreign(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        verdict = self.g.window_verdict(meta, samples, near_slack=0)  # the first pass alone
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["own"]["kfd_pids"], {})
        self.assertEqual(self.g.window_foreign_pids(verdict), sorted(A_RANKS, key=lambda p: (len(p), p)))
        self.assertIn("foreign-vram", self.kinds(verdict))

    def test_drm_vram_attributes_each_worker_on_its_gpu(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        verdict = self.g.window_verdict(meta, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(verdict["own"]["kfd_pids"],
                         {pid: f"drm-vram-exporter:{own}" for pid, (_, own) in sorted(A_RANKS.items())})
        self.assertEqual(verdict["exporter_rule"], self.g.EXPORTER_RULE)
        self.assertEqual(self.g.window_foreign_pids(verdict), [])

    def test_placement_and_its_cross_check_are_unchanged(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        verdict = self.g.window_verdict({**meta, "attribution": "placement"}, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"][:3])
        self.assertEqual(verdict["own"]["kfd_pids"], {pid: f"placement:gpu{gpu}" for pid, (gpu, _) in A_RANKS.items()})
        self.assertNotIn("exporter_rule", verdict)  # only a verdict that attributes by the pass states it
        # the cross-check is drm-vram's first three passes, as before the exporter pass, so a placement verdict
        # (every TokenSpeed DEP8 hour's) keeps its bytes
        self.assertFalse(verdict["cross_check"]["admissible"])
        self.assertEqual(verdict["cross_check"]["kfd_pids"], {})
        self.assertEqual(verdict["cross_check"]["kfd_pids"],
                         self.g.window_verdict(meta, samples, exporters=False)["own"]["kfd_pids"])

    def test_a_second_process_on_a_workers_gpu_is_foreign_and_unpairs_it(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        samples = copy.deepcopy(samples)
        for sample in samples:  # another tenant on GPU 0 holding as much as the GPU-0 worker
            sample["kfd"]["5555"] = {"0": dict(sample["kfd"]["2439200"]["0"], cu_occupancy=0)}
        verdict = self.g.window_verdict(meta, samples)
        self.assertFalse(verdict["admissible"])
        foreign = self.g.window_foreign_pids(verdict)
        self.assertIn("5555", foreign)
        self.assertIn("2439200", foreign)  # two candidates on GPU 0: neither is attributed
        self.assertNotIn("2439184", foreign)  # the other GPUs keep theirs

    def test_a_worker_outside_its_band_is_foreign(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        samples = copy.deepcopy(samples)
        for sample in samples:
            info = sample["own"]["3481911"]
            # GPU 0's KFD VRAM below DRM - shared (an own exported share cannot explain it), or above DRM
            low = info["drm_vram"] - info["drm_shared_vram"] - GB
            sample["kfd"]["2439200"]["0"]["vram"] = low
        verdict = self.g.window_verdict(meta, samples)
        self.assertIn("2439200", self.g.window_foreign_pids(verdict))
        samples = copy.deepcopy(samples)
        for sample in samples:
            # 30 GB above DRM: beyond the relative pass's 2 % of every worker's DRM VRAM as well
            sample["kfd"]["2439200"]["0"]["vram"] = sample["own"]["3481911"]["drm_vram"] + 30 * GB
        self.assertIn("2439200", self.g.window_foreign_pids(self.g.window_verdict(meta, samples)))

    def test_a_pid_with_two_home_gpus_is_no_candidate(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        samples = copy.deepcopy(samples)
        for sample in samples:
            sample["kfd"]["2439200"]["1"]["vram"] = 2 * GB  # the GPU-0 worker grows a home on GPU 1
        verdict = self.g.window_verdict(meta, samples)
        self.assertIn("2439200", self.g.window_foreign_pids(verdict))
        self.assertNotIn("2439184", self.g.window_foreign_pids(verdict))

    def test_without_a_recorded_drm_gpu_or_shared_vram_there_is_no_exporter(self) -> None:
        meta, samples = self.g.read_window(PAIR_A)
        for field in ("drm_gpu", "drm_shared_vram"):
            with self.subTest(field=field):
                cut = copy.deepcopy(samples)
                for sample in cut:
                    sample["own"]["3481911"].pop(field)
                foreign = self.g.window_foreign_pids(self.g.window_verdict(meta, cut))
                self.assertEqual(foreign, ["2439200"])

    def test_pair_b_own_memory_across_its_gap_is_recorded_not_required(self) -> None:
        # Our own workers' VRAM grew across the 2.078 s gap (GPU 2 +176160768 B, GPU 3 +163577856 B); the process set
        # did not change and no foreign PID is in any sample. Void under the old condition (3); since the user's
        # amendment of 2026-12-26 (only other users' processes void a window) the growth is recorded, and the cut
        # (3.66 s, its gaps 3.16 s of it) fails only the gap limit of 1 % of the window.
        meta, samples = self.g.read_window(PAIR_B_GAP)
        for attribution in ("drm-vram", "placement"):
            with self.subTest(attribution=attribution):
                verdict = self.g.window_verdict({**meta, "attribution": attribution}, samples)
                self.assertEqual(self.kinds(verdict), {"sampler-gap"})
                rule = verdict["gap_rule"]
                self.assertEqual(rule["failed"], ["gap_fraction"])
                self.assertTrue(rule["conditions"]["no_foreign_at_start"]["ok"])
                self.assertTrue(rule["conditions"]["no_foreign_in_samples"]["ok"])
                self.assertEqual(rule["conditions"]["process_set_across_gaps"]["changed_at"], [])
                memory = rule["conditions"]["own_memory_across_gaps"]
                self.assertEqual((memory["ok"], memory["required"]), (True, False))
                self.assertEqual(memory["changed_at"], ["2026-12-17T05:39:32.205823Z"])
                first, second = rule["gaps"]
                self.assertEqual((first["start_utc"], first["gap_s"]), ("2026-12-17T05:39:32.205823Z", 2.078))
                grew = {gpu: first["after"]["own_vram"][gpu] - first["before"]["own_vram"][gpu]
                        for gpu in first["before"]["own_vram"]}
                self.assertEqual({gpu: d for gpu, d in grew.items() if d}, {"2": 176160768, "3": 163577856})
                self.assertEqual(second["before"]["own_vram"], second["after"]["own_vram"])


class RecipeLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_exporter_kv", HERE / "gpu_admission.py")
        cls.table = json.loads(KV_TABLE.read_text(encoding="utf-8"))

    def point(self, root: Path, config: str, server_env: dict) -> Path:
        point = root / "point"
        point.mkdir()
        (point / "a.job.emit.json").write_text(json.dumps({
            "config": f"/cfg/{config}.json",
            "recipe": "/tk/serving/recipes/deepseek-v4.1-flash/vllm-dspark5-dep8.sh",
            "server_env": {"MODEL_PATH": "/models/m", "SERVER_HOST": "127.0.0.1", "SERVER_PORT": "26380",
                           **server_env},
        }))
        (point / "server-capacity.json").write_text(json.dumps({"attention_dp": 8, "vllm_available_kv_gib": [
            {"gib": 163.76, "rank": "Worker_DP0_EP0", "log": "server.stdout.log"}]}))
        return point

    def test_the_rev_copy_of_the_vllm_dep8_configuration_finds_its_layout(self) -> None:
        # r1-vllm-pair-b's server_env: the configuration's recipe_env with the job's --recipe-env overrides
        env = {"RECIPE_CONC": "1024", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51", "RECIPE_STATE_DIR": "/s/dep8-c1024",
               "RECIPE_STEP_RECORD": "on"}
        stored = {"status": "no-expected-value", "reason": "layout None not in the kv-capacity table", "layout": None,
                  "start_method": "unguarded", "tokenspeed_commit": "b6949c1e0b54c1a04f402c45fd9c7c79026463fe"}
        with tempfile.TemporaryDirectory() as name:
            point = self.point(Path(name), "agentic-vllm-dep8-c1024-rev23f152f6", env)
            self.assertEqual(self.g.point_layout(point, warn=False), "agentic-vllm-dep8-c1024-rev23f152f6")
            self.assertEqual(self.g.point_recipe_layout(point, self.table), ("agentic-vllm-dep8-c1024", "a.job.emit.json"))
            check = self.g.recheck_kv(point, stored, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["layout"], check["expected_gib"]),
                             ("match", "agentic-vllm-dep8-c1024", 163.76))
            self.assertEqual(check["rechecked"]["layout_from"],
                             "emit record's recipe and recipe_env (a.job.emit.json, kv_layout)")

    def test_each_field_uses_its_first_readable_record_unless_emit_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            point = self.point(Path(name), "agentic-vllm-dep8-c1024", {"RECIPE_CONC": "3"})
            (point / "0.emit.json").write_text("{")
            (point / "1.emit.json").write_text("[]")
            fallback = point / "emit.json"
            fallback.write_text(json.dumps({"engine": "vllm", "config": "/cfg/other.json"}))
            self.assertEqual(self.g.point_engine(point), "vllm")
            self.assertEqual(self.g.point_layout_source(point), ("agentic-vllm-dep8-c1024", "a.job.emit.json"))
            self.assertEqual(self.g.point_served_env(point),
                             (None, "a.job.emit.json: its emitted job (none named) is not kept in the point"))
            self.assertEqual(self.g.point_layout_source(point, fallback), ("other", f"--emit {fallback}"))
            self.assertIsNone(self.g.point_engine(point, point / "a.job.emit.json"))
            self.assertEqual(self.g.point_layout_source(point, point / "0.emit.json"), (None, None))

    def test_another_variant_finds_no_layout(self) -> None:
        env = {"RECIPE_CONC": "512", "RECIPE_SYNTHETIC_ACCEPTANCE": "3.51"}
        with tempfile.TemporaryDirectory() as name:
            point = self.point(Path(name), "agentic-vllm-dep8-c512-copy", env)
            self.assertEqual(self.g.point_recipe_layout(point, self.table), (None, None))
            check = self.g.recheck_kv(point, {"start_method": "unguarded"}, self.table, KV_TABLE)
            self.assertEqual(check["status"], "no-expected-value")
            self.assertEqual(check["rechecked"]["layout_from"], "emitted job's config stem (a.job.emit.json)")

    def test_a_configuration_stem_in_the_table_is_used_as_before(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            point = self.point(Path(name), "agentic-vllm-dep8-c1024", {"RECIPE_CONC": "3"})
            check = self.g.recheck_kv(point, {"start_method": "unguarded"}, self.table, KV_TABLE)
            self.assertEqual((check["status"], check["rechecked"]["layout_from"]),
                             ("match", "emitted job's config stem (a.job.emit.json)"))


if __name__ == "__main__":
    unittest.main()
