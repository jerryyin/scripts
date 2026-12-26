# Toolkit port (jerryyin/scripts serving/) of lightseekorg/amd-tracking apps/shared/tests/test_gpu_admission.py at
# 312e8f3099daeebd3105280acee3369d1f104b16: the tests of serving/gpu_admission.py, its fixtures in
# serving/fixtures/gpu-admission/.
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

SHARED_DIR = Path(__file__).resolve().parent  # serving/: gpu_admission.py


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class GpuAdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def create_topology(self, root: Path) -> tuple[Path, list[int]]:
        topology = root / "topology"
        topology.mkdir()
        gpu_ids = []
        for ordinal in range(8):
            gpu_id = 1000 + ordinal
            gpu_ids.append(gpu_id)
            node = topology / str(ordinal + 2)
            node.mkdir()
            (node / "gpu_id").write_text(f"{gpu_id}\n", encoding="utf-8")
            (node / "properties").write_text(
                f"location_id {ordinal * 4096}\ndrm_render_minor {128 + ordinal}\n",
                encoding="utf-8",
            )
        return topology, gpu_ids

    def test_observation_tracks_queues_and_vram_per_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology, gpu_ids = self.create_topology(root)
            processes = root / "processes"
            proc = root / "proc"
            queue_owner = processes / "71"
            (queue_owner / "queues/0").mkdir(parents=True)
            (queue_owner / "queues/0/gpuid").write_text(f"{gpu_ids[0]}\n", encoding="utf-8")
            vram_owner = processes / "72"
            vram_owner.mkdir(parents=True)
            (vram_owner / f"vram_{gpu_ids[3]}").write_text("4096\n", encoding="utf-8")
            for pid, name in ((71, "queue-server"), (72, "vram-server")):
                process = proc / str(pid)
                process.mkdir(parents=True)
                (process / "comm").write_text(f"{name}\n", encoding="utf-8")

            lower = self.admission.observe_gpu_set(topology, processes, proc, 8, [0, 1, 2, 3])
            upper = self.admission.observe_gpu_set(topology, processes, proc, 8, [4, 5, 6, 7])

            self.assertEqual(lower["status"], "busy")
            self.assertEqual(lower["owners"][0], [{"pid": 71, "name": "queue-server"}])
            self.assertEqual(lower["owners"][3], [{"pid": 72, "name": "vram-server"}])
            self.assertEqual(upper, {"status": "idle", "gpu_ids": [4, 5, 6, 7], "owners": {}})

    def test_small_vram_owners_are_recorded_but_do_not_block_when_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology, gpu_ids = self.create_topology(root)
            processes = root / "processes"
            proc = root / "proc"
            limit = 1 << 30
            # 81: another tenant's monitor, queues and ~494 MiB on GPUs 0-3.
            # 82: a large server, 90 GB on GPU 2 only.
            # 83: queues only (no VRAM file) on GPU 1.
            # 84: exactly at the limit on GPU 3, a little on GPU 0.
            monitor = processes / "81"
            for ordinal in range(4):
                (monitor / f"queues/{ordinal}").mkdir(parents=True)
                (monitor / f"queues/{ordinal}/gpuid").write_text(
                    f"{gpu_ids[ordinal]}\n", encoding="utf-8"
                )
                (monitor / f"vram_{gpu_ids[ordinal]}").write_text(
                    f"{494 << 20}\n", encoding="utf-8"
                )
            large = processes / "82"
            large.mkdir(parents=True)
            (large / f"vram_{gpu_ids[2]}").write_text(f"{90 * 10**9}\n", encoding="utf-8")
            queues_only = processes / "83"
            (queues_only / "queues/0").mkdir(parents=True)
            (queues_only / "queues/0/gpuid").write_text(f"{gpu_ids[1]}\n", encoding="utf-8")
            boundary = processes / "84"
            boundary.mkdir(parents=True)
            (boundary / f"vram_{gpu_ids[3]}").write_text(f"{limit}\n", encoding="utf-8")
            (boundary / f"vram_{gpu_ids[0]}").write_text("4096\n", encoding="utf-8")
            for pid in (81, 82, 83, 84):
                (proc / str(pid)).mkdir(parents=True)
                (proc / str(pid) / "comm").write_text(f"p{pid}\n", encoding="utf-8")

            strict = self.admission.observe_gpu_set(topology, processes, proc, 8, [0, 1, 3])
            self.assertEqual(strict["status"], "busy")
            self.assertNotIn("ignored_owners", strict)

            lenient = self.admission.observe_gpu_set(
                topology, processes, proc, 8, [0, 1, 3], ignore_owner_max_vram_bytes=limit
            )
            self.assertEqual(lenient["status"], "idle")
            self.assertEqual(lenient["owners"], {})
            self.assertEqual(lenient["ignore_owner_max_vram_bytes"], limit)
            self.assertEqual(
                lenient["ignored_owners"][0],
                [
                    {"pid": 81, "name": "p81", "vram_bytes": 494 << 20},
                    {"pid": 84, "name": "p84", "vram_bytes": 4096},
                ],
            )
            self.assertEqual(
                lenient["ignored_owners"][1],
                [
                    {"pid": 81, "name": "p81", "vram_bytes": 494 << 20},
                    {"pid": 83, "name": "p83", "vram_bytes": 0},
                ],
            )
            self.assertEqual(
                lenient["ignored_owners"][3][1], {"pid": 84, "name": "p84", "vram_bytes": limit}
            )

            # The large owner still blocks; the monitor on the same GPU is still recorded as ignored.
            busy = self.admission.observe_gpu_set(
                topology, processes, proc, 8, [0, 1, 2, 3], ignore_owner_max_vram_bytes=limit
            )
            self.assertEqual(busy["status"], "busy")
            self.assertEqual(busy["owners"], {2: [{"pid": 82, "name": "p82"}]})
            self.assertEqual(
                busy["ignored_owners"][2], [{"pid": 81, "name": "p81", "vram_bytes": 494 << 20}]
            )

            # One byte over the limit on any GPU of the set blocks the whole owner.
            tight = self.admission.observe_gpu_set(
                topology, processes, proc, 8, [0, 1, 3], ignore_owner_max_vram_bytes=limit - 1
            )
            self.assertEqual(tight["status"], "busy")
            self.assertEqual(
                tight["owners"], {0: [{"pid": 84, "name": "p84"}], 3: [{"pid": 84, "name": "p84"}]}
            )

            # Outside the set the large owner does not matter.
            upper = self.admission.observe_gpu_set(
                topology, processes, proc, 8, [4, 5, 6, 7], ignore_owner_max_vram_bytes=limit
            )
            self.assertEqual(upper["status"], "idle")
            self.assertEqual(upper["ignored_owners"], {})

    def test_vram_sample_attributes_own_tree_by_drm_fdinfo(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology, gpu_ids = self.create_topology(root)
            processes = root / "processes"
            proc = root / "proc"
            # host PIDs: 9001 is the tree's rank on GPU 1 (3 KiB); 9002 another tenant on GPU 1; 9003 on GPU 5
            for host_pid, ordinal, vram in ((9001, 1, 3072), (9002, 1, 6000), (9003, 5, 7000)):
                (processes / str(host_pid)).mkdir(parents=True)
                (processes / str(host_pid) / f"vram_{gpu_ids[ordinal]}").write_text(
                    f"{vram}\n", encoding="utf-8"
                )
            # own tree: 10 (manager) -> 11 (server, own group) -> 12 (rank); 20 is outside the tree
            for pid, ppid, pgid in ((10, 1, 10), (11, 10, 11), (12, 11, 11), (20, 1, 20)):
                (proc / str(pid) / "fdinfo").mkdir(parents=True)
                (proc / str(pid) / "stat").write_text(
                    f"{pid} (x y) S {ppid} {pgid} 0\n", encoding="utf-8"
                )
            # amdgpu repeats the process's VRAM on every device fd: the maximum is the process's VRAM
            for fd, pdev in (("5", "0000:10:00.0"), ("6", "0000:20:00.0")):
                (proc / "12" / "fdinfo" / fd).write_text(
                    f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-client-id:\t7{fd}\ndrm-memory-vram:\t3 KiB\n",
                    encoding="utf-8",
                )
            (proc / "20" / "fdinfo" / "5").write_text(
                "drm-pdev:\t0000:10:00.0\ndrm-client-id:\t78\ndrm-memory-vram:\t6000\n",
                encoding="utf-8",
            )

            self.assertEqual(self.admission.pci_ordinals(topology, 8)["0000:10:00.0"], 1)
            self.assertEqual(self.admission.process_tree(10, proc), {10: 10, 11: 11, 12: 11})
            sample = self.admission.vram_sample(topology, processes, proc, 8, [0, 1], 10)

            self.assertEqual(sample["own_tree"], {"10": 10, "11": 11, "12": 11})
            self.assertEqual(sample["own_drm_vram"], {"12": 3072})
            self.assertEqual(sample["own_kfd_pids"], {"9001": 12})
            self.assertEqual(sample["gpus"]["1"]["kfd_vram_by_pid"], {"9001": 3072, "9002": 6000})
            self.assertEqual(sample["gpus"]["1"]["own"], 3072)
            self.assertEqual(sample["gpus"]["1"]["others"], 6000)
            self.assertEqual(sample["gpus"]["0"]["kfd_total"], 0)

    def test_topology_count_must_match_host_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology, _ = self.create_topology(root)
            with self.assertRaisesRegex(RuntimeError, "expected 4"):
                self.admission.gpu_id_map(topology, 4)

    def test_hip_ordinals_follow_kfd_node_order_not_pci_location(self) -> None:
        # The MI350X host's KFD topology: node order differs from PCI location order, and
        # HIP numbers GPUs in node order (HIP 0 is the GPU at bus 0x78, amd-smi 3).
        nodes = [
            (2, 42233, 30720),
            (3, 16604, 2048),
            (4, 26868, 26624),
            (5, 36049, 6144),
            (6, 37977, 63744),
            (7, 57533, 34816),
            (8, 51349, 59392),
            (9, 11440, 38912),
            (10, 61001, 4096),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            topology = Path(temporary) / "topology"
            topology.mkdir()
            for name, gpu_id, location in [(0, 0, 0), (1, 0, 0), *nodes]:
                node = topology / str(name)
                node.mkdir()
                (node / "gpu_id").write_text(f"{gpu_id}\n", encoding="utf-8")
                (node / "properties").write_text(f"location_id {location}\n", encoding="utf-8")
            mapping = self.admission.gpu_id_map(topology, len(nodes))
        # Node 10 sorts after node 9 numerically, not between 1 and 2 as a string would.
        self.assertEqual(mapping, {ordinal: gpu_id for ordinal, (_, gpu_id, _) in enumerate(nodes)})
        self.assertEqual(mapping[0], 42233)
        self.assertEqual(mapping[1], 16604)

    def quiet_wait(self, owners_at, give_up_after: float = 10_000, **options) -> dict:
        """wait_quiet on GPUs 1,3 with a fake clock (advanced by sleep) and observe_gpu_set replaced:
        owners_at(seconds since the start) gives the foreign owners per GPU."""
        clock = [1_000_000.0]

        def observe(topology, processes, proc, gpu_count, gpu_ids, **kwargs):
            self.assertEqual((gpu_count, gpu_ids, kwargs["own_pgids"]), (8, [1, 3], [77, 99]))
            owners = owners_at(clock[0] - 1_000_000.0)
            return {"status": "busy" if owners else "idle", "gpu_ids": gpu_ids, "owners": owners}

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        with unittest.mock.patch.object(self.admission, "observe_gpu_set", observe):
            return self.admission.wait_quiet(
                Path("t"),
                Path("p"),
                Path("proc"),
                8,
                [1, 3],
                120,
                1_000_000.0 + give_up_after,
                own_pgids=[77, 99],
                clock=lambda: clock[0],
                sleep=sleep,
                **options,
            )

    def test_quiet_wait_needs_the_whole_quiet_time_after_the_last_foreign_sighting(self) -> None:
        verdict = self.quiet_wait(lambda t: {})
        self.assertEqual((verdict["status"], verdict["waited_seconds"]), ("quiet", 120))
        self.assertEqual((verdict["foreign_seen"], verdict["foreign_pids"]), ([], []))
        tenant = {1: [{"pid": 4242, "name": "python3"}]}
        verdict = self.quiet_wait(lambda t: tenant if t < 30 else {})
        # polls every 3 s: last sighting at 27 s, then 120 s with none
        self.assertEqual((verdict["status"], verdict["waited_seconds"]), ("quiet", 147))
        self.assertEqual(verdict["foreign_pids"], [4242])
        self.assertEqual(
            [(e["owners"], e["pids"]) for e in verdict["foreign_seen"]],
            [("gpu1=[4242:python3]", [4242])],
        )

    def test_quiet_wait_lists_each_distinct_foreign_set_in_order(self) -> None:
        first = {1: [{"pid": 5, "name": "a"}]}
        second = {1: [{"pid": 5, "name": "a"}], 3: [{"pid": 6, "name": "b"}]}
        verdict = self.quiet_wait(lambda t: first if t < 9 else second if t < 18 else {})
        self.assertEqual(verdict["status"], "quiet")
        self.assertEqual(
            [e["owners"] for e in verdict["foreign_seen"]],
            ["gpu1=[5:a]", "gpu1=[5:a] gpu3=[6:b]"],
        )
        self.assertEqual(verdict["foreign_pids"], [5, 6])

    def test_quiet_wait_gives_up_at_the_give_up_time(self) -> None:
        tenant = {3: [{"pid": 7, "name": "x"}]}
        verdict = self.quiet_wait(lambda t: tenant, give_up_after=100)
        self.assertEqual(verdict["status"], "deadline")
        self.assertGreater(verdict["waited_seconds"], 100)
        self.assertEqual(verdict["foreign_pids"], [7])
        # a quiet time that cannot end before the give-up time is not reached either
        self.assertEqual(self.quiet_wait(lambda t: {}, give_up_after=60)["status"], "deadline")

    def test_quiet_wait_hands_every_observation_to_on_sample(self) -> None:
        """r1-ct-quiet2: a caller that logs each sample's visitors gets every observation, quiet ones too, before
        the wait judges it; the verdict is the one without on_sample"""
        tenant = {1: [{"pid": 4242, "name": "python3"}]}
        owners_at = lambda t: tenant if t < 30 else {}
        samples = []
        verdict = self.quiet_wait(owners_at, on_sample=lambda now, obs: samples.append((now - 1_000_000.0, obs)))
        self.assertEqual(verdict, self.quiet_wait(owners_at))
        self.assertEqual([t for t, _ in samples], [3.0 * i for i in range(50)])  # 0 .. 147 s, every 3 s
        self.assertEqual([obs["owners"] for _, obs in samples[:11]], [tenant] * 10 + [{}])

    def test_quiet_wait_stops_at_the_first_foreign_sighting_when_asked(self) -> None:
        tenant = {1: [{"pid": 8, "name": "x"}]}
        verdict = self.quiet_wait(lambda t: tenant if t >= 6 else {}, stop_on_foreign=True)
        self.assertEqual((verdict["status"], verdict["waited_seconds"]), ("foreign", 6))
        self.assertEqual(verdict["foreign_pids"], [8])
        self.assertEqual(self.quiet_wait(lambda t: {}, stop_on_foreign=True)["status"], "quiet")

    def test_quiet_cli_exit_codes_on_a_fake_host(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology, gpu_ids = self.create_topology(root)
            processes, proc = root / "processes", root / "proc"
            (processes / "91").mkdir(parents=True)
            (processes / "91" / f"vram_{gpu_ids[2]}").write_text("4096\n", encoding="utf-8")
            proc.mkdir()
            script = str(SHARED_DIR / "gpu_admission.py")
            common = [sys.executable, script, "quiet", "--seconds", "0", "--poll-seconds", "0.01"]
            common += ["--topology-root", str(topology), "--process-root", str(processes)]
            common += ["--proc-root", str(proc), "--give-up-utc", "2999-01-01T00:00:00Z"]

            def quiet(*extra: str) -> tuple[int, dict]:
                done = subprocess.run([*common, *extra], capture_output=True, text=True, timeout=60)
                return done.returncode, json.loads(done.stdout)

            rc, verdict = quiet("--gpus", "0,1", "--out", str(root / "quiet.json"))
            self.assertEqual((rc, verdict["status"]), (0, "quiet"))
            self.assertEqual(json.loads((root / "quiet.json").read_text()), verdict)
            rc, verdict = quiet("--gpus", "1,2", "--stop-on-foreign")
            self.assertEqual((rc, verdict["status"], verdict["foreign_pids"]), (3, "foreign", [91]))
            rc, verdict = quiet("--gpus", "1,2", "--give-up-utc", "2000-01-01T00:00:00Z")
            self.assertEqual((rc, verdict["status"]), (4, "deadline"))

    def test_host_lock_is_held_only_while_another_handle_locks_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            lock = Path(temporary) / "amd-gpu.lock"
            missing = Path(temporary) / "absent.lock"
            lock.touch()
            self.assertEqual(self.admission.held_host_locks([lock, missing]), [])
            with lock.open() as holder:
                fcntl.flock(holder, fcntl.LOCK_EX)
                self.assertEqual(self.admission.held_host_locks([lock, missing]), [str(lock)])
            self.assertEqual(self.admission.held_host_locks([lock]), [])


GiB = 1 << 30
MiB = 1 << 20


class FakeHost:
    """A fake KFD/sysfs/proc/DRM tree: 8 GPUs (KFD ids 1000+ordinal, PCI 0000:<ordinal*16>:00.0)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.roots = {name: root / name for name in ("topology", "process", "proc", "drm")}
        for path in self.roots.values():
            path.mkdir()
        for ordinal in range(8):
            node = self.roots["topology"] / str(ordinal + 2)
            node.mkdir()
            (node / "gpu_id").write_text(f"{1000 + ordinal}\n", encoding="utf-8")
            (node / "properties").write_text(f"location_id {ordinal * 4096}\n", encoding="utf-8")
            device = root / "pci" / f"0000:{ordinal * 16:02x}:00.0"
            device.mkdir(parents=True)
            (self.roots["drm"] / f"card{ordinal * 8}").mkdir()
            (self.roots["drm"] / f"card{ordinal * 8}" / "device").symlink_to(device)
            self.busy(ordinal, 0)

    def busy(self, gpu: int, percent: int) -> None:
        (self.root / "pci" / f"0000:{gpu * 16:02x}:00.0" / "gpu_busy_percent").write_text(
            f"{percent}\n"
        )

    def kfd(
        self, pid: int, gpu: int, vram: int, cu: int | None = 0, sdma: int = 0, queues: int = 1
    ) -> None:
        process = self.roots["process"] / str(pid)
        (process / "queues").mkdir(parents=True, exist_ok=True)
        (process / f"vram_{1000 + gpu}").write_text(f"{vram}\n")
        (process / f"sdma_{1000 + gpu}").write_text(f"{sdma}\n")
        if cu is not None:
            (process / f"stats_{1000 + gpu}").mkdir(exist_ok=True)
            (process / f"stats_{1000 + gpu}" / "cu_occupancy").write_text(f"{cu}\n")
        for index in range(queues):
            queue = process / "queues" / f"{gpu}{index}"
            queue.mkdir(exist_ok=True)
            (queue / "gpuid").write_text(f"{1000 + gpu}\n")

    def kfd_gone(self, pid: int) -> None:
        import shutil

        shutil.rmtree(self.roots["process"] / str(pid))

    def own(
        self, pid: int, ppid: int, pgid: int, kfd_open: bool = False, drm_vram: int = 0
    ) -> None:
        process = self.roots["proc"] / str(pid)
        (process / "fdinfo").mkdir(parents=True)
        (process / "fd").mkdir()
        (process / "stat").write_text(f"{pid} (python3) S {ppid} {pgid} 0\n")
        (process / "comm").write_text("python3\n")
        if kfd_open:
            (process / "fd" / "3").symlink_to("/dev/kfd")
        if drm_vram:
            (process / "fdinfo" / "5").write_text(
                f"drm-driver:\tamdgpu\ndrm-pdev:\t0000:00:00.0\ndrm-memory-vram:\t{drm_vram // 1024} KiB\n"
            )


class AdmissionWindowTest(unittest.TestCase):
    """Windowed admissibility: sampler over a fake host and the manager's rule (window_verdict)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.host = FakeHost(Path(self.temporary.name))
        # measured server: process group 11 (11 launcher -> 12, 13 ranks with /dev/kfd open), GPUs 0 and 1
        self.host.own(11, 1, 11)
        self.host.own(
            12, 11, 12, kfd_open=True, drm_vram=int(4.4 * GiB)
        )  # matches KFD 9001 by DRM VRAM
        self.host.own(13, 11, 13, kfd_open=True, drm_vram=5 * GiB)  # matches KFD 9002 by DRM VRAM
        self.host.own(20, 1, 20, kfd_open=True, drm_vram=8 * GiB)  # not ours
        self.host.kfd(9001, 0, int(4.4 * GiB), cu=40)
        self.host.kfd(9002, 1, 5 * GiB, cu=40)
        self.host.kfd(
            9100, 0, 494 * MiB, sdma=123456
        )  # resident monitoring process of another tenant
        self.host.kfd(9101, 1, 494 * MiB)
        self.host.kfd(9500, 5, 60 * GiB, cu=100)  # another tenant on an unmeasured GPU

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def sample(self, t: float) -> dict:
        sample = self.admission.window_sample(self.host.roots, 8, [0, 1], [11])
        sample["t"], sample["utc"] = t, f"t+{t}"
        return json.loads(json.dumps(sample))

    def verdict(self, samples, idle=None) -> dict:
        meta = {
            "gpu_ids": [0, 1],
            "own_pgids": [11],
            "interval_s": 0.5,
            "max_gap_s": 1.0,
            "idle_checks": idle or {"before": {"max_busy": 0}, "after": {"max_busy": 0}},
        }
        return self.admission.window_verdict(meta, samples)

    def kinds(self, verdict) -> set:
        return {(v["kind"], v.get("pid"), v.get("sample")) for v in verdict["violations"]}

    def test_a_sample_times_each_kind_of_read_and_lists_slow_ones(self) -> None:
        sample = self.admission.window_sample(self.host.roots, 8, [0, 1], [11])
        parts = sample["cost_parts_ms"]
        for kind in (
            "kfd_queues",
            "kfd_vram",
            "kfd_cu_occupancy",
            "kfd_sdma",
            "drm_busy",
            "proc_stat",
            "proc_fd",
            "proc_fdinfo",
        ):
            self.assertIn(kind, parts)
        self.assertLessEqual(sum(parts.values()), sample["cost_ms"] + 1.0)
        self.assertEqual(sample["slow_reads"], [])
        clock = iter([0.0, 0.002, 1.0, 3.5])
        timer = self.admission.ReadTimer(slow_ms=100.0, clock=lambda: next(clock))
        with timer("kfd_vram", "9001"):
            pass
        with timer("kfd_sdma", "9001"):
            pass
        self.assertEqual(timer.parts, {"kfd_vram": 2.0, "kfd_sdma": 2500.0})
        self.assertEqual(timer.slow, [{"kind": "kfd_sdma", "pid": "9001", "ms": 2500.0}])

    def test_gaps_split_a_slow_read_from_an_unscheduled_sampler_and_list_the_holder_events(
        self,
    ) -> None:
        samples = [
            {"t": 100.0, "cost_ms": 5.0},
            {
                "t": 100.5,
                "cost_ms": 20825.0,
                "cost_parts_ms": {"kfd_sdma": 20800.0},
                "slow_reads": [{"kind": "kfd_sdma", "pid": "7", "ms": 20800.0}],
            },
            {"t": 121.83, "cost_ms": 4.0},
            {"t": 126.0, "cost_ms": 4.0},
            {"t": 126.5, "cost_ms": 4.0},
        ]
        t = self.admission.parse_event_time
        self.assertEqual(
            t("2026-11-22T12:15:33-0500 gpu-hold: gate: go"),
            t("2026-11-22 17:15:33,000 x", "+0000"),
        )
        self.assertEqual(t("[2026-11-22 12:15:30,250  ATTN TP RANK 1] - INFO", "-0500") % 1, 0.25)
        self.assertIsNone(t("[2026-11-22 12:15:30,250] no zone"))
        hold = t("2026-11-22T12:00:00-0500")
        events = [
            (hold - 1000, "old"),
            (99.0, "gate: comm done; free memory capped at 32 GiB again"),
            (110.0, "Load weight end"),
            (200.0, "later"),
        ]
        gaps = self.admission.sample_gaps(samples, 1.0, events, before=2.0)
        self.assertEqual([g["index"] for g in gaps], [2, 3])
        slow, unscheduled = gaps
        self.assertAlmostEqual(slow["read_s"], 20.825)
        self.assertAlmostEqual(slow["unexplained_s"], 0.505, places=3)
        self.assertEqual(slow["slow_reads"][0]["kind"], "kfd_sdma")
        self.assertEqual(
            slow["events"],
            ["gate: comm done; free memory capped at 32 GiB again", "Load weight end"],
        )
        self.assertAlmostEqual(unscheduled["unexplained_s"], 4.166, places=3)
        self.assertEqual(self.admission.sample_gaps(samples[:2], 1.0), [])
        summary = self.admission.gaps_summary(samples, gaps, 1.0)
        self.assertEqual((summary["gaps_over_limit"], summary["gaps_with_events"]), (2, 1))
        self.assertEqual((summary["max_gap_s"], summary["max_read_s"]), (21.33, 20.825))

    def test_admissible_window_names_residents_and_own_pids(self) -> None:
        verdict = self.verdict([self.sample(0.5 * i) for i in range(5)])
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertEqual(
            verdict["own"]["kfd_pids"],
            {"9001": "drm-vram-match:12", "9002": "drm-vram-match:13"},
        )
        self.assertEqual(verdict["residents"], {"9100": {"0": 494 * MiB}, "9101": {"1": 494 * MiB}})
        self.assertEqual(sorted(verdict["own"]["processes"]), ["11", "12", "13"])
        self.assertEqual(verdict["window"]["samples"], 5)
        self.assertEqual(verdict["window"]["max_gap_s"], 0.5)
        self.assertIn("per-process", verdict["activity_source"])
        self.assertIn("resident", verdict["rule"])

    def test_foreign_pid_arriving_mid_window(self) -> None:
        samples = [self.sample(0.0), self.sample(0.5)]
        self.host.kfd(9300, 1, 2 * GiB)
        samples += [self.sample(1.0), self.sample(1.5)]
        self.host.kfd_gone(9300)
        samples.append(self.sample(2.0))
        verdict = self.verdict(samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(
            self.kinds(verdict),
            {
                ("foreign-appeared", 9300, 2),
                ("foreign-vram", 9300, 2),
                ("foreign-appeared", 9300, 3),
                ("foreign-vram", 9300, 3),
            },
        )

    def test_foreign_pid_present_before_window_holding_more_than_resident_limit(self) -> None:
        self.host.kfd(9400, 1, 2 * GiB)
        verdict = self.verdict([self.sample(0.0), self.sample(0.5)])
        self.assertEqual(
            self.kinds(verdict), {("foreign-vram", 9400, 0), ("foreign-vram", 9400, 1)}
        )
        self.assertNotIn("9400", verdict["residents"])

    def test_resident_owner_changing_vram(self) -> None:
        samples = [self.sample(0.0)]
        self.host.kfd(9100, 0, 600 * MiB, sdma=123456)
        samples.append(self.sample(0.5))
        verdict = self.verdict(samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual([v["kind"] for v in verdict["violations"]], ["resident-vram-changed"])
        self.assertEqual(
            verdict["violations"][0]["detail"], {"baseline": 494 * MiB, "now": 600 * MiB}
        )

    def test_resident_disappearing(self) -> None:
        samples = [self.sample(0.0)]
        self.host.kfd_gone(9101)
        samples.append(self.sample(0.5))
        self.assertEqual(self.kinds(self.verdict(samples)), {("foreign-disappeared", 9101, 1)})

    def test_foreign_activity_cu_occupancy_and_sdma(self) -> None:
        samples = [self.sample(0.0)]
        self.host.kfd(9100, 0, 494 * MiB, cu=8, sdma=123456)
        samples.append(self.sample(0.5))
        self.host.kfd(9100, 0, 494 * MiB, cu=0, sdma=123999)
        samples.append(self.sample(1.0))
        verdict = self.verdict(samples)
        self.assertEqual(
            self.kinds(verdict),
            {("foreign-activity-cu-occupancy", 9100, 1), ("foreign-activity-sdma", 9100, 2)},
        )

    def test_own_activity_is_allowed(self) -> None:
        samples = [self.sample(0.0)]
        self.host.kfd(9001, 0, int(4.4 * GiB), cu=200, sdma=999)
        samples.append(self.sample(0.5))
        self.assertTrue(self.verdict(samples)["admissible"])

    def test_sampler_gap(self) -> None:
        verdict = self.verdict([self.sample(0.0), self.sample(0.5), self.sample(3.0)])
        self.assertEqual([v["kind"] for v in verdict["violations"]], ["sampler-gap"])
        self.assertEqual(verdict["violations"][0]["sample"], 2)
        self.assertEqual(verdict["window"]["max_gap_s"], 2.5)

    def test_device_level_only_uses_idle_checks(self) -> None:
        for pid in (9001, 9002, 9100, 9101, 9500):
            self.host.kfd_gone(pid)
        self.host.kfd(9001, 0, int(4.4 * GiB), cu=None)
        self.host.kfd(9002, 1, 5 * GiB, cu=None)
        samples = [self.sample(0.0), self.sample(0.5)]
        verdict = self.verdict(samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertIn("device-level only", verdict["activity_source"])
        busy = self.verdict(samples, {"before": {"max_busy": 0}, "after": {"max_busy": 37}})
        self.assertEqual([v["kind"] for v in busy["violations"]], ["device-busy-while-idle"])

    def test_load_window_attributes_own_ranks_that_appear_during_the_load(self) -> None:
        # Load window: the server group exists, no rank holds VRAM yet; rank 14 opens /dev/kfd and its KFD PID
        # 9003 appears one sample before its DRM VRAM is readable. It is own (whole-window attribution).
        import shutil

        shutil.rmtree(self.host.roots["process"] / "9001")
        shutil.rmtree(self.host.roots["process"] / "9002")
        for pid in (12, 13):
            shutil.rmtree(self.host.roots["proc"] / str(pid))
        samples = [self.sample(0.0)]
        self.host.own(14, 11, 14, kfd_open=True)
        self.host.kfd(9003, 0, 6 * GiB, cu=40)
        samples.append(self.sample(0.5))
        (self.host.roots["proc"] / "14" / "fdinfo" / "5").write_text(
            f"drm-driver:\tamdgpu\ndrm-memory-vram:\t{6 * GiB // 1024} KiB\n"
        )
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.verdict(samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertEqual(verdict["own"]["kfd_pids"], {"9003": "drm-vram-match:14"})
        # a foreign tenant arriving during the same load is not admissible
        self.host.kfd(9300, 1, 97 * GiB)
        verdict = self.verdict(samples + [self.sample(2.0)])
        self.assertFalse(verdict["admissible"])
        self.assertIn(("foreign-appeared", 9300, 4), self.kinds(verdict))
        self.assertIn("load window", verdict["rule"])

    def test_load_window_count_fallback_does_not_absorb_a_foreign_arrival(self) -> None:
        # Rank 14 has /dev/kfd open and readable DRM VRAM before its KFD PID 9003 is listed; a foreign tenant 9300
        # arrives in that sample. The count fallback must not take 9300 for rank 14, which a later sample matches
        # by DRM VRAM (seen live: tp4ep4-fp8 load window of 2026-11-13, 4 foreign PIDs attributed "count").
        import shutil

        shutil.rmtree(self.host.roots["process"] / "9001")
        shutil.rmtree(self.host.roots["process"] / "9002")
        for pid in (12, 13):
            shutil.rmtree(self.host.roots["proc"] / str(pid))
        samples = [self.sample(0.0)]
        self.host.own(14, 11, 14, kfd_open=True)
        (self.host.roots["proc"] / "14" / "fdinfo" / "5").write_text(
            f"drm-driver:\tamdgpu\ndrm-memory-vram:\t{6 * GiB // 1024} KiB\n"
        )
        self.host.kfd(9300, 0, 97 * GiB, cu=50)
        samples.append(self.sample(0.5))
        self.host.kfd(9003, 0, 6 * GiB, cu=40)
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.verdict(samples)
        self.assertEqual(verdict["own"]["kfd_pids"], {"9003": "drm-vram-match:14"})
        self.assertFalse(verdict["admissible"])
        self.assertIn(("foreign-appeared", 9300, 1), self.kinds(verdict))

    def test_unmatched_kfd_pid_is_foreign_even_when_an_own_rank_is_unmatched(self) -> None:
        # Rank 12's DRM VRAM (3.3 GiB) matches no KFD PID within 2 % or the 1 GiB absolute bound; KFD 9001
        # (4.4 GiB) is not provably ours. Ambiguity counts as foreign: the window is inadmissible (a false
        # violation is acceptable, a missed foreign process is not). Formerly 9001 was attributed own "by count".
        # (Until the bound was 1 GiB this case used 3.9 GiB, 0.5 GiB below 9001: now drm-vram-near, as a single
        # small own process 0.51-0.68 GiB below its KFD VRAM, graph_event_smoke.py in r0002-g4, must be.)
        (self.host.roots["proc"] / "12" / "fdinfo" / "5").write_text(
            f"drm-driver:\tamdgpu\ndrm-memory-vram:\t{int(3.3 * GiB) // 1024} KiB\n"
        )
        verdict = self.verdict([self.sample(0.5 * i) for i in range(5)])
        self.assertEqual(verdict["own"]["kfd_pids"], {"9002": "drm-vram-match:13"})
        self.assertFalse(verdict["admissible"])
        self.assertIn(("foreign-vram", 9001, 0), self.kinds(verdict))
        self.assertNotIn("count", json.dumps(verdict["own"]))
        # a foreign tenant arriving while an own rank is unmatched is foreign, never own
        samples = [self.sample(0.0)]
        self.host.kfd(9300, 1, 250 * GiB)
        verdict = self.verdict(samples + [self.sample(0.5)])
        self.assertNotIn("9300", verdict["own"]["kfd_pids"])
        self.assertIn(("foreign-appeared", 9300, 1), self.kinds(verdict))

    def _load_window_with_ranks(self, drm_gib, kfd_gib):
        # Load window: no rank before the window; ranks 14.. open /dev/kfd and hold the given DRM VRAM; their KFD
        # PIDs 9010.. hold the given KFD VRAM on GPUs 0 and 1 alternately.
        import shutil

        shutil.rmtree(self.host.roots["process"] / "9001")
        shutil.rmtree(self.host.roots["process"] / "9002")
        for pid in (12, 13):
            shutil.rmtree(self.host.roots["proc"] / str(pid))
        samples = [self.sample(0.0)]
        for index, gib in enumerate(drm_gib):
            self.host.own(14 + index, 11, 14 + index, kfd_open=True, drm_vram=int(gib * GiB))
        for index, gib in enumerate(kfd_gib):
            self.host.kfd(9010 + index, index % 2, int(gib * GiB), cu=40)
        return samples + [self.sample(0.5 * i) for i in range(1, 4)]

    def test_near_equal_ranks_are_paired_one_to_one_not_greedily(self) -> None:
        # Four EP4 Petit ranks as sampled live (d3 ep4-petit-fp8-deploy-50k-s2, sample 49): DRM fdinfo VRAM exceeds
        # KFD VRAM by 0.14-0.64 GiB per rank. Nearest-value greedy pairing, largest first, gave both 34.248 GiB
        # processes to the 34.106 GiB ranks and left rank 9013 (33.919 GiB) 2.4 % from the free 34.748 GiB
        # process, so our own rank was foreign. The one-to-one matching pairs all four within 2 %.
        samples = self._load_window_with_ranks(
            [34.248, 34.748, 34.748, 34.248], [34.106, 34.169, 34.106, 33.919]
        )
        verdict = self.verdict(samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertEqual(sorted(verdict["own"]["kfd_pids"]), ["9010", "9011", "9012", "9013"])
        self.assertEqual(
            sorted(verdict["own"]["kfd_pids"].values()),
            [f"drm-vram-match:{pid}" for pid in (14, 15, 16, 17)],
        )
        # ranks without any one-to-one pairing within 2 % or 1 GiB stay foreign (no attribution by elimination)
        verdict = self.verdict(self._load_window_with_ranks_again([10.141, 10.141], [9.0, 8.9]))
        self.assertEqual(verdict["own"]["kfd_pids"], {})
        self.assertFalse(verdict["admissible"])

    def _load_window_with_ranks_again(self, drm_gib, kfd_gib):
        self.tearDown()
        self.setUp()
        return self._load_window_with_ranks(drm_gib, kfd_gib)

    def test_new_kfd_pid_never_takes_the_place_of_an_own_rank_present(self) -> None:
        # 9001 and 9002 are own. 9001 then grows to 6 GiB (out of tolerance of rank 12's 4.4 GiB) and a foreign
        # 9300 arrives holding exactly rank 12's 4.4 GiB: rank 12 is kept by 9001, which is present, so 9300 is
        # foreign.
        samples = [self.sample(0.0), self.sample(0.5)]
        self.host.kfd(9001, 0, 6 * GiB, cu=40)
        self.host.kfd(9300, 1, int(4.4 * GiB))
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.verdict(samples)
        self.assertEqual(
            verdict["own"]["kfd_pids"],
            {"9001": "drm-vram-match:12", "9002": "drm-vram-match:13"},
        )
        self.assertFalse(verdict["admissible"])
        self.assertIn(("foreign-appeared", 9300, 2), self.kinds(verdict))
        self.assertIn(("foreign-vram", 9300, 2), self.kinds(verdict))

    def test_server_capacity_per_rank_total_and_guard(self) -> None:
        log = Path(self.temporary.name) / "server.stderr.log"
        lines = []
        for rank, tokens in enumerate([188950016, 188950016, 188950016, 48713984]):
            lines += [
                f"[t ATTN TP RANK 0] Load weight begin. avail mem=283.9{rank} GB",
                f"[t ATTN TP RANK 0] Load weight end. type=DeepseekV41ForCausalLM, dtype=torch.bfloat16, avail mem=19{rank}.0 GB",
                f"[t ATTN TP RANK 0] Cache profile: parent_bytes=3225600, P=256, parents={tokens // 3494}, "
                f"token_capacity={tokens}, layers=40 (draft 0), groups={{0: 1}}",
                f"| KV cache                        |     16{rank}.13 |",
            ]
        log.write_text("\n".join(lines) + "\n")
        dp4 = self.admission.server_capacity(
            [log, Path(self.temporary.name) / "missing.log"], attention_dp=4
        )
        self.assertEqual(
            dp4["token_capacity_per_rank"], [188950016, 188950016, 188950016, 48713984]
        )
        self.assertEqual(
            dp4["token_capacity_total"], 3 * 188950016 + 48713984
        )  # one pool per DP rank
        self.assertEqual(dp4["token_capacity_min_rank"], 48713984)
        self.assertEqual(dp4["kv_cache_gb_per_rank"], [160.13, 161.13, 162.13, 163.13])
        self.assertEqual(dp4["load_weight_begin_avail_gb"], [283.90, 283.91, 283.92, 283.93])
        self.assertEqual(dp4["load_weight_end_avail_gb"], [190.0, 191.0, 192.0, 193.0])
        tp4 = self.admission.server_capacity([log], attention_dp=1)
        self.assertEqual(
            tp4["token_capacity_total"], 48713984
        )  # one shared pool: the smallest rank binds
        self.assertEqual(
            self.admission.capacity_check(tp4, 100000000)["status"], "capacity-below-minimum"
        )
        self.assertEqual(self.admission.capacity_check(tp4, 48713984)["status"], "ok")
        self.assertEqual(self.admission.capacity_check(tp4, None)["status"], "not-checked")
        empty = self.admission.server_capacity([Path(self.temporary.name) / "missing.log"])
        self.assertIsNone(empty["token_capacity_total"])
        self.assertEqual(self.admission.capacity_check(empty, 1)["status"], "capacity-unknown")
        script = str(SHARED_DIR / "gpu_admission.py")
        done = subprocess.run(
            [
                sys.executable,
                script,
                "capacity",
                "--log",
                str(log),
                "--attention-dp",
                "4",
                "--min-token-capacity",
                "50000000",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(done.returncode, 4, done.stderr)
        self.assertEqual(json.loads(done.stdout)["check"]["status"], "capacity-below-minimum")

    def test_device_busy_maps_cards_by_pci_address(self) -> None:
        self.host.busy(1, 55)
        self.assertEqual(
            self.admission.device_busy(
                self.host.roots["drm"], self.host.roots["topology"], 8, [0, 1]
            ),
            {0: 0, 1: 55},
        )

    def test_background_window_writes_samples_and_verdict(self) -> None:
        out = Path(self.temporary.name) / "window"
        with self.admission.AdmissionWindow(
            out, [0, 1], [11], interval=0.05, roots=self.host.roots, idle_reads=2
        ) as window:
            time.sleep(0.3)
        self.assertTrue(window.verdict["admissible"], window.verdict["violations"])
        self.assertGreaterEqual(window.verdict["window"]["samples"], 4)
        saved = json.loads((out / "verdict.json").read_text())
        self.assertEqual(saved["window"], window.verdict["window"])
        self.assertEqual(
            saved["samples_file"]["sha256"],
            hashlib.sha256((out / "samples.jsonl").read_bytes()).hexdigest(),
        )

    def test_holder_group_counts_as_own_at_admission(self) -> None:
        roots = self.host.roots
        self.host.own(30, 1, 30)  # the GPU queue's holder: a watcher and a child holding GPU 2
        self.host.own(31, 30, 30, kfd_open=True, drm_vram=100 * GiB)
        self.host.kfd(9400, 2, 100 * GiB)
        self.host.kfd(9401, 3, 50 * GiB)  # another tenant
        observe = self.admission.observe_gpu_set
        args = (roots["topology"], roots["process"], roots["proc"], 8)
        self.assertEqual(observe(*args, [2])["status"], "busy")
        held = observe(*args, [2], own_pgids=[30])
        self.assertEqual(held["status"], "idle")
        self.assertEqual(held["own_owners"], {"9400": 31})
        both = observe(*args, [2, 3], own_pgids=[30])
        self.assertEqual(both["status"], "busy")
        self.assertEqual([o["pid"] for o in both["owners"][3]], [9401])
        self.assertNotIn(2, both["owners"])
        self.assertEqual(
            self.admission.own_pgids_from_environment({"GPU_ADMISSION_OWN_PGIDS": "30,44"}),
            [30, 44],
        )

    def test_abort_stops_the_server_group_once_a_foreign_process_holds_memory(self) -> None:
        out = Path(self.temporary.name) / "abort"
        server = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.addCleanup(server.kill)
        with self.admission.AdmissionWindow(
            out,
            [0, 1],
            [11],
            interval=0.05,
            roots=self.host.roots,
            idle_reads=2,
            abort_pgid=server.pid,
            abort_after=0.2,
        ) as window:
            self.host.kfd(9301, 1, 500 * MiB)  # small: never aborts
            time.sleep(0.5)
            self.assertIsNone(server.poll())
            # the host's own PID namespace, whose PIDs KFD reports (ABORT_RECORD_RULE)
            (self.host.roots["proc"] / "self" / "ns").mkdir(parents=True)
            (self.host.roots["proc"] / "self" / "ns" / "pid").symlink_to("pid:[4026531836]")
            proc = self.host.roots["proc"] / "9300"
            proc.mkdir(parents=True, exist_ok=True)
            (proc / "cmdline").write_bytes(b"python3\0probe.py\0--gpu\0001")
            (proc / "cgroup").write_text("0::/user.slice/user-1001.slice\n")
            (proc / "status").write_text("Name:\tpython3\nUid:\t1001\t1001\t1001\t1001\n")
            self.host.kfd(9300, 1, 2 * GiB)
            deadline = time.time() + 5
            while server.poll() is None and time.time() < deadline:
                time.sleep(0.05)
        self.assertEqual(server.poll(), -15)
        aborted = json.loads((out / "abort.json").read_text())
        self.assertEqual((aborted["pid"], aborted["gpu"]), (9300, 1))
        # who it was, read while it ran (a short-lived PID may be gone by the time anyone looks)
        self.assertEqual(aborted["process"], {"cmdline": "python3 probe.py --gpu 1",
                                              "cgroup": "0::/user.slice/user-1001.slice", "uid": 1001})
        self.assertGreaterEqual(aborted["foreign_for_s"], 0.2)
        self.assertEqual(window.aborted, aborted)
        self.assertFalse(window.verdict["admissible"])

    def test_a_window_started_in_a_used_directory_drops_its_abort_record(self) -> None:
        # an earlier window's abort.json is not this window's (LOAD_WINDOW_EARLIER_RUN_RULE, manage_server.py)
        out = Path(self.temporary.name) / "load-window"
        out.mkdir()
        (out / "abort.json").write_text('{"pid": 1349942}\n')
        with self.admission.AdmissionWindow(
            out, [0, 1], [11], interval=0.05, roots=self.host.roots, idle_reads=1,
            abort_pgid=999999, abort_after=60, load=True,
        ) as window:
            self.assertFalse((out / "abort.json").exists())
        self.assertIsNone(window.aborted)
        self.assertFalse((out / "abort.json").exists())

    def test_ready_signal_waits_for_the_holder_to_stop(self) -> None:
        root = Path(self.temporary.name)
        ready, state = root / "hold.ready", root / "hold.state"
        environ = {"GPU_QUEUE_READY": str(ready), "GPU_QUEUE_HOLD_STATE": str(state)}
        self.assertIsNone(self.admission.mark_server_ready({}))
        state.write_text("busy\n")

        def holder() -> None:  # the holder notices the ready file and stops
            while not ready.exists():
                time.sleep(0.01)
            state.write_text("yielded\n")

        thread = threading.Thread(target=holder)
        thread.start()
        self.assertEqual(self.admission.mark_server_ready(environ), "yielded")
        thread.join()

    def test_measurement_window_on_a_loaded_server_marks_it_ready(self) -> None:
        root = Path(self.temporary.name)
        ready, state = root / "hold.ready", root / "hold.state"
        state.write_text("yielded\n")
        environ = {"GPU_QUEUE_READY": str(ready), "GPU_QUEUE_HOLD_STATE": str(state)}
        with unittest.mock.patch.dict(os.environ, environ):
            # group 11's ranks hold 3.9 and 5 GiB: a loaded server
            with self.admission.AdmissionWindow(
                root / "measure", [0, 1], [11], interval=0.05, roots=self.host.roots, idle_reads=1
            ) as window:
                pass
            self.assertTrue(ready.exists())
            self.assertEqual(window.meta["holder_state_at_start"], "yielded")
            ready.unlink()
            # a load window opens before the server allocates: no ready signal
            with self.admission.AdmissionWindow(
                root / "load",
                [0, 1],
                [11],
                interval=0.05,
                roots=self.host.roots,
                idle_reads=1,
                abort_pgid=999999,
                abort_after=60,
                load=True,
            ):
                pass
            self.assertFalse(ready.exists())

    def verdict_with(self, samples, load: bool) -> dict:
        meta = {
            "gpu_ids": [0, 1],
            "own_pgids": [11],
            "interval_s": 0.5,
            "max_gap_s": 1.0,
            "load": load,
            "idle_checks": {"before": {"max_busy": 0}, "after": {"max_busy": 0}},
        }
        return self.admission.window_verdict(meta, samples)

    def test_own_process_unmatched_only_in_the_first_sample_is_own(self) -> None:
        # the GPU queue's holder child shrinking as the window opens: its DRM and KFD VRAM disagree in the
        # baseline sample (read at different moments) and agree afterwards (2026-11-14 01:58, a false abort)
        self.host.own(14, 11, 14, kfd_open=True, drm_vram=133 * GiB)
        self.host.kfd(9600, 1, 83 * GiB)
        samples = [self.sample(0.0)]
        self.host.kfd(9600, 1, 133 * GiB)
        samples += [self.sample(0.5 * i) for i in range(1, 5)]
        verdict = self.verdict_with(samples, load=False)
        self.assertEqual(verdict["own"]["kfd_pids"]["9600"], "drm-vram-match:14")
        self.assertNotIn(9600, {v["pid"] for v in verdict["violations"]})

    def test_load_window_tolerates_a_small_brief_probe_and_a_measurement_window_does_not(
        self,
    ) -> None:
        samples = [self.sample(0.0), self.sample(0.5)]
        self.host.kfd(9700, 1, 2 * MiB, sdma=10)  # another tenant's launcher probing for room
        samples.append(self.sample(1.0))
        self.host.kfd(9700, 1, 2 * MiB, sdma=20)
        samples.append(self.sample(1.5))
        self.host.kfd_gone(9700)
        samples += [self.sample(2.0), self.sample(2.5)]
        load = self.verdict_with(samples, load=True)
        self.assertTrue(load["admissible"], load["violations"])
        self.assertEqual(load["tolerated"]["9700"]["max_vram"], 2 * MiB)
        measured = self.verdict_with(samples, load=False)
        self.assertFalse(measured["admissible"])
        self.assertIn(9700, {v["pid"] for v in measured["violations"]})

    def test_load_window_does_not_tolerate_a_large_or_lasting_foreign_process(self) -> None:
        samples = [self.sample(0.0)]
        self.host.kfd(9800, 1, 2 * GiB)  # more than 1 GiB: could shrink the KV pool
        samples.append(self.sample(0.5))
        self.host.kfd_gone(9800)
        self.host.kfd(9801, 1, 2 * MiB)  # small but still there at the end
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.verdict_with(samples, load=True)
        self.assertFalse(verdict["admissible"])
        self.assertEqual({9800, 9801} & {v["pid"] for v in verdict["violations"]}, {9800, 9801})
        self.assertEqual(verdict["tolerated"], {})

    def test_cli_start_stop(self) -> None:
        out = Path(self.temporary.name) / "cli"
        roots = []
        for flag, name in (
            ("--topology-root", "topology"),
            ("--process-root", "process"),
            ("--proc-root", "proc"),
            ("--drm-root", "drm"),
        ):
            roots += [flag, str(self.host.roots[name])]
        script = str(SHARED_DIR / "gpu_admission.py")
        started = subprocess.run(
            [
                sys.executable,
                script,
                "window",
                "start",
                "--gpus",
                "0,1",
                "--own-pgid",
                "11",
                "--interval",
                "0.05",
                "--out",
                str(out),
                *roots,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(started.returncode, 0, started.stderr)
        time.sleep(0.3)
        self.host.kfd(9300, 1, 2 * GiB)
        time.sleep(0.2)
        stopped = subprocess.run(
            [sys.executable, script, "window", "stop", "--out", str(out)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(stopped.returncode, 3, stopped.stdout + stopped.stderr)
        self.assertIn("admissible=False", stopped.stdout)
        verdict = json.loads((out / "verdict.json").read_text())
        self.assertIn(
            ("foreign-appeared", 9300), {(v["kind"], v["pid"]) for v in verdict["violations"]}
        )


class SealedWindowVerdictTest(unittest.TestCase):
    """Verdicts recomputed with read_window + window_verdict from live windows (DeepSeek V4.1 Flash on four
    MI350X, 2026-11-13; campaign tokenspeed-dsv41-four-gpu-layouts). The samples are the sealed samples.jsonl
    files, gzip-archived; their SHA-256 is checked after decompression."""

    WINDOWS = Path(__file__).resolve().parent / "fixtures" / "gpu-admission" / "admission-windows"
    SAMPLES_SHA256 = {
        "ep4-petit-fp8-deploy-50k-s2-load-admission": "920e6f4325025e0ec6f4e60528bff97d0143495ebcdf1dd49ccb328d0c551640",
        "tp4-fp8-deploy-50k-s4-load-admission": "423632d017d7140ee771aba2202d57f257d8e74b8fb91d82e8d6d833761d7ce5",
        "tp4-fp8-deploy-50k-try2-admission": "5790a606017281522c42631154dae8f67f0a394117b9921550659834668f4cd1",
        "tp4-fp8-deploy-50k-try2-load-admission": "1ad88f72b85b59a60883938482507673f0051532d029d803f77e94f770742b5d",
        "tp4-fp8-deploy-50k-try5-admission": "d169aeae724cc7d5c3324b3f550d14c8b5382d6c82ccebe90b1f60941c816e31",
        "tp4-fp8-deploy-50k-try5-load-admission": "acfb45a90c9745e69d857fcafd5892ca088b132f12a949ff4560571147e7cdcb",
        "ep4-petit-fp8-deploy-50k-s1-load-admission": "d35c3081503cd61fa18867a1fc52cf56c959945b413ef0c0827e01eaaa79bddc",
        "ep4-petit-fp8-deploy-50k-s3-load-admission": "d6fc5ef83cd906b072757ac1eafd38cf5fca2689fa95501fcc190b2affff6b60",
        "ep4-petit-bf16-cap-load-window": "6af04dc1c67e5782e2874ca311b020770d965c20071261f11cb4c57fdee43d02",
        "ep4-petit-bf16-r3-gsm8k-1-admission": "6d0c3da78f8b70aa58e8bedf981e2654ccadd91b5ce4e7d7ef2125c1d5603aaa",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def recompute(self, name: str) -> dict:
        import gzip

        raw = gzip.decompress((self.WINDOWS / name / "samples.jsonl.gz").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.SAMPLES_SHA256[name], name)
        return self.admission.window_verdict(*self.admission.read_window(self.WINDOWS / name))

    def test_foreign_tenants_formerly_attributed_by_count_are_foreign(self) -> None:
        # The recorded verdicts had "1162601": "count" (250 GiB, another tenant) and "1341988": "count".
        for name, pid in (
            ("ep4-petit-fp8-deploy-50k-s2-load-admission", 1162601),
            ("tp4-fp8-deploy-50k-s4-load-admission", 1341988),
            ("ep4-petit-fp8-deploy-50k-s1-load-admission", 1116736),
        ):
            verdict = self.recompute(name)
            self.assertFalse(verdict["admissible"], name)
            self.assertNotIn(str(pid), verdict["own"]["kfd_pids"], name)
            self.assertTrue(
                all(
                    how.startswith("drm-vram-match:") for how in verdict["own"]["kfd_pids"].values()
                ),
                name,
            )
            kinds = {v["kind"] for v in verdict["violations"] if v.get("pid") == pid}
            self.assertIn("foreign-vram", kinds, name)
            self.assertIn("foreign-appeared", kinds, name)

    def test_clean_windows_stay_admissible(self) -> None:
        for name in (
            "tp4-fp8-deploy-50k-try2-admission",
            "tp4-fp8-deploy-50k-try2-load-admission",
            "tp4-fp8-deploy-50k-try5-admission",
            "tp4-fp8-deploy-50k-try5-load-admission",
        ):
            verdict = self.recompute(name)
            self.assertTrue(verdict["admissible"], name)
            self.assertEqual(verdict["violations"], [], name)
            self.assertEqual(len(verdict["own"]["kfd_pids"]), 8, name)

    def test_clean_ep4_petit_windows_stay_admissible(self) -> None:
        # d3 ep4-petit-fp8-deploy-50k-s3 load window (8 own KFD PIDs: 4 ranks of an earlier server group and the
        # 4 ranks loading); round 0003's admissible EP4 Petit capacity start (load window) and GSM8K measurement.
        for name, own in (
            ("ep4-petit-fp8-deploy-50k-s3-load-admission", 8),
            ("ep4-petit-bf16-cap-load-window", 4),
            ("ep4-petit-bf16-r3-gsm8k-1-admission", 4),
        ):
            verdict = self.recompute(name)
            self.assertTrue(verdict["admissible"], name)
            self.assertEqual(verdict["violations"], [], name)
            self.assertEqual(len(verdict["own"]["kfd_pids"]), own, name)

    def test_every_own_rank_is_matched_and_only_the_foreign_tenant_violates(self) -> None:
        # Own ranks that the greedy pairing left unmatched (so they were foreign and the abort rule would stop our
        # own server): EP4 Petit rank on GPU 3 in s2 (1161137) and s1 (1114273), TP4 rank on GPU 3 in s4 (1340165,
        # GPU 3 only, 0.97 -> 36.2 GiB with its sibling ranks 1340162-1340164). Each window's only arriving
        # violator is the other tenant's 250 GiB process.
        for name, own_rank, foreign in (
            ("ep4-petit-fp8-deploy-50k-s2-load-admission", 1161137, {1162601}),
            ("ep4-petit-fp8-deploy-50k-s1-load-admission", 1114273, {1116736}),
            ("tp4-fp8-deploy-50k-s4-load-admission", 1340165, {1341988}),
        ):
            verdict = self.recompute(name)
            self.assertTrue(
                verdict["own"]["kfd_pids"][str(own_rank)].startswith("drm-vram-match:"), name
            )
            appeared = {v["pid"] for v in verdict["violations"] if v["kind"] == "foreign-appeared"}
            self.assertEqual(appeared, foreign, name)
            self.assertFalse(verdict["admissible"], name)

    def test_read_window_reads_plain_and_archived_samples(self) -> None:
        import gzip
        import shutil

        name = "tp4-fp8-deploy-50k-try2-load-admission"
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            shutil.copy(self.WINDOWS / name / "window.json", out / "window.json")
            (out / "samples.jsonl").write_bytes(
                gzip.decompress((self.WINDOWS / name / "samples.jsonl.gz").read_bytes())
            )
            plain = self.admission.read_window(out)
            self.assertEqual(plain, self.admission.read_window(self.WINDOWS / name))
            written = self.admission.write_verdict(out)
            self.assertTrue(written["admissible"])
            self.assertEqual(json.loads((out / "verdict.json").read_text())["violations"], [])


class LoadWindowAbortReplayTest(unittest.TestCase):
    """The load-window abort (ABORT_RULE) replayed sample by sample over live load windows of campaign
    tokenspeed-dsv41-four-gpu-layouts round 0001 (DeepSeek V4.1 Flash, four MI350X, 2026-11-13; worker
    r0001-s1-serving): the three EP4 Petit (attention DP4) attempts, each stopped by the abort although its own
    verdict is admissible, and the two TP4 starts. Each fixture holds the sealed window.json, samples.jsonl
    (gzip; its SHA-256 is the recorded verdict's samples_file.sha256), the recorded verdict (verdict.recorded.json)
    and, where the live abort fired, abort.json."""

    WINDOWS = Path(__file__).resolve().parent / "fixtures" / "gpu-admission" / "admission-windows"
    EP4 = (
        "ep4-petit-fp8-r0001-s1-load-attempt-1",
        "ep4-petit-fp8-r0001-s1-load-attempt-2",
        "ep4-petit-fp8-r0001-s1-load-attempt-3",
    )
    TP4 = ("tp4-fp8-r0001-s1-load", "tp4-fp8-r0001-s2-load")

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def window(self, name: str) -> tuple[dict, list[dict], dict]:
        import gzip

        recorded = json.loads((self.WINDOWS / name / "verdict.recorded.json").read_text())
        raw = gzip.decompress((self.WINDOWS / name / "samples.jsonl.gz").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), recorded["samples_file"]["sha256"], name)
        meta, samples = self.admission.read_window(self.WINDOWS / name)
        return meta, samples, recorded

    def test_holder_shrinking_as_the_load_window_opens_is_not_foreign(self) -> None:
        # round 0002 (r0002-g2-serving-tp4ep4, 2026-11-14 01:58): the GPU queue's holder child on GPU 2 read
        # 83 GiB in KFD and 133 GiB in DRM fdinfo in the baseline sample only; the live abort counted it
        # foreign for 3 s and stopped our own server.
        window = self.WINDOWS / "tp4ep4-fp8-r0002-g2-s3-load-attempt-1"
        self.assertEqual(json.loads((window / "abort.json").read_text())["pid"], 1188498)
        meta, samples = self.admission.read_window(window)
        self.assertIsNone(self.admission.replay_abort(meta, samples))
        verdict = self.admission.window_verdict(meta, samples)
        self.assertTrue(verdict["own"]["kfd_pids"]["1188498"].startswith("drm-vram-match:"))

    def assert_verdict_unchanged(self, name: str, meta: dict, samples: list[dict], recorded: dict):
        verdict = self.admission.window_verdict(meta, samples)
        # The rule's wording and the load-window fields were added after these windows were recorded.
        later = {"samples_file", "rule", "load_window", "tolerated", "attribution"}
        self.assertEqual(
            {k: v for k, v in verdict.items() if k not in later},
            {k: v for k, v in recorded.items() if k not in later},
            name,
        )
        self.assertTrue(verdict["admissible"], name)
        self.assertEqual(verdict["violations"], [], name)

    def test_strict_attribution_reproduces_the_recorded_ep4_aborts(self) -> None:
        # The diagnosis: with the verdict's strict 2 % match (no slack), the abort fires at the recorded time on a
        # loading own rank (DRM fdinfo VRAM up to 656 MiB above its KFD VRAM at ~9.5 GiB, more than 2 %).
        for name in self.EP4:
            meta, samples, recorded = self.window(name)
            live = json.loads((self.WINDOWS / name / "abort.json").read_text())
            replay = self.admission.replay_abort(meta, samples, match_slack=0)
            self.assertIsNotNone(replay, name)
            self.assertEqual(
                (replay["utc"], replay["foreign_for_s"]), (live["utc"], live["foreign_for_s"])
            )
            strict = self.admission.abort_candidates(meta, samples[: replay["sample"] + 1], 0)
            self.assertIn(live["pid"], strict, name)
            self.assertEqual(strict[live["pid"]]["detail"], live["vram"], name)
            # the aborted PID is one of our own ranks: the whole-window verdict attributes it own
            self.assertTrue(
                recorded["own"]["kfd_pids"][str(live["pid"])].startswith("drm-vram-match:")
            )

    def test_ep4_petit_loads_are_not_aborted_and_verdicts_are_unchanged(self) -> None:
        for name in self.EP4:
            meta, samples, recorded = self.window(name)
            self.assertIsNone(self.admission.replay_abort(meta, samples), name)
            self.assert_verdict_unchanged(name, meta, samples, recorded)

    def test_live_sampler_check_does_not_signal_on_the_ep4_windows(self) -> None:
        # AdmissionWindow._check_abort itself, fed the recorded samples one by one (os.killpg is mocked: nothing
        # is signalled).
        for name in self.EP4:
            meta, samples, _ = self.window(name)
            with tempfile.TemporaryDirectory() as temporary:
                window = self.admission.AdmissionWindow(
                    Path(temporary),
                    meta["gpu_ids"],
                    meta["own_pgids"],
                    abort_pgid=meta["abort"]["pgid"],
                    abort_after=meta["abort"]["after_s"],
                )
                with unittest.mock.patch.object(self.admission.os, "killpg") as killpg:
                    for sample in samples:
                        window._kept.append(sample)
                        window._check_abort(sample["t"])
                        self.assertIsNone(window.aborted, name)
                killpg.assert_not_called()
                self.assertFalse((Path(temporary) / "abort.json").exists(), name)

    def test_tp4_loads_are_unchanged(self) -> None:
        for name in self.TP4:
            meta, samples, recorded = self.window(name)
            self.assertIsNone(self.admission.replay_abort(meta, samples, match_slack=0), name)
            self.assertIsNone(self.admission.replay_abort(meta, samples), name)
            self.assert_verdict_unchanged(name, meta, samples, recorded)
            self.assertEqual(len(recorded["own"]["kfd_pids"]), 8, name)

    @staticmethod
    def with_foreign(samples: list[dict], pid: int, gpu: int, vram: int, start: int) -> list[dict]:
        """The recorded samples with a foreign KFD process (no own process behind it) from sample ``start`` on."""
        out = []
        for index, sample in enumerate(samples):
            sample = json.loads(json.dumps(sample))
            if index >= start:
                sample["kfd"][str(pid)] = {
                    str(gpu): {"vram": vram, "queues": 1, "cu_occupancy": 0, "sdma_us": 0}
                }
            out.append(sample)
        return out

    def test_a_foreign_arrival_during_the_ep4_load_still_aborts(self) -> None:
        # One KFD PID more than our processes: a 4 GiB foreign process appears on GPU 2 in the sample in which the
        # four EP4 ranks appear (attempt 2, sample 28; ranks then 0.14-9.5 GiB, one rank still unpaired under the
        # strict match). It aborts after abort_after (3 s = 6 samples), and the verdict names it.
        meta, samples, _ = self.window("ep4-petit-fp8-r0001-s1-load-attempt-2")
        after = meta["abort"]["after_s"]
        for vram in (4 * GiB, int(9.5 * GiB), 250 * GiB):
            tainted = self.with_foreign(samples, 4_000_000, 2, vram, 28)
            aborted = self.admission.replay_abort(meta, tainted)
            self.assertIsNotNone(aborted, vram)
            self.assertEqual(
                (aborted["pid"], aborted["gpu"], aborted["vram"]), (4_000_000, 2, vram)
            )
            self.assertEqual(aborted["foreign_for_s"], after)
            self.assertEqual(aborted["sample"], 28 + int(after / meta["interval_s"]))
            verdict = self.admission.window_verdict(meta, tainted)
            self.assertFalse(verdict["admissible"])
            self.assertIn(
                ("foreign-appeared", 4_000_000),
                {(v["kind"], v["pid"]) for v in verdict["violations"]},
            )

    def test_a_foreign_arrival_after_all_own_ranks_are_paired_aborts_on_it(self) -> None:
        # Attempt 3 at sample 100: all eight own KFD PIDs are paired (ranks at ~85 GiB). A 2 GiB foreign process on
        # GPU 0 is the PID aborted, 3 s after it appears; one 0.5 GiB process (resident size) never aborts.
        meta, samples, _ = self.window("ep4-petit-fp8-r0001-s1-load-attempt-3")
        tainted = self.with_foreign(samples, 4_000_001, 0, 2 * GiB, 100)
        aborted = self.admission.replay_abort(meta, tainted)
        self.assertEqual((aborted["pid"], aborted["gpu"], aborted["vram"]), (4_000_001, 0, 2 * GiB))
        self.assertEqual(aborted["sample"], 106)
        self.assertEqual(aborted["foreign_for_s"], 3.0)
        small = self.with_foreign(samples, 4_000_002, 0, 512 * MiB, 100)
        self.assertIsNone(self.admission.replay_abort(meta, small))
        self.assertFalse(self.admission.window_verdict(meta, small)["admissible"])

    def test_the_verdict_is_never_stricter_than_the_abort(self) -> None:
        # Two 10.141 GiB ranks against KFD 9.5 and 9.313 GiB (0.64 and 0.83 GiB apart): the abort pairs them, and so
        # does the verdict's second pass (same 1 GiB bound); strictly (match_slack=0, near_slack=0) neither does.
        meta = {
            "gpu_ids": [0, 1],
            "own_pgids": [11],
            "interval_s": 0.5,
            "max_gap_s": 1.0,
            "idle_checks": {"before": {"max_busy": 0}, "after": {"max_busy": 0}},
        }

        def sample(t, kfd):
            own = (
                {
                    str(14 + i): {
                        "pgid": 11,
                        "comm": "rank",
                        "kfd_open": True,
                        "drm_vram": int(10.141 * GiB),
                    }
                    for i in range(2)
                }
                if kfd
                else {}
            )
            return {
                "t": t,
                "utc": f"t+{t}",
                "busy": {"0": 0, "1": 0},
                "own": own,
                "kfd": {str(9010 + i): {str(i): {"vram": int(v * GiB)}} for i, v in enumerate(kfd)},
            }

        samples = [sample(0.0, [])] + [sample(0.5 * i, [9.5, 9.313]) for i in range(1, 9)]
        self.assertEqual(self.admission.abort_candidates(meta, samples), {})
        self.assertIsNone(self.admission.replay_abort(meta, samples, abort_after=3.0))
        self.assertEqual(set(self.admission.abort_candidates(meta, samples, 0)), {9010, 9011})
        self.assertEqual(
            self.admission.VERDICT_NEAR_SLACK_BYTES, self.admission.ABORT_MATCH_SLACK_BYTES
        )
        verdict = self.admission.window_verdict(meta, samples)
        self.assertEqual(
            sorted(verdict["own"]["kfd_pids"].values()), ["drm-vram-near:14", "drm-vram-near:15"]
        )
        self.assertTrue(verdict["admissible"], verdict["violations"])
        strict = self.admission.window_verdict(meta, samples, near_slack=0)
        self.assertEqual(strict["own"]["kfd_pids"], {})
        self.assertFalse(strict["admissible"])
        # beyond the bound (1.14 and 1.24 GiB apart) neither pairs
        samples = [sample(0.0, [])] + [sample(0.5 * i, [9.0, 8.9]) for i in range(1, 9)]
        self.assertEqual(set(self.admission.abort_candidates(meta, samples)), {9010, 9011})
        self.assertEqual(self.admission.window_verdict(meta, samples)["own"]["kfd_pids"], {})

    def test_cli_replay_abort(self) -> None:
        name = self.EP4[0]
        out = subprocess.run(
            [
                sys.executable,
                str(SHARED_DIR / "gpu_admission.py"),
                "window",
                "replay-abort",
                "--out",
                str(self.WINDOWS / name),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(out.stdout)
        self.assertIsNone(result["abort"])
        self.assertEqual(result["recorded_abort"]["pid"], 2870548)
        self.assertEqual(
            result["verdict"], {"admissible": True, "violations": 0, "own_kfd_pids": 8}
        )


class SmallOwnRanksTest(unittest.TestCase):
    """The verdict's second attribution pass (drm-vram-near, VERDICT_NEAR_SLACK_BYTES) over sealed windows of campaign
    tokenspeed-dsv41-four-gpu-layouts round 0002 (2026-11-14, four MI350X): the Gluon Petit MoE layer alone under
    torchrun (worker r0002-g1-petit-layer, dsv41_flash_dspark routing test s2): four ranks of 4.0-4.6 GiB KFD VRAM
    whose DRM fdinfo VRAM is 0.2-0.44 GiB lower, beside the GPU queue's four holders; recorded not admissible with
    every rank foreign. And a TP4 load window (r0004c-d4-decode-both, tp4 s1) in which a foreign tenant's four
    processes appear at 0.78 GiB beside our holders' 0.43 GiB processes and grow to 17 GiB."""

    WINDOWS = Path(__file__).resolve().parent / "fixtures" / "gpu-admission" / "admission-windows"
    PETIT = "petit-layer-dspark-r0002-g1-test-s2"
    RANKS = {"239986", "239987", "239988", "239989"}
    HOLDERS = {"238664", "238665", "238666", "238667"}

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def window(self, name: str) -> tuple[dict, list[dict], dict]:
        import gzip

        recorded = json.loads((self.WINDOWS / name / "verdict.recorded.json").read_text())
        raw = gzip.decompress((self.WINDOWS / name / "samples.jsonl.gz").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), recorded["samples_file"]["sha256"], name)
        meta, samples = self.admission.read_window(self.WINDOWS / name)
        return meta, samples, recorded

    @staticmethod
    def without(verdict: dict) -> dict:
        """The verdict as written to verdict.json (JSON keys), without the file, the rule's wording and the
        load-window fields added after the TP4 window was recorded (and gap_rule, which a measurement window with a
        foreign PID's presence carries since NO_COMPUTE_VISITOR_RULE joined SAMPLER_GAP_RULE)."""
        verdict = json.loads(json.dumps(verdict))
        later = {"samples_file", "rule", "load_window", "tolerated", "attribution", "gap_rule"}
        return {k: v for k, v in verdict.items() if k not in later}

    @staticmethod
    def flagged(verdict: dict) -> set[int]:
        return {v["pid"] for v in verdict["violations"] if v.get("pid") is not None}

    def test_small_own_ranks_are_admitted(self) -> None:
        meta, samples, recorded = self.window(self.PETIT)
        self.assertFalse(recorded["admissible"])
        self.assertEqual(self.flagged(recorded), {int(pid) for pid in self.RANKS})
        # near_slack=0 is the verdict before the second pass: it reproduces the recorded one exactly
        strict = self.admission.window_verdict(meta, samples, near_slack=0)
        self.assertEqual(self.without(strict), self.without(recorded))
        verdict = self.admission.window_verdict(meta, samples)
        self.assertTrue(verdict["admissible"])
        self.assertEqual(verdict["violations"], [])
        own = verdict["own"]["kfd_pids"]
        self.assertEqual(set(own), self.RANKS | self.HOLDERS)
        for pid in self.HOLDERS:  # the relative match's pairings are unchanged
            self.assertEqual(own[pid], recorded["own"]["kfd_pids"][pid])
        ranks = {"1293408", "1293409", "1293410", "1293411"}
        for pid in self.RANKS:
            how, _, process = own[pid].partition(":")
            self.assertEqual((how, process in ranks), ("drm-vram-near", True), pid)

    def test_the_abort_stays_more_tolerant_than_the_verdict(self) -> None:
        meta, samples, _ = self.window(self.PETIT)
        for index in range(len(samples)):
            self.assertEqual(self.admission.abort_candidates(meta, samples[: index + 1]), {}, index)

    def test_a_foreign_small_process_beside_small_own_ranks_is_caught(self) -> None:
        meta, samples, _ = self.window(self.PETIT)
        with_foreign = LoadWindowAbortReplayTest.with_foreign
        # After the ranks are attributed (sample 12, ranks at 4.0-4.15 GiB KFD): a 0.5 / 1.08 GiB process matches
        # no free own process; a 4.1 / 4.4 GiB one (rank size, within 2 % of a rank's DRM VRAM in some sample)
        # makes nine own-looking KFD PIDs against eight own processes, so no rank keeps drm-vram-near.
        for start in (8, 10, 12, 20):
            for vram in (512 * MiB, int(1.084 * GiB), int(4.1 * GiB), int(4.4 * GiB)):
                tainted = with_foreign(samples, 4_000_003, 1, vram, start)
                verdict = self.admission.window_verdict(meta, tainted)
                self.assertFalse(verdict["admissible"], (start, vram))
                self.assertTrue(self.flagged(verdict), (start, vram))
        tainted = with_foreign(samples, 4_000_003, 1, int(1.084 * GiB), 12)
        verdict = self.admission.window_verdict(meta, tainted)
        self.assertEqual(self.flagged(verdict), {4_000_003})
        self.assertIn(
            ("foreign-appeared", 4_000_003), {(v["kind"], v["pid"]) for v in verdict["violations"]}
        )

    def test_a_foreign_process_present_at_window_start_is_still_foreign(self) -> None:
        meta, samples, _ = self.window(self.PETIT)
        tainted = LoadWindowAbortReplayTest.with_foreign(samples, 4_000_004, 1, int(1.084 * GiB), 0)
        verdict = self.admission.window_verdict(meta, tainted)
        self.assertFalse(verdict["admissible"])
        self.assertIn(4_000_004, verdict["foreign_at_start"])
        self.assertNotIn("4000004", verdict["own"]["kfd_pids"])
        self.assertIn(
            ("foreign-vram", 4_000_004), {(v["kind"], v["pid"]) for v in verdict["violations"]}
        )
        for vram in (512 * MiB, int(4.1 * GiB)):
            tainted = LoadWindowAbortReplayTest.with_foreign(samples, 4_000_004, 1, vram, 0)
            self.assertFalse(self.admission.window_verdict(meta, tainted)["admissible"], vram)

    def test_rendered_verdict_names_the_violating_pids(self) -> None:
        meta, samples, recorded = self.window("tp4-fp8-r0004c-d4-s1-load-foreign")
        lines = self.admission.render_verdict(recorded).splitlines()
        self.assertEqual(lines[-1], "violating pids=[2480707, 2480708, 2480709, 2480710]")
        verdict = self.admission.window_verdict(*self.window(self.PETIT)[:2])
        self.assertEqual(
            self.admission.render_verdict(verdict).splitlines()[-1], "violating pids=[]"
        )

    def test_cli_verdict_near_slack(self) -> None:
        import gzip
        import shutil

        source = self.WINDOWS / self.PETIT
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            shutil.copy(source / "window.json", out / "window.json")
            (out / "samples.jsonl").write_bytes(
                gzip.decompress((source / "samples.jsonl.gz").read_bytes())
            )
            command = [sys.executable, str(SHARED_DIR / "gpu_admission.py"), "window", "verdict"]
            near = subprocess.run(command + ["--out", str(out)], capture_output=True, text=True)
            self.assertEqual(near.returncode, 0, near.stdout + near.stderr)
            self.assertTrue(near.stdout.startswith("admissible=True"))
            strict = subprocess.run(
                command + ["--out", str(out), "--near-slack", "0"], capture_output=True, text=True
            )
            self.assertEqual(strict.returncode, 3, strict.stdout + strict.stderr)
            self.assertIn("violations=128 ", strict.stdout)

    def test_a_real_small_foreign_tenant_stays_foreign(self) -> None:
        meta, samples, recorded = self.window("tp4-fp8-r0004c-d4-s1-load-foreign")
        verdict = self.admission.window_verdict(meta, samples)
        self.assertEqual(self.without(verdict), self.without(recorded))
        self.assertFalse(verdict["admissible"])
        self.assertEqual(self.flagged(verdict), {2480707, 2480708, 2480709, 2480710})

    SMOKE = "graph-event-smoke-r0002-g4-s1"
    SMOKE_PID = (
        803710  # KFD PID of the smoke process 1371518 (one torch process on GPU 0 of a 4-GPU claim)
    )

    def test_a_single_small_own_process_is_admitted(self) -> None:
        # graph_event_smoke.py (r0002-g4 s1): KFD 0.715-1.643 GiB, its DRM fdinfo VRAM 0.508-0.677 GiB lower in
        # every sample; recorded not admissible (512 MiB bound) with that PID the only violator.
        meta, samples, recorded = self.window(self.SMOKE)
        self.assertFalse(recorded["admissible"])
        self.assertEqual(self.flagged(recorded), {self.SMOKE_PID})
        self.assertEqual(
            self.without(self.admission.window_verdict(meta, samples, near_slack=512 << 20)),
            self.without(recorded),
        )
        verdict = self.admission.window_verdict(meta, samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertEqual(verdict["own"]["kfd_pids"][str(self.SMOKE_PID)], "drm-vram-near:1371518")
        offsets = self.admission.vram_offsets(meta, samples)["own"][str(self.SMOKE_PID)]
        self.assertGreater(offsets["needed"], 512 << 20)
        self.assertGreater(offsets["offset_max"], int(0.6 * GiB))
        self.assertLess(offsets["offset_max"], int(0.7 * GiB))

    def test_a_foreign_small_process_with_no_free_own_process_is_foreign(self) -> None:
        # A foreign process within 1 GiB of the smoke process's DRM VRAM. Once the smoke PID holds the only small
        # own process (after sample 3), the foreign PID has no own process free and is foreign; arriving in the
        # same sample as the smoke process, the one-to-one pairing gives that own process to one of the two KFD
        # PIDs and the other is foreign: never both own, never admissible. Present before the window, at most
        # 1 GiB and unchanged, it is a resident (rule (a)), never own.
        meta, samples, _ = self.window(self.SMOKE)
        with_foreign = LoadWindowAbortReplayTest.with_foreign
        for start in (0, 3, 4, 5):
            for vram in (int(0.3 * GiB), int(0.9 * GiB), int(1.3 * GiB)):
                tainted = with_foreign(samples, 4_000_005, 1, vram, start)
                verdict = self.admission.window_verdict(meta, tainted)
                own = verdict["own"]["kfd_pids"]
                self.assertFalse({"4000005", str(self.SMOKE_PID)} <= set(own), (start, vram))
                if start == 0:
                    self.assertNotIn("4000005", own, vram)
                    if vram <= GiB:
                        self.assertIn("4000005", verdict["residents"])
                        continue
                self.assertFalse(verdict["admissible"], (start, vram))
                flagged = self.flagged(verdict)
                if start == 3:
                    self.assertEqual(len(flagged & {4_000_005, self.SMOKE_PID}), 1, (start, vram))
                else:
                    self.assertEqual(flagged, {4_000_005}, (start, vram))

    def test_offsets_of_small_own_ranks_and_of_a_foreign_tenant(self) -> None:
        meta, samples, _ = self.window(self.PETIT)
        result = self.admission.vram_offsets(meta, samples)
        self.assertEqual(set(result["own"]), self.RANKS | self.HOLDERS)
        self.assertEqual(result["foreign"], {})
        for pid in self.HOLDERS:  # matched within 2 %: no absolute bound needed
            self.assertEqual(result["own"][pid]["needed"], 0)
        for pid in self.RANKS:  # KFD above DRM by a few hundred MiB, more than 2 % in every sample
            entry = result["own"][pid]
            self.assertGreater(entry["needed"], 0)
            self.assertLessEqual(entry["needed"], self.admission.VERDICT_NEAR_SLACK_BYTES)
            self.assertGreater(entry["offset_median"], 0)
        summary = self.admission.offsets_summary({self.PETIT: result})
        self.assertEqual(summary["own_pids"], 8)
        self.assertEqual(summary["own_needing_absolute_bound"], 4)
        meta, samples, _ = self.window("tp4-fp8-r0004c-d4-s1-load-foreign")
        result = self.admission.vram_offsets(meta, samples)
        tenant = {"2480707", "2480708", "2480709", "2480710"}
        self.assertEqual(set(result["foreign"]) & tenant, tenant)
        for pid in tenant:  # our holders keep their own processes: none is ever free for the tenant
            self.assertIsNone(result["foreign"][pid]["nearest_free_own"])


ALL_GPUS = tuple(range(8))


class PlacementAttributionTest(unittest.TestCase):
    """PLACEMENT_RULE: a PID-namespaced container whose own ranks have no DRM fdinfo VRAM to match (KFD reports
    host PIDs /proc cannot resolve). Server group 11: launcher 11 and eight ranks 12..19 with /dev/kfd open;
    KFD host PIDs 9000+gpu, one per GPU, on all eight GPUs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.admission = load_module("gpu_admission", SHARED_DIR / "gpu_admission.py")

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.host = FakeHost(Path(self.temporary.name))
        self.host.own(11, 1, 11)
        for rank in range(8):
            self.host.own(12 + rank, 11, 11, kfd_open=True)  # no drm-memory-vram line

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def sample(self, t: float, gpus=ALL_GPUS) -> dict:
        sample = self.admission.window_sample(self.host.roots, 8, list(gpus), [11])
        sample["t"], sample["utc"] = t, f"t+{t}"
        return json.loads(json.dumps(sample))

    def meta(self, load: bool, gpus=ALL_GPUS, attribution: str = "placement") -> dict:
        return {
            "gpu_ids": list(gpus),
            "gpu_count": 8,
            "own_pgids": [11],
            "interval_s": 0.5,
            "max_gap_s": 1.0,
            "load": load,
            "attribution": attribution,
            "idle_checks": {"before": {"max_busy": 0}, "after": {"max_busy": 0}},
        }

    def ranks(self, gpus=ALL_GPUS, vram: int = 200 * GiB) -> None:
        for gpu in gpus:
            self.host.kfd(9000 + gpu, gpu, vram, cu=None)

    def kinds(self, verdict) -> set:
        return {v["kind"] for v in verdict["violations"]}

    def test_load_window_admits_one_owner_per_gpu_from_an_empty_host(self) -> None:
        samples = [self.sample(0.0)]
        self.ranks(range(4), 1 * GiB)
        samples.append(self.sample(0.5))
        self.ranks(range(8))
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.admission.window_verdict(self.meta(True), samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.assertEqual(verdict["attribution"], "placement")
        self.assertEqual(
            verdict["own"]["kfd_pids"], {str(9000 + g): f"placement:gpu{g}" for g in range(8)}
        )
        # the DRM-VRAM rule cannot attribute these ranks: recorded as the cross-check, not used
        self.assertEqual(verdict["cross_check"]["attribution"], "drm-vram")
        self.assertFalse(verdict["cross_check"]["admissible"])
        self.assertEqual(verdict["cross_check"]["kfd_pids"], {})
        drm = self.admission.window_verdict(self.meta(True, attribution="drm-vram"), samples)
        self.assertFalse(drm["admissible"])
        self.assertEqual(drm["attribution"], "drm-vram")
        self.assertNotIn("cross_check", drm)

    def test_an_owner_before_the_start_makes_the_load_inadmissible(self) -> None:
        self.host.kfd(
            7777, 5, 300 * MiB, cu=None
        )  # small, would be a tolerated resident under drm-vram
        samples = [self.sample(0.0)]
        self.ranks(range(5))
        self.ranks(range(6, 8))
        samples += [self.sample(0.5), self.sample(1.0)]
        verdict = self.admission.window_verdict(self.meta(True), samples)
        self.assertFalse(verdict["admissible"])
        self.assertIn("placement-owner-before-start", self.kinds(verdict))
        self.assertIn("placement-rank-missing", self.kinds(verdict))  # GPU 5 has two owners
        self.assertIn("7777", self.admission.window_foreign_pids(verdict))

    def test_a_failed_load_keeps_its_own_ranks_and_says_it_failed(self) -> None:
        # The server's ranks start, then the server exits before readiness: none of our processes holds
        # /dev/kfd at the window's end. Its ranks were alone on their GPUs while they lived, so they are
        # ours, not foreign; the window fails because the load did.
        samples = [self.sample(0.0)]
        self.ranks()
        samples += [self.sample(0.5), self.sample(1.0)]
        self.host.kfd_gone(9001)  # the faulting rank goes first
        samples.append(self.sample(1.5))
        for gpu in ALL_GPUS:
            if gpu != 1:
                self.host.kfd_gone(9000 + gpu)
        for rank in range(8):
            (self.host.roots["proc"] / str(12 + rank) / "fd" / "3").unlink()
        samples.append(self.sample(2.0))
        verdict = self.admission.window_verdict(self.meta(True), samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(
            verdict["own"]["kfd_pids"], {str(9000 + g): f"placement:gpu{g}" for g in range(8)}
        )
        self.assertEqual(self.admission.window_foreign_pids(verdict), [])
        self.assertIn("placement-load-failed", self.kinds(verdict))
        self.assertNotIn("foreign-appeared", self.kinds(verdict))
        # A process that left and came back on a GPU during a failed load is not one of our ranks.
        samples = [self.sample(0.0)]
        self.host.kfd(4444, 2, 10 * GiB, cu=None)
        samples.append(self.sample(0.5))
        self.host.kfd_gone(4444)
        samples.append(self.sample(1.0))
        self.host.kfd(4444, 2, 10 * GiB, cu=None)
        samples.append(self.sample(1.5))
        verdict = self.admission.window_verdict(self.meta(True), samples)
        self.assertIn("4444", self.admission.window_foreign_pids(verdict))

    def test_samples_record_eviction_time_and_gtt_use(self) -> None:
        self.ranks((0, 1))
        stats = self.host.roots["process"] / "9001" / "stats_1001"
        stats.mkdir()
        (stats / "evicted_ms").write_text("1500\n")
        device = self.host.root / "pci" / "0000:10:00.0"
        (device / "mem_info_gtt_used").write_text(f"{3 * GiB}\n")
        (device / "mem_info_vram_used").write_text(f"{200 * GiB}\n")
        memory = self.sample(0.0)["memory"]
        self.assertEqual(memory["evicted_ms"], {"9001": {"1": 1500}})  # 9000 exposes no evicted_ms
        self.assertEqual(memory["gtt_used"], {"1": 3 * GiB})
        self.assertEqual(memory["vram_used"], {"1": 200 * GiB})

    def test_samples_name_the_physical_gpu_of_each_own_process(self) -> None:
        # A rank under a permuted HIP_VISIBLE_DEVICES: its VRAM is on PCI 0000:20:00.0 (GPU 2), with a
        # small client on GPU 0; a process whose VRAM ties on two devices names none.
        fdinfo = self.host.roots["proc"] / "12" / "fdinfo"
        for fd, pdev, amount in (("5", "0000:20:00.0", "200 GiB"), ("6", "0000:00:00.0", "512 MiB")):
            (fdinfo / fd).write_text(f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-memory-vram:\t{amount}\n")
        fdinfo = self.host.roots["proc"] / "13" / "fdinfo"
        for fd, pdev in (("5", "0000:30:00.0"), ("6", "0000:40:00.0")):
            (fdinfo / fd).write_text(f"drm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-memory-vram:\t3 GiB\n")
        own = self.sample(0.0)["own"]
        self.assertEqual(own["12"]["drm_gpu"], 2)
        self.assertEqual(own["12"]["drm_vram_by_pdev"], {"0000:00:00.0": 512 * MiB, "0000:20:00.0": 200 * GiB})
        self.assertIsNone(own["13"]["drm_gpu"])
        self.assertNotIn("drm_gpu", own["14"])  # no DRM VRAM

    def test_a_server_that_exits_during_a_measurement_window_keeps_its_ranks_and_says_so(self) -> None:
        # The server runs, then exits (a crash, or the run's deadline stopping it) before the window closes;
        # another tenant takes GPU 3 once our rank there is gone and is still on it at the window's end.
        self.ranks()
        samples = [self.sample(0.0), self.sample(0.5)]
        for gpu in ALL_GPUS:
            self.host.kfd_gone(9000 + gpu)
        for rank in range(8):
            (self.host.roots["proc"] / str(12 + rank) / "fd" / "3").unlink()
        self.host.kfd(5557, 3, 40 * GiB, cu=None)
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.admission.window_verdict(self.meta(False), samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(
            verdict["own"]["kfd_pids"], {str(9000 + g): f"placement:gpu{g}" for g in range(8)}
        )
        self.assertEqual(self.admission.window_foreign_pids(verdict), ["5557"])
        self.assertIn("placement-server-exited", self.kinds(verdict))

    def test_a_rank_that_crashes_during_a_measurement_window_is_ours_and_reported_once(self) -> None:
        # Rank 6 aborts (out of device memory) while the other seven keep serving. Its process closes /dev/kfd
        # first; the driver reaps its KFD entry a few samples later. It was alone on GPU 6 from the window's
        # first sample, so it is our rank that exited, not a foreign process, and GPU 6 is not "missing a
        # rank" from sample 0; the window still fails, with one placement-rank-exited.
        self.ranks()
        samples = [self.sample(0.0), self.sample(0.5)]
        (self.host.roots["proc"] / "18" / "fd" / "3").unlink()
        samples += [self.sample(1.0), self.sample(1.5)]
        self.host.kfd_gone(9006)
        samples += [self.sample(2.0), self.sample(2.5)]
        verdict = self.admission.window_verdict(self.meta(False), samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(
            verdict["own"]["kfd_pids"], {str(9000 + g): f"placement:gpu{g}" for g in range(8)}
        )
        self.assertEqual(self.admission.window_foreign_pids(verdict), [])
        exited = [v for v in verdict["violations"] if v["kind"] == "placement-rank-exited"]
        self.assertEqual([(v["own_pid"], v["gpu"], v["sample"]) for v in exited], [(9006, 6, 4)])
        self.assertNotIn("placement-rank-missing", self.kinds(verdict))
        # The same disappearance with no drop in our /dev/kfd holders is not ours.
        self.tearDown()
        self.setUp()
        self.ranks()
        samples = [self.sample(0.0), self.sample(0.5)]
        self.host.kfd_gone(9006)
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.admission.window_verdict(self.meta(False), samples)
        self.assertIn("9006", self.admission.window_foreign_pids(verdict))
        self.assertNotIn("placement-rank-exited", self.kinds(verdict))
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_a_brief_small_extra_process_during_load_is_not_tolerated(self) -> None:
        samples = [self.sample(0.0)]
        self.ranks()
        self.host.kfd(8888, 3, 100 * MiB, cu=None)
        samples.append(self.sample(0.5))
        self.host.kfd_gone(8888)
        samples.append(self.sample(1.0))
        verdict = self.admission.window_verdict(self.meta(True), samples)
        self.assertFalse(verdict["admissible"])
        self.assertEqual(verdict["tolerated"], {})
        self.assertIn("8888", self.admission.window_foreign_pids(verdict))
        # GPU 3's rank shared its GPU with the extra process: not attributed either
        self.assertNotIn("9003", verdict["own"]["kfd_pids"])

    def test_measurement_window_needs_exactly_one_own_owner_per_gpu_throughout(self) -> None:
        self.ranks()
        samples = [self.sample(0.0), self.sample(0.5)]
        verdict = self.admission.window_verdict(self.meta(False), samples)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        self.host.kfd(5555, 2, 40 * GiB, cu=None)  # another tenant joins GPU 2
        foreign = self.admission.window_verdict(self.meta(False), [*samples, self.sample(1.0)])
        self.assertFalse(foreign["admissible"])
        self.assertIn("5555", self.admission.window_foreign_pids(foreign))
        # GPU 2's rank, there since the first sample, stays its own KFD PID (PLACEMENT_INCUMBENT_MEASUREMENT_RULE)
        self.assertEqual(foreign["own"]["kfd_pids"]["9002"], "placement:gpu2")
        self.assertNotIn("placement-rank-missing", self.kinds(foreign))
        self.host.kfd_gone(5555)
        self.host.kfd_gone(9006)  # a rank exits during the window
        missing = self.admission.window_verdict(self.meta(False), [*samples, self.sample(1.0)])
        self.assertFalse(missing["admissible"])
        self.assertEqual(
            {v.get("gpu") for v in missing["violations"] if v["kind"] == "placement-rank-missing"},
            {6},
        )

    def test_a_process_replacing_a_rank_between_samples_is_foreign(self) -> None:
        # a rank exits and another tenant takes its GPU between two samples: each is alone on GPU 6 in the
        # samples it appears in, but neither is in every sample of the measurement window, so neither is own
        self.ranks()
        samples = [self.sample(0.0), self.sample(0.5)]
        self.host.kfd_gone(9006)
        self.host.kfd(5556, 6, 40 * GiB, cu=None)
        samples += [self.sample(1.0), self.sample(1.5)]
        verdict = self.admission.window_verdict(self.meta(False), samples)
        self.assertFalse(verdict["admissible"])
        self.assertNotIn("5556", verdict["own"]["kfd_pids"])
        self.assertNotIn("9006", verdict["own"]["kfd_pids"])
        self.assertIn("5556", self.admission.window_foreign_pids(verdict))
        self.assertIn("placement-rank-missing", self.kinds(verdict))

    def test_owners_beyond_our_kfd_processes_and_a_partial_gpu_set_are_inadmissible(self) -> None:
        self.ranks()
        for rank in range(
            4
        ):  # only four of our processes have /dev/kfd open: eight owners are not all ours
            fd = self.host.roots["proc"] / str(16 + rank) / "fd" / "3"
            fd.unlink()
        verdict = self.admission.window_verdict(self.meta(False), [self.sample(0.0)])
        self.assertIn("placement-more-owners-than-own-processes", self.kinds(verdict))
        partial = self.admission.window_verdict(
            self.meta(False, gpus=range(4)), [self.sample(0.0, gpus=range(4))]
        )
        self.assertIn("placement-not-all-gpus", self.kinds(partial))

    def test_window_records_its_attribution_and_owners_after_stop(self) -> None:
        out = Path(self.temporary.name) / "window"
        window = self.admission.AdmissionWindow(
            out, list(range(8)), [11], interval=0.05, roots=self.host.roots, idle_reads=1,
            attribution="placement",
        )  # fmt: skip
        self.ranks()
        window.start()
        time.sleep(0.2)
        verdict = window.stop()
        meta = json.loads((out / "window.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["attribution"], "placement")
        self.assertEqual(meta["placement_rule"], self.admission.PLACEMENT_RULE)
        self.assertTrue(verdict["admissible"], verdict["violations"])
        recomputed = self.admission.window_verdict(*self.admission.read_window(out))
        self.assertEqual(recomputed["attribution"], "placement")
        with self.assertRaises(ValueError):
            self.admission.AdmissionWindow(out, [0], [11], attribution="count")
        left = self.admission.owners_after_stop(self.host.roots, 8, timeout=0.0)
        self.assertFalse(left["clean"])
        self.assertEqual(sorted(left["owners"]), [str(9000 + g) for g in range(8)])
        for gpu in range(8):
            self.host.kfd_gone(9000 + gpu)
        self.assertTrue(self.admission.owners_after_stop(self.host.roots, 8, timeout=0.0)["clean"])


if __name__ == "__main__":
    unittest.main()
