"""manage_server.py's host-memory rule (HOST_MEMORY_RULE), the VRAM-release wait of `stop` and the run record's time
zone. No GPU, no server: fake checkpoints, NUMA nodes, KFD topology and process roots. AMD_TRACKING_ROOT names the
amd-tracking checkout manage_server.py needs; without it every test is skipped.

Night 1's failure (dsv41-mi355-c64-384 round 0001, r1-m-c128): the C=128 DP2TP2 server on GPUs 4,5 (NUMA node 1)
was still pinning its host Engram tables 35 min after the spawn, RSS growing ~60 MB/s with ~51 GB free on node 1,
and failed only at the 2400 s readiness timeout.
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
PORT = HERE / "manage_server.py"
AMD = os.environ.get("AMD_TRACKING_ROOT")
GB = 10**9
# DeepSeek-V4.1-Flash-1017's Engram tables (model.safetensors shard headers): layer 1 and layer 14
ROWS = {"layers.1.engram.embed": 384006168, "layers.14.engram.embed": 384016682}


class FakeClock:
    """A stand-in for the time module of a polling loop: monotonic() reads the fake time, sleep(s) advances it by s
    and then runs each event whose time has come, once, in the caller's thread. Times and steps are binary
    fractions, so the sums are exact."""

    def __init__(self, events: dict) -> None:
        self.now, self.sleeps, self.events = 0.0, [], dict(events)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        for at in sorted(t for t in self.events if t <= self.now):
            self.events.pop(at)()


def load_port():
    spec = importlib.util.spec_from_file_location("manage_server_port", PORT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_checkpoint(directory: Path, rows: dict[str, int], dim: int = 256) -> None:
    """A checkpoint of only safetensors headers (no data) with the Engram tables' shapes."""
    directory.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    header = {}
    offset = 0
    for prefix, count in rows.items():
        for part, width, dtype in (("weight", dim, "F8_E4M3"), ("scale", dim // 32, "F8_E8M0")):
            size = count * width
            header[f"{prefix}.{part}"] = {"dtype": dtype, "shape": [count, width], "data_offsets": [offset, offset + size]}
            weight_map[f"{prefix}.{part}"] = "model-00001.safetensors"
            offset += size
    raw = json.dumps(header).encode()
    (directory / "model-00001.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def write_nodes(root: Path, free: dict[int, int], file_pages: int = 0, total: int = 1585 * GB) -> None:
    for node, value in free.items():
        d = root / f"node{node}"
        d.mkdir(parents=True, exist_ok=True)
        kb = lambda b: b // 1024  # noqa: E731
        (d / "meminfo").write_text(
            f"Node {node} MemTotal:       {kb(total)} kB\nNode {node} MemFree:        {kb(value)} kB\n"
            f"Node {node} Active(file):   {kb(file_pages)} kB\nNode {node} Inactive(file): 0 kB\n"
            f"Node {node} Shmem:          {kb(1500 * GB)} kB\nNode {node} SReclaimable:   0 kB\n")


def write_topology(root: Path) -> None:
    """KFD topology of this host: CPU nodes 0, 1; GPU ordinals 0-3 on NUMA 0, 4-7 on NUMA 1."""
    for cpu in (0, 1):
        d = root / str(cpu)
        (d / "io_links" / "0").mkdir(parents=True)
        (d / "gpu_id").write_text("0\n")
        (d / "properties").write_text("simd_count 0\n")
        (d / "io_links" / "0" / "properties").write_text(f"type 1\nnode_to {1 - cpu}\n")
    for ordinal in range(8):
        d = root / str(ordinal + 2)
        (d / "io_links" / "0").mkdir(parents=True)
        (d / "gpu_id").write_text(f"{1000 + ordinal}\n")
        (d / "properties").write_text(f"simd_count 1024\nlocation_id {ordinal * 4096}\n")
        (d / "io_links" / "0" / "properties").write_text(f"type 2\nnode_to {0 if ordinal < 4 else 1}\n")


@unittest.skipUnless(AMD, "set AMD_TRACKING_ROOT to an amd-tracking checkout")
class HostMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = load_port()

    def record(self, model: Path, tp: str = "1", layout: str = "sharded", engine: str | None = None) -> dict:
        argv = ["serve", "--model", str(model), "--attn-tp-size", tp, "--data-parallel-size", "2",
                "--engram-host-table", "--engram-host-table-layout", layout]
        return {"argv": argv, **({"engine": engine} if engine else {})}

    def test_need_of_the_dp2tp2_server_is_the_whole_table_per_rank(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            model = Path(name) / "ckpt"
            write_checkpoint(model, ROWS)
            need = self.m.derive_host_memory_need(self.record(model), 2)
        engram = sum(rows * (256 + 8) for rows in ROWS.values())
        self.assertEqual(engram, 202_758_032_400)  # 202.76 GB a rank: 2 x [384M, 256] FP8 + E8M0 scales
        self.assertEqual(need["parts"]["engram_per_rank"], engram)
        self.assertEqual(need["per_rank_bytes"], engram + self.m.TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES)
        self.assertEqual(need["parts"]["engram_layout"], "sharded")

    def test_other_pinned_covers_every_recorded_snapshot_reservation(self) -> None:
        """The constant is an upper bound of the "snapshot reservation=" TokenSpeed servers logged, in decimal GB
        (campaign DP2TP2 at C=64/256/384; the baseline build's TP2 C=64 and DP2 C=128/256/384 at 2 GPUs)."""
        logged_gb = (4.57, 4.36, 4.02, 5.04, 4.51, 4.22, 3.88)
        self.assertGreater(self.m.TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES, max(logged_gb) * 1e9)

    def test_need_shards_by_attention_tp_and_shared_counts_the_table_once(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            model = Path(name) / "ckpt"
            write_checkpoint(model, {"layers.1.engram.embed": 1001})
            tp2 = self.m.derive_host_memory_need(self.record(model, tp="2"), 2)
            shared = self.m.derive_host_memory_need(self.record(model, layout="shared"), 2)
            auto_tp1 = self.m.derive_host_memory_need(self.record(model, layout="auto"), 2)
            vllm = self.m.derive_host_memory_need(self.record(model, engine="vllm"), 2)
        self.assertEqual(tp2["parts"]["engram_per_rank"], 501 * 264)
        self.assertEqual(shared["parts"]["engram_per_rank"], -(-1001 * 264 // 2))
        self.assertEqual(auto_tp1["parts"]["engram_layout"], "shared")
        self.assertEqual(vllm["per_rank_bytes"], 0)
        self.assertEqual(self.m.derive_host_memory_need(None, 2)["per_rank_bytes"], 0)

    def test_gpu_numa_nodes_from_the_kfd_topology(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            write_topology(Path(name))
            nodes = self.m.gpu_numa_nodes(Path(name), 8, [0, 3, 4, 5])
        self.assertEqual(nodes, {"0": 0, "3": 0, "4": 1, "5": 1})

    def test_the_check_refuses_night_1s_node_and_admits_a_free_one(self) -> None:
        need = {"per_rank_bytes": 207_758_032_400}
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            write_nodes(root / "nodes", {0: 900 * GB, 1: 51 * GB})
            (root / "proc").mkdir()
            (root / "proc" / "meminfo").write_text(
                f"MemTotal: {3170 * GB // 1024} kB\nMemFree: {297 * GB // 1024} kB\nMemAvailable: {836 * GB // 1024} kB\n")
            memory = self.m.host_numa_memory(root / "nodes", root / "proc")
        refused = self.m.host_memory_check(need, memory, {"4": 1, "5": 1}, "gpu-node", None)
        self.assertEqual(refused["status"], "refused")
        self.assertEqual(refused["reason"],
                         "host-memory: node 1 available 51.0 GB < need 2x 207.8 GB + margin 79.2 GB (MemFree 51.0 GB)")
        self.assertEqual(self.m.host_memory_check(need, memory, {"0": 0, "1": 0}, "gpu-node", None)["status"], "ok")
        # scope host: night 1's host MemAvailable (836 GB) holds 2 x 207.8 GB + 158.5 GB
        self.assertEqual(self.m.host_memory_check(need, memory, {"4": 1, "5": 1}, "host", None)["status"], "ok")
        self.assertEqual(self.m.host_memory_check({"per_rank_bytes": 0}, memory, {"4": 1}, "gpu-node", None)["status"],
                         "not-checked")
        # a topology without the GPUs' NUMA nodes: the host alone is checked
        unknown = self.m.host_memory_check(need, memory, {"4": None, "5": None}, "gpu-node", None)
        self.assertEqual(unknown["status"], "ok")
        self.assertEqual(unknown["checks"][0], {"node": None, "gpus_without_numa_node": ["4", "5"], "checked": "host only"})
        # nothing read (a fake proc root, no NUMA sysfs): recorded, not refused
        blind = self.m.host_memory_check(need, {"nodes": {}, "host": {}}, {"4": 1}, "gpu-node", None)
        self.assertEqual(blind["status"], "ok")
        self.assertEqual(blind["checks"][-1]["node"], "host")

    def test_a_shared_table_of_several_ranks_is_a_file_each_table_needs_room_for(self) -> None:
        """TokenSpeed main's shared layout at DEP8 (attention TP1, eight ranks, no NVIDIA cuMem): the whole table
        once a host (8 x 25.34 GB of Engram a rank) and, since several ranks map it, one file a table in
        --engram-host-table-dir or the first directory with its bytes + 1 GiB free (_host_table_dir), table after
        table. This host on 2026-12-24: /dev/shm 14.9 GB free, /scratch and /tmp one overlay with 93.8 GB."""
        argv = ["serve", "--attn-tp-size", "1", "--data-parallel-size", "8", "--engram-host-table",
                "--engram-host-table-layout"]
        with tempfile.TemporaryDirectory() as name:
            model = Path(name) / "ckpt"
            write_checkpoint(model, ROWS)
            argv[1:1] = ["--model", str(model)]
            shared = self.m.derive_host_memory_need({"argv": argv + ["shared"]}, 8)
            auto = self.m.derive_host_memory_need({"argv": argv + ["auto"]}, 8)
            one = self.m.derive_host_memory_need({"argv": argv + ["shared"]}, 1)
            sharded = self.m.derive_host_memory_need({"argv": argv + ["sharded"]}, 8)
            cumem = self.m.derive_host_memory_need({"argv": argv + ["shared", "--engram-host-table-alloc", "cumem"]}, 8)
            given = self.m.derive_host_memory_need({"argv": argv + ["shared", "--engram-host-table-dir", "/big"]}, 8)
        tables = [{"table": "layers.1.engram.embed", "bytes": 101_377_628_352},
                  {"table": "layers.14.engram.embed", "bytes": 101_380_404_048}]
        self.assertEqual(shared["parts"]["engram_per_rank"], 25_344_754_050)  # 202.76 GB once over 8 ranks
        self.assertEqual(shared["parts"]["engram_shared_files"], {"dir": None, "tables": tables})
        self.assertEqual(auto["parts"]["engram_shared_files"], shared["parts"]["engram_shared_files"])
        self.assertEqual(given["parts"]["engram_shared_files"], {"dir": "/big", "tables": tables})
        for need in (one, sharded, cumem):  # anonymous memory, a rank's own, or cuMem: no file
            self.assertNotIn("engram_shared_files", need["parts"])
        self.assertIsNone(self.m.engram_host_table_dirs_check(sharded))

        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            shm, scratch, tmp, big, server_tmp = (root / d for d in ("shm", "scratch", "tmp", "big", "server-tmp"))
            for d in (shm, scratch, tmp, big, server_tmp):
                d.mkdir()
            dirs = (str(shm), str(scratch), str(tmp))
            device = {str(shm): "shm", str(scratch): "root", str(tmp): "root", str(big): "big", str(server_tmp): "big",
                      "/tmp": "root"}  # the server's temporary directory without TMPDIR

            def check(need, free, environment=None):
                usage = lambda d: mock.Mock(free=free[device[d]])  # noqa: E731
                return self.m.engram_host_table_dirs_check(need, environment, dirs, usage, device.__getitem__)

            # this host: neither /dev/shm nor the root overlay holds the first table
            refused = check(shared, {"shm": 14_931_841_024, "root": 93_772_652_544})
            self.assertFalse(refused["ok"])
            self.assertEqual(refused["candidates"], [*dirs, "/tmp"])
            self.assertEqual(refused["reason"],
                             f"host-memory: no directory for the shared Engram table layers.1.engram.embed file "
                             f"(101.4 GB + 1.1 GB; free: {shm} 14.9 GB, {scratch} 93.8 GB, {tmp} 93.8 GB, "
                             "/tmp 93.8 GB; "
                             "give --engram-host-table-dir)")
            # 247 GB on the root overlay (01:12Z): both tables on /scratch, the second after the first's bytes
            fits = check(shared, {"shm": 14_931_841_024, "root": 247 * GB})
            self.assertTrue(fits["ok"])
            self.assertEqual([t["dir"] for t in fits["tables"]], [str(scratch), str(scratch)])
            # room for one table only: the second is refused even though /tmp is another path of the same filesystem
            half = check(shared, {"shm": 14_931_841_024, "root": 150 * GB})
            self.assertFalse(half["ok"])
            self.assertEqual([t["dir"] for t in half["tables"]], [str(scratch)])
            self.assertIn("table layers.14.engram.embed file", half["reason"])
            # the server's TMPDIR comes last; --engram-host-table-dir is the only directory
            last = check(shared, {"shm": 0, "root": 0, "big": 400 * GB}, {"TMPDIR": str(server_tmp)})
            self.assertEqual([t["dir"] for t in last["tables"]], [str(server_tmp)] * 2)
            given["parts"]["engram_shared_files"]["dir"] = str(big)
            plenty = {"shm": 400 * GB, "root": 400 * GB, "big": 400 * GB}
            self.assertEqual(check(given, plenty)["candidates"], [str(big)])
            self.assertFalse(check(given, {"shm": 400 * GB, "root": 400 * GB, "big": 100 * GB})["ok"])

            # host_memory_check: the RAM need passes (4 x 30.84 GB a node), the directories refuse
            memory = {"nodes": {"0": {"MemTotal": 1585 * GB, "available": 650 * GB, "MemFree": 400 * GB},
                                "1": {"MemTotal": 1585 * GB, "available": 1298 * GB, "MemFree": 1085 * GB}},
                      "host": {"MemTotal": 3170 * GB, "MemAvailable": 1930 * GB}}
            nodes = {str(gpu): gpu // 4 for gpu in range(8)}
            verdict = self.m.host_memory_check(shared, memory, nodes, "gpu-node", None, refused)
            self.assertEqual(verdict["status"], "refused")
            self.assertEqual(verdict["reason"], refused["reason"])
            self.assertEqual([c["node"] for c in verdict["checks"]], ["0", "1", "host", "engram-host-table-dir"])
            self.assertEqual(verdict["checks"][0]["need"], 4 * shared["per_rank_bytes"])
            self.assertEqual(self.m.host_memory_check(shared, memory, nodes, "gpu-node", None, fits)["status"], "ok")
            self.assertEqual(self.m.host_memory_check(shared, memory, nodes, "gpu-node", None)["status"], "ok")
            # without MemAvailable the directories are still checked
            blind = self.m.host_memory_check(shared, {"nodes": {}, "host": {}}, {"0": None}, "gpu-node", None, refused)
            self.assertEqual(blind["status"], "refused")

    def test_a_load_stalled_like_night_1s_is_stopped_and_a_fast_one_is_not(self) -> None:
        need = {"per_rank_bytes": 207 * GB}
        nodes = {"nodes": {"1": {"MemTotal": 1585 * GB, "MemFree": 51 * GB}}, "host": {}}
        slow = self.m.LoadStallWatch(need, {"4": 1, "5": 1}, "gpu-node", None, 300.0, deadline=2400.0)
        reasons = [slow.observe(t, 100 * GB + int(t * 60e6), nodes) for t in range(0, 601, 5)]
        first = next(i for i, r in enumerate(reasons) if r)
        self.assertEqual(first * 5, 300)  # the window's length after the spawn
        self.assertIn("host-memory: load stalled, node 1 MemFree 51.0 GB <", reasons[first])
        self.assertIn("growing 60 MB/s over 300 s", reasons[first])
        fast = self.m.LoadStallWatch(need, {"4": 1, "5": 1}, "gpu-node", None, 300.0, deadline=2400.0)
        self.assertFalse(any(fast.observe(t, int(t * 1e9), nodes) for t in range(0, 601, 5)))
        roomy = {"nodes": {"1": {"MemTotal": 1585 * GB, "MemFree": 1200 * GB}}, "host": {}}
        idle = self.m.LoadStallWatch(need, {"4": 1, "5": 1}, "gpu-node", None, 300.0, deadline=2400.0)
        self.assertFalse(any(idle.observe(t, 100 * GB, roomy) for t in range(0, 601, 5)))

    def test_start_refuses_before_the_spawn_with_exit_76(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            write_topology(topology)
            processes.mkdir()
            proc.mkdir()
            (proc / "meminfo").write_text(f"MemTotal: {3170 * GB // 1024} kB\nMemAvailable: {836 * GB // 1024} kB\n")
            write_nodes(tmp / "nodes", {0: 900 * GB, 1: 51 * GB})
            command = tmp / "server.sh"
            command.write_text(f"#!/usr/bin/env bash\necho \"$GPU_IDS\" > {tmp}/spawned\nexec sleep 30\n")
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run(
                [sys.executable, str(PORT), "start", "--command-file", str(command), "--state-file", str(tmp / "s.json"),
                 "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"),
                 "--health-url", "http://127.0.0.1:9/health", "--timeout-seconds", "5", "--poll-seconds", "0.1",
                 "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root", str(proc),
                 "--gpu-count", "8", "--gpu-ids", "4", "5", "--gpu-poll-seconds", "0.1", "--gpu-timeout-seconds", "1",
                 "--host-memory-need-bytes", "207758032400", "--node-root", str(tmp / "nodes"), "--execute"],
                env=env, text=True, capture_output=True, timeout=60)
            self.assertEqual(done.returncode, 76, done.stderr[-2000:])
            state = json.loads((tmp / "s.json").read_text())
            self.assertFalse((tmp / "spawned").exists())
        self.assertEqual(state["status"], "host-memory-refused")
        self.assertTrue(state["host_memory_reason"].startswith("host-memory: node 1 available 51.0 GB < need 2x 207.8 GB"))
        self.assertEqual(state["host_memory"]["gpu_numa_nodes"], {"4": 1, "5": 1})
        self.assertEqual(sorted(state["host_memory"]["at_start"]["nodes"]), ["0", "1"])
        self.assertIn("utc_offset", state["server_time_zone"])

    def test_a_stalled_load_is_stopped_with_exit_76(self) -> None:
        """run on fake roots: the node holds the need at the start (file pages), but its MemFree stays at 51 GB and
        the group's resident memory does not grow (a fake proc root): stopped one stall window after the spawn."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            write_topology(topology)
            processes.mkdir()
            proc.mkdir()
            (proc / "meminfo").write_text(f"MemTotal: {3170 * GB // 1024} kB\nMemAvailable: {2000 * GB // 1024} kB\n")
            write_nodes(tmp / "nodes", {0: 900 * GB, 1: 51 * GB}, file_pages=900 * GB)
            command = tmp / "server.sh"
            command.write_text(f"#!/usr/bin/env bash\necho \"$GPU_IDS\" > {tmp}/spawned\nexec sleep 60\n")
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            started = time.monotonic()
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file", str(tmp / "s.json"),
                 "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"), "--run-dir", str(tmp / "run"),
                 "--health-url", "http://127.0.0.1:9/health", "--timeout-seconds", "40", "--poll-seconds", "0.2",
                 "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root", str(proc),
                 "--gpu-count", "8", "--gpu-ids", "4", "5", "--gpu-poll-seconds", "0.1", "--gpu-timeout-seconds", "1",
                 "--stop-grace-seconds", "5", "--host-memory-need-bytes", "207758032400",
                 "--host-memory-stall-seconds", "2", "--node-root", str(tmp / "nodes"), "--execute"],
                env=env, text=True, capture_output=True, timeout=120)
            elapsed = time.monotonic() - started
            self.assertEqual(done.returncode, 76, done.stderr[-2000:])
            self.assertTrue((tmp / "spawned").exists())
            run = json.loads((tmp / "run" / "run.json").read_text())
            state = json.loads((tmp / "s.json").read_text())
        self.assertLess(elapsed, 30)
        self.assertEqual(run["status"], "host-memory-stalled")
        self.assertTrue(run["error"].startswith("host-memory: load stalled, node 1 MemFree 51.0 GB <"), run["error"])
        self.assertEqual(run["host_memory"]["check"]["status"], "ok")
        self.assertEqual(run["host_memory"]["stall"]["resident"], 0)
        self.assertTrue(run["stop"]["process_group_empty"])
        self.assertEqual(state["status"], "host-memory-stalled")
        self.assertIn("utc_offset", run["server_time_zone"])

    def test_a_load_stalled_by_a_crash_is_a_failed_start_not_a_requeue(self) -> None:
        """Round 0012's r12-smoke: every rank raised a ValueError during the load and the group stopped growing; the
        stall watch called it host-memory-stalled (exit 76, re-queued). The same stall with a traceback in the
        server's stderr log since the spawn is a failed start: exit 1, the exception line recorded."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes, proc = tmp / "topology", tmp / "processes", tmp / "proc"
            write_topology(topology)
            processes.mkdir()
            proc.mkdir()
            (proc / "meminfo").write_text(f"MemTotal: {3170 * GB // 1024} kB\nMemAvailable: {2000 * GB // 1024} kB\n")
            write_nodes(tmp / "nodes", {0: 900 * GB, 1: 51 * GB}, file_pages=900 * GB)
            # an earlier start's traceback in the same log is not this start's
            (tmp / "e.log").write_text("Traceback (most recent call last):\nOSError: an earlier start\n")
            command = tmp / "server.sh"
            command.write_text("#!/usr/bin/env bash\n: \"$GPU_IDS\"\n"
                               "printf '[rank3]: Traceback (most recent call last):\\n[rank3]:   File \"prefill.py\", "
                               "line 494, in forward\\n[rank3]: ValueError: q must be smaller than 2 GiB\\n' >&2\n"
                               "exec sleep 60\n")
            env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run(
                [sys.executable, str(PORT), "run", "--command-file", str(command), "--state-file", str(tmp / "s.json"),
                 "--stdout-log", str(tmp / "o.log"), "--stderr-log", str(tmp / "e.log"), "--run-dir", str(tmp / "run"),
                 "--health-url", "http://127.0.0.1:9/health", "--timeout-seconds", "40", "--poll-seconds", "0.2",
                 "--gpu-topology-root", str(topology), "--gpu-process-root", str(processes), "--proc-root", str(proc),
                 "--gpu-count", "8", "--gpu-ids", "4", "5", "--gpu-poll-seconds", "0.1", "--gpu-timeout-seconds", "1",
                 "--stop-grace-seconds", "5", "--host-memory-need-bytes", "207758032400",
                 "--host-memory-stall-seconds", "2", "--node-root", str(tmp / "nodes"), "--execute"],
                env=env, text=True, capture_output=True, timeout=120)
            self.assertEqual(done.returncode, 1, done.stderr[-2000:])
            run = json.loads((tmp / "run" / "run.json").read_text())
        self.assertEqual(run["status"], "failed")
        self.assertEqual(run["error"], "RuntimeError: server died during startup: "
                                       "[rank3]: ValueError: q must be smaller than 2 GiB")
        self.assertTrue(run["stop"]["process_group_empty"])

    def test_startup_exception_reads_only_what_the_log_gained(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            log = Path(name) / "e.log"
            log.write_text("Traceback (most recent call last):\n  File \"x.py\", line 1\nOSError: old\n")
            offset = log.stat().st_size
            self.assertIsNone(self.m.startup_exception(log, offset))
            self.assertEqual(self.m.startup_exception(log, 0), "OSError: old")
            with log.open("a") as stream:
                stream.write("INFO loading\nTraceback (most recent call last):\n  File \"KeyError: in a path.py\"\n"
                             "torch.AcceleratorError: CUDA error: too many resources requested for launch\n")
            self.assertEqual(self.m.startup_exception(log, offset),
                             "torch.AcceleratorError: CUDA error: too many resources requested for launch")
            self.assertIsNone(self.m.startup_exception(Path(name) / "missing.log", 0))

    def test_the_time_zone_is_the_servers_tz(self) -> None:
        import datetime
        import zoneinfo

        zone = self.m.server_time_zone({"TZ": "America/New_York"})
        now = datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York"))
        self.assertEqual(zone["name"], "America/New_York")
        self.assertEqual(zone["abbreviation"], now.tzname())
        self.assertIn(zone["utc_offset"], ("-05:00", "-04:00"))

    def test_stop_waits_until_our_kfd_pid_frees_its_vram(self) -> None:
        # The wait runs on a fake clock (wait_vram_released's time.monotonic and time.sleep): the server frees its
        # VRAM when the clock reaches 1 s, written between two polls in the polling thread. A thread's timer and
        # wall-clock bounds made this timing-sensitive under load: the release came late, or a poll read vram_1006
        # between the timer's truncate and write (released None, "ValueError: invalid literal for int()").
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            topology, processes = tmp / "topology", tmp / "processes"
            write_topology(topology)
            kfd = processes / "4242"
            kfd.mkdir(parents=True)
            (kfd / "vram_1006").write_text(f"{279 * GB}\n")
            state = {"gpu_ids": [6], "gpu_count": 8, "gpu_topology_root": str(topology),
                     "gpu_process_root": str(processes), "proc_root": str(tmp)}
            own = {"pids": {"4242": {"6": 279 * GB}}, "own": {"4242": 1}}
            clock = FakeClock({1.0: lambda: (kfd / "vram_1006").write_text("0\n")})
            with mock.patch.object(self.m, "time", clock):
                record = self.m.wait_vram_released(state, own, 10.0, poll=0.25)
            self.assertTrue(record["released"])
            # polled at 0, 0.25, 0.5 and 0.75 s with the VRAM held, saw it free at the first poll after 1 s and
            # stopped there, well inside the 10 s bound
            self.assertEqual(record["waited_seconds"], 1.0)
            self.assertEqual(clock.sleeps, [0.25] * 4)
            self.assertEqual(record["left"], {})
            (kfd / "vram_1006").write_text(f"{279 * GB}\n")
            clock = FakeClock({})
            with mock.patch.object(self.m, "time", clock):
                record = self.m.wait_vram_released(state, own, 0.75, poll=0.25)
            self.assertFalse(record["released"])
            self.assertEqual(record["waited_seconds"], 0.75)  # gave up at the bound, not before
            self.assertEqual(clock.sleeps, [0.25] * 3)
            self.assertEqual(record["left"], {"4242": {"6": 279 * GB}})

    def test_a_configuration_carries_the_need(self) -> None:
        config = json.loads((HERE / "config/deepseek-v4.1-flash/agentic-sglang-dp2tp2-c64.json").read_text())
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            argvs = {}
            for need in (None, 123456789):
                path = tmp / f"c{need}" / "deepseek-v4.1-flash" / "c.json"
                path.parent.mkdir(parents=True)
                if need is not None:
                    config["server"]["host_memory_need_bytes"] = need
                path.write_text(json.dumps(config))
                env = {**os.environ, "AMD_TRACKING_ROOT": str(AMD), "PYTHONDONTWRITEBYTECODE": "1"}
                done = subprocess.run(
                    [sys.executable, str(PORT), "run", "--config", str(path), "--recipe-root", str(HERE / "recipes"),
                     "--model-path", "/m", "--tokenspeed-source", str(AMD), "--inferencex", str(tmp),
                     "--run-dir", str(tmp / "run"), "--emit-job", str(tmp / f"job{need}.sh")],
                    env=env, text=True, capture_output=True)
                self.assertEqual(done.returncode, 0, done.stderr[-2000:])
                argvs[need] = (tmp / f"job{need}.sh").read_text()
        self.assertNotIn("--host-memory-need-bytes", argvs[None])
        self.assertIn("--host-memory-need-bytes 123456789", argvs[123456789])


class HostMemoryCheckCommandTest(unittest.TestCase):
    """manage_server.py host-memory-check --emit-json FILE: start's check (HOST_MEMORY_RULE) of an emitted job, on fake
    roots and with nothing started; r2-main-sides wrote a one-off bin/hostmem.py for it, r2-recipe-engram and
    r2c-ref-prep inline Python (dsv41-mi355-dep8-rebuild-on-main round 2). It reads nothing of amd-tracking, so it
    runs without AMD_TRACKING_ROOT."""

    def run_check(self, tmp: Path, meta: dict, *words: str) -> tuple[int, dict, str]:
        emitted = tmp / "job.emit.json"
        emitted.write_text(json.dumps(meta))
        env = {k: v for k, v in os.environ.items() if k != "AMD_TRACKING_ROOT"}
        env.update(PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(tmp))
        done = subprocess.run(
            [sys.executable, str(PORT), "host-memory-check", "--emit-json", str(emitted),
             "--gpu-topology-root", str(tmp / "topology"), "--node-root", str(tmp / "nodes"),
             "--proc-root", str(tmp / "proc"), *words], env=env, text=True, capture_output=True, timeout=60)
        return done.returncode, (json.loads(done.stdout) if done.stdout.strip() else {}), done.stderr

    def roots(self, tmp: Path, free: dict[int, int], host_available: int) -> None:
        write_topology(tmp / "topology")
        write_nodes(tmp / "nodes", free)
        (tmp / "proc").mkdir()
        (tmp / "proc" / "meminfo").write_text(
            f"MemTotal: {3170 * GB // 1024} kB\nMemFree: {host_available // 1024} kB\n"
            f"MemAvailable: {host_available // 1024} kB\n")

    def test_the_reference_configurations_record_needs_the_pinned_buffers_only(self) -> None:
        """DEP8 without --engram-host-table (r2c-ref-prep's reference configuration): 5.5 GB a rank, 22 GB a node."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.roots(tmp, {0: 900 * GB, 1: 900 * GB}, 1800 * GB)
            meta = {"gpu_count": 8, "recipe_argv": {"argv": ["serve", "--model", "/m", "--data-parallel-size", "8"]},
                    "server_env": {}}
            rc, out, err = self.run_check(tmp, meta)
        self.assertEqual(rc, 0, err)
        self.assertEqual(out["need"]["per_rank_bytes"], 5_500_000_000)
        self.assertEqual(out["gpus"], list(range(8)))
        self.assertEqual(out["gpu_numa_nodes"], {str(g): 0 if g < 4 else 1 for g in range(8)})
        self.assertEqual(out["check"]["status"], "ok")
        self.assertEqual([(c["node"], c["ranks"], c["need"]) for c in out["check"]["checks"]],
                         [("0", 4, 22 * GB), ("1", 4, 22 * GB), ("host", 8, 44 * GB)])
        self.assertEqual(sorted(out["memory"]["nodes"]), ["0", "1"])
        self.assertEqual(out["settings"]["scope"], ["gpu-node", "default"])

    def test_a_node_short_of_a_host_table_is_refused_with_exit_76_as_start_refuses(self) -> None:
        """Night 1's tables on GPUs 4,5 (NUMA node 1, 100 GB free): refused with start's own reason; scope host admits
        it; a configuration's host_memory_need_bytes (its file unchanged since the emission) is the need."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.roots(tmp, {0: 900 * GB, 1: 100 * GB}, 836 * GB)
            model = tmp / "ckpt"
            write_checkpoint(model, ROWS)
            argv = ["serve", "--model", str(model), "--attn-tp-size", "1", "--data-parallel-size", "2",
                    "--engram-host-table", "--engram-host-table-layout", "sharded"]
            meta = {"gpu_count": 2, "recipe_argv": {"argv": argv}, "server_env": {}}
            rc, out, err = self.run_check(tmp, meta, "--gpus", "4,5")
            self.assertEqual(rc, 76, err)
            # main's DEP8 table need a rank (r2c-ref-prep's m1): 202,758,032,400 B of Engram + 5.5 GB pinned
            self.assertEqual(out["need"]["per_rank_bytes"], 208_258_032_400)
            self.assertEqual(out["check"]["status"], "refused")
            self.assertEqual(out["check"]["reason"], "host-memory: node 1 available 100.0 GB < need 2x 208.3 GB + "
                                                     "margin 79.2 GB (MemFree 100.0 GB)")
            rc, out, err = self.run_check(tmp, meta, "--gpus", "4,5", "--scope", "host")
            self.assertEqual((rc, out["check"]["status"], out["settings"]["scope"]), (0, "ok", ["host", "option"]), err)
            config = json.loads((HERE / "config/deepseek-v4.1-flash/agentic-sglang-dp2tp2-c64.json").read_text())
            config["server"]["host_memory_need_bytes"] = 1000
            path = tmp / "c.json"
            path.write_text(json.dumps(config))
            digest = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
            rc, out, err = self.run_check(tmp, {**meta, "config": str(path), "config_sha256": digest}, "--gpus", "4,5")
            self.assertEqual((rc, out["need"]["per_rank_bytes"], out["settings"]["need"]), (0, 1000, ["1000", "configuration"]),
                             err)
            # a configuration changed since the emission is not read: auto, refused again
            rc, out, _ = self.run_check(tmp, {**meta, "config": str(path), "config_sha256": "0" * 64}, "--gpus", "4,5")
            self.assertEqual((rc, out["settings"]["need"]), (76, ["auto", "default"]))
            self.assertIn("changed since the emission", out["settings"]["configuration"])
            rc, out, _ = self.run_check(tmp, meta, "--gpus", "4,5", "--host-memory-need-bytes", "off")
            self.assertEqual((rc, out["check"]["status"]), (0, "not-checked"))
            rc, _, err = self.run_check(tmp, meta, "--gpus", "4;5")
            self.assertEqual(rc, 2)
            self.assertIn("comma-separated GPU ordinals", err)


if __name__ == "__main__":
    unittest.main()
