"""ABORT_RECORD_RULE (toolkit amendment of the load-window abort record, abort.json).

In campaign dsv41-mi355-dep8-feature-ablation (2026-12-20, r1-lease-b and r1-lease-c, DEP8 on eight MI355X, a
PID-namespaced container) every abort.json had a null command line, cgroup and user: KFD names processes by host PID,
which the container's /proc cannot resolve, and a host PID equal to one of the container's own PIDs would have been
described as that unrelated process. The record now describes the PID only from the host's initial PID namespace,
and lists the abort GPU's other KFD PIDs with the sample each first appeared in and their attribution.

Fixture: dep8-placement-r1b-gT1b-load-attempt-2-foreign (test_gpu_admission_placement_incumbent.py names its source
and cut): our eight ranks appear at cut sample 1 (recorded sample 42), foreign PID 4033077 joins GPU 0 at cut sample 3
and stays; the abort fires at cut sample 9 (recorded 66) naming it.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOREIGN = HERE / "fixtures/gpu-admission/admission-windows/dep8-placement-r1b-gT1b-load-attempt-2-foreign"
CONTAINER_NAMESPACE = "pid:[4026532795]"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AbortRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.g = load_module("gpu_admission_abort_record", HERE / "gpu_admission.py")

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def proc(self, namespace: str | None) -> Path:
        """A /proc whose self/ns/pid names ``namespace`` (None: no such link), holding a process numbered as the
        fixture's foreign KFD PID: in a container, an unrelated process of the container."""
        proc = self.root / "proc"
        if namespace is not None:
            (proc / "self" / "ns").mkdir(parents=True)
            (proc / "self" / "ns" / "pid").symlink_to(namespace)
        unrelated = proc / "4033077"
        unrelated.mkdir(parents=True)
        (unrelated / "cmdline").write_bytes(b"sleep\0infinity")
        (unrelated / "cgroup").write_text("0::/\n")
        (unrelated / "status").write_text("Name:\tsleep\nUid:\t0\t0\t0\t0\n")
        return proc

    def live_abort(self, proc: Path) -> tuple[dict, dict]:
        """AdmissionWindow._check_abort fed the fixture's samples one by one (os.killpg mocked): (the in-memory
        record, abort.json)."""
        meta, samples = self.g.read_window(FOREIGN)
        out = self.root / "load-window"
        out.mkdir()
        roots = {"proc": proc, "topology": self.root, "process": self.root, "drm": self.root}
        window = self.g.AdmissionWindow(out, meta["gpu_ids"], meta["own_pgids"], roots=roots,
                                        abort_pgid=meta["abort"]["pgid"], abort_after=meta["abort"]["after_s"],
                                        load=True, attribution=meta["attribution"])
        with unittest.mock.patch.object(self.g.os, "killpg") as killpg:
            for sample in samples:
                window._kept.append(sample)
                window._check_abort(sample["t"])
                if window.aborted is not None:
                    break
        killpg.assert_called_once()
        return window.aborted, json.loads((out / "abort.json").read_text(encoding="utf-8"))

    def test_a_container_records_the_kfd_pid_as_unresolvable(self) -> None:
        aborted, recorded = self.live_abort(self.proc(CONTAINER_NAMESPACE))
        self.assertEqual(aborted, recorded)
        self.assertEqual((recorded["pid"], recorded["gpu"], recorded["vram"], recorded["foreign_for_s"]),
                         (4033077, 0, 2688917504, 3.0))
        # not the container's unrelated process of the same number
        self.assertIs(recorded["process"]["resolvable"], False)
        self.assertEqual(recorded["process"]["pid_namespace"], CONTAINER_NAMESPACE)
        self.assertNotIn("cmdline", recorded["process"])

    def test_the_abort_gpu_other_kfd_pids_with_their_first_sample(self) -> None:
        _, recorded = self.live_abort(self.proc(CONTAINER_NAMESPACE))
        meta, samples = self.g.read_window(FOREIGN)
        self.assertEqual((recorded["first_sample"], recorded["first_utc"]), (3, samples[3]["utc"]))
        # our rank on GPU 0, there since cut sample 1 (recorded 42), in our process tree by placement
        self.assertEqual(recorded["gpu_kfd_pids"], [
            {"pid": 4025995, "first_sample": 1, "first_utc": samples[1]["utc"], "vram": 82151624704,
             "attribution": "placement:gpu0"},
        ])
        self.assertEqual(recorded["record_rule"], self.g.ABORT_RECORD_RULE)
        # the same additions from the recorded samples alone (abort_gpu_pids, as the live record)
        due = self.g.replay_abort(meta, samples)
        self.assertEqual(due["sample"], 9)
        extra = self.g.abort_gpu_pids(meta, samples[: due["sample"] + 1], due)
        self.assertEqual(extra["gpu_kfd_pids"], recorded["gpu_kfd_pids"])

    def test_an_unreadable_namespace_is_unresolvable(self) -> None:
        _, recorded = self.live_abort(self.proc(None))
        self.assertEqual((recorded["process"]["resolvable"], recorded["process"]["pid_namespace"]), (False, None))

    def test_the_host_namespace_still_describes_the_process(self) -> None:
        _, recorded = self.live_abort(self.proc(self.g.INITIAL_PID_NAMESPACE))
        self.assertEqual(recorded["process"], {"cmdline": "sleep infinity", "cgroup": "0::/", "uid": 0})

    def test_process_description_by_namespace(self) -> None:
        proc = self.proc(CONTAINER_NAMESPACE)
        self.assertEqual(self.g.kfd_pid_namespace(proc), (False, CONTAINER_NAMESPACE))
        self.assertIs(self.g.process_description(proc, 4033077)["resolvable"], False)
        (proc / "self" / "ns" / "pid").unlink()
        (proc / "self" / "ns" / "pid").symlink_to(self.g.INITIAL_PID_NAMESPACE)
        self.assertEqual(self.g.kfd_pid_namespace(proc), (True, self.g.INITIAL_PID_NAMESPACE))
        self.assertEqual(self.g.process_description(proc, 4033077)["cmdline"], "sleep infinity")
        self.assertEqual(self.g.process_description(proc, 1)["cmdline"], None)  # gone: None, as before


if __name__ == "__main__":
    unittest.main()
