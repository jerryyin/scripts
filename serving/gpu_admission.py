#!/usr/bin/env python3
"""Observe ownership of explicit AMD GPU sets through KFD sysfs.

Apps sharing one host also coordinate through a lease: one flock-held file per
GPU in the host's lease directory. KFD shows which processes use a GPU right
now; the lease shows which app has claimed it for a whole run.

A measurement window proves the GPU set stayed ours while it was measured:

  gpu_admission.py window start --gpus 0,1,2,3 --own-pgid PGID --out DIR [--interval 0.5]
  ... measurement ...
  gpu_admission.py window stop --out DIR      # exit 0 admissible, 3 not; DIR/verdict.json

(or ``with AdmissionWindow(DIR, gpus, [pgid]): ...``). The verdict applies ADMISSIBILITY_RULE to
samples of KFD per-process VRAM/queues/CU occupancy/SDMA time and DRM gpu_busy_percent; the
measurement_record.py beside this file (``finish --admission DIR/verdict.json``) embeds it in the record.
A load window (started at the server's spawn, stopped at readiness) is the same window; its verdict goes
to ``finish --load-admission``. Opened with an abort process group (``AdmissionWindow(abort_pgid=...,
abort_after=...)``, as manage_server opens a load window), its sampler stops a load that a foreign
process disturbs (ABORT_RULE) and records why in abort.json (ABORT_RECORD_RULE: the KFD PID described only from
the host's PID namespace, and the abort GPU's other KFD PIDs with the sample each first appeared in);

  gpu_admission.py window replay-abort --out DIR [--match-slack BYTES]

replays that abort rule over a recorded window (replay_abort()) without writing anything.

  gpu_admission.py window memory --out DIR [--out DIR ...] --vram-total BYTES [--text] [--no-series]
      [--foreign-starts | --no-compute-visitors [--max-visit-s S] [--json-out F]]

reads recorded windows' samples (memory_timeline()): per measured GPU our server's, our memory holder's,
foreign and free VRAM over the window, foreign grabs (>= 32 GiB in one step, with the free memory before)
and short foreign jobs; --foreign-starts prints instead the foreign PIDs grouped by first sample
(render_foreign_starts(): another tenant's job that opens every GPU at once is one row); --no-compute-visitors
[--max-visit-s 30] [--json-out F] judges each foreign PID-GPU pair and the window by NO_COMPUTE_VISITOR_RULE (a
process that holds memory, does no compute and leaves our server's memory unchanged; exit 3 when a window is void).

  gpu_admission.py capacity --log server.stderr.log [--attention-dp 4] [--min-token-capacity N] [--out F]

parses the server's KV token capacity per rank (``Cache profile: ... token_capacity=``), the memory
table's KV cache GB and the load-time free memory (server_capacity(); exit 4 below the minimum).

  gpu_admission.py point --load-window DIR [--measure NAME=DIR ...] --capacity server-capacity.json
      --kv-table config/kv-capacity/<model>.json --layout KEY --start-method unguarded|guarded
      --tokenspeed-commit SHA [--tokenspeed-source CHECKOUT] [--served-env NAME=VALUE ...] [--engine E] [--out F]

judges one server load by LOAD_WINDOW_RULE (point_verdict(); exit 0 the point counts, 3 not): a load
window whose only violations are sampler gaps, with no foreign process, is tolerable
(load_window_judgement()), and its point counts when no foreign process appears in the load window or
any measurement window and every measurement window is admissible (a load window's gaps alone never void a
point: the user's amendment of 2026-12-26); the KV pool against the expected value for the layout, start method and
TokenSpeed commit is recorded beside it (kv_expected(), kv_capacity_check(), KV_CAPACITY_RULE; an entry with
served_env also for the served environment, KV_SERVED_ENV_RULE; a reference engine's server without an expected pool
in the table is not-applicable, KV_REFERENCE_RULE: --engine ENGINE); the tolerated gaps are listed. A measurement
window whose only violations are sampler gaps and the presence of no-compute visitors (NO_COMPUTE_VISITOR_RULE) is
admissible when it passes SAMPLER_GAP_RULE (judge_gaps(), gap_tolerance(), whose conditions the load-window rule
reads): only other users' processes void it, the gap limits hold in the warm-up and profile windows only
(gap_limits_apply(), GAP_LIMIT_WINDOWS: the AgentX measured client's window; a GSM8K window's gaps are listed, recorded
only), and our own server's processes and memory across a gap are recorded, not required; its verdict lists every
gap, visitor and each condition's outcome (gap_rule).

  gpu_admission.py rejudge --point DIR [--measure NAME ...] [--attribution drm-vram|placement]

re-judges a kept point (keep_point.sh layout) without writing anything: each measure/NAME/admission window
from its window.json and samples (samples.jsonl or .gz; else its stored verdict.json, where the conditions that
need samples fail as unchecked) by window_verdict and SAMPLER_GAP_RULE, then the point by point_verdict with
the stored load-window verdict and kv-capacity-check.json (a reference engine's point, by its emit record's engine,
read by KV_REFERENCE_RULE); prints JSON; exit 0 every point admissible, 3 not.
--attribution MODE re-derives every window, the load window too, from its samples under MODE instead of the
recorded one (toolkit port addition).

  gpu_admission.py quiet --gpus 0,1,2,3 --seconds 120 --give-up-utc ISO [--own-pgid PGID ...]
      [--poll-seconds 3] [--stop-on-foreign] [--out F]

waits until the GPU set has shown no other user's process (observe_gpu_set, own process groups
attributed as there) for --seconds, every foreign sighting restarting the time (wait_quiet(),
QUIET_RULE); exit 0 quiet, 3 foreign (with --stop-on-foreign, at the first sighting), 4 deadline
(the give-up time passed first). The verdict JSON lists every foreign owner set seen and its PIDs.

Toolkit port (jerryyin/scripts serving/gpu_admission.py) of lightseekorg/amd-tracking apps/shared/gpu_admission.py
at 312e8f3099daeebd3105280acee3369d1f104b16, the owner of GPU admission for the toolkit's serving/manage_server.py.
"Beside this file" means amd-tracking's apps/shared/ for measurement_record.py, which the toolkit takes from the
AMD_TRACKING_ROOT checkout. PLACEMENT_RULE's peer-row amendment (a PID placed by its home GPUs, where it holds more
than 1 GiB; small load-window newcomers ours by count) is the port's, for vLLM DEP8 workers that hold 2 MiB on every
peer GPU, and so is its incumbent amendment (PLACEMENT_INCUMBENT_RULE: in a load window a process that joins our rank's
GPU is foreign without making our rank foreign), and so is its satellite amendment (PLACEMENT_SATELLITE_RULE: in a
measurement window a small process on several GPUs that the drm-vram cross-check attributes to ours, as ATOM DEP8's
engine-core and API-server processes, is own and does not make our ranks share their GPUs). Tests: serving/test_gpu_admission*.py (fixtures in serving/fixtures/gpu-admission/).
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import json
import os
import re
import signal
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import IO


def _read_integer(path: Path) -> int:
    return int(path.read_text(encoding="utf-8").strip())


def gpu_id_map(topology_root: Path, gpu_count: int) -> dict[int, int]:
    """Map HIP-visible device ordinals to KFD GPU IDs.

    ROCr enumerates GPU agents in KFD topology node order (CPU nodes, GPU ID zero, are
    skipped), and HIP device ordinals follow that order. It is not PCI-location order on
    every host: on the MI350X host HIP 0 is the GPU at bus 0x78 (amd-smi 3), HIP 1 the one
    at bus 0x08 (amd-smi 0), as board/gpu-wait.py's --hip mapping and a gpu-hold child
    with HIP_VISIBLE_DEVICES=1 holding memory on amd-smi 0 show.
    """
    if gpu_count <= 0:
        raise ValueError("gpu_count must be positive")
    devices = []
    for node in topology_root.iterdir():
        if not node.is_dir() or not node.name.isdigit():
            continue
        gpu_id_path = node / "gpu_id"
        properties_path = node / "properties"
        if not gpu_id_path.is_file() or not properties_path.is_file():
            continue
        gpu_id = _read_integer(gpu_id_path)
        if gpu_id == 0:
            continue
        properties = {}
        for line in properties_path.read_text(encoding="utf-8").splitlines():
            name, separator, value = line.partition(" ")
            if separator:
                properties[name] = value.strip()
        if "location_id" not in properties:
            raise RuntimeError(f"KFD node has no location_id: {node}")
        devices.append((int(node.name), gpu_id))
    devices.sort()
    if len(devices) != gpu_count:
        raise RuntimeError(f"KFD topology exposes {len(devices)} GPUs; expected {gpu_count}")
    return {ordinal: gpu_id for ordinal, (_, gpu_id) in enumerate(devices)}


def _process_gpu_ids(process: Path) -> set[int]:
    gpu_ids = set()
    for path in (process / "queues").glob("*/gpuid"):
        try:
            gpu_ids.add(_read_integer(path))
        except FileNotFoundError:
            continue
    for path in process.glob("vram_*"):
        try:
            if _read_integer(path) > 0:
                gpu_ids.add(int(path.name.removeprefix("vram_")))
        except FileNotFoundError:
            continue
    return gpu_ids


def gpu_owners(
    topology_root: Path,
    process_root: Path,
    proc_root: Path,
    gpu_count: int,
) -> dict[int, list[dict[str, object]]]:
    """Return active KFD queue or VRAM owners for each physical GPU ordinal."""
    ordinal_to_gpu_id = gpu_id_map(topology_root, gpu_count)
    gpu_id_to_ordinal = {gpu_id: ordinal for ordinal, gpu_id in ordinal_to_gpu_id.items()}
    owners: dict[int, list[dict[str, object]]] = {ordinal: [] for ordinal in ordinal_to_gpu_id}
    for process in process_root.iterdir():
        if not process.is_dir() or not process.name.isdigit():
            continue
        pid = int(process.name)
        try:
            process_gpu_ids = _process_gpu_ids(process)
        except FileNotFoundError:
            continue
        unknown = process_gpu_ids - gpu_id_to_ordinal.keys()
        if unknown:
            raise RuntimeError(f"KFD process {pid} references unknown GPU IDs: {sorted(unknown)}")
        try:
            name = (proc_root / process.name / "comm").read_text(encoding="utf-8").strip()
        except (FileNotFoundError, PermissionError):
            name = "unknown"
        for gpu_id in process_gpu_ids:
            owners[gpu_id_to_ordinal[gpu_id]].append({"pid": pid, "name": name})
    for entries in owners.values():
        entries.sort(key=lambda owner: int(owner["pid"]))
    return owners


def _process_vram_bytes(process: Path, kfd_gpu_id: int) -> int:
    """VRAM bytes one KFD process holds on one KFD GPU ID (0 when it holds only queues)."""
    try:
        return _read_integer(process / f"vram_{kfd_gpu_id}")
    except FileNotFoundError:
        return 0


OWN_PGIDS_ENV = "GPU_ADMISSION_OWN_PGIDS"


def own_pgids_from_environment(environ: Mapping[str, str] = os.environ) -> list[int]:
    """Process groups that act for this job, such as the GPU queue's memory holder (gpu-queue --hold)."""
    return [int(x) for x in environ.get(OWN_PGIDS_ENV, "").split(",") if x.strip()]


def mark_server_ready(environ: Mapping[str, str] = os.environ, timeout: float = 10.0) -> str | None:
    """Tell the GPU queue's holder that our server is ready, then wait until it has stopped keeping
    the GPUs busy (GPU_QUEUE_READY, GPU_QUEUE_HOLD_STATE from gpu-queue). Returns the holder's
    last state, or None outside a holding queue."""
    ready, state = environ.get("GPU_QUEUE_READY"), environ.get("GPU_QUEUE_HOLD_STATE")
    if not ready:
        return None
    Path(ready).touch()
    deadline = time.monotonic() + timeout
    current = None
    while state:
        try:
            current = Path(state).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if current != "busy" or time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    return current


def own_kfd_owners(
    owner_pids: Iterable[int],
    vram: Mapping[int, Mapping[int, int]],
    own_pgids: Iterable[int],
    proc_root: Path,
    tolerance: float = 0.02,
) -> dict[int, int]:
    """{KFD host PID: own PID} for owners whose largest VRAM matches an own process's DRM VRAM."""
    own = own_processes(own_pgids, proc_root)
    free = {
        pid: int(info["drm_vram"])
        for pid, info in own.items()
        if info["kfd_open"] and info["drm_vram"] >= OWN_MIN_DRM_VRAM_BYTES
    }
    matched: dict[int, int] = {}
    for pid in sorted(owner_pids, key=lambda p: -max(vram[p].values(), default=0)):
        held = max(vram[pid].values(), default=0)
        best = min(free, key=lambda o: abs(free[o] - held), default=None)
        if (
            best is not None
            and held
            and abs(free[best] - held) <= tolerance * max(held, free[best])
        ):
            matched[pid] = best
            del free[best]
    return matched


def observe_gpu_set(
    topology_root: Path,
    process_root: Path,
    proc_root: Path,
    gpu_count: int,
    gpu_ids: list[int],
    ignore_owner_max_vram_bytes: int | None = None,
    own_pgids: Iterable[int] = (),
) -> dict[str, object]:
    """Return an idle/busy observation for one explicit physical GPU set.

    With ``ignore_owner_max_vram_bytes`` set, an owner whose VRAM on every GPU of
    the set is at most that many bytes (for example a persistent monitoring
    process that only holds queues and a small allocation) does not make the set
    busy. Such owners are reported under ``ignored_owners`` with their VRAM per
    GPU; any owner above the limit on any GPU of the set still blocks.

    Owners matched to processes of ``own_pgids`` (by DRM fdinfo VRAM) never make the set busy;
    they are reported under ``own_owners``.
    """
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("gpu_ids must be non-empty and unique")
    if any(gpu_id < 0 or gpu_id >= gpu_count for gpu_id in gpu_ids):
        raise ValueError(f"gpu_ids must be within [0, {gpu_count})")
    if ignore_owner_max_vram_bytes is not None and ignore_owner_max_vram_bytes < 0:
        raise ValueError("ignore_owner_max_vram_bytes must be non-negative")
    owners = gpu_owners(topology_root, process_root, proc_root, gpu_count)
    selected_owners = {gpu_id: owners[gpu_id] for gpu_id in gpu_ids if owners[gpu_id]}
    kfd_ids = gpu_id_map(topology_root, gpu_count)
    own_pgids = list(own_pgids)
    own_owners: dict[int, int] = {}
    if own_pgids:
        owner_pids = {int(e["pid"]) for entries in selected_owners.values() for e in entries}
        owner_vram = {
            pid: {g: _process_vram_bytes(process_root / str(pid), kfd_ids[g]) for g in gpu_ids}
            for pid in owner_pids
        }
        own_owners = own_kfd_owners(owner_pids, owner_vram, own_pgids, proc_root)
        selected_owners = {
            gpu_id: kept
            for gpu_id, entries in selected_owners.items()
            if (kept := [e for e in entries if int(e["pid"]) not in own_owners])
        }
    own_fields = (
        {"own_pgids": own_pgids, "own_owners": {str(k): v for k, v in sorted(own_owners.items())}}
        if own_pgids
        else {}
    )
    if ignore_owner_max_vram_bytes is None:
        return {
            "status": "busy" if selected_owners else "idle",
            "gpu_ids": gpu_ids,
            "owners": selected_owners,
            **own_fields,
        }
    pids = sorted({int(entry["pid"]) for entries in selected_owners.values() for entry in entries})
    vram = {
        pid: {
            gpu_id: _process_vram_bytes(process_root / str(pid), kfd_ids[gpu_id])
            for gpu_id in gpu_ids
        }
        for pid in pids
    }
    small = {pid for pid in pids if max(vram[pid].values()) <= ignore_owner_max_vram_bytes}
    blocking: dict[int, list[dict[str, object]]] = {}
    ignored: dict[int, list[dict[str, object]]] = {}
    for gpu_id, entries in selected_owners.items():
        for entry in entries:
            pid = int(entry["pid"])
            if pid in small:
                ignored.setdefault(gpu_id, []).append({**entry, "vram_bytes": vram[pid][gpu_id]})
            else:
                blocking.setdefault(gpu_id, []).append(entry)
    return {
        "status": "busy" if blocking else "idle",
        "gpu_ids": gpu_ids,
        "owners": blocking,
        "ignored_owners": ignored,
        "ignore_owner_max_vram_bytes": ignore_owner_max_vram_bytes,
        **own_fields,
    }


def summarize_owners(observation: dict[str, object]) -> str:
    """Render a stable compact owner description for receipts and errors."""
    owners = observation.get("owners", {})
    if not isinstance(owners, dict):
        raise TypeError("observation owners must be an object")
    parts = []
    for gpu_id in sorted(owners, key=int):
        entries = owners[gpu_id]
        if not isinstance(entries, list):
            raise TypeError("GPU owners must be a list")
        rendered = ",".join(f"{entry['pid']}:{entry['name']}" for entry in entries)
        parts.append(f"gpu{gpu_id}=[{rendered}]")
    return " ".join(parts) if parts else "none"


QUIET_RULE = (
    "sustained quiet: the GPU set counts as quiet once observe_gpu_set has shown no other user's "
    "process on it (owners not matched to an own process group) for the whole quiet time; every "
    "sighting of a foreign process restarts that time. The wait gives up at the give-up time "
    "(deadline), or at the first sighting when foreign processes stop the wait."
)


def wait_quiet(
    topology_root: Path,
    process_root: Path,
    proc_root: Path,
    gpu_count: int,
    gpu_ids: list[int],
    quiet_seconds: float,
    give_up_at: float,
    own_pgids: Iterable[int] = (),
    poll_seconds: float = 3.0,
    stop_on_foreign: bool = False,
    ignore_owner_max_vram_bytes: int | None = None,
    log: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    on_sample: Callable[[float, dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Wait until ``gpu_ids`` have shown no foreign process for ``quiet_seconds`` (QUIET_RULE).

    ``give_up_at`` is a Unix time: no observation is made after it. Returns the verdict: ``status``
    "quiet", "foreign" (only with ``stop_on_foreign``: at the first sighting) or "deadline";
    ``foreign_seen`` lists each distinct set of foreign owners in order (``owners`` as
    summarize_owners renders them, ``pids``), ``foreign_pids`` all of their PIDs. A "quiet"
    verdict may follow foreign sightings; ``foreign_seen`` says so. ``on_sample(now, observation)``, when
    given, is called with every observe_gpu_set observation, before it is judged, so a caller that logs each
    sample's visitors (the campaign tools' quiet_wait.py, which repeated this loop for that, r1-ct-quiet2)
    can use this wait; without it the wait is as before.
    """
    if quiet_seconds < 0 or poll_seconds <= 0:
        raise ValueError("quiet_seconds must be non-negative and poll_seconds positive")
    own_pgids = list(own_pgids)
    start = quiet_since = clock()
    seen: list[dict[str, object]] = []

    def verdict(status: str, now: float) -> dict[str, object]:
        return {
            "rule": QUIET_RULE,
            "status": status,
            "gpu_ids": gpu_ids,
            "own_pgids": own_pgids,
            "quiet_seconds": quiet_seconds,
            "give_up_utc": _utc(give_up_at),
            "start_utc": _utc(start),
            "end_utc": _utc(now),
            "waited_seconds": now - start,
            "foreign_seen": seen,
            "foreign_pids": sorted({pid for entry in seen for pid in entry["pids"]}),
        }

    while True:
        now = clock()
        if now > give_up_at:
            if log:
                log(f"quiet wait: give-up time {_utc(give_up_at)} reached")
            return verdict("deadline", now)
        observation = observe_gpu_set(
            topology_root,
            process_root,
            proc_root,
            gpu_count,
            gpu_ids,
            ignore_owner_max_vram_bytes=ignore_owner_max_vram_bytes,
            own_pgids=own_pgids,
        )
        if on_sample is not None:
            on_sample(now, observation)
        if observation["owners"]:
            quiet_since = now
            owners = summarize_owners(observation)
            if not seen or seen[-1]["owners"] != owners:
                pids = sorted({int(e["pid"]) for es in observation["owners"].values() for e in es})
                seen.append({"at_utc": _utc(now), "owners": owners, "pids": pids})
                if log:
                    log(f"quiet wait: foreign {owners}")
            if stop_on_foreign:
                return verdict("foreign", now)
        if now - quiet_since >= quiet_seconds:
            if log:
                log(f"quiet for {quiet_seconds:g} s on GPUs {gpu_ids}")
            return verdict("quiet", now)
        sleep(poll_seconds)


def _lease_path(lease_dir: Path, gpu_id: int) -> Path:
    return lease_dir / f"gpu-{gpu_id}.lock"


def held_gpu_leases(lease_dir: Path, gpu_ids: Iterable[int]) -> dict[int, str]:
    """Return the GPUs whose lease another open file holds, with the recorded owner."""
    held: dict[int, str] = {}
    for gpu_id in gpu_ids:
        path = _lease_path(lease_dir, gpu_id)
        if not path.exists():
            continue
        with path.open("a+", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.seek(0)
                held[gpu_id] = handle.read().strip() or "unknown"
                continue
            fcntl.flock(handle, fcntl.LOCK_UN)
    return held


def acquire_free_gpu_leases(
    lease_dir: Path, gpu_ids: Iterable[int], owner: dict[str, object]
) -> list[tuple[int, IO[str]]]:
    """Lease every listed GPU that no one else holds; close a handle to release it."""
    lease_dir.mkdir(parents=True, exist_ok=True)
    leases: list[tuple[int, IO[str]]] = []
    for gpu_id in gpu_ids:
        handle = _lease_path(lease_dir, gpu_id).open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({**owner, "gpu": gpu_id}, sort_keys=True))
        handle.flush()
        leases.append((gpu_id, handle))
    return leases


def held_host_locks(paths: Iterable[Path]) -> list[str]:
    """Return the host-wide lock files (one flock for every GPU) another process holds."""
    held = []
    for path in paths:
        if not path.exists():
            continue
        with path.open("r") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(str(path))
                continue
            fcntl.flock(handle, fcntl.LOCK_UN)
    return held


def vram_by_process(
    topology_root: Path, process_root: Path, gpu_count: int, gpu_ids: list[int]
) -> dict[int, dict[int, int]]:
    """VRAM bytes each KFD process (host PID) holds on each listed physical GPU ordinal."""
    kfd_ids = gpu_id_map(topology_root, gpu_count)
    held: dict[int, dict[int, int]] = {gpu_id: {} for gpu_id in gpu_ids}
    for process in process_root.iterdir():
        if not process.is_dir() or not process.name.isdigit():
            continue
        for gpu_id in gpu_ids:
            vram = _process_vram_bytes(process, kfd_ids[gpu_id])
            if vram > 0:
                held[gpu_id][int(process.name)] = vram
    return held


def pci_ordinals(topology_root: Path, gpu_count: int) -> dict[str, int]:
    """Map PCI addresses (``dddd:bb:dd.f``, as DRM fdinfo ``drm-pdev`` prints them) to GPU ordinals."""
    kfd_ids = gpu_id_map(topology_root, gpu_count)
    by_kfd = {kfd: ordinal for ordinal, kfd in kfd_ids.items()}
    addresses: dict[str, int] = {}
    for node in topology_root.iterdir():
        gpu_id_path = node / "gpu_id"
        if not node.name.isdigit() or not gpu_id_path.is_file():
            continue
        kfd = _read_integer(gpu_id_path)
        if kfd not in by_kfd:
            continue
        props = dict(
            line.split(" ", 1)
            for line in (node / "properties").read_text(encoding="utf-8").splitlines()
            if " " in line
        )
        location, domain = int(props["location_id"]), int(props.get("domain", "0"))
        address = f"{domain:04x}:{location >> 8:02x}:{(location >> 3) & 0x1F:02x}.{location & 0x7}"
        addresses[address] = by_kfd[kfd]
    return addresses


# A read that takes longer than this is listed in the sample's slow_reads (kind, pid, ms).
SLOW_READ_MS = 100.0


class ReadTimer:
    """Wall time a sample spends per kind of read (``cost_parts_ms``) and the single slow reads.

    The window's gap rule rejects a sample that comes late; when the sample read itself takes seconds
    (a sysfs or procfs read waiting in the kernel), these say which read waited, for which process."""

    def __init__(self, slow_ms: float = SLOW_READ_MS, clock=time.perf_counter) -> None:
        self.parts: dict[str, float] = {}
        self.slow: list[dict[str, object]] = []
        self.slow_ms, self.clock = slow_ms, clock

    @contextlib.contextmanager
    def __call__(self, kind: str, pid: int | str | None = None):
        start = self.clock()
        try:
            yield
        finally:
            ms = (self.clock() - start) * 1000
            self.parts[kind] = self.parts.get(kind, 0.0) + ms
            if ms >= self.slow_ms:
                self.slow.append({"kind": kind, "pid": pid, "ms": round(ms, 3)})


def _untimed(kind: str, pid: int | str | None = None):
    return contextlib.nullcontext()


def process_tree(root_pid: int, proc_root: Path) -> dict[int, int]:
    """Return {pid: process group} for ``root_pid`` and all its descendants (PIDs as this namespace sees them)."""
    parent: dict[int, int] = {}
    group: dict[int, int] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        fields = stat[stat.rindex(")") + 2 :].split()
        parent[int(entry.name)], group[int(entry.name)] = int(fields[1]), int(fields[2])
    tree, frontier = set(), [root_pid] if root_pid in parent else []
    while frontier:
        pid = frontier.pop()
        tree.add(pid)
        frontier.extend(
            child for child, ppid in parent.items() if ppid == pid and child not in tree
        )
    return {pid: group[pid] for pid in sorted(tree)}


def drm_vram_per_process(
    pids: Iterable[int],
    proc_root: Path,
    timer=_untimed,
    by_device: dict[int, dict[str, int]] | None = None,
    shared: dict[int, int] | None = None,
) -> dict[int, int]:
    """Largest DRM fdinfo ``drm-memory-vram`` over the DRM clients each given PID holds.

    KFD names processes by host PID, which a container may not see. amdgpu's fdinfo
    of a ROCm process reports the process's KFD VRAM again on every device fd it
    holds, so the per-process maximum (not a per-device sum) is its VRAM; it is
    matched to a KFD host PID by value in ``vram_sample``. With ``by_device``, each
    PID's largest VRAM per PCI device (fdinfo ``drm-pdev``) is also stored there.
    """
    held: dict[int, int] = {}
    shared_held: dict[int, int] = {}
    for pid in pids:
        try:
            fdinfos = list((proc_root / str(pid) / "fdinfo").iterdir())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        for fdinfo in fdinfos:
            try:
                with timer("proc_fdinfo", pid):
                    text = fdinfo.read_text(encoding="utf-8")
            except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
                continue
            if "drm-memory-vram:" not in text:
                continue
            fields = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
            amount, _, unit = fields["drm-memory-vram"].strip().partition(" ")
            scale = {"": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}[unit.strip()]
            held[pid] = max(held.get(pid, 0), int(amount) * scale)
            if shared is not None and "drm-shared-vram" in fields:
                # memory this fd shares (exported or imported dma-bufs): the importer pass's own-allocation bound
                s_amount, _, s_unit = fields["drm-shared-vram"].strip().partition(" ")
                s_scale = {"": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}.get(s_unit.strip())
                if s_scale is not None and s_amount.isdigit():
                    shared_held[pid] = max(shared_held.get(pid, 0), int(s_amount) * s_scale)
            device = fields.get("drm-pdev", "").strip()
            if by_device is not None and device and int(amount) > 0:
                devices = by_device.setdefault(pid, {})
                devices[device] = max(devices.get(device, 0), int(amount) * scale)
    if shared is not None:
        # largest fdinfo drm-shared-vram per PID that holds VRAM (where the kernel reports it)
        shared.update({pid: shared_held.get(pid, 0) for pid, vram in held.items() if vram > 0 and pid in shared_held})
    return {pid: vram for pid, vram in held.items() if vram > 0}


def vram_sample(
    topology_root: Path,
    process_root: Path,
    proc_root: Path,
    gpu_count: int,
    gpu_ids: list[int],
    root_pid: int,
    match_tolerance: float = 0.02,
) -> dict[str, object]:
    """One timeline sample: KFD VRAM per host PID on each GPU and the VRAM of ``root_pid``'s process tree.

    A KFD process counts as the tree's (``own``) when its VRAM on one GPU is within
    ``match_tolerance`` of a tree process's fdinfo VRAM (each tree process matched once).
    """
    tree = process_tree(root_pid, proc_root)
    own_vram = drm_vram_per_process(tree, proc_root)
    held = vram_by_process(topology_root, process_root, gpu_count, gpu_ids)
    unmatched = dict(own_vram)
    own_kfd: dict[int, int] = {}
    for gpu_id in gpu_ids:
        for kfd_pid, vram in sorted(held[gpu_id].items(), key=lambda item: -item[1]):
            best = min(unmatched, key=lambda pid: abs(unmatched[pid] - vram), default=None)
            if best is not None and abs(unmatched[best] - vram) <= match_tolerance * max(
                vram, unmatched[best]
            ):
                own_kfd[kfd_pid] = best
                del unmatched[best]
    gpus = {}
    for gpu_id in gpu_ids:
        total = sum(held[gpu_id].values())
        own = sum(vram for pid, vram in held[gpu_id].items() if pid in own_kfd)
        gpus[str(gpu_id)] = {
            "kfd_vram_by_pid": {str(pid): vram for pid, vram in sorted(held[gpu_id].items())},
            "kfd_total": total,
            "own": own,
            "others": total - own,
        }
    return {
        "own_tree": {str(pid): pgid for pid, pgid in tree.items()},
        "own_drm_vram": {str(pid): vram for pid, vram in sorted(own_vram.items())},
        "own_kfd_pids": {str(kfd): tree_pid for kfd, tree_pid in sorted(own_kfd.items())},
        "own_unmatched": sorted(unmatched),
        "gpus": gpus,
    }


# ---------------------------------------------------------------- measurement windows
#
# One sampler for one measurement window: it reads KFD (per-process VRAM, queues, CU occupancy and
# SDMA time per GPU, for every process on the host, including other tenants' host PIDs), DRM
# gpu_busy_percent per device, and the own process set (process groups + descendants, as this PID
# namespace sees them), and window_verdict() applies ADMISSIBILITY_RULE to the samples.
# measurement_record.py (beside this file) embeds the verdict file in the measurement's provenance record.

RESIDENT_MAX_VRAM_BYTES = 1 << 30
# A loading rank's DRM fdinfo VRAM differs from its KFD VRAM by a per-rank 0.14-0.64 GiB (EP4 Petit, measured up
# to 656 MiB), more than the 2 % match tolerance while a rank holds less than ~32 GiB, i.e. during its load. The
# abort also pairs within this absolute slack (one-to-one, so it adds no own process).
ABORT_MATCH_SLACK_BYTES = RESIDENT_MAX_VRAM_BYTES
# The verdict attributes in two passes over the window. The first is the relative match alone, as before (its
# pairings and labels are unchanged). The second, for KFD PIDs no sample attributed, pairs within
# max(relative, this absolute bound) (label drm-vram-near). A process that stays small for its whole life never
# comes within 2 %: the Gluon Petit layer alone under torchrun (4.0-5.9 GiB KFD) has KFD VRAM 0.17-0.47 GiB above
# DRM fdinfo VRAM, and a single torch process (graph_event_smoke.py) 0.51-0.68 GiB above. `window
# offsets` over 98 recorded windows of one investigation (smoke 3, Petit layer 12 + 18, regression 65; 631 own KFD
# PIDs, 115 of them beyond 2 % in every sample) needs at most 0.508 GiB (the smoke process); 0.5 GiB rejected it.
# The bound is the abort's 1 GiB, so the verdict never calls foreign a process the abort pairs as own. It adds no
# own process: the pairing stays one-to-one (a KFD PID is own only by taking an own process that no own KFD PID
# keeps in that sample) and a sample with more own KFD PIDs than own processes drops every drm-vram-near
# attribution in it (window_verdict), so a foreign PID can only be called own in place of one of our own
# processes, never beside them.
VERDICT_NEAR_SLACK_BYTES = ABORT_MATCH_SLACK_BYTES
ABORT_RULE = (
    "with an abort process group, the sampler sends it SIGTERM and writes abort.json once one foreign "
    "PID has held more than 1 GiB on a measured GPU in every sample for abort_after_s seconds "
    "(attribution as in the admissibility rule, over the samples so far, except that a KFD PID and an own "
    "process also match when their VRAM differs by at most 1 GiB; the pairing stays one-to-one, so a KFD PID "
    "beyond the own processes is foreign; the verdict uses the same 1 GiB bound, in a second pass)"
)
OWN_MIN_DRM_VRAM_BYTES = 1 << 20
ADMISSIBILITY_RULE = (
    "admissible iff, for every sample in the window and every measured GPU: "
    "(a) no foreign PID holds VRAM except resident owners (PIDs present in the pre-window sample with VRAM "
    "<= 1 GiB on every measured GPU, unchanged during the window; each named with its VRAM); "
    "(b) no foreign PID appears, disappears or changes VRAM; "
    "(c) foreign activity is zero (per-process KFD cu_occupancy == 0 and no SDMA-time increase); when no "
    "per-process activity source exists, device gpu_busy_percent is 0 in the idle samples taken immediately "
    "before and after the window; and the gap between consecutive samples never exceeds max_gap_s. "
    "Own = processes of the given process groups and their descendants; their KFD host PIDs are those whose "
    "VRAM matches the DRM fdinfo VRAM of an own process with /dev/kfd open and >= 1 MiB DRM VRAM (within the "
    "match tolerance, in a one-to-one maximum matching of the sample's KFD PIDs with own processes, KFD PIDs "
    "already own placed first; new KFD PIDs fill at most the own processes not kept by own KFD PIDs present); "
    "a KFD PID matched to no own "
    "process is foreign, also when an own process is unmatched (no attribution by count); a second pass over "
    "the window attributes the KFD PIDs the first left unmatched in the same way within the larger of the "
    "match tolerance and 1 GiB (drm-vram-near: small own processes whose KFD and DRM VRAM differ by a fixed "
    "few hundred MiB), and drops that attribution from every KFD PID present in a sample that has more own KFD "
    "PIDs than own processes (of that sample and of every sample up to 5 s before it, at least the one before: an "
    "exited rank's KFD entry outlives its process until the driver reaps it); a third pass (drm-vram-importer) gives an own "
    "process that maps memory our own GPU processes exported (its DRM VRAM above 1 GiB, more than the KFD VRAM "
    "of its candidate by no more than the VRAM our attributed KFD PIDs hold on the measured GPUs, as the "
    "UMBP KV-offload server once vLLM registers its KV cache with it) the KFD PID left unmatched in that "
    "sample that holds at most 1 GiB on every measured GPU (within the near bound of its DRM VRAM less its "
    "drm-shared-vram where the sample records it), only when such KFD PIDs are no more than such processes, "
    "and the same drop rule applies to it; attribution is made "
    "over the whole window before the checks (a "
    "KFD PID attributed own in any sample is own in every sample, so own ranks that appear while a load window "
    "is open are not foreign, and a PID of the pre-window sample is foreign there only when no sample matches "
    "it); every other KFD PID on a measured GPU is foreign. "
    "In a load window (server spawn to readiness) a foreign PID that appears during the window, never holds "
    "more than 1 GiB on a measured GPU and is gone by its end is tolerated and listed under tolerated: it "
    "cannot have shrunk the server's KV pool, which is checked separately against its minimum."
)


def _read_optional(path: Path) -> int | None:
    try:
        return _read_integer(path)
    except (FileNotFoundError, ValueError, OSError):
        return None


def kfd_snapshot(
    topology_root: Path, process_root: Path, gpu_count: int, gpu_ids: list[int], timer=_untimed
) -> dict[int, dict[int, dict[str, int | None]]]:
    """{KFD host PID: {GPU ordinal: {vram, queues, cu_occupancy, sdma_us}}} for every KFD process that holds
    VRAM or a queue on a listed GPU. KFD lists every process on the host (other containers' host PIDs too).
    ``timer`` (a ReadTimer) times each kind of read: kfd_queues, kfd_vram, kfd_cu_occupancy, kfd_sdma."""
    kfd_ids = gpu_id_map(topology_root, gpu_count)
    by_kfd = {kfd_ids[gpu]: gpu for gpu in gpu_ids}
    out: dict[int, dict[int, dict[str, int | None]]] = {}
    for process in process_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            queues: dict[int, int] = {}
            with timer("kfd_queues", process.name):
                for path in (process / "queues").glob("*/gpuid"):
                    kfd = _read_optional(path)
                    if kfd in by_kfd:
                        queues[by_kfd[kfd]] = queues.get(by_kfd[kfd], 0) + 1
            row = {}
            for gpu in gpu_ids:
                kfd = kfd_ids[gpu]
                with timer("kfd_vram", process.name):
                    vram = _process_vram_bytes(process, kfd)
                if vram > 0 or queues.get(gpu):
                    with timer("kfd_cu_occupancy", process.name):
                        cu_occupancy = _read_optional(process / f"stats_{kfd}" / "cu_occupancy")
                    with timer("kfd_sdma", process.name):
                        sdma_us = _read_optional(process / f"sdma_{kfd}")
                    row[gpu] = {
                        "vram": vram,
                        "queues": queues.get(gpu, 0),
                        "cu_occupancy": cu_occupancy,
                        "sdma_us": sdma_us,
                    }
        except (FileNotFoundError, ProcessLookupError, OSError):
            continue  # the process exited while being read
        if row:
            out[int(process.name)] = row
    return out


def device_busy(
    drm_root: Path, topology_root: Path, gpu_count: int, gpu_ids: list[int], timer=_untimed
) -> dict[int, int | None]:
    """DRM ``gpu_busy_percent`` per listed GPU ordinal (device level; the card is matched by PCI address)."""
    addresses = pci_ordinals(topology_root, gpu_count)
    busy: dict[int, int | None] = {gpu: None for gpu in gpu_ids}
    for card in drm_root.iterdir():
        name = card.name
        if not (name.startswith("card") and name[4:].isdigit()):
            continue
        address = Path(os.path.realpath(card / "device")).name.lower()
        gpu = addresses.get(address)
        if gpu in busy:
            with timer("drm_busy", name):
                busy[gpu] = _read_optional(card / "device" / "gpu_busy_percent")
    return busy


def memory_counters(
    roots: dict[str, Path], gpu_count: int, gpu_ids: list[int], kfd: dict, timer=_untimed
) -> dict[str, dict]:
    """Memory placement counters a VRAM eviction shows in: {"evicted_ms": {KFD host PID: {GPU ordinal: KFD
    stats_<gpu_id>/evicted_ms}} for the processes of the kfd snapshot ``kfd``, "gtt_used" and "vram_used":
    {GPU ordinal: DRM mem_info_gtt_used / mem_info_vram_used bytes}}. A counter the kernel does not expose
    is left out. Recorded in each sample; no verdict reads them."""
    kfd_ids = gpu_id_map(roots["topology"], gpu_count)
    evicted: dict[int, dict[int, int]] = {}
    for pid, row in kfd.items():
        for gpu in row:
            with timer("kfd_evicted", pid):
                value = _read_optional(roots["process"] / str(pid) / f"stats_{kfd_ids[gpu]}" / "evicted_ms")
            if value is not None:
                evicted.setdefault(pid, {})[gpu] = value
    gtt: dict[int, int] = {}
    vram: dict[int, int] = {}
    addresses = pci_ordinals(roots["topology"], gpu_count)
    for card in roots["drm"].iterdir():
        if not (card.name.startswith("card") and card.name[4:].isdigit()):
            continue
        gpu = addresses.get(Path(os.path.realpath(card / "device")).name.lower())
        if gpu not in gpu_ids:
            continue
        with timer("drm_mem_info", card.name):
            for name, out in (("mem_info_gtt_used", gtt), ("mem_info_vram_used", vram)):
                value = _read_optional(card / "device" / name)
                if value is not None:
                    out[gpu] = value
    return {"evicted_ms": evicted, "gtt_used": gtt, "vram_used": vram}


def own_processes(
    pgids: Iterable[int], proc_root: Path, timer=_untimed
) -> dict[int, dict[str, object]]:
    """Processes of the given process groups and all their descendants (this PID namespace), with whether
    each has /dev/kfd open and its largest DRM fdinfo VRAM. ``timer`` times proc_stat (the process scans),
    proc_fdinfo and proc_fd."""
    pgids = set(pgids)
    members = []
    with timer("proc_stat"):
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(encoding="utf-8")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if int(stat[stat.rindex(")") + 2 :].split()[2]) in pgids:
                members.append(int(entry.name))
        tree: dict[int, int] = {}
        for pid in members:
            if pid not in tree:
                tree.update(process_tree(pid, proc_root))
    by_device: dict[int, dict[str, int]] = {}
    shared: dict[int, int] = {}
    drm = drm_vram_per_process(tree, proc_root, timer, by_device, shared)
    out: dict[int, dict[str, object]] = {}
    for pid, pgid in tree.items():
        kfd_open = False
        try:
            with timer("proc_fd", pid):
                fds = list((proc_root / str(pid) / "fd").iterdir())
            for fd in fds:
                try:
                    if os.readlink(fd) == "/dev/kfd":
                        kfd_open = True
                        break
                except OSError:
                    continue
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
        try:
            comm = (proc_root / str(pid) / "comm").read_text(encoding="utf-8").strip()
        except OSError:
            comm = "unknown"
        out[pid] = {"pgid": pgid, "comm": comm, "kfd_open": kfd_open, "drm_vram": drm.get(pid, 0)}
        if pid in shared:
            out[pid]["drm_shared_vram"] = shared[pid]
        if pid in by_device:
            out[pid]["drm_vram_by_pdev"] = dict(sorted(by_device[pid].items()))
    return out


def own_drm_gpus(own: dict, topology_root: Path, gpu_count: int) -> None:
    """Add ``drm_gpu`` to each own process that holds VRAM on PCI devices: the GPU ordinal of the device with
    the most of it, or None when two devices tie or the device is not one of the host's GPUs. A rank's
    physical GPU, also under a permuted HIP_VISIBLE_DEVICES."""
    ordinals: dict[str, int] | None = None
    for info in own.values():
        devices = info.get("drm_vram_by_pdev")
        if not devices:
            continue
        if ordinals is None:
            try:
                ordinals = pci_ordinals(topology_root, gpu_count)
            except (OSError, KeyError, ValueError):
                ordinals = {}
        ranked = sorted(devices.items(), key=lambda item: -item[1])
        unique = len(ranked) == 1 or ranked[0][1] > ranked[1][1]
        info["drm_gpu"] = ordinals.get(ranked[0][0]) if unique else None


def window_sample(
    roots: dict[str, Path], gpu_count: int, gpu_ids: list[int], own_pgids: list[int]
) -> dict:
    """One sample: KFD per-process state on the GPUs, device busy, and the own process set; with its read cost,
    per kind of read (cost_parts_ms) and the single reads over SLOW_READ_MS (slow_reads)."""
    start = time.time()
    timer = ReadTimer()
    sample = {
        "t": start,
        "utc": _utc(start),
        "kfd": kfd_snapshot(roots["topology"], roots["process"], gpu_count, gpu_ids, timer),
        "busy": device_busy(roots["drm"], roots["topology"], gpu_count, gpu_ids, timer),
        "own": own_processes(own_pgids, roots["proc"], timer),
    }
    own_drm_gpus(sample["own"], roots["topology"], gpu_count)
    sample["memory"] = memory_counters(roots, gpu_count, gpu_ids, sample["kfd"], timer)
    sample["cost_ms"] = round((time.time() - start) * 1000, 3)
    sample["cost_parts_ms"] = {kind: round(ms, 3) for kind, ms in sorted(timer.parts.items())}
    sample["slow_reads"] = timer.slow
    return sample


def _utc(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def idle_check(
    roots: dict[str, Path], gpu_count: int, gpu_ids: list[int], reads: int = 5, spacing: float = 0.1
) -> dict:
    """Device busy read ``reads`` times ``spacing`` s apart (taken while the measured server is idle)."""
    rows = []
    for index in range(reads):
        if index:
            time.sleep(spacing)
        rows.append(
            {
                "utc": _utc(time.time()),
                "busy": device_busy(roots["drm"], roots["topology"], gpu_count, gpu_ids),
            }
        )
    return {"reads": rows, "max_busy": max((v or 0) for row in rows for v in row["busy"].values())}


def _norm_sample(sample: dict) -> dict:
    """JSON round trip turns integer keys into strings; restore them."""
    return {
        **sample,
        "kfd": {int(p): {int(g): v for g, v in row.items()} for p, row in sample["kfd"].items()},
        "busy": {int(g): v for g, v in sample["busy"].items()},
        "own": {int(p): v for p, v in sample["own"].items()},
    }


def _attribute(
    sample: dict,
    own_kfd: dict[int, str],
    exclude: set[int],
    tolerance: float,
    slack: int = 0,
    label: str = "drm-vram-match",
) -> None:
    """Add KFD PIDs of this sample to ``own_kfd`` that match an own process by DRM VRAM.

    A KFD PID is own only when its largest VRAM on a measured GPU is within ``tolerance`` (relative) or, when
    given, ``slack`` bytes (absolute; the verdict's second pass VERDICT_NEAR_SLACK_BYTES, the abort
    ABORT_MATCH_SLACK_BYTES) of the DRM fdinfo
    VRAM of an own process (process group member with /dev/kfd open and >= 1 MiB DRM VRAM), in a one-to-one
    pairing of this sample's KFD PIDs with own processes. The pairing is a maximum matching (augmenting
    paths) in which the KFD PIDs already attributed own are placed first and stay matched; every own KFD PID
    present in the sample keeps one own process whether or not it matches now, so new KFD PIDs are attributed
    to at most the remaining own processes.

    Nothing else is attributed: an unmatched KFD PID is foreign even when an own process is still unmatched.
    (An earlier count fallback gave unmatched KFD PIDs to unmatched own processes; in live load windows it
    recorded other tenants' 250 GiB processes as own. A greedy nearest-value pairing, largest VRAM first, left
    an own EP4 Petit rank unmatched: the ranks hold near-equal VRAM, DRM fdinfo VRAM exceeds KFD VRAM by a
    per-rank 0.14-0.64 GiB, and the greedy pass gave the DRM values nearest to one rank to two others, leaving
    the last rank more than 2 % from the only free process in every sample. A false violation is acceptable;
    a missed foreign process is not.)
    """
    holders = {
        pid: int(info["drm_vram"])
        for pid, info in sample["own"].items()
        if info["kfd_open"] and info["drm_vram"] >= OWN_MIN_DRM_VRAM_BYTES
    }
    vram = {
        pid: max(g["vram"] for g in row.values())
        for pid, row in sample["kfd"].items()
        if pid not in exclude
    }
    edges = {
        pid: sorted(
            (
                own
                for own, drm in holders.items()
                if v and abs(drm - v) <= max(tolerance * max(v, drm), slack)
            ),
            key=lambda own: (abs(holders[own] - v), own),
        )
        for pid, v in vram.items()
    }
    paired: dict[int, int] = {}  # own process -> KFD PID

    def augment(pid: int, seen: set[int]) -> bool:
        for own in edges[pid]:
            if own in seen:
                continue
            seen.add(own)
            if own not in paired or augment(paired[own], seen):
                paired[own] = pid
                return True
        return False

    already = sorted((pid for pid in vram if pid in own_kfd), key=lambda pid: (-vram[pid], pid))
    for pid in already:
        augment(pid, set())
    # Each own KFD PID present keeps one own process, matched now or not: new PIDs fill only the rest.
    slots = len(holders) - len(already)
    for pid in sorted(
        (pid for pid in vram if pid not in own_kfd), key=lambda pid: (-vram[pid], pid)
    ):
        if slots <= 0:
            break
        if augment(pid, set()):
            slots -= 1
    for own, pid in sorted(paired.items()):
        if pid not in own_kfd:
            own_kfd[pid] = f"{label}:{own}"


# The KFD VRAM an importing own process may hold itself (drm-vram-importer): at most a resident's.
IMPORTER_MAX_KFD_VRAM_BYTES = RESIDENT_MAX_VRAM_BYTES


def _attribute_importers(
    sample: dict, own_kfd: dict[int, str], gpu_ids: list[int], tolerance: float, slack: int
) -> None:
    """Add to ``own_kfd`` the KFD PIDs of own processes that map memory our own GPU processes exported.

    Such a process (the UMBP KV-offload server, once vLLM registers its KV cache with it for IPC; toolkit port
    fix of amd-tracking 312e8f30, whose verdicts called it foreign) has DRM fdinfo VRAM that counts the imported
    memory while its KFD VRAM does not: DRM 129.8 GB, KFD 2-698 MB in a vLLM DP2 + UMBP C=256 window. An own process
    is an importer in this sample when it holds /dev/kfd, more than IMPORTER_MAX_KFD_VRAM_BYTES of DRM VRAM and
    no attributed KFD PID present keeps it (pairing within max(tolerance, slack) as the passes above). A
    candidate is a KFD PID of the sample no pass attributed, holding at most IMPORTER_MAX_KFD_VRAM_BYTES on every
    measured GPU, whose DRM-minus-KFD excess over the importer is no more than the VRAM the attributed KFD PIDs
    present hold on the measured GPUs (what it can have imported from us) and, where the sample records the
    importer's drm_shared_vram, within max(tolerance, slack) of its DRM VRAM less that shared VRAM. Candidates
    are attributed only when they are no more than the importers (one-to-one, so a foreign PID can only be called
    own in place of one of our importers, never beside them)."""
    holders = {
        pid: info
        for pid, info in sample["own"].items()
        if info["kfd_open"] and info["drm_vram"] >= OWN_MIN_DRM_VRAM_BYTES
    }
    vram = {pid: max(g["vram"] for g in row.values()) for pid, row in sample["kfd"].items()}
    present = [pid for pid in sample["kfd"] if pid in own_kfd]

    def near(drm: int, v: int) -> bool:
        return bool(v) and abs(drm - v) <= max(tolerance * max(v, drm), slack)

    # the own processes the attributed KFD PIDs present keep (one-to-one, nearest first)
    # an importer an earlier sample paired keeps its KFD PID while that PID is present
    kept = {
        int(own_kfd[pid].split(":", 1)[1]) for pid in present if own_kfd[pid].startswith("drm-vram-importer:")
    }
    for pid in sorted(present, key=lambda pid: (-vram[pid], pid)):
        if own_kfd[pid].startswith("drm-vram-importer:"):
            continue
        free = [own for own, info in holders.items() if own not in kept and near(int(info["drm_vram"]), vram[pid])]
        if free:
            kept.add(min(free, key=lambda own: (abs(int(holders[own]["drm_vram"]) - vram[pid]), own)))
    importers = {
        own: info
        for own, info in holders.items()
        if own not in kept and int(info["drm_vram"]) > IMPORTER_MAX_KFD_VRAM_BYTES
    }
    if not importers:
        return
    ours = sum(g["vram"] for pid in present for gpu, g in sample["kfd"][pid].items() if gpu in gpu_ids)
    candidates: dict[int, list[int]] = {}
    for pid, row in sample["kfd"].items():
        if pid in own_kfd or vram[pid] > IMPORTER_MAX_KFD_VRAM_BYTES:
            continue
        fits = []
        for own, info in importers.items():
            drm = int(info["drm_vram"])
            if drm - vram[pid] > ours:
                continue
            shared = info.get("drm_shared_vram")
            if shared is not None and not near(drm - int(shared), vram[pid]):
                continue
            fits.append(own)
        if fits:
            candidates[pid] = fits
    if not candidates or len(candidates) > len(importers):
        return
    paired: dict[int, int] = {}  # KFD PID -> importer
    for pid in sorted(candidates, key=lambda pid: (-vram[pid], pid)):
        own = next((own for own in sorted(candidates[pid]) if own not in paired.values()), None)
        if own is None:
            return  # more candidates than the importers they fit: this pass attributes none
        paired[pid] = own
    for pid, own in paired.items():
        own_kfd[pid] = f"drm-vram-importer:{own}"


# drm-vram's fourth pass (toolkit port addition): own processes that export memory to their peers.
EXPORTER_RULE = (
    "drm-vram exporter pass (drm-vram-exporter, after the importer pass; stated in a verdict only when it "
    "attributes a KFD PID): an own rank that both exports memory to its peer ranks and imports theirs (vLLM DEP8: "
    "each worker's MoRI symmetric heap and IPC buffers are mapped by its seven peers) reads DRM fdinfo VRAM that "
    "counts the imported buffers (shared) and KFD VRAM that counts its own exported ones, so its KFD VRAM lies "
    "between its DRM VRAM less its drm-shared-vram and its DRM VRAM, far from both, and no pass above pairs it. "
    "An own process with /dev/kfd open, at least 1 MiB DRM VRAM, a recorded drm-shared-vram above 1 GiB and a "
    "recorded DRM GPU (drm_gpu: the device holding most of its DRM VRAM) that no attributed KFD PID present keeps "
    "is an exporter on that GPU; a KFD PID no pass attributed is its candidate in that sample when its home GPU "
    "(the one GPU where it holds more than 1 GiB; at most 1 GiB, the peer rows, on every other) is the exporter's "
    "DRM GPU and its VRAM there lies within [DRM VRAM - drm-shared-vram, DRM VRAM] of the exporter. A GPU's "
    "candidate is attributed only when that GPU has exactly one exporter and one candidate (one-to-one, so a "
    "foreign PID can only be called own in place of one of our ranks, never beside it), and the drop rule of the "
    "near pass (more own KFD PIDs than own processes in a sample) applies to it."
)


def _attribute_exporters(sample: dict, own_kfd: dict[int, str], gpu_ids: list[int], tolerance: float) -> None:
    """Add to ``own_kfd`` the KFD PIDs of own ranks that export memory to their peers (EXPORTER_RULE).

    In vLLM DEP8 (r1-vllm-pair-a, 2026-12-17T04:10:05.499Z) every worker's KFD VRAM exceeds its DRM VRAM less
    drm_shared_vram by the same ~120.31 GB on all 8 GPUs (GPU 0: KFD 297465188352, DRM 787847639040, shared
    610690662400), so the relative, near and importer passes leave all eight foreign. An exporter is an own
    process that no attributed KFD PID present keeps (pairing within ``tolerance`` of its DRM VRAM, nearest
    first, as the importer pass), with a recorded drm_shared_vram above IMPORTER_MAX_KFD_VRAM_BYTES and a
    recorded drm_gpu among ``gpu_ids``; a candidate is an unattributed KFD PID whose only row above
    PLACEMENT_PEER_MAX_VRAM_BYTES is on that GPU, its VRAM there within [drm_vram - drm_shared_vram, drm_vram].
    Attributed only on a GPU with exactly one exporter and one candidate."""
    holders = {
        pid: info
        for pid, info in sample["own"].items()
        if info["kfd_open"] and info["drm_vram"] >= OWN_MIN_DRM_VRAM_BYTES
    }
    vram = {pid: max(g["vram"] for g in row.values()) for pid, row in sample["kfd"].items()}
    present = [pid for pid in sample["kfd"] if pid in own_kfd]

    def near(drm: int, v: int) -> bool:
        return bool(v) and abs(drm - v) <= tolerance * max(v, drm)

    # the own processes the attributed KFD PIDs present keep: an exporter's or importer's by its label, any other
    # by the nearest free DRM VRAM within the tolerance
    kept = {
        int(own_kfd[pid].split(":", 1)[1])
        for pid in present
        if own_kfd[pid].startswith(("drm-vram-exporter:", "drm-vram-importer:"))
    }
    for pid in sorted(present, key=lambda pid: (-vram[pid], pid)):
        if own_kfd[pid].startswith(("drm-vram-exporter:", "drm-vram-importer:")):
            continue
        free = [own for own, info in holders.items() if own not in kept and near(int(info["drm_vram"]), vram[pid])]
        if free:
            kept.add(min(free, key=lambda own: (abs(int(holders[own]["drm_vram"]) - vram[pid]), own)))
    exporters: dict[int, list[int]] = {}  # GPU -> own processes exporting there
    for own, info in holders.items():
        shared, gpu = info.get("drm_shared_vram"), info.get("drm_gpu")
        if own in kept or shared is None or gpu is None or int(gpu) not in gpu_ids:
            continue
        if int(shared) > IMPORTER_MAX_KFD_VRAM_BYTES:
            exporters.setdefault(int(gpu), []).append(own)
    if not exporters:
        return
    candidates: dict[int, list[int]] = {}  # GPU -> KFD PIDs that fit its exporter
    for pid, row in sample["kfd"].items():
        if pid in own_kfd:
            continue
        home = [gpu for gpu, g in row.items() if g["vram"] > PLACEMENT_PEER_MAX_VRAM_BYTES]
        if len(home) != 1 or home[0] not in exporters or len(exporters[home[0]]) != 1:
            continue
        info = holders[exporters[home[0]][0]]
        drm, shared = int(info["drm_vram"]), int(info["drm_shared_vram"])
        if drm - shared <= row[home[0]]["vram"] <= drm:
            candidates.setdefault(home[0], []).append(pid)
    for gpu, pids in sorted(candidates.items()):
        if len(pids) == 1:
            own_kfd[pids[0]] = f"drm-vram-exporter:{exporters[gpu][0]}"


ATTRIBUTION_MODES = ("drm-vram", "placement")
PLACEMENT_RULE = (
    "placement attribution (for a PID-namespaced container whose /proc cannot resolve KFD host PIDs, run alone "
    "on every GPU of the host under the host GPU lock): the window must sample every GPU of the host; own KFD "
    "PIDs are those that are on exactly one GPU and alone on it in every sample they appear in (a load window: "
    "absent from its pre-window sample; at its last sample, i.e. readiness; a measurement window: in every "
    "sample; in either window, when no own process has /dev/kfd open at its last sample (a load that failed, a "
    "server that exited or was stopped during the window), in every sample from their first to their last, "
    "from the first sample in a measurement window, and gone at the last; a measurement window's PID that is in "
    "every sample from the first until it disappears for good, where our process groups' /dev/kfd holders "
    "dropped within 30 s before that, is an own rank that exited (a crashed rank): own, and reported once as "
    "placement-rank-exited at its first absent sample instead of as foreign or as a missing rank after it); "
    "admissible iff no GPU has a KFD owner in a load window's pre-window sample (none before our start), every "
    "sample has at most as many own KFD PIDs as our process groups have processes with /dev/kfd open (in that "
    "sample or the one before: a subprocess that just closed /dev/kfd keeps its KFD entry briefly), every "
    "GPU has exactly one own KFD PID (one per rank) in every sample of a measurement window and at the end of "
    "a load window, no other KFD PID appears on any GPU (no tolerance for small brief ones), and the sampler "
    "gaps and activity checks of the admissibility rule hold; owners after our stop are checked by "
    "owners_after_stop (manage_server.py run records them in run.json after_stop). "
    "Peer rows (toolkit port amendment): a PID's home GPUs are those on which it holds more "
    "than placement_peer_max_vram_bytes (default 1 GiB) in some judged sample; a PID with a home GPU is placed by "
    "its home GPUs alone, its rows on other GPUs (never above that bound) are peer rows, ignored for being on "
    "exactly one GPU and alone on it, as a vLLM DEP8 worker's 2 MiB rows on its seven peers' GPUs (MoRI/IPC); a "
    "PID without a home GPU is placed by all its rows, as before. In a load window, a PID without a home GPU that "
    "is absent from the pre-window sample and appears only in samples whose KFD PIDs are no more than our "
    "processes with /dev/kfd open (of that sample and the one before) is ours by count (every KFD PID of those "
    "samples can be one of our processes: a short-lived subprocess of the server, such as vLLM's 224 of 2 MiB in "
    "a DEP8 load): it is attributed own as placement-newcomer:gpu<N> (placement-newcomer when on several GPUs), "
    "does not make a PID with a home GPU share its GPU and is not a rank (it counts for no GPU's one own KFD PID); "
    "any other PID without a home GPU is placed as before"
)
PLACEMENT_PEER_MAX_VRAM_BYTES = RESIDENT_MAX_VRAM_BYTES
# Stated in a load window's verdict only when it attributes a KFD PID the rule above leaves foreign, so every other
# verdict keeps its bytes (as EXPORTER_RULE).
PLACEMENT_INCUMBENT_RULE = (
    "placement incumbent amendment (load windows): a PID with a home GPU is that GPU's incumbent over another PID "
    "on it when it has been in every judged sample since a sample before the other's arrival (the first sample of "
    "the other's current run of consecutive samples) and its own arrival sample had no more KFD PIDs than our "
    "processes with /dev/kfd open (of that sample and the one before: every KFD PID there can be ours); a later "
    "arrival does not make its incumbent share the GPU, while it shares the GPU itself (foreign: it appears, holds "
    "VRAM, is active). So another user's process that joins our rank's GPU during the load still voids the window "
    "and, holding more than 1 GiB for the abort time, still aborts the start, naming itself; our rank stays own. "
    "Two PIDs that arrive in the same sample share the GPU, as before. A load window's pre-window sample has no KFD "
    "owner (placement-owner-before-start), so our rank, the first PID on its GPU after our start, is its incumbent "
    "unless another process came there first: then our rank is the later arrival and foreign, the start still "
    "aborts and the window fails, and the earlier process, while it stays, may be taken for that GPU's rank "
    "(placement cannot tell them apart). The amendment makes no window admissible that PLACEMENT_RULE alone does "
    "not: a waived share leaves its later arrival foreign. Before it, another user's processes that came and went "
    "on our GPUs (r1-lease-b and r1-lease-c, 2026-12-20: 8 at a time, one per GPU, 1.8-3.6 GB for 2-20 s) made "
    "our ranks foreign for the rest of the window, and the abort named one of our own ranks (PID 305307, GPU 7, "
    "132672049152 bytes) after the visitors had gone"
)

# Stated beside PLACEMENT_INCUMBENT_RULE only in a measurement window's verdict it changes (every other verdict keeps
# its bytes).
PLACEMENT_INCUMBENT_MEASUREMENT_RULE = (
    "placement incumbent amendment in measurement windows (toolkit, 2026-12-21): the incumbent amendment applies to a "
    "measurement window as to a load window. Our rank, alone on its GPU from the window's first sample (or since "
    "before the other's arrival), stays own when another PID joins its GPU later; the later arrival is foreign "
    "from the sample it appears in and voids the window (foreign-appeared, foreign-vram), so no window becomes "
    "admissible. Before it, a visitor late in the window made our ranks shared for the whole window: foreign from "
    "the first sample (foreign_at_start), each GPU missing its rank in every sample (r1d-R5, 2026-12-21: visitors only "
    "from 04:49:13Z of a window from 03:52:23Z, 56221 foreign-vram and 55520 placement-rank-missing violations "
    "from its first sample; with the amendment 701 foreign-vram, from the visitors' first sample)"
)

# Stated in a measurement window's verdict only when it attributes a satellite (every other verdict keeps its bytes).
PLACEMENT_SATELLITE_RULE = (
    "placement satellite amendment in measurement windows (toolkit, 2026-12-22): a KFD PID of a measurement window "
    "that has no home GPU (never more than placement_peer_max_vram_bytes on any GPU in any judged sample), has rows "
    "on more than one GPU in some sample, and that the window's drm-vram cross-check (drm-vram's first three passes "
    "over the same samples: a one-to-one pairing of KFD VRAM with the DRM fdinfo VRAM of our process groups' "
    "processes that have /dev/kfd open and at least 1 MiB DRM VRAM, our KFD PIDs placed first, with its drop rule) "
    "attributes to one of our processes is own as placement-satellite:<that attribution>. A satellite is not a rank "
    "(it counts for no GPU's one own KFD PID), does not make a PID with a home GPU share its GPU, and counts among "
    "the own KFD PIDs of the more-owners check. So ATOM DEP8's engine-core and API-server processes, which open all "
    "eight GPUs at 2 MiB each beside one rank per GPU, are own. A visitor is not: one above the bound on some GPU "
    "has a home GPU and shares it with our rank (or, arriving later, is foreign by the incumbent amendment); a small "
    "one is attributed by the cross-check only to one of our processes that no KFD PID of ours keeps, within 1 GiB of "
    "that process's DRM VRAM, and else stays foreign (foreign-vram, foreign-appeared), as does a small process of ours "
    "the visitor displaced, whose rows then make every rank share its GPU. Before it, r1-ref-up's ATOM DEP8 C=256 "
    "AgentX window (2026-12-22, 3680 samples) read not admissible with 25 foreign KFD PIDs, all the server's own: "
    "the 8 ranks (262-265 GiB, one per GPU) and 17 processes at 2 MiB on every GPU that the cross-check attributed "
    "to the server's process group"
)

# A rank that exits (or closes /dev/kfd) keeps its KFD entry until the driver reaps it, seconds later (a DEP8 rank
# that aborted out of device memory, eight EP8 ranks ending a torchrun bench at 0.5 s samples): counted against the
# own processes of that sample and the one before only, the KFD PIDs outnumber them, the drop rule takes every
# attribution and calls the job's own ranks foreign. drm-vram's drop rule counts the own processes of the samples up
# to this lag before (own_counts lag_s).
KFD_REAP_LAG_S = 5.0


def own_counts(samples: list[dict], min_drm_vram: int | None = None, lag_s: float | None = None) -> list[int]:
    """Per sample, our processes with /dev/kfd open (and, with ``min_drm_vram``, at least that DRM VRAM) in that
    sample or the one before: a sample reads KFD before /proc, and a process that has just closed /dev/kfd or
    exited keeps its KFD entry until the driver reaps it, so it is counted once more. With ``lag_s``, also those
    of every earlier sample at most ``lag_s`` seconds before it (KFD_REAP_LAG_S: an entry can outlive its process
    by more than one sample). The count every "no more own KFD PIDs than own processes" check of the attribution
    compares with (drm-vram's drop rule, with lag_s; placement's newcomers and its more-owners check)."""
    counts: list[int] = []
    previous: set = set()
    recent: list[tuple[float, set]] = []  # (time, holders) of the samples before, within lag_s
    for sample in samples:
        holders = {
            pid
            for pid, info in sample["own"].items()
            if info["kfd_open"] and (min_drm_vram is None or info["drm_vram"] >= min_drm_vram)
        }
        counted = holders | previous
        if lag_s is not None:
            now = float(sample["t"])
            recent = [(t, pids) for t, pids in recent if now - t <= lag_s]
            for _, pids in recent:
                counted |= pids
            recent.append((now, holders))
        counts.append(len(counted))
        previous = holders
    return counts


PLACEMENT_EXIT_LAG_S = 30.0


def _rank_exited(pid: int, judged: list[dict], kfd_open_counts: list[int]) -> bool:
    """PLACEMENT_RULE's exited rank: in a measurement window, ``pid`` is in every sample from the first to its
    last and in none after, and our process groups' /dev/kfd holders dropped within PLACEMENT_EXIT_LAG_S
    before its last sample or at the sample after it (the driver reaps a dead process's KFD entry seconds
    after the process is gone: 4.5 s for a DEP8 rank that aborted out of device memory)."""
    seen = [index for index, sample in enumerate(judged) if pid in sample["kfd"]]
    if not seen or seen[0] != 0 or seen[-1] - seen[0] + 1 != len(seen) or seen[-1] == len(judged) - 1:
        return False
    last, gone = seen[-1], seen[-1] + 1
    low = float(judged[last]["t"]) - PLACEMENT_EXIT_LAG_S
    return any(
        kfd_open_counts[index] < kfd_open_counts[index - 1]
        for index in range(1, gone + 1)
        if float(judged[index]["t"]) >= low
    )


def _placement(
    meta: dict, samples: list[dict], cross_own: Mapping[int, str] | None = None
) -> tuple[dict[int, str], list[dict], set[int]]:
    """PLACEMENT_RULE: the own KFD PIDs ({pid: "placement:gpu<N>"}, and in a load window the small newcomers of
    the peer-row amendment as "placement-newcomer:gpu<N>"), the placement violations and the own PIDs that only
    PLACEMENT_INCUMBENT_RULE makes own (incumbents that a later arrival would have made share; in a measurement
    window too, PLACEMENT_INCUMBENT_MEASUREMENT_RULE). ``cross_own``: the window's drm-vram cross-check
    attribution ({KFD PID: label}); in a measurement window its small multi-GPU PIDs without a home GPU are own
    as "placement-satellite:<label>" (PLACEMENT_SATELLITE_RULE). None (or empty) leaves the rule as before."""
    gpu_ids = list(meta["gpu_ids"])
    gpu_count = int(meta.get("gpu_count", 8))
    violations: list[dict] = []
    if sorted(gpu_ids) != list(range(gpu_count)):
        violations.append(
            {
                "kind": "placement-not-all-gpus",
                "detail": f"placement attribution needs every GPU of the host 0..{gpu_count - 1} "
                f"sampled, not {gpu_ids}",
            }
        )
    load = bool(meta.get("load"))
    before = set(samples[0]["kfd"]) if load else set()
    judged = samples[1:] if load else samples
    # A window that ends with none of our processes holding /dev/kfd (a load that failed, a server that
    # exited or was stopped during the window): its ranks never reach the last sample, so they are judged by
    # an unbroken run of samples that ends before it instead (they still fail the window).
    ended = not any(info["kfd_open"] for info in samples[-1]["own"].values())
    final = set(samples[-1]["kfd"]) if load and not ended else None
    # Peer rows: a PID is placed by its home GPUs (more than the bound in some judged sample) when it has one.
    peer_max = int(meta.get("placement_peer_max_vram_bytes", PLACEMENT_PEER_MAX_VRAM_BYTES))
    home: dict[int, set[int]] = {}
    for sample in judged:
        for pid, row in sample["kfd"].items():
            for gpu, g in row.items():
                if g["vram"] > peer_max:
                    home.setdefault(pid, set()).add(gpu)

    def placed(pid: int, row: dict) -> list[int]:
        return [gpu for gpu in row if gpu in home[pid]] if pid in home else list(row)

    # Small newcomers of a load window that may be ours: no home GPU, absent before, and every sample they are in
    # has no more KFD PIDs than our processes with /dev/kfd open (of that sample and the one before).
    kfd_open_counts = own_counts(samples)
    newcomers: set[int] = set()
    if load:
        crowded: set[int] = set()
        for sample, count in zip(samples, kfd_open_counts):
            if len(sample["kfd"]) > count:
                crowded.update(sample["kfd"])
        newcomers = {
            pid
            for sample in judged
            for pid in sample["kfd"]
            if pid not in home and pid not in before and pid not in crowded
        }
    # PLACEMENT_SATELLITE_RULE (measurement windows): small PIDs on several GPUs that the drm-vram cross-check
    # attributes to one of our processes
    satellites: set[int] = set()
    if not load and cross_own:
        satellites = {
            pid
            for sample in judged
            for pid, row in sample["kfd"].items()
            if len(row) > 1 and pid not in home and pid in cross_own
        }
    beside = newcomers | satellites  # PIDs that do not make a PID with a home GPU share its GPU
    gpus_of: dict[int, set[int]] = {}
    shared: set[int] = set()
    # PLACEMENT_INCUMBENT_RULE (load windows): the judged sample each PID's current run of consecutive samples began,
    # and the judged samples with more KFD PIDs than our processes with /dev/kfd open (no incumbent arrives in one)
    arrived: dict[int, int] = {}
    waived: set[int] = set()  # PIDs a later arrival would have made share their GPU under PLACEMENT_RULE alone
    crowded_at = {
        index
        for index, (sample, count) in enumerate(zip(judged, kfd_open_counts[len(samples) - len(judged):]))
        if len(sample["kfd"]) > count
    }

    def incumbent(pid: int, other: int) -> bool:
        # PLACEMENT_INCUMBENT_MEASUREMENT_RULE: in a measurement window too
        return pid in home and arrived[pid] < arrived[other] and arrived[pid] not in crowded_at

    for index, sample in enumerate(judged):
        arrived = {pid: arrived.get(pid, index) for pid in sample["kfd"]}
        on_gpu: dict[int, list[int]] = {}
        for pid, row in sample["kfd"].items():
            gpus = placed(pid, row)
            gpus_of.setdefault(pid, set()).update(gpus)
            for gpu in gpus:
                on_gpu.setdefault(gpu, []).append(pid)
        for pids in on_gpu.values():
            for pid in pids:
                others = [other for other in pids if other != pid and not (pid in home and other in beside)]
                if any(not incumbent(pid, other) for other in others):
                    shared.add(pid)
                elif others:
                    waived.add(pid)
    own: dict[int, str] = {}
    exited: dict[int, int] = {}  # a measurement window's own rank that exited during it: its first absent sample
    for pid, gpus in sorted(gpus_of.items()):
        if pid in before or pid in shared or pid in beside or len(gpus) != 1:
            continue
        if final is not None and pid not in final:
            continue
        if ended:
            seen = [index for index, sample in enumerate(judged) if pid in sample["kfd"]]
            if seen[-1] - seen[0] + 1 != len(seen) or pid in samples[-1]["kfd"] or (not load and seen[0] != 0):
                continue  # an own rank is in every sample from its first to its last, and gone with our processes
        elif final is None and any(pid not in sample["kfd"] for sample in judged):
            if load or not _rank_exited(pid, judged, kfd_open_counts):
                continue  # a measurement window: an own rank is in every sample (no rank replaced between two)
            exited[pid] = next(i for i, sample in enumerate(judged) if pid not in sample["kfd"])
        own[pid] = f"placement:gpu{next(iter(gpus))}"
    for pid in sorted(newcomers):
        gpus = gpus_of[pid]
        own[pid] = f"placement-newcomer:gpu{next(iter(gpus))}" if len(gpus) == 1 else "placement-newcomer"
    for pid in sorted(satellites):
        own[pid] = f"placement-satellite:{cross_own[pid]}"
    if load:
        for pid, row in sorted(samples[0]["kfd"].items()):
            violations.append(
                {
                    "sample": 0,
                    "utc": samples[0]["utc"],
                    "kind": "placement-owner-before-start",
                    "pid": pid,
                    "gpu": sorted(row),
                    "detail": {gpu: g["vram"] for gpu, g in row.items()},
                }
            )
    for pid, index in sorted(exited.items()):
        violations.append(
            {
                "sample": index,
                "utc": samples[index]["utc"],
                "kind": "placement-rank-exited",
                "own_pid": pid,  # not "pid": that key names a foreign PID (window_foreign_pids)
                "gpu": int(own[pid].removeprefix("placement:gpu")),
                "detail": "an own rank, alone on its GPU from the window's first sample, exited during the window "
                "as our process groups' /dev/kfd holders dropped (a crashed rank)",
            }
        )
    exited_gpus = {int(own[pid].removeprefix("placement:gpu")): index for pid, index in exited.items()}
    if ended:
        violations.append(
            {
                "sample": len(samples) - 1,
                "utc": samples[-1]["utc"],
                "kind": "placement-load-failed" if load else "placement-server-exited",
                "detail": "no own process has /dev/kfd open at the window's end: "
                + ("the load ended before readiness" if load else "the server exited or was stopped during the window"),
            }
        )
    checked = [len(samples) - 1] if load else range(len(samples))
    for index, (sample, kfd_open) in enumerate(zip(samples, kfd_open_counts)):
        present = [pid for pid in sample["kfd"] if pid in own]
        ranks = [pid for pid in present if own[pid].startswith("placement:gpu")]
        if len(present) > kfd_open:
            violations.append(
                {
                    "sample": index,
                    "utc": sample["utc"],
                    "kind": "placement-more-owners-than-own-processes",
                    "detail": f"{len(present)} own KFD PIDs, {kfd_open} own processes with /dev/kfd open "
                    "(this sample or the one before)",
                }
            )
        if index not in checked:
            continue
        held = {int(own[pid].removeprefix("placement:gpu")) for pid in ranks}
        for gpu in gpu_ids:
            if gpu not in held and not (gpu in exited_gpus and index >= exited_gpus[gpu]):
                violations.append(
                    {
                        "sample": index,
                        "utc": sample["utc"],
                        "kind": "placement-rank-missing",
                        "gpu": gpu,
                        "detail": "no own KFD PID alone on this GPU",
                    }
                )
    return own, violations, {pid for pid in waived - shared if own.get(pid, "").startswith("placement:gpu")}


def owners_after_stop(
    roots: dict[str, Path], gpu_count: int, timeout: float = 60.0, interval: float = 1.0
) -> dict:
    """KFD owners on every GPU of the host after our server stopped, polled until none or ``timeout``:
    {"clean": no owner left, "owners": {pid: {gpu: vram}} of the last poll, "polls", "seconds", "utc"}."""
    start = time.time()
    polls = 0
    while True:
        polls += 1
        snapshot = kfd_snapshot(
            roots["topology"], roots["process"], gpu_count, list(range(gpu_count))
        )
        if not snapshot or time.time() - start >= timeout:
            break
        time.sleep(interval)
    return {
        "rule": "no KFD owner on any GPU of the host after our server stopped (PLACEMENT_RULE)",
        "clean": not snapshot,
        "owners": {
            str(pid): {str(gpu): g["vram"] for gpu, g in row.items()}
            for pid, row in sorted(snapshot.items())
        },
        "polls": polls,
        "seconds": round(time.time() - start, 3),
        "utc": _utc(time.time()),
    }


def window_verdict(
    meta: dict,
    samples: list[dict],
    match_slack: int = 0,
    near_slack: int = VERDICT_NEAR_SLACK_BYTES,
    exporters: bool = True,
    window_name: str | None = None,
) -> dict:
    """Apply ADMISSIBILITY_RULE to a window's samples (the first is the pre-window baseline).

    ``match_slack`` (bytes) widens the first attribution pass for the load-window abort (abort_candidates)
    only; a verdict that admits a measurement is always computed with the default 0. ``near_slack`` (bytes) is
    the absolute bound of the second pass, which runs only when it exceeds ``match_slack`` (default
    VERDICT_NEAR_SLACK_BYTES; 0 reproduces the verdict before the second pass). ``exporters`` False leaves the
    fourth pass (EXPORTER_RULE) out, as placement's drm-vram cross-check does. ``window_name`` (window_name_of
    its directory) is recorded as the verdict's window_name, which SAMPLER_GAP_RULE's gap limits read
    (gap_limits_apply; None: they hold).
    """
    samples = [_norm_sample(s) for s in samples]
    gpu_ids = list(meta["gpu_ids"])
    tolerance = float(meta.get("match_tolerance", 0.02))
    max_gap_limit = float(meta["max_gap_s"])
    violations: list[dict] = []
    if not samples:
        return {
            "rule": ADMISSIBILITY_RULE,
            "admissible": False,
            "violations": [{"kind": "no-samples"}],
        }
    base = samples[0]
    own_kfd: dict[int, str] = {}
    attribution = meta.get("attribution", "drm-vram")
    if attribution not in ATTRIBUTION_MODES:
        raise ValueError(f"attribution {attribution!r} not in {ATTRIBUTION_MODES}")
    cross_check = None
    incumbents: set[int] = set()
    if attribution == "placement":
        # the cross-check is drm-vram's first three passes, as before the exporter pass (EXPORTER_RULE), so a
        # placement verdict keeps its bytes: it records what those passes say of the window; the decision takes
        # from it only a measurement window's satellites (PLACEMENT_SATELLITE_RULE)
        drm = window_verdict({**meta, "attribution": "drm-vram"}, samples, match_slack, near_slack, exporters=False)
        own_kfd, placed, incumbents = _placement(
            meta, samples, {int(pid): how for pid, how in drm["own"]["kfd_pids"].items()}
        )
        violations.extend(placed)
        cross_check = {
            "attribution": "drm-vram",
            "admissible": drm["admissible"],
            "kfd_pids": drm["own"]["kfd_pids"],
            "violation_kinds": _violation_kinds(drm),
        }
        match_slack = near_slack = 0  # no DRM-VRAM pass below
    # Attribution over the whole window, the baseline included, before anything is called foreign: an own
    # process whose DRM VRAM and KFD VRAM disagree in one sample (read at slightly different moments while
    # it allocates or frees, such as the GPU queue's holder shrinking as the window opens) is attributed in a
    # sample where they agree. Only DRM-VRAM matches attribute; every unmatched KFD PID is foreign.
    for sample in samples if attribution == "drm-vram" else []:
        if any(pid not in own_kfd for pid in sample["kfd"]):
            _attribute(sample, own_kfd, set(), tolerance, match_slack)
    # Second pass: KFD PIDs no sample matched within the relative tolerance, paired within the absolute bound to
    # the own processes the first pass left free in that sample (own KFD PIDs present keep theirs).
    if near_slack > match_slack:
        for sample in samples:
            if any(pid not in own_kfd for pid in sample["kfd"]):
                _attribute(sample, own_kfd, set(), tolerance, near_slack, "drm-vram-near")
        # The pairing is one-to-one within a sample, not across the window: a KFD PID that took a free own process in
        # one sample could let another take it in the next. A sample with more own KFD PIDs than own processes
        # holding VRAM therefore holds a foreign one: no PID present there keeps a drm-vram-near attribution.
        # A sample reads KFD before /proc, so a rank exiting in between is in its KFD rows but not its own
        # processes, and the driver reaps an exited rank's KFD entry up to seconds later: the own processes
        # counted are those of this sample and of the samples up to KFD_REAP_LAG_S before it (own_counts()).
        counted = own_counts(samples, OWN_MIN_DRM_VRAM_BYTES, KFD_REAP_LAG_S)
        for sample, count in zip(samples, counted):
            present = [pid for pid in sample["kfd"] if pid in own_kfd]
            if len(present) > count:
                for pid in present:
                    if own_kfd[pid].startswith("drm-vram-near:"):
                        del own_kfd[pid]
        # Third pass: own processes that map memory our own GPU processes exported (the UMBP KV-offload server
        # once vLLM registers its KV cache with it for IPC) read far more DRM VRAM than their KFD VRAM, so no
        # pass above can pair them; their KFD PID holds at most 1 GiB (IMPORTER_MAX_KFD_VRAM_BYTES).
        for sample in samples:
            if any(pid not in own_kfd for pid in sample["kfd"]):
                _attribute_importers(sample, own_kfd, gpu_ids, tolerance, near_slack)
        for sample, count in zip(samples, counted):
            present = [pid for pid in sample["kfd"] if pid in own_kfd]
            if len(present) > count:
                for pid in present:
                    if own_kfd[pid].startswith("drm-vram-importer:"):
                        del own_kfd[pid]
        # Fourth pass (EXPORTER_RULE): own ranks that export memory to their peers and map theirs (vLLM DEP8)
        # have KFD VRAM between their DRM VRAM less drm_shared_vram and their DRM VRAM; one per GPU at most.
        for sample in samples if exporters else []:
            if any(pid not in own_kfd for pid in sample["kfd"]):
                _attribute_exporters(sample, own_kfd, gpu_ids, tolerance)
        for sample, count in zip(samples, counted):
            present = [pid for pid in sample["kfd"] if pid in own_kfd]
            if len(present) > count:
                for pid in present:
                    if own_kfd[pid].startswith("drm-vram-exporter:"):
                        del own_kfd[pid]
    foreign_base = {pid: row for pid, row in base["kfd"].items() if pid not in own_kfd}
    residents = {
        pid: {gpu: g["vram"] for gpu, g in row.items()}
        for pid, row in foreign_base.items()
        if max(g["vram"] for g in row.values()) <= RESIDENT_MAX_VRAM_BYTES
    }
    per_process_activity = any(
        g.get("cu_occupancy") is not None
        for s in samples
        for row in s["kfd"].values()
        for g in row.values()
    )
    previous = None
    max_gap = 0.0
    for index, sample in enumerate(samples):

        def bad(kind, pid=None, gpu=None, detail=None, index=index, sample=sample):
            violations.append(
                {
                    "sample": index,
                    "utc": sample["utc"],
                    "kind": kind,
                    "pid": pid,
                    "gpu": gpu,
                    "detail": detail,
                }
            )

        if previous is not None:
            gap = sample["t"] - previous["t"]
            max_gap = max(max_gap, gap)
            if gap > max_gap_limit:
                bad(
                    "sampler-gap",
                    detail=f"{gap:.3f} s since sample {index - 1} > {max_gap_limit} s",
                )
        for pid, row in sample["kfd"].items():
            if pid in own_kfd:
                continue
            if pid not in foreign_base:
                bad(
                    "foreign-appeared", pid, sorted(row), {gpu: g["vram"] for gpu, g in row.items()}
                )
            for gpu, g in row.items():
                if g["vram"] > 0 and pid not in residents:
                    bad("foreign-vram", pid, gpu, g["vram"])
                if pid in foreign_base and g["vram"] != foreign_base[pid].get(gpu, {}).get(
                    "vram", 0
                ):
                    kind = "resident-vram-changed" if pid in residents else "foreign-vram-changed"
                    bad(
                        kind,
                        pid,
                        gpu,
                        {
                            "baseline": foreign_base[pid].get(gpu, {}).get("vram", 0),
                            "now": g["vram"],
                        },
                    )
                if g.get("cu_occupancy"):
                    bad("foreign-activity-cu-occupancy", pid, gpu, g["cu_occupancy"])
                if previous is not None and g.get("sdma_us") is not None:
                    before = previous["kfd"].get(pid, {}).get(gpu, {}).get("sdma_us")
                    if before is not None and g["sdma_us"] != before:
                        bad("foreign-activity-sdma", pid, gpu, g["sdma_us"] - before)
        for pid, row in foreign_base.items():
            if pid not in sample["kfd"]:
                bad("foreign-disappeared", pid, sorted(row))
        previous = sample
    tolerated: dict[int, dict] = {}
    if meta.get("load") and attribution == "drm-vram":  # placement tolerates no other process
        seen: dict[int, dict] = {}
        for sample in samples:
            for pid, row in sample["kfd"].items():
                if pid in own_kfd or pid in foreign_base:
                    continue
                entry = seen.setdefault(
                    pid, {"first_utc": sample["utc"], "max_vram": 0, "t0": sample["t"]}
                )
                entry["max_vram"] = max(entry["max_vram"], max(g["vram"] for g in row.values()))
                entry["last_utc"], entry["seconds"] = (
                    sample["utc"],
                    round(sample["t"] - entry["t0"], 3),
                )
        tolerated = {
            pid: {k: v for k, v in entry.items() if k != "t0"}
            for pid, entry in seen.items()
            if entry["max_vram"] <= RESIDENT_MAX_VRAM_BYTES and pid not in samples[-1]["kfd"]
        }
        violations = [v for v in violations if v.get("pid") not in tolerated]
    idle = meta.get("idle_checks", {})
    if per_process_activity:
        activity_source = (
            "per-process: KFD stats_<gpu>/cu_occupancy (instantaneous, every sample) and sdma_<gpu> "
            "(cumulative SDMA time); covers every KFD process incl. other tenants; device "
            "gpu_busy_percent recorded as context"
        )
    else:
        activity_source = (
            "device-level only: gpu_busy_percent in idle checks before and after the window"
        )
        for when in ("before", "after"):
            check = idle.get(when)
            if check is None:
                violations.append({"kind": "idle-check-missing", "detail": when})
            elif check["max_busy"] != 0:
                violations.append(
                    {"kind": "device-busy-while-idle", "detail": {when: check["max_busy"]}}
                )
    own_union: dict[int, dict] = {}
    for s in samples:
        for pid, info in s["own"].items():
            own_union.setdefault(
                pid, {"comm": info["comm"], "pgid": info["pgid"], "kfd_open": info["kfd_open"]}
            )
    costs = [s.get("cost_ms", 0.0) for s in samples]
    verdict = {
        "rule": ADMISSIBILITY_RULE,
        "attribution": attribution,
        **(
            {"placement_rule": PLACEMENT_RULE, "cross_check": cross_check}
            if attribution == "placement"
            else {}
        ),
        # only in a verdict the incumbent amendment attributed in, so every other verdict keeps its bytes
        **(
            {
                "placement_incumbent_rule": PLACEMENT_INCUMBENT_RULE,
                "placement_incumbents": [str(pid) for pid in sorted(incumbents)],
                **({} if meta.get("load") else {"placement_incumbent_measurement_rule":
                                                PLACEMENT_INCUMBENT_MEASUREMENT_RULE}),
            }
            if incumbents
            else {}
        ),
        # only in a verdict the satellite amendment attributed in, so every other verdict keeps its bytes
        **(
            {"placement_satellite_rule": PLACEMENT_SATELLITE_RULE}
            if any(how.startswith("placement-satellite:") for how in own_kfd.values())
            else {}
        ),
        # only in a verdict the exporter pass attributed in, so every other verdict keeps its bytes
        **(
            {"exporter_rule": EXPORTER_RULE}
            if any(how.startswith("drm-vram-exporter:") for how in own_kfd.values())
            else {}
        ),
        "admissible": not violations,
        "window": {
            "start_utc": samples[0]["utc"],
            "end_utc": samples[-1]["utc"],
            "samples": len(samples),
            "interval_s": meta.get("interval_s"),
            "max_gap_s": round(max_gap, 3),
            "max_gap_limit_s": max_gap_limit,
            "sample_cost_ms": {
                "mean": round(sum(costs) / len(costs), 3),
                "max": round(max(costs), 3),
            },
        },
        "gpus": gpu_ids,
        "own": {
            "pgids": meta.get("own_pgids", []),
            "processes": {str(pid): v for pid, v in sorted(own_union.items())},
            "kfd_pids": {str(pid): how for pid, how in sorted(own_kfd.items())},
        },
        "residents": {
            str(pid): {str(gpu): v for gpu, v in row.items()}
            for pid, row in sorted(residents.items())
        },
        "foreign_at_start": sorted(foreign_base),
        "load_window": bool(meta.get("load")),
        "tolerated": {str(pid): entry for pid, entry in sorted(tolerated.items())},
        "activity_source": activity_source,
        "idle_checks": {when: idle[when]["max_busy"] for when in idle},
        "device_busy_max_in_window": {
            str(gpu): max((s["busy"].get(gpu) or 0) for s in samples) for gpu in gpu_ids
        },
        "violations": violations,
    }
    if window_name is not None:
        verdict["window_name"] = window_name
    return judge_gaps(verdict, samples)


def _bottleneck_pairs(vram: dict[int, int], drm: dict[int, int]) -> dict[int, int]:
    """KFD PID -> own process: a maximum one-to-one pairing whose largest |KFD - DRM| VRAM is smallest."""
    if not vram or not drm:
        return {}

    def pairing(limit: int) -> dict[int, int]:
        paired: dict[int, int] = {}  # own process -> KFD PID

        def augment(pid: int, seen: set[int]) -> bool:
            for own in sorted(drm, key=lambda own: (abs(drm[own] - vram[pid]), own)):
                if own in seen or abs(drm[own] - vram[pid]) > limit:
                    continue
                seen.add(own)
                if own not in paired or augment(paired[own], seen):
                    paired[own] = pid
                    return True
            return False

        for pid in sorted(vram, key=lambda pid: (-vram[pid], pid)):
            augment(pid, set())
        return {pid: own for own, pid in paired.items()}

    limits = sorted({abs(d - v) for v in vram.values() for d in drm.values()})
    size = min(len(vram), len(drm))
    low, high = 0, len(limits) - 1
    while low < high:
        middle = (low + high) // 2
        if len(pairing(limits[middle])) >= size:
            high = middle
        else:
            low = middle + 1
    return pairing(limits[low])


def vram_offsets(
    meta: dict, samples: list[dict], near_slack: int = VERDICT_NEAR_SLACK_BYTES
) -> dict:
    """The data for choosing VERDICT_NEAR_SLACK_BYTES, per window.

    Own KFD PIDs are those window_verdict attributes at ``near_slack``. In every sample they are paired one-to-one
    with the own processes holding VRAM (/dev/kfd open, >= 1 MiB DRM VRAM; those of the sample before too, at their
    last value, as a rank exiting between the KFD and /proc reads is in the KFD rows only) by the pairing whose
    largest |KFD - DRM| is smallest. own: per own KFD PID, its offset KFD VRAM - DRM VRAM of its paired process
    (bytes; min, median, max, smallest and largest absolute), ``needed`` = the absolute bound from which some
    sample pairs it (0 when some sample pairs it within the relative tolerance), and the samples where it was
    unpaired. foreign: per other KFD PID, the distance from its VRAM to the DRM VRAM of the
    nearest own process left unpaired in a sample (smallest over the window; None when no sample had one free)."""
    samples = [_norm_sample(s) for s in samples]
    tolerance = float(meta.get("match_tolerance", 0.02))
    verdict = window_verdict(meta, samples, near_slack=near_slack)
    own_kfd = {int(pid) for pid in verdict["own"]["kfd_pids"]}
    own: dict[int, dict] = {}
    foreign: dict[int, dict] = {}
    previous: dict[int, int] = {}
    for sample in samples:
        holders = {
            pid: int(info["drm_vram"])
            for pid, info in sample["own"].items()
            if info["kfd_open"] and info["drm_vram"] >= OWN_MIN_DRM_VRAM_BYTES
        }
        drm = {**previous, **holders}
        previous = holders
        vram = {pid: max(g["vram"] for g in row.values()) for pid, row in sample["kfd"].items()}
        pairs = _bottleneck_pairs({p: v for p, v in vram.items() if p in own_kfd and v}, drm)
        free = {o: d for o, d in drm.items() if o not in set(pairs.values())}
        for pid, v in vram.items():
            if pid in own_kfd:
                entry = own.setdefault(
                    pid, {"samples": 0, "unpaired_samples": 0, "offsets": [], "needed": None}
                )
                entry["samples"] += 1
                if pid in pairs:
                    d = drm[pairs[pid]]
                    entry["offsets"].append(v - d)
                    needed = 0 if abs(d - v) <= tolerance * max(v, d) else abs(d - v)
                    entry["needed"] = (
                        needed if entry["needed"] is None else min(entry["needed"], needed)
                    )
                else:
                    entry["unpaired_samples"] += 1
                continue
            entry = foreign.setdefault(
                pid,
                {"samples": 0, "max_vram": 0, "nearest_free_own": None, "samples_with_free_own": 0},
            )
            entry["samples"] += 1
            entry["max_vram"] = max(entry["max_vram"], v)
            if free:
                entry["samples_with_free_own"] += 1
                near = min(abs(d - v) for d in free.values())
                if entry["nearest_free_own"] is None or near < entry["nearest_free_own"]:
                    entry["nearest_free_own"] = near
    for pid, entry in own.items():
        offsets = entry.pop("offsets")
        entry.update(
            {
                "label": verdict["own"]["kfd_pids"][str(pid)],
                "offset_min": min(offsets, default=None),
                "offset_max": max(offsets, default=None),
                "abs_min": min((abs(o) for o in offsets), default=None),
                "abs_max": max((abs(o) for o in offsets), default=None),
                "offset_median": sorted(offsets)[len(offsets) // 2] if offsets else None,
            }
        )
    return {
        "near_slack": near_slack,
        "admissible": verdict["admissible"],
        "violations": len(verdict["violations"]),
        "own": {str(pid): own[pid] for pid in sorted(own)},
        "foreign": {str(pid): foreign[pid] for pid in sorted(foreign)},
    }


def offsets_summary(windows: dict[str, dict]) -> dict:
    """Across windows (name -> vram_offsets): the own KFD PIDs' largest absolute offset (quantiles, the largest),
    the own PIDs that the relative tolerance pairs in no sample with the absolute bound each needs (quantiles, the
    largest = the smallest bound attributing every own PID, and the range of their median offsets), and the
    foreign PIDs' smallest distance to a free own process (None when none was ever free)."""
    own = [(name, pid, e) for name, w in windows.items() for pid, e in w["own"].items()]
    foreign = [(name, pid, e) for name, w in windows.items() for pid, e in w["foreign"].items()]
    abs_max = sorted(e["abs_max"] for _, _, e in own if e["abs_max"] is not None)
    needed = sorted((e["needed"], f"{n}:{p}") for n, p, e in own if e["needed"])
    medians = sorted(e["offset_median"] for _, _, e in own if e["needed"])
    near = [
        (e["nearest_free_own"], name, pid)
        for name, pid, e in foreign
        if e["nearest_free_own"] is not None
    ]
    return {
        "windows": len(windows),
        "own_pids": len(own),
        "own_pids_never_paired": sorted(f"{n}:{p}" for n, p, e in own if e["abs_max"] is None),
        "own_abs_max_quantiles": {
            q: abs_max[min(len(abs_max) - 1, int(q * len(abs_max)))] for q in (0.5, 0.9, 0.99)
        }
        if abs_max
        else {},
        "own_abs_max": max(abs_max, default=None),
        "own_abs_max_at": max(
            ((e["abs_max"], f"{n}:{p}") for n, p, e in own if e["abs_max"] is not None),
            default=(None, None),
        )[1],
        "own_needing_absolute_bound": len(needed),
        "own_needed_bound": needed[-1][0] if needed else 0,
        "own_needed_bound_at": needed[-1][1] if needed else None,
        "own_needed_quantiles": {
            q: needed[min(len(needed) - 1, int(q * len(needed)))][0] for q in (0.0, 0.5, 0.9)
        }
        if needed
        else {},
        "own_needing_bound_median_offset_range": [medians[0], medians[-1]] if medians else None,
        "own_needing_bound_abs_max": max(
            (e["abs_max"] for _, _, e in own if e["needed"]), default=None
        ),
        "foreign_pids": len(foreign),
        "foreign_with_free_own": len(near),
        "foreign_nearest_free_own": min(near, default=(None,))[0],
        "foreign_nearest_free_own_at": f"{min(near)[1]}:{min(near)[2]}" if near else None,
    }


# ---- KV capacity of a server, from its start log (one line per rank) ----
#
# The KV pool a server sizes at load is what a co-tenant arriving during the load shrinks; the run records
# it next to the load window's verdict. TokenSpeed (e8fd096e) logs, per rank process:
#   registry.py:1484      "Cache profile: parent_bytes=B, P=256, parents=N, token_capacity=T, layers=..."
#   scheduler_utils.py    "| KV cache  ... |   122.13 |" (device memory summary, GB)
#   weight_loader.py:82   "Load weight begin. avail mem=283.98 GB" / "Load weight end. type=..., avail mem=156.14 GB"

CAPACITY_TOTAL_RULE = (
    "token_capacity_total: attention DP 1 = one pool shared by all ranks, total = the smallest rank's "
    "token_capacity; attention DP d > 1 = one pool per DP rank, total = sum of the per-rank values when the "
    "log has exactly d Cache profile lines, else d x the smallest value (log lines do not name the DP rank). "
    "token_capacity_min_rank (the smallest per-rank value) is what --min-token-capacity is compared with."
)


VLLM_CAPACITY_RULE = (
    "vLLM (toolkit port addition): a log without TokenSpeed's Cache profile lines takes each engine core's "
    "'GPU KV cache size: N tokens' line as a rank's token capacity, and as a rank's KV pool each worker's last "
    "'Extended KV cache to N blocks (X GiB).' line (vllm_extended_kv, one entry a worker: the extensible KV cache's "
    "committed size after warm-up and graph capture, vLLM extensible_kv_cache.py extend_kv_cache; DeepSeek V4.1 "
    "Flash DEP8 logs it on all 8 workers), or, in a log without such a line, each worker's 'Available KV cache "
    "memory: X GiB' line (vllm_available_kv_gib, logged before warm-up; that DEP8 log has it on DP rank 0 only); "
    "the keys are absent when the log has no such line, and vllm_extended_kv is [] in a vLLM log without extension "
    "lines"
)


ATOM_CAPACITY_RULE = (
    "ATOM (toolkit port addition): a log without TokenSpeed's Cache profile lines and without vLLM's lines takes each "
    "'Memory budget: ... block_bytes=B, num_kvcache_blocks=N' line (ATOM model_runner.py, one a DP rank's "
    "ModelRunner once it sizes its KV cache, after the KV connector's buffers are reserved) as a rank's KV pool, N x B "
    "bytes in GiB, and N x S tokens as its token capacity, S the block_size of the 'Concurrent capacity vs context "
    "length (... block_size=S, ... pool_blocks=N)' line of the same N (atom_kv_pools; ATOM 55f811b4 of "
    "rocm/atom-dev:nightly_202612050750); the keys are absent when the log has no such line"
)


def server_capacity(logs: Iterable[Path], attention_dp: int = 1) -> dict:
    """KV token capacity per rank and in total, KV cache GB and load-time free memory, from server logs; for vLLM
    (no Cache profile line) its KV cache size and available KV memory lines (VLLM_CAPACITY_RULE); for ATOM its
    Memory budget lines (ATOM_CAPACITY_RULE)."""
    import re

    profile = re.compile(
        r"Cache profile: parent_bytes=(\d+), P=(\d+), parents=(\d+), token_capacity=(\d+)"
    )
    kv_row = re.compile(r"\|\s*KV cache\s*\|\s*([0-9.]+)\s*\|")
    begin = re.compile(r"Load weight begin\. avail mem=([0-9.]+) GB")
    end = re.compile(r"Load weight end\..*avail mem=([0-9.]+) GB")
    vllm_tokens = re.compile(r"(?:\((\S+) pid=\d+\).*)?GPU KV cache size: ([0-9,]+) tokens")
    vllm_memory = re.compile(r"(?:\((\S+) pid=\d+\).*)?Available KV cache memory: ([0-9.]+) GiB")
    vllm_extended = re.compile(r"(?:\((\S+) pid=\d+\).*)?Extended KV cache to (\d+) blocks \(([0-9.]+) GiB\)")
    atom_budget = re.compile(r"Memory budget: .*\bblock_bytes=(\d+), num_kvcache_blocks=(\d+)")
    atom_blocks = re.compile(r"Concurrent capacity vs context length \(.*\bblock_size=(\d+),.*\bpool_blocks=(\d+)\)")
    tokens: list[dict] = []
    memory: list[dict] = []
    extended: dict = {}  # VLLM_CAPACITY_RULE: each worker's last 'Extended KV cache' line, by first appearance
    atom_pools: list[dict] = []
    atom_block_size: dict[int, int] = {}
    out: dict = {
        "logs": [],
        "cache_profiles": [],
        "kv_cache_gb_per_rank": [],
        "load_weight_begin_avail_gb": [],
        "load_weight_end_avail_gb": [],
        "attention_dp": attention_dp,
    }
    for log in logs:
        log = Path(log)
        if not log.is_file():
            continue
        out["logs"].append(str(log.resolve()))
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if m := profile.search(line):
                out["cache_profiles"].append(
                    {
                        "parent_bytes": int(m[1]),
                        "P": int(m[2]),
                        "parents": int(m[3]),
                        "token_capacity": int(m[4]),
                        "log": log.name,
                    }
                )
            elif m := kv_row.search(line):
                out["kv_cache_gb_per_rank"].append(float(m[1]))
            elif m := begin.search(line):
                out["load_weight_begin_avail_gb"].append(float(m[1]))
            elif m := end.search(line):
                out["load_weight_end_avail_gb"].append(float(m[1]))
            elif m := vllm_tokens.search(line):
                tokens.append({"tokens": int(m[2].replace(",", "")), "rank": m[1], "log": log.name})
            elif m := vllm_memory.search(line):
                memory.append({"gib": float(m[2]), "rank": m[1], "log": log.name})
            elif m := vllm_extended.search(line):
                key = (m[1], log.name) if m[1] is None else m[1]
                lines = extended.get(key, {}).get("lines", 0) + 1
                extended[key] = {"gib": float(m[3]), "blocks": int(m[2]), "rank": m[1], "log": log.name,
                                 "lines": lines}
            elif m := atom_budget.search(line):
                atom_pools.append({"blocks": int(m[2]), "block_bytes": int(m[1]), "log": log.name})
            elif m := atom_blocks.search(line):
                atom_block_size.setdefault(int(m[2]), int(m[1]))
    per_rank = [p["token_capacity"] for p in out["cache_profiles"]]
    out["token_capacity_per_rank"] = per_rank
    out["kv_pool_gib_per_rank"] = [
        round(p["parents"] * p["parent_bytes"] / 2**30, 3) for p in out["cache_profiles"]
    ]
    if not out["cache_profiles"] and (tokens or memory or extended):  # vLLM (VLLM_CAPACITY_RULE)
        per_rank = [entry["tokens"] for entry in tokens]
        out["token_capacity_per_rank"] = per_rank
        pools = list(extended.values()) or memory
        out["kv_pool_gib_per_rank"] = [entry["gib"] for entry in pools]
        out["vllm_kv_cache_tokens"], out["vllm_available_kv_gib"] = tokens, memory
        out["vllm_extended_kv"] = list(extended.values())
        out["vllm_capacity_rule"] = VLLM_CAPACITY_RULE
    elif not out["cache_profiles"] and atom_pools:  # ATOM (ATOM_CAPACITY_RULE)
        for pool in atom_pools:
            pool["gib"] = round(pool["blocks"] * pool["block_bytes"] / 2**30, 3)
            size = atom_block_size.get(pool["blocks"])
            pool["block_size"], pool["tokens"] = size, (pool["blocks"] * size if size else None)
        out["atom_kv_pools"] = atom_pools
        out["kv_pool_gib_per_rank"] = [pool["gib"] for pool in atom_pools]
        per_rank = [pool["tokens"] for pool in atom_pools if pool["tokens"] is not None]
        out["token_capacity_per_rank"] = per_rank
        out["atom_capacity_rule"] = ATOM_CAPACITY_RULE
    out["kv_pool_gib_min_rank"] = kv_pool_gib(out)
    out["ranks"] = len(per_rank)
    out["total_rule"] = CAPACITY_TOTAL_RULE
    if not per_rank:
        out.update(token_capacity_total=None, token_capacity_min_rank=None)
        return out
    smallest = min(per_rank)
    if attention_dp <= 1:
        total = smallest
    elif len(per_rank) == attention_dp:
        total = sum(per_rank)
    else:
        total = attention_dp * smallest
    out.update(token_capacity_total=total, token_capacity_min_rank=smallest)
    return out


def capacity_check(capacity: dict, min_token_capacity: int | None) -> dict:
    """Guard verdict: ok, capacity-below-minimum, or capacity-unknown (no Cache profile line parsed)."""
    if min_token_capacity is None:
        return {"status": "not-checked"}
    value = capacity.get("token_capacity_min_rank")
    if value is None:
        return {"status": "capacity-unknown", "min_token_capacity": min_token_capacity}
    status = "ok" if value >= min_token_capacity else "capacity-below-minimum"
    return {
        "status": status,
        "min_token_capacity": min_token_capacity,
        "token_capacity_min_rank": value,
    }


def _capacity_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="gpu_admission.py capacity",
        description=server_capacity.__doc__ + ". " + CAPACITY_TOTAL_RULE,
    )
    parser.add_argument(
        "--log",
        type=Path,
        action="append",
        required=True,
        help="server log (repeatable: stdout, stderr)",
    )
    parser.add_argument("--attention-dp", type=int, default=1)
    parser.add_argument(
        "--min-token-capacity",
        type=int,
        help="exit 4 (capacity-below-minimum or capacity-unknown) below this",
    )
    parser.add_argument("--out", type=Path, help="write the capacity JSON here")
    args = parser.parse_args(argv)
    capacity = server_capacity(args.log, args.attention_dp)
    capacity["check"] = capacity_check(capacity, args.min_token_capacity)
    text = json.dumps(capacity, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 4 if capacity["check"]["status"] in ("capacity-below-minimum", "capacity-unknown") else 0


QUIET_EXIT = {"quiet": 0, "foreign": 3, "deadline": 4}


def _quiet_main(argv: list[str]) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="gpu_admission.py quiet",
        description="Wait until a GPU set has shown no other user's process for --seconds; prints "
        "the verdict JSON; exit 0 quiet, 3 foreign (--stop-on-foreign), 4 deadline. " + QUIET_RULE,
    )
    parser.add_argument("--gpus", required=True, help="physical GPU ordinals, comma separated")
    parser.add_argument("--seconds", type=float, required=True, help="quiet time needed")
    parser.add_argument(
        "--give-up-utc",
        required=True,
        help="ISO 8601 with a time zone: no observation after this time (verdict deadline)",
    )
    parser.add_argument(
        "--own-pgid",
        type=int,
        action="append",
        default=[],
        help="process group whose processes are not foreign (repeatable)",
    )
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument(
        "--stop-on-foreign",
        action="store_true",
        help="give up at the first foreign sighting (verdict foreign) instead of waiting it out",
    )
    parser.add_argument("--ignore-owner-max-vram-bytes", type=int)
    parser.add_argument("--gpu-count", type=int, default=8)
    parser.add_argument("--topology-root", default="/sys/class/kfd/kfd/topology/nodes")
    parser.add_argument("--process-root", default="/sys/class/kfd/kfd/proc")
    parser.add_argument("--proc-root", default="/proc")
    parser.add_argument("--out", type=Path, help="also write the verdict JSON here")
    args = parser.parse_args(argv)
    give_up = datetime.datetime.fromisoformat(args.give_up_utc.replace("Z", "+00:00"))
    if give_up.tzinfo is None:
        parser.error("--give-up-utc needs a time zone, e.g. a trailing Z")

    def log(message: str) -> None:
        print(f"{_utc(time.time())} gpu_admission: {message}", file=sys.stderr, flush=True)

    verdict = wait_quiet(
        Path(args.topology_root),
        Path(args.process_root),
        Path(args.proc_root),
        args.gpu_count,
        [int(gpu) for gpu in args.gpus.split(",")],
        args.seconds,
        give_up.timestamp(),
        own_pgids=args.own_pgid,
        poll_seconds=args.poll_seconds,
        stop_on_foreign=args.stop_on_foreign,
        ignore_owner_max_vram_bytes=args.ignore_owner_max_vram_bytes,
        log=log,
    )
    text = json.dumps(verdict, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return QUIET_EXIT[verdict["status"]]


def _roots(args) -> dict[str, Path]:
    return {
        "topology": Path(args.topology_root),
        "process": Path(args.process_root),
        "proc": Path(args.proc_root),
        "drm": Path(args.drm_root),
    }


def abort_candidates(
    meta: dict, samples: list[dict], match_slack: int = ABORT_MATCH_SLACK_BYTES
) -> dict[int, dict]:
    """Foreign PIDs holding more than 1 GiB on a measured GPU in the last of ``samples`` under ABORT_RULE's
    attribution (the samples so far, own match widened by ``match_slack``): PID -> its foreign-vram violation."""
    verdict = window_verdict(meta, samples, match_slack, near_slack=match_slack)
    last = len(samples) - 1
    return {
        v["pid"]: v
        for v in verdict["violations"]
        if v.get("sample") == last
        and v["kind"] == "foreign-vram"
        and v["detail"] > RESIDENT_MAX_VRAM_BYTES
    }


def _abort_due(
    foreign_since: dict[int, float], large: dict[int, dict], now: float, after: float
) -> dict | None:
    """Update ``foreign_since`` (PID -> first time in the current run of samples it was a large foreign PID)
    with this sample's ``large``; the abort record once one PID has been foreign for ``after`` seconds."""
    since = {pid: foreign_since.get(pid, now) for pid in large}
    foreign_since.clear()
    foreign_since.update(since)
    for pid, start in foreign_since.items():
        if now - start >= after:
            return {
                "utc": _utc(now),
                "pid": pid,
                "gpu": large[pid]["gpu"],
                "vram": large[pid]["detail"],
                "foreign_for_s": round(now - start, 3),
            }
    return None


# The host's initial PID namespace as /proc/self/ns/pid names it (the kernel's PROC_PID_INIT_INO, 0xEFFFFFFC): KFD
# names its processes (/sys/class/kfd/kfd/proc/<pid>) by their PID in that namespace, so only a /proc of that namespace
# can resolve a KFD PID.
INITIAL_PID_NAMESPACE = "pid:[4026531836]"
ABORT_RECORD_RULE = (
    "abort.json's process describes the aborted KFD PID from /proc (command line, cgroups, real user ID) only when "
    "that /proc is the host's initial PID namespace (its self/ns/pid is pid:[4026531836]), the namespace whose PIDs "
    "KFD reports; from any other PID namespace (a container's), or when the namespace cannot be read, the same number "
    "names another process or none, and process is {\"resolvable\": false} with the namespace read. gpu_kfd_pids "
    "lists the other KFD PIDs on the abort GPU at the abort sample, each with the window sample (index in "
    "samples.jsonl, and its UTC) in which it first appeared on that GPU, its VRAM there at the abort and its "
    "attribution under the abort's rule over the samples so far (an own label, such as placement:gpu<N> or "
    "drm-vram-match:<own PID>: in our process tree; else foreign); first_sample and first_utc give the same for the "
    "aborted PID (toolkit amendment, 2026-12-21: from a container every abort of r1-lease-b and r1-lease-c recorded "
    "a null command line, cgroup and user, and a host PID equal to one of the container's would have been "
    "described as that unrelated process)"
)


def kfd_pid_namespace(proc_root: Path) -> tuple[bool, str | None]:
    """(whether ``proc_root`` can resolve KFD PIDs, its PID namespace link): only a /proc of the host's initial PID
    namespace can (INITIAL_PID_NAMESPACE); an unreadable namespace cannot."""
    try:
        link = os.readlink(proc_root / "self" / "ns" / "pid")
    except OSError:
        return False, None
    return link == INITIAL_PID_NAMESPACE, link


def process_description(proc_root: Path, pid: int) -> dict:
    """Who a foreign PID is, read from /proc while it runs: its command line, cgroups and real user ID (None
    where unreadable), so an abort for a short-lived PID, gone before anyone could look, still names its owner.
    Only from the host's initial PID namespace (ABORT_RECORD_RULE): from another one ``pid``, a KFD host PID, is
    not this /proc's, and the description is {"resolvable": False, "pid_namespace": ..., "reason": ...}."""
    resolvable, namespace = kfd_pid_namespace(proc_root)
    if not resolvable:
        return {
            "resolvable": False,
            "pid_namespace": namespace,
            "reason": "KFD names processes by host PID; this /proc is not the host's initial PID namespace "
            f"({INITIAL_PID_NAMESPACE}), so PID {pid} here is not that process",
        }
    base = proc_root / str(pid)

    def text(name: str) -> str | None:
        try:
            return (base / name).read_bytes().decode(errors="replace")
        except OSError:
            return None

    cmdline, cgroup, status = text("cmdline"), text("cgroup"), text("status")
    uid = next((line.split()[1] for line in (status or "").splitlines() if line.startswith("Uid:")), None)
    return {
        "cmdline": cmdline.replace("\0", " ").strip() if cmdline is not None else None,
        "cgroup": cgroup.strip() if cgroup is not None else None,
        "uid": int(uid) if uid is not None and uid.isdigit() else None,
    }


def abort_gpu_pids(meta: dict, samples: list[dict], due: dict, match_slack: int = ABORT_MATCH_SLACK_BYTES) -> dict:
    """ABORT_RECORD_RULE's additions to an abort record ``due`` (pid, gpu) at the last of ``samples`` (the window's
    samples so far, from its first): the aborted PID's first sample on the abort GPU and the GPU's other KFD PIDs
    at the abort, each with its first sample there, its VRAM and its attribution (the abort's, over ``samples``)."""
    samples = [_norm_sample(sample) for sample in samples]
    verdict = window_verdict(meta, samples, match_slack, near_slack=match_slack)
    own = verdict.get("own", {}).get("kfd_pids", {})
    gpu = int(due["gpu"])

    def first(pid: int) -> dict:
        index = next(i for i, sample in enumerate(samples) if gpu in sample["kfd"].get(pid, {}))
        return {"first_sample": index, "first_utc": samples[index]["utc"]}

    last = samples[-1]["kfd"]
    others = [
        {
            "pid": pid,
            **first(pid),
            "vram": last[pid][gpu]["vram"],
            "attribution": own.get(str(pid), "foreign"),
        }
        for pid in sorted(last)
        if pid != int(due["pid"]) and gpu in last[pid]
    ]
    return {**first(int(due["pid"])), "gpu_kfd_pids": others, "record_rule": ABORT_RECORD_RULE}


def replay_abort(
    meta: dict,
    samples: list[dict],
    abort_after: float | None = None,
    match_slack: int = ABORT_MATCH_SLACK_BYTES,
) -> dict | None:
    """ABORT_RULE applied to a recorded window sample by sample, as the live sampler applies it: the abort
    record (with the sample index) of the first abort, or None. ``abort_after`` defaults to the window's
    recorded abort.after_s; ``match_slack=0`` replays the abort as it was before the slack."""
    after = float(abort_after if abort_after is not None else meta["abort"]["after_s"])
    foreign_since: dict[int, float] = {}
    for index in range(len(samples)):
        now = samples[index]["t"]
        due = _abort_due(
            foreign_since, abort_candidates(meta, samples[: index + 1], match_slack), now, after
        )
        if due is not None:
            return {**due, "sample": index}
    return None


class AdmissionWindow:
    """Sample the GPU set in a background thread between start() and stop(); stop() returns the verdict.

    with AdmissionWindow(Path(out), [0, 1, 2, 3], [server_pgid]) as window:
        run_measurement()
    window.verdict  # also written to out/verdict.json
    """

    def __init__(
        self,
        out: Path,
        gpu_ids: list[int],
        own_pgids: list[int],
        interval: float = 0.5,
        max_gap: float | None = None,
        gpu_count: int = 8,
        roots: dict[str, Path] | None = None,
        idle_reads: int = 5,
        abort_pgid: int | None = None,
        abort_after: float | None = None,
        load: bool = False,
        attribution: str = "drm-vram",
    ) -> None:
        if attribution not in ATTRIBUTION_MODES:
            raise ValueError(f"attribution {attribution!r} not in {ATTRIBUTION_MODES}")
        self.out, self.gpu_ids, self.own_pgids, self.interval = (
            Path(out),
            gpu_ids,
            own_pgids,
            interval,
        )
        self.gpu_count, self.idle_reads = gpu_count, idle_reads
        self.roots = roots or {
            "topology": Path("/sys/class/kfd/kfd/topology/nodes"),
            "process": Path("/sys/class/kfd/kfd/proc"),
            "proc": Path("/proc"),
            "drm": Path("/sys/class/drm"),
        }
        self.meta = {
            "gpu_ids": gpu_ids,
            "own_pgids": own_pgids,
            "interval_s": interval,
            "max_gap_s": max_gap if max_gap is not None else max(2 * interval, interval + 0.5),
            "gpu_count": gpu_count,
            "roots": {k: str(v) for k, v in self.roots.items()},
            "rule": ADMISSIBILITY_RULE,
            "attribution": attribution,
            "idle_checks": {},
        }
        if attribution == "placement":
            self.meta["placement_rule"] = PLACEMENT_RULE
        self.load = load
        self.meta["load"] = load
        if (abort_pgid is None) != (abort_after is None):
            raise ValueError("abort_pgid and abort_after go together")
        self.abort_pgid, self.abort_after = abort_pgid, abort_after
        if abort_pgid is not None:
            self.meta["abort"] = {"pgid": abort_pgid, "after_s": abort_after, "rule": ABORT_RULE}
        self._kept: list[dict] = []
        self._foreign_since: dict[int, float] = {}
        self._foreign_process: dict[int, dict] = {}
        self.aborted: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.verdict: dict | None = None

    def start(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        # A window started in a directory an earlier window used has not aborted (yet): its abort.json is not ours.
        (self.out / "abort.json").unlink(missing_ok=True)
        # A window opened on a server that already holds GPU memory measures it: the queue's holder
        # must stop keeping the GPUs busy first. A load window opens before the server allocates.
        holder = set(own_pgids_from_environment())
        server = [pgid for pgid in self.own_pgids if pgid not in holder]
        loaded = any(
            info["drm_vram"] >= RESIDENT_MAX_VRAM_BYTES
            for info in own_processes(server, self.roots["proc"]).values()
        )
        if loaded and not self.load:
            self.meta["holder_state_at_start"] = mark_server_ready()
        self.meta["idle_checks"]["before"] = idle_check(
            self.roots, self.gpu_count, self.gpu_ids, self.idle_reads
        )
        self.meta["sampler_pid"] = os.getpid()
        (self.out / "window.json").write_text(
            json.dumps(self.meta, indent=1) + "\n", encoding="utf-8"
        )
        self._samples = (self.out / "samples.jsonl").open("w", encoding="utf-8")
        self._write_sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _write_sample(self) -> None:
        sample = window_sample(self.roots, self.gpu_count, self.gpu_ids, self.own_pgids)
        self._samples.write(json.dumps(sample, sort_keys=True) + "\n")
        self._samples.flush()
        if self.abort_pgid is not None and self.aborted is None:
            self._kept.append(sample)
            self._check_abort(sample["t"])

    def _check_abort(self, now: float) -> None:
        """Apply ABORT_RULE to the samples so far; on a match stop the server group and record why."""
        large = abort_candidates(self.meta, self._kept)
        for pid in large:  # read at its first sighting: a short-lived PID may be gone by the abort
            if pid not in self._foreign_process:
                self._foreign_process[pid] = process_description(self.roots["proc"], pid)
        due = _abort_due(self._foreign_since, large, now, self.abort_after)
        if due is None:
            return
        self.aborted = {**due, "signalled_pgid": self.abort_pgid, "process": self._foreign_process.get(due["pid"]),
                        **abort_gpu_pids(self.meta, self._kept, due)}
        (self.out / "abort.json").write_text(
            json.dumps(self.aborted, indent=1) + "\n", encoding="utf-8"
        )
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.abort_pgid, signal.SIGTERM)

    def _loop(self) -> None:
        next_at = time.time() + self.interval
        while not self._stop.wait(max(0.0, next_at - time.time())):
            self._write_sample()
            next_at += self.interval
            if next_at < time.time():  # fell behind: keep the period, record the gap
                next_at = time.time() + self.interval

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._write_sample()
        self._samples.close()
        self.meta["idle_checks"]["after"] = idle_check(
            self.roots, self.gpu_count, self.gpu_ids, self.idle_reads
        )
        (self.out / "window.json").write_text(
            json.dumps(self.meta, indent=1) + "\n", encoding="utf-8"
        )
        self.verdict = write_verdict(self.out)
        return self.verdict

    def __enter__(self) -> AdmissionWindow:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


_EVENT_TIME = re.compile(
    r"(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:[.,](\d+))?(Z|[+-]\d{2}:?\d{2})?"
)


def parse_event_time(line: str, utc_offset: str | None = None) -> float | None:
    """Epoch seconds of the first timestamp in a log line (``2026-11-22T12:15:33-0500`` as gpu-hold writes,
    ``2026-11-22 12:15:30,179`` as TokenSpeed writes); a timestamp without a zone is in ``utc_offset``
    (``-0500``), else None."""
    match = _EVENT_TIME.search(line)
    if match is None:
        return None
    date, clock, fraction, zone = match.groups()
    zone = zone or utc_offset
    if zone is None:
        return None
    zone = "+0000" if zone == "Z" else zone.replace(":", "")
    stamp = datetime.datetime.strptime(f"{date} {clock} {zone}", "%Y-%m-%d %H:%M:%S %z").timestamp()
    return stamp + (float(f"0.{fraction}") if fraction else 0.0)


def read_events(
    paths: Iterable[Path], match: str | None = None, utc_offset: str | None = None
) -> list[tuple[float, str]]:
    """(time, line) of every timestamped line of the logs (only lines matching the regex ``match``)."""
    pattern = re.compile(match) if match else None
    events = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            if pattern is not None and not pattern.search(line):
                continue
            t = parse_event_time(line, utc_offset)
            if t is not None:
                events.append((t, line.strip()))
    return sorted(events)


def sample_gaps(
    samples: list[dict], limit: float, events: list[tuple[float, str]] = (), before: float = 2.0
) -> list[dict]:
    """Every gap between consecutive samples over ``limit`` s: when it began, how long the sample before it
    took to read (cost_ms; with cost_parts_ms and slow_reads when the sampler recorded them), so a gap made by
    a slow read (gap ~ interval + cost) tells apart from a sampler that was not scheduled (gap >> cost), and
    the ``events`` (log lines) from ``before`` s before the late sample began to the end of the gap."""
    gaps = []
    for index in range(1, len(samples)):
        prev, cur = samples[index - 1], samples[index]
        gap = cur["t"] - prev["t"]
        if gap <= limit:
            continue
        gaps.append(
            {
                "index": index,
                "start_utc": prev.get("utc") or _utc(prev["t"]),
                "gap_s": round(gap, 3),
                "read_s": round(prev.get("cost_ms", 0.0) / 1000, 3),
                "unexplained_s": round(gap - prev.get("cost_ms", 0.0) / 1000, 3),
                "cost_parts_ms": prev.get("cost_parts_ms"),
                "slow_reads": prev.get("slow_reads"),
                "events": [line for t, line in events if prev["t"] - before <= t <= cur["t"]],
            }
        )
    return gaps


def gaps_summary(samples: list[dict], gaps: list[dict], limit: float) -> dict:
    """Counts over one window's sample_gaps: gaps over the limit, how many have a listed event near them, the
    largest gap, sample read time and unexplained part."""
    costs = [sample.get("cost_ms", 0.0) for sample in samples]
    return {
        "samples": len(samples),
        "limit_s": limit,
        "gaps_over_limit": len(gaps),
        "gaps_with_events": sum(1 for g in gaps if g["events"]),
        "max_gap_s": max((g["gap_s"] for g in gaps), default=None),
        "max_read_s": round(max(costs) / 1000, 3) if costs else None,
        "max_unexplained_s": max((g["unexplained_s"] for g in gaps), default=None),
    }


def read_samples(path: Path) -> tuple[dict | None, list[dict]]:
    """A window directory's (window.json, samples), or a samples.jsonl file's (None, samples)."""
    if Path(path).is_dir():
        return read_window(Path(path))
    text = Path(path).read_text(encoding="utf-8")
    return None, [json.loads(line) for line in text.splitlines() if line.strip()]


def read_window(out: Path) -> tuple[dict, list[dict]]:
    """A window directory's metadata (window.json) and samples (samples.jsonl, or samples.jsonl.gz as
    archived), ready for window_verdict: ``window_verdict(*read_window(out))`` recomputes its verdict."""
    meta = json.loads((out / "window.json").read_text(encoding="utf-8"))
    path = out / "samples.jsonl"
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        import gzip

        text = gzip.decompress((out / "samples.jsonl.gz").read_bytes()).decode("utf-8")
    return meta, [json.loads(line) for line in text.splitlines() if line.strip()]


def write_verdict(out: Path, near_slack: int = VERDICT_NEAR_SLACK_BYTES) -> dict:
    """Recompute out/verdict.json from out/window.json and out/samples.jsonl."""
    verdict = window_verdict(*read_window(out), near_slack=near_slack, window_name=window_name_of(out))
    verdict["samples_file"] = {
        "path": str((out / "samples.jsonl").resolve()),
        "sha256": _sha256(out / "samples.jsonl"),
    }
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
    return verdict


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_verdict(verdict: dict) -> str:
    w = verdict.get("window", {})
    kinds: dict[str, int] = {}
    for v in verdict["violations"]:
        kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
    lines = [
        f"admissible={verdict['admissible']} gpus={verdict.get('gpus')} window {w.get('start_utc')} .. {w.get('end_utc')} "
        f"samples={w.get('samples')} interval={w.get('interval_s')}s max_gap={w.get('max_gap_s')}s (limit {w.get('max_gap_limit_s')}s) "
        f"sample_cost_ms={w.get('sample_cost_ms')}",
        f"attribution={verdict.get('attribution', 'drm-vram')} cross_check={verdict.get('cross_check')}",
        f"own pgids={verdict.get('own', {}).get('pgids')} own KFD pids={verdict.get('own', {}).get('kfd_pids')}",
        f"residents={verdict.get('residents')} foreign_at_start={verdict.get('foreign_at_start')}",
        f"activity: {verdict.get('activity_source')}; idle checks max busy={verdict.get('idle_checks')}; "
        f"device busy max in window={verdict.get('device_busy_max_in_window')}",
        f"violations={len(verdict['violations'])} {kinds}",
        f"violating pids={sorted({v['pid'] for v in verdict['violations'] if v.get('pid') is not None})}",
    ]
    return "\n".join(lines)


MEMORY_GRAB_MIN_BYTES = (
    32 << 30
)  # a foreign PID whose VRAM rises by at least this much in one step is a "grab"
MEMORY_SHORT_MAX_BYTES = (
    32 << 30
)  # a foreign PID never above this is a "short job" (activity, small VRAM)


# Stated in memory_timeline's result only for a window recorded under placement attribution (every other result
# keeps its bytes).
MEMORY_PLACEMENT_RULE = (
    "window memory under placement attribution (toolkit, 2026-12-21): a KFD PID that the window's placement "
    "attribution (PLACEMENT_RULE with its amendments, as window_verdict judges the window) makes own and that the "
    "DRM-VRAM match leaves unattributed is the server's (our ranks, each alone on its GPU from the window's first "
    "sample, and a load window's own newcomers); it is neither a short job nor a large foreign PID. Before it, a "
    "PID-namespaced container's ranks were listed as large foreign PIDs (r1-lease-c S7 run 2: 8 ranks of about "
    "268 GiB each beside 192 visitor PID-GPU pairs, counted as 200 foreign)"
)


def memory_timeline(
    meta: dict, samples: list[dict], vram_total: int, holder_pgids: Iterable[int] | None = None
) -> dict:
    """Per measured GPU and sample: our server's, our holder's, each foreign PID's VRAM and free VRAM.

    Ownership is window_verdict's first attribution pass (DRM-VRAM match within the window's tolerance or
    ABORT_MATCH_SLACK_BYTES, sticky over the window). An own KFD PID is the holder's when the own process it
    matched is in ``holder_pgids`` (default: every own pgid but the first of window.json's own_pgids,
    which is the server's), else the server's. free = vram_total - sum of every KFD PID's VRAM on the GPU
    (driver-reserved memory and contexts outside KFD's per-process VRAM count as free, so free is an upper
    bound by about 1-2 GiB). A grab is a foreign PID whose VRAM on the GPU rises by at least
    MEMORY_GRAB_MIN_BYTES between consecutive samples; it is reported with the free memory in the sample before,
    the seconds since that GPU's free memory last rose above 8 GiB (the end of the holder's hold; the window's
    first sample when free memory was above 8 GiB from the start, so then a lower bound) up to the sample
    before the grab, and the rise as a fraction of the free memory before. A short job is a foreign PID never above
    MEMORY_SHORT_MAX_BYTES on the GPU; reported with first and last appearance and whether it was active.
    A window recorded under placement attribution (window.json attribution) also counts the own PIDs of
    PLACEMENT_RULE as the server's (MEMORY_PLACEMENT_RULE), so they are not foreign; the result then names the
    attribution and that rule.
    """
    samples = [_norm_sample(s) for s in samples]
    gpu_ids = [int(g) for g in meta["gpu_ids"]]
    tolerance = float(meta.get("match_tolerance", 0.02))
    own_pgids = [int(p) for p in meta.get("own_pgids", [])]
    holders = set(own_pgids[1:]) if holder_pgids is None else {int(p) for p in holder_pgids}
    own_kfd: dict[int, str] = {}
    for sample in samples:
        if any(pid not in own_kfd for pid in sample["kfd"]):
            _attribute(sample, own_kfd, set(), tolerance, ABORT_MATCH_SLACK_BYTES)
    pgid_of: dict[int, int] = {}
    for sample in samples:
        for pid, info in sample["own"].items():
            pgid_of.setdefault(pid, int(info.get("pgid", 0)))
    role = {
        kfd: ("holder" if pgid_of.get(int(label.split(":")[1])) in holders else "server")
        for kfd, label in own_kfd.items()
    }
    placement = meta.get("attribution") == "placement" and bool(samples)
    if placement:
        # MEMORY_PLACEMENT_RULE: the window's own attribution adds the server's ranks DRM VRAM cannot match
        # with its satellites (PLACEMENT_SATELLITE_RULE), from the drm-vram cross-check window_verdict takes them from
        # (its attribution only: a window without max_gap_s is judged here without a gap limit)
        drm_meta = {**meta, "attribution": "drm-vram", "max_gap_s": meta.get("max_gap_s", float("inf"))}
        cross = window_verdict(drm_meta, samples, exporters=False)["own"]["kfd_pids"]
        for kfd in _placement(meta, samples, {int(pid): how for pid, how in cross.items()})[0]:
            role.setdefault(kfd, "server")
    t0 = samples[0]["t"] if samples else 0.0
    gib = float(1 << 30)
    series: dict[int, list[dict]] = {g: [] for g in gpu_ids}
    for sample in samples:
        for g in gpu_ids:
            row = {"t": round(sample["t"] - t0, 2), "server": 0, "holder": 0, "foreign": {}}
            used = 0
            for pid, per_gpu in sample["kfd"].items():
                v = per_gpu.get(g)
                if not v:
                    continue
                used += v["vram"]
                if pid in role:
                    row[role[pid]] += v["vram"]
                else:
                    row["foreign"][pid] = {
                        "vram": v["vram"],
                        "active": bool(
                            v.get("cu_occupancy") or v.get("queues") or v.get("sdma_us")
                        ),
                    }
            row["free"] = vram_total - used
            series[g].append(row)
    grabs, short = [], {}
    for g, rows in series.items():
        free_since = None  # t of the first sample of the current run with free > 8 GiB
        for i, row in enumerate(rows):
            before = rows[i - 1] if i else None
            if before is not None:
                # A grab is timed against the free memory before it: one that takes free memory below
                # 8 GiB still reports how long that memory had been free.
                for pid, f in row["foreign"].items():
                    prev = before["foreign"].get(pid, {}).get("vram", 0)
                    if f["vram"] - prev >= MEMORY_GRAB_MIN_BYTES:
                        grabs.append(
                            {
                                "gpu": g,
                                "pid": pid,
                                "t": row["t"],
                                "free_before_gib": round(before["free"] / gib, 1),
                                "grab_gib": round((f["vram"] - prev) / gib, 1),
                                "fraction_of_free": round((f["vram"] - prev) / before["free"], 3)
                                if before["free"] > 0
                                else None,
                                "s_since_free_rose": None
                                if free_since is None
                                else round(row["t"] - free_since, 1),
                                "server_gib": round(before["server"] / gib, 1),
                                "holder_gib": round(before["holder"] / gib, 1),
                            }
                        )
            if row["free"] <= (8 << 30):
                free_since = None
            elif free_since is None:
                free_since = row["t"]
            for pid, f in row["foreign"].items():
                s = short.setdefault(
                    (g, pid),
                    {
                        "gpu": g,
                        "pid": pid,
                        "first_t": row["t"],
                        "last_t": row["t"],
                        "max_vram_gib": 0.0,
                        "active": False,
                        "free_at_first_gib": round(row["free"] / gib, 1),
                    },
                )
                s["last_t"] = row["t"]
                s["max_vram_gib"] = max(s["max_vram_gib"], round(f["vram"] / gib, 2))
                s["active"] = s["active"] or f["active"]
    foreign = sorted(short.values(), key=lambda s: (s["first_t"], s["gpu"]))
    short_jobs = [s for s in foreign if s["max_vram_gib"] * gib <= MEMORY_SHORT_MAX_BYTES]
    large = [s for s in foreign if s["max_vram_gib"] * gib > MEMORY_SHORT_MAX_BYTES]
    server_steps = {}
    for g, rows in series.items():
        steps = [
            (rows[i]["server"] - rows[i - 1]["server"], rows[i]["t"]) for i in range(1, len(rows))
        ]
        up = max(steps, default=(0, 0.0))
        server_steps[g] = {
            "largest_rise_gib": round(up[0] / gib, 2),
            "at_t": up[1],
            "server_final_gib": round(rows[-1]["server"] / gib, 1) if rows else 0.0,
            "server_max_gib": round(max((r["server"] for r in rows), default=0) / gib, 1),
            "free_final_gib": round(rows[-1]["free"] / gib, 1) if rows else 0.0,
            "free_min_gib": round(min((r["free"] for r in rows), default=0) / gib, 1),
            "free_max_gib": round(max((r["free"] for r in rows), default=0) / gib, 1),
        }
    return {
        "samples": len(samples),
        "span_s": round(samples[-1]["t"] - t0, 1) if samples else 0.0,
        "start_utc": samples[0].get("utc") if samples else None,
        "vram_total": vram_total,
        "holder_pgids": sorted(holders),
        **({"attribution": "placement", "placement_rule": MEMORY_PLACEMENT_RULE} if placement else {}),
        "own_kfd": {str(k): role[k] for k in sorted(role)},
        "grabs": grabs,
        "large_foreign": large,
        "short_jobs": short_jobs,
        "server": server_steps,
        "series": {str(g): rows for g, rows in series.items()},
    }


def render_memory(timeline: dict, every: float = 2.0) -> str:
    """Text table per GPU (one row per ``every`` seconds and every row with a foreign PID), then the grabs."""
    gib = float(1 << 30)
    lines = []
    for g, rows in timeline["series"].items():
        lines.append(f"GPU {g}:   t_s  server_GiB  holder_GiB  free_GiB  foreign(pid:GiB[*active])")
        last = None
        for row in rows:
            if last is not None and row["t"] - last < every and not row["foreign"]:
                continue
            last = row["t"]
            foreign = " ".join(
                f"{pid}:{f['vram'] / gib:.1f}{'*' if f['active'] else ''}"
                for pid, f in row["foreign"].items()
            )
            lines.append(
                f"        {row['t']:7.1f} {row['server'] / gib:10.1f} {row['holder'] / gib:11.1f} {row['free'] / gib:9.1f}  {foreign}"
            )
    for grab in timeline["grabs"]:
        lines.append("grab " + json.dumps(grab, sort_keys=True))
    return "\n".join(lines)


def render_foreign_starts(timeline: dict, gap: float = 1.0) -> str:
    """The foreign KFD PIDs of ``memory_timeline`` (short jobs and large ones) grouped by first sample, a table:
    one row per start (the PIDs whose first sample lies within ``gap`` s of the group's first) with its first
    and last sample (s from the window start, and UTC when the window's start_utc is ISO 8601), its GPUs, PIDs,
    largest VRAM in GiB and how many of its PIDs were active. Another tenant's job that opens every GPU at once
    shows as one row; a process present from the window start shows at 0.0 s."""
    try:
        t0 = datetime.datetime.fromisoformat(str(timeline.get("start_utc")).replace("Z", "+00:00"))
    except ValueError:
        t0 = None

    def utc(t: float) -> str:
        if t0 is None:
            return "-"
        return (t0 + datetime.timedelta(seconds=t)).strftime("%H:%M:%S.%f")[:-4] + "Z"

    jobs = sorted(
        [*timeline["short_jobs"], *timeline["large_foreign"]], key=lambda j: (j["first_t"], j["gpu"])
    )
    groups: list[list[dict]] = []
    for job in jobs:
        if groups and job["first_t"] - groups[-1][0]["first_t"] <= gap:
            groups[-1].append(job)
        else:
            groups.append([job])
    lines = [
        f"{len(jobs)} foreign PID-GPU pairs ({len(timeline['short_jobs'])} short) in {len(groups)} starts; "
        f"window start {timeline.get('start_utc')}, span {timeline.get('span_s')} s",
        "first_s  last_s  first_utc  last_utc  gpus  pids  max_GiB  active",
    ]
    for group in groups:
        first = group[0]["first_t"]
        last = max(j["last_t"] for j in group)
        pids = sorted({j["pid"] for j in group})
        span = str(pids[0]) if len(pids) == 1 else f"{pids[0]}-{pids[-1]}({len(pids)})"
        lines.append(
            f"{first:8.1f} {last:8.1f}  {utc(first)}  {utc(last)}  "
            f"{','.join(str(g) for g in sorted({j['gpu'] for j in group}))}  {span}  "
            f"{max(j['max_vram_gib'] for j in group)}  {sum(1 for j in group if j['active'])}/{len(group)}"
        )
    return "\n".join(lines)



NO_COMPUTE_VISITOR_RULE = (
    "the standing orders' void rule for a foreign process that does no compute (campaign dsv41-mi355-dep8-catch-up-"
    "vllm, 2026-12-26): a window with another user's process on a measured GPU is void, except a process that holds "
    "GPU memory and does no compute (no GPU time of its own in the window: KFD cu_occupancy 0 in every sample it "
    "appears in, its SDMA time unchanged between its samples, and the window verdict flags no foreign-activity "
    "violation for it), lasts at most MAX s (bounded above by the sample before its first appearance to the sample "
    "after its last) and leaves our server's memory on that GPU unchanged (the own KFD PIDs' VRAM summed on the GPU, "
    "the sample before its first appearance against the sample after its last): that window is admissible and the "
    "process is listed with the result. A measurement window's verdict applies it with SAMPLER_GAP_RULE (judge_gaps, "
    "gap_tolerance: the user's amendment of 2026-12-26, a window with sampler gaps whose only other user's processes "
    "are such visitors is admissible when its gaps pass the gap limits); any other violation leaves the window void. "
    "Beside each process: the GPU's device busy percent in its samples and over the window (the whole GPU's, our "
    "server's work included: context, not the process's own GPU time).")

VISITOR_PRESENCE_KINDS = frozenset({"foreign-appeared", "foreign-vram"})
NO_COMPUTE_VISITOR_MAX_S = 30.0


def visitor_checks(verdict: dict, samples: list[dict], max_visit_s: float = NO_COMPUTE_VISITOR_MAX_S) -> dict:
    """NO_COMPUTE_VISITOR_RULE's checks over one window verdict and its samples: each foreign KFD PID-GPU pair with
    its samples, presence, bounds, largest cu_occupancy and queues, SDMA change, our server's VRAM on that GPU before
    and after, its violation kinds and its checks ("passes"); the verdict's violations without a PID by kind
    ("other", sampler gaps left out: SAMPLER_GAP_RULE judges them) and the sampler-gap count; and "allowed": the
    PIDs every one of whose pairs passes."""
    samples = [_norm_sample(x) for x in samples]
    own = {int(pid) for pid in verdict.get("own", {}).get("kfd_pids", {})}
    gpu_ids = [int(g) for g in verdict.get("gpus", [])]
    pairs: dict[tuple[int, int], dict] = {}
    for i, sample in enumerate(samples):
        for pid, row in sample["kfd"].items():
            if pid in own:
                continue
            for gpu, g in row.items():
                if gpu not in gpu_ids:
                    continue
                v = pairs.setdefault((gpu, pid), {"gpu": gpu, "pid": pid, "first": i, "last": i, "samples": 0,
                                                  "max_vram": 0, "max_cu_occupancy": 0, "max_queues": 0,
                                                  "sdma_change_us": 0, "_sdma": None})
                v["last"] = i
                v["samples"] += 1
                v["max_vram"] = max(v["max_vram"], int(g.get("vram") or 0))
                v["max_cu_occupancy"] = max(v["max_cu_occupancy"], int(g.get("cu_occupancy") or 0))
                v["max_queues"] = max(v["max_queues"], int(g.get("queues") or 0))
                sd = g.get("sdma_us")
                if sd is not None:
                    if v["_sdma"] is not None:
                        v["sdma_change_us"] += abs(int(sd) - int(v["_sdma"]))
                    v["_sdma"] = sd

    def server_vram(i: int, gpu: int) -> int | None:
        if i < 0 or i >= len(samples):
            return None
        return sum(int(row.get(gpu, {}).get("vram") or 0) for pid, row in samples[i]["kfd"].items() if pid in own)

    kinds_by_pid: dict[str, dict[str, int]] = {}
    other: dict[str, int] = {}
    gaps = 0
    for viol in verdict.get("violations", []):
        if viol.get("kind") == "sampler-gap":
            gaps += 1
            continue
        if viol.get("pid") is None:
            other[str(viol.get("kind"))] = other.get(str(viol.get("kind")), 0) + 1
            continue
        k = kinds_by_pid.setdefault(str(viol["pid"]), {})
        k[str(viol["kind"])] = k.get(str(viol["kind"]), 0) + 1
    visitors = []
    for (gpu, pid), v in sorted(pairs.items(), key=lambda kv: (kv[1]["first"], kv[0])):
        first, last = v["first"], v["last"]
        before, after = first - 1, last + 1
        t = lambda i: samples[i]["t"]  # noqa: E731
        seen_s = t(last) - t(first)
        bound_s = (t(min(after, len(samples) - 1)) - t(max(before, 0))) if len(samples) > 1 else 0.0
        sv_before, sv_after = server_vram(before, gpu), server_vram(after, gpu)
        kinds = kinds_by_pid.get(str(pid), {})
        busy = [samples[i]["busy"].get(gpu) for i in range(first, last + 1) if samples[i]["busy"].get(gpu) is not None]
        busy_all = [x["busy"].get(gpu) for x in samples if x["busy"].get(gpu) is not None]
        checks = {
            "no_compute": v["max_cu_occupancy"] == 0 and v["sdma_change_us"] == 0
            and not any(k.startswith("foreign-activity") for k in kinds),
            "within_max_s": bound_s <= max_visit_s and before >= 0 and after < len(samples),
            "server_memory_unchanged": sv_before is not None and sv_after is not None and sv_before == sv_after,
            "only_presence_violations": set(kinds) <= VISITOR_PRESENCE_KINDS,
        }
        visitors.append({
            "gpu": gpu, "pid": pid, "samples": v["samples"],
            "first_utc": samples[first].get("utc"), "last_utc": samples[last].get("utc"),
            "seen_s": round(seen_s, 3), "bound_s": round(bound_s, 3),
            "max_vram_bytes": v["max_vram"], "max_cu_occupancy": v["max_cu_occupancy"],
            "max_queues": v["max_queues"], "sdma_change_us": v["sdma_change_us"],
            "server_vram_before": sv_before, "server_vram_after": sv_after,
            "gpu_busy_during": {"min": min(busy), "mean": sum(busy) / len(busy)} if busy else None,
            "gpu_busy_window_mean": sum(busy_all) / len(busy_all) if busy_all else None,
            "violation_kinds": kinds, "checks": checks, "passes": all(checks.values()),
        })
    failing = {str(x["pid"]) for x in visitors if not x["passes"]}
    allowed = sorted({str(x["pid"]) for x in visitors} - failing, key=lambda pid: (len(pid), pid))
    return {"max_visit_s": max_visit_s, "visitors": visitors, "other_violations": other, "sampler_gaps": gaps,
            "violation_pids": sorted(kinds_by_pid, key=lambda pid: (len(pid), pid)), "allowed": allowed}


def no_compute_visitors(meta: dict, samples: list[dict], max_visit_s: float = NO_COMPUTE_VISITOR_MAX_S,
                        window_name: str | None = None) -> dict:
    """NO_COMPUTE_VISITOR_RULE over one window: each foreign KFD PID-GPU pair (visitor_checks), the window verdict's
    violations by kind and pid, whether ADMISSIBILITY_RULE alone admits it (window_verdict_admissible: no violation
    at all) and the window's verdict under the rule with SAMPLER_GAP_RULE (``max_visit_s`` the longest visit;
    ``window_name``: window_verdict's)."""
    verdict = window_verdict(meta, samples, window_name=window_name)
    res = visitor_checks(verdict, samples, max_visit_s)
    judged = judge_gaps(dict(verdict), samples, max_visit_s=max_visit_s)
    samples = [_norm_sample(x) for x in samples]
    other = dict(res["other_violations"])
    if res["sampler_gaps"]:
        other["sampler-gap"] = res["sampler_gaps"]
    return {"rule": NO_COMPUTE_VISITOR_RULE.replace("MAX s", f"{max_visit_s:g} s"), "max_visit_s": max_visit_s,
            "window_verdict_admissible": not verdict.get("violations"), "other_violations": other,
            "visitors": res["visitors"], "admissible": bool(judged.get("admissible")),
            "gap_rule_failed": (judged.get("gap_rule") or {}).get("failed"),
            "start_utc": samples[0].get("utc") if samples else None,
            "end_utc": samples[-1].get("utc") if samples else None, "samples": len(samples)}


def render_no_compute_visitors(res: dict) -> str:
    lines = [f"window {res['start_utc']} .. {res['end_utc']} ({res['samples']} samples): window verdict admissible "
             f"{res['window_verdict_admissible']}; other violations {res['other_violations'] or 'none'}; "
             f"under the no-compute visitor rule (at most {res['max_visit_s']:g} s): "
             f"{'ADMISSIBLE' if res['admissible'] else 'VOID'}",
             "| gpu | pid | samples | first UTC | last UTC | seen s | bound s | max GiB | max cu_occupancy | max queues | "
             "SDMA change us | GPU busy % during (min / mean; window mean) | our VRAM before = after (bytes) | violations | "
             "passes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in res["visitors"]:
        kinds = ", ".join(f"{k} {n}" for k, n in sorted(x["violation_kinds"].items())) or "-"
        failed = [k for k, ok in x["checks"].items() if not ok]
        lines.append(
            f"| {x['gpu']} | {x['pid']} | {x['samples']} | {x['first_utc']} | {x['last_utc']} | {x['seen_s']:.3f} | "
            f"{x['bound_s']:.3f} | {x['max_vram_bytes'] / (1 << 30):.3f} | {x['max_cu_occupancy']} | {x['max_queues']} | "
            f"{x['sdma_change_us']} | "
            + ("-" if not x["gpu_busy_during"] else f"{x['gpu_busy_during']['min']} / {x['gpu_busy_during']['mean']:.1f}; "
               f"{x['gpu_busy_window_mean']:.1f}") + " | "
            f"{x['server_vram_before']} {'=' if x['checks']['server_memory_unchanged'] else '!='} "
            f"{x['server_vram_after']} | {kinds} | {'yes' if x['passes'] else 'no: ' + ', '.join(failed)} |")
    return "\n".join(lines)


LOAD_WINDOW_RULE = (
    "load-window verdict: admissible = the window verdict is admissible (ADMISSIBILITY_RULE); tolerable = its "
    "only violations are sampler-gap and no other user's process appears in it (no foreign KFD PID in any sample: "
    "none at the start, none appeared, none tolerated as small and brief); not admissible otherwise. A point "
    "(the measurements of one server load) counts when its load window is admissible and every measurement window "
    "is admissible, or when its load window is tolerable, (1) no other user's process appears in that load "
    "window or any of its measurement windows (a no-compute visitor a measurement window's verdict allows by "
    "NO_COMPUTE_VISITOR_RULE excepted, and listed) and (2) every measurement window is admissible: a load window's "
    "sampler gaps alone never void a point (the user's amendment of 2026-12-26, campaign dsv41-mi355-dep8-catch-up-"
    "vllm). The server's KV pool against the value expected for its layout, TokenSpeed commit and start method "
    "(kv_capacity_check) is recorded beside it (required false). Each tolerated gap is listed with the point. "
    "Measurement windows are judged by ADMISSIBILITY_RULE and SAMPLER_GAP_RULE (window_verdict, gap_tolerance): a "
    "measurement window whose only violations are sampler gaps and allowed visitors is admissible when it passes "
    "that rule, and its gaps and visitors are listed with the point."
)


def window_foreign_pids(verdict: dict) -> list[str]:
    """Every KFD PID a window verdict calls foreign anywhere: at the window start (residents included),
    in a violation, or tolerated in a load window."""
    pids = {str(pid) for pid in verdict.get("foreign_at_start", [])}
    pids |= {str(pid) for pid in verdict.get("residents", {})}
    pids |= {str(pid) for pid in verdict.get("tolerated", {})}
    pids |= {str(v["pid"]) for v in verdict.get("violations", []) if v.get("pid") is not None}
    return sorted(pids, key=lambda pid: (len(pid), pid))


def _violation_kinds(verdict: dict) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for violation in verdict.get("violations", []):
        kinds[str(violation.get("kind"))] = kinds.get(str(violation.get("kind")), 0) + 1
    return dict(sorted(kinds.items()))


SAMPLER_GAP_MAX_S = 30.0
SAMPLER_GAP_MAX_FRACTION = 0.01
# The warm-up and profile windows, the only measurement windows the gap limits (SAMPLER_GAP_MAX_S,
# SAMPLER_GAP_MAX_FRACTION) hold in (the user's amendment of 2026-12-26): the AgentX measured client's window, which
# holds its warm-up and its profile (manage_server.py's agentic-c<N> clients, with their -fast-warmup and -warmup-N
# variants), matched to the whole window name.
GAP_LIMIT_WINDOWS = r"agentic-c[0-9]+(?:-fast-warmup|-warmup-[0-9]+)?"


def window_name_of(directory: Path | str) -> str:
    """A recorded window's name as its point records it: NAME of measure/NAME/admission (or admission-measured),
    else the directory's own name (load-window, snapshot-first)."""
    path = Path(directory)
    return path.parent.name if path.name in ("admission", "admission-measured") else path.name


def gap_limits_apply(window_name: str | None) -> bool:
    """Whether SAMPLER_GAP_RULE's gap limits (no gap over 30 s, all gaps under 1 % of the window) hold in a window:
    in the warm-up and profile windows (the name matches GAP_LIMIT_WINDOWS) and in a window whose name is not
    known (None: as before the names were read); in no other window, whose gaps are listed, recorded only."""
    return window_name is None or re.fullmatch(GAP_LIMIT_WINDOWS, str(window_name)) is not None

SAMPLER_GAP_RULE = (
    "sampler-gap rule, as the user amended the void rule on 2026-12-26 (campaign dsv41-mi355-dep8-catch-up-vllm: "
    "only other users' processes void a window): a host stall does not void a window by itself. A measurement "
    "window whose only violations are sampler gaps (gaps between consecutive samples over max_gap_s) and the "
    "presence of no-compute visitors (NO_COMPUTE_VISITOR_RULE: another user's process that holds GPU memory, does no "
    "compute, lasts at most 30 s and leaves our server's memory on its GPU unchanged; listed) is admissible "
    "when (1) no other user's process appears in it but such visitors: none at its start (no foreign or resident "
    "KFD PID in the pre-window sample) and none in any sample (no KFD PID on a measured GPU that the verdict does "
    "not attribute to the own process groups, a visitor passing NO_COMPUTE_VISITOR_RULE excepted); (2) no single gap "
    f"exceeds {SAMPLER_GAP_MAX_S:g} s; and (3) all gaps together are under {SAMPLER_GAP_MAX_FRACTION * 100:g} % of the "
    "window (first to last sample), conditions 2 and 3 (the gap limits) holding only in the warm-up and profile "
    "windows (gap_limits_apply: a window whose name, the measure NAME of measure/NAME/admission as the point "
    "records it, matches GAP_LIMIT_WINDOWS, or whose name is not known; in any other measurement window, such as a "
    "GSM8K window, each gap's length and the gaps' total and fraction are listed, recorded only), whatever our own "
    "server's processes or memory did across a gap: the GPUs' "
    "process set (KFD PIDs per measured GPU) and our server's memory on each measured GPU (VRAM of the own KFD PIDs, "
    "summed per GPU) on both sides of every gap are recorded (process_set_across_gaps, own_memory_across_gaps), not "
    "required (a foreign PID on either side of a gap is in a sample, so condition 1 judges it). Each gap is listed "
    "with its start, end, length and both sides' process set and own memory per GPU, each visitor with its checks. "
    "A visitor cannot be checked without the window's samples (no visitor is allowed then). A window failing any "
    "condition is void. A load window's sampler gaps never void a point (LOAD_WINDOW_RULE)."
)


def sampler_gap_rule(own_vram_growth_mib: float = 0.0) -> str:
    """SAMPLER_GAP_RULE as applied: unchanged at the default; with ``own_vram_growth_mib`` above 0 (rejudge
    --own-vram-growth-mib, an explicit option kept for the records that used it) the growth it names is listed;
    since the amendment of 2026-12-26 it no longer decides anything (our server's memory across a gap is recorded,
    not required)."""
    if not own_vram_growth_mib:
        return SAMPLER_GAP_RULE
    return (
        SAMPLER_GAP_RULE + f" Option own_vram_growth_mib={own_vram_growth_mib:g}: our server's VRAM growth of at most "
        f"{own_vram_growth_mib:g} MiB per measured GPU across a gap is listed as tolerated_growth (recorded only)."
    )


def _gap_violations(verdict: dict) -> list[dict]:
    return [v for v in verdict.get("violations", []) if v.get("kind") == "sampler-gap"]


def judge_gaps(verdict: dict, samples: list[dict] | None, own_vram_growth_mib: float = 0.0,
               max_visit_s: float = NO_COMPUTE_VISITOR_MAX_S) -> dict:
    """A window verdict's admissibility from its violations, in place: admissible when it has none, or, in a
    measurement window with sampler gaps or another user's process in it, when SAMPLER_GAP_RULE tolerates them
    (gap_tolerance with NO_COMPUTE_VISITOR_RULE, ``max_visit_s`` the longest visit; recorded as gap_rule;
    ``own_vram_growth_mib``: sampler_gap_rule's option, recorded only). The one place the rule decides a window:
    window_verdict, span_verdict and rejudge_window. A load window keeps LOAD_WINDOW_RULE (load_window_judgement)."""
    verdict.pop("gap_rule", None)
    verdict["admissible"] = not verdict.get("violations")
    if not verdict.get("load_window") and verdict.get("violations") and (
            _gap_violations(verdict) or _visitor_candidate(verdict)):
        verdict["gap_rule"] = gap_tolerance(verdict, samples, own_vram_growth_mib, max_visit_s)
        verdict["admissible"] = verdict["gap_rule"]["tolerated"]
    return verdict


def _visitor_candidate(verdict: dict) -> bool:
    """Every violation of the verdict is a sampler gap or a PID's presence (VISITOR_PRESENCE_KINDS): only then can
    NO_COMPUTE_VISITOR_RULE admit a window without gaps, so only then is it computed."""
    violations = verdict.get("violations") or []
    return bool(violations) and all(
        v.get("kind") == "sampler-gap" or (v.get("pid") is not None and v.get("kind") in VISITOR_PRESENCE_KINDS)
        for v in violations)


def _gap_side(sample: dict, own: set[int], gpu_ids: list[int]) -> dict:
    """One side of a gap: the sample's time, its KFD PIDs per measured GPU and the own KFD PIDs' VRAM per GPU."""
    kfd = _norm_sample(sample)["kfd"]
    return {
        "utc": sample.get("utc") or _utc(sample["t"]),
        "processes": {
            str(gpu): sorted(pid for pid, row in kfd.items() if gpu in row) for gpu in gpu_ids
        },
        "own_vram": {
            str(gpu): sum(row[gpu]["vram"] for pid, row in kfd.items() if pid in own and gpu in row)
            for gpu in gpu_ids
        },
    }


def tolerated_gaps(verdict: dict, samples: list[dict] | None = None) -> list[dict]:
    """The sampler gaps of a window (its sampler-gap violations): start, end, length, the read time of the sample
    before the gap and, when the sampler recorded them, its slow reads; with the samples also both sides' KFD
    process set and own VRAM per measured GPU (_gap_side). Without samples, from the violations alone (end,
    length and the start they give)."""
    own = {int(pid) for pid in verdict.get("own", {}).get("kfd_pids", {})}
    gpu_ids = [int(gpu) for gpu in verdict.get("gpus", [])]
    listed = {gap["index"]: gap for gap in sample_gaps(samples, float("-inf"))} if samples else {}  # every gap
    gaps = []
    for violation in _gap_violations(verdict):
        index = violation.get("sample")
        if samples and isinstance(index, int) and 0 < index < len(samples):
            gap = listed[index]
            gaps.append(
                {
                    "start_utc": gap["start_utc"],
                    "end_utc": _utc(samples[index]["t"]),
                    "gap_s": gap["gap_s"],
                    "read_s": gap["read_s"],
                    "slow_reads": gap["slow_reads"],
                    "before": _gap_side(samples[index - 1], own, gpu_ids),
                    "after": _gap_side(samples[index], own, gpu_ids),
                }
            )
            continue
        match = re.match(r"([0-9.]+) s since", str(violation.get("detail")))
        end, length = violation.get("utc"), float(match[1]) if match else None
        try:  # the sample before the gap: its end less the length (to the detail's millisecond)
            start = _utc(_epoch(end) - length) if end and length is not None else None
        except ValueError:
            start = None
        gaps.append(
            {
                "start_utc": start,
                "end_utc": end,
                "gap_s": length,
                "read_s": None,
                "slow_reads": None,
            }
        )
    return gaps


def _samples_foreign_pids(verdict: dict, samples: list[dict]) -> list[str]:
    own = {str(pid) for pid in verdict.get("own", {}).get("kfd_pids", {})}
    return sorted(
        {str(pid) for sample in samples for pid in sample["kfd"] if str(pid) not in own},
        key=lambda pid: (len(pid), pid),
    )


def gap_tolerance(verdict: dict | None, samples: list[dict] | None = None, own_vram_growth_mib: float = 0.0,
                  max_visit_s: float = NO_COMPUTE_VISITOR_MAX_S, visitors: bool | None = None) -> dict:
    """SAMPLER_GAP_RULE on one window verdict (and its samples, which the visitor checks and the across-gap records
    need): each condition's outcome (ok true/false), the gaps (tolerated_gaps), the visitors (visitor_checks; only
    with samples, in a measurement window: ``visitors`` None) and ``tolerated``: every violation is a sampler gap or
    an allowed visitor's presence and every condition holds. process_set_across_gaps and own_memory_across_gaps are
    recorded (required false, ok true; "unchecked" without samples): the user's amendment of 2026-12-26 admits a
    window whatever our own server did across a gap. The load-window rule (load_window_judgement) reads the same
    conditions without visitors. ``own_vram_growth_mib`` above 0 lists each growth up to that many MiB (recorded)."""
    if verdict is None:
        return {"rule": SAMPLER_GAP_RULE, "tolerated": False, "gaps": [], "conditions": {},
                "failed": ["no-verdict"]}
    if visitors is None:
        visitors = not verdict.get("load_window")
    kinds = _violation_kinds(verdict)
    gaps = tolerated_gaps(verdict, samples)
    start = [str(pid) for pid in verdict.get("foreign_at_start", [])]
    start += [str(pid) for pid in verdict.get("residents", {}) if str(pid) not in start]
    foreign = window_foreign_pids(verdict)
    if samples:
        foreign = sorted(set(foreign) | set(_samples_foreign_pids(verdict, samples)),
                         key=lambda pid: (len(pid), pid))
    checked = visitor_checks(verdict, samples, max_visit_s) if visitors and samples else None
    allowed = set(checked["allowed"]) if checked else set()
    not_allowed = [pid for pid in foreign if pid not in allowed]
    sided = [g for g in gaps if "before" in g]
    unchecked = len(sided) < len(gaps)
    changed_set = [g["start_utc"] for g in sided if g["before"]["processes"] != g["after"]["processes"]]
    growth_limit = own_vram_growth_mib * (1 << 20)

    def own_growth(gap: dict) -> dict:
        return {gpu: gap["after"]["own_vram"].get(gpu, 0) - before
                for gpu, before in gap["before"]["own_vram"].items()}

    def growth_ok(gap: dict) -> bool:
        return bool(growth_limit) and set(gap["before"]["own_vram"]) == set(gap["after"]["own_vram"]) and all(
            0 <= delta <= growth_limit for delta in own_growth(gap).values())

    vram_moved = [g for g in sided if g["before"]["own_vram"] != g["after"]["own_vram"]]
    changed_vram = [g["start_utc"] for g in vram_moved]
    grown = [{"start_utc": g["start_utc"], "growth_bytes": own_growth(g)} for g in vram_moved if growth_ok(g)]
    lengths = [g["gap_s"] for g in gaps]
    window = verdict.get("window") or {}
    if samples:
        span = samples[-1]["t"] - samples[0]["t"]
    elif window.get("start_utc") and window.get("end_utc"):
        span = _epoch(window["end_utc"]) - _epoch(window["start_utc"])
    else:
        span = None
    total = round(sum(x for x in lengths if x is not None), 3)
    fraction = total / span if span else None
    long_gaps = [x for x in lengths if x is None or x > SAMPLER_GAP_MAX_S]
    name = verdict.get("window_name")
    limits = gap_limits_apply(name)
    recorded = "" if limits else (f" (recorded only: {name} is not a warm-up or profile window, GAP_LIMIT_WINDOWS "
                                  f"{GAP_LIMIT_WINDOWS})")

    def across(changed: list, what: str) -> dict:
        if unchecked:
            return {"ok": True, "required": False, "unchecked": True,
                    "reason": f"{what} across a gap not recorded: the window's samples are not given (recorded "
                    "only, not required)"}
        return {"ok": True, "required": False, "unchecked": False, "changed_at": changed,
                "reason": (f"{what} the same on both sides of every gap" if not changed
                           else f"{what} changed across the gap(s) starting " + ", ".join(changed))
                + " (recorded only, not required: only other users' processes void a window)"}

    others = sorted(set(kinds) - {"sampler-gap"})
    stray = [v for v in verdict.get("violations", []) if v.get("kind") != "sampler-gap"
             and not (v.get("pid") is not None and str(v["pid"]) in allowed and v.get("kind") in VISITOR_PRESENCE_KINDS)]
    stray_kinds = sorted({str(v.get("kind")) for v in stray})
    conditions = {
        "only_sampler_gaps": {
            "ok": bool(gaps or allowed) and not stray,
            "kinds": kinds,
            "reason": ("the only violations are sampler gaps" if not others
                       else "the only violations are " + ("sampler gaps and " if gaps else "")
                       + "allowed no-compute visitors' presence") if (gaps or allowed) and not stray
            else ("violations other than sampler-gap" + (" and allowed visitors' presence" if allowed else "")
                  + ": " + ", ".join(stray_kinds) if stray else "no sampler gap"),
        },
        "no_foreign_at_start": {
            "ok": not start, "pids": start,
            "reason": "no foreign or resident KFD PID at the window start" if not start
            else "foreign at start: " + ", ".join(start),
        },
        "no_foreign_in_samples": {
            "ok": not not_allowed, "pids": not_allowed, "allowed_visitors": sorted(allowed, key=lambda p: (len(p), p)),
            "reason": ("no foreign KFD PID in any sample" if not foreign
                       else "foreign KFD PIDs only no-compute visitors (NO_COMPUTE_VISITOR_RULE): " + ", ".join(foreign)
                       if not not_allowed
                       else "foreign KFD PIDs " + ", ".join(not_allowed)
                       + (f" (allowed visitors: {', '.join(sorted(allowed))})" if allowed else "")),
        },
        "process_set_across_gaps": across(changed_set, "the KFD process set per measured GPU"),
        "own_memory_across_gaps": across(changed_vram, "our server's VRAM per measured GPU"),
        "max_gap": {
            "ok": not limits or not long_gaps, "required": limits,
            "limit_s": SAMPLER_GAP_MAX_S, "max_gap_s": max(lengths, default=None),
            "reason": (f"no gap over {SAMPLER_GAP_MAX_S:g} s" if not long_gaps
                       else f"gap(s) over {SAMPLER_GAP_MAX_S:g} s: " + ", ".join(map(str, long_gaps))) + recorded,
        },
        "gap_fraction": {
            "ok": not limits or not gaps or (fraction is not None and fraction < SAMPLER_GAP_MAX_FRACTION),
            "required": limits, "limit": SAMPLER_GAP_MAX_FRACTION, "gaps_total_s": total,
            "window_s": round(span, 3) if span is not None else None,
            "fraction": round(fraction, 6) if fraction is not None else None,
            "reason": (f"gaps total {total} s of a {span:.3f} s window "
                       f"({'<' if fraction < SAMPLER_GAP_MAX_FRACTION else '>='} {SAMPLER_GAP_MAX_FRACTION:.0%})"
                       if fraction is not None else ("no sampler gap" if not gaps else "window length unknown"))
            + recorded,
        },
    }
    if own_vram_growth_mib:
        memory = conditions["own_memory_across_gaps"]
        memory["growth_limit_mib"] = own_vram_growth_mib
        if not memory["unchecked"]:
            memory["tolerated_growth"] = grown
    failed = [name for name, c in conditions.items() if not c["ok"]]
    out = {"rule": sampler_gap_rule(own_vram_growth_mib), "tolerated": not failed, "gaps": gaps,
           "conditions": conditions, "failed": failed,
           "gap_limits": {"window": name, "apply": limits, "windows": GAP_LIMIT_WINDOWS}}
    if checked is not None:
        out["visitor_rule"] = NO_COMPUTE_VISITOR_RULE.replace("MAX s", f"{max_visit_s:g} s")
        out["visitors"] = checked["visitors"]
        out["allowed_visitors"] = checked["allowed"]
    if own_vram_growth_mib:
        out["own_vram_growth_mib"] = own_vram_growth_mib
    return out


def load_window_judgement(verdict: dict | None, samples: list[dict] | None = None) -> dict:
    """LOAD_WINDOW_RULE's load-window verdict: status admissible, tolerable or not-admissible, with the
    violation kinds, the foreign PIDs and (tolerable) the tolerated gaps. Tolerable = gap_tolerance's
    only_sampler_gaps, no_foreign_at_start and no_foreign_in_samples hold (a load window's own memory grows across
    its gaps; its other gap conditions are recorded under gap_rule, not required)."""
    if verdict is None:
        return {"status": "not-admissible", "reason": "no load-window verdict", "foreign_pids": []}
    kinds = _violation_kinds(verdict)
    foreign = window_foreign_pids(verdict)
    out = {"kinds": kinds, "foreign_pids": foreign, "window": verdict.get("window")}
    if verdict.get("admissible"):
        return {"status": "admissible", "reason": "no violation", **out, "tolerated_gaps": []}
    gaps = gap_tolerance(verdict, samples)
    required = ("only_sampler_gaps", "no_foreign_at_start", "no_foreign_in_samples")
    if all(gaps["conditions"][name]["ok"] for name in required):
        return {
            "status": "tolerable",
            "reason": f"only sampler-gap ({kinds['sampler-gap']}), no foreign process",
            **out,
            "tolerated_gaps": gaps["gaps"],
            "gap_rule": gaps,
        }
    reasons = []
    if set(kinds) - {"sampler-gap"}:
        reasons.append(
            "violations other than sampler-gap: " + ", ".join(sorted(set(kinds) - {"sampler-gap"}))
        )
    if foreign:
        reasons.append("foreign PIDs " + ", ".join(foreign))
    return {"status": "not-admissible", "reason": "; ".join(reasons) or "not admissible", **out}


KV_CAPACITY_RULE = (
    "kv_pool_gib_min_rank (the smallest rank's parents x parent_bytes of its Cache profile line, GiB) must lie "
    "within tolerance_gib of the expected value for the server's layout (recipe and recipe_env), start method "
    "(unguarded: no memgate; guarded: started under board/memgate, GPU_HOLD_GATE set) and TokenSpeed commit "
    "(an entry applies from its tokenspeed_from commit through its tokenspeed_through commit, both included, by "
    "git ancestry). A layout or start method without a measured value, or a commit outside every measured range, "
    "gives no-expected-value: the point does not count until a value is measured (never pass by default). "
    "A reference engine's entry (toolkit port addition) names its engine and image instead of a TokenSpeed commit "
    "range and applies at any TokenSpeed commit; for vLLM the pool is its workers' last 'Extended KV cache' size, or "
    "without such lines its 'Available KV cache memory' (GiB; VLLM_CAPACITY_RULE)."
)

KV_SERVED_ENV_RULE = (
    "An entry with served_env (toolkit port addition: an engine environment variable the recipe does not set, such "
    "as a build's opt-in switch, that moves the pool) applies only to a start whose served environment gives each "
    "named variable its value; null names the variable unset or empty (the engine's default). The served "
    "environment is manage_server.py's own (with --server-env) for a run, and for a kept point its emit record's "
    "server_env, then the --env-files its job sourced (kept beside the job), then the recipe's own env "
    "(point_served_env); an unknown served environment meets no served_env, so such an entry then gives "
    "no-expected-value. An entry without served_env applies whatever the served environment."
)


KV_REFERENCE_RULE = (
    "A server of a reference engine (its recipe record's engine is not tokenspeed: vLLM, ATOM, SGLang) whose start "
    "has no expected KV pool in the table read (its layout None or not in the table, no measured value for its start "
    "method) has no TokenSpeed layout to check: its KV condition is not-applicable, which holds (ok), with the reason "
    "recorded (toolkit port addition, dsv41-mi355-dep8-catch-up-vllm r2-tk-fix: every traced vLLM start read "
    "'layout None not in the kv-capacity table'). A reference layout with its expected pool in the table is checked "
    "as any layout (match or mismatch); a TokenSpeed server, or one whose engine is unknown, keeps no-expected-value."
)


def kv_not_applicable(check: dict, engine: str | None) -> dict:
    """KV_REFERENCE_RULE: ``check`` (kv_capacity_check's) as not-applicable for a reference engine's server whose
    start has no expected pool (status no-expected-value); any other check, or engine None or tokenspeed, as is."""
    if not engine or engine == "tokenspeed" or check.get("status") != "no-expected-value":
        return check
    return {
        **check,
        "status": "not-applicable",
        "engine": engine,
        "reason": f"{engine} server without an expected KV pool in the table ({check.get('reason')}): no "
        "TokenSpeed layout to check",
        "reference_rule": KV_REFERENCE_RULE,
    }


def kv_pool_gib(capacity: dict) -> float | None:
    """The smallest rank's KV pool in GiB (parents x parent_bytes of its Cache profile line; for vLLM, its workers'
    last 'Extended KV cache' lines, else its 'Available KV cache memory' lines, VLLM_CAPACITY_RULE; for ATOM, its
    Memory budget lines, ATOM_CAPACITY_RULE)."""
    pools = [p["parents"] * p["parent_bytes"] for p in capacity.get("cache_profiles") or []]
    if not pools and capacity.get("vllm_extended_kv"):  # the extensible KV cache's committed size
        return round(min(float(entry["gib"]) for entry in capacity["vllm_extended_kv"]), 3)
    if not pools and capacity.get("vllm_available_kv_gib"):
        return round(min(float(entry["gib"]) for entry in capacity["vllm_available_kv_gib"]), 3)
    if not pools and capacity.get("atom_kv_pools"):  # ATOM_CAPACITY_RULE
        return round(min(p["blocks"] * p["block_bytes"] for p in capacity["atom_kv_pools"]) / 2**30, 3)
    return round(min(pools) / 2**30, 3) if pools else None


def _commit_in_range(commit: str, first: str, last: str, source: Path | str | None) -> bool:
    if commit in (first, last):
        return True
    if source is None:
        return False
    import subprocess

    def ancestor(a: str, b: str) -> bool:
        return (
            subprocess.run(
                ["git", "-C", str(source), "merge-base", "--is-ancestor", a, b],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )

    return ancestor(first, commit) and ancestor(commit, last)


def served_env_meets(guard: Mapping[str, str | None], served_env: Mapping[str, str] | None) -> bool:
    """KV_SERVED_ENV_RULE: whether a served environment gives every variable of an entry's served_env its value
    (None: unset or empty); an unknown served environment (None) meets no guard."""
    if served_env is None:
        return False
    return all(
        (served_env.get(name) or "") == "" if value is None else served_env.get(name) == str(value)
        for name, value in guard.items()
    )


def kv_expected(
    table: dict | None,
    layout: str | None,
    start_method: str | None,
    commit: str | None,
    source: Path | str | None = None,
    served_env: Mapping[str, str] | None = None,
) -> dict:
    """The expected KV pool entry of a kv-capacity table (config/kv-capacity/<model>.json) for a layout, start
    method and TokenSpeed commit; {"status": "no-expected-value", "reason": ...} when there is none.
    ``served_env``: the start's served environment, which an entry with served_env must meet (KV_SERVED_ENV_RULE;
    None, unknown, meets none)."""

    def none(reason: str) -> dict:
        return {
            "status": "no-expected-value",
            "reason": reason,
            "layout": layout,
            "start_method": start_method,
            "tokenspeed_commit": commit,
        }

    if table is None:
        return none("no kv-capacity table")
    if layout is None or layout not in table.get("layouts", {}):
        return none(f"layout {layout} not in the kv-capacity table")
    entries = table["layouts"][layout].get("expected", {}).get(start_method or "", [])
    if not entries:
        predicted = table["layouts"][layout].get("predicted", {}).get(start_method or "")
        return {
            **none(f"no measured value for {layout} started {start_method}"),
            "predicted": predicted,
        }
    for entry in entries:
        # a reference engine's entry (KV_CAPACITY_RULE's engine entries): no TokenSpeed commit range, any commit
        if entry.get("engine", "tokenspeed") != "tokenspeed" and "tokenspeed_from" not in entry:
            return {
                "status": "expected",
                "layout": layout,
                "start_method": start_method,
                "tokenspeed_commit": commit,
                "kv_pool_gib_per_rank": entry["kv_pool_gib_per_rank"],
                "tolerance_gib": float(entry.get("tolerance_gib", table.get("tolerance_gib", 0.0))),
                "entry": entry,
            }
    if not commit:
        return none("TokenSpeed commit unknown")
    unmet = []
    for entry in entries:
        if "tokenspeed_from" not in entry:
            continue
        if _commit_in_range(commit, entry["tokenspeed_from"], entry["tokenspeed_through"], source):
            if "served_env" in entry and not served_env_meets(entry["served_env"], served_env):
                unmet.append(entry["served_env"])
                continue
            return {
                "status": "expected",
                "layout": layout,
                "start_method": start_method,
                "tokenspeed_commit": commit,
                "kv_pool_gib_per_rank": entry["kv_pool_gib_per_rank"],
                "tolerance_gib": float(entry.get("tolerance_gib", table.get("tolerance_gib", 0.0))),
                "entry": entry,
            }
    if unmet:
        named = sorted({name for guard in unmet for name in guard})
        shown = "unknown" if served_env is None else json.dumps(
            {name: served_env.get(name) for name in named}, sort_keys=True)
        return {
            **none(f"no entry of {layout} started {start_method} at {commit} whose served_env the served "
                   f"environment meets (served_env {json.dumps(unmet, sort_keys=True)}; served {shown})"),
            "served_env_rule": KV_SERVED_ENV_RULE,
        }
    return none(f"commit {commit} outside the measured range of {layout} started {start_method}")


def kv_capacity_check(capacity: dict | None, expected: dict, engine: str | None = None) -> dict:
    """KV_CAPACITY_RULE: match, mismatch, no-expected-value or capacity-unknown; with ``engine`` a reference engine
    (not tokenspeed), no-expected-value is not-applicable (KV_REFERENCE_RULE)."""
    if expected.get("status") != "expected":
        return kv_not_applicable({**expected, "status": "no-expected-value", "rule": KV_CAPACITY_RULE}, engine)
    value = kv_pool_gib(capacity or {})
    out = {
        "rule": KV_CAPACITY_RULE,
        "layout": expected["layout"],
        "start_method": expected["start_method"],
        "tokenspeed_commit": expected["tokenspeed_commit"],
        "expected_gib": expected["kv_pool_gib_per_rank"],
        "tolerance_gib": expected["tolerance_gib"],
        "kv_pool_gib_min_rank": value,
        "source": expected["entry"].get("source"),
    }
    if "served_env" in expected["entry"]:
        out["served_env"] = expected["entry"]["served_env"]
        out["served_env_rule"] = KV_SERVED_ENV_RULE
    if value is None:
        return {**out, "status": "capacity-unknown"}
    out["difference_gib"] = round(value - expected["kv_pool_gib_per_rank"], 3)
    ok = abs(out["difference_gib"]) <= expected["tolerance_gib"]
    return {**out, "status": "match" if ok else "mismatch"}


def point_verdict(
    load_verdict: dict | None,
    measurement_verdicts: Mapping[str, dict | None],
    kv_check: dict | None,
    load_samples: list[dict] | None = None,
) -> dict:
    """LOAD_WINDOW_RULE for one server load: the load window's judgement, its measurement windows (their own
    verdicts, sampler gaps judged by SAMPLER_GAP_RULE and listed), the KV capacity check and the final verdict
    with the reason for each of the three conditions."""
    load = load_window_judgement(load_verdict, load_samples)
    measured = {}
    for name, verdict in measurement_verdicts.items():
        # NO_COMPUTE_VISITOR_RULE: visitors an admissible measurement window's verdict allows are not foreign here
        allowed = set((verdict or {}).get("gap_rule", {}).get("allowed_visitors", [])) if (
            verdict and verdict.get("admissible")) else set()
        measured[name] = {
            "admissible": bool(verdict and verdict.get("admissible")),
            "kinds": _violation_kinds(verdict) if verdict else {"missing-verdict": 1},
            "foreign_pids": [pid for pid in window_foreign_pids(verdict) if pid not in allowed]
            if verdict else [],
            "allowed_visitors": sorted(allowed, key=lambda pid: (len(pid), pid)),
            "window": (verdict or {}).get("window"),
            "tolerated_gaps": (verdict or {}).get("gap_rule", {}).get("gaps", [])
            if verdict and verdict.get("admissible")
            else [],
        }
    foreign = {"load-window": load["foreign_pids"]}
    foreign.update({name: m["foreign_pids"] for name, m in measured.items()})
    no_foreign = not any(foreign.values())
    windows_ok = bool(measured) and all(m["admissible"] for m in measured.values())
    kv = kv_check or {"status": "no-expected-value", "reason": "not checked"}
    conditions = {
        "no_foreign_process": {
            "ok": no_foreign,
            "foreign_pids": foreign,
            "allowed_visitors": {name: m["allowed_visitors"] for name, m in measured.items() if m["allowed_visitors"]},
            "reason": ("no foreign PID in the load window or any measurement window"
                       + "".join(f"; {name}: no-compute visitors {', '.join(m['allowed_visitors'])} allowed "
                                 "(NO_COMPUTE_VISITOR_RULE)" for name, m in measured.items() if m["allowed_visitors"]))
            if no_foreign
            else "foreign PIDs in " + ", ".join(k for k, v in foreign.items() if v),
        },
        "kv_capacity": {
            # KV_REFERENCE_RULE: a reference engine's server without an expected pool is not-applicable, which holds
            "ok": kv.get("status") in ("match", "not-applicable"),
            "required": False,  # recorded beside the verdict: a load window's gaps alone never void a point
            "status": kv.get("status"),
            "reason": kv.get("reason")
            or f"{kv.get('kv_pool_gib_min_rank')} GiB vs expected {kv.get('expected_gib')} "
            f"+- {kv.get('tolerance_gib')} GiB",
            "check": kv,
        },
        "measurement_windows": {
            "ok": windows_ok,
            "reason": "every measurement window admissible"
            if windows_ok
            else (
                "no measurement window"
                if not measured
                else "not admissible: "
                + ", ".join(n for n, m in measured.items() if not m["admissible"])
            ),
        },
    }
    if load["status"] == "admissible":
        admissible, basis = windows_ok, "load window admissible"
    elif load["status"] == "tolerable":
        required = [k for k, c in conditions.items() if c.get("required", True)]
        admissible = all(conditions[k]["ok"] for k in required)
        basis = "load window tolerable (sampler gaps only): conditions " + (
            "hold"
            if admissible
            else "fail: " + ", ".join(k for k in required if not conditions[k]["ok"])
        )
    else:
        admissible, basis = False, f"load window not admissible ({load['reason']})"
    return {
        "rule": LOAD_WINDOW_RULE,
        "admissible": admissible,
        "basis": basis,
        "load_window": load,
        "tolerated_gaps": load.get("tolerated_gaps", []) if load["status"] == "tolerable" else [],
        "measurement_windows": measured,
        "conditions": conditions,
    }


MEASURED_SPAN_RULE = (
    "measured-span verdict: a measurement window that also covers a client's unmeasured steps (the matrix's "
    "warmup ladders and idle before its measured ladders) is judged over its measured span, from the first "
    "measured start to the last measured finish: every violation of the whole window's verdict "
    "(ADMISSIBILITY_RULE) is kept except a sampler gap that lies wholly outside the span (its two samples both "
    "before the span starts or both after it ends); such gaps are listed as excluded with the whole window's "
    "verdict, which stays recorded beside it. Foreign processes anywhere in the window still void the span. The "
    "gaps kept are judged by SAMPLER_GAP_RULE (gap_tolerance) as in a whole measurement window."
)


def _epoch(utc: str) -> float:
    return datetime.datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()


def span_verdict(verdict: dict, samples: list[dict], start_utc: str, end_utc: str) -> dict:
    """MEASURED_SPAN_RULE: the window verdict judged over [start_utc, end_utc] (its samples give each
    sampler gap's two ends); the whole window's admissibility and violation kinds are kept in "window"."""
    start, end = _epoch(start_utc), _epoch(end_utc)
    kept, excluded = [], []
    for violation in verdict.get("violations", []):
        index = violation.get("sample")
        if violation.get("kind") == "sampler-gap" and isinstance(index, int) and 0 < index < len(samples):
            before, after = samples[index - 1]["t"], samples[index]["t"]
            if after < start or before > end:
                excluded.append(
                    {
                        "sample": index,
                        "start_utc": _utc(before),
                        "end_utc": _utc(after),
                        "gap_s": round(after - before, 3),
                        "where": "before the measured span" if after < start else "after the measured span",
                    }
                )
                continue
        kept.append(violation)
    spanned = judge_gaps({**verdict, "violations": kept}, samples)  # SAMPLER_GAP_RULE over the kept gaps
    return {
        **spanned,
        "measured_span": {
            "rule": MEASURED_SPAN_RULE,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "excluded_gaps": excluded,
            "window_verdict": {
                "admissible": bool(verdict.get("admissible")),
                "violation_kinds": _violation_kinds(verdict),
                "window": verdict.get("window"),
            },
        },
    }


def kv_layout(table: dict | None, recipe: str, recipe_env: Mapping[str, str]) -> str | None:
    """The kv-capacity table's layout whose recipe and recipe_env equal the given ones (None: no entry). The
    variables a table names in pool_neutral_recipe_env (toolkit port addition: each with the measurement showing it
    leaves the pool within tolerance, e.g. a log interval or a trace endpoint a job adds) are left out on both
    sides, so a run that adds only them reads its configuration's layout; a table without it matches exactly."""
    neutral = set((table or {}).get("pool_neutral_recipe_env") or {})

    def kept(env: Mapping[str, str]) -> dict:
        return {k: v for k, v in dict(env).items() if k not in neutral}

    for name, layout in (table or {}).get("layouts", {}).items():
        if layout.get("recipe") == recipe and kept(layout.get("recipe_env", {})) == kept(recipe_env):
            return name
    return None


def _point_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="gpu_admission.py point",
        description="Judge one server load (its load window, measurement windows and KV pool) by the "
        "load-window rule; prints the point verdict JSON; exit 0 when the point counts, 3 when not. "
        + LOAD_WINDOW_RULE
        + " "
        + KV_CAPACITY_RULE,
    )
    parser.add_argument(
        "--load-window",
        type=Path,
        required=True,
        help="load window directory (verdict.json; samples.jsonl lists the gaps)",
    )
    parser.add_argument(
        "--measure",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="measurement window directory (verdict.json) of this load (repeatable)",
    )
    parser.add_argument("--capacity", type=Path, help="server-capacity.json of the load")
    parser.add_argument(
        "--kv-table", type=Path, help="kv-capacity table (config/kv-capacity/<model>.json)"
    )
    parser.add_argument("--layout", help="layout key in the table")
    parser.add_argument(
        "--recipe", help="instead of --layout: the server's recipe file name (kv_layout)"
    )
    parser.add_argument(
        "--recipe-env",
        action="append",
        default=[],
        metavar="RECIPE_X=V",
        help="with --recipe: the recipe variant (repeatable; the layout matches exactly)",
    )
    parser.add_argument("--start-method", choices=("unguarded", "guarded"))
    parser.add_argument(
        "--served-env",
        action="append",
        default=None,
        metavar="NAME=VALUE",
        help="the server's environment for an entry with served_env (KV_SERVED_ENV_RULE; repeatable; without "
        "it the served environment is unknown and meets no served_env)",
    )
    parser.add_argument("--tokenspeed-commit", help="TokenSpeed commit the server ran (full hash)")
    parser.add_argument(
        "--tokenspeed-source", type=Path, help="TokenSpeed checkout for commit ancestry"
    )
    parser.add_argument("--engine", help="the server's engine (its recipe record's; default tokenspeed): a reference "
                        "engine's start without an expected pool is not-applicable (KV_REFERENCE_RULE)")
    parser.add_argument("--out", type=Path, help="also write the point verdict JSON here")
    args = parser.parse_args(argv)

    def verdict_of(directory: Path) -> dict | None:
        path = directory / "verdict.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    load_verdict = verdict_of(args.load_window)
    samples = None
    if (args.load_window / "samples.jsonl").is_file() or (
        args.load_window / "samples.jsonl.gz"
    ).is_file():
        samples = read_window(args.load_window)[1]
    measures = {}
    for item in args.measure:
        name, _, directory = item.partition("=")
        measures[name] = verdict_of(Path(directory))
    table = json.loads(args.kv_table.read_text(encoding="utf-8")) if args.kv_table else None
    capacity = json.loads(args.capacity.read_text(encoding="utf-8")) if args.capacity else None
    layout = args.layout
    if layout is None and args.recipe is not None:
        layout = kv_layout(
            table, args.recipe, dict(item.partition("=")[::2] for item in args.recipe_env)
        )
    served_env = (
        None
        if args.served_env is None
        else dict(item.partition("=")[::2] for item in args.served_env)
    )
    expected = kv_expected(
        table, layout, args.start_method, args.tokenspeed_commit, args.tokenspeed_source, served_env
    )
    point = point_verdict(load_verdict, measures, kv_capacity_check(capacity, expected, args.engine), samples)
    point["inputs"] = {
        "load_window": str(args.load_window),
        "load_verdict_sha256": _sha256(args.load_window / "verdict.json") if load_verdict else None,
        "measure": dict(item.partition("=")[::2] for item in args.measure),
        "capacity": str(args.capacity) if args.capacity else None,
        "kv_table": str(args.kv_table) if args.kv_table else None,
    }
    text = json.dumps(point, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if point["admissible"] else 3


def rejudge_window(directory: Path, samples_path: Path | None = None, attribution: str | None = None,
                   own_vram_growth_mib: float = 0.0) -> dict:
    """A recorded window's verdict re-derived by this file's rules, writing nothing: by window_verdict from
    window.json and its samples, the window's samples.jsonl or samples.jsonl.gz (the uncompressed bytes checked
    against the stored verdict's samples_file.sha256 when it has one) or ``samples_path``, its samples.jsonl kept
    elsewhere (used only when its SHA-256 equals that stored digest); ValueError on a mismatch. Without samples,
    from the stored verdict.json by judge_gaps (the across-gap conditions fail as unchecked). The result is the
    window verdict with "rejudged" naming its source and the stored verdict's admissibility. ``attribution`` (one
    of ATTRIBUTION_MODES) re-derives it under that attribution in place of window.json's, recorded as
    rejudged.attribution beside the recorded one; it needs the samples. ``own_vram_growth_mib`` (above 0) judges
    the sampler gaps with sampler_gap_rule's option, recorded as rejudged.own_vram_growth_mib."""
    directory = Path(directory)
    if attribution is not None and attribution not in ATTRIBUTION_MODES:
        raise ValueError(f"attribution {attribution!r} not in {ATTRIBUTION_MODES}")
    stored_path = directory / "verdict.json"
    stored = json.loads(stored_path.read_text(encoding="utf-8")) if stored_path.is_file() else None
    sampler = directory / "sampler.json"
    source = {
        "dir": str(directory),
        "stored_verdict_sha256": _sha256(stored_path) if stored is not None else None,
        "stored_admissible": (stored or {}).get("admissible"),
        "sampler_cmd": json.loads(sampler.read_text(encoding="utf-8")).get("cmd")
        if sampler.is_file()
        else None,
    }
    import gzip
    import hashlib

    expected = ((stored or {}).get("samples_file") or {}).get("sha256")
    raw, packed = directory / "samples.jsonl", directory / "samples.jsonl.gz"
    if samples_path is not None:
        data = Path(samples_path).read_bytes()
    elif raw.is_file() or packed.is_file():
        data = raw.read_bytes() if raw.is_file() else gzip.decompress(packed.read_bytes())
    else:
        data = None
    if data is not None:
        actual = hashlib.sha256(data).hexdigest()
        if samples_path is not None and actual != expected:
            raise ValueError(f"{samples_path}: sha256 {actual} is not the stored verdict's samples_file {expected}")
        if samples_path is None and expected is not None and actual != expected:
            raise ValueError(f"{directory}: samples sha256 {actual} is not the stored verdict's samples_file {expected}")
        meta = json.loads((directory / "window.json").read_text(encoding="utf-8"))
        samples = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        found = f"samples {samples_path} (sha256 {actual})" if samples_path is not None else "samples"
        rejudged = {**source, "from": found, "samples": len(samples)}
        if samples_path is None:
            rejudged.update(samples_sha256=actual, samples_sha256_checked=expected is not None)
        if attribution is not None:
            rejudged.update(attribution=attribution, recorded_attribution=meta.get("attribution", "drm-vram"))
            meta = {**meta, "attribution": attribution}
        verdict = window_verdict(meta, samples, window_name=window_name_of(directory))
        if own_vram_growth_mib:
            verdict = judge_gaps(verdict, samples, own_vram_growth_mib)
            rejudged["own_vram_growth_mib"] = own_vram_growth_mib
        return {**_with_load_judgement(verdict, samples), "rejudged": rejudged}
    if attribution is not None:
        return {"admissible": False, "violations": [{"kind": "no-samples", "detail": "--attribution needs samples"}],
                "rejudged": {**source, "from": "nothing (no samples for --attribution)", "attribution": attribution}}
    if stored is None:
        return {"admissible": False, "violations": [{"kind": "no-verdict"}],
                "rejudged": {**source, "from": "nothing (no samples, no verdict.json)"}}
    verdict = judge_gaps({**stored, "window_name": stored.get("window_name", window_name_of(directory))}, None,
                         own_vram_growth_mib)
    if own_vram_growth_mib:
        source["own_vram_growth_mib"] = own_vram_growth_mib
    return {**_with_load_judgement(verdict, None), "rejudged": {**source, "from": "verdict.json (samples not kept)"}}


def _with_load_judgement(verdict: dict, samples: list[dict] | None) -> dict:
    """A load window's verdict with its LOAD_WINDOW_RULE judgement beside it (load_window_judgement: admissible,
    tolerable with its gaps, or not-admissible). A load window is never admissible by SAMPLER_GAP_RULE, which
    judges measurement windows; a gap-only load window is tolerable instead, and readers of rejudge --window took
    its "admissible": false for a void (dsv41-mi355-dep8-rebuild-on-main r3-final, r3-final2). A measurement
    window's verdict is returned unchanged."""
    if not verdict.get("load_window"):
        return verdict
    return {**verdict, "load_window_judgement": load_window_judgement(verdict, samples)}


JOB_CONFIG_HEADER = "# config: "  # manage_server.py JOB's header: "# config: <path> sha256 <hex>"


def _emit_records(point: Path, emit: Path | None = None) -> list[Path]:
    """The emit records a point's layout and recipe are read from: ``emit`` alone when given (rejudge --emit, a run
    directory whose emit record lies outside it), else the point's *.emit.json, then emit.json."""
    if emit is not None:
        return [Path(emit)]
    point = Path(point)
    return sorted(point.glob("*.emit.json")) + [point / "emit.json"]


def point_layout_source(point: Path, emit: Path | None = None) -> tuple[str | None, str | None]:
    """(layout, source) of a kept point: the kv-capacity layout key is the stem of the serving configuration
    its emitted job names (a kv-capacity table names a configuration's layout by that stem). Sources, first
    found: the emit record's "config" (*.emit.json, then emit.json; manage_server.py run --emit-job's stdout
    as keep_point.sh copies it), else the emitted job's own "# config: <path> sha256 <hex>" header line (*.job,
    then a file named job). source is "<file name>" or "<file name> # config: header"; (None, None) when the
    point holds no such record."""
    point = Path(point)
    for record in _emit_records(point, emit):
        if not record.is_file():
            continue
        try:
            config = json.loads(record.read_text(encoding="utf-8")).get("config")
        except (OSError, ValueError, AttributeError):
            continue
        if config:
            return Path(config).stem, (f"--emit {record}" if emit is not None else record.name)
    if emit is not None:
        return None, None
    for job in sorted(point.glob("*.job")) + [point / "job"]:
        if not job.is_file():
            continue
        try:
            with job.open(encoding="utf-8", errors="replace") as handle:
                head = [next(handle, "") for _ in range(10)]
        except OSError:
            continue
        for line in head:
            if line.startswith(JOB_CONFIG_HEADER):
                config = line[len(JOB_CONFIG_HEADER):].rstrip("\n").rsplit(" sha256 ", 1)[0].strip()
                if config:
                    return Path(config).stem, f"{job.name} {JOB_CONFIG_HEADER.strip()} header"
    return None, None


def point_engine(point: Path, emit: Path | None = None) -> str | None:
    """The engine of a kept point's server (KV_REFERENCE_RULE): the "engine" its emit record names (``emit`` alone
    when given, else *.emit.json, then emit.json; manage_server.py run --emit-job's record, tokenspeed or a reference
    engine), None when no record names one."""
    for record in _emit_records(point, emit):
        if not record.is_file():
            continue
        try:
            engine = json.loads(record.read_text(encoding="utf-8")).get("engine")
        except (OSError, ValueError, AttributeError):
            continue
        if engine:
            return str(engine)
    return None


def point_layout(point: Path, warn: bool = True) -> str | None:
    """The kv-capacity layout key of a kept point (point_layout_source), None when the point holds no emit
    record (*.emit.json, emit.json) and no emitted job with a "# config:" header; ``warn``: say so on stderr."""
    return _point_layout_warned(point, warn)[0]


def _point_layout_warned(point: Path, warn: bool, emit: Path | None = None) -> tuple[str | None, str | None]:
    """point_layout_source, with point_layout's stderr warning when there is no layout source."""
    import sys

    layout, source = point_layout_source(point, emit)
    if layout is None and warn:
        print(f"gpu_admission: no layout source in {point} (no *.emit.json or emit.json with \"config\", no *.job "
              f"with a '{JOB_CONFIG_HEADER.strip()}' header); the KV check falls back to the stored layout",
              file=sys.stderr, flush=True)
    return layout, source


def recheck_kv(point: Path, stored: dict | None, table: dict, table_path: Path | str,
               source: Path | str | None = None, emit: Path | None = None) -> dict:
    """A kept point's KV check (KV_CAPACITY_RULE) re-derived against ``table`` (a kv-capacity table in the
    config/kv-capacity/<model>.json format, e.g. one kept beside the toolkit when the server's layout has no
    entry in amd-tracking's): layout point_layout(point), start method and TokenSpeed commit from the stored
    kv-capacity-check.json, the pool from the point's server-capacity.json; records the table, its SHA-256 and
    the stored status ("rechecked")."""
    stored = stored or {}
    cap_path = Path(point) / "server-capacity.json"
    capacity = json.loads(cap_path.read_text(encoding="utf-8")) if cap_path.is_file() else None
    capacity_from = "server-capacity.json"
    logs = [Path(point) / name for name in ("server.stdout.log", "server.stderr.log")]
    before_extended = "vllm_available_kv_gib" in (capacity or {}) and "vllm_extended_kv" not in (capacity or {})
    if (kv_pool_gib(capacity or {}) is None or before_extended) and any(log.is_file() for log in logs):
        # a point kept before its engine's lines were parsed (VLLM_CAPACITY_RULE, ATOM_CAPACITY_RULE), or a vLLM
        # point kept before the 'Extended KV cache' lines were read: its kept server logs, re-parsed
        capacity = server_capacity(logs, int((capacity or {}).get("attention_dp") or 1))
        capacity_from = ("the point's server logs, re-parsed (server-capacity.json predates VLLM_CAPACITY_RULE's "
                         "'Extended KV cache' lines)" if before_extended else
                         "the point's server logs, re-parsed (server-capacity.json names no KV pool)")
    found, found_in = _point_layout_warned(point, True, emit)
    layout = found or stored.get("layout")
    layout_from = f"emitted job's config stem ({found_in})" if found else "stored check"
    if layout not in (table or {}).get("layouts", {}):
        by_recipe, recipe_in = point_recipe_layout(point, table, emit)
        if by_recipe is not None:  # a copy of a configuration under another name (e.g. one with dataset_revision)
            layout = by_recipe
            layout_from = f"emit record's recipe and recipe_env ({recipe_in}, kv_layout)"
    # KV_SERVED_ENV_RULE: the point's served environment, read only for a layout with a served_env entry
    entries = (((table or {}).get("layouts") or {}).get(layout) or {}).get("expected") or {}
    guarded = any("served_env" in entry for method in entries.values() for entry in method)
    served_env, served_env_from = point_served_env(point) if guarded else (None, None)
    expected = kv_expected(table, layout, stored.get("start_method"), stored.get("tokenspeed_commit"), source,
                           served_env)
    check = kv_capacity_check(capacity, expected)
    check["kv_table"] = str(table_path)
    check["rechecked"] = {"kv_table_sha256": _sha256(Path(table_path)), "layout_from": layout_from,
                          "stored_status": stored.get("status"), "capacity_from": capacity_from,
                          "stored_kv_table": stored.get("kv_table")}
    if guarded:
        check["rechecked"]["served_env_from"] = served_env_from
    return check


_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_JOB_ENV_FILES = re.compile(r'^for env_file in (.*); do set -a; \. "\$env_file"; set \+a; done$')


def env_file_assignments(text: str) -> dict[str, str]:
    """The NAME=VALUE assignments of a job's --env-file as the job's `set -a; . FILE; set +a` exports them: each
    line of only assignments, with or without `export`, its values as written (not expanded); a line holding
    anything else (a command, a command substitution) is skipped."""
    import shlex

    out: dict[str, str] = {}
    for line in text.splitlines():
        try:
            words = shlex.split(line, comments=True)
        except ValueError:
            continue
        if words[:1] == ["export"]:
            words = words[1:]
        if words and all(_ENV_ASSIGNMENT.match(word) for word in words):
            out.update(word.partition("=")[::2] for word in words)
    return out


def point_served_env(point: Path) -> tuple[dict[str, str] | None, str]:
    """(served environment, its source) of a kept point by KV_SERVED_ENV_RULE: its emit record's server_env
    (*.emit.json, then emit.json), then the assignments (env_file_assignments) of each --env-file its emitted job
    sources (the job's `for env_file in ...` line; each kept in the point under its own file name), then the
    recipe's own env (the record's recipe_argv.env; null unsets). (None, reason) when the point lacks the record,
    its emitted job or one of the job's env files."""
    import shlex

    point = Path(point)
    for emit in sorted(point.glob("*.emit.json")) + [point / "emit.json"]:
        if not emit.is_file():
            continue
        try:
            record = json.loads(emit.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or not isinstance(record.get("server_env"), dict):
            continue
        env = {name: str(value) for name, value in record["server_env"].items()}
        job_name = Path(str(record.get("emitted_job") or "")).name
        job = point / job_name if job_name else None
        if job is None or not job.is_file():
            return None, f"{emit.name}: its emitted job {job_name or '(none named)'} is not kept in the point"
        files: list[str] = []
        for line in job.read_text(encoding="utf-8").splitlines():
            match = _JOB_ENV_FILES.match(line.strip())
            if match:
                files = shlex.split(match.group(1))
                break
        used = []
        for path in files:
            kept = point / Path(path).name
            if not kept.is_file():
                return None, f"{job_name} sources {path}, which the point does not keep as {kept.name}"
            env.update(env_file_assignments(kept.read_text(encoding="utf-8")))
            used.append(kept.name)
        for name, value in ((record.get("recipe_argv") or {}).get("env") or {}).items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = str(value)
        return env, (f"{emit.name} server_env, then {', '.join(used) or 'no env file'} ({job_name}'s --env-file), "
                     "then its recipe_argv env")
    return None, "no emit record (*.emit.json or emit.json) with a server_env"


def point_recipe_layout(point: Path, table: dict | None, emit: Path | None = None) -> tuple[str | None, str | None]:
    """(layout, source) of a kept point by what its server ran, for a point whose configuration's stem names no
    layout of ``table`` (a configuration copied under another name, e.g. the throughput campaign's
    agentic-vllm-dep8-c1024-rev23f152f6, which adds only dataset_revision to its clients): kv_layout of the emit
    record's (*.emit.json, then emit.json) recipe file name and the RECIPE_* variables of its server_env (the
    configuration's recipe_env with the job's --recipe-env overrides; the table's pool_neutral_recipe_env left out
    on both sides). (None, None) without an emit record naming a recipe or without a matching layout. ``emit``:
    the one emit record to read (rejudge --emit)."""
    for record_path in _emit_records(point, emit):
        if not record_path.is_file():
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            recipe, env = record.get("recipe"), record.get("server_env") or {}
        except (OSError, ValueError, AttributeError):
            continue
        if not recipe or not isinstance(env, dict):
            continue
        layout = kv_layout(table, Path(recipe).name, {k: str(v) for k, v in env.items() if k.startswith("RECIPE_")})
        name = f"--emit {record_path}" if emit is not None else record_path.name
        return (layout, name) if layout is not None else (None, None)
    return None, None


def rejudge_point(
    point: Path, measures: Iterable[str] | None = None, samples: Mapping[str, Path] | None = None,
    kv_table: Path | None = None, tokenspeed_source: Path | None = None, attribution: str | None = None,
    own_vram_growth_mib: float = 0.0, emit: Path | None = None,
) -> dict:
    """A kept point (keep_point.sh: measure/NAME/admission/, load-window/, kv-capacity-check.json) re-judged
    without writing: each measurement window by rejudge_window (``samples``: NAME -> its samples.jsonl kept
    elsewhere, checked against the stored verdict's SHA-256), the point by point_verdict with the stored load
    window (its samples when kept) and KV check, or with ``kv_table`` the KV check recheck_kv derives against
    that table (``tokenspeed_source``: a TokenSpeed checkout for the table's commit ranges); a reference engine's
    point (point_engine) without an expected pool reads that check as not-applicable (KV_REFERENCE_RULE). ``attribution``
    re-derives every window under it, the load window too (from its samples, in place of its stored verdict;
    "load_window" names its source). ``own_vram_growth_mib``: the measurement windows' sampler gaps judged with
    sampler_gap_rule's option (rejudge_window). ``emit``: with ``kv_table``, the emit record the layout is read
    from instead of the point's own (a run directory whose emit record lies beside it, e.g. <job>.job.emit.json).
    {"windows": {NAME: verdict}, "points": {NAME: point verdict}}."""
    point = Path(point)
    names = list(measures or sorted(p.name for p in (point / "measure").glob("*") if (p / "admission").is_dir()))
    load_dir = point / "load-window"
    load_verdict = (
        json.loads((load_dir / "verdict.json").read_text(encoding="utf-8"))
        if (load_dir / "verdict.json").is_file()
        else None
    )
    load_samples = None
    if (load_dir / "samples.jsonl").is_file() or (load_dir / "samples.jsonl.gz").is_file():
        load_samples = read_window(load_dir)[1]
    load_source = "stored verdict.json"
    if attribution is not None:
        load_verdict = rejudge_window(load_dir, None, attribution)
        load_source = (load_verdict.get("rejudged") or {}).get("from")
    kv_path = point / "kv-capacity-check.json"
    kv = json.loads(kv_path.read_text(encoding="utf-8")) if kv_path.is_file() else None
    if kv_table is not None:
        kv = recheck_kv(point, kv, json.loads(Path(kv_table).read_text(encoding="utf-8")), kv_table,
                        tokenspeed_source, emit)
    if kv is not None:
        kv = kv_not_applicable(kv, point_engine(point, emit))  # KV_REFERENCE_RULE, by the emit record's engine
    windows = {
        name: rejudge_window(point / "measure" / name / "admission", (samples or {}).get(name), attribution,
                             own_vram_growth_mib)
        for name in names
    }
    points = {name: point_verdict(load_verdict, {name: windows[name]}, kv, load_samples) for name in names}
    result = {"point": str(point), "judged_by": {"file": os.path.abspath(__file__),
                                                 "sha256": _sha256(Path(os.path.abspath(__file__)))},
              "windows": windows, "points": points}
    if attribution is not None:
        result["attribution"] = attribution
        result["load_window"] = {"from": load_source, "admissible": (load_verdict or {}).get("admissible"),
                                 "violation_kinds": _violation_kinds(load_verdict or {})}
    return result


def window_summary(directory: Path, own_vram_growth_mib: float = 0.0) -> dict:
    """rejudge_window of one recorded window, summarized beside its stored verdict: admissibility, violation kinds
    and own KFD PIDs (the attribution) of each, the sampler-gap rule's judgement of the re-derived one
    (``own_vram_growth_mib``: with sampler_gap_rule's option) and, for a load window, its LOAD_WINDOW_RULE status
    (load_window_status: admissible, tolerable or not-admissible; None for any other window)."""
    directory = Path(directory)
    verdict = rejudge_window(directory, own_vram_growth_mib=own_vram_growth_mib)
    stored_path = directory / "verdict.json"
    stored = json.loads(stored_path.read_text(encoding="utf-8")) if stored_path.is_file() else {}
    return {
        "window": str(directory),
        "admissible": verdict.get("admissible"),
        "violation_kinds": _violation_kinds(verdict),
        "own_kfd_pids": (verdict.get("own") or {}).get("kfd_pids"),
        "gap_rule_tolerated": (verdict.get("gap_rule") or {}).get("tolerated"),
        # A load window is judged by LOAD_WINDOW_RULE, not SAMPLER_GAP_RULE: admissible, tolerable or not-admissible.
        "load_window_status": (verdict.get("load_window_judgement") or {}).get("status"),
        "rejudged_from": (verdict.get("rejudged") or {}).get("from"),
        "stored": {
            "admissible": stored.get("admissible"),
            "violation_kinds": _violation_kinds(stored) if stored else None,
            "own_kfd_pids": (stored.get("own") or {}).get("kfd_pids"),
            "gap_rule_tolerated": (stored.get("gap_rule") or {}).get("tolerated"),
        },
    }


def _rule_only_conditions(point_verdict_: Mapping) -> dict:
    """The KV condition a `rejudge --rule-only` summary keeps of a point verdict (toolkit port addition): its
    status and the layout it was checked for (the stored check's, or --kv-table's recheck), {"conditions":
    {"kv_capacity": {"status", "layout"}}}, so a load window judged tolerable shows why its point holds or fails
    on the KV pool; {} for a verdict without a KV condition."""
    kv = (point_verdict_.get("conditions") or {}).get("kv_capacity")
    if not isinstance(kv, Mapping):
        return {}
    return {"conditions": {"kv_capacity": {"status": kv.get("status"),
                                           "layout": (kv.get("check") or {}).get("layout")}}}


def _rejudge_main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="gpu_admission.py rejudge",
        description="Re-judge kept points' measurement windows (ADMISSIBILITY_RULE and SAMPLER_GAP_RULE) and "
        "their point verdicts (LOAD_WINDOW_RULE) from the stored files, writing nothing; prints one JSON object "
        "per point; exit 0 when every point is admissible, 3 when not. " + SAMPLER_GAP_RULE,
    )
    parser.add_argument("--point", type=Path, action="append", default=[],
                        help="kept point directory (measure/NAME/admission/, load-window/; repeatable)")
    parser.add_argument("--window", type=Path, action="append", default=[],
                        help="any recorded window directory (a load, measurement or snapshot window; repeatable): "
                        "one JSON object each, its verdict re-derived by rejudge_window beside the stored one's "
                        "admissibility and violation kinds and the own KFD PIDs of each, and a load window's "
                        "LOAD_WINDOW_RULE status (load_window_status: a gap-only load window with no foreign process "
                        "is tolerable, never admissible by the sampler-gap rule, which judges measurement windows); "
                        "exit 3 when one is not admissible (toolkit port addition)")
    parser.add_argument("--measure", action="append", default=None,
                        help="measure NAME (default: every measure/NAME/admission of the point; repeatable)")
    parser.add_argument("--samples", action="append", default=[], metavar="NAME=FILE",
                        help="a measure's samples.jsonl kept outside the point (keep_point.sh leaves it out); "
                        "used only when its SHA-256 equals the stored verdict's samples_file.sha256 (one --point)")
    parser.add_argument("--rule-only", action="store_true",
                        help="omit the window verdicts' rule texts and per-PID details (summary fields only; a "
                        "point keeps its KV condition's status and layout, conditions.kv_capacity)")
    parser.add_argument("--kv-table", type=Path,
                        help="re-derive each point's KV check (KV_CAPACITY_RULE) against this kv-capacity table "
                        "instead of reading its stored kv-capacity-check.json: layout = the stem of the point's "
                        "emitted job's serving configuration (one the table lacks: the layout its emit record's "
                        "recipe and RECIPE_* server_env match, point_recipe_layout), start method and TokenSpeed "
                        "commit as stored, pool "
                        "from its server-capacity.json (e.g. config/kv-capacity/<model>.json of this toolkit, for a "
                        "layout amd-tracking's table lacks)")
    parser.add_argument("--tokenspeed-source", type=Path,
                        help="with --kv-table: TokenSpeed checkout for the table's commit-range ancestry")
    parser.add_argument("--emit", type=Path, metavar="FILE",
                        help="with --kv-table and one --point: the emit record (manage_server.py run --emit-job's "
                        "JSON) the point's layout is read from, for a run directory that does not hold its own "
                        "(e.g. the job's <job>.job.emit.json beside it)")
    parser.add_argument("--attribution", choices=ATTRIBUTION_MODES,
                        help="re-derive every window of each point, its load window included (from the samples, "
                        "in place of the stored load verdict), under this attribution instead of the recorded one "
                        "(e.g. placement for a point recorded with drm-vram whose own workers DRM VRAM cannot "
                        "match); recorded as rejudged.attribution and the result's attribution and load_window")
    parser.add_argument("--own-vram-growth-mib", type=float, default=0.0, metavar="MIB",
                        help="list our server's VRAM growth of at most MIB per measured GPU across each gap "
                        "(sampler_gap_rule's option, recorded in each window's gap_rule and rejudged; since the "
                        "amendment of 2026-12-26 our own memory across a gap decides nothing; default 0)")
    args = parser.parse_args(argv)
    if args.own_vram_growth_mib < 0:
        parser.error("--own-vram-growth-mib must be 0 or more")
    if args.tokenspeed_source is not None and args.kv_table is None:
        parser.error("--tokenspeed-source needs --kv-table")
    if args.emit is not None and (args.kv_table is None or len(args.point) != 1):
        parser.error("--emit needs --kv-table and exactly one --point")
    if args.emit is not None and not args.emit.is_file():
        parser.error(f"--emit {args.emit}: no such file")
    if not args.point and not args.window:
        parser.error("give --point or --window")
    samples = {name: Path(path) for name, _, path in (item.partition("=") for item in args.samples)}
    if samples and len(args.point) != 1:
        parser.error("--samples needs exactly one --point")
    ok = True
    for directory in args.window:
        summary = window_summary(directory, args.own_vram_growth_mib)
        print(json.dumps(summary, sort_keys=True))
        ok = ok and summary["admissible"] is True
    for directory in args.point:
        result = rejudge_point(directory, args.measure, samples, args.kv_table, args.tokenspeed_source,
                               args.attribution, args.own_vram_growth_mib, args.emit)
        if args.rule_only:
            keep = ("admissible", "window", "violations", "gap_rule", "rejudged", "foreign_at_start")
            result["windows"] = {
                name: {k: v for k, v in w.items() if k in keep} for name, w in result["windows"].items()
            }
            result["points"] = {
                name: {
                    **{k: v for k, v in pv.items() if k in ("admissible", "basis", "measurement_windows",
                                                              "tolerated_gaps")},
                    **_rule_only_conditions(pv),
                }
                for name, pv in result["points"].items()
            }
        ok = ok and all(pv["admissible"] for pv in result["points"].values()) and bool(result["points"])
        print(json.dumps(result, sort_keys=True))
    return 0 if ok else 3


def _window_main(argv: list[str]) -> int:
    import argparse
    import signal
    import subprocess
    import sys

    parser = argparse.ArgumentParser(
        prog="gpu_admission.py window",
        description="Admissibility window over a GPU set: "
        "start a background sampler, stop it and get the verdict. " + ADMISSIBILITY_RULE,
    )
    sub = parser.add_subparsers(dest="action", required=True)

    def common(p, sampling: bool) -> None:
        p.add_argument(
            "--out",
            type=Path,
            required=True,
            help="window directory (window.json, samples.jsonl, verdict.json)",
        )
        if sampling:
            p.add_argument("--gpus", required=True, help="physical GPU ordinals, comma separated")
            p.add_argument(
                "--own-pgid",
                type=int,
                action="append",
                default=[],
                help="process group of the measured server (repeatable)",
            )
            p.add_argument("--interval", type=float, default=0.5)
            p.add_argument(
                "--load",
                action="store_true",
                help="a load window (server spawn to readiness): small brief foreign processes are tolerated",
            )
            p.add_argument(
                "--max-gap",
                type=float,
                help="largest admissible gap between samples (default max(2*interval, interval+0.5))",
            )
            p.add_argument("--gpu-count", type=int, default=8)
            p.add_argument(
                "--attribution",
                choices=ATTRIBUTION_MODES,
                default="drm-vram",
                help="how KFD PIDs are attributed to the own process groups: drm-vram (DRM fdinfo VRAM "
                "match, the admissibility rule) or placement (PLACEMENT_RULE: one owner alone per GPU on a "
                "host run alone, for containers that cannot resolve KFD host PIDs); recorded in window.json",
            )
            p.add_argument("--topology-root", default="/sys/class/kfd/kfd/topology/nodes")
            p.add_argument("--process-root", default="/sys/class/kfd/kfd/proc")
            p.add_argument("--proc-root", default="/proc")
            p.add_argument("--drm-root", default="/sys/class/drm")

    common(
        sub.add_parser("start", help="start the sampler in its own session; prints its pid/pgid"),
        True,
    )
    run = sub.add_parser(
        "run",
        help="sample in the foreground until SIGTERM/SIGINT or --seconds, then write the verdict",
    )
    common(run, True)
    run.add_argument("--seconds", type=float)
    common(
        sub.add_parser(
            "stop",
            help="stop the sampler started with start; prints the verdict; exit 0 admissible, 3 not",
        ),
        False,
    )
    verdict_parser = sub.add_parser(
        "verdict", help="recompute and print the verdict of a finished window"
    )
    common(verdict_parser, False)
    verdict_parser.add_argument(
        "--near-slack",
        type=int,
        default=VERDICT_NEAR_SLACK_BYTES,
        help=f"absolute bound of the verdict's second attribution pass in bytes (default "
        f"{VERDICT_NEAR_SLACK_BYTES}; 0 = the verdict before that pass)",
    )
    offsets = sub.add_parser(
        "offsets",
        help="per own KFD PID its KFD - DRM VRAM offset, per foreign KFD PID its distance to a free own process, "
        "over finished windows (JSON lines, one per window, then the summary)",
    )
    offsets.add_argument(
        "--out", type=Path, action="append", required=True, help="window directory (repeatable)"
    )
    offsets.add_argument(
        "--near-slack",
        type=int,
        default=VERDICT_NEAR_SLACK_BYTES,
        help=f"verdict bound that decides own (default {VERDICT_NEAR_SLACK_BYTES})",
    )
    replay = sub.add_parser(
        "replay-abort",
        help="apply the load-window abort rule to a recorded window sample by sample (writes nothing); "
        "prints the abort it gives (null for none), the recorded abort.json and the strict verdict",
    )
    common(replay, False)
    replay.add_argument(
        "--abort-after", type=float, help="seconds (default: the window's abort.after_s)"
    )
    replay.add_argument(
        "--match-slack",
        type=int,
        default=ABORT_MATCH_SLACK_BYTES,
        help=f"absolute own-match slack in bytes (default {ABORT_MATCH_SLACK_BYTES}; 0 = the abort before it)",
    )
    memory = sub.add_parser(
        "memory",
        help="per measured GPU: our server's, our holder's and foreign PIDs' VRAM and free VRAM over a finished "
        "window, foreign grabs (with the free memory before them) and short foreign jobs (JSON, or --text)",
    )
    memory.add_argument(
        "--out", type=Path, action="append", required=True, help="window directory (repeatable)"
    )
    memory.add_argument("--vram-total", type=int, required=True, help="VRAM of one GPU in bytes")
    memory.add_argument(
        "--holder-pgid",
        type=int,
        action="append",
        help="process group of our memory holder (default: own_pgids[1:] of window.json)",
    )
    memory.add_argument("--text", action="store_true", help="tables instead of JSON")
    memory.add_argument("--every", type=float, default=2.0, help="--text row interval in seconds")
    memory.add_argument(
        "--no-series", action="store_true", help="JSON without the per-sample series"
    )
    memory.add_argument(
        "--foreign-starts",
        action="store_true",
        help="instead of JSON or --text: the foreign PIDs grouped by first sample, a table (render_foreign_starts)",
    )
    memory.add_argument(
        "--no-compute-visitors",
        action="store_true",
        help="instead of JSON or --text: each foreign PID-GPU pair judged by NO_COMPUTE_VISITOR_RULE (the standing "
        "orders' void rule for a process that holds memory and does no compute) and the window's verdict under it, "
        "a table (with --json-out also JSON)",
    )
    memory.add_argument("--max-visit-s", type=float, default=30.0, help="--no-compute-visitors: the longest visit")
    memory.add_argument("--json-out", type=Path, help="--no-compute-visitors: the results as JSON, one per --out")
    gaps = sub.add_parser(
        "gaps",
        help="the sample gaps over the limit of finished windows: each with the read time of the sample "
        "before it (and its per-kind read times and slow reads when recorded) and the log lines around it",
    )
    gaps.add_argument(
        "--out",
        type=Path,
        action="append",
        required=True,
        help="window directory or samples.jsonl file (repeatable)",
    )
    gaps.add_argument(
        "--max-gap", type=float, help="limit in s (default: window.json's max_gap_s, else 1.0)"
    )
    gaps.add_argument(
        "--events",
        type=Path,
        action="append",
        default=[],
        help="log whose timestamped lines are listed beside the gaps (repeatable; e.g. gpu-queue's serve "
        "log, the server's stderr)",
    )
    gaps.add_argument("--event-match", help="list only event lines matching this regex")
    gaps.add_argument(
        "--event-utc-offset", help="zone of event timestamps that carry none, e.g. -0500"
    )
    gaps.add_argument(
        "--before",
        type=float,
        default=2.0,
        help="list events from this long before a late sample (s)",
    )
    gaps.add_argument("--text", action="store_true", help="a table instead of JSON lines")
    args = parser.parse_args(argv)

    if args.action == "gaps":
        events = read_events(args.events, args.event_match, args.event_utc_offset)
        for out in args.out:
            meta, samples = read_samples(out)
            limit = (
                args.max_gap
                if args.max_gap is not None
                else float((meta or {}).get("max_gap_s", 1.0))
            )
            found = sample_gaps(samples, limit, events, args.before)
            summary = {"out": str(out), **gaps_summary(samples, found, limit)}
            if not args.text:
                print(json.dumps({"window": summary, "gaps": found}, sort_keys=True))
                continue
            print(
                f"== {out}: {len(samples)} samples, {len(found)} gaps > {limit:g} s, max gap "
                f"{summary['max_gap_s']} s, max read {summary['max_read_s']} s"
            )
            for g in found:
                parts = g["cost_parts_ms"] or {}
                top = ", ".join(
                    f"{k} {v / 1000:.2f}s"
                    for k, v in sorted(parts.items(), key=lambda kv: -kv[1])[:3]
                )
                print(
                    f"{g['start_utc']}  gap {g['gap_s']:7.2f} s  read {g['read_s']:7.2f} s  "
                    f"unexplained {g['unexplained_s']:5.2f} s" + (f"  [{top}]" if top else "")
                )
                for line in g["events"]:
                    print(f"    | {line[:160]}")
        return 0

    if args.action == "memory":
        if args.no_compute_visitors:
            results = {}
            for out in args.out:
                res = no_compute_visitors(*read_window(out), args.max_visit_s, window_name_of(out))
                results[str(out)] = res
                print(f"== {out}")
                print(render_no_compute_visitors(res))
            if args.json_out:
                args.json_out.write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
            return 0 if all(r["admissible"] for r in results.values()) else 3
        for out in args.out:
            timeline = memory_timeline(*read_window(out), args.vram_total, args.holder_pgid)
            if args.foreign_starts:
                print(f"== {out}")
                print(render_foreign_starts(timeline))
            elif args.text:
                print(f"== {out}")
                print(render_memory(timeline, args.every))
            else:
                if args.no_series:
                    timeline.pop("series")
                print(json.dumps({"window": str(out), **timeline}, sort_keys=True))
        return 0

    if args.action == "offsets":
        results = {}
        for out in args.out:
            results[str(out)] = vram_offsets(*read_window(out), near_slack=args.near_slack)
            print(json.dumps({"window": str(out), **results[str(out)]}, sort_keys=True))
        print(json.dumps({"summary": offsets_summary(results)}, sort_keys=True))
        return 0

    if args.action == "replay-abort":
        meta, samples = read_window(args.out)
        verdict = window_verdict(meta, samples)
        recorded = args.out / "abort.json"
        print(
            json.dumps(
                {
                    "window": str(args.out),
                    "samples": len(samples),
                    "match_slack": args.match_slack,
                    "abort": replay_abort(meta, samples, args.abort_after, args.match_slack),
                    "recorded_abort": json.loads(recorded.read_text(encoding="utf-8"))
                    if recorded.is_file()
                    else None,
                    "verdict": {
                        "admissible": verdict["admissible"],
                        "violations": len(verdict["violations"]),
                        "own_kfd_pids": len(verdict["own"]["kfd_pids"]),
                    },
                },
                sort_keys=True,
            )
        )
        return 0

    if args.action == "start":
        args.out.mkdir(parents=True, exist_ok=True)
        for stale in ("samples.jsonl", "verdict.json", "sampler.json"):
            (args.out / stale).unlink(missing_ok=True)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "window",
            "run",
            "--out",
            str(args.out.resolve()),
            "--gpus",
            args.gpus,
            "--interval",
            str(args.interval),
            "--gpu-count",
            str(args.gpu_count),
            "--topology-root",
            args.topology_root,
            "--process-root",
            args.process_root,
            "--proc-root",
            args.proc_root,
            "--drm-root",
            args.drm_root,
            "--attribution",
            args.attribution,
        ]
        own = [*args.own_pgid, *own_pgids_from_environment()]
        cmd += [x for pgid in own for x in ("--own-pgid", str(pgid))]
        if args.max_gap is not None:
            cmd += ["--max-gap", str(args.max_gap)]
        if args.load:
            cmd += ["--load"]
        with (args.out / "sampler.err").open("w") as err:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=err, stderr=err, start_new_session=True
            )
        info = {"pid": proc.pid, "pgid": proc.pid, "out": str(args.out.resolve()), "cmd": cmd}
        (args.out / "sampler.json").write_text(json.dumps(info) + "\n", encoding="utf-8")
        deadline = time.time() + 30
        while time.time() < deadline and proc.poll() is None:
            samples = args.out / "samples.jsonl"
            if samples.is_file() and samples.stat().st_size > 0:
                break
            time.sleep(0.05)
        if proc.poll() is not None:
            print((args.out / "sampler.err").read_text(), file=sys.stderr)
            return 2
        print(json.dumps({"pid": proc.pid, "pgid": proc.pid, "out": info["out"]}))
        return 0

    if args.action == "run":
        window = AdmissionWindow(
            args.out,
            [int(x) for x in args.gpus.split(",")],
            args.own_pgid,
            args.interval,
            args.max_gap,
            args.gpu_count,
            _roots(args),
            load=args.load,
            attribution=args.attribution,
        )
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        window.start()
        stop.wait(args.seconds)
        verdict = window.stop()
        print(render_verdict(verdict))
        return 0 if verdict["admissible"] else 3

    if args.action == "stop":
        info = json.loads((args.out / "sampler.json").read_text(encoding="utf-8"))
        cmdline = Path(f"/proc/{info['pid']}/cmdline")

        def ours() -> (
            bool
        ):  # the recorded PID still runs this window's sampler (never signal anything else)
            try:
                text = cmdline.read_bytes().decode(errors="replace").replace("\0", " ")
            except OSError:
                return False
            return "gpu_admission.py window run" in text and str(args.out.resolve()) in text

        if ours():
            os.killpg(info["pgid"], signal.SIGTERM)  # only the sampler group this window started
            deadline = time.time() + 60
            while ours() and time.time() < deadline:
                time.sleep(0.05)
        if not (args.out / "verdict.json").is_file():
            print("sampler exited without a verdict; see sampler.err", file=sys.stderr)
            return 2
        verdict = json.loads((args.out / "verdict.json").read_text(encoding="utf-8"))
        print(render_verdict(verdict))
        return 0 if verdict["admissible"] else 3

    verdict = write_verdict(args.out, args.near_slack)
    print(render_verdict(verdict))
    return 0 if verdict["admissible"] else 3


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["window"]:
        raise SystemExit(_window_main(sys.argv[2:]))
    if sys.argv[1:2] == ["capacity"]:
        raise SystemExit(_capacity_main(sys.argv[2:]))
    if sys.argv[1:2] == ["point"]:
        raise SystemExit(_point_main(sys.argv[2:]))
    if sys.argv[1:2] == ["quiet"]:
        raise SystemExit(_quiet_main(sys.argv[2:]))
    if sys.argv[1:2] == ["rejudge"]:
        raise SystemExit(_rejudge_main(sys.argv[2:]))
    print(
        "usage: gpu_admission.py window {start,run,stop,verdict,offsets,replay-abort,memory,gaps} ... | capacity --log FILE ... | point --load-window DIR ... | quiet --gpus IDS --seconds S --give-up-utc T ... | rejudge --point DIR ...  (see --help)",
        file=sys.stderr,
    )
    raise SystemExit(2)
