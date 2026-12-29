#!/usr/bin/env python3
"""GPU activity in stated time windows, from GPU admission samples.

Input: one or more samples.jsonl files of amd-tracking apps/shared/gpu_admission.py (one JSON object
per ~0.5 s with t, utc, busy {gpu: DRM gpu_busy_percent}, kfd {KFD host PID: {gpu: vram, queues,
cu_occupancy, sdma_us}} and own {PID: comm, pgid, kfd_open, drm_vram}), merged by time with duplicates
dropped. The measured process's own KFD processes are, by default (--own-kfd auto, OWN_KFD_AUTO_RULE), those
gpu_admission.py's placement attribution makes the server's ranks where a samples file has its window.json beside
it, and every KFD process of a file without one; --own-kfd drm-vram (the earlier default) takes the KFD PIDs whose
VRAM on a GPU is within 5 % of the DRM VRAM of an own process with /dev/kfd open (own_kfd_pids: the first-pass
match of gpu_admission.py, used here only to label; gpu_admission.py's own matching is the authority).

An inclusive endpoint copied from a sample's UTC field includes that sample even when its numeric time lies
just outside by rounding. Numeric times still determine elapsed time and membership at trimmed boundaries.

Per window (--window LABEL=START_UTC,END_UTC, trimmed by --margin s at both ends), per GPU: device
busy (mean, max, share of samples > 0) and, summed over the own KFD processes there, cu_occupancy
(mean, max, share > 0), queues [min, max] and the SDMA time added (sdma_us_delta, sdma_share of wall
time) and the KFD queue eviction time the own processes accumulated (evicted_ms_delta, the increases
of the samples' memory.evicted_ms counters, and evicted_samples, the sample intervals in which it grew;
a samples file may be gzip-compressed, *.gz, as keep_point.sh keeps it); each GPU busy (busy or
cu_occupancy > 0 in at least half the samples), idle, or unobserved (no own KFD process seen) and the
window all-busy, all-idle or mixed (busy_gpus, idle_gpus); the timeline over the untrimmed window
(every sample where a GPU's pair (device busy > 0, own cu_occupancy) changes, with all GPUs' pairs);
and "observed", every GPU's state over all samples. One GPU idle while its peers spin at a constant
cu_occupancy is one rank held up on the host while the others wait in a
device-side exchange. --cache-listing LISTING (a `find DIR -type f -printf '%T@ %s %p\\n'` listing
of a Triton cache, repeatable) adds cache_writes to each window: the files modified in it grouped per
(hash directory, kernel) with the compile span (first to last write) and the .source size.
--vram-timeline [GIB] adds to each window, over the untrimmed window, vram (per GPU the device VRAM in use,
the samples' memory.vram_used, DRM mem_info_vram_used: every process's and the driver's, in GiB: first, min,
max, last and the time of the max) and vram_timeline (the first sample and every sample where any GPU's
value has moved by at least GIB GiB, default 0.1, from the previous row, with all GPUs' values in GiB), and
prints them: a server that runs out of device memory shows its climb to the device total here.
--eviction-timeline [BIN_S] adds to each window "evictions": the sample intervals in which an own process's
evicted_ms grew, joined into episodes (intervals within 1 s), each GPU's share of an episode classed 'vram-full'
(that GPU's device VRAM in use at or above --vram-full-gib, default 0.5 GiB under the largest value sampled: TTM
moving buffer objects out of a full VRAM), 'co-evicted' (at least --co-evict-gpus GPUs evicted in the episode: one
host-side cause, such as host memory management invalidating the processes' registered host memory, userptr) or
'single'; per GPU the seconds by class, when the window's device VRAM first reached full (first_full_utc,
first_full_s from the window start) and its falls of at least 5 GiB between samples (vram_drops, vram_drop_gib:
a caching allocator's cache released, by an empty_cache or after a failed device allocation), the episodes by GPU
set, and bins of BIN_S s (evicted s, VRAM max, samples
at full; with --log-pressure LABEL=JSON, batch_log.py pressure's running and queue medians, KV active share and
decode-line share per bin). --stalls LINE_GAPS_JSON (tokenspeed/serving/batch_log.py line-gaps --out-json) adds the stall table:
the ranks' gaps joined into stalls, per stall the evicted ms per GPU inside it and in the --stall-lead s before
it, the episode classes and when the first eviction began against the stall's start, and per GPU the evicted ms
inside stalls, in the leads and elsewhere: whether evictions precede, coincide with or follow the stalls. KFD adds
an eviction's duration to evicted_ms when the queues are restored, so an interval's growth is evictions that ended in
it (a 9 s eviction shows as one 9 s step at its end). --host-mem HOSTMEM (repeatable; `=== <UTC>` blocks of
/proc/meminfo, node*/meminfo and /proc/vmstat lines, or board/gpu-job.sh's lease-status-during.txt) adds to each
episode (and the --host-lead s before it) and each bin the host counters' increases (compaction, THP, migration,
reclaim, NUMA) and the minimum free memory per node, and to the summary each counter's rate in the episodes against
elsewhere: whether the evictions follow host memory management. Which
process holds the memory (server, holder, foreign KFD PIDs) is serving/gpu_admission.py memory's job.
--power-csv SAMPLES_CSV (repeatable; alone, without --samples, it needs only --window and --out-json) reads a
published InferenceX job's GPU power samples (srt-slurm's LOGS/power/samples.csv) per window (POWER_CSV_RULE): the
published side of a power comparison. The local side is gpu-window over board/gpu-job.sh's gpu-metrics.jsonl
(GPU_WINDOW_RULE, below), which reads its windows the same way (untrimmed, inclusive, nearest-rank percentiles), so
the same profiling window compares power W mean / p50 / p90 / p99 / max, the junction temperature's mean / max and
the utilization mean (gpu-window's busy mean_pct) one to one; gpu-window's busy share and clocks have no published twin.

  gpu_activity.py --samples load/samples.jsonl --samples measure/samples.jsonl \\
      --window stall=2026-01-01T00:00:05Z,2026-01-01T00:00:15Z --out-json activity.json

tokenspeed/serving/e2e_decompose.py --samples applies the same windows around each stall it finds
in a server log. Standard library only.
"""
import argparse, datetime as dt, gzip, json, math, statistics, sys


def parse_iso(text):
    """Epoch seconds of an ISO 8601 UTC time (YYYY-MM-DDTHH:MM:SS[.frac][Z|+00:00]; a time without an offset is
    UTC, any other offset is refused)."""
    if text.endswith("+00:00"):
        text = text[:-6]
    elif "+" in text[10:] or "-" in text[10:]:
        raise ValueError(f"time {text!r}: only UTC times are read")
    text = text.rstrip("Z")
    head, _, frac = text.partition(".")
    value = dt.datetime.strptime(head, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
    return value + (float("0." + frac) if frac else 0.0)


def _utc(t):
    """The ISO 8601 UTC text (microseconds, Z) of epoch seconds t: every time this module writes."""
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def load_samples(paths):
    """Admission samples (see the module docstring) from one or more files, merged by time, duplicates dropped."""
    rows = {}
    for path in paths:
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
            for line in f:
                if line.strip():
                    x = json.loads(line)
                    rows[x["t"]] = x
    return [rows[t] for t in sorted(rows)]


OWN_KFD_MODES = ("auto", "drm-vram", "all", "placement")
OWN_KFD_AUTO_RULE = (
    "--own-kfd auto (the default): per --samples file, placement (OWN_KFD_PLACEMENT_RULE) where a window.json is "
    "beside it, else all (every KFD process of that file's samples, as --own-kfd all: right for a window judged "
    "admissible, where no foreign process was on the GPUs); recorded per file in own_kfd_auto. The earlier default "
    "drm-vram (an own process's DRM VRAM within 5 %) attributes no rank of a TokenSpeed DEP8 server whose ranks map "
    "peer GPUs' memory (dsv41-mi355-dep8-catch-up-vllm round 1: every GPU 'unobserved', every eviction read 0); it "
    "stays as --own-kfd drm-vram")
EVICTION_REFUSAL_RULE = (
    "--eviction-timeline reports no evictions for a window none of whose samples holds an own KFD process (whatever "
    "--own-kfd): its 'evictions' is {refused: reason, own_kfd_mode}, its line says REFUSED and stderr names it (the "
    "exit status stays 0: the other windows are read), so an attribution that missed the server never reads as zero "
    "evictions")
OWN_KFD_PLACEMENT_RULE = (
    "--own-kfd placement: per --samples file, gpu_admission.py's placement attribution of the window it was "
    "recorded in (window.json beside it, the window judged with attribution placement): the own KFD PIDs it labels "
    "placement:gpu<N> (one rank alone on each GPU) are the server's; those it labels placement-satellite (small "
    "processes of the server on every GPU, e.g. ATOM DEP8's API servers and Mooncake clients) are listed apart as "
    "own_kfd_satellites and count for nothing, so the eviction time is the ranks' own (dsv41-mi355-c256-1024-vs-"
    "vllm-atom r1-atom-optin: drm-vram labelled ATOM's 17 satellites and none of its 8 ranks, all a non-rank counter "
    "that grows with wall time)")


def placement_own_kfd(paths):
    """OWN_KFD_PLACEMENT_RULE: (ranks, satellites), the KFD PIDs (as the samples' keys) placement attribution makes
    the server's ranks and satellites over the windows of `paths` (each a samples.jsonl[.gz] with its window.json)."""
    import os
    ga = _gpu_admission()
    ranks, satellites = set(), set()
    for path in paths:
        meta_path = os.path.join(os.path.dirname(os.path.abspath(path)), "window.json")
        if not os.path.isfile(meta_path):
            raise ValueError(f"--own-kfd placement: no window.json beside {path}")
        with open(meta_path) as fh:
            meta = json.load(fh)
        verdict = ga.window_verdict({**meta, "attribution": "placement"}, load_samples([path]))
        for pid, how in verdict.get("own", {}).get("kfd_pids", {}).items():
            if str(how).startswith("placement:"):
                ranks.add(str(pid))
            elif str(how).startswith("placement-satellite"):
                satellites.add(str(pid))
    return ranks, satellites - ranks


def auto_own_kfd(paths):
    """OWN_KFD_AUTO_RULE: (own, satellites, {path: 'placement' | 'all'}) over the --samples files `paths`."""
    import os
    own, satellites, how = set(), set(), {}
    for path in paths:
        if os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(path)), "window.json")):
            ranks, sats = placement_own_kfd([path])
            own |= ranks; satellites |= sats; how[path] = "placement"
        else:
            own |= own_kfd_pids(load_samples([path]), mode="all"); how[path] = "all"
    return own, satellites - own, how


def _in_window(s, t0, t1, utc_bounds):
    """Match a copied UTC endpoint only at the precision recorded by the sampler."""
    t = s["t"]
    if t0 <= t <= t1:
        return True
    if not utc_bounds or t0 > t1:
        return False
    edge = utc_bounds[0] if t < t0 else utc_bounds[1]
    if s.get("utc") != edge:
        return False
    if s.get("kind") == "sample" and t == round(t, 3):
        # gpu-sample rounds t and UTC independently. At a half millisecond either neighbor is valid.
        bound = t0 if t < t0 else t1
        return abs(round(t * 1e6) - round(bound * 1e6)) <= 500
    return _utc(t) == edge


def own_seen(samples, t0, t1, own, utc_bounds=None):
    """Whether any sample in [t0, t1] holds a KFD row of a PID in `own` (EVICTION_REFUSAL_RULE)."""
    return any(_in_window(s, t0, t1, utc_bounds) and any(pid in own and row for pid, row in s.get("kfd", {}).items())
               for s in samples)


def own_kfd_pids(samples, tolerance=0.05, mode="drm-vram"):
    """KFD host PIDs of the measured server: a KFD PID whose largest VRAM on a GPU is within `tolerance`
    (relative) of the DRM VRAM of an own process with /dev/kfd open and >= 1 MiB DRM VRAM, in any sample
    (gpu_admission.py's first-pass match; the verdict's matching is the authority, this only labels).
    mode "all" (--own-kfd all) takes every KFD PID of the samples as the server's: for windows gpu_admission.py
    judged admissible under placement attribution (no foreign process on the GPUs), where the DRM match fails
    because the server maps peer GPUs' memory (an Iris heap: a rank's DRM VRAM counts the imported buffers,
    477 GB against its KFD process's 287 GB on a 288 GB device)."""
    if mode == "all":
        return {pid for s in samples for pid, row in s.get("kfd", {}).items() if row}
    own = set()
    for s in samples:
        drm = [p.get("drm_vram") or 0 for p in s.get("own", {}).values()
               if p.get("kfd_open") and (p.get("drm_vram") or 0) >= 1 << 20]
        for pid, row in s.get("kfd", {}).items():
            vram = max((g.get("vram") or 0) for g in row.values()) if row else 0
            if vram and any(abs(vram - d) <= tolerance * d for d in drm):
                own.add(pid)
    return own


def evicted_steps(xs, own):
    """The one walk of the KFD per-process evicted_ms counters (memory.evicted_ms[pid][gpu], read by the sampler):
    per pair of consecutive samples (previous sample, sample, {gpu: growth summed over the own PIDs}). A (PID, GPU)
    first seen adds nothing until its second sample; a counter that falls (a new process under the PID) adds
    nothing for that interval."""
    prev, prev_s = {}, None
    for s in xs:
        ev = s.get("memory", {}).get("evicted_ms", {})
        cur = {(pid, g): v or 0 for pid, row in ev.items() if pid in own for g, v in row.items()}
        if prev_s is not None:
            ms = {}
            for k, v in cur.items():
                if k in prev and v > prev[k]:
                    ms[k[1]] = ms.get(k[1], 0) + v - prev[k]
            yield prev_s, s, ms
        prev, prev_s = cur, s


def evicted_increase(xs, g, own):
    """KFD queue eviction time the server's own KFD processes accumulated on GPU g over the samples xs: the sum
    of the increases of memory.evicted_ms[pid][g] between consecutive samples (evicted_steps), over the own PIDs
    (a PID first seen inside xs adds nothing until its second sample), and the number of sample intervals in
    which it grew. While a process is evicted its queues do not run, so the GPU idles whatever the host submits."""
    total = grew = 0
    for _, _, ms in evicted_steps(xs, own):
        d = ms.get(g, 0)
        total += d
        grew += d > 0
    return total, grew


def window_activity(samples, t0, t1, own, utc_bounds=None):
    """Per GPU over the samples with t0 <= t <= t1: device busy (mean, max, share of samples > 0) and, summed
    over the server's own KFD processes on that GPU, cu_occupancy (mean, max, share of samples > 0), queues
    [min, max] and the SDMA time added (sdma_us delta between the window's first and last sample, and as
    a share of the window's wall time); foreign KFD processes active on the GPU are counted."""
    xs = [s for s in samples if _in_window(s, t0, t1, utc_bounds)]
    out = {"t0_utc": _utc(t0),
           "duration_s": t1 - t0, "n_samples": len(xs), "gpus": {}}
    if not xs:
        return out
    gpus = sorted({g for s in xs for g in s.get("busy", {})}, key=lambda g: int(g))
    for g in gpus:
        busy = [s["busy"].get(g) or 0 for s in xs]
        cu, q, sd, foreign = [], [], [], 0
        for s in xs:
            c = qq = d = 0
            seen = False
            for pid, row in s.get("kfd", {}).items():
                v = row.get(g)
                if v is None:
                    continue
                if pid in own:
                    seen = True
                    c += v.get("cu_occupancy") or 0
                    qq += v.get("queues") or 0
                    d += v.get("sdma_us") or 0
                elif v.get("cu_occupancy"):
                    foreign += 1
            if seen:
                cu.append(c); q.append(qq); sd.append(d)
        span = xs[-1]["t"] - xs[0]["t"]
        ev_ms, ev_n = evicted_increase(xs, g, own)
        row = {"busy_mean": statistics.mean(busy), "busy_max": max(busy),
               "busy_share": sum(1 for b in busy if b > 0) / len(busy), "foreign_active_samples": foreign,
               "evicted_ms_delta": ev_ms, "evicted_samples": ev_n}
        if cu:
            sdma = sd[-1] - sd[0]
            row.update({"cu_occupancy_mean": statistics.mean(cu), "cu_occupancy_max": max(cu),
                        "cu_occupancy_share": sum(1 for c in cu if c > 0) / len(cu),
                        "queues_min": min(q), "queues_max": max(q), "sdma_us_delta": sdma,
                        "sdma_share": sdma / 1e6 / span if span > 0 else None})
        out["gpus"][g] = row
    return out


def window_timeline(samples, t0, t1, own, utc_bounds=None):
    """The samples with t0 <= t <= t1 at which any GPU's (device busy > 0, own cu_occupancy) pair changes, with
    every GPU's pair there: when, inside a stall, each rank went idle or started spinning."""
    out, prev = [], None
    for s in samples:
        if not _in_window(s, t0, t1, utc_bounds):
            continue
        state = {}
        for g in sorted(s.get("busy", {}), key=int):
            cu = [row[g].get("cu_occupancy") or 0 for pid, row in s.get("kfd", {}).items() if pid in own and g in row]
            state[g] = [bool(s["busy"].get(g)), sum(cu) if cu else None]
        if state != prev:
            out.append({"utc": s["utc"], "gpus": state})
            prev = state
    return out


def vram_window(samples, t0, t1, step_gib=0.1, utc_bounds=None):
    """Device VRAM in use (memory.vram_used) per GPU over the samples with t0 <= t <= t1, in GiB: 'vram'
    {gpu: first, min, max, max_utc, last} and 'vram_timeline', the first sample and every sample at which
    a GPU appears or disappears or any GPU's value differs by at least step_gib from its value in the previous
    row, with every GPU's value there (GiB, 3 decimals). Samples without memory.vram_used are skipped."""
    gib = float(1 << 30)
    xs = [s for s in samples if _in_window(s, t0, t1, utc_bounds) and (s.get("memory") or {}).get("vram_used")]
    out = {"vram": {}, "vram_timeline": []}
    if not xs:
        return out
    gpus = sorted({g for s in xs for g in s["memory"]["vram_used"]}, key=int)
    for g in gpus:
        vals = [(s["memory"]["vram_used"][g] / gib, s["utc"]) for s in xs if g in s["memory"]["vram_used"]]
        top = max(vals, key=lambda v: v[0])
        out["vram"][g] = {"first_gib": round(vals[0][0], 3), "min_gib": round(min(v for v, _ in vals), 3),
                          "max_gib": round(top[0], 3), "max_utc": top[1], "last_gib": round(vals[-1][0], 3)}
    prev = None  # {gpu: bytes} of the last row
    for s in xs:
        used = s["memory"]["vram_used"]
        cur = {g: used[g] for g in gpus if g in used}
        if prev is None or cur.keys() != prev.keys() or any(abs(cur[g] - prev[g]) >= step_gib * gib for g in cur):
            out["vram_timeline"].append({"utc": s["utc"], "gib": {g: round(v / gib, 3) for g, v in cur.items()}})
            prev = cur
    return out


def window_state(act, busy_share=0.5):
    """'busy' / 'idle' per GPU (busy when device busy > 0 or own cu_occupancy > 0 in at least `busy_share` of
    the window's samples; 'unobserved' when no own KFD process was seen on it, e.g. the sampler could not
    read that GPU) and a summary over the observed GPUs: all-busy, all-idle or mixed (busy and idle listed)."""
    per = {}
    for g, r in act.get("gpus", {}).items():
        if "cu_occupancy_share" not in r:
            per[g] = "unobserved"
            continue
        share = max(r["busy_share"], r["cu_occupancy_share"])
        per[g] = "busy" if share >= busy_share else "idle"
    busy = [g for g, v in per.items() if v == "busy"]
    idle = [g for g, v in per.items() if v == "idle"]
    if not busy and not idle:
        return {"state": "no-samples", "busy_gpus": [], "idle_gpus": [], "per_gpu": per}
    state = "all-busy" if not idle else "all-idle" if not busy else "mixed"
    return {"state": state, "busy_gpus": busy, "idle_gpus": idle, "per_gpu": per}


def activity_windows(samples, specs, margin_s=0.0, own_mode="drm-vram", own=None, satellites=None, auto=None):
    """Windows (LABEL, "START_UTC,END_UTC") of GPU activity (e.g. a stall a server log shows as a gap between
    two lines): per window, window_activity and window_state
    from START + margin to END - margin and window_timeline over [START, END]; plus 'observed', the state of
    every GPU over all samples, so a GPU no own KFD process was seen on is reported 'unobserved'. ``own`` (with
    ``satellites``, listed apart): own KFD PIDs given by the caller (--own-kfd placement or auto) instead of
    own_kfd_pids; ``auto``: auto_own_kfd's attribution per samples file."""
    if own is None:
        own = own_kfd_pids(samples, mode=own_mode)
    out = {"own_kfd_pids": sorted(own), "own_kfd_mode": own_mode, "windows": []}
    if satellites is not None:
        out["own_kfd_satellites"] = sorted(satellites)
        out["own_kfd_rule"] = OWN_KFD_PLACEMENT_RULE
    if auto is not None:
        out["own_kfd_auto"] = auto
        out["own_kfd_rule"] = OWN_KFD_AUTO_RULE + (("; " + OWN_KFD_PLACEMENT_RULE) if "placement" in auto.values()
                                                   else "")
    if samples:
        whole = window_activity(samples, samples[0]["t"], samples[-1]["t"], own)
        out["observed"] = {**whole, **window_state(whole, busy_share=0.0)}
    for label, spec in specs:
        bounds = tuple(x.strip() for x in spec.split(","))
        a, b = map(parse_iso, bounds)
        act = window_activity(samples, a + margin_s, max(a + margin_s, b - margin_s), own,
                              utc_bounds=None if margin_s else bounds)
        out["windows"].append({"label": label, "start_utc": bounds[0], "end_utc": bounds[1],
                               **act, **window_state(act), "timeline": window_timeline(samples, a, b, own, bounds)})
    return out


def load_cache_listing(paths):
    """Cache listings written by `find DIR -type f -printf '%T@ %s %p\\n'` (mtime epoch, bytes, path), merged."""
    rows = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split(" ", 2)
                if len(parts) == 3:
                    rows[parts[2]] = (float(parts[0]), int(parts[1]), parts[2])
    return sorted(rows.values())


def cache_writes(listing, t0, t1):
    """Files of a Triton-style cache (DIR/HASH/NAME.EXT) modified in [t0, t1], grouped per (HASH, kernel NAME):
    first and last mtime, their span (the compile from the .source write to the binary), the .source bytes and
    the files written (__grp__ index files left out). A compile inside a stall names the kernel the stall waits on."""
    groups = {}
    for t, size, path in listing:
        if not t0 <= t <= t1:
            continue
        parts = path.split("/")
        name = parts[-1]
        if name.startswith("__grp__") or len(parts) < 2:
            continue
        g = groups.setdefault((parts[-2], name.split(".")[0]), {"hash_dir": parts[-2], "kernel": name.split(".")[0],
                                                                 "first": t, "last": t, "source_bytes": None, "files": []})
        g["first"], g["last"] = min(g["first"], t), max(g["last"], t)
        g["files"].append(name)
        if name.endswith(".source"):
            g["source_bytes"] = size
    out = []
    for g in sorted(groups.values(), key=lambda x: x["first"]):
        out.append({**g, "span_s": g["last"] - g["first"],
                    "first_utc": _utc(g["first"]), "last_utc": _utc(g["last"])})
    return out


def eviction_intervals(samples, t0, t1, own, utc_bounds=None):
    """The sample intervals ending in [t0, t1] in which an own KFD process's memory.evicted_ms grew: per interval
    t_prev, t (epoch s), utc (of the ending sample), ms {gpu: growth summed over own PIDs, evicted_steps} and
    vram {gpu: bytes, the larger memory.vram_used of the two samples}."""
    out = []
    for prev_s, s, ms in evicted_steps(samples, own):
        if ms and _in_window(s, t0, t1, utc_bounds):
            a = (prev_s.get("memory") or {}).get("vram_used") or {}
            b = (s.get("memory") or {}).get("vram_used") or {}
            vram = {g: max(a.get(g) or 0, b.get(g) or 0) for g in set(a) | set(b)}
            out.append({"t_prev": prev_s["t"], "t": s["t"], "utc": s["utc"], "ms": ms, "vram": vram})
    return out


def vram_full_bytes(samples, full_gib=None, below_max_gib=0.5):
    """The device VRAM in use (bytes) from which an eviction counts as 'vram-full': full_gib GiB when given, else
    below_max_gib GiB under the largest memory.vram_used of any GPU in the samples (the device total as reached)."""
    if full_gib is not None:
        return int(full_gib * (1 << 30))
    top = max((v or 0 for s in samples for v in ((s.get("memory") or {}).get("vram_used") or {}).values()), default=0)
    return int(top - below_max_gib * (1 << 30))


def eviction_episodes(intervals, join_s=1.0, co_gpus=4, full_bytes=None):
    """Eviction intervals joined into episodes (an interval starting within join_s of the previous one's end
    continues it), each with start/end utc, span_s, gpus (the GPUs whose counter grew), ms per GPU, n_gpus and,
    per GPU, a class: 'vram-full' when that GPU's device VRAM in use reached full_bytes in an interval it grew
    in (TTM moving buffer objects out of a full VRAM evicts the owner's queues), else 'co-evicted' when at
    least co_gpus GPUs grew in the episode (one host-side cause hitting several processes at once: userptr
    invalidation by host memory management), else 'single'."""
    eps = []
    for iv in intervals:
        if eps and iv["t_prev"] - eps[-1]["_t1"] <= join_s:
            e = eps[-1]
        else:
            e = {"_t0": iv["t_prev"], "_t1": iv["t"], "ms": {}, "_full": set()}
            eps.append(e)
        e["_t1"] = iv["t"]
        for g, v in iv["ms"].items():
            e["ms"][g] = e["ms"].get(g, 0) + v
            if full_bytes is not None and (iv["vram"].get(g) or 0) >= full_bytes:
                e["_full"].add(g)
    out = []
    for e in eps:
        gpus = sorted(e["ms"], key=int)
        cls = {g: "vram-full" if g in e["_full"] else "co-evicted" if len(gpus) >= co_gpus else "single" for g in gpus}
        out.append({"start_utc": _utc(e["_t0"]), "end_utc": _utc(e["_t1"]), "t0": e["_t0"], "t1": e["_t1"],
                    "span_s": e["_t1"] - e["_t0"], "gpus": gpus, "n_gpus": len(gpus),
                    "ms": {g: e["ms"][g] for g in gpus}, "class": cls})
    return out


def eviction_summary(episodes, gpus):
    """Per GPU the evicted ms by class, and the episodes counted by their GPU set (e.g. '4,5,6,7': the GPUs that
    lose their queues together), with the ms they cost summed over those GPUs."""
    by_class = {g: {"vram-full": 0, "co-evicted": 0, "single": 0} for g in gpus}
    sets = {}
    for e in episodes:
        for g, v in e["ms"].items():
            by_class.setdefault(g, {"vram-full": 0, "co-evicted": 0, "single": 0})[e["class"][g]] += v
        key = ",".join(e["gpus"])
        row = sets.setdefault(key, {"episodes": 0, "ms": 0})
        row["episodes"] += 1
        row["ms"] += sum(e["ms"].values())
    return {"ms_by_class": by_class,
            "gpu_sets": dict(sorted(sets.items(), key=lambda kv: -kv[1]["ms"]))}


def eviction_bins(samples, intervals, t0, t1, bin_s, full_bytes, utc_bounds=None):
    """Per bin of bin_s seconds from t0: per GPU the evicted ms (each interval's growth credited to the bin of its
    ending sample), the device VRAM in use (max GiB), the samples at or above full_bytes and the GTT in use (max
    GiB, memory.gtt_used: buffer objects TTM moved out of VRAM land there)."""
    gib = float(1 << 30)
    n = max(1, int((t1 - t0) // bin_s) + (1 if (t1 - t0) % bin_s else 0))
    bins = [{"start_utc": _utc(t0 + k * bin_s), "evicted_ms": {}, "vram_max_gib": {}, "full_samples": {},
             "gtt_max_gib": {}} for k in range(n)]

    def bin_index(t):
        # A start sample can lie just before t0 in raw seconds.
        return max(0, min(n - 1, int((t - t0) // bin_s)))

    for iv in intervals:
        k = bin_index(iv["t"])
        for g, v in iv["ms"].items():
            bins[k]["evicted_ms"][g] = bins[k]["evicted_ms"].get(g, 0) + v
    for s in samples:
        if not _in_window(s, t0, t1, utc_bounds):
            continue
        k = bin_index(s["t"])
        for g, v in ((s.get("memory") or {}).get("vram_used") or {}).items():
            b = bins[k]
            b["vram_max_gib"][g] = round(max(b["vram_max_gib"].get(g, 0), v / gib), 2)
            b["full_samples"][g] = b["full_samples"].get(g, 0) + (v >= full_bytes)
        for g, v in ((s.get("memory") or {}).get("gtt_used") or {}).items():
            b = bins[k]
            b["gtt_max_gib"][g] = round(max(b["gtt_max_gib"].get(g, 0), v / gib), 2)
    return bins


VRAM_DROP_GIB = 5.0


def vram_full_onset(samples, t0, t1, full_bytes, drop_gib=VRAM_DROP_GIB, utc_bounds=None):
    """Per GPU over the samples in [t0, t1]: first_full_utc and first_full_s (the first sample whose device VRAM in
    use is at or above full_bytes, and its seconds from t0; None when none is), and vram_drops / vram_drop_gib (the
    sample-to-sample falls of at least drop_gib GiB and the GiB they sum to: a caching allocator returns its
    cached segments only on an empty_cache, its own after a failed device allocation included, so on a server that
    never calls it each drop is such a release)."""
    gib = float(1 << 30)
    first, drops, dropped, prev = {}, {}, {}, {}
    for s in samples:
        if not _in_window(s, t0, t1, utc_bounds):
            continue
        for g, v in ((s.get("memory") or {}).get("vram_used") or {}).items():
            v = v or 0
            if g not in first and v >= full_bytes:
                first[g] = s["t"]
            if g in prev and prev[g] - v >= drop_gib * gib:
                drops[g] = drops.get(g, 0) + 1
                dropped[g] = dropped.get(g, 0.0) + (prev[g] - v) / gib
            prev[g] = v
    gpus = sorted(prev, key=int)
    return {"first_full_utc": {g: (_utc(first[g]) if g in first else None) for g in gpus},
            "first_full_s": {g: (round(first[g] - t0, 3) if g in first else None) for g in gpus},
            "vram_drop_min_gib": drop_gib,
            "vram_drops": {g: drops.get(g, 0) for g in gpus},
            "vram_drop_gib": {g: round(dropped.get(g, 0.0), 1) for g in gpus}}


def load_stalls(path, merge_s=0.0):
    """Stalls from batch_log.py line-gaps --out-json (a list of gaps, or {"gaps": [...], ...}): every rank's gap
    joined with the gaps it overlaps (within merge_s) into one stall [start, end] with the ranks it covers."""
    with open(path) as fh:
        data = json.load(fh)
    gaps = data["gaps"] if isinstance(data, dict) else data
    spans = sorted((parse_iso(g["from_utc"]), parse_iso(g["to_utc"]), g.get("rank")) for g in gaps)
    out = []
    for a, b, r in spans:
        if out and a <= out[-1]["t1"] + merge_s:
            out[-1]["t1"] = max(out[-1]["t1"], b)
            out[-1]["ranks"].add(r)
        else:
            out.append({"t0": a, "t1": b, "ranks": {r}})
    return out


def _overlap_share(iv, a, b):
    span = iv["t"] - iv["t_prev"]
    if span <= 0:
        return 1.0 if a <= iv["t"] <= b else 0.0
    return max(0.0, min(iv["t"], b) - max(iv["t_prev"], a)) / span


def stall_evictions(stalls, intervals, episodes, lead_s=10.0, gpus=()):
    """Each stall against the eviction intervals: per GPU the evicted ms inside [start, end] and in the lead_s
    seconds before it, cut at the previous stall's end (an interval's growth split by its overlap), the classes of the episodes overlapping it,
    and whether the first eviction of the stall's episodes began before the stall (leads) or after (follows).
    Summary: per GPU the evicted ms inside stalls, in the leads, and elsewhere, and the stalls with >= 100 ms of
    eviction on some GPU inside them."""
    rows, prev_end = [], None
    for st in sorted(stalls, key=lambda x: x["t0"]):
        a, b = st["t0"], st["t1"]
        la = a - lead_s if prev_end is None else max(a - lead_s, prev_end)  # a lead never reaches into the stall before
        prev_end = b
        inside, lead = {}, {}
        for iv in intervals:
            fi, fl = _overlap_share(iv, a, b), _overlap_share(iv, la, a)
            for g, v in iv["ms"].items():
                if fi:
                    inside[g] = inside.get(g, 0) + v * fi
                if fl:
                    lead[g] = lead.get(g, 0) + v * fl
        eps = [e for e in episodes if e["t1"] > a - lead_s and e["t0"] < b]
        first = min((e["t0"] for e in eps), default=None)
        rows.append({"start_utc": _utc(a), "end_utc": _utc(b), "span_s": round(b - a, 3), "ranks": len(st["ranks"]),
                     "evicted_ms": {g: round(v) for g, v in sorted(inside.items(), key=lambda kv: int(kv[0]))},
                     "lead_evicted_ms": {g: round(v) for g, v in sorted(lead.items(), key=lambda kv: int(kv[0]))},
                     "episode_gpus": sorted({g for e in eps for g in e["gpus"]}, key=int),
                     "classes": sorted({c for e in eps for c in e["class"].values()}),
                     "first_eviction_vs_start_s": None if first is None else round(first - a, 3)})
    total = {g: 0.0 for g in gpus}
    for iv in intervals:
        for g, v in iv["ms"].items():
            total[g] = total.get(g, 0.0) + v
    ins = {g: sum(r["evicted_ms"].get(g, 0) for r in rows) for g in total}
    lead = {g: sum(r["lead_evicted_ms"].get(g, 0) for r in rows) for g in total}
    summary = {"stalls": len(rows), "stall_s": round(sum(r["span_s"] for r in rows), 3),
               "stalls_with_eviction": sum(1 for r in rows if max(r["evicted_ms"].values(), default=0) >= 100),
               "evicted_ms": {g: round(v) for g, v in total.items()},
               "inside_stalls_ms": {g: round(v) for g, v in ins.items()},
               "in_leads_ms": {g: round(v) for g, v in lead.items()},
               "elsewhere_ms": {g: round(total[g] - ins[g] - lead[g]) for g in total}}
    firsts = sorted(r["first_eviction_vs_start_s"] for r in rows if r["first_eviction_vs_start_s"] is not None)
    summary["first_eviction_vs_start_s"] = {
        "before_start": sum(1 for x in firsts if x < 0), "at_or_after_start": sum(1 for x in firsts if x >= 0),
        "none": len(rows) - len(firsts), "median": firsts[len(firsts) // 2] if firsts else None,
        "min": firsts[0] if firsts else None, "max": firsts[-1] if firsts else None}
    return {"stalls": rows, "summary": summary}


HOST_GAUGES = ("MemFree", "MemAvailable", "FilePages")


def load_host_mem(paths):
    """Host memory samples, merged by time: blocks that start with a `=== <UTC>` line, each followed by lines of
    /proc/meminfo (`MemFree:  123 kB`), /sys/devices/system/node/nodeN/meminfo (`Node 0 MemFree:  123 kB`, key
    node0.MemFree), /proc/vmstat (`compact_stall 12`), or board/gpu-job.sh's lease-status-during.txt
    (`numa_memfree_kb node0=1 node1=2`, `numa_filepages_kb node0=3`, `meminfo_kb MemFree=4 MemAvailable=5`,
    `vmstat compact_stall=1 pgscan_kswapd=2`); in a
    block of that file the lines after its `vmstat` line (`gpu-lease status`) are skipped, and so are other lines.
    Returns [(t, {key: int})] sorted by t, values as written (kB for the gauges)."""
    rows = {}
    for path in paths:
        cur, lease_status = None, False
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
            for line in f:
                w = line.split()
                if not w:
                    continue
                if w[0] == "===" and len(w) >= 2:
                    try:
                        cur = rows.setdefault(parse_iso(w[1]), {})
                    except ValueError:
                        cur = None
                    lease_status = False
                    continue
                if cur is None or lease_status:
                    continue
                if w[0] == "meminfo_kb":
                    for kv in w[1:]:
                        k, _, v = kv.partition("=")
                        if v.isdigit():
                            cur[k] = int(v)
                elif w[0] in ("numa_memfree_kb", "numa_filepages_kb"):
                    name = "MemFree" if w[0] == "numa_memfree_kb" else "FilePages"
                    for kv in w[1:]:
                        k, _, v = kv.partition("=")
                        if k.startswith("node") and v.isdigit():
                            cur[f"{k}.{name}"] = int(v)
                elif w[0] == "vmstat":
                    for kv in w[1:]:
                        k, _, v = kv.partition("=")
                        if v.isdigit():
                            cur[k] = int(v)
                    lease_status = True  # gpu-job.sh writes `gpu-lease status` after it: not host counters
                elif w[0] == "Node" and len(w) >= 4 and w[1].isdigit() and w[2].endswith(":") and w[3].isdigit():
                    cur[f"node{w[1]}.{w[2][:-1]}"] = int(w[3])
                elif len(w) >= 2 and w[1].isdigit() and (w[0].endswith(":") or len(w) == 2):
                    cur[w[0].rstrip(":")] = int(w[1])
    return sorted(rows.items())


def _host_gauge(key):
    return key.rsplit(".", 1)[-1] in HOST_GAUGES


def _host_series(rows):
    """{key: ([t], [value])} over the host samples that carry the key: two sources sampled apart (a 5 s sampler and
    gpu-job.sh's) each keep their own series, so a key one source lacks never pairs a sample of the other."""
    out = {}
    for t, r in rows:
        for k, v in r.items():
            ts, vs = out.setdefault(k, ([], []))
            ts.append(t)
            vs.append(v)
    return out


def host_span(rows, a, b):
    """The host counters over [a, b], per key from the last sample carrying it at or before a (else its first) to its
    first at or after b (else its last): per counter the increase (delta) and per gauge (MemFree, MemAvailable,
    FilePages, also per NUMA node) the minimum over those samples in GiB (min_gib); from_utc/to_utc/span_s are the
    widest bracket over the keys. None without samples."""
    if not rows:
        return None
    delta, gmin, lo, hi = {}, {}, None, None
    for k, (ts, vs) in sorted(_host_series(rows).items()):
        i = max((n for n, t in enumerate(ts) if t <= a), default=0)
        j = max(i, min((n for n, t in enumerate(ts) if t >= b), default=len(ts) - 1))
        lo = ts[i] if lo is None else min(lo, ts[i])
        hi = ts[j] if hi is None else max(hi, ts[j])
        if _host_gauge(k):
            gmin[k] = min(vs[i:j + 1])
        else:
            delta[k] = vs[j] - vs[i]
    return {"from_utc": _utc(lo), "to_utc": _utc(hi), "span_s": round(hi - lo, 3), "delta": delta,
            "min_gib": {k: round(v / (1 << 20), 2) for k, v in sorted(gmin.items())}}


def host_split(rows, episodes, t0, t1, lead_s=10.0):
    """Per host counter, its increase over the intervals between consecutive samples carrying it inside [t0, t1]
    that overlap an eviction episode or the lead_s seconds before it ('episodes') against the other intervals
    ('elsewhere'), with the seconds each covers (over the counter's own samples) and the rates per second: whether
    a counter moves with the evictions. episode_s/elsewhere_s are those of the most sampled counter."""
    spans = [(e["t0"] - lead_s, e["t1"]) for e in episodes]
    counters, top = {}, (0, 0.0, 0.0)
    for k, (ts, vs) in sorted(_host_series(rows).items()):
        if _host_gauge(k):
            continue
        d, sec, n = {"episodes": 0, "elsewhere": 0}, {"episodes": 0.0, "elsewhere": 0.0}, 0
        for ta, tb, va, vb in zip(ts, ts[1:], vs, vs[1:]):
            if tb <= t0 or ta >= t1:
                continue
            side = "episodes" if any(ta < b and tb > a for a, b in spans) else "elsewhere"
            d[side] += vb - va
            sec[side] += tb - ta
            n += 1
        if n > top[0]:
            top = (n, sec["episodes"], sec["elsewhere"])
        counters[k] = {"episodes": d["episodes"], "elsewhere": d["elsewhere"],
                       "episodes_per_s": round(d["episodes"] / sec["episodes"], 4) if sec["episodes"] else None,
                       "elsewhere_per_s": round(d["elsewhere"] / sec["elsewhere"], 4) if sec["elsewhere"] else None}
    return {"lead_s": lead_s, "episode_s": round(top[1], 3), "elsewhere_s": round(top[2], 3), "counters": counters}


def eviction_report(samples, t0, t1, own, bin_s=300.0, full_bytes=None, co_gpus=4, join_s=1.0,
                    stalls=None, lead_s=10.0, host=None, host_lead_s=10.0, utc_bounds=None):
    """--eviction-timeline for one window [t0, t1]: the eviction intervals' episodes with their classes, the
    per-GPU summary by class and by GPU set, bins of bin_s seconds and, given stalls, the stall table; given host
    memory samples (load_host_mem), each episode's host counters over it and the host_lead_s s before it, each
    bin's, and the summary's host split (host_split)."""
    ivs = eviction_intervals(samples, t0, t1, own, utc_bounds)
    eps = eviction_episodes(ivs, join_s, co_gpus, full_bytes)
    if host:
        for e in eps:
            e["host"] = host_span(host, e["t0"] - host_lead_s, e["t1"])
    gpus = sorted({g for s in samples for g in s.get("busy", {})}, key=int)
    out = {"vram_full_gib": round(full_bytes / (1 << 30), 3), "co_gpus": co_gpus, "join_s": join_s, "bin_s": bin_s,
           "episodes": [{k: v for k, v in e.items() if k not in ("t0", "t1")} for e in eps],
           "summary": eviction_summary(eps, gpus),
           "bins": eviction_bins(samples, ivs, t0, t1, bin_s, full_bytes, utc_bounds)}
    for key, src in (("full_samples", "full_samples"), ("vram_max_gib", "vram_max_gib"), ("gtt_max_gib", "gtt_max_gib")):
        agg = {}
        for b in out["bins"]:
            for g, v in b[src].items():
                agg[g] = agg.get(g, 0) + v if key == "full_samples" else max(agg.get(g, 0), v)
        out["summary"][key] = dict(sorted(agg.items(), key=lambda kv: int(kv[0])))
    out["summary"].update(vram_full_onset(samples, t0, t1, full_bytes, utc_bounds=utc_bounds))
    if host:
        for k, b in enumerate(out["bins"]):
            b["host"] = host_span(host, t0 + k * bin_s, min(t1, t0 + (k + 1) * bin_s))
        out["summary"]["host"] = host_split(host, eps, t0, t1, host_lead_s)
    if stalls is not None:
        sel = [s for s in stalls if t0 <= s["t0"] and s["t1"] <= t1]  # both lines of a gap in the window
        out["stall_table"] = stall_evictions(sel, ivs, eps, lead_s, gpus)
        for b in out["bins"]:
            b["stalls"], b["stall_s"] = 0, 0.0
        for st in sel:
            b = out["bins"][min(len(out["bins"]) - 1, int((st["t0"] - t0) // bin_s))]
            b["stalls"] += 1
            b["stall_s"] = round(b["stall_s"] + st["t1"] - st["t0"], 3)
    return out


def join_log_pressure(bins, pressure):
    """Add to each bin, in order, the k-th window of tokenspeed/serving/batch_log.py pressure --json (run with one
    window per bin, the same bounds): the mean over DP ranks of the running and queue medians, the KV active share
    median, the decode-line share of the rank's batch lines, and the ranks' Prefill/Mix/Decode lines."""
    names = list(pressure)
    if len(names) != len(bins):
        raise ValueError(f"--log-pressure has {len(names)} windows for {len(bins)} bins")
    for b, name in zip(bins, names):
        ranks = list(pressure[name]["ranks"].values())
        if not ranks:
            continue
        mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
        lines = {k: sum(r["lines"][k] for r in ranks) for k in ("Prefill", "Mix", "Decode")}
        b["log"] = {"window": name, "running_median": mean([r["running"]["median"] for r in ranks
                                                             if r["running"]["median"] is not None]),
                    "queue_median": mean([r["queue"]["median"] for r in ranks if r["queue"]["median"] is not None]),
                    "kv_active_share_median": mean([r["kv"]["active_share_median"] for r in ranks
                                                    if r["kv"].get("active_share_median") is not None]),
                    "decode_line_share": round(lines["Decode"] / max(1, sum(lines.values())), 4), "lines": lines}
    return bins


def eviction_lines(label, rep, top=12):
    """stdout lines of an eviction report: by class, by GPU set, bins, the largest episodes, the stall summary."""
    out = [f"{label} evictions (vram-full >= {rep['vram_full_gib']:.2f} GiB, co-evicted >= {rep['co_gpus']} GPUs)"]
    for g, c in rep["summary"]["ms_by_class"].items():
        out.append(f"   g{g}: vram-full {c['vram-full'] / 1000:.1f}s co-evicted {c['co-evicted'] / 1000:.1f}s "
                   f"single {c['single'] / 1000:.1f}s")
    sm = rep["summary"]
    out.append("   window: samples at full " + " ".join(f"g{g}={v}" for g, v in sm["full_samples"].items()) +
               " | vram max " + " ".join(f"{v:.1f}" for v in sm["vram_max_gib"].values()) +
               " | gtt max " + " ".join(f"{v:.1f}" for v in sm["gtt_max_gib"].values()))
    out.append("   window: first at full " + " ".join(
        f"g{g}={'-' if s is None else f'{s:.1f}s'}" for g, s in sm["first_full_s"].items()) +
        f" | VRAM drops >= {sm['vram_drop_min_gib']:.0f} GiB " +
        " ".join(f"g{g}={n}/{sm['vram_drop_gib'][g]:.0f}GiB" for g, n in sm["vram_drops"].items()))
    for key, row in list(rep["summary"]["gpu_sets"].items())[:top]:
        out.append(f"   set {key}: {row['episodes']} episodes {row['ms'] / 1000:.1f} GPU-s")
    for b in rep["bins"]:
        out.append(f"   bin {b['start_utc'][11:19]} ev_s " + " ".join(f"{b['evicted_ms'].get(g, 0) / 1000:.1f}"
                   for g in sorted(b["vram_max_gib"], key=int)) + " | vram_max " +
                   " ".join(f"{v:.1f}" for _, v in sorted(b["vram_max_gib"].items(), key=lambda kv: int(kv[0]))) +
                   " | full " + " ".join(str(v) for _, v in sorted(b["full_samples"].items(), key=lambda kv: int(kv[0]))) +
                   " | gtt_max " + " ".join(f"{v:.1f}" for _, v in sorted(b["gtt_max_gib"].items(), key=lambda kv: int(kv[0]))) +
                   (f" | stalls {b['stalls']} {b['stall_s']:.1f}s" if "stalls" in b else "") +
                   (f" | running {b['log']['running_median']} queue {b['log']['queue_median']} kv "
                    f"{b['log']['kv_active_share_median']} decode-lines {b['log']['decode_line_share']}" if "log" in b else ""))
    hs = rep["summary"].get("host")
    moving = [k for k, c in hs["counters"].items() if c["episodes"] or c["elsewhere"]] if hs else []

    def host_cells(h):
        if not h:
            return ""
        d = " ".join(f"{k}={h['delta'][k]}" for k in moving if h["delta"].get(k))
        g = " ".join(f"{k}={v:.1f}" for k, v in h["min_gib"].items())
        return f" | host {h['from_utc'][11:19]}-{h['to_utc'][11:19]} {d or 'no counter moved'} | min GiB {g}"
    if hs:
        for b in rep["bins"]:
            out.append(f"   host bin {b['start_utc'][11:19]}{host_cells(b.get('host'))}")
    for e in sorted(rep["episodes"], key=lambda e: -sum(e["ms"].values()))[:top]:
        out.append(f"   episode {e['start_utc'][11:23]} {e['span_s']:.1f}s gpus {','.join(e['gpus'])} " +
                   " ".join(f"g{g}={v / 1000:.2f}s/{e['class'][g]}" for g, v in e["ms"].items()) +
                   host_cells(e.get("host")))
    if hs:
        out.append(f"   host split (episodes with {hs['lead_s']:.0f} s lead: {hs['episode_s']:.0f} s, elsewhere "
                   f"{hs['elsewhere_s']:.0f} s): " + ("; ".join(
                       f"{k} {c['episodes']} ({c['episodes_per_s']}/s) vs {c['elsewhere']} ({c['elsewhere_per_s']}/s)"
                       for k, c in hs["counters"].items() if k in moving) or "no counter moved"))
    st = rep.get("stall_table")
    if st:
        s = st["summary"]
        out.append(f"   stalls {s['stalls']} ({s['stall_s']:.1f}s), with >= 0.1 s eviction inside: {s['stalls_with_eviction']}")
        f = s["first_eviction_vs_start_s"]
        out.append(f"   first eviction vs stall start: before {f['before_start']} at/after {f['at_or_after_start']} "
                   f"none {f['none']} median {f['median']} s [min {f['min']}, max {f['max']}]")
        for name in ("evicted_ms", "inside_stalls_ms", "in_leads_ms", "elsewhere_ms"):
            out.append(f"   {name} " + " ".join(f"g{g}={v / 1000:.1f}s" for g, v in s[name].items()))
        for r in st["stalls"]:
            out.append(f"   stall {r['start_utc'][11:23]} {r['span_s']:.2f}s ev " +
                       " ".join(f"{r['evicted_ms'].get(g, 0) / 1000:.1f}" for g in s["evicted_ms"]) + " lead " +
                       " ".join(f"{r['lead_evicted_ms'].get(g, 0) / 1000:.1f}" for g in s["evicted_ms"]) +
                       f" classes {','.join(r['classes']) or '-'} first {r['first_eviction_vs_start_s']}")
    return out


def activity_window_lines(res):
    """One stdout line per --window and one for 'observed'."""
    def cells(v):
        return " ".join(f"g{g}:busy={r['busy_share']:.2f}/cu={r.get('cu_occupancy_mean', float('nan')):.1f}"
                        f"/sdma={(r.get('sdma_share') or 0):.3f}/evicted={r.get('evicted_ms_delta', 0) / 1000:.1f}s"
                        for g, r in v.get("gpus", {}).items())
    out = []
    if "observed" in res:
        o = res["observed"]
        out.append(f"observed n={o['n_samples']} " + " ".join(f"g{g}:{v}" for g, v in o["per_gpu"].items()))
    for w in res["windows"]:
        out.append(f"{w['label']:<16} {w['duration_s']:6.1f}s n={w['n_samples']:<3} {w['state']:<9} "
                   f"idle={','.join(w['idle_gpus']) or '-'} {cells(w)}")
        for g, v in w.get("vram", {}).items():
            out.append(f"   vram g{g}: first {v['first_gib']:.1f} min {v['min_gib']:.1f} max {v['max_gib']:.1f} "
                       f"(at {v['max_utc'][11:23]}) last {v['last_gib']:.1f} GiB")
        for row in w.get("vram_timeline", []):
            out.append(f"   vram {row['utc'][11:23]} " + " ".join(f"g{g}={x:.1f}" for g, x in row["gib"].items()))
        for c in w.get("cache_writes", []):
            out.append(f"   cache {c['hash_dir'][:8]} {c['kernel']:<34} {c['first_utc'][11:23]} -> {c['last_utc'][11:23]} "
                       f"({c['span_s']:.1f} s) source {c['source_bytes'] if c['source_bytes'] is not None else '-'} B")
    return out


POWER_CSV_RULE = ("power: per window (untrimmed), srt-slurm's GPU power samples (an InferenceX job's "
                  "LOGS/power/samples.csv: timestamp_unix, gpu_index, power_w, gpu_util_pct, temperature_c, one row per "
                  "GPU about every second, from AMD's device metrics exporter: power_w its gpu_power_usage, "
                  "temperature_c its gpu_junction_temperature, gpu_util_pct its gpu_gfx_activity, by the job's "
                  "LOGS/power/manifest.json) with a timestamp in [START, END]: per GPU "
                  "and over all GPUs the rows, power W mean / p50 / p90 / p99 / max, temperature C mean / max and "
                  "utilization mean (nearest-rank percentiles)")


def power_csv_windows(paths, specs):
    """POWER_CSV_RULE over the CSV files and (label, 'START,END') specs."""
    import csv
    rows = []
    for path in paths:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    rows.append((float(r["timestamp_unix"]), str(r["gpu_index"]), float(r["power_w"]),
                                 float(r["temperature_c"]) if r.get("temperature_c") not in (None, "") else None,
                                 float(r["gpu_util_pct"]) if r.get("gpu_util_pct") not in (None, "") else None))
                except (KeyError, ValueError):
                    continue

    def stats(xs):
        p = sorted(x[2] for x in xs)
        q = lambda f: p[min(len(p) - 1, max(0, math.ceil(f * len(p)) - 1))]  # noqa: E731
        tc = [x[3] for x in xs if x[3] is not None]
        ut = [x[4] for x in xs if x[4] is not None]
        return {"rows": len(p), "power_w": {"mean": sum(p) / len(p), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99),
                                            "max": p[-1]},
                "temperature_c": {"mean": sum(tc) / len(tc) if tc else None, "max": max(tc) if tc else None},
                "util_pct_mean": sum(ut) / len(ut) if ut else None}
    out = []
    for label, span in specs:
        a, b = (parse_iso(x) for x in span.split(","))
        sel = [x for x in rows if a <= x[0] <= b]
        w = {"label": label, "start_utc": span.split(",")[0], "end_utc": span.split(",")[1], "rule": POWER_CSV_RULE,
             "all": stats(sel) if sel else None, "gpus": {}}
        for g in sorted({x[1] for x in sel}, key=lambda v: (len(v), v)):
            w["gpus"][g] = stats([x for x in sel if x[1] == g])
        out.append(w)
    return out


def power_lines(windows):
    out = []
    for w in windows:
        x = w["all"]
        if x is None:
            out.append(f"power {w['label']}: no rows")
            continue
        p, t = x["power_w"], x["temperature_c"]
        out.append(f"power {w['label']}: {x['rows']} rows, W mean {p['mean']:.0f} p50 {p['p50']:.0f} p90 {p['p90']:.0f} "
                   f"p99 {p['p99']:.0f} max {p['max']:.0f}; temperature C mean {t['mean']:.1f} max {t['max']:.0f}; "
                   f"util mean {x['util_pct_mean']:.1f} %; per GPU W mean "
                   + " ".join(f"{g}:{v['power_w']['mean']:.0f}" for g, v in w["gpus"].items()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="append", default=[], metavar="SAMPLES_JSONL",
                    help="gpu_admission.py samples.jsonl (repeatable; required unless --power-csv)")
    ap.add_argument("--power-csv", action="append", default=[], metavar="SAMPLES_CSV",
                    help="srt-slurm GPU power samples (an InferenceX job's LOGS/power/samples.csv, repeatable): each "
                         "window's power, temperature and utilization (POWER_CSV_RULE); alone, without --samples, "
                         "only these")
    ap.add_argument("--window", action="append", required=True, metavar="LABEL=START_UTC,END_UTC")
    ap.add_argument("--margin", type=float, default=1.0, help="seconds trimmed from each end of a window (default 1)")
    ap.add_argument("--own-kfd", choices=OWN_KFD_MODES, default="auto",
                    help="which KFD processes are the server's: auto (default; per samples file placement where a "
                         "window.json is beside it, else all: OWN_KFD_AUTO_RULE), drm-vram (within 5 %% of an own "
                         "process's DRM VRAM; the default before auto, which finds no rank of a TokenSpeed DEP8 "
                         "server) or all (every KFD process sampled: an admissible placement window, when the "
                         "server maps peer GPUs' memory and its DRM VRAM exceeds the device, e.g. an Iris heap) or "
                         "placement (gpu_admission.py's placement attribution of each samples file's window, its "
                         "window.json beside it: the ranks alone on their GPUs, satellites listed apart). With "
                         "--eviction-timeline a window with no own KFD process gets no eviction report "
                         "(EVICTION_REFUSAL_RULE)")
    ap.add_argument("--cache-listing", action="append", default=[], metavar="LISTING",
                    help="Triton cache listing (find DIR -type f -printf '%%T@ %%s %%p\\n', repeatable)")
    ap.add_argument("--vram-timeline", nargs="?", type=float, const=0.1, default=None, metavar="GIB",
                    help="add each window's device VRAM in use per GPU (memory.vram_used) and the samples where it "
                         "moved by at least GIB GiB (default 0.1)")
    ap.add_argument("--eviction-timeline", nargs="?", type=float, const=300.0, default=None, metavar="BIN_S",
                    help="add each window's KFD eviction episodes (classed vram-full / co-evicted / single), the "
                         "per-GPU seconds by class and by GPU set, and bins of BIN_S seconds (default 300) of "
                         "evicted seconds and device VRAM per GPU")
    ap.add_argument("--vram-full-gib", type=float, metavar="GIB",
                    help="--eviction-timeline: device VRAM in use that counts as full (default: 0.5 GiB under the "
                         "largest memory.vram_used in the samples)")
    ap.add_argument("--co-evict-gpus", type=int, default=4, metavar="N",
                    help="--eviction-timeline: GPUs evicted in one episode that make it co-evicted (default 4)")
    ap.add_argument("--stalls", metavar="LINE_GAPS_JSON",
                    help="--eviction-timeline: batch_log.py line-gaps --out-json of the server log; adds the stall "
                         "table (evicted ms per GPU inside each stall and in the --stall-lead seconds before it)")
    ap.add_argument("--stall-lead", type=float, default=10.0, metavar="S")
    ap.add_argument("--log-pressure", action="append", default=[], metavar="LABEL=PRESSURE_JSON",
                    help="--eviction-timeline: batch_log.py pressure --json run with one window per bin of window "
                         "LABEL (repeatable); adds the running and queue medians, KV active share and decode-line "
                         "share to each bin")
    ap.add_argument("--host-mem", action="append", default=[], metavar="HOSTMEM",
                    help="--eviction-timeline: host memory samples (repeatable; `=== UTC` blocks of /proc/meminfo, "
                         "node*/meminfo and /proc/vmstat lines, or board/gpu-job.sh's lease-status-during.txt); adds "
                         "each episode's and bin's counter increases and minimum free memory, and the counters' "
                         "rates in episodes against elsewhere")
    ap.add_argument("--host-lead", type=float, default=10.0, metavar="S",
                    help="--host-mem: seconds before an episode counted with it (default 10)")
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    if not a.samples and not a.power_csv:
        ap.error("give --samples (or --power-csv)")
    if a.power_csv and not a.samples:
        specs = []
        for w in a.window:
            label, sep, span = w.partition("=")
            if not sep or not label or span.count(",") != 1:
                ap.error(f"--window {w!r}: expected LABEL=START_UTC,END_UTC")
            specs.append((label, span))
        res = {"power": power_csv_windows(a.power_csv, specs)}
        with open(a.out_json, "w") as fh:
            json.dump(res, fh, indent=1)
        print("\n".join(power_lines(res["power"])))
        return 0
    if (a.stalls or a.vram_full_gib is not None or a.log_pressure or a.host_mem) and a.eviction_timeline is None:
        ap.error("--stalls, --vram-full-gib, --log-pressure and --host-mem need --eviction-timeline")
    if a.eviction_timeline is not None and a.eviction_timeline <= 0:
        ap.error("--eviction-timeline BIN_S must be > 0")
    if a.vram_timeline is not None and a.vram_timeline <= 0:
        ap.error("--vram-timeline GIB must be > 0")
    specs = []
    for w in a.window:
        label, sep, span = w.partition("=")
        if not sep or not label or span.count(",") != 1:
            ap.error(f"--window {w!r}: expected LABEL=START_UTC,END_UTC")
        specs.append((label, span))
    samples = load_samples(a.samples)
    own = satellites = auto = None
    if a.own_kfd == "placement":
        try:
            own, satellites = placement_own_kfd(a.samples)
        except ValueError as exc:
            ap.error(str(exc))
    elif a.own_kfd == "auto":
        own, satellites, auto = auto_own_kfd(a.samples)
    res = activity_windows(samples, specs, a.margin, a.own_kfd, own, satellites, auto)
    if a.vram_timeline is not None:
        for w in res["windows"]:
            bounds = w["start_utc"], w["end_utc"]
            start, end = map(parse_iso, bounds)
            w.update(vram_window(samples, start, end, a.vram_timeline, bounds))
    if a.cache_listing:
        listing = load_cache_listing(a.cache_listing)
        for w in res["windows"]:
            w["cache_writes"] = cache_writes(listing, parse_iso(w["start_utc"]), parse_iso(w["end_utc"]))
    extra, refused = [], []
    if a.eviction_timeline is not None:
        own = set(res["own_kfd_pids"])
        full = vram_full_bytes(samples, a.vram_full_gib)
        stalls = load_stalls(a.stalls) if a.stalls else None
        pressure = {}
        for spec in a.log_pressure:
            label, sep, path = spec.partition("=")
            if not sep:
                ap.error(f"--log-pressure {spec!r}: expected LABEL=PRESSURE_JSON")
            if label not in {name for name, _ in specs}:
                ap.error(f"--log-pressure {spec!r}: no --window {label}")
            with open(path) as fh:
                pressure[label] = json.load(fh)
        host = load_host_mem(a.host_mem) if a.host_mem else None
        for w in res["windows"]:
            bounds = w["start_utc"], w["end_utc"]
            start, end = map(parse_iso, bounds)
            if not own_seen(samples, start, end, own, bounds):
                w["evictions"] = {"refused": f"--own-kfd {a.own_kfd} attributed no own KFD process in the window's "
                                            f"samples: its evictions are not read as 0 (EVICTION_REFUSAL_RULE)",
                                  "own_kfd_mode": a.own_kfd}
                refused.append(w["label"])
                extra.append(f"{w['label']} evictions REFUSED: {w['evictions']['refused']}")
                continue
            w["evictions"] = eviction_report(samples, start, end, own,
                                             a.eviction_timeline, full, a.co_evict_gpus, 1.0, stalls, a.stall_lead,
                                             host, a.host_lead, bounds)
            if w["label"] in pressure:
                join_log_pressure(w["evictions"]["bins"], pressure[w["label"]])
            extra += eviction_lines(w["label"], w["evictions"])
    if a.power_csv:
        res["power"] = power_csv_windows(a.power_csv, specs)
        extra += power_lines(res["power"])
    with open(a.out_json, "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(activity_window_lines(res) + extra))
    if refused:
        print(f"gpu_activity.py: evictions refused for window(s) {', '.join(refused)}: no own KFD process "
              f"(--own-kfd {a.own_kfd}; EVICTION_REFUSAL_RULE)", file=sys.stderr)
    return 0


# ---- gpu-sample / gpu-window: the GPUs' power, clocks, temperatures and busy share from the amdgpu hwmon sysfs ----
# (board/gpu-job.sh's GPU_JOB_GPU_METRICS_EVERY_S record, gpu-metrics.jsonl). Modes of their own, dispatched before
# main()'s option parser, so they share nothing with the admission-sample windows above.

GPU_METRICS_FORMAT = 1
GPU_METRICS_RULE = (
    "gpu-metrics.jsonl (gpu_activity.py gpu-sample, run by board/gpu-job.sh with GPU_JOB_GPU_METRICS_EVERY_S=N): JSON "
    "lines appended per lease. A header line (kind header, format, utc, every_s, sampler_pid, root_pid, gpus, read_ms: "
    "the header's own read time) with per GPU (in HIP ordinal order, serving/gpu_admission.py gpu_id_map / "
    "pci_ordinals: hip, pci, card, hwmon) the hwmon labels (power1, freq<n>, temp<n>), power1_cap_w, "
    "power1_cap_max_w, power1_cap_default_w, power_dpm_force_performance_level, pp_dpm_sclk and pp_dpm_mclk (their "
    "level lines, '*' the current one), current_compute_partition, current_memory_partition, product_name, "
    "vbios_version and fw_version {file: value} (the device's fw_version/ directory); then per sample (kind sample) "
    "t (epoch s), utc, read_ms (the sample's whole read), max_read_ms (its slowest single file), slow ([hip, file, "
    "ms] for each read over 100 ms) and gpus {hip: {power_w (power1_input), <freq label>_mhz (freq<n>_input, e.g. "
    "sclk_mhz, mclk_mhz), temp_c {<temp label>: C} (temp<n>_input, junction and mem among them), busy_pct "
    "(gpu_busy_percent)}}; a value that could not be read is null and its error goes once per file to stderr. Only "
    "sysfs is read: no amd-smi or rocm-smi process, nothing that opens /dev/kfd or /dev/dri, so the sampler is never "
    "a process on a GPU.")
GPU_WINDOW_RULE = (
    "gpu-window: per window [START, END] (untrimmed, inclusive, as POWER_CSV_RULE reads srt-slurm's power/samples.csv) "
    "the gpu-metrics.jsonl samples with t in it, per GPU and pooled over GPUs (each GPU's sample one row): rows, "
    "power W mean / p50 / p90 / p99 / max, sclk and mclk MHz mean / min / p1, each temperature label's C mean / max "
    "(junction among them), busy_pct mean and busy share (rows with busy_pct > 0); per window the sample interval "
    "(median, max: a gap shows a stalled sampler), the samples' read_ms mean and max, and the device settings of the "
    "headers (power cap, performance level, VBIOS, SMC firmware: their distinct values). Percentiles nearest-rank.")
GPU_SLOW_READ_MS = 100.0


def _gpu_admission():
    """serving/gpu_admission.py (the toolkit's one HIP ordinal <-> KFD node <-> PCI address mapping)."""
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "serving"))
    import gpu_admission
    return gpu_admission


def gpu_metrics_devices(sys_root="/sys", gpus=None):
    """[(hip, pci, card dir, hwmon dir)] for the GPUs `gpus` (HIP ordinals; None or empty: all), in HIP order: each
    KFD GPU node's PCI address (gpu_admission.pci_ordinals) matched to the DRM card whose device is that address."""
    import os
    from pathlib import Path
    ga_ = _gpu_admission()
    topo = Path(sys_root) / "class/kfd/kfd/topology/nodes"
    count = 0
    for node in topo.iterdir():
        try:
            count += node.name.isdigit() and int((node / "gpu_id").read_text().strip()) != 0
        except (OSError, ValueError):
            pass
    by_pci = ga_.pci_ordinals(topo, count)
    want = set(range(count)) if not gpus else set(gpus)
    out = []
    drm = Path(sys_root) / "class/drm"
    for card in drm.iterdir():
        if not (card.name.startswith("card") and card.name[4:].isdigit()):
            continue
        pci = os.path.basename(os.path.realpath(card / "device")).lower()
        hip = by_pci.get(pci)
        if hip is None or hip not in want:
            continue
        hw = sorted((card / "device" / "hwmon").glob("hwmon*"))
        out.append((hip, pci, str(card), str(hw[0]) if hw else None))
    missing = want - {r[0] for r in out}
    if missing:
        raise RuntimeError(f"no DRM card for HIP GPU(s) {sorted(missing)} under {drm}")
    return sorted(out)


class GpuMetricsSampler:
    """gpu-sample's reads (GPU_METRICS_RULE): the device list and file paths fixed at the header, then one pass per
    sample. A failed read is None and its error is reported once per file (to `err`)."""

    def __init__(self, sys_root="/sys", gpus=None, err=None):
        import sys
        self.err = err or sys.stderr
        self.devices = gpu_metrics_devices(sys_root, gpus)
        self.told = set()
        self.reads = []  # per GPU: [(key, label, path, scale)]

    def _read(self, path):
        import time
        t = time.perf_counter()
        try:
            with open(path, "rb", buffering=0) as f:
                text = f.read(65536).decode(errors="replace").strip()
        except OSError as e:
            text = None
            if path not in self.told:
                self.told.add(path)
                print(f"gpu-sample: {path}: {e}", file=self.err, flush=True)
        return text, (time.perf_counter() - t) * 1000.0

    def header(self):
        import glob, os, re, time
        t0 = time.perf_counter()
        rows = []
        self.reads = []
        for hip, pci, card, hw in self.devices:
            dev = os.path.join(card, "device")
            row = {"hip": hip, "pci": pci, "card": os.path.basename(card), "hwmon": os.path.basename(hw) if hw else None,
                   "labels": {}}
            reads = []
            if hw:
                for p in sorted(glob.glob(os.path.join(hw, "*_label"))):
                    name = os.path.basename(p)[:-6]
                    row["labels"][name] = self._read(p)[0]
                if os.path.exists(os.path.join(hw, "power1_input")):
                    reads.append(("power_w", None, os.path.join(hw, "power1_input"), 1e-6))
                for p in sorted(glob.glob(os.path.join(hw, "freq*_input")), key=lambda s: int(re.sub(r"\D", "", os.path.basename(s)) or 0)):
                    n = os.path.basename(p)[:-6]
                    reads.append((f"{row['labels'].get(n) or n}_mhz", None, p, 1e-6))
                for p in sorted(glob.glob(os.path.join(hw, "temp*_input")), key=lambda s: int(re.sub(r"\D", "", os.path.basename(s)) or 0)):
                    n = os.path.basename(p)[:-6]
                    reads.append(("temp_c", row["labels"].get(n) or n, p, 1e-3))
                for k in ("power1_cap", "power1_cap_max", "power1_cap_default"):
                    v = self._read(os.path.join(hw, k))[0] if os.path.exists(os.path.join(hw, k)) else None
                    row[k + "_w"] = _num(v, 1e-6)
            reads.append(("busy_pct", None, os.path.join(dev, "gpu_busy_percent"), 1))
            for k in ("power_dpm_force_performance_level", "current_compute_partition", "current_memory_partition",
                      "product_name", "vbios_version"):
                row[k] = self._read(os.path.join(dev, k))[0] if os.path.exists(os.path.join(dev, k)) else None
            for k in ("pp_dpm_sclk", "pp_dpm_mclk"):
                v = self._read(os.path.join(dev, k))[0] if os.path.exists(os.path.join(dev, k)) else None
                row[k] = v.splitlines() if v is not None else None
            row["fw_version"] = {os.path.basename(p): self._read(p)[0]
                                 for p in sorted(glob.glob(os.path.join(dev, "fw_version", "*")))}
            rows.append(row)
            self.reads.append((hip, reads))
        return {"kind": "header", "format": GPU_METRICS_FORMAT, "utc": _utc(time.time()), "gpus": rows,
                "read_ms": round((time.perf_counter() - t0) * 1000.0, 3), "rule": GPU_METRICS_RULE}

    def sample(self):
        import time
        t = time.time()
        t0 = time.perf_counter()
        gpus, worst, slow = {}, 0.0, []
        for hip, reads in self.reads:
            g = {}
            for key, label, path, scale in reads:
                text, ms = self._read(path)
                worst = max(worst, ms)
                if ms > GPU_SLOW_READ_MS:
                    slow.append([hip, path, round(ms, 3)])
                v = _num(text, scale)
                if label is None:
                    g[key] = v
                else:
                    g.setdefault(key, {})[label] = v
            gpus[str(hip)] = g
        return {"kind": "sample", "t": round(t, 3), "utc": _utc(t), "read_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "max_read_ms": round(worst, 3), "slow": slow, "gpus": gpus}


def _num(text, scale):
    if text is None:
        return None
    try:
        v = float(text.split()[0]) * scale
    except (ValueError, IndexError):
        return None
    return round(v, 3)


def gpu_sample(out, every, root_pid=None, duration=None, sys_root="/sys", gpus=None):
    """gpu-sample's loop: the header, then a sample every `every` s while root_pid lives (and until `duration` s
    have passed, when given); ends on SIGTERM. Lines are appended to `out` and flushed one by one."""
    import os, signal, time
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    s = GpuMetricsSampler(sys_root, gpus)
    h = s.header()
    h.update({"every_s": every, "sampler_pid": os.getpid(), "root_pid": root_pid, "gpus_requested": gpus or "all"})
    dump = lambda r: json.dumps(r, separators=(",", ":")) + "\n"  # noqa: E731
    with open(out, "a", encoding="utf-8") as f:
        f.write(dump(h))
        f.flush()
        start = nxt = time.monotonic()
        while not stop:
            if root_pid and not _alive(root_pid):
                break
            if duration is not None and time.monotonic() - start >= duration:
                break
            f.write(dump(s.sample()))
            f.flush()
            nxt += every
            while not stop and time.monotonic() < nxt:
                time.sleep(min(0.5, max(0.0, nxt - time.monotonic())))
    return 0


def _alive(pid):
    """Whether pid is a running process (a zombie, exited but not yet reaped, is not)."""
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def load_gpu_metrics(path):
    """(headers, samples) of a gpu-metrics.jsonl: a record directory (its gpu-metrics.jsonl, else the
    gpu-metrics.jsonl.gz keep_point.sh keeps under a point's lease/), or the file itself, gzipped or not. Samples
    sorted by t; a line that is not JSON (a write cut by the job's end) is skipped."""
    import os
    if os.path.isdir(path):
        for name in ("gpu-metrics.jsonl", "gpu-metrics.jsonl.gz", "lease/gpu-metrics.jsonl.gz"):
            if os.path.exists(os.path.join(path, name)):
                path = os.path.join(path, name)
                break
        else:
            raise FileNotFoundError(f"no gpu-metrics.jsonl(.gz) in {path}")
    headers, samples = [], []
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            (headers if r.get("kind") == "header" else samples if r.get("kind") == "sample" else []).append(r)
    samples.sort(key=lambda r: r["t"])
    return headers, samples


def _nearest(sorted_xs, f):
    import math
    return sorted_xs[min(len(sorted_xs) - 1, max(0, math.ceil(f * len(sorted_xs)) - 1))]


def _gpu_rows_stats(rows):
    """GPU_WINDOW_RULE's numbers over per-GPU rows (each a sample's {power_w, *_mhz, temp_c, busy_pct})."""
    def col(key):
        return sorted(r[key] for r in rows if isinstance(r.get(key), (int, float)))
    out = {"rows": len(rows)}
    p = col("power_w")
    out["power_w"] = ({"mean": round(sum(p) / len(p), 1), "p50": _nearest(p, 0.5), "p90": _nearest(p, 0.9),
                       "p99": _nearest(p, 0.99), "max": p[-1]} if p else None)
    for key in sorted({k for r in rows for k in r if k.endswith("_mhz")}):
        c = col(key)
        out[key] = {"mean": round(sum(c) / len(c), 1), "min": c[0], "p1": _nearest(c, 0.01)} if c else None
    temps = {}
    for label in sorted({k for r in rows for k in (r.get("temp_c") or {})}):
        c = [r["temp_c"][label] for r in rows if isinstance((r.get("temp_c") or {}).get(label), (int, float))]
        temps[label] = {"mean": round(sum(c) / len(c), 2), "max": max(c)} if c else None
    out["temp_c"] = temps
    b = col("busy_pct")
    out["busy"] = {"mean_pct": round(sum(b) / len(b), 2), "share": round(sum(1 for x in b if x > 0) / len(b), 4)} if b else None
    return out


def gpu_metrics_windows(headers, samples, specs):
    """GPU_WINDOW_RULE over (label, 'START,END') specs."""
    res = []
    dev = {}
    for h in headers:
        for g in h.get("gpus", []):
            for k in ("power1_cap_w", "power_dpm_force_performance_level", "vbios_version"):
                dev.setdefault(k, set()).add(g.get(k))
            dev.setdefault("smc_fw_version", set()).add((g.get("fw_version") or {}).get("smc_fw_version"))
            dev.setdefault("current_compute_partition", set()).add(g.get("current_compute_partition"))
    device = {k: sorted(v, key=str) for k, v in dev.items()}
    for label, span in specs:
        a_txt, b_txt = span.split(",")
        a, b = parse_iso(a_txt), parse_iso(b_txt)
        sel = [s for s in samples if _in_window(s, a, b, (a_txt, b_txt))]
        per = {}
        for s in sel:
            for g, r in s.get("gpus", {}).items():
                per.setdefault(g, []).append(r)
        dts = sorted(y["t"] - x["t"] for x, y in zip(sel, sel[1:]))
        rm = [s.get("read_ms") for s in sel if isinstance(s.get("read_ms"), (int, float))]
        res.append({"label": label, "start_utc": a_txt, "end_utc": b_txt, "rule": GPU_WINDOW_RULE, "samples": len(sel),
                    "interval_s": {"median": round(statistics.median(dts), 3), "max": round(dts[-1], 3)} if dts else None,
                    "read_ms": {"mean": round(sum(rm) / len(rm), 3), "max": max(rm),
                                "max_single": max((s.get("max_read_ms") or 0) for s in sel),
                                "slow_reads": sum(len(s.get("slow") or []) for s in sel)} if rm else None,
                    "device": device,
                    "all": _gpu_rows_stats([r for rows in per.values() for r in rows]) if sel else None,
                    "gpus": {g: _gpu_rows_stats(per[g]) for g in sorted(per, key=lambda v: (len(v), v))}})
    return res


def gpu_metrics_lines(windows):
    def f(x, nd=0):
        return "-" if x is None else f"{x:.{nd}f}"

    def cell(st):
        p, sc, mc = st.get("power_w") or {}, st.get("sclk_mhz") or {}, st.get("mclk_mhz") or {}
        j = (st.get("temp_c") or {}).get("junction") or {}
        bz = st.get("busy") or {}
        return (f"W mean {f(p.get('mean'))} p50 {f(p.get('p50'))} p90 {f(p.get('p90'))} p99 {f(p.get('p99'))} "
                f"max {f(p.get('max'))}; sclk MHz mean {f(sc.get('mean'))} min {f(sc.get('min'))} p1 {f(sc.get('p1'))}; "
                f"mclk MHz mean {f(mc.get('mean'))} min {f(mc.get('min'))} p1 {f(mc.get('p1'))}; junction C mean "
                f"{f(j.get('mean'), 1)} max {f(j.get('max'), 0)}; busy mean {f(bz.get('mean_pct'), 1)} % share "
                f"{f(bz.get('share'), 3)}")
    out = []
    for w in windows:
        if not w["samples"]:
            out.append(f"gpu-metrics {w['label']}: no samples in {w['start_utc']} .. {w['end_utc']}")
            continue
        iv, rm = w["interval_s"] or {}, w["read_ms"] or {}
        out.append(f"gpu-metrics {w['label']}: {w['samples']} samples, interval median {f(iv.get('median'), 2)} max "
                   f"{f(iv.get('max'), 2)} s, read ms mean {f(rm.get('mean'), 2)} max {f(rm.get('max'), 2)} "
                   f"(slow reads {rm.get('slow_reads', 0)}); device {json.dumps(w['device'], separators=(',', ':'))}")
        out.append(f"  all ({w['all']['rows']} rows): " + cell(w["all"]))
        for g, st in w["gpus"].items():
            out.append(f"  gpu {g} ({st['rows']} rows): " + cell(st))
    return out


def gpu_metrics_main(argv):
    """gpu-sample and gpu-window (see GPU_METRICS_RULE and GPU_WINDOW_RULE)."""
    import sys
    ap = argparse.ArgumentParser(prog="gpu_activity.py", description="gpu-sample: " + GPU_METRICS_RULE
                                 + "\n\ngpu-window: " + GPU_WINDOW_RULE)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("gpu-sample", help="write gpu-metrics.jsonl (board/gpu-job.sh runs it)")
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=float, required=True, help="seconds between samples")
    p.add_argument("--root-pid", type=int, help="stop when this process ends (gpu-job.sh: the job's command)")
    p.add_argument("--duration", type=float, help="stop after this many seconds")
    p.add_argument("--gpus", default="", help="HIP ordinals, comma list (the job's HIP_VISIBLE_DEVICES; empty: all)")
    p.add_argument("--sys-root", default="/sys")
    w = sub.add_parser("gpu-window", help="summarize windows of a gpu-metrics.jsonl")
    w.add_argument("record", help="gpu-metrics.jsonl(.gz), or a record / kept point directory holding it")
    w.add_argument("--window", action="append", required=True, metavar="LABEL=START_UTC,END_UTC")
    w.add_argument("--json", metavar="OUT", help="write the windows as JSON")
    a = ap.parse_args(argv)
    if a.mode == "gpu-sample":
        if a.every <= 0:
            ap.error("--every must be > 0")
        try:
            gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
        except ValueError:
            ap.error(f"--gpus {a.gpus!r}: a comma list of HIP ordinals")
        if a.root_pid is None and a.duration is None:
            ap.error("gpu-sample needs --root-pid or --duration")
        return gpu_sample(a.out, a.every, a.root_pid, a.duration, a.sys_root, gpus)
    specs = []
    for x in a.window:
        label, sep, span = x.partition("=")
        if not sep or not label or span.count(",") != 1:
            ap.error(f"--window {x!r}: expected LABEL=START_UTC,END_UTC")
        specs.append((label, span))
    headers, samples = load_gpu_metrics(a.record)
    res = gpu_metrics_windows(headers, samples, specs)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"windows": res}, fh, indent=1)
    print("\n".join(gpu_metrics_lines(res)))
    sys.stdout.flush()
    return 0


GPU_METRICS_MODES = ("gpu-sample", "gpu-window")


if __name__ == "__main__":
    import sys as _sys
    if _sys.argv[1:2] and _sys.argv[1] in GPU_METRICS_MODES:
        raise SystemExit(gpu_metrics_main(_sys.argv[1:]))
    raise SystemExit(main())
