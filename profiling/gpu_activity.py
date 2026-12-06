#!/usr/bin/env python3
"""GPU activity in stated time windows, from GPU admission samples.

Input: one or more samples.jsonl files of amd-tracking apps/shared/gpu_admission.py (one JSON object
per ~0.5 s with t, utc, busy {gpu: DRM gpu_busy_percent}, kfd {KFD host PID: {gpu: vram, queues,
cu_occupancy, sdma_us}} and own {PID: comm, pgid, kfd_open, drm_vram}), merged by time with duplicates
dropped. The measured process's own KFD processes are the KFD PIDs whose VRAM on a GPU is within 5 %
of the DRM VRAM of an own process with /dev/kfd open (own_kfd_pids: the first-pass match of
gpu_admission.py, used here only to label; gpu_admission.py's own matching is the authority).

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
'single'; per GPU the seconds by class, the episodes by GPU set, and bins of BIN_S s (evicted s, VRAM max, samples
at full; with --log-pressure LABEL=JSON, batch_log.py pressure's running and queue medians, KV active share and
decode-line share per bin). --stalls LINE_GAPS_JSON (tokenspeed/serving/batch_log.py line-gaps --out-json) adds the stall table:
the ranks' gaps joined into stalls, per stall the evicted ms per GPU inside it and in the --stall-lead s before
it, the episode classes and when the first eviction began against the stall's start, and per GPU the evicted ms
inside stalls, in the leads and elsewhere: whether evictions precede, coincide with or follow the stalls. KFD adds
an eviction's duration to evicted_ms when the queues are restored, so an interval's growth is evictions that ended in
it (a 9 s eviction shows as one 9 s step at its end). Which
process holds the memory (server, holder, foreign KFD PIDs) is serving/gpu_admission.py memory's job.

  gpu_activity.py --samples load/samples.jsonl --samples measure/samples.jsonl \\
      --window stall=2026-01-01T00:00:05Z,2026-01-01T00:00:15Z --out-json activity.json

tokenspeed/serving/e2e_decompose.py --samples applies the same windows around each stall it finds
in a server log. Standard library only.
"""
import argparse, datetime as dt, gzip, json, statistics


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


def own_kfd_pids(samples, tolerance=0.05):
    """KFD host PIDs of the measured server: a KFD PID whose largest VRAM on a GPU is within `tolerance`
    (relative) of the DRM VRAM of an own process with /dev/kfd open and >= 1 MiB DRM VRAM, in any sample
    (gpu_admission.py's first-pass match; the verdict's matching is the authority, this only labels)."""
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


def window_activity(samples, t0, t1, own):
    """Per GPU over the samples with t0 <= t <= t1: device busy (mean, max, share of samples > 0) and, summed
    over the server's own KFD processes on that GPU, cu_occupancy (mean, max, share of samples > 0), queues
    [min, max] and the SDMA time added (sdma_us delta between the window's first and last sample, and as
    a share of the window's wall time); foreign KFD processes active on the GPU are counted."""
    xs = [s for s in samples if t0 <= s["t"] <= t1]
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


def window_timeline(samples, t0, t1, own):
    """The samples with t0 <= t <= t1 at which any GPU's (device busy > 0, own cu_occupancy) pair changes, with
    every GPU's pair there: when, inside a stall, each rank went idle or started spinning."""
    out, prev = [], None
    for s in samples:
        if not t0 <= s["t"] <= t1:
            continue
        state = {}
        for g in sorted(s.get("busy", {}), key=int):
            cu = [row[g].get("cu_occupancy") or 0 for pid, row in s.get("kfd", {}).items() if pid in own and g in row]
            state[g] = [bool(s["busy"].get(g)), sum(cu) if cu else None]
        if state != prev:
            out.append({"utc": s["utc"], "gpus": state})
            prev = state
    return out


def vram_window(samples, t0, t1, step_gib=0.1):
    """Device VRAM in use (memory.vram_used) per GPU over the samples with t0 <= t <= t1, in GiB: 'vram'
    {gpu: first, min, max, max_utc, last} and 'vram_timeline', the first sample and every sample at which
    a GPU appears or disappears or any GPU's value differs by at least step_gib from its value in the previous
    row, with every GPU's value there (GiB, 3 decimals). Samples without memory.vram_used are skipped."""
    gib = float(1 << 30)
    xs = [s for s in samples if t0 <= s["t"] <= t1 and (s.get("memory") or {}).get("vram_used")]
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


def activity_windows(samples, specs, margin_s=0.0):
    """Windows (LABEL, "START_UTC,END_UTC") of GPU activity (e.g. a stall a server log shows as a gap between
    two lines): per window, window_activity and window_state
    from START + margin to END - margin and window_timeline over [START, END]; plus 'observed', the state of
    every GPU over all samples, so a GPU no own KFD process was seen on is reported 'unobserved'."""
    own = own_kfd_pids(samples)
    out = {"own_kfd_pids": sorted(own), "windows": []}
    if samples:
        whole = window_activity(samples, samples[0]["t"], samples[-1]["t"], own)
        out["observed"] = {**whole, **window_state(whole, busy_share=0.0)}
    for label, spec in specs:
        a, b = (parse_iso(x.strip()) for x in spec.split(","))
        act = window_activity(samples, a + margin_s, max(a + margin_s, b - margin_s), own)
        out["windows"].append({"label": label, "start_utc": spec.split(",")[0].strip(),
                               "end_utc": spec.split(",")[1].strip(), **act, **window_state(act),
                               "timeline": window_timeline(samples, a, b, own)})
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


def eviction_intervals(samples, t0, t1, own):
    """The sample intervals ending in [t0, t1] in which an own KFD process's memory.evicted_ms grew: per interval
    t_prev, t (epoch s), utc (of the ending sample), ms {gpu: growth summed over own PIDs, evicted_steps} and
    vram {gpu: bytes, the larger memory.vram_used of the two samples}."""
    out = []
    for prev_s, s, ms in evicted_steps(samples, own):
        if ms and t0 <= s["t"] <= t1:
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


def eviction_bins(samples, intervals, t0, t1, bin_s, full_bytes):
    """Per bin of bin_s seconds from t0: per GPU the evicted ms (each interval's growth credited to the bin of its
    ending sample), the device VRAM in use (max GiB), the samples at or above full_bytes and the GTT in use (max
    GiB, memory.gtt_used: buffer objects TTM moved out of VRAM land there)."""
    gib = float(1 << 30)
    n = max(1, int((t1 - t0) // bin_s) + (1 if (t1 - t0) % bin_s else 0))
    bins = [{"start_utc": _utc(t0 + k * bin_s), "evicted_ms": {}, "vram_max_gib": {}, "full_samples": {},
             "gtt_max_gib": {}} for k in range(n)]
    for iv in intervals:
        k = min(n - 1, int((iv["t"] - t0) // bin_s))
        for g, v in iv["ms"].items():
            bins[k]["evicted_ms"][g] = bins[k]["evicted_ms"].get(g, 0) + v
    for s in samples:
        if not t0 <= s["t"] <= t1:
            continue
        k = min(n - 1, int((s["t"] - t0) // bin_s))
        for g, v in ((s.get("memory") or {}).get("vram_used") or {}).items():
            b = bins[k]
            b["vram_max_gib"][g] = round(max(b["vram_max_gib"].get(g, 0), v / gib), 2)
            b["full_samples"][g] = b["full_samples"].get(g, 0) + (v >= full_bytes)
        for g, v in ((s.get("memory") or {}).get("gtt_used") or {}).items():
            b = bins[k]
            b["gtt_max_gib"][g] = round(max(b["gtt_max_gib"].get(g, 0), v / gib), 2)
    return bins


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


def eviction_report(samples, t0, t1, own, bin_s=300.0, full_bytes=None, co_gpus=4, join_s=1.0,
                    stalls=None, lead_s=10.0):
    """--eviction-timeline for one window [t0, t1]: the eviction intervals' episodes with their classes, the
    per-GPU summary by class and by GPU set, bins of bin_s seconds and, given stalls, the stall table."""
    ivs = eviction_intervals(samples, t0, t1, own)
    eps = eviction_episodes(ivs, join_s, co_gpus, full_bytes)
    gpus = sorted({g for s in samples for g in s.get("busy", {})}, key=int)
    out = {"vram_full_gib": round(full_bytes / (1 << 30), 3), "co_gpus": co_gpus, "join_s": join_s, "bin_s": bin_s,
           "episodes": [{k: v for k, v in e.items() if k not in ("t0", "t1")} for e in eps],
           "summary": eviction_summary(eps, gpus), "bins": eviction_bins(samples, ivs, t0, t1, bin_s, full_bytes)}
    for key, src in (("full_samples", "full_samples"), ("vram_max_gib", "vram_max_gib"), ("gtt_max_gib", "gtt_max_gib")):
        agg = {}
        for b in out["bins"]:
            for g, v in b[src].items():
                agg[g] = agg.get(g, 0) + v if key == "full_samples" else max(agg.get(g, 0), v)
        out["summary"][key] = dict(sorted(agg.items(), key=lambda kv: int(kv[0])))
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
    for e in sorted(rep["episodes"], key=lambda e: -sum(e["ms"].values()))[:top]:
        out.append(f"   episode {e['start_utc'][11:23]} {e['span_s']:.1f}s gpus {','.join(e['gpus'])} " +
                   " ".join(f"g{g}={v / 1000:.2f}s/{e['class'][g]}" for g, v in e["ms"].items()))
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="append", required=True, metavar="SAMPLES_JSONL",
                    help="gpu_admission.py samples.jsonl (repeatable)")
    ap.add_argument("--window", action="append", required=True, metavar="LABEL=START_UTC,END_UTC")
    ap.add_argument("--margin", type=float, default=1.0, help="seconds trimmed from each end of a window (default 1)")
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
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    if (a.stalls or a.vram_full_gib is not None or a.log_pressure) and a.eviction_timeline is None:
        ap.error("--stalls, --vram-full-gib and --log-pressure need --eviction-timeline")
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
    res = activity_windows(samples, specs, a.margin)
    if a.vram_timeline is not None:
        for w in res["windows"]:
            w.update(vram_window(samples, parse_iso(w["start_utc"]), parse_iso(w["end_utc"]), a.vram_timeline))
    if a.cache_listing:
        listing = load_cache_listing(a.cache_listing)
        for w in res["windows"]:
            w["cache_writes"] = cache_writes(listing, parse_iso(w["start_utc"]), parse_iso(w["end_utc"]))
    extra = []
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
        for w in res["windows"]:
            w["evictions"] = eviction_report(samples, parse_iso(w["start_utc"]), parse_iso(w["end_utc"]), own,
                                             a.eviction_timeline, full, a.co_evict_gpus, 1.0, stalls, a.stall_lead)
            if w["label"] in pressure:
                join_log_pressure(w["evictions"]["bins"], pressure[w["label"]])
            extra += eviction_lines(w["label"], w["evictions"])
    with open(a.out_json, "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(activity_window_lines(res) + extra))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
