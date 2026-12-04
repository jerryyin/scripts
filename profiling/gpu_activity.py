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
prints them: a server that runs out of device memory shows its climb to the device total here. Which
process holds the memory (server, holder, foreign KFD PIDs) is serving/gpu_admission.py memory's job.

  gpu_activity.py --samples load/samples.jsonl --samples measure/samples.jsonl \\
      --window stall=2026-01-01T00:00:05Z,2026-01-01T00:00:15Z --out-json activity.json

tokenspeed/serving/e2e_decompose.py --samples applies the same windows around each stall it finds
in a server log. Standard library only.
"""
import argparse, datetime as dt, gzip, json, statistics


def parse_iso(text):
    """Epoch seconds of an ISO 8601 UTC time (YYYY-MM-DDTHH:MM:SS[.frac][Z])."""
    text = text.rstrip("Z")
    head, _, frac = text.partition(".")
    value = dt.datetime.strptime(head, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
    return value + (float("0." + frac) if frac else 0.0)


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


def evicted_increase(xs, g, own):
    """KFD queue eviction time the server's own KFD processes accumulated on GPU g over the samples xs: the sum
    of the increases of memory.evicted_ms[pid][g] (the KFD per-process evicted_ms counter the sampler reads)
    between consecutive samples, over the own PIDs (a PID first seen inside xs adds nothing until its
    second sample), and the number of sample intervals in which it grew. While a process is evicted its
    queues do not run, so the GPU idles whatever the host submits."""
    total, grew, prev = 0, 0, {}
    for s in xs:
        ev = s.get("memory", {}).get("evicted_ms", {})
        cur = {pid: (row.get(g) or 0) for pid, row in ev.items() if pid in own and g in row}
        d = sum(max(0, v - prev[pid]) for pid, v in cur.items() if pid in prev)
        total += d
        grew += d > 0
        prev = cur
    return total, grew


def window_activity(samples, t0, t1, own):
    """Per GPU over the samples with t0 <= t <= t1: device busy (mean, max, share of samples > 0) and, summed
    over the server's own KFD processes on that GPU, cu_occupancy (mean, max, share of samples > 0), queues
    [min, max] and the SDMA time added (sdma_us delta between the window's first and last sample, and as
    a share of the window's wall time); foreign KFD processes active on the GPU are counted."""
    xs = [s for s in samples if t0 <= s["t"] <= t1]
    out = {"t0_utc": dt.datetime.fromtimestamp(t0, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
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
                    "first_utc": dt.datetime.fromtimestamp(g["first"], dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                    "last_utc": dt.datetime.fromtimestamp(g["last"], dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")})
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
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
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
    with open(a.out_json, "w") as fh:
        json.dump(res, fh, indent=1)
    print("\n".join(activity_window_lines(res)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
