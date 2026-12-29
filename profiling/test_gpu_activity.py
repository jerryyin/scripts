#!/usr/bin/env python3
"""CPU tests for gpu_activity.py, on synthetic admission samples (run with pytest or directly)."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_activity as ga  # noqa: E402


def ts(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _sample(t, busy, cu, sdma=0):
    """One gpu_admission.py sample: 4 GPUs, one own KFD process per GPU (KFD PID 100+g, own PID 200+g)."""
    return {"t": t, "utc": ts(t), "busy": {str(g): busy[g] for g in range(4)},
            "kfd": {str(100 + g): {str(g): {"cu_occupancy": cu[g], "queues": 6, "sdma_us": sdma, "vram": 285 << 30}}
                    for g in range(4)},
            "own": {str(200 + g): {"comm": "tokenspeed::sch", "drm_vram": 289 << 30, "kfd_open": True, "pgid": 1}
                    for g in range(4)} | {"300": {"comm": "foreign", "drm_vram": 10 << 30, "kfd_open": True, "pgid": 2}}}


def test_samples_unobserved_gpu_is_not_called_idle() -> None:
    """A GPU with no own KFD process in the samples (the sampler could not read it) is unobserved."""
    s = [_sample(10.0 + 0.5 * k, [100, 100, 100, 0], [32, 32, 32, 0]) for k in range(4)]
    for x in s:
        del x["kfd"]["103"]
    act = ga.window_activity(s, 10.0, 12.0, ga.own_kfd_pids(s))
    st = ga.window_state(act)
    assert st["per_gpu"]["3"] == "unobserved" and st["state"] == "all-busy" and st["idle_gpus"] == []


def test_activity_window_reports_stated_window_and_unobserved_gpu() -> None:
    """A stall with no Decode line (a 1-output prefill request) gets the same activity
    record from stated UTC bounds, and a GPU no own process was seen on is 'unobserved' over all samples."""
    T = 1_800_000_000.0
    samples = []
    for k in range(0, 40):  # every 0.5 s for 20 s; rank 1 idle and peers spinning from T + 5 to T + 15
        t = T + 0.5 * k
        if T + 5 <= t <= T + 15:
            samples.append(_sample(t, [100, 0, 100, 100], [32, 0, 32, 32]))
        else:
            samples.append(_sample(t, [100, 100, 100, 100], [40, 60, 30, 50]))
    for x in samples:
        del x["kfd"]["103"]
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        with redirect_stdout(io.StringIO()):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"stall={ts(T + 5)},{ts(T + 15)}",
                     "--margin", "1"])
        res = json.loads(out.read_text())
    assert res["observed"]["per_gpu"]["3"] == "unobserved"
    assert [res["observed"]["per_gpu"][g] for g in "012"] == ["busy"] * 3
    w = res["windows"][0]
    assert w["label"] == "stall" and w["idle_gpus"] == ["1"] and w["busy_gpus"] == ["0", "2"]
    assert w["per_gpu"]["3"] == "unobserved" and w["gpus"]["0"]["cu_occupancy_mean"] == 32
    assert w["n_samples"] == 17  # T + 6 .. T + 14 every 0.5 s
    assert [x["gpus"]["1"] for x in w["timeline"]] == [[False, 0]]


def test_cache_writes_group_compiles_inside_window() -> None:
    """Cache listing: files modified inside a window, grouped per (hash dir, kernel), with the compile span."""
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        lst = Path(d) / "cache.txt"
        lst.write_text("".join(f"{t:.3f} {n} /c/{h}/{f}\n" for t, n, h, f in [
            (T - 50, 10, "AAA", "K.source"),             # before the window: left out
            (T + 2.0, 48_000_000, "BBB", "MegaMoEStage1.source"),
            (T + 2.5, 48_000_000, "BBB", "MegaMoEStage1.glir"),
            (T + 29.0, 130_000, "BBB", "MegaMoEStage1.hsaco"),
            (T + 29.0, 177, "BBB", "__grp__MegaMoEStage1.json"),
            (T + 29.1, 182_000, "CCC", "MegaMoECombine.source")]))
        listing = ga.load_cache_listing([str(lst)])
    w = ga.cache_writes(listing, T, T + 30)
    assert [(x["hash_dir"], x["kernel"]) for x in w] == [("BBB", "MegaMoEStage1"), ("CCC", "MegaMoECombine")]
    assert abs(w[0]["span_s"] - 27.0) < 1e-6 and w[0]["source_bytes"] == 48_000_000 and len(w[0]["files"]) == 3
    assert w[1]["span_s"] == 0 and w[1]["source_bytes"] == 182_000


def test_evicted_increase_sums_own_counter_growth_per_gpu() -> None:
    """evicted_ms_delta adds each own process's evicted_ms increases between samples (no credit for a counter's
    first value, none for a foreign process) and evicted_samples counts the intervals in which it grew; a
    gzip-compressed samples file loads the same."""
    s = [_sample(10.0 + 0.5 * k, [100] * 4, [32] * 4) for k in range(5)]
    counters = [500, 500, 1700, 1700, 2000]  # GPU 0's own process: +1200 ms, then +300 ms
    for x, c in zip(s, counters):
        x["memory"] = {"evicted_ms": {"100": {"0": c}, "101": {"1": 7}, "300": {"0": 10 * c}}}
    own = ga.own_kfd_pids(s)
    act = ga.window_activity(s, 10.0, 12.0, own)
    assert act["gpus"]["0"]["evicted_ms_delta"] == 1500 and act["gpus"]["0"]["evicted_samples"] == 2
    assert act["gpus"]["1"]["evicted_ms_delta"] == 0 and act["gpus"]["2"]["evicted_samples"] == 0
    assert "evicted=1.5s" in ga.activity_window_lines(
        {"windows": [{"label": "w", **act, **ga.window_state(act)}]})[0]
    with tempfile.TemporaryDirectory() as d:
        import gzip
        path = Path(d) / "samples.jsonl.gz"
        with gzip.open(path, "wt") as f:
            f.write("".join(json.dumps(x) + "\n" for x in s))
        assert ga.load_samples([str(path)]) == s
    # a counter that falls (a new process under the PID) adds nothing; its growth after that counts
    for x, c in zip(s, [500, 900, 100, 400, 400]):
        x["memory"]["evicted_ms"]["100"]["0"] = c
    assert ga.evicted_increase(s, "0", own) == (400 + 300, 2)


def test_vram_timeline_shows_the_climb_to_the_device_total() -> None:
    """--vram-timeline: per GPU first/min/max/last device VRAM in use over the window, and one timeline row
    per move of at least the step from the previous row, with every GPU's value; samples without
    memory.vram_used are skipped."""
    T = 1_800_000_000.0
    used = [(256.3, 257.0), (256.3, 257.0), (256.36, 257.0), (258.0, 279.6), (287.7, 287.5), (287.7, 287.5), (241.0, 287.5)]
    samples = []
    for k, (a, b) in enumerate(used):
        s = _sample(T + 0.5 * k, [100] * 4, [32] * 4)
        s["memory"] = {"vram_used": {"2": int(a * (1 << 30)), "3": int(b * (1 << 30))}}
        samples.append(s)
    samples.append(_sample(T + 0.5 * len(used), [100] * 4, [32] * 4))  # no memory block
    res = ga.vram_window(samples, T, T + 10)
    assert res["vram"]["2"]["first_gib"] == 256.3 and res["vram"]["2"]["max_gib"] == 287.7
    assert res["vram"]["2"]["last_gib"] == 241.0 and res["vram"]["3"]["min_gib"] == 257.0
    assert res["vram"]["2"]["max_utc"] == ts(T + 2.0)
    # 256.30 -> 256.36 moves less than the 0.1 GiB step (though it crosses a 0.1 rounding boundary): rows at k = 0, 3, 4, 6
    assert [r["utc"] for r in res["vram_timeline"]] == [ts(T + 0.5 * k) for k in (0, 3, 4, 6)]
    assert res["vram_timeline"][1]["gib"] == {"2": 258.0, "3": 279.6}
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        buf = io.StringIO()
        with redirect_stdout(buf):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 4)}",
                     "--vram-timeline"])
        w = json.loads(out.read_text())["windows"][0]
        assert w["vram"]["3"]["max_gib"] == 287.5 and len(w["vram_timeline"]) == 4
        assert "vram g2: first 256.3 min 241.0 max 287.7" in buf.getvalue()
        with redirect_stdout(io.StringIO()):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 4)}"])
        assert "vram" not in json.loads(out.read_text())["windows"][0]


def test_parse_iso() -> None:
    assert ga.parse_iso("2027-01-15T08:00:00Z") == 1_800_000_000.0
    assert ga.parse_iso(ts(1_800_000_000.25)) == 1_800_000_000.25


def _ev_sample(t, counters, vram_gib, gtt_gib=5.0):
    """A sample of 8 GPUs with own KFD process 100+g on GPU g: evicted_ms counters and device VRAM / GTT in use."""
    s = {"t": t, "utc": ts(t), "busy": {str(g): 100 for g in range(8)},
         "kfd": {str(100 + g): {str(g): {"cu_occupancy": 32, "queues": 7, "sdma_us": 0, "vram": 280 << 30}}
                 for g in range(8)},
         "own": {str(200 + g): {"comm": "tokenspeed::sch", "drm_vram": 280 << 30, "kfd_open": True, "pgid": 1}
                 for g in range(8)}}
    s["memory"] = {"evicted_ms": {str(100 + g): {str(g): counters[g]} for g in range(8)},
                   "vram_used": {str(g): int(vram_gib[g] * (1 << 30)) for g in range(8)},
                   "gtt_used": {str(g): int(gtt_gib * (1 << 30)) for g in range(8)}}
    return s


def test_activity_includes_its_own_utc_endpoints() -> None:
    # First two samples of the timed and diagnostic records. Their starts rounded up, their next samples down.
    for start, a, end, b in [
        ("2026-12-29T02:26:47.867584Z", 1798511207.8675835, "2026-12-29T02:26:48.378064Z", 1798511208.3780642),
        ("2026-12-29T03:16:56.789279Z", 1798514216.7892787, "2026-12-29T03:16:57.299673Z", 1798514217.2996733),
    ]:
        assert a < ga.parse_iso(start) < ga.parse_iso(end) < b
        samples = [_sample(t, [v] * 4, [v] * 4, v) for t, v in [(a, 1), (b, 2)]]
        w, point = ga.activity_windows(samples, [("both", f"{start},{end}"), ("one", f"{start},{start}")])["windows"]
        assert w["n_samples"] == 2 and point["n_samples"] == 1
        assert w["duration_s"] == ga.parse_iso(end) - ga.parse_iso(start)
        assert w["gpus"]["0"]["sdma_share"] == 1e-6 / (b - a)
        assert [r["utc"] for r in w["timeline"]] == [start, end]
        assert [s["t"] for s in samples] == [a, b]


def test_unrelated_bounds_keep_raw_precision() -> None:
    a, b = 1798511207.8675835, 1798511208.3780642
    samples = [_sample(t, [1] * 4, [1] * 4) for t in (a, b)]
    start, end = ts(a), ts(b)
    inside = "2026-12-29T02:26:47.8675838Z,2026-12-29T02:26:48.37806401Z"
    w, = ga.activity_windows(samples, [("inner", inside)])["windows"]
    assert w["n_samples"] == 0 and not w["timeline"]
    w, = ga.activity_windows(samples, [("trim", f"{start},{end}")], margin_s=0.1)["windows"]
    assert w["n_samples"] == 0 and w["timeline"][0]["utc"] == start
    assert ga.window_activity(samples, ga.parse_iso(start), ga.parse_iso(end), set())["n_samples"] == 0
    samples[0]["t"] -= 1  # Stale UTC text cannot pull an unrelated timestamp into the window.
    samples[1].pop("utc")
    w, = ga.activity_windows(samples, [("bad", f"{start},{end}")])["windows"]
    assert w["n_samples"] == 0 and not w["timeline"]


def test_utc_edges_in_evictions_and_vram() -> None:
    a, b = 1798511207.8675835, 1798511208.3780642
    times = [1798511207.8675833, a, b, 1798511208.3780646]
    samples = [_ev_sample(t, [ms] * 8, [v] * 8) for t, ms, v in zip(times, [0, 5, 12, 99], [1, 20, 10, 99])]
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        with redirect_stdout(io.StringIO()):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(a)},{ts(b)}",
                     "--margin", "0", "--eviction-timeline", "0.3", "--vram-timeline", "--vram-full-gib", "15"])
        w, = json.loads(out.read_text())["windows"]
    assert w["n_samples"] == 2 and w["gpus"]["0"]["evicted_ms_delta"] == 7
    assert [r["utc"] for r in w["vram_timeline"]] == [ts(a), ts(b)]
    ev = w["evictions"]
    # The interval ending at the first sample belongs to the timeline, but precedes the window's counter delta.
    assert [r["evicted_ms"]["0"] for r in ev["bins"]] == [5, 7]
    assert [r["full_samples"]["0"] for r in ev["bins"]] == [1, 0]
    assert ev["summary"]["first_full_utc"]["0"] == ts(a)
    assert ev["episodes"][0]["span_s"] == b - times[0]


def test_eviction_timeline_classes_episodes_and_stalls() -> None:
    """--eviction-timeline: GPU 6 evicted alone at a full VRAM is 'vram-full'; GPUs 4-7 evicted together with VRAM
    below full are one 'co-evicted' episode of set 4,5,6,7; GPU 1 alone below full is 'single'. A stall from
    batch_log.py line-gaps (two ranks' gaps joined) gets the eviction inside it and in its lead, and the summary splits
    every GPU's evicted ms into inside stalls, leads and elsewhere; bins carry evicted s, VRAM, full samples, GTT."""
    T = 1_800_000_000.0
    c = [0] * 8
    vram = [270.0] * 8
    samples = [_ev_sample(T, c, vram)]
    script = {2: ({6: 300}, {6: 288.0}),                       # GPU 6 at full VRAM
              10: ({4: 400, 5: 450, 6: 300, 7: 200}, {}),       # node-wide co-eviction, VRAM 270
              11: ({4: 450, 5: 400, 6: 350, 7: 250}, {}),       # same episode (adjacent interval)
              30: ({1: 120}, {})}                               # one GPU alone, below full
    for k in range(1, 40):
        ms, v = script.get(k, ({}, {}))
        c = [c[g] + ms.get(g, 0) for g in range(8)]
        vv = [v.get(g, 270.0) for g in range(8)]
        samples.append(_ev_sample(T + 0.5 * k, c, vv))
    with tempfile.TemporaryDirectory() as d:
        sj, out, gaps = Path(d) / "samples.jsonl", Path(d) / "out.json", Path(d) / "gaps.json"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        gaps.write_text(json.dumps({"gaps": [
            {"log": "server.stderr.log", "rank": 0, "from_kind": "Decode", "to_kind": "Decode",
             "from_utc": ts(T + 4.6).replace("Z", ""), "to_utc": ts(T + 6.0).replace("Z", ""), "gap_s": 1.4},
            {"log": "server.stderr.log", "rank": 5, "from_kind": "Decode", "to_kind": "Decode",
             "from_utc": ts(T + 4.7).replace("Z", "") + "+00:00", "to_utc": ts(T + 6.1).replace("Z", "") + "+00:00",
             "gap_s": 1.4}], "summary": {}}))
        pressure = Path(d) / "pressure.json"
        pressure.write_text(json.dumps({"p00": {"ranks": {"0": {"lines": {"Prefill": 0, "Mix": 6, "Decode": 4},
                                                              "running": {"median": 70.0}, "queue": {"median": 50.0},
                                                              "kv": {"active_share_median": 0.08}}}, "all": {}}}))
        buf = io.StringIO()
        with redirect_stdout(buf):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 19.5)}",
                     "--eviction-timeline", "60", "--vram-full-gib", "287.5", "--stalls", str(gaps),
                     "--stall-lead", "2", "--log-pressure", f"w={pressure}"])
        ev = json.loads(out.read_text())["windows"][0]["evictions"]
    eps = ev["episodes"]
    assert [e["gpus"] for e in eps] == [["6"], ["4", "5", "6", "7"], ["1"]]
    assert eps[0]["class"] == {"6": "vram-full"} and eps[2]["class"] == {"1": "single"}
    assert eps[1]["ms"] == {"4": 850, "5": 850, "6": 650, "7": 450} and set(eps[1]["class"].values()) == {"co-evicted"}
    assert ev["summary"]["ms_by_class"]["6"] == {"vram-full": 300, "co-evicted": 650, "single": 0}
    assert ev["summary"]["gpu_sets"]["4,5,6,7"] == {"episodes": 1, "ms": 2800}
    st = ev["stall_table"]
    assert len(st["stalls"]) == 1 and st["stalls"][0]["ranks"] == 2 and abs(st["stalls"][0]["span_s"] - 1.5) < 1e-6
    # intervals (4.5, 5.0] and (5.0, 5.5]: the first overlaps the stall [4.6, 6.1] for 0.4 of 0.5 s, its lead for 0.1
    assert st["stalls"][0]["evicted_ms"]["4"] == round(400 * 0.8 + 450) and st["stalls"][0]["lead_evicted_ms"]["4"] == 80
    assert st["stalls"][0]["classes"] == ["co-evicted"] and st["stalls"][0]["first_eviction_vs_start_s"] == -0.1
    s = st["summary"]
    assert s["stalls_with_eviction"] == 1 and s["evicted_ms"]["6"] == 950
    assert s["first_eviction_vs_start_s"] == {"before_start": 1, "at_or_after_start": 0, "none": 0, "median": -0.1,
                                              "min": -0.1, "max": -0.1}
    assert s["inside_stalls_ms"]["6"] + s["in_leads_ms"]["6"] + s["elsewhere_ms"]["6"] == 950
    b = ev["bins"][0]
    assert b["evicted_ms"]["4"] == 850 and b["full_samples"]["6"] == 1 and b["vram_max_gib"]["6"] == 288.0
    assert b["gtt_max_gib"]["0"] == 5.0 and b["stalls"] == 1 and b["log"]["decode_line_share"] == 0.4
    assert "set 4,5,6,7: 1 episodes 2.8 GPU-s" in buf.getvalue()
    assert ev["summary"]["full_samples"]["6"] == 1 and ev["summary"]["vram_max_gib"]["6"] == 288.0
    assert ev["summary"]["gtt_max_gib"]["7"] == 5.0


def test_eviction_timeline_options_need_the_mode_and_a_window_label() -> None:
    """--stalls, --vram-full-gib and --log-pressure are refused without --eviction-timeline, a --log-pressure LABEL
    that names no --window is refused, and parse_iso (which reads line-gaps times) refuses a non-UTC offset."""
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        sj.write_text(json.dumps(_ev_sample(T, [0] * 8, [270.0] * 8)) + "\n")
        (Path(d) / "p.json").write_text("{}")
        base = ["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 1)}"]
        for extra in (["--log-pressure", f"w={d}/p.json"], ["--vram-full-gib", "287"],
                      ["--eviction-timeline", "60", "--log-pressure", f"x={d}/p.json"]):
            try:
                with redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    ga.main(base + extra)
            except SystemExit as e:
                assert e.code == 2, extra
            else:
                raise AssertionError(f"{extra} accepted")
    assert ga.parse_iso("2026-12-06T13:55:44.5+00:00") == ga.parse_iso("2026-12-06T13:55:44.5Z")
    try:
        ga.parse_iso("2026-12-06T08:55:44-05:00")
    except ValueError:
        pass
    else:
        raise AssertionError("a -05:00 time was read as UTC")


def test_host_mem_joins_counters_to_episodes_bins_and_split() -> None:
    """--host-mem: a host sample file (meminfo, node meminfo and vmstat lines under `=== UTC` blocks) and a
    gpu-job.sh lease-status-during.txt (its gpu-lease status lines after `vmstat`, `pid 4242` too, skipped) are read
    alike; the co-eviction at T+5 s gets the compact_stall increase of the host samples around it and its lead, the
    bin the window's increase and the minimum MemFree per node, and the split puts every compact_stall step in the
    episodes and none elsewhere, while pgsteal_kswapd moves evenly."""
    T = 1_800_000_000.0
    c, vram = [0] * 8, [270.0] * 8
    samples = [_ev_sample(T, c, vram)]
    for k in range(1, 61):
        if k in (10, 11):
            c = [c[g] + (400 if g >= 4 else 0) for g in range(8)]
        samples.append(_ev_sample(T + 0.5 * k, c, vram))
    blocks, stall, steal = [], 0, 0
    for k in range(0, 31, 2):
        stall += 7 if k == 4 else 0
        steal += 1
        free0 = 10_485_760 if k != 4 else 1_048_576
        blocks.append(f"=== {ts(T + k)}\nMemFree:  20971520 kB\nMemAvailable:  31457280 kB\n"
                      f"Node 0 MemFree:  {free0} kB\nNode 1 MemFree:  10485760 kB\n"
                      f"compact_stall {stall}\npgsteal_kswapd {steal}\nthp_collapse_alloc 3\n")
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        hm, during = Path(d) / "hostmem.txt", Path(d) / "d.txt"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        hm.write_text("".join(blocks))
        during.write_text(f"=== {ts(T + 31)}\nnuma_memfree_kb node0=5242880 node1=6291456\n"
                          f"meminfo_kb MemFree=20971520 MemAvailable=31457280\n"
                          f"vmstat compact_stall={stall} pgsteal_kswapd={steal + 1}\ngpu 0: free\n  busy 0%\n  pid 4242\n")
        buf = io.StringIO()
        with redirect_stdout(buf):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 30)}",
                     "--eviction-timeline", "60", "--vram-full-gib", "287.5", "--host-mem", str(hm),
                     "--host-mem", str(during), "--host-lead", "1"])
        ev = json.loads(out.read_text())["windows"][0]["evictions"]
        rows = ga.load_host_mem([str(during)])
    assert rows[0][1] == {"node0.MemFree": 5242880, "node1.MemFree": 6291456, "MemFree": 20971520,
                          "MemAvailable": 31457280, "compact_stall": 7, "pgsteal_kswapd": 17}
    (e,) = ev["episodes"]
    assert e["gpus"] == ["4", "5", "6", "7"]
    # episode (T+4.5, T+5.5] with a 1 s lead: host samples T+2 .. T+6, compact_stall stepped at T+4
    assert e["host"]["delta"]["compact_stall"] == 7 and e["host"]["min_gib"]["node0.MemFree"] == 1.0
    b = ev["bins"][0]["host"]
    assert b["delta"]["compact_stall"] == 7 and b["delta"]["thp_collapse_alloc"] == 0
    assert b["min_gib"]["MemFree"] == 20.0 and b["min_gib"]["node0.MemFree"] == 1.0
    sp = ev["summary"]["host"]["counters"]
    assert sp["compact_stall"]["episodes"] == 7 and sp["compact_stall"]["elsewhere"] == 0
    assert sp["pgsteal_kswapd"]["episodes"] + sp["pgsteal_kswapd"]["elsewhere"] == 15
    assert ev["summary"]["host"]["episode_s"] == 4.0 and ev["summary"]["host"]["elsewhere_s"] == 26.0
    assert "host split" in buf.getvalue() and "compact_stall 7" in buf.getvalue()
    # two sources interleaved in time: a key only one of them carries pairs its own samples only
    mixed = [(T + 0.0, {"a": 0, "b": 0}), (T + 1.0, {"b": 5}), (T + 2.0, {"a": 4, "b": 9}), (T + 3.0, {"b": 9})]
    assert ga.host_span(mixed, T + 0.5, T + 1.5)["delta"] == {"a": 4, "b": 9}
    split = ga.host_split(mixed, [{"t0": T + 0.2, "t1": T + 0.8}], T, T + 3.0, 0.0)["counters"]
    assert split["a"]["episodes"] == 4 and split["b"]["episodes"] == 5 and split["b"]["elsewhere"] == 4


def test_vram_full_onset_and_drops() -> None:
    """vram_full_onset: per GPU the first sample at or above the full threshold (seconds from t0) and the
    sample-to-sample VRAM falls of at least 5 GiB (a caching allocator releasing its cache), samples outside
    the window ignored; --eviction-timeline prints both on the window line."""
    T = 1_800_000_000.0
    used = [(233.0, 233.0), (279.0, 240.0), (287.8, 250.0), (241.0, 251.0), (287.9, 248.0), (100.0, 100.0)]
    samples = []
    for k, (a, b) in enumerate(used):
        s = _sample(T + 0.5 * k, [100] * 4, [32] * 4)
        s["memory"] = {"vram_used": {"0": int(a * (1 << 30)), "1": int(b * (1 << 30))}}
        samples.append(s)
    full = int(287.48 * (1 << 30))
    res = ga.vram_full_onset(samples, T, T + 2.0, full)  # the last sample (a 187.9 GiB fall) is outside
    assert res["first_full_s"] == {"0": 1.0, "1": None} and res["first_full_utc"]["0"] == ts(T + 1.0)
    assert res["vram_drops"] == {"0": 1, "1": 0} and res["vram_drop_gib"]["0"] == 46.8
    with tempfile.TemporaryDirectory() as d:
        sj, out = Path(d) / "samples.jsonl", Path(d) / "out.json"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples[:-1]))
        buf = io.StringIO()
        with redirect_stdout(buf):
            ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 2.0)}",
                     "--eviction-timeline", "--vram-full-gib", "287.48"])
        ev = json.loads(out.read_text())["windows"][0]["evictions"]["summary"]
        assert ev["first_full_s"]["0"] == 1.0 and ev["vram_drops"]["0"] == 1
        assert "first at full g0=1.0s" in buf.getvalue() and "g0=1/47GiB" in buf.getvalue()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")


def test_own_kfd_all_counts_a_server_whose_drm_vram_exceeds_the_device() -> None:
    """A rank that maps peer GPUs' memory (an Iris heap) reads DRM VRAM above the device, so the DRM match finds no
    own KFD process and its evictions are refused (EVICTION_REFUSAL_RULE; they read 0 before it); --own-kfd all takes
    every sampled KFD process as the server's."""
    T = 1_800_000_000.0
    samples = []
    for k in range(6):
        s = _ev_sample(T + 0.5 * k, [0, 0, 0] + [250 if k >= 3 else 0] * 5, [270.0] * 8)
        for o in s["own"].values():
            o["drm_vram"] = 477 << 30
        samples.append(s)
    assert ga.own_kfd_pids(samples) == set()
    assert ga.own_kfd_pids(samples, mode="all") == {str(100 + g) for g in range(8)}
    with tempfile.TemporaryDirectory() as d:
        sj = Path(d) / "samples.jsonl"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        res = {}
        for mode in ("drm-vram", "all"):
            out = Path(d) / f"{mode}.json"
            with redirect_stdout(io.StringIO()):
                ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 2.5)}",
                         "--margin", "0", "--eviction-timeline", "60", "--vram-full-gib", "287.48", "--own-kfd", mode])
            res[mode] = json.loads(out.read_text())
    assert res["drm-vram"]["own_kfd_mode"] == "drm-vram" and res["all"]["own_kfd_mode"] == "all"
    by = lambda r: r["windows"][0]["evictions"]["summary"]["ms_by_class"]
    assert "summary" not in res["drm-vram"]["windows"][0]["evictions"]
    assert "no own KFD process" in res["drm-vram"]["windows"][0]["evictions"]["refused"]
    assert by(res["all"])["3"]["co-evicted"] == 250 and by(res["all"])["0"]["co-evicted"] == 0



def test_power_csv_alone() -> None:
    """--power-csv without --samples: an InferenceX job's GPU power samples per window."""
    t0 = 1_800_000_000.0
    head = "schema_version,timestamp_unix,scrape_seq,hostname,gpu_index,gpu_uuid,power_w,gpu_util_pct,sm_active,temperature_c\n"
    rows = [f"3,{t0 + k},{k},h,{g},u{g},{800 + 100 * g + k},99,,{40 + g}\n" for k in range(10) for g in range(2)]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "samples.csv"
        p.write_text(head + "".join(rows))
        out = Path(d) / "o.json"
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert ga.main(["--power-csv", str(p), "--window", f"w={ts(t0 + 2)},{ts(t0 + 5)}", "--out-json", str(out)]) == 0
        res = json.loads(out.read_text())
    w = res["power"][0]
    assert w["all"]["rows"] == 8 and w["gpus"]["0"]["power_w"]["mean"] == 803.5 and w["gpus"]["1"]["power_w"]["max"] == 905
    assert w["all"]["temperature_c"]["max"] == 41 and w["all"]["util_pct_mean"] == 99
    assert "power w: 8 rows" in buf.getvalue()


ATOM_WINDOW = (Path(__file__).resolve().parent.parent / "serving" / "fixtures" / "gpu-admission" / "admission-windows"
               / "atom-dep8-c256-r1-ref-up-measure")


def test_own_kfd_placement_takes_the_ranks_and_lists_the_satellites_apart() -> None:
    """r1-atom-optin: in an ATOM DEP8 measurement window drm-vram labels the 17 satellites (API servers, Mooncake
    clients: 2 MiB on every GPU) as own and none of the 8 ranks; --own-kfd placement takes gpu_admission.py's
    placement attribution of the window (window.json beside the samples): the 8 ranks, one a GPU, own, the
    satellites listed apart."""
    samples = ga.load_samples([str(ATOM_WINDOW / "samples.jsonl.gz")])
    drm = ga.own_kfd_pids(samples)
    ranks, satellites = ga.placement_own_kfd([str(ATOM_WINDOW / "samples.jsonl.gz")])
    assert (len(ranks), len(satellites), ranks & satellites) == (8, 17, set())
    assert drm == satellites  # the default labels the satellites, not a rank
    per_gpu = {g for s in samples for pid, row in s["kfd"].items() if pid in ranks for g in row}
    assert len(per_gpu) == 8
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "placement.json"
        span = f"{samples[0]['utc']},{samples[-1]['utc']}"
        with redirect_stdout(io.StringIO()):
            ga.main(["--samples", str(ATOM_WINDOW / "samples.jsonl.gz"), "--out-json", str(out), "--window",
                     f"w={span}", "--margin", "0", "--own-kfd", "placement"])
        res = json.loads(out.read_text())
        assert res["own_kfd_mode"] == "placement" and set(res["own_kfd_pids"]) == ranks
        assert set(res["own_kfd_satellites"]) == satellites and "placement" in res["own_kfd_rule"]
        # a samples file without its window.json is refused
        lone = Path(d) / "lone" / "samples.jsonl.gz"
        lone.parent.mkdir()
        lone.write_bytes((ATOM_WINDOW / "samples.jsonl.gz").read_bytes())
        with contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                ga.main(["--samples", str(lone), "--out-json", str(out), "--window", f"w={span}", "--own-kfd",
                         "placement"])
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("no window.json was accepted")
        assert "no window.json" in err.getvalue()


def _iris_samples(T):
    """Six samples of an 8-GPU server whose ranks' DRM VRAM (477 GiB) exceeds the device, as a TokenSpeed DEP8 server's
    (r1-matched: the DRM match finds none); GPUs 3-7 evicted 250 ms each in the fourth sample."""
    out = []
    for k in range(6):
        s = _ev_sample(T + 0.5 * k, [0, 0, 0] + [250 if k >= 3 else 0] * 5, [270.0] * 8)
        for o in s["own"].values():
            o["drm_vram"] = 477 << 30
        out.append(s)
    return out


def test_own_kfd_auto_is_the_default_and_reads_a_dep8_server() -> None:
    """--own-kfd auto (the default, OWN_KFD_AUTO_RULE): a samples file without window.json takes every KFD process
    (all), so the DEP8 server's ranks the DRM match misses are its own and their evictions are read; a file with its
    window.json takes placement attribution (the ATOM window's 8 ranks, its 17 satellites apart), the same as
    --own-kfd placement; own_kfd_auto names each file's way."""
    T = 1_800_000_000.0
    samples = _iris_samples(T)
    with tempfile.TemporaryDirectory() as d:
        sj = Path(d) / "samples.jsonl"
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        out = Path(d) / "auto.json"
        with redirect_stdout(io.StringIO()):
            assert ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"w={ts(T)},{ts(T + 2.5)}",
                            "--margin", "0", "--eviction-timeline", "60", "--vram-full-gib", "287.48"]) == 0
        res = json.loads(out.read_text())
        assert res["own_kfd_mode"] == "auto" and res["own_kfd_auto"] == {str(sj): "all"}
        assert res["own_kfd_pids"] == sorted(str(100 + g) for g in range(8)) and res["own_kfd_satellites"] == []
        assert "unobserved" not in res["observed"]["per_gpu"].values()
        ev = res["windows"][0]["evictions"]["summary"]["ms_by_class"]
        assert ev["3"]["co-evicted"] == 250 and ev["0"]["co-evicted"] == 0
        # with window.json beside it: placement attribution, as --own-kfd placement
        atom = str(ATOM_WINDOW / "samples.jsonl.gz")
        ranks, satellites = ga.placement_own_kfd([atom])
        span = ",".join(x["utc"] for x in (lambda xs: (xs[0], xs[-1]))(ga.load_samples([atom])))
        got = {}
        for mode in ("auto", "placement"):
            o = Path(d) / f"atom-{mode}.json"
            argv = ["--samples", atom, "--out-json", str(o), "--window", f"w={span}", "--margin", "0"]
            with redirect_stdout(io.StringIO()):
                ga.main(argv + ([] if mode == "auto" else ["--own-kfd", mode]))
            got[mode] = json.loads(o.read_text())
        assert got["auto"]["own_kfd_auto"] == {atom: "placement"} and set(got["auto"]["own_kfd_pids"]) == ranks
        assert set(got["auto"]["own_kfd_satellites"]) == satellites
        assert got["auto"]["windows"] == got["placement"]["windows"]
        assert got["auto"]["observed"] == got["placement"]["observed"]


def test_evictions_are_refused_for_a_window_with_no_own_process() -> None:
    """EVICTION_REFUSAL_RULE: a window none of whose samples holds an own KFD process (drm-vram on the DEP8 server; under
    auto, a window outside the samples) gets evictions {refused, own_kfd_mode} and a REFUSED line, not zeros, stderr
    names it, the other windows are read and the exit status is 0."""
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        sj = Path(d) / "samples.jsonl"
        sj.write_text("".join(json.dumps(s) + "\n" for s in _iris_samples(T)))
        for mode, refused in (("drm-vram", {"in", "after"}), ("auto", {"after"})):
            out = Path(d) / f"{mode}.json"
            buf, err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf), contextlib.redirect_stderr(err):
                assert ga.main(["--samples", str(sj), "--out-json", str(out), "--window", f"in={ts(T)},{ts(T + 2.5)}",
                                "--window", f"after={ts(T + 60)},{ts(T + 70)}", "--margin", "0",
                                "--eviction-timeline", "60", "--own-kfd", mode]) == 0
            res = json.loads(out.read_text())
            ws = {w["label"]: w["evictions"] for w in res["windows"]}
            assert {k for k, v in ws.items() if "refused" in v} == refused, (mode, ws)
            for k in refused:
                assert ws[k]["own_kfd_mode"] == mode and "summary" not in ws[k]
                assert f"{k} evictions REFUSED: --own-kfd {mode} attributed no own KFD process" in buf.getvalue()
            assert f"evictions refused for window(s) {', '.join(w for w in ('in', 'after') if w in refused)}" \
                in err.getvalue()
            if mode == "auto":
                assert sum(ws["in"]["summary"]["ms_by_class"]["7"].values()) == 250
