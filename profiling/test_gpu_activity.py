#!/usr/bin/env python3
"""CPU tests for gpu_activity.py, on synthetic admission samples (run with pytest or directly)."""

from __future__ import annotations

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
