#!/usr/bin/env python3
"""CPU tests for gpu_activity.py gpu-sample and gpu-window (GPU_METRICS_RULE, GPU_WINDOW_RULE) on a fake sysfs tree
(make_sys, also used by board/test_gpu_job.sh). Run with pytest or directly."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_activity as ga  # noqa: E402

# Two GPUs whose KFD topology order (HIP 0 = bus 0x75, HIP 1 = bus 0x05) is not their DRM card order (card0 = bus
# 0x05), as on hosts where HIP order is not PCI order (gpu_admission.py gpu_id_map), plus a partition card without a
# PCI device and a CPU node.
GPUS = [  # (kfd node, gpu_id, bus, card, power uW, sclk Hz, junction mC)
    (2, 4242, 0x75, "card8", 803000000, 2348000000, 51000),
    (3, 1717, 0x05, "card0", 640000000, 2396000000, 47000),
]


def make_sys(root: Path) -> Path:
    """A /sys tree with GPUS (class/kfd/kfd/topology/nodes, class/drm/card*, the PCI devices with hwmon)."""
    nodes = root / "class/kfd/kfd/topology/nodes"
    for n in (0, 1):  # CPU nodes
        (nodes / str(n)).mkdir(parents=True)
        (nodes / str(n) / "gpu_id").write_text("0\n")
        (nodes / str(n) / "properties").write_text("cpu_cores_count 64\nlocation_id 0\ndomain 0\n")
    drm = root / "class/drm"
    drm.mkdir(parents=True)
    for node, gpu_id, bus, card, power, sclk, junction in GPUS:
        (nodes / str(node)).mkdir()
        (nodes / str(node) / "gpu_id").write_text(f"{gpu_id}\n")
        (nodes / str(node) / "properties").write_text(f"simd_count 1024\nlocation_id {bus << 8}\ndomain 0\n")
        dev = root / f"devices/pci0000:00/0000:{bus:02x}:00.0"
        hw = dev / "hwmon" / f"hwmon{bus}"
        hw.mkdir(parents=True)
        files = {"power1_input": power, "power1_label": "PPT", "power1_cap": 1400000000, "power1_cap_max": 1400000000,
                 "power1_cap_default": 1400000000, "freq1_input": sclk, "freq1_label": "sclk",
                 "freq2_input": 1900000000, "freq2_label": "mclk", "temp2_input": junction, "temp2_label": "junction",
                 "temp3_input": 40000, "temp3_label": "mem"}
        for k, v in files.items():
            (hw / k).write_text(f"{v}\n")
        for k, v in {"gpu_busy_percent": 100, "power_dpm_force_performance_level": "auto",
                     "pp_dpm_sclk": "0: 500Mhz\n1: 2366Mhz *\n2: 2400Mhz", "pp_dpm_mclk": "0: 1900Mhz *",
                     "vbios_version": "113-M355-01-1K1-010C", "product_name": "AMD Instinct MI355 OAM",
                     "current_compute_partition": "SPX", "current_memory_partition": "NPS1"}.items():
            (dev / k).write_text(f"{v}\n")
        (dev / "fw_version").mkdir()
        (dev / "fw_version/smc_fw_version").write_text("0x04560b02\n")
        (drm / card).mkdir()
        os.symlink(dev, drm / card / "device")
    (drm / "card1").mkdir()  # an XCP partition node: no PCI device of a GPU
    (root / "devices/platform/amdgpu_xcp_0").mkdir(parents=True)
    os.symlink(root / "devices/platform/amdgpu_xcp_0", drm / "card1" / "device")
    (drm / "renderD128").mkdir()
    return root


def test_devices_follow_hip_order_not_card_order() -> None:
    with tempfile.TemporaryDirectory() as t:
        sysr = make_sys(Path(t))
        devs = ga.gpu_metrics_devices(str(sysr))
        assert [(h, pci, os.path.basename(c)) for h, pci, c, _ in devs] == [
            (0, "0000:75:00.0", "card8"), (1, "0000:05:00.0", "card0")]
        assert [d[0] for d in ga.gpu_metrics_devices(str(sysr), [1])] == [1]
        try:
            ga.gpu_metrics_devices(str(sysr), [5])
        except RuntimeError as e:
            assert "[5]" in str(e)
        else:
            raise AssertionError("a GPU without a card was not refused")


def test_header_and_sample_fields() -> None:
    with tempfile.TemporaryDirectory() as t:
        sysr = make_sys(Path(t))
        s = ga.GpuMetricsSampler(str(sysr))
        h = s.header()
        assert h["kind"] == "header" and h["format"] == ga.GPU_METRICS_FORMAT and h["read_ms"] >= 0
        g0 = h["gpus"][0]
        assert (g0["hip"], g0["pci"], g0["card"]) == (0, "0000:75:00.0", "card8")
        assert g0["labels"] == {"freq1": "sclk", "freq2": "mclk", "power1": "PPT", "temp2": "junction", "temp3": "mem"}
        assert (g0["power1_cap_w"], g0["power1_cap_max_w"], g0["power_dpm_force_performance_level"]) == (1400.0, 1400.0, "auto")
        assert g0["pp_dpm_sclk"] == ["0: 500Mhz", "1: 2366Mhz *", "2: 2400Mhz"] and g0["pp_dpm_mclk"] == ["0: 1900Mhz *"]
        assert g0["fw_version"] == {"smc_fw_version": "0x04560b02"} and g0["vbios_version"] == "113-M355-01-1K1-010C"
        x = s.sample()
        assert x["kind"] == "sample" and x["read_ms"] >= x["max_read_ms"] >= 0 and x["slow"] == []
        assert x["gpus"]["0"] == {"power_w": 803.0, "sclk_mhz": 2348.0, "mclk_mhz": 1900.0,
                                  "temp_c": {"junction": 51.0, "mem": 40.0}, "busy_pct": 100.0}
        assert x["gpus"]["1"]["power_w"] == 640.0 and x["gpus"]["1"]["temp_c"]["junction"] == 47.0


def test_a_missing_file_is_null_and_said_once() -> None:
    import io
    with tempfile.TemporaryDirectory() as t:
        sysr = make_sys(Path(t))
        err = io.StringIO()
        s = ga.GpuMetricsSampler(str(sysr), err=err)
        s.header()
        os.remove(sysr / "devices/pci0000:00/0000:05:00.0/gpu_busy_percent")
        a, b = s.sample(), s.sample()
        assert a["gpus"]["1"]["busy_pct"] is None and b["gpus"]["1"]["busy_pct"] is None
        assert a["gpus"]["0"]["busy_pct"] == 100.0
        lines = err.getvalue().splitlines()
        assert len(lines) == 1 and "gpu_busy_percent" in lines[0], lines


def test_gpu_sample_cli_appends_a_header_per_run_and_ends_with_its_root() -> None:
    with tempfile.TemporaryDirectory() as t:
        sysr = make_sys(Path(t) / "sys")
        out = Path(t) / "gpu-metrics.jsonl"
        cmd = [sys.executable, str(HERE / "gpu_activity.py"), "gpu-sample", "--out", str(out), "--every", "1",
               "--sys-root", str(sysr), "--gpus", "1,0"]
        subprocess.run(cmd + ["--duration", "1.5"], check=True, timeout=30)
        root = subprocess.Popen(["sleep", "1.2"])
        sampler = subprocess.Popen(cmd + ["--root-pid", str(root.pid)])
        root.wait()
        assert sampler.wait(timeout=10) == 0  # ended by itself once its root had
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        kinds = [r["kind"] for r in rows]
        assert kinds.count("header") == 2 and kinds[0] == "header", kinds
        assert 2 <= kinds.count("sample") <= 6, kinds
        assert rows[0]["gpus_requested"] == [1, 0] and [g["hip"] for g in rows[0]["gpus"]] == [0, 1]
        bad = subprocess.run(cmd[:-2] + ["--gpus", "x", "--duration", "1"], capture_output=True, text=True)
        assert bad.returncode == 2 and "--gpus" in bad.stderr


def _metrics_file(path: Path, gz=False) -> None:
    rows = [{"kind": "header", "format": 1, "gpus": [
        {"hip": 0, "power1_cap_w": 1400.0, "power_dpm_force_performance_level": "auto", "vbios_version": "V",
         "fw_version": {"smc_fw_version": "0x1"}, "current_compute_partition": "SPX"},
        {"hip": 1, "power1_cap_w": 1400.0, "power_dpm_force_performance_level": "auto", "vbios_version": "V",
         "fw_version": {"smc_fw_version": "0x1"}, "current_compute_partition": "SPX"}]}]
    t0 = ga.parse_iso("2026-12-23T10:00:00Z")
    for i in range(10):  # GPU 0: 800 + 10 i W, GPU 1: 900 W; sclk 2400 but 2000 at i = 3
        rows.append({"kind": "sample", "t": t0 + i, "utc": ga._utc(t0 + i), "read_ms": 1.0 + i, "max_read_ms": 0.5,
                     "slow": [], "gpus": {
                         "0": {"power_w": 800.0 + 10 * i, "sclk_mhz": 2000.0 if i == 3 else 2400.0, "mclk_mhz": 1900.0,
                               "temp_c": {"junction": 50.0 + i, "mem": 40.0}, "busy_pct": 0.0 if i == 0 else 100.0},
                         "1": {"power_w": 900.0, "sclk_mhz": 2400.0, "mclk_mhz": 1900.0,
                               "temp_c": {"junction": 45.0, "mem": 40.0}, "busy_pct": 100.0}}})
    text = "".join(json.dumps(r) + "\n" for r in rows) + '{"kind": "sample", "t": 1'  # a cut last line
    if gz:
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)


def test_gpu_window_numbers() -> None:
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "gpu-metrics.jsonl"
        _metrics_file(f)
        headers, samples = ga.load_gpu_metrics(str(f))
        assert len(headers) == 1 and len(samples) == 10
        (w, empty) = ga.gpu_metrics_windows(headers, samples, [
            ("all", "2026-12-23T10:00:00Z,2026-12-23T10:00:09Z"), ("none", "2026-12-23T11:00:00Z,2026-12-23T11:00:01Z")])
        assert w["samples"] == 10 and empty["samples"] == 0 and empty["all"] is None
        g0 = w["gpus"]["0"]
        assert g0["power_w"] == {"mean": 845.0, "p50": 840.0, "p90": 880.0, "p99": 890.0, "max": 890.0}
        assert g0["sclk_mhz"] == {"mean": 2360.0, "min": 2000.0, "p1": 2000.0}
        assert g0["temp_c"]["junction"] == {"mean": 54.5, "max": 59.0}
        assert g0["busy"] == {"mean_pct": 90.0, "share": 0.9}
        a = w["all"]
        assert a["rows"] == 20 and a["power_w"]["mean"] == 872.5 and a["power_w"]["max"] == 900.0
        assert a["sclk_mhz"]["p1"] == 2000.0 and a["mclk_mhz"] == {"mean": 1900.0, "min": 1900.0, "p1": 1900.0}
        assert w["interval_s"] == {"median": 1.0, "max": 1.0}
        assert w["read_ms"]["mean"] == 5.5 and w["read_ms"]["max"] == 10.0
        assert w["device"]["power1_cap_w"] == [1400.0] and w["device"]["smc_fw_version"] == ["0x1"]
        (part,) = ga.gpu_metrics_windows(headers, samples, [("p", "2026-12-23T10:00:02Z,2026-12-23T10:00:04Z")])
        assert part["samples"] == 3 and part["gpus"]["0"]["power_w"]["mean"] == 830.0  # [START, END] inclusive


def test_gpu_window_uses_its_own_utc_edges_only() -> None:
    a, b = "2026-12-23T10:00:00.000400Z", "2026-12-23T10:00:00.999600Z"
    rows = [{"kind": "sample", "t": round(ga.parse_iso(stamp), 3), "utc": stamp,
             "gpus": {"0": {"power_w": 800}}} for stamp in (a, b)]
    both, inner = ga.gpu_metrics_windows([], rows, [
        ("both", f"{a},{b}"), ("inner", "2026-12-23T10:00:00.000401Z,2026-12-23T10:00:00.999599Z")])
    assert both["samples"] == 2 and both["interval_s"] == {"median": 1.0, "max": 1.0}
    assert inner["samples"] == 0
    half = "2026-12-23T10:00:00.000500Z"
    for row in rows:
        row["utc"] = half
    rows[1]["t"] = rows[0]["t"] + 0.001
    point, = ga.gpu_metrics_windows([], rows, [("point", f"{half},{half}")])
    assert point["samples"] == 2


def test_gpu_window_cli_reads_a_kept_point() -> None:
    with tempfile.TemporaryDirectory() as t:
        point = Path(t) / "point"
        (point / "lease").mkdir(parents=True)
        _metrics_file(point / "lease" / "gpu-metrics.jsonl.gz", gz=True)
        out = Path(t) / "w.json"
        done = subprocess.run([sys.executable, str(HERE / "gpu_activity.py"), "gpu-window", str(point),
                               "--window", "h=2026-12-23T10:00:00Z,2026-12-23T10:00:09Z", "--json", str(out)],
                              check=True, capture_output=True, text=True)
        assert "gpu-metrics h: 10 samples" in done.stdout and "all (20 rows): W mean 872" in done.stdout, done.stdout
        assert json.loads(out.read_text())["windows"][0]["gpus"]["1"]["power_w"]["mean"] == 900.0
        # the admission-sample mode is unchanged: its options still required
        old = subprocess.run([sys.executable, str(HERE / "gpu_activity.py"), "--window", "x=a,b"],
                             capture_output=True, text=True)
        assert old.returncode == 2 and "--samples" in old.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
