"""Non-GPU tests of analyze_trace.py's anchor step split and per-kernel detail (pytest)."""
import csv
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _write_trace(path):
    # two steps of: A (anchor), L (layer start) x2 each followed by g, then s; times in ns
    rows, t = [], 1_000_000
    for _step in range(3):
        for name, dur, gap in [("A_embed", 2000, 0), ("L_pre", 3000, 1000), ("g_gemm", 5000, 2000),
                               ("L_pre", 3000, 1000), ("g_gemm", 5000, 0), ("s_argmax", 1000, 4000)]:
            t += gap
            rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + dur,
                         "Agent_Id": "1", "Queue_Id": "0"})
            t += dur
        t += 10_000
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_anchor_detail(tmp_path):
    trace = tmp_path / "t_kernel_trace.csv"
    _write_trace(trace)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [{"category": "gemm", "regex": "gemm"},
                                               {"category": "pre", "regex": "L_pre"}], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats),
                    "--out", str(out), "--step-mode", "anchor", "--anchor", "^A_", "--layer-anchor", "^L_",
                    "--skip-steps", "0", "--detail", "--detail-step", "1", str(trace)],
                   check=True, capture_output=True)
    steps = list(csv.DictReader(open(out / "steps.csv")))
    assert len(steps) == 3
    # a step: 19 us of kernels + 8 us of gaps + 10 us after it = 37 us between anchors
    assert float(steps[0]["wall_us"]) == 37.0
    assert float(steps[0]["busy_us"]) == 19.0
    ks = list(csv.DictReader(open(out / "step_kernels.csv")))
    assert [k["kernel"] for k in ks] == ["A_embed", "L_pre", "g_gemm", "L_pre", "g_gemm", "s_argmax"]
    assert [float(k["gap_before_us"]) for k in ks] == [0.0, 1.0, 2.0, 1.0, 0.0, 4.0]
    assert [int(k["segment"]) for k in ks] == [0, 1, 1, 2, 2, 2]
    layers = {int(r["segment"]): r for r in csv.DictReader(open(out / "layers.csv"))}
    assert int(layers[1]["n_kernels"]) == 2 and float(layers[1]["idle_gap_us"]) == 3.0
    assert int(layers[2]["n_kernels"]) == 3 and float(layers[2]["gemm_us"]) == 5.0
    assert "idle fraction" in (out / "report.md").read_text()


def test_segment_select(tmp_path):
    trace = tmp_path / "t_kernel_trace.csv"
    _write_trace(trace)
    rows = list(csv.DictReader(open(trace)))
    # a second phase 2 s later: one anchored step of two kernels
    t = int(rows[-1]["End_Timestamp"]) + 2_000_000_000
    with open(trace, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        for name, s0 in (("A_embed", 0), ("g_gemm", 3000)):
            w.writerow({"Kernel_Name": name, "Start_Timestamp": t + s0, "End_Timestamp": t + s0 + 2000,
                        "Agent_Id": "1", "Queue_Id": "0"})
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    for seg, n in (("0", 3), ("-1", 1)):
        out = tmp_path / f"out{seg}"
        subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats),
                        "--out", str(out), "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0",
                        "--segment", seg, str(trace)], check=True, capture_output=True)
        assert len(list(csv.DictReader(open(out / "steps.csv")))) == n


def test_geometry(tmp_path):
    # a 'prefill' kernel g_gemm with a large grid before the first anchor, then 2 steps whose g_gemm has a small grid
    rows, t = [], 1_000_000
    geo = {"Workgroup_Size_X": 256, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 2,
           "Arch_VGPR_Count": 128, "Accum_VGPR_Count": 0, "SGPR_Count": 96, "LDS_Block_Size": 65536, "Scratch_Size": 0}
    for name, grid in [("g_gemm", 256 * 1000)] + [("A_embed", 256), ("g_gemm", 256 * 30 + 1)] * 2:
        rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + 2000, Agent_Id="1", Queue_Id="0",
                         Grid_Size_X=grid))
        t += 5000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--detail", "--detail-step", "0",
                    "--symbol-geometry", str(trace)], check=True, capture_output=True)
    ks = list(csv.DictReader(open(out / "step_kernels.csv")))
    # Z = 2 doubles the workgroups; 30 full + 1 partial workgroup in x
    assert [(k["kernel"], int(k["grid_wg"]), int(k["wg_size"])) for k in ks] == [("A_embed", 2, 256), ("g_gemm", 62, 256)]
    assert (ks[1]["vgpr"], ks[1]["accum_vgpr"], ks[1]["sgpr"], ks[1]["lds_bytes"], ks[1]["scratch_bytes"]) == \
        ("128", "0", "96", "65536", "0")
    g = {r["kernel"]: r for r in csv.DictReader(open(out / "symbol_geometry.csv"))}
    assert (g["g_gemm"]["in_launches"], g["g_gemm"]["in_wg_max"], g["g_gemm"]["out_launches"], g["g_gemm"]["out_wg_max"]) \
        == ("2", "62", "1", "2000")
    assert g["A_embed"]["out_launches"] == "0"


def test_anchor_run_select(tmp_path):
    """--anchor-run: requests whose decodes are separated only by a short busy stretch (no long GPU idle)."""
    trace = tmp_path / "t_kernel_trace.csv"
    rows, t = [], 1_000_000
    for run, steps in enumerate((3, 4)):
        for _ in range(4):  # a 'prefill' of busy kernels with no anchor: the GPU never idles long
            rows.append({"Kernel_Name": "p_prefill", "Start_Timestamp": t, "End_Timestamp": t + 20_000_000,
                         "Agent_Id": "1", "Queue_Id": "0"})
            t += 20_000_000
        for _ in range(steps):  # decode steps 1 ms apart
            for name, dur in (("A_embed", 100_000), ("g_gemm", 800_000)):
                rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + dur,
                             "Agent_Id": "1", "Queue_Id": "0"})
                t += dur + 50_000
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    for run, n in (("0", 3), ("-1", 4)):
        out = tmp_path / f"out{run}"
        r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats),
                            "--out", str(out), "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0",
                            "--anchor-run", run, str(trace)],
                           check=True, capture_output=True, text=True)
        assert len(list(csv.DictReader(open(out / "steps.csv")))) == n
        assert r.stderr.count("[anchor-run]") == 2
