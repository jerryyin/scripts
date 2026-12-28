"""Non-GPU tests of analyze_trace.py's anchor step split and per-kernel detail (pytest)."""
import csv
import json
import os
import subprocess
import sys

import pytest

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
    assert (ks[1]["vgpr"], ks[1]["accum_vgpr"], ks[1]["sgpr"], ks[1]["lds_static_bytes"], ks[1]["scratch_bytes"]) == \
        ("128", "0", "96", "65536", "0")
    assert ks[1]["lds_bytes"] == ""  # the trace's LDS is the static size only (LDS_RULE): no total without --kernel-lds
    g = {r["kernel"]: r for r in csv.DictReader(open(out / "symbol_geometry.csv"))}
    assert (g["g_gemm"]["in_launches"], g["g_gemm"]["in_wg_max"], g["g_gemm"]["out_launches"], g["g_gemm"]["out_wg_max"]) \
        == ("2", "62", "1", "2000")
    assert g["A_embed"]["out_launches"] == "0"


def test_geometry_durations(tmp_path):
    """--geometry-durations REGEX: per symbol matching REGEX and workgroup count, the launches inside the analysed
    steps and their duration distribution; other symbols and launches before the first step are left out."""
    rows, t = [], 1_000_000
    geo = {"Workgroup_Size_X": 512, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 1}
    launches = [("attn", 300, 99)] + [("A_step", 1, 1), ("attn", 300, 10), ("attn", 600, 30), ("g_gemm", 8, 5)] * 3
    for i, (name, wg, us) in enumerate(launches):
        dur = us * 1000 + (i if name == "attn" and wg == 300 else 0)
        rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + dur, Agent_Id="1",
                         Queue_Id="0", Grid_Size_X=512 * wg))
        t += dur + 1000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--geometry-durations", "^attn$",
                    str(trace)], check=True, capture_output=True)
    g = [(r["kernel"], int(r["workgroups"]), int(r["launches"]), r["us_p50"])
         for r in csv.DictReader(open(out / "geometry_durations.csv"))]
    # the launch of 300 workgroups before the first step (99 us) is outside the analysed steps
    assert g == [("attn", 300, 3, "10.006"), ("attn", 600, 3, "30.000")]
    out2 = tmp_path / "out2"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out2),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--geometry-durations", "^attn$",
                    "--geometry-bins", "small=1-400,all=1-1000,none=2000-3000", str(trace)],
                   check=True, capture_output=True)
    b = [(r["kernel"], r["bin"], int(r["launches"]), r["workgroups_mean"], r["us_mean"], r["us_p50"])
         for r in csv.DictReader(open(out2 / "geometry_bins.csv"))]
    # pooled over the bin's workgroup counts; a bin without launches is left out
    assert b == [("attn", "small", 3, "300.0", "10.006", "10.006"), ("attn", "all", 6, "450.0", "20.003", "30.000")]
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(tmp_path / "out3"), "--step-mode", "anchor", "--anchor", "^A_", "--geometry-durations",
                        "^attn$", "--geometry-bins", "bad=5-1", str(trace)], capture_output=True, text=True)
    assert r.returncode != 0 and "bad bin" in r.stderr


def test_geometry_by_size_keeps_launch_configurations_apart(tmp_path):
    """--geometry-by-size (GEOMETRY_BY_SIZE_RULE): one symbol launched at the same grid with two workgroup sizes (a
    kernel at 4 and at 8 warps) gives one geometry_durations.csv row and one geometry_bins.csv row per size, each with
    its workgroup_size; without the flag they are pooled as before."""
    rows, t = [], 1_000_000
    geo = {"Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 1}
    launches = [("A_step", 64, 1, 1), ("rows", 256, 505, 30), ("rows", 512, 505, 20)] * 3
    for name, size, wg, us in launches:
        rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + us * 1000, Agent_Id="1",
                         Queue_Id="0", Workgroup_Size_X=size, Grid_Size_X=size * wg))
        t += us * 1000 + 1000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    base = [sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--step-mode", "anchor",
            "--anchor", "^A_", "--skip-steps", "0", "--geometry-durations", "^rows$", "--geometry-bins", "one=505-505"]
    subprocess.run(base + ["--out", str(tmp_path / "by"), "--geometry-by-size", str(trace)], check=True,
                   capture_output=True)
    g = [(r["kernel"], int(r["workgroups"]), int(r["workgroup_size"]), int(r["launches"]), r["us_p50"])
         for r in csv.DictReader(open(tmp_path / "by" / "geometry_durations.csv"))]
    assert g == [("rows", 505, 256, 3, "30.000"), ("rows", 505, 512, 3, "20.000")]
    b = [(r["kernel"], int(r["workgroup_size"]), r["bin"], int(r["launches"]), r["us_mean"])
         for r in csv.DictReader(open(tmp_path / "by" / "geometry_bins.csv"))]
    assert b == [("rows", 256, "one", 3, "30.000"), ("rows", 512, "one", 3, "20.000")]
    subprocess.run(base + ["--out", str(tmp_path / "pooled"), str(trace)], check=True, capture_output=True)
    pooled = list(csv.DictReader(open(tmp_path / "pooled" / "geometry_durations.csv")))
    assert "workgroup_size" not in pooled[0]
    assert [(r["kernel"], int(r["workgroups"]), int(r["launches"]), r["us_mean"]) for r in pooled] == \
        [("rows", 505, 6, "25.000")]


def test_geometry_context_keys_launches_by_the_latest_sibling_grid(tmp_path):
    """--geometry-context REGEX (GEOMETRY_CONTEXT_RULE): a kernel launched at one grid for several row counts (a loop
    over row blocks in one program) is keyed by the grid of the latest launch before it of a symbol matching REGEX (a
    sibling whose grid follows the rows); launches before any such sibling have an empty context_workgroups."""
    rows, t = [], 1_000_000
    geo = {"Workgroup_Size_X": 256, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 1}
    # (name, workgroups, us): a loop launch before any main launch, then main at 3 and at 6 row blocks, each followed by
    # the loop at one program a tile (the same grid, 505)
    launches = [("loop", 505, 7), ("main", 1515, 30), ("loop", 505, 10), ("loop", 505, 12),
                ("main", 3030, 60), ("loop", 505, 20), ("main", 3030, 62), ("loop", 505, 22)]
    for name, wg, us in launches:
        rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + us * 1000, Agent_Id="1",
                         Queue_Id="0", Grid_Size_X=256 * wg))
        t += us * 1000 + 1000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                    str(tmp_path / "out"), "--step-mode", "gap", "--skip-steps", "0", "--geometry-durations",
                    "^(loop|main)$", "--geometry-context", "^main$", "--geometry-bins", "one=505-505", str(trace)],
                   check=True, capture_output=True)
    g = [(r["kernel"], int(r["workgroups"]), r["context_workgroups"], int(r["launches"]), r["us_mean"])
         for r in csv.DictReader(open(tmp_path / "out" / "geometry_durations.csv"))]
    assert g == [("loop", 505, "", 1, "7.000"), ("loop", 505, "1515", 2, "11.000"), ("loop", 505, "3030", 2, "21.000"),
                 ("main", 1515, "", 1, "30.000"), ("main", 3030, "1515", 1, "60.000"),
                 ("main", 3030, "3030", 1, "62.000")]
    b = [(r["kernel"], r["context_workgroups"], int(r["launches"]))
         for r in csv.DictReader(open(tmp_path / "out" / "geometry_bins.csv"))]
    assert b == [("loop", "", 1), ("loop", "1515", 2), ("loop", "3030", 2)]
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(tmp_path / "bad"), "--geometry-context", "^main$", str(trace)], capture_output=True,
                       text=True)
    assert r.returncode != 0 and "give --geometry-durations too" in r.stderr


def test_launch_runs(tmp_path):
    """--launch-runs SYMBOL=JOIN: one call tiled over launches of the same Y workgroups, with only JOIN kernels between
    them, is one run (X summed); another Y, another symbol or any other kernel between ends a run; --launch-runs-mark
    keeps only the steps holding a marked kernel."""
    rows, t = [], 1_000_000
    base = {"Workgroup_Size_X": 128, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Z": 1,
            "Agent_Id": "1", "Queue_Id": "0"}
    # (name, x workgroups, y workgroups, us)
    step = [("A_mark", 1, 1, 1), ("qtile", 152, 865, 1500), ("select", 1, 1, 300), ("qtile", 152, 865, 1500),
            ("select", 1, 1, 300), ("qtile", 40, 865, 400), ("select", 1, 1, 10), ("pack", 1, 1, 9),
            ("qtile", 213, 615, 1600), ("select", 1, 1, 270), ("qtile", 13, 55, 90), ("other", 1, 1, 5)]
    for steps in (step, [("A_plain", 1, 1, 1), ("qtile", 152, 865, 1500)]):
        for name, wx, wy, us in steps:
            rows.append(dict(base, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + us * 1000,
                             Grid_Size_X=128 * wx, Grid_Size_Y=wy))
            t += us * 1000 + 1000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))

    def run(out, *extra):
        subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(out), "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0",
                        "--launch-runs", "^qtile$=^select$", *extra, str(trace)], check=True, capture_output=True)
        return [(r["kernel"], int(r["wg_y"]), int(r["run_wg_x"]), int(r["runs"]), int(r["launches"]), r["us_total"],
                 r["runs_per_step"]) for r in csv.DictReader(open(out / "launch_runs.csv"))]

    assert run(tmp_path / "all") == [
        ("qtile", 55, 13, 1, 1, "90.0", "0.5000"),
        ("qtile", 615, 213, 1, 1, "1600.0", "0.5000"),
        ("qtile", 865, 152, 1, 1, "1500.0", "0.5000"),  # the unmarked step's one-launch run
        ("qtile", 865, 344, 1, 3, "3400.0", "0.5000"),  # 152 + 152 + 40 x workgroups: one call of 1,376 rows
    ]
    assert run(tmp_path / "marked", "--launch-runs-mark", "^A_mark$") == [
        ("qtile", 55, 13, 1, 1, "90.0", "1.0000"),
        ("qtile", 615, 213, 1, 1, "1600.0", "1.0000"),
        ("qtile", 865, 344, 1, 3, "3400.0", "1.0000"),
    ]
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(tmp_path / "bad"), "--step-mode", "anchor", "--anchor", "^A_", "--launch-runs", "^qtile$",
                        str(trace)], capture_output=True, text=True)
    assert r.returncode != 0 and "SYMBOL_REGEX=JOIN_REGEX" in r.stderr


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


def test_detail_steps_and_utc(tmp_path):
    """--detail-steps writes one step_kernels CSV per selected step (match:REGEX, indices, all) with
    detail/index.csv, and --clock-offset adds each step's UTC start to steps.csv and the index."""
    trace = tmp_path / "t_kernel_trace.csv"
    _write_trace(trace)
    rows = list(csv.DictReader(open(trace)))
    # step 1 also runs an extend kernel X_extend after its argmax
    rows2 = list(rows)
    second = [i for i, r in enumerate(rows) if r["Kernel_Name"] == "s_argmax"][1]
    t = int(rows[second]["End_Timestamp"]) + 1000
    rows2.insert(second + 1, {"Kernel_Name": "X_extend", "Start_Timestamp": t, "End_Timestamp": t + 2000,
                              "Agent_Id": "1", "Queue_Id": "0"})
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows2)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    base = [sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--step-mode",
            "anchor", "--anchor", "^A_", "--skip-steps", "0", "--clock-offset", "1700000000"]
    out = tmp_path / "m"
    subprocess.run(base + ["--out", str(out), "--detail-steps", "match:^X_", str(trace)], check=True,
                   capture_output=True)
    idx = list(csv.DictReader(open(out / "detail" / "index.csv")))
    assert [int(r["step"]) for r in idx] == [1]
    ks = list(csv.DictReader(open(out / "detail" / idx[0]["file"])))
    assert [k["kernel"] for k in ks][-1] == "X_extend" and len(ks) == 7
    steps = list(csv.DictReader(open(out / "steps.csv")))
    # step 0 starts at 1,000,000 ns = 1,000 us after the clock's zero
    assert steps[0]["start_utc"] == "2023-11-14T22:13:20.001000Z"
    assert idx[0]["start_utc"] == steps[1]["start_utc"]
    assert idx[0]["grid_match"] == ""
    out4 = tmp_path / "g"
    subprocess.run(base + ["--out", str(out4), "--detail-steps", "match:^X_", "--detail-grid", "^X_", str(trace)],
                   check=True, capture_output=True)
    assert list(csv.DictReader(open(out4 / "detail" / "index.csv")))[0]["grid_match"] == ""  # no geometry columns
    out2 = tmp_path / "i"
    subprocess.run(base + ["--out", str(out2), "--detail-steps", "0,2", str(trace)], check=True, capture_output=True)
    assert [int(r["step"]) for r in csv.DictReader(open(out2 / "detail" / "index.csv"))] == [0, 2]
    out3 = tmp_path / "a"
    subprocess.run(base + ["--out", str(out3), "--detail-steps", "all", str(trace)], check=True, capture_output=True)
    assert len(list(csv.DictReader(open(out3 / "detail" / "index.csv")))) == 3


def test_detail_grid(tmp_path):
    """--detail-grid: index.csv's grid_match is the largest workgroup count of the step's kernels matching the
    regex (the same kernel at 128 rows, e.g. a narrowed layer, does not hide the 2,985-token launch)."""
    rows, t = [], 1_000_000
    for step, tokens in enumerate((0, 2985)):
        names = [("A_anchor", 64)] + ([("X_per_token", 128), ("X_per_token", tokens)] if tokens else [])
        for name, grid in names:
            rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + 1000, "Agent_Id": "1",
                         "Queue_Id": "0", "Workgroup_Size_X": 256, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1,
                         "Grid_Size_X": grid * 256, "Grid_Size_Y": 1, "Grid_Size_Z": 1})
            t += 2000
    trace = tmp_path / "g_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    out = tmp_path / "o"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                    str(out), "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--detail-steps", "all",
                    "--detail-grid", "^X_per_token$", str(trace)], check=True, capture_output=True)
    idx = list(csv.DictReader(open(out / "detail" / "index.csv")))
    assert [r["grid_match"] for r in idx] == ["", "2985"]


def test_kernel_stats(tmp_path):
    """--kernel-stats: per symbol over every rank's analysed steps, dispatches, duration distribution and geometry."""
    rows, t = [], 1_000_000
    geo = {"Workgroup_Size_X": 256, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 1,
           "Arch_VGPR_Count": 128, "Accum_VGPR_Count": 0, "SGPR_Count": 96, "LDS_Block_Size": 65536, "Scratch_Size": 0}
    for agent in ("1", "2"):
        t = 1_000_000
        for step in range(4):
            for name, dur, wg in [("A_embed", 1000, 1), ("g_gemm", 1000 * (step + 1), 10 * (step + 1)), ("s_argmax", 500, 1)]:
                rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + dur, Agent_Id=agent,
                                 Queue_Id="0", Grid_Size_X=256 * wg))
                t += dur + 100
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--kernel-stats", str(trace)],
                   check=True, capture_output=True)
    ks = {r["kernel"]: r for r in csv.DictReader(open(out / "kernel_stats.csv"))}
    g = ks["g_gemm"]
    # 2 ranks x 4 steps; durations 1, 2, 3, 4 us on each rank
    assert (g["ranks"], g["dispatches"], g["dispatches_per_rank_step"], g["total_us"]) == ("2", "8", "1.000", "20.0")
    assert (g["mean_us"], g["p10_us"], g["p50_us"], g["p90_us"], g["max_us"]) == ("2.50", "1.00", "2.00", "4.00", "4.00")
    assert (g["grid_wg_min"], g["grid_wg_median"], g["grid_wg_max"], g["wg_size"], g["vgpr"], g["lds_static_bytes"],
            g["lds_bytes"]) == ("10", "20", "40", "256", "128", "65536", "")
    # 2 x (10 + 20 + 30 + 40) workgroups in 20 us: 100 ns a workgroup
    assert (g["grid_wg_total"], g["ns_per_wg"]) == ("200", "100.00")
    assert list(ks)[0] == "g_gemm"  # sorted by total time


def test_queue_stats(tmp_path):
    """--queue-stats: dispatches and us per rank, hardware queue and category over the analysed steps."""
    rows, t = [], 1_000_000
    for step in range(3):
        for name, queue in (("A_embed", "7"), ("g_gemm", "7"), ("g_gemm", "10"), ("s_argmax", "10")):
            rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + 1000, "Agent_Id": "1",
                         "Queue_Id": queue})
            t += 2000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [{"category": "gemm", "regex": "gemm"}], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--queue-stats", str(trace)],
                   check=True, capture_output=True)
    qs = [(r["queue"], r["category"], r["dispatches"], r["total_us"])
          for r in csv.DictReader(open(out / "queue_stats.csv"))]
    # queues in numeric order (7 before 10), categories in the map's order
    assert qs == [("7", "gemm", "3", "3.0"), ("7", "other", "3", "3.0"), ("10", "gemm", "3", "3.0"),
                  ("10", "other", "3", "3.0")]
    report = (out / "report.md").read_text()
    assert "| r0:agent1 | 2 | gemm | 2: 7=3, 10=3 |" in report


LDS_FIXTURES = os.path.join(HERE, "fixtures", "lds")


def test_traced_lds_is_static_and_the_total_comes_from_kernel_lds(tmp_path):
    """r9-c-trace's rocprofv3 rows (TokenSpeed ef2d47b2's ancestor 8ff75853, DEP8 C=1024): LDS_Block_Size is the
    descriptor's static size, 0 for the Gluon selected attention whose Triton metadata says shared 100352 (dynamic,
    given at launch; its .amdgcn's .group_segment_fixed_size is 0) and 43008 / 147456 for hipBLASLt's static LDS.
    The reduction labels the traced value lds_static_bytes and fills lds_bytes only from --kernel-lds."""
    trace = os.path.join(LDS_FIXTURES, "r9-c-trace-ts-dep8-c1024_kernel_trace.csv")
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    lds_map = tmp_path / "lds.json"
    lds_map.write_text(json.dumps({"gluon_mm_mxfp8_gfx950": 32768}))
    base = [sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--step-mode", "gap",
            "--gap-us", "100000", "--skip-steps", "0", "--detail", "--kernel-stats"]
    for name, extra in (("plain", []), ("joined", ["--kernel-lds", os.path.join(LDS_FIXTURES, "triton-cache"),
                                                   "--kernel-lds", str(lds_map)])):
        out = tmp_path / name
        subprocess.run(base + ["--out", str(out)] + extra + [trace], check=True, capture_output=True)
        rows = {r["kernel"][:40]: r for r in csv.DictReader(open(out / "step_kernels.csv"))}
        stats = {r["kernel"][:40]: r for r in csv.DictReader(open(out / "kernel_stats.csv"))}
        attn, gemm = "gluon_dsv41_selected_attention_gfx950", "Cijk_Alik_Bljk_BSS_BH_Bias_S_HA_S_SAV_Us"
        assert (rows[attn]["lds_static_bytes"], rows[gemm]["lds_static_bytes"]) == ("0", "43008")
        assert stats[attn]["lds_static_bytes"] == "0"
        want = ("100352", "32768") if name == "joined" else ("", "")
        assert (rows[attn]["lds_bytes"], rows["gluon_mm_mxfp8_gfx950"]["lds_bytes"]) == want
        assert (stats[attn]["lds_bytes"], stats["gluon_mm_mxfp8_gfx950"]["lds_bytes"]) == want
        assert rows[gemm]["lds_bytes"] == ""  # not named by any --kernel-lds source: unknown, never 0


def test_kernel_lds_leaves_a_symbol_cached_with_two_sizes_unknown(tmp_path):
    sys.path.insert(0, HERE)
    try:
        import analyze_trace
    finally:
        sys.path.pop(0)
    for d, shared in (("A", 1024), ("B", 2048), ("C", 512)):
        (tmp_path / d).mkdir()
        name = "k_two" if d != "C" else "k_one"
        (tmp_path / d / f"{name}.json").write_text(json.dumps({"name": name, "shared": shared}))
    (tmp_path / "C" / "k_one.amdgcn").write_text("    .group_segment_fixed_size: 256\n")
    assert analyze_trace.kernel_lds([str(tmp_path)]) == {"k_two": None, "k_one": 768}
    assert analyze_trace.lds_of("k_one(int, float)", {"k_one": 768}) == 768


def test_kernel_stats_context_and_step_mark(tmp_path):
    """--stats-context splits a symbol's row by the next kernel on its queue; --stats-step-mark splits every row by
    whether the step holds a marked kernel and counts dispatches per step of that kind."""
    rows = []
    t = 1_000_000
    # step 0 and 1: decode (r before q_attn on queue 0, r before idx on queue 1); step 2: prefill (P marks it,
    # r before q_attn and r after P at the queue's end)
    steps = [[("A", 0), ("r", 0), ("idx", 1), ("r", 1), ("q_attn", 0)],
             [("A", 0), ("r", 0), ("r", 1), ("idx", 1), ("q_attn", 0)],
             [("A", 0), ("r", 0), ("q_attn", 0), ("P", 0), ("r", 0)]]
    for step in steps:
        for name, queue in step:
            rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + 1000, "Agent_Id": "1",
                         "Queue_Id": str(queue)})
            t += 1100
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A$", "--skip-steps", "0", "--kernel-stats",
                    "--stats-context", "^r$", "--stats-step-mark", "^P$", str(trace)], check=True, capture_output=True)
    ks = {r["kernel"]: (r["dispatches"], r["dispatches_per_rank_step"]) for r in csv.DictReader(open(out / "kernel_stats.csv"))}
    assert ks["r | prev=A | next=q_attn | step=unmarked"] == ("2", "1.000")
    # step 0's queue-1 r follows idx and ends queue 1; step 1's starts queue 1 and precedes idx (same queue),
    # not q_attn
    assert ks["r | prev=idx | next=- | step=unmarked"] == ("1", "0.500")
    assert ks["r | prev=- | next=idx | step=unmarked"] == ("1", "0.500")
    assert ks["r | prev=A | next=q_attn | step=marked"] == ("1", "1.000")
    assert ks["r | prev=P | next=- | step=marked"] == ("1", "1.000")
    assert ks["q_attn | step=marked"] == ("1", "1.000")
    assert ks["A | step=unmarked"] == ("2", "1.000")
    # a split row keeps its symbol's LDS; the options split --kernel-stats rows only
    sys.path.insert(0, HERE)
    try:
        import analyze_trace
    finally:
        sys.path.pop(0)
    lds_out = tmp_path / "lds.csv"
    analyze_trace.write_kernel_stats(str(lds_out), {"r | prev=A | next=- | step=marked": {
        "dur": [1.0], "ranks": {"0"}, "geo": [], "geo_us": 0.0}}, 1, {"r": 512}, {"marked": 1, "unmarked": 0},
        suffixed=True)
    assert next(csv.DictReader(open(lds_out)))["lds_bytes"] == "512"
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(out), "--stats-context", "^r$", str(trace)], capture_output=True, text=True)
    assert r.returncode == 2 and "give --kernel-stats too" in r.stderr


ROCPROF_FIXTURES = os.path.join(HERE, "fixtures", "rocprof")


def test_a_gzipped_rocprof_csv_reads_as_its_unpacked_form(tmp_path):
    """A campaign keeps every rocprofv3 kernel trace gzipped (<pid>_kernel_trace.csv.gz); analyze_trace.py reads it in
    place (it opened any .gz as a Chrome JSON trace and failed with JSONDecodeError: Extra data, r7-sx). The fixture is
    the first 40 kernels of one rank of a real trace (rocprofv3's quoted header, Agent_Id "Agent 2", two hardware
    queues); every output of every mode is byte for byte the unpacked form's."""
    import gzip
    import shutil
    gz = os.path.join(ROCPROF_FIXTURES, "r7-trace2-890994-head40_kernel_trace.csv.gz")
    plain = tmp_path / "r7-trace2-890994-head40_kernel_trace.csv"
    with gzip.open(gz, "rb") as f, open(plain, "wb") as g:
        shutil.copyfileobj(f, g)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [{"category": "gemm", "regex": "gluon_mm|Cijk"},
                                               {"category": "mhc", "regex": "mhc"}], "default": "other"}))
    modes = {
        "gap": ["--step-mode", "gap", "--gap-us", "5", "--skip-steps", "0", "--detail", "--symbol-geometry",
                "--kernel-stats", "--queue-stats", "--detail-steps", "all", "--detail-grid", "^gluon_mm"],
        "anchor": ["--step-mode", "anchor", "--anchor", "^gluon_mhc_mixes_project", "--skip-steps", "0",
                   "--layer-anchor", "^gluon_mhc_apply_pre", "--detail", "--kernel-stats", "--stats-context",
                   "^gluon_mm", "--stats-step-mark", "^Cijk", "--queue-stats", "--clock-offset", "1700000000"],
    }
    for mode, extra in modes.items():
        outs = {}
        for form, trace in (("gz", gz), ("plain", str(plain))):
            out = tmp_path / f"{mode}-{form}"
            r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats),
                                "--out", str(out), *extra, trace], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            outs[form] = (out, r.stdout)
        files = {form: sorted(str(p.relative_to(o)) for p in o.rglob("*") if p.is_file()) for form, (o, _) in outs.items()}
        assert files["gz"] == files["plain"] and "steps.csv" in files["gz"] and "kernel_stats.csv" in files["gz"]
        for name in files["gz"]:
            assert (outs["gz"][0] / name).read_bytes() == (outs["plain"][0] / name).read_bytes(), (mode, name)
        assert outs["gz"][1] == outs["plain"][1]
    # the rows are read, with their geometry: 40 kernels on rank r0:agentAgent 2, queues 1 and 4
    out = tmp_path / "gap-gz"
    steps = list(csv.DictReader(open(out / "steps.csv")))
    assert {s["rank"] for s in steps} == {"r0:agentAgent 2"}
    assert sum(int(s["n_kernels"]) for s in steps) == 40
    assert {r["queue"] for r in csv.DictReader(open(out / "queue_stats.csv"))} == {"1", "4"}
    ks = {r["kernel"]: r for r in csv.DictReader(open(out / "kernel_stats.csv"))}
    assert ks["_copy_page_table_kernel"]["dispatches"] == "4"
    assert ks["gluon_dsv41_selected_attention_waves_gfx950"]["grid_wg_min"] != ""


def _write_pass_trace(path):
    """Two ranks (agents 1, 2), two collection windows 2 s apart. Window 0: a decode pass (anchors A and Atape, then a
    graph replay of two segments: correlation IDs 10 and 11, the exchange MegaX in the second), a prompt pass (A,
    compute_pos, kernels launched one by one, a 150-us gap and the exchange), and a decode pass with no next pass in
    the window; window 1: two decode passes. Rank 2's prompt pass has no compute_pos of its own."""
    dec = [("A", 0, 2, 1), ("Atape", 2, 3, 2), ("g1", 3, 13, 10), ("g2", 13, 20, 10), ("MegaX", 25, 35, 11),
           ("g3", 35, 40, 11)]
    mix = [("A", 0, 2, 20), ("compute_pos", 2, 4, 21), ("k1", 4, 104, 22), ("k2", 254, 300, 23),
           ("MegaX", 300, 400, 24)]
    rows = []
    for agent in ("1", "2"):
        t, base = 1_000_000, 0
        for win, passes in ((0, [(dec, 50), (mix, 420), (dec, 50)]), (1, [(dec, 50), (dec, 50)])):
            if win == 1:
                t += 2_000_000_000
            for ks, wall in passes:
                for name, s, e, c in ks:
                    if agent == "2" and name == "compute_pos":
                        continue
                    rows.append({"Kind": "KERNEL_DISPATCH", "Agent_Id": agent, "Queue_Id": "1",
                                 "Correlation_Id": str(c + base), "Kernel_Name": name,
                                 "Start_Timestamp": t + s * 1000, "End_Timestamp": t + e * 1000})
                base += 100
                t += wall * 1000
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_pass_busy_per_kind_launch_mode_and_gaps(tmp_path):
    """--pass-busy (PASS_BUSY_RULE) with --trace-windows, --anchor-merge-us and joint --pass-kind typing: each window's
    last pass is dropped; a decode pass is 50 us of wall, 35 busy (10 of it the exchange), a 5-us gap before its second
    graph segment and a 10-us tail, graph-issued (32 of 35 us of kernel time); a prompt pass is 420 us, launched kernel
    by kernel, with a 150-us host-launch gap; rank 2's pass without compute_pos is a prompt pass only jointly."""
    trace = tmp_path / "t_kernel_trace.csv"
    _write_pass_trace(trace)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))

    def run(out, *extra):
        r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats),
                            "--out", str(out), "--step-mode", "anchor", "--anchor", "^A$|^Atape$",
                            "--anchor-merge-us", "5", "--trace-windows", "all", "--pass-kind", "mix=^compute_pos$",
                            "--pass-kind-default", "decode-only", "--pass-busy", "--pass-collective", "^MegaX",
                            *extra, str(trace)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return {(row["rank"], row["kind"]): row for row in csv.DictReader(open(out / "pass_busy.csv"))}

    rows = run(tmp_path / "joint", "--pass-kind-joint-us", "3")
    steps = list(csv.DictReader(open(tmp_path / "joint" / "steps.csv")))
    assert len(steps) == 6 and [s["kind"] for s in steps if s["rank"].endswith("agent2")] == ["decode-only", "mix",
                                                                                               "decode-only"]
    d, m = rows[("all ranks", "decode-only")], rows[("all ranks", "mix")]
    assert int(d["passes"]) == 4 and int(m["passes"]) == 2
    assert float(d["wall_ms_mean"]) == pytest.approx(0.050) and float(d["busy_ms_mean"]) == pytest.approx(0.035)
    assert float(d["idle_in_span_ms_mean"]) == pytest.approx(0.005) and float(d["tail_ms_mean"]) == pytest.approx(0.010)
    assert float(d["exchange_ms_mean"]) == pytest.approx(0.010)
    assert float(d["idle_ms_<10"]) == pytest.approx(0.005) and float(d["idle_ms_10-100"]) == pytest.approx(0.010)
    assert float(d["idle_ms_before_graph_segment_start"]) == pytest.approx(0.005)
    assert float(d["graph_time_share"]) == pytest.approx(32 / 35, abs=1e-4) and d["launch_mode"] == "graph replay"
    assert float(d["graph_segments"]) == pytest.approx(2.0) and float(d["host_dispatches"]) == pytest.approx(2.0)
    assert float(m["wall_ms_mean"]) == pytest.approx(0.420) and float(m["busy_ms_mean"]) == pytest.approx(0.249)
    assert float(m["idle_ms_100-1000"]) == pytest.approx(0.150) and m["launch_mode"] == "kernel by kernel"
    assert float(m["idle_ms_before_host_launch"]) == pytest.approx(0.151)   # rank 2 adds a 2-us gap: no compute_pos
    assert float(m["exchange_ms_mean"]) == pytest.approx(0.100)
    gaps = list(csv.DictReader(open(tmp_path / "joint" / "pass_gaps.csv")))
    assert (gaps[0]["kind"], gaps[0]["position"], gaps[0]["previous_kernel"], gaps[0]["next_kernel"],
            gaps[0]["ended_by"]) == ("mix", "inside", "k1", "k2", "host launch")
    assert float(gaps[0]["ms_per_pass"]) == pytest.approx(0.150)
    assert "Busy time per kind of pass" in (tmp_path / "joint" / "report.md").read_text()
    # without joint typing rank 2's prompt pass is its own kind, decode-only
    alone = run(tmp_path / "alone")
    assert int(alone[("all ranks", "mix")]["passes"]) == 1 and int(alone[("all ranks", "decode-only")]["passes"]) == 5


def test_pass_segments_key_each_segment_start_by_its_neighbours(tmp_path):
    """--pass-segments (with --pass-busy): a decode pass of _write_pass_trace replays two graph segments, the first
    (g1, correlation 10) right after the host-launched Atape with no idle, the second (MegaX, correlation 11) after g2
    with 5 us of idle; the prompt pass is launched kernel by kernel, so it has none. Without --pass-busy it is refused."""
    trace = tmp_path / "t_kernel_trace.csv"
    _write_pass_trace(trace)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    base = [sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--step-mode", "anchor",
            "--anchor", "^A$|^Atape$", "--anchor-merge-us", "5", "--trace-windows", "all", "--pass-kind",
            "mix=^compute_pos$", "--pass-kind-default", "decode-only", "--pass-kind-joint-us", "3"]
    out = tmp_path / "seg"
    r = subprocess.run(base + ["--out", str(out), "--pass-busy", "--pass-segments", str(trace)], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(out / "pass_segments.csv")))
    assert {row["kind"] for row in rows} == {"decode-only"}
    got = {(row["previous_kernel"], row["first_kernel"]): row for row in rows}
    assert set(got) == {("Atape", "g1"), ("g2", "MegaX")}
    for row in rows:
        assert float(row["starts_per_pass"]) == pytest.approx(1.0) and int(row["starts"]) == 4
        assert (row["previous_queue"], row["first_queue"], row["queue_change"]) == ("1", "1", "0")
    assert float(got[("g2", "MegaX")]["idle_ms_per_pass"]) == pytest.approx(0.005)
    assert float(got[("Atape", "g1")]["idle_ms_per_pass"]) == pytest.approx(0.0)
    grouped = tmp_path / "grouped"
    r = subprocess.run(base + ["--out", str(grouped), "--pass-busy", "--pass-segments", "--segment-group",
                               "exchange=>MegaX$", "--segment-group", "never=^nothing>", str(trace)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    groups = {(row["kind"], row["group"]): row for row in csv.DictReader(open(grouped / "pass_segment_groups.csv"))}
    assert set(groups) == {("decode-only", "exchange"), ("decode-only", "other")}
    assert float(groups[("decode-only", "exchange")]["idle_ms_per_pass"]) == pytest.approx(0.005)
    assert float(groups[("decode-only", "other")]["starts_per_pass"]) == pytest.approx(1.0)
    bad = subprocess.run(base + ["--out", str(tmp_path / "bad"), "--pass-segments", str(trace)], capture_output=True,
                         text=True)
    assert bad.returncode != 0 and "--pass-segments needs --pass-busy" in bad.stderr


def test_step_excess_splits_the_marked_steps_excess(tmp_path):
    """r3-e1: --step-excess. Five anchor steps of A (1 ms) + g (4 ms) then 1 ms idle (6 ms a step); steps 1 and 3 also
    carry a transfer kernel n (2 ms) and a copy c (0.5 ms) after g and 1.5 ms more idle (10 ms a step). The others'
    median wall is 6 ms, so the two marked steps exceed it by 8 ms: 4 ms of transfer, 1 ms of copies, 3 ms of idle.
    The last step's wall is its GPU span (no next anchor), so a --step-excess-max-ms below it leaves only full steps."""
    rows, t = [], 1_000_000
    for step in range(5):
        seq = [("A_embed", 1000, 0), ("g_gemm", 4000, 0)]
        if step in (1, 3):
            seq += [("nccl_x", 2000, 0), ("c_copyBuffer", 500, 1500)]
        for name, dur, gap_after in seq:  # us, written in ns as rocprofv3 does
            rows.append({"Kernel_Name": name, "Start_Timestamp": t, "End_Timestamp": t + dur * 1000, "Agent_Id": "1",
                         "Queue_Id": "0"})
            t += (dur + gap_after) * 1000
        t += 1_000_000
    trace = tmp_path / "t_kernel_trace.csv"
    with open(trace, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [{"category": "comm", "regex": "^nccl"},
                                               {"category": "copy", "regex": "copyBuffer"},
                                               {"category": "gemm", "regex": "gemm"}], "default": "other"}))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--step-excess", "^nccl",
                    str(trace)], check=True, capture_output=True)
    (r,) = list(csv.DictReader(open(out / "step_excess.csv")))
    assert (r["marked"], r["unmarked"]) == ("2", "3")
    # the unmarked steps: 6, 6 and the last one's 5 ms span: median 6 ms
    assert r["base_wall_us"] == "6000.0" and r["excess_wall_us"] == "8000.0"
    assert (r["excess_comm"], r["excess_copy"], r["excess_idle_us"], r["excess_gemm"]) == ("4000.0", "1000.0",
                                                                                           "3000.0", "0.0")
    assert r["excess_rest_us"] == "0.0"
    report = (out / "report.md").read_text()
    assert "| r0:agent1 | 2 | 3 | 6.00 | 8.0 | 3.0 | 4.0 | 1.0 | 0.0 |" in report
    out2 = tmp_path / "out2"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out", str(out2),
                    "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0", "--step-excess", "^nccl",
                    "--step-excess-max-ms", "5.5", str(trace)], check=True, capture_output=True)
    (r2,) = list(csv.DictReader(open(out2 / "step_excess.csv")))
    assert (r2["marked"], r2["unmarked"], r2["excess_wall_us"]) == ("0", "1", "")


def test_geometry_rank_ratio(tmp_path):
    """--geometry-rank-ratio N (GEOMETRY_RANK_RATIO_RULE): per launch shape every rank launched at least N times, each
    rank's p50 over the ranks' median p50, and per rank the time-weighted mean ratio and its excess in us a rank-step;
    a shape one rank lacks (or launched fewer than N times) is left out."""
    cats = tmp_path / "cats.json"
    cats.write_text(json.dumps({"categories": [], "default": "other"}))
    geo = {"Workgroup_Size_X": 256, "Workgroup_Size_Y": 1, "Workgroup_Size_Z": 1, "Grid_Size_Y": 1, "Grid_Size_Z": 1}
    traces = []
    # three ranks, two steps each: gemm (10 workgroups) 10 / 10 / 12 us, norm (4 workgroups) 4 / 5 / 4 us;
    # rank 2 alone also launches "odd" (a shape the others lack)
    for agent, (g_us, n_us) in enumerate([(10, 4), (10, 5), (12, 4)]):
        rows, t = [], 1_000_000
        for _step in range(2):
            launches = [("A_step", 1, 1), ("gemm", 10, g_us), ("norm", 4, n_us)]
            if agent == 2:
                launches.append(("odd", 7, 3))
            for name, wg, us in launches:
                rows.append(dict(geo, Kernel_Name=name, Start_Timestamp=t, End_Timestamp=t + us * 1000,
                                 Agent_Id=str(agent + 2), Queue_Id="0", Grid_Size_X=256 * wg))
                t += us * 1000 + 1000
            t += 10_000
        trace = tmp_path / f"{agent}_kernel_trace.csv"
        with open(trace, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        traces.append(str(trace))
    out = tmp_path / "out"
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                    str(out), "--step-mode", "anchor", "--anchor", "^A_", "--skip-steps", "0",
                    "--geometry-durations", "^(gemm|norm|odd)$", "--geometry-rank-ratio", "2"] + traces,
                   check=True, capture_output=True)
    rows = list(csv.DictReader(open(out / "geometry_rank_ratio.csv")))
    shapes = {(r["kernel"], r["workgroups"], r["rank"]): r for r in rows if r["kernel"] not in ("all", "median")}
    assert {k[0] for k in shapes} == {"gemm", "norm"}  # "odd" is on one rank only
    ranks = sorted({r["rank"] for r in rows})
    assert len(ranks) == 3
    # gemm: p50s 10, 10, 12 -> median 10; norm: 4, 5, 4 -> median 4
    assert [shapes[("gemm", "10", rk)]["ratio"] for rk in ranks] == ["1.0000", "1.0000", "1.2000"]
    assert [shapes[("norm", "4", rk)]["ratio"] for rk in ranks] == ["1.0000", "1.2500", "1.0000"]
    allrow = {r["rank"]: r for r in rows if r["kernel"] == "all"}
    medrow = {r["rank"]: r["ratio"] for r in rows if r["kernel"] == "median"}
    # the median of each rank's two ratios
    assert [medrow[rk] for rk in ranks] == ["1.0000", "1.1250", "1.1000"]
    # weights: gemm 10 us x 1 launch a step, norm 4 x 1: rank 1 (5 + 0 x 10) / 14 -> (10 x 1 + 4 x 1.25) / 14
    assert allrow[ranks[1]]["ratio"] == f"{(10 * 1.0 + 4 * 1.25) / 14:.4f}"
    assert allrow[ranks[2]]["ratio"] == f"{(10 * 1.2 + 4 * 1.0) / 14:.4f}"
    # excess, us a rank-step: (p50 - median) x launches a step
    assert [allrow[rk]["excess_us_per_step"] for rk in ranks] == ["0.000", "1.000", "2.000"]
    assert {r["excess_us_per_step"] for r in rows if r["kernel"] != "all"} == {""}
    report = (out / "report.md").read_text()
    assert "Each rank at equal launch shape (--geometry-rank-ratio 2)" in report and "2 launch shapes" in report
    assert "the 2 of 2 shapes with the largest time share" in report
    r = subprocess.run([sys.executable, os.path.join(HERE, "analyze_trace.py"), "--categories", str(cats), "--out",
                        str(tmp_path / "out2"), "--step-mode", "anchor", "--anchor", "^A_", "--geometry-rank-ratio", "2",
                        traces[0]], capture_output=True, text=True)
    assert r.returncode != 0 and "--geometry-durations" in r.stderr
