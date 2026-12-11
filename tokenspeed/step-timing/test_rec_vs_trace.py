"""rec_vs_trace.py on a fixture cut from dsv41-mi355-c64-384's kept points (fixtures/rec_vs_trace/r11-layers-0-1.json:
layers 0 and 1 of the r11-rec hour's and the r10-eplb proxy's expert-load records, each summed over its 8 files, the
r11-rec plan's map, r11-trace's MegaMoECombine late ranks and the expert-placement rows r11-rec printed). The join's
rows for those layers must read as r11-rec's report printed them. Torch on the CPU only; no device."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
TOOL = HERE / "rec_vs_trace.py"
FIXTURE = HERE / "fixtures" / "rec_vs_trace" / "r11-layers-0-1.json"


@pytest.fixture()
def inputs(tmp_path):
    fx = json.loads(FIXTURE.read_text())
    paths = {}
    for side in ("hour", "proxy"):
        d = tmp_path / side
        d.mkdir()
        rec = {k: torch.tensor(v, dtype=torch.int64) for k, v in fx[side].items() if k.endswith("_count")}
        rec["ep_size"] = fx[side]["ep_size"]
        torch.save(rec, d / "summed-DP0-TP0.expert-load.pt")
        paths[side + "_records"] = d
        (tmp_path / f"{side}.json").write_text(json.dumps({"rows": fx[side + "_rows"]}))
        paths[side + "_json"] = tmp_path / f"{side}.json"
    torch.save({"physical_to_logical_map": torch.tensor(fx["plan"], dtype=torch.int64)}, tmp_path / "plan.pt")
    paths["plan"] = tmp_path / "plan.pt"
    (tmp_path / "skew.json").write_text(json.dumps(fx["skew"]))
    paths["skew"] = tmp_path / "skew.json"
    return paths


def run(*args):
    done = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_join_reads_as_r11_rec_printed(inputs):
    out = run("--hour-json", inputs["hour_json"], "--hour-records", inputs["hour_records"],
              "--proxy-json", inputs["proxy_json"], "--proxy-records", inputs["proxy_records"],
              "--skew-json", inputs["skew"], "--eval-plan", f"r11-hour-plan={inputs['plan']}")
    lines = out.splitlines()
    # r11-rec's report, section 3.2, rows of layers 0 and 1 (the Pearson r from the summed rank loads)
    assert "| 0 | 1.3702 | 0 | 1.0000 | 1.0000 | 1.3849 | 0 | +0.940 | 0 (1.00) | 0 (1.00) | 213.7 / 406.0 |" in lines
    assert "| 1 | 1.3384 | 6 | 1.0000 | 1.0000 | 1.3415 | 6 | +0.833 | 6 (1.00) | 6 (1.00) | 194.1 / 354.9 |" in lines
    assert "hour busiest rank = trace late rank: decode 2/2 (where the late share >= 0.9: 2/2), Mix 2/2 (share >= 0.9: 2/2)" in lines
    assert "hour busiest rank = proxy busiest rank: 2/2; r(hour, proxy) per layer: median +0.940, min +0.833, max +0.940" in lines
    # the plan levels both layers: its busiest/mean on the hour's logical counts is 1 (r11-rec: 1.000 1.000 there)
    assert ("plan r11-hour-plan on the hour's load: busiest/mean mean over 2 layers 1.0000, max 1.0000; "
            "per layer 1.000 1.000") in lines


def test_rank_loads_trivial_placement(tmp_path):
    """Rank = physical slot // (slots / ep_size), summed over the records' files."""
    sys.path.insert(0, str(HERE))
    try:
        import rec_vs_trace as rv
    finally:
        sys.path.remove(str(HERE))
    for i in range(2):
        torch.save({"physical_count": torch.arange(8, dtype=torch.int64).view(1, 8) * (i + 1), "ep_size": 2},
                   tmp_path / f"r{i}.expert-load.pt")
    loads, n = rv.rank_loads(tmp_path)
    assert n == 2 and loads.tolist() == [[3 * (0 + 1 + 2 + 3), 3 * (4 + 5 + 6 + 7)]]


def test_late_only_records_against_late_ranks(inputs, tmp_path):
    """--late-only: no expert-placement JSON or proxy; each layer's busiest rank and busiest/mean from the records,
    the match counts per step type and the share of each step type's Combine peer wait in the matching layers."""
    out = run("--late-only", "--hour-records", inputs["hour_records"], "--skew-json", inputs["skew"])
    lines = out.splitlines()
    assert "| 0 | 1.3702 | 0 | 0 (1.00) = | 0 (1.00) = | 213.7 / 406.0 |" in lines
    assert "| 1 | 1.3384 | 6 | 6 (1.00) = | 6 (1.00) = | 194.1 / 354.9 |" in lines
    assert ("decode-only: records' busiest rank = late rank in 2/2 layers (late share >= 0.9: 2/2); "
            "those layers hold 1.0000 of the Combine peer wait") in lines
    # another build late on rank 1 at layer 1's decode Combine, 0.5 of the time: one match left, holding layer 0's wait
    sk = json.loads(Path(inputs["skew"]).read_text())
    for x in sk["launches"]:
        if x["step_type"] == "decode-only" and x["layer"] == 1:
            x["most_often_late"], x["most_often_late_share"] = "Agent 3", 0.5
    other = tmp_path / "other-skew.json"
    other.write_text(json.dumps(sk))
    lines = run("--late-only", "--hour-records", inputs["hour_records"], "--skew-json", other).splitlines()
    assert "| 1 | 1.3384 | 6 | 1 (0.50) | 6 (1.00) = | 194.1 / 354.9 |" in lines
    w0, w1 = 213.72143055555557, 194.06459675925927
    assert (f"decode-only: records' busiest rank = late rank in 1/2 layers (late share >= 0.9: 1/1); "
            f"those layers hold {w0 / (w0 + w1):.4f} of the Combine peer wait") in lines


def test_join_needs_the_placement_json_without_late_only(inputs):
    done = subprocess.run([sys.executable, str(TOOL), "--hour-records", str(inputs["hour_records"]),
                           "--skew-json", str(inputs["skew"])], capture_output=True, text=True)
    assert done.returncode == 2 and "required without --late-only" in done.stderr
