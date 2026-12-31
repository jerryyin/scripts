"""CPU tests for request_times.py on a cut of an AgentX hour (fixtures/request-times/, README.md there).

Run: cd serving && python3 -m pytest -q -p no:cacheprovider test_request_times.py
"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tokenspeed/serving")]
import request_times  # noqa: E402

FX = HERE / "fixtures" / "request-times"
F = FX / "ts-r9-hour-h1-sessions.jsonl"
TOOL = [sys.executable, str(HERE / "request_times.py")]


def test_text_is_the_explainers_byte_for_byte() -> None:
    out = subprocess.run(TOOL + [f"vLLM={F}", f"TS={F}"], capture_output=True, check=True).stdout
    assert out == (FX / "draft-output.txt").read_bytes()


def test_json_numbers_against_the_records() -> None:
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    prof = [r for r in recs if r["metadata"]["benchmark_phase"] == "profiling"]
    v = lambda r, k: r["metrics"][k]["value"]  # noqa: E731
    two = [r for r in prof if v(r, "output_sequence_length") >= 2]
    big = [r for r in two if v(r, "output_sequence_length") >= 1000]
    dec = lambda rs: sum(v(r, "request_latency") - v(r, "time_to_first_token") for r in rs)  # noqa: E731
    tok = lambda rs: sum(v(r, "output_sequence_length") - 1 for r in rs)  # noqa: E731
    out = subprocess.run(TOOL + ["--json", "-", f"cut={F}", str(F)], capture_output=True, text=True, check=True).stdout
    a, b = json.loads(out)["inputs"]
    assert (a["label"], b["label"], b["path"]) == ("cut", str(F), str(F))
    assert (a["requests"], a["sessions"], len(recs)) == (len(prof), 6, 18) and len(prof) == 12
    span = (max(r["metadata"]["request_end_ns"] for r in prof) - min(r["metadata"]["request_start_ns"] for r in prof)) / 1e9
    assert abs(a["span_s"] - span) < 1e-9 and abs(a["requests_per_s"] - 12 / span) < 1e-12
    assert abs(a["pooled_decode_ms_per_token"] - dec(two) / tok(two)) < 1e-9
    assert [x["lo"] for x in a["bins"]] == [2, 100, 300, 1000, 3000] and sum(x["requests"] for x in a["bins"]) == 11
    assert abs(a["bins_1000_plus"]["pooled_ms_per_token"] - dec(big) / tok(big)) < 1e-9
    assert abs(a["bins_1000_plus"]["token_share"] - tok(big) / tok(two)) < 1e-9
    assert abs(a["request_time_mean_s"] - sum(v(r, "request_latency") for r in prof) / 12e3) < 1e-9
    sr = a["session_rule"]
    assert abs(sr["busy_sessions"] / sr["cycle_s"] - a["requests_per_s"]) < 1e-9  # the identity on one hour
    assert a["gap_start_s"]["n"] == 6 and abs(sr["pause_per_request_s"] - a["gap_start_s"]["mean"] * 6 / 12) < 1e-9


def test_cancelled_and_warmup_records_do_not_count(tmp_path) -> None:
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    first = next(r for r in recs if r["metadata"]["benchmark_phase"] == "profiling")
    first["metadata"]["was_cancelled"] = True
    p = tmp_path / "x.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert len(request_times.load(str(p))) == 11 and len(request_times.load(str(F))) == 12


def test_failed_records_do_not_count(tmp_path) -> None:
    """An AIPerf record of an HTTP error (error set, metrics empty) is skipped, not a crash on its missing times."""
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    first = next(r for r in recs if r["metadata"]["benchmark_phase"] == "profiling")
    first["metrics"] = {}
    first["error"] = {"code": 500, "type": "Internal Server Error", "message": "Request failed"}
    p = tmp_path / "x.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert len(request_times.load(str(p))) == 11
    out = subprocess.run(TOOL + ["--json", "-", f"x={p}"], capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["inputs"][0]["requests"] == 11


def test_label_parsing() -> None:
    assert request_times.parse_input("TS=/a/b.jsonl") == ("TS", "/a/b.jsonl")
    assert request_times.parse_input("/a/x=y/b.jsonl") == ("/a/x=y/b.jsonl", "/a/x=y/b.jsonl")
    assert request_times.parse_input("b.jsonl") == ("b.jsonl", "b.jsonl")


def test_point_directories_pairs_and_spread(tmp_path) -> None:
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    points = []
    for name, scale, tput in (("h1", 1.0, 400.0), ("h2", 1.02, 404.0)):
        d = tmp_path / name
        (d / "aiperf").mkdir(parents=True)
        rows = json.loads(json.dumps(recs))
        for r in rows:  # h2's decode 2 % slower: latency = ttft + 1.02 x decode
            m = r["metrics"]
            if "request_latency" in m and "time_to_first_token" in m:
                t = m["time_to_first_token"]["value"]
                m["request_latency"]["value"] = t + scale * (m["request_latency"]["value"] - t)
        (d / "aiperf" / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agg = {"request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": tput, "output_tput_tps": tput / 100}}}}
        (d / "agentic-c1024.json").write_text(json.dumps(agg))
        (d / "agentic-c1024.acceptance.json").write_text("{}")
        if name == "h1":  # a job's run directory also holds the dataset record, which sorts first (r2-pool-b)
            (d / "agentic-c1024.dataset.json").write_text(json.dumps({"conversations": []}))
        points.append(f"{name}={d}")
    out = subprocess.run(TOOL + ["--json", "-", "--pair", "h1,h2", "--resolve", "1,2"] + points,
                         capture_output=True, text=True, check=True).stdout
    doc = json.loads(out)
    a, b = doc["inputs"]
    assert (a["total_tput_per_gpu"], b["output_tput_per_gpu"]) == (400.0, 4.04)
    assert abs(b["pooled_decode_ms_per_token"] / a["pooled_decode_ms_per_token"] - 1.02) < 1e-9
    rows = {r["metric"]: r for r in doc["pairs"][0]["rows"]}
    assert abs(rows["total tok/s/GPU"]["rel"] - 0.01) < 1e-12 and abs(rows["pooled decode ms/token"]["rel"] - 0.02) < 1e-9
    r = 0.02 / 1.01
    sp = doc["spread"]
    assert abs(sp["s"] - r / 2 ** 0.5) < 1e-9
    assert [round(h["n"], 6) for h in sp["hours_per_side"]] == [round((r / 2 ** 0.5 / d) ** 2, 6) for d in (0.01, 0.02)]
    text = subprocess.run(TOOL + ["--pair", "h1,h2"] + points, capture_output=True, text=True, check=True).stdout
    assert "| pooled decode ms/token |" in text and "spread (SPREAD_RULE) over 1 pairs" in text
    bad = subprocess.run(TOOL + ["--pair", "h1,h3"] + points, capture_output=True, text=True)
    assert bad.returncode != 0 and "no input labelled h3" in bad.stderr


def test_group_spread_of_three_points(tmp_path) -> None:
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    points = []
    for name, scale, tput, p90 in (("h1", 1.0, 400.0, 40.0), ("h2", 1.02, 404.0, 41.0), ("h3", 0.99, 398.0, 39.5)):
        d = tmp_path / name
        (d / "aiperf").mkdir(parents=True)
        rows = json.loads(json.dumps(recs))
        for r in rows:
            m = r["metrics"]
            if "request_latency" in m and "time_to_first_token" in m:
                t = m["time_to_first_token"]["value"]
                m["request_latency"]["value"] = t + scale * (m["request_latency"]["value"] - t)
        (d / "aiperf" / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agg = {"request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": tput, "output_tput_tps": tput / 100}},
                                   "latency": {"ttft": {"p50": 1.5, "p90": 7.0}, "intvty": {"p90": p90}}}}
        (d / "agentic-c1024.json").write_text(json.dumps(agg))
        points.append(f"{name}={d}")
    pairs = ["--pair", "h1,h2", "--pair", "h2,h3", "--pair", "h1,h3"]
    doc = json.loads(subprocess.run(TOOL + ["--json", "-", "--group", "h1,h2,h3"] + pairs + points,
                                    capture_output=True, text=True, check=True).stdout)
    a = doc["inputs"][0]
    assert (a["ttft_p50_s"], a["ttft_p90_s"], a["intvty_p90"]) == (1.5, 7.0, 40.0)
    rows = {r["metric"]: r for r in doc["groups"][0]["rows"]}
    t = rows["total tok/s/GPU"]
    assert t["values"] == [400.0, 404.0, 398.0] and t["n"] == 3 and abs(t["mean"] - 400.666666666) < 1e-6
    assert abs(t["sd"] - (sum((x - t["mean"]) ** 2 for x in t["values"]) / 2) ** 0.5) < 1e-9
    assert (t["min"], t["max"], t["range"]) == (398.0, 404.0, 6.0) and abs(t["range_rel"] - 6.0 / t["mean"]) < 1e-12
    assert rows["P90 interactivity tok/s/user"]["values"] == [40.0, 41.0, 39.5] and rows["TTFT p90 s"]["sd"] == 0.0
    p = rows["pooled decode ms/token"]
    assert abs(p["sd_rel"] - doc["spread"]["s"]) < 1e-2 * p["sd_rel"]  # all pairs: s = sd / mean, nearly
    plain = subprocess.run(TOOL + pairs + points, capture_output=True, text=True, check=True).stdout
    text = subprocess.run(TOOL + ["--group", "h1,h2,h3"] + pairs + points, capture_output=True, text=True,
                          check=True).stdout
    assert text.startswith(plain) and "group h1, h2, h3 (GROUP_RULE):" in text and "| TTFT p50 s |" in text
    bad = subprocess.run(TOOL + ["--group", "h1,h4"] + points, capture_output=True, text=True)
    assert bad.returncode != 0 and "no input labelled h4" in bad.stderr
    one = subprocess.run(TOOL + ["--group", "h1"] + points, capture_output=True, text=True)
    assert one.returncode == 2


def test_effect_of_two_groups(tmp_path) -> None:
    """--effect h1,h2:h3,h4: the difference of the groups' means, the pooled within-group sd, its standard error and
    t (EFFECT_RULE), against the numbers computed here from the four points' pooled decode ms per token."""
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    points, scales = [], {"h1": 1.0, "h2": 1.01, "h3": 1.03, "h4": 1.035}
    for name, scale in scales.items():
        d = tmp_path / name
        (d / "aiperf").mkdir(parents=True)
        rows = json.loads(json.dumps(recs))
        for r in rows:
            m = r["metrics"]
            if "request_latency" in m and "time_to_first_token" in m:
                t = m["time_to_first_token"]["value"]
                m["request_latency"]["value"] = t + scale * (m["request_latency"]["value"] - t)
        (d / "aiperf" / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agg = {"request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": 400 / scale, "output_tput_tps": 4 / scale}}}}
        (d / "agentic-c1024.json").write_text(json.dumps(agg))
        points.append(f"{name}={d}")
    doc = json.loads(subprocess.run(TOOL + ["--json", "-", "--effect", "h1,h2:h3,h4", "--resolve", "1,5"] + points,
                                    capture_output=True, text=True, check=True).stdout)
    v = {r["label"]: r["pooled_decode_ms_per_token"] for r in doc["inputs"]}
    a, b = [v["h1"], v["h2"]], [v["h3"], v["h4"]]
    ma, mb = sum(a) / 2, sum(b) / 2
    sp = ((((a[0] - a[1]) ** 2) / 2 + ((b[0] - b[1]) ** 2) / 2) / 2) ** 0.5
    e = doc["effects"][0]
    assert (e["a"], e["b"]) == (["h1", "h2"], ["h3", "h4"])
    r = {x["metric"]: x for x in e["rows"]}["pooled decode ms/token"]
    assert abs(r["effect"] - (mb - ma)) < 1e-9 and abs(r["sd_pooled"] - sp) < 1e-9 and r["df"] == 2
    assert abs(r["se"] - sp) < 1e-9 and abs(r["t"] - (mb - ma) / sp) < 1e-6  # 1/2 + 1/2: SE = s_p
    assert abs(r["effect_rel"] - 0.0275 / 1.005) < 1e-6
    s = sp / ma
    assert abs(e["spread"]["s"] - s) < 1e-12
    assert [round(h["n_two_se"], 6) for h in e["spread"]["hours_per_side"]] == [round(8 * (s / d) ** 2, 6) for d in (0.01, 0.05)]
    text = subprocess.run(TOOL + ["--effect", "h1,h2:h3,h4"] + points, capture_output=True, text=True, check=True).stdout
    assert "effect of h3, h4 against h1, h2 (EFFECT_RULE):" in text and "| pooled decode ms/token |" in text
    for bad_arg, msg in (("h1:h3,h4", "two or more labels in A and one or more in B"),
                         ("h1,h2", "two or more labels in A and one or more in B"),
                         ("h1,h2:", "two or more labels in A and one or more in B"),
                         ("h1,h2:h3,h9", "no input labelled h9")):
        bad = subprocess.run(TOOL + ["--effect", bad_arg] + points, capture_output=True, text=True)
        assert bad.returncode != 0 and msg in bad.stderr


def _points_with_aggregates(tmp_path, spec):
    """Kept-point directories of the fixture hour: per name (decode scale, total tok/s/GPU, P90 interactivity)."""
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    points = []
    for name, (scale, tput, p90) in spec.items():
        d = tmp_path / name
        (d / "aiperf").mkdir(parents=True)
        rows = json.loads(json.dumps(recs))
        for r in rows:
            m = r["metrics"]
            if "request_latency" in m and "time_to_first_token" in m:
                t = m["time_to_first_token"]["value"]
                m["request_latency"]["value"] = t + scale * (m["request_latency"]["value"] - t)
        (d / "aiperf" / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agg = {"request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": tput, "output_tput_tps": tput / 100}},
                                   "latency": {"ttft": {"p50": 1.5, "p90": 7.0}, "intvty": {"p90": p90}}}}
        (d / "agentic-c1024.json").write_text(json.dumps(agg))
        points.append(f"{name}={d}")
    return points


def test_effect_of_one_side_against_three_repeats(tmp_path) -> None:
    """--effect r1,r2,r3:x with one B: s_p = sd of A, df = nA - 1 = 2, SE = s_p sqrt(1/3 + 1) (EFFECT_RULE). By hand:
    total tok/s/GPU A 400, 404, 398 (mean 400.666667, sd sqrt(9.333333) = 3.055050), x 390: B - A = -10.666667,
    SE = 3.055050 x 1.154701 = 3.527668, t = -3.023716; P90 interactivity A 40, 41, 39.5 (mean 40.166667, sd
    0.763763), x 38: B - A = -2.166667, SE = 0.881917, t = -2.456769. A of one is still refused; two B as before."""
    points = _points_with_aggregates(tmp_path, {"r1": (1.0, 400.0, 40.0), "r2": (1.02, 404.0, 41.0),
                                                "r3": (0.99, 398.0, 39.5), "x": (1.05, 390.0, 38.0)})
    doc = json.loads(subprocess.run(TOOL + ["--json", "-", "--effect", "r1,r2,r3:x", "--resolve", "1"] + points,
                                    capture_output=True, text=True, check=True).stdout)
    e = doc["effects"][0]
    assert (e["a"], e["b"]) == (["r1", "r2", "r3"], ["x"])
    rows = {r["metric"]: r for r in e["rows"]}
    t = rows["total tok/s/GPU"]
    assert t["df"] == 2 and t["sd_b"] is None and t["b"] == [390.0] and t["mean_b"] == 390.0
    assert abs(t["mean_a"] - 400.666667) < 1e-6 and abs(t["sd_a"] - 3.055050) < 1e-6
    assert abs(t["sd_pooled"] - 3.055050) < 1e-6 and abs(t["se"] - 3.527668) < 1e-6
    assert abs(t["effect"] - -10.666667) < 1e-6 and abs(t["t"] - -3.023716) < 1e-6
    i = rows["P90 interactivity tok/s/user"]
    assert abs(i["sd_a"] - 0.763763) < 1e-6 and abs(i["se"] - 0.881917) < 1e-6 and i["df"] == 2
    assert abs(i["effect"] - -2.166667) < 1e-6 and abs(i["t"] - -2.456769) < 1e-6
    assert {r["metric"] for r in e["rows"]} == {m for m, _ in request_times.GROUP_METRICS}
    v = {r["label"]: r["pooled_decode_ms_per_token"] for r in doc["inputs"]}
    a = [v["r1"], v["r2"], v["r3"]]
    ma = sum(a) / 3
    sd = (sum((y - ma) ** 2 for y in a) / 2) ** 0.5
    p = rows["pooled decode ms/token"]
    assert abs(p["se"] - sd * (4 / 3) ** 0.5) < 1e-9 and abs(e["spread"]["s"] - sd / ma) < 1e-12
    assert e["spread"]["df"] == 2
    text = subprocess.run(TOOL + ["--effect", "r1,r2,r3:x"] + points, capture_output=True, text=True, check=True).stdout
    assert "effect of x against r1, r2, r3 (EFFECT_RULE):" in text
    assert "| total tok/s/GPU | 400.6667 | 3.0551 | 390.0000 | - | -10.6667 | -2.662 % | 3.0551 | 3.5277 |" in text
    one = subprocess.run(TOOL + ["--effect", "r1:x,r2"] + points, capture_output=True, text=True)
    assert one.returncode == 2 and "two or more labels in A" in one.stderr
    two = json.loads(subprocess.run(TOOL + ["--json", "-", "--effect", "r1,r2:r3,x"] + points,
                                    capture_output=True, text=True, check=True).stdout)["effects"][0]
    t2 = {r["metric"]: r for r in two["rows"]}["total tok/s/GPU"]
    assert t2["df"] == 2 and abs(t2["sd_pooled"] - ((8 + 32) / 2) ** 0.5) < 1e-9  # sd^2: 8 and 32, as before


def _window_export(tmp_path):
    """Four profiling requests and a warm-up one, times from T0 = 2026-12-20T00:00:00Z (s): r1 0-10, r2 1-20, r3
    12-30 and r4 31-45 (outside a 0-40 s window); the warm-up one ends at 5 s."""
    t0 = request_times.utc_ns("2026-12-20T00:00:00Z")
    spec = [("profiling", "a", 0, 10, 1000, 10000, 101, 1000, 90), ("profiling", "b", 1, 20, 2000, 19000, 201, 2000, 85),
            ("profiling", "a", 12, 30, 3000, 18000, 221, 3000, 100), ("profiling", "b", 31, 45, 4000, 14000, 291, 4000, 100),
            ("warmup", "c", 0, 5, 500, 5000, 11, 100, 50)]
    lines = []
    for phase, sess, s0, s1, ttft, lat, osl, isl, itl in spec:
        val = lambda x: {"value": x}  # noqa: E731
        lines.append(json.dumps({"metadata": {"benchmark_phase": phase, "x_correlation_id": sess, "turn_index": 0,
                                              "request_start_ns": t0 + s0 * 10**9, "request_end_ns": t0 + s1 * 10**9,
                                              "credit_issued_ns": t0 + s0 * 10**9},
                                 "metrics": {"time_to_first_token": val(ttft), "request_latency": val(lat),
                                             "output_sequence_length": val(osl), "input_sequence_length": val(isl),
                                             "inter_token_latency": val(itl)}}))
    d = tmp_path / "pt"
    (d / "aiperf").mkdir(parents=True)
    (d / "aiperf" / "profile_export.jsonl").write_text("\n".join(lines) + "\n")
    agg = {"num_gpus": 2, "request_metrics": {"throughput": {"per_gpu": {"total_tput_tps": 999.0, "output_tput_tps": 9.0}},
                                              "latency": {"ttft": {"p50": 9.0, "p90": 9.0}, "intvty": {"p90": 9.0}}}}
    (d / "agentic-c1024.json").write_text(json.dumps(agg))
    return d


def test_window_keeps_requests_that_end_inside_it(tmp_path) -> None:
    """--window 00:00:00Z,00:00:40Z keeps r1-r3 (r4 ends at 45 s; the warm-up one never counts). By hand: 3 requests
    over 30 s (r1's start to r3's end); pooled decode (9000 + 17000 + 15000) / (100 + 200 + 220) = 78.846154 ms;
    the aggregate figures over r1-r3 on 2 GPUs (WINDOW_RULE): total (6000 + 523) / 30 / 2 = 108.716667 tok/s/GPU,
    output 523 / 60 = 8.716667; TTFT 1, 2, 3 s: p50 2.0, p90 2.8; ITL 0.085, 0.090, 0.100 s: p90 0.098, P90
    interactivity 1 / 0.098 = 10.204082. Without --window the aggregate's whole-run figures are read as before."""
    d = _window_export(tmp_path)
    doc = json.loads(subprocess.run(TOOL + ["--json", "-", "--window", "2026-12-20T00:00:00Z,2026-12-20T00:00:40.000Z",
                                            f"w={d}"], capture_output=True, text=True, check=True).stdout)
    r = doc["inputs"][0]
    assert (r["requests"], r["span_s"], r["window"]["requests"], r["window"]["left_out"]) == (3, 30.0, 3, 1)
    assert abs(r["pooled_decode_ms_per_token"] - 78.846154) < 1e-6 and r["aggregate_over"] == "window"
    assert abs(r["total_tput_per_gpu"] - 108.716667) < 1e-6 and abs(r["output_tput_per_gpu"] - 8.716667) < 1e-6
    assert abs(r["ttft_p50_s"] - 2.0) < 1e-12 and abs(r["ttft_p90_s"] - 2.8) < 1e-12
    assert abs(r["intvty_p90"] - 10.204082) < 1e-6
    full = json.loads(subprocess.run(TOOL + ["--json", "-", f"w={d}"], capture_output=True, text=True,
                                     check=True).stdout)["inputs"][0]
    assert (full["requests"], full["total_tput_per_gpu"], full["intvty_p90"]) == (4, 999.0, 9.0)
    assert "window" not in full and "aggregate_over" not in full
    # a labelled window applies to that input only; the bare one to every other input
    both = json.loads(subprocess.run(TOOL + ["--json", "-", "--window", "2026-12-20T00:00:00,2026-12-20T00:00:40",
                                             "--window", "v=2026-12-20T00:00:15Z,2026-12-20T00:00:45Z", f"w={d}",
                                             f"v={d}"], capture_output=True, text=True, check=True).stdout)["inputs"]
    assert [x["requests"] for x in both] == [3, 3] and both[1]["span_s"] == 44.0  # v: r2, r3, r4 (1 s to 45 s)
    text = subprocess.run(TOOL + ["--window", "2026-12-20T00:00:00Z,2026-12-20T00:00:40Z", f"w={d}"],
                          capture_output=True, text=True, check=True).stdout
    assert "window 2026-12-20T00:00:00Z,2026-12-20T00:00:40Z (WINDOW_RULE): 3 of 4 profiling requests end inside it" in text
    for bad_args, msg in ((["--window", "2026-12-20T00:00:40Z"], "takes [LABEL=]START,END"),
                          (["--window", "2026-12-20T00:00:40Z,2026-12-20T00:00:00Z"], "END is not after START"),
                          (["--window", "q=2026-12-20T00:00:00Z,2026-12-20T00:00:40Z"], "no input labelled q"),
                          (["--window", "2026-12-21T00:00:00Z,2026-12-21T00:00:40Z"], "no request of w ends inside")):
        bad = subprocess.run(TOOL + bad_args + [f"w={d}"], capture_output=True, text=True)
        assert bad.returncode != 0 and msg in bad.stderr


def test_docstring_quotes_no_run():
    """request_times.py's text (its --help) states the rules, not one run's numbers."""
    import re
    assert not re.search(r"\d+\.\d+ \+ \d+\.\d+|measured\)", request_times.__doc__)


def test_decoding_in_flight_json_only() -> None:
    out = subprocess.run(TOOL + ["--json", "-", f"A={F}"], capture_output=True, check=True, text=True).stdout
    rec = json.loads(out)
    rec = rec["inputs"][0]
    d = rec["decoding_in_flight"]
    recs = [json.loads(x) for x in open(F)]
    keep = [r for r in recs if r["metadata"].get("benchmark_phase") == "profiling" and not r["metadata"].get("was_cancelled")
            and (r["metrics"].get("request_latency") or {}).get("value") is not None]
    t0 = min(r["metadata"]["request_start_ns"] for r in keep); t1 = max(r["metadata"]["request_end_ns"] for r in keep)
    span = (t1 - t0) / 1e9
    dec = sum((r["metrics"]["request_latency"]["value"] - r["metrics"]["time_to_first_token"]["value"]) / 1e3
              for r in keep if (r["metrics"].get("time_to_first_token") or {}).get("value") is not None)
    assert abs(d["mean"] - dec / span) < 1e-9 and d["requests"] > 0 and d["before_first_token_mean"] > 0


def test_throughput_split_factors_multiply_to_the_ratio(tmp_path) -> None:
    """--throughput-split A,B=SPLIT (THROUGHPUT_SPLIT_RULE): B is the fixture with every request 1.5 x longer after its
    first token; the factors' logarithms add up to ln(B / A) on the client basis, the cycle's TTFT and pause factors
    are 1 apart from the span's effect on busy sessions, and the decode parts (the split's terms x B's decode tokens, the
    split's pooled ITL against the requests', decode tokens a request, the rest) add up to the decode difference."""
    recs = [json.loads(line) for line in F.read_text().splitlines()]
    slow = []
    for r in recs:
        r = json.loads(json.dumps(r))
        m = r["metrics"]
        if (m.get("request_latency") or {}).get("value") is not None and (m.get("time_to_first_token") or {}).get("value") is not None:
            dec = m["request_latency"]["value"] - m["time_to_first_token"]["value"]
            m["request_latency"]["value"] += 0.5 * dec
            r["metadata"]["request_end_ns"] += int(0.5 * dec * 1e6)
        slow.append(r)
    pb = tmp_path / "b.jsonl"
    pb.write_text("".join(json.dumps(r) + "\n" for r in slow))
    split = {"chunk_split": {"ref": "A", "terms": [{"term": "short_gap_length", "ms_per_token": 1.0},
                                                   {"term": "long_gap_length", "ms_per_token": 0.5}]}}
    sp = tmp_path / "split.json"
    sp.write_text(json.dumps(split))
    out = json.loads(subprocess.run(TOOL + ["--json", "-", "--throughput-split", f"A,B={sp}", f"A={F}", f"B={pb}"],
                                    capture_output=True, text=True, check=True).stdout)
    a, b = out["inputs"]
    ts = out["throughput_splits"][0]
    tpr = lambda r: r["throughput_terms"]["input_tokens_mean"] + r["throughput_terms"]["output_tokens_mean"]  # noqa: E731
    ratio = b["requests_per_s"] * tpr(b) / (a["requests_per_s"] * tpr(a))
    assert ts["basis"] == "client" and abs(ts["ratio"] - ratio) < 1e-12
    assert abs(ts["sum_ln"] - math.log(ratio)) < 1e-9
    f = {x["factor"]: x for x in ts["factors"]}
    assert abs(f["cycle: ttft"]["ln"]) < 1e-12 and abs(f["tokens a request: prompt"]["ln"]) < 1e-12
    d = ts["decode"]
    assert abs(d["sum_s"] - d["delta_s"]) < 1e-9 and d["delta_s"] > 0
    parts = {p["part"]: p for p in d["parts"]}
    nb = d["decode_tokens_per_request"][1]
    assert abs(parts["short_gap_length"]["s"] - 1.0 * nb / 1e3) < 1e-12
    assert abs(sum(p["ln"] for p in d["parts"]) - f["cycle: decode"]["ln"]) < 1e-9
    txt = subprocess.run(TOOL + ["--throughput-split", "A,B", f"A={F}", f"B={pb}"], capture_output=True, text=True,
                         check=True).stdout
    assert "== throughput split (THROUGHPUT_SPLIT_RULE, client basis): B / A" in txt
    bad = subprocess.run(TOOL + ["--throughput-split", "A,C", f"A={F}", f"B={pb}"], capture_output=True, text=True)
    assert bad.returncode == 2


def _steer_rec(label, p, ttft, cycle, gpus=8):
    """A summarize record whose workload terms are lines in the cycle (STEER_RULE's closed loop is then exact)."""
    busy, pause, dtok, ptok = 1000.0 + 5.0 * cycle, 19.0 + 0.02 * cycle, 1100.0 - 3.0 * cycle, 160000.0 - 800.0 * cycle
    rps = busy / cycle
    rec = {"label": label, "num_gpus": gpus, "requests_per_s": rps,
           "throughput_terms": {"pooled_ms_per_token": p, "ttft_part_s": ttft, "decode_tokens_per_request": dtok,
                                "input_tokens_mean": ptok, "output_tokens_mean": dtok + 1.0},
           "session_rule": {"busy_sessions": busy, "pause_per_request_s": pause, "cycle_s": cycle}}
    rec["total_tput_per_gpu"] = rps * (ptok + dtok + 1.0) / gpus
    return rec


def test_steer_open_and_closed_loop() -> None:
    # cycles consistent with each record's own p and TTFT: c = t + p N(c) / 1000 + z(c), solved here
    def rec(label, p, t):
        c = 40.0
        for _ in range(200):
            c = t + p * (1100.0 - 3.0 * c) / 1e3 + 19.0 + 0.02 * c
        return _steer_rec(label, p, t, c)
    recs = {r["label"]: r for r in (rec("a", 11.6, 3.5), rec("b", 18.0, 3.0), rec("c", 18.5, 3.2), rec("d", 19.0, 3.6))}
    st = request_times.steer(recs, [("a", "a"), ("a", "b"), ("b", "a")], ["a", "b", "c", "d"],
                             [("b", [("x", 1.0)])])
    self_open = st["pairs"][0]["open"]
    assert abs(self_open["error"]) < 1e-12
    for row in st["pairs"]:
        assert abs(row["closed"]["error"]) < 1e-9 and abs(row["closed_loo"]["error"]) < 1e-9
    assert st["pairs"][1]["open"]["error"] != 0.0
    pr = st["prices"][0]
    t = request_times.steer_terms(recs["b"])
    c2 = t["ttft_s"] + (t["p_ms"] - 1.0) * t["decode_tokens"] / 1e3 + t["pause_s"]
    assert abs(pr["open_ratio"] - t["cycle_s"] / c2) < 1e-12 and pr["closed_ratio"] > pr["open_ratio"] > 1.0
    fit = request_times.steer_fit([recs[x] for x in ("a", "b", "c", "d")])
    # a cycle map of slope 1 or more has no fixed point: NaN, not the 200th iterate
    nofp = request_times.steer_predict(18.0, 3.0, fit=fit | {"pause_s": (fit["pause_s"][0], 1.2)})
    assert math.isnan(nofp["cycle_s"]) and math.isnan(nofp["total"])


def test_feedback_stream_boundaries_and_source_lookup(tmp_path):
    path = tmp_path / "turns.jsonl"
    path.write_text(json.dumps({"id": "t", "requests": [
        {"t": 0, "out": 0, "api_time": 8},
        {"t": 5, "requests": [{"t": 2, "out": 4}, {"t": 12, "out": 3}, {"t": 15, "out": 1}]}
    ]}) + "\n")
    turns = request_times.weka_turns(path)
    assert turns["t", 0, None] == (0, 8, 1)
    assert turns["t", 1, 0] == (7, 0, 4)
    assert turns["t", 1, 1] == (12, 0, 3)
    sec = 10**9
    rows = [dict(source=("t", 1, i), sess="s", root="r", turn=i, start=t*sec, end=(t+1)*sec, isl=10,
                 osl=n, itl=itl, ttft=50) for i, (t, n, itl) in enumerate([(0, 4, 2), (2, 3, 4), (7, 1, None)])]
    # A three-second idle limit gives [0,1], [4,5], [8,9]. No new send at the stop.
    f = request_times.stream_forecast(rows[::-1], turns, 8*sec, 2, 1, 3)
    assert (f["pairs"], f["over_idle"], f["earlier_s"], f["later_s"]) == (2, 1, 2, 1)
    assert f["predicted"]["n"] == 2 and f["predicted"]["total_tput_per_gpu"] == 2.7
    assert f["predicted"]["p90_ms"] == 3.8
    assert request_times.stream_forecast(rows, turns, 4.5*sec, 2, .5, 3)["predicted"]["late_tokens"] == 13
    assert request_times.stream_forecast(rows, turns, 4.5*sec, 2, .4, 3)["predicted"]["n"] == 1
    assert request_times.stream_forecast(rows[::2], turns, 8*sec, 2, 1, 3)["breaks"] == 1


def test_feedback_selection_repeats_and_missing_tail():
    def record(key, latency):
        return dict(source=key, isl=latency or 0, osl=1, itl=latency)
    a = [record("a", i) for i in range(1, 11)] + [record("b", None)]
    b = [record("a", 20)] * 9 + [record("c", 6), record("b", None)]
    bounds = request_times.selection_bounds(a, b)
    assert (bounds["shared"], bounds["shared_itls"], bounds["new_itls"]) == (10, 9, 1)
    assert bounds["shared_token_range"] == [55, 64]
    assert bounds["min_threshold_crossings"] == 8
    assert bounds["p90_ms_range"] == [8.1, None]
    assert request_times.selection_bounds(a, b[:9])["p90_ms_range"] == [8.2, 9.2]


def test_feedback_unique_warm_trees():
    def point(first, second):
        warm = {"r": [1, 2], "p": [3], "q": [3], "z": [4]}
        rows = [dict(root="r", sess=i, source=i, conversation=i, turn=0, start=0, end=t)
                for i, t in enumerate([first, second])]
        return warm, rows, 0
    a, b = point(1, 2), point(2, 1)
    b[1].append(dict(b[1][0], root="z"))
    check = request_times.warm_tree_check(a, b)
    assert check["equal"] == check["different"] == check["equal_multistream"] == check["last_stream_changed"] == 1
    assert check["example"]["a"][1]["end_s"] == 2e-9


def test_feedback_tree_idle_uses_only_activity_before_the_first_jump():
    def row(session, turn, start, end, root="a"):
        return dict(root=root, sess=session, turn=turn, start=start*10**9, end=end*10**9,
                    credit=start*10**9 - 1, source=(session, turn))
    turns = {("s", 0): (1, 2, 10), ("s", 1): (20, 0, 10)}
    rows = [row("s", 0, 0, 1), row("s", 1, 8, 10), row("other", 0, 2, 12, root="b"),
            row("peer", 0, 3, 5), row("late", 0, 8, 11)]
    check = request_times.tree_idle_check(rows, turns, 3)
    assert check["later_s"] == 4 and check["tree_later_s"] == 0
    assert check["example"]["peer_end"] == 5*10**9
    rows[3]["start"] = 4*10**9  # Already eligible for the first timer advance.
    assert request_times.tree_idle_check(rows, turns, 3)["shifted"] == 0


def test_feedback_family_clock_and_selection():
    sec = 10**9

    def row(session, turn, at, duration):
        return dict(root="r", sess=session, turn=turn, source=(session, turn), start=at*sec,
                    end=(at+duration)*sec, isl=10, osl=3, itl=2, ttft=1)

    rows = [row("r", 0, 0, 1), row("a", 0, 1, 4), row("b", 0, 3, 1),
            row("r", 1, 8, 2), row("a", 1, 9, 3), row("b", 1, 9, 1)]
    turns = {r["source"]: (t, 1, 3) for r, t in zip(rows, [0, 2, 4, 20, 18, 22])}
    # a runs until 6. The next timers at 20, 21 and 22 all advance by 11.
    # At 11 stop sending. The root completes at the deadline, a times out, b never starts.
    f = request_times.family_forecast(rows[::-1], turns, 11*sec, 1, 3)
    assert [(r["sess"], r["start"]//sec) for r in f["completed"]] == [("r", 0), ("a", 2), ("b", 4), ("r", 9)]
    assert (f["cancelled"], f["unsent"]) == (1, 1)
    # The other stream starts are not anchors. Keep only their durations.
    for r in rows[1:]:
        r["start"] += 100*sec
        r["end"] += 100*sec
    assert request_times.family_forecast(rows, turns, 11*sec, 1, 3) == f


def test_feedback_family_windows_clip_and_count_siblings():
    sec = 10**9
    rows = [dict(root=root, sess=s, start=t*sec, end=u*sec, isl=10, osl=3)
            for root, s, t, u in [("r", "r", 0, 2), ("r", "a", 1, 5), ("r", "b", 2, 4),
                                  ("q", "c", 3, 6)]]
    w = request_times.family_windows(rows, {"r": []}, 0, 4*sec, 2)
    assert [x["families_s"] for x in w] == [1, 1, 1, 2, 3]
    assert [x["siblings_s"] for x in w] == [0, 0, 1, 1, 0]
    assert [x["requests_s"] for x in w] == [1, 2, 2, 3, 3]
    assert [x["warm_starts"] for x in w] == [1, 1, 1, 0, 0]
    assert [x["ends"] for x in w] == [0, 1, 0, 1, 2]
    assert [x["tokens"] for x in w] == [0, 13, 0, 13, 26]


def test_agentx_bank_order_and_censoring():
    key = ("r", 0)
    event = dict(phase="profiling", key=key, start=20, credit=10, end=100, cancelled=False,
                 error=False, isl=99, osl=2, itl=2, ttft=4)
    bank = request_times._ResponseBank([dict(event, credit=15), dict(event, credit=1, error=True),
                                        dict(event, credit=2, cancelled=True), event], {("other", 1): (60, 4)})
    assert [bank.draw("profiling", key)[1] for _ in range(3)] == [90, 85, 90]
    assert bank.draw("profiling", ("other", 1)) == (8, 10_000_008, 60, 4, 2, 4)
    assert bank.misses == {"profiling": 1}


def test_agentx_wait_and_tree_scope():
    from types import SimpleNamespace as Obj
    base = dict(source_trace_id="r", source_inner_idx=None, branch_ids=[], prerequisites=[], replay_predecessors=[])
    prev = Obj(**base, source_outer_idx=0, delay_ms=None)
    dep = Obj(conversation_id="sub", turn_index=0)
    nxt = Obj(**dict(base, replay_predecessors=[dep]), source_outer_idx=1, delay_ms=1000)
    graph = Obj(conversations=[Obj(conversation_id="r", turns=[prev, nxt], is_root=True, branches=[]),
                               Obj(conversation_id="sub", turns=[prev], is_root=False, branches=[])])
    event = dict(phase="profiling", root="a", sess="a", key=("r", 0), source=("r", 0, None),
                 credit=0, end=1_000_000_000, cancelled=False, error=False)
    rows = [event, dict(event, key=("sub", 0), sess="s", end=4_000_000_000),
            dict(event, key=("r", 1), source=("r", 1, None), credit=4_001_000_000, end=5_000_000_000),
            dict(event, root="b", sess="b", key=("r", 1), source=("r", 1, None))]
    c = request_times._agentx_observed(rows, graph, 4_500_000_000)["counts"]
    assert (c["blocked"], c["explained"], c["edge"], c["edge_absent"]) == (1, 1, 1, 1)
    assert c["completed_by_stop"] == 3


def test_agentx_virtual_recycling(tmp_path):
    import pytest
    pytest.importorskip("aiperf")
    (tmp_path / "aiperf").mkdir()
    (tmp_path / "aiperf/benchmark_command.txt").write_text(
        "agentx profile --url http://localhost --model test --tokenizer test --concurrency 1 "
        "--benchmark-duration 3600 --server-metrics x --output-artifact-dir x "
        "--public-dataset semianalysis_cc_traces_weka_062126")
    run = request_times._agentx_run(tmp_path)
    trace = tmp_path / "traces.jsonl"
    trace.write_text(json.dumps(dict(id="r", models=["m"], block_size=64, hash_id_scope="local",
                                     requests=[dict(type="n", model="m", t=i, api_time=1., hash_ids=[0], out=2,
                                                    **{"in": 64}) for i in range(2)])))
    graph, lengths = request_times._agentx_graph(trace, run)
    events = [dict(phase=phase, key=("r", i), credit=0, start=0, end=seconds * 10**9, isl=64, osl=2,
                   itl=1, ttft=1, error=False, cancelled=False)
              for phase, seconds in (("warmup", 1), ("profiling", 401)) for i in range(2)]
    sent, lanes, primers, _ = request_times._agentx_forecast(run, graph, request_times._ResponseBank(events, lengths))
    assert len(lanes) == primers == 1
    assert len(sent["warmup"]) == 11
    rows = sent["profiling"]
    assert [r["credit"] for r in rows] == [i * 401 * 10**9 for i in range(9)]
    assert rows[-1]["end"] == 3609 * 10**9
    assert len({r["root"] for r in rows}) == 5

    from types import SimpleNamespace as Obj
    events[2].update(error=True, error_type="InvalidInferenceResultError", osl=None, ttft=None, itl=None)
    fit = Obj(delays=dict(warmup=1, profiling=10**9, cancel=3_000_000))
    bank = request_times._ResponseBank(events, lengths, invalid_returns=True)
    for e in events[2:]:
        e["end"] = 404 * 10**9
    sent, _, _, _ = request_times._agentx_forecast(
        run, graph, bank, lambda b, loop: request_times._ServiceRouter(b, loop, fit, None, 3.51))
    rows = sent["profiling"]
    assert rows[1]["credit"] == 405 * 10**9
    assert any(r["error"] and not r["cancelled"] for r in rows)
    assert rows[-1]["cancelled"] and rows[-1]["end"] is None
    assert rows[-1]["returned"] == 3630 * 10**9 + 3_000_000


def test_agentx_holdout_error_uses_only_measured_spread():
    def values(x):
        return dict.fromkeys(("n", "inputs", "outputs", "total_tput_per_gpu", "intvty_p90", "late"), x)

    result = request_times._agentx_errors(values(4), values(6), values(1))
    assert result["n"] == dict(error=-5, sd=math.sqrt(2))


def test_agentx_missing_draw_across_wrap():
    draws = [(0, "burst", "x"), (1, "c", "y"), (2, "b", "z")]
    check = request_times._agentx_draws(draws, list("abc"), 1, 1, {("a", 0): (30, 7)})
    assert check["aligned"] and check["observed"] == 2
    assert check["gaps"] == [dict(key=("a", 0), lengths=(30, 7), before=draws[1], after=draws[2])]
    assert not request_times._agentx_draws(draws, list("abcd"), 1, 1, {})["aligned"]


def _credit_fixture(tmp_path, cancel="partial", *, native=False):
    """One launch. The same worker gets credit zero in both phases."""
    w, tm = "worker_1234abcd", "timing_manager"
    streams = {"controller": [], tm: [], w: []}
    pids = {"controller": 1, tm: 2, w: 3}
    base = 1_700_000_000_000_000_000
    now = 100000
    phase = dict(phase=None, phase_index=None)
    exports = []

    def emit(service, name, **fields):
        nonlocal now
        now += 100
        stream = streams[service]
        r = dict(v=1, service=service, pid=pids[service], seq=len(stream) + 1, event=name,
                 mono_ns=now, wall_ns=base + now, anchor_end_ns=now + 1, phase=None, phase_index=None)
        if service == tm:
            r.update(phase)
        r.update(fields)
        stream.append(r)
        return r

    for service in streams:
        if service != "controller":
            emit("controller", "spawn", child=service, child_pid=pids[service])
        emit(service, "start", perf_ns=now + 90, ppid=1)
    emit(tm, "worker_ready", worker=w)

    def issue(n, turn, deferred=False):
        if not deferred:
            emit(tm, "submit", **turn)
        emit(tm, "ready", **turn, stopped=False)
        if turn["turn"] == 0 and not turn["depth"]:
            emit(tm, "session_slot", **turn, acquired=True)
        emit(tm, "prefill_wait", **turn)
        emit(tm, "prefill_slot", **turn, acquired=True)
        if phase["phase_index"] and turn["turn"] == 0 and not turn["depth"]:
            emit(tm, "tree_open", root=turn["root"], root_pending=True, children=0)
        c = dict(**turn, **phase, credit=n, issued_ns=base + now + 50)
        emit(tm, "issue", **c, turns=4, max_override=None, target=True)
        emit(tm, "assign", **c, worker=w)
        emit(tm, "dispatched", **c, worker=w)
        emit(w, "drop", **c, worker=w, drop_perf_ns=now + 85)
        return c

    def stop():
        emit(tm, "sending_stop", stop_ns=base + now + 90, timeout=True)
        emit(tm, "cancel_send", worker=w, credits=[3])
        emit(tm, "cancel_sent", worker=w, credits=[3])

    def cancel_task(c):
        emit(w, "cancel_receive", **phase, worker=w, credit=3, issued_ns=c["issued_ns"], found=True)

    def http(c, rid, partial=False):
        emit(w, "request", **c, request=rid, worker=w)
        t = now + 90
        emit(w, "send", **c, request=rid, header=rid, start_perf_ns=t, timestamp_ns=base + t)
        if rid == "one":
            emit(w, "first_sent", **c, ttft_ns=55)
            emit(tm, "first_release", credit=0, ttft_ns=55)
        if partial:
            stop()
            cancel_task(c)
        emit(w, "http_end", **c, request=rid, header=rid, status=200, error=partial, cancelled=partial,
             end_perf_ns=now + 85, headers_perf_ns=t + 25, send_start_perf_ns=t + 20, sent_perf_ns=t + 30,
             ack_perf_ns=t + 40, first_chunk_perf_ns=t + 50, last_chunk_perf_ns=t + 60, chunks=2, messages=4,
             response_id="chat-" + rid, response_header=None)
        emit(w, "content", **c, count=3, partial=partial, first_perf_ns=t + 55, delta_ns=[0, 8])
        return base + t

    def result(c, rid, start, outcome="result_pushed", synthetic=False, export=True):
        info = {k: c[k] for k in ("phase", "phase_index", "credit", "issued_ns", "turn", "corr")}
        info.update(origin_request=rid, origin_issued_ns=c["issued_ns"], origin_turn=c["turn"],
                    request=rid, error=synthetic)
        if synthetic:
            info.update(request="secondary", turn=0, issued_ns=None)
        emit(w, "result_queued", **info)
        emit(w, outcome, **info)
        if export:
            metadata = dict(phase_index=c["phase_index"], benchmark_phase=c["phase"], session_num=c["credit"],
                            x_correlation_id=c["corr"], worker_id=w, turn_index=info["turn"],
                            x_request_id=info["request"], conversation_id=c["dataset"], was_cancelled=False,
                            request_start_ns=start, request_end_ns=start + 63, credit_issued_ns=info["issued_ns"],
                            agent_depth=c["depth"], parent_correlation_id=c["parent"])
            if not synthetic:
                metadata.update(root_correlation_id=c["root"])
            exports.append(dict(metadata=metadata, error={"code": 500} if synthetic else None, metrics={}))

    def finish(c, cancelled=False, error=False, retry=False, first=False, late=False):
        fields = dict(**c, worker=w, cancelled=cancelled, error=error, first_token=first,
                      output_tokens=None if error or cancelled else 7)
        if not retry:
            emit(w, "return", **fields, record_emitted=not cancelled)
            emit(w, "return_sent", **c)
        emit(w, "task_done", **c, returned=not retry, task_cancelled=retry, record_emitted=not cancelled)
        if retry:
            emit(w, "retry_return", **fields, record_emitted=False)
        emit(tm, "receive", **fields)
        if late:
            emit(tm, "late", **c)
        else:
            emit(tm, "counted", **c, prefill_released=not first)

    def start_phase(i):
        phase.update(phase=("warmup", "profiling")[i], phase_index=i)
        emit(tm, "setup", phase_id=str(i))
        emit(tm, "workers_ready")
        emit(tm, "phase_start", start_ns=base + now + 90, start_perf_ns=now + 90)

    root = dict(root="a", dataset="A", corr="a", parent=None, turn=0, depth=0)
    start_phase(0)
    emit(tm, "primer", **root, lane=5)
    warm = issue(0, root)
    result(warm, "warm", http(warm, "warm"))
    emit(tm, "sending_stop", stop_ns=base + now + 90, timeout=False)
    finish(warm)
    emit(tm, "phase_end", end_ns=base + now + 90, grace=False)
    state = dict(corr="a", root="a", lane=5, dataset="A", parent=None, turn=0, blocked=False, offset_ms=0)
    emit(tm, "handoff", **state)
    start_phase(1)
    emit(tm, "resume", **state)
    c = issue(0, root)
    start = http(c, "one")
    result(c, "one", start)
    emit(tm, "spawn_child", **c, child="b", child_dataset="B", branch="fork", mode="fork",
         offset_ms=10, overlap=True)
    emit(tm, "branch", child="b", parent="a", turn=1, prerequisite="dep")
    child = dict(root="a", dataset="B", corr="b", parent="a", turn=0, depth=1)
    timer = dict(timer=41, handle=9, action="dispatch", corr="b", turn=0, loop_s=0.1, when_s=0.2)
    emit(tm, "arm", **timer, group="a")
    emit(tm, "shift_all", **timer, replacement=10, shift_s=0.1, target_s=0.1)
    timer.update(handle=10, when_s=None)
    if native:
        emit(tm, "arm", **timer, group="a")
    emit(tm, "fire", **timer)
    emit(tm, "submit", **child)
    emit(tm, "frontier", **child, paused=False, predecessors=[["A", 0, False]])
    emit(tm, "deferred", **child)
    finish(c, first=True)
    emit(tm, "predecessor_done", **c)
    emit(tm, "released", **child, by=0, by_issued_ns=c["issued_ns"])
    b = issue(1, child, deferred=True)
    result(b, "child", http(b, "child"), "result_failed", export=False)
    finish(b)
    join = dict(corr="a", turn=1, blocked=True, deadline_elapsed=True, requirements=[["dep", 1, 1, True]])
    emit(tm, "satisfied", **join, child="b", prerequisite="dep")
    emit(tm, "join_release", **join)
    parent = issue(2, dict(root, turn=1))
    emit(w, "request", **parent, request="original", worker=w)
    result(parent, "original", base + now, synthetic=True)
    finish(parent, error=True)
    emit(tm, "root_done", root="a", children=0)
    emit(tm, "tree_release", root="a", teardown=False)
    emit(tm, "lane_release", root="a", lane=5)
    emit(tm, "recycle_attempt", lane=5)
    fresh = dict(root, root="new", corr="new")
    emit(tm, "recycle", **fresh, lane=5)
    last = issue(3, fresh)
    if cancel == "partial":
        http(last, "partial", partial=True)
    elif cancel == "retry":
        stop()
        cancel_task(last)
        finish(last, cancelled=True, retry=True)
    else:
        result(last, "race", http(last, "race"), export=False)
        stop()
        finish(last)
        emit(w, "cancel_receive", worker=w, credit=3, found=False)
    emit(tm, "tree_release", root="new", teardown=True)
    emit(tm, "phase_end", end_ns=base + now + 90, grace=True)
    if cancel == "partial":
        finish(last, cancelled=True, late=True)
    emit(tm, "worker_shutdown", worker=w)
    for service, stream in reversed(streams.items()):
        if native and service == "controller":
            emit(service, "kill_request", child=w, child_pid=pids[w])
        emit(service, "shutdown", dropped=0)
        if not native or service != w:
            emit(service, "end", previous=len(stream), dropped=0, perf_ns=now + 90)
    paths = tmp_path / "credit-events"
    paths.mkdir()
    marks = {r["event"]: r for r in streams[tm] if r["phase_index"] == 1}
    (tmp_path / "aiperf.log").write_text(
        f"Worker registered: {w} (total=1, virtual_credits=0)\n"
        "Sent cancellation requests for 1 in-flight credits across 1 workers\n"
        f"PhaseRecordsStats(phase=CreditPhase.PROFILING, phase_index=1, start_ns={marks['phase_start']['start_ns']}, "
        f"sent_end_ns={marks['sending_stop']['stop_ns']}, requests_end_ns={marks['phase_end']['end_ns']})\n")
    if native:
        for stream in streams.values():
            for row in stream:
                row["phase_index"] = 0 if row["phase"] == "profiling" else None
        for row in exports:
            md = row["metadata"]
            md["phase_index"] = 0 if md["benchmark_phase"] == "profiling" else None
        with (tmp_path / "aiperf.log").open("a") as log:
            log.write(f"Registered Worker (id: '{w}')\n"
                      "Service worker process (pid: 3) still alive after bus shutdown grace; killing\n")
    return streams, exports


def _write_credit_fixture(tmp_path, streams, exports):
    directory = tmp_path / "credit-events"
    path = tmp_path / "profile_export.jsonl"
    for service, stream in streams.items():
        (directory / (service + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in stream))
    path.write_text("".join(json.dumps(r) + "\n" for r in reversed(exports)))
    return directory, path, tmp_path / "attempts.db"


def test_credit_events_lifecycle(tmp_path):
    import sqlite3
    from contextlib import closing

    streams, exports = _credit_fixture(tmp_path)
    directory, path, db = _write_credit_fixture(tmp_path, streams, exports)
    run = subprocess.run(TOOL + ["--credit-events", directory, "--credit-db", db, path], capture_output=True)
    assert run.returncode == 0, run.stderr
    summary = json.loads(run.stdout)
    assert summary["workers"] == summary["logged_registrations"] == 1
    assert summary["exports"] == 3
    warm, profile = summary["phases"]
    assert warm["issued"] == 1 and profile["issued"] == 4
    assert warm["received_during"] == {"grace": 1}
    assert warm["included"] == 0 and profile["included"] == 1
    assert profile["received_during"] == {"sending": 3, "after_phase": 1}
    assert profile["result"] == {"exported": 2, "push_failed": 1, "no_record": 1}
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT request,result_request,export_line,included,content_count,partial,prefill_release "
                           "FROM lifecycle ORDER BY phase_index,credit").fetchall() == [
            ("warm", "warm", 3, 0, 3, 0, "counted"), ("one", "one", 2, 1, 3, 0, "first_release"),
            ("child", "child", None, None, 3, 0, "counted"), ("original", "secondary", 1, 0, None, None, "counted"),
            ("partial", None, None, None, 3, 1, None)]
        assert con.execute("SELECT lane,reused_from,tree_release,response_id,disposition FROM lifecycle "
                           "WHERE credit=3").fetchone() == (5, "a", "teardown", "chat-partial", "late")
        data, = con.execute("SELECT data FROM events WHERE credit=3 AND event='content'").fetchone()
        times = json.loads(data)["arrivals_perf_ns"]
        assert times == [times[0], times[0], times[0] + 8]
        arm, = con.execute("SELECT seq FROM events WHERE event='arm'").fetchone()
        assert con.execute("SELECT arm_seq FROM events WHERE arm_seq IS NOT NULL").fetchall() == [(arm,)] * 3
        evidence = [json.loads(row[0]) for row in con.execute(
            "SELECT release_evidence FROM attempts WHERE credit IN (1,2) ORDER BY credit")]
        assert [[item[0] for item in row] for row in evidence] == [["fire", "released"], ["satisfied", "join_release"]]
        assert evidence[1][-1][2] == "satisfied"
        assert con.execute("SELECT corr FROM handoffs WHERE resume_seq > handoff_seq").fetchall() == [("a",)]


def test_credit_events_cancellation_outcomes(tmp_path):
    import sqlite3
    from contextlib import closing

    for mode, expected in [
        ("retry", (None, 1, 1, "no_record", None, None)),
        ("race", ("race", 0, 0, "pushed_unexported", None, 3)),
    ]:
        root = tmp_path / mode
        root.mkdir()
        args = _write_credit_fixture(root, *_credit_fixture(root, mode))
        summary = request_times.credit_lifecycle(*args)
        assert summary["phases"][1]["received_during"]["cancelling"] == 1
        with closing(sqlite3.connect(args[2])) as db:
            assert db.execute("SELECT request,cancel_found,cancelled,result,export_line,content_count "
                              "FROM lifecycle WHERE credit=3").fetchone() == expected


def test_credit_events_cancellation_snapshot():
    routing = request_times._CreditRouting({"first", "second"})
    for c, w in enumerate(("first", "second")):
        routing.register(dict(worker=w, event="worker_ready"))
        routing.route(dict(phase_index=1, credit=c, worker=w, event="assign", issued_ns=100 + c))
    for name in ("cancel_send", "cancel_sent"):
        routing.cancel_batch(dict(event=name, phase_index=1, worker="first", credits=[0]))
    routing.route(dict(phase_index=1, credit=1, worker="second", event="receive", issued_ns=101))
    routing.cancel_batch(dict(event="cancel_send", phase_index=1, worker="second", credits=[1]))
    assert routing.cancel_receive(dict(service="second", worker="second", credit=1, found=False,
                                       phase_index=None)) == 1


def _remove_observation(stream, name):
    stream.remove(next(r for r in stream if r["event"] == name))
    for n, row in enumerate(stream, 1):
        row["seq"] = n
    stream[-1]["previous"] = len(stream) - 1


def test_credit_events_unknown_is_not_zero(tmp_path):
    import sqlite3
    from contextlib import closing

    streams, exports = _credit_fixture(tmp_path)
    worker = streams["worker_1234abcd"]
    _remove_observation(worker, "content")
    first = next(r for r in worker if r["event"] == "http_end")
    first.update(response_id=None, header=None)
    next(r for r in worker if r["event"] == "content").update(count=0, delta_ns=[], first_perf_ns=None)
    args = _write_credit_fixture(tmp_path, streams, exports)
    summary = request_times.credit_lifecycle(*args)
    assert summary["phases"][0]["unknown_content"] == 1
    assert summary["phases"][0]["unknown_response_id"] == 1
    with closing(sqlite3.connect(args[2])) as db:
        assert db.execute("SELECT content_count FROM attempts WHERE credit=0 ORDER BY phase_index").fetchall() == [
            (None,), (0,)]


def test_credit_events_reject_loss_and_conflicts(tmp_path):
    import pytest
    import sqlite3

    cases = [
        ("spawn", {"child_pid": 20}, "roster"),
        ("end", {"previous": 900}, "footer"),
        ("shutdown", {"dropped": 1}, "dropped"),
        ("shutdown", {"event": "kill_request"}, "observation loss"),
        ("shutdown", {"event": "lost"}, "observation loss"),
        ("start", {"perf_ns": 123456789}, "perf clock"),
        ("phase_start", {"anchor_end_ns": 0}, "monotonic anchor"),
        ("assign", {"wall_ns": 1234}, "wall clock"),
        ("assign", {"seq": 90}, "identity/sequence"),
        ("assign", {"worker": "worker_99999999"}, "unregistered"),
        ("assign", {"phase_index": 1}, "phase identity"),
        ("dispatched", {"issued_ns": 99}, "credit identity"),
        ("drop", {"corr": "wrong"}, "credit identity"),
        ("drop", {"worker": "worker_99999999"}, "worker identity"),
        ("send", {"header": "different"}, "header mismatch"),
        ("http_end", {"first_chunk_perf_ns": 1}, "HTTP perf clock"),
        ("content", {"delta_ns": [0]}, "content deltas"),
        ("content", {"delta_ns": [0, -1]}, "content deltas"),
        ("result_queued", {"origin_turn": 44}, "result push identity"),
        ("first_release", {"credit": 99}, "unique live assignment"),
        ("cancel_send", {"credits": [3, 3]}, "duplicate cancellation"),
        ("cancel_receive", {"issued_ns": 1}, "wrong cancelled task"),
        ("fire", {"handle": 9}, "timer handle"),
        ("released", {"by_issued_ns": 1}, "predecessor release"),
        ("resume", {"offset_ms": 1}, "unmatched warmup"),
        ("join_release", {"requirements": [["dep", 1, 0, True]]}, "requirements"),
        ("satisfied", {"child": "not-b"}, "branch edge"),
        ("recycle", {"lane": 6}, "lane release"),
        ("receive", {"cancelled": True}, "return/receive"),
        ("counted", {"prefill_released": False}, "prefill release"),
    ]
    for index, (event, changes, message) in enumerate(cases):
        root = tmp_path / str(index)
        root.mkdir()
        streams, exports = _credit_fixture(root)
        next(r for stream in streams.values() for r in stream if r["event"] == event).update(changes)
        args = _write_credit_fixture(root, streams, exports)
        with pytest.raises(ValueError, match=message):
            request_times.credit_lifecycle(*args)
        assert not args[2].exists()

    for case in ("partial", "footer", "roster", "duplicate", "log", "export", "double_export", "missing",
                 "repeated", "origin", "lost_timer", "missing_branch"):
        root = tmp_path / case
        root.mkdir()
        streams, exports = _credit_fixture(root)
        worker = streams["worker_1234abcd"]
        if case == "footer":
            worker.pop()
        elif case == "roster":
            streams.pop("worker_1234abcd")
        elif case == "missing":
            _remove_observation(worker, "drop")
        elif case == "lost_timer":
            _remove_observation(streams["timing_manager"], "fire")
        elif case == "missing_branch":
            _remove_observation(streams["timing_manager"], "branch")
        elif case == "repeated":
            next(r for r in worker if r["event"] == "content")["event"] = "return_sent"
        elif case == "export":
            exports[1]["metadata"]["worker_id"] = "wrong"
        elif case == "double_export":
            exports.append(exports[1])
        elif case == "origin":
            for r in worker:
                if r.get("request") == "secondary":
                    r["origin_issued_ns"] = 123
        elif case == "log":
            (root / "aiperf.log").write_text("")
        args = _write_credit_fixture(root, streams, exports)
        service = args[0] / "timing_manager.jsonl"
        if case == "partial":
            service.write_bytes(service.read_bytes()[:-1])
        elif case == "duplicate":
            (args[0] / "second.jsonl").write_bytes(service.read_bytes())
        with pytest.raises((ValueError, sqlite3.IntegrityError)):
            request_times.credit_lifecycle(*args)
        assert not args[2].exists()


def test_credit_events_timer_identity_with_reuse():
    # The coroutine address is reusable as soon as its old timer has closed.
    live = {}
    timer = dict(phase_index=0, timer=1, action="issue_credit", handle=2, loop_s=4, when_s=12, corr="a", turn=3)
    assert request_times._credit_timer(live, dict(timer, event="arm", seq=10)) == 10
    shift = dict(timer, event="shift_group", seq=11, replacement=5, target_s=6, shift_s=6)
    assert request_times._credit_timer(live, shift) == 10
    assert request_times._credit_timer(live, dict(timer, event="timer_cancel", seq=12, handle=5, when_s=6)) == 10
    assert not live
    assert request_times._credit_timer(live, dict(timer, event="arm", seq=13)) == 13
    assert request_times._credit_timer(live, dict(timer, event="fire", seq=14, loop_s=12)) == 13
    assert not live


def test_credit_events_native_phase_and_roster(tmp_path):
    import pytest

    assert request_times._credit_phase("warmup", None) == 0
    assert request_times._credit_phase("profiling", 0) == 1
    assert request_times._credit_phase(None, None) is None
    for pair in [("warmup", 0), ("profiling", None), ("profiling", False), ("profiling", 1)]:
        with pytest.raises(ValueError, match="native phase"):
            request_times._credit_phase(*pair)

    path = tmp_path / "aiperf.log"
    path.write_text("Registered Worker (id: 'worker_9e363326')\n"
                    "PhaseRecordsStats(phase=CreditPhase.PROFILING, phase_index=0, profiling_index=0, "
                    "phase_name='profiling', phase_kind='profiling', start_ns=1798673352944478173, "
                    "sent_end_ns=1798676952945398241, requests_end_ns=1798676992946196432\n")
    phases = [{}, dict(start_ns=1798673352944478173, stop_ns=1798676952945398241, end_ns=1798676992946196432)]
    assert request_times._credit_log(path, phases, {"worker_9e363326"}, [], native=True) == 1
    with pytest.raises(ValueError, match="roster"):
        request_times._credit_log(path, phases, {"worker_9e363326", "worker_837931e9"}, [], native=True)


def test_native_replacement_and_kill(tmp_path):
    import pytest

    for case in ("valid", "replacement arm", "invalid kill"):
        root = tmp_path / case
        root.mkdir()
        streams, exports = _credit_fixture(root, native=True)
        if case == "replacement arm":
            next(r for r in streams["timing_manager"] if r["event"] == "arm" and r["handle"] == 10)["handle"] = 9
        elif case == "invalid kill":
            next(r for r in streams["controller"] if r["event"] == "kill_request")["child_pid"] = 4
        args = _write_credit_fixture(root, streams, exports)
        if case == "valid":
            with pytest.raises(ValueError, match="kill_request: unexpected event or observation loss"):
                request_times.credit_lifecycle(*args)
            assert not args[2].exists()
            summary = request_times.credit_lifecycle(*args, native=True)
            assert summary["prefix_only"]["worker_1234abcd"][0] == 3
        else:
            with pytest.raises(ValueError, match=case):
                request_times.credit_lifecycle(*args, native=True)
            assert not args[2].exists()


def test_native_clocks_preserve_partial_and_reused_credit(tmp_path):
    import sqlite3
    from contextlib import closing

    streams, exports = _credit_fixture(tmp_path, native=True)
    args = _write_credit_fixture(tmp_path, streams, exports)
    request_times.credit_lifecycle(*args, native=True)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("attach database ? as credit", (str(args[2]),))
        db.row_factory = sqlite3.Row
        profile = request_times.credit_frontier(db)[1]
        assert profile["original_arms"] == profile["fire"] == profile["shift_all"] == 1
        assert profile["deferred_without_close"] == 0
        rows = [request_times.credit_clocks(db, row) for row in db.execute(
            "select * from credit.attempts where request in ('warm','one','partial') order by phase_index,credit")]
        assert [(r["raw_phase_index"], r["credit"]) for r in rows] == [(None, 0), (0, 0), (0, 3)]
        assert rows[2]["usage"] is None and rows[2]["export_line"] is None
        assert rows[2]["clocks"]["first"] - rows[2]["clocks"]["first_chunk"] == 5
        assert rows[2]["delays_ns"]["cancel_send_to_cancel_receive"] > 0


def test_service_advance_delivery_and_manager_clocks():
    from types import SimpleNamespace as Obj

    key = "x", 0
    fit = Obj(steps={4: [2]}, delays=dict(service_to_first=7, service_to_last=3, last_to_export_end=4, profiling=19))
    bank = Obj(draw=lambda phase, k: (10, 999, 23, 4, 700, 0.001))
    clock = Obj(assign=lambda start, expected, steps: (expected, expected + steps * 30))
    router = request_times._ServiceRouter(bank, None, fit, clock, 3.51)
    router.phase = "profiling"
    row = router.plan(key, 100)
    assert (row["first"], row["content"], row["last"], row["last_content"]) == (1103, 1110, 1163, 1166)
    assert (row["end"], row["receive"], row["itl"]) == (1170, 1189, 0.00002)
    clock.assign = lambda *args: None
    assert router.plan(key, 100)["end"] is None


def test_service_relative_sd_is_not_range():
    def scores(x):
        return dict(total_tput_per_gpu=x, intvty_p90=x)
    result = request_times.service_errors(scores(109), scores(100), scores(110))
    assert result["intvty_p90"]["spread"] == math.sqrt(50) / 105
    assert not result["total_tput_per_gpu"]["within"]


def test_service_calibration_ignores_cancelled_content(tmp_path):
    import pytest

    def row(phase, cancelled=False):
        d = dict(end_to_receive=3, service_to_first=5, service_to_last=6, last_to_export_end=7,
                 cancel_send_to_cancel_receive=11, cancel_receive_to_receive=12)
        return dict(observation=dict(phase=phase, delays_ns=d), attempt=dict(error=0), client=None if cancelled else {},
                    labels=["unexported"] if cancelled else (["warmup"] if phase == "warmup" else ["scored"]),
                    work=dict(handed=3, output=3, advancing=1, first_callback=0, cancelled=cancelled, rows=2))
    links = tmp_path / "links"
    rows = [row("warmup"), row("profiling"), row("profiling", True)]
    links.write_text("".join(json.dumps(r) + "\n" for r in rows))
    fit = request_times.ServiceCalibration(links)
    assert fit.steps == {3: [1]} and fit.delays["cancel"] == 23 and fit.counts["cancelled_rows"] == 2
    rows[-1]["client"] = dict(osl=2)
    links.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="cancelled attempt exported"):
        request_times.ServiceCalibration(links)


def test_rank_verification_stop():
    import numpy as np
    import pytest

    class Stream:
        def random(self, n):
            return np.asarray([0.8, 0.3, 0.2][:n])

    draw = request_times._draw_verifies
    assert draw(Stream(), 5, 3.51, "V") == (2, 1, 3, 0)
    assert draw(Stream(), 6, 3.51, "V") == (2, 2, 2, 4)
    assert draw(Stream(), 5, 3.51, "T") == (2, 1, 3, 4)
    assert draw(Stream(), 1, 3.51, "V") == (0, 1, 0, 0)
    with pytest.raises(ValueError):
        draw(Stream(), 0, 3.51, "T")


def _limits():
    from e2e_decompose import RankLimits
    return RankLimits(ranks=8, width=6, slots=160, budget=32768, chunk=8192, window=128)


def test_rank_forecast_callbacks(tmp_path):
    import pytest
    pytest.importorskip("aiperf")
    (tmp_path / "aiperf").mkdir()
    (tmp_path / "aiperf/benchmark_command.txt").write_text(
        "agentx profile --url http://localhost --model test --tokenizer test --concurrency 1 "
        "--benchmark-duration 3600 --server-metrics x --output-artifact-dir x "
        "--public-dataset semianalysis_cc_traces_weka_062126")
    run = request_times._agentx_run(tmp_path)
    trace = tmp_path / "traces.jsonl"
    trace.write_text(json.dumps(dict(id="r", models=["m"], block_size=64, hash_id_scope="local",
                                     requests=[dict(type="n", model="m", t=i, api_time=1., hash_ids=[0], out=2,
                                                    **{"in": 64}) for i in range(2)])))
    graph, lengths = request_times._agentx_graph(trace, run)
    sec = 10**9
    events = [dict(phase=p, key=("r", i), credit=0, start=0, end=sec, isl=64, osl=2, itl=7, ttft=1,
                   error=False, cancelled=False) for p in ("warmup", "profiling") for i in range(2)]
    fit = dict(engine="T", counts={}, samples=[[i, ["r", i], 0, 64, 0, 0] for i in range(2)],
               delays=dict(warmup=1, profiling=sec, cancel=3_000_000, admission=2,
                           service_to_first=0, service_to_last=0, last_to_export_end=0))
    rounds = [[i, t*sec, (t+1)*sec, 0, 64, 1] for i, t in enumerate([1, 10, 11, 3631, 3632])]
    model = request_times.RankForecast(fit, dict(engine="T", streams=[rounds]*8), 42, limits=_limits())
    bank = request_times._ResponseBank(events, lengths)
    sent, _, _, _ = request_times._agentx_forecast(
        run, graph, bank, lambda b, loop: request_times._RankRouter(b, loop, model, model, 3.51))
    first, second = sent["profiling"]
    assert first["placed"] == [(0, 64)] and first["end"] == 11*sec
    assert first["returned"] == second["credit"] == 12*sec
    assert second["cancelled"] and second["returned"] == 3630*sec+3_000_000
    assert model.audit()["after_return_tokens"] == 64
    model = request_times.RankSubstitution(fit, dict(engine="T", streams=[rounds]*8), 42,
                                          limits=_limits(), lanes=1, cuts_s=(60, 1800, 3600, 3640))
    bank = request_times._ResponseBank(events, lengths)
    sent, _, _, _ = request_times._agentx_forecast(
        run, graph, bank, lambda b, loop: request_times._SubstitutionRouter(b, loop, model, model, 3.51))
    assert sent["profiling"][0]["identity"][1] == 0
    assert sent["profiling"][0]["returned"] == 12*sec



def test_cancelled_decode_without_local_gate():
    fit = dict(engine="V", counts={}, samples=[], delays={})
    rounds = [[1, 10, 20, 0, 5, 1], [2, None, None, 0, 0, 0], [3, 30, 40, 1, 0, 0]]
    model = request_times.RankForecast(fit, dict(engine="V", streams=[rounds]*8), 42, limits=_limits())
    cal = model.calendars[0]
    cal.add(dict(k=0, scheduled=5, ready=1, cancelled=True, returned=15, n=2, tail=0, hit=0, replay=0))
    cal.open(10, 1)
    audit = model.audit()
    assert audit["unobserved_gate"] == audit["after_return_rows"] == 1


def test_rank_transfers_are_one_visit_behind():
    samples = [(1, ["x", 1], 3, 2000, 1024, 128), (2, ["y", 1], 2, 555, 0, 0),
               (3, ["x", 1], 3, 2000, 0, 0), (4, ["x", 1], 0, 2000, 0, 0)]
    result = request_times.rank_choices(dict(samples=samples))
    assert result["counts"] == dict(repeats=2, rank=1, length=2, cost=1, cost_l1=896,
                                    same_inputs=1, different_hit=1)
    assert result["example"]["before"] == (1, 1024, 128)


def test_substitution_identity_and_missing_support():
    import pytest
    turns = request_times._LaneTurns()
    key = ("child", 0)
    turns.identify("warmup", 0, "root", key)
    resumed = turns.identify("profiling", 0, "root", key)
    recycled = turns.identify("profiling", 0, "other", key)
    assert resumed != recycled and resumed[3] == 0 and recycled[3] is None
    assert turns.identify("profiling", 1, "root", key) != resumed
    with pytest.raises(ValueError, match="ambiguous"):
        turns.identify("profiling", 0, "other", key)
    assert request_times._placement_sample([(2, 300, 256, 128)], 256, 0) == (0, 0)
    assert request_times._placement_sample([], 300, 0) == (0, 0)


def test_substitution_clock_and_delivery():
    import pytest
    fit = dict(engine="V", counts={}, samples=[[1, ["x", 0], 2, 100, 0, 0]],
               delays=dict(admission=10, service_to_first=1, service_to_last=2, last_to_export_end=3, profiling=4))
    ref = dict(engine="V", streams=[[(0, 10, 20, 0, 5, 1), (2, 30, None, 0, 0, 0), (3, 40, 60, 1, 0, 0)]]*8)
    options = dict(limits=_limits(), lanes=1024, cuts_s=(60, 1800, 3600, 3640))
    with pytest.raises(ValueError, match="missing reference"):
        request_times.RankSubstitution(fit, ref, 42, omit=["clock"], **options)
    model = request_times.RankSubstitution(fit, ref, 42, reference=ref, omit=["clock", "opening"], **options)
    assert model.calendars[0].done == {0: 25, 2: None, 3: 55}
    assert model.calendars[0].openings == [(10, 0), (40, 3)]
    row = dict(pair=(25, 55), start=5, n=3, limit=11, observed=dict(cancelled=False))
    assert not model.deliver(row)
    row["observed"]["delivery"] = 3, 6, 9
    assert model.deliver(row)
    assert (row["content"], row["end"], row["receive"]) == (28, 61, 70)
    row["observed"]["delivery"] = 99, 6, 9
    assert not model.deliver(row)


def test_substitution_child_lane_and_failure():
    import asyncio
    from types import SimpleNamespace
    import pytest

    router = request_times._SubstitutionRouter(None, None, None, SimpleNamespace(), 3.51)
    router.lanes = {}
    router.record_lane("parent", 5)
    router.record_lane("parent", 5)
    with pytest.raises(ValueError, match="changed lanes"):
        router.record_lane("parent", 7)
    child = SimpleNamespace(conversation_id="child", turn_index=1, effective_root_correlation_id="absent")
    with pytest.raises(KeyError):
        asyncio.run(router.send_credit(child))
    assert isinstance(router.clock.issue_failure, KeyError)


def _substitution_inputs(engine):
    sec = 10**9
    fit = dict(engine=engine, counts={}, samples=[[1, ["x", 0], 2, 100, 0, 0]],
               delays=dict(admission=0, service_to_first=0, service_to_last=0, last_to_export_end=0, profiling=0))
    turns = {}
    rounds = []
    for k, (issue, gate, end) in enumerate([(0, 1, 62), (60, 61, 3629), (1800, 3628, 3630),
                                             (3600, 3629, 3642), (3640, 3641, 3643)]):
        identity = ("profiling", k, 0, None, ("x", 0))
        turns[identity] = dict(identity=identity, rank=2, key=("x", 0), k=k, seq=k, credit=issue*sec,
                               start=issue*sec, ready=gate*sec, end=end*sec, returned=end*sec,
                               root=k, sess=k, isl=100, osl=2, hit=0, replay=0, scheduled=100,
                               n=1, tail=0, cancelled=False, delivery=(0, 0, 0))
        rounds.append([k, gate*sec, (gate+1)*sec, 0, 100, 1])
    rounds.append([5, None, None, 0, 0, 0])
    return fit, dict(engine=engine, streams=[rounds]*8, turns=turns, shifts={})


def test_substitution_cut_boundaries():
    import pytest

    fit, ref = _substitution_inputs("T")
    options = dict(limits=_limits(), lanes=1024, cuts_s=(60, 1800, 3600, 3640))
    model = request_times.RankSubstitution(fit, ref, 42, reference=ref, **options)
    result = model.frozen({}, 3.51, 8, send_s=3600, grace_s=30)
    audit = result["audit"]
    assert [c["issued"] for c in audit["profiling"]["cuts"].values()] == [[i, i] for i in range(1, 5)]
    assert audit["profiling"]["cuts"]["60"]["equal_lanes"] == 1024
    assert audit["activity"]["0"]["local"] == 8 and audit["activity"]["3640"]["local"] == 24
    assert result["prediction"]["n"] == 3 and result["prediction"]["last_minus_stop_s"] == 30
    options.update(lanes=5, cuts_s=(1, 61))
    model = request_times.RankSubstitution(fit, ref, 42, reference=ref, **options)
    cuts = model.compare([])["profiling"]["cuts"]
    assert cuts["1"]["equal_lanes"] == 4 and cuts["61"]["equal_lanes"] == 3
    assert cuts["61"]["observed"][1] == [0, 0, 200, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="increasing"):
        request_times.RankSubstitution(fit, ref, 42, limits=_limits(), lanes=5, cuts_s=(1, 1))


def test_substitution_fixed_permissions():
    import pytest

    fit, ref = _substitution_inputs("V")
    options = dict(limits=_limits(), lanes=5, cuts_s=(60, 1800, 3600, 3640), reference=ref)
    permissions = [{0: "defer", 1: "allow", 2: "allow", 3: "allow", 4: "allow", 5: "dummy"}] * 8
    model = request_times.RankSubstitution(fit, ref, 42, **options)
    model.frozen({}, 3.51, 8, send_s=3600, grace_s=30, permissions=permissions)
    assert model.calendars[2].requests[0]["placed"] == [(1, 100)]
    model = request_times.RankSubstitution(fit, ref, 42, omit=["opening"], **options)
    with pytest.raises(ValueError, match="fixed diagnostic"):
        model.frozen({}, 3.51, 8, send_s=3600, grace_s=30, permissions=permissions)


def test_generation_identity_scope():
    from collections import Counter

    counts = Counter()
    a = dict(length=257, equal=1, prior=0, ready=0, ever=0, estimate=0, hit=0)
    b = dict(a, prior=256, ready=256, ever=256, hit=256)
    for dp in (0, 1):
        request_times._generation_match(counts, (dp, "m", "x", b), (0, "m", "x", a))
    assert counts["messages"] == 2
    assert counts["same_formatted"] == counts["changed_equal_formatted"] == 1
    assert counts["changed_before_publication"] == 1
    assert counts["changed_with_removal"] == 0
    request_times._generation_match(counts, (0, "n", "y", dict(a, equal=2, ever=256)), (0, "m", "x", b))
    assert counts["changed_with_removal"] == 1 and counts["changed_equal_wire"] == 1


def _generation_inputs(tmp_path):
    import sqlite3
    from contextlib import closing

    credits, service = tmp_path/"credits", tmp_path/"service"
    claims, lanes = {}, {}
    with closing(sqlite3.connect(credits)) as db, closing(sqlite3.connect(service)) as work:
        request_times._credit_schema(db)
        db.execute("""insert into events(event,data) values('start','{"generation":1}')""")
        work.execute("create table admission(dp,k,phase_index,credit,first_i,first_row,queue)")
        for seq, (event, phase, root) in enumerate([("handoff", 0, "a"), ("resume", 1, "a"),
                                                   ("lane_release", 1, "a"), ("recycle", 1, "b")], 1):
            request_times._credit_tree(db, lanes, dict(event=event, phase_index=phase, root=root, lane=5, seq=seq))
        for k, (phase, credit, root) in enumerate([(0, 0, "a"), (1, 0, "a"), (1, 1, "b")], 1):
            db.execute("insert into attempts(phase_index,credit,root,cancelled,partial) values(?,?,?,?,0)",
                       (phase, credit, root, credit))
            mint = dict(lane=5, mint_index=int(root == "b"), trace_pass=0, branch=None, base="t",
                        minted_marker=root, issued_marker=root)
            issue = dict(generation=mint, corr=root, parent=None, dataset="A", turn=0)
            sent = dict(generation=dict(messages="m", marker=root, trace="t", kind="main", outer=0, inner=None,
                                        cap=7, planned_cap=7, history=1, reset=False, last_reset=None,
                                        before="a", after="b", wire_edge="c"))
            for event, data in (("issue", issue), ("send", sent)):
                db.execute("insert into events(phase_index,credit,event,data) values(?,?,?,?)",
                           (phase, credit, event, json.dumps(data)))
            work.execute("insert into admission values(0,?,?,?,?,0,?)",
                         (k, phase, credit, k, json.dumps(dict(admit=[k-1], release=[k]))))
            claims[k] = dict(first=k, pos=0, length=257, equal=1, hit=256*phase, prior=0, ready=0, ever=0,
                             estimate=0, full=256, one=256, two=256, pinned=0)
        db.commit()
        work.commit()
    return credits, service, [dict(claims=claims)]


def test_generation_cache_lane_reuse(tmp_path):
    from dataclasses import replace
    import pytest

    inputs = _generation_inputs(tmp_path)
    limits = _limits()
    summary, caps = request_times.generation_cache(*inputs, limits=limits)
    assert summary["lanes"] == [1, 1] and summary["mints"] == 2
    assert caps == {("A", 0): (0, 7)}
    totals = summary["totals"]
    assert totals["warmup_initial"]["claims"] == totals["profile_carried"]["claims"] == 1
    assert totals["profile_recycled"]["claims"] == totals["profile"]["reused"] == 1
    assert totals["profile"]["replay"] == 256
    assert summary["repeats"]["across_source"]["changed_equal_wire"] == 1
    assert summary["repeats"]["profile_turn"]["marker"] == 0
    shorter, _ = request_times.generation_cache(*inputs, limits=replace(limits, window=64))
    assert shorter["totals"]["profile"]["replay"] == 128
    inputs[2][0]["claims"][3]["first"] = 4
    with pytest.raises(ValueError, match="outside live queue"):
        request_times.generation_cache(*inputs, limits=limits)
