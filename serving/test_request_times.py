"""CPU tests for request_times.py on a cut of an AgentX hour (fixtures/request-times/, README.md there).

Run: cd serving && python3 -m pytest -q -p no:cacheprovider test_request_times.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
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
    for bad_arg, msg in (("h1,h2:h3", "two or more labels a side"), ("h1,h2", "two or more labels a side"),
                         ("h1,h2:h3,h9", "no input labelled h9")):
        bad = subprocess.run(TOOL + ["--effect", bad_arg] + points, capture_output=True, text=True)
        assert bad.returncode != 0 and msg in bad.stderr


def test_docstring_quotes_no_run():
    """request_times.py's text (its --help) states the rules, not one run's numbers."""
    import re
    assert not re.search(r"\d+\.\d+ \+ \d+\.\d+|measured\)", request_times.__doc__)
