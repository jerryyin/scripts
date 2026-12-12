#!/usr/bin/env python3
"""CPU tests for engine_logs.py and the --engine modes of e2e_decompose.py / batch_log.py, on fixtures cut from two
reference-engine smoke runs (fixtures/engine-logs/README.md) and small synthetic inputs (run with pytest or
directly)."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_log  # noqa: E402
import engine_logs as EL  # noqa: E402

FX = HERE / "fixtures" / "engine-logs"
SGL = FX / "sglang-dp2tp2-batch-lines.log"
VLL = FX / "vllm-dp2-stats-lines.log"
SGL_M = FX / "aiperf-server-metrics-sglang-dp2tp2.json"
VLL_M = FX / "aiperf-server-metrics-vllm-dp2.json"
EST = "-05:00"  # the smoke servers' local time (05:53Z was logged as 00:53)
T0 = 1796277780.0  # 2026-12-03T01:03:00-05:00


def sglang_events():
    with open(SGL) as fh:
        return EL.parse_sglang_lines(fh, EL.utc_offset_s(EST), 40)


def test_sglang_line_fields_and_ranks() -> None:
    ev = sglang_events()
    assert len(ev) == 72  # 74 lines, 2 of them aiter messages
    kinds = {(e["dp_rank"], e["kind"]): 0 for e in ev}
    for e in ev:
        kinds[(e["dp_rank"], e["kind"])] += 1
    assert kinds == {(0, "Prefill"): 8, (1, "Prefill"): 11, (0, "Decode"): 27, (1, "Decode"): 26}
    d0 = ev[0]
    assert (d0["kind"], d0["dp_rank"], d0["running"], d0["full_tokens"], d0["avg_accept_len"], d0["gen_tput"],
            d0["queue"], d0["cuda_graph"]) == ("Decode", 0, 4, 432896, 3.58, 441.26, 0, True)
    assert d0["avg_seq_len"] == 432896 / 4 and d0["ts_stamp"] == T0
    p = next(e for e in ev if e["kind"] == "Prefill")
    assert (p["new_seq"], p["new_token"], p["cached_token"], p["running"], p["input_tput"], p["token_usage"]) == \
        (1, 533, 50176, 3, 337.14, 0.01)
    # the default reader (TokenSpeed lines) sees none of SGLang's lines: "batch," is not "batch."
    with open(SGL) as fh:
        assert batch_log.parse_lines(fh) == []


def test_sglang_prefill_chain_and_decode_estimate() -> None:
    ev = sglang_events()
    q = EL.refine_sglang_times(ev, 40)  # idempotent on refined events
    for r in ("0", "1"):
        assert q[r]["prefill_chains"] == 1 and q[r]["prefill_offset_width_max_s"] < 0.5
    for r in (0, 1):
        L = [e for e in ev if e["dp_rank"] == r]
        P = [e for e in L if e["kind"] == "Prefill"]
        for a, b in zip(P, P[1:]):  # exact gaps: #new-token / input throughput
            assert abs((b["ts"] - a["ts"]) - b["new_token"] / b["input_tput"]) < 1e-6
        for e in L:  # every refined time lies in its own logged second, in log order
            assert e["ts_stamp"] - 1e-9 <= e["ts"] < e["ts_stamp"] + 1.0
        assert all(x["ts"] <= y["ts"] + 1e-9 for x, y in zip(L, L[1:]))
        D = [e for e in L if e["kind"] == "Decode"]
        est = [e for e in D if e["ts_source"] == "gen-throughput estimate"]
        assert len(est) == len(D) - 1
        qr = q[str(r)]
        assert qr["decode_stamp_span_s"] == D[-1]["ts_stamp"] - D[0]["ts_stamp"]
        assert abs(qr["decode_estimate_sum_s"] - qr["decode_stamp_span_s"]) < 2.0


def sglang_rounds(n_rounds=1500, interval=4, seed=7):
    """Synthetic SGLang-like events of two lockstep DP ranks: per round each rank prefills (15%) or decodes; a round
    lasts its slowest rank (prefill 50 ms + 20 us/new token, decode 10 ms + 1 ms/running, the same running on both
    ranks); a Prefill line opens a prefill round, a Decode line closes every interval-th decode round of the rank
    (SGLang counts decode rounds only)."""
    import random
    rnd = random.Random(seed)
    ev, t, dec = [], 1000.0, {0: 0, 1: 0}
    for i in range(n_rounds):
        running = 2 + (i // 200) % 6
        pre = {r: rnd.random() < 0.15 for r in (0, 1)}
        tok = {r: rnd.choice((512, 2048, 8192)) for r in (0, 1)}
        cost = {r: (0.05 + 20e-6 * tok[r]) if pre[r] else (0.010 + 0.001 * running) for r in (0, 1)}
        for r in (0, 1):
            if pre[r]:
                ev.append({"ts": t, "kind": "Prefill", "dp_rank": r, "new_seq": 1, "new_token": tok[r],
                           "cached_token": 0, "running": running})
        t += max(cost.values())
        for r in (0, 1):
            if not pre[r]:
                dec[r] += 1
                if dec[r] % interval == 0:
                    ev.append({"ts": t, "kind": "Decode", "dp_rank": r, "running": running})
    return sorted(ev, key=lambda e: e["ts"])


def test_interval_fit_sglang_count_rule() -> None:
    """The sglang count rule (interval decode rounds + the rank's own prefill rounds per Decode-line interval, q of
    the decode rounds lasting a peer's prefill) recovers the synthetic costs; TokenSpeed's rule (one counter for every
    round) fits worse."""
    ev = sglang_rounds()
    f = batch_log.interval_fit(ev, 0, 1e9, 4, peer_tol_s=0.001, count_rule="sglang")
    c = f["coef_s"]
    assert f["count_rule"] == "sglang" and f["r2"] > 0.999, f["r2"]
    assert abs(c["fixed_per_round"] + c["per_request"] - 0.05) < 2e-3 and abs(c["per_new_token"] - 20e-6) < 3e-7
    assert abs(c["decode_round"] - 0.010) < 2e-3 and abs(c["decode_per_running"] - 0.001) < 3e-4
    g = batch_log.interval_fit(ev, 0, 1e9, 4, peer_tol_s=0.001)
    assert g["count_rule"] == "tokenspeed" and g["r2"] < f["r2"]


def test_prometheus_snapshot_pair_and_quantile() -> None:
    first = """# TYPE vllm:prompt_tokens counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 100
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_bucket{engine="0",le="0.5"} 1
vllm:request_queue_time_seconds_bucket{engine="0",le="1.0"} 2
vllm:request_queue_time_seconds_bucket{engine="0",le="+Inf"} 2
vllm:request_queue_time_seconds_sum{engine="0"} 1.0
vllm:request_queue_time_seconds_count{engine="0"} 2
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 4
"""
    last = """# TYPE vllm:prompt_tokens counter
vllm:prompt_tokens_total{engine="0",model_name="m"} 1100
vllm:prompt_tokens_created{engine="0",model_name="m"} 17
# TYPE vllm:request_queue_time_seconds histogram
vllm:request_queue_time_seconds_bucket{engine="0",le="0.5"} 3
vllm:request_queue_time_seconds_bucket{engine="0",le="1.0"} 12
vllm:request_queue_time_seconds_bucket{engine="0",le="+Inf"} 12
vllm:request_queue_time_seconds_sum{engine="0"} 8.0
vllm:request_queue_time_seconds_count{engine="0"} 12
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="m"} 8
"""
    n = EL.prom_snapshot_pair(first, last)
    assert n["metrics"]["vllm:prompt_tokens"]["series"][0]["stats"]["total"] == 1000
    h = n["metrics"]["vllm:request_queue_time_seconds"]["series"][0]
    assert h["stats"] == {"sum": 7.0, "count": 10} and h["buckets"] == {"0.5": 2, "1.0": 10, "+Inf": 10}
    assert abs(EL.prom_quantile(h["buckets"], 0.5) - (0.5 + 0.5 * 3 / 8)) < 1e-12
    assert n["metrics"]["vllm:num_requests_running"]["series"][0]["stats"]["max"] == 8
    p = EL.metric_parts(n, "vllm")
    assert p["ranks"]["0"]["queue_time_s"]["mean"] == 0.7 and p["ranks"]["0"]["prompt_tokens"] == 1000


def test_aiperf_metrics_vllm_endpoint_and_parts() -> None:
    n = EL.read_aiperf_server_metrics(str(VLL_M))
    assert n["endpoint"] == "http://127.0.0.1:32301/metrics"  # the engine, not the router the client targets
    r0 = EL.metric_parts(n, "vllm")["ranks"]["0"]
    assert r0["prompt_tokens_by_source"]["local_compute"] == 10964066
    assert abs(r0["acceptance_length"] - (1 + 1048464 / 417590)) < 1e-12
    assert r0["iteration_tokens (one record per engine-step stats record)"]["count"] == 7685
    assert EL.read_aiperf_server_metrics(str(VLL_M), "32300")["endpoint"].endswith(":32300/metrics")


def test_aiperf_metrics_sglang_parts() -> None:
    p = EL.metric_parts(EL.read_aiperf_server_metrics(str(SGL_M)), "sglang")
    r0, r1 = p["ranks"]["0"], p["ranks"]["1"]
    assert (r0["prefill_rounds"], r0["decode_rounds"], r1["prefill_rounds"]) == (513, 23428, 625)
    assert abs(r0["forward_s (run_batch + process_batch_result)"] - (120.05510422200015 + 453.9079037240002)) < 1e-9
    assert r0["queue_time_s"]["count"] == 590 and p["global"]["spec_verify_calls"] == 336994


def test_vllm_stats_lines() -> None:
    with open(VLL) as fh:
        ev = EL.parse_vllm_lines(fh, 2026, EL.utc_offset_s(EST))
    assert [e["kind"] for e in ev] == ["Stats", "Spec", "Stats", "Spec", "Stats", "Spec"]
    s = ev[2]
    assert (s["prompt_tput"], s["gen_tput"], s["running"], s["waiting"], s["kv_used_pct"], s["prefix_hit_pct"],
            s["external_prefix_hit_pct"], s["dp_rank"]) == (14863.7, 5075.8, 65, 0, 10.0, 97.1, 0.0, None)
    assert ev[1]["mean_acceptance_length"] == 3.51 and ev[1]["accepted"] == 29438 and ev[1]["drafted"] == 58660
    py = EL.parse_vllm_line("(APIServer pid=1) INFO 12-03 00:54:23 [loggers.py:123] Engine 001: Avg prompt throughput: "
                            "10.0 tokens/s, Avg generation throughput: 2.0 tokens/s, Running: 3 reqs, Waiting: 1 reqs, "
                            "GPU KV cache usage: 5.5%, Prefix cache hit rate: 50.0%", 2026)
    assert (py["dp_rank"], py["running"], py["kv_used_pct"], py["prefix_hit_pct"]) == (1, 3, 5.5, 50.0)
    summ = EL.vllm_log_summary(ev)
    assert summ["all"]["stats_lines"] == 3 and summ["all"]["spec"]["drafted"] == 58660 + 72325 + 34930


def aiperf_export(path: Path, t0: float, t1: float) -> None:
    recs = [{"metadata": {"benchmark_phase": "profiling", "request_start_ns": int(t0 * 1e9),
                          "request_end_ns": int((t0 + 1) * 1e9)}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": int((t0 + 1) * 1e9),
                          "request_end_ns": int(t1 * 1e9)}}]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def run(*args: str) -> str:
    return subprocess.run([sys.executable, *args], cwd=HERE, check=True, capture_output=True, text=True).stdout


def test_e2e_decompose_engine_sglang_and_vllm() -> None:
    with tempfile.TemporaryDirectory() as d:
        pe = Path(d) / "profile_export.jsonl"
        aiperf_export(pe, T0 + 0.5, T0 + 15.0)
        out = Path(d) / "sgl.json"
        text = run("e2e_decompose.py", "--engine", "sglang", "--log", str(SGL), f"--log-utc-offset={EST}",
                   "--decode-log-interval", "40", "--window-from-aiperf", str(pe), "--server-metrics", str(SGL_M),
                   "--step-table", "--out-json", str(out))
        r = json.loads(out.read_text())[0]
        assert r["engine"] == "sglang" and set(r["ranks"]) == {"0", "1"} and "time refinement" in text
        x = r["ranks"]["0"]
        assert x["prefill_chunks"] == 8 and x["prefill_tokens"] == sum(
            e["new_token"] for e in sglang_events() if e["kind"] == "Prefill" and e["dp_rank"] == 0)
        assert abs(x["prefill_time_s"] + x["decode_time_s"] + x["idle_s"] + x["unattributed_s"] - r["server_span_s"]) < 1e-6
        assert r["metrics_check"]["0"]["prom_prefill_rounds"] == 513 and r["time_refinement"]["0"]["prefill_chains"] == 1
        assert {p["part"] for p in r["parts"]} == {row[0] for row in EL.PARTS}
        assert "step_table" in r and r["interval_fit"]["count_rule"] == "sglang"
        out = Path(d) / "vllm.json"
        t = datetime.datetime(2026, 12, 3, 5, 54, 13, tzinfo=datetime.timezone.utc).timestamp()  # 00:54:13 EST
        aiperf_export(pe, t - 1.0, t + 21.0)
        text = run("e2e_decompose.py", "--engine", "vllm", "--log", str(VLL), f"--log-utc-offset={EST}",
                   "--window-from-aiperf", str(pe), "--server-metrics", str(VLL_M), "--out-json", str(out))
        v = json.loads(out.read_text())[0]
        assert v["engine"] == "vllm" and v["log_stats"]["all"]["stats_lines"] == 3
        assert v["ranks"]["1"]["prefill_tokens"] == 8697470 and v["ranks"]["1"]["prefill_time_s"] is None
        assert "rank0:" in text and "(vllm)" in text


def test_batch_log_modes_engine_sglang() -> None:
    w = "w=2026-12-03T06:03:00Z,2026-12-03T06:03:17Z"
    js = json.loads(run("batch_log.py", "dp-spread", str(SGL), "--window", w, "--tokens", "--json", "--engine",
                        "sglang", f"--log-utc-offset={EST}"))
    assert js["spread"]["w"] == {"0": 8, "1": 11}
    pr = json.loads(run("batch_log.py", "pressure", str(SGL), "--window", w, "--json", "--engine", "sglang",
                        f"--log-utc-offset={EST}"))
    assert pr["w"]["ranks"]["0"]["lines"] == {"Prefill": 8, "Mix": 0, "Decode": 27}
    assert pr["w"]["ranks"]["1"]["kv_token_usage"]["lines"] == 37
    assert "prefill rounds=19" in run("batch_log.py", "round-sizes", str(SGL), "--window", w, "--engine", "sglang",
                                      f"--log-utc-offset={EST}")
    assert "rank 1" in run("batch_log.py", "line-gaps", "0.5", str(SGL), "--engine", "sglang", f"--log-utc-offset={EST}")
    dt = json.loads(run("batch_log.py", "dp-transitions", str(SGL), "--window", w, "--engine", "sglang",
                        f"--log-utc-offset={EST}"))
    assert dt["ranks"] == [0, 1] and sum(dt["kinds"].values()) == dt["rounds"]
    with tempfile.TemporaryDirectory() as d:
        o = Path(d) / "f.json"
        run("batch_log.py", "interval-fit", str(SGL), "--window", w, "--engine", "sglang", f"--log-utc-offset={EST}",
            "--out-json", str(o))
        assert json.loads(o.read_text()).get("count_rule", "sglang") == "sglang"


def test_parts_table_cli() -> None:
    text = run("e2e_decompose.py", "--parts-table")
    assert text.count("\n| ") == len(EL.PARTS) and "--decode-log-interval 1" in text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


VLL_STEPS = FX / "aiperf-server-metrics-vllm-dep8-steps.json"


def test_histogram_bounds() -> None:
    b = {"1024.0": 10, "2048.0": 12, "4096.0": 15, "+Inf": 20}
    assert EL.prom_quantile_bounds(b, 0.5) == (0.0, 1024.0)
    assert EL.prom_quantile_bounds(b, 0.6) == (1024.0, 2048.0)  # rank 12, the 12th observation: (1024, 2048]
    assert EL.prom_quantile_bounds(b, 0.7) == (2048.0, 4096.0) and EL.prom_quantile_bounds(b, 0.9)[1] == float("inf")
    assert EL.prom_count_above(b, 2048.0) == (8.0, 8.0) and EL.prom_count_above(b, 3000.0) == (5.0, 8.0)
    # sum 50,000 of which the 12 at or below 2048 hold [0 x 10 + 1024 x 2, 1024 x 10 + 2048 x 2] = [2048, 14336]
    assert EL.prom_sum_bounds_above(b, 50000.0, 2048.0) == (50000.0 - 14336.0, 50000.0 - 2048.0)
    assert EL.prom_sum_bounds_above(b, 50000.0, 3000.0) is None


def test_vllm_step_makeup_on_two_dep8_engines() -> None:
    """batch_log.py step-makeup --engine vllm on engines 0 and 1 of r9-c-vllm's DEP8 hour (fixtures/engine-logs, cut by
    cut_aiperf_export.py vllm-steps): iteration_tokens_total's sum is the computed prompt plus the generated tokens (so
    a record holds the prefill-completing requests' whole computed prompt, not the step's scheduled tokens: engine 0's
    1,224 records above 16,384 tokens average at least 43,501), round 12's 27,618 per record above 2,048 tokens,
    queue-time and TTFT percentile bounds and the requests whose computed prompt exceeds 8,192 bounded by the buckets
    5,000 and 10,000."""
    n = EL.read_aiperf_server_metrics(str(VLL_STEPS))
    res = EL.vllm_step_makeup(n, threshold=8192, min_tokens=2048.0)
    r0 = res["ranks"]["0"]
    assert (r0["steps"], r0["steps_above_min_tokens"], r0["prompt_tokens_computed"]) == (65282, 2725.0, 75258142.0)
    assert r0["records_sum_is_computed_plus_generated"] and r0["generation_tokens"] == 13243677.0
    assert round(r0["prompt_tokens_per_step_above_min_tokens"]) == 27618
    assert r0["requests_computed_above_threshold_bounds"] == (1191.0, 2390.0)
    assert r0["queue_s"]["p90_bounds"] == (2.5, 5.0) and r0["ttft_s"]["p99_bounds"] == (10.0, 20.0)
    top = EL.prom_sum_bounds_above(r0["step_tokens_buckets"], r0["records_sum"], 16384.0)
    assert int(top[0] / EL.prom_count_above(r0["step_tokens_buckets"], 16384.0)[0]) == 43501  # above the 32,768 budget
    a = res["ranks"]["all"]
    assert a["steps"] == 65282 + 65284 and abs(a["steps_per_s"] - (65282 + 65284) / 2 / res["seconds"]) < 1e-9
    assert set(res["missing"]) == {"requests_with_prompt_tokens_a_step", "capped_steps"}
    out = run("batch_log.py", "step-makeup", "--engine", "vllm", "--server-metrics", str(VLL_STEPS), "--threshold",
              "8192", "--prefill-step-min-tokens", "1024")
    assert "| 0 | 65282 (17.93) | 2,853 (0.784) | 22.88 | 75,258,142 | 26,379 |" in out
    assert "not in vLLM's records: capped_steps" in out


def test_vllm_step_makeup_window_from_aiperf() -> None:
    """--window-from-aiperf PROFILE_EXPORT divides by the profiling phase's first request start to last request end
    (aiperf_window, e2e_decompose.py --window-from-aiperf's window: warm-up and errored records left out) instead of the
    server-metrics export's phase span; without it the output is unchanged; --window with it is refused."""
    n = EL.read_aiperf_server_metrics(str(VLL_STEPS))
    span = (n["phase_ns"]["end_ns"] - n["phase_ns"]["start_ns"]) / 1e9
    with tempfile.TemporaryDirectory() as d:
        pe = Path(d) / "profile_export.jsonl"
        recs = [("warmup", 0, 50, None), ("profiling", 100, 700, None), ("profiling", 300, 3000.5, None),
                ("profiling", 200, 3500, "boom"), ("profiling", 2000, 3200, None)]
        pe.write_text("".join(json.dumps({"metadata": {"benchmark_phase": ph, "request_start_ns": int((1e9 + s0) * 1e9),
                                                       "request_end_ns": int((1e9 + s1) * 1e9)},
                                          "metrics": {}, **({"error": err} if err else {})}) + "\n"
                              for ph, s0, s1, err in recs))
        args = ["batch_log.py", "step-makeup", "--engine", "vllm", "--server-metrics", str(VLL_STEPS), "--threshold",
                "8192", "--prefill-step-min-tokens", "1024"]
        got = json.loads(run(*args, "--window-from-aiperf", str(pe), "--json"))
        plain = json.loads(run(*args, "--json"))
        text = run(*args, "--window-from-aiperf", str(pe))
        bad = subprocess.run([sys.executable, "batch_log.py", *args[1:], "--window-from-aiperf", str(pe), "--window",
                              "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z"], cwd=HERE, capture_output=True, text=True)
    assert got["seconds"] == 3100.0 and plain["seconds"] == span and "window_from_aiperf" not in plain
    assert got["window_from_aiperf"]["path"] == str(pe) and got["window_from_aiperf"]["end"] - got["window_from_aiperf"]["start"] == 3100.0
    assert abs(got["ranks"]["0"]["steps_per_s"] - 65282 / 3100.0) < 1e-9
    assert abs(got["ranks"]["0"]["steps_per_s"] * 3100.0 - plain["ranks"]["0"]["steps_per_s"] * span) < 1e-6
    assert "s (the AIPerf profiling window), records above M = 1024 tokens" in text
    assert bad.returncode == 2 and "not both" in bad.stderr
