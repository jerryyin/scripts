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


def test_vllm_prefill_hold_lines() -> None:
    lines = ["(EngineCore_DP0 pid=7) INFO 12-18 08:17:44 [dp_prefill_hold.py:463] DP prefill hold: cold=49 no_decode=12 "
             "| t_dec=0.0ms F=0.0ms a=0.0ms/ktok b=0.0ms/ktok w=0",
             "\x1b[0;36m(EngineCore_DP0 pid=7)\x1b[0m INFO 12-18 08:42:19 [dp_prefill_hold.py:463] DP prefill hold: cost=2 "
             "deadline=21 wait=1423 | t_dec=16.6ms F=3.6ms a=8.9ms/ktok b=0.5ms/ktok w=197",
             "(EngineCore_DP0 pid=7) INFO 12-18 08:42:49 [dp_prefill_hold.py:463] DP prefill hold: cost=20 deadline=6 "
             "wait=1258 | t_dec=17.3ms F=7.0ms a=9.1ms/ktok b=0.4ms/ktok w=197"]
    ev = EL.parse_vllm_lines(lines, 2026, 0)
    assert [e["kind"] for e in ev] == ["Hold"] * 3 and ev[1]["dp_rank"] is None
    assert ev[1]["reasons"] == {"cost": 2, "deadline": 21, "wait": 1423} and ev[2]["a_ms_ktok"] == 9.1
    h = EL.vllm_log_summary(ev)["all"]["hold"]
    assert (h["lines"], h["t_dec_lines"], h["fit_lines"]) == (3, 2, 2)
    assert abs(h["t_dec_ms"]["mean"] - 16.95) < 1e-9 and abs(h["a_ms_ktok_mean"] - 9.0) < 1e-9
    assert h["reasons"] == {"cold": 49, "cost": 22, "deadline": 27, "no_decode": 12, "wait": 2681}
    assert EL.vllm_log_summary(ev)["all"]["stats_lines"] == 0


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


ATOM_MORE = FX / "atom-dp2-status-logmore.log"
ATOM_DEFAULT = FX / "atom-dp2-status-default.log"
ATOM_M = FX / "aiperf-server-metrics-atom-dp2.json"
UTC = datetime.timezone.utc


def test_atom_status_lines_both_formats() -> None:
    """parse_atom_lines (fixtures written from ATOM 55f811b4's formats: engine_stats.py maybe_log_throughput, utils
    getLogger): ATOM_LOG_MORE headers give the date, the unpadded integer milliseconds ("00.5" is 5 ms) and the
    process; other records between them are skipped; default stamps take the given date and roll over at midnight,
    and without a date have no time."""
    with open(ATOM_MORE) as fh:
        ev = EL.parse_atom_lines(fh, offset_s=0)
    assert len(ev) == 12 and {e["dp_rank"] for e in ev} == {0, 1} and all(e["subsec"] for e in ev)
    e0 = ev[0]
    assert abs(e0["ts"] - datetime.datetime(2026, 12, 22, 10, 0, 0, 5000, tzinfo=UTC).timestamp()) < 1e-6
    assert (e0["step"], e0["prompt_tput"], e0["gen_tput"], e0["running"], e0["waiting"], e0["kv_used_pct"],
            e0["prefix_hit_pct"], e0["process"], e0["pid"]) == (100, 0.0, 2000.0, 20, 2, 41.0, 95.0, "EngineCore-DP0", 4101)
    last0 = [e for e in ev if e["dp_rank"] == 0][-1]
    assert last0["prefix_hit_pct"] is None and abs(last0["ts"] - e0["ts"] - 0.200) < 1e-6
    with open(ATOM_DEFAULT) as fh:
        lines = fh.readlines()
    dated = EL.parse_atom_lines(lines, datetime.date(2026, 12, 21), 0)
    assert [e["step"] for e in dated] == [None] * 6 + [4000, 4040, 4080] and not any(e["subsec"] for e in dated)
    assert dated[4]["ts"] == datetime.datetime(2026, 12, 22, 0, 0, 5, tzinfo=UTC).timestamp()
    assert dated[0]["ts"] == datetime.datetime(2026, 12, 21, 23, 59, 45, tzinfo=UTC).timestamp()
    assert all(e["ts"] is None for e in EL.parse_atom_lines(lines))


def test_atom_steps_one_line_a_forward() -> None:
    """atom_steps at one line a forward with millisecond stamps: engine 0's forwards 101-105 are two prompt-carrying
    (50 and 60 ms; 160,000 x 0.050 + 68,000 x 0.060 = 12,080 prompt tokens), two decode-only (30 ms each) and one empty
    (30 ms); the first line in the window only opens it; engine 1 decodes only; mean loop 200 ms / 5 forwards."""
    with open(ATOM_MORE) as fh:
        ev = EL.parse_atom_lines(fh, offset_s=0)
    r = EL.atom_steps(ev)["ranks"]
    x = r["0"]
    assert (x["mode"], x["forwards"], x["steps_per_line"], x["processes"]) == ("steps", 5, 1, ["EngineCore-DP0:4101"])
    assert abs(x["loop_ms_mean"] - 40.0) < 1e-3 and x["loop_ms_mean_bounds"][0] == x["loop_ms_mean_bounds"][1]
    pf = x["per_forward"]
    assert [pf[k]["forwards"] for k in ("prompt", "decode_only", "empty")] == [2, 2, 1]
    assert abs(pf["prompt"]["loop_ms"]["mean"] - 55.0) < 1e-3 and abs(pf["empty"]["loop_ms"]["mean"] - 30.0) < 1e-3
    assert abs(pf["prompt"]["prompt_tokens_est"] - 12080.0) < 0.1
    assert abs(pf["prompt"]["prompt_tokens_per_forward_est"] - 6040.0) < 0.1
    assert abs(pf["decode_only"]["gen_tokens_est"] - (3000.0 * 0.03 + 3200.0 * 0.03)) < 1e-2
    assert abs(x["time_share"]["prompt"] - 0.55) < 1e-5
    assert [r["1"]["per_forward"][k]["forwards"] for k in ("prompt", "decode_only", "empty")] == [0, 5, 0]


def test_atom_steps_time_and_interval_modes() -> None:
    """Default stamps: InferenceX's 10 s lines (time mode: no forward count; tokens = rate x gap, 24,000 x 10 +
    26,000 x 10 for engine 0) and lines every 40 forwards (80 forwards in 4 whole seconds: 50 ms, bounded by
    [3 s, 5 s] / 80 = [37.5, 62.5] ms), no per-forward kinds."""
    with open(ATOM_DEFAULT) as fh:
        ev = EL.parse_atom_lines(fh, datetime.date(2026, 12, 21), 0)
    t = lambda *a: datetime.datetime(*a, tzinfo=UTC).timestamp()  # noqa: E731
    tm = EL.atom_steps(ev, (t(2026, 12, 21, 23, 59, 40), t(2026, 12, 22, 0, 0, 30)))["ranks"]
    assert tm["0"]["mode"] == "time" and "forwards" not in tm["0"] and tm["0"]["prompt_tokens_est"] == 500000.0
    assert tm["1"]["running"] == {"median": 30, "max": 31} and tm["0"]["line_gap_s_median"] == 10.0
    st = EL.atom_steps(ev, (t(2026, 12, 22, 0, 0, 50), t(2026, 12, 22, 0, 1, 10)))["ranks"]
    assert set(st) == {"0"} and (st["0"]["mode"], st["0"]["forwards"], st["0"]["steps_per_line"]) == ("steps", 80, 40)
    assert st["0"]["loop_ms_mean"] == 50.0 and st["0"]["loop_ms_mean_bounds"] == [37.5, 62.5]
    assert "per_forward" not in st["0"]
    assert EL.atom_steps(ev)["ranks"]["0"]["mode"] == "mixed"


def test_atom_step_makeup_with_and_without_device_timer() -> None:
    """atom_step_makeup on a synthetic AIPerf export (AIPerf 1.0.14's ServerMetricsExportData; ATOM's metric names
    and labels): with atom:gpu_forward_seconds, rank 0's 9,200 real forwards of which 400 carry prompt tokens and
    9,000 decode rows give 8,800 decode-only, 200 mixed and 200 prompt-only; 5,000 prompt tokens a prompt forward,
    20 rows a decode forward, 60,000 context a row, 35 ms device time a forward over 400 s (0.805 busy); the
    speculative steps equal the decode rows; without the timer the forwards are bounds; a counter exported as
    family_total reads the same."""
    n = EL.read_aiperf_server_metrics(str(ATOM_M))
    c = lambda t: {"type": "counter", "series": [{"labels": {}, "stats": {"total": t}}]}  # noqa: E731
    g = lambda a, m: {"type": "gauge", "series": [{"labels": {}, "stats": {"avg": a, "max": m}}]}  # noqa: E731
    n["metrics"].update({"atom:prefix_cache_offload_tokens": c(6e6), "atom:lmcache_load_requests": c(300.0),
                         "atom:lmcache_loaded_tokens": c(6.1e6), "atom:lmcache_load_failures": c(2.0),
                         "atom:lmcache_save_requests": c(5000.0), "atom:lmcache_saved_tokens": c(6e7),
                         "atom:lmcache_loads_pending": g(12.5, 40.0), "atom:requests_parked_kv_load": g(12.0, 41.0)})
    res = EL.atom_step_makeup(n)
    r0, a = res["ranks"]["0"], res["ranks"]["all"]
    assert res["seconds"] == 400.0 and res["endpoint"] == "http://127.0.0.1:40872/metrics"
    assert (r0["real_forwards"], r0["prompt_forwards"], r0["decode_forwards"], r0["decode_only_forwards"],
            r0["mixed_forwards"], r0["prompt_only_forwards"], r0["consistent"]) == (9200, 400, 9000, 8800, 200, 200, True)
    assert (r0["prompt_tokens_per_prompt_forward"], r0["decode_rows_per_decode_forward"], r0["decode_context_per_row"]) == (5000.0, 20.0, 60000.0)
    assert abs(r0["forward_device"]["mean_ms"] - 35.0) < 1e-9 and abs(r0["device_busy_share"] - 0.805) < 1e-9
    assert r0["forward_device"]["p50_ms_bounds"] == [20.0, 50.0]
    assert (a["real_forwards"], a["decode_only_forwards"], a["mixed_forwards"]) == (18400, 17620, 480)
    assert abs(a["real_forwards_per_s"] - 23.0) < 1e-9 and abs(a["decode_rows_per_decode_forward"] - 371100 / 18100) < 1e-9
    sp = res["spec"]
    assert sp["decode_steps"] == 371100 and sp["decode_steps_per_decode_row"] == 1.0
    assert abs(sp["acceptance_length"] - (1 + 900000 / 371100)) < 1e-12
    assert res["global"]["prefix_cached_tokens"] == 66000000 and "real_forwards" not in res["missing"]
    gl = res["global"]  # ATOM_OFFLOAD_RULE: the store's traffic, and its share of the prefix-cache hit
    assert (gl["offload_load_requests"], gl["offload_loaded_tokens"], gl["offload_load_failures"]) == (300, 6100000, 2)
    assert (gl["offload_save_requests"], gl["offload_saved_tokens"]) == (5000, 60000000)
    assert gl["offload_loads_pending"] == {"avg": 12.5, "max": 40.0} and gl["requests_parked_kv_load"]["max"] == 41.0
    assert abs(gl["prefix_hit"] - 66 / 70) < 1e-12 and abs(gl["prefix_hit_offload"] - 6 / 70) < 1e-12
    assert abs(gl["prefix_hit_hbm"] - 60 / 70) < 1e-12
    n["metrics"].pop("atom:gpu_forward_seconds")
    n["metrics"]["atom:mtp_decode_steps_total"] = n["metrics"].pop("atom:mtp_decode_steps")
    res = EL.atom_step_makeup(n, seconds=100.0)
    r1 = res["ranks"]["1"]
    assert not r1["device_timer"] and r1["real_forwards_bounds"] == [9100, 9480]
    assert r1["decode_only_forwards_bounds"] == [8720, 9100] and "real_forwards" in res["missing"]
    assert res["spec"]["decode_steps"] == 371100 and abs(r1["prompt_forwards_per_s"] - 3.8) < 1e-9


def test_batch_log_and_e2e_decompose_engine_atom() -> None:
    """The CLIs: batch_log.py atom-steps (lines, with --server-metrics the step makeup), step-makeup --engine atom
    (refuses a LOG), and e2e_decompose.py --engine atom (lines per engine and histograms per rank, prefill/decode
    time None, dummy forwards a second from the lines' rate less the histograms'); its parts table has an ATOM column."""
    js = json.loads(run("batch_log.py", "atom-steps", str(ATOM_MORE), "--window", "2026-12-22T09:59:59Z,2026-12-22T10:00:01Z",
                        "--log-utc-offset", "+00:00", "--server-metrics", str(ATOM_M), "--json"))
    assert js["ranks"]["0"]["per_forward"]["prompt"]["forwards"] == 2 and js["step_makeup"]["seconds"] == 400.0
    text = run("batch_log.py", "atom-steps", str(ATOM_DEFAULT), "--window", "2026-12-22T00:00:50Z,2026-12-22T00:01:10Z",
               "--log-utc-offset", "+00:00", "--log-date", "2026-12-21")
    assert "| 0 | 3 | steps | 80 (20.00) | 40.0 | 50.00 [37.50, 62.50] |" in text
    text = run("batch_log.py", "step-makeup", "--engine", "atom", "--server-metrics", str(ATOM_M))
    assert "| 0 | 9200 (23.00) | 400 (1.00) | 9000 | 8800 | 200 | 200 | 5,000 | 20.00 | 60,000 | 35.00" in text
    bad = subprocess.run([sys.executable, "batch_log.py", "step-makeup", "--engine", "atom", str(ATOM_MORE),
                          "--server-metrics", str(ATOM_M)], cwd=HERE, capture_output=True, text=True)
    assert bad.returncode == 2 and "--engine atom reads --server-metrics EXPORT and no LOG" in bad.stderr
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "atom.json"
        text = run("e2e_decompose.py", "--engine", "atom", "--log", str(ATOM_MORE), "--log-utc-offset=+00:00",
                   "--window", "2026-12-22T09:59:59Z,2026-12-22T10:00:01Z", "--server-metrics", str(ATOM_M),
                   "--out-json", str(out))
        r = json.loads(out.read_text())[0]
    assert r["engine"] == "atom" and r["log_steps"]["ranks"]["0"]["forwards"] == 5 and "(atom)" in text
    x = r["ranks"]["0"]
    assert (x["real_forwards"], x["decode_only_forwards"], x["prefill_time_s"]) == (9200, 8800, None)
    assert abs(x["dummy_forwards_per_s_est"] - (25.0 - 23.0)) < 1e-3
    assert {p["part"] for p in r["parts"]} == {row[0] for row in EL.PARTS} and all(p["source"] for p in r["parts"])
    assert "| part | TokenSpeed | SGLang | vLLM | ATOM |" in run("e2e_decompose.py", "--parts-table")


ATOM_STORE_M = FX / "aiperf-server-metrics-atom-store-dp2.json"
ATOM_STORE_LOG = FX / "atom-dp2-store-lines.log"


def test_atom_ttft_parts_little_and_store() -> None:
    """atom_ttft_parts (ATOM_TTFT_PARTS_RULE) on a synthetic export of two ranks over 400 s: rank 0's 800 arrivals
    (2 a second) queue 10 s on average, its waiting_kv / waiting / running occupancies 12 / 8 / 6 give 6 / 4 / 3 s;
    over both ranks 3 arrivals a second, 15 waiting_kv and 10 waiting give 5 s and 3.333 s, requests_waiting 25 the
    Little queue 8.333 s equal to the histogram's mean (10,000 s / 1,200); TTFT 10,600 s / 1,200 less the queue is 0.5 s;
    the Store's 400 loads with 20 failures, 16 M tokens (40,000 a load), saves pending 12 of 2 x 8; prompt tokens
    70 % GPU prefix, 25 % Store, 5 % computed (= the summed prefill_batch_tokens); 300 stale hints of 1,200 placements;
    the warm-up phase reads warmup_metrics over its own 100 s; the log's Store failure lines are counted."""
    n = EL.read_aiperf_server_metrics(str(ATOM_STORE_M))
    res = EL.atom_ttft_parts(n)
    r0, a, p = res["ranks"]["0"], res["ranks"]["all"], res["parts"]
    assert res["seconds"] == 400.0 and (r0["arrivals"], r0["arrivals_per_s"], r0["queue_s_mean"]) == (800, 2.0, 10.0)
    assert (r0["waiting_kv_s_little"], r0["waiting_s_little"], r0["running_s_little"]) == (6.0, 4.0, 3.0)
    assert (r0["inflight_s_little"], r0["routed"], r0["computed_prompt_tokens_per_s"]) == (13.0, 800.0, 10000.0)
    assert r0["computed_prompt_tokens_per_request"] == 5000.0 and res["ranks"]["1"]["queue_s_mean"] == 5.0
    assert (a["arrivals"], a["arrivals_per_s"], a["waiting_kv_s_little"]) == (1200, 3.0, 5.0)
    assert abs(a["waiting_s_little"] - 10 / 3) < 1e-12 and abs(a["queue_s_mean"] - 10000 / 1200) < 1e-12
    assert abs(res["little_check"]["ratio"] - 1.0) < 1e-12 and abs(p["first_forward_to_first_token_s"] - 0.5) < 1e-12
    assert abs(p["ttft_s_mean"] - 10600 / 1200) < 1e-12 and res["engine_gauges"]["requests_parked_kv_load_s_little"] == 5.0
    s = res["store"]
    assert (s["loads"], s["load_failures"], s["load_failure_share"], s["tokens_per_load"]) == (400, 20, 0.05, 40000.0)
    assert (s["loaded_tokens_per_s"], s["save_cap"], s["saves_pending_avg_over_cap"]) == (40000.0, 16, 0.75)
    src = res["prompt_sources"]
    assert (src["gpu_share"], src["store_share"], src["computed_tokens"]) == (0.7, 0.25, 5000000.0)
    assert src["prefill_batch_tokens_sum"] == 5000000.0 and src["computed_tokens_per_request"] == 5000000 / 1200
    assert (res["share_cache"]["placed"], res["share_cache"]["stale_share"]) == (1200.0, 0.25)
    w = EL.atom_ttft_parts(EL.read_aiperf_server_metrics(str(ATOM_STORE_M), phase="warmup"))
    assert (w["seconds"], w["ranks"]["all"]["arrivals_per_s"], w["parts"]["queue_s_mean"], w["ttft"]) == (100.0, 1.0, 1.0, None)
    with open(ATOM_STORE_LOG) as fh:
        c = EL.atom_store_log_counts(fh)
    assert (c["lease_expired_before_data_transfer_completed"], c["batchget_failed"], c["load_failed_fallback_to_prefill"],
            c["load_failed_get_failed"], c["abandoned_save_lines"], c["abandoned_saves"], c["engram_mlock_refused"],
            c["engram_page_locked"]) == (2, 2, 2, 1, 2, 6, 1, 1)
    assert (c["transfer_fail"], c["slots_quarantined_lines"], c["store_tainted_lines"]) == (1, 1, 2)


def test_batch_log_ttft_parts_engine_atom() -> None:
    """batch_log.py ttft-parts --engine atom: the metrics-only TTFT parts, with the log's Store failure lines, and the
    warm-up phase; a TokenSpeed ttft-parts still needs --aiperf-dir."""
    text = run("batch_log.py", "ttft-parts", "--engine", "atom", "--server-metrics", str(ATOM_STORE_M), str(ATOM_STORE_LOG))
    assert "| 8.833 (" in text and "| 8.333 (" in text and "| 5.000 | 3.333 | 0.500 |" in text
    assert "| 0 | 800 (2.000) | 800 | 10.000 | 12.00 (6.00) | 8.00 (4.00) | 6.00 (3.00) | 26.00 | 100,000 |" in text
    assert "saves pending avg / cap 12.0 / 16" in text and "stale hints corrected 300 (share 0.2500)" in text
    assert "lease_expired_before_data_transfer_completed 2" in text and "abandoned_saves 6" in text
    assert "transfer_fail 1, slots_quarantined_lines 1, store_tainted_lines 2" in text
    js = json.loads(run("batch_log.py", "ttft-parts", "--engine", "atom", "--phase", "warmup", "--server-metrics",
                        str(ATOM_STORE_M), "--json"))
    assert js["phase"] == "warmup" and js["seconds"] == 100.0 and js["log_counts"] is None
    bad = subprocess.run([sys.executable, "batch_log.py", "ttft-parts", str(ATOM_STORE_LOG)], cwd=HERE,
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "--aiperf-dir" in bad.stderr


def test_vllm_dp_balance_from_timeslices() -> None:
    """VLLM_DP_BALANCE_RULE: two engines, acceptance 3 (1 + 20 accepted / 10 drafts), 10 steps a slice each; slice 1
    rows 3 and 1 (90 and 30 tokens), slice 2 rows 2 and 2, slice 3 outside the phase, slice 4 with engine 1 idle."""
    ts = lambda tot, cnt: [{"start_ns": i * 10**9, "end_ns": (i + 1) * 10**9, "total": t, "count": c}  # noqa: E731
                           for i, (t, c) in enumerate(zip(tot, cnt))]
    def ser(e, tot=None, cnt=None, total=None):
        return {"labels": {"engine": e}, "stats": {"total": total} if total is not None else {},
                **({"timeslices": ts(tot, cnt)} if tot else {})}
    norm = {"phase_ns": {"start_ns": 0, "end_ns": 2 * 10**9 + 1},
            "metrics": {"vllm:generation_tokens": {"type": "counter", "series": [
                ser("0", [90, 60, 5, 30], [0] * 4), ser("1", [30, 60, 5, 0], [0] * 4)]},
                "vllm:iteration_tokens_total": {"type": "histogram", "series": [
                    ser("0", [1] * 4, [10, 10, 10, 10]), ser("1", [1] * 4, [10, 10, 10, 0])]},
                "vllm:spec_decode_num_accepted_tokens": {"type": "counter", "series": [ser("0", total=20), ser("1", total=20)]},
                "vllm:spec_decode_num_drafts": {"type": "counter", "series": [ser("0", total=10), ser("1", total=10)]}}}
    b = EL.vllm_dp_balance(norm)
    assert b["slices"] == 2 and b["acceptance_length"] == {"0": 3.0, "1": 3.0}
    assert abs(b["mean_rows_a_step"] - 2.0) < 1e-12 and abs(b["max_engine_rows_a_step"] - 2.5) < 1e-12
    assert abs(b["max_over_mean"] - 1.25) < 1e-12 and abs(b["max_minus_mean_rows"] - 0.5) < 1e-12
    assert EL.vllm_dp_balance({"metrics": {}}) is None


def test_vllm_pooled_over_engines() -> None:
    """VLLM_POOLED_RULE: tokens summed, engine 0's steps over the metrics phase, request-weighted TPOT and ITL means."""
    ranks = {"0": {"prefill_tokens": 100, "decode_tokens": 30, "step_records": 50},
             "1": {"prefill_tokens": 300, "decode_tokens": 10, "step_records": 40}}
    parts = {"phase_ns": {"start_ns": 0, "end_ns": 10 * 10**9},
             "ranks": {"0": {"time_per_output_token_s": {"count": 3, "sum": 0.012},
                             "inter_token_latency_s": {"count": 10, "sum": 0.2}},
                       "1": {"time_per_output_token_s": {"count": 1, "sum": 0.008},
                             "inter_token_latency_s": {"count": 10, "sum": 0.4}}}}
    p = EL.vllm_pooled(ranks, parts)
    assert (p["engines"], p["prefill_tokens"], p["decode_tokens"]) == (2, 400, 40)
    assert (p["steps_engine0"], p["steps_min"], p["steps_max"], p["steps_per_s_engine0"]) == (50, 40, 50, 5.0)
    assert abs(p["tpot_ms"] - 5.0) < 1e-12 and abs(p["itl_chunk_ms"] - 30.0) < 1e-12 and p["rule"] == EL.VLLM_POOLED_RULE
    assert EL.vllm_pooled({}, parts) is None


def test_iteration_coverage():
    from io import StringIO

    worker = ("vllm-step dp=3 i=0 start=10.000000 end=10.020042 gpu_ms=20.042 "
              "ctx_reqs=0 ctx_tokens=0 gen_reqs=0 gen_tokens=0 dummy=1 read=11.000000\n")
    front = ("Engine 003: Iteration(0): 0 context requests, 0 context tokens, 0 generation requests, "
             "0 generation tokens, iteration elapsed time: 20.04 ms (dummy), GPU KV cache usage: 0.0%\n")
    for text, label in [(front, "matched"), ("", "absent"), (front * 2, "extra_or_duplicate"),
                        (front.replace("(dummy)", "").replace("ms ,", "ms,"), "work_mismatch"),
                        (front.replace("20.04", "20.05"), "duration_mismatch")]:
        assert batch_log.vllm_iteration_coverage(StringIO(worker), StringIO(text))[3][label] == 1
